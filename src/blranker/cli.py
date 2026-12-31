"""Command line interface for the complete BLRanker single-route flow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, write_json
from .data import DATASET_ID, DATASET_SPLIT, DEFAULT_SPLIT_COUNTS, get_snapshot, load_manifest, prepare_manifest
from .evaluation import evaluate_predictions
from .paths import ROOT
from .pipeline import prepare_single_a


def _config(path):
    return load_config(path or ROOT / 'configs' / 'blranker.yaml')


def _runtime_root(config, override):
    value = override or config['data']['runtime_root']
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _save_inputs(path, rows):
    write_json(path, rows)
    print(f'Wrote {len(rows)} inputs to {path}', flush=True)


def command_prepare(args):
    config = _config(args.config)
    runtime = _runtime_root(config, args.runtime)
    path, manifest = prepare_manifest(
        runtime,
        dataset_id=args.dataset_id or config['data'].get('dataset_id', DATASET_ID),
        dataset_split=config['data'].get('dataset_split', DATASET_SPLIT),
        split_seed=config['data'].get('split_seed', 20261203),
        split_counts=config['data'].get('split_counts', DEFAULT_SPLIT_COUNTS))
    print(json.dumps({'manifest': str(path), 'counts': manifest['split_counts']}, ensure_ascii=False))


def command_retrieve(args):
    from .retrieval.embeddings import LocalEmbedder
    from .retrieval.prepare import build_source

    config = _config(args.config)
    runtime = _runtime_root(config, args.runtime)
    manifest = load_manifest(runtime)
    splits = [args.split] if args.split else ['train', 'validation', 'test']
    embedder = LocalEmbedder(ROOT, config['retrieval'])
    try:
        for split in splits:
            rows = manifest['samples'].get(split)
            if rows is None:
                raise ValueError(f'Unknown split {split}')
            output = []
            for index, row in enumerate(rows, 1):
                try:
                    source, _ = get_snapshot(runtime, row['repository'], row['before_fix_sha'])
                    raw = build_source(row['query'], source, embedder, config)
                    inp = prepare_single_a(raw, config['reranking']['top_n_files'],
                                          config['reranking']['chunks_per_file'])
                    record = {**row, 'input': inp}
                except Exception as error:
                    record = {**row, 'input': {
                        'status': 'failed', 'mode': 'single_route',
                        'candidate_policy': 'single_A', 'retrieval_backend': 'local_exact_cosine',
                        'paths': [], 'prior': {}, 'query': '', 'documents': [],
                        'error': f'{type(error).__name__}: {error}'}}
                output.append(record)
                if index == 1 or index % 50 == 0 or index == len(rows):
                    print(f'{split} {index}/{len(rows)}', flush=True)
            _save_inputs(runtime / 'inputs' / f'{split}.json', output)
    finally:
        embedder.close()


def _load_inputs(runtime, split):
    path = runtime / 'inputs' / f'{split}.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run retrieve first.')
    return json.loads(path.read_text(encoding='utf-8'))


def command_train(args):
    from .training.train import prepare_supervision, train_adapter

    config = _config(args.config)
    runtime = _runtime_root(config, args.runtime)
    rows = _load_inputs(runtime, 'train')
    supervision = prepare_supervision(rows, config['reranking'], config['training'], ROOT)
    supervision_path = runtime / 'training' / 'supervision.json'
    write_json(supervision_path, supervision)
    train_adapter(supervision, config['reranking'], config['training'],
                  runtime / 'training' / 'adapter', ROOT)
    print(f'Training outputs are in {runtime / "training"}', flush=True)


def command_infer(args):
    from .reranking.inference import predict
    from .reranking.model import LocalReranker
    from .training.adapter import load_adapter

    config = _config(args.config)
    runtime = _runtime_root(config, args.runtime)
    rows = _load_inputs(runtime, args.split)
    if bool(args.adapter) == bool(args.base):
        raise ValueError('Choose exactly one of --adapter or --base')
    reranker = None
    if args.adapter:
        reranker = LocalReranker(ROOT, config['reranking'])
        load_adapter(reranker, Path(args.adapter))
    predictions = []
    for index, row in enumerate(rows, 1):
        result = predict(reranker, row['input'], config['reranking'], config['fusion'])
        predictions.append({**{key: row[key] for key in ('dataset_row', 'position', 'repository', 'issue_id',
                                                           'before_fix_sha', 'gold')},
                            'status': result['status'], 'ranking': result['ranking'],
                            'fusion': result.get('fusion')})
        if index == 1 or index % 50 == 0 or index == len(rows):
            print(f'{args.split} {index}/{len(rows)}', flush=True)
    output = Path(args.output) if args.output else runtime / 'predictions' / f'{args.split}.json'
    _save_inputs(output, predictions)


def command_evaluate(args):
    config = _config(args.config)
    runtime = _runtime_root(config, args.runtime)
    manifest = load_manifest(runtime)
    path = Path(args.predictions)
    predictions = json.loads(path.read_text(encoding='utf-8'))
    result = evaluate_predictions(predictions, manifest, args.split,
                                  config['reranking'].get('evaluation_k', 10))
    output = Path(args.output) if args.output else runtime / 'metrics' / f'{args.split}.json'
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(prog='blranker', description=__doc__)
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--runtime', type=Path, default=None)
    sub = parser.add_subparsers(dest='command', required=True)

    prepare = sub.add_parser('prepare', help='Download SWE metadata and create runtime splits')
    prepare.add_argument('--dataset-id', default=None)
    prepare.set_defaults(function=command_prepare)

    retrieve = sub.add_parser('retrieve', help='Download source snapshots and build single-route inputs')
    retrieve.add_argument('--split', choices=('train', 'validation', 'test'))
    retrieve.set_defaults(function=command_retrieve)

    train = sub.add_parser('train', help='Prepare supervision and train the E5 adapter')
    train.set_defaults(function=command_train)

    infer = sub.add_parser('infer', help='Run the base or adapted reranker')
    infer.add_argument('--split', choices=('train', 'validation', 'test'), default='test')
    group = infer.add_mutually_exclusive_group(required=True)
    group.add_argument('--adapter', type=Path)
    group.add_argument('--base', action='store_true')
    infer.add_argument('--output', type=Path)
    infer.set_defaults(function=command_infer)

    evaluate = sub.add_parser('evaluate', help='Compute SWE file-ranking metrics')
    evaluate.add_argument('--split', choices=('train', 'validation', 'test'), default='test')
    evaluate.add_argument('--predictions', type=Path, required=True)
    evaluate.add_argument('--output', type=Path)
    evaluate.set_defaults(function=command_evaluate)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.function(args)
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))
