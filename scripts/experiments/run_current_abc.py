"""Verify, replay or score with the registered single-seed HyRER ABC baseline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from prepare_frozen_abc import BUNDLE, NAME, ROOT
from prepare_shared_lora import CFG, checked, read, save, sha, require
from rghr_rerank import sealed
from bug_localization.current_b import load_current
from bug_localization.frozen_abc import best_seed, prepare_abc, validate_c
from bug_localization.swe_protocol import SWEProtocol
from evaluate_shared_lora import forward, replay

CURRENT = ROOT / 'configs/baselines/current_abc.json'
DEFINITION = ROOT / f'configs/baselines/{NAME}.json'
MODEL = BUNDLE / 'models/E5'
SPLITS = ('validation', 'test')


def registration():
    current = read(CURRENT)
    require(ROOT / current['definition'] == DEFINITION and current['id'] == NAME, 'Wrong pipeline registration')
    definition = checked(DEFINITION, current['definition_sha256'])
    c = definition['C']
    require(definition['id'] == NAME and definition['status'] == 'frozen' and ROOT / definition['bundle'] == BUNDLE
            and current['entrypoint'] == definition['entrypoint'] == str(Path(__file__).resolve().relative_to(ROOT))
            and definition['B']['id'] == load_current()['id'] == CFG['candidate_policy']
            and definition['A']['aggregation'] == 'max' and definition['A']['top_files'] == 50
            and c['arm'] == current['arm'] == 'E5' and c['seed'] == current['seed'] == 20261203
            and c['fusion'] == CFG['fusion'] and c['shared_adapter'] is True, 'Wrong ABC policy')
    for name, expected in definition['files_sha256'].items():
        require(sha(ROOT / name) == expected, 'Changed pipeline dependency: ' + name)
    return definition


def verify(definition, *, full=False):
    manifest = checked(BUNDLE / 'manifest.json', definition['manifest_sha256'])
    c = definition['C']
    for name, expected in manifest.items():
        if full or name.startswith(('models/', 'selection/', 'identities/')):
            require(sha(BUNDLE / name) == expected, 'Changed package file: ' + name)
    weights = [p for p in BUNDLE.rglob('*.safetensors')]
    require(weights == [MODEL / 'adapter.safetensors'], 'Expected one E5 adapter')
    lock = sealed(BUNDLE / 'selection/selection_locked.json')
    trial = lock['selected']['E5']
    chosen = best_seed(trial)
    training = read(MODEL / 'training.json')
    config = read(MODEL / 'adapter_config.json')
    require(chosen['seed'] == c['seed'] == training['seed'] and training['arm'] == 'E5'
            and (trial['lr'], trial['eta'], trial['epoch']) == (c['learning_rate'], c['eta'], c['epoch'])
            and (trial['lr'], trial['eta']) == (training['lr'], training['eta'])
            and sha(BUNDLE / 'selection/selection_locked.json') == c['selection_sha256']
            and lock['protocol'] == training['protocol'] == sha(BUNDLE / 'selection/protocol.json')
            and chosen['adapter'] == c['adapter_sha256'] == config['adapter_sha256']
            == sha(MODEL / 'adapter.safetensors')
            and sha(MODEL / 'training.json') == config['protocol_sha256']
            and sha(MODEL / 'adapter_config.json') == chosen['config'], 'Wrong E5 checkpoint')
    if full:
        actual = {str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob('*') if p.is_file()}
        require(actual == set(manifest) | {'manifest.json'}, 'Changed package inventory')
        for name, expected in definition['models_sha256'].items():
            require(sha(ROOT / name) == expected, 'Changed model file: ' + name)
    return manifest


def source_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def replay_one(job):
    row, ident, checksum, source_hash = job
    key = f"{row['position']:04d}.json"
    source = BUNDLE / 'retrieval' / (key + '.gz')
    require(sha(source) == source_hash, 'Changed retrieval scores: ' + key)
    raw = source_json(source)
    require(raw['position'] == row['position'] and
            hashlib.sha256(json.dumps({'body': raw['report']}, sort_keys=True).encode()).hexdigest()
            == row['query_sha256'], 'Changed original report')
    rebuilt = prepare_abc(raw)
    inp = checked(BUNDLE / 'inputs' / key, row['input_sha256'])
    require(all(row[k] == inp[k] for k in ('position', 'dataset_row', 'repository', 'issue_id',
                                          'before_fix_sha', 'query_sha256', 'status'))
            and all(inp[k] == rebuilt[k] for k in ('status', 'query', 'B', 'paths', 'prior', 'documents')),
            'Different AB ranking, prior or selected evidence: ' + key)
    case = BUNDLE / 'predictions' / ident['split'] / 'cases' / key
    require(sha(case) == checksum, 'Changed raw E5 prediction: ' + key)
    rec = sealed(case)
    ranking = replay(inp, rec, dict(**ident, input=row['input_sha256'], reused_case=None))
    return dict(A=rebuilt['A'], B=rebuilt['B'], AB=rebuilt['paths'], ABC=ranking)


def replay_split(definition, manifest, split, workers):
    rows = checked(BUNDLE / f'data/{split}.json', manifest[f'data/{split}.json'])
    summary_path = f'predictions/{split}/summary.json'
    summary = checked(BUNDLE / summary_path, manifest[summary_path])
    c = definition['C']
    ident = summary['identity']
    require(ident['method'] == 'E5' and ident['seed'] == c['seed'] and ident['split'] == split
            and ident['max'] == ident['joint'] == c['adapter_sha256']
            and ident['protocol'] == manifest['selection/protocol.json']
            and (split == 'validation' or ident['lock'] == c['selection_sha256'])
            and len(rows) == len(summary['checksums']) == summary['reports'], 'Wrong prediction identity')
    jobs = [(row, ident, summary['checksums'][str(row['position'])],
             manifest[f"retrieval/{row['position']:04d}.json.gz"]) for row in rows]
    with ProcessPoolExecutor(workers) as pool:
        ranks = list(pool.map(replay_one, jobs, chunksize=3))
    swe = SWEProtocol()
    results = {}
    for stage in ('A', 'B', 'AB', 'ABC'):
        records = [dict(row, status='ok' if stage == 'A' else row['status'], ranking=item[stage])
                   for row, item in zip(rows, ranks, strict=True)]
        result = swe.summarize(split, records)
        results[stage] = result['metrics']
        if stage == 'ABC':
            require(all(summary[k] == v for k, v in result.items())
                    and result['metrics'] == definition['results'][split]['metrics']
                    and sum(r['ranking'][:1] and int(r['ranking'][0] in r['gold']) or 0 for r in records)
                    == summary['top1_hits'] == definition['results'][split]['top1_hits'], 'Different E5 result')
    return dict(split=split, reports=len(rows), failed=summary['failed'], metrics=results)


def load_model(device):
    from score_shared_lora import load_scorer
    from train_c_lora import load_adapter
    rr = load_scorer('kd', device)
    expected = read(BUNDLE / 'identities/student.json')['model']
    require(all(rr.identity[k] == expected[k] for k in ('files_sha256', 'dtype', 'prompt_prefix',
                'prompt_suffix', 'torch', 'transformers', 'score')), 'Different student runtime or weights')
    return load_adapter(rr, MODEL)


def infer(prepared, device):
    validate_c(prepared)
    # E3 is the original shared-model scoring route. Its weights are never loaded.
    model = load_model(device) if prepared['status'] == 'ok' and prepared['paths'] else None
    if model is None and prepared['status'] == 'ok':
        return dict(status='ok', chunks=[], z={}, order=[], u={}, ranking=[], cost={})
    return forward(model, prepared, 'E3')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check-config', action='store_true', help='Check tracked files without model assets')
    action.add_argument('--check-only', action='store_true', help='Check the entire package and local model files')
    action.add_argument('--replay', action='store_true', help='Rebuild A, B, AB and E5 rankings on CPU')
    action.add_argument('--input-json', type=Path, help='Raw A and Q0 similarities, symbols and code evidence')
    action.add_argument('--prepared-json', type=Path, help='Score an already prepared UnionPlainClip C input')
    action.add_argument('--case', type=int, help='Score one archived report and compare all logits and ranks')
    parser.add_argument('--output', type=Path, help='A new JSON file')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--split', choices=(*SPLITS, 'both'), default='both')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error('Refusing to overwrite an existing output')
    if (args.input_json or args.prepared_json) and not args.output:
        parser.error('Provide a new --output path')
    cfg = registration()
    base = dict(id=NAME, arm='E5', seed=cfg['C']['seed'], manifest_sha256=cfg['manifest_sha256'])
    if args.check_config:
        print(json.dumps(dict(**base, status='verified configuration')))
        return
    manifest = verify(cfg, full=args.check_only)
    if args.check_only:
        output = dict(**base, status='verified', files=len(manifest))
    elif args.replay:
        splits = SPLITS if args.split == 'both' else [args.split]
        output = dict(**base, results=[replay_split(cfg, manifest, s, args.workers) for s in splits])
    else:
        path = args.input_json or args.prepared_json
        if args.case is not None:
            key = f'{args.case:04d}.json'
            path = BUNDLE / 'retrieval' / (key + '.gz')
            require(sha(path) == manifest[f'retrieval/{key}.gz'], 'Changed archived case')
        inp = source_json(path)
        prepared = inp if args.prepared_json else prepare_abc(inp)
        result = infer(prepared, args.device)
        output = dict(**base, input_sha256=sha(path), **result)
        if not args.prepared_json:
            output.update(A=prepared['A'], B=prepared['B'], AB=prepared['paths'], prior=prepared['prior'])
        if args.case is not None:
            name, = [f'predictions/{s}/cases/{key}' for s in SPLITS if f'predictions/{s}/cases/{key}' in manifest]
            require(sha(BUNDLE / name) == manifest[name], 'Changed reference')
            ref = sealed(BUNDLE / name)
            require(all(result[k] == ref[k] for k in ('status', 'chunks', 'z', 'order', 'u', 'ranking')),
                    'Fresh E5 inference differs from the frozen run')
            output['exact_match'] = True
    if args.output:
        save(args.output, output)
    print(json.dumps(output if not args.output else dict(**base, output=str(args.output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
