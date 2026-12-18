"""Freeze a single development-selected E5 checkpoint and its A/B and ranking evidence."""
import argparse
import json
from pathlib import Path

from prepare_frozen_abc import (AB_PROTOCOL, BUNDLE, GENERATOR, NAME, OUT, REF, ROOT, SELECTION,
                                STUDY, checked, prepare, read, require, sha)
from prepare_shared_lora import CFG, save
from run_current_abc import CURRENT, DEFINITION, MODEL, SPLITS, best_seed
from run_frozen_shared_lora import copy_once
from bug_localization.current_b import load_current
from rghr_rerank import sealed


def write_once(path, obj):
    if path.exists():
        require(read(path) == obj, f'Conflicting registration: {path}')
    else:
        with path.open('x') as handle:
            handle.write(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sources():
    b = load_current()
    selected = read(SELECTION)
    require(selected['id'] == 'shared_lora_mixed_v1' and selected['validation_checkpoints'] == 48,
            'Unrecognized E5 experiment')
    for name, expected in selected['sources'].items():
        require(sha(ROOT / name) == expected, 'Changed experiment evidence: ' + name)
    from evaluate_shared_mixed import selected_run, verify_lock
    winners = verify_lock()
    trial = winners['E5']
    chosen = best_seed(trial)
    require(chosen['seed'] == 20261203 and (trial['lr'], trial['eta'], trial['epoch']) == (5e-5, .125, 3),
            'Different development choice requires a new baseline version')
    dev_folder, _ = selected_run(winners, 'E5', chosen['seed'])
    key = 'E5_' + str(chosen['seed'])
    model = selected['models'][key]
    require(model['adapter'] == chosen['adapter'] and model['development'] == chosen['summary']
            and model['config'] == chosen['config'], 'Changed model receipt')
    for field, name in [('adapter', 'adapter.safetensors'), ('config', 'adapter_config.json'),
                        ('training', 'training.json')]:
        path = ROOT / model['path'] / name
        require(sha(path) == model[field], 'Different E5 adapter or training configuration')
        copy_once(path, MODEL / name)
    for name in ('protocol.json', 'selection_locked.json', 'test_inputs_locked.json',
                 'analysis/validation/grid.json', 'analysis/validation/selection.csv'):
        copy_once(STUDY / name, BUNDLE / 'selection' / Path(name).name)
    copy_once(SELECTION, BUNDLE / 'selection/receipts.json')
    test = read(STUDY / 'test_inputs_locked.json')
    require(test['lock'] == selected['selection_sha256'] == sha(STUDY / 'selection_locked.json'),
            'Test inputs are not bound to the development lock')
    return b, chosen, trial, model, {'validation': dev_folder, 'test': ROOT / test['sources'][key]['path']}


def evidence(chosen, model, folders, workers):
    index = BUNDLE / 'retrieval.json'
    if not index.exists():
        save(index, prepare(workers))
    hashes = read(index)
    reports, results = set(), {}
    for split in SPLITS:
        directory = folders[split]
        summary = checked(directory / 'summary.json', model['development' if split == 'validation' else 'test'])
        ident = summary['identity']
        require(ident['method'] == 'E5' and ident['seed'] == chosen['seed']
                and ident['max'] == ident['joint'] == chosen['adapter'] and ident['split'] == split,
                'Wrong frozen evaluation')
        rows = read(OUT / f'data/{split}.json')
        require(len(rows) == summary['reports'] == len(summary['checksums'])
                == (400 if split == 'validation' else 1294), 'Unexpected evaluation size')
        copy_once(OUT / f'data/{split}.json', BUNDLE / f'data/{split}.json')
        target = BUNDLE / 'predictions' / split
        copy_once(directory / 'summary.json', target / 'summary.json')
        for row in rows:
            key = f"{row['position']:04d}"
            require(key not in reports and sha(BUNDLE / f'retrieval/{key}.json.gz') == hashes[key],
                    'Duplicated or changed retrieval evidence')
            reports.add(key)
            src = ROOT / row['input_file']
            require(sha(src) == row['input_sha256'], 'Changed archived C input')
            copy_once(src, BUNDLE / f'inputs/{key}.json')
            case = directory / f'cases/{key}.json'
            require(sha(case) == summary['checksums'][str(row['position'])]
                    and sealed(case)['identity'] == dict(**ident, input=row['input_sha256'], reused_case=None),
                    'Unpaired E5 prediction')
            copy_once(case, target / f'cases/{key}.json')
        results[split] = {k: summary[k] for k in ('reports', 'successful', 'failed', 'top1_hits', 'metrics')}
    require(reports == hashes.keys(), 'Wrong retrieval scope')
    return results


def pin_models():
    retriever = read(REF / 'protocol.json')['embedding']['identity']
    generator = read(GENERATOR)['identity']
    scorer = read(OUT / 'supervision/base/model.json')
    paired = read(REF / 'paired_protocol.json')
    require(retriever['files_sha256'] == paired['hypothesis_query_embedding_identity']['files_sha256']
            and retriever['files_sha256'] == paired['code_embedding_identity']['files_sha256']
            and generator['implementation'] == sha(ROOT / 'scripts/experiments/run_direct_hypothesis.py'),
            'Different A/B models or prompt implementation')
    save(BUNDLE / 'identities/embedding.json', retriever)
    save(BUNDLE / 'identities/hypothesis.json', generator)
    copy_once(OUT / 'supervision/base/model.json', BUNDLE / 'identities/student.json')
    for name in ('protocol.json', 'paired_protocol.json'):
        copy_once(REF / name, BUNDLE / 'identities' / name)
    pins = {}
    for folder, files in [(retriever['model_path'], retriever['files_sha256']),
                          (generator['model'], generator['files']), (CFG['student'], scorer['model']['files_sha256'])]:
        pins.update({f'{folder}/{name}': expected for name, expected in files.items()})
    return pins


def pin_code(b):
    names = set(b['files_sha256'])
    names.update(n for n in read(OUT / 'protocol.json')['sha256'] if not n.startswith('results/'))
    names.update(read(STUDY / 'protocol.json')['code'])
    names.update(sealed(STUDY / 'selection_locked.json')['code'])
    names.update(str(p.relative_to(ROOT)) for p in (SELECTION, AB_PROTOCOL, Path(__file__).resolve()))
    names.update(['scripts/experiments/prepare_frozen_abc.py', 'scripts/experiments/run_current_abc.py',
                  'scripts/experiments/run_current_reranking.py', 'scripts/experiments/run_frozen_shared_lora.py',
                  'src/bug_localization/frozen_abc.py', 'src/bug_localization/snapshot.py',
                  'src/bug_localization/max_margin_data.py', 'src/bug_localization/model_files.py',
                  'configs/experiments/rghr_v1.json', 'configs/experiments/recall_full_swe.json',
                  'configs/experiments/selections/swe_full2294_20261118.json'])
    for name in sorted(names):
        copy_once(ROOT / name, BUNDLE / 'code' / name)
    return {name: sha(ROOT / name) for name in sorted(names)}


def build(workers):
    b, chosen, trial, model, folders = sources()
    results = evidence(chosen, model, folders, workers)
    models = pin_models()
    code = pin_code(b)
    manifest = {str(p.relative_to(BUNDLE)): sha(p) for p in sorted(BUNDLE.rglob('*'))
                if p.is_file() and p != BUNDLE / 'manifest.json'}
    save(BUNDLE / 'manifest.json', manifest)
    definition = dict(id=NAME, status='frozen', adopted_on='2026-12-18',
        entrypoint='scripts/experiments/run_current_abc.py', bundle=str(BUNDLE.relative_to(ROOT)),
        manifest_sha256=sha(BUNDLE / 'manifest.json'), splits=CFG['splits'],
        A=dict(query='original_report', encoder='Qwen3-Embedding-0.6B', chunks='AST64',
               max_tokens=512, prefix_tokens=64, aggregation='max', top_files=50, refill=False),
        B=dict(id=b['id'], generator=b['hypothesis']['generator'], method=b['method'],
               definition='configs/baselines/union_plain_clip_v1.json', alpha=.5, gamma=.5, top_files=50),
        C=dict(arm='E5', seed=chosen['seed'], student=CFG['student'], shared_adapter=True,
               objective='label + eta * scaled signed margin MSE', eta=trial['eta'], learning_rate=trial['lr'],
               epoch=trial['epoch'], scale=read(STUDY / 'protocol.json')['training']['scale'],
               selection='Highest exact development AP sum within locked E5 setting, then Top1, then smaller seed',
               selection_sha256=sha(STUDY / 'selection_locked.json'), adapter_sha256=chosen['adapter'],
               evidence='A first chunk, then distinct Q0 chunks to three', fusion=CFG['fusion'],
               chunk_max_tokens=CFG['chunk_max_tokens'], joint_max_tokens=CFG['joint_max_tokens'],
               batch_sizes=CFG['student_batch']),
        results=results, files_sha256=code, models_sha256=models)
    write_once(DEFINITION, definition)
    current = dict(id=NAME, definition=str(DEFINITION.relative_to(ROOT)), definition_sha256=sha(DEFINITION),
                   entrypoint=definition['entrypoint'], arm='E5', seed=chosen['seed'])
    return current


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    entry = build(args.workers)
    from run_current_abc import verify, replay_split
    definition = read(DEFINITION)
    manifest = verify(definition, full=True)
    for split in SPLITS:
        print(json.dumps(replay_split(definition, manifest, split, args.workers)), flush=True)
    write_once(CURRENT, entry)
    print('Registered', entry, flush=True)
