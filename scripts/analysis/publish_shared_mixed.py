"""Verify the supplementary results and publish small tables plus a model and evidence index."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'scripts/analysis')]
import diagnose_shared_mixed
import evaluate_shared_mixed
from inspect_shared_mixed_pairs import analyze
from plot_shared_mixed import main as plot
from run_frozen_shared_lora import copy_once
from train_shared_mixed import ARMS, CFG, LOCK, OUT, PROTOCOL, SEEDS, read, require, sha

DOCS = ROOT / 'docs/shared-lora-mixed'


def publish():
    winners = evaluate_shared_mixed.verify_lock()
    results = evaluate_shared_mixed.audit()
    analyze()
    diagnose_shared_mixed.audit()
    dev = read(OUT / 'analysis/validation/comparison.json')
    inputs = OUT / 'test_inputs_locked.json'
    sources = read(inputs)['sources']
    models = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f'{arm}_{seed}'
            model, ident = evaluate_shared_mixed.selected_run(winners, arm, seed)
            source = sources[name]
            require(ident['max'] == ident['joint'] == source['identity']['max'] == source['identity']['joint'],
                    'Different inference adapters')
            path = OUT / 'selected' / arm / f'seed{seed}'
            for filename in ('adapter.safetensors', 'adapter_config.json'):
                copy_once(model / filename, path / filename)
            copy_once(model.parent / 'protocol.json', path / 'training.json')
            models[name] = dict(adapter=ident['max'], config=sha(path / 'adapter_config.json'),
                training=sha(path / 'training.json'), path=str(path.relative_to(ROOT)),
                development=dev['summaries'][name], test=results['summaries'][name],
                diagnostic=sha(OUT / 'analysis/train' / name / 'summary.json'), reused_test=source['reused'])
    tables = {}
    for split, names in [('train', ['calibration', 'fit']),
                         ('validation', ['selection', 'matched', 'scores', 'paired', 'cases']),
                         ('test', ['scores', 'paired', 'cases'])]:
        for name in names:
            src = OUT / 'analysis' / split / f'{name}.csv'
            dest = DOCS / (f'{split}-{name}.csv' if name in ('scores', 'paired', 'cases') else src.name)
            copy_once(src, dest)
            tables[dest.name] = sha(dest)
    plot()
    archives = [PROTOCOL, LOCK, inputs, OUT / 'analysis/validation/grid.json',
                OUT / 'analysis/validation/comparison.json', OUT / 'analysis/test/comparison.json',
                OUT / 'analysis/train/calibration.json']
    record = dict(id=CFG['id'], report_counts={'validation': dev['reports'], 'test': results['reports']},
                  validation_checkpoints=48, selection_sha256=sha(LOCK),
                  selected={arm: {k: row[k] for k in ('lr', 'eta', 'epoch')} for arm, row in winners.items()},
                  sources={str(p.relative_to(ROOT)): sha(p) for p in archives}, models=models, tables=tables,
                  figure_sha256=sha(DOCS / 'intervals.svg'))
    dest = DOCS / 'receipts.json'
    if dest.exists():
        require(read(dest) == record, 'Published evidence changed')
    else:
        with dest.open('x') as fp:
            fp.write(json.dumps(record, indent=2) + '\n')
    print('Audited', len(models), 'adapters and', len(tables), 'tables', sha(dest))


if __name__ == '__main__':
    publish()
