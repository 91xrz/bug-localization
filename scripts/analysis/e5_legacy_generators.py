"""Align the two historical B-generator studies, keeping their B0 dual-adapter rankings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from e5_supplement import (ROOT, METRICS, checked, read, sha, require, frozen, sealed, metrics, save,
                           summarize, write_csv, cases_table)
from e5_generators import ARMS, DEFAULT, INPUTS

BASE = ROOT / 'results/b_generator_swap'
RUNS = sorted({path.split('/')[0] for path in ARMS.values()})
BUNDLE_HASH = read(ROOT/'configs/baselines/full_distilled_0p6b_20261204_v1.json')['manifest_sha256']
SEEDS = (20261203, 20261204)
MODELS = (DEFAULT, *ARMS)


def archived(path):
    return checked(path, path.with_suffix('.sha256').read_text().strip())


def case(job):
    row, input_hash = job
    key = f"{row['position']:04d}.json"
    require(sha(INPUTS/key) == input_hash, 'Changed generator inputs')
    inputs = sealed(INPUTS/key)
    def verify(rec, status):
        require(rec['status'] == status and all(rec[k] == row[k] for k in
                ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'gold')),
                'Unpaired generator case')
    refs = [archived(BASE/part/'reference_distilled/cases'/key) for part in RUNS]
    for r in refs:
        verify(r, row['status'])
        require(r['split'] == 'test' and r['variants'] == refs[0]['variants'], 'Different archived Qwen3')
    matrices, flags = {}, {}
    for name in MODELS:
        status = row['status'] if name == DEFAULT else 'failed' if name in inputs['failed'] else 'ok'
        flags[name] = status == 'failed'
        results = []
        for seed in SEEDS:
            if name == DEFAULT:
                rec = refs[0]['variants']['full_distilled'][str(seed)]
            else:
                stored = archived(BASE/ARMS[name]/'distilled'/f'seed{seed}'/key)
                verify(stored, status)
                require(stored['seed'] == seed and stored['prepared_sha256'] == inputs['identity']['sources'][name],
                        'Generation or seed differs between runs')
                rec = stored['variants']['full_distilled']
                require(rec['bundle_manifest_sha256'] == BUNDLE_HASH, 'Wrong B0 model')
            require((rec['variant'], rec['seed'], rec['status']) == ('full_distilled', seed, status),
                    'Wrong archived prediction')
            results.append(metrics(row, rec['orders']['C'], status))
        matrices[name] = results
    return matrices, flags


def run(out, workers):
    _, rows, _ = frozen('test')
    files = sealed(INPUTS.with_suffix('.json'))['files']
    references, audits = {}, {}
    for part in RUNS:
        path = BASE/part/'evaluation_distilled/comparison.json'
        doc = archived(path)
        require(doc['is_final'] and doc['status'] == 'completed' and doc['seeds'] == list(SEEDS)
                and doc['bundle_manifest_sha256'] == BUNDLE_HASH and doc['selected_samples'] == 2294,
                'Wrong generator audit')
        references.update(doc['cohorts']['test1294']['models'])
        audits[str(path.relative_to(ROOT))] = sha(path)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(row, files[f"{row['position']:04d}.json"]) for row in rows]
        records = []
        for i, item in enumerate(pool.map(case, jobs), 1):
            records.append(item)
            if i % 100 == 0 or i == len(rows):
                print('B0', i, '/', len(rows), flush=True)
    flags = {n: [np.array([r[1][n] for r in records])] for n in MODELS}
    by_seed = {n: np.array([r[0][n] for r in records]) for n in MODELS}
    values = {n: v.mean(axis=1) for n, v in by_seed.items()}
    common = ~np.any([flags[n][0] for n in MODELS], axis=0)
    scores = []
    for name in MODELS:
        ref = references['qwen3_reference' if name == DEFAULT else ARMS[name].split('/')[1]]['full_distilled']
        valid = ~flags[name][0]
        for j, seed in enumerate(SEEDS):
            old = ref['seeds'][str(seed)]
            require(old['successful_positions'] == [r['position'] for r, ok in zip(rows, valid, strict=True) if ok],
                    'Different historical success mask')
            target = [old['metrics']['C'][k] for k in METRICS]
            np.testing.assert_allclose(by_seed[name][valid,j].mean(axis=0), target, rtol=0, atol=1e-12)
        for scope, mask in [('successful', valid), ('all', np.ones(len(rows), bool)), ('common', common)]:
            result, = summarize({name: values[name][mask]}, {name: [flags[name][0][mask]]})
            scores.append(dict(scope=scope, **result))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'b0-generators.csv', scores)
    write_csv(out/'b0-generators-cases.csv', list(cases_table(rows, values, flags)))
    save(out/'b0-generators-audit.json', dict(archives=audits, source=sha(INPUTS.with_suffix('.json')),
                                              bundle=BUNDLE_HASH, seeds=SEEDS))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    args = p.parse_args()
    run(args.output, args.workers)
