"""Recompute single-route rankings, three-seed metrics and Holm adjustments without a GPU."""
import argparse
import csv
import gzip
from itertools import product
import json
import math
from statistics import fmean, stdev

from .public import (ROOT, MANIFEST, METRICS, close, csv_rows, file_hash, read, require,
                     scores, verify_family)
from .rq3_verify import supervision, train_order
from .sensitivity_plan import (CONFIG, DEFAULT, EXISTING, PLAN, POINTS, PUBLIC, RUNS, SEEDS,
                               original, run_folder, run_for, validate_plan)

FIELDS = METRICS[:6]
SCORES = (*FIELDS, 'Max_MAP@10')
FROZEN = 'b025_l4'
ALTERNATE = 'b030_l1p5'
FUSIONS = {FROZEN:(.25, 4.), ALTERNATE:(.30, 1.5)}
GRID = ROOT/'results/rq3-supplement/validation-grid.csv'
TABLES = ('sensitivity-cases.csv',
         'sensitivity-seeds.csv', 'sensitivity.csv', 'sensitivity-paired.csv', 'table.md',
         'sensitivity.svg', 'sensitivity.pdf', 'sensitivity.png')
FILES = ('inputs.csv', 'training.csv', 'scores.jsonl.gz', *TABLES, *(ALTERNATE+'/'+p for p in TABLES))


def manifest(folder=PUBLIC):
    return dict(config_sha256=file_hash(CONFIG), split='validation', seeds=SEEDS, settings=len(POINTS),
                reports=400, predictions=16800, new_epochs=90, reused_epochs=6,
                fusion_weights={k:list(v) for k,v in FUSIONS.items()}, grid_sha256=file_hash(GRID),
                sha256={name:file_hash(folder/name) for name in FILES})


def rows(folder, name):
    with (folder/(name+'.csv')).open(newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def check_sources():
    validate_plan()
    require(file_hash(GRID) == '173d7977add614d3e85077d0e8d2e169be549d2ad33f00e2fc4f359e7248d5b7', GRID)
    hashes = read(MANIFEST)['sha256']
    for name in ('audit/identities', 'audit/pairs', 'rq4/checkpoints', 'cases/validation-metrics'):
        path = 'results/blranker/'+name+'.csv'
        require(file_hash(ROOT/path) == hashes[path], path)


def check_training(data):
    keys, pairs, scale = supervision()
    require(len(keys) == 591 and pairs == 7092, 'Expected single-route supervision')
    existing = {(int(r['seed']), int(r['epoch'])):r for r in csv_rows('rq4/checkpoints.csv')
                if r['arm'] == 'E5'}
    expected = ((run, seed, e) for run, seed in product(RUNS, SEEDS)
                for e in range(1, 6 if run == DEFAULT else 4))
    history = {}
    for (run, seed, e), r in zip(expected, data, strict=True):
        point = POINTS[run]
        old = run == DEFAULT and seed in EXISTING and e <= 3
        base = original(seed) if old else run_folder(run, seed)
        path = base/f'epoch{e}'/'adapter.safetensors'
        require((r['run'], int(r['seed']), int(r['epoch'])) == (run, seed, e)
                and int(r['reused']) == int(old) and int(r['step']) == 148*e
                and (int(r['reports']), int(r['pairs']), int(r['pair_seed'])) == (591, 7092, 20261203)
                and close(r['scale'], scale) and close(r['lr'], point['lr']) and close(r['eta'], point['eta'])
                and int(r['rank']) == point['rank'] and int(r['alpha']) == 2*point['rank']
                and int(r['trainable']) == 143360*point['rank'] and 0 <= float(r['mean_loss']) < math.inf
                and r['order_sha256'] == train_order(keys, seed, e)
                and r['checkpoint'] == str(path.relative_to(ROOT))
                and r['supervision_sha256'] == PLAN['input_sha256']['artifacts/single/supervision/protocol.json']
                and all(len(r[k]) == 64 for k in ('sha256', 'protocol_sha256', 'losses_sha256')), path)
        if old:
            prior = existing[seed, e]
            require(all(prior[k] == r[k] for k in ('sha256', 'losses_sha256', 'mean_loss')), path)
        history[run, seed, e] = r
    require(len({r['sha256'] for r in history.values()}) == len(history) == 96, 'Duplicate checkpoint')
    return history


def load_inputs(folder):
    refs = [r for r in csv_rows('audit/identities.csv') if r['split'] == 'validation']
    base = [r for r in csv_rows('cases/validation-metrics.csv') if r['method'] == 'Full']
    positions = read(ROOT/'data/splits/protocol.json')['positions']['validation']
    require(len(positions) == 400, 'Wrong split')
    cases = []
    for pos, ref, old, item in zip(positions, refs, base, rows(folder, 'inputs'), strict=True):
        paths, p, owners = [json.loads(item[k]) for k in ('paths', 'prior', 'chunk_file')]
        require(pos == int(ref['position']) == int(item['position']) == int(old['position'])
                and int(item['dataset_row']) == pos-1 and ref['repository'] == item['repository']
                and old['input_sha256'] == item['input_sha256'] and 0 < len(paths) <= 50
                and len(set(paths)) == len(paths) == len(p) and all(0 <= v <= 1 for v in p)
                and set(owners) == set(range(len(paths))) and all(owners.count(i) <= 3 for i in set(owners)), pos)
        cases.append((pos, paths, p, owners, set(json.loads(ref['original_gold'])), old))
    return cases


def reconstruct(paths, prior, owners, chunks, joint, gold, fusion=FROZEN):
    """Keep retrieval order on Max ties and Max order on fusion ties. Only the head moves."""
    n = len(paths)
    require(0 < n <= 50 and len(prior) == n and len(joint) == min(10, n)
            and len(chunks) == len(owners) and set(owners) == set(range(n))
            and all(map(math.isfinite, chunks+joint+prior)), 'Bad evidence')
    z = [-math.inf]*n
    for owner, score in zip(owners, chunks, strict=True):
        z[owner] = max(z[owner], score)
    order = sorted(range(n), key=lambda i: -z[i])
    u = dict(zip(order[:10], joint, strict=True))
    beta, weight = FUSIONS[fusion]
    full = sorted(order[:10], key=lambda i: -((1-beta)*z[i]+beta*u[i]+weight*prior[i])) + order[10:]
    _, max_metrics = scores([i+1 for i in order], paths, gold)
    _, metrics = scores([i+1 for i in full], paths, gold)
    return {**{k:metrics[k] for k in FIELDS}, 'Max_MAP@10':max_metrics['MAP@10']}


def verify(folder=PUBLIC, *, statistics=False):
    check_sources()
    require(read(folder/'manifest.json') == manifest(folder), 'Sensitivity outputs changed')
    history = check_training(rows(folder, 'training'))
    inputs = load_inputs(folder)
    for fusion in FUSIONS:
        check_scores(folder, fusion, history, inputs, statistics=statistics)
    print('Verified 96 epochs and 16,800 predictions across 42 points, with 13 Holm comparisons per fusion.')


def check_scores(base, fusion, history, inputs, *, statistics=False):
    trials, values = {}, {}
    folder = base if fusion == FROZEN else base/fusion
    grid, = [r for r in rows(GRID.parent, GRID.stem)
             if (float(r['beta']), float(r['prior_weight'])) == FUSIONS[fusion]]
    with gzip.open(base/'scores.jsonl.gz', 'rt', encoding='utf-8') as raw:
        cases = rows(folder, 'sensitivity-cases')
        for (name, seed), run in zip(product(POINTS, SEEDS), rows(folder, 'sensitivity-seeds'), strict=True):
            params = POINTS[name]
            train = history[run_for(name), seed, params['epoch']]
            require((run['setting'], int(run['seed'])) == (name, seed)
                    and run['fusion'] == fusion and (int(run['n']), int(run['failed'])) == (400, 0)
                    and int(run['reused_prediction']) == int((name, seed) == (DEFAULT, EXISTING[0]))
                    and all(run[k] == train[k] for k in ('lr','rank','eta','epoch','alpha','mean_loss',
                                                          'trainable','checkpoint','sha256')), name)
            observed = []
            for pos, paths, prior, owners, gold, old in inputs:
                saved, case = json.loads(next(raw)), next(cases)
                require((saved['setting'], saved['seed'], saved['position']) ==
                        (case['setting'], int(case['seed']), int(case['position'])) == (name, seed, pos)
                        and int(case['dataset_row']) == pos-1, (name, seed, pos))
                m = reconstruct(paths, prior, owners, saved['chunks'], saved['joint'], gold, fusion)
                require(all(close(m[k], case[k]) for k in SCORES), (name, seed, pos))
                if fusion == FROZEN and (name, seed) == (DEFAULT, EXISTING[0]):
                    require(all(close(m[k], old[k]) for k in FIELDS), pos)
                observed.append(m)
            require(all(close(fmean(v[k] for v in observed), run[k]) for k in SCORES), (name, seed))
            if (name, seed) == (DEFAULT, EXISTING[0]):
                require(all(close(run[k], grid[k]) for k in FIELDS), 'Frozen validation grid mismatch')
            trials[name, seed] = run
            values[name, seed] = [v['MAP@10'] for v in observed]
        require(next(raw, None) is None and next(cases, None) is None, 'Extra validation rows')
    means = {}
    for (name, params), summary in zip(POINTS.items(), rows(folder, 'sensitivity'), strict=True):
        runs = [trials[name, s] for s in SEEDS]
        maps = [float(r['MAP@10']) for r in runs]
        means[name] = [fmean(v) for v in zip(*(values[name, s] for s in SEEDS), strict=True)]
        require(summary['fusion'] == fusion and name == summary['setting'] and all(close(summary[k], params[k]) for k in params)
                and all(summary[k] == runs[0][k] for k in ('alpha','trainable'))
                and all(close(summary[f'MAP_{s}'], r['MAP@10']) for s,r in zip(SEEDS, runs, strict=True))
                and all(close(summary[k], fmean(float(r[k]) for r in runs)) for k in (*SCORES, 'mean_loss'))
                and close(summary['MAP_first_two'], fmean(maps[:2])) and close(summary['MAP_sd'], stdev(maps))
                and close(summary['delta_pp'], 100*(fmean(maps)-fmean(means[DEFAULT]))), name)
    tests = list(rows(folder, 'sensitivity-paired'))
    require([(r['left'], r['right']) for r in tests] == [(name, DEFAULT) for name in POINTS if name != DEFAULT]
            and all(float(t['low_pp']) <= float(t['high_pp']) and int(t['n']) == 400 for t in tests),
            'Wrong paired family')
    verify_family(tests, means)
    if statistics:
        from hyrer.evaluation.statistics import inference
        repos = [r['repository'] for r in rows(base, 'inputs')]
        for t in tests:
            delta = [a-b for a,b in zip(means[t['left']], means[DEFAULT], strict=True)]
            result = inference(delta, repos, **PLAN['statistics'])
            lo, hi = result['ci95_project_stratified_bootstrap']
            require(close(100*lo, t['low_pp']) and close(100*hi, t['high_pp']) and
                    close(result['p_two_sided_paired_randomization'], t['p_raw']), t['left'])
        print('Recomputed intervals and randomization p-values for', fusion)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics', action='store_true', help='Resample all tests with NumPy')
    verify(statistics=parser.parse_args().statistics)
