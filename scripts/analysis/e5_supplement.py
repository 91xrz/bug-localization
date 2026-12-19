"""Reproduce E5 component, sensitivity, external and cost tables from authenticated runs."""
import argparse
import ast
from datetime import datetime
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from run_current_abc import BUNDLE, MODEL, registration, verify
from prepare_frozen_abc import STUDY
from prepare_shared_lora import checked, read, require, save, sha
from evaluate_shared_lora import replay
from rghr_rerank import sealed
from bug_localization.paired_statistics import inference
from bug_localization.swe_protocol import SWEProtocol, FIELDS, score_ranking
from sweep_current_c import GRID, BASE, METRICS, evaluate, table, write_csv

SEED, REPS = 20261218, 20000
EXTERNAL = {
    'BM25': ['recall_full/20261118_swe2294_v2/L0'],
    'RRL': ['rrl/full2294-20261119'],
    'CoSIL': ['igsil/full2294-20261118'],
    'Agentless': ['agentless/20261209_gpu_v2/full2294'],
    'GenLoc': [f'genloc/20261209_full_swe/seed{s}' for s in (42, 43)],
    'BLAgent': ['blagent/recovery-20261118/dual-v4/full2294'],
}
# All controls retain the Max gate. (0,4) restores unit Max weight.
COMPONENTS = {'Max': (1, 0, 0), 'Joint': (0, 1, 0), 'Prior': (0, 0, 1),
              'Max+Prior': (1, 0, 4), 'Max+Joint': (.75, .25, 0),
              'Joint+Prior': (0, .25, 4), 'E5': (.75, .25, 4)}
CHECKS = {'default': BASE, 'E3_grid': (.55, 3), 'E3_beta': (.55, 4), 'E3_lambda': (.25, 3)}


def frozen(split):
    cfg = registration()
    manifest = verify(cfg)
    name = f'data/{split}.json'
    rows = checked(BUNDLE / name, manifest[name])
    name = f'predictions/{split}/summary.json'
    summary = checked(BUNDLE / name, manifest[name])
    identity = summary['identity']
    require(identity['method'] == 'E5' and identity['seed'] == cfg['C']['seed']
            and identity['max'] == identity['joint'] == cfg['C']['adapter_sha256']
            and identity['split'] == split, 'Wrong adapter or split')
    return manifest, rows, summary


def read_case(manifest, summary, row):
    key = f"{row['position']:04d}.json"
    inp = checked(BUNDLE / 'inputs' / key, row['input_sha256'])
    require(manifest['inputs/' + key] == row['input_sha256'] and all(inp[k] == row[k] for k in
            ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256')), key)
    name = f"predictions/{summary['split']}/cases/{key}"
    require(sha(BUNDLE / name) == manifest[name] == summary['checksums'][str(row['position'])], key)
    rec = sealed(BUNDLE / name)
    replay(inp, rec, dict(**summary['identity'], input=row['input_sha256'], reused_case=None))
    return inp, rec


def load_split(split):
    manifest, rows, summary = frozen(split)
    cases, costs = [], []
    swe = SWEProtocol()
    for row, meta in zip(rows, swe.reports(split), strict=True):
        require(all(row[k] == v for k, v in meta.items()), 'Misordered frozen records')
        inp, rec = read_case(manifest, summary, row)
        cases.append(((rec['order'], rec['z'], rec['u'], inp['prior']), rec['ranking']))
        if rec['cost']:
            costs.append(rec['cost'])
    check = swe.summarize(split, [dict(r, ranking=order) for r, (_, order) in zip(rows, cases, strict=True)])
    require(all(summary[k] == v for k, v in check.items()) and len(costs) == check['successful'],
            'Frozen ranking or scoring count changed')
    return rows, cases, costs, summary


def paired(methods, pairs, repos):
    tests = []
    for left, right in pairs:
        delta = methods[left] - methods[right]
        q = inference(delta[:, 0], repos, repetitions=REPS, seed=SEED)
        low, high = q['ci95_project_stratified_bootstrap']
        tests.append(dict(left=left, right=right, n=len(repos), delta=q['delta'], low=low, high=high,
                          p=q['p_two_sided_paired_randomization'], wins=q['wins'], ties=q['ties'],
                          losses=q['losses'], macro_delta=q['macro_project_delta'],
                          top1_up=int((delta[:, 2] > 0).sum()), top1_down=int((delta[:, 2] < 0).sum())))
    adj = 0.
    for i, t in enumerate(sorted(tests, key=lambda x: x['p'])):
        adj = max(adj, min(1., (len(tests)-i) * t['p']))
        t['holm'] = adj
    return tests


def metrics(row, ranking, status=None):
    scores = score_ranking(status or row['status'], ranking, row['gold'])
    return [scores[k] for k in METRICS]


def component_order(args, weights):
    order, z, u, p = args
    a, b, c = weights
    return sorted(order[:10], key=lambda f: -(a*z[f] + b*u[f] + c*p[f])) + order[10:]


def components(rows, cases):
    results = {}
    for name, weights in COMPONENTS.items():
        rankings = [component_order(args, weights) for args, _ in cases]
        if name == 'E5':
            require(rankings == [original for _, original in cases], 'Different default fusion')
        results[name] = np.array([metrics(r, o) for r, o in zip(rows, rankings, strict=True)])
        require(np.array_equal(results[name][:, 4:], results['Max'][:, 4:]), 'Changed Max head')
    return results


def summarize(values, failures, repos=None):
    groups = {'all': np.arange(len(next(iter(values.values()))))}
    if repos is not None:
        groups = {r: np.flatnonzero(np.array(repos) == r) for r in sorted(set(repos))}
    for repo, idx in groups.items():
        for name, matrix in values.items():
            require(len(matrix) == len(failures[name][0]) and np.isfinite(matrix).all(), name)
            yield dict(repository=repo, method=name, n=len(idx),
                       failed_by_seed='/'.join(str(int(np.sum(f[idx]))) for f in failures[name]),
                       **dict(zip(METRICS, matrix[idx].mean(axis=0))))


def external(rows, sources):
    protocol = SWEProtocol()
    methods, failures = {}, {}
    for name, folders in EXTERNAL.items():
        seeds, flags = [], []
        for folder in folders:
            path = ROOT / 'results' / folder / 'samples.json'
            sources[str(path.relative_to(ROOT))] = sha(path)
            full = read(path)
            result = protocol.summarize('test', full)
            index = {r['dataset_row']: r for r in full}
            selected = [index[r['dataset_row']] for r in rows]
            flags.append(np.array([r['status'] == 'failed' for r in selected]))
            m = np.array([[r['metrics'][FIELDS[k]] if r['status'] == 'ok' else 0. for k in METRICS]
                          for r in selected])
            np.testing.assert_allclose(m.mean(axis=0), [result['metrics'][k] for k in METRICS], atol=1e-12)
            seeds.append(m)
        methods[name], failures[name] = np.mean(seeds, axis=0), flags
    return methods, failures


def cost_table(split, costs, summary):
    for stages in (['max'], ['joint'], ['max', 'joint']):
        elapsed = [sum(c[v]['seconds'] for v in stages) for c in costs]
        if len(stages) == 2:
            require(sum(elapsed) == summary['cost']['total_seconds'], 'C timing mismatch')
        yield dict(split=split, stage='+'.join(stages), reports=len(costs),
                   scores=sum(c[v]['rows'] for c in costs for v in stages),
                   tokens=sum(c[v]['tokens'] for c in costs for v in stages),
                   mean_seconds=np.mean(elapsed), median_seconds=np.median(elapsed),
                   p95_seconds=np.quantile(elapsed, .95), total_seconds=sum(elapsed),
                   process_peak_mib=max(c[v]['peak_mib'] for c in costs for v in stages))


def trial_epochs(seed, grid, sources):
    log = STUDY / f'logs/train_E5_{seed}_grid{grid}.log'
    trial = STUDY / f'trials/E5/seed{seed}_grid{grid}'
    protocol = read(trial / 'protocol.json')
    require((protocol['arm'], protocol['seed'], protocol['index']) == ('E5', seed, grid)
            and protocol['protocol'] == sha(STUDY/'protocol.json') == read(MODEL/'training.json')['protocol']
            and read(trial/'complete.json') == dict(steps=444, protocol=protocol['protocol']),
            'Incomplete trial or different training setup')
    sources[str(log.relative_to(ROOT))] = sha(log)
    lines = log.read_text().splitlines()
    training = [ast.literal_eval(x[x.index('{'):]) for x in lines
                if x.startswith(f'E5 {seed} {grid} ') and "'processed': 592," in x]
    # The generic shared forward path logs "E3". Match epoch, E5 checkpoint and development metrics.
    validation = [float(x.split()[-1]) for x in lines if re.fullmatch(r'E3 epoch[123] 0 400 / 400 seconds [\d.]+', x)]
    require(len(training) == len(validation) == 3, 'Missing or restarted training log')
    epochs, prev = [], 0.
    for i, (t, v) in enumerate(zip(training, validation, strict=True), 1):
        summary = read(trial / f'epoch{i}/summary.json')
        ident = summary['identity']
        require(t['epoch'] == i and t['steps'] == i*148 and ident['method'] == 'E5'
                and (ident['seed'], ident['index'], ident['protocol']) == (seed, grid, protocol['protocol'])
                and ident['max'] == ident['joint'] == sha(trial/f'epoch{i}/adapter.safetensors')
                and v >= summary['cost']['total_seconds'] - .01 and t['seconds'] > prev,
                'Unmatched development or training log')
        epochs.append(dict(epoch=i, end_step=t['steps'], train_including_overhead_s=t['seconds']-prev,
                           development_s=v, development_map=summary['metrics']['MAP@10']))
        prev = t['seconds'] + v
    return epochs, protocol


def training_cost(sources):
    epochs, _ = trial_epochs(20261203, 0, sources)
    require(sha(STUDY / 'trials/E5/seed20261203_grid0/epoch3/adapter.safetensors') == sha(MODEL / 'adapter.safetensors'),
            'Training trial does not match frozen weights')
    ctl = STUDY / 'logs/controller.log'
    sources[str(ctl.relative_to(ROOT))] = sha(ctl)
    events = [x.split() for x in ctl.read_text().splitlines() if 'test_E5_20261203_shard' in x]
    require(len(events) == 8 and len({e[2] for e in events}) == 4, 'Wrong test shards')
    times = [datetime.fromisoformat(e[0]) for e in events]
    return dict(epochs=epochs, adapter_bytes=(MODEL/'adapter.safetensors').stat().st_size,
                trainable=read(MODEL/'training.json')['trainable'],
                train_including_overhead_s=sum(r['train_including_overhead_s'] for r in epochs),
                development_s=sum(r['development_s'] for r in epochs),
                through_final_validation_s=sum(r['train_including_overhead_s']+r['development_s'] for r in epochs),
                test_shard_span_s=(max(times)-min(times)).total_seconds())


def inference_shards():
    """Recover the original scheduler assignments, never pool worker spans as latency."""
    manifest, rows, summary = frozen('test')
    require(summary == read(STUDY/'test/E5/seed20261203/summary.json')
            and list(summary['checksums']) == [str(r['position']) for r in rows], 'Different E5 worker order')
    controller = STUDY/'logs/controller.log'
    events = [line.split() for line in controller.read_text().splitlines()]
    for i in range(4):
        task = f'test_E5_20261203_shard{i}'
        log = STUDY/'logs'/(task + '.log')
        start, end = [event for event in events if len(event) == 4 and event[2] == task]
        require(start[1] == 'start' and end[1] == 'done' and start[3] == end[3], 'Inconsistent GPU assignment')
        duration = (datetime.fromisoformat(end[0]) - datetime.fromisoformat(start[0])).total_seconds()
        selected = rows[i::4]
        n = len(selected)
        prefix = f"E3 seed20261203 {i} {n} / {n} seconds "
        elapsed, = [float(line[len(prefix):]) for line in log.read_text().splitlines() if line.startswith(prefix)]
        costs = [read_case(manifest, summary, row)[1]['cost'] for row in selected]
        costs = [c for c in costs if c]
        times = [c['max']['seconds'] + c['joint']['seconds'] for c in costs]
        require(sum(times) <= elapsed + .01 and elapsed <= duration + .01, 'Scoring outside worker interval')
        yield dict(shard=i, gpu=int(start[3]), reports=n, successful=len(costs), start=start[0], end=end[0],
                   allocated_seconds=duration, worker_seconds=elapsed, scoring_seconds=sum(times),
                   mean_seconds=np.mean(times), median_seconds=np.median(times), p95_seconds=np.quantile(times, .95),
                   tokens=sum(c[k]['tokens'] for c in costs for k in ('max', 'joint')),
                   log_sha256=sha(log), controller_sha256=sha(controller))


def training_search(out):
    rows = []
    for seed in (20261203, 20261204):
        for grid in (0, 1):
            sources = {}
            epochs, cfg = trial_epochs(seed, grid, sources)
            for epoch in epochs:
                rows.append(dict(seed=seed, grid=grid, lr=cfg['lr'], eta=cfg['eta'], **epoch,
                                 log_sha256=next(iter(sources.values())), protocol_sha256=cfg['protocol']))
    shards = list(inference_shards())
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/'training-search.csv', rows)
    write_csv(out/'inference-shards.csv', shards)


def cases_table(rows, values, failures):
    for i, row in enumerate(rows):
        record = {k: row[k] for k in ('position', 'dataset_row', 'repository', 'issue_id')}
        for method, matrix in values.items():
            record[method + '_AP'] = matrix[i, 0]
            record[method + '_failed'] = '/'.join(str(int(f[i])) for f in failures[method])
        yield record


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    sources = {'results/frozen_baselines/' + BUNDLE.name + '/manifest.json': registration()['manifest_sha256']}
    costs = []
    for split in ('validation', 'test'):
        rows, cases, timing, summary = load_split(split)
        methods = components(rows, cases)
        flags = [np.array([r['status'] == 'failed' for r in rows])]
        repos = [r['repository'] for r in rows]
        failures = dict.fromkeys(methods, flags)
        write_csv(out / f'{split}-components.csv', list(summarize(methods, failures)))
        write_csv(out / f'{split}-components-paired.csv',
                  paired(methods, [('E5', n) for n in methods if n != 'E5'], repos))
        grid = GRID if split == 'validation' else list(CHECKS.values())
        values, sums = evaluate(rows, cases, grid)
        write_csv(out / f'{split}-weights.csv', table(values, sums, CHECKS))
        checks = {name: values[pair][:, :6] for name, pair in CHECKS.items()}
        write_csv(out / f'{split}-weights-paired.csv',
                  paired(checks, [(name, 'default') for name in CHECKS if name != 'default'], repos))
        costs.extend(cost_table(split, timing, summary))
        print('Replayed', split, summary['metrics'], flush=True)
    ext, failed = external(rows, sources)
    failed['E5'] = flags
    ext['E5'] = methods['E5']
    write_csv(out / 'external.csv', list(summarize(ext, failed)))
    write_csv(out / 'external-paired.csv', paired(ext, [('E5', k) for k in EXTERNAL], repos))
    write_csv(out / 'projects.csv', list(summarize(ext, failed, repos)))
    write_csv(out / 'test-cases.csv', list(cases_table(rows, methods | ext, failures | failed)))
    write_csv(out / 'inference.csv', costs)
    save(out / 'training.json', training_cost(sources))
    save(out / 'protocol.json', dict(baseline=BUNDLE.name, seed=SEED, repetitions=REPS,
                                    components=COMPONENTS, fixed_weight_checks=CHECKS, sources=sources,
                                    families='Separate Holm families for MAP per split and per table',
                                    files={p.name: sha(p) for p in sorted(out.iterdir())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-search', action='store_true', help='Audit E5 training trials and inference shards')
    args = parser.parse_args()
    if args.training_search:
        training_search(args.output)
    else:
        run(args.output)
