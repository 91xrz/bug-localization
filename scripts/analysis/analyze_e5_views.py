"""Replay the incremental runs, verify SWE protocol and publish paired test tables."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from e5_supplement import (ROOT, METRICS, frozen, load_split, metrics, require, sha, save, summarize,
                           paired, write_csv, cases_table, SWEProtocol, sealed)
from prepare_e5_views import OUT
from score_e5_views import process
from bug_localization.bounded_c import stable_order, score_components
from evaluate_bounded_c_full_swe import exact_minmax_order

CONTRASTS = {
    'routes': [('AB+C', b) for b in ['A+C', 'B+C', 'A_filtered+C', 'AB']]
              + [('A+C', 'A'), ('B+C', 'B'), ('A_filtered+C', 'A_filtered'), ('B+C', 'A_filtered+C')],
    'blocks': [('C3', 'C1'), ('C3', 'C2'), ('C3_Max', 'C1_Max'), ('C3_Max', 'C2_Max')],
    'bounds': [('clip12', 'E5'), ('minmax', 'E5')],
    'depth': [('K20', 'K10'), ('K50', 'K10')],
}

BOUNDS = {
    'affine': ('common_affine', None), 'clip8': ('centered_clip', 8.),
    'tanh8': ('centered_tanh', 8.), 'minmax04': ('minmax', .4),
    'clip12': ('centered_clip', 12.), 'minmax': ('minmax', .5),
}


def publish(folder, name, rows, values, failures, pairs, details):
    folder.mkdir(parents=True, exist_ok=True)
    flags = {n: [np.asarray(failures[n])] for n in values}
    repos = [r['repository'] for r in rows]
    results = list(summarize(values, flags))
    write_csv(folder / (name + '.csv'), results)
    write_csv(folder / (name + '-paired.csv'), paired(values, pairs, repos))
    write_csv(folder / (name + '-cases.csv'), list(cases_table(rows, values, flags)))
    save(folder / (name + '-audit.json'), details)
    print(name, [(r['method'], round(r['MAP@10'], 6)) for r in results], flush=True)


def route_rankings(views, ranks, inp, ref):
    out = {'AB': inp['paths'], 'AB+C': ref['ranking']}
    for n, view in views.items():
        out[n[:-2]] = list(view['chunks'])
        out[n] = ranks[n]['ranking']
    return out


def analyze(stage, folder):
    manifest, rows, summary = frozen('test')
    counts, checksums = Counter(), {}
    records = defaultdict(list)
    if stage != 'depth':
        views_index = sealed(OUT / 'views.json')['files']
    for row in rows:
        key = f"{row['position']:04d}.json"
        if stage != 'depth':
            require(sha(OUT / 'views' / key) == views_index[key], 'Different view than prepared')
        result, views, ref = process(stage, row, manifest, summary)
        checksums[key] = sha(OUT / stage / key)
        for k, c in result['cost'].items():
            counts[k] += c['rows']
        ranks = result['ranks']
        if stage == 'routes':
            from run_current_abc import BUNDLE
            from prepare_shared_lora import read
            orders = route_rankings(views, ranks, read(BUNDLE / 'inputs' / key), ref)
        elif stage == 'blocks':
            orders = {}
            for n, r in dict(ranks, C3=ref).items():
                require(set(r['order']) == set(ref['order']) and set(r['ranking'][:10]) == set(r['order'][:10]),
                        'Wrong fixed pool')
                orders[n + '_Max'], orders[n] = r['order'], r['ranking']
        else:
            orders = {f'K{k}': ranks['C3'][f'K{k}'] for k in (10, 20, 50)}
            for k in (10, 20, 50):
                pred = orders[f'K{k}']
                require(set(pred[:k]) == set(ref['order'][:k]) and pred[k:] == ref['order'][k:],
                        'Incorrect depth')
                counts[f'joint_K{k}'] += len(pred[:k])
        for n, order in orders.items():
            status = 'ok' if n in ('A', 'A+C', 'A_filtered', 'A_filtered+C') else row['status']
            records[n].append(dict(row, status=status, ranking=order))
    swe = SWEProtocol()
    values, failed = {}, {}
    for n, reports in records.items():
        stats = swe.summarize('test', reports)
        values[n] = np.array([metrics(r, r['ranking']) for r in reports])
        failed[n] = [r['status'] == 'failed' for r in reports]
        if n in ('AB+C', 'C3', 'K10'):
            require(stats['metrics'] == summary['metrics'], 'E5 did not replay')
    if stage == 'routes':
        with (ROOT / 'docs/ab-test/ap.csv').open() as stream:
            for i, (r, source) in enumerate(zip(rows, csv.DictReader(stream), strict=True)):
                require(r['position'] == int(source['position']) and all(
                    abs(float(source[n])-values[n][i, 0]) < 1e-12 for n in ('A', 'A_filtered', 'B', 'AB')),
                    'Single-route recall changed')
    publish(folder, stage, rows, values, failed, CONTRASTS[stage],
            dict(scores=counts, cases=checksums, frozen=sha(ROOT / 'configs/baselines/current_abc.json')))


def bounded(args, name):
    order, z, u, p = args
    head = order[:10]
    raw = [[d[f] for f in head] for d in (z, u, p)]
    method = BOUNDS[name]
    idx = exact_minmax_order(*raw, method[1]) if method[0] == 'minmax' else stable_order(*raw, *method)
    totals = score_components(*raw, *method).sum(axis=1)
    require(np.all((0 <= totals) & (totals <= 1 + 1e-15)), 'Out of bounds')
    return [head[j] for j in idx] + order[10:], totals


def historical_bounds(folder):
    """Descriptive replay of all previously specified formulas, retaining the two primary contrasts."""
    results = []
    for split in ('validation', 'test'):
        rows, cases, _, _ = load_split(split)
        reference = np.array([metrics(r, ranking) for r, (_, ranking) in zip(rows, cases, strict=True)])
        for name in BOUNDS:
            values, span, changed = [], [], 0
            for row, (args, original) in zip(rows, cases, strict=True):
                ranked, scores = bounded(args, name)
                require(set(ranked[:10]) == set(original[:10]) and ranked[10:] == original[10:], 'Changed head')
                span.extend(scores)
                changed += int(ranked != original)
                values.append(metrics(row, ranked))
            scores = np.asarray(values)
            diff = scores-reference
            require(name != 'affine' or changed == 0, 'Affine transform not order-preserving')
            results.append(dict(split=split, method=name, n=len(rows), formula=BOUNDS[name][0],
                                parameter=BOUNDS[name][1], low=float(min(span)), high=float(max(span)),
                                changed=changed, delta_map=diff[:,0].mean(), top1_up=int(sum(diff[:,2] > 0)),
                                top1_down=int(sum(diff[:,2] < 0)), **dict(zip(METRICS, scores.mean(axis=0)))))
    folder.mkdir(parents=True, exist_ok=False)
    write_csv(folder/'bounds-history.csv', results)


def bounds(folder):
    rows, cases, _, _ = load_split('test')
    values = defaultdict(list)
    flags = [r['status'] == 'failed' for r in rows]
    counts, span = Counter(), defaultdict(list)
    for row, (args, default) in zip(rows, cases, strict=True):
        order, z, u, p = args
        vals = [[d[f] for f in order[:10]] for d in (z, u, p)]
        if order:
            clipped = sum(int(np.sum(np.abs(np.array(v) - np.median(v)) > 12)) for v in vals[:2])
            counts['clipped_reports'] += int(clipped > 0)
            counts['clipped_components'] += clipped
            for key, sig in zip(('Max', 'Joint', 'Prior'), vals, strict=True):
                span[key].extend(sig)
            span['E5'].extend(score_components(*vals, 'raw').sum(axis=1))
        values['E5'].append(metrics(row, default))
        for name in ('clip12', 'minmax'):
            ranked, totals = bounded(args, name)
            require(set(ranked[:10]) == set(default[:10]) and ranked[10:] == default[10:], 'Changed head')
            span[name].extend(totals)
            values[name].append(metrics(row, ranked))
            counts[name + '_changed'] += int(ranked != default)
    limits = {k: [float(min(v)), float(max(v))] for k, v in span.items()}
    publish(folder, 'bounds', rows, {k: np.asarray(m) for k, m in values.items()}, dict.fromkeys(values, flags),
            CONTRASTS['bounds'], dict(counts=counts, observed=limits))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=[*CONTRASTS, 'bounds-history'])
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.stage == 'bounds':
        bounds(args.output)
    elif args.stage == 'bounds-history':
        historical_bounds(args.output)
    else:
        analyze(args.stage, args.output)
