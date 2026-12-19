"""Recompute the native-batch SWE tables and measure drift against the incremental controls."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from e5_supplement import (SWEProtocol, checked, metrics, paired, read, require, sealed, sha, summarize,
                           write_csv)
from analyze_e5_views import CONTRASTS, publish
from e5_max_gate import PAIRS, gate_rankings
from check_e5_batches import AUDIT, select
from score_e5_native import NATIVE, OUT, STAGES, cases
from e5_generators import ARMS, DEFAULT, INPUTS
from evaluate_shared_lora import replay
import run_frozen_shared_lora as base


def capacity_source():
    index = checked(base.BUNDLE/'manifest.json', base.verify(full=False)['manifest_sha256'])
    identities = {arm: checked(base.BUNDLE/f'test/{arm}/summary.json', index[f'test/{arm}/summary.json'])['identity']
                  for arm in ('E0', 'E4')}
    return index, identities


def controls(row, inp, key, source):
    index, identities = source
    require(index[f'inputs/{key}'] == row['input_sha256'], 'Different capacity inputs')
    result = {}
    for arm, label in (('E0', '0.6B'), ('E4', '4B')):
        name = f'test/{arm}/cases/{key}'
        require(sha(base.BUNDLE/name) == index[name], 'Changed base run')
        rec = sealed(base.BUNDLE/name)
        replay(inp, rec, dict(**identities[arm], input=row['input_sha256'], reused_case=None))
        result[label] = rec
    return result


def timing(name, records):
    for role in ('max','joint','both'):
        if role != 'joint' and 'max' not in records[0]:
            continue
        phases = ('max','joint') if role == 'both' else (role,)
        elapsed = [sum(r[k]['seconds'] for k in phases) for r in records]
        yield dict(method=name, phase=role, successful=len(records), total_seconds=sum(elapsed),
                   mean_seconds=np.mean(elapsed), median_seconds=np.median(elapsed), p95_seconds=np.quantile(elapsed,.95),
                   scores=sum(r[k]['rows'] for r in records for k in phases),
                   tokens=sum(r[k]['tokens'] for r in records for k in phases),
                   process_peak_mib=max(r[k]['peak_mib'] for r in records for k in phases))


def matched_predictions(stage, key, old, current_hash):
    """Check that batch composition is the only intended change in the comparison."""
    path = NATIVE / stage / key
    require(sha(path) == current_hash, 'Native record changed during analysis')
    current = sealed(path)['identity']
    previous = old['identity']
    require(current['views'] == previous.get('views'), 'Different experimental evidence')
    if stage != 'generators':
        require(current['input'] == previous['input'], 'Different frozen input')
    if stage == 'capacity':
        require(current['model'] == previous['model'], 'Different 8B identity')
    else:
        require(current['frozen'] == previous.get('case', previous.get('frozen')), 'Different frozen scores')
    return current['model'], current['script']


def analyze(stage, out):
    rows, values, flags, costs = [], defaultdict(list), defaultdict(list), defaultdict(list)
    pairs = dict(CONTRASTS, capacity=[('4B', '0.6B'), ('8B', '4B'), ('8B', '0.6B'), ('E5', '0.6B'),
                                    ('E5', '4B'), ('E5', '8B')], generators=[(n, DEFAULT) for n in ARMS])[stage]
    source = capacity_source() if stage == 'capacity' else None
    checks, counts, sources = {}, Counter(), set()
    gate, diffs = defaultdict(list), defaultdict(Counter)
    sample = {r['position'] for r in select(SWEProtocol().reports('test'))}
    prior = OUT/'analysis'/stage
    hashes = read(prior/(stage+'-audit.json'))['cases']
    with (prior/(stage+'-cases.csv')).open() as stream:
        archived = {int(r['position']): r for r in csv.DictReader(stream)}
    for row, inp, ref, inputs, runs, checksum in cases(stage):
        rows.append(row)
        pos = row['position']
        key = f'{pos:04d}.json'
        checks[key] = checksum
        old = OUT/stage/key
        require(sha(old) == hashes[key], 'Different incremental run')
        old_record = sealed(old)
        sources.add(matched_predictions(stage, key, old_record, checksum))
        ranks = old_record['ranks']
        require(all(str(row[k]) == archived[pos][k] for k in ('dataset_row', 'repository', 'issue_id')),
                'Different incremental report')
        for name, pred in runs.items():
            if pos in sample:
                independent = sealed(AUDIT/name/key)
                fields = ('u', 'ranking') if stage == 'depth' else ('chunks', 'z', 'order', 'u', 'ranking')
                require(all(independent[k] == pred[k] for k in fields), f'Native score differs from audit {name} {key}')
            if pred['cost']:
                costs[name].append(pred['cost'])
            before = ranks['C3'][name] if stage == 'depth' else ranks[name]['ranking']
            after = pred['ranking']
            status = inputs[name]['status']
            require(len(after) == len(set(after)) and set(after) == set(before) == set(inputs[name]['paths']),
                    'Different file set')
            a, b = metrics(row, before, status), metrics(row, after, status)
            require(abs(a[0]-float(archived[pos][name+'_AP'])) < 1e-12 and
                    int(archived[pos][name+'_failed']) == int(status == 'failed'), 'Changed case or failure')
            diffs[name].update(changed_first=int(before[:1]!=after[:1]), changed_top10_order=int(before[:10]!=after[:10]),
                               changed_top10_set=int(set(before[:10])!=set(after[:10])), ap_changed=int(a[0]!=b[0]),
                               top1_up=int(b[2]>a[2]), top1_down=int(a[2]>b[2]))
            if stage == 'depth':
                base10 = metrics(row, ref['ranking'])[4]
                counts[name+'_hits_gained'] += int(b[4]>base10)
                counts[name+'_hits_lost'] += int(b[4]<base10)
        def add(n, order, status=row['status']):
            values[n].append(metrics(row, order, status))
            flags[n].append(status == 'failed')
        if stage == 'routes':
            add('AB', inp['paths'])
            add('AB+C', ref['ranking'])
            for name, arm in inputs.items():
                add(name[:-2], arm['paths'], arm['status'])
                add(name, runs[name]['ranking'], arm['status'])
        elif stage in ('blocks', 'capacity'):
            if stage == 'blocks':
                models = dict(runs, C3=ref)
            else:
                models = dict(controls(row, inp, key, source), **runs, E5=ref)
            for n, rec in models.items():
                add(n+'_Max', rec['order'])
                add(n, rec['ranking'])
        elif stage == 'depth':
            add('K10', ref['ranking'])
            counts['joint_K10'] += len(ref['u'])
            for n, rec in runs.items():
                add(n, rec['ranking'])
                counts['joint_'+n] += len(rec['u'])
            full = runs['K50']
            for name, order in gate_rankings(inp, ref, full['ranking'], full['u']).items():
                gate[name].append(metrics(row, order))
        else:
            data = sealed(INPUTS/key)
            for n in (DEFAULT, *ARMS):
                if n == DEFAULT:
                    b, ab, abc, status = inp['B'], inp['paths'], ref['ranking'], row['status']
                else:
                    b, ab, abc = data['views'][n]['B'], inputs[n]['paths'], runs[n]['ranking']
                    status = inputs[n]['status']
                for suffix, order in (('_B', b), ('_AB', ab), ('', abc)):
                    add(n+suffix, order, status)
    values = {k: np.asarray(v) for k, v in values.items()}
    require(len(rows) == len(archived) == len(checks) == 1294 and len(sample) == 24 and sample <= archived.keys(),
            'Unpaired native report list')
    require(len(sources) == 1, 'Multiple models or scoring scripts')
    model, script = sources.pop()
    for name, matrix in values.items():
        if name not in runs and not (name.endswith('_Max') and name[:-4] in runs):
            require(all(abs(float(archived[r['position']][name+'_AP'])-m[0]) < 1e-12
                        for r,m in zip(rows,matrix,strict=True)), f'Changed control: {name}')
    times = [row for name, data in costs.items() for row in timing(name, data)]
    for phase in ('max','joint'):
        counts[phase] = sum(r['scores'] for r in times if r['phase']==phase)
    publish(out, stage, rows, values, flags, pairs, dict(scores=counts, cases=checks, audit_reports=len(sample),
                                                       model=model, scorer=script,
                                                       incremental_audit=sha(prior/(stage+'-audit.json'))))
    write_csv(out/(stage+'-timing.csv'), times)
    sensitivity = []
    for n, diff in diffs.items():
        old = np.array([float(archived[r['position']][n+'_AP']) for r in rows])
        current = values[n][:,0]
        sensitivity.append(dict(method=n, n=len(rows), incremental=old.mean(), native=current.mean(),
                                delta=(current-old).mean(), **diff))
    write_csv(out/(stage+'-batch.csv'), sensitivity)
    if stage == 'depth':
        publish(out, 'gate', rows, {k: np.array(v) for k,v in gate.items()}, dict.fromkeys(gate, flags['K10']),
                PAIRS, dict(depth_audit=sha(out/'depth-audit.json')))
    if stage == 'generators':
        mask = ~np.any([flags[n] for n in (DEFAULT,*ARMS)], axis=0)
        common = {n: v[mask] for n,v in values.items()}
        write_csv(out/'generators-common.csv', list(summarize(
            common, {n: [np.zeros(mask.sum(), dtype=bool)] for n in values})))
        repos = [row['repository'] for row, ok in zip(rows, mask, strict=True) if ok]
        write_csv(out/'generators-common-paired.csv', paired(common, pairs, repos))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Specify a new path')
    analyze(args.stage, args.output)
