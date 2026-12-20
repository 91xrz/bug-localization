"""Audit the E5 OFAT trials and regenerate paired validation tables without selecting a test model."""
import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))

import train_e5_sensitivity as train
from train_e5_sensitivity import CFG, REF, base, checked, mixed, read, require, sha
from evaluate_shared_lora import predict
from evaluate_shared_mixed import verify_trial
from analyze_shared_lora import holm
from bug_localization.paired_statistics import inference
from bug_localization.shared_lora import exact_ap
from bug_localization.swe_protocol import FIELDS, SWEProtocol, score_ranking

DOC = ROOT / 'docs/e5-additional'
LOSSES = ('train_total', 'train_label', 'train_kd')
MAX_AP = 'Max_MAP@10'


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def paired(differences, repos, statistics):
    tests = {key: inference(values, repos, **statistics) for key, values in differences.items()}
    holm(list(tests.values()))
    return [dict(contrast=k, n=t['n'], delta=t['delta'], low=t['ci95_project_stratified_bootstrap'][0],
                 high=t['ci95_project_stratified_bootstrap'][1], p=t['p_two_sided_paired_randomization'],
                 holm=t['p_holm'], wins=t['wins'], ties=t['ties'], losses=t['losses'])
            for k, t in tests.items()]


def audit_train(dest, setting, seed, groups):
    epoch = setting['epoch']
    extending = epoch > 3
    last = 5 if extending else 3
    source = train.origin(seed)
    meta = read(dest / 'protocol.json')
    require(meta['protocol'] == sha(train.PROTOCOL) and meta['seed'] == seed
            and meta['setting'] == dict(setting, epoch=last)
            and meta['alpha'] == CFG['alpha_per_rank']*setting['rank']
            and meta['pairs'] == sha(base.OUT / 'data/pairs.json')
            and (setting['rank'] != REF['rank'] or meta['initial'] == read(source / 'protocol.json')['initial'])
            and meta['continued_from'] == (sha(source / 'resume.json') if extending else None)
            and read(dest / 'complete.json') == dict(protocol=sha(train.PROTOCOL), steps=148*last),
            'Incomplete or unpaired training')
    for e in range(4 if extending else 1, epoch+1):
        order = read(dest / f'order{e}.json')
        losses = read(dest / f'train{e}.json')
        require(len(order) == 592 and list(losses) == order == train.report_order(groups, seed, e),
                'Different training order')
        for total, label, kd in losses.values():
            require(all(math.isfinite(x) and x >= 0 for x in (total, label, kd))
                    and math.isclose(total, label+setting['eta']*kd, rel_tol=1e-6, abs_tol=1e-8),
                    'Inconsistent mixed objective')


def replay(name, setting, seed, dev, groups, grid):
    epoch = setting['epoch']
    dest = train.folder(name, setting, seed)
    path = dest / f'epoch{epoch}'
    hashes = {k: sha(path / filename) for k, filename in
              [('adapter', 'adapter.safetensors'), ('config', 'adapter_config.json'), ('summary', 'summary.json')]}
    adapter = read(path / 'adapter_config.json')
    params = read(dest / 'protocol.json')['trainable']
    require(adapter['rank'] == setting['rank'] and adapter['alpha'] == CFG['alpha_per_rank']*setting['rank']
            and adapter['protocol_sha256'] == sha(dest / 'protocol.json')
            and adapter['adapter_sha256'] == hashes['adapter'] and params == setting['rank']*143360,
            'Adapter or rank changed')
    if train.historical(setting):
        ref, = [s for s in grid if (s['lr'], s['eta'], s['epoch']) == (setting['lr'], setting['eta'], epoch)]
        trial = mixed.spec('E5', seed, ref['index'])
        pinned, = [r for r in ref['per_seed'] if r['seed'] == seed]
        require(verify_trial(trial) == dest and all(pinned[k] == v for k, v in hashes.items()),
                'Changed historical trial')
        ident = mixed.identity(trial, hashes['adapter'])
    else:
        audit_train(dest, setting, seed, groups)
        ident = train.identity(dest, hashes['adapter'])
    summary = read(path / 'summary.json')
    require(summary['identity'] == ident and summary['reports'] == summary['successful'] == 400
            and len(summary['checksums']) == 400, 'Incomplete development summary')
    # These are per-report values logged during the epoch, before the respective updates.
    loss_file = dest / f'train{epoch}.json'
    components = dict(zip(LOSSES, map(mean, zip(*read(loss_file).values(), strict=True)), strict=True))
    cases, records = [], []
    exact = Fraction()
    for row, rec, checksum in predict(path, dev, ident):
        require(checksum == summary['checksums'][str(row['position'])] and rec['status'] == 'ok',
                'Unpaired or changed validation prediction')
        metrics = score_ranking(rec['status'], rec['ranking'], row['gold'])
        exact += exact_ap(rec['ranking'], row['gold'])
        records.append(dict(**row, ranking=rec['ranking']))
        cases.append(dict(setting=name, seed=seed, position=row['position'], repository=row['repository'],
                          **metrics, **{MAX_AP:float(exact_ap(rec['order'], row['gold']))}))
    verified = SWEProtocol().summarize('validation', records)
    require(verified['metrics'] == summary['metrics'] and str(exact) == summary['ap_sum']
            and sum(c['Top1'] for c in cases) == summary['top1_hits'], 'Different raw-score replay')
    result = dict(setting=name, seed=seed, **setting, alpha=adapter['alpha'], trainable=params,
                  source='archived' if train.historical(setting) else 'new', n=len(cases),
                  **summary['metrics'], **{MAX_AP:mean(c[MAX_AP] for c in cases)}, **components,
                  **hashes, train_log=sha(loss_file))
    return result, cases


def report(out=None):
    scale = train.check()
    lock = checked(mixed.LOCK, CFG['selection_sha256'])
    grid = checked(mixed.OUT / 'analysis/validation/grid.json', lock['validation']['grid.json'])['E5']
    dev = read(base.OUT / 'data/validation.json')
    groups = [r['id'] for r in read(base.OUT / 'data/train.json') if r['positives']]
    all_cases, individual, averages, ap = [], [], [], {}
    for name, setting in train.settings():
        if out is None and not train.historical(setting) and not all(
                (train.folder(name, setting, s) / 'complete.json').exists() for s in CFG['seeds']):
            continue
        trials, observations = [], []
        for seed in CFG['seeds']:
            trial, cases = replay(name, setting, seed, dev, groups, grid)
            individual.append(trial)
            all_cases.extend(cases)
            trials.append(trial)
            observations.append([case['MAP@10'] for case in cases])
        ap[name] = list(map(mean, zip(*observations, strict=True)))
        scores = {k: mean(t[k] for t in trials) for k in (*FIELDS, MAX_AP, *LOSSES)}
        averages.append(dict(setting=name, **setting, alpha=trials[0]['alpha'], trainable=trials[0]['trainable'],
                             **{f"MAP_{t['seed']}": t['MAP@10'] for t in trials}, **scores,
                             delta=scores['MAP@10']-mean(ap['reference'])))
        print(name, round(scores['MAP@10'], 7), flush=True)
    if out is None:
        return
    require(len(averages) == 14 and len(individual) == 28 and len(all_cases) == 11200, 'Incomplete OFAT grid')
    contrasts = {name+'-reference': [x-y for x, y in zip(values, ap['reference'], strict=True)]
                 for name, values in ap.items() if name != 'reference'}
    stats = paired(contrasts, [r['repository'] for r in dev], CFG['statistics'])
    tables = {'sensitivity': averages, 'sensitivity-seeds': individual, 'sensitivity-paired': stats,
              'sensitivity-cases': all_cases}
    for name, records in tables.items():
        write_csv(out / f'{name}.csv', records)
    write_json(out / 'sensitivity-audit.json', dict(protocol=read(train.PROTOCOL), scale=scale,
               settings=len(averages), archived=sum(t['source']=='archived' for t in individual),
               predictions=len(all_cases), new=sum(t['source']=='new' for t in individual),
               validation=sha(base.OUT / 'data/validation.json'), pairs=sha(base.OUT / 'data/pairs.json'),
               teacher=sha(base.OUT / 'data/teacher_scores.json'),
               files={f'{n}.csv': sha(out / f'{n}.csv') for n in tables}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--progress', action='store_true', help='Replay only finished pairs, do not publish')
    parser.add_argument('--output', type=Path, default=DOC)
    options = parser.parse_args()
    report(None if options.progress else options.output)
