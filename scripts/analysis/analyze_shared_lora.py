"""Replay all official scores and compute the prespecified paired MAP comparisons."""
import csv
from io import StringIO
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'src')]
from bug_localization.paired_statistics import inference
from bug_localization.swe_protocol import score_ranking, SWEProtocol
from bug_localization.shared_lora import exact_ap
from prepare_shared_lora import OUT, CFG, read, save, checked, require, sha
from run_shared_lora import verify_lock, test_identity, LOCK, KD_LOCK
from evaluate_shared_lora import case_path, replay
from rghr_rerank import sealed


def holm(records):
    ordered = sorted(records, key=lambda r: r['p_two_sided_paired_randomization'])
    previous = 0.
    for i, r in enumerate(ordered):
        previous = min(1., max(previous, (len(records) - i) * r['p_two_sided_paired_randomization']))
        r['p_holm'] = previous


def contrasts(samples):
    result = {}
    for a, b in CFG['contrasts']:
        delta = [row[a+'_MAP@10'] - row[b+'_MAP@10'] for row in samples]
        stats = inference(delta, [r['repository'] for r in samples],
                          seed=CFG['statistics']['seed'], repetitions=CFG['statistics']['repetitions'])
        stats['top1_fixed'] = sum(r[a+'_Top1'] > r[b+'_Top1'] for r in samples)
        stats['top1_lost'] = sum(r[a+'_Top1'] < r[b+'_Top1'] for r in samples)
        result[a+'-'+b] = stats
    holm(list(result.values()))
    return result


def audit():
    lock = verify_lock()
    kd = sealed(KD_LOCK)
    inventory = read(OUT / 'test_inputs_locked.json')
    require(inventory['lock'] == sha(LOCK), 'Test inventory not bound to selected models')
    rows = checked(OUT / 'data/test.json', inventory['inputs'])
    arms = list(CFG['arms'])
    identities = {a: test_identity(a, lock) for a in arms}
    summaries = {a: read(OUT / 'test' / a / 'summary.json') for a in arms}
    details, full = [], {arm: [] for arm in arms}
    for row in rows:
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        case = {k: row[k] for k in ('position', 'dataset_row', 'repository', 'issue_id', 'status')}
        orders = {}
        for arm in ('E0', 'E1', 'E3', 'E2', 'E4'):
            path = case_path(OUT / 'test' / arm, row)
            rec = sealed(path)
            summary = summaries[arm]
            require(summary['identity'] == identities[arm] and
                    sha(path) == summary['checksums'][str(row['position'])], 'Changed official predictions')
            reused = arm == 'E2'
            expected = dict(**identities[arm], input=row['input_sha256'],
                            reused_case=summaries['E3']['checksums'][str(row['position'])] if reused else None)
            final = replay(inp, rec, expected, orders.get('E3') if reused else None)
            orders[arm] = rec
            scores = score_ranking(rec['status'], final, row['gold'])
            require(abs(float(exact_ap(final, row['gold'])) - scores['MAP@10']) < 1e-12,
                    'AP replay disagreement')
            case.update({arm+'_'+k: v for k, v in scores.items()})
            full[arm].append(dict(**row, ranking=final))
        for name in ('Top10', 'Recall@10'):
            require(case['E2_'+name] == case['E3_'+name], 'Shared Max metric changed')
        details.append(case)
    swe = SWEProtocol()
    for arm in arms:
        result = swe.summarize('test', full[arm])
        require(all(summaries[arm][k] == v for k, v in result.items()), 'Metric replay mismatch')
        require(len(summaries[arm]['checksums']) == result['reports'], 'Incomplete denominator')
    results = {a: {k: v for k, v in summaries[a].items() if k != 'checksums'} for a in arms}
    return details, dict(protocol=lock['protocol'], selection=sha(LOCK), seed=lock['seed'], kd=kd['selected'],
                         label=lock['selected'], cases=len(details), predictions=len(details)*len(arms),
                         results=results, comparisons=contrasts(details))


def table(path, rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode()
    if path.exists():
        require(path.read_bytes() == raw, f'Changed table {path}')
    else:
        path.write_bytes(raw)


def main():
    details, result = audit()
    folder = OUT / 'analysis'
    save(folder / 'comparison.json', result)
    table(folder / 'cases.csv', details)
    table(folder / 'selection.csv', [
        dict(role=t['role'], seed=t['seed'], lr=t['learning_rate'], epoch=t['epoch'],
             selected=int(t == result[t['role']]), **t['metrics'])
        for path in (KD_LOCK, LOCK) for t in sealed(path)['trials']])
    table(folder / 'scores.csv', [dict(arm=arm, **r['metrics'], **r['cost'])
                                 for arm, r in result['results'].items()])
    table(folder / 'paired.csv', [dict(contrast=k, delta=v['delta'],
            lo=v['ci95_project_stratified_bootstrap'][0], hi=v['ci95_project_stratified_bootstrap'][1],
            p=v['p_two_sided_paired_randomization'], holm=v['p_holm'], wins=v['wins'], ties=v['ties'],
            losses=v['losses'], top1_fixed=v['top1_fixed'], top1_lost=v['top1_lost'])
            for k, v in result['comparisons'].items()])
    for name in ('scores.csv', 'paired.csv'):
        print((folder / name).read_text())


if __name__ == '__main__':
    main()
