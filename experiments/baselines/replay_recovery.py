"""Replay post-hoc baseline retries from public rankings and recorded hit ranks."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.evaluation.tables import METRICS, csv_text, read_csv

OUT = ROOT / 'results/rq1/recovery'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id')
RUNS = ('swe-locagent', 'swe-agentless', 'swe-rrl', 'swe-cosil', 'ghrb-agentless', 'ghrb-cosil', 'ghrb-rrl')
NAMES = dict(locagent='LocAgent', agentless='Agentless', rrl='RRL', cosil='CoSIL')
LIMITS = dict(locagent=10, rrl=10, agentless=6, cosil=5)
TABLES = dict(swe=ROOT / 'results/rq1/test-cases.csv', ghrb=ROOT / 'results/rq4/ghrb-cases.csv')
REFERENCE = dict(swe=ROOT / 'results/rq1/external.csv', ghrb=ROOT / 'results/rq4/ghrb.csv')
LOC = ROOT / 'results/rq1/locagent-test-cases.csv'
EXTERNAL = ['BM25', 'RRL', 'CoSIL', 'Agentless', 'GenLoc', 'BLAgent']
SEED, REPS = 20261218, 20000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(rows):
    return csv_text(rows, list(rows[0]))


def original(dataset):
    """Join LocAgent to exactly the same reports as E5 and the other external methods."""
    rows = read_csv(TABLES[dataset])
    columns = EXTERNAL + (['LocAgent'] if dataset == 'swe' else []) + ['E5']
    before = {r['method']: r for r in read_csv(REFERENCE[dataset])
              if r['repository'] == 'all' and r.get('scope', 'all') == 'all'}
    if dataset == 'swe':
        loc = read_csv(LOC)
        for r, other in zip(rows, loc, strict=True):
            require(all(r[key] == other[key] for key in IDENTITY), 'LocAgent misaligned')
            r.update(LocAgent_AP=other['MAP@10'], LocAgent_failed=str(int(other['status'] == 'failed')))
        before['LocAgent'] = {key: mean(float(r[key]) for r in loc) for key in METRICS}
    require(len(rows) == len({r['position'] for r in rows}) == (1294 if dataset == 'swe' else 134),
            'Wrong report denominator')
    for name in columns:
        require(abs(mean(float(r[name + '_AP']) for r in rows) - float(before[name]['MAP@10'])) < 1e-12,
                'Reference AP changed for ' + name)
    keys = [*IDENTITY, *(name + suffix for name in columns for suffix in ('_AP', '_failed'))]
    return [{key: r[key] for key in keys} for r in rows], before, columns


def validate_patch(record, method):
    ranked = record['ranking']
    require(isinstance(ranked, list) and len(ranked) <= LIMITS[method]
            and all(isinstance(p, str) and p and not Path(p).is_absolute() and '..' not in Path(p).parts
                    for p in ranked) and len(set(ranked)) == len(ranked), 'Invalid or duplicate file ranking')
    require(record['status'] == ('ok' if ranked else 'failed'), 'Unexpected completion status')
    hits, total = record['hit_ranks'], record['gold_count']
    require(record['previous'] == 'failed' and type(total) is int and total > 0 and len(hits) <= total
            and hits == sorted(set(hits)) and all(type(i) is int and 1 <= i <= min(10, len(record['ranking']))
                                                  for i in hits), 'Invalid hit evidence')
    first = hits[0] if hits else 0
    scores = {'MAP@10': sum(i / rank for i, rank in enumerate(hits, 1)) / total,
              'MRR@10': 1 / first if first else 0., 'Top1': int(first == 1),
              'Top5': int(0 < first <= 5), 'Top10': int(bool(hits)), 'Recall@10': len(hits) / total}
    require(record['metrics'] == scores, 'Correction metrics disagree with hit ranks')


def apply(job, rows, reference, changes):
    dataset, method = job.split('-')
    name = NAMES[method]
    expected = [r for r in rows if r[name + '_failed'] == '1']
    require(len(expected) == len(changes) and expected, 'Missing or extra corrections for ' + job)
    for row, record in zip(expected, changes, strict=True):
        require(record['job'] == job and all(row[k] == str(record[k]) for k in IDENTITY)
                and float(row[name + '_AP']) == 0, 'Changed report or replacement of a success')
        validate_patch(record, method)
        row[name + '_AP'] = str(record['metrics']['MAP@10'])
        row[name + '_failed'] = str(int(record['status'] == 'failed'))
    failed = sum(int(r[name + '_failed']) for r in rows)
    result = dict(dataset=dataset, method=name, n=len(rows), failed_before=len(expected),
                  recovered=len(expected) - failed, failed_after=failed)
    for key in ('Top1', 'Top5', 'Top10'):
        result['new_' + key] = sum(r['metrics'][key] for r in changes)
    for key in METRICS:
        old = float(reference[name][key])
        new = old + sum(r['metrics'][key] for r in changes) / len(rows)
        result['before_' + key] = old
        result['after_' + key] = new
    require(abs(mean(float(r[name + '_AP']) for r in rows) - result['after_MAP@10']) < 1e-12, 'MAP differs')
    for key in ('calls', 'prompt_tokens', 'completion_tokens'):
        result[key] = sum(r[key] for r in changes)
    return result


def paired(dataset, rows, names):
    """Use independent post-hoc Holm families for SWE and GHRB."""
    from hyrer.evaluation.statistics import inference
    repos = [r['repository'] for r in rows]
    tests = []
    for name in names:
        if name == 'E5':
            continue
        delta = [float(r['E5_AP']) - float(r[name + '_AP']) for r in rows]
        q = inference(delta, repos, seed=SEED, repetitions=REPS)
        low, high = q['ci95_project_stratified_bootstrap']
        tests.append(dict(dataset=dataset, method=name, n=len(rows),
                          MAP=mean(float(r[name + '_AP']) for r in rows),
                          E5_MAP=mean(float(r['E5_AP']) for r in rows),
                          E5_minus_method=q['delta'], ci95_low=low, ci95_high=high,
                          E5_wins=q['wins'], ties=q['ties'], E5_losses=q['losses'],
                          p=q['p_two_sided_paired_randomization']))
    previous = 0.
    for i, test in enumerate(sorted(tests, key=lambda t: t['p'])):
        previous = min(1., max(previous, test['p'] * (len(tests) - i)))
        test['p_holm'] = previous
    return tests


def failure_groups(changes):
    """One assignment per report and method, including mixed LocAgent failures."""
    groups = defaultdict(list)
    for change in changes:
        errors = change['original_error']
        if isinstance(errors, str):
            errors = [errors.split(':')[0]]
        groups[change['job'], ' + '.join(sorted(set(errors)))].append(change)
    result = []
    for (job, reason), records in sorted(groups.items()):
        result.append(dict(job=job, original_error=reason, reports=len(records),
                           recovered=sum(r['status'] == 'ok' for r in records),
                           new_Top1=sum(r['metrics']['Top1'] for r in records),
                           new_Top10=sum(r['metrics']['Top10'] for r in records),
                           MAP_on_old_failures=mean(r['metrics']['MAP@10'] for r in records),
                           calls=sum(r['calls'] for r in records)))
    return result


def project_changes(job, rows, changes):
    """Explain how many failed reports changed in each project, with its full denominator."""
    dataset, method = job.split('-')
    name = NAMES[method]
    for repo in sorted({r['repository'] for r in rows}):
        group = [r for r in rows if r['repository'] == repo]
        updated = [r for r in changes if r['repository'] == repo]
        positions = {str(r['position']) for r in updated}
        before = mean(float(r[name + '_AP']) if r['position'] not in positions else 0. for r in group)
        gain = sum(r['metrics']['MAP@10'] for r in updated)
        after = mean(float(r[name + '_AP']) for r in group)
        yield dict(dataset=dataset, method=name, repository=repo, n=len(group), failed_before=len(updated),
                   failed_after=sum(int(r[name + '_failed']) for r in group),
                   new_Top1=sum(r['metrics']['Top1'] for r in updated),
                   new_Top10=sum(r['metrics']['Top10'] for r in updated),
                   before_MAP=before, after_MAP=after, overall_MAP_gain=gain / len(rows))


def replay(changes, *, statistics=True):
    require({r['job'] for r in changes} == set(RUNS), 'Wrong set of recovered methods')
    summary, tests, projects, files = [], [], [], {}
    for dataset in ('swe', 'ghrb'):
        rows, before, columns = original(dataset)
        reports = (SWEProtocol().reports('test') if dataset == 'swe'
                   else read_json(ROOT / 'data/splits/ghrb.json')['samples'])
        for row, report in zip(rows, reports, strict=True):
            require(all(row[k] == str(report[k]) for k in IDENTITY), 'Changed fixed cohort')
        by_position = {r['position']: r for r in reports}
        for job in RUNS:
            if job.startswith(dataset + '-'):
                selected = [r for r in changes if r['job'] == job]
                for change in selected:
                    ref = by_position[change['position']]
                    require(all(change[k] == ref[k] for k in ('before_fix_sha', 'query_sha256')),
                            'Changed snapshot or query')
                summary.append(apply(job, rows, before, selected))
                projects.extend(project_changes(job, rows, selected))
        files[dataset + '-cases.csv'] = table(rows)
        if statistics:
            tests.extend(paired(dataset, rows, columns))
    files['summary.csv'] = table(summary)
    if statistics:
        files['paired.csv'] = table(tests)
    files['failure-groups.csv'] = table(failure_groups(changes))
    files['projects.csv'] = table(projects)
    files['corrections.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                                         + '\n' for r in changes)
    return files, summary


def check(*, statistics=True):
    proof = read_json(OUT / 'verification.json')
    require(proof['status'] == 'passed' and proof['scope'] == 'post_hoc_failed_test_predictions'
            and set(proof['jobs']) == set(RUNS)
            and (proof['paired_seed'], proof['repetitions']) == (SEED, REPS), 'Incomplete receipt')
    # Original audit hashes refer to research paths, including the CRLF LocAgent CSV.
    sources = read_json(ROOT / 'results/provenance.json')['files']
    for path in [*TABLES.values(), *REFERENCE.values(), LOC]:
        record = sources[str(path.relative_to(ROOT))]
        require(sha256_file(path) == record['sha256'] and
                record.get('source_sha256', record['sha256']) == proof['originals'][record['source_path']],
                'Changed reference: ' + path.name)
    for filename, expected in proof['outputs'].items():
        require(sha256_file(OUT / filename) == expected, 'Changed release file: ' + filename)
    changes = [json.loads(line) for line in (OUT / 'corrections.jsonl').read_text().splitlines()]
    require(len(changes) == proof['corrections'], 'Correction count differs')
    files, summary = replay(changes, statistics=statistics)
    for name, content in files.items():
        require(content == (OUT / name).read_text(), 'Portable replay mismatch for ' + name)
    return summary


if __name__ == '__main__':
    for row in check():
        print(row['dataset'], row['method'], 'failed', row['failed_before'], '->', row['failed_after'],
              f"MAP@10 {row['before_MAP@10']:.6f} -> {row['after_MAP@10']:.6f}")
