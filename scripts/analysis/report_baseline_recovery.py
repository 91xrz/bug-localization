"""Export verified corrections or replay the portable report from tracked tables only."""
import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from verify_baseline_recovery import (FIELDS, NAMES, ROOT, RUNS, TABLES, read, require, sha256_file,
                                      validate_ranking, write)
from bug_localization.paired_statistics import inference

OUT = ROOT / 'docs/baseline-recovery'
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id')
REFERENCE = dict(swe=ROOT / 'docs/e5-supplement/p0/external.csv', ghrb=ROOT / 'docs/e5-supplement/p2/ghrb.csv')
LOC = ROOT / 'docs/locagent/test-cases.csv'
EXTERNAL = ['BM25', 'RRL', 'CoSIL', 'Agentless', 'GenLoc', 'BLAgent']
SEED, REPS = 20261218, 20000


def table(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def csv_rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def original(dataset):
    """Join LocAgent to exactly the same reports as E5 and the other external methods."""
    rows = csv_rows(TABLES[dataset])
    columns = EXTERNAL + (['LocAgent'] if dataset == 'swe' else []) + ['E5']
    before = {r['method']: r for r in csv_rows(REFERENCE[dataset])
              if r['repository'] == 'all' and r.get('scope', 'all') == 'all'}
    if dataset == 'swe':
        loc = csv_rows(LOC)
        for r, other in zip(rows, loc, strict=True):
            require(all(r[key] == other[key] for key in IDENTITY), 'LocAgent misaligned')
            r.update(LocAgent_AP=other['MAP@10'], LocAgent_failed=str(int(other['status'] == 'failed')))
        before['LocAgent'] = {key: mean(float(r[key]) for r in loc) for key in FIELDS}
    require(len(rows) == len({r['position'] for r in rows}) == (1294 if dataset == 'swe' else 134),
            'Wrong report denominator')
    for name in columns:
        require(abs(mean(float(r[name + '_AP']) for r in rows) - float(before[name]['MAP@10'])) < 1e-12,
                'Reference AP changed for ' + name)
    keys = [*IDENTITY, *(name + suffix for name in columns for suffix in ('_AP', '_failed'))]
    return [{key: r[key] for key in keys} for r in rows], before, columns


def validate_patch(record, method):
    validate_ranking(record['ranking'], method, record['status'], recovered=True)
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
    for key in FIELDS:
        old = float(reference[name][key])
        new = old + sum(r['metrics'][key] for r in changes) / len(rows)
        result['before_' + key] = old
        result['after_' + key] = new
    require(abs(mean(float(r[name + '_AP']) for r in rows) - result['after_MAP@10']) < 1e-12, 'MAP differs')
    for key in ('calls', 'prompt_tokens', 'completion_tokens'):
        result[key] = sum(r[key] for r in changes)
    return result


def paired(dataset, rows, names):
    """Separate post-hoc families per dataset. Frozen P0/P2 analyses remain unchanged."""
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


def portable(changes):
    require({r['job'] for r in changes} == set(RUNS), 'Wrong set of recovered methods')
    summary, tests, projects, files = [], [], [], {}
    for dataset in ('swe', 'ghrb'):
        rows, before, columns = original(dataset)
        for job in RUNS:
            if job.startswith(dataset + '-'):
                selected = [r for r in changes if r['job'] == job]
                summary.append(apply(job, rows, before, selected))
                projects.extend(project_changes(job, rows, selected))
        files[dataset + '-cases.csv'] = table(rows)
        tests.extend(paired(dataset, rows, columns))
    files['summary.csv'] = table(summary)
    files['paired.csv'] = table(tests)
    files['failure-groups.csv'] = table(failure_groups(changes))
    files['projects.csv'] = table(projects)
    files['corrections.jsonl'] = ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                                         + '\n' for r in changes)
    return files, summary


def export(root, out):
    changes, receipts, assessments = [], {}, []
    for job in RUNS:
        path = root / 'assessment' / (job + '.json')
        review = read(path)
        require(job == review['job'] and review['manifest_sha256'] == sha256_file(root / job / 'manifest.json')
                and review['server_sha256'] == sha256_file(root / job / 'server.json'), 'Run identity changed')
        for row in review['rows']:
            if row['previous'] == 'failed':
                path_pred = root / job / 'cases' / f'{row["position"]:04d}' / 'prediction.json'
                pred = read(path_pred, row['prediction_sha256'])
                require(all(row[k] == v for k, v in pred['report'].items()) and row['status'] == pred['status']
                        and row['ranking'] == pred['ranking'], 'Different prediction')
                changes.append(dict(job=job, **row))
            else:
                require(row['previous'] == row['status'] == 'ok', 'Replaced historical success')
        assessments.append(review)
        receipts[job] = {k: v for k, v in review.items() if k.endswith('_sha256')}
        receipts[job].update(assessment_sha256=sha256_file(path),
                             model_sha256=read(root / job / 'server.json')['model_sha256'])
        if job.endswith('-agentless'):
            receipts[job]['source_replay'] = read(root / 'assessment' / (job + '-chunks.json'))
    files, summary = portable(changes)
    for row, review in zip(summary, assessments, strict=True):
        for stage in ('before', 'after'):
            require(row['n'] == review[stage]['n'] and row['failed_' + stage] == review[stage]['failed']
                    and all(abs(row[stage + '_' + k] - review[stage][k]) < 1e-12 for k in FIELDS),
                    'Public replay differs from full evaluation')
    out.mkdir(exist_ok=True, parents=True)
    for name, content in files.items():
        (out / name).write_text(content)
    sources = {str(p.relative_to(ROOT)): sha256_file(p) for p in [*TABLES.values(), *REFERENCE.values(), LOC]}
    write(out / 'verification.json', dict(
        status='passed', scope='post_hoc_failed_test_predictions', jobs=receipts, corrections=len(changes),
        paired_seed=SEED, repetitions=REPS, originals=sources,
        outputs={name: sha256_file(out / name) for name in files}))


def check(out):
    proof = read(out / 'verification.json')
    require(proof['status'] == 'passed' and set(proof['jobs']) == set(RUNS) and
            (proof['paired_seed'], proof['repetitions']) == (SEED, REPS), 'Incomplete receipt')
    for name, sha in proof['originals'].items():
        require(sha256_file(ROOT / name) == sha, 'Changed reference: ' + name)
    changes = [json.loads(line) for line in (out / 'corrections.jsonl').read_text().splitlines()]
    require(len(changes) == proof['corrections'], 'Correction count differs')
    files, summary = portable(changes)
    for name, content in files.items():
        require(proof['outputs'][name] == sha256_file(out / name) and content == (out / name).read_text(),
                'Portable replay mismatch for ' + name)
    for row in summary:
        print(row['dataset'], row['method'], 'failed', row['failed_before'], '->', row['failed_after'],
              f"MAP@10 {row['before_MAP@10']:.6f} -> {row['after_MAP@10']:.6f}")
    print(f"Verified {len(changes)} old failures, {sum(r['recovered'] for r in summary)} recovered.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=OUT, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build-from', type=Path, help='Directory with verified assessment files')
    mode.add_argument('--check', action='store_true', help='Only use the tracked CSV and JSON files')
    args = parser.parse_args()
    if args.build_from:
        export(args.build_from, args.output)
    check(args.output)
