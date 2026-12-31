"""Publish six paired rankings and replay them using only the branch's frozen test identities."""
import argparse
import csv
from io import StringIO
from itertools import combinations
import json
from statistics import fmean

import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import FIELDS, SWEProtocol, score_ranking
from hyrer.evaluation.statistics import inference
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from hyrer.single.common import atomic, check, save, sha
from hyrer.single.paired import OPTIONS, holm

from . import BASE, MODELS, PARTS, PUBLIC

POLICIES = ('keep', 'exclude')
ARMS = tuple(f'{m}_{p}' for m in MODELS for p in POLICIES)
METRICS = (*FIELDS, 'Top50', 'Recall@50')


def labels():
    with (ROOT/'results/blranker/audit/identities.csv').open() as stream:
        refs = [r for r in csv.DictReader(stream) if r['split'] == 'test']
    for ref, row in zip(refs, SWEProtocol()._rows('test'), strict=True):
        check(all(ref[k] == str(v) for k, v in row.items()), row['dataset_row'])
        gold = json.loads(ref['original_gold'])
        check(sha(json.dumps(gold).encode()) == row['labels_sha256'], row['dataset_row'])
        yield dict(row, gold=gold, snapshot_sha256=ref['snapshot_sha256'])


def export():
    from hyrer.single.retrieve import identity
    from .corpus import frozen_rows

    refs = frozen_rows()
    rows = [dict(dataset_row=r['dataset_row'], source=len(r['files']), tests=len(r['excluded'])) for r in refs]
    provenance = dict(corpus={part: read_json(BASE/part/'complete.json') for part in PARTS},
                      clipped_reports=sum(r['truncated'] for r in read_json(BASE/'queries.json.gz')),
                      encoders={}, statistics=OPTIONS)
    for model in MODELS:
        result = read_json(BASE/model/'rankings.json.gz')
        check(result['model'] == model and digest(result['rows']) == result['checksum'], model)
        entry = dict(reference_checks=result['reference_checks'])
        for part in ('queries', *PARTS):
            path = BASE/model/part/'complete.json'
            check(sha256_file(path) == result['inputs'][part], path)
            meta = read_json(path)
            entry.setdefault('identity', meta['identity'])
            check(entry['identity'] == meta['identity'], path)
            entry[part] = dict(inputs=meta['inputs'], count=meta['count'],
                               matrices=digest([s['sha256'] for s in meta['shards']]))
            if model == 'qwen':
                entry[part].update(reused=meta['reused'], fresh=meta['fresh'])
            else:
                entry[part].update(prefix=meta['prefix'], max_tokens=max(s['max_tokens'] for s in meta['shards']),
                                   over512=sum(s['over512'] for s in meta['shards']))
        provenance['encoders'][model] = entry
        for out, ref, item in zip(rows, refs, result['rows'], strict=True):
            check(item['identity'] == identity(ref), ref['dataset_row'])
            check(set(item['exclude']) <= ref['files'].keys() and
                  set(item['keep']).difference(ref['files']) <= set(ref['excluded']), ref['dataset_row'])
            for policy in POLICIES:
                out[f'{model}_{policy}'] = item[policy]
    provenance['rankings_sha256'] = digest(rows)
    save(PUBLIC/'rankings.json.gz', rows)
    atomic(PUBLIC/'provenance.json', (json.dumps(provenance, indent=2)+'\n').encode())


def validate(row):
    for model in MODELS:
        keep, exclude = (row[f'{model}_{p}'] for p in POLICIES)
        check(len(keep) == len(set(keep)) == min(50, row['source'] + row['tests']), model)
        check(len(exclude) == len(set(exclude)) == min(50, row['source']), model)
        survivors = [p for p in keep if not test_role(p)]
        check(len(keep) - len(survivors) <= row['tests'], model)
        check(not any(map(test_role, exclude)) and survivors == exclude[:len(survivors)], model)


def measure(paths, gold):
    metrics = score_ranking('ok', paths, gold)
    targets = set(gold)
    hits = [i for i, path in enumerate(paths, 1) if path in targets]
    metrics.update(Top50=int(bool(hits)), **{'Recall@50': len(hits)/len(targets)})
    return metrics, hits


def comparisons(ap, projects):
    # Pair each report with itself. Include differences in the filter benefit in the same family.
    tests = []

    def contrast(scope, left, right, delta):
        result = inference(delta, projects, **OPTIONS)
        low, high = result['ci95_project_stratified_bootstrap']
        tests.append(dict(scope=scope, left=left, right=right, n=result['n'],
                          delta_pp=100*result['delta'], low_pp=100*low, high_pp=100*high,
                          wins=result['wins'], ties=result['ties'], losses=result['losses'],
                          p_raw=result['p_two_sided_paired_randomization']))

    gains = {}
    for model in MODELS:
        gains[model] = ap[model+'_exclude'] - ap[model+'_keep']
        contrast('filter', model+'_exclude', model+'_keep', gains[model])
    for a, b in combinations(reversed(MODELS), 2):
        for policy in POLICIES:
            left, right = a+'_'+policy, b+'_'+policy
            contrast(policy, left, right, ap[left]-ap[right])
        contrast('filter_gain', a, b, gains[a]-gains[b])
    return holm(tests, 'embedding_test_files')


def tables(rows, refs):
    projects = [r['repository'] for r in refs]
    cases, scores = [], {arm: [] for arm in ARMS}
    for row, ref in zip(rows, refs, strict=True):
        check(row['dataset_row'] == ref['dataset_row'], ref['dataset_row'])
        validate(row)
        case = dict(position=ref['position'], dataset_row=ref['dataset_row'], repository=ref['repository'],
                    issue_id=ref['issue_id'], labels=len(set(ref['gold'])),
                    source_files=row['source'], test_files=row['tests'])
        for arm in ARMS:
            paths = row[arm]
            metrics, hits = measure(paths, ref['gold'])
            tests = [i for i, path in enumerate(paths, 1) if test_role(path)]
            metrics.update(first_is_test=int(1 in tests), tests_in_10=sum(i <= 10 for i in tests))
            scores[arm].append(metrics)
            case[arm+'_AP'] = metrics['MAP@10']
            case[arm+'_hits'] = json.dumps(hits)
            if arm.endswith('_keep'):
                case[arm+'_test_ranks'] = json.dumps(tests)
        cases.append(case)

    def summary(group):
        subset = [i for i, name in enumerate(projects) if group == 'all' or group == name]
        for arm in ARMS:
            data = [scores[arm][i] for i in subset]
            yield dict(model=arm.rsplit('_', 1)[0], test_files=arm.rsplit('_', 1)[1],
                       repository=group, n=len(data), failed=0,
                       **{key: fmean(r[key] for r in data) for key in METRICS},
                       top1_hits=sum(r['Top1'] for r in data),
                       first_is_test=sum(r['first_is_test'] for r in data),
                       mean_tests_in_10=fmean(r['tests_in_10'] for r in data))

    ap = {arm: np.array([r['MAP@10'] for r in scores[arm]]) for arm in ARMS}
    return {'cases': cases, 'summary': list(summary('all')),
            'projects': [s for project in sorted(set(projects)) for s in summary(project)],
            'paired': comparisons(ap, projects)}


def replay(verify):
    rows = read_json(PUBLIC/'rankings.json.gz')
    meta = read_json(PUBLIC/'provenance.json')
    check(meta['rankings_sha256'] == digest(rows) and meta['statistics'] == OPTIONS, 'Provenance')
    for part in ('queries', *PARTS):
        inputs = [meta['encoders'][m][part] for m in MODELS]
        expected = len(rows) if part == 'queries' else meta['corpus'][part]['count']
        check({item['count'] for item in inputs} == {expected} and
              len({item['inputs'] for item in inputs}) == 1, part)
        if part != 'queries':
            check(inputs[0]['inputs'] == meta['corpus'][part]['texts'] and
                  meta['corpus'][part]['files'] == sum(r[part] for r in rows), part)
    refs = list(labels())
    with (ROOT/'results/blranker/audit/filtering-reports.csv').open() as stream:
        audit = (r for r in csv.DictReader(stream) if r['split'] == 'test')
        for row, ref, counts in zip(rows, refs, audit, strict=True):
            check(counts['snapshot_sha256'] == ref['snapshot_sha256'] and
                  int(counts['position']) == ref['position'] and
                  (row['source'], row['tests']) == (int(counts['files']), int(counts['excluded'])),
                  ref['dataset_row'])
    outputs = tables(rows, refs)
    for name, data in outputs.items():
        stream = StringIO(newline='')
        writer = csv.DictWriter(stream, list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
        path = PUBLIC/f'{name}.csv'
        blob = stream.getvalue().encode()
        if verify:
            check(path.read_bytes() == blob, path)
        else:
            atomic(path, blob)
    for row in outputs['summary']:
        print(row['model'], row['test_files'], row['n'], row['MAP@10'], row['top1_hits'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Replay only the versioned inputs, without models')
    args = parser.parse_args()
    if not args.check:
        export()
    replay(args.check)
