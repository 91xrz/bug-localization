"""Replay the unadapted S3 teacher and build Table 7 alongside the frozen RQ3 outputs."""
import argparse
import json
from math import isfinite
from statistics import fmean

from .public import ROOT, close, file_hash, read, require, scores
from .rq3_verify import OUT, manifest, matches, rank, rows
from .s2_verify import original


def replay_teacher():
    # Only rebuilding from the sealed chunk scores needs the inference environment.
    from .infer import PRED
    from .rq3_records import evaluate, load, source_rankings
    from .rq3_stats import signed_rows
    from .tables import csv_file

    job, = [r for r in signed_rows('results/blranker/audit/jobs.csv') if r['name'] == 'S3-test-4B']
    receipt = PRED / 'S3/test/4B/complete.json'
    require(ROOT / job['receipt'] == receipt and file_hash(receipt) == job['receipt_sha256'], receipt)
    records = load('teacher', rebuild=True)
    metrics = evaluate(records, source_rankings(records))
    cases = []
    for i, record in enumerate(records):
        model = record['models']['4B']
        # Keep z in retrieval order so ties can be resolved without a saved Max ranking.
        z = [value for _, value in sorted(zip(model['order'], model['z'], strict=True))]
        cases.append(dict(
            position=record['position'], dataset_row=record['dataset_row'], input_sha256=record['input_sha256'],
            prediction_sha256=model['source'], z_in_A_order=z, u_in_Max_order=model['u'],
            Max_AP=metrics['Max-4B']['MAP@10'][i], Full_AP=metrics['4B']['MAP@10'][i]))
    csv_file(OUT / 'teacher-cases.csv', cases)


def teacher_scores(refs, gold, published):
    """Recalculate both rankings from public scores and the original repair labels."""
    source = zip(refs, rows('cached-orders'), rows('joint-scores'), rows('teacher-cases'), strict=True)
    for ref, pool, prior, teacher in source:
        pos = int(ref['position'])
        matches(teacher, ref)
        for other in (pool, prior):
            matches(teacher, other, ('position', 'dataset_row', 'input_sha256'))
        paths = json.loads(pool['A'])
        z, u = json.loads(teacher['z_in_A_order']), json.loads(teacher['u_in_Max_order'])
        require(len(z) == len(paths) and len(u) == min(10, len(z)) and all(map(isfinite, z + u)), pos)
        order = sorted(range(1, len(z) + 1), key=lambda i: -z[i-1])
        # joint-scores.csv indexes the priors by E5's Max order, not the teacher's.
        p = dict(zip(json.loads(prior['A_indices']), json.loads(prior['p']), strict=True))
        full = rank(order, [z[i-1] for i in order], u, [p[i] for i in order], (.75, .25, 4), 10)
        _, mx = scores(order, paths, gold[pos])
        _, fx = scores(full, paths, gold[pos])
        require(close(mx['MAP@10'], teacher['Max_AP']) and close(fx['MAP@10'], teacher['Full_AP'])
                and all(close(x, y) for x, y in zip(fx.values(), published[pos], strict=True)), pos)
        yield mx['MAP@10'], fx['MAP@10']


def table7():
    require(read(OUT / 'manifest.json') == manifest(), 'Changed RQ3 source tables')
    refs, gold, groups = original()
    maximum, fused = zip(*teacher_scores(refs, gold, groups['4B']), strict=True)
    teacher = fmean(fused)
    yield {'method': '4B', 'n': len(gold), 'Max_MAP@10': fmean(maximum), 'Full_MAP@10': teacher, 'gap_pp': ''}
    students = {r['method']: r for r in rows('max-full')}
    for name in ('0.6B', 'E1-mean', 'E3-mean', 'E5-mean'):
        row = students[name]
        require(int(row['n']) == len(gold), name)
        full = float(row['Full_MAP@10'])
        yield {'method': name, 'n': len(gold), 'Max_MAP@10': float(row['Max_MAP@10']),
               'Full_MAP@10': full, 'gap_pp': 100 * (teacher - full)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify the table with the standard library')
    args = parser.parse_args()
    if not args.check:
        from .tables import csv_file
        replay_teacher()
    result = list(table7())
    if not args.check:
        csv_file(OUT / 'table7.csv', result)
    for expected, actual in zip(result, rows('table7'), strict=True):
        require({k: str(v) for k, v in expected.items()} == actual, expected['method'])
        print(expected['method'], expected['n'], f"{expected['Max_MAP@10']:.3%}", f"{expected['Full_MAP@10']:.3%}")
