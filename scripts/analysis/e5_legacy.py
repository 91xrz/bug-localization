"""Project audited historical B0 capacity and bounding runs onto the SWE split manifest."""
import argparse
from pathlib import Path
import numpy as np

from e5_supplement import (ROOT, SWEProtocol, METRICS, metrics, read, require, save, sha,
                           summarize, write_csv, cases_table)

BOUNDED = ROOT / 'results/bounded_c_full_swe/20261202_v1'
CAPACITY = ROOT / 'results/reranker_capacity/20261202_full2294'


def run(out):
    bounded = BOUNDED / 'per_report.json'
    capacity = CAPACITY / 'analysis/per_report.json'
    checks = [BOUNDED / 'verification.json', CAPACITY / 'analysis/independent_audit.json']
    for path in checks:
        check = read(path)
        require(check['status'] == 'passed' and check['reports'] == 2294, 'Missing full audit')
    swe = SWEProtocol()
    a, b = read(bounded), read(capacity)
    require(len(a) == len(b) == 2294, 'Wrong archived denominator')
    table = []
    out.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'validation', 'test'):
        rows = swe.reports(split)
        left = [a[r['dataset_row']] for r in rows]
        right = [b[r['dataset_row']] for r in rows]
        for meta, x, y in zip(rows, left, right, strict=True):
            require(all(y[k] == v for k, v in meta.items()) and
                    all(x[k] == v for k, v in meta.items() if k != 'query_sha256')
                    and x['status'] == y['status'], 'Misaligned history')
        values = {}
        for k in ('AB', 'Max', 'raw', 'clip12', 'minmax_eta05'):
            runs = [dict(r, ranking=r['methods'][k]['ranking']) for r in left]
            swe.summarize(split, runs)
            values[k] = np.array([metrics(r, r['ranking']) for r in runs])
        for k in ('AB', '4B_Max', '4B_C', '8B_Max', '8B_C'):
            scores = np.array([[r['metrics'][k][s] for s in METRICS] for r in right])
            if k == 'AB':
                np.testing.assert_allclose(scores, values['AB'], rtol=0, atol=1e-12)
            else:
                values[k] = scores
        failures = dict.fromkeys(values, [np.array([r['status'] == 'failed' for r in left])])
        table.extend(dict(split=split, **r) for r in summarize(values, failures))
        if split == 'test':
            write_csv(out / 'test-cases.csv', list(cases_table(rows, values, failures)))
    write_csv(out / 'scores.csv', table)
    save(out / 'sources.json', {str(p.relative_to(ROOT)): sha(p) for p in [bounded, capacity, *checks]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
