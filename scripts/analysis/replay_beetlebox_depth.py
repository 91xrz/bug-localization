"""Post-hoc depth replay; no model calls, coefficient changes, or source writes."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def metrics(order, gold):
    gold = set(gold)
    assert gold and len(order) == len(set(order))
    hits = [i for i, path in enumerate(order[:10], 1) if path in gold]
    return {
        'MAP@10': sum(j / i for j, i in enumerate(hits, 1)) / len(gold),
        'MRR@10': 1 / hits[0] if hits else 0.,
        'Top1': int(1 in hits),
        'Top5': int(any(i <= 5 for i in hits)),
        'Top10': int(bool(hits)),
        'Recall@10': len(hits) / len(gold),
        'Top50': int(bool(set(order[:50]) & gold)),
        'Recall@50': len(set(order[:50]) & gold) / len(gold),
    }


def orders(item, scores):
    if item['status'] != 'ok':
        return {str(k): [] for k in (10, 20, 50)}, [], []
    norms, ranks = [], []
    for values in (item['a'], item['b']):
        assert values and len({r['file_path'] for r in values}) == len(values)
        assert [r['rank'] for r in values] == list(range(1, len(values) + 1))
        hi, lo = values[0]['score'], values[min(49, len(values) - 1)]['score']
        norms.append({r['file_path']: 0. if hi == lo else min(1., max(0., (r['score'] - lo) / (hi - lo))) for r in values})
        ranks.append({r['file_path']: r['rank'] for r in values})
    pool = {r['file_path'] for values in (item['a'][:50], item['b'][:50]) for r in values}
    assert set(item['anchor']) == set(scores['max']) == set(scores['joint']) == pool
    assert all(math.isfinite(value) for name in ('max', 'joint') for value in scores[name].values())
    prior = {f: .5 * norms[0][f] + .5 * norms[1][f] + .5 * e for f, e in item['anchor'].items()}
    ab = sorted(prior, key=lambda f: (-prior[f], ranks[1][f], ranks[0][f], f))[:50]
    base = sorted(ab, key=lambda f: -scores['max'][f])
    score = {f: .75 * scores['max'][f] + .25 * scores['joint'][f] + 4 * prior[f] for f in base}
    result = {str(k): sorted(base[:k], key=lambda f: -score[f]) + base[k:] for k in (10, 20, 50)}
    assert all(set(v) == set(ab) for v in result.values())
    return result, ab, base


def summary(rows):
    if not rows:
        return {'n': 0}
    result = {'n': len(rows)}
    for depth in ('10', '20', '50'):
        values = [r['metrics'][depth] for r in rows]
        result[depth] = {key: sum(v[key] for v in values) / len(values) for key in values[0]}
        for key in ('Top1', 'Top10'):
            result[depth][f'{key}_corrected_vs_10'] = sum(r['metrics'][depth][key] and not r['metrics']['10'][key] for r in rows)
            result[depth][f'{key}_broken_vs_10'] = sum(r['metrics']['10'][key] and not r['metrics'][depth][key] for r in rows)
        result[depth]['MAP_delta_vs_10'] = sum(r['metrics'][depth]['MAP@10'] - r['metrics']['10']['MAP@10'] for r in rows) / len(rows)
    return result


def main(run, output):
    output.mkdir(parents=True, exist_ok=False)
    sources = [run / 'selection.json', run / 'protocol.json', run / 'analysis/per_report.json', run / 'analysis/summary.json']
    hashes = {str(path): digest(path) for path in sources}
    selection, protocol, saved, original_summary = map(read, sources)
    assert protocol['default_coefficients'] == [.5, .5, .25, 4]
    assert len(selection) == len(saved) == 500
    saved = {r['position']: r for r in saved}
    rows = []
    for meta in selection:
        archived = saved[meta['position']]
        for key in ('repository', 'issue_id', 'before_fix_sha', 'gold'):
            assert archived[key] == meta[key]
        loaded = []
        for name in ('inputs', 'scores'):
            path = run / name / f"{meta['position']:04d}.json"
            hashes[str(path)] = digest(path)
            assert hashes[str(path)] == path.with_suffix('.sha256').read_text().strip()
            loaded.append(read(path))
        item, scores = loaded
        assert item['status'] == scores['status'] == archived['status']
        ranked, ab, base = orders(item, scores)
        assert ab == archived['fixed']['AB']['ranking']
        assert base == archived['fixed']['Max_C']['ranking']
        assert ranked['10'] == archived['fixed']['ABC_default']['ranking']
        values = {depth: metrics(order, meta['gold']) for depth, order in ranked.items()}
        assert all(abs(value - archived['fixed']['ABC_default']['metrics'][key]) < 1e-12 for key, value in values['10'].items())
        row = {key: meta[key] for key in ('position', 'repository', 'issue_id', 'partition', 'language', 'gold')}
        row.update(status=item['status'], metrics=values, rankings=ranked,
                   in_ab50_but_not_max10=bool(set(ab) & set(meta['gold'])) and not bool(set(base[:10]) & set(meta['gold'])))
        rows.append(row)
    overall = summary(rows)
    for key, value in original_summary['fixed_all500']['ABC_default'].items():
        if key in overall['10']:
            assert abs(value - overall['10'][key]) < 1e-12
    eligible = [r for r in rows if r['in_ab50_but_not_max10']]
    assert len(eligible) == 48
    assert all(digest(Path(path)) == value for path, value in hashes.items())
    data = {
        'scope': 'Post-hoc descriptive replay on already-observed 500 reports; not independent validation or automatic replacement.',
        'fixed_coefficients': [.5, .5, .25, 4],
        'fixed_AB_top50': True,
        'depths': [10, 20, 50],
        'model_calls': 0,
        'replay_script_sha256': digest(Path(__file__)),
        'failed_reports_retained': sum(r['status'] != 'ok' for r in rows),
        'checks': {'original_rankings_reconstructed': 500, 'source_hashes_verified': len(hashes), 'source_files_unchanged': True},
        'overall': overall,
        '48_AB50_hits_outside_max10': summary(eligible),
        'project': {project: summary([r for r in rows if r['repository'] == project]) for project in sorted({r['repository'] for r in rows})},
        'partition': {part: summary([r for r in rows if r['partition'] == part]) for part in sorted({r['partition'] for r in rows})},
        'sources_sha256': hashes,
    }
    (output / 'summary.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    (output / 'per_report.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: data[key] for key in ('overall', '48_AB50_hits_outside_max10', 'partition', 'checks')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.run.resolve(), args.output.resolve())
