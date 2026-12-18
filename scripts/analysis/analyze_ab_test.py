"""Score a completed frozen SWE A/B replay and analyze Top50 complementarity."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from bug_localization.paired_statistics import inference
from bug_localization.rghr import test_role
from bug_localization.swe_protocol import CONFIG_SHA256, IDENTITY, SWEProtocol, score_ranking
from scripts.analysis.ab_complementarity import summarize
from scripts.analysis.sweep_current_ab import read, save, sha, write_table


def method_rows(cases, method, independent):
    """The original report and BM25 still have rankings when generation fails."""
    return [dict({k: case[k] for k in (*IDENTITY, 'query_sha256', 'gold')},
                 status='ok' if method in independent else case['status'], ranking=case['rankings'][method])
            for case in cases]


def score(swe, cases, method, independent):
    records = method_rows(cases, method, independent)
    summary = swe.summarize('test', records)
    aps, hits, recalls = [], [], []
    for r in records:
        aps.append(score_ranking(r['status'], r['ranking'], r['gold'])['MAP@10'])
        n = len(set(r['ranking'][:50]).intersection(r['gold']))
        hits.append(int(n > 0))
        recalls.append(n / len(set(r['gold'])))
    result = dict(method=method, n=len(cases), successful=summary['successful'], failed=summary['failed'],
                  **summary['metrics'])
    # L0 is only available through rank ten. Do not present it as a 50-file retrieval run.
    if method == 'L0':
        result.update(dict.fromkeys(('hits50', 'Hit@50', 'MeanRecall@50', 'short_success', 'files', 'pool_changed_vs_AB')))
    else:
        result.update(hits50=sum(hits), short_success=sum(len(r['ranking']) < 50 and r['status'] == 'ok'
                                                          for r in records),
                      files=sum(len(r['ranking']) for r in records),
                      pool_changed_vs_AB=sum(set(c['rankings'][method]) != set(c['rankings']['AB']) for c in cases),
                      **{'Hit@50': mean(hits), 'MeanRecall@50': mean(recalls)})
    return result, aps


def paired(aps, repos, plan):
    tests = {}
    for a, b in plan['contrasts']:
        delta = [x - y for x, y in zip(aps[a], aps[b], strict=True)]
        tests[f'{a}-{b}'] = inference(delta, repos, seed=plan['seed'], repetitions=plan['repetitions'])
    p = 'p_two_sided_paired_randomization'
    adjusted = 0.
    for i, test in enumerate(sorted(tests.values(), key=lambda t: t[p])):
        adjusted = max(adjusted, min(1., (len(tests) - i) * test[p]))
        test['p_holm'] = adjusted
    return tests


def load_replay(folder, swe):
    receipt = read(folder / 'replay.json')
    plan = read(folder / 'protocol.json', receipt['protocol.json'])
    if (plan['protocol_sha256'] != CONFIG_SHA256 or plan['split'] != 'test'
            or sha(folder / 'cases.jsonl') != receipt['cases.jsonl']):
        raise ValueError('Wrong protocol or changed rankings')
    with (folder / 'cases.jsonl').open() as f:
        cases = [json.loads(line) for line in f]
    for case, meta in zip(cases, swe.reports('test'), strict=True):
        if (any(case[k] != v for k, v in meta.items()) or set(case['rankings']) != set(plan['methods'])
                or case['status'] != ('failed' if case['position'] == 1274 else 'ok')):
            raise ValueError(f"Unexpected result at {meta['position']}")
    return cases, plan


def run(folder, output):
    swe = SWEProtocol()
    cases, plan = load_replay(folder, swe)
    scores, aps = [], {}
    for method in plan['methods']:
        result, aps[method] = score(swe, cases, method, plan['independent'])
        scores.append(result)
    tests = paired(aps, [c['repository'] for c in cases], plan)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'scores.csv', scores)
    write_table(output / 'ap.csv', [dict(position=c['position'], repository=c['repository'], issue_id=c['issue_id'],
                                        B_status=c['status'], **{m: values[i] for m, values in aps.items()})
                                    for i, c in enumerate(cases)])
    save(output / 'inference.json', tests)
    write_table(output / 'paired.csv', [
        dict(contrast=k, delta=v['delta'], lower=v['ci95_project_stratified_bootstrap'][0],
             upper=v['ci95_project_stratified_bootstrap'][1], wins=v['wins'], ties=v['ties'], losses=v['losses'],
             p=v['p_two_sided_paired_randomization'], p_holm=v['p_holm']) for k, v in tests.items()])
    summaries = {}
    for branch in ('H0', 'B', 'matched'):
        summaries[branch], rows = summarize(cases, branch)
        write_table(output / f'cases_{branch}.csv', [
            {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in r.items()} for r in rows])
    save(output / 'complementarity.json', summaries)
    write_table(output / 'pools.csv', [dict(branch=b, pool=name, **v)
                                      for b, s in summaries.items() for name, v in s['pools'].items()])
    save(output / 'checksums.json', dict(replay_sha256=sha(folder / 'replay.json'), script_sha256=sha(Path(__file__)),
         complementarity_sha256=sha(Path(__file__).with_name('ab_complementarity.py')),
         test_path_labels=sum(test_role(p) for c in cases for p in c['gold']),
         files={p.name: sha(p) for p in sorted(output.iterdir())}))
    print(f"Scored {len(cases)} reports and {len(scores)} methods in {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.replay, args.output)
