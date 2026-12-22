"""Compare archived predictions, wider inference, and prefix-preserving depth controls."""
import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from statistics import mean
import sys

import audit_locagent_ghrb as java
from report_baseline_recovery import IDENTITY, csv_rows, original, table
from verify_baseline_recovery import FIELDS, ROOT, digest, read, require, score_ranking, sha256_file
from bug_localization.external_top10 import K, agentless_vote
from bug_localization.paired_statistics import inference

OUT = ROOT / 'docs/external-top10'
METHODS = ['BM25', 'RRL', 'CoSIL', 'Agentless', 'GenLoc', 'BLAgent', 'LocAgent', 'BLRanker', 'E5']
BASES = ['BLRanker', 'E5']
RERUN = ['CoSIL', 'Agentless']
VIEWS = ['original', 'recovered', 'expanded', 'distinct10', 'own10', 'native10', 'equal10', 'bm25_tail']
VOTES = ['vote10_original', 'vote10', 'append_vote10']
NAMES = {'swe': 1294, 'ghrb': 134}


def variants(dataset):
    for name in METHODS:
        if name == 'GenLoc':
            for seed in (['42', '43'] if dataset == 'swe' else ['42']):
                yield name, seed, name + seed
        else:
            yield name, ('20261203' if name in BASES else '42' if name != 'BM25' else ''), name


def append_paths(rank, candidates):
    """No standalone fallback on failed or empty reports. Never reorder an existing hit."""
    if not rank:
        return rank
    return list(dict.fromkeys(rank + candidates))[:K]


def predictions(folder, method, dataset, row, checksum):
    path = folder / method.lower() / dataset / f'{row["position"]:04d}' / 'prediction.json'
    data = read(path, checksum)
    require(data['method'] == method.lower() and data['report'] == {
        k: row[k] for k in (*IDENTITY, 'before_fix_sha', 'query_sha256')
    } and data['status'] in ('ok', 'failed'), f'Wrong prediction {path}')
    ranked = None
    provenance = {}
    if data['status'] == 'ok':
        require(data['candidates_sha256'] == row['candidates_sha256'], 'Different candidate inventory')
        if method == 'Agentless':
            ranked = agentless_vote(data['initial'], row['retrieval'])
            provenance['retrieval'] = row['retrieval'][:K]
        else:
            ranked = data['ranking']
            provenance['reflected'] = data['reflected']
            require(ranked == append_paths(data['reflected'], data['initial']), 'Changed reflection order')
        provenance['initial'] = data['initial']
        provenance['page_sizes'] = data['page_sizes']
        require(ranked and len(set(ranked)) == len(ranked) <= K, 'Invalid Top-10 output')
    return dict(dataset=dataset, position=row['position'], method=method, status=data['status'],
                ranking=ranked or [], calls=len(data['calls']), prompt_tokens=data['prompt_tokens'],
                completion_tokens=data['completion_tokens'], prediction_sha256=checksum, **provenance)


def generate(folder, java_records):
    sys.path.insert(0, str(ROOT / 'scripts/experiments'))
    import run_external_top10 as runner
    # Replay with the server offline. Incomplete sets and unexpected requests cannot be scored.
    receipts = {}
    for method in RERUN:
        for stage in ('', 'continue'):
            runner.execute(argparse.Namespace(output=folder, replay=True, limit=None), method.lower(),
                           complete_lists=bool(stage))
            receipts[method, stage] = read(folder / stage / method.lower() / 'complete.json')
    cases, fresh = [], []
    for dataset, n in NAMES.items():
        saved = read(folder / 'saved' / (dataset + '.json'))
        require(saved['sha256'] == digest(saved['rows']) and len(saved['rows']) == n, 'Saved data changed')
        for row in saved['rows']:
            pos = row['position']
            targets = set(row['gold'])
            if dataset == 'ghrb':
                loc = java_records[pos]
                require(all(loc['report'][k] == row[k] for k in (*IDENTITY, 'before_fix_sha', 'query_sha256'))
                        and loc['gold_count'] == len(targets) and loc['candidates_sha256'] == row['candidates_sha256'],
                        'LocAgent Java input differs from the other methods')
                for stage in java.STAGES:
                    require(loc['hits'][stage] == [i for i, p in enumerate(loc[stage] or [], 1) if p in targets],
                            'New Java hits disagree with the original labels')
                row['original']['LocAgent'] = loc['original']
                row['retries']['LocAgent'] = loc['recovered']
                row['tails']['LocAgent'] = loc['ranking'] or []
            for name, seed, key in variants(dataset):
                old = row['original'][key]
                recovered = row['retries'].get(key, old)
                expanded = distinct = recovered
                extra = row['tails'].get(key, [])
                if dataset == 'ghrb' and name == 'LocAgent':
                    distinct = loc['continued']
                if name in RERUN:
                    trace = f'{dataset}/{pos:04d}'
                    change = predictions(folder, name, dataset, row, receipts[name, ''][trace])
                    expanded = change['ranking'] if change['status'] == 'ok' else None
                    checksum = receipts[name, 'continue'][trace]
                    done = read(folder / 'continue' / name.lower() / trace / 'prediction.json', checksum)
                    distinct = done.get('ranking')
                    require((done['status'] == 'failed' and distinct is None) or
                            (done['status'] == 'ok' and done['head'] == expanded
                             and len(set(distinct)) == len(distinct) == K and distinct[:len(expanded)] == expanded),
                            'Continuation changed the original order or did not reach ten distinct files')
                    extra = distinct or expanded or []
                    change.update(continued=distinct, continuation_sha256=checksum, extra_calls=len(done['calls']),
                                  extra_prompt_tokens=done['prompt_tokens'],
                                  extra_completion_tokens=done['completion_tokens'])
                    change['gold_count'] = len(targets)
                    change['hits'] = [i for i, p in enumerate(change['ranking'], 1) if p in targets]
                    change['continued_hits'] = [i for i, p in enumerate(distinct or [], 1) if p in targets]
                    fresh.append(change)
                own = append_paths(recovered, extra)
                bm25 = row['original']['BM25']
                native = distinct if name in RERUN else own
                rankings = dict(original=old, recovered=recovered, expanded=expanded, distinct10=distinct, own10=own,
                                native10=native, equal10=append_paths(native, bm25),
                                bm25_tail=append_paths(recovered, bm25))
                if name == 'Agentless':
                    counted = agentless_vote(row['model'], row['retrieval'])
                    rankings.update(vote10_original=counted if old is not None else None, vote10=counted,
                                    append_vote10=append_paths(recovered, counted))
                item = dict(dataset=dataset, **{field: row[field] for field in IDENTITY}, method=name, seed=seed,
                            gold_count=len(targets))
                for view in VIEWS + VOTES:
                    order = rankings.get(view)
                    if view not in rankings:
                        item[view + '_len'] = item[view + '_hits'] = ''
                        continue
                    item[view + '_len'] = -1 if order is None else min(len(order), K)
                    hits = [i for i, p in enumerate((order or [])[:K], 1) if p in targets]
                    item[view + '_hits'] = ' '.join(map(str, hits))
                    metric = score(item[view + '_len'], hits, len(targets))
                    check = score_ranking('ok' if order is not None else 'failed', order or [], row['gold'])
                    require(all(metric[k] == check[k] for k in FIELDS), 'Metric implementation mismatch')
                cases.append(item)
    return table(cases), ''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n' for r in fresh)


def score(length, hits, gold):
    require(-1 <= length <= K and gold > 0 and hits == sorted(set(hits)) and len(hits) <= gold
            and all(1 <= h <= length for h in hits), 'Inconsistent depth, hit ranks or repair count')
    values = {}
    for k in (3, 5, 10):
        head = [h for h in hits if h <= k]
        values[f'MAP@{k}'] = sum(i/rank for i, rank in enumerate(head, 1)) / gold
        values[f'MRR@{k}'] = 1/head[0] if head else 0.
        values[f'Top{k}'] = float(bool(head))
        values[f'Recall@{k}'] = len(head) / gold
    return dict(failed=int(length < 0), empty=int(length == 0), mean_files=max(length, 0),
                full10=int(length == 10), Top1=int(1 in hits), **values)


def paired(dataset, view, left, right, differences, repos):
    t = inference(differences, repos, seed=20261218, repetitions=20000)
    low, high = t['ci95_project_stratified_bootstrap']
    return dict(dataset=dataset, view=view, left=left, right=right, n=len(repos),
                delta_MAP10=t['delta'], ci_low=low, ci_high=high, wins=t['wins'], ties=t['ties'],
                losses=t['losses'], p=t['p_two_sided_paired_randomization'])


def holm(family):
    previous = 0.
    for i, item in enumerate(sorted(family, key=lambda r: r['p'])):
        previous = min(1., max(previous, item['p'] * (len(family) - i)))
        item['p_holm'] = previous
    return family


def matched_depth(cases_csv):
    """Charge neither method for ranks its counterpart never returned, on paired nonempty cases."""
    cases = defaultdict(dict)
    for r in csv.DictReader(StringIO(cases_csv)):
        cases[r['dataset'], r['position']][r['method'], r['seed']] = r
    pairs = defaultdict(list)
    for (dataset, _), runs in cases.items():
        for base in BASES:
            own = runs[base, '20261203']
            for view in ('original', 'recovered', 'expanded', 'distinct10', 'native10'):
                for (name, seed), other in runs.items():
                    if name in BASES:
                        continue
                    key = dataset, view, base, name, seed
                    depth = min(int(r[view + '_len']) for r in (own, other))
                    if depth <= 0:
                        continue
                    def values(row, cutoff):
                        hits = [i for i in map(int, row[view + '_hits'].split()) if i <= cutoff]
                        return score(cutoff, hits, int(row['gold_count']))
                    a, b = values(own, depth), values(other, depth)
                    pairs[key].append(dict(mean_depth=depth, baseline_MAP=a['MAP@10'], method_MAP=b['MAP@10'],
                                           delta=a['MAP@10']-b['MAP@10'], baseline_hit=a['Top10'], method_hit=b['Top10'],
                                           baseline_MAP_excluded=values(own, K)['MAP@10']-a['MAP@10']))
    return [dict(dataset=ds, view=view, baseline=base, method=name, seed=seed, n=len(items),
                 **{k: mean(item[k] for item in items) for k in items[0]})
            for (ds, view, base, name, seed), items in pairs.items()]


def check_inputs(dataset, cases, records, before, after, java_records=None):
    require(len(after) == len(before) == NAMES[dataset], 'Wrong test split length')
    methods = list(variants(dataset))
    for old, new in zip(before, after, strict=True):
        require(all(old[k] == new[k] for k in IDENTITY), 'Wrong report')
        gold = None
        for name, seed, _ in methods:
            row = next(cases)
            require(all(row[k] == old[k] for k in IDENTITY) and
                    (row['dataset'], row['method'], row['seed']) == (dataset, name, seed),
                    'Missing, extra or misaligned score')
            gold = gold or int(row['gold_count'])
            require(int(row['gold_count']) == gold, 'Inconsistent repair count')
            loc = None
            if dataset == 'ghrb' and name == 'LocAgent':
                require(java_records is not None, 'Missing GHRB LocAgent evidence')
                loc = java_records[int(row['position'])]
                java.check_case(row, loc)
            result = {}
            for view in VIEWS + (VOTES if name == 'Agentless' else []):
                length = int(row[view + '_len'])
                hits = list(map(int, row[view + '_hits'].split()))
                values = score(length, hits, gold)
                if view == 'recovered' and result['original']['failed'] == 0:
                    require(values == result['original'], 'Replaced a historical success')
                if view == 'expanded':
                    if name in RERUN:
                        p = next(records)
                        require((p['dataset'], str(p['position']), p['method']) == (dataset, row['position'], name)
                                and p['status'] in ('ok', 'failed') and (p['status'] == 'failed') == (length == -1)
                                and len(set(p['ranking'])) == len(p['ranking']) == max(length, 0)
                                and length != 0 and len(p['prediction_sha256']) == 64
                                and p['hits'] == hits and p['gold_count'] == gold, 'Invalid new ranking')
                        if p['status'] == 'ok':
                            other = 'retrieval' if name == 'Agentless' else 'reflected'
                            for source in ('initial', other):
                                require(len(set(p[source])) == len(p[source]) <= K, 'Duplicate source paths')
                            expected = (agentless_vote(p['initial'], p['retrieval']) if name == 'Agentless'
                                        else append_paths(p['reflected'], p['initial']))
                            pages = len(p['page_sizes'])
                            require(expected == p['ranking'] and pages > 0 and min(p['page_sizes']) > 0
                                    and p['calls'] == 1 + int(name == 'CoSIL') + (pages if pages > 1 else 0),
                                    'Different aggregation or number of calls')
                        values.update(calls=p['calls'], prompt_tokens=p['prompt_tokens'],
                                      completion_tokens=p['completion_tokens'])
                    else:
                        require(values == result['recovered'], 'Unintended inference change')
                if view == 'distinct10':
                    if name in RERUN:
                        require(len(p['continuation_sha256']) == 64 and p['continued_hits'] == hits and
                                ((p['continued'] is None and length == -1) or
                                 (length == K and len(set(p['continued'])) == len(p['continued']) == K
                                  and p['continued'][:len(p['ranking'])] == p['ranking']
                                  and (p['extra_calls'] > 0) == (len(p['ranking']) < K)
                                  and [i for i in hits if i <= len(p['ranking'])] == p['hits'])),
                                'Inconsistent continuation')
                        values.update(calls=p['calls'] + p['extra_calls'], extra_calls=p['extra_calls'],
                                      prompt_tokens=p['prompt_tokens'] + p['extra_prompt_tokens'],
                                      completion_tokens=p['completion_tokens'] + p['extra_completion_tokens'])
                    elif loc is None:
                        require(values == result['recovered'], 'Unexpected continuation')
                if view == 'native10':
                    source = 'distinct10' if name in RERUN else 'own10'
                    require(row[view + '_hits'] == row[source + '_hits'] and
                            all(result[source][k] == v for k, v in values.items()),
                            'Switched source in method-specific ten-file comparison')
                if view in ('own10', 'bm25_tail', 'append_vote10', 'equal10'):
                    parent = 'native10' if view == 'equal10' else 'recovered'
                    prefix = int(row[parent + '_len'])
                    require(length >= prefix and (prefix > 0 or length == prefix)
                            and [i for i in hits if i <= prefix] == list(map(int, row[parent + '_hits'].split())),
                            'Altered prefix or filled an empty result')
                    if view == 'equal10':
                        require(length <= 0 or length == K, 'Nonempty result fell short of ten')
                    if view in ('equal10', 'bm25_tail'):
                        values['used_bm25'] = int(length > prefix)
                result[view] = values
            # Keep accounting out of the identical-ranking and unchanged-prefix comparisons above.
            if loc is not None:
                for view, values in result.items():
                    values.update(java.budget(loc, view))
            yield old['repository'], name, seed, result


def aggregate(cases_csv, predictions_jsonl, java_records, *, statistics=True):
    cases = iter(csv.DictReader(StringIO(cases_csv)))
    records = iter(json.loads(line) for line in predictions_jsonl.splitlines())
    summary, projects, pairs, depths = [], [], [], []
    retries = {(r['dataset'], r['method']): int(r['calls'])
               for r in csv_rows(ROOT / 'docs/baseline-recovery/summary.csv')}
    for dataset, n in NAMES.items():
        before, means, _ = original(dataset)
        after = csv_rows(ROOT / 'docs/baseline-recovery' / f'{dataset}-cases.csv')
        scores = defaultdict(lambda: defaultdict(list))
        repos = []
        for repo, name, seed, views in check_inputs(dataset, cases, records, before, after, java_records):
            if name == 'BM25':
                repos.append(repo)
            for view, data in views.items():
                scores[view, name][seed].append(data)
        matrices = {}
        for (view, name), runs in scores.items():
            require(all(len(run) == n for run in runs.values()), 'Incomplete seed coverage')
            rows = [{k: mean(r[k] for r in sample) for k in sample[0]}
                    for sample in zip(*runs.values(), strict=True)]
            matrices[view, name] = rows
            flat = dict(dataset=dataset, view=view, method=name, n=n, seeds='/'.join(runs),
                        failed_by_seed='/'.join(str(sum(r['failed'] for r in a)) for a in runs.values()),
                        empty_by_seed='/'.join(str(sum(r['empty'] for r in a)) for a in runs.values()),
                        full10_by_seed='/'.join(str(sum(r['full10'] for r in a)) for a in runs.values()))
            flat.update({k: mean(row[k] for row in rows) for k in rows[0] if k not in
                         ('failed', 'empty', 'calls', 'prompt_tokens', 'completion_tokens', 'used_bm25', 'extra_calls')})
            flat.update({k: sum(row.get(k, 0) for row in rows)
                         for k in ('calls', 'extra_calls', 'prompt_tokens', 'completion_tokens')})
            flat['used_bm25'] = sum(row.get('used_bm25', 0) for row in rows)
            flat['old_retry_calls'] = retries.get((dataset, name), 0)
            flat['first_hit_6_to_10'] = flat['Top10'] - flat['Top5']
            summary.append(flat)
            historical = name != 'BLRanker' and (dataset, name) != ('ghrb', 'LocAgent')
            if view == 'original' and historical:
                require(all(abs(flat[k] - float(means[name][k])) < 1e-12 for k in FIELDS),
                        f'Original scores differ for {name}')
            if view in ('original', 'recovered') and historical:
                source = before if view == 'original' else after
                for i, ref in enumerate(source):
                    require(abs(rows[i]['MAP@10'] - float(ref[name + '_AP'])) < 1e-12 and
                            '/'.join(str(run[i]['failed']) for run in runs.values()) == ref[name + '_failed'],
                            f'{dataset} {view} {name} score or status changed at {ref["position"]}')
            for seed, run in runs.items():
                counts = Counter(-1 if r['failed'] else r['mean_files'] for r in run)
                depths.append(dict(dataset=dataset, view=view, method=name, seed=seed, failed=counts[-1],
                                   **{f'len_{i}': counts[i] for i in range(11)}))
            for repo in sorted(set(repos)):
                subset = [r for r, project in zip(rows, repos, strict=True) if project == repo]
                projects.append(dict(dataset=dataset, view=view, method=name, repository=repo, n=len(subset),
                                     **{k: mean(r[k] for r in subset) for k in ('mean_files', 'full10', *FIELDS)}))
        if statistics:
            def compare(left, right):
                return [l['MAP@10'] - r['MAP@10'] for l, r in zip(matrices[left], matrices[right], strict=True)]
            for view in ('distinct10', 'own10', 'native10', 'equal10', 'bm25_tail'):
                for baseline in BASES:
                    family = [paired(dataset, view, baseline, name, compare((view, baseline), (view, name)), repos)
                              for v, name in matrices if v == view and name not in BASES]
                    pairs.extend(holm(family))
            changes = [paired(dataset, 'depth_change', name + '/' + view, name + '/recovered',
                              compare((view, name), ('recovered', name)), repos)
                       for name, view in [('CoSIL', 'distinct10'), ('Agentless', 'distinct10'),
                                          ('Agentless', 'vote10'), ('Agentless', 'append_vote10')]]
            pairs.extend(holm(changes))
            if dataset == 'ghrb':
                pairs.extend(holm([paired(dataset, 'locagent_depth', 'LocAgent/' + view, 'LocAgent/recovered',
                                   compare((view, 'LocAgent'), ('recovered', 'LocAgent')), repos)
                                   for view in ('distinct10', 'native10')]))
    require(next(cases, None) is None and next(records, None) is None, 'Extra reports')
    summary.sort(key=lambda r: (r['dataset'] != 'swe', (VIEWS + VOTES).index(r['view']), METHODS.index(r['method'])))
    files = {'summary.csv': table(summary), 'projects.csv': table(projects), 'lengths.csv': table(depths),
             'matched.csv': table(matched_depth(cases_csv)), 'locagent-ghrb.csv': table(java.case_rows(java_records))}
    if statistics:
        files['paired.csv'] = table(pairs)
    return files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--build-from', type=Path)
    group.add_argument('--check', action='store_true')
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--locagent', type=Path, default=java.OUT, help='Verified LocAgent Java run for --build-from')
    args = p.parse_args()
    out = args.output
    java_body = (out / 'locagent-ghrb.jsonl').read_text() if args.check else java.export(args.locagent)
    java_records = java.checked_records(java_body)
    manifest = (read(out / 'locagent-ghrb-manifest.json') if args.check
                else java.experiment_manifest(args.locagent))
    java.check_manifest(manifest, java_records)
    if args.check:
        cases, ranks = ((out / name).read_text() for name in ['cases.csv', 'rankings.jsonl'])
    else:
        cases, ranks = generate(args.build_from, java_records)
    files = {'cases.csv': cases, 'rankings.jsonl': ranks, 'locagent-ghrb.jsonl': java_body,
             'locagent-ghrb-manifest.json': json.dumps(manifest, indent=2) + '\n',
             **aggregate(cases, ranks, java_records)}
    if args.check:
        for name, body in files.items():
            require((out / name).read_text() == body, f'Changed output {name}')
        require(read(out / 'checksums.json') == {k: sha256_file(out / k) for k in files}, 'Evidence changed')
    else:
        out.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (out / name).write_text(body)
        (out / 'checksums.json').write_text(json.dumps({k: sha256_file(out / k) for k in files}, indent=2) + '\n')
    print('Verified SWE and GHRB rankings and tables in', out)


if __name__ == '__main__':
    main()
