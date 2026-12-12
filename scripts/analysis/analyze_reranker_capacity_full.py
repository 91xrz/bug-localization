"""Audit and summarize the fixed 4B/8B full-SWE C replacement experiment.

Full reports require all 2,294 immutable checkpoints in both arms. Historical500
and remaining1794 are separate cohorts; the latter is the sole primary comparison.
No inference or runner ranking functions are used by this evaluator.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import mmap
from pathlib import Path
import re
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/analysis'), str(ROOT / 'src')]
from analyze_reranker_capacity500 import (
    IDENTITY, METRICS, SOURCE_METRICS, audit_worker_case, checked, describe,
    ensure_identity, independent_metrics, independent_packets, project_sensitivity,
    read, require, save, sha, summarize, transitions,
)
from bug_localization.paired_statistics import inference

ARMS = ('4B', '8B')
METHODS = ('AB', '4B_Max', '4B_C', '8B_Max', '8B_C')
DEFAULT_OUTPUT = ROOT / 'results/reranker_capacity/20261202_full2294'
EXPECTED_REPORTS = 2294
DOC_FIELDS = ('chunk_id', 'file_path', 'embedding_text', 'start_line', 'end_line')
CACHE_RESULT_FIELDS = ('status', 'chunk_scores', 'joint_scores', 'orders', 'metrics',
                       'timing', 'peak_allocated_mib', 'peak_reserved_mib')


def resolve(path):
    return (ROOT / path).resolve()


def normalize(rows):
    high, low = rows[0]['score'], rows[min(49, len(rows)-1)]['score']
    return {r['file_path']: 0. if high <= low else min(1., max(0., (r['score']-low)/(high-low)))
            for r in rows}


def independent_ab(features):
    """Rebuild frozen AB50 and its raw prior without the runner's implementation."""
    a, b, anchor = features['a'], features['b'], features['anchor']
    for ranking in (a, b):
        require([r['rank'] for r in ranking] == list(range(1, len(ranking)+1)), 'Invalid semantic ranks')
        require(len({r['file_path'] for r in ranking}) == len(ranking), 'Duplicate semantic candidate')
    ar, br = ({r['file_path']: r['rank'] for r in ranking} for ranking in (a, b))
    an, bn = normalize(a), normalize(b)
    union = {r['file_path'] for ranking in (a[:50], b[:50]) for r in ranking}
    require(set(anchor) == union, 'Structural features do not cover candidate union')
    require(all(0 <= x <= 1 for x in anchor.values()), 'Structural feature out of range')
    scores = {p: .5*an[p]+.5*bn[p]+.5*anchor[p] for p in union}
    order = sorted(union, key=lambda p: (-scores[p], br[p], ar[p], p))[:50]
    return order, {p: scores[p] for p in order}


def json_field(path, key):
    """Read a top-level frozen JSON field without materializing chunk-score arrays."""
    with path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        marker = ('\n  "'+key+'": ').encode()
        start = data.find(marker)
        require(start >= 0, 'Source JSON field missing: '+key)
        start += len(marker)
        end = data.find(b'\n  "', start)
        raw = data[start:end].rstrip().removesuffix(b',') if end >= 0 else data[start:].rstrip()[:-1].rstrip()
        return json.loads(raw)


def selected_ids(order, a, b):
    aa, bb = ({r['file_path']: r for r in ranking} for ranking in (a, b))
    out = {}
    for path in order:
        ids = [aa[path]['top_chunk_ids'][0]]
        for cid in bb[path]['top_chunk_ids']:
            if len(ids) == 3:
                break
            if cid not in ids:
                ids.append(cid)
        out[path] = ids
    return out


def extra_chunks(path, wanted):
    if not wanted:
        return {}
    found = {}
    with path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for match in re.finditer(rb'\n    "chunk_id": "([a-f0-9]{64})"', data):
            cid = match[1].decode()
            if cid not in wanted:
                continue
            begin = data.rfind(b'\n  {', 0, match.start())+3
            end = data.find(b'\n  }', match.end())+4
            require(begin >= 3 and end >= 4, 'Invalid chunk JSON')
            found[cid] = json.loads(data[begin:end])
    require(set(found) == wanted, 'Missing selected source chunk')
    return found


def audit_chunk_identity(chunk):
    payload = [chunk[k] for k in ('route', 'file_path', 'parent_id', 'start_byte', 'end_byte', 'embedding_text')]
    require(hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest() == chunk['chunk_id'],
            'Source chunk hash does not bind its text')


def audit_membership(out, protocol, selection):
    membership = checked(out/'cohort_membership.json', protocol['cohort_membership_sha256'])
    samples = selection['samples']
    by_row = {r['dataset_row']: r for r in samples}
    teacher = resolve(protocol['config']['teacher_dataset'])/'data'
    train, development = (read(teacher/(name+'.json')) for name in ('train', 'validation'))
    train_ids, dev_ids = ({r['dataset_row'] for r in group} for group in (train, development))
    require(len(train_ids) == 333 and len(dev_ids) == 167 and not train_ids & dev_ids,
            'Teacher333/167 membership invalid')
    require(train_ids | dev_ids == set(selection['development_rows']), 'Teacher split no longer equals original500')
    for row in train+development:
        ensure_identity(row, by_row[row['dataset_row']], IDENTITY[1:])
    seen_projects = {r['repository'] for r in train+development}
    seen_queries = {r['query_sha256'] for r in train+development}
    original500 = train_ids | dev_ids
    groups = {
        'all2294': samples,
        'development500': [r for r in samples if r['dataset_row'] in original500],
        'teacher_train333': [r for r in samples if r['dataset_row'] in train_ids],
        'teacher_development167': [r for r in samples if r['dataset_row'] in dev_ids],
        'remaining1794': [r for r in samples if r['dataset_row'] not in original500],
        'project_holdout77': [r for r in samples if r['repository'] not in seen_projects],
        'remaining_without_train_dev_query_overlap': [r for r in samples if r['dataset_row'] not in original500
                                                      and r['query_sha256'] not in seen_queries],
        'remaining_train_dev_query_overlap': [r for r in samples if r['dataset_row'] not in original500
                                             and r['query_sha256'] in seen_queries]}
    expected = {name: {'reports': len(group), 'positions': [r['position'] for r in group],
                       'dataset_rows': [r['dataset_row'] for r in group]} for name, group in groups.items()}
    require(membership == expected, 'Prepared training/holdout membership differs from source identities')
    require(len(groups['project_holdout77']) == 77
            and len(groups['remaining_without_train_dev_query_overlap']) == 1788
            and len(groups['remaining_train_dev_query_overlap']) == 6, 'Historical overlap counts changed')
    return membership


def audit_inputs(out, protocol):
    cfg = protocol['config']
    require(set(cfg['arms']) == set(ARMS), 'Expected 4B and 8B arms only')
    require((cfg['packet_weight'], cfg['prior_weight'], cfg['head']) == (.25, 4., 10), 'Frozen C formula changed')
    require((cfg['chunk_max_tokens'], cfg['joint_max_tokens']) == (1536, 4096), 'Input budgets changed')
    verified = {}

    def verify_path(path, expected):
        path = Path(path).resolve()
        if path not in verified:
            require(sha(path) == expected, 'Frozen source checksum changed: '+str(path))
            verified[path] = expected
        require(verified[path] == expected, 'Conflicting source hashes')
        return path

    for name, digest in protocol['files_sha256'].items():
        verify_path(resolve(name), digest)
    selection = checked(out/'selection.json', protocol['selection_sha256'])
    plans = checked(out/'plan.json', protocol['plan_sha256'])
    if 'preparation_state_sha256' in protocol:
        checked(out/'preparation_state.json', protocol['preparation_state_sha256'])
    if 'cohort_membership_sha256' in protocol:
        checked(out/'cohort_membership.json', protocol['cohort_membership_sha256'])
    require(selection == read(resolve(cfg['selection'])), 'Full selection changed')
    samples = selection['samples']
    require(len(samples) == len(plans) == EXPECTED_REPORTS, 'Full2294 inventory incomplete')
    require([r['position'] for r in samples] == list(range(1, EXPECTED_REPORTS+1)), 'Full selection order changed')
    require(len({r['dataset_row'] for r in samples}) == EXPECTED_REPORTS, 'Duplicate dataset row')
    audit_membership(out, protocol, selection)
    dev = set(selection['development_rows'])
    require(len(dev) == 500, 'Original development500 changed')
    baseline, study, recall, oldroot = (resolve(cfg[k]) for k in ('baseline_run', 'ab_study', 'recall_run', 'old_c_run'))
    source_index = {name: {r['dataset_row']: r for r in read(path)} for name, path in (
        ('ab', baseline/'samples.json'), ('old', oldroot/'FULL/samples.json'),
        ('a', recall/'S0/samples.json'), ('b', recall/'H0/samples.json'))}
    source_checks = read(baseline/'source_checkpoints.json')
    require(read(baseline/'verification.json')['status'] == 'passed', 'AB baseline is not verified')
    prefix = 'Instruct: '+read(recall/'protocol.json')['semantic']['query_instruction']+'\nQuery: '
    audited = []
    for meta, plan in zip(samples, plans):
        ensure_identity(meta, plan)
        pos = meta['position']
        inp = checked(out/plan['input_file'], plan['input_sha256'])
        feat = checked(out/plan['feature_file'], plan['feature_sha256'])
        for value in (inp, feat):
            ensure_identity(meta, value)
        partition = 'development500' if meta['dataset_row'] in dev else 'remaining1794'
        require(plan['partition'] == inp['partition'] == feat['partition'] == partition, 'Partition changed')
        require((plan.get('cache_position') is not None) == (partition == 'development500'), 'Cache membership changed')
        for name, digest in plan['source_hashes'].items():
            verify_path(resolve(name), digest)
        src = {name: index[meta['dataset_row']] for name, index in source_index.items()}
        for value in src.values():
            ensure_identity(meta, value)
        ab_path = baseline/src['ab']['result_file']
        ab = read(verify_path(ab_path, src['ab']['result_sha256']))
        ensure_identity(meta, ab)
        require(plan['status'] == inp['status'] == feat['status'] == ab['status'], 'Source failure status changed')
        require(feat['gold'] == ab['ground_truth'], 'Gold labels changed')
        order = [r['file_path'] for r in ab['ranking']]
        require(inp['new_order'] == order, 'Frozen AB candidate order changed')
        if inp['status'] == 'ok':
            require(0 < len(order) <= 50, 'Invalid candidate pool size')
            feature_path = study/'inputs'/f"{src['ab']['position']:04d}.json"
            source_features = read(verify_path(feature_path, source_checks[str(src['ab']['position'])]['prepared_inputs']))
            ensure_identity(meta, source_features['sample'])
            reconstructed, prior = independent_ab(source_features)
            require(reconstructed == order and prior == feat['prior'], 'Frozen AB order or prior changed')
            old_path = oldroot/src['old']['result_file']
            old = read(verify_path(old_path, src['old']['result_sha256']))
            ensure_identity(meta, old)
            require(old['ground_truth'] == feat['gold'] and old['query'] == inp['query'], 'Old C labels/query differ')
            paths = {name: recall/src[name]['result_file'] for name in ('a', 'b')}
            for name, path in paths.items():
                verify_path(path, src[name]['result_sha256'])
            aa, bb = (json_field(paths[name], 'ranking') for name in ('a', 'b'))
            query = json_field(paths['a'], 'query_info')['embedding_text']
            require(query.startswith(prefix) and query[len(prefix):] == inp['query'], 'Original encoder-visible query changed')
            union = list(dict.fromkeys(old['ab_ranking']+order))
            ids = selected_ids(union, aa, bb)
            old_ids = [cid for path in old['ab_ranking'] for cid in ids[path]]
            require(old_ids == [r['chunk_id'] for r in old['scored_chunks']], 'Historical evidence selector differs')
            old_chunks = {r['chunk_id']: r for r in old['scored_chunks']}
            wanted = {cid for path in order for cid in ids[path]}-set(old_chunks)
            extra = {}
            if wanted:
                chunk_path = recall/src['a']['assets']/'chunks.json'
                expected = old['source_hashes'][str(chunk_path.resolve())]
                verify_path(chunk_path, expected)
                extra = extra_chunks(chunk_path, wanted)
            lookup = {**old_chunks, **extra}
            selected = set(order)
            ordered_ids = list(dict.fromkeys(old_ids+[cid for path in order for cid in ids[path]]))
            documents = []
            for cid in ordered_ids:
                chunk = lookup[cid]
                if chunk['file_path'] in selected:
                    audit_chunk_identity(chunk)
                    documents.append({k: chunk[k] for k in DOC_FIELDS})
            require(inp['documents'] == documents, 'Selected chunk text/order changed')
            require(inp['packets'] == independent_packets(documents), 'Joint packet serialization changed')
            require(len(inp['packets']) == len(order), 'Joint packet pool changed')
        else:
            require(pos == 1274 and meta['dataset_row'] == 1273, 'Unexpected failure')
            require(not inp['query'] and not order and not inp['documents'] and not inp['packets'] and not feat['prior'],
                    'Upstream failure has inference inputs')
        ab_metrics = independent_metrics(order, feat['gold'])
        for label, key in SOURCE_METRICS.items():
            require(abs(ab_metrics[label]-feat['ab_metrics'][key]) < 1e-12, 'Prepared AB metric differs')
        audited.append((plan, inp, feat, ab_metrics))
    require([p['position'] for p, *_ in audited if p['status'] != 'ok'] == [1274], 'Failure denominator changed')
    require(Counter(p['partition'] for p, *_ in audited) == {'development500': 500, 'remaining1794': 1794},
            'Cohort sizes changed')
    return audited


def audit_cache(case, inp, feat, plan, arm, protocol):
    cached = plan['partition'] == 'development500'
    require(case.get('reused_from500') is cached, 'Reuse flag differs from fixed partition')
    origin = case.get('cache_origin')
    if not cached:
        require(origin is None, 'Fresh inference unexpectedly has a cache origin')
        return
    require(isinstance(origin, dict), 'Cached score origin missing')
    require(origin['source_position'] == plan['cache_position'], 'Old500 position mapping changed')
    source_path = resolve(origin['result_path'])
    old = checked(source_path, origin['result_sha256'])
    ensure_identity(inp, old, IDENTITY[1:])
    require(old['arm'] == arm, 'Cached model arm differs')
    for key in ('input_sha256', 'feature_sha256', 'protocol_sha256', 'model_identity_sha256'):
        require(old[key] == origin[key], 'Cached provenance differs: '+key)
    cache_root = source_path.parents[3]
    require(cache_root == resolve(protocol['config']['cache500_run']), 'Cached result comes from an unexpected run')
    cache_plan = read(cache_root/'plan.json')[plan['cache_position']-1]
    require(cache_plan['position'] == plan['cache_position'], 'Source cache plan order changed')
    old_input = checked(cache_root/cache_plan['input_file'], old['input_sha256'])
    old_features = checked(cache_root/cache_plan['feature_file'], old['feature_sha256'])
    require(sha(cache_root/'protocol.json') == old['protocol_sha256'], 'Cached protocol changed')
    cache_protocol = read(cache_root/'protocol.json')
    require(cache_protocol['config']['arms'][arm] == {k: v for k, v in protocol['config']['arms'][arm].items() if k != 'physical_gpu'}, 'Cached scoring arm config differs')
    require(cache_protocol['model_files_sha256'][arm] == protocol['model_files_sha256'][arm], 'Cached model weights differ')
    for key in ('status', 'query', 'new_order', 'documents', 'packets'):
        require(inp[key] == old_input[key], 'Cached inference input changed: '+key)
    for key in ('gold', 'prior'):
        require(feat[key] == old_features[key], 'Cached evaluation/feature changed: '+key)
    for key in CACHE_RESULT_FIELDS:
        require(case[key] == old[key], 'Cached output changed: '+key)
    source_audit = read(cache_root/'analysis/independent_audit.json')
    require(source_audit['status'] == 'passed', 'Source500 audit failed')
    require(source_audit['checkpoint_sha256'][str(source_path.relative_to(cache_root))] == origin['result_sha256'],
            'Cached case not bound by source independent audit')


def primary_statistics(rows, repetitions):
    require(len(rows) == 1794, 'Primary comparison requires all remaining1794')
    repos = [r['repository'] for r in rows]
    item = {'better': '8B_C', 'reference': '4B_C', 'primary': {}, 'secondary_descriptive': {},
            'Top1_changes': transitions(rows, '8B_C', '4B_C', 'Top1'),
            'Top10_changes': transitions(rows, '8B_C', '4B_C', 'Top10')}
    for metric in ('MAP@10', 'Top1'):
        delta = [r['metrics']['8B_C'][metric]-r['metrics']['4B_C'][metric] for r in rows]
        value = inference(delta, repos, seed=20261202, repetitions=repetitions)
        value.update(project_sensitivity(delta, repos, repetitions, seed=20261202))
        item['primary'][metric] = value
    previous = 0.
    for i, value in enumerate(sorted(item['primary'].values(), key=lambda v: v['p_two_sided_paired_randomization'])):
        previous = min(1., max(previous, (2-i)*value['p_two_sided_paired_randomization']))
        value['p_holm_primary2'] = previous
    for metric in ('MRR@10', 'Top5', 'Top10', 'Recall@10'):
        delta = [r['metrics']['8B_C'][metric]-r['metrics']['4B_C'][metric] for r in rows]
        item['secondary_descriptive'][metric] = {'delta': statistics.fmean(delta),
            'wins': sum(x > 1e-12 for x in delta), 'ties': sum(abs(x) <= 1e-12 for x in delta),
            'losses': sum(x < -1e-12 for x in delta)}
    return {'status': 'completed', 'cohort': 'remaining1794', 'reports': 1794,
            'co_primary_metrics': ['MAP@10', 'Top1'], 'multiplicity_family_size': 2,
            'repetitions': repetitions, 'contrasts': {'8B_vs_4B': item}}


def cost_summary(cases, cfg):
    summary = {'chunk_batch_size': cfg['chunk_batch_size'], 'joint_batch_size': cfg['joint_batch_size']}
    for name, cached in (('fresh_remaining1794', False), ('reused_development500', True)):
        subset = [c for c in cases if c['reused_from500'] is cached]
        ok = [c for c in subset if c['status'] == 'ok']
        summary[name] = {'reports': len(subset), 'successful_reports': len(ok),
            'timing_provenance': 'prior500 run; no new scoring for these reports' if cached else 'this full continuation run',
            **{key: describe([c['timing'][key] for c in ok]) for key in ('chunk_seconds', 'joint_seconds', 'scoring_seconds')},
            **{key: describe([c[key] for c in ok]) for key in ('peak_allocated_mib', 'peak_reserved_mib')},
            'recorded_scoring_seconds': sum(c['timing']['scoring_seconds'] for c in ok),
            'new_scoring_seconds': 0. if cached else sum(c['timing']['scoring_seconds'] for c in ok)}
    summary['new_scoring_seconds'] = summary['fresh_remaining1794']['new_scoring_seconds']
    return summary


def analyze(out, partial=False, repetitions=5000):
    protocol = read(out/'protocol.json')
    protocol_sha = sha(out/'protocol.json')
    audited = audit_inputs(out, protocol)
    folders = {arm: out/'arms'/arm for arm in ARMS}
    completed = {arm: {p['position'] for p, *_ in audited if (folder/'records'/f"{p['position']:04d}.json").exists()}
                 for arm, folder in folders.items()}
    counts = {arm: len(positions) for arm, positions in completed.items()}
    require(partial or all(n == EXPECTED_REPORTS for n in counts.values()),
            'Experiment incomplete; no final report written. Completed checkpoints: '+str(counts))
    common = set.intersection(*completed.values())
    require(bool(common), 'No common completed reports')
    models = {}
    for arm, folder in folders.items():
        path = folder/'model.json'
        model = read(path)
        require(model['files_sha256'] == protocol['model_files_sha256'][arm], 'Model weights changed')
        require(Path(model['path']).resolve() == resolve(protocol['config']['arms'][arm]['model_path']), 'Model path changed')
        require(model['dtype'] == 'torch.bfloat16', 'Model precision changed')
        models[arm] = sha(path)
    require(protocol['model_files_sha256']['4B'] != protocol['model_files_sha256']['8B'], 'Both arms have same checkpoint')
    rows, checkpoint_hashes = [], {}
    cases = {arm: [] for arm in ARMS}
    scored = {arm: {partition: {'reports': 0, 'chunks': 0, 'joint': 0} for partition in ('development500', 'remaining1794')}
              for arm in ARMS}
    for plan, inp, feat, ab_metrics in audited:
        pos = plan['position']
        if pos not in common:
            continue
        row = {**{k: plan[k] for k in IDENTITY}, 'status': inp['status'], 'partition': plan['partition'],
               'metrics': {'AB': ab_metrics}}
        for arm, folder in folders.items():
            record = read(folder/'records'/f'{pos:04d}.json')
            path = folder/record['path']
            require(path.resolve() == (folder/'cases'/f'{pos:04d}.json').resolve(), 'Checkpoint path changed')
            case = checked(path, record['sha256'])
            require(case['partition'] == plan['partition'], 'Checkpoint partition changed')
            values, _ = audit_worker_case(case, inp, feat, arm, plan, protocol_sha, models[arm])
            audit_cache(case, inp, feat, plan, arm, protocol)
            require(values['AB'] == ab_metrics, 'Checkpoint AB metrics changed')
            row['metrics'][arm+'_Max'], row['metrics'][arm+'_C'] = values['Max'], values['ABC']
            cases[arm].append(case)
            scored[arm][plan['partition']]['reports'] += 1
            scored[arm][plan['partition']]['chunks'] += len(case['chunk_scores'])
            scored[arm][plan['partition']]['joint'] += len(case['joint_scores'])
            checkpoint_hashes[str(path.relative_to(out))] = record['sha256']
        rows.append(row)
    cohorts = {'all2294': rows, **{name: [r for r in rows if r['partition'] == name]
                                 for name in ('development500', 'remaining1794')}}
    project_holdout = {'mwaskom/seaborn', 'pallets/flask', 'psf/requests'}
    holdout = [r for r in rows if r['repository'] in project_holdout]
    membership = checked(out/'cohort_membership.json', protocol['cohort_membership_sha256'])
    no_overlap_positions = set(membership['remaining_without_train_dev_query_overlap']['positions'])
    no_overlap = [r for r in rows if r['position'] in no_overlap_positions]
    if holdout:
        cohorts['historical_project_holdout77'] = holdout
    if no_overlap:
        cohorts['remaining_query_disjoint1788'] = no_overlap
    if not partial:
        require(len(rows) == EXPECTED_REPORTS, 'Complete report requires both full arms')
        require(len(cohorts['development500']) == 500 and len(cohorts['remaining1794']) == 1794, 'Cohorts incomplete')
        require(len(holdout) == 77, 'Historical project holdout changed')
        require(len(no_overlap) == 1788, 'Query-disjoint diagnostic cohort changed')
        for arm in ARMS:
            require(scored[arm]['development500'] == {'reports': 500, 'chunks': 68699, 'joint': 4990},
                    'Cached500 score inventory changed')
            require(scored[arm]['remaining1794']['joint'] == 17940, 'Fresh1794 joint scores incomplete')
    stats = primary_statistics(cohorts['remaining1794'], repetitions) if not partial else {
        'status': 'partial_descriptive_only', 'cohort': 'remaining1794', 'contrasts': {}}
    summaries = {name: summarize(subset, METHODS) for name, subset in cohorts.items() if subset}
    projects = {name: {repo: summarize([r for r in subset if r['repository'] == repo], METHODS)
                       for repo in sorted({r['repository'] for r in subset})}
                for name, subset in cohorts.items() if subset}
    summary = {'status': 'partial' if partial else 'completed', 'reports': len(rows),
               'full_denominator': EXPECTED_REPORTS, 'completed_by_arm': counts,
               'complete_inventory': len(common) == EXPECTED_REPORTS,
               'upstream_failures_included': sum(r['status'] != 'ok' for r in rows),
               'cohorts': summaries, 'projects': projects,
               'cost': {arm: cost_summary(cases[arm], protocol['config']['arms'][arm]) for arm in ARMS},
               'scored_pairs': scored, 'protocol_sha256': protocol_sha,
               'scope': 'Historical SWE2294; original500 reused, remaining1794 report-disjoint from teacher train333/dev167, '
                        'but6 share report text hashes and only77 reports are project-disjoint. None is a new blind set.',
               'finished_at': datetime.now(timezone(timedelta(hours=8))).isoformat()}
    target = out/('analysis_partial' if partial else 'analysis')
    target.mkdir(parents=True, exist_ok=True)
    save(target/'summary.json', summary)
    save(target/'paired_statistics.json', stats)
    save(target/'per_report.json', rows)
    save(target/'independent_audit.json', {'status': 'partial_passed' if partial else 'passed',
         'reports': len(rows), 'completed_by_arm': counts, 'scored_pairs': scored,
         'protocol_sha256': protocol_sha, 'checkpoint_sha256': checkpoint_hashes,
         'auditor_sha256': sha(Path(__file__)), 'shared_auditor_sha256': sha(ROOT/'scripts/analysis/analyze_reranker_capacity500.py'),
         'checks': ['full2294 identity/order, development500 and remaining1794, sole inherited failure1274',
                    'source checksums and independent AB50/prior reconstruction',
                    'original query and A-best/B-fill chunk content/order; independent joint packets',
                    'cached500 input/model/provenance, every copied score/metric/timing equals audited source',
                    'fresh own-Max Top10 with frozen formula, stable ties and unchanged tail',
                    'independent metrics and no fallback; full denominator retained',
                    'fresh1794 timing separated from historical500 timing'], 'finished_unix': time.time()})
    with (target/'per_report.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[*IDENTITY, 'status', 'partition', 'method', *METRICS])
        writer.writeheader()
        for row in rows:
            for method in METHODS:
                writer.writerow({**{k: row[k] for k in (*IDENTITY, 'status', 'partition')},
                                 'method': method, **row['metrics'][method]})
    (target/'report.md').write_text(render_report(summary, stats), encoding='utf-8')
    print(json.dumps({'status': summary['status'], 'output': str(target), 'reports': len(rows),
                      'cohorts': summaries}, ensure_ascii=False, indent=2))
    return summary


def render_report(summary, stats):
    partial = summary['status'] == 'partial'
    lines = ['# Qwen3-Reranker 4B／8B：SWE全量2,294条', '',
             ('**尚未完成：以下仅为共同完成检查点的过程性描述，不代表完整全量结果。**' if partial else
              '两模型均完成2,294条并通过独立核验，2,293条成功，原有上游失败1条保留计零。'), '',
             '完成时间（北京时间）：'+summary['finished_at']+'。', '',
             '固定原AB候选与报告、源码块、模型和`0.75z+0.25u+4p`公式。每模型按自身逐块Max确定前十，再为自身前十计算联合分数。'
             '原500条经逐项输入、模型和结果校验后复用，只对其余1,794条新增推理。', '',
             '## 分范围结果', '', '| 范围 | 方案 | 报告数 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    labels = {'all2294': '全量2294（描述）', 'development500': '历史开发500（复用）',
              'remaining1794': '其余1794（主比较）', 'historical_project_holdout77': '历史项目留出77（描述）',
              'remaining_query_disjoint1788': '去正文重叠1788（诊断）'}
    for cohort, methods in summary['cohorts'].items():
        for method, value in methods.items():
            lines.append(f"| {labels[cohort]} | {method} | {value['reports']} | {value['MAP@10']:.6f} | "
                         f"{value['MRR@10']:.6f} | {value['Top1']:.2%} | {value['Top5']:.2%} | {value['Top10']:.2%} |")
    lines += ['', 'AB为共同初排；Max为逐块最大分数，C为固定联合证据／先验融合后的完整C。'
              '未提供0.6B全量同协议结果，不用旧FULL的不同候选结果充当0.6B全量对照。', '']
    if not partial:
        item = stats['contrasts']['8B_vs_4B']
        lines += ['## 其余1,794条上的预设比较', '',
                  f"比较8B完整C−4B完整C，MAP与Top1共同主指标统一Holm校正，共2项。项目内配对bootstrap、报告级符号随机化均为{stats['repetitions']:,}次；"
                  '项目整体bootstrap及精确项目符号置换作为敏感性检查。', '',
                  '| 指标 | 差值 | 报告95%区间 | 项目95%区间 | Holm p | 项目精确p |',
                  '|---|---:|---|---|---:|---:|']
        for metric, value in item['primary'].items():
            lo, hi = value['ci95_project_stratified_bootstrap']; plo, phi = value['ci95_project_cluster_bootstrap']
            lines.append(f"| {metric} | {value['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | [{plo:+.6f}, {phi:+.6f}] | "
                         f"{value['p_holm_primary2']:.6g} | {value['p_exact_project_sign']:.6g} |")
        one, ten = item['Top1_changes'], item['Top10_changes']
        lines += ['', f"首位纠正／破坏：{one['corrected']}／{one['broken']}；Top10补回／丢失：{ten['corrected']}／{ten['broken']}。"
                  '全量与500条、77条及去正文重叠1788条结果仅作描述，不新增选择或检验族。', '']
    lines += ['## 新增推理成本', '', '| 模型 | 新增成功报告 | 平均C秒／报告 | 新增评分小时 | 峰值已分配显存GiB |',
              '|---|---:|---:|---:|---:|']
    for arm, cost in summary['cost'].items():
        fresh = cost['fresh_remaining1794']
        n = fresh['successful_reports']
        mean = f"{fresh['scoring_seconds']['mean']:.3f}" if n else '—'
        peak = f"{fresh['peak_allocated_mib']['max']/1024:.3f}" if n else '—'
        lines.append(f"| {arm} | {n} | {mean} | {fresh['new_scoring_seconds']/3600:.3f} | {peak} |")
    lines += ['', '复用500条的历史耗时单独保存在summary.json，不计入本次新增推理耗时。'
              '上述仅包含C阶段评分，不含模型加载、输入准备、A/B或评价；不同模型batch不同，双GPU共享主机资源，不能称严格同batch或端到端基准。', '',
              '## 分项目结果（其余1,794条）', '',
              '| 项目 | 报告数 | 4B MAP | 8B MAP | 4B Top1 | 8B Top1 |', '|---|---:|---:|---:|---:|---:|']
    for repo, methods in summary['projects'].get('remaining1794', {}).items():
        a, b = methods['4B_C'], methods['8B_C']
        lines.append(f"| {repo} | {a['reports']} | {a['MAP@10']:.6f} | {b['MAP@10']:.6f} | {a['Top1']:.2%} | {b['Top1']:.2%} |")
    lines += ['', '## 与蒸馏比较的边界', '',
              '历史500条包含此前教师数据的333训练／167开发报告；其余1,794条与这些报告不重叠，但大部分项目仍与训练／开发重叠。'
              '其余1,794条中有6条的原报告正文哈希与训练／开发重复，另列排除这6条后的1,788条诊断；正式主比较仍保留原1,794条。'
              '其中Requests44、Seaborn22、Flask11共77条的项目与训练／开发均不重叠，这77条也已被反复观察。所有范围都不能称新盲测。', '',
              '本结果为未蒸馏4B／8B替换整个C的基线。现有蒸馏实验只调整固定前十，正式比较蒸馏时还需统一候选与评分流程，'
              '并在同尺寸下保留未训练、仅标签、蒸馏三方对照。不能将训练重叠全量成绩或模型容量差异直接解释为蒸馏泛化收益。', '',
              '- [结果汇总](summary.json)', '- [配对统计](paired_statistics.json)',
              '- [逐报告CSV](per_report.csv)', '- [独立核验](independent_audit.json)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--repetitions', type=int, default=5000)
    args = parser.parse_args()
    require(args.repetitions > 0, 'Positive repetitions required')
    analyze(args.output.resolve(), args.partial, args.repetitions)


if __name__ == '__main__':
    main()
