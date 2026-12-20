"""Replay online E5 rankings and audit equal-work timing measurements."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
import run_e5_online as online
import benchmark_e5_capacity as capacity
from run_e5_online import (BUNDLE, CFG, ONLINE, OUT, PROMPTS, assemble, checked, digest, index_key,
                           load_index, parse_query, read, registration, require, retrieve, schedule,
                           sealed, sha, source_json, verify)
from report_e5_sensitivity import DOC, paired, write_csv, write_json
from bug_localization.frozen_abc import prepare_abc
from bug_localization.rghr import test_role
from bug_localization.shared_lora import file_max, fuse
from bug_localization.swe_protocol import FIELDS, SWEProtocol, score_ranking

STAGES = ('B', 'AB', 'Max', 'ABC')
TIMES = ('generation', 'encoding', 'search', 'assembly', 'retrieval', 'max', 'joint', 'reranking', 'total')


def timing(method, phase, durations, peak, repeats=1):
    values = np.asarray(durations, dtype=float)
    require(len(values) and np.isfinite(values).all() and np.min(values) > 0, 'Missing timing')
    return dict(method=method, phase=phase, successful=len(values), repeats=repeats,
                total_seconds=float(values.sum()), mean_seconds=float(values.mean()),
                median_seconds=float(np.median(values)), p95_seconds=float(np.quantile(values, .95)),
                peak_mib=peak)


def time_ratio(method, baseline, values, reference, repos):
    """Bootstrap a ratio of means on the same reports, preserving the project mix."""
    x = np.asarray(values, dtype=float)
    y = np.asarray(reference, dtype=float)
    require(len(x) == len(y) == len(repos) > 0 and min(x) > 0 and min(y) > 0, 'Unpaired timing')
    rng = np.random.default_rng(CFG['statistics']['seed'])
    groups = [np.flatnonzero(np.array(repos) == p) for p in sorted(set(repos))]
    draws = CFG['statistics']['repetitions']
    ratios = []
    for start in range(0, draws, 200):
        count = min(200, draws-start)
        a = np.zeros(count)
        b = np.zeros(count)
        for indices in groups:
            batch = rng.choice(indices, (count, len(indices)))
            a += x[batch].sum(axis=1)
            b += y[batch].sum(axis=1)
        ratios.extend(a/b)
    return dict(method=method, baseline=baseline, n=len(x), ratio=float(x.mean()/y.mean()),
                low=float(np.quantile(ratios,.025)), high=float(np.quantile(ratios,.975)),
                seconds_delta=float((x-y).mean()))


def check_session(folder, rec, protocol):
    path = folder / 'sessions' / rec['session']
    require(path.parent == folder / 'sessions' and sha(path) == rec['session_sha256'], 'Session changed')
    session = sealed(path)
    require(session['protocol'] == protocol and session['load_s'] > 0, 'Misaligned timing session')
    return session


def timing_case(row, rec, arm, value):
    t = value['timing']
    gen = value['generation']
    costs = value.get('result', {}).get('cost', {})
    qa, qb = value.get('queries', [{}, {}])
    require(value['peak_mib'] > 0 and all(x > 0 and math.isfinite(x) for x in t.values()),
            'Invalid online timing')
    if value['status'] == 'ok':
        require(set(t) == set(TIMES)
                and math.isclose(t['total'], t['generation']+t['retrieval']+t['reranking'], abs_tol=1e-8)
                and math.isclose(t['retrieval'], t['encoding']+t['search']+t['assembly'], abs_tol=1e-8)
                and t['reranking'] >= t['max']+t['joint']
                and all(t[k] == costs[k]['seconds'] for k in ('max','joint')), 'Broken timing boundaries')
    else:
        require(t == dict(generation=t['total'], total=t['total']), 'Failure has downstream time')
    return dict(position=row['position'], repository=row['repository'], arm=arm, status=value['status'],
                error=gen['error'], order=rec['identity']['order'].index(arm)+1, session=rec['session'],
                input_tokens=gen['input_tokens'], output_tokens=gen['output_tokens'],
                A_tokens=qa.get('used_tokens'), B_tokens=qb.get('used_tokens'), truncated=qb.get('truncated'),
                chunks=costs.get('max',{}).get('rows'), joint_files=costs.get('joint',{}).get('rows'),
                peak_mib=value['peak_mib'], load_index_s=rec['load_index_s'], **{k:t.get(k) for k in TIMES})


def replay_arm(value, arm, report, index):
    gen = value['generation']
    if value['status'] == 'failed':
        require(gen['error'] and gen['query'] == '' and 'result' not in value, 'Invalid failure')
        if gen['input_tokens'] > CFG['max_input_tokens']:
            require(gen['error'] == 'Input exceeds limit' and not gen['output_tokens'], 'Wrong overflow')
        else:
            try:
                parse_query(arm, gen['raw'], gen['finished'])
            except ValueError as exc:
                require(str(exc) == gen['error'], 'Wrong parser failure')
            else:
                raise ValueError('Valid generation scored as failed')
        return {k: [] for k in STAGES}, None, None
    require(value['status']=='ok' and not gen['error'] and gen['input_tokens'] <= CFG['max_input_tokens']
            and 0 < gen['output_tokens'] <= CFG['max_new_tokens']
            and gen['query'] == parse_query(arm, gen['raw'], gen['finished']), 'Changed generation')
    va, vb = [np.asarray(v, dtype='<f4') for v in value['vectors']]
    a, sa = retrieve(index, va)
    b, sb = retrieve(index, vb)
    qa, qb = value['queries']
    query = qa['embedding_text'].split('\nQuery: ',1)[1]
    require(report.strip().startswith(query) and gen['query'].startswith(qb['embedding_text'].split('\nQuery: ',1)[1])
            and all(0 < q['used_tokens'] <= 512 for q in (qa, qb)), 'Changed query text')
    inp = assemble(index, a, b, report, query)
    require(value['prepared'] == digest(inp) and value['A'] == inp['A'] and value['B'] == inp['B']
            and value['AB'] == inp['paths'], 'Different search or evidence replay')
    rec = value['result']
    order, z = file_max(inp['paths'], inp['documents'], rec['chunks'])
    ranking = fuse(order, z, rec['u'], inp['prior'])
    require(rec['status']=='ok' and (order, z, ranking) == (rec['order'], rec['z'], rec['ranking'])
            and rec['cost']['max']['rows'] == len(inp['documents']) and not rec['cost']['max_reused']
            and rec['cost']['joint']['rows'] == len(order[:10]), 'Different C replay')
    eligible = [r['file_path'] for r in a if not test_role(r['file_path'])][:50]
    return dict(B=inp['B'], AB=inp['paths'], Max=order, ABC=ranking), inp, (sa, sb, eligible)


def overlap(a, b, gold, k):
    """Post hoc union diagnostic. Both channels apply identical path exclusions before top-k."""
    left, right, truth = set(a[:k]), set(b[:k]), set(gold)
    require(len(left)==len(right)==min(k,len(a)) and truth, 'Misaligned eligible sets')
    a_miss = not left.intersection(truth)
    return dict(shared=len(left & right), jaccard=len(left & right)/len(left | right),
                a_miss=int(a_miss), recovered=int(a_miss and bool(right & truth)),
                added_files=len((right-left) & truth), lost_files=len((left-right) & truth),
                union_recall=len((left | right) & truth)/len(truth))


def audit_one(job):
    row, arms, protocol, checksum, raw_hash, reference_hash = job
    pos = row['position']
    path = ONLINE / f'cases/{pos:04d}.json'
    rec = sealed(path)
    meta = {k:row[k] for k in ('position','repository','issue_id','dataset_row','before_fix_sha','query_sha256')}
    require(rec['identity'] == dict(protocol=protocol, index=checksum, order=arms, row=meta)
            and list(rec['arms']) == arms, 'Mispaired online result')
    session = check_session(ONLINE, rec, protocol)
    require(len(session['warmups']) == CFG['online']['warmup_per_arm']*2, 'Missing warmup')
    source = BUNDLE / f'retrieval/{pos:04d}.json.gz'
    require(sha(source) == raw_hash, 'Changed report')
    raw = source_json(source)
    ref = BUNDLE / f'predictions/test/cases/{pos:04d}.json'
    require(sha(ref) == reference_hash, 'Changed frozen reference')
    original = sealed(ref)
    index = load_index(index_key(row), {index_key(row):checksum})
    old = prepare_abc(raw)
    historical = {cid:scores for chunk in raw['scores'].values() for cid,*scores in chunk}
    frozen = np.array([historical[d['chunk_id']] for d in index['docs']])
    details, times, coverage = [], [], []
    common = all(v['status']=='ok' for v in rec['arms'].values())
    audit = dict(position=pos, repository=row['repository'], frozen_status=raw['status'])
    first = None
    for arm in CFG['arms']:
        value = rec['arms'][arm]
        ranks, inp, scores = replay_arm(value, arm, raw['report'], index)
        times.append(timing_case(row, rec, arm, value))
        for stage, order in ranks.items():
            retrieved = len(set(order[:50]).intersection(row['gold']))
            details.append(dict(position=pos, repository=row['repository'], arm=arm, stage=stage,
                                status=value['status'], **score_ranking(value['status'], order, row['gold']),
                                Top50=int(retrieved>0), **{'Recall@50':retrieved/len(row['gold'])}))
        if inp is not None:
            if common:
                for k in (10,50):
                    coverage.append(dict(position=pos, repository=row['repository'], arm=arm, k=k,
                                         **overlap(scores[2],inp['B'],row['gold'],k)))
            if first is not None:
                require(first == (value['queries'][0], value['vectors'][0], inp['A']),
                        'A differs between paired arms')
            first = value['queries'][0], value['vectors'][0], inp['A']
            error = float(np.max(np.abs(scores[0]-frozen[:,0])))
            require(error < 2e-5, 'Wrong A retrieval')
            audit.update(A_error=error, A_equal=int(inp['A']==old['A']))
        if arm == 'hypothesis':
            same = raw['status']==value['status']=='ok'
            same_query = same and value['generation']['query'] == '\n'.join(
                raw['hypothesis'][k] for k in ('context','functionality','logic'))
            error = float(np.max(np.abs(scores[1]-frozen[:,1]))) if same_query else None
            require(error is None or error < 2e-5, 'Wrong hypothesis retrieval')
            audit.update(status=value['status'], query_equal=int(same_query) if same else None, B_error=error,
                         B_equal=int(inp['B']==old['B']) if same else None,
                         AB_equal=int(inp['paths']==old['paths']) if same else None,
                         evidence_equal=int(inp['documents']==old['documents']) if same else None,
                         ABC_equal=int(ranks['ABC']==original['ranking']) if same else None,
                         head_equal=int(ranks['ABC'][:10]==original['ranking'][:10]) if same else None,
                         original_AP=score_ranking(raw['status'], original['ranking'], row['gold'])['MAP@10'],
                         rerun_AP=details[-1]['MAP@10'])
    return sha(path), details, times, audit, coverage


def query_tables(cases, times):
    successful = Counter(r['position'] for r in cases if r['stage']=='ABC' and r['status']=='ok')
    common = {pos for pos, n in successful.items() if n==len(CFG['arms'])}
    token_count = {(t['position'],t['arm']):t['B_tokens'] for t in times}
    similar = {p for p in common if abs(token_count[p,'hypothesis']-token_count[p,'rewrite'])
               <= CFG['max_length_gap']}
    projects = sorted({r['repository'] for r in cases})
    rows, tests = [], []
    for scope, positions in [('all',None), ('common',common), ('similar_length',similar)]:
        selected = cases if positions is None else [r for r in cases if r['position'] in positions]
        if not selected and scope == 'similar_length':
            continue
        contrasts = {}
        for stage in STAGES:
            groups = {}
            for arm in CFG['arms']:
                group = groups[arm] = [r for r in selected if r['arm']==arm and r['stage']==stage]
                require(len(group)==len({r['position'] for r in group})
                        == (CFG['reports'] if scope=='all' else len(positions)), 'Unpaired coverage')
                for repo in ['all', *projects] if scope=='all' else ['all']:
                    sample = group if repo=='all' else [r for r in group if r['repository']==repo]
                    rows.append(dict(method=arm+'_'+stage, scope=scope, repository=repo, n=len(sample),
                                     failed_by_seed=sum(r['status']=='failed' for r in sample),
                                     **{k:mean(r[k] for r in sample) for k in (*FIELDS,'Top50','Recall@50')}))
            left, right = groups['hypothesis'], groups['rewrite']
            require([r['position'] for r in left] == [r['position'] for r in right], 'Unpaired reports')
            if stage in CFG['contrasts']:
                contrasts[stage] = [a['MAP@10']-b['MAP@10'] for a,b in zip(left,right, strict=True)]
        if scope != 'similar_length':
            tests.extend(dict(scope=scope, **s) for s in paired(contrasts, [r['repository'] for r in left],
                                                                CFG['statistics']))
    return rows, tests


def export(out, tables, audit_name, metadata):
    for name, rows in tables.items():
        write_csv(out / f'{name}.csv', rows)
    write_json(out / audit_name, dict(**metadata, files={
        f'{name}.csv':sha(out / f'{name}.csv') for name in tables}))


def report_online(out, workers):
    manifest = verify(registration())
    protocol = ONLINE / 'protocol.json'
    info = read(protocol)
    order = schedule()
    require(info['config'] == CFG and info['prompts'] == PROMPTS and info['order'] == digest(order)
            and info['indices'] == sha(OUT / 'indices.json') and info['manifest'] == sha(BUNDLE / 'manifest.json')
            and info['code'] == sha(Path(online.__file__))
            and info['builder'] == sha(Path(online.__file__).with_name('prepare_e5_index.py')),
            'Unexpected online protocol')
    indices = read(OUT / 'indices.json')
    rows = checked(BUNDLE / 'data/test.json', manifest['data/test.json'])
    summary = checked(BUNDLE / 'predictions/test/summary.json', manifest['predictions/test/summary.json'])
    arms = {r['position']:a for r,a in order}
    jobs = [(r, arms[r['position']], sha(protocol), indices[index_key(r)],
             manifest[f"retrieval/{r['position']:04d}.json.gz"], summary['checksums'][str(r['position'])])
            for r in rows]
    require(len(list((ONLINE/'cases').glob('*.json'))) == len(rows) == CFG['reports'], 'Incomplete online set')
    hashes, cases, times, audit, overlap_cases = [], [], [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, (checksum, scores, costs, check, coverage) in enumerate(pool.map(audit_one,jobs),1):
            hashes.append(checksum)
            cases.extend(scores)
            times.extend(costs)
            audit.append(check)
            overlap_cases.extend(coverage)
            if i%100==0:
                print('replayed',i,flush=True)
    results, tests = query_tables(cases, times)
    latency = []
    for arm in CFG['arms']:
        group = [t for t in times if t['arm']==arm]
        ok = [r for r in group if r['status']=='ok']
        for phase in TIMES:
            latency.append(timing(arm, phase, [r[phase] for r in ok],
                                  max(r['peak_mib'] for r in ok) if phase=='total' else ''))
        latency.append(timing(arm, 'total_all', [r['total'] for r in group],max(r['peak_mib'] for r in group)))
    by_arm = {(t['position'], t['arm']):t for t in times}
    common = [r for r in rows if all(by_arm[r['position'],a]['status']=='ok' for a in CFG['arms'])]
    overlap_summary = []
    for k in (10,50):
        for arm in CFG['arms']:
            group = [r for r in overlap_cases if r['arm']==arm and r['k']==k]
            require([r['position'] for r in common] == [r['position'] for r in group], 'Overlap sample differs')
            overlap_summary.append(dict(arm=arm, k=k, n=len(group),
                **{f:mean(r[f] for r in group) for f in ('shared','jaccard','union_recall')},
                **{f:sum(r[f] for r in group) for f in ('a_miss','recovered','added_files','lost_files')}))
    totals = {a: [by_arm[r['position'], a]['total'] for r in common] for a in CFG['arms']}
    ratios = [time_ratio('hypothesis', 'rewrite', totals['hypothesis'], totals['rewrite'],
                         [r['repository'] for r in common])]
    sessions = [sealed(ONLINE/'sessions'/s) for s in sorted({r['session'] for r in times})]
    receipt = dict(protocol=info, case_hashes_digest=digest(hashes), reports=len(rows), indices=len(indices),
                   sessions=sessions, frozen_MAP=mean(r['original_AP'] for r in audit),
                   rerun_MAP=mean(r['rerun_AP'] for r in audit))
    require(math.isclose(receipt['frozen_MAP'], registration()['results']['test']['metrics']['MAP@10'],
                         abs_tol=1e-12), 'Changed original MAP')
    export(out, {'query':results, 'query-cases':cases, 'query-paired':tests, 'online-timing':latency,
                 'online-ratio':ratios, 'query-overlap':overlap_summary, 'query-overlap-cases':overlap_cases,
                 'online-cases':times, 'online-replay':audit}, 'online-audit.json',receipt)
    print(tests, latency, flush=True)


def report_capacity(out):
    dest = capacity.DEST
    plan = capacity.PLAN
    protocol = dest / 'protocol.json'
    info = read(protocol)
    chosen, warmup, tasks = capacity.inputs()
    require(info == dict(plan=plan, seed=CFG['seed'], positions=chosen, warmup=warmup,
                         workload={str(p):digest(v) for p,v in tasks.items()}, hardware=info['hardware'],
                         manifest=sha(BUNDLE / 'manifest.json'), code=sha(Path(capacity.__file__)),
                         timing=sha(Path(online.__file__))), 'Capacity inventory differs')
    by_pos = {r['position']:r for r in SWEProtocol().reports('test')}
    costs, hashes, inputs, outputs, models = [], [], {}, {}, {}
    for trial, name, order in capacity.jobs(chosen):
        folder = dest / f'pass{trial}' / name
        model = read(folder / 'model.json')
        require(model==models.setdefault(name,model) and model['name']==name
                and model['identity']['dtype']=='torch.bfloat16'
                and read(folder/'complete.json') == dict(protocol=sha(protocol),n=len(order)), 'Missing pass')
        for j,pos in enumerate(order,1):
            path = folder/f'{pos:04d}.json'
            record = sealed(path)
            hashes.append(sha(path))
            session = check_session(folder, record, sha(protocol))
            require(len(session['warmups']) == plan['warmup']
                    and record['identity']==dict(protocol=sha(protocol), position=pos, order=j,
                    workload=info['workload'][str(pos)], model=sha(folder/'model.json'),trial=trial),
                    'Mispaired capacity case')
            z,u = record['max'],record['joint']
            load = (z['tokens'],u['tokens'],z['rows'],u['rows'])
            require(load==inputs.setdefault(pos,load) and z['rows']==len(tasks[pos]['chunks'])
                    and u['rows']==len(tasks[pos]['joint'])==10 and record['wall_s'] >= z['seconds']+u['seconds']
                    and record['peak_mib']>0, 'Different token workloads or broken timing')
            key = (name,pos)
            require(outputs.setdefault(key, record['outputs'])==record['outputs'], 'Inconsistent repeat scores')
            costs.append(dict(position=pos,repository=by_pos[pos]['repository'],method=name,trial=trial,
                         order=j,workload=record['identity']['workload'],max_rows=z['rows'],joint_rows=u['rows'],
                         max_tokens=z['tokens'],joint_tokens=u['tokens'],max=z['seconds'],joint=u['seconds'],
                         both=z['seconds']+u['seconds'],wall_s=record['wall_s'],peak_mib=record['peak_mib']))
    keys = ('tokenizer.json','tokenizer_config.json')
    require(len({tuple(m['identity']['files_sha256'][k] for k in keys) for m in models.values()})==1
            and len({(m['identity']['prompt_prefix'],m['identity']['prompt_suffix']) for m in models.values()})==1
            and models['E5']['adapter']==registration()['C']['adapter_sha256']
            and all(m['adapter'] is None for n,m in models.items() if n!='E5'), 'Different prompt, tokens or LoRA')
    summaries, both = [], {}
    for name in plan['models']:
        group = defaultdict(list)
        for row in costs:
            if row['method']==name:
                group[row['position']].append(row)
        require(set(group)==set(chosen) and all(len(g)==plan['passes'] for g in group.values()),'Missing cases')
        for phase in ('max','joint','both'):
            values = [mean(row[phase] for row in group[p]) for p in chosen]
            peak = max(r['peak_mib'] for r in costs if r['method']==name)
            summaries.append(timing(name, phase, values, peak if phase=='both' else '', plan['passes']))
            if phase == 'both':
                both[name] = values
    ratios = [time_ratio(m, ref, both[m], both[ref], [by_pos[p]['repository'] for p in chosen])
              for m,ref in [('E5','0.6B'), ('4B','0.6B'), ('8B','0.6B'), ('4B','E5'), ('8B','E5')]]
    metadata = dict(protocol=info, models={k:dict(identity=v['identity']['files_sha256'], adapter=v['adapter'],
                    torch=v['identity']['torch'], transformers=v['identity']['transformers'],
                    parameters=v['identity']['parameter_count']) for k,v in models.items()},
                    cases=len(costs),case_hashes_digest=digest(hashes),exact_repeats=len(outputs))
    export(out,{'matched-cases':costs, 'matched-timing':summaries,
                'matched-ratios':ratios},'matched-audit.json',metadata)
    print(summaries,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('online','capacity'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--output', type=Path, default=DOC)
    args = parser.parse_args()
    if args.stage=='online':
        report_online(args.output,args.workers)
    else:
        report_capacity(args.output)
