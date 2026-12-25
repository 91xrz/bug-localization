"""Read-only replay of saved predictions and CPU-only counterfactual orderings."""
import argparse
from collections import defaultdict
import math
import multiprocessing
from time import time

from hyrer.config import read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import score_ranking, SWEProtocol, FIELDS
from hyrer.retrieval.embeddings import digest
from .audit import AUDIT
from .common import CFG, EXP, SIZES, WORK, check, reports, receipt, save
from .infer import (ARMS, CAPACITY, MAIN, PRED, FREEZE, settings, verify_case, case_path)
from .retrieve import DEST, identity, paths

REPLAY = WORK/'replay'
METRICS = (*FIELDS, 'Top50', 'Recall@50')
INTERNAL = ('A', '0.6B', 'M', 'Max', 'Full', '4B', '8B')
FIXED = ('M', 'Max', 'NoJoint', 'NoPrior', 'Full')
STAGES = ('query', 'retrieval', 'max', 'joint', 'fusion', 'total')


def models(mode, split):
    if mode == 'S3' and split == 'test':
        return (*CAPACITY, *(m for m in ARMS if m != MAIN))
    check((mode, split) in [('S0', 'test'), ('S1', 'test'), ('S2', 'test'), ('S3', 'ghrb'),
                           ('S3', 'validation')], (mode, split))
    return (MAIN,)


def scored(ranking, gold, status='ok'):
    check(len(ranking) == len(set(ranking)) <= 50, 'Invalid candidate set')
    metrics = score_ranking(status, ranking, gold)
    labels = set(gold)
    hit_ranks = [i for i, path in enumerate(ranking, 1) if path in labels]
    first = hit_ranks[0] if hit_ranks else 0  # 0 means absent, never rank zero
    metrics.update(Top50=int(bool(first)), **{'Recall@50': len(hit_ranks) / len(labels)})
    check(metrics['Top1'] == (first == 1) and metrics['Top10'] == (0 < first <= 10)
          and metrics['MAP@10'] <= metrics['Recall@10'] <= metrics['Recall@50'] <= 1
          and metrics['MRR@10'] == (1/first if 0 < first <= 10 else 0), ranking[:1])
    return dict(ranking=ranking, first_rank=first, first_path=ranking[first-1] if first else '',
                status=status, hits=hit_ranks, metrics=metrics)


def orders(inp, out):
    """Independently reconstruct Max, single-evidence and fixed-head rankings."""
    paths_in_pool = inp['paths']
    p = inp['prior']
    a_rank = {path: i for i, path in enumerate(paths_in_pool)}
    per_path = defaultdict(list)
    by_id = {d['chunk_id']: s for d, s in zip(inp['documents'], out['chunks'], strict=True)}
    check(len(by_id) == len(out['chunks']) and all(math.isfinite(s) for s in by_id.values()),
          'Bad chunk score list')
    for doc in inp['documents']:
        per_path[doc['file_path']].append(by_id[doc['chunk_id']])
    first = {path: per_path[path][0] for path in paths_in_pool}
    z = {path: max(per_path[path]) for path in paths_in_pool}
    order = sorted(paths_in_pool, key=lambda path: -z[path])
    single = sorted(paths_in_pool, key=lambda path: -first[path])
    head, tail, u = order[:10], order[10:], out['u']
    check(z == out['z'] and order == out['order'] and set(head) == u.keys()
          and all(math.isfinite(s) for s in u.values()), 'Invalid Max or Joint')
    def rerank(score):
        return sorted(head, key=lambda path: -score(path)) + tail
    result = {
        'Single': single, 'M': sorted(head, key=a_rank.get) + tail, 'Max': order,
        'NoJoint': rerank(lambda f: .75*z[f] + 4*p[f]),
        'NoPrior': rerank(lambda f: .75*z[f] + .25*u[f]),
        'Full': rerank(lambda f: .75*z[f] + .25*u[f] + 4*p[f])
    }
    check(result['Full'] == out['ranking'], 'Offline fused ranking differs from online ranking')
    for method in FIXED:
        check(set(result[method][:10]) == set(head) and result[method][10:] == tail, method)
    return result


def timing(saved, online):
    t = saved['timings']
    values = {k: t[k+'_seconds'] for k in STAGES}
    check(all(math.isfinite(x) and x >= 0 for x in values.values())
          and values['total'] > 0 and saved['peak_reserved'] >= saved['peak_allocated'] > 0,
          'Invalid timings or memory')
    values['scoring'] = values['max'] + values['joint']
    values['other'] = values['total'] - sum(values[k] for k in STAGES[:-1])
    check(values['other'] >= -1e-8 and bool(values['query']) == online
          and bool(values['retrieval']) == online, saved['model'])
    if saved['model'] == 'A':
        check(not values['scoring'] and not values['fusion'], 'Unexpected A reranking')
    elif saved['prediction']['ranking']:
        check(values['max'] > 0 and values['joint'] > 0 and math.isclose(
            values['scoring']+values['fusion'], saved['prediction']['scoring_seconds'], abs_tol=1e-8),
            'Incomplete reranking timings')
    return dict(**values, allocated=saved['peak_allocated'], reserved=saved['peak_reserved'])


def read_proofs(mode, split, rows, stage=None):
    check(FREEZE.exists() and read_json(FREEZE)['trials'] == 1, 'No confirmed development protocol')
    audit = read_json(AUDIT/f'{mode}-{split}.json')
    source = DEST/mode/split/'complete.json'
    check(audit['cohort_sha256'] == sha256_file(source) and audit['success'] == SIZES[split]
          and not audit['failed'] and audit['config_sha256'] == digest(CFG), source)
    runs = {}
    hardware = encoder = None
    names = models(mode, split)
    if stage == 'ghrb-supplement':
        from .ghrb_queue import EXTRA
        check((mode, split) == ('S3', 'ghrb'), 'GHRB supplement needs frozen Java candidates')
        names = (MAIN, *EXTRA)
    elif stage in ('rq3-cached', 'rq3-controls', 'rq3-teacher'):
        from .infer import CONTROLS
        check((mode,split)==('S3','test'), 'Supplementary ablations use frozen S3 test inputs')
        names = {
            'rq3-cached': ('0.6B', *ARMS),
            'rq3-controls': CONTROLS,
            'rq3-teacher': ('4B',),
        }[stage]
    elif stage:
        check((mode,split) == ('S3','test') and stage in ('rq1','rq3'), 'Invalid intermediate replay')
        names = ('A', MAIN) if stage == 'rq1' else ('A','0.6B',*ARMS)
    for name in names:
        cfg, adapter = settings(mode, split, name)
        base = PRED/mode/split/name
        protocol = read_json(base/'protocol.json')
        done = read_json(base/'complete.json')
        live = mode == 'S3' and split == 'test' and name in CAPACITY
        check(protocol['cohort_sha256'] == audit['cohort_sha256'] and
              protocol['lock_sha256'] == (None if split == 'validation' else sha256_file(FREEZE)) and
              protocol['warmup'] == [r['dataset_row'] for r in rows[:EXP['warmups']]] and
              protocol['fusion'] == CFG['fusion'] and protocol['adapter_sha256'] == adapter and
              protocol['config'] == cfg and protocol['online'] == live and
              (protocol['mode'], protocol['split'], protocol['model']) == (mode, split, name) and
              done['model'] == name and done['protocol_sha256'] == sha256_file(base/'protocol.json')
              and done['config_sha256'] == digest(CFG) and done['context'] == digest(protocol)
              and done['hardware'] == protocol['hardware'] and
              done['success'] + done['failed'] == len(done['case_sha256']) == len(rows), base)
        if live:
            if hardware is None:
                hardware, encoder = protocol['hardware'], protocol['encoder']
            check(protocol['hardware'] == hardware and protocol['encoder'] == encoder and encoder
                  and cfg['batch_size'] == 8 and cfg['joint_batch_size'] == 4,
                  'Online hardware, encoder or batching changed')
        runs[name] = (done, live)
    return read_json(source)['rows'], runs


def one(item):
    i, row, proof = item
    mode, split, runs = _active
    rawpath, inpath = paths(mode, split, row['dataset_row'])
    check(proof['row'] == row['dataset_row'] and proof['candidate'] == sha256_file(inpath), inpath)
    inp = read_json(inpath)['input']
    check(digest(inp) == proof['input'], inpath)
    ranks, times = {'A': inp['paths']}, {}
    for name, (done, live) in runs.items():
        path = case_path(mode, split, name, row)
        check(done['case_sha256'][i] == sha256_file(path), path)
        saved = read_json(path)
        pred = verify_case(row, inp, saved, done['context'], name)
        times[name] = timing(saved, live)
        if name == MAIN:
            alternatives = orders(inp, pred)
            if mode == 'S3' and split == 'test':
                ranks.update(alternatives)
            elif split == 'validation':
                ranks.update(Max=alternatives['Max'], Full=pred['ranking'])
            else:
                ranks['Full'] = pred['ranking']
        elif name != 'A':
            ranks[name] = orders(inp, pred)['Full'] if split == 'ghrb' else pred['ranking']
    cases = {name: scored(r, row['gold'], inp['status']) for name, r in ranks.items()}
    for name, result in cases.items():
        check(set(ranks[name]) == set(inp['paths']) and
              all(result['metrics'][m] == cases['A']['metrics'][m] for m in ('Top50', 'Recall@50')),
              (name, row['dataset_row']))
    if mode == 'S3' and split == 'test':
        for name in FIXED:
            check(all(cases[name]['metrics'][m] == cases['Max']['metrics'][m]
                      for m in ('Top10', 'Recall@10')), (name, row['dataset_row']))
    if mode == 'S3':
        check(sha256_file(rawpath) == proof['raw'], rawpath)
        raw = read_json(rawpath)['rankings']
        check(inp['paths'] == [p for p, _ in raw['max'][:50]], rawpath)
        for method in ('top3_mean', 'normalized_logsumexp'):
            cases[method] = scored([p for p, _ in raw[method][:50]], row['gold'], inp['status'])
    return dict(identity=identity(row), labels_sha256=row['labels_sha256'], position=row['position'],
                input_sha256=proof['input'], chunk_ids=[d['chunk_id'] for d in inp['documents']],
                cases=cases, times=times)


def verify_results(records, rows, split, runs):
    for name, (done, _) in runs.items():
        times = [r['times'][name] for r in records]
        check(math.isclose(sum(t['total'] for t in times), done['request_seconds'], abs_tol=1e-7)
              and max(t['allocated'] for t in times) == done['peak_allocated']
              and max(t['reserved'] for t in times) == done['peak_reserved'], name)
        alias = 'Full' if name == MAIN else name
        check(done['failed'] == sum(r['cases'][alias]['status'] != 'ok' for r in records), name)
    if split != 'ghrb':
        protocol = SWEProtocol()
        for name in records[0]['cases']:
            raw = [dict(identity(row), position=row['position'], labels_sha256=row['labels_sha256'],
                        status=r['cases'][name]['status'], ranking=r['cases'][name]['ranking'],
                        gold=row['gold']) for row, r in zip(rows, records, strict=True)]
            official = protocol.summarize(split, raw)
            for field in FIELDS:
                score = math.fsum(r['cases'][name]['metrics'][field] for r in records)/len(records)
                check(math.isclose(score, official['metrics'][field], abs_tol=1e-13), field)
            if split == 'validation' and name in ('A', 'Max', 'Full'):
                key = 'BLRanker' if name == 'Full' else name
                check(read_json(FREEZE)['metrics'][key] == official, 'Development replay drift')


def build(mode, split, workers=4, *, stage=None):
    global _active
    started = time()
    rows = reports(split)
    proofs, runs = read_proofs(mode, split, rows, stage)
    _active = mode, split, runs
    records = []
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        tasks = zip(range(len(rows)), rows, proofs, strict=True)
        for i, record in enumerate(pool.imap(one, tasks, chunksize=3), 1):
            records.append(record)
            if i % 100 == 0:
                print('Replaying', mode, split, i, round(time()-started, 1), flush=True)
    verify_results(records, rows, split, runs)
    dest = WORK/'verified'/stage if stage else REPLAY/mode/split
    save(dest/'cases.json.gz', records)
    save(dest/'complete.json', receipt(started, mode=mode, split=split, success=len(rows), failed=0,
         file_sha256=sha256_file(dest/'cases.json.gz'), cohort_sha256=sha256_file(DEST/mode/split/'complete.json'),
         development_sha256=sha256_file(FREEZE), sources={
             name: sha256_file(PRED/mode/split/name/'complete.json') for name in runs}))
    print('Verified', mode, split, len(rows), list(runs), flush=True)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=PREFIX_MODES)
    parser.add_argument('split', choices=('test', 'validation', 'ghrb'))
    args = parser.parse_args()
    build(args.mode, args.split)
