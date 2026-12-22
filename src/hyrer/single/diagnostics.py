"""Trace every gold path and top prediction to retrieval, admission and fusion."""
from collections import defaultdict
import math
from statistics import median

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from .common import check, CFG, WORK
from .infer import MAIN, PRED, case_path
from .retrieve import DEST, paths


def aggregation_leaders(ref, raw):
    """Check the registered LSE directly and describe the three winning files."""
    t = CFG['retrieval']['aggregation_temperature']
    check(t == .1, 'Only the prespecified temperature is audited here')
    scores, ranks = raw['scores'], raw['rankings']
    # For cosine in [-1, 1] at T=.1, the unshifted formula is safe. It
    # provides an independent check on the implementation's max shift.
    error = 0.
    for path,value in ranks['normalized_logsumexp']:
        pairs = scores[path]
        direct = t * math.log(math.fsum(math.exp(s/t) for _,s in pairs)/len(pairs))
        error = max(error,abs(value-direct))
    check(error < 1e-12, ('Normalized LogSumExp',ref['position'],error))
    reference = ranks['max'][0][0] if scores else ''
    for method in ('max','top3_mean','normalized_logsumexp'):
        path, score = ranks[method][0] if scores else ('',None)
        values = [s for _,s in scores.get(path,())]
        yield dict(position=ref['position'], dataset_row=ref['dataset_row'], repository=ref['repository'],
                   issue_id=ref['issue_id'], method=method, path=path, chunks=len(values),
                   score=score, best_cosine=max(values,default=None), top1_hit=int(path in ref['gold']),
                   same_path_as_max=int(path==reference), max_hit=int(reference in ref['gold']),
                   max_abs_error=error if method=='normalized_logsumexp' else None)


def leader_summary(leader_rows, data):
    result = []
    for method in ('max','top3_mean','normalized_logsumexp'):
        rows = [r for r in leader_rows if r['method']==method]
        key = 'A' if method=='max' else method
        for r,ref,case in zip(rows,data.refs,data.cases[key],strict=True):
            check(r['position']==ref['position'] and r['path']==next(iter(case['ranking']),'')
                  and r['top1_hit']==case['metrics']['Top1'], (method,r['position']))
        result.append(dict(method=method, n=len(rows), first_hits=sum(r['top1_hit'] for r in rows),
                           median_chunks=median(r['chunks'] for r in rows),
                           one_chunk=sum(r['chunks']==1 for r in rows),
                           same_path_as_max=sum(r['same_path_as_max'] for r in rows),
                           gained=sum(r['top1_hit']>r['max_hit'] for r in rows),
                           lost=sum(r['top1_hit']<r['max_hit'] for r in rows),
                           max_abs_error=max((r['max_abs_error'] for r in rows if r['max_abs_error'] is not None),
                                             default=None)))
    return result


def evidence_rows(data, leaders=None):
    audited = {r['position']:r for r in read_json(WORK/'inventory/label-audit.json.gz')
               if r['split']==data.split}
    proofs = read_json(DEST/'S3'/data.split/'complete.json')['rows']
    scores = read_json(PRED/'S3'/data.split/MAIN/'complete.json')['case_sha256']
    for i,(ref,proof,checksum) in enumerate(zip(data.refs,proofs,scores,strict=True)):
        raw, inp = paths('S3',data.split,ref['dataset_row'])
        source = case_path('S3',data.split,MAIN,ref)
        check(sha256_file(raw) == proof['raw'] and sha256_file(inp) == proof['candidate']
              and sha256_file(source) == checksum, source)
        raw = read_json(raw)
        if leaders is not None:
            leaders.extend(aggregation_leaders(ref, raw))
        inp = read_json(inp)['input']
        prediction = read_json(source)['prediction']
        top = raw['rankings']['max']
        a = {p:rank for rank,(p,_) in enumerate(top,1)}
        mx = {p:rank for rank,p in enumerate(prediction['order'],1)}
        final = {p:rank for rank,p in enumerate(prediction['ranking'],1)}
        check(data.cases['Full'][i]['ranking'] == prediction['ranking'] and
              inp['paths'] == data.cases['A'][i]['ranking'], source)
        documents = defaultdict(list)
        for d,value in zip(inp['documents'],prediction['chunks'],strict=True):
            documents[d['file_path']].append((d['chunk_id'],value))
        original = audited[ref['position']]
        labels = ref['gold']
        chosen = dict.fromkeys(labels + inp['paths'][:1] + prediction['order'][:1] + prediction['ranking'][:1])
        for path in chosen:
            z = prediction['z'].get(path)
            u = prediction['u'].get(path)
            p = inp['prior'].get(path)
            value = .75*z+.25*u+4*p if u is not None else None
            selected = documents[path]
            scope = ('missing' if path in original['missing'] else
                     'other' if path in original['other'] else
                     'test_role' if path in original['filtered'] else
                     'outside_pool' if path not in mx else
                     'outside_head' if path not in prediction['u'] else 'head')
            check((path in a) == (scope not in ('missing','other','test_role'))
                  and (path in mx) == bool(selected) == (path in final)
                  and (u is None) == (mx.get(path,51)>10)
                  and (not selected or max(x[1] for x in selected)==z), (ref['position'],path))
            yield dict(position=ref['position'],dataset_row=ref['dataset_row'],repository=ref['repository'],
                       issue_id=ref['issue_id'], path=path, gold=int(path in labels), scope=scope,
                       A_rank=a.get(path), Max_rank=mx.get(path), Full_rank=final.get(path),
                       cosine=top[a[path]-1][1] if path in a else None, z=z, u=u, p=p, fused=value,
                       selected_ids=[x[0] for x in selected], selected_logits=[x[1] for x in selected])
