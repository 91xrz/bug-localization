"""Verify cached Max and Joint predictions before exposing any report-level statistics."""
import math
import multiprocessing
from time import time

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.retrieval.embeddings import digest
from .cohort import fields, mean
from .common import check, receipt, reports, save
from .infer import MAIN, PRED, case_path, verify_case
from .replay import METRICS, orders, read_proofs, scored, timing
from .retrieve import paths
from .rq3_queue import CACHE, CONFIG

# Internal arrays use zero-based positions in the original A ranking. CSV exports use one-based ranks.
def one(task):
    ref,proof,hashes = task
    split,runs = _active
    row = ref['dataset_row']
    path = paths('S3',split,row)[1]
    check(proof['row']==row and sha256_file(path)==proof['candidate'],path)
    inp = read_json(path)['input']
    pool = inp['paths']
    index = {p:i for i,p in enumerate(pool)}
    prior = [inp['prior'][p] for p in pool]
    check(digest(inp)==proof['input'] and inp['status']=='ok' and len(index)==len(pool)<=50 and
          all(0<=p<=1 for p in prior) and prior==sorted(prior,reverse=True),row)
    models = {}
    for name,(done,live) in runs.items():
        path = case_path('S3',split,name,ref)
        check(sha256_file(path)==hashes[name],path)
        saved = read_json(path)
        pred = verify_case(ref,inp,saved,done['context'],name)
        # Reconstruct the Max over every saved chunk and the fused order independently.
        ranks = orders(inp,pred)
        order = ranks['Max']
        models[name] = dict(order=[index[p] for p in order], z=[pred['z'][p] for p in order],
                            u=[pred['u'][p] for p in order[:10]], full=[index[p] for p in ranks['Full']],
                            times=timing(saved,live), source=hashes[name])
    return dict(**fields(ref),input_sha256=proof['input'],gold=ref['gold'],pool=pool,prior=prior,models=models)


def load(part, *, rebuild=False):
    check(part in ('validation','cached','controls','teacher'),part)
    split = 'validation' if part=='validation' else 'test'
    refs = reports(split)
    proofs,runs = read_proofs('S3',split,refs,stage=None if part=='validation' else 'rq3-'+part)
    root = CACHE/'replay'/part
    source = {name:sha256_file(PRED/'S3'/split/name/'complete.json') for name in runs}
    context = digest([sha256_file(CONFIG),source,proofs])
    dest = root/'cases.json.gz'
    marker = root/'complete.json'
    if marker.exists() and not rebuild:
        done = read_json(marker)
        check(context==done['context'] and sha256_file(dest)==done['sha256'],dest)
        return read_json(dest)
    global _active
    _active = split,runs
    started = time()
    tasks = ((r,p,{name:d['case_sha256'][i] for name,(d,_) in runs.items()})
             for i,(r,p) in enumerate(zip(refs,proofs,strict=True)))
    cases = []
    with multiprocessing.get_context('fork').Pool(4) as pool:
        for i,item in enumerate(pool.imap(one,tasks,chunksize=4),1):
            cases.append(item)
            if i%200==0 or i==len(refs):
                print('Replay',part,i,'/',len(refs),round(time()-started,2),flush=True)
    for name,(done,_) in runs.items():
        times = [case['models'][name]['times'] for case in cases]
        check(done['success']==len(refs)==len(times) and done['failed']==0 and
              math.isclose(sum(t['total'] for t in times),done['request_seconds'],abs_tol=1e-7) and
              max(t['allocated'] for t in times)==done['peak_allocated'] and
              max(t['reserved'] for t in times)==done['peak_reserved'],name)
    save(dest,cases)
    save(marker,receipt(started,success=len(cases),failed=0,context=context,source=source,sha256=sha256_file(dest)))
    return cases


def reweight(order,z,u,p, *, wz,wu,wp,h):
    """z, u are in Max order. p is in A order. Ties inherit Max order."""
    n = min(h,len(order))
    check(len(z)==len(order)==len(p) and len(u)>=n and 1<=h<=50,'Incomplete admission')
    return [order[i] for i in sorted(range(n),key=lambda i:-(wz*z[i]+wu*u[i]+wp*p[order[i]]))]+order[n:]


def combinations(record):
    m = record['models'][MAIN]
    order,z,u = (m[k] for k in ('order','z','u'))
    p = record['prior']
    def rank(wz,wu,wp):
        return reweight(order,z,u,p,wz=wz,wu=wu,wp=wp,h=10)
    # A order explicitly resolves prior ties exactly as in the published M row.
    result = dict(M=sorted(order[:10])+order[10:],Max=order,Joint=rank(0,1,0),
                  NoJoint=rank(.75,0,4),NoPrior=rank(.75,.25,0),NoMax=rank(0,.25,4),
                  Full=rank(.75,.25,4))
    check(result['Full']==m['full'] and all(sorted(v[:10])==sorted(order[:10]) and
          v[10:]==order[10:] for v in result.values()),record['position'])
    return result


def evaluate(records,rankings,split='test'):
    """Check permutations and retain full denominators, then compare to the frozen SWE scorer."""
    protocol = SWEProtocol()
    result = {}
    for name,orders_ in rankings.items():
        named = []
        cases = []
        for r,order in zip(records,orders_,strict=True):
            pool = r['pool']
            check(sorted(order)==list(range(len(pool))), (r['position'],name))
            ranking = [pool[i] for i in order]
            cases.append(scored(ranking,r['gold']))
            named.append(dict(**fields(r),status='ok',ranking=ranking,gold=r['gold']))
        official = protocol.summarize(split,named)
        check(official['failed']==0 and all(math.isclose(mean([c['metrics'][k] for c in cases]),v,
              abs_tol=1e-12) for k,v in official['metrics'].items()),name)
        result[name] = {k:[c['metrics'][k] for c in cases] for k in METRICS}
    return result


def source_rankings(records):
    result = {}
    for name in records[0]['models']:
        for key,prefix in (('order','Max-'),('full','')):
            result[prefix+name] = [r['models'][name][key] for r in records]
    return result


def terms_rankings(records):
    results = [combinations(r) for r in records]
    return {name:[d[name] for d in results] for name in results[0]}


def add_means(metrics, arms):
    for arm in arms:
        for prefix in ('','Max-'):
            a,b = (metrics[f'{prefix}{arm}-{seed}'] for seed in (20261203,20261204))
            metrics[prefix+arm+'-mean'] = {k:[(x+y)/2 for x,y in zip(a[k],b[k],strict=True)] for k in METRICS}


if __name__=='__main__':
    from .rq3_queue import preflight
    preflight()
    for part in ('validation','cached'):
        load(part,rebuild=True)
