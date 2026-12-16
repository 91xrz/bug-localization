"""Reconstruct G5 support chains and verify their score-to-rank effect independently."""
from pathlib import Path
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from rghr_prepare import OUT, ROOT, read, save, sha
from bug_localization.rghr import Ranking


def trace(meta):
    n=meta['position']
    f=f'{n:04d}.json'
    origin=ROOT/'results/b_lightweight/20261122_v1/inputs'/f
    p=OUT/'rankings/graph1'/f
    if sha(p)!=p.with_suffix('.sha256').read_text().strip():
        raise ValueError('Unsealed input')
    item=read(p)
    if item['meta']!=meta or sha(origin)!=item['provenance']['source']:
        raise ValueError('Mismatched source')
    r=Ranking(read(origin))
    raw=item['traces']['G5']
    positives=np.zeros(r.n)
    for j,row in raw.items():
        i=r.index[row[0]]
        if row[2]!=r.paths[int(j)] or i>=5 or abs(row[8]-min(row[5:7])*row[7])>1e-12:
            raise ValueError('Invalid witness')
        positives[int(j)]=r.H[int(j)]*row[8]
    report=[]
    for strength in (.1,.25,.5):
        method='G5@'+str(strength)
        new=r.H*(1-strength)+strength*positives if positives.any() else r.h
        order=sorted(range(r.n),key=lambda i:(-new[i],i))
        if [r.paths[j] for j in order[:50]]!=item['methods'][method]['B']:
            raise ValueError('Gain traces cannot reconstruct original G5')
        for final,j in enumerate(order[:50],1):
            if j+1<=final:
                continue
            src,fn,dst,gn,line,fv,lv,w,score=raw[str(j)]
            report.append(dict(method=method,before=j+1,after=final,entered50=j>=50,
                               seed=src,seed_rank=r.index[src]+1,function=fn,call_line=line,
                               target=dst,logic_function=gn,edge='CALLS',hops=1,function_score=fv,
                               logic_score=lv,degree_weight=w,edge_support=score,
                               semantic_part=(1-strength)*float(r.H[j]),
                               added_score=strength*float(positives[j]),score=float(new[j])))
    save(OUT/'explanation'/'cases'/f,{'meta':meta,'ranking_sha256':sha(p),'promotions':report})
    return len(report),sum(v['entered50'] for v in report)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=('train','validation'),required=True)
    split=ap.parse_args().split
    manifest=OUT/f'{split}.json'
    if sha(manifest)!=read(OUT/'selection_audit.json')[split]:
        raise ValueError('Manifest identity')
    with ProcessPoolExecutor(5) as pool:
        rows=list(pool.map(trace,read(manifest)))
    result={'reports':len(rows),'methods':3,'promoted':sum(x for x,y in rows),
            'entered':sum(y for x,y in rows),'with_promotion':sum(x>0 for x,y in rows)}
    save(OUT/'explanation'/f'{split}.json',result)
    print(result)
