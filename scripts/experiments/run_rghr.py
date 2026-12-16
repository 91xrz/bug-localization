"""Reproducible RGHR ranking from frozen, label-free inputs. See docs/rghr."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from rghr_prepare import ROOT, REF, OUT, BUNDLE, CFG, read, save, sha
from bug_localization.rghr import Ranking
from bug_localization.rghr_graph import load_graph, graph_path


def run_one(job):
    meta, run, family, methods = job
    t = time.monotonic()
    n = meta['position']
    file = f'{n:04d}.json'
    dest = OUT/'rankings'/run/file
    ref = ROOT/'results/b_lightweight/20261122_v1/inputs'/file
    if dest.exists():
        if read(dest)['meta']!=meta or sha(dest)!=dest.with_suffix('.sha256').read_text().strip():
            raise ValueError('Changed result')
        return n, 'cached'
    src = read(ref)
    if any(src['sample'][k]!=v for k,v in meta.items()):
        raise ValueError('Ranking identity')
    g = load_graph(n)
    if g['repository']!=meta['repository'] or g['before_fix_sha']!=meta['before_fix_sha']:
        raise ValueError('Graph mismatch')
    provenance = {'graph':sha(graph_path(n)), 'source':sha(ref)}
    if family=='roles':
        ranker = Ranking(src)
        variants = ranker.role_controls(g)
    else:
        from bug_localization.rghr_evidence import experiments
        feats = OUT/'features'/f'{n:04d}.npz'
        info = read(feats.with_suffix('.json'))
        if info['meta']!=meta or info['npz']!=sha(feats) or info['reference']!=sha(ref):
            raise ValueError('Features')
        provenance['features']=info['npz']
        gen = read(REF/'generation'/file)
        body=gen['payload']['original_report']
        if hashlib.sha256(json.dumps({'body':body},sort_keys=True).encode()).hexdigest()!=meta['query_sha256']:
            raise ValueError('Query identity')
        with np.load(feats,allow_pickle=False) as f:
            symbols = list(map(set,json.loads(f['symbols'].item())))
            ranker = Ranking(src,body,symbols)
            variants = experiments(ranker,g,f['index'],f['scores'],gen['hypothesis'],family,n)
    baseline = ranker.result()
    expected = read(BUNDLE/'priors'/file)
    if expected!=baseline['prior'] or list(expected)!=baseline['AB']:
        raise ValueError(f'Frozen AB order or scores changed {n}')
    results = {'B0':baseline}
    t0 = time.monotonic()
    for key, values in variants:
        if methods and key not in methods:
            continue
        if key in results:
            raise ValueError('Repeated method')
        results[key]=ranker.result(values, family=='roles')
    if methods and set(methods)-results.keys():
        raise ValueError('Unknown method')
    save(dest,{'meta':meta,'position':n,'methods':results,'status':'ok','provenance':provenance,
               'traces':ranker.traces,'seconds':time.monotonic()-t,'ranking_seconds':time.monotonic()-t0})
    dest.with_suffix('.sha256').write_text(sha(dest)+'\n')
    return n,round(time.monotonic()-t,3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run',required=True)
    ap.add_argument('--family',choices=('roles','semantic','graph','ground','final'),required=True)
    ap.add_argument('--split',choices=('pilot','train','validation'),nargs='+',required=True)
    ap.add_argument('--methods',nargs='*')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    base=OUT/'rankings'/args.run
    files = [Path(__file__), ROOT/'src/bug_localization/rghr.py']
    if args.family!='roles':
        files.append(ROOT/'src/bug_localization/rghr_evidence.py')
    save(base/'protocol.json',{'family':args.family,'methods':args.methods,
          'code':{p.name:sha(p) for p in files},'config':CFG,'selection':read(OUT/'selection_audit.json')})
    with ProcessPoolExecutor(args.workers) as ex:
        for split in args.split:
            start=time.monotonic()
            path = OUT/f'{split}.json'
            if sha(path)!=read(OUT/'selection_audit.json')[split]:
                raise ValueError('Manifest mismatch')
            jobs = [(m,args.run,args.family,args.methods) for m in read(path)[:args.limit]]
            for i,r in enumerate(ex.map(run_one,jobs)):
                if i%20==0 or i==len(jobs)-1:
                    print(split,i+1,r,round(time.monotonic()-start,2),flush=True)


if __name__ == '__main__':
    main()
