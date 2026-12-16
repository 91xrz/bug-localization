"""Authenticate the frozen NoF comparison and compact its outcome-blind SWE inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rghr2_data import ROOT, OLD, REF, PREP, check, read, sha, seal, save, manifest
from bug_localization.rghr_graph import graph_path, load_graph
from bug_localization.rghr import Ranking, unit
from bug_localization.rghr_evidence import graph_edges

CONFIG = ROOT/'configs/experiments/rghr_v3.json'
CFG = read(CONFIG)
OUT = ROOT/CFG['output']
BUNDLE = ROOT/read(ROOT/'configs/experiments/rghr_v1.json')['bundle']
INTERNAL = tuple(CFG['splits'])
PARSER = sha(Path(__file__))


def verify():
    source = ROOT/CFG['reference_path']
    check(sha(source) == CFG['reference_sha256'], 'NoF lock changed')
    lock = read(source)
    check(lock['method'] == CFG['reference'] == 'NoF' and lock['run'] == 'confirm1', 'Reference')
    for name, checksum in lock['code'].items():
        files = [folder/name for folder in (ROOT/'scripts/experiments', ROOT/'src/bug_localization',
                                           ROOT/'configs/experiments') if (folder/name).is_file()]
        check(len(files) == 1 and sha(files[0]) == checksum, 'Frozen source '+name)
    folder = OLD/'rerank/controlled1/NoF/validation'
    check(sha(BUNDLE/'manifest.json') == lock['bundle'] and
          sha(OLD/'evaluation/controlled1_validation.json') == lock['validation'] and
          sha(folder/'summary.json') == read(folder/'audit.json')['summary_sha256'] == lock['validation_abc']
          and read(folder/'audit.json')['status'] == 'passed', 'Frozen metrics or model')
    splits = {s:manifest(s) for s in INTERNAL}
    ids = {s:{m['position'] for m in rows} for s,rows in splits.items()}
    check({s:len(i) for s,i in ids.items()} == CFG['splits'] and ids['pilot'] <= ids['train']
          and not ids['train'].intersection(ids['validation']), 'Split changed')
    save(OUT/'reference.json', dict(method='NoF', sha=sha(source), code=lock['code'],
         selection={s:sha(OLD/(s+'.json')) for s in INTERNAL}, validation_abc=lock['validation_abc'],
         config=sha(CONFIG), bundle=lock['bundle']))
    return splits


def checked_rank(path):
    check(sha(path) == path.with_suffix('.sha256').read_text().strip(), 'Ranking digest')
    return read(path)


def tag(m):
    return f"{m['position']:04d}"


def load(m):
    path = OUT/'inputs'/(tag(m)+'.gz')
    check(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Input digest')
    x = json.loads(gzip.decompress(path.read_bytes()))
    check(x['meta']==m and x['version']==PARSER,'Feature provenance')
    return x


def compact(m):
    key = tag(m)
    path = OUT/'inputs'/(key+'.gz')
    if path.is_file():
        return len(load(m)['paths'])
    start = time.monotonic()
    feat = OLD/'features'/(key+'.npz')
    receipt = read(feat.with_suffix('.json'))
    source = PREP/(key+'.json')
    ref = OLD/'rankings/controlled1'/(key+'.json')
    original = checked_rank(ref)
    check(original['meta']==receipt['meta']==m and receipt['npz']==sha(feat)
          and receipt['reference']==sha(source), 'Feature mismatch')
    base = read(source)
    check(all(base['sample'][k]==v for k,v in m.items()),'Retrieval identity')
    r = Ranking(base)
    graph = load_graph(m['position'])
    check(all(graph[k]==m[k] for k in ('position','repository','before_fix_sha')) and
          set(graph['modules'])==set(r.paths), 'Snapshot/version')
    edges = sorted(graph_edges(r,graph)[0])
    gen = REF/'generation'/(key+'.json')
    check(sha(gen)==read(OLD/'views'/(key+'.json'))['generation_sha256'],'Generation changed')
    g = read(gen)
    body = g['payload']['original_report']
    check(hashlib.sha256(json.dumps({'body':body},sort_keys=True).encode()).hexdigest()==m['query_sha256'],'Query')
    with np.load(feat,allow_pickle=False) as f:
        symbols = json.loads(f['symbols'].item())
        scores = np.full((r.n,5),-np.inf)
        np.maximum.at(scores,f['index'][:,0],f['scores'])
    check(len(symbols)==r.n and np.isfinite(scores).all() and
          np.max(np.abs(scores[:,0]+1-r.h))<2e-5,'Feature alignment')
    x = dict(meta=m,version=PARSER,paths=r.paths,edges=edges,body=body,hyp=g['hypothesis'],
             h=r.h.tolist(),a=[r.a[p] for p in r.paths],ar=[r.ar[p] for p in r.paths],
             symbols=symbols,views={k:unit(v).tolist() for k,v in zip(('H','C','F','L','FL'),scores.T)},
             reference={k:original['methods'][k] for k in ('B0','P90','NoF')},
             inputs=dict(graph=sha(graph_path(m['position'])),original=sha(ref),features=receipt['npz'],
                         source=receipt['reference'],generation=sha(gen)),seconds=time.monotonic()-start)
    store_input(path,x)
    return r.n


def store_input(path,x):
    raw=json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    seal(path,gzip.compress(raw,compresslevel=1,mtime=0))
    seal(path.with_suffix('.sha256'),(sha(path)+'\n').encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='*',choices=INTERNAL)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    splits=verify()
    print('NoF verified',sha(OUT/'reference.json'),flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            start=time.monotonic()
            sizes=list(pool.map(compact,splits[split]))
            print(split,len(sizes),min(sizes),max(sizes),round(time.monotonic()-start,2),flush=True)
