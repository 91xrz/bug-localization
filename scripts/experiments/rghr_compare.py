"""Final controlled comparisons with a fixed test role prior and identical B pools."""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from rghr_prepare import OUT, ROOT, REF, BUNDLE, CFG, read, sha, save
from bug_localization.rghr import Ranking
from bug_localization.rghr_graph import load_graph, graph_path
from bug_localization.rghr_evidence import views
from bug_localization.rghr_final import compare


def one(arg):
    meta,run=arg
    start=time.monotonic()
    pos=meta['position']
    filename=f'{pos:04d}.json'
    dest=OUT/'rankings'/run/filename
    if dest.exists():
        if sha(dest)!=dest.with_suffix('.sha256').read_text().strip() or read(dest)['meta']!=meta:
            raise ValueError('Incomplete readback')
        return
    src=ROOT/'results/b_lightweight/20261122_v1/inputs'/filename
    p=OUT/'features'/filename
    receipt=read(p)
    if receipt['meta']!=meta or receipt['reference']!=sha(src) or receipt['npz']!=sha(p.with_suffix('.npz')):
        raise ValueError('Changed input')
    g=load_graph(pos)
    if any(g[k]!=v for k,v in meta.items()):
        raise ValueError('Changed graph')
    r=Ranking(read(src))
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as archive:
        idx=archive['index']
        files,chunks=views(r.n,idx,archive['scores'])
    methods={'B0':r.result()}
    control=read(BUNDLE/'priors'/filename)
    if methods['B0']['prior']!=control or methods['B0']['AB']!=list(control):
        raise ValueError('Bad control')
    for name,v in compare(r,g,idx,chunks,files,pos):
        methods[name]=r.result(v,True)
    save(dest,{'meta':meta,'position':pos,'status':'ok','methods':methods,'traces':r.traces,
               'provenance':{'graph':sha(graph_path(pos)),'feature':sha(p)},'seconds':time.monotonic()-start})
    dest.with_suffix('.sha256').write_text(sha(dest)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',default='controlled1')
    ap.add_argument('--split',choices=['pilot','train','validation'],nargs='+',required=True)
    args=ap.parse_args()
    files=['rghr.py','rghr_graph.py','rghr_evidence.py','rghr_ground.py','rghr_final.py']
    code={f:sha(ROOT/'src/bug_localization'/f) for f in files}
    code['rghr_compare.py']=sha(ROOT/'scripts/experiments/rghr_compare.py')
    save(OUT/'rankings'/args.run/'protocol.json',{'family':'endpoint','config':CFG,'code':code,'selection':read(OUT/'selection_audit.json')})
    with ProcessPoolExecutor(10) as pool:
        for split in args.split:
            p=OUT/f'{split}.json'
            if sha(p)!=read(OUT/'selection_audit.json')[split]:
                raise ValueError('Manifest drift')
            for i,_ in enumerate(pool.map(one,[(m,args.run) for m in read(p)])):
                if i%20==0:
                    print(split,i+1,flush=True)
