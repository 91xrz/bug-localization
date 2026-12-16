"""Prepare only additional external A1/Q0-evidence blocks, with hash checks."""
import argparse
import hashlib
from functools import lru_cache
from pathlib import Path
import time

from rghr3_external import (OUT,V2,ROOT,LOCK,EXTERNAL,tag,manifest,read,check,save,sha,protocol,checked_rank)
from rghr2_external import (RoutingChunkCache, CONFIG, CODE, chunks_for)
from transformers import AutoTokenizer


@lru_cache(None)
def cache():
    tokenizer=AutoTokenizer.from_pretrained(str(ROOT/CONFIG['model_path']),local_files_only=True,trust_remote_code=False,
                                            padding_side='left')
    tokenizer.model_max_length=10**9
    return RoutingChunkCache(OUT/'block_cache',tokenizer,CONFIG,CODE)


def build(s,m,arms):
    f=tag(m)
    r=V2/'external'/s/f
    path=OUT/'rankings/stress'/s/(f+'.json')
    dest=OUT/'external_blocks'/s/(f+'.json')
    if dest.exists():
        x=read(dest)
        check(x['ranking']==sha(path) and x['version']==sha(Path(__file__)), 'Stale selected blocks')
        return len(x['additional'])
    pred=checked_rank(path)
    check(pred['meta']==m,'Rank pairing')
    meta=read(r/'receipt.json')
    check(meta['meta']==m and all(meta['files'][p]==sha(r/p) for p in ('base.json','blocks.json')),'Block lineage')
    base=read(r/'base.json')
    original=read(r/'blocks.json')
    a,b=({v['file_path']:v['top_chunk_ids'] for v in base[k]} for k in ('a','b'))
    paths=sorted({p for name in arms for p in pred['methods'][name]['AB']})
    snapshot=ROOT/'repos'/('lca/lca_py_formatted' if s=='lca' else '')/m['repository']/m['before_fix_sha']
    check(sha(snapshot/'snapshot.json')==meta['snapshot'],'Snapshot changed')
    additional={}
    for p in paths:
        ids=list(dict.fromkeys(a[p][:1]+b[p]))[:3]
        missing=set(ids)-original.keys()
        if not missing:
            continue
        raw=(snapshot/'source'/p).read_bytes()
        check(hashlib.sha256(raw).hexdigest()==base['inventory'][p],'Changed source')
        doc=dict(file_path=p,content=raw.decode('utf-8-sig'),repo=m['repository'],commit=m['before_fix_sha'],
                 sha256=base['inventory'][p])
        for c in chunks_for(cache(),doc):
            if c['chunk_id'] in missing:
                additional[c['chunk_id']]={k:c[k] for k in ('file_path','chunk_id','embedding_text','start_line','end_line')}
        check(missing<=additional.keys(),'A1/Q0 changed')
    save(dest,dict(ranking=sha(path),version=sha(Path(__file__)),additional=additional))
    return len(additional)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sha',required=True)
    args=p.parse_args()
    check(sha(LOCK)==args.sha and read(LOCK)==protocol(),'Lock')
    for s in EXTERNAL:
        t=time.monotonic()
        count=sum(build(s,m,read(LOCK)['abc']) for m in manifest(s))
        print(s,count,round(time.monotonic()-t,1),flush=True)
