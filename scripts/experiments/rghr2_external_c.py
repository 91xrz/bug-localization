"""Full two-seed C transfer on external inputs. This entrypoint never loads external labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import rghr_rerank as rg

ROOT=rg.ROOT
OUT=ROOT/'results/rghr/v2'
CACHE=OUT/'external_c'
rg.OUTPUT=CACHE
check=rg.require
read=rg.read
sha=rg.sha

def encoder_visible(body,tokenizer,config,expected):
    prefix='Instruct: '+config['query_instruction']+'\nQuery: '
    original=len(tokenizer.encode(prefix+body,add_special_tokens=True))
    query=body
    if original>config['max_tokens']:
        tokens=tokenizer(body,add_special_tokens=False,return_offsets_mapping=True)
        stop=tokens['offset_mapping'][min(len(tokens['input_ids']),config['max_tokens'])-1][1]
        query=body[:stop]
        while len(tokenizer.encode(prefix+query,add_special_tokens=True))>config['max_tokens']:
            query=query[:-1]
    actual=len(tokenizer.encode(prefix+query,add_special_tokens=True))
    check([original,actual]==expected and query.strip(),'Query token identity')
    return query

def prepare(split,m,rt,tokenizer,config,lock):
    f=f"{m['position']:04d}"
    root=OUT/'external'/split/f
    receipt=read(root/'receipt.json')
    check(receipt['meta']==m and all(sha(root/k)==v for k,v in receipt['files'].items()),'External C assets')
    source=read(root/'base.json')
    blocks=read(root/'blocks.json')
    path=OUT/'rankings/trace1'/split/(f+'.json')
    check(sha(path)==path.with_suffix('.sha256').read_text().strip(),'External C ranking')
    ranking=read(path)
    check(ranking['meta']==m and list(ranking['methods'])==lock['arms'],'External C pairing')
    query=encoder_visible(m['body'],tokenizer,config,receipt['queries'][0])
    a,b=({v['file_path']:v['top_chunk_ids'] for v in source[k]} for k in ('a','b'))
    def docs(order):
        return [{k:blocks[c][k] for k in ('chunk_id','file_path','embedding_text','start_line','end_line')}
                for p in order for c in list(dict.fromkeys(a[p][:1]+b[p]))[:3]]
    base=docs(ranking['methods']['B0']['AB'])
    orders={}
    for method in lock['abc']:
        arm=ranking['methods'][method]
        paths=arm['AB']
        add=docs([p for p in paths if p not in ranking['methods']['B0']['AB']])
        selected=rg.fill_slots(base,paths,add)
        check(sorted(d['chunk_id'] for d in selected)==sorted(d['chunk_id'] for d in docs(paths)),'Block selection drift')
        inp=dict(status='ok',query=query,documents=selected,new_order=paths,packets=rt.canonical_packets(selected))
        rt.validate_input(inp,arm['prior'])
        orders[method]=(inp,arm['prior'])
    return orders,sha(path)

def execute(split,rows,lock,lock_id,device,limit):
    # The archive verifies only its frozen implementation and students. No training or tuning.
    bundle=rg.Bundle('validation')
    students=rg.Students(bundle,device)
    from transformers import AutoTokenizer
    cfg=read(ROOT/'configs/retrieval/cache_20261113/swe_0.6B.json')
    tok=AutoTokenizer.from_pretrained(str(ROOT/cfg['model_path']),local_files_only=True,trust_remote_code=False,padding_side='left')
    tok.model_max_length=10**9
    started=time.monotonic()
    for i,m in enumerate(rows[:limit],1):
        arms,source=prepare(split,m,bundle.rt,tok,cfg,lock)
        # An empty reference forces each distinct physical batch to be scored or checksum-replayed.
        orig={'documents':[],'packets':[],'query':m['body']}
        for method,(inp,prior) in arms.items():
            orig['query']=inp['query']
            path=CACHE/split/method/f"{m['position']:04d}.json"
            lineage=dict(implementation=sha(Path(__file__)),lock=lock_id,upstream=source,manifest=bundle.manifest,
                         method=method,input_sha=rg.digest([inp,prior]),position=m['position'])
            if not path.exists():
                start=time.monotonic()
                records={}
                for seed in rg.SEEDS:
                    cost=Counter()
                    try:
                        result=rg.rerank(students,seed,orig,inp,prior,[],[],cost)
                        result.update(status='ok')
                    except OverflowError as ex:
                        result=dict(status='failed',reason=str(ex),ABC=[],Max=[])
                    result['cost']=dict(cost)
                    records[str(seed)]=result
                rg.seal(path,dict(lineage=lineage,seeds=records,seconds=time.monotonic()-start,peak_mib=students.peak_mib()))
            row=rg.sealed(path)
            check(row['lineage']==lineage,'C transfer lineage')
            for seed in rg.SEEDS:
                old=row['seeds'][str(seed)]
                if old['status']=='ok':
                    actual=rg.rerank(rg.RecordedScores(bundle,old),seed,orig,inp,prior,[],[],Counter())
                    check(all(old[k]==v for k,v in actual.items()),'C reconstruction mismatch')
                    # Verify every saved physical batch, including the first use, against its cached bytes.
                    replay=rg.rerank(rg.Students(bundle,'replay'),seed,orig,inp,prior,[],[],Counter())
                    check(old['Max']==replay['Max'] and old['ABC']==replay['ABC'],'Batch order mismatch')
                    for key in ('chunk_scores','joint_scores'):
                        check([{k:x for k,x in r.items() if k!='mode'} for r in old[key]]==
                              [{k:x for k,x in r.items() if k!='mode'} for r in replay[key]],'Batch value mismatch')
                else:
                    check(old['reason'] in ('joint_input_too_long','max_input_too_long'),'Unexpected failure')
        if i%5==0 or i==1:print(split,i,round(time.monotonic()-started,1),flush=True)
    if not limit:
        rg.seal(CACHE/split/'audit.json',dict(n=len(rows),methods=lock['abc'],lock=lock_id,
              files={method:[sha(CACHE/split/method/f"{r['position']:04d}.json") for r in rows] for method in lock['abc']}))
    print(split,'complete',len(rows[:limit]),round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['bb','lca'])
    p.add_argument('--sha',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int)
    opts=p.parse_args()
    lock=read(OUT/'protocol.json')
    check(sha(OUT/'protocol.json')==opts.sha and all(sha(ROOT/k)==v for k,v in lock['code'].items()),'Changed protocol')
    path=OUT/'manifests'/('bb.json' if opts.split=='bb' else 'lca_body.json')
    check(sha(path)==lock['external'][opts.split]['manifest'],'External selection')
    execute(opts.split,read(path),lock,opts.sha,opts.device,opts.limit)
