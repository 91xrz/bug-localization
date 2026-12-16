"""Compare the predeclared external arms with verified caching of unchanged v2 C inputs."""
import argparse
from pathlib import Path
import rghr2_external_c as previous
from rghr2_external_c import ROOT, OUT as V2, rg, check, read, sha, encoder_visible

V3=ROOT/'results/rghr/v3'
CACHE=V3/'external_c'
LOCK=V3/'stress_protocol.json'
BaseStudents=rg.Students


class Students(BaseStudents):
    def supplement(self,stage,seed,query,docs,texts):
        key=rg.digest([self.bundle.manifest,'full_distilled',seed,stage,query,docs])
        existing=V2/'external_c/batches'/key[:2]/(key+'.json')
        if existing.exists():
            rec=rg.sealed(existing)
            check(rec['identity']==key,'Old external batch differs')
            return rec['values'],'cached'
        return super().supplement(stage,seed,query,docs,texts)


def prepare(split,m,rt,tokenizer,config,lock):
    f=f"{m['position']:04d}"
    root=V2/'external'/split/f
    receipt=read(root/'receipt.json')
    check(receipt['meta']==m and all(sha(root/k)==v for k,v in receipt['files'].items()),'External C assets')
    source=read(root/'base.json')
    path=V3/'rankings/stress'/split/(f+'.json')
    check(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Upstream scores')
    ranking=read(path)
    check(ranking['meta']==m and set(ranking['methods'])==set(lock['arms']),'External C pairing')
    supplement=read(V3/'external_blocks'/split/(f+'.json'))
    check(supplement['ranking']==sha(path) and supplement['version']==lock['code']['scripts/experiments/rghr3_blocks.py'],
          'External block receipt')
    blocks=read(root/'blocks.json')
    check(not set(blocks).intersection(supplement['additional']),'Changed blocks')
    blocks.update(supplement['additional'])
    query=encoder_visible(m['body'],tokenizer,config,receipt['queries'][0])
    a,b=({v['file_path']:v['top_chunk_ids'] for v in source[k]} for k in ('a','b'))
    def docs(order):
        return [{k:blocks[c][k] for k in ('chunk_id','file_path','embedding_text','start_line','end_line')}
                for p in order for c in list(dict.fromkeys(a[p][:1]+b[p]))[:3]]
    base=docs(ranking['methods']['B0']['AB'])
    orders={}
    for name in lock['abc']:
        arm=ranking['methods'][name]
        paths=arm['AB']
        anchor=orders['UnionClip'][0]['documents'] if name in ('UnionPlainClip','CorpusFull') else base
        present={d['file_path'] for d in anchor}
        slots=rg.fill_slots(anchor,paths,docs([p for p in paths if p not in present]))
        check(sorted(slots,key=lambda d:d['chunk_id'])==sorted(docs(paths),key=lambda d:d['chunk_id']),'Selected blocks')
        inp=dict(status='ok',query=query,documents=slots,new_order=paths,packets=rt.canonical_packets(slots))
        rt.validate_input(inp,arm['prior'])
        orders[name]=inp,arm['prior']
    return orders,sha(path)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['lca','bb'])
    p.add_argument('--sha',required=True)
    p.add_argument('--device',default='cuda:0')
    args=p.parse_args()
    lock=read(LOCK)
    check(sha(LOCK)==args.sha and all(sha(ROOT/k)==v for k,v in lock['code'].items()),'Protocol drift')
    old=V2/'protocol.json'
    roster=V2/'manifests'/('lca_body.json' if args.split=='lca' else 'bb.json')
    check(sha(old)==lock['v2'] and read(old)['external'][args.split]['manifest']==sha(roster),'Transfer pairing')
    previous.CACHE=rg.OUTPUT=CACHE
    previous.prepare=prepare
    rg.Students=Students
    previous.execute(args.split,read(roster),lock,args.sha,args.device,None)
