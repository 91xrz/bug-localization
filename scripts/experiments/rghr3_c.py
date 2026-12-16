"""Evaluate fixed A1/Q0 chunks on full or genuinely shorter post-exclusion candidate sets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import rghr_rerank as rg
from rghr2_c import seal

OLD=rg.OUT
OUT=rg.ROOT/'results/rghr/v3'
CACHE=OUT/'rerank'
check=rg.require
sha=rg.sha
read=rg.read
native=rg.proposal


def proposal(bundle,meta,args,original,prior,path):
    check(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Rank digest')
    item=read(path)
    candidate=item['methods'][args.method]
    order=candidate['AB']
    if len(order)==len(original['new_order']):
        return native(bundle,meta,args,original,prior,path)
    # A genuinely short pool must not be padded with excluded tests.
    check(item['meta']==meta and item['position']==meta['position'] and
          original['status']==item['status']=='ok','Pairing')
    base=item['methods']['B0']
    check(base['AB']==original['new_order'] and base['prior'].keys()==prior.keys()
          and all(abs(base['prior'][p]-v)<1e-12 for p,v in prior.items()),'Base order')
    check(0<len(order)<len(original['new_order'])<=50 and
          len(set(candidate['B']))==len(candidate['B'])<=50,'Budget')
    docs=rg.fill_slots(original['documents'],order,rg.new_documents(original,order))
    inp={**original,'new_order':order,'documents':docs,'packets':bundle.rt.canonical_packets(docs)}
    bundle.rt.validate_input(inp,candidate['prior'])
    return inp,candidate['prior']


class Students(rg.Students):
    def supplement(self,stage,seed,query,docs,texts):
        key=rg.digest([self.bundle.manifest,'full_distilled',seed,stage,query,docs])
        sub=Path('batches')/key[:2]/(key+'.json')
        if not (CACHE/sub).exists():
            for ref in (OLD,OLD.parent/'v2'):
                file=ref/'rerank'/sub
                if file.exists():
                    check(rg.sealed(file)['identity']==key,'Wrong cached batch')
                    seal(CACHE/sub,file.read_bytes())
                    break
        return super().supplement(stage,seed,query,docs,texts)


def prepare(data):
    m,run,methods=data
    path=OUT/'rankings'/run/f"{m['position']:04d}.json"
    check(sha(path)==path.with_suffix('.sha256').read_text().strip(),'Upstream')
    x=read(path)
    check(x['meta']==m and x['status']=='ok','Input identity')
    arms=x['methods']
    original=arms['B0']['AB']
    pool=sorted({p for name in (methods or arms) for stage in ('B','AB') for p in arms[name][stage]})
    inp={**m,'new_order':original}
    sub=Path('selected')/f"{m['position']:04d}"
    for ref in (OLD,OLD.parent/'v2'):
        for file in (ref/'rerank'/sub).glob('*.json'):
            rg.sealed(file)
            seal(CACHE/sub/file.name,file.read_bytes())
    docs=rg.new_documents(inp,pool)
    check(set(d['file_path'] for d in docs)==set(pool)-set(original),'Missing selected file')
    return len(pool),len(docs)


def execute(args):
    rows=read(OLD/'validation.json')
    check(len(rows)==400 and read(OUT/'reference.json')['selection']['validation']==sha(OLD/'validation.json'),
          'Validation selection changed')
    args.run=args.group+'/swe'
    args.split='validation'
    args.selection_sha=sha(OLD/'validation.json')
    args.code_sha=rg.digest([sha(Path(__file__)),sha(Path(rg.__file__))])
    rg.OUTPUT=CACHE
    if args.prefetch:
        start=time.monotonic()
        with ProcessPoolExecutor(args.workers) as pool:
            work=[(m,args.run,args.methods) for m in rows[:args.limit]]
            for i,record in enumerate(pool.map(prepare,work),1):
                if i%40==0 or i==1:print('prefetched',i,round(time.monotonic()-start,1),flush=True)
        return
    check(args.methods,'Choose methods')
    bundle=rg.Bundle('validation',args)
    check(bundle.selected==rows,'Validation pairing')
    rg.OUT=OUT
    rg.proposal=proposal
    students=Students(bundle,args.device)
    for name in args.methods:
        check(name.isidentifier(),'Method')
        args.method=name
        folder=CACHE/args.group/name/'validation'
        start=time.monotonic()
        for audit in (False,True):
            args.audit=audit
            cases=[]
            for m in rows[:args.limit]:
                try:
                    row=rg.process(bundle,students,m,args,folder)
                    check(row['code_sha256']==args.code_sha,'C implementation changed')
                    cases.append(row)
                except Exception as ex:
                    rg.save(folder/'pending'/f"{m['position']:04d}.{time.time_ns()}.json",
                            dict(position=m['position'],cause=str(ex)))
                    raise
                if len(cases)%25==0 or len(cases)==1:
                    print(name,'audit' if audit else 'compute',len(cases),round(time.monotonic()-start,1),flush=True)
            summary=rg.summarize(bundle,args,cases)
            dest=folder/('summary.json' if args.limit is None else f'first{args.limit}.json')
            if not audit:
                rg.seal(dest,summary)
            else:
                check(summary==rg.sealed(dest),'ABC audit')
                rg.seal(dest.with_suffix('.audit.json'),dict(status='passed',reports=len(cases),summary_sha256=sha(dest),
                        max_abs_replay_residual=summary['max_abs_replay_residual']))
                print(name,summary['metrics'],summary['cost'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',default='exclusion')
    p.add_argument('--prefetch',action='store_true')
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int)
    p.add_argument('methods',nargs='*')
    args=p.parse_args()
    check(args.group.isidentifier(),'Invalid group')
    execute(args)
