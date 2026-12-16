"""Validate a new B score with the original C model and exact-batch reuse."""
import argparse
from pathlib import Path
import time
import rghr_rerank as rg
# Keep the frozen package's module namespace clean until Bundle activates it.
OLD=rg.OUT
OUT=rg.ROOT/'results/rghr/v2'
sha,check,read,save=rg.sha,rg.require,rg.read,rg.save

def seal(path,data):
    if path.exists():
        check(path.read_bytes()==data,'Cache collision')
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        f.write(data)


CACHE=OUT/'rerank'

class Students(rg.Students):
    def supplement(self,stage,seed,query,docs,texts):
        key=rg.digest([self.bundle.manifest,'full_distilled',seed,stage,query,docs])
        fragment=Path('batches')/key[:2]/(key+'.json')
        archived=OLD/'rerank'/fragment
        if not (CACHE/fragment).exists() and archived.exists():
            check(rg.sealed(archived)['identity']==key,'Old batch identity')
            seal(CACHE/fragment,archived.read_bytes())
        return super().supplement(stage,seed,query,docs,texts)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('methods',nargs='+')
    p.add_argument('--group',choices=['guard1','line1','trace1','trace2'],default='guard1')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    a.run=a.group+'/swe'
    a.split='validation'
    a.code_sha=rg.digest([sha(Path(__file__)),sha(Path(rg.__file__))])
    a.selection_sha=sha(OLD/'validation.json')
    rows=read(OUT/'manifests/validation.json')
    bundle=rg.Bundle(a.split,a)
    check(bundle.selected==rows,'Selection')
    # Redirect only new rank inputs, batches, selections and reports after loading the v1 manifest.
    rg.OUT=OUT
    rg.OUTPUT=CACHE
    students=Students(bundle,a.device)
    for m in rows:
        sub=Path('selected')/f"{m['position']:04d}"
        for saved in (OLD/'rerank'/sub).glob('*.json'):
            rg.sealed(saved)
            seal(CACHE/sub/saved.name,saved.read_bytes())
    for name in a.methods:
        check(name.isidentifier() and name in read(OUT/'rankings'/a.run/f"{rows[0]['position']:04d}.json")['methods'],'No input')
        a.method=name
        folder=CACHE/a.group/name/a.split
        start=time.monotonic()
        for audit in (False,True):
            a.audit=audit
            data=[]
            for m in rows[:a.limit]:
                try:
                    data.append(rg.process(bundle,students,m,a,folder))
                except Exception as e:
                    save(folder/'pending'/f"{m['position']:04d}.{time.time_ns()}.json",dict(position=m['position'],error=str(e)))
                    raise
                if len(data)%40==0:
                    print(name,'audit' if audit else 'compute',len(data),round(time.monotonic()-start,1),flush=True)
            summary=rg.summarize(bundle,a,data)
            dest=folder/('summary.json' if a.limit is None else f'first{a.limit}.json')
            if not audit:
                rg.seal(dest,summary)
            else:
                check(summary==rg.sealed(dest),'ABC summary drift')
                rg.seal(dest.with_suffix('.audit.json'),dict(status='passed',reports=len(data),summary_sha256=sha(dest),
                        max_abs_replay_residual=summary['max_abs_replay_residual']))
                print(name,summary['metrics'],summary['cost'],flush=True)

if __name__=='__main__':
    main()
