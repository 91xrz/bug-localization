"""Fixed physical batch layout across the v3 non-test-only cohorts.

Use the preregistered RemoveAll arm as the slot template. Each arm still has its
own AB tie order, candidates, selected blocks, Max head, Joint packets and priors.
Only byte-identical full batches are reusable.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import rghr3_c as worker
from rghr3_c import OUT, CACHE, check, read, sha, rg

original_proposal=worker.proposal


def template(meta):
    file=OUT/'rankings/exclusion/swe'/f"{meta['position']:04d}.json"
    check(sha(file)==file.with_suffix('.sha256').read_text().strip(),'Changed template')
    x=read(file)
    check(x['meta']==meta and x['status']=='ok','Slot template identity')
    return x['methods']['RemoveAll']['AB']


def matched(bundle,meta,args,original,prior,path):
    candidate,after=original_proposal(bundle,meta,args,original,prior,path)
    reference=template(meta)
    anchor=rg.fill_slots(original['documents'],reference,rg.new_documents(original,reference))
    ids=defaultdict(list)
    for d in candidate['documents']:
        ids[d['file_path']].append(d)
    paths=candidate['new_order']
    added=[doc for p in paths if p not in reference for doc in ids[p]]
    slots=rg.fill_slots(anchor,paths,added)
    def by_id(docs):
        return sorted(docs,key=lambda x:x['chunk_id'])
    check(by_id(slots)==by_id(candidate['documents']),'Matched layout changed evidence')
    check(bundle.rt.canonical_packets(slots)==candidate['packets'],'Changed Joint packets')
    value={**candidate,'documents':slots}
    bundle.rt.validate_input(value,after)
    return value,after


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['inventory','support','calibration','selective','adaptive'],default='inventory')
    p.add_argument('--limit',type=int)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('methods',nargs='+')
    a=p.parse_args()
    a.prefetch=False
    rows=read(worker.OLD/'validation.json')
    record=dict(template='exclusion/RemoveAll',template_sha=rg.digest([template(m) for m in rows]),
                code=[sha(Path(file)) for file in (__file__,worker.__file__,rg.__file__)],
                strategy='unchanged A1 + Q0 choices, RemoveAll physical slot reference, current AB order for ties')
    for name in a.methods:
        check(name.isidentifier(),'Method')
        path=CACHE/a.group/name/'validation/layout.json'
        if path.exists():
            check(rg.sealed(path)==record,'Changed C layout')
        else:
            rg.seal(path,record)
    worker.proposal=matched
    worker.execute(a)
