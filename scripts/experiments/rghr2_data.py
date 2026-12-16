"""Outcome-blind inputs for the call-site study. No SWE test interface."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file as sha
from bug_localization.report_hypothesis import parse_hypothesis

def read(path):
    return json.loads(path.read_bytes())

CFG = read(ROOT/'configs/experiments/rghr_v2.json')
OUT = ROOT/CFG['output']
OLD = ROOT/CFG['source']
REF = ROOT/'results/recall_full/20261118_swe2294_v2'
PREP = ROOT/'results/b_lightweight/20261122_v1/inputs'
BB = ROOT/'results/beetlebox500/20261128_v1'
LC = ROOT/'results/c3_supplement/20261112_lca_py_holdout'
INTERNAL = ('pilot','train','validation')
EXTERNAL = ('lca','bb')

def check(condition, detail):
    if not condition:
        raise ValueError(detail)

def seal(path, content):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check(path.read_bytes()==content, f'Conflicting output {path}')
        return
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('xb') as f:
        f.write(content)
    os.link(tmp, path)
    tmp.unlink()

def save(path, value):
    seal(path,(json.dumps(value, sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())

def external(split):
    import pyarrow as pa
    check(split in EXTERNAL, split)
    folder = 'lca_py_formatted' if split == 'lca' else 'BeetleBox'
    file, = list((ROOT/'datasets'/folder/'test').glob('*.arrow'))
    columns=['repo_name','issue_id','before_fix_sha','title','body','issue_url']
    data = pa.ipc.open_stream(pa.memory_map(str(file))).read_all().select(columns)
    refs = None
    if split == 'bb':
        check(digest(read(BB/'selection.json'))==read(BB/'protocol.json')['selection_sha256'],'BB selection')
        refs = {r['dataset_row']:r['position'] for r in read(BB/'selection.json') if r['language']=='python'}
    result=[]
    for idx in (range(len(data)) if refs is None else sorted(refs)):
        x=data.slice(idx,1).to_pylist()[0]
        body=x['body'] if split=='lca' else '\n'.join(x[k] or '' for k in ('title','body')).strip()
        result.append(dict(position=idx+1 if refs is None else refs[idx],repository=x['repo_name'],issue_id=x['issue_id'],
            before_fix_sha=x['before_fix_sha'],query_sha256=digest(body),dataset_row=idx,body=body,issue_url=x['issue_url']))
    return result

def manifest(split):
    check(split in CFG['reports'], split)
    path=OUT/'manifests'/('lca_body.json' if split=='lca' else f'{split}.json')
    rows=read(path)
    check(len(rows)==CFG['reports'][split]==len({r['position'] for r in rows}), split)
    if split in INTERNAL:
        check(rows==read(OLD/f'{split}.json'), 'SWE split drift')
    return rows

def ident(split, m):
    check(split in CFG['reports'], split)
    return f"{'swe' if split in INTERNAL else split}/{m['position']:04d}"

def generation(split,m):
    if split in INTERNAL:
        return REF/'generation'/f"{m['position']:04d}.json"
    return OUT/'generation_body'/(ident(split,m)+'.json')

def prepare():
    existing=set()
    for split in (*INTERNAL,*EXTERNAL):
        rows=read(OLD/f'{split}.json') if split in INTERNAL else external(split)
        save(OUT/'manifests'/('lca_body.json' if split=='lca' else f'{split}.json'),rows)
        manifest(split)
        repos=set(r['repository'].lower() for r in rows)
        if split in INTERNAL:
            existing.update(repos)
        else:
            check(not existing.intersection(repos),'SWE project overlap')
            check(len({(m['repository'],m['before_fix_sha'],m['issue_id']) for m in rows})==len(rows),'duplicate identity')
        print(split,len(rows),len(repos),flush=True)

def recover():
    from run_direct_hypothesis import Generator
    # Construct a local working directory only if a genuinely missing generation exists.
    ref=read(REF/'generation'/f"{manifest('train')[0]['position']:04d}.json")['identity']
    cfg=read(REF/'protocol.json')['generation']
    model=None
    for split in EXTERNAL:
        counts={}
        for m in manifest(split):
            out=generation(split,m)
            payload={'original_report':m['body']}
            key=digest(dict(identity=ref,payload=payload))
            if out.exists():
                check(read(out)['key']==key, 'changed generation')
                continue
            if split=='bb':
                src=BB/'generation'/f"{m['position']:04d}.json"
                check(sha(src)==src.with_suffix('.sha256').read_text().strip(),'archived BB digest')
                value=read(src)
                origin='beetlebox500'
            else:
                candidates=[LC/'measured_generation_cache'/(key+'.json'),ROOT/'cache/direct_report_hypothesis'/digest(ref)/(key+'.json')]
                src=next((p for p in candidates if p.exists()),None)
                if src:
                    value=read(src)
                    origin=src.parent.name
                else:
                    if model is None:
                        model=Generator(cfg)
                        check(model.identity==ref,'generator drift')
                        model.folder=OUT/'generation_local'
                        model.folder.mkdir(parents=True,exist_ok=True)
                    origin='new'
                    try:
                        value=model.generate(m['body'])
                    except ValueError as e:
                        if str(e)!='Input exceeds limit': raise
                        value={'error':str(e)}
            err=value.get('error') or value.get('generation_error')
            if not err:
                check(value['key']==key and value['identity']==ref and value['payload']==payload,'wrong prompt or report')
                try:
                    hyp=parse_hypothesis(value['raw'],value['finished'])
                except ValueError as e:
                    err=str(e)
            if not err:
                query='\n'.join(hyp[k] for k in ('context','functionality','logic') if hyp[k])
                check(query==value.get('query',query),'query drift')
            save(out,dict(origin=origin,key=key,status='failed' if err else 'ok',error=err,
                hypothesis=hyp if not err else {},query=query if not err else '',payload=payload,
                input_tokens=value.get('input_tokens'),output_tokens=value.get('output_tokens'),
                provenance=sha(src) if src else None))
            counts[origin]=counts.get(origin,0)+1
        print(split,counts,flush=True)

if __name__=='__main__':
    prepare()
    recover()
