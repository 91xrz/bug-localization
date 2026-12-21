"""Resumable file-Max supervision. E1 only consumes the base/pair manifest."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import gc
import math
import os
import subprocess
from time import time, perf_counter

from hyrer.config import ROOT, load_config, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.reranking.fusion import file_max, select_pairs
from hyrer.reranking.evidence import rerank_document_text
from hyrer.reranking.inference import score_texts
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import digest
from hyrer.training.train import validate_records
from .common import CFG, EXP, RUN, check, save, receipt, reports
from .retrieve import DEST, candidate, identity, paths

BASE = RUN/'supervision'
TRAIN = load_config(ROOT/EXP['training'])


@contextmanager
def lock(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def gpu():
    import torch
    device=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    check(torch.cuda.is_available() and torch.cuda.device_count()==1 and
          torch.cuda.is_bf16_supported(),'Expose exactly one BF16 device')
    info=subprocess.check_output(['nvidia-smi','-i',device,
        '--query-gpu=uuid,name,driver_version,memory.total','--format=csv,noheader,nounits'],text=True).strip()
    return dict(device=device,info=info,torch=str(torch.__version__),cuda=torch.version.cuda)


def peak():
    import torch
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def samples():
    refs=reports('train')
    summary=read_json(DEST/'S3/train/complete.json')
    check(summary['success']==len(refs)==600 and summary['failed']==0, 'Incomplete training candidates')
    rows=[]
    for ref,proof in zip(refs,summary['rows'],strict=True):
        row_id=ref['dataset_row']
        check(proof['row']==row_id and sha256_file(paths('S3','train',row_id)[1])==proof['candidate'], row_id)
        inp=candidate('S3','train',ref)
        check(digest(inp)==proof['input'] and inp['status']=='ok' and ref['report'].startswith(inp['query']),ref['issue_id'])
        rows.append(dict(identity(ref),position=ref['position'],gold=ref['gold'],input=inp,
                         input_sha256=proof['input'],labels_sha256=ref['labels_sha256']))
    return validate_records(rows)


def plan(row, scores):
    paths=row['input']['paths']
    check(set(paths)==scores.keys() and all(map(math.isfinite,scores.values())),row['dataset_row'])
    order=sorted(paths,key=lambda p:-scores[p])
    key=f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
    pairs=select_pairs(key,order,row['gold'],TRAIN['pair_seed'])
    n=len(set(paths).intersection(row['gold']))
    m=len(paths)-n
    check(len(pairs)==len({(p['left'],p['right']) for p in pairs})==min(n*m,12),key)
    reason='no_positive' if not n else 'no_negative' if not m else 'partial' if n*m<12 else 'full'
    return dict(key=key,order=order,pairs=pairs,positives=n,negatives=m,reason=reason)


def data_path(role,row):
    return BASE/role/f"{row['dataset_row']:04d}.json.gz"


def evidence(row,role):
    inp=row['input']
    if role=='base':
        return inp['paths'],inp['documents']
    needed={p[k] for p in row['pairs'] for k in ('left','right')}
    return ([p for p in inp['paths'] if p in needed],
            [d for d in inp['documents'] if d['file_path'] in needed])


def verify(row,role,record,context):
    paths,docs=evidence(row,role)
    check(record['context']==context and record['identity']==identity(row)
          and record['input_sha256']==row['input_sha256']
          and record['chunk_ids']==[d['chunk_id'] for d in docs],row['dataset_row'])
    order,scores=file_max(paths,docs,record['chunks'])
    check(record['scores']==scores and record['order']==order,role)
    if role=='base':
        check(record['plan']==plan(row,scores),'Stale label pairs')
        row.update(base_scores=scores,pairs=record['plan']['pairs'])
    else:
        check(record['pairs_sha256']==digest(row['pairs']),'Stale teacher pair identity')
        row['teacher_scores']=scores


def context_for(role,rows,model):
    return digest(dict(role=role,model=model,config=CFG,pair_seed=TRAIN['pair_seed'],
          sources=[(r['dataset_row'],r['input_sha256'],r['labels_sha256'],
                    r.get('pairs') if role=='teacher' else None) for r in rows]))


def load_role(rows,role):
    summary=read_json(BASE/role/'complete.json')
    context=context_for(role,rows,summary['model'])
    check(summary['context']==context and summary['success']==len(rows) and summary['failed']==0,role)
    for row,checksum in zip(rows,summary['records'],strict=True):
        path=data_path(role,row)
        check(sha256_file(path)==checksum,path)
        verify(row,role,read_json(path),context)
    return summary


def run_role(rows,role):
    import torch
    if (BASE/role/'complete.json').exists():
        load_role(rows,role)
        print('Verified, reusing',role,flush=True)
        return
    started=time()
    hw=gpu()
    torch.cuda.reset_peak_memory_stats()
    cfg=dict(CFG['reranking'],batch_size=16 if role=='base' else 8,
             model_path=CFG['reranking']['model_path'] if role=='base' else TRAIN['teacher'])
    rr=LocalReranker(ROOT,cfg)
    model=dict(config=cfg,identity=rr.identity)
    context=context_for(role,rows,model)
    records=[]
    seconds=0.
    counts=Counter()
    for i,row in enumerate(rows,1):
        paths,docs=evidence(row,role)
        path=data_path(role,row)
        if path.exists():
            record=read_json(path)
            counts['resumed']+=1
        else:
            t=perf_counter()
            scores=score_texts(rr,row['input']['query'],[rerank_document_text(d) for d in docs]) if docs else []
            order,z=file_max(paths,docs,scores)
            record=dict(identity=identity(row),role=role,input_sha256=row['input_sha256'],context=context,
                        chunk_ids=[d['chunk_id'] for d in docs],chunks=scores,order=order,scores=z,
                        seconds=perf_counter()-t)
            if role=='base':
                record['plan']=plan(row,z)
            else:
                record['pairs_sha256']=digest(row['pairs'])
            save(path,record)
        verify(row,role,record,context)
        records.append(sha256_file(path))
        counts['scored_reports']+=int(bool(docs))
        counts['files']+=len(paths)
        counts['chunks']+=len(docs)
        counts['pairs']+=len(row['pairs'])
        if role=='base':
            counts[record['plan']['reason']]+=1
        seconds+=record['seconds']
        if i==1 or i%10==0:
            print(role,i,'/',len(rows),dict(counts),'seconds',round(seconds,2),flush=True)
    save(BASE/role/'complete.json',receipt(started,hardware=hw,model=model,context=context,records=records,
         success=len(rows),failed=0,counts=dict(counts),scoring_seconds=seconds,**peak()))
    del rr
    gc.collect()
    torch.cuda.empty_cache()


def freeze(rows):
    from hyrer.training.objective import training_scale
    pairs=[]
    eligible=[]
    counts=Counter()
    for row in rows:
        if row['pairs']:
            eligible.append(row['dataset_row'])
        for p in row['pairs']:
            base,teacher=(row[name][p['left']]-row[name][p['right']] for name in ('base_scores','teacher_scores'))
            pairs.append(dict(dataset_row=row['dataset_row'],**p,base_margin=base,teacher_margin=teacher))
            counts['positive' if teacher>0 else 'zero' if teacher==0 else 'negative']+=1
    scale=training_scale([(p['base_margin'],p['teacher_margin']) for p in pairs])
    dest=BASE/'pairs.json.gz'
    save(dest,pairs)
    summary=dict(teacher=TRAIN['teacher'],pair_seed=TRAIN['pair_seed'],eligible_reports=len(eligible),
        eligible=eligible,pair_count=len(pairs),scale=scale,signs=dict(counts),pairs_sha256=sha256_file(dest),
        base_sha256=sha256_file(BASE/'base/complete.json'),teacher_sha256=sha256_file(BASE/'teacher/complete.json'))
    save(BASE/'protocol.json',summary)
    print('Frozen training supervision', {k:v for k,v in summary.items() if k!='eligible'},flush=True)


def prepare(role='both'):
    check(TRAIN['teacher']==EXP['teacher']=='models/Qwen3-Reranker-4B'
          and TRAIN['pair_seed']==EXP['pair_seed']==20261203 and TRAIN['scale'] is None,'Supervision protocol')
    with lock(BASE):
        if role != 'base' and (BASE/'protocol.json').exists():
            from .audit import supervision
            supervision()
            print('Verified the previous supervision without rescoring', flush=True)
            return
        rows=samples()
        if role in ('base','both'):
            run_role(rows,'base')
        else:
            load_role(rows,'base')
        if role in ('teacher','both'):
            run_role(rows,'teacher')
            freeze(rows)
