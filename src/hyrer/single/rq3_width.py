"""Measure H=5 and extend the frozen H=10 Joint evidence in disjoint batches."""
import math
from time import perf_counter, time

import torch

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.reranking.evidence import file_packets
from hyrer.reranking.inference import score_texts
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import digest
from hyrer.training.adapter import load_adapter
from .common import CFG, EXP, check, receipt, reports, revision, save
from .fit import MODELS
from .infer import MAIN, PRED, case_path, settings, verify_case
from .retrieve import DEST, candidate, identity, paths
from .rq3_queue import CONFIG, PLAN, WIDTH
from .status import refresh
from .supervision import gpu, lock, peak

ORIGINAL = PRED/'S3/test'/MAIN
COHORT = DEST/'S3/test/complete.json'
SLICES = (('h5',0,5), ('11-20',10,20), ('21-50',20,50))


def inputs(ref, proof, expected, context):
    row = ref['dataset_row']
    path = case_path('S3','test',MAIN,ref)
    check(row==proof['row'] and sha256_file(paths('S3','test',row)[1])==proof['candidate']
          and sha256_file(path)==expected, row)
    inp = candidate('S3','test',ref)
    saved = read_json(path)
    pred = verify_case(ref,inp,saved,context,MAIN)
    check(proof['input']==saved['candidate_sha256'] and pred['status']=='ok'
          and set(pred['u'])==set(pred['order'][:10]),row)
    return inp, saved


def measure(rr, inp, pred):
    """The H=5 call measures latency only. Never replace the archived first ten logits."""
    order = pred['order']
    timing, outputs = {}, {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    docs = {p['file_path']:p['document'] for p in file_packets(inp['documents'])}
    rr.config.update(batch_size=CFG['reranking']['joint_batch_size'],
                     max_tokens=CFG['reranking']['joint_max_tokens'])
    for label,lo,hi in SLICES:
        part = order[lo:hi]
        if label!='h5':
            start = perf_counter()
        values = score_texts(rr,inp['query'],[docs[p] for p in part]) if part else []
        # score_texts copies each logit to the host, matching the original Joint timer.
        timing[label] = perf_counter()-start if part else 0.
        outputs[label] = dict(zip(part,values,strict=True))
    return dict(timing=timing, probe=outputs['h5'],
                u={**pred['u'],**outputs['11-20'],**outputs['21-50']}, **peak())


def validate(item, ref, context, expected, pred):
    order = pred['order']
    check(item['identity']==identity(ref) and item['context']==context
          and item['source']==expected and item['order']==order and
          set(item['u'])==set(order) and set(item['probe'])==set(order[:5])
          and all(item['u'][p]==pred['u'][p] for p in order[:10])
          and all(math.isfinite(x) for field in ('u','probe') for x in item[field].values()),
          ('Joint evidence mismatch',ref['dataset_row']))
    check(item['peak_reserved']>=item['peak_allocated']>0 and
          set(item['timing'])=={label for label,_,_ in SLICES},ref['dataset_row'])
    for label,lo,hi in SLICES:
        elapsed = item['timing'][label]
        check(math.isfinite(elapsed) and (elapsed>0 if order[lo:hi] else elapsed==0),label)


def run():
    started = time()
    code = revision()
    hw = gpu()
    config,adapter = settings('S3','test',MAIN)
    original = read_json(ORIGINAL/'complete.json')
    protocol = read_json(ORIGINAL/'protocol.json')
    check(original['context']==digest(protocol) and original['protocol_sha256']==sha256_file(ORIGINAL/'protocol.json')
          and original['success']==1294 and not original['failed'] and
          protocol['cohort_sha256']==sha256_file(COHORT) and protocol['online'] and
          protocol['config']==config and protocol['adapter_sha256']==adapter and
          PLAN['timing']['extra']==[[11,20],[21,50]],'Frozen Joint run')
    refs = reports('test')
    tasks = list(zip(refs, read_json(COHORT)['rows'],original['case_sha256'],strict=True))
    spec = dict(config_sha256=sha256_file(CONFIG), original_sha256=sha256_file(ORIGINAL/'complete.json'),
                cohort_sha256=sha256_file(COHORT),hardware=hw, adapter_sha256=adapter,
                slices=[list(s) for s in SLICES],warmup=protocol['warmup'],model=MAIN)
    context = digest(spec)
    path = WIDTH/'protocol.json'
    if path.exists():
        check(read_json(path)==spec,'Changed Joint configuration')
    else:
        save(path,spec)
    rr = LocalReranker(ROOT,config)
    check(rr.identity['files_sha256']==protocol['model_identity']['files_sha256'] and
          rr.identity['dtype']==protocol['model_identity']['dtype']=='torch.bfloat16', 'Base weights')
    load_adapter(rr,MODELS/MAIN/f"epoch{EXP['epoch']}")
    check(spec['warmup']==[r['dataset_row'] for r in refs[:EXP['warmups']]],'Warmups')
    for ref,proof,h in tasks[:EXP['warmups']]:
        inp, saved = inputs(ref,proof,h,original['context'])
        measure(rr,inp,saved['prediction'])
    warm = time()-started
    print('Warm',warm,hw,flush=True)
    hashes = []
    counts = dict(added=0,probe=0,files=0)
    peaks = dict(peak_reserved=0,peak_allocated=0)
    seconds = {k:0. for k,_,_ in SLICES}
    for i,(ref,proof,h) in enumerate(tasks,1):
        dest = WIDTH/'cases'/f"{ref['dataset_row']:04d}.json.gz"
        inp, saved = inputs(ref,proof,h,original['context'])
        pred = saved['prediction']
        if dest.exists():
            item = read_json(dest)
        else:
            item = dict(identity=identity(ref),context=context,source=h,order=pred['order'],code=code,
                        **measure(rr,inp,pred))
            save(dest,item)
        validate(item,ref,context,h,pred)
        hashes.append(sha256_file(dest))
        for k in peaks:
            peaks[k] = max(peaks[k],item[k])
        for k in seconds:
            seconds[k] += item['timing'][k]
        counts['added'] += len(item['u'])-len(pred['u'])
        counts['files'] += len(item['u'])
        counts['probe'] += len(item['probe'])
        if i==1 or i%25==0 or i==len(tasks):
            print('Joint',i,'/',len(tasks),counts,round(time()-started,2),peaks,flush=True)
            refresh()
    save(WIDTH/'complete.json',receipt(started,start_code=code,hardware=hw,context=context,
         protocol_sha256=sha256_file(path),case_sha256=hashes,preparation_seconds=warm,
         stage_seconds=seconds,success=len(tasks),failed=0,**counts,**peaks))


if __name__=='__main__':
    with lock(WIDTH):
        run()
