"""Verified prediction and live, single-GPU online timings on a warm snapshot index."""
import argparse
from contextlib import ExitStack, closing
from time import perf_counter,time
import torch

from hyrer.config import ROOT, read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.pipeline import prepare_single_a
from hyrer.reranking.inference import predict, replay
from hyrer.reranking.model import LocalReranker
from hyrer.retrieval.embeddings import LocalEmbedder, digest
from hyrer.retrieval.prepare import SingleAIndex
from hyrer.retrieval.vector import ExactCosineIndex
from hyrer.training.adapter import load_adapter
from .common import CFG, EXP, RUN, WORK, check, save, receipt, reports, revision
from .fit import CONTROL, MODELS, verify_fit
from .retrieve import DEST, candidate, compact_index, identity, paths, snapshot
from .supervision import gpu, lock, peak

PRED=RUN/'predictions'
FREEZE=RUN/'selection/frozen.json'
MAIN=EXP['main']
CAPACITY=('A',MAIN,*EXP['capacity'])
ARMS=tuple(f'{a}-{s}' for a in EXP['objectives'] for s in EXP['seeds'])
CONTROLS=tuple(f'{CONTROL}-{s}' for s in EXP['seeds'])


def allowed(mode,split,model):
    if split=='validation':
        return mode=='S3' and model==MAIN
    if split=='ghrb':
        from .ghrb_queue import EXTRA
        return mode=='S3' and model in (MAIN, *EXTRA)
    if split!='test':
        return False
    return ((mode=='S3' and model in (*CAPACITY,*ARMS,*CONTROLS)) or
            (mode in ('S0','S1','S2') and model==MAIN))


def settings(mode,split,model):
    check(allowed(mode,split,model),(mode,split,model))
    config=dict(CFG['reranking'])
    version=None
    if model in EXP['capacity']:
        config.update(model_path='models/Qwen3-Reranker-'+model)
    elif model in (*ARMS,*CONTROLS):
        version=verify_fit(model)['epochs'][EXP['epoch']-1]['sha256']
    if split!='validation':
        frozen=read_json(FREEZE)
        check(frozen['main']==MAIN and frozen['epoch']==EXP['epoch'] and
              frozen['fusion']==CFG['fusion'] and frozen['config_sha256']==digest(CFG) and
              frozen['adapter_sha256']==verify_fit(MAIN)['epochs'][-1]['sha256'] and
              frozen['validation_sha256']==sha256_file(PRED/'S3/validation'/MAIN/'complete.json'),
              'Missing or stale development lock')
    return config,version


def index_for(row,catalog,vecs,encoder):
    docs,matrix=snapshot(row,catalog,vecs,'S3',full=True)
    return SingleAIndex(encoder,list(row['files']),docs,ExactCosineIndex(matrix) if docs else None,
                        row['excluded'])


def measure(inp,report,index,rr,config):
    # Inputs and the hot snapshot index have been materialized before starting.
    # GPU outputs are copied back to the host by the scorer at every stage.
    durations={}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=perf_counter()
    if index is not None:
        live=prepare_single_a(index.search(report,timings=durations))
        durations['retrieval_seconds']=perf_counter()-start-durations['query_seconds']
    else:
        live=inp
    if rr is not None:
        output=predict(rr,live,config,CFG['fusion'],timings=durations)
    else:
        output=dict(status=live['status'],ranking=live['paths'])
    torch.cuda.synchronize()
    durations['total_seconds']=perf_counter()-start
    for stage in ('query','retrieval','max','joint','fusion'):
        durations.setdefault(stage+'_seconds',0.)
    if index is not None:
        check(live==inp,'Live query, evidence, prior or candidate order differs from sealed S3 inputs')
    if rr is not None:
        replay(inp,output)
    return output,durations,peak()


def case_path(mode,split,model,row):
    return PRED/mode/split/model/'cases'/f"{row['dataset_row']:04d}.json.gz"


def verify_case(row,inp,prediction,context,model):
    check(prediction['identity']==identity(row) and prediction['context']==context and
          prediction['model']==model and prediction['candidate_sha256']==digest(inp),row['dataset_row'])
    pred=prediction['prediction']
    check(pred['status']==inp['status'] and sorted(pred['ranking'])==sorted(inp['paths']),row['dataset_row'])
    ids=[d['chunk_id'] for d in inp['documents']]
    check(ids==prediction['chunk_ids'] and inp['prior']==prediction['prior'],model)
    if model=='A':
        check(pred['ranking']==inp['paths'],model)
    else:
        check(pred['fusion']==CFG['fusion'] and replay(inp,pred)['replay_verified'],model)
    return pred


def run(mode,split,model):
    started=time()
    code=revision()
    config,adapter=settings(mode,split,model)
    folder=PRED/mode/split/model
    online=mode=='S3' and split=='test' and model in CAPACITY
    with lock(folder), ExitStack() as stack:
        hw=gpu()
        rows=reports(split)
        proof=DEST/mode/split/'complete.json'
        cohort=read_json(proof)
        check(cohort['success']==len(rows) and cohort['failed']==0 and
              cohort['config_sha256']==digest(CFG) and cohort['mode']==mode and cohort['split']==split,proof)
        index_data=None
        encoder=rr=None
        if online:
            index_data=compact_index(mode,split,rows)
            encoder=stack.enter_context(closing(LocalEmbedder(ROOT,CFG['retrieval'])))
            encoder.load_model()
        encoder_bytes=torch.cuda.memory_allocated()
        if model!='A':
            rr=LocalReranker(ROOT,config)
            if adapter:
                load_adapter(rr,MODELS/model/f"epoch{EXP['epoch']}")
        resident=torch.cuda.memory_allocated()
        spec=dict(model=model,mode=mode,split=split,config=config,adapter_sha256=adapter,
                  cohort_sha256=sha256_file(proof),online=online,hardware=hw,
                  model_identity=rr.identity if rr else None,encoder=encoder.identity if encoder else None,
                  fusion=CFG['fusion'],lock_sha256=sha256_file(FREEZE) if split!='validation' else None,
                  warmup=[r['dataset_row'] for r in rows[:EXP['warmups']]])
        context=digest(spec)
        protocol=folder/'protocol.json'
        if protocol.exists():
            check(read_json(protocol)==spec,protocol)
        else:
            save(protocol,spec)
        def evaluate(row,inp):
            index=index_for(row,*index_data,encoder) if online else None
            return measure(inp,row['report'],index,rr,config)
        for row in rows[:EXP['warmups']]:
            evaluate(row,candidate(mode,split,row))
        warm=time()-started
        print('Warm',mode,split,model,round(warm,2),hw,flush=True)
        checksums=[]
        counts={'success':0,'failed':0,'empty':0,'files':0,'chunks':0}
        seconds=0.
        peaks={'peak_allocated':0,'peak_reserved':0}
        for i,(row,record) in enumerate(zip(rows,cohort['rows'],strict=True),1):
            path=case_path(mode,split,model,row)
            row_id=row['dataset_row']
            check(record['row']==row_id and record['candidate']==sha256_file(paths(mode,split,row_id)[1]),row_id)
            inp=candidate(mode,split,row)
            if path.exists():
                result=read_json(path)
            else:
                pred,times,mem=evaluate(row,inp)
                result=dict(identity=identity(row),context=context,model=model,candidate_sha256=record['input'],
                    prediction=pred,chunk_ids=[d['chunk_id'] for d in inp['documents']],prior=inp['prior'],
                    timings=times,code=code,**mem)
                save(path,result)
            pred=verify_case(row,inp,result,context,model)
            checksums.append(sha256_file(path))
            counts['success' if pred['status']=='ok' else 'failed']+=1
            counts['empty']+=int(not inp['paths'])
            counts['chunks']+=len(inp['documents'])
            counts['files']+=len(inp['paths'])
            seconds+=result['timings']['total_seconds']
            for k in peaks:
                peaks[k]=max(peaks[k],result[k])
            if i==1 or i%20==0 or i==len(rows):
                from .status import refresh
                refresh()
                print(model,mode,split,i,'/',len(rows),round(seconds,2),peaks,flush=True)
        save(folder/'complete.json',receipt(started,context=context,model=model,start_code=code,hardware=hw,
                protocol_sha256=sha256_file(protocol),preparation_seconds=warm,request_seconds=seconds,
                encoder_bytes=encoder_bytes,resident_bytes=resident,case_sha256=checksums,**peaks,**counts))


def result_rows(mode,split,model,rows):
    base=PRED/mode/split/model
    summary=read_json(base/'complete.json')
    protocol=read_json(base/'protocol.json')
    check(summary['protocol_sha256']==sha256_file(base/'protocol.json') and
          summary['context']==digest(protocol) and summary['config_sha256']==digest(CFG) and
          (protocol['mode'],protocol['split'],protocol['model'])==(mode,split,model) and
          protocol['cohort_sha256']==sha256_file(DEST/mode/split/'complete.json'),base)
    for row,checksum in zip(rows,summary['case_sha256'],strict=True):
        filename=case_path(mode,split,model,row)
        check(sha256_file(filename)==checksum,filename)
        inp=candidate(mode,split,row)
        saved=read_json(filename)
        verify_case(row,inp,saved,summary['context'],model)
        yield inp,saved


def freeze():
    # One predefined development confirmation. No coefficient sweep or test-set access.
    with lock(FREEZE.parent):
        if FREEZE.exists():
            settings('S3','test',MAIN)
            print('Already frozen',FREEZE,flush=True)
            return
        started=time()
        check(EXP['dev_policy']=='confirm_default_once' and EXP['epoch']==3 and MAIN=='E5-20261203'
              and CFG['fusion']==dict(head=10,joint_weight=.25,prior_weight=4.),'Development policy')
        weight=verify_fit(MAIN)['epochs'][-1]['sha256']
        rows=reports('validation')
        groups={'A':[],'Max':[],'BLRanker':[]}
        for row,(inp,saved) in zip(rows,result_rows('S3','validation',MAIN,rows),strict=True):
            out=saved['prediction']
            for name,ranking in [('A',inp['paths']),('Max',out['order']),('BLRanker',out['ranking'])]:
                groups[name].append(dict(identity(row),position=row['position'],gold=row['gold'],
                                         status=out['status'],ranking=ranking))
        scored={name:SWEProtocol().summarize('validation',data) for name,data in groups.items()}
        check(all(v['reports']==400 for v in scored.values()),'Missing development rows')
        save(FREEZE,receipt(started,main=MAIN,epoch=3,adapter_sha256=weight,fusion=CFG['fusion'],
             validation_sha256=sha256_file(PRED/'S3/validation'/MAIN/'complete.json'),metrics=scored,
             decision='Confirmed prespecified formula on the 400 validation reports. No search.',trials=1))
        print('Locked',CFG['fusion'],weight,scored,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('freeze',*PREFIX_MODES))
    p.add_argument('split',nargs='?')
    p.add_argument('model',nargs='?')
    args=p.parse_args()
    if args.mode=='freeze':
        freeze()
    else:
        run(args.mode,args.split,args.model)
