"""4B untrained/supervised/Astra-distilled rerankers on the frozen500 teacher data."""
import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from run_head_distillation import read,save,now,encoded,predict,evaluate
from train_c_lora import install,adapter_params,logits,save_adapter
from bug_localization.head_distillation import batches,objective
from bug_localization.sharded_reranking import ShardedLocalReranker,weight_files
from bug_localization.snapshot import sha256_file

CONFIG=ROOT/'configs/experiments/distillation_4b_20261129.json'


def prepare(out):
    cfg=read(CONFIG);source=ROOT/cfg['source_dataset'];reference=ROOT/cfg['reference_06b']
    manifest=read(source/'manifest.json');audit=read(ROOT/cfg['teacher_run']/'independent_audit.json')
    if audit['status']!='passed' or sha256_file(source/'manifest.json')!=audit['dataset_manifest_sha256']:
        raise ValueError('Teacher manifest not audited')
    for name,digest in manifest['files_sha256'].items():
        if sha256_file(source/name)!=digest:raise ValueError('Changed teacher data: '+name)
    source_protocol=read(source/'protocol.json')
    for name,digest in source_protocol['files_sha256'].items():
        if sha256_file(Path(name))!=digest:raise ValueError('Teacher dependency changed: '+name)
    out.mkdir(parents=True,exist_ok=False);(out/'data').mkdir()
    for split in ('train','validation'):
        shutil.copy2(source/'data'/(split+'.json'),out/'data'/(split+'.json'))
        if sha256_file(out/'data'/(split+'.json'))!=sha256_file(reference/'data'/(split+'.json')):
            raise ValueError('Data differs from Astra0.6B experiment')
    for name in ('test_inputs.json','test_labels.json','test_source_protocol.json','test_baseline_verification.json'):
        shutil.copy2(reference/name,out/name)
    model=ROOT/cfg['model_path']
    model_files=weight_files(model)+['config.json','tokenizer.json','tokenizer_config.json']
    expected=read(model/'config.json')
    if expected['hidden_size']!=2560 or expected['num_hidden_layers']!=36:
        raise ValueError('Unexpected4B model architecture')
    files=[CONFIG,Path(__file__),source/'manifest.json',source/'protocol.json',
        ROOT/'src/bug_localization/sharded_reranking.py',ROOT/'src/bug_localization/head_distillation.py',
        ROOT/'src/bug_localization/reranking.py',ROOT/'scripts/experiments/run_head_distillation.py',
        ROOT/'scripts/experiments/train_c_lora.py',ROOT/'configs/retrieval/reranker.json',
        *[out/'data'/(s+'.json') for s in ('train','validation')],
        *[out/n for n in ('test_inputs.json','test_labels.json','test_source_protocol.json','test_baseline_verification.json')]]
    save(out/'protocol.json',{'config':cfg,'created_at':now(),'counts':{'train':333,'validation':167,'eligible_training':312},
        'training_projects':source_protocol['training_projects'],'validation_projects':source_protocol['validation_projects'],
        'teacher_manifest_sha256':sha256_file(source/'manifest.json'),
        'model_files_sha256':{str((model/n).resolve()):sha256_file(model/n) for n in model_files},
        'files_sha256':{str(p.resolve()):sha256_file(p) for p in files}})
    save(out/'status.json',{'stage':'prepared','updated_at':now()})
    print('Prepared4B study on identical333/167 teacher data.',flush=True)


def verify(out):
    p=read(out/'protocol.json')
    for name,digest in p['files_sha256'].items():
        if sha256_file(Path(name))!=digest:raise ValueError('Frozen file changed: '+name)
    return p


def load_model(out,device):
    p=verify(out);cfg=p['config'];original=read(ROOT/'configs/retrieval/reranker.json')
    rr=ShardedLocalReranker(ROOT,{**original,'model_path':cfg['model_path'],'device':device,'max_tokens':cfg['input_tokens']})
    for name,digest in p['model_files_sha256'].items():
        if rr.identity['files_sha256'][Path(name).name]!=digest:raise ValueError('4B weights changed')
    return rr


def group_objective(scores,group,cfg,arm,divisor):
    row=group['row'];labels=[p in set(row['gold']) for p in row['head']]
    return objective(scores,labels,row['teacher_ranks'],arm,cfg['teacher_weight'],cfg['protection_weight'])/divisor


def direct_update(rr,group,cfg,arm,divisor):
    import torch
    values=[None]*len(group['ids'])
    for ix in batches(group['ids'],cfg['microbatch_tokens']):
        live=logits(rr,[group['ids'][i] for i in ix])
        for i,s in zip(ix,live,strict=True):values[i]=s
    loss=group_objective(torch.stack(values),group,cfg,arm,divisor)
    if not torch.isfinite(loss):raise ValueError('Nonfinite report loss')
    loss.backward()
    return float(loss.detach())*divisor


def replay_update(rr,group,cfg,arm,divisor):
    import torch
    scores=torch.tensor(predict(rr,group,cfg['microbatch_tokens']),device=rr.model.device,requires_grad=True)
    loss=group_objective(scores,group,cfg,arm,divisor)
    weights,=torch.autograd.grad(loss,scores)
    for ix in batches(group['ids'],cfg['microbatch_tokens']):
        live=logits(rr,[group['ids'][i] for i in ix])
        if not torch.allclose(live.detach(),scores[ix].detach(),atol=1e-4,rtol=0):
            raise ValueError('Gradient replay score mismatch')
        live.backward(weights[ix])
    return float(loss.detach())*divisor


def training_mode(rr,cfg):
    if cfg['gradient_checkpointing']:
        rr.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        rr.model.enable_input_require_grads()
    rr.model.train()


def run_trial(out,name,arm,device,profile=False):
    import torch
    cfg=verify(out)['config'];torch.set_num_threads(6);torch.manual_seed(cfg['seed'])
    target=out/('profiles' if profile else 'trials')/name;target.mkdir(parents=True,exist_ok=False)
    rr=load_model(out,device)
    rows=read(out/'data/train.json');val=read(out/'data/validation.json')
    groups=encoded(rr,rows,cfg['input_tokens']);validation=encoded(rr,val,cfg['input_tokens'])
    eligible=[g for g in groups if 0<sum(p in set(g['row']['gold']) for p in g['row']['head'])<len(g['row']['head'])]
    if len(eligible)!=312:raise ValueError('Training selection changed')
    targets=install(rr.model,cfg['rank'],cfg['alpha']);params=list(adapter_params(rr.model).values())
    if any(getattr(m,'p',0)>0 for m in rr.model.modules() if isinstance(m,torch.nn.Dropout)):
        raise ValueError('Dropout prevents deterministic report-gradient checks')
    opt=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=0.)
    settings={'name':name,'arm':arm,'config':cfg,'rank':cfg['rank'],'alpha':cfg['alpha'],
        'dataset_protocol_sha256':sha256_file(out/'protocol.json'),'device':device,'base_model':rr.identity,
        'training_reports':333,'eligible_training_reports':len(eligible),'validation_reports':167,
        'teacher_available_training_reports':sum(g['row']['teacher_ok'] for g in eligible),
        'trainable_parameters':sum(p.numel() for p in params),'test_outcomes_opened':False}
    save(target/'protocol.json',settings)
    save(target/'input_lengths.json',{s:{'file_inputs':sum(len(g['ids']) for g in gs),
        'max_tokens':max(len(ids) for g in gs for ids in g['ids']),
        'query_truncated_files':sum(m['query_truncated'] for g in gs for m in g['lengths']),
        'document_truncated_files':sum(m['document_truncated'] for g in gs for m in g['lengths'])}
        for s,gs in [('train',groups),('validation',validation)]})
    updater=direct_update if cfg['gradient_method']=='direct_checkpointed_report' else replay_update
    start=time.monotonic()
    if profile:
        training_mode(rr,cfg)
        # Use the previous study's score-gradient replay; validate real checkpointed execution.
        sample=eligible[0];opt.zero_grad(set_to_none=True)
        loss_check=replay_update(rr,sample,cfg,arm,1)
        norm2=0.
        for p in params:
            if p.grad is None or not torch.isfinite(p.grad).all():raise ValueError('Missing/nonfinite adapter gradient')
            norm2+=float(p.grad.float().square().sum())
        if norm2<=0:raise ValueError('All adapter gradients are zero')
        save(target/'gradient_check.json',{'status':'passed','loss':loss_check,'gradient_L2':norm2**.5,
            'checks':['same report-gradient replay as0.6B','live scores equal detached scores','finite/nonzero adapter gradients']})
        chosen=sorted(eligible,key=lambda g:max(map(len,g['ids'])),reverse=True)[:2]+eligible[:2]
        timings=[]
        for group in chosen:
            opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats(rr.model.device)
            torch.cuda.synchronize(rr.model.device);begin=time.monotonic()
            loss=updater(rr,group,cfg,arm,1)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
            torch.cuda.synchronize(rr.model.device)
            record={'position':group['row']['position'],'seconds':time.monotonic()-begin,'loss':loss,
                    'peak_allocated_mib':torch.cuda.max_memory_allocated(rr.model.device)/2**20,
                    'peak_reserved_mib':torch.cuda.max_memory_reserved(rr.model.device)/2**20}
            timings.append(record);print(record,flush=True)
        save(target/'summary.json',{'status':'passed','timings':timings,'elapsed_seconds':time.monotonic()-start,
            'gradient_method':cfg['gradient_method'],'gradient_checkpointing':cfg['gradient_checkpointing']})
        return
    eval_cfg={**cfg,'microbatch_tokens':cfg['inference_microbatch_tokens']}
    base=evaluate(rr,validation,eval_cfg);save(target/'validation_epoch0.json',base)
    print('untrained4B validation',base['summary'],flush=True)
    history=[];steps=0;rng=random.Random(cfg['seed'])
    for epoch in range(1,cfg['epochs']+1):
        training_mode(rr,cfg);order=eligible.copy();rng.shuffle(order)
        save(target/f'epoch{epoch}_order.json',[g['row']['id'] for g in order]);losses=[]
        for offset in range(0,len(order),cfg['accumulate_reports']):
            mini=order[offset:offset+cfg['accumulate_reports']];opt.zero_grad(set_to_none=True)
            for group in mini:losses.append(updater(rr,group,cfg,arm,len(mini)))
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();steps+=1
            if steps%1==0 or offset+len(mini)==len(order):
                progress={'stage':'training','epoch':epoch,'processed':offset+len(mini),'total':len(order),
                    'steps':steps,'mean_loss':sum(losses)/len(losses),'elapsed_seconds':time.monotonic()-start,'updated_at':now()}
                save(target/'status.json',progress);print(progress,flush=True)
        result=evaluate(rr,validation,eval_cfg);save(target/f'validation_epoch{epoch}.json',result)
        checkpoint=target/f'epoch{epoch}';save(checkpoint/'protocol.json',{**settings,'epoch':epoch})
        save_adapter(rr,checkpoint/'adapter',settings,targets)
        history.append({'epoch':epoch,'mean_loss':sum(losses)/len(losses),'validation':result['summary']})
        print('validation',epoch,result['summary'],flush=True)
    save(target/'summary.json',{'history':history,'steps':steps,'trainable_parameters':sum(p.numel() for p in params),
        'elapsed_seconds':time.monotonic()-start,'peak_allocated_mib':torch.cuda.max_memory_allocated(rr.model.device)/2**20})
    save(target/'status.json',{'stage':'completed','updated_at':now()})


def control(out):
    cfg=verify(out)['config'];profile=out/'profiles'/cfg.get('preflight_profile','memory_gradient')/'summary.json'
    if not profile.exists() or read(profile)['status']!='passed':raise ValueError('Run memory/gradient preflight first')
    checked_cfg=read(profile.parent/'protocol.json')['config']
    for key in ('input_tokens','microbatch_tokens','gradient_checkpointing','gradient_method','rank','alpha'):
        if checked_cfg[key]!=cfg[key]:raise ValueError('Preflight no longer matches training settings')
    processes={};handles=[]
    for t in cfg['trials']:
        if (out/'trials'/t['name']).exists():raise FileExistsError('Trial already exists: '+t['name'])
    for t in cfg['trials']:
        command=[str(ROOT/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),'train','--output',str(out),
                 '--name',t['name'],'--arm',t['arm'],'--device',f"cuda:{t['gpu']}"]
        log=(out/(t['name']+'.log')).open('a');handles.append(log)
        proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        processes[t['name']]={'process':proc,'command':command,'gpu':t['gpu']};print('started',t['name'],'PID',proc.pid,flush=True)
    save(out/'workers.json',{n:{'pid':p['process'].pid,'command':p['command'],'gpu':p['gpu']} for n,p in processes.items()})
    try:
        while True:
            codes={n:p['process'].poll() for n,p in processes.items()}
            if any(c not in (None,0) for c in codes.values()):
                save(out/'status.json',{'stage':'training_error','returncodes':codes,'updated_at':now()});raise RuntimeError('4B training failed')
            if all(c==0 for c in codes.values()):break
            save(out/'status.json',{'stage':'training','updated_at':now(),'workers':{
                n:read(out/'trials'/n/'status.json') if (out/'trials'/n/'status.json').exists() else {'stage':'initializing'} for n in processes}})
            time.sleep(5)
        save(out/'status.json',{'stage':'training_completed','updated_at':now()})
    finally:
        for h in handles:h.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','profile','train','control'))
    p.add_argument('--output',type=Path,default=ROOT/read(CONFIG)['output'])
    p.add_argument('--name');p.add_argument('--arm',choices=('supervised','distill_guarded'),default='distill_guarded')
    p.add_argument('--device',default='cuda:1')
    a=p.parse_args();out=a.output.resolve()
    if a.action=='prepare':prepare(out)
    elif a.action=='control':control(out)
    else:run_trial(out,a.name or 'memory_gradient',a.arm,a.device,a.action=='profile')
