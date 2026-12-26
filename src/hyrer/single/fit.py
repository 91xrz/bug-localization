"""Run one registered LoRA training with atomic, optimizer-step restart state."""
from io import BytesIO
from time import time
import math
import torch

from hyrer.config import ROOT,read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from hyrer.training.train import train
from .common import CFG, EXP, RUN, check, save, atomic, receipt, revision, utc
from .supervision import TRAIN, BASE, lock, samples, load_role, gpu, peak

MODELS=RUN/'models'
CONTROL='NoScale'
OBJECTIVES={**EXP['objectives'], CONTROL:'mixed'}


class Journal:
    def __init__(self,folder):
        self.folder=folder
        self.path=folder/'restart.pt'
        self.start=time()
        self.prior_seconds=0.
        self.completed=[]

    def bind(self,protocol,identity):
        self.protocol=protocol
        self.id=digest([protocol,identity])
        dest=self.folder/'protocol.json'
        if dest.exists():
            check(protocol==read_json(dest) and identity==read_json(self.folder/'model.json'),
                  'Training protocol or student model changed on restart')
        else:
            save(self.folder/'model.json',identity)
            save(dest,protocol)

    def restore(self,params,optimizer):
        if not self.path.exists():
            return 1,[]
        state=torch.load(self.path,map_location='cpu',weights_only=True)
        check(self.id==state['id'] and state['params'].keys()==params.keys(),self.path)
        with torch.no_grad():
            for k,v in params.items():
                check(torch.isfinite(state['params'][k]).all(),k)
                v.copy_(state['params'][k])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if state['cuda'] is not None:
            torch.cuda.set_rng_state(state['cuda'])
        self.prior_seconds=state['seconds']
        self.completed=state['epochs']
        check(len(self.completed)==state['epoch']-1 and
              len(state['losses'])%self.protocol['accumulate_reports']==0,self.path)
        print('Resumed',state['epoch'],len(state['losses']),flush=True)
        return state['epoch'],state['losses']

    def persist(self,epoch,losses,params,optimizer):
        elapsed=time()-self.start+self.prior_seconds
        stream=BytesIO()
        torch.save(dict(id=self.id,epoch=epoch,epochs=self.completed,losses=losses,seconds=elapsed,
                   params={k:p.detach().cpu() for k,p in params.items()},optimizer=optimizer.state_dict(),
                   rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
                   stream)
        atomic(self.path,stream.getvalue())
        status=dict(epoch=epoch,processed=len(losses),epochs_complete=len(self.completed),
                    seconds=elapsed,updated=utc(),**peak())
        save(self.folder/'progress.json',status)
        if self.folder.parent == MODELS:
            from .status import refresh
            refresh()
        print('Checkpoint',epoch,len(losses),round(elapsed,1),flush=True)

    def step(self,epoch,order,losses,params,optimizer):
        if len(losses)%(10*self.protocol['accumulate_reports'])==0 and len(losses)<len(order):
            self.persist(epoch,losses,params,optimizer)

    def epoch(self,epoch,order,losses,params,optimizer):
        check(len(order)==len(losses)==self.protocol['eligible_reports'] and all(map(math.isfinite,losses)),epoch)
        dest=self.folder/f'epoch{epoch}'
        save(dest/'losses.json.gz',dict(report_order=order,losses=losses))
        weights=dest/'adapter.safetensors'
        self.completed.append(dict(epoch=epoch,mean_loss=sum(losses)/len(losses),
                 cumulative_seconds=time()-self.start+self.prior_seconds,adapter_bytes=weights.stat().st_size,
                 sha256=sha256_file(weights),**peak()))
        self.persist(epoch+1,[],params,optimizer)


def verify_fit(name, *, folder=None):
    base=MODELS/name if folder is None else folder
    summary=read_json(base/'complete.json')
    protocol=read_json(base/'protocol.json')
    check(summary['name']==name and summary['config_sha256']==digest(CFG) and
          summary['protocol_sha256']==sha256_file(base/'protocol.json') and
          name==f"{protocol['arm']}-{protocol['seed']}" and
          protocol['objective']==OBJECTIVES[protocol['arm']] and
          len(summary['epochs'])==protocol['epochs']==EXP['epoch'],base)
    if protocol['arm']==CONTROL:
        reference=read_json(MODELS/f"E5-{protocol['seed']}"/'protocol.json')
        check(protocol==dict(reference,arm=CONTROL,scale=1.0,unscaled_kd=True,
                             calibration_rms=reference['scale']), 'Unmatched unscaled control')
    for i,row in enumerate(summary['epochs'],1):
        folder=base/f'epoch{i}'
        adapter=read_json(folder/'adapter_config.json')
        record=read_json(folder/'training.json')
        check(row['sha256']==sha256_file(folder/'adapter.safetensors')==adapter['adapter_sha256']
              and adapter['protocol_sha256']==summary['protocol_sha256'] and
              row['epoch']==record['epoch']==i and math.isfinite(row['mean_loss'])
              and record['mean_loss']==row['mean_loss'] and record['reports']==protocol['eligible_reports']
              and record['pairs']==protocol['pair_count'] and record['scale']==protocol['scale'],folder)
    return summary


def fit(arm,seed):
    check(arm in OBJECTIVES and seed in EXP['seeds'],(arm,seed))
    fit_registered(arm,seed,MODELS/f'{arm}-{seed}')


def fit_registered(arm,seed,folder):
    """Train in the calling experiment's directory, retaining the original v1 guard."""
    name=f'{arm}-{seed}'
    check(arm in OBJECTIVES and folder.name==name and
          (folder.parent!=MODELS or seed in EXP['seeds']),folder)
    with lock(folder):
        if (folder/'complete.json').is_file():
            verify_fit(name,folder=folder)
            print('Verified previous run',name)
            return
        print('Starting',name,flush=True)
        start=time()
        code=revision()
        hw=gpu()
        torch.cuda.reset_peak_memory_stats()
        rows=samples()
        base=load_role(rows,'base')
        counts=base['counts']
        config=dict(TRAIN,seed=seed,arm=arm,objective=OBJECTIVES[arm],
                    expected_reports=counts.get('full',0)+counts.get('partial',0),expected_pairs=counts['pairs'],
                    base_plan_sha256=sha256_file(BASE/'base/complete.json'))
        if arm=='E1':
            # This branch never opens a teacher score, margin, or supervision protocol.
            config.update(teacher=None,eta=0.)
            check(all('teacher_scores' not in row for row in rows),arm)
        else:
            frozen=read_json(BASE/'protocol.json')
            check(frozen['base_sha256']==config['base_plan_sha256'] and
                  frozen['teacher_sha256']==sha256_file(BASE/'teacher/complete.json') and
                  frozen['pairs_sha256']==sha256_file(BASE/'pairs.json.gz') and
                  frozen['pair_count']==config['expected_pairs'] and
                  frozen['eligible_reports']==config['expected_reports'],arm)
            load_role(rows,'teacher')
            config.update(supervision_sha256=sha256_file(BASE/'protocol.json'))
            if arm=='E3':
                config.update(eta=0.)
            if arm==CONTROL:
                config.update(unscaled_kd=True)
        journal=Journal(folder)
        train(rows,CFG['reranking'],config,folder,journal=journal)
        scale_key='calibration_rms' if arm==CONTROL else 'scale'
        check(len(journal.completed)==3 and (arm=='E1' or
              abs(journal.protocol[scale_key]-frozen['scale'])<1e-12),name)
        save(folder/'complete.json',receipt(start,name=name,start_code=code,hardware=hw,epochs=journal.completed,
             protocol_sha256=sha256_file(folder/'protocol.json'),resumed_seconds=journal.prior_seconds,
             success=config['expected_reports'],failed=0,**peak()))
        verify_fit(name,folder=folder)
        print('All epochs verified',name,flush=True)
