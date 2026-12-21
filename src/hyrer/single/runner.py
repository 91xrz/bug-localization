"""Resource-aware local worker for a fixed training queue, with receipt-based recovery."""
import argparse
import os
import shlex
import subprocess
import sys
from time import time,sleep

from .common import ROOT,RUN,WORK,EXP,check,save,receipt,revision,utc
from .status import LOG,refresh
from .supervision import lock

PY=sys.executable
TRAINING=(('E1-20261203','E5-20261204','E3-20261203'),
          ('E5-20261203','E1-20261204','E3-20261204'))


def wait_for(files, early_exits=()):
    while not all(f.is_file() for f in files):
        for job in early_exits:
            marker=LOG/f'{job}.exit'
            if marker.exists() and marker.read_text().strip() not in ('0',''):
                raise RuntimeError(f'{job} did not finish; see {LOG/job}.log')
        sleep(15)


def free_device(gpu):
    cmd=['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu',
         '--format=csv,noheader,nounits']
    while True:
        used,busy=map(int,subprocess.check_output(cmd,text=True).strip().split(','))
        if used<600 and busy<15:
            return
        print('Device occupied',gpu,used,busy,utc(),flush=True)
        sleep(60)


def execute(name, args, marker, device=None):
    if marker.is_file():
        print('Existing receipt',marker,flush=True)
        return
    if device is not None:
        free_device(device)
    env=dict(os.environ,PYTHONPATH='src',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
             TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',
             OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if device is not None:
        env['CUDA_VISIBLE_DEVICES']=str(device)
    LOG.mkdir(exist_ok=True,parents=True)
    log=LOG/f'{name}.log'
    job=LOG/f'{name}.exit'
    job.write_text('')
    started=time()
    command=[str(x) for x in args]
    data=dict(name=name,start_code=revision(),command=shlex.join(command),device=device,log=str(log),
              expected=str(marker))
    save(WORK/'runs'/f'{name}.json',dict(**data,started=utc(),status='running'))
    refresh()
    print(utc(),device,name,data['command'],flush=True)
    with log.open('a') as stream:
        print(utc(),data,flush=True,file=stream)
        code=subprocess.call(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT,env=env)
    if not marker.is_file() and code==0:
        code=1
    job.write_text(str(code)+'\n')
    entry=receipt(started,**data,exit_code=code,status='failed' if code else 'ok')
    save(WORK/'runs'/f'{name}.json',entry)
    save(WORK/'history'/f'{name}-{int(started)}.json',entry)
    refresh()
    check(code==0,(name,code,log))


def train_queue(lane,device):
    expected={f'{arm}-{seed}' for arm in EXP['objectives'] for seed in EXP['seeds']}
    check(set(TRAINING[0]+TRAINING[1])==expected and len(expected)==6,'Training grid')
    with lock(WORK/'locks'/f'train-{lane}'):
        if lane==0:
            wait_for([WORK/'vectors/S3/ghrb/complete.json'],['s3','chunks'])
        for name in TRAINING[lane]:
            arm,seed=name.split('-')
            required='base/complete.json' if arm=='E1' else 'protocol.json'
            wait_for([RUN/'supervision'/required],['supervision'])
            execute('fit-'+name,[PY,'scripts/train.py','--single-experiment','--arm',arm,'--seed',seed],
                    RUN/'models'/name/'complete.json',device)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lane',type=int,choices=(0,1))
    p.add_argument('--device',type=int)
    args=p.parse_args()
    train_queue(args.lane,args.device if args.device is not None else args.lane)


if __name__=='__main__':
    main()
