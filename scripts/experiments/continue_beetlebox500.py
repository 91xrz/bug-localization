"""Supervise the two-GPU BeetleBox500 experiment through evaluation and audit."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_beetlebox500 import load,read,save,shard
from bug_localization.snapshot import sha256_file


def alive(pid):
    try:
        os.kill(pid,0)
        return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except (ProcessLookupError,FileNotFoundError):return False


def main(args):
    out=args.run.resolve();p,rows=load(out);workers=read(out/'generation_workers.json')
    files=[Path(__file__),ROOT/'scripts/analysis/evaluate_beetlebox500.py',ROOT/'scripts/analysis/audit_beetlebox500.py',
           ROOT/'scripts/analysis/evaluate_bench4bl_coefficients.py',ROOT/'scripts/analysis/audit_bench4bl_coefficients.py']
    frozen={str(f):sha256_file(f) for f in files}
    save(out/'controller_protocol.json',{'started_unix':time.time(),'python':str(ROOT/'.venv/bin/python'),
        'physical_gpus':p['physical_gpus'],'generation_workers':workers,'files_sha256':frozen})
    def state(stage,**extra):save(out/'controller_status.json',{'status':'running','stage':stage,'updated_unix':time.time(),**extra})
    def done(part,subset=rows):return all((out/part/f"{r['position']:04d}.sha256").exists() for r in subset)
    def check():
        load(out)
        if any(sha256_file(Path(f))!=h for f,h in frozen.items()):raise ValueError('Controller/evaluation changed during experiment')
    while not done('generation'):
        errors=[]
        for w in workers:
            selected=[r for r in rows if shard(r,'generate',p['workers'])==w['worker']]
            if not done('generation',selected) and not alive(w['pid']):errors.append(w)
        completed=sum((out/'generation'/f"{r['position']:04d}.sha256").exists() for r in rows)
        state('generate',completed=completed,expected=len(rows),failed_workers=errors)
        if errors and all(not alive(w['pid']) or done('generation',[r for r in rows if shard(r,'generate',p['workers'])==w['worker']]) for w in workers):
            raise RuntimeError('Generation incomplete; inspect worker logs')
        time.sleep(20)
    def wait_memory():
        while True:
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            memory={int(r.split(',')[0]):int(r.split(',')[1]) for r in raw.splitlines()}
            if all(memory[gpu]>=8000 for gpu in p['physical_gpus']):return
            state('waiting_for_GPU_memory',free_mib=memory);time.sleep(30)
    def parallel_stage(stage,part):
        check();wait_memory();children=[];logs=[]
        try:
            for worker,gpu in enumerate(p['physical_gpus']):
                env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
                log=(out/f'{stage}_worker{worker}.log').open('a');logs.append(log)
                command=[str(ROOT/'.venv/bin/python'),'-u','scripts/experiments/run_beetlebox500.py','--output',str(out),'--stage',stage,'--worker',str(worker)]
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                children.append(process)
            save(out/f'{stage}_workers.json',[{'worker':i,'gpu':p['physical_gpus'][i],'pid':c.pid} for i,c in enumerate(children)])
            while any(c.poll() is None for c in children):
                completed=sum((out/part/f"{r['position']:04d}.sha256").exists() for r in rows)
                state(stage,completed=completed,expected=len(rows),returncodes=[c.poll() for c in children]);time.sleep(20)
            if any(c.returncode for c in children):raise RuntimeError(stage+' worker failed; successful checkpoints retained')
            if not done(part):raise ValueError(stage+' did not cover all500')
        finally:
            for log in logs:log.close()
    for stage,part in [('retrieve','inputs'),('rerank','scores')]:
        if not done(part):parallel_stage(stage,part)
    for stage,script in [('evaluate','scripts/analysis/evaluate_beetlebox500.py'),('audit','scripts/analysis/audit_beetlebox500.py')]:
        check();state(stage)
        with (out/(stage+'.log')).open('a') as log:
            subprocess.run([str(ROOT/'.venv/bin/python'),'-u',script,'--run',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    check()
    if read(out/'independent_audit.json')['status']!='passed':raise ValueError('Independent audit did not pass')
    save(out/'controller_status.json',{'status':'completed','updated_unix':time.time(),
        'report':str(out/'analysis/report.md'),'audit_sha256':sha256_file(out/'independent_audit.json')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    with (args.run/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(args)
        except Exception as error:
            save(args.run/'controller_status.json',{'status':'failed','updated_unix':time.time(),'error':str(error),'traceback':traceback.format_exc()});raise
