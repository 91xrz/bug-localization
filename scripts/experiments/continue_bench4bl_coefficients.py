"""Supervise Bench4BL collection, frozen selection, testing and independent audit."""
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
from run_bench4bl_coefficients import load,read,save
from bug_localization.snapshot import sha256_file


def alive(pid):
    try:
        os.kill(pid,0)
        return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]!='Z'
    except (ProcessLookupError,FileNotFoundError):return False


def main(args):
    out=args.run.resolve();p,rows=load(out)
    files=[Path(__file__),ROOT/'scripts/analysis/evaluate_bench4bl_coefficients.py',ROOT/'scripts/analysis/audit_bench4bl_coefficients.py']
    hashes={str(path):sha256_file(path) for path in files}
    save(out/'controller_protocol.json',{'started_unix':time.time(),'gpu':args.gpu,'generation_pid':args.generation_pid,'files_sha256':hashes})
    def state(stage,**extra):save(out/'controller_status.json',{'status':'running','stage':stage,'updated_unix':time.time(),**extra})
    def complete(part):return all((out/part/f"{r['position']:04d}.sha256").exists() for r in rows)
    while not complete('generation'):
        state('generation',progress=read(out/'generation_progress.json') if (out/'generation_progress.json').exists() else {})
        if not alive(args.generation_pid):raise RuntimeError('Generation worker stopped before completion; inspect generation.log')
        time.sleep(20)
    if not (out/'historical_transfer.json').exists():raise ValueError('Historical transfer must freeze before Bench4BL scoring')
    def stage(name,command,gpu=True):
        load(out)
        if any(sha256_file(Path(path))!=checksum for path,checksum in hashes.items()):raise ValueError('Frozen controller/analysis changed')
        if gpu:
            while True:
                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
                free={int(r.split(',')[0]):int(r.split(',')[1]) for r in raw.splitlines()}[args.gpu]
                if free>=8000:break
                state('waiting_for_GPU',free_mib=free);time.sleep(30)
        state(name);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(args.gpu)
        with (out/(name+'.log')).open('a') as log:
            subprocess.run([str(ROOT/'.venv/bin/python'),'-u',*command],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    for part,name in [('inputs','retrieve'),('scores','rerank')]:
        if not complete(part):stage(name,['scripts/experiments/run_bench4bl_coefficients.py','--output',str(out),'--stage',name])
    stage('evaluate',['scripts/analysis/evaluate_bench4bl_coefficients.py','--run',str(out),'--stage','evaluate'],gpu=False)
    stage('audit',['scripts/analysis/audit_bench4bl_coefficients.py','--run',str(out)],gpu=False)
    if read(out/'independent_audit.json')['status']!='passed':raise ValueError('Final audit failed')
    save(out/'controller_status.json',{'status':'completed','updated_unix':time.time(),'report':str(out/'analysis/report.md'),
        'audit_sha256':sha256_file(out/'independent_audit.json')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--generation-pid',type=int,required=True);parser.add_argument('--gpu',type=int,default=1);args=parser.parse_args()
    with (args.run/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(args)
        except Exception as error:
            save(args.run/'controller_status.json',{'status':'failed','updated_unix':time.time(),'error':str(error),'traceback':traceback.format_exc()});raise
