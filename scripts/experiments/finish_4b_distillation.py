"""After training, freeze development choices, evaluate and audit the4B study."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from bug_localization.batch import write_json

OUT=ROOT/'results/head_distillation/20261129_4b_v1'


def main():
    while True:
        state=json.loads((OUT/'status.json').read_text())['stage']
        if state=='training_completed':break
        if 'error' in state:raise RuntimeError('Training stopped: inspect status and logs')
        time.sleep(5)
    jobs=[('selection','scripts/analysis/analyze_4b_distillation.py',['select']),
          ('historical_transfer','scripts/analysis/analyze_4b_distillation.py',['evaluate','--device','cuda:1']),
          ('audit_report','scripts/analysis/analyze_4b_distillation.py',['report']),
          ('package','scripts/experiments/package_4b_distillation.py',[])]
    with (OUT/'completion.log').open('a') as log:
        for stage,script,arguments in jobs:
            command=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/script),*arguments,'--output',str(OUT)]
            write_json(OUT/'completion_status.json',{'stage':stage,'started_unix':time.time(),'command':command})
            code=subprocess.call(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if code:
                write_json(OUT/'completion_error.json',{'stage':stage,'returncode':code,'time_unix':time.time()})
                raise RuntimeError('4B completion stage failed: '+stage)
    write_json(OUT/'completion_status.json',{'stage':'completed','finished_unix':time.time()})


if __name__=='__main__':main()
