"""Run only the additional RQ3 GPU work. No new retrieval, teacher calls or model selection."""
import argparse

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .common import CFG, EXP, RUN, WORK, check
from .fit import CONTROL, MODELS, verify_fit
from .infer import MAIN, PRED, settings
from .runner import PY, execute
from .supervision import TRAIN, lock

CONFIG = ROOT/'configs/rq3-supplement.json'
PLAN = read_json(CONFIG)
GROUP = PLAN['name']
CACHE = WORK/GROUP
WIDTH = RUN/GROUP/'joint'
PUBLIC = ROOT/'results'/GROUP


def preflight():
    c = PLAN['control']
    check(c==dict(arm=CONTROL,objective='mixed',unscaled_kd=True,loss_scale=1.,eta=TRAIN['eta'],
                  seeds=EXP['seeds'],pair_seed=TRAIN['pair_seed']) and
          (PLAN['main'],PLAN['epoch'],PLAN['split'],PLAN['mode'])==(MAIN,3,'test','S3') and
          CFG['fusion']==dict(head=10,joint_weight=.25,prior_weight=4.) and
          PLAN['widths']==[5,10,20,50] and TRAIN['scale'] is None, 'Changed RQ3 plan')
    for rel,h in PLAN['input_sha256'].items():
        check(sha256_file(ROOT/rel)==h,rel)
    for seed in c['seeds']:
        verify_fit(f'E5-{seed}')
    cfg,adapter = settings('S3','test',MAIN)
    prior = read_json(PRED/'S3/test'/MAIN/'protocol.json')
    check(prior['config']==cfg and prior['adapter_sha256']==adapter,MAIN)
    for name, h in prior['model_identity']['files_sha256'].items():
        check(sha256_file(ROOT/cfg['model_path']/name)==h,name)
    print('Verified frozen S3, training inputs, 0.6B weights, E5 checkpoints and original cohorts.',flush=True)


def control(seed,device):
    name = f'{CONTROL}-{seed}'
    execute('fit-'+name,[PY,'scripts/train.py','--single-experiment','--arm',CONTROL,'--seed',seed],
            MODELS/name/'complete.json',device)
    verify_fit(name)
    execute('eval-S3-test-'+name,[PY,'-m','hyrer.single.infer','S3','test',name],
            PRED/'S3/test'/name/'complete.json',device)


def run(lane, device):
    preflight()
    with lock(CACHE/f'lane-{lane}'):
        if lane==1:
            execute('rq3-width',[PY,'-m','hyrer.single.rq3_width'],WIDTH/'complete.json',device)
        control(PLAN['control']['seeds'][lane],device)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lane',type=int,choices=(0,1))
    p.add_argument('--device',type=int)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.check:
        preflight()
    elif args.lane is None or args.device is None:
        p.error('Choose --check or set --lane and --device')
    else:
        run(args.lane,args.device)
