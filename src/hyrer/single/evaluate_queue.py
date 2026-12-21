"""Run the two evaluation lanes only after all six predeclared fits are verified."""
import argparse
from .common import EXP,WORK
from .fit import MODELS,verify_fit
from .infer import ARMS,CAPACITY,MAIN,PRED,FREEZE
from .runner import PY,execute,wait_for
from .supervision import lock


def evaluate_queue(lane,device):
    with lock(WORK/'locks'/f'eval-{lane}'):
        wait_for([MODELS/name/'complete.json' for name in ARMS],['train0','train1'])
        for name in ARMS:
            verify_fit(name)
        def infer(mode,split,name):
            execute(f'eval-{mode}-{split}-{name}',[PY,'-m','hyrer.single.infer',mode,split,name],
                    PRED/mode/split/name/'complete.json',device)
        if lane==0:
            infer('S3','validation',MAIN)
            execute('freeze',[PY,'-m','hyrer.single.infer','freeze'],FREEZE)
            for name in CAPACITY:
                infer('S3','test',name)
        else:
            wait_for([FREEZE],['eval0'])
            infer('S3','ghrb',MAIN)
            for name in ARMS:
                if name!=MAIN:
                    infer('S3','test',name)
            for mode in EXP['prefix_modes']:
                if mode=='S3':
                    continue
                execute('index-'+mode,['bash','scripts/blranker_index.sh',mode,'test'],
                        WORK/'retrieval'/mode/'test/complete.json',device)
                infer(mode,'test',MAIN)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('lane',choices=(0,1),type=int)
    p.add_argument('--device',type=int)
    args=p.parse_args()
    evaluate_queue(args.lane,args.device if args.device is not None else args.lane)
