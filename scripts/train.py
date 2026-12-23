"""Prepare supervision or train the fixed single-adapter HyRER setting."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from hyrer.config import ROOT, load_config, read_json, write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,help='JSON array of all 600 identified training reports')
    parser.add_argument('--config',type=Path,help='Override the training defaults for the input route')
    parser.add_argument('--model-config',type=Path,default=ROOT/'configs/default.yaml')
    parser.add_argument('--prepare',action='store_true',help='Score base and teacher; output a supervision JSON file')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--single-experiment', action='store_true', help='Use the isolated fixed S3 experiment')
    parser.add_argument('--role',choices=('base','teacher','both'),default='both')
    parser.add_argument('--arm',choices=('E1','E3','E5','NoScale'))
    parser.add_argument('--seed',type=int,choices=(20261203,20261204))
    args=parser.parse_args()
    if args.single_experiment:
        if any((args.data,args.output,args.config)) or args.model_config!=ROOT/'configs/default.yaml':
            parser.error('The fixed single experiment owns all configuration and artifact paths')
        if args.prepare:
            if args.arm or args.seed:
                parser.error('Supervision does not depend on an arm or a training seed')
            from hyrer.single.supervision import prepare
            prepare(args.role)
        else:
            if not args.arm or not args.seed or args.role!='both':
                parser.error('Choose --arm and --seed for a single training run')
            from hyrer.single.fit import fit
            fit(args.arm,args.seed)
        return
    if not args.data or not args.output:
        parser.error('--data and --output are required for file-based runs')
    from hyrer.training.train import default_training_config, prepare_supervision, train
    rows=read_json(args.data)
    cfg=load_config(args.config or default_training_config(rows))
    model=load_config(args.model_config)['reranking']
    if args.prepare:
        write_json(args.output,prepare_supervision(rows,model,cfg))
    else:
        train(rows,model,cfg,args.output)


if __name__=='__main__':
    main()
