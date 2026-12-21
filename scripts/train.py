"""Prepare supervision or train the fixed single-adapter HyRER setting."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from hyrer.config import ROOT, load_config, read_json, write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True,help='JSON array of all 600 identified training reports')
    parser.add_argument('--config',type=Path,help='Override the training defaults for the input route')
    parser.add_argument('--model-config',type=Path,default=ROOT/'configs/default.yaml')
    parser.add_argument('--prepare',action='store_true',help='Score base and teacher; output a supervision JSON file')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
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
