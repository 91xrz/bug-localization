"""Prepare a retained route/block ablation or replay frozen C-component scores."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))


def main():
    from hyrer.config import read_json,write_json
    from hyrer.evaluation.ablations import prepare_variant,component_rankings
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--scores',type=Path,help='Replay C components using a prepared input')
    parser.add_argument('--route',choices=['AB','A','A_filtered','B'],default='AB')
    parser.add_argument('--blocks',choices=['C1','C2','C3'],default='C3')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    inp=read_json(args.input)
    result=component_rankings(inp,read_json(args.scores)) if args.scores else prepare_variant(inp,args.route,args.blocks)
    write_json(args.output,result)


if __name__=='__main__':
    main()
