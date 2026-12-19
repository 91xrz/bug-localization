"""Replay fusion-weight settings on one authenticated set of raw C scores."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))


def main():
    from hyrer.config import read_json,write_json
    from hyrer.reranking.inference import replay,fuse_scores
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--beta',type=float,nargs='+',default=[0.,.25,.5,1.])
    parser.add_argument('--prior-weight',type=float,nargs='+',default=[0.,2.,4.,8.])
    parser.add_argument('--normalization', action='store_true', help='Replay fixed clip12 and minmax controls')
    parser.add_argument('--full-scores', type=Path, help='Independent K50 scores for Max-gate controls')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    inp=read_json(args.input);rec=replay(inp,read_json(args.scores))
    result={f'beta={b:g},lambda={w:g}':fuse_scores(rec['order'],rec['z'],rec['u'],inp['prior'],
                                               joint_weight=b,prior_weight=w)
            for b in args.beta for w in args.prior_weight}
    if args.normalization:
        from hyrer.evaluation.sensitivity import normalized_ranking
        result.update({name:normalized_ranking(inp,rec,name) for name in ('clip12','minmax')})
    if args.full_scores:
        from hyrer.evaluation.sensitivity import gate_rankings
        result.update(gate_rankings(inp,rec,read_json(args.full_scores)))
    write_json(args.output,result)


if __name__=='__main__':
    main()
