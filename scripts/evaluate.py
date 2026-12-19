"""Evaluate complete fixed splits or rebuild/check the five paper tables."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from hyrer.config import ROOT, load_config, read_json, write_json
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predictions',type=Path,help='Identified rankings with original gold labels, JSON array')
    mode.add_argument('--tables',action='store_true',help='Generate canonical CSV and Markdown tables')
    mode.add_argument('--check-tables',action='store_true',help='Check evidence hashes and table freshness')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/evaluation.yaml')
    parser.add_argument('--split',choices=['train','validation','test'])
    parser.add_argument('--dataset',choices=['swe','ghrb'],default='swe')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.tables or args.check_tables:
        from hyrer.evaluation.tables import build_tables
        result=build_tables(check=args.check_tables)
    else:
        from hyrer.evaluation.protocol import SWEProtocol
        cfg=load_config(args.config)
        if args.dataset=='ghrb':
            if args.split:
                parser.error('GHRB uses its complete external cohort; omit --split')
            from hyrer.evaluation.ghrb import summarize_ghrb
            result=summarize_ghrb(read_json(args.predictions))
        else:
            result=SWEProtocol().summarize(args.split or cfg['split'],read_json(args.predictions))
    if args.output:
        write_json(args.output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
