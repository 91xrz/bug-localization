"""Summarize measured C scoring time; no estimate is substituted for a measurement."""
import argparse
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))


def main():
    from hyrer.config import read_json,write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    times=[]
    for path in args.predictions:
        rec=read_json(path)
        if rec['status']=='ok':
            value=rec['scoring_seconds']
            if type(value) not in (int,float) or not math.isfinite(value) or value<0:
                raise ValueError('Invalid measured scoring duration')
            times.append(value)
        elif rec['status']!='failed':
            raise ValueError('Pending cases cannot be summarized')
    if not times:
        raise ValueError('No successful measured predictions')
    write_json(args.output,dict(successful=len(times),failed=len(args.predictions)-len(times),
        total_seconds=sum(times),mean_seconds=statistics.mean(times),median_seconds=statistics.median(times),
        scope='C scoring only; excludes retrieval, generation, loading and failed cases'))


if __name__=='__main__':
    main()
