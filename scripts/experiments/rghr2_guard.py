"""Secondary matched controls. No external execution until a separate seal exists."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from rghr2_data import manifest, digest, sha
from rghr2_rank import compute, SIGN
from bug_localization import rghr2_guard as alg

GUARD=digest([SIGN,sha(Path(alg.__file__)),sha(Path(__file__))])

def score(args):
    split,m=args
    compute(split,m,'guard1',GUARD,alg.methods)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=('pilot','train','validation'))
    args=p.parse_args()
    with ProcessPoolExecutor(8) as pool:
        for split in args.splits:
            t=time.monotonic()
            rows=manifest(split)
            list(pool.map(score,[(split,m) for m in rows]))
            print(split,len(rows),round(time.monotonic()-t,2),flush=True)
