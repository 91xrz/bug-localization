"""Matched controls on SWE development inputs, no confirmation interface."""
import argparse
from pathlib import Path
from rghr3_rank import compute,execute,digest,sha,INTERNAL,OUT,tag,check,checked_rank
from rghr3_calibrate import SIGN
from bug_localization import rghr3_controls as model
from bug_localization import rghr_ground

HASH=digest([SIGN,sha(Path(__file__)),sha(Path(model.__file__)),sha(Path(rghr_ground.__file__))])


def one(m):
    compute(m,'support',HASH,model.matched)
    a,b=(checked_rank(OUT/'rankings'/run/'swe'/(tag(m)+'.json'))['methods'] for run in ('inventory','support'))
    for k in ('UnionClip','UnionPlainClip'):
        check(a[k]==b[k],'Eligibility or scoring drift')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='+',choices=INTERNAL)
    execute(one,parser.parse_args().splits)
