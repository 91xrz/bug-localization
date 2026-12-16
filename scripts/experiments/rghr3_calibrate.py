"""Calibration comparisons use identical B file membership and the frozen v1 fusion."""
import argparse
from pathlib import Path
from rghr3_rank import compute, execute, digest, VERSION, sha, INTERNAL
from bug_localization import rghr3_calibrate as model

SIGN=digest([VERSION,sha(Path(__file__)),sha(Path(model.__file__))])


def evaluate(m):
    compute(m,'calibration',SIGN,model.calibration)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('splits',nargs='+',choices=INTERNAL)
    execute(evaluate,ap.parse_args().splits)
