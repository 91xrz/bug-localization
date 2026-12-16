"""Benchmark a separate non-test-only universe without modifying the official series."""
import argparse
from pathlib import Path
from rghr3_rank import compute, execute, digest, VERSION, sha, INTERNAL, OUT, tag, read, check
from rghr3_scope import VERSION as SCOPE
from rghr3_calibrate import SIGN
from bug_localization import rghr3_inventory as model

HASH=digest([VERSION,SCOPE,SIGN,sha(Path(__file__)),sha(Path(model.__file__))])


def evaluate(m):
    path=OUT/'scope'/(tag(m)+'.json')
    a=read(path)
    check(a['version']==SCOPE and a['meta']==m,'Analysis version')
    compute(m,'inventory',digest([HASH,sha(path)]),lambda r:model.inventory(r,a))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('splits',nargs='+',choices=INTERNAL)
    execute(evaluate,ap.parse_args().splits)
