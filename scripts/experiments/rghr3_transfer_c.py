"""Recompute ABC only for the witness arm selected from training data."""
import argparse
from pathlib import Path

import rghr3_matched_c as layout
from rghr3_matched_c import worker, rg, CACHE, check, sha, read
import subprocess
import sys

LOCK = worker.OUT / "transfer_protocol.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    # Keep live retrieval imports out of the frozen scorer process.
    subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('rghr3_transfer_lock.py'))], check=True)
    lock = read(LOCK)
    check(sha(LOCK) == "168cdb7cfcfddfc7e97e994a367a049882f64106a3b97d161fcbaea7ec8b1141", "Training lock")
    args.group, args.methods = "transfer", [lock["choice"]]
    args.prefetch, args.limit = False, None
    rows = read(worker.OLD / "validation.json")
    record = dict(template="exclusion/RemoveAll", template_sha=rg.digest([layout.template(m) for m in rows]),
                  code=[sha(Path(f)) for f in (__file__, layout.__file__, worker.__file__, rg.__file__)],
                  selection=sha(LOCK))
    path = CACHE / args.group / lock["choice"] / "validation/layout.isolated.json"
    if path.exists():
        check(rg.sealed(path) == record, "Changed C layout")
    else:
        rg.seal(path, record)
    worker.proposal = layout.matched
    worker.execute(args)
