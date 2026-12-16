"""Prefill the last validation block of PlainBoth for the main audited forward pass."""
import argparse
from pathlib import Path
import time

import rghr3_c as worker
from rghr3_c import OLD, OUT, CACHE, rg, check, read, sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.run, args.split, args.method, args.audit = "exclusion/swe", "validation", "PlainBoth", False
    args.selection_sha = sha(OLD / "validation.json")
    check(read(OUT / "reference.json")["selection"]["validation"] == args.selection_sha, "Pairing")
    args.code_sha = rg.digest([sha(Path(worker.__file__)), sha(Path(rg.__file__))])
    rows = read(OLD / "validation.json")
    folder = CACHE / "exclusion/PlainBoth/validation"
    rg.OUTPUT = CACHE
    bundle = rg.Bundle("validation", args)
    check(len(rows) == 400 and bundle.selected == rows, "Scope")
    rg.OUT, rg.proposal = OUT, worker.proposal
    students = worker.Students(bundle, args.device)
    begin = time.monotonic()
    for i, meta in enumerate(reversed(rows[250:]), 1):
        # Leave 30 untouched cases between this worker and the forward pass.
        if (folder / "cases" / f"{rows[219]['position']:04d}.json").exists():
            print("Forward pass has reached 220, handing off", i-1, flush=True)
            break
        record = rg.process(bundle, students, meta, args, folder)
        check(record["code_sha256"] == args.code_sha, "Wrong scorer")
        if i==1 or i%25==0:
            print(args.method, "tail", i, round(time.monotonic()-begin,1), flush=True)
    # This helper never constructs a partial metric. rghr3_c audits and summarizes all 400 rows.
