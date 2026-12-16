"""Sensitivity of UnionClip to fixed components of the NoF path predicate. SWE development only."""
import argparse
from copy import copy
from pathlib import Path

import numpy as np

from rghr3_rank import compute, execute, digest, sha, INTERNAL, OUT, tag, check, checked_rank
from rghr3_calibrate import SIGN
from bug_localization.rghr3 import take
from bug_localization.rghr3_calibrate import reduced, refine

HASH = digest([SIGN, sha(Path(__file__))])


def rules(path):
    head, *dirs = path.lower().split("/")[::-1]
    name = head.startswith("test_") or head.endswith("_test.py")
    directory = any(d in {"test", "tests", "testing"} for d in dirs)
    return dict(FileName=name, DirectoryOnly=directory, PluralOrName=name or "tests" in dirs,
                UnionClip=directory or name)


def apply(r):
    out = r.references()
    flags = [rules(p) for p in r.paths]
    sizes = {}
    for name in flags[0]:
        active = copy(r)
        active.test = np.asarray([v[name] for v in flags])
        if name == "UnionClip":
            check(np.array_equal(active.test, r.test), "Path predicate drift")
        active.prod = r.ids[~active.test]
        active.eligible = active.prod[:50]
        active.a50 = {i for i in r.a50 if not active.test[i]}
        weight, logic, _ = reduced(active)
        raw = refine(active, weight * logic)
        order = take(raw, active.eligible)
        out[name] = active.fuse(order, raw, True)
        sizes[name] = int(active.test.sum())
    return out, dict(excluded=sizes)


def run(m):
    compute(m, "roles", HASH, apply)
    a,b = (checked_rank(OUT / "rankings" / run / "swe" / (tag(m)+".json")) for run in ("roles", "inventory"))
    check(a["methods"]["UnionClip"] == b["methods"]["UnionClip"], "UnionClip no longer equivalent")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=INTERNAL)
    execute(run, p.parse_args().splits)
