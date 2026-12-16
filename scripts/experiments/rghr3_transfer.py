"""Frozen mirror/call evidence comparisons on development inputs, with fixed 0.25 cap."""
import argparse
from pathlib import Path

from rghr3_rank import compute, execute, digest, sha, INTERNAL, OUT, tag, check, checked_rank
from rghr3_calibrate import SIGN
from bug_localization import rghr3_transfer as model

HASH = digest([SIGN, sha(Path(__file__)), sha(Path(model.__file__))])


def one(m):
    compute(m, "transfer", HASH, model.transfer)
    before, after = (checked_rank(OUT / "rankings" / run / "swe" / (tag(m) + ".json"))["methods"]
                     for run in ("inventory", "transfer"))
    check(before["UnionClip"] == after["UnionClip"], "Scope or scoring drift")
    for name, arm in after.items():
        if name.startswith("Test"):
            check(set(arm["B"]) == set(before["UnionClip"]["B"]), "B universe")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=INTERNAL)
    execute(one, p.parse_args().splits)
