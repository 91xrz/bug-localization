"""Keep only the strongest training-only transfer for the costly C audit."""
from pathlib import Path
from rghr3_data import ROOT, OUT, CFG, read, sha, save, check, verify
from rghr3_transfer import HASH

BRANCHES = ["TestEither", "TestCall", "TestName", "TestPair"]
LOCK = OUT / "transfer_protocol.json"


def freeze():
    verify()
    source = OUT / "evaluation/transfer_train.json"
    t = read(source)
    check(t["n"] == 600 and t["split"] == "train" and t["name"] == "transfer", "Training population")
    def score(branch, stage, key="MAP@10"):
        return t["stages"][stage][branch]["means"][key]
    keep = [name for name in BRANCHES if score(name, "B") >= score("UnionClip", "B") and
            all(score(name,k,"Recall@50") >= score("UnionClip",k,"Recall@50") - CFG["recall_tolerance"]
                for k in ("B", "AB"))]
    choice = max(["UnionClip"] + keep, key=lambda name: score(name, "AB"))
    record = dict(choice=choice, training=sha(source), controls=BRANCHES, eligible=keep, algorithm=HASH,
                  reference=sha(OUT / "reference.json"), source=sha(Path(__file__)), swe_test=False,
                  principle="Maximize training AB conditional on B and both R50 checks. Audit choice on dev ABC.",
                  scope="Training-only selection among the four transfer branches. Reused validation set.")
    save(LOCK, record)
    return record


if __name__ == "__main__":
    print(freeze()["choice"], sha(LOCK))
