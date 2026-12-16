"""Paired tests of retained test evidence versus UnionClip and five broken correspondences."""
import argparse
import numpy as np

from rghr3_eval import (data, c_orders, holm, STATS, OUT, CFG, save, tag, checked_rank, check, read,
                        measures, ROOT, sha)
from rghr3_stats import compare, extra
from rghr_statistics import inference
from rghr3_transfer_lock import freeze, LOCK, BRANCHES
from rghr2_data import seal


def run(abc):
    lock = freeze()
    seal(ROOT / "docs/rghr/v3/transfer_protocol.json", LOCK.read_bytes())
    selection = lock["choice"]
    results = {}
    for split in (["validation"] if abc else ["train", "validation"]):
        rows, _ = data("transfer", split)
        if abc:
            c_orders(rows, "transfer", [selection, "NoF"])
            controls, _ = data("inventory", split)
            c_orders(controls, "inventory", ["UnionClip"])
            for r, u in zip(rows, controls, strict=True):
                check(r["position"] == u["position"] and r["UnionClip"]["AB"] == u["UnionClip"]["AB"], "Unpaired")
                r["UnionClip"]["ABC"] = u["UnionClip"]["ABC"]
        w = [checked_rank(OUT / "rankings/transfer/swe" / (tag(r) + ".json"))["witness"] for r in rows]
        counts = {n:{k:sum(int(item["counts"][n][k] > 0) for item in w)
                     for k in ("supported", "active")} for n in BRANCHES}
        print(split, counts)
        for stage in (["ABC"] if abc else ["B", "AB"]):
            pairs = [(n, "UnionClip") for n in ([selection] if abc else BRANCHES)]
            pairs.append((selection, "NoF"))
            tests = compare(rows, stage, pairs)
            if not abc:
                def ap(key):
                    return np.array([measures(r[key][stage][0], r["gold"])[0] for r in rows])
                draws = np.array([ap("TestSwap" + str(i)) for i in range(5)])
                d = ap("TestEither") - draws.mean(axis=0)
                stats = extra(inference(d, [r["repository"] for r in rows],
                                        seed=CFG["seed"], repetitions=CFG["repetitions"]))
                stats["replicates"] = draws.mean(axis=1).tolist()
                tests["TestEither-TestSwap"] = stats
            holm(list(tests.values()))
            for k, t in tests.items():
                print(stage, k, "%+.4f pp" % (100 * t["delta"]), t["wins"], t["losses"],
                      "Holm %.5f" % t["p_holm"])
            results[split + "_" + stage] = dict(paired=tests, counts=counts, protocol=sha(LOCK))
    save(STATS / ("transfer_c.json" if abc else "transfer.json"), results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--abc", action="store_true")
    run(p.parse_args().abc)
