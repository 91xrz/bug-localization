"""Replay both seeds and account for the full ABC differences with unchanged evidence rules."""
from collections import Counter
import importlib.util

from rghr3_eval import (OUT, OLD, STATS, data, c_orders, read, tag, checked_rank, rg, check, SEEDS,
                        measures, save, test_role, holm)
from rghr3_stats import compare, EXCLUSION, INVENTORY
from rghr3_stress import attach
from rghr_statistics import BUNDLE

ENTRY = BUNDLE / "code/scripts/experiments/run_frozen_distilled_baseline.py"
spec = importlib.util.spec_from_file_location("audit_v3_scorer", ENTRY)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
METHODS = {"exclusion": EXCLUSION, "inventory": INVENTORY + ["CorpusFull", "CorpusPlain"],
           "transfer": ["TestEither"]}
PAIRS = [("UnionClip", "NoF"), ("UnionClip", "UnionPlainClip"), ("CorpusFull", "NoF"),
         ("UnionClip", "CorpusFull")]
EXTRA = [("CorpusFull", "CorpusPlain"), ("UnionClip", "PostClip"), ("UnionClip", "UnionFull"),
         ("UnionClip", "RemoveAll"), ("RemoveAll", "FilterBoth"), ("FilterBoth", "FilterB"),
         ("FilterBoth", "PlainBoth"), ("TestEither", "UnionClip"), ("TestEither", "NoF"),
         ("UnionClip", "B0"), ("NoF", "B0")]


def cohort(split):
    if split != "validation":
        rows, _ = data("stress", split, True)
        attach(rows, split, read(OUT / "stress_protocol.json"))
        return rows
    rows = None
    for run, names in METHODS.items():
        group, _ = data(run, "validation")
        if rows is None:
            c_orders(group, run, names + ["NoF", "P90", "B0"])
            rows = group
        else:
            c_orders(group, run, names)
            for r, m in zip(rows, group, strict=True):
                check(r["position"] == m["position"] and r["gold"] == m["gold"], "Attribution alignment")
                for arm in names:
                    r[arm] = m[arm]
                if run == "inventory":
                    r["linked"] = m["linked"]
    return rows


def evidence(split, r, key):
    filename = tag(r) + ".json"
    if split == "validation":
        if key in ("NoF", "P90", "B0"):
            folder = OLD / "rerank" / ("frozen" if key == "B0" else "controlled1")
        else:
            run, = [k for k, methods in METHODS.items() if key in methods]
            folder = OUT / "rerank" / run
        record = rg.sealed(folder / key / "validation/cases" / filename)
        prior = record["prior"]
    else:
        record = rg.sealed(OUT / "external_c" / split / key / filename)
        ranking = checked_rank(OUT / "rankings/stress" / split / filename)
        prior = ranking["methods"][key]["prior"]
    out = {}
    for k, seed in enumerate(SEEDS):
        case = record["seeds"][seed]
        check(case["status"] == "ok", "Inspect model failure before attribution")
        order, raw = scorer.aggregate_max(r[key]["AB"][0], case["chunk_scores"])
        joint = {t["file_path"]: t["score"] for t in case["joint_scores"]}
        check(order == case["Max"] and scorer.fuse(order, raw, joint, prior) == case["ABC"] == r[key]["ABC"][k],
              "Max or Joint replay failed")
        out[seed] = dict(head=order[:10], abc=case["ABC"], logits=[(p, raw[p], joint[p]) for p in order[:10]],
                         prior=prior)
    return out


def attribute(rows, records, new, base):
    counts, changed, gains, transition = Counter(), Counter(), Counter(), Counter()
    details = []
    for r, cases in zip(rows, records, strict=True):
        first, second = set(r[base]["AB"][0]), set(r[new]["AB"][0])
        transition["changed_membership"] += first != second
        extra_gold = (second - first) & r["gold"]
        transition["new_gold_50"] += len(extra_gold)
        for seed in SEEDS:
            a, b = cases[base][seed], cases[new][seed]
            if set(a["head"]) != set(b["head"]):
                kind = "head_set"
            elif a["head"] != b["head"]:
                kind = "head_order"
            elif a["logits"] != b["logits"]:
                kind = "same_head_changed_logits"
            else:
                kind = "same_head_same_logits"
                if all(a["prior"][p] == b["prior"][p] for p in a["head"]):
                    check(a["abc"][:10] == b["abc"][:10], "Unexplained change")
            transition["new_gold_50_to_10"] += len(extra_gold & set(b["head"])) / len(SEEDS)
            transition["new_gold_50_to_1"] += len(extra_gold & set(b["abc"][:1])) / len(SEEDS)
            d = measures(b["abc"], r["gold"])[0] - measures(a["abc"], r["gold"])[0]
            counts[kind] += 1
            gains[kind] += d / (len(rows) * len(SEEDS))
            if abs(d) > 1e-12:
                changed[kind] += 1
                details.append(dict(position=r["position"], repository=r["repository"], issue_id=r["issue_id"],
                                    seed=seed, kind=kind, delta=d, gold=sorted(r["gold"]),
                                    before=a["abc"][:10], after=b["abc"][:10]))
    return dict(counts=dict(counts), changed=dict(changed), delta=dict(gains),
                transition=dict(transition), details=details)


def run(split):
    rows = cohort(split)
    pairs = PAIRS + EXTRA if split == "validation" else PAIRS
    keys = sorted({k for pair in pairs for k in pair})
    records = [{k: evidence(split, r, k) for k in keys} for r in rows]
    attributed = {}
    for a, b in pairs:
        stats = attribute(rows, records, a, b)
        check(sum(stats["counts"].values()) == len(rows) * len(SEEDS), "Partial ABC")
        actual = sum(measures(x, r["gold"])[0] - measures(y, r["gold"])[0]
                     for r in rows for x, y in zip(r[a]["ABC"], r[b]["ABC"], strict=True))
        check(abs(actual / (len(rows) * len(SEEDS)) - sum(stats["delta"].values())) < 1e-12, "Contribution")
        attributed[a + "-" + b] = stats
        if a == "UnionClip" and b == "NoF":
            print(split, a, b, stats["transition"], {k: round(v, 6) for k, v in stats["delta"].items()})
    diagnostics = {}
    if split == "validation":
        for r in rows:
            for name in ("NoF", "P90", "B0"):
                r[name + "_last"] = {"ABC": [[p for p in order if not test_role(p)] for order in r[name]["ABC"]]}
        diagnostics = compare(rows, "ABC", [("CorpusFull", "NoF"), ("CorpusFull", "CorpusPlain"),
            ("UnionClip", "CorpusFull"), ("UnionClip", "NoF_last"), ("UnionClip", "B0_last"),
            ("UnionClip", "P90_last"), ("UnionClip", "B0"), ("NoF", "B0")])
        holm(list(diagnostics.values()))
    save(STATS / ("attribution_" + split + ".json"),
         dict(split=split, n=len(rows), attribution=attributed, diagnostics=diagnostics))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["validation", "lca", "bb"])
    for s in p.parse_args().splits:
        run(s)
