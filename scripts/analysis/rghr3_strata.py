"""Scope and exposure diagnostics. All subgroups use the same unmodified denominator per issue."""
import argparse
from collections import Counter
import numpy as np

from rghr3_eval import OUT, STATS, read, save, data, c_orders, tag, check, measures, vector, test_role
from rghr3_data import load, verify


def group(rows, stage, key):
    vals = [r for r, flags in rows if flags[key]]
    if not vals:
        return {"n": 0}
    def score(method):
        return np.array([[measures(order, r["gold"]) for order in r[method][stage]] for r in vals]).mean(1)
    baseline, method = score("NoF"), score("UnionClip")
    delta = method - baseline
    return dict(n=len(vals), baseline=vector(baseline.mean(0)), method=vector(method.mean(0)),
                difference=vector(delta.mean(0)), wins=int((delta[:,0] > 1e-12).sum()),
                losses=int((delta[:,0] < -1e-12).sum()))


def summarize(split, abc=False):
    rows, _ = data("inventory", split)
    if abc:
        c_orders(rows, "inventory", ["NoF", "UnionClip"])
    cases, short = [], []
    totals = Counter()
    for r, m in zip(rows, verify()[split], strict=True):
        x = load(m)
        paths = x["paths"]
        check(x["meta"]["position"] == r["position"] and paths[:50] == r["B0"]["B"][0], "B0 pairing")
        eligible = [i for i,p in enumerate(paths) if not test_role(p)]
        test_count = sum(test_role(p) for p in paths[:50])
        core_links = {tuple(v) for v in x["edges"]}
        def connected(ids):
            return any((ids[0], j) in core_links or (j, ids[0]) in core_links for j in ids[1:10])
        linked = connected(list(range(len(paths))))
        active = connected(eligible)
        b0 = r["B0"]["B"][0]
        old = r["NoF"]["AB"][0]
        new = r["UnionClip"]["AB"][0]
        b = r["UnionClip"]["B"][0]
        check(set(b) == {paths[i] for i in eligible[:50]} and not any(map(test_role, new)), "Eligibility drift")
        check(len(b) == len(new) == min(50, len(eligible)), "Budget")
        totals.update(reports=1, targets=len(r["gold"]), test_targets=sum(map(test_role,r["gold"])),
                      tests_removed_ab=sum(map(test_role,old)), tests_removed_b=test_count,
                      a_tests=sum(test_role(p) for p, rank in zip(paths,x["ar"]) if rank <= 50),
                      b_fillers=len(set(b)-set(b0)), a_only_count=len(set(new)-set(b)),
                      gained_ab_50=len((set(new)-set(old)) & r["gold"]), n_changed_top10=old[:10]!=new[:10],
                      retained_original_eligible=len(set(old)&set(new)), n_recalled_by_a=len((set(new)-set(b))&r["gold"]))
        if len(eligible)<50:
            short.append(dict(position=m["position"], project=m["repository"], issue=m["issue_id"],
                              before=len(old), eligible=len(eligible), returned=len(new)))
        test_ab = any(map(test_role, old[:10]))
        flags = dict(all=True, b0_linked=linked, b0_unlinked=not linked,
                     implementation_linked=active, implementation_unlinked=not active,
                     test_in_nof_ab10=test_ab, no_test_in_nof_ab10=not test_ab,
                     b0_test_first=test_role(b0[0]), b0_other_first=not test_role(b0[0]),
                     b0_few=test_count<15, b0_mid=15<=test_count<30, b0_many=test_count>=30,
                     short=len(eligible)<50, full=len(eligible)>=50)
        cases.append((r,flags))
    stages = ["ABC"] if abc else ["B","AB"]
    out = {s: {k: group(cases,s,k) for k in cases[0][1]} for s in stages}
    print(split, totals, short)
    for stage in stages:
        print(stage, "n and delta pp", [(k, v["n"], round(100*v["difference"]["MAP@10"],3))
              for k,v in out[stage].items() if v["n"]])
    return dict(groups=out, short=short, totals=dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--abc", action="store_true")
    c = p.parse_args().abc
    save(STATS / ("strata_c.json" if c else "strata.json"),
         {s:summarize(s,c) for s in (["validation"] if c else ["train","validation"])})
