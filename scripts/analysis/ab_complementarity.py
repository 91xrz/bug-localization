"""Compare the original A50 with either raw H0 or the registered B50."""
from statistics import mean, median

from bug_localization.rghr import test_role

_POOLS = {"matched": ("A50", "B50", "union"),
          "H0": ("A50", "B50", "union", "B40_Afill", "A40_Bfill"),
          "B": ("A50", "B50", "union", "filtered_union", "AB", "no_structure")}


def _mixed(primary, secondary):
    # The first 50 of the secondary ranking suffice even if all 40 overlap.
    return set(list(dict.fromkeys(primary[:40] + secondary))[:50])


def _case(case, branch):
    rankings = case["rankings"]
    left, right = ("A_filtered", "B") if branch == "matched" else ("A", branch)
    a, b = rankings[left], rankings[right]
    gold = set(case["gold"])
    status = case["status"]
    if not gold or status not in ("ok", "failed"):
        raise ValueError(f"Missing gold or unfinished case at {case['position']}")
    ok = status == "ok"
    names = [left, right] + (["AB", "no_structure"] if branch == "B" else [])
    for name in names:
        paths = rankings[name]
        if (len(paths) > 50 or len(set(paths)) != len(paths)
                or (name != left and not ok and paths)):
            raise ValueError(f"Invalid {name} ranking at {case['position']}")

    aa, bb = set(a), set(b)
    union = aa | bb  # Diagnostic only. On a B failure this still contains A.
    pools = dict(A50=aa, B50=bb, union=union)
    if branch == "H0":
        pools.update(B40_Afill=_mixed(b, a) if ok else set(),
                     A40_Bfill=_mixed(a, b) if ok else set())
    elif branch == "B":
        eligible = {p for p in union if not test_role(p)} if ok else set()
        pools.update(filtered_union=eligible, AB=set(rankings["AB"]),
                     no_structure=set(rankings["no_structure"]))
        if not (bb | pools["AB"] | pools["no_structure"]) <= eligible:
            raise ValueError(f"Path outside filtered union at {case['position']}")
    elif any(test_role(p) for p in union):
        raise ValueError(f"Test path in matched comparison at {case['position']}")

    row = {k: case[k] for k in ("position", "dataset_row", "repository", "issue_id", "before_fix_sha")
           if k in case}
    row.update(branch=branch, status=status, gold_n=len(gold),
               overlap=len(aa & bb) if ok else None, b_new=len(bb - aa) if ok else None,
               jaccard=len(aa & bb) / len(union) if ok and union else None,
               top10_overlap=len(set(a[:10]) & set(b[:10])) if ok else None,
               A10_hit=int(bool(gold.intersection(a[:10]))), B10_hit=int(bool(gold.intersection(b[:10]))),
               a_only_gold=sorted((aa - bb) & gold), b_new_gold=sorted((bb - aa) & gold))
    for name, pool in pools.items():
        found = len(pool & gold)
        row[name + "_size"] = len(pool)
        row[name + "_gold"] = found
        row[name + "_hit"] = int(found > 0)
        row[name + "_recall"] = found / len(gold)
    selected = pools.get("AB", pools.get("B40_Afill"))
    if selected is not None:
        for key in ("a_only_gold", "b_new_gold"):
            row[key + "_retained"] = sorted(selected.intersection(row[key]))
    return row


def _hits(rows, k):
    counts = dict(both=0, A_only=0, B_only=0, neither=0)
    for row in rows:
        a, b = row[f"A{k}_hit"], row[f"B{k}_hit"]
        counts["both" if a and b else "A_only" if a else "B_only" if b else "neither"] += 1
    return counts


def _pool(rows, name):
    hit = name + "_hit"
    result = dict(mean_size=mean(r[name + "_size"] for r in rows),
                  hits=sum(r[hit] for r in rows), hit_rate=mean(r[hit] for r in rows),
                  mean_recall=mean(r[name + "_recall"] for r in rows),
                  gold_retrieved=sum(r[name + "_gold"] for r in rows),
                  allgold_cases=sum(r[name + "_gold"] == r["gold_n"] for r in rows))
    for side in ("A", "B"):
        ref = side + "50_hit"
        result["rescued_vs_" + side] = sum(r[hit] and not r[ref] for r in rows)
        result["lost_vs_" + side] = sum(r[ref] and not r[hit] for r in rows)
    return result


def summarize(cases, branch):
    """Compare A to H0 or B. The matched control applies B's eligibility rule to both arms."""
    if branch not in _POOLS or not cases:
        raise ValueError("Expected a nonempty cohort and branch H0, B or matched")
    rows = [_case(case, branch) for case in cases]
    paired = [r for r in rows if r["status"] == "ok"]
    summary = dict(branch=branch, n=len(rows), paired_success=len(paired), B_failures=len(rows) - len(paired),
                   paired_hits=_hits(paired, 50), all_hits=_hits(rows, 50),
                   paired_hits_top10=_hits(paired, 10), all_hits_top10=_hits(rows, 10),
                   total_gold=sum(r["gold_n"] for r in rows),
                   pools={name: _pool(rows, name) for name in _POOLS[branch]})
    for key in ("overlap", "b_new", "union_size", "jaccard", "top10_overlap"):
        values = [r[key] for r in paired if r[key] is not None]
        summary[key + "_mean_paired"] = mean(values) if values else None
    summary["overlap_median_paired"] = median(r["overlap"] for r in paired) if paired else None
    for key in ("a_only_gold", "b_new_gold", "a_only_gold_retained", "b_new_gold_retained"):
        if key not in rows[0]:
            continue
        summary[key + "_count_paired"] = sum(len(r[key]) for r in paired)
        summary[key + "_cases_paired"] = sum(bool(r[key]) for r in paired)
    return summary, rows
