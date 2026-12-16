"""Independent consistency checks on exported v3 tables, paired populations and run lineage."""
import argparse
import csv
import math
from pathlib import Path
import re
from xml.etree import ElementTree

from rghr3_eval import (OUT, ROOT, STATS, read, check, tag, sha, verify, checked_rank, METRICS, test_role)
from rghr3_data import save
from rghr3_tables import DOC, GROUPS
from rghr2_data import manifest

INTERNAL = ("pilot", "train", "validation")
EXTERNAL = ("lca", "bb")


def audit_rankings():
    splits = verify()
    counts = {}
    for split in (*INTERNAL, *EXTERNAL):
        internal = split in INTERNAL
        cohort = splits[split] if internal else manifest(split)
        runs = GROUPS if internal else ["stress"]
        signatures = {}
        for group in runs:
            e = read(OUT / "evaluation" / f"{group}_{split}.json")
            check(e["n"] == len(cohort) == len(e["rankings"]) and e["name"]==group, "Number of reports")
            for stage in ("B","AB"):
                for name, t in e["stages"][stage].items():
                    check(e["n"] == t["wins"] + t["ties"] + t["losses"] == len(t["values"]), "AP denominator")
                    for j,k in enumerate(METRICS):
                        est = sum(values[j] for values in t["values"]) / e["n"]
                        check(abs(t["means"][k]-est)<1e-12 and 0<=est<=1, "Metric replay")
            signatures[group] = e["rankings"]
        arms = set()
        for i,m in enumerate(cohort):
            records = {}
            for group in runs:
                file = OUT / "rankings" / group / ("swe" if internal else split) / (tag(m)+".json")
                check(sha(file)==signatures[group][i], "Group input changed")
                item = checked_rank(file)
                check(item["meta"]==m and item["status"]=="ok", "Case identity")
                for name, t in item["methods"].items():
                    check(set(t["AB"]) == set(t["prior"]) and all(len(set(t[k]))==len(t[k])<=50
                          for k in ("B","AB")), "Candidate membership")
                    if name in records:
                        check(t==records[name], "Unequal repeated ranking "+name)
                    records[name] = t
                    if name in ("RemoveAll","UnionClip","CorpusFull","UnionPlainClip","TestEither"):
                        for k in ("B","AB"):
                            check(len(t[k])==min(50,item["eligible_count"]) and not any(map(test_role,t[k])),
                                  "Out-of-scope candidate")
            if internal:
                check(records["RemoveAll"] == records["PostFull"], "Full ablation")
                check(records["Clip"]["AB"] == records["PostClip"]["AB"], "Clip ablation")
                check(records["FilterB"]["B"] == records["FilterBoth"]["B"], "Changed B")
            if i:
                check(arms == records.keys(), "Different methods inside split")
            arms.update(records)
        counts[split] = dict(reports=len(cohort), distinct_names=len(arms))
        print(split, counts[split], flush=True)
    check(counts["train"]["distinct_names"] == counts["validation"]["distinct_names"], "Training alignment")
    return counts


def receipts(counts):
    for key in ("nof_freeze","reference","stress_protocol","transfer_protocol"):
        src = OUT.parent / "v1/freeze.json" if key=="nof_freeze" else OUT / (key+".json")
        check(sha(DOC/(key+".json"))==sha(src), "Changed receipt")
    for k,v in read(DOC/"stress_protocol.json")["code"].items():
        check(sha(ROOT/k)==v, "Changed external implementation")
    check(sha(ROOT/"src/bug_localization/nof_reference.py")==read(DOC/"replay.json")["implementation"],
          "NoF independent audit changed")
    for p in DOC.glob("*.md"):
        for link in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            if "://" not in link:
                check((p.parent/link.split("#",1)[0]).is_file(), "Bad link "+link)
    ElementTree.fromstring((DOC/"scope.svg").read_bytes())
    tables={}
    for p in DOC.glob("*.csv"):
        with p.open(encoding="utf-8-sig") as handle:
            rows=list(csv.reader(handle))
        check(len(rows)>1 and all(len(t)==len(rows[0]) for t in rows), "CSV alignment")
        tables[p.stem]=len(rows)-1
    check(tables["progress"]==counts["validation"]["distinct_names"], "Missing summaries")
    with (DOC/"progress.csv").open(encoding="utf-8-sig") as handle:
        progress = {row["方法"]:row for row in csv.DictReader(handle)}
    abc={}
    for p in (OUT/"evaluation").glob("*_validation_abc_*.json"):
        run=read(p)
        for k,v in run["stages"]["ABC"].items():
            check(run["n"] == len(v["values"]) == 400 and run["cost"][k]["failed"]==0, "Missing C case")
            check(math.isclose(float(progress[k]["开发ABC"]),v["means"]["MAP@10"],abs_tol=1e-9),"C export")
            abc[k]=run["cost"][k]["summary"]
    check(len(abc)==14, "C coverage")
    check(not list(OUT.glob("rerank/**/pending/*.json")), "Review unresolved reranking errors")
    for split,item in read(STATS/"stress_c.json").items():
        check(item["n"]==counts[split]["reports"] and len(item["costs"])==5 and
              not any(t["failed"] for t in item["costs"].values()), "External C integrity")
    for file in ("paired","paired_abc"):
        for group, item in read(STATS/(file+".json")).items():
            if group.startswith("LOPO"):
                continue
            for v in item["followup"].values():
                check(v["n"] == v["groups"]["common_success"]["n"], "Common success")
    files = [*sorted((OUT/"evaluation").glob("*.json")), *sorted(STATS.glob("*.json")),
             *sorted((ROOT/"scripts").glob("*/rghr3*.py")), *sorted((ROOT/"src/bug_localization").glob("rghr3*.py")),
             ROOT/"src/bug_localization/nof_reference.py",ROOT/"configs/experiments/rghr_v3.json",
             *sorted(DOC.glob("*.csv")), DOC/"scope.svg"]
    record = dict(counts=counts, csv_rows=tables, development_c=abc, files={str(p.relative_to(ROOT)):sha(p) for p in files})
    save(DOC/"receipts.json", record)
    print("Audited",len(files),"files and",tables)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rankings-only",action="store_true")
    a=p.parse_args()
    counts=audit_rankings()
    if not a.rankings_only:
        receipts(counts)
