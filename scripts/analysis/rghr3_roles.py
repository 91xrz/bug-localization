"""Evaluate fixed path-rule ablations, with the original target files and budgets."""
from collections import Counter
from rghr3_eval import data, save, STATS, holm, test_role, ROOT
from rghr3_stats import compare

def part(path):
    dirs = path.lower().split("/")
    if dirs[-1].startswith("test_") or dirs[-1].endswith("_test.py"):
        return "file_name"
    for key in ("tests", "test", "testing"):
        if key in dirs[:-1]:
            return key
    return "other"


if __name__=="__main__":
    result = {}
    for split in ("train", "validation"):
        rows,_ = data("roles", split)
        counts = {"targets":dict(Counter(part(p) for r in rows for p in r["gold"]))}
        for arm in ("NoF","FileName","DirectoryOnly","PluralOrName","UnionClip"):
            counts[arm] = dict(Counter(part(p) for r in rows for p in r[arm]["AB"][0][:10]))
        tests = {}
        for stage in ("B","AB"):
            tests[stage] = compare(rows,stage,[("UnionClip",k) for k in ("FileName","DirectoryOnly","PluralOrName")])
            holm(list(tests[stage].values()))
            print(split,stage,[(k,round(v["delta"]*100,4),v["wins"],v["losses"],round(v["p_holm"],4))
                              for k,v in tests[stage].items()])
        result[split] = dict(counts=counts, paired=tests)
    save(STATS / "roles.json",result)
