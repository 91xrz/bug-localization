"""Post-selection contrasts for interpreting full-scope and plain fixed-A results."""
from rghr3_eval import data, c_orders, STATS, save, holm, test_role
from rghr3_stats import compare

PAIRS = [("CorpusPlain", "NoF"), ("CorpusPlain", "UnionPlainClip"),
         ("CorpusPlain", "CorpusFull"), ("UnionPlainClip", "NoF"), ("UnionPlainClip", "UnionClip")]
if __name__ == "__main__":
    results = {}
    for split in ("train", "validation"):
        rows, _ = data("inventory", split)
        if split=="validation":
            c_orders(rows,"inventory",["NoF","UnionPlainClip","UnionClip","CorpusFull","CorpusPlain","B0"])
            for r in rows:
                for k in ("B0","NoF"):
                    r[k+"_last"]={"ABC":[[p for p in paths if not test_role(p)] for paths in r[k]["ABC"]]}
        for stage in (["B","AB","ABC"] if split=="validation" else ["B","AB"]):
            extra = [("UnionPlainClip","NoF_last"),("CorpusPlain","B0_last")] if stage=="ABC" else []
            t = compare(rows,stage,PAIRS+extra)
            holm(list(t.values()))
            results[split+"_"+stage] = t
            if stage=="ABC":
                for label,v in t.items():
                    print(label,round(100*v["delta"],4), [round(100*b,3) for b in v["ci95_project_stratified_bootstrap"]],
                          v["wins"],v["ties"],v["losses"],round(v["p_holm"],5))
    save(STATS/"finalists.json",results)
