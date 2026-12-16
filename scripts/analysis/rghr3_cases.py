"""Issue-level paired audit table for the two reference policies. Never read by a ranker."""
from rghr3_eval import OUT, STATS, read, data, check, tag, test_role, measures, c_orders, SEEDS
from rghr3_tables import store
from rghr3_stress import attach

SELECTED = ("B0", "NoF", "UnionPlainClip", "UnionClip", "CorpusFull")


def export():
    cols = ["划分", "报告位置", "项目", "报告编号", "修复前SHA", "目标总数", "含测试目标", "可选非测试文件",
            "B0前50测试数", "NoF融合前10测试数", "UnionClip融合文件数", "联合前50新增目标", "联合前50丢失目标"]
    for stage in ("B", "AB", "ABC"):
        cols.extend([stage+"_"+name+"_AP10" for name in SELECTED])
        cols.extend([stage+"_UnionClip_minus_NoF", stage+"_NoF_R50",stage+"_UnionClip_R50"])
    cols.extend([seed+"_"+name+"_AP10" for seed in SEEDS for name in ("NoF","UnionClip")])
    table = [cols]
    for split in ("train", "validation", "lca", "bb"):
        rows,_ = data("inventory",split) if split in ("train","validation") else data("stress",split,True)
        if split=="validation":
            c_orders(rows,"inventory",list(SELECTED))
        elif split!="train":
            attach(rows,split,read(OUT/"stress_protocol.json"))
        for r in rows:
            gold = r["gold"]
            new = set(r["UnionClip"]["AB"][0])
            old = set(r["NoF"]["AB"][0])
            record = [split, r["position"], r["repository"],r["issue_id"],r["before_fix_sha"],len(gold),
                      int(any(map(test_role,gold))),r["eligible_count"],sum(map(test_role,r["B0"]["B"][0])),
                      sum(map(test_role,r["NoF"]["AB"][0][:10])),len(new),len((new-old)&gold),len((old-new)&gold)]
            for stage in ("B", "AB", "ABC"):
                if stage=="ABC" and split=="train":
                    record.extend([""]*(len(SELECTED)+3+2*len(SEEDS)))
                    continue
                v = {name:[measures(order,gold) for order in r[name][stage]] for name in SELECTED}
                def mean(name, i):
                    return sum(row[i] for row in v[name])/len(v[name])
                record.extend([mean(name,0) for name in SELECTED])
                record.extend([mean("UnionClip",0)-mean("NoF",0),mean("NoF",-1),mean("UnionClip",-1)])
                if stage=="ABC":
                    record.extend([v[name][i][0] for i in range(len(SEEDS)) for name in ("NoF","UnionClip")])
            table.append(record)
    check(len(table)==1+600+400+50+114, "Unexpected number of issues")
    store("cases",table)


if __name__=="__main__":
    export()
