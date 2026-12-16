"""Export compact, auditable, write-once tables from the evaluated v3 runs."""
from collections import defaultdict
import csv
import io

from rghr3_eval import ROOT, OUT, STATS, METRICS, read, check
from rghr2_data import seal

DOC = ROOT / "docs/rghr/v3"
GROUPS = ["exclusion", "calibration", "inventory", "support", "transfer", "roles"]
COUNTS = ["short", "test_files", "correct_top1", "broken_top1", "gold_added_10", "gold_lost_10",
          "gold_added_50", "gold_lost_50"]


def store(name, table):
    check(len(table)>1 and all(len(row) == len(table[0]) for row in table), name)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for row in table:
        writer.writerow([format(x, ".10g") if isinstance(x, float) else x for x in row])
    seal(DOC / (name + ".csv"), buf.getvalue().encode("utf-8-sig"))
    print(name, len(table)-1)


def metric(r, k="MAP@10"):
    return r["means"][k]


def ranking_table():
    progress = [["编号", "方法", "状态", "开发报告", "训练AB", "开发B", "开发AB", "开发ABC",
                 "AB相对NoF百分点", "ABC相对NoF百分点", "AB Top1", "AB Top10", "AB Top50",
                 "AB MeanRecall@50", "平均AB长度", "AB胜", "AB平", "AB负", "Top1修正", "Top1破坏",
                 "AB新增命中@50", "AB丢失命中@50", "组内共用排序秒", "C累计秒", "是否继续", "备注"]]
    runs = [["组", "划分", "报告", "阶段", "方法", *METRICS, "相对NoF MAP增量", "项目宏增量", "AP胜",
             "AP平", "AP负", "排序改变", "平均文件数", *COUNTS]]
    scores, time, c_cost = {}, {}, {}
    for path in sorted((OUT / "evaluation").glob("*.json")):
        e = read(path)
        split, run = e["split"], e["name"]
        time[split,run] = e["seconds"]
        for stage, methods in e["stages"].items():
            for name, t in methods.items():
                key = (split, name, stage)
                if key in scores:
                    prev = scores[key]
                    check(all(abs(metric(prev,k) - metric(t,k)) < 1e-12 for k in METRICS), "Duplicate arm drift")
                scores[key] = t
                if stage=="ABC":
                    c_cost[name] = e["cost"][name]
                runs.append([run, split, e["n"], stage, name, *[metric(t,k) for k in METRICS],
                             t["delta"]["MAP@10"], t["macro"], t["wins"], t["ties"], t["losses"], t["changed"],
                             t["counts"]["files"]/e["n"], *[t["counts"][k] for k in COUNTS]])
    seen=set()
    advice = dict(NoF=("保留", "冻结的研究比较对象"), B0=("保留", "正式基线"),
        P90=("保留", "仅文件角色"), FilterB=("对照", "只筛 B，A 可带回测试文件"),
        FilterBoth=("对照", "排除两路输出，保留全库图"), RemoveAll=("对照", "非测试图，结构项后过滤"),
        UnionClip=("有条件", "仅实现文件任务，固定 A 的首选候选"), UnionPlainClip=("有条件", "固定 A 时开发 ABC 最高，去掉独立逻辑和图"),
        CorpusFull=("诊断", "改变 A 的候选范围与归一化"), CorpusPlain=("诊断", "改变 A 的无图对照"),
        OutputOnly=("诊断", "末尾删除，不补齐"), TestEither=("暂停", "训练选出，未稳定超过 UnionClip"))
    for i,run in enumerate(GROUPS, 1):
        e = read(OUT / "evaluation" / f"{run}_validation.json")
        for name in sorted(e["stages"]["AB"], key=lambda z:({"B0":0, "P90":1, "NoF":2}.get(z,3),z)):
            if name in seen:
                continue
            seen.add(name)
            b, ab = (scores["validation",name,k] for k in ("B","AB"))
            abc = scores.get(("validation",name,"ABC"))
            d=ab["counts"]
            follow,note=advice.get(name, ("对照",run))
            progress.append([f"V3.{i}.{len(seen):02d}",name,"双种子ABC完成" if abc else "B与AB完成",400,
                 metric(scores["train",name,"AB"]),metric(b),metric(ab),metric(abc) if abc else "",
                 100*ab["delta"]["MAP@10"],100*abc["delta"]["MAP@10"] if abc else "",
                 *[metric(ab,k) for k in ("Top1","Top10","Top50","Recall@50")],d["files"]/400,
                 ab["wins"],ab["ties"],ab["losses"],d["correct_top1"],d["broken_top1"],d["gold_added_50"],
                 d["gold_lost_50"],time["validation",run],c_cost[name]["cost"]["seconds"] if abc else "",follow,note])
    check(set(c_cost)=={"B0","NoF","P90","FilterB","FilterBoth","PlainBoth","RemoveAll",
            "UnionClip","UnionPlainClip","PostClip","UnionFull","CorpusFull","CorpusPlain","TestEither"}, "C inventory")
    terminal = read(STATS / "path_effects.json")
    for split, parts in terminal.items():
        for stage, item in parts["terminal"].items():
            n = 400 if split=="validation" else 600
            for name,t in item["methods"].items():
                if not name.endswith("_last"):
                    continue
                runs.append(["terminal",split,n,stage,name,*[metric(t,k) for k in METRICS],
                    t["delta"]["MAP@10"],t["macro"],t["wins"],t["ties"],t["losses"],t["changed"],
                    t["counts"]["files"]/n,*[t["counts"][k] for k in COUNTS]])
    store("progress",progress)
    store("runs",runs)
    return c_cost


def paired_table():
    paired = [["数据及阶段", "比较组", "方法减对照", "报告", "AP胜","AP平","AP负","MAP增量",
               "项目分层下界","项目分层上界","项目整群下界","项目整群上界","原始p","Holm p",
               "项目宏增量","去单项目最小","去单项目最大","去最大增益","去前十增益","共同成功"]]
    projects = [["数据及阶段","比较","项目","报告","MAP增量","项目对总体增量贡献","去该项目增量","胜","负"]]
    groups = [["数据及阶段","比较","分组","报告","参照MAP","方法MAP","MAP增量","Recall@50增量"]]
    def collect(split, family, comparisons):
        for name,t in comparisons.items():
            lopo = t["leave_one_project_out"]
            common = t.get("groups",{}).get("common_success",{}).get("n","")
            paired.append([split,family,name,t["n"],t["wins"],t["ties"],t["losses"],t["delta"],
                *t["ci95_project_stratified_bootstrap"],*t["ci95_project_clusters"],
                t["p_two_sided_paired_randomization"],t.get("p_holm",""),t["macro_project_delta"],
                min(lopo.values(),default=""),max(lopo.values(),default=""),
                t.get("delta_without_largest_gain",""),t["delta_without_10_largest_gains"],common])
            if name not in ("UnionClip-NoF","UnionClip-UnionPlainClip","FilterB-NoF","FilterBoth-NoF",
                            "CorpusFull-NoF","LOPO-NoF","TestEither-UnionClip","UnionClip-Rewire"):
                continue
            for p,v in t["projects"].items():
                projects.append([split,name,p,v["n"],v["delta"],v["contribution_to_overall_delta"],
                                 lopo.get(p,""),v["wins"],v["losses"]])
            for k,v in t.get("groups",{}).items():
                if v["n"]:
                    groups.append([split,name,k,v["n"],v["baseline"]["MAP@10"],v["method"]["MAP@10"],
                                   v["difference"]["MAP@10"],v["difference"]["Recall@50"]])
    for file in ("paired","paired_abc"):
        for split, families in read(STATS / (file+".json")).items():
            if split.startswith("LOPO_"):
                collect("validation_"+split[5:],"heldout",{"LOPO-NoF":families["paired"]})
            else:
                for family,tests in families.items():
                    collect(split,family,tests)
    for split,tests in read(STATS/"finalists.json").items():
        collect(split,"post_selection",tests)
    for split,v in read(STATS/"roles.json").items():
        for stage,tests in v["paired"].items():
            collect(split+"_"+stage,"roles",tests)
    for file in ("transfer","transfer_c"):
        for stage,data in read(STATS / (file+".json")).items():
            collect(stage,"transfer",data["paired"])
    for file in ("stress","stress_c"):
        for split, data in read(STATS / (file+".json")).items():
            for stage, t in data["stages"].items():
                collect(split+"_"+stage,"stress",t["paired"])
    for split,v in read(STATS/"path_effects.json").items():
        for s,t in v["terminal"].items():
            collect(split+"_"+s,"terminal",t["paired"])
        collect(split+"_AB","chain",v["chain"]["effects"])
    collect("validation_ABC","additional",read(STATS/"attribution_validation.json")["diagnostics"])
    for file in ("strata","strata_c"):
        for split,v in read(STATS / (file+".json")).items():
            for stage, collections in v["groups"].items():
                for k,t in collections.items():
                    if t["n"]:
                        groups.append([split+"_"+stage,"UnionClip-NoF",k,t["n"],t["baseline"]["MAP@10"],
                            t["method"]["MAP@10"],t["difference"]["MAP@10"],t["difference"]["Recall@50"]])
    store("paired",paired)
    store("projects",projects)
    store("groups",groups)


def external_cost(c_cost):
    types = ["test_total","test_hits_1","test_hits_10","test_hits_50","test_added_50","test_lost_50",
             "other_total","other_hits_1","other_hits_10","other_hits_50","other_added_50","other_lost_50"]
    stress = [["数据","阶段","分组","报告","方法",*METRICS,"MAP相对NoF增量","AP胜","AP平","AP负","平均长度"]]
    files = [["数据","阶段","方法",*types]]
    usage = [["数据","方法","来源","失败","逐报告累计秒","峰值显存MiB","补算Max行","补算Joint行",
              "补算Max输入词元","补算Joint输入词元","缓存Max行","缓存Joint行","原样回放Max行","原样回放Joint行"]]
    def cost(split,method,status,failures,c,peak):
        usage.append([split,method,status,failures,c["seconds"],peak,
            *[c.get(k,0) for k in ("max_fresh","joint_fresh","max_fresh_tokens","joint_fresh_tokens",
                                   "max_cached","joint_cached","max_replayed","joint_replayed")]])
    for name,t in c_cost.items():
        cost("validation",name,"v1" if name in ("B0","P90","NoF") else "v3",t["failed"],
             t["cost"],t["cost"]["peak_allocated_mib"])
    for fname in ("stress","stress_c"):
        for split,data in read(STATS / (fname+".json")).items():
            for name,t in data["costs"].items():
                cost(split,name,"v3",sum(t["failed"].values()),t["totals"],t["peak_mib"])
            for stage,info in data["stages"].items():
                for name,counts in info["files"].items():
                    files.append([split,stage,name,*[counts[k] for k in types]])
                for label,g in info["groups"].items():
                    for name,t in g["methods"].items():
                        stress.append([split,stage,label,g["n"],name,*[metric(t,k) for k in METRICS],
                            t["delta"]["MAP@10"],t["wins"],t["ties"],t["losses"],t["counts"]["files"]/g["n"]])
    store("external",stress)
    store("external_files",files)
    store("cost",usage)


def transitions():
    table = [["数据","比较","分组","报告种子数","AP变化数","对总MAP增量贡献","AB集合改变报告",
              "新增目标@50","新增目标进入Max前十","新增目标进入ABC首位"]]
    for split in ("validation","lca","bb"):
        attrs = read(STATS / ("attribution_"+split+".json"))["attribution"]
        for pair,info in attrs.items():
            change=info["transition"]
            for key,n in info["counts"].items():
                table.append([split,pair,key,n,info["changed"].get(key,0),info["delta"][key],
                    change["changed_membership"],change["new_gold_50"],change["new_gold_50_to_10"],
                    change["new_gold_50_to_1"]])
    store("attribution",table)


if __name__ == "__main__":
    external_cost(ranking_table())
    paired_table()
    transitions()
