"""Reconstruct the stepwise ranking changes for every development issue with an AP change."""
from rghr3_eval import OUT, STATS, read, save, check, test_role, tag, checked_rank, sha, measures
from rghr3_data import load, verify
from bug_localization.rghr3 import Pool
from rghr3_path_effects import CHAIN
from build_rghr_graph import verified_inputs
from bug_localization.rghr_graph import load_graph
from bug_localization.rghr3_calibrate import reduced, refine
from bug_localization.rghr import unit

RUNS = ["exclusion", "calibration", "inventory"]


def explain(meta, item):
    key = tag(meta)
    x = load(meta)
    r = Pool(x)
    paths = r.paths
    pred = {}
    for run in RUNS:
        val = checked_rank(OUT / "rankings" / run / "swe" / (key + ".json"))
        check(val["meta"] == meta, "Case identity")
        pred.update(val["methods"])
    truth = set(item["gold"])
    indexes = {p:i for i,p in enumerate(paths)}
    stages = {k:pred[k] for k in CHAIN}
    for k, (name, data) in enumerate(stages.items()):
        check(abs(item["ap"][k] - measures(data["AB"],truth)[0]) < 1e-12, "Case reconstruction")
    w,l,caller = reduced(r)
    scores = refine(r,w*l)
    core = pred["UnionClip"]
    b = {p:t for p,t in zip(core["B"],unit([scores[indexes[p]] for p in core["B"]]),strict=True)}
    left = r.a50 | {indexes[p] for p in core["B"]}
    full = r.structure(left)
    scoped = r.structure({j for j in left if not r.test[j]})
    chosen = sorted((truth | set(core["AB"][:3]) | set(pred["NoF"]["AB"][:3])) & set(core["AB"]))
    base, inventory, _ = verified_inputs(meta)
    checksums = {entry["file_path"]: entry["sha256"] for entry in inventory}
    graph = load_graph(meta["position"])
    detail = {}
    for p in chosen:
        j = indexes[p]
        witness = None
        if caller[j] >= 0:
            src = paths[caller[j]]
            edge = next(v for v in graph["calls"] if v[0] == src and v[2] == p)
            check(sha(base / "source" / src) == checksums[src] and sha(base / "source" / p) == checksums[p],
                  "Source version mismatch")
            line = (base / "source" / src).read_text(encoding="utf-8-sig").splitlines()[edge[4]-1].strip()
            witness = dict(caller=src,function=edge[1],callee=edge[3],line=edge[4],statement=line)
        prior = .5 * (r.a[j] + b.get(p,0.) + scoped[j])
        check(abs(prior-core["prior"][p])<1e-12, "Prior decomposition mismatch")
        detail[p] = dict(gold=p in truth, q0=j+1, a=float(r.a[j]), b=float(b.get(p,0.)), logic=float(l[j]),
                         weight=float(w[j]), bonus=float(.25*w[j]*l[j]) if j<50 else 0.,
                         E_before=full[j], E_after=scoped[j], witness=witness,
                         stages={k:dict(rank=v["AB"].index(p)+1 if p in v["AB"] else None,
                                        prior=v["prior"].get(p)) for k,v in stages.items()})
    return dict(meta=meta, files=detail, gold=item["gold"], ap=dict(zip(CHAIN,item["ap"])))


if __name__ == "__main__":
    rows = read(STATS / "path_effects.json")["validation"]["chain"]["rows"]
    data = {}
    for meta, item in zip(verify()["validation"], rows, strict=True):
        check(meta["position"] == item["position"], "Case mismatch")
        if abs(item["ap"][-1]-item["ap"][0])>1e-12 or item["at10"]:
            data[tag(meta)] = explain(meta,item)
    save(STATS / "examples.json", data)
    print("Traced",len(data))
