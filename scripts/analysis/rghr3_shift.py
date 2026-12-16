"""Post-hoc sensitivity to the fraction of issues with test-path targets. No new ranking."""
import numpy as np

from rghr3_eval import data, CFG, OUT, STATS, test_role, read, check, save, measures
from rghr3_stress import attach
from rghr3_tables import store

FRACTIONS = (0, .05, .10, .20, .30, .40, .50, 1.)


def mixture(rows,stage,reported):
    repo = np.asarray([r["repository"] for r in rows])
    projects = np.unique(repo)
    tests = np.asarray([any(test_role(p) for p in r["gold"]) for r in rows])
    delta = np.array([np.mean([measures(after,r["gold"])[0] - measures(before,r["gold"])[0]
                      for before,after in zip(r["NoF"][stage], r["UnionClip"][stage],strict=True)]) for r in rows])
    group = np.asarray([delta[~tests].mean(),delta[tests].mean()])
    rate = tests.mean()
    check(abs((1-rate)*group[0] + rate*group[1] - reported) < 1e-12, "Mixture identity")
    rng = np.random.default_rng(CFG["seed"])
    samp = rng.integers(len(projects), size=(CFG["repetitions"],len(projects)))
    boot, supports = [], []
    for flag in (False, True):
        idx = tests==flag
        n = np.array([np.count_nonzero(idx & (repo==p)) for p in projects])
        totals = np.array([delta[idx & (repo==p)].sum() for p in projects])
        supports.append(int((n>0).sum()))
        den = n[samp].sum(axis=1)
        boot.append(np.divide(totals[samp].sum(axis=1), den,
                              out=np.full(den.shape,np.nan), where=den>0))
    ok = np.isfinite(boot[0]) & np.isfinite(boot[1])
    def interval(v):
        return np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None]
    def evaluate(p):
        weights = np.array([1-p,p])
        point = weights@group
        estimates = (1-p)*boot[0][ok]+p*boot[1][ok]
        return dict(share=p,delta=float(point),ci=interval(estimates))
    return dict(n=len(rows), n_test=int(tests.sum()), observed=float(rate),groups=group.tolist(),
        projects=int(len(projects)), projects_per_group=supports,
        replicates_with_both=int(ok.sum()), draws=CFG["repetitions"],
        descriptive_crossing=float(group[0]/(group[0]-group[1])) if group[0]*group[1]<0 else None,
        both_decline_rate=float(np.mean((boot[0][ok]<=0)&(boot[1][ok]<=0))),
        no_test_gain_with_test_loss_rate=float(np.mean((boot[0][ok]>0)&(boot[1][ok]<0))),
        points=[evaluate(p) for p in FRACTIONS])


if __name__=="__main__":
    result = {}
    table = [["队列","阶段","假设含测试目标报告比例","MAP增量","整群区间下界","整群区间上界",
              "实际含测试目标报告比例","保留两群的重采样数","总重采样数"]]
    for split in ("lca","bb"):
        rows, _ = data("stress",split,True)
        attach(rows,split,read(OUT/"stress_protocol.json"))
        result[split] = {}
        for s in ("AB","ABC"):
            src = read(STATS/("stress.json" if s=="AB" else "stress_c.json"))
            observed = src[split]["stages"][s]["paired"]["UnionClip-NoF"]["delta"]
            m = mixture(rows,s,observed)
            result[split][s]=m
            print(split,s,m["groups"],m["descriptive_crossing"],m["replicates_with_both"],
                  m["projects_per_group"],round(m["no_test_gain_with_test_loss_rate"],4))
            for t in m["points"]:
                table.append([split,s,t["share"],t["delta"],*t["ci"],m["observed"],m["replicates_with_both"],m["draws"]])
    save(STATS/"shift.json",result)
    store("shift",table)
