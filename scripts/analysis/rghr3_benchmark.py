"""CPU-only scoring cost from resident features, without timing data loading or evaluation."""
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from rghr3_data import ROOT, PREP, OUT, verify, read, load, tag, checked_rank, sha, check, save
from bug_localization import nof_reference
from bug_localization.lightweight_hypothesis import anchors, normalize


def original(a, b, report, symbols):
    an, bn = normalize(a), normalize(b)
    br = {r["file_path"]:i for i,r in enumerate(b)}
    ar = {r["file_path"]:i for i,r in enumerate(a)}
    pool = {r["file_path"] for r in a[:50] + b[:50]}
    e, _ = anchors(report, {p:set(symbols[p]) for p in sorted(pool)})
    prior = {p:.5 * an[p] + .5 * bn[p] + .5 * e[p] for p in pool}
    return sorted(pool, key=lambda p:(-prior[p],br[p],ar[p],p))[:50]


def run():
    dest = OUT / "stats/benchmark.json"
    selection = verify()["validation"]
    spec = dict(api=sha(Path(nof_reference.__file__)), code=sha(Path(__file__)),
                selection=read(OUT / "reference.json")["selection"]["validation"])
    if dest.exists():
        result = read(dest)
        check(result["spec"]==spec,"Benchmark changed")
        print(result["timings"])
        return
    records = []
    methods = ["B0", "NoF", "UnionClip"]
    for i,m in enumerate(selection):
        name = tag(m)
        raw = read(PREP / (name + ".json"))
        x = load(m)
        check(x["inputs"]["source"] == sha(PREP / (name + ".json")), "Changed A/B")
        expected = checked_rank(OUT / "rankings/inventory/swe" / (name + ".json"))["methods"]
        a, b, paths = raw["a"], raw["b"], x["paths"]
        logic = dict(zip(paths, x["views"]["L"], strict=True))
        symbols = dict(zip(paths, x["symbols"], strict=True))
        calls = [(paths[u],paths[v]) for u,v in x["edges"]]
        report = x["body"]
        rec = dict(position=m["position"], n=len(paths), edges=len(calls), times={})
        for method in methods[i%3:] + methods[:i%3]:
            samples = []
            for k in range(4):
                t = time.perf_counter_ns()
                order = original(a,b,report,symbols) if method=="B0" else nof_reference.rank_nof(
                    a,b,logic,calls,report,symbols,scope=method)["AB"]
                elapsed = (time.perf_counter_ns() - t) * 1e-6
                check(order==expected[method]["AB"], f"Ranking changed on {name}")
                if k:
                    samples.append(elapsed)
            rec["times"][method] = float(np.median(samples))
        records.append(rec)
    timings = {}
    for k in methods:
        times = np.array([r["times"][k] for r in records])
        timings[k] = dict(median_ms=float(np.median(times)), mean_ms=float(times.mean()),
                          p95_ms=float(np.quantile(times,.95)))
    cpu = next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.machine())
    save(dest,dict(spec=spec, n=len(records), warmups=1, repeats=3, rows=records, cpu=cpu,
         python=platform.python_version(), timings=timings))
    print(cpu, timings)


if __name__ == "__main__":
    run()
