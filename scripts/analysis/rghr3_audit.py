"""Reconstruct both rankings using the public scoring API and unsummarized inputs."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import hashlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from rghr3_data import (CFG, ROOT, OLD, REF, PREP, OUT, read, sha, save, seal, check, checked_rank, tag, verify)
from bug_localization import nof_reference
from bug_localization.rghr_graph import load_graph

DOC = ROOT / "docs/rghr/v3"


def replay(m):
    name = tag(m)
    path = PREP / (name + ".json")
    base = read(path)
    feature = OLD / "features" / (name + ".npz")
    rec = read(feature.with_suffix(".json"))
    check(rec["meta"] == m and rec["npz"] == sha(feature) and rec["reference"] == sha(path), "Input identity")
    graph = load_graph(m["position"])
    check(all(m[k] == graph[k] for k in ("repository", "before_fix_sha", "position")), "Wrong graph")
    paths = [r["file_path"] for r in base["b"]]
    check(set(paths) == set(graph["modules"]), "Graph universe")
    with np.load(feature, allow_pickle=False) as f:
        logic = np.full(len(paths), -np.inf)
        np.maximum.at(logic, f["index"][:, 0], f["scores"][:, 3])
        symbols = dict(zip(paths, json.loads(f["symbols"].item()), strict=True))
    report = read(REF / "generation" / (name + ".json"))["payload"]["original_report"]
    query_hash = hashlib.sha256(json.dumps({"body": report}, sort_keys=True).encode()).hexdigest()
    check(query_hash == m["query_sha256"], "Query changed")
    calls = [(u, v) for u, _, v, _, _ in graph["calls"]]
    residuals = []
    for method, folder in [("NoF", OLD / "rankings/controlled1"), ("UnionClip", OUT / "rankings/inventory/swe")]:
        got = nof_reference.rank_nof(base["a"], base["b"], dict(zip(paths, logic)), calls, report, symbols,
                                     scope=method)
        ref = checked_rank(folder / (name + ".json"))
        expected = ref["methods"][method]
        check(ref["meta"] == m and got["B"] == expected["B"] and got["AB"] == expected["AB"],
              f"{name} {method} order changed")
        error = max(abs(got["prior"][p] - v) for p, v in expected["prior"].items())
        check(error < 1e-12, f"{name} {method} score changed")
        residuals.append(error)
    return residuals


if __name__ == "__main__":
    splits = verify()
    lock = read(OUT / "stress_protocol.json")
    check(all(sha(ROOT / k) == v for k, v in lock["code"].items()), "Protocol drift")
    for src, name in [(ROOT / CFG["reference_path"], "nof_freeze.json"),
                      (OUT / "reference.json", "reference.json"), (OUT / "stress_protocol.json", "stress_protocol.json")]:
        seal(DOC / name, src.read_bytes())
    audit = dict(implementation=sha(Path(nof_reference.__file__)), source=sha(Path(__file__)),
                 reference=sha(OUT / "reference.json"), protocol=sha(OUT / "stress_protocol.json"), splits={})
    with ProcessPoolExecutor(8) as pool:
        for split in ("train", "validation"):
            result = list(pool.map(replay, splits[split], chunksize=3))
            audit["splits"][split] = dict(reports=len(result), order_mismatches=0,
                 max_abs_prior_error=dict(zip(("NoF", "UnionClip"), np.max(result, axis=0).tolist())))
            print(split, audit["splits"][split], flush=True)
    save(OUT / "stats/replay.json", audit)
    save(DOC / "replay.json", audit)
