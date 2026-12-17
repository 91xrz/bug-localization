"""CPU-only UnionPlainClip weight study. Fit on SWE train, replay locked choices on validation."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bug_localization.bm25 import ranking_metrics
from bug_localization.current_b import load_current
from bug_localization.lightweight_hypothesis import anchors, normalize
from bug_localization.nof_reference import rank_nof
from bug_localization.paired_statistics import inference
from bug_localization.rghr import test_role
from bug_localization.swe_protocol import IDENTITY, SWEProtocol

V3 = ROOT / "results/rghr/v3"
ALPHAS = [i / 20 for i in range(21)]
GAMMAS = [0, .1, .2, .25, .3, .4, .5, .6, .75, 1, 1.5, 2]
BASE = (.5, .5)
CONTROLS = {"default": BASE, "no_structure": (.5, 0), "historical": (.5, .6),
            "no_A_score": (0, .5), "no_B_score": (1, .5)}
KEYS = ("MAP@10", "MRR@10", "Top1", "Top5", "Top10", "Recall@10", "Hit@50", "MeanRecall@50",
        "pool_changed", "files_added", "order_changed")
SEED = 20261216
REPS = 20000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed input: {path}")
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def features(a, b, body, symbols, reference):
    # Reuse the production clipping, fallback and second normalization in explain mode.
    zero = {r["file_path"]: 0. for r in b}
    got = rank_nof(a, b, zero, (), body, symbols, scope="UnionClip", explain=True)
    trace = got.pop("evidence")
    if got != reference:
        raise ValueError("Registered B, AB or prior mismatch")
    ar = {r["file_path"]: j for j, r in enumerate(a)}
    q0 = {r["file_path"]: j for j, r in enumerate(b)}
    br = {p: i for i, p in enumerate(got["B"])}
    pool = {p for p in list(ar)[:50] if not test_role(p)} | br.keys()
    e, _ = anchors(body, {p: set(symbols[p]) for p in sorted(pool)})
    an = normalize(a)
    paths = sorted(pool, key=lambda p: (br.get(p, 50 + q0[p]), ar[p], p))
    return [(p, an[p], trace[p]["b_score"] if p in br else 0., e[p]) for p in paths]


def rank(rows, alpha, gamma):
    scores = {p: alpha * a + (1 - alpha) * b + gamma * e for p, a, b, e in rows}
    order = sorted(scores, key=scores.get, reverse=True)[:50]
    return order, scores


def metrics(order, gold, baseline, pool):
    m = ranking_metrics(order, gold, 10)
    selected = set(order)
    hits = len(selected & gold)
    return (m["average_precision_at_k"], m["reciprocal_rank_at_k"], m["top_1"],
            m["top_5"], m["top_10"], m["recall_at_k"], int(hits > 0), hits / len(gold),
            int(selected != pool), len(selected - pool), int(order != baseline))


def evaluate(protocol, split, pairs):
    if split not in ("train", "validation"):
        raise ValueError("Only training and validation allowed")
    reports = protocol.reports(split)
    cfg = protocol.config
    definition = read(ROOT / cfg["source_definition"], cfg["source_definition_sha256"])
    bundle = ROOT / definition["bundle"]
    manifest = read(bundle / "manifest.json", definition["manifest_sha256"])["files"]
    name = f"splits/{split}.json"
    labels = read(bundle / name, manifest[name]["sha256"])
    receipt = read(ROOT / "docs/rghr/v3/receipts.json")["files"]
    inventory = V3 / f"evaluation/inventory_{split}.json"
    hashes = read(inventory, receipt[str(inventory.relative_to(ROOT))])["rankings"]
    data = {key: [] for key in [*pairs, "A", "B"]}
    for meta, lab, digest in zip(reports, labels, hashes, strict=True):
        key = f"{meta['position']:04d}"
        f = V3 / f"inputs/{key}.gz"
        inp = read(f, f.with_suffix(".sha256").read_text().strip())
        raw = read(ROOT / f"results/b_lightweight/20261122_v1/inputs/{key}.json", inp["inputs"]["source"])
        ref = read(V3 / f"rankings/inventory/swe/{key}.json", digest)
        if (lab["split"] != split or any(lab[k] != meta[k] for k in IDENTITY)
                or ref["meta"] != meta or inp["meta"] != meta or ref["status"] != "ok"
                or any(raw["sample"][k] != v for k, v in meta.items())
                or inp["paths"] != [r["file_path"] for r in raw["b"]]):
            raise ValueError(f"Unpaired or incomplete {split} input {key}")
        target = ref["methods"]["UnionPlainClip"]
        symbols = dict(zip(inp["paths"], inp["symbols"], strict=True))
        rows = features(raw["a"], raw["b"], inp["body"], symbols, target)
        baseline, pool = target["AB"], set(target["AB"])
        gold = set(lab["gold"])
        for pair in pairs:
            order, scores = rank(rows, *pair)
            if pair == BASE and (order != baseline or {p: scores[p] for p in order} != target["prior"]):
                raise ValueError(f"Default reconstruction differs for {key}")
            if pair == (0, 0) and order != target["B"]:
                raise ValueError(f"B reconstruction differs for {key}")
            data[pair].append(metrics(order, gold, baseline, pool))
        data["A"].append(metrics([r["file_path"] for r in raw["a"][:50]], gold, baseline, pool))
        data["B"].append(metrics(target["B"], gold, baseline, pool))
    return reports, {k: np.asarray(v) for k, v in data.items()}


def summary(key, values):
    a, g = ("", "") if isinstance(key, str) else key
    means = dict(zip(KEYS, values.mean(axis=0).tolist()))
    for i in range(8, len(KEYS)):
        means[KEYS[i]] = int(values[:, i].sum())
    return dict(method=key if isinstance(key, str) else "AB", alpha=a, gamma=g, n=len(values), **means)


def choose(data, pairs):
    # Same tie break as the historical stage sweep.
    return min(pairs, key=lambda p: (-data[p][:, 0].mean(), p != BASE, sum(p), p))


def paired(data, choices, repos):
    tests = {}
    for key in dict.fromkeys(choices.values()):
        if key == BASE:
            continue
        name = "+".join(k for k, v in choices.items() if v == key)
        delta = data[key][:, 0] - data[BASE][:, 0]
        tests[name] = inference(delta, repos, seed=SEED, repetitions=REPS)
    p = "p_two_sided_paired_randomization"
    adjusted = 0.
    for i, item in enumerate(sorted(tests.values(), key=lambda x: x[p])):
        adjusted = max(adjusted, min(1., (len(tests) - i) * item[p]))
        item["p_holm"] = adjusted
    return tests


def run(out):
    protocol = SWEProtocol()
    current = load_current()
    out.mkdir(parents=True, exist_ok=False)
    plan = dict(protocol=protocol.config["id"], method=current["id"], script_sha256=sha(Path(__file__)),
                grid=dict(alpha=ALPHAS, gamma=GAMMAS), controls=CONTROLS, splits=["train", "validation"],
                selection="Train MAP@10 maximum on each default axis and joint grid. Ties prefer default, smaller sum, then lexicographic.",
                validation="Replay distinct locked choices and controls. Holm across all distinct nondefault AB vs default MAP contrasts.",
                seed=SEED, repetitions=REPS, reference_receipts_sha256=sha(ROOT / "docs/rghr/v3/receipts.json"))
    save(out / "protocol.json", plan)
    grid = list(itertools.product(ALPHAS, GAMMAS))
    train_rows, train = evaluate(protocol, "train", grid)
    write_table(out / "train.csv", [summary(k, v) for k, v in train.items()])
    choices = {**CONTROLS,
               "alpha_only": choose(train, [(a, BASE[1]) for a in ALPHAS]),
               "gamma_only": choose(train, [(BASE[0], g) for g in GAMMAS]),
               "joint": choose(train, grid)}
    save(out / "selection.json", dict(choices=choices, train_sha256=sha(out / "train.csv"),
                                     protocol_sha256=sha(out / "protocol.json")))
    print("Locked on train", choices, flush=True)
    val_rows, val = evaluate(protocol, "validation", list(dict.fromkeys(choices.values())))
    write_table(out / "validation.csv", [summary(k, v) for k, v in val.items()])
    tests = paired(val, choices, [r["repository"] for r in val_rows])
    save(out / "paired.json", tests)
    rows = []
    for split, reports, data in (("train", train_rows, train), ("validation", val_rows, val)):
        for name, pair in choices.items():
            for meta, scores in zip(reports, data[pair], strict=True):
                rows.append(dict(split=split, **meta, method=name, **dict(zip(KEYS, scores))))
    write_table(out / "cases.csv", rows)
    save(out / "checksums.json", {f.name: sha(f) for f in sorted(out.iterdir())})
    print("Validation completed", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
