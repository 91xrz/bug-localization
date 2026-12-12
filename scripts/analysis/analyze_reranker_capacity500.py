"""Independent evaluation of the frozen SWE500 reranker-capacity experiment.

Never import the experiment runner's ranking or evaluation helpers. A complete
report requires every planned checkpoint in all three arms; --partial writes a
separate, descriptive report for the common completed subset only.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bug_localization.paired_statistics import inference

DEFAULT_OUTPUT = ROOT / "results/reranker_capacity/20261202_fixed500"
IDENTITY = ("position", "dataset_row", "repository", "issue_id", "before_fix_sha",
            "query_sha256", "labels_sha256")
ARMS = ("0.6B", "4B", "8B")
METRICS = ("MAP@10", "MRR@10", "Top1", "Top5", "Top10", "Recall@10", "Hit50", "Recall50")
SOURCE_METRICS = {"MAP@10": "average_precision_at_k", "MRR@10": "reciprocal_rank_at_k",
                  "Top1": "top_1", "Top5": "top_5", "Top10": "top_10",
                  "Recall@10": "recall_at_k", "Hit50": "hit50", "Recall50": "recall50"}
HISTORICAL_METHODS = {"new_AB": "new_AB", "historical_0.6B_Max": "new_pool_Max",
                      "historical_0.6B_C": "new_pool_new_C"}
CONTRASTS = (("4B", "0.6B"), ("8B", "0.6B"), ("8B", "4B"))


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def independent_metrics(order, gold):
    """AP denominator includes all labelled files, including unretrieved ones."""
    require(len(order) == len(set(order)), "Duplicate ranked file")
    labels = set(gold)
    require(bool(labels), "Empty labels")
    positions = [rank for rank, path in enumerate(order[:10], 1) if path in labels]
    found50 = sum(path in labels for path in order[:50])
    return {
        "MAP@10": sum(i / rank for i, rank in enumerate(positions, 1)) / len(labels),
        "MRR@10": 1 / positions[0] if positions else 0.,
        "Top1": int(1 in positions),
        "Top5": int(any(rank <= 5 for rank in positions)),
        "Top10": int(bool(positions)),
        "Recall@10": len(positions) / len(labels),
        "Hit50": int(bool(found50)), "Recall50": found50 / len(labels),
    }


def reconstruct(ab_order, documents, chunks, packets, prior):
    """Fresh Max head then fixed 0.75z+0.25u+4p refinement, with explicit ties."""
    require(len(ab_order) == len(set(ab_order)) and bool(ab_order), "Invalid AB pool")
    require(set(prior) == set(ab_order), "Prior pool differs from AB")
    by_id = {row["chunk_id"]: row for row in documents}
    require(len(by_id) == len(documents), "Duplicate source chunk")
    chunk_rows = {row["chunk_id"]: row for row in chunks}
    packet_rows = {row["file_path"]: row for row in packets}
    require(len(chunk_rows) == len(chunks) and set(chunk_rows) == set(by_id), "Incomplete/duplicate chunk scores")
    require(len(packet_rows) == len(packets), "Duplicate joint scores")
    grouped = defaultdict(list)
    for cid, row in chunk_rows.items():
        source = by_id[cid]
        require(row["file_path"] == source["file_path"], "Chunk file changed")
        grouped[source["file_path"]].append(row["score"])
    require(set(grouped) == set(ab_order), "Chunk pool differs from AB")
    for score in [row["score"] for row in chunks + packets] + list(prior.values()):
        require(isinstance(score, (int, float)) and math.isfinite(score), "Nonfinite model score/prior")
    max_scores = {path: max(values) for path, values in grouped.items()}
    ab_rank = {path: rank for rank, path in enumerate(ab_order)}
    max_order = sorted(ab_order, key=lambda path: (-max_scores[path], ab_rank[path]))
    max_rank = {path: rank for rank, path in enumerate(max_order)}
    require(set(packet_rows) == set(max_order[:10]), "Joint scores must cover exactly this model's Max Top10")
    final_scores = {path: .75 * max_scores[path] + .25 * packet_rows[path]["score"] + 4 * prior[path]
                    for path in max_order[:10]}
    final = sorted(max_order[:10], key=lambda path: (-final_scores[path], max_rank[path])) + max_order[10:]
    require(set(final[:10]) == set(max_order[:10]) and final[10:] == max_order[10:], "Refinement changed membership/tail")
    return {"Max": max_order, "C": final}, {"z": max_scores,
            "u": {path: packet_rows[path]["score"] for path in max_order[:10]}, "p": prior, "s": final_scores}


def independent_packets(documents):
    grouped = defaultdict(list)
    for row in documents:
        grouped[row["file_path"]].append((row["chunk_id"], row["embedding_text"]))
    return [{"file_path": path, "chunk_ids": [cid for cid, _ in sorted(items)],
             "document": "File: " + path + "\n\n" + "\n\n".join(
                 f"[Code fragment {i}]\n{text}" for i, (_, text) in enumerate(sorted(items), 1))}
            for path, items in sorted(grouped.items())]


def describe(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "p05": float(np.quantile(values, .05)), "p95": float(np.quantile(values, .95)),
            "min": min(values), "max": max(values)}


def summarize(rows, methods):
    require(bool(rows), "No common completed reports")
    return {method: {"reports": len(rows),
                     **{metric: statistics.fmean(row["metrics"][method][metric] for row in rows)
                        for metric in METRICS}} for method in methods}


def transitions(rows, better, reference, metric):
    corrected = [r["position"] for r in rows if r["metrics"][better][metric] > r["metrics"][reference][metric]]
    broken = [r["position"] for r in rows if r["metrics"][better][metric] < r["metrics"][reference][metric]]
    return {"corrected": len(corrected), "broken": len(broken), "net": len(corrected) - len(broken),
            "corrected_positions": corrected, "broken_positions": broken}


def project_sensitivity(delta, repositories, repetitions=5000, seed=20261202):
    projects = sorted(set(repositories))
    d = np.asarray(delta, dtype=float)
    reps = np.asarray(repositories)
    totals = np.array([d[reps == project].sum() for project in projects])
    sizes = np.array([(reps == project).sum() for project in projects])
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(projects), (repetitions, len(projects)))
    means = totals[ix].sum(axis=1) / sizes[ix].sum(axis=1)
    exact = []
    for mask in range(2 ** len(projects)):
        signs = np.array([1 if (mask >> i) & 1 else -1 for i in range(len(projects))])
        exact.append((signs * totals).sum() / len(d))
    return {"project_count": len(projects),
            "ci95_project_cluster_bootstrap": np.quantile(means, [.025, .975]).tolist(),
            "p_exact_project_sign": float((np.abs(exact) >= abs(d.mean()) - 1e-15).mean()),
            "project_sign_permutations": len(exact)}


def paired_comparisons(rows, repetitions=5000):
    repos = [r["repository"] for r in rows]
    results = {}
    tests = []
    for better, reference in CONTRASTS:
        label = f"{better}_vs_{reference}"
        a, b = f"{better}_C", f"{reference}_C"
        item = {"better": a, "reference": b, "primary": {}, "secondary_descriptive": {},
                "Top1_changes": transitions(rows, a, b, "Top1"),
                "Top10_changes": transitions(rows, a, b, "Top10")}
        for metric in ("MAP@10", "Top1"):
            delta = [r["metrics"][a][metric] - r["metrics"][b][metric] for r in rows]
            stats = inference(delta, repos, repetitions=repetitions, seed=20261202)
            stats.update(project_sensitivity(delta, repos, repetitions=repetitions))
            item["primary"][metric] = stats
            tests.append(stats)
        for metric in ("MRR@10", "Top5", "Top10", "Recall@10"):
            delta = [r["metrics"][a][metric] - r["metrics"][b][metric] for r in rows]
            item["secondary_descriptive"][metric] = {"delta": statistics.fmean(delta),
                "wins": sum(x > 1e-12 for x in delta), "ties": sum(abs(x) <= 1e-12 for x in delta),
                "losses": sum(x < -1e-12 for x in delta)}
        results[label] = item
    previous = 0.
    for i, stats in enumerate(sorted(tests, key=lambda x: x["p_two_sided_paired_randomization"])):
        previous = min(1., max(previous, (len(tests) - i) * stats["p_two_sided_paired_randomization"]))
        stats["p_holm_primary6"] = previous
    return {"reports": len(rows), "co_primary_metrics": ["MAP@10", "Top1"],
            "multiplicity_family_size": len(tests), "repetitions": repetitions,
            "contrasts": results}


def checked(path, expected):
    require(sha(path) == expected, "Checksum mismatch: " + str(path))
    return read(path)


def audit_score_rows(rows, budget):
    for row in rows:
        value, probability = row["score"], row["probability"]
        require(isinstance(value, (int, float)) and math.isfinite(value), "Invalid logit score")
        require(isinstance(probability, (int, float)) and math.isfinite(probability), "Invalid probability")
        expected = 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))
        require(0 <= probability <= 1 and abs(probability - expected) < 1e-6, "Probability does not match score")
        require(type(row["input_tokens"]) is int and 0 < row["input_tokens"] <= budget,
                "Input token budget violated")


def ensure_identity(left, right, keys=IDENTITY):
    require(all(left[k] == right[k] for k in keys), "Report identity changed")


def audit_worker_case(case, inp, feat, arm, plan, protocol_sha, model_sha):
    ensure_identity(case, inp)
    require(case["arm"] == arm and case["status"] == inp["status"], "Arm or failure status changed")
    for key, expected in (("input_sha256", plan["input_sha256"]),
                          ("feature_sha256", plan["feature_sha256"]),
                          ("protocol_sha256", protocol_sha), ("model_identity_sha256", model_sha)):
        require(case[key] == expected, "Checkpoint provenance changed: " + key)
    if inp["status"] == "failed":
        require(not case["chunk_scores"] and not case["joint_scores"], "Upstream failure unexpectedly scored")
        orders, components = {"Max": [], "C": []}, {key: {} for key in ("z", "u", "p", "s")}
    else:
        audit_score_rows(case["chunk_scores"], 1536)
        audit_score_rows(case["joint_scores"], 4096)
        orders, components = reconstruct(inp["new_order"], inp["documents"], case["chunk_scores"],
                                          case["joint_scores"], feat["prior"])
    require(case["orders"] == {"AB": inp["new_order"], "Max": orders["Max"], "ABC": orders["C"]},
            "Saved ranking differs from independent reconstruction")
    result = {}
    for method, order in {"AB": inp["new_order"], "Max": orders["Max"], "ABC": orders["C"]}.items():
        metrics = independent_metrics(order, feat["gold"])
        for label, key in SOURCE_METRICS.items():
            require(abs(metrics[label] - case["metrics"][method][key]) <= 1e-12,
                    "Saved metric differs from independent computation")
        result[method] = metrics
    require(result["Max"]["Top10"] == result["ABC"]["Top10"]
            and result["Max"]["Recall@10"] == result["ABC"]["Recall@10"], "Refinement changed Top10 metrics")
    for value in [*case["timing"].values(), case["peak_allocated_mib"], case["peak_reserved_mib"]]:
        require(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0, "Invalid cost measurement")
    require(abs(case["timing"]["scoring_seconds"] - case["timing"]["chunk_seconds"]
                - case["timing"]["joint_seconds"]) < 1e-6, "Timing components do not add up")
    return result, components


def audit_inputs(out, protocol):
    cfg = protocol["config"]
    require(cfg["packet_weight"] == .25 and cfg["prior_weight"] == 4. and cfg["head"] == 10,
            "Frozen C coefficients changed")
    require(cfg["chunk_max_tokens"] == 1536 and cfg["joint_max_tokens"] == 4096, "Input budgets changed")
    require(set(cfg["arms"]) == set(ARMS), "Expected all three pretrained model arms")
    for name, expected in protocol["files_sha256"].items():
        require(sha(name) == expected, "Frozen dependency changed: " + name)
    selection = checked(out / "selection.json", protocol["selection_sha256"])["samples"]
    plan = checked(out / "plan.json", protocol["plan_sha256"])
    checked(out / "historical_summary.json", protocol["historical_summary_sha256"])
    require(len(selection) == len(plan) == 500, "Expected complete fixed500 selection")
    require([r["position"] for r in selection] == list(range(1, 501)), "Selection order changed")
    require(selection == read(ROOT / cfg["selection"])["samples"], "Historical cohort changed")
    src, ref = ROOT / cfg["prepared_run"], ROOT / cfg["reference_run"]
    original = {r["position"]: r for r in read(src / "prepared_index.json")}
    old_plan = {r["position"]: r for r in read(ref / "plan.json")}
    baseline_audit = read(ref / "independent_audit.json")
    require(baseline_audit["status"] == "passed", "Historical reference audit failed")
    require(protocol["files_sha256"][str((ref / "plan.json").resolve())] == sha(ref / "plan.json"),
            "Historical plan not frozen")
    audited = []
    count_chunks = count_packets = 0
    for selected, item in zip(selection, plan):
        ensure_identity(selected, item)
        pos = item["position"]
        inp = checked(out / item["input_file"], item["input_sha256"])
        feat = checked(out / item["feature_file"], item["feature_sha256"])
        for value in (inp, feat):
            ensure_identity(selected, value)
        source = checked(src / original[pos]["path"], original[pos]["sha256"])
        old_feat = checked(ref / old_plan[pos]["feature_file"], old_plan[pos]["feature_sha256"])
        baseline_path = ref / "cases" / f"{pos:03d}.json"
        baseline = checked(baseline_path, baseline_audit["case_sha256"][baseline_path.name])
        ensure_identity(selected, source)
        ensure_identity(selected, old_feat)
        ensure_identity(selected, baseline, IDENTITY[:5])
        require(item["status"] == inp["status"] == feat["status"] == source["status"] == baseline["status"],
                "Source failure status changed")
        require(feat["gold"] == old_feat["gold"] == baseline["gold"], "Labels changed")
        if inp["status"] == "ok":
            order = source["new_order"]
            require(inp["new_order"] == order == old_feat["new_AB"] and len(order) == 50, "Frozen AB50 changed")
            require(inp["query"] == source["query"] and bool(inp["query"]), "Original C query changed")
            expected_docs = [d for d in source["documents"] if d["file_path"] in set(order)]
            require(inp["documents"] == expected_docs, "Selected chunk content or order changed")
            expected_ids = {cid for path in order for cid in source["chunk_ids"][path]}
            require(len(expected_docs) == len(expected_ids)
                    and {r["chunk_id"] for r in expected_docs} == expected_ids, "Selected chunks incomplete")
            packets = independent_packets(expected_docs)
            require(inp["packets"] == packets and len(packets) == 50, "Joint document serialization changed")
            for packet in packets:
                fingerprint = hashlib.sha256(json.dumps({"query": inp["query"], "packet": packet}, sort_keys=True).encode()).hexdigest()
                require(fingerprint == old_feat["packet_inputs_sha256"][packet["file_path"]], "Historical packet mismatch")
            require(feat["prior"] == {p: old_feat["prior"][p] for p in order}, "Frozen AB prior changed")
            count_chunks += len(expected_docs)
            count_packets += len(packets)
        else:
            require(pos == 308 and item["dataset_row"] == 1273, "Unexpected upstream failure")
            require(not inp["query"] and not inp["new_order"] and not inp["documents"]
                    and not inp["packets"] and not feat["prior"], "Failure has inference input")
        historical = {}
        for name, oldname in HISTORICAL_METHODS.items():
            order = baseline["orders"][oldname]
            historical[name] = independent_metrics(order, feat["gold"])
            for metric, key in SOURCE_METRICS.items():
                require(abs(historical[name][metric] - baseline["metrics"][oldname][key]) < 1e-12,
                        "Historical metric mismatch")
        audited.append((item, inp, feat, historical))
    require(count_chunks == 68699 and count_packets == 24950, "Fixed inference inventory changed")
    require([r[0]["position"] for r in audited if r[0]["status"] != "ok"] == [308], "Failure denominator changed")
    for method, oldname in HISTORICAL_METHODS.items():
        expected = read(ref / "summary.json")[oldname]
        for metric in METRICS:
            mean = statistics.fmean(r[3][method][metric] for r in audited)
            require(abs(mean - expected[metric]) <= 1e-12, "Historical500 aggregate does not reproduce")
    return audited


def analyze(out, partial=False, repetitions=5000):
    protocol = read(out / "protocol.json")
    protocol_sha = sha(out / "protocol.json")
    audited = audit_inputs(out, protocol)
    arm_folders = {arm: out / "arms" / arm for arm in ARMS}
    completed = {arm: {p["position"] for p, *_ in audited
                       if (folder / "records" / f"{p['position']:03d}.json").exists()}
                 for arm, folder in arm_folders.items()}
    common = set.intersection(*completed.values())
    counts = {arm: len(positions) for arm, positions in completed.items()}
    require(partial or all(value == 500 for value in counts.values()),
            "Experiment incomplete; no final report written. Completed checkpoints: " + str(counts))
    require(bool(common), "No completed reports shared by all three arms yet")
    models = {}
    for arm, folder in arm_folders.items():
        identity = read(folder / "model.json")
        require(identity["files_sha256"] == protocol["model_files_sha256"][arm], "Model identity differs from frozen weights")
        require(Path(identity["path"]).resolve() == (ROOT / protocol["config"]["arms"][arm]["model_path"]).resolve(),
                "Model path changed")
        require(identity["dtype"] == "torch.bfloat16", "Precision differs from BF16 protocol")
        models[arm] = {"identity": identity, "sha256": sha(folder / "model.json")}
    require(len({json.dumps(m["identity"]["files_sha256"], sort_keys=True) for m in models.values()}) == 3,
            "Different arms loaded identical model weights")
    rows, checkpoint_hashes = [], {}
    cost_rows = {arm: [] for arm in ARMS}
    components = {arm: {key: [] for key in ("z", "u", "p", "s")} for arm in ARMS}
    scored_counts = {arm: {"chunks": 0, "joint": 0} for arm in ARMS}
    for item, inp, feat, historical in audited:
        pos = item["position"]
        if pos not in common:
            continue
        row = {**{k: item[k] for k in IDENTITY}, "status": item["status"], "metrics": dict(historical)}
        for arm, folder in arm_folders.items():
            record = read(folder / "records" / f"{pos:03d}.json")
            casepath = folder / record["path"]
            require(casepath.resolve() == (folder / "cases" / f"{pos:03d}.json").resolve(), "Unexpected checkpoint path")
            case = checked(casepath, record["sha256"])
            result, values = audit_worker_case(case, inp, feat, arm, item, protocol_sha, models[arm]["sha256"])
            require(result["AB"] == historical["new_AB"], "AB reference metrics changed")
            row["metrics"][arm + "_Max"] = result["Max"]
            row["metrics"][arm + "_C"] = result["ABC"]
            scored_counts[arm]["chunks"] += len(case["chunk_scores"])
            scored_counts[arm]["joint"] += len(case["joint_scores"])
            checkpoint_hashes[str(casepath.relative_to(out))] = record["sha256"]
            if inp["status"] == "ok":
                cost_rows[arm].append({**case["timing"], "peak_allocated_mib": case["peak_allocated_mib"],
                                       "peak_reserved_mib": case["peak_reserved_mib"]})
                for key, mapping in values.items():
                    components[arm][key].extend(mapping.values())
        rows.append(row)
    complete = len(rows) == 500 and all(value == 500 for value in counts.values())
    if not partial:
        require(complete, "Complete report requires all500 in all arms")
        require(all(value == {"chunks": 68699, "joint": 4990} for value in scored_counts.values()),
                "Model inference inventory incomplete")
    methods = [*HISTORICAL_METHODS, *[name for arm in ARMS for name in (arm + "_Max", arm + "_C")]]
    summaries = summarize(rows, methods)
    project_summaries = {repo: summarize([r for r in rows if r["repository"] == repo], methods)
                         for repo in sorted({r["repository"] for r in rows})}
    costs = {arm: {"successful_reports": len(cost_rows[arm]),
                   "chunk_batch_size": protocol["config"]["arms"][arm]["chunk_batch_size"],
                   "joint_batch_size": protocol["config"]["arms"][arm]["joint_batch_size"],
                   **{key: describe([r[key] for r in cost_rows[arm]]) for key in
                      ("chunk_seconds", "joint_seconds", "scoring_seconds", "peak_allocated_mib", "peak_reserved_mib")},
                   "total_scoring_seconds": sum(r["scoring_seconds"] for r in cost_rows[arm])}
             for arm in ARMS}
    stats = paired_comparisons(rows, repetitions) if not partial else {
        "reports": len(rows), "status": "partial_descriptive_only", "contrasts": {}}
    fresh_reference_delta = {metric: summaries["0.6B_C"][metric] - summaries["historical_0.6B_C"][metric]
                             for metric in METRICS}
    summary = {"status": "partial" if partial else "completed", "complete_inventory": complete,
               "reports": len(rows), "full_denominator": 500, "completed_by_arm": counts,
               "included_positions": [r["position"] for r in rows],
               "upstream_failures_included": sum(r["status"] != "ok" for r in rows),
               "methods": summaries, "projects": project_summaries, "cost": costs,
               "fresh_0.6B_minus_historical": fresh_reference_delta,
               "score_distributions": {arm: {key: describe(value) for key, value in score.items()}
                                       for arm, score in components.items()},
               "protocol_sha256": protocol_sha}
    target = out / ("analysis_partial" if partial else "analysis")
    target.mkdir(parents=True, exist_ok=True)
    save(target / "summary.json", summary)
    save(target / "paired_statistics.json", stats)
    save(target / "independent_audit.json", {"status": "partial_passed" if partial else "passed",
         "reports": len(rows), "full_denominator": 500, "completed_by_arm": counts,
         "scored_pairs": scored_counts, "historical500_reproduction": "passed",
         "model_files_sha256": protocol["model_files_sha256"], "checkpoint_sha256": checkpoint_hashes,
         "protocol_sha256": protocol_sha, "auditor_sha256": sha(Path(__file__)),
         "checks": ["exact fixed500 identity, order and upstream failure",
                    "frozen source/checkpoint checksums and model identity",
                    "source-derived AB50, original query, chunk text/order and all50 packet text",
                    "fresh Max Top10 reconstructed without labels; exact10 joint score inventory",
                    "independent frozen formula, stable ties, Top10 membership and unchanged Max tail",
                    "independent AP/MRR/hit/recall including all gold labels and zero failures"],
         "finished_unix": time.time()})
    save(target / "per_report.json", rows)
    with (target / "per_report.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*IDENTITY, "status", "method", *METRICS])
        writer.writeheader()
        for row in rows:
            for method in methods:
                writer.writerow({**{k: row[k] for k in (*IDENTITY, "status")},
                                 "method": method, **row["metrics"][method]})
    (target / "report.md").write_text(render_report(summary, stats, protocol), encoding="utf-8")
    print(json.dumps({"output": str(target), "status": summary["status"], "reports": len(rows),
                      "methods": {arm: summaries[arm + "_C"] for arm in ARMS}}, ensure_ascii=False, indent=2))
    return summary


def render_report(summary, stats, protocol):
    partial = summary["status"] == "partial"
    n = summary["reports"]
    methods = summary["methods"]
    lines = ["# Qwen3-Reranker 0.6B／4B／8B：固定SWE500完整C替换", ""]
    if partial:
        lines += [f"**未完成：以下仅为三个模型共同完成的{n}/500条过程性结果，不代表完整500条成绩。**",
                  "完成检查点：" + "，".join(f"{arm} {count}/500" for arm, count in summary["completed_by_arm"].items()) + "。",
                  "不对过程性结果作显著性判断或据此选模型。", ""]
    else:
        lines += [f"三个模型均已完成500条，499条成功，既有上游失败1条按零分计入分母。"
                  f"完整C的MAP@10依次为0.6B {methods['0.6B_C']['MAP@10']:.6f}、"
                  f"4B {methods['4B_C']['MAP@10']:.6f}、8B {methods['8B_C']['MAP@10']:.6f}。", ""]
    lines += ["## 实验设置", "",
              "固定同一历史SWE500、原报告短查询、AB50候选、每文件至多3个源码块和AB先验。"
              "每个模型重新计算全部逐块分数z，按自身Max分数确定前十，再对这十个文件计算联合分数u，"
              "最后仅在自身前十内部按`0.75z+0.25u+4p`排序，尾部保持该模型Max次序。"
              "因此替换模型可改变进入前十的文件，最终融合本身保持各模型前十集合。", "",
              "三个模型均为本地未作本任务训练的Qwen3-Reranker，BF16、SDPA、yes/no logit差评分。"
              "逐块上限1536 token，联合上限4096 token，不截断额外文本，不重新生成推测、检索、训练或选参。"
              "全部50份联合输入均保存并核对，但只推理最终公式使用的前十份。每个完整模型评分68,699个块和4,990份联合文档。", "",
              "## 效果", "",
              "| 方法 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Recall@10 | Hit50 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"new_AB": "冻结AB初排", "historical_0.6B_Max": "历史0.6B Max",
              "historical_0.6B_C": "历史0.6B 完整C"}
    labels.update({arm + "_Max": arm + " 重新评分Max" for arm in ARMS})
    labels.update({arm + "_C": arm + " 重新评分完整C" for arm in ARMS})
    for name, value in methods.items():
        lines.append(f"| {labels[name]} | {value['MAP@10']:.6f} | {value['MRR@10']:.6f} | "
                     f"{value['Top1']:.2%} | {value['Top5']:.2%} | {value['Top10']:.2%} | "
                     f"{value['Recall@10']:.2%} | {value['Hit50']:.2%} |")
    drift = summary["fresh_0.6B_minus_historical"]
    lines += ["", f"0.6B重新评分相对历史：ΔMAP={drift['MAP@10']:+.6f}，ΔTop1={100*drift['Top1']:+.2f}个百分点，"
              f"ΔTop10={100*drift['Top10']:+.2f}个百分点。主比较使用本轮重新评分0.6B，历史成绩单列；"
              "批次构成及浮点计算可能产生细小排序差异。", ""]
    if not partial:
        lines += ["## 预设配对比较", "",
                  "MAP和Top1为共同主指标，4B−0.6B、8B−0.6B、8B−4B共6项检验统一Holm校正。"
                  f"报告在项目内配对重采样、配对符号随机化均为{stats['repetitions']:,}次；另列项目整体重采样和项目精确符号置换作敏感性检查。", "",
                  "| 完整C对比 | ΔMAP | 报告95%区间 | 项目95%区间 | MAP Holm p | ΔTop1（百分点） | Top1 Holm p |",
                  "|---|---:|---|---|---:|---:|---:|"]
        for label, item in stats["contrasts"].items():
            ap, top = item["primary"]["MAP@10"], item["primary"]["Top1"]
            lo, hi = ap["ci95_project_stratified_bootstrap"]
            plo, phi = ap["ci95_project_cluster_bootstrap"]
            lines.append(f"| {label.replace('_vs_', ' − ')} | {ap['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | "
                         f"[{plo:+.6f}, {phi:+.6f}] | {ap['p_holm_primary6']:.6g} | "
                         f"{100*top['delta']:+.2f} | {top['p_holm_primary6']:.6g} |")
        lines += ["", "| 完整C对比 | 首位纠正／破坏 | Top10补回／丢失 | AP胜／平／负 | 项目精确置换p（MAP） |",
                  "|---|---:|---:|---:|---:|"]
        for label, item in stats["contrasts"].items():
            ap = item["primary"]["MAP@10"]
            one, ten = item["Top1_changes"], item["Top10_changes"]
            lines.append(f"| {label.replace('_vs_', ' − ')} | {one['corrected']}／{one['broken']} | "
                         f"{ten['corrected']}／{ten['broken']} | {ap['wins']}／{ap['ties']}／{ap['losses']} | "
                         f"{ap['p_exact_project_sign']:.6g} |")
        lines += ["", "MRR、Top5、Top10、Recall@10作为描述性次指标保存，不并入上述6项主检验。", ""]
    lines += ["## 分项目结果", "", "| 项目 | 报告数 | 0.6B MAP | 4B MAP | 8B MAP | 0.6B Top1 | 4B Top1 | 8B Top1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for repo, values in summary["projects"].items():
        a, b, c = (values[arm + "_C"] for arm in ARMS)
        lines.append(f"| {repo} | {a['reports']} | {a['MAP@10']:.6f} | {b['MAP@10']:.6f} | {c['MAP@10']:.6f} | "
                     f"{a['Top1']:.2%} | {b['Top1']:.2%} | {c['Top1']:.2%} |")
    lines += ["", "## 评分成本", "", "| 模型 | 块／联合batch | 每成功报告块评分秒 | 联合评分秒 | C评分合计秒 | 峰值已分配显存GiB |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, value in summary["cost"].items():
        lines.append(f"| {arm} | {value['chunk_batch_size']}／{value['joint_batch_size']} | "
                     f"{value['chunk_seconds']['mean']:.3f} | {value['joint_seconds']['mean']:.3f} | "
                     f"{value['scoring_seconds']['mean']:.3f} | {value['peak_allocated_mib']['max']/1024:.3f} |")
    lines += ["", "计时只含同步GPU后的C逐块和前十联合评分，排除模型加载、输入准备、A/B检索和评价。"
              "不同模型batch不同，任务在两张4090上执行并可能受到同时运行任务的资源竞争影响；"
              "这些数字反映本次设置的实际成本，不能称为严格同batch速度基准或端到端延迟。"
              "历史0.6B曾计算50份联合文档，其耗时不能直接与本次只计算前十的耗时比较。", "",
              "## 解释范围与产物", "",
              "这500条为此前多次观察的历史实验集，不能称作新盲测。所有系数沿用0.6B基线，未为4B／8B调参；"
              "效果同时受模型排序能力和新模型分数尺度与固定融合系数的适配影响。"
              "本实验不包含额外的生成式8B前十重排，也不使用蒸馏权重。", "",
              "已独立核对原始查询、候选和全部证据文本、文件校验和、模型身份、每个模型自身前十、"
              "融合公式和全部排名指标。结果保留逐报告数据以及原始分数分布。", "",
              "- [结果汇总](summary.json)", "- [配对统计](paired_statistics.json)",
              "- [独立核验](independent_audit.json)", "- [逐报告CSV](per_report.csv)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--partial", action="store_true", help="Write descriptive shared-subset diagnostics separately")
    parser.add_argument("--repetitions", type=int, default=5000)
    args = parser.parse_args()
    require(args.repetitions > 0, "Positive repetitions required")
    analyze(args.output.resolve(), args.partial, args.repetitions)


if __name__ == "__main__":
    main()


