"""Compare six local Java methods on the same 134 GHRB reports, without inference."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("src", "scripts/analysis")]

from audit_bench4bl_external import frozen_selection, metric_table, require
from report_ghrb_success_only import load_outcomes, read, verify_final_seals
from bug_localization.batch import write_json
from bug_localization.bm25 import prepare_report, ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file

NAMES = {"bm25": "BM25", "rrl": "RRL", "igsil": "CoSIL", "genloc": "GenLoc",
         "blagent": "BLAgent", "agentless": "Agentless"}
PREVIOUS = ROOT / "results/ghrb_external/20261203_v1"
RUN = ROOT / "results/ghrb_java_adaptations/20261214_v1"
SELECTION = "b0edcece116f995083249361ac98707eecef05a08fa907fddae5762902270335"


def scores(rows, denominator):
    return {f"metrics_at_{k}": metric_table(rows, denominator, k) if denominator else None for k in (5, 10)}


def summarize(outcomes, count, audited):
    methods, successful = {}, {}
    for key, name in NAMES.items():
        rows = outcomes[key]
        ids = {row["dataset_row"] for row in rows}
        require(len(ids) == len(rows) and ids <= set(range(count)), "Duplicate or unknown report")
        good = [row for row in rows if row["status"] == "ok"]
        failed = [row for row in rows if row["status"] == "failed"]
        require(len(good) + len(failed) == len(rows), "A committed outcome must be terminal")
        require(key not in audited or len(rows) == count, "Audit on an incomplete selection")
        successful[key] = {row["dataset_row"] for row in good}
        methods[key] = {
            "name": name, "audited": key in audited, "successful": len(good), "failed": len(failed),
            "pending": count - len(rows), "successful_rows": sorted(successful[key]),
            "failure_counts": dict(Counter(failure_reason(r["error"], r.get("failed_stage")) for r in failed)),
            "success_only": scores(good, len(good)) if key in audited else None,
            "all_reports": scores(good, count) if key in audited else None,
        }
    final = all(m["audited"] for m in methods.values())
    common = set.intersection(*successful.values()) if final else set()
    if final:
        for key, rows in outcomes.items():
            paired = [r for r in rows if r["dataset_row"] in common]
            methods[key]["common_success"] = scores(paired, len(common))
    return {"status": "completed" if final else "partial", "reports": count, "methods": methods,
            "common_success_rows": sorted(common) if final else None}


def failure_reason(message, stage=None):
    if stage in ("files", "irrelevant"):
        label = {"files": "文件预测", "irrelevant": "无关目录筛选"}[stage]
        if message.startswith("Context overflow:"):
            return label + "时输入与预留输出超出上下文"
        if message == "Generation truncated or output budget exhausted":
            return label + "时输出超限"
    text = message.lower()
    for tokens, reason in [
        (("context",), "上下文超限"),
        (("skipped query",), "跳过查询改写或检索"),
        (("reformulation did not",), "查询改写为空或格式不符"),
        (("nonempty", "empty ranking", "no valid", "valid candidate"), "未生成有效排名"),
        (("exhausted", "truncated", "model calls failed"), "模型调用失败或输出超限"),
        (("exceeds", "embedding input"), "输入超出预算"),
        (("delimiter", "json", "expecting", "unterminated", "extra data", "escape", "control character"),
         "模型回复格式错误"),
    ]:
        if any(token in text for token in tokens):
            return reason
    return message


def local_outcomes(folder, key, selection, source_inputs, audit_hashes):
    if not (folder / "samples.json").exists():
        return []
    require(read(folder / "selection.json") == selection, "Different selection for " + key)
    rows, records = [], read(folder / "samples.json")
    for rec in records:
        row = rec["dataset_row"]
        identity = selection["samples"][row]
        case = folder / "cases" / f'{identity["position"]:04d}'
        require(read(case / "record.json") == rec and all(rec[k] == v for k, v in identity.items()),
                "Terminal record changed for " + key)
        item = {k: rec[k] for k in ("dataset_row", "repository", "issue_id", "status")}
        info = source_inputs[row]
        if key != "bm25":
            inputs = read(case / "inputs.json")
            require(inputs["source_commit"] == identity["before_fix_sha"] and inputs["query"] == info["query"]
                    and digest(inputs["candidate_files"]) == info["pool_sha256"], "Input pool or report differs")
        if rec["status"] == "failed":
            err = read(case / "error.json")
            require(err["error"] == rec["error"] and err["error_type"] == rec["error_type"]
                    and not (case / "result.json").exists(), "Conflicting failure status")
            item.update(error=rec["error"], error_type=rec["error_type"])
            if key == "agentless" and rec["model_calls"]:
                call = read(case / f'call_{rec["model_calls"]:03d}.json')
                if call["status"] == "failed":
                    require(call["error"] == rec["error"], "Failure differs from the last model call")
                    item.update(failed_stage=call["request"]["stage"], input_tokens=call.get("input_tokens"),
                                output_budget=call["request"]["max_new_tokens"], output_tokens=call.get("output_tokens"))
                    if rec["error"] == "Generation truncated or output budget exhausted":
                        reply = call["server_response"]
                        require(reply.get("truncated") or reply["choices"][0]["finish_reason"] != "stop",
                                "Successful generation classified as truncated")
        else:
            target = case / "result.json"
            require(rec["status"] == "ok" and sha256_file(target) == rec["result_sha256"]
                    and ("result_file" not in rec or folder / rec["result_file"] == target),
                    "Unexpected terminal status, path or result checksum")
            result = read(target)
            require(all(result[k] == v for k, v in identity.items()) and result["query"] == info["query"]
                    and result["source_commit"] == identity["before_fix_sha"]
                    and result["gold_files"] == info["gold"] and (key == "bm25" or not result["query_truncated"]),
                    "Changed labels, query, commit or order")
            candidates = result["candidate_files"]
            pool = {d["file_path"] for d in candidates}
            require(len(pool) == len(candidates) == rec["indexed_files"]
                    and all(p.endswith(".java") for p in pool), "Invalid Java inventory")
            if key == "bm25":
                terms = result["query_unique_terms"]
                require(result["query_used_terms"] == min(terms, info["term_limit"])
                        and result["query_truncated"] == (terms > info["term_limit"]),
                        "BM25 query term policy changed")
                if result["query_truncated"]:
                    info["term_counts"] = [result["query_used_terms"], terms]
                info.update(pool_sha256=digest(candidates), missing=sorted(set(info["gold"]) - pool),
                            candidate_count=len(pool))
            require(digest(candidates) == info["pool_sha256"] and result["missing_gold"] == info["missing"]
                    == rec["missing_gold"], "Candidate coverage changed")
            ranking = result["ranking"]
            require(len(ranking) == len(set(ranking)) <= (6 if key == "agentless" else 10)
                    and set(ranking) <= pool, "Ranking contains padding, duplicates or non-candidates")
            for k in (5, 10):
                item[f"metrics_at_{k}"] = ranking_metrics(ranking, info["gold"], k)
            require(item["metrics_at_10"] == rec["metrics"] == result["metrics"], "Per-case metrics differ")
        rows.append(item)
    proof = folder / "verification.json"
    if proof.exists():
        check, summary = read(proof), read(folder / "summary.json")
        n = len(selection["samples"])
        ok = [r for r in rows if r["status"] == "ok"]
        require(check["status"] == "passed" and check["complete"] and check["selection_sha256"] == SELECTION
                and len(rows) == check["samples"] == summary["attempted_samples"] == n
                and len(ok) == check["successful"] == summary["successful_samples"]
                and n - len(ok) == check["failed"] == summary["failed_samples"]
                and check["pending"] == summary["pending_samples"] == 0 and summary["is_final"],
                "Incomplete run or invalid verification")
        require(check["metrics_successful_only"] == summary["metrics_successful_only"]
                == scores(ok, len(ok))["metrics_at_10"], "Success-only score mismatch")
        if key != "bm25":
            require(check["identity_sha256"] == summary["identity_sha256"]
                    and check["samples_sha256"] == sha256_file(folder / "samples.json")
                    and check["summary_sha256"] == sha256_file(folder / "summary.json")
                    and check["metrics"] == summary["metrics"] == scores(ok, n)["metrics_at_10"],
                    "Changed summary, scores or records after audit")
        if "artifacts_sha256" in check:
            artifacts = read(folder / "verification_artifacts.json")
            require(digest(artifacts) == check["artifacts_sha256"]
                    and all(sha256_file(folder / p) == sha for p, sha in artifacts.items()),
                    "Changed artifacts after audit")
        audit_hashes[key] = sha256_file(proof)
    return rows


def generate(run, *, partial=False):
    base, dataset, selection, _ = frozen_selection(ROOT, PREVIOUS, "full", "ghrb_formatted")
    require(selection["selection_sha256"] == SELECTION, "Unexpected GHRB revision")
    source_inputs = {}
    for entry in selection["samples"]:
        row = dataset[entry["dataset_row"]]
        _, gold, query = prepare_report(row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
        source_inputs[entry["dataset_row"]] = {"gold": gold, "query": query, "term_limit": base["max_query_terms"]}
    comparison = read(PREVIOUS / "comparison.json")
    require(comparison["status"] == "completed" and comparison["dataset"] == "ghrb_formatted"
            and comparison["phase"] == "full" and comparison["selection_sha256"] == SELECTION,
            "Previous GHRB comparison has a different protocol")
    if not partial:
        verify_final_seals(PREVIOUS, comparison)
    outcomes, _ = load_outcomes(PREVIOUS, dataset, selection)
    audit_hashes = {}
    for key, rows in outcomes.items():
        check = comparison["methods"][key]
        proof = PREVIOUS / key / "independent_audit.json"
        audit = read(proof)
        good = [r for r in rows if r["status"] == "ok"]
        require(audit["status"] == check["status"] == "passed" and audit["selection_sha256"] == SELECTION
                and len(rows) == check["selected_samples"] == len(dataset)
                and len(good) == check["successful_samples"]
                and check["failed_samples"] == len(rows) - len(good) and check["pending_samples"] == 0
                and audit["artifact_seal_sha256"] == check["artifact_seal_sha256"]
                == sha256_file(PREVIOUS / key / "independent_audit_artifacts.json")
                and all(check[k] == audit[k] == value for k, value in scores(good, len(rows)).items()),
                "Historical results differ from the original audit for " + key)
        audit_hashes[key] = sha256_file(proof)
    for key in ("bm25", "genloc", "agentless"):
        outcomes[key] = local_outcomes(run / key, key, selection, source_inputs, audit_hashes)
    report = summarize(outcomes, len(dataset), audit_hashes)
    require(partial or report["status"] == "completed", "All six audits must be complete for final reporting")
    require(not partial or report["status"] != "completed", "Rerun without --partial to verify all final seals")
    if not partial:
        paired = [selection["samples"][i] for i in report["common_success_rows"]]
        report["common_success_projects"] = dict(Counter(s["repository"] for s in paired).most_common())
    report.update(selection_sha256=SELECTION, verified_audit_sha256=audit_hashes,
                  report_script_sha256=sha256_file(Path(__file__)), generated_at=datetime.now(timezone.utc).isoformat(),
                  projects=len(set(e["repository"] for e in selection["samples"])),
                  source_revisions=len(set((e["repository"], e["before_fix_sha"]) for e in selection["samples"])),
                  gold_count=sum(len(set(i["gold"])) for i in source_inputs.values()),
                  bm25_limited_queries=[{"issue_id": e["issue_id"], "counts": info["term_counts"]}
                                        for e in selection["samples"]
                                        if "term_counts" in (info := source_inputs[e["dataset_row"]])],
                  missing_gold=[{"dataset_row": e["dataset_row"], "issue_id": e["issue_id"], "files": info["missing"]}
                                for e in selection["samples"] if (info := source_inputs[e["dataset_row"]])["missing"]],
                  prior_run=str(PREVIOUS.relative_to(ROOT)), prior_seals_rehashed=not partial)
    output = run / "progress_report" if partial else run
    output.mkdir(exist_ok=True)
    write_tables(output, selection, report, source_inputs, outcomes)
    write_json(output / "report.json", report)
    target = output / "report.md"
    target.with_suffix(".md.tmp").write_text(render(report), encoding="utf-8")
    target.with_suffix(".md.tmp").replace(target)
    snapshot = run / "progress_report/report.md"
    if not partial and snapshot.is_file():
        snapshot.write_text("本轮六种方法均已完成。请查看[全量结果与复核说明](../report.md)。\n", encoding="utf-8")
    return target


def csv_table(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def flat_scores(table):
    return {k: v for metrics in (table or {}).values() for k, v in (metrics or {}).items()}


def write_tables(output, selection, report, source_inputs, outcomes):
    comparison, cases, projects = [], [], []
    common = set(report["common_success_rows"] or [])
    counts = Counter(e["repository"] for e in selection["samples"])
    for key, method in report["methods"].items():
        for mode, denominator in (("success_only", method["successful"]), ("all_reports", report["reports"]),
                                  ("common_success", len(common))):
            if not method.get(mode):
                continue
            comparison.append({"method": method["name"], "scope": mode, "denominator": denominator,
                               **{s: method[s] for s in ("successful", "failed", "pending")},
                               **flat_scores(method[mode])})
        records = {r["dataset_row"]: r for r in outcomes[key]}
        for entry in selection["samples"]:
            idx = entry["dataset_row"]
            item = records.get(idx, {"status": "pending"})
            status = item["status"]
            info = source_inputs[idx]
            metrics = item.get("metrics_at_10", {})
            cases.append({"method": method["name"], "dataset_row": idx, "repository": entry["repository"],
                          "issue_id": entry["issue_id"], "before_fix_sha": entry["before_fix_sha"],
                          "status": status, "audited": method["audited"],
                          "common_success": idx in common if report["common_success_rows"] is not None else None,
                          "gold_count": len(set(info["gold"])), "candidates": info["candidate_count"],
                          "missing_gold": json.dumps(info["missing"], ensure_ascii=False),
                          "hit_at_10": metrics.get("top_10"), "hit_at_5": metrics.get("top_5"),
                          "hit_at_1": metrics.get("top_1"), "recall_at_10": metrics.get("recall_at_k"),
                          **{f"{label}@{k}": item.get(f"metrics_at_{k}", {}).get(field)
                             for k in (5, 10) for label, field in (("AP", "average_precision_at_k"),
                                                                    ("RR", "reciprocal_rank_at_k"))},
                          "failure_reason": failure_reason(item["error"], item.get("failed_stage"))
                          if status == "failed" else "",
                          **{k: item.get(k) for k in ("failed_stage", "input_tokens", "output_budget", "output_tokens")},
                          "error": item.get("error", "")})
        if method["audited"]:
            for repo, n in counts.items():
                items = [r for r in records.values() if r["repository"] == repo and r["status"] == "ok"]
                projects.append({"method": method["name"], "repository": repo, "reports": n,
                                 "successful": len(items), "failed": n - len(items),
                                 **flat_scores(scores(items, len(items)))})
    for name, rows in [("comparison", comparison), ("per_case", cases), ("by_project", projects)]:
        csv_table(output / (name + ".csv"), rows)


def render(report):
    final = report["status"] == "completed"
    common = report["common_success_rows"]
    methods = report["methods"]
    title = "六种方法的 Java 文件定位结果" if final else "Java 文件定位进度快照"
    lines = [f"# GHRB 134 条报告 · {title}", "",
             f'共 {report["projects"]} 个项目、{report["source_revisions"]} 个修复前版本、'
             f'{report["gold_count"]} 个目标文件标注。每条报告读取已含标题的 body 字段，使用原始修复前版本的 Java 文件，包含测试源码。', "",
             "## 各方法成功执行的报告", "",
             "正常执行但没有命中目标的报告计零。执行失败的报告单列，主表分母为各方法的成功数。各方法样本构成可能不同。", "",
             "| 方法 | 成功 | 失败 | 待处理 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | 平均召回率@10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def row(table):
        metrics = (table or {}).get("metrics_at_10")
        return " | ".join(f"{metrics[k]:.4f}" if metrics else "—"
                          for k in ("MAP@10", "MRR@10", "Top-1", "Top-5", "Top-10", "MeanRecall@10"))

    for m in methods.values():
        lines.append(f'| {m["name"]} | {m["successful"]} | {m["failed"]} | {m["pending"]} | {row(m["success_only"])} |')
    if final:
        projects = report["common_success_projects"]
        distribution = f"共同样本覆盖 {len(projects)} 个项目。"
        if projects:
            largest = max(projects, key=projects.get)
            distribution += f"其中 {largest} 占 {projects[largest]}/{len(common)} 条。"
        for scope, heading, explanation in [
            ("common_success", f"六种方法均成功的 {len(common)} 条报告",
             distribution + "该子集排除了任一方法失败的样本，不能代表全部 134 条报告的项目分布。"),
            ("all_reports", "全部 134 条报告", "补充口径将所有执行失败的报告记为零，用于观察失败率对全量结果的影响。")]:
            lines.extend(["", "## " + heading, "", explanation, "",
                          "| 方法 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | 平均召回率@10 |",
                          "|---|---:|---:|---:|---:|---:|---:|"])
            lines.extend(f'| {m["name"]} | {row(m[scope])} |' for m in methods.values())
    else:
        lines.extend(["", "表中仅显示已完成全量且通过审核的方法分数。其余方法显示已落盘的进度。"])
    lines.extend(["", "## 失败原因与候选覆盖", ""])
    for m in methods.values():
        if m["failed"]:
            reasons = "，".join(f"{reason} {n} 条" for reason, n in m["failure_counts"].items())
            lines.append(f'- {m["name"]} 共 {m["failed"]} 条失败，其中{reasons}。')
    lines.extend(["", "以下目标文件不在对应版本的 Java 候选池中。它们仍保留在 AP 和召回率分母中。", ""])
    for case in report["missing_gold"]:
        lines.extend(f'- {case["issue_id"]} 的 `{path}`' for path in case["files"])
    for case in report["bm25_limited_queries"]:
        used, total = case["counts"]
        lines.extend(["", f'BM25 按固定查询词上限处理 {case["issue_id"]}，在 {total} 个不同词项中使用前 {used} 个。'])
    lines.extend(["", "## 运行与复核说明", "",
                  "- BM25 使用 Elasticsearch 检索。RRL、CoSIL（本地目录名 igsil）、BLAgent 复用 12 月 3 日同一批 134 条的已审计记录。评估保留原生输出长度，CoSIL 最多 5 个文件。",
                  "- GenLoc 使用本地 Qwen3-8B BF16 和 CodeXEmbed-400M，Agentless 使用 Qwen3-8B Q4_K_M 和 Qwen3-Embedding-0.6B。两者使用种子 42。Agentless 合并两路各前三名，最多输出 6 个不同文件。均不补齐短排名。",
                  "- 每条报告的 AP@k 使用前 k 位各次命中时的准确率之和除以全部不同目标文件数。Top-k 表示前 k 位至少命中一个目标的报告比例。",
                  "- 结果反映本地适配和模型配置。GHRB 曾用于本项目的系数研究，且报告来自后续采集的页面，不宜作为完全未见的盲测集。",
                  "", "[汇总与不同分母](comparison.csv) · [逐条结果与失败原因](per_case.csv) · [分项目结果](by_project.csv) · [完整数据](report.json)",
                  "", f'样本清单 SHA-256 为 `{report["selection_sha256"]}`。', ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--partial", action="store_true", help="Write a progress snapshot in a separate directory")
    args = parser.parse_args()
    print(generate(args.run, partial=args.partial))
