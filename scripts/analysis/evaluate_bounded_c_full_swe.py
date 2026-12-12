"""Evaluate the frozen full SWE2294 C comparison only after every score exists."""
import argparse
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/analysis"), str(ROOT / "scripts/experiments")]
from bug_localization.bounded_c import score_components, stable_order
from bug_localization.coefficient_search import METRICS, metric
from bug_localization.snapshot import sha256_file
from audit_bounded_c import scalar_order, metrics as independent_metrics
from evaluate_bench4bl_coefficients import statistics

METHODS = {"raw": ("raw", None), "clip12": ("centered_clip", 12.), "minmax_eta05": ("minmax", .5)}
IDENTITY = ("position", "dataset_row", "repository", "issue_id", "before_fix_sha")
MINMAX_NUMERICS = {
    "rule": "Exact rational expanded score A*z+B*u+C*p, omitting report-common constants; stable original Max-C order for exact ties",
    "reason": "Report 1431 drop-prior candidates 7 and 9 both equal 21/260 mathematically, but float component sums differ by about 1.39e-17",
    "scope": "Analysis only, all minmax full and ablated rankings; frozen inference code, parameters, and model scores unchanged",
    "near_tie_tolerance": None,
}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def checked(path, expected, hashes):
    path = Path(path).resolve()
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError("Immutable input changed: " + str(path))
    hashes[str(path)] = actual
    return read(path)


def load_frozen_cohort(output, protocol, hashes):
    """Bind copied selection and prepared index to preparation's frozen ledger."""
    manifest_path = output / protocol["sources_manifest"]
    manifest = checked(manifest_path, protocol["sources_manifest_sha256"], hashes)
    source_selection = ROOT / protocol["config"]["selection"]
    source_key = str(source_selection.relative_to(ROOT))
    if source_key not in manifest:
        raise ValueError("Original selection is absent from the frozen source manifest")
    authoritative = checked(source_selection, manifest[source_key], hashes)
    copied_path = output / "selection.json"
    copied = read(copied_path)
    if copied != authoritative:
        raise ValueError("Copied selection differs from the frozen original selection")
    hashes[str(copied_path.resolve())] = sha256_file(copied_path)
    index = checked(output / "prepared_index.json", protocol["prepared_index_sha256"], hashes)
    if not isinstance(authoritative, dict) or "samples" not in authoritative or "development_rows" not in authoritative:
        raise ValueError("Original SWE selection must define samples and development_rows")
    all_rows = {r["dataset_row"] for r in authoritative["samples"]}
    development = authoritative["development_rows"]
    if len(development) != 500 or len(set(development)) != 500 or not set(development) <= all_rows:
        raise ValueError("Original development500 identity set changed")
    return authoritative, index


def verify_scoring_provenance(output, protocol, row, prepared_sha, hashes, cache):
    """Authenticate records imported unchanged from a parallel scoring stage."""
    bridge_keys = {"scoring_result_file", "scoring_result_sha256", "scoring_protocol_sha256"}
    present = bridge_keys & row.keys()
    planned_gpu = protocol["config"]["physical_gpu"]
    if not present:
        if row.get("physical_gpu") != planned_gpu:
            raise ValueError("Direct scoring record changed the planned physical GPU")
        return {"execution": "direct", "planned_physical_gpu": planned_gpu, "actual_physical_gpu": planned_gpu}
    if present != bridge_keys:
        raise ValueError("Incomplete scoring-stage provenance")
    expected_file = f"scoring_stage/scored/{row['position']:04d}.json"
    if row["scoring_result_file"] != expected_file:
        raise ValueError("Scoring-stage result path does not match report position")
    stage = output / "scoring_stage"
    stage_protocol_sha = row["scoring_protocol_sha256"]
    if stage_protocol_sha not in cache:
        stage_protocol = checked(stage / "protocol.json", stage_protocol_sha, hashes)
        stage_config = stage_protocol["config"]
        if ({key: value for key, value in stage_config.items() if key != "physical_gpu"}
                != {key: value for key, value in protocol["config"].items() if key != "physical_gpu"}):
            raise ValueError("Scoring-stage scientific/model configuration differs: config")
        actual_gpu = stage_config["physical_gpu"]
        override = stage_protocol.get("execution_gpu_override")
        if actual_gpu != planned_gpu and override is None:
            raise ValueError("Scoring-stage physical GPU override lacks a declaration")
        if override is not None:
            if (override.get("planned_physical_gpu") != planned_gpu or override.get("actual_physical_gpu") != actual_gpu
                    or not isinstance(override.get("reason"), str) or not override["reason"].strip()):
                raise ValueError("Scoring-stage physical GPU override declaration is invalid")
            execution_path = stage / "execution.json"
            execution = checked(execution_path, sha256_file(execution_path), hashes)
            if execution.get("execution_gpu_override") != override or execution["scoring_protocol_sha256"] != stage_protocol_sha:
                raise ValueError("Scoring-stage execution/GPU declarations differ")
        for key in ("max_config", "joint_config", "model_identity"):
            if stage_protocol[key] != protocol[key]:
                raise ValueError("Scoring-stage scientific/model configuration differs: " + key)
        stage_index = checked(stage / "prepared_index.json", stage_protocol["prepared_index_sha256"], hashes)
        if not isinstance(stage_index, list) or len({entry["position"] for entry in stage_index}) != len(stage_index):
            raise ValueError("Invalid independent scoring-stage prepared index")
        checked(stage / stage_protocol["sources_manifest"], stage_protocol["sources_manifest_sha256"], hashes)
        model_path = stage / "model_identity.json"
        model = checked(model_path, sha256_file(model_path), hashes)
        if model["identity"] != protocol["model_identity"] or model["physical_gpu"] != actual_gpu:
            raise ValueError("Scoring-stage actual model identity differs")
        cache[stage_protocol_sha] = {"protocol": stage_protocol,
                                    "index": {entry["position"]: entry for entry in stage_index}}
    verified_stage = cache[stage_protocol_sha]
    actual_gpu = verified_stage["protocol"]["config"]["physical_gpu"]
    if row.get("physical_gpu") != actual_gpu:
        raise ValueError("Scoring-stage record physical GPU differs from actual execution")
    entry = verified_stage["index"][row["position"]]
    if entry["sha256"] != prepared_sha:
        raise ValueError("Scoring stage used a different prepared input")
    checked(stage / entry["path"], prepared_sha, hashes)
    original_path = output / expected_file
    original = checked(original_path, row["scoring_result_sha256"], hashes)
    sidecar = original_path.with_suffix(".sha256")
    if sidecar.read_text().strip() != row["scoring_result_sha256"]:
        raise ValueError("Original scoring-stage sidecar differs from imported digest")
    hashes[str(sidecar.resolve())] = sha256_file(sidecar)
    if bridge_keys & original.keys():
        raise ValueError("Scoring-stage originals cannot themselves be bridged records")
    if original["protocol_sha256"] != stage_protocol_sha or original["prepared_sha256"] != prepared_sha:
        raise ValueError("Original inference record is not bound to its stage protocol/input")
    metadata = bridge_keys | {"protocol_sha256"}
    copied_values = {key: value for key, value in row.items() if key not in metadata}
    original_values = {key: value for key, value in original.items() if key not in metadata}
    if copied_values != original_values:
        raise ValueError("Imported inference values differ from original scoring-stage result")
    return {"execution": "bridged", "scoring_result_file": expected_file,
            "scoring_result_sha256": row["scoring_result_sha256"], "scoring_protocol_sha256": stage_protocol_sha,
            "planned_physical_gpu": planned_gpu, "actual_physical_gpu": actual_gpu,
            "execution_gpu_override": verified_stage["protocol"].get("execution_gpu_override")}


def _score(value):
    score = float(value["score"] if isinstance(value, dict) else value)
    if not math.isfinite(score):
        raise ValueError("Nonfinite archived or fresh score")
    return score


def verify_scored_inputs(prepared, scored):
    """Verify full selected-chunk Max and head joint values when recorded.

    Legacy development records can carry only audited head signals; these are
    still compared to the prepared checkpoint and original published ranking.
    Newly inferred records must retain complete chunk and joint score maps.
    """
    if prepared["status"] != scored["status"] or prepared["gold"] != scored["gold"]:
        raise ValueError("Scoring changed dependency status or labels")
    if scored["status"] != "ok":
        if any(scored[k] for k in ("ab_order", "base", "z", "u", "p")):
            raise ValueError("Failed report has nonempty ranking/signals")
        return {"max_reconstructed": False, "joint_reconstructed": False, "prior_reconstructed": False}
    ab, base = scored["ab_order"], scored["base"]
    if (not ab or len(ab) > 50 or len(ab) != len(set(ab)) or len(base) != len(set(base))
            or set(ab) != set(base)):
        raise ValueError("Invalid AB/Max candidate inventory")
    if prepared.get("ab_order", ab) != ab:
        raise ValueError("Frozen AB order changed")
    if any(len(scored[k]) != min(10, len(base)) for k in ("z", "u", "p")):
        raise ValueError("Head signals do not align with Max-C head")
    audit = {"max_reconstructed": False, "joint_reconstructed": False, "prior_reconstructed": False}
    if prepared.get("mode") == "legacy_cached":
        for key in ("base", "z", "u", "p"):
            if prepared["cached_result"][key] != scored[key]:
                raise ValueError("Audited development cached signals changed: " + key)
    ids = prepared.get("selected_ids", prepared.get("chunk_ids"))
    chunks = scored.get("chunk_scores")
    if ids is not None and chunks is not None:
        expected_ids = {cid for path in ab for cid in ids[path]}
        if set(chunks) != expected_ids or any(not ids[path] or len(ids[path]) > 3 for path in ab):
            raise ValueError("Scored chunk inventory changed")
        values = {cid: _score(value) for cid, value in chunks.items()}
        maxima = {path: max(values[cid] for cid in ids[path]) for path in ab}
        if sorted(ab, key=lambda path: -maxima[path]) != base:
            raise ValueError("Independent Max-C reconstruction differs")
        if [maxima[path] for path in base[:10]] != scored["z"]:
            raise ValueError("Saved z does not equal selected-chunk maximum")
        cached = prepared.get("cached_chunk_scores", prepared.get("cached_max", {}))
        for cid, value in cached.items():
            if cid in values and values[cid] != _score(value):
                raise ValueError("Cached chunk score was altered")
        if (scored["score_counts"]["reused_max"] != len(cached)
                or scored["score_counts"]["fresh_max"] != len(expected_ids) - len(cached)):
            raise ValueError("Max inference/reuse counts differ from input inventory")
        audit["max_reconstructed"] = True
    joint = scored.get("joint_scores")
    if joint is not None:
        if set(joint) != set(base[:10]):
            raise ValueError("Joint inventory is not exactly Max-C head10")
        if [_score(joint[path]) for path in base[:10]] != scored["u"]:
            raise ValueError("Saved u differs from frozen joint scores")
        cached_joint = prepared.get("cached_joint_scores", prepared.get("cached_joint", {}))
        for path, value in cached_joint.items():
            if path in joint and _score(joint[path]) != _score(value):
                raise ValueError("Cached joint score was altered")
        reused_joint = len(set(cached_joint) & set(joint))
        if (scored["score_counts"]["reused_joint"] != reused_joint
                or scored["score_counts"]["fresh_joint"] != len(joint) - reused_joint):
            raise ValueError("Joint inference/reuse counts differ from input inventory")
        documents = prepared.get("documents")
        if documents is not None:
            grouped = defaultdict(list)
            for document in documents:
                if document["file_path"] in set(base[:10]):
                    grouped[document["file_path"]].append(document)
            expected_hashes = {}
            for path, docs in grouped.items():
                docs = sorted(docs, key=lambda value: value["chunk_id"])
                packet = {"file_path": path, "chunk_ids": [d["chunk_id"] for d in docs],
                    "document": "File: " + path + "\n\n" + "\n\n".join(
                        f"[Code fragment {i}]\n{doc['embedding_text']}" for i, doc in enumerate(docs, 1))}
                expected_hashes[path] = hashlib.sha256(json.dumps(
                    {"query": prepared["query"], "packet": packet}, sort_keys=True).encode()).hexdigest()
            if scored.get("joint_packets_sha256") != expected_hashes:
                raise ValueError("Joint query/packet input binding differs")
        audit["joint_reconstructed"] = True
    prior = prepared.get("prior")
    if prior is not None:
        if [prior[path] for path in base[:10]] != scored["p"]:
            raise ValueError("Saved prior changed after preparation")
        audit["prior_reconstructed"] = True
    for key in ("base", "z", "u", "p"):
        if key in prepared and prepared[key] is not None and prepared[key] != scored[key]:
            raise ValueError("Prepared cached signals changed: " + key)
    if scored["partition"] == "remaining1794" and not all(audit.values()):
        raise ValueError("New inference requires reconstructable selected chunks, joint scores, and prior")
    return audit


def contribution(components):
    if not len(components):
        return {}
    ranges = np.ptp(components, axis=0)
    x, y = np.triu_indices(len(components), 1)
    differences = components[x] - components[y]
    model = differences[:, 0] + differences[:, 1]
    prior = differences[:, 2]
    opposing = model * prior < -1e-14
    larger = np.abs(prior) > np.abs(model) + 1e-14
    active = np.abs(model) + np.abs(prior) > 1e-14
    return {"component_ranges": ranges.tolist(),
        "range_share": (ranges / ranges.sum()).tolist() if ranges.sum() else [0., 0., 0.],
        "active_pairs": int(active.sum()), "prior_larger_pairs": int((active & larger).sum()),
        "opposing_pairs": int(opposing.sum()), "prior_overrules_model_pairs": int((opposing & larger).sum()),
        "score_min": float(components.sum(axis=1).min()), "score_max": float(components.sum(axis=1).max())}


def exact_minmax_scores(z, u, p, eta, drop=None):
    """Expand the normalized equation into exact original-signal coefficients.

    The audit uses explicit rational min-max values. This implementation instead
    removes their common offsets and sorts A*z+B*u+C*p. It has no near-tie
    tolerance, and represents each supplied binary float exactly.
    """
    signals = [[Fraction(float(value)) for value in values] for values in (z, u, p)]
    if not signals[0]:
        return []
    eta = Fraction(float(eta))
    spans = [max(values) - min(values) for values in signals[:2]]
    weights = [(1 - eta) * Fraction(3, 4) / spans[0] if spans[0] else Fraction(0),
               (1 - eta) * Fraction(1, 4) / spans[1] if spans[1] else Fraction(0),
               eta / Fraction(3, 2)]
    if drop is not None:
        weights[drop] = Fraction(0)
    return [sum(weight * value for weight, value in zip(weights, values)) for values in zip(*signals)]


def exact_minmax_order(z, u, p, eta, drop=None):
    scores = exact_minmax_scores(z, u, p, eta, drop)
    return np.asarray(sorted(range(len(scores)), key=lambda index: -scores[index]), dtype=int)


def minmax_float_difference(row, eta, order, drop=None):
    original = stable_order(row["z"], row["u"], row["p"], "minmax", eta, drop=drop)
    original_order = [row["base"][i] for i in original] + row["base"][len(original):]
    changed = original_order != order
    result = {"changed_from_float_sort": changed}
    if changed:
        scores = exact_minmax_scores(row["z"], row["u"], row["p"], eta, drop)
        final_indices = [row["base"].index(path) for path in order[:len(scores)]]
        old_positions = {int(index): rank for rank, index in enumerate(original)}
        exact_ties = nonzero = 0
        for rank, left in enumerate(final_indices):
            for right in final_indices[rank + 1:]:
                if old_positions[left] > old_positions[right]:
                    exact_ties += scores[left] == scores[right]
                    nonzero += scores[left] != scores[right]
        result.update(original_float_head=original_order[:10], exact_head=order[:10],
                      exact_tie_pairs_restored=exact_ties, nonzero_exact_order_corrections=nonzero)
    return result


def evaluated_method(row, spec, drop=None):
    base, z, u, p = [row[k] for k in ("base", "z", "u", "p")]
    if row["status"] != "ok":
        return [], np.empty((0, 3)), dict(zip(METRICS, np.zeros(len(METRICS)).tolist()))
    components = score_components(z, u, p, *spec)
    if drop is not None:
        components[:, drop] = 0.
    if not np.isfinite(components).all():
        raise ValueError("Nonfinite score components")
    if spec[0] != "raw" and ((components < -1e-12).any() or (components.sum(axis=1) > 1 + 1e-12).any()):
        raise ValueError("Bounded method escaped [0,1]")
    permutation = (exact_minmax_order(z, u, p, spec[1], drop=drop) if spec[0] == "minmax"
                   else stable_order(z, u, p, *spec, drop=drop))
    order = [base[i] for i in permutation] + base[len(permutation):]
    independent_row = row | {"signals": {key: row[key] for key in ("z", "u", "p")}}
    if order != scalar_order(independent_row, *spec, drop=drop):
        raise ValueError("Independent scalar ranking differs: " + str(row["position"]) + "/" + str(spec))
    if set(order[:10]) != set(base[:10]) or order[10:] != base[10:]:
        raise ValueError("C transformed head membership or tail")
    values = metric(order, row["gold"])
    verified = independent_metrics(order, row["gold"])
    np.testing.assert_allclose(values, [verified[key] for key in METRICS], atol=1e-12, rtol=0)
    return order, components, verified


def summary(rows, method):
    raw = [r["methods"]["raw"] for r in rows]
    values = [r["methods"][method] for r in rows]
    result = {"n": len(rows), "successes": sum(r["status"] == "ok" for r in rows),
              "failures": sum(r["status"] != "ok" for r in rows)}
    result.update({key: float(np.mean([v["metrics"][key] for v in values])) for key in METRICS})
    for key in METRICS:
        result["delta_" + key] = float(np.mean([v["metrics"][key] - b["metrics"][key]
                                               for v, b in zip(values, raw)]))
    result.update(corrected_top1=sum(v["metrics"]["Top1"] > b["metrics"]["Top1"] for v, b in zip(values, raw)),
        broken_top1=sum(v["metrics"]["Top1"] < b["metrics"]["Top1"] for v, b in zip(values, raw)),
        changed_top1=sum(v["ranking"][:1] != b["ranking"][:1] for v, b in zip(values, raw)),
        changed_head_order=sum(v["ranking"][:10] != b["ranking"][:10] for v, b in zip(values, raw)),
        AP_wins=sum(v["metrics"]["MAP@10"] > b["metrics"]["MAP@10"] + 1e-12 for v, b in zip(values, raw)),
        AP_losses=sum(v["metrics"]["MAP@10"] < b["metrics"]["MAP@10"] - 1e-12 for v, b in zip(values, raw)))
    if method in METHODS:
        result.update(clipped_entries=sum(v.get("clipped_entries", 0) for v in values),
            clipped_reports=sum(v.get("clipped_entries", 0) > 0 for v in values),
            remove_prior_changes_top1=sum(v["remove_prior"]["changed_top1"] for v in values),
            remove_prior_changes_head_order=sum(v["remove_prior"]["changed_head_order"] for v in values),
            remove_prior_MAP=float(np.mean([v["remove_prior"]["metrics"]["MAP@10"] for v in values])))
    return result


def aggregate_diagnostics(rows, method):
    values = [r["methods"][method]["diagnostics"] for r in rows if r["status"] == "ok"]
    if not values:
        return {}
    result = {"successful_reports": len(values),
        "median_component_ranges": np.median([v["component_ranges"] for v in values], axis=0).tolist(),
        "median_range_share": np.median([v["range_share"] for v in values], axis=0).tolist(),
        "observed_score_min": min(v["score_min"] for v in values),
        "observed_score_max": max(v["score_max"] for v in values)}
    for key in ("active_pairs", "prior_larger_pairs", "opposing_pairs", "prior_overrules_model_pairs"):
        result[key] = sum(v[key] for v in values)
    result["prior_larger_fraction"] = result["prior_larger_pairs"] / max(1, result["active_pairs"])
    result["prior_overrules_conflict_fraction"] = result["prior_overrules_model_pairs"] / max(1, result["opposing_pairs"])
    return result


def write_report(output, summaries, stats, verification):
    lines = ["# SWE2294：固定 C 参数的有界化验证", "",
        "固定原 ab_structure_v1 初排、混合选块、Max C 前十及尾部。对照为原 `.75z+.25u+4p`；主方案为已经冻结的 T=12 中心截断，次要方案为已经冻结的 η=.5 逐信号 min-max。没有使用本批结果重新选择参数。", "",
        "中心截断：`Z=(clip(z−median(z),−12,12)+12)/24`，U 同理，`P=p/1.5`；`S=.6Z+.2U+.2P∈[0,1]`。未触发截断时数学上与原融合保序。", "",
        "min-max 在本分析层使用精确有理数展开排序：`A·z+B·u+C·p`，省略报告内公共常数。1431号报告移除先验时，两候选理论分数均为21/260，浮点分项求和却相差约1.39×10⁻¹⁷；因此对完整min-max及其消融统一采用精确排序，严格同分才保留原Max次序，不设置任意近分容差。浮点贡献仍用于显示值域，原实现差异逐条保存；模型评分、冻结推理代码和参数均不变。", "",
        "主验证范围为此前开发500之外的 remaining1794；all2294 与 development500 单独描述，三者存在包含关系，不能视作三批独立实验。已有历史记录使其不属于全新盲测。", "",
        "| 范围 | 方法 | 报告 | MAP@10 | ΔMAP | Top1 | Top10 | 首位纠正/破坏 | 前十排序改变 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cohort, methods in summaries.items():
        for method, values in methods.items():
            lines.append(f"| {cohort} | {method} | {values['n']} | {values['MAP@10']:.6f} | {values['delta_MAP@10']:+.6f} | {values['Top1']:.2%} | {values['Top10']:.2%} | {values['corrected_top1']}/{values['broken_top1']} | {values['changed_head_order']} |")
    lines += ["", "## 主比较与不确定性", "",
        "| 范围 | 对比 | ΔMAP | 项目整体bootstrap 95%区间 | 项目符号置换p |", "|---|---|---:|---|---:|"]
    for cohort, comparisons in stats.items():
        for name, values in comparisons.items():
            lo, hi = values["ci95_project_cluster_bootstrap"]
            lines.append(f"| {cohort} | {name} | {values['delta']:+.6f} | [{lo:+.6f},{hi:+.6f}] | {values['primary_project_sign_p']:.6f} |")
    lines += ["", "remaining1794 的 clip12−raw 是唯一主检验，minmax 为固定次要对照；另保存两项比较的保守 Holm 校正。不将开发/全量的重叠检验混入独立样本数或主显著性结论。区间跨零不证明等效或非劣；即使观察指标完全一致也不保证未来数据保持一致。", "",
        "## 分数范围与贡献", "",
        "| 范围 | clip12截断报告/条目 | 移除原4p改变首位/前十 | 移除clip12先验改变首位/前十 |", "|---|---:|---:|---:|"]
    for cohort, methods in summaries.items():
        raw, clipped = methods["raw"], methods["clip12"]
        lines.append(f"| {cohort} | {clipped['clipped_reports']}/{clipped['clipped_entries']} | {raw['remove_prior_changes_top1']}/{raw['remove_prior_changes_head_order']} | {clipped['remove_prior_changes_top1']}/{clipped['remove_prior_changes_head_order']} |")
    lines += ["", "三个加权贡献分别最多为 .6、.2、.2；这限制了最大分差，不能保证每项在每条报告中都改变排名。所有 C 对照保留同一前十集合，Top10、Recall@10、Top50、Recall@50 逐条保持。AB/Max列是阶段参照，AB与Max可以具有不同前十集合。", "",
        "## 复用、验证与限制", "",
        "开发500使用既有新AB+新C评分并逐条复现已发布原排名；其余报告按冻结策略复用已有块评分并补齐缺失块，只对Max C前十补齐联合评分。两种融合共享全部分数。该流程是增量执行，不是全量重新推理的耗时评测；BF16不同批次可能有数值差异，不能把缓存拼接声称为与整批重算逐位相同。", ""]
    if verification.get("execution_provenance", {}).get("bridged_reports", 0):
        lines += ["补算与准备阶段的来源复核并行执行；来源复核完成后导入独立评分目录的真实结果。评估逐例核验原结果、原评分协议和输入哈希，确认科学配置与模型一致，并确认除协议绑定元数据外所有评分字段完全相同。原推理记录保留，可独立追溯。", ""]
    provenance = verification.get("execution_provenance", {})
    if provenance.get("gpu_override_reports", 0):
        lines += [f"计划使用物理 GPU{provenance['planned_physical_gpu']}，实际评分使用物理 GPU {provenance['actual_physical_gpus']}。设备调度变更及原因已记录在独立执行协议；科学参数、输入、权重、运行库、精度和模型身份保持一致。没有停止其他任务。", ""]
    lines += [
        "下列 score_counts 只统计最终评分检查点记录的复用与补算条目，不包含此前独立模型冒烟检查（smoke.json）的调用；elapsed_seconds 之和也不代表准备、冒烟和正式补算的端到端总耗时。开发500沿用已审计头部分数，其原始逐块复用量未在本次计数中重新展开。", "",
        "全部标签及既有失败保留，失败计零。来源文件哈希、准备输入与评分绑定、剩余1794的Max和joint重构、有界性、独立标量排名和独立指标都必须通过才写入完成状态。", "",
        "```json", json.dumps(verification, ensure_ascii=False, indent=2), "```", "",
        "复算：`.venv/bin/python scripts/analysis/evaluate_bounded_c_full_swe.py --output <本实验目录>`。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def evaluate(output):
    output = Path(output).resolve()
    hashes = {}
    protocol_path = output / "protocol.json"
    protocol_sha = sha256_file(protocol_path)
    protocol = checked(protocol_path, protocol_sha, hashes)
    config = protocol["config"]
    fixed = {"alpha": .5, "anchor_weight": .5, "packet_weight": .25, "prior_weight": 4.,
             "head": 10, "clip_threshold": 12., "minmax_eta": .5}
    if any(config.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Frozen full-corpus comparison coefficients changed")
    for key, expected in (("max_config", (16, 1536)), ("joint_config", (8, 4096))):
        if (protocol[key]["batch_size"], protocol[key]["max_tokens"]) != expected:
            raise ValueError("Frozen inference batching/token budget changed")
    selection, index = load_frozen_cohort(output, protocol, hashes)
    selected = selection["samples"] if isinstance(selection, dict) else selection
    if isinstance(index, dict):
        index = index.get("records", index.get("samples", index.get("prepared")))
    if len(selected) != 2294 or len(index) != 2294:
        raise ValueError("Full SWE2294 selection/preparation required before evaluation")
    if len({r["position"] for r in selected}) != 2294 or len({r["dataset_row"] for r in selected}) != 2294:
        raise ValueError("Duplicate full-cohort identities")
    indexed = {r["position"]: r for r in index}
    if len(indexed) != 2294 or set(indexed) != {r["position"] for r in selected}:
        raise ValueError("Prepared index does not match selection")
    for field in ("files_sha256", "sources_sha256", "code_sha256"):
        for name, expected in protocol.get(field, {}).items():
            path = Path(name)
            path = path if path.is_absolute() else ROOT / path
            if sha256_file(path) != expected:
                raise ValueError("Frozen source changed: " + str(path))
            hashes[str(path.resolve())] = expected
    missing = [r["position"] for r in selected if not (output / "scored" / f"{r['position']:04d}.json").exists()
               or not (output / "scored" / f"{r['position']:04d}.sha256").exists()]
    if missing:
        raise ValueError(f"Cannot publish partial evaluation: missing {len(missing)} of 2294 scores")
    dependency_files = [Path(__file__), ROOT / "src/bug_localization/bounded_c.py",
        ROOT / "src/bug_localization/coefficient_search.py", ROOT / "scripts/analysis/audit_bounded_c.py",
        ROOT / "scripts/analysis/evaluate_bench4bl_coefficients.py"]
    for path in dependency_files:
        hashes[str(path.resolve())] = sha256_file(path)
    model_path = output / "model_identity.json"
    actual_model = checked(model_path, sha256_file(model_path), hashes)
    if actual_model["identity"] != protocol["model_identity"]:
        raise ValueError("Actual scorer model identity differs from frozen protocol")
    analysis_protocol = {"created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "inference_protocol_sha256": protocol_sha, "methods": METHODS,
        "minmax_numerical_sorting": MINMAX_NUMERICS,
        "prepared_index_sha256": protocol["prepared_index_sha256"],
        "sources_manifest_sha256": protocol["sources_manifest_sha256"],
        "cohort_authority": config["selection"],
        "primary": "clip12 minus raw on remaining1794", "secondary": "minmax_eta05 minus raw on remaining1794",
        "descriptive_overlapping_cohorts": ["all2294", "development500"], "no_parameter_selection": True,
        "analysis_code_sha256": {str(path.resolve()): hashes[str(path.resolve())] for path in dependency_files},
        "source_cohort_denominators": {"all2294": 2294, "development500": 500, "remaining1794": 1794}}
    save(output / "analysis_protocol.json", analysis_protocol)
    records, changed, reconstruction, score_counts = [], [], defaultdict(int), defaultdict(int)
    stage_cache, execution_counts, execution_devices = {}, defaultdict(int), defaultdict(int)
    dev_rows = set(selection.get("development_rows", [])) if isinstance(selection, dict) else set()
    old_checks, ranking_checks, total_seconds = 0, 0, 0.
    for meta in selected:
        position = meta["position"]
        entry = indexed[position]
        relative = entry.get("path", entry.get("input_file", entry.get("prepared_file")))
        expected_sha = entry.get("sha256", entry.get("input_sha256", entry.get("prepared_sha256")))
        if relative is None or expected_sha is None:
            raise ValueError("Prepared index lacks path/checksum")
        prepared = checked(output / relative, expected_sha, hashes)
        path = output / "scored" / f"{position:04d}.json"
        checksum_path = path.with_suffix(".sha256")
        hashes[str(checksum_path)] = sha256_file(checksum_path)
        row = checked(path, checksum_path.read_text().strip(), hashes)
        if row["prepared_sha256"] != expected_sha or row["protocol_sha256"] != protocol_sha:
            raise ValueError("Scored checkpoint belongs to different preparation/protocol")
        execution = verify_scoring_provenance(output, protocol, row, expected_sha, hashes, stage_cache)
        execution_counts[execution["execution"]] += 1
        execution_devices[execution["actual_physical_gpu"]] += 1
        for key in IDENTITY:
            if row[key] != meta[key] or prepared[key] != meta[key]:
                raise ValueError("Scored report identity mismatch")
        expected_partition = "development500" if meta["dataset_row"] in dev_rows else "remaining1794"
        if meta.get("partition", expected_partition) != expected_partition:
            raise ValueError("Selection partition conflicts with original development_rows")
        if row["partition"] != expected_partition or prepared.get("partition", expected_partition) != expected_partition:
            raise ValueError("Scored checkpoint changed cohort")
        if row["status"] not in ("ok", "failed") or not row["gold"]:
            raise ValueError("Invalid status or missing gold labels")
        audit = verify_scored_inputs(prepared, row)
        for key, limit in (("chunk_scores", 1536), ("joint_scores", 4096)):
            for scored_value in row.get(key, {}).values():
                if not 0 < scored_value["input_tokens"] <= limit:
                    raise ValueError("Scored input token count outside frozen budget")
        for key, value in audit.items():
            reconstruction[key] += value
        for key in ("reused_max", "fresh_max", "reused_joint", "fresh_joint"):
            count = row["score_counts"][key]
            if type(count) is not int or count < 0:
                raise ValueError("Invalid inference count")
            score_counts[key] += count
        seconds = row["elapsed_seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid scorer elapsed seconds")
        total_seconds += seconds
        record = {key: row[key] for key in (*IDENTITY, "partition", "status", "gold", "ab_order", "base", "z", "u", "p")}
        record.update(methods={}, score_counts=row["score_counts"], prepared_sha256=expected_sha,
                      scored_sha256=hashes[str(path)], input_reconstruction=audit, execution_provenance=execution)
        for method, order in (("AB", row["ab_order"]), ("Max", row["base"])):
            values = independent_metrics(order, row["gold"])
            np.testing.assert_allclose(metric(order, row["gold"]), [values[k] for k in METRICS], atol=1e-12, rtol=0)
            record["methods"][method] = {"ranking": order, "metrics": values}
            ranking_checks += 1
        for method, spec in METHODS.items():
            order, components, values = evaluated_method(row, spec)
            ablated, _, removed_values = evaluated_method(row, spec, drop=2)
            record["methods"][method] = {"ranking": order, "metrics": values,
                "components": components.tolist(), "diagnostics": contribution(components),
                "remove_prior": {"metrics": removed_values, "changed_top1": int(ablated[:1] != order[:1]),
                                 "changed_head_order": int(ablated[:10] != order[:10])}}
            if spec[0] == "minmax":
                record["methods"][method]["float_sort_difference"] = minmax_float_difference(row, spec[1], order)
                record["methods"][method]["remove_prior"]["float_sort_difference"] = minmax_float_difference(
                    row, spec[1], ablated, drop=2)
            if method == "clip12" and row["status"] == "ok":
                record["methods"][method]["clipped_entries"] = int(sum(
                    (np.abs(np.asarray(row[key]) - np.median(row[key])) > 12).sum() for key in ("z", "u")))
            ranking_checks += 2
        original = record["methods"]["raw"]
        if expected_partition == "development500":
            expected_order = prepared.get("expected_raw_ranking")
            if expected_order is None or expected_order != original["ranking"]:
                raise ValueError("Original development500 ranking not exactly reproduced")
            old_checks += 1
        for method in ("clip12", "minmax_eta05"):
            current = record["methods"][method]
            for key in ("Top10", "Recall@10", "Top50", "Recall@50"):
                if current["metrics"][key] != original["metrics"][key]:
                    raise ValueError("Head-preserving transform changed coverage")
            if current["ranking"] != original["ranking"]:
                changed.append({key: record[key] for key in (*IDENTITY, "partition", "gold")} | {
                    "method": method, "raw_head": original["ranking"][:10], "new_head": current["ranking"][:10],
                    "raw_metrics": original["metrics"], "new_metrics": current["metrics"],
                    "delta_MAP": current["metrics"]["MAP@10"] - original["metrics"]["MAP@10"],
                    "clipped_entries": current.get("clipped_entries", 0)})
        records.append(record)
    cohorts = {"all2294": records, "development500": [r for r in records if r["partition"] == "development500"],
               "remaining1794": [r for r in records if r["partition"] == "remaining1794"]}
    if tuple(map(len, cohorts.values())) != (2294, 500, 1794) or old_checks != 500:
        raise ValueError("Frozen cohort denominators changed")
    all_methods = ("AB", "Max", *METHODS)
    summaries = {name: {method: summary(rows, method) for method in all_methods} for name, rows in cohorts.items()}
    stats = {}
    for name, rows in cohorts.items():
        stats[name] = {}
        for method in ("clip12", "minmax_eta05"):
            delta = [r["methods"][method]["metrics"]["MAP@10"] - r["methods"]["raw"]["metrics"]["MAP@10"] for r in rows]
            stats[name][method + "_minus_raw"] = statistics(delta, [r["repository"] for r in rows]) | {
                "role": "primary" if name == "remaining1794" and method == "clip12" else "secondary" if name == "remaining1794" else "descriptive_overlapping_cohort"}
    previous = 0.
    comparisons = sorted(stats["remaining1794"].values(), key=lambda v: v["primary_project_sign_p"])
    for i, values in enumerate(comparisons):
        previous = max(previous, min(1., (2 - i) * values["primary_project_sign_p"]))
        values["holm_two_remaining_comparisons"] = previous
    project_results = {name: {project: {method: summary([r for r in rows if r["repository"] == project], method)
        for method in all_methods} for project in sorted({r["repository"] for r in rows})} for name, rows in cohorts.items()}
    ds = {name: {method: aggregate_diagnostics(rows, method) for method in METHODS} for name, rows in cohorts.items()}
    if actual_model["physical_gpu"] not in execution_devices:
        raise ValueError("Recorded actual model device has no independently verified scoring records")
    provenance = {"direct_reports": execution_counts["direct"], "bridged_reports": execution_counts["bridged"],
        "planned_physical_gpu": config["physical_gpu"], "actual_physical_gpus": sorted(execution_devices),
        "reports_by_actual_physical_gpu": {str(gpu): count for gpu, count in sorted(execution_devices.items())},
        "gpu_override_reports": sum(count for gpu, count in execution_devices.items() if gpu != config["physical_gpu"]),
        "stage_protocols": {digest: {"prepared_index_sha256": value["protocol"]["prepared_index_sha256"],
            "sources_manifest_sha256": value["protocol"]["sources_manifest_sha256"],
            "execution_gpu_override": value["protocol"].get("execution_gpu_override")} for digest, value in stage_cache.items()},
        "bridged_values_identical_to_original_inference": True,
        "allowed_bridge_metadata": ["protocol_sha256", "scoring_result_file", "scoring_result_sha256", "scoring_protocol_sha256"]}
    numerical_differences = []
    for record in records:
        method = record["methods"]["minmax_eta05"]
        for label, values in (("full", method), ("remove_prior", method["remove_prior"])):
            diagnostic = values["float_sort_difference"]
            if diagnostic["changed_from_float_sort"]:
                numerical_differences.append({key: record[key] for key in IDENTITY} | {"variant": label, **diagnostic})
    save(output / "numerical_sorting_differences.json", numerical_differences)
    analysis_protocol["execution_provenance"] = provenance
    save(output / "analysis_protocol.json", analysis_protocol)
    for name, value in (("summary.json", summaries), ("statistics.json", stats), ("per_report.json", records),
                        ("per_project.json", project_results), ("changed_cases.json", changed), ("diagnostics.json", ds)):
        save(output / name, value)
    if any(sha256_file(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError("An input/source changed during evaluation")
    save(output / "evaluation_sources_sha256.json", hashes)
    verification = {"status": "passed", "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "reports": len(records), "cohort_denominators": {name: len(rows) for name, rows in cohorts.items()},
        "failures": {name: sum(r["status"] != "ok" for r in rows) for name, rows in cohorts.items()},
        "published_development_rankings_reproduced": old_checks, "ranking_and_metric_checks": ranking_checks,
        "source_files_checked": len(hashes), "input_reconstruction_counts": dict(reconstruction),
        "score_counts": dict(score_counts), "sum_scoring_elapsed_seconds": total_seconds,
        "score_count_scope": "Final scoring checkpoints only; excludes separate smoke model calls and preparation. Legacy cached block counts are not expanded again.",
        "protocol_sha256": protocol_sha, "no_parameter_retuning": True, "head_and_tail_unchanged": True,
        "execution_provenance": provenance,
        "minmax_numerical_sorting": MINMAX_NUMERICS,
        "minmax_float_sort_differences": {label: sum(r["variant"] == label for r in numerical_differences)
                                         for label in ("full", "remove_prior")},
        "bounded_scores_in_unit_interval": True, "original_labels_and_failures_retained": True,
        "independent_scalar_rankings_and_metrics": True, "production_baseline_changed": False}
    save(output / "verification.json", verification)
    write_report(output, summaries, stats, verification)
    print(json.dumps(verification, ensure_ascii=False, indent=2), flush=True)
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args().output)
