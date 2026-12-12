"""Freeze AB and Max-C head10; evaluate bounded C using archived logits only."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/analysis"),
               str(ROOT / "scripts/experiments")]
from bug_localization.bounded_c import score_components, stable_order
from bug_localization.coefficient_search import METRICS, metric
from bug_localization.snapshot import sha256_file
from audit_bench4bl_coefficients import metrics as independent_metrics
from evaluate_bench4bl_coefficients import statistics, summary
from bounded_c_inputs import modern_sources, read_modern, legacy_rows

CLIP_GRID = [2., 3., 4., 6., 8., 10., 12., 16., 24., 32.]
ETA_GRID = [.1, .2, .25, .3, .35, .4, .45, .5, .6]
FIXED_METHODS = {
    "raw": ("raw", None),
    "common_affine": ("common_affine", None),
    "minmax_fixed": ("minmax", .4),
    "clip8": ("centered_clip", 8.),
    "tanh8": ("centered_tanh", 8.),
}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def replay(row, spec, drop=None, scale=1.):
    if row["status"] != "ok":
        return [], np.empty((0, 3)), np.zeros(len(METRICS))
    z, u, p = [np.asarray(row[k], dtype=float) for k in ("z", "u", "p")]
    components = score_components(z * scale, u * scale, p, *spec)
    if drop is not None:
        components[:, drop] = 0.
    scores = components.sum(axis=1)
    if not np.isfinite(components).all():
        raise ValueError("Nonfinite score contribution")
    if spec[0] != "raw" and (components.min() < -1e-12 or scores.max() > 1 + 1e-12):
        raise ValueError("Bounded score outside [0,1]")
    permutation = stable_order(z * scale, u * scale, p, *spec, drop=drop)
    base = row["base"]
    order = [base[i] for i in permutation] + base[len(permutation):]
    if set(order[:10]) != set(base[:10]) or order[10:] != base[10:]:
        raise ValueError("Frozen head membership or tail changed")
    values = metric(order, row["gold"])
    independent = independent_metrics(order, row["gold"])
    np.testing.assert_allclose(values, [independent[k] for k in METRICS], atol=1e-12, rtol=0)
    return order, components, values


def contribution_diagnostic(components):
    if not len(components):
        return {}
    ranges = np.ptp(components, axis=0)
    x, y = np.triu_indices(len(components), 1)
    diffs = components[x] - components[y]
    model = diffs[:, 0] + diffs[:, 1]
    prior = diffs[:, 2]
    active = (np.abs(model) + np.abs(prior)) > 1e-14
    opposing = model * prior < -1e-14
    return {
        "component_ranges": ranges.tolist(),
        "range_share": (ranges / ranges.sum()).tolist() if ranges.sum() else [0., 0., 0.],
        "active_pairs": int(active.sum()),
        "prior_larger_pairs": int((active & (np.abs(prior) > np.abs(model) + 1e-14)).sum()),
        "opposing_pairs": int(opposing.sum()),
        "prior_overrules_model_pairs": int((opposing & (np.abs(prior) > np.abs(model) + 1e-14)).sum()),
        "score_min": float(components.sum(axis=1).min()),
        "score_max": float(components.sum(axis=1).max()),
    }


def summarize_diagnostics(records, method):
    ds = [r["methods"][method]["diagnostics"] for r in records if r["status"] == "ok"]
    if not ds:
        return {}
    result = {"successful_reports": len(ds),
              "median_component_ranges": np.median([d["component_ranges"] for d in ds], axis=0).tolist(),
              "median_range_share": np.median([d["range_share"] for d in ds], axis=0).tolist(),
              "observed_score_min": min(d["score_min"] for d in ds),
              "observed_score_max": max(d["score_max"] for d in ds)}
    for key in ("active_pairs", "prior_larger_pairs", "opposing_pairs", "prior_overrules_model_pairs"):
        result[key] = sum(d[key] for d in ds)
    result["prior_larger_fraction"] = result["prior_larger_pairs"] / max(1, result["active_pairs"])
    for label in ("z", "u", "p"):
        result["remove_" + label] = {
            key: sum(r["methods"][method]["ablations"][label][key] for r in records if r["status"] == "ok")
            for key in ("changed_top1", "changed_head_order")}
    return result


def select_on_development(sources, output, hashes):
    candidates = {"clip_" + str(t): ("centered_clip", t) for t in CLIP_GRID}
    candidates.update({"minmax_" + str(e): ("minmax", e) for e in ETA_GRID})
    methods = {**FIXED_METHODS, **candidates}
    results, rows_by_dataset = {}, {}
    for name in ("GHRB", "SWE"):
        source = sources[name]
        rows = [read_modern(source, r, hashes) for r in source["rows"] if r["partition"] == "development"]
        rows_by_dataset[name] = rows
        values = {key: [] for key in methods}
        agreements = {key: [] for key in methods}
        for row in rows:
            base, _, _ = replay(row, methods["raw"])
            for key, spec in methods.items():
                order, _, vector = replay(row, spec)
                values[key].append(vector)
                agreements[key].append(order[:1] == base[:1])
        results[name] = {k: summary(v, values["raw"]) | {"top1_agreement": float(np.mean(agreements[k]))}
                         for k, v in values.items()}
        print("Development replayed", name, len(rows), flush=True)

    def deltas(key):
        return {name: {m: results[name][key][m] - results[name]["raw"][m] for m in ("MAP@10", "Top1")}
                for name in results}

    eligible = [t for t in CLIP_GRID if all(
        abs(d["MAP@10"]) <= .002 + 1e-12 and abs(d["Top1"]) <= .005 + 1e-12
        for d in deltas("clip_" + str(t)).values())]
    if not eligible:
        raise ValueError("No clipping threshold meets the predeclared development preservation criterion")
    clip_t = min(eligible)
    # Match the old system's MAP, without rewarding large positive changes on one dataset.
    def preservation_objective(eta):
        ds = list(deltas("minmax_" + str(eta)).values())
        return (max(abs(d["MAP@10"]) for d in ds),
                np.mean([abs(d["MAP@10"]) for d in ds]), abs(eta - .4), eta)
    eta = min(ETA_GRID, key=preservation_objective)
    choice = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "clip_T": clip_t, "minmax_eta": eta, "eligible_clip_T": eligible,
        "clip_selection": "Smallest T with |delta MAP|<=0.002 and |delta Top1|<=0.005 on EACH source development dataset",
        "minmax_selection": "Minimize worst-source absolute MAP difference; then mean absolute MAP difference, distance to eta=.4, eta",
        "development_reports": {k: len(v) for k, v in rows_by_dataset.items()},
        "clip_development_deltas": deltas("clip_" + str(clip_t)),
        "minmax_development_deltas": deltas("minmax_" + str(eta)),
        "target_scores_or_metrics_loaded_before_freeze": False,
        "historical_not_blind": True,
    }
    save(output / "development_summary.json", results)
    with (output / "development_sensitivity.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "method", "parameter", *METRICS, "delta_MAP", "delta_Top1", "top1_agreement"])
        for dataset, method_results in results.items():
            for key, value in method_results.items():
                writer.writerow([dataset, key, methods[key][1], *[value[m] for m in METRICS],
                                 value["MAP@10"] - method_results["raw"]["MAP@10"],
                                 value["Top1"] - method_results["raw"]["Top1"], value["top1_agreement"]])
    save(output / "frozen_choice.json", choice)
    print("Frozen choice", choice, flush=True)
    return choice


def evaluate_dataset(name, rows, methods, output):
    records, values = [], {k: [] for k in methods}
    ablation_values = {k: {signal: [] for signal in ("z", "u", "p")} for k in methods}
    published_checks = 0
    for row in rows:
        baseline, _, baseline_values = replay(row, methods["raw"])
        previous = row.get("published_order")
        if previous is not None:
            if baseline != previous:
                raise ValueError("Published baseline differs: " + name + "/" + str(row["position"]))
            published_checks += 1
        record = {k: row[k] for k in ("position", "repository", "status", "gold")}
        record.update(base=row["base"], signals={k: list(row[k]) for k in ("z", "u", "p")}, methods={})
        for key, spec in methods.items():
            order, components, vector = replay(row, spec)
            if key == "common_affine" and order != baseline:
                raise ValueError("Affine control did not preserve ranking")
            np.testing.assert_array_equal(vector[[4, 5, 6, 7]], baseline_values[[4, 5, 6, 7]])
            values[key].append(vector)
            method_record = {"ranking": order, "metrics": dict(zip(METRICS, vector.tolist())),
                             "components": components.tolist(), "diagnostics": contribution_diagnostic(components),
                             "changed_top1": order[:1] != baseline[:1], "changed_head_order": order[:10] != baseline[:10],
                             "ablations": {}}
            if row["status"] == "ok" and spec[0] == "centered_clip":
                centered = [np.asarray(row[k]) - np.median(row[k]) for k in ("z", "u")]
                method_record["clipped_entries"] = int(sum((np.abs(x) > spec[1]).sum() for x in centered))
            for index, label in enumerate(("z", "u", "p")):
                ab_order, _, ab_vector = replay(row, spec, drop=index)
                ablation_values[key][label].append(ab_vector)
                method_record["ablations"][label] = {
                    "changed_top1": int(ab_order[:1] != order[:1]),
                    "changed_head_order": int(ab_order[:10] != order[:10]),
                    "metrics": dict(zip(METRICS, ab_vector.tolist())),
                }
            record["methods"][key] = method_record
        records.append(record)
    arrays = {k: np.asarray(v) for k, v in values.items()}
    summaries = {k: summary(v, arrays["raw"]) for k, v in arrays.items()}
    for key in summaries:
        summaries[key].update({
            "delta_MAP": summaries[key]["MAP@10"] - summaries["raw"]["MAP@10"],
            "delta_Top1": summaries[key]["Top1"] - summaries["raw"]["Top1"],
            "changed_top1": sum(r["methods"][key]["changed_top1"] for r in records),
            "changed_head_order": sum(r["methods"][key]["changed_head_order"] for r in records),
            "clipped_entries": sum(r["methods"][key].get("clipped_entries", 0) for r in records),
            "clipped_reports": sum(r["methods"][key].get("clipped_entries", 0) > 0 for r in records),
            "ablations": {label: summary(v, arrays[key]) for label, v in ablation_values[key].items()},
        })
    repositories = [r["repository"] for r in rows]
    stats = {k: statistics(v[:, 0] - arrays["raw"][:, 0], repositories)
             for k, v in arrays.items() if k not in ("raw", "common_affine")}
    per_project = {project: {k: summary(v[np.array(repositories) == project],
                                      arrays["raw"][np.array(repositories) == project])
                             for k, v in arrays.items()} for project in sorted(set(repositories))}
    diagnostics = {k: summarize_diagnostics(records, k) for k in methods}
    save(output / (name + "_per_report.json"), records)
    save(output / (name + "_per_project.json"), per_project)
    print(name, {k: {m: value[m] for m in ("MAP@10", "Top1", "changed_top1", "changed_head_order")}
                 for k, value in summaries.items()}, flush=True)
    return summaries, stats, diagnostics, published_checks


def stress(rows, methods):
    result = {}
    for key in ("raw", "clip_selected", "minmax_selected"):
        table = []
        for scale in (1., 2., 4., 16., 100., 1e6):
            diagnostics, changed_top1, changed_order = [], 0, 0
            for row in rows:
                if row["status"] != "ok":
                    continue
                order, components, _ = replay(row, methods[key], scale=scale)
                ablated, _, _ = replay(row, methods[key], drop=2, scale=scale)
                diagnostics.append(contribution_diagnostic(components))
                changed_top1 += order[:1] != ablated[:1]
                changed_order += order[:10] != ablated[:10]
            table.append({"logit_scale": scale, "reports": len(diagnostics),
                          "median_prior_range_share": float(np.median([d["range_share"][2] for d in diagnostics])),
                          "prior_changes_top1": changed_top1, "prior_changes_head_order": changed_order,
                          "interpretation": "Artificial scale stress; not a new model or an accuracy generalization claim"})
        result[key] = table
    return result


def write_report(output, choice, summaries, stats, verification):
    t = choice["clip_T"]
    lines = ["# 固定初排的 C 阶段有界化实验", "",
             "固定 α=γ=.5、β=.25、原 AB50、原 Max C 前十集合和尾部。仅用已有 logits 重放，没有新模型调用。",
             "", "## 冻结公式与选择", "",
             "原分数：`s=.75z+.25u+4p`，`p∈[0,1.5]`。",
             "中心截断：`Z=(clip(z−median(z),−T,T)+T)/(2T)`，U 同理；`P=p/1.5`。",
             "`S=[1.5T·Z + .5T·U + 6P]/(2T+6)∈[0,1]`。中心仅在当前报告的 Max C 前十内计算。",
             f"开发集冻结 T={t:g}，三项最大贡献为 {1.5*t/(2*t+6):.6f}、{.5*t/(2*t+6):.6f}、{6/(2*t+6):.6f}。",
             "两信号均未截断时，S 等于原分数加报告内常数、再除以正数，因此保留次序。截断时可能改变次序和指标。",
             "", "逐项 min-max：Z/U 分别在 Max C 前十归一化，常数信号设0；`S=(1−η)(.75Z+.25U)+ηP`。",
             f"开发集冻结 η={choice['minmax_eta']:g}；固定 η=.4 另列为对照。",
             "共同仿射对照仅把原加权项平移、共同缩放到有界范围；它保留原相对贡献，不能解决量纲压制。",
             "tanh8 用 `(1+tanh((x−median(x))/8))/2` 平滑替代截断，使用相同权重。",
             "", "选择仅使用 GHRB56 与 SWE221 原开发报告。clip 取各开发集 |ΔMAP|≤.002 且 |ΔTop1|≤.005 的最小 T；min-max 最小化两个开发集最坏 |ΔMAP|。",
             "选择写入 frozen_choice.json 后才读取保留集评分。该规则追求对原指标扰动小，不是最大化测试成绩。",
             "", "## 结果", "",
             "| 范围 | 方法 | n | MAP@10 | ΔMAP | Top1 | ΔTop1百分点 | 首位纠正/破坏 | 首位改变/全前十改变 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset, methods in summaries.items():
        for key, value in methods.items():
            lines.append(f"| {dataset} | {key} | {value['n']} | {value['MAP@10']:.6f} | {value['delta_MAP']:+.6f} | {value['Top1']:.2%} | {100*value['delta_Top1']:+.3f} | {value['corrected_top1']}/{value['broken_top1']} | {value['changed_top1']}/{value['changed_head_order']} |")
    lines += ["", "Top10、Recall@10、Top50、Recall@50 全部逐例保持；前十内部排序指标 MAP、MRR、Top1、Top5 可变。",
              "", "## 主对比：开发集冻结的中心截断", "",
              "| 范围 | ΔMAP | 项目整体bootstrap 95%区间 | 项目符号置换p | 四个保留集Holm p |",
              "|---|---:|---|---:|---:|"]
    for dataset, ds in stats.items():
        value = ds["clip_selected"]
        lo, hi = value["ci95_project_cluster_bootstrap"]
        lines.append(f"| {dataset} | {summaries[dataset]['clip_selected']['delta_MAP']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {value['primary_project_sign_p']:.6f} | {value.get('holm_four_holdouts', '历史描述性')} |")
    lines += ["", "区间跨零不证明等效或非劣；开发选择容差不是统计非劣界。历史SWE500与SWE保留集重叠，不合并样本量。",
              "", "## 贡献与适用边界", "",
              "有界只限制最大影响，不能保证每项一定改变排名；常数信号、相关信号、较大的其他分差仍可使其无实际作用。",
              "`diagnostics.json` 记录候选内分差范围、4p相对模型分差、冲突对与移除z/u/p的排名变化；各方法汇总也保存移除信号后的指标。",
              "`scale_stress.json` 在冻结前十内人为放大logit至百万倍，检查先验是否被尺度淹没；仅是尺度压力诊断，不是新模型性能。",
              "截断/tanh使用固定T，不对任意尺度缩放不变；min-max具有独立正仿射不变性，但会放大微弱噪声或受极值影响。",
              "三种模型分数变换都在原Max C筛出的前十内使用。本实验不解决该前十集合的召回问题，也不把新分数与尾部原始logit直接比较。",
              "全部保留原始标签与失败，保留集历史成绩已有观察，本次是固定划分复验而非全新盲测。旧SWE500结构版本与AST v2分别列出。",
              "", "## 核验", "", json.dumps(verification, ensure_ascii=False, indent=2), "",
              "复现：`.venv/bin/python scripts/analysis/experiment_bounded_c.py --output results/bounded_c/<new-run>`。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), ROOT / "src/bug_localization/bounded_c.py",
             ROOT / "scripts/analysis/bounded_c_inputs.py", ROOT / "src/bug_localization/coefficient_search.py",
             ROOT / "scripts/analysis/audit_bench4bl_coefficients.py",
             ROOT / "scripts/analysis/evaluate_bench4bl_coefficients.py"]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    protocol = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "Only C fusion on fixed AB50 and Max-C head10; historical archived-score replay",
        "AB_coefficients": [.5, .5], "beta": .25, "prior_bound": [0, 1.5],
        "clip_grid": CLIP_GRID, "minmax_eta_grid": ETA_GRID, "fixed_methods": FIXED_METHODS,
        "clip_selection": "Smallest T with absolute MAP difference<=.002 AND absolute Top1 difference<=.005 on each source development dataset; abort if none",
        "minmax_selection": "Minimize maximum absolute source MAP difference, then mean, distance to .4, eta",
        "normalization_domain": "Original Max-C top10, not full A/B union",
        "numerical_ties": "Rank via equivalent unnormalized residual terms to preserve exact ties; bounded components used for diagnostics",
        "revision": "v2 fixes float normalization splitting ties in signal ablations; candidate grids and selection rule unchanged from v1",
        "selection_datasets": ["GHRB development56", "SWE development221"],
        "validation_datasets": ["GHRB78", "SWE279", "Bench4BL251", "BeetleBox245"],
        "descriptive_replay": "Legacy SWE500 overlaps modern SWE; never aggregate as independent observations",
        "primary_comparison": "clip_selected minus raw; Holm across four holdouts",
        "secondary_comparisons": "All other frozen bounded transforms; Holm across 20 holdout MAP comparisons",
        "statistics": "5000 project cluster bootstrap; project sign permutation; no equivalence claim from nonsignificance",
        "all_labels_and_failures_retained": True, "new_model_calls": 0, "sources_sha256": hashes.copy(),
    }
    save(output / "protocol.json", protocol)
    sources = modern_sources()
    choice = select_on_development(sources, output, hashes)
    frozen_sha = sha256_file(output / "frozen_choice.json")
    methods = FIXED_METHODS | {"clip_selected": ("centered_clip", choice["clip_T"]),
                               "minmax_selected": ("minmax", choice["minmax_eta"])}
    summaries, stats, diagnostics, stress_rows = {}, {}, {}, []
    checked = 0
    for name, source in sources.items():
        rows = [read_modern(source, r, hashes) for r in source["rows"]
                if r["partition"] == source["holdout_partition"]]
        summaries[name], stats[name], diagnostics[name], count = evaluate_dataset(name, rows, methods, output)
        checked += count
        stress_rows.extend(rows)
    save(output / "scale_stress.json", stress(stress_rows, methods))
    legacy = legacy_rows(hashes)
    name = "SWE500_legacy"
    summaries[name], stats[name], diagnostics[name], count = evaluate_dataset(name, legacy, methods, output)
    checked += count
    for pairs, field in (
        ([stats[d]["clip_selected"] for d in sources], "holm_four_holdouts"),
        ([v for d in sources for v in stats[d].values()], "holm_all_twenty_holdout_comparisons"),
    ):
        ordered = sorted(pairs, key=lambda v: v["primary_project_sign_p"])
        previous = 0.
        for i, value in enumerate(ordered):
            previous = max(previous, min(1., (len(ordered) - i) * value["primary_project_sign_p"]))
            value[field] = previous
    save(output / "summary.json", summaries)
    save(output / "statistics.json", stats)
    save(output / "diagnostics.json", diagnostics)
    save(output / "sources_sha256.json", hashes)
    if sha256_file(output / "frozen_choice.json") != frozen_sha:
        raise ValueError("Frozen choice changed")
    if any(sha256_file(ROOT / path) != digest for path, digest in hashes.items()):
        raise ValueError("Source changed during replay")
    verification = {
        "status": "passed", "source_files_checked": len(hashes), "published_baseline_rankings_reproduced": checked,
        "holdout_reports": len(stress_rows), "legacy_reports": len(legacy),
        "holdout_failures": sum(r["status"] != "ok" for r in stress_rows),
        "legacy_failures": sum(r["status"] != "ok" for r in legacy),
        "frozen_choice_sha256": frozen_sha, "common_affine_identical_rankings": True,
        "fixed_head_and_tail_all_methods": True, "independent_metrics_all_methods_and_ablations": True,
        "bounded_scores_in_unit_interval": True, "all_source_hashes_unchanged": True,
        "new_model_calls": 0, "production_baseline_changed": False,
    }
    save(output / "verification.json", verification)
    write_report(output, choice, summaries, stats, verification)
    print("Verified", verification, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output.resolve())
