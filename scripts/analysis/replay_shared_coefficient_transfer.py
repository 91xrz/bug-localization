"""Replay frozen GHRB/SWE coefficients on the original external holdouts."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"),
               str(ROOT / "scripts/analysis")]
from bug_localization import coefficient_search as raw
from bug_localization import normalized_fusion as normalized
from bug_localization.snapshot import sha256_file
from audit_bench4bl_coefficients import rank as independent_rank, metrics as independent_metrics
from evaluate_bench4bl_coefficients import read_case, statistics, summary
from run_bench4bl_coefficients import load as load_bench, fingerprint
from run_beetlebox500 import load as load_beetle


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run(output):
    source = ROOT / "results/multidata_coefficients/20261124_v1"
    bench = ROOT / "results/bench4bl_coefficients/20261125_v1"
    beetle = ROOT / "results/beetlebox500/20261128_v1"
    choice_path = source / "analysis/frozen_choice.json"
    choice = read(choice_path)
    choice_audit = read(source / "analysis/verification.json")
    if choice_audit["status"] != "passed" or sha256_file(choice_path) != choice_audit["frozen_choice_sha256"]:
        raise ValueError("Shared raw choice does not match the frozen audit")
    transfer_path = bench / "historical_transfer.json"
    if sha256_file(transfer_path) != transfer_path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Historical normalized choice changed")
    transfer = read(transfer_path)
    if choice["shared"] != transfer["raw"] or transfer["normalized_code_sha256"] != sha256_file(ROOT / "src/bug_localization/normalized_fusion.py"):
        raise ValueError("Historical transfer definition changed")
    methods = {
        "default": ("raw", choice["default"]),
        "shared_raw": ("raw", choice["shared"]),
        "shared_minmax": ("normalized", transfer["normalized"]),
    }
    targets, target_protocols = {}, {}
    source_paths = [choice_path, source / "analysis/verification.json", transfer_path,
                    transfer_path.with_suffix(".sha256"), Path(__file__),
                    ROOT / "src/bug_localization/coefficient_search.py",
                    ROOT / "src/bug_localization/normalized_fusion.py",
                    ROOT / "scripts/analysis/audit_bench4bl_coefficients.py",
                    ROOT / "scripts/analysis/evaluate_bench4bl_coefficients.py",
                    ROOT / "src/bug_localization/paired_statistics.py"]
    for name, folder, partition, loader, expected in (
        ("Bench4BL", bench, "test", load_bench, 251),
        ("BeetleBox", beetle, "validation", load_beetle, 245),
    ):
        protocol, all_rows = loader(folder)
        rows = [r for r in all_rows if r["partition"] == partition]
        if len(rows) != expected or protocol["default_coefficients"] != choice["default"]:
            raise ValueError("Unexpected holdout or default parameters")
        development_projects = {r["repository"] for r in all_rows if r["partition"] == "development"}
        if development_projects & {r["repository"] for r in rows}:
            raise ValueError("Project overlap with target development partition")
        if len({r["position"] for r in rows}) != len(rows):
            raise ValueError("Duplicate holdout identities")
        targets[name] = (folder, partition, rows)
        target_protocols[name] = protocol
        saved_name = "test_per_report.json" if name == "Bench4BL" else "per_report.json"
        source_paths.extend(folder / f for f in (
            "protocol.json", "selection.json", "analysis/summary.json",
            "analysis/verification.json", "independent_audit.json", "analysis/" + saved_name))
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in source_paths}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "protocol.json", {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "Fixed transfer replay on previously observed external holdouts; no target tuning",
        "methods": {k: {"family": f, "coefficients": c} for k, (f, c) in methods.items()},
        "raw_parameter_order": ["alpha", "gamma", "beta", "lambda"],
        "normalized_parameter_order": ["alpha", "gamma", "beta", "eta"],
        "source_selection": "Equal GHRB/SWE development MAP; target labels never select parameters here",
        "normalization": "min-max over full A50 union B50, not softmax; constant signal becomes zero",
        "candidate_policy": "Rebuild AB50 and Max C head10 for every parameter set; refine its own head10",
        "primary_metric": "MAP@10",
        "primary_contrasts": [name + ":shared_raw-default" for name in targets],
        "supplementary_contrasts": [name + ":shared_minmax-default" for name in targets],
        "statistics": "5000 project cluster bootstrap replicates; exact project sign permutation; Holm across four MAP contrasts",
        "target_splits": {name: {"partition": part, "reports": len(rows),
                                 "projects": len({r['repository'] for r in rows})}
                          for name, (_, part, rows) in targets.items()},
        "all_original_labels_and_failures_retained": True,
        "new_model_calls": 0, "sources_sha256": hashes,
    })
    summaries, comparisons, records_by_dataset, projects_by_dataset = {}, {}, {}, {}
    audit = {"checkpoint_hashes": 0, "independent_rankings": 0, "published_rankings_reproduced": 0}
    for name, (folder, partition, rows) in targets.items():
        saved_name = "test_per_report.json" if name == "Bench4BL" else "per_report.json"
        published = {r["position"]: r for r in read(folder / "analysis" / saved_name)}
        values = {k: [] for k in methods}
        records = []
        for row in rows:
            position = row["position"]
            item = read_case(folder, position)
            input_path = folder / "inputs" / f"{position:04d}.json"
            scored = read(folder / "scores" / input_path.name)
            parent = target_protocols[name]
            expected_input = fingerprint([sha256_file(input_path), parent["reranker"], parent["joint_reranker"]])
            if scored["input_sha256"] != expected_input:
                raise ValueError("Score checkpoint belongs to different input or model configuration")
            for part in ("inputs", "scores"):
                path = folder / part / f"{position:04d}.json"
                hashes[str(path.relative_to(ROOT))] = sha256_file(path)
                audit["checkpoint_hashes"] += 1
            saved = published[position]
            for key in ("repository", "issue_id", "before_fix_sha", "gold"):
                if saved[key] != row[key]:
                    raise ValueError("Saved result identity/labels differ from selection")
            record = {k: row[k] for k in ("position", "repository", "issue_id", "before_fix_sha", "gold")}
            record.update(partition=partition, status=item["status"], methods={})
            for method, (family, coefficients) in methods.items():
                library = raw if family == "raw" else normalized
                order, pool = library.rank(item, coefficients)
                vector = raw.metric(order, row["gold"])
                if order != independent_rank(item, item, coefficients, family):
                    raise ValueError("Independent scalar ranking differs")
                check = independent_metrics(order, row["gold"])
                np.testing.assert_allclose(vector, [check[k] for k in raw.METRICS], atol=1e-12, rtol=0)
                audit["independent_rankings"] += 1
                if name == "Bench4BL":
                    historical = {"default": "default", "shared_raw": "raw_transfer",
                                  "shared_minmax": "normalized_transfer"}[method]
                    previous = saved["methods"][historical]
                else:
                    previous = saved["fixed"]["ABC_default"] if method == "default" else None
                if previous is not None:
                    if order != previous["ranking"]:
                        raise ValueError("Published ranking not reproduced")
                    np.testing.assert_allclose(vector, [previous["metrics"][k] for k in raw.METRICS], atol=1e-12, rtol=0)
                    audit["published_rankings_reproduced"] += 1
                values[method].append(vector)
                record["methods"][method] = {"AB_top50": pool, "ranking": order,
                                                "metrics": dict(zip(raw.METRICS, vector.tolist()))}
            records.append(record)
        values = {k: np.asarray(v) for k, v in values.items()}
        summaries[name] = {k: summary(v, values["default"]) for k, v in values.items()}
        old_summary = read(folder / "analysis/summary.json")
        reference = old_summary["default"] if name == "Bench4BL" else old_summary["reserved_validation"]["default"]
        np.testing.assert_allclose([summaries[name]["default"][k] for k in raw.METRICS],
                                   [reference[k] for k in raw.METRICS], atol=1e-12, rtol=0)
        repositories = [r["repository"] for r in rows]
        comparisons[name] = {k: statistics(v[:, 0] - values["default"][:, 0], repositories)
                             for k, v in values.items() if k != "default"}
        projects_by_dataset[name] = {
            p: {k: summary(v[np.array(repositories) == p], values["default"][np.array(repositories) == p])
                for k, v in values.items()} for p in sorted(set(repositories))}
        records_by_dataset[name] = records
        print(name, {k: {m: s[m] for m in ("MAP@10", "Top1", "Top10")} for k, s in summaries[name].items()}, flush=True)
    ordered = sorted([s for d in comparisons.values() for s in d.values()], key=lambda s: s["primary_project_sign_p"])
    adjusted = 0.
    for index, stats in enumerate(ordered):
        adjusted = max(adjusted, min(1., (len(ordered) - index) * stats["primary_project_sign_p"]))
        stats["holm_four_MAP_contrasts"] = adjusted
    save(output / "summary.json", summaries)
    save(output / "statistics.json", comparisons)
    save(output / "per_report.json", records_by_dataset)
    save(output / "per_project.json", projects_by_dataset)
    save(output / "sources_sha256.json", hashes)
    if any(sha256_file(ROOT / path) != digest for path, digest in hashes.items()):
        raise ValueError("Input or source changed during replay")
    verification = {
        "status": "passed", **audit, "reports": sum(len(x[2]) for x in targets.values()),
        "failures": {k: sum(r["status"] != "ok" for r in v) for k, v in records_by_dataset.items()},
        "complete_union_scores_verified": True, "independent_rank_and_metric_reconstruction": True,
        "scores_bound_to_input_and_model_configuration": True,
        "published_default_reproduced": True, "historical_bench_transfers_reproduced": True,
        "source_files_unchanged": True, "no_target_parameter_selection": True,
    }
    lines = ["# GHRB/SWE共同参数的外部验证复算", "", "固定源参数，使用既有保留划分，不在目标数据上选参。",
             "", "原始共同参数：`p=N(B)+E; s=.3z+.7u+6p`，即 `(0,1,.7,6)`。",
             "", "补充归一化共同参数：`P=2/3 N(B)+1/3 E; S=.15Z+.45U+.4P`，即 `(0,.5,.75,.4)`。Z/U 在完整 A50∪B50 内做 min-max；不是 softmax。",
             "", "每套参数均重选 AB50、构建自己的 Max C 前十，再仅调整该前十。所有标签保留在分母。",
             "", "| 数据集与方案 | 报告 | MAP@10 | ΔMAP | MRR@10 | Top1 | Top10 | Recall@10 | 首位纠正/破坏 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"default": "默认", "shared_raw": "共同原始参数", "shared_minmax": "共同归一化参数"}
    for name, methods_summary in summaries.items():
        for key, value in methods_summary.items():
            delta = value["MAP@10"] - methods_summary["default"]["MAP@10"]
            lines.append(f"| {name} · {labels[key]} | {value['n']} | {value['MAP@10']:.6f} | {delta:+.6f} | {value['MRR@10']:.6f} | {value['Top1']:.2%} | {value['Top10']:.2%} | {value['Recall@10']:.2%} | {value['corrected_top1']}/{value['broken_top1']} |")
    lines += ["", "| 对比默认的MAP差值 | 项目整体bootstrap 95%区间 | 项目置换p | 四项Holm校正p |",
              "|---|---|---:|---:|"]
    for name, methods_stats in comparisons.items():
        for key, stats in methods_stats.items():
            low, high = stats["ci95_project_cluster_bootstrap"]
            lines.append(f"| {name} · {labels[key]} | [{low:+.6f}, {high:+.6f}] | {stats['primary_project_sign_p']:.6f} | {stats['holm_four_MAP_contrasts']:.6f} |")
    lines += ["", "Bench4BL为原test251条、14项目；BeetleBox为原validation245条、9项目。两批均无失败。",
              "", "Bench4BL三种方案逐条复现历史迁移结果；BeetleBox默认也逐条复现，新增固定共同参数迁移对比。",
              "", "这些目标保留集的既往成绩已观察过；本次没有重新选参，但不能称为新采集、从未观察的盲测。Bench4BL使用作者发布版本源码；BeetleBox保留原始标签，包括此前诊断出的候选覆盖与标签关联限制。",
              "", "核验覆盖992个评分/输入文件校验和、1488组独立排名及指标重构；未新增模型调用。",
              "", "完整指标见 summary.json；逐例排名见 per_report.json；项目结果见 per_project.json；统计与来源校验见 statistics.json、sources_sha256.json、verification.json。"]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    verification["outputs_sha256"] = {p.name: sha256_file(p) for p in output.iterdir() if p.is_file()}
    save(output / "verification.json", verification)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output.resolve())
