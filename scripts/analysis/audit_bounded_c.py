"""Independently audit bounded-C replay with scalar, algebraically different scores."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics as scalar_statistics
from fractions import Fraction

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("MAP@10", "MRR@10", "Top1", "Top5", "Top10", "Recall@10", "Top50", "Recall@50")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {actual} != {expected}")


def metrics(order, gold):
    gold = set(gold)
    if not gold or len(order) != len(set(order)):
        raise ValueError("Empty labels or duplicate ranking")
    hits = [i for i, path in enumerate(order[:10], 1) if path in gold]
    at50 = sum(path in gold for path in order[:50])
    return dict(zip(METRICS, (sum(j / rank for j, rank in enumerate(hits, 1)) / len(gold),
        1 / hits[0] if hits else 0., float(1 in hits), float(any(i <= 5 for i in hits)),
        float(bool(hits)), len(hits) / len(gold), float(at50 > 0), at50 / len(gold))))


def scalar_terms(row, method, parameter):
    z, u, p = [row["signals"][name] for name in ("z", "u", "p")]
    if not z:
        return []
    mz, mu = scalar_statistics.median(z), scalar_statistics.median(u)
    raw = [[.75 * a, .25 * b, 4 * c] for a, b, c in zip(z, u, p)]
    if method == "raw":
        return raw
    if method == "common_affine":
        minima = [min(c[i] for c in raw) for i in range(3)]
        ranges = [max(c[i] for c in raw) - minima[i] for i in range(3)]
        total = sum(ranges)
        return [[(c[i] - minima[i]) / total if total else 0. for i in range(3)] for c in raw]
    if method == "minmax":
        loz, hiz, lou, hiu = min(z), max(z), min(u), max(u)
        return [[(1 - parameter) * .75 * ((a - loz) / (hiz - loz) if hiz != loz else 0.),
                 (1 - parameter) * .25 * ((b - lou) / (hiu - lou) if hiu != lou else 0.),
                 parameter * c / 1.5] for a, b, c in zip(z, u, p)]
    denominator = 2 * parameter + 6
    def residual(x, median):
        if method == "centered_clip":
            return max(-parameter, min(parameter, x - median))
        if method == "centered_tanh":
            return parameter * math.tanh((x - median) / parameter)
        raise ValueError("Unknown bounded transform")
    return [[.75 * (residual(a, mz) + parameter) / denominator,
             .25 * (residual(b, mu) + parameter) / denominator,
             4 * c / denominator] for a, b, c in zip(z, u, p)]


def scalar_order(row, method, parameter, drop=None):
    if row["status"] != "ok":
        return []
    z, u, p = [row["signals"][name] for name in ("z", "u", "p")]
    # Use the original residual score for clip/tanh and raw score for the
    # affine control. This avoids merely duplicating the production operators.
    if method in ("raw", "common_affine", "centered_clip", "centered_tanh"):
        mz, mu = scalar_statistics.median(z), scalar_statistics.median(u)
        terms = []
        for a, b, c in zip(z, u, p):
            if method == "centered_clip":
                a = max(-parameter, min(parameter, a - mz))
                b = max(-parameter, min(parameter, b - mu))
            elif method == "centered_tanh":
                a = parameter * math.tanh((a - mz) / parameter)
                b = parameter * math.tanh((b - mu) / parameter)
            terms.append([.75 * a, .25 * b, 4 * c])
    else:
        # Exact rational min-max avoids the audit itself splitting equal
        # normalized model scores through a different float operation order.
        eta = Fraction(parameter)
        za, ua = [Fraction(v) for v in z], [Fraction(v) for v in u]
        loz, hiz, lou, hiu = min(za), max(za), min(ua), max(ua)
        terms = [[(1-eta) * Fraction(3, 4) * ((a-loz)/(hiz-loz) if hiz != loz else 0),
                  (1-eta) * Fraction(1, 4) * ((b-lou)/(hiu-lou) if hiu != lou else 0),
                  eta * Fraction(c) / Fraction(3, 2)] for a, b, c in zip(za, ua, p)]
    if drop is not None:
        for values in terms:
            values[drop] = 0
    scores = [sum(values) for values in terms]
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [row["base"][i] for i in order] + row["base"][len(scores):]


def diagnostics(components):
    if not components:
        return {}
    ranges = [max(c[i] for c in components) - min(c[i] for c in components) for i in range(3)]
    total = sum(ranges)
    result = {"component_ranges": ranges,
        "range_share": [value / total if total else 0. for value in ranges],
        "score_min": min(map(sum, components)), "score_max": max(map(sum, components)),
        "active_pairs": 0, "prior_larger_pairs": 0, "opposing_pairs": 0,
        "prior_overrules_model_pairs": 0}
    for i, a in enumerate(components):
        for b in components[i + 1:]:
            model, prior = (a[0] - b[0]) + (a[1] - b[1]), a[2] - b[2]
            active = abs(model) + abs(prior) > 1e-14
            opposing = model * prior < -1e-14
            larger = abs(prior) > abs(model) + 1e-14
            result["active_pairs"] += active
            result["prior_larger_pairs"] += active and larger
            result["opposing_pairs"] += opposing
            result["prior_overrules_model_pairs"] += opposing and larger
    return result


def normalize(rows):
    hi = rows[0]["score"]
    lo = rows[min(49, len(rows) - 1)]["score"]
    return {r["file_path"]: min(1., max(0., (r["score"] - lo) / (hi - lo))) if hi != lo else 0.
            for r in rows}


def original_modern(folder, meta):
    item = read(folder / "inputs" / f"{meta['position']:04d}.json")
    scored = read(folder / "scores" / f"{meta['position']:04d}.json")
    if item["status"] != scored["status"]:
        raise ValueError("Original input/score status mismatch")
    row = {"position": meta["position"], "status": item["status"], "repository": meta["repository"],
           "gold": meta["gold"], "base": [], "signals": {k: [] for k in ("z", "u", "p")}}
    if item["status"] != "ok":
        return row
    a, b = normalize(item["a"]), normalize(item["b"])
    ar = {r["file_path"]: r["rank"] for r in item["a"]}
    br = {r["file_path"]: r["rank"] for r in item["b"]}
    prior = {f: .5 * a[f] + .5 * b[f] + .5 * e for f, e in item["anchor"].items()}
    ab = sorted(prior, key=lambda f: (-prior[f], br[f], ar[f], f))[:50]
    base = sorted(ab, key=lambda f: -scored["max"][f])
    row.update(base=base, signals={"z": [scored["max"][f] for f in base[:10]],
        "u": [scored["joint"][f] for f in base[:10]], "p": [prior[f] for f in base[:10]]})
    return row


def modern_catalog():
    multi = ROOT / "results/multidata_coefficients/20261124_v1"
    selections = read(multi / "selection.json")
    published = read(multi / "analysis/validation_per_report.json")
    catalog = {name: (multi / name, rows, "validation", published[name])
               for name, rows in selections.items()}
    for name, relative, partition, filename in (
        ("Bench4BL", "bench4bl_coefficients/20261125_v1", "test", "test_per_report.json"),
        ("BeetleBox", "beetlebox500/20261128_v1", "validation", "per_report.json")):
        folder = ROOT / "results" / relative
        catalog[name] = (folder, read(folder / "selection.json"), partition,
                         read(folder / "analysis" / filename))
    return catalog


def verify_selection(run, catalog, protocol, frozen):
    saved = read(run / "development_summary.json")
    specs = dict(protocol["fixed_methods"])
    specs.update({"clip_" + str(t): ("centered_clip", t) for t in protocol["clip_grid"]})
    specs.update({"minmax_" + str(eta): ("minmax", eta) for eta in protocol["minmax_eta_grid"]})
    reconstructed = {}
    for dataset in ("GHRB", "SWE"):
        folder, selection, partition, _ = catalog[dataset]
        development = [meta for meta in selection if meta["partition"] == "development"]
        holdout_projects = {m["repository"] for m in selection if m["partition"] == partition}
        if {m["repository"] for m in development} & holdout_projects:
            raise ValueError("Development/holdout project overlap")
        if len(development) != frozen["development_reports"][dataset]:
            raise ValueError("Development denominator mismatch")
        totals = {name: defaultdict(float) for name in specs}
        for meta in development:
            row = original_modern(folder, meta)
            for name, spec in specs.items():
                for key, value in metrics(scalar_order(row, *spec), row["gold"]).items():
                    totals[name][key] += value
        reconstructed[dataset] = {name: {key: value / len(development) for key, value in total.items()}
                                  for name, total in totals.items()}
        for name, values in reconstructed[dataset].items():
            for key, value in values.items():
                close(value, saved[dataset][name][key], "Development metric")
    def differences(key):
        return [{m: reconstructed[d][key][m] - reconstructed[d]["raw"][m] for m in ("MAP@10", "Top1")}
                for d in reconstructed]
    eligible = [t for t in protocol["clip_grid"] if all(
        abs(d["MAP@10"]) <= .002 + 1e-12 and abs(d["Top1"]) <= .005 + 1e-12
        for d in differences("clip_" + str(t)))]
    if not eligible or frozen["clip_T"] != min(eligible) or frozen["eligible_clip_T"] != eligible:
        raise ValueError("Clipping choice violates frozen rule")
    def objective(eta):
        ds = differences("minmax_" + str(eta))
        return (max(abs(d["MAP@10"]) for d in ds),
                sum(abs(d["MAP@10"]) for d in ds) / len(ds), abs(eta - .4), eta)
    if frozen["minmax_eta"] != min(protocol["minmax_eta_grid"], key=objective):
        raise ValueError("Minmax choice violates frozen rule")
    return sum(frozen["development_reports"].values()) * len(specs)


def originals_legacy():
    folder = ROOT / "results/ab_structure_newc/20261123_fixed500"
    result, published = {}, {}
    for plan in read(folder / "plan.json"):
        feature = read(folder / plan["feature_file"])
        position = plan["position"]
        case = read(folder / "cases" / f"{position:03d}.json")
        row = {"position": position, "repository": plan["repository"], "status": feature["status"],
               "gold": feature["gold"], "base": [], "signals": {k: [] for k in ("z", "u", "p")}}
        published[position] = case["orders"].get("new_pool_new_C", [])
        if row["status"] == "ok":
            record = read(folder / "records" / f"{position:03d}.json")
            fresh = read(folder / record["path"])
            joint = {f: value["score"] for f, value in feature["cached_joint"].items()}
            joint.update({value["file_path"]: value["score"] for value in fresh["scores"]})
            base = sorted(feature["new_AB"], key=lambda f: -max(feature["chunks"][f]))
            if base != feature["new_base"]:
                raise ValueError("Legacy Max-C order mismatch")
            row.update(base=base, signals={"z": [max(feature["chunks"][f]) for f in base[:10]],
                "u": [joint[f] for f in base[:10]], "p": [feature["prior"][f] for f in base[:10]]})
        result[position] = row
    return result, published


def verify_statistics(records, name, published):
    projects = sorted({r["repository"] for r in records})
    differences = [r["methods"][name]["metrics"]["MAP@10"] - r["methods"]["raw"]["metrics"]["MAP@10"]
                   for r in records]
    sums = np.array([sum(d for r, d in zip(records, differences) if r["repository"] == project)
                     for project in projects])
    counts = np.array([sum(r["repository"] == project for r in records) for project in projects])
    rng = np.random.default_rng(20261125)
    indices = rng.integers(0, len(projects), (5000, len(projects)))
    samples = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    for actual, expected in zip(np.quantile(samples, [.025, .975]), published["ci95_project_cluster_bootstrap"]):
        close(actual, expected, "Project bootstrap interval")
    if len(projects) > 18:
        raise ValueError("Audit expects the frozen cohorts with <=18 projects")
    observed = abs(sum(differences) / len(differences))
    extreme = sum(abs(sum(value * (1 if mask & (1 << i) else -1) for i, value in enumerate(sums))
                      / len(differences)) >= observed - 1e-15 for mask in range(2 ** len(projects)))
    close(extreme / 2 ** len(projects), published["primary_project_sign_p"], "Project sign p")


def run_audit(run):
    protocol, frozen = read(run / "protocol.json"), read(run / "frozen_choice.json")
    verification, summaries = read(run / "verification.json"), read(run / "summary.json")
    stats, source_hashes = read(run / "statistics.json"), read(run / "sources_sha256.json")
    for path, expected in source_hashes.items():
        if digest(ROOT / path) != expected:
            raise ValueError("Input/source hash changed: " + path)
    if digest(run / "frozen_choice.json") != verification["frozen_choice_sha256"]:
        raise ValueError("Frozen choice hash mismatch")
    specs = dict(protocol["fixed_methods"])
    specs.update(clip_selected=("centered_clip", frozen["clip_T"]),
                 minmax_selected=("minmax", frozen["minmax_eta"]))
    catalog = modern_catalog()
    development_checks = verify_selection(run, catalog, protocol, frozen)
    counts = defaultdict(int)
    for dataset in (*catalog, "SWE500_legacy"):
        records = read(run / (dataset + "_per_report.json"))
        if dataset == "SWE500_legacy":
            originals, published = originals_legacy()
        else:
            folder, selection, partition, old_records = catalog[dataset]
            expected_rows = [meta for meta in selection if meta["partition"] == partition]
            originals = {meta["position"]: original_modern(folder, meta) for meta in expected_rows}
            published = {row["position"]: (row["fixed"]["ABC_default"]["ranking"] if dataset == "BeetleBox"
                         else row["methods"]["default"]["ranking"]) for row in old_records}
        if len(records) != len(originals) or {r["position"] for r in records} != set(originals):
            raise ValueError("Evaluation denominator or identities changed")
        totals = {name: defaultdict(float) for name in specs}
        for row in records:
            original = originals[row["position"]]
            for key in ("status", "repository", "gold", "base", "signals"):
                if row[key] != original[key]:
                    raise ValueError(f"Original inputs differ: {dataset}/{row['position']}/{key}")
            if row["methods"]["raw"]["ranking"] != published[row["position"]]:
                raise ValueError("Published default not reproduced")
            counts["published_defaults"] += 1
            counts["failed_reports"] += row["status"] != "ok"
            for name, spec in specs.items():
                saved = row["methods"][name]
                order = scalar_order(row, *spec)
                if order != saved["ranking"]:
                    raise ValueError(f"Scalar ranking differs: {dataset}/{row['position']}/{name}")
                if set(order[:10]) != set(row["base"][:10]) or order[10:] != row["base"][10:]:
                    raise ValueError("Head/tail invariant failed")
                for key, value in metrics(order, row["gold"]).items():
                    close(value, saved["metrics"][key], "Per-report metric")
                    totals[name][key] += value
                components = scalar_terms(row, *spec)
                if len(components) != len(saved["components"]):
                    raise ValueError("Contribution length mismatch")
                for actual, expected in zip(components, saved["components"]):
                    for a, b in zip(actual, expected):
                        close(a, b, "Independent weighted contribution")
                    if spec[0] != "raw" and (min(actual) < -1e-12 or sum(actual) > 1 + 1e-12):
                        raise ValueError("Bounded score outside unit interval")
                for key, value in diagnostics(components).items():
                    if isinstance(value, list):
                        for actual, expected in zip(value, saved["diagnostics"][key]):
                            close(actual, expected, "Contribution diagnostic")
                    else:
                        close(value, saved["diagnostics"][key], "Contribution diagnostic")
                if spec[0] == "centered_clip" and row["status"] == "ok":
                    clipped = sum(abs(x - scalar_statistics.median(row["signals"][signal])) > spec[1]
                                  for signal in ("z", "u") for x in row["signals"][signal])
                    if clipped != saved["clipped_entries"]:
                        raise ValueError("Clip count differs")
                for drop, label in enumerate(("z", "u", "p")):
                    ablated = scalar_order(row, *spec, drop=drop)
                    ablation = saved["ablations"][label]
                    for key, value in metrics(ablated, row["gold"]).items():
                        close(value, ablation["metrics"][key], "Ablated metric")
                    if (int(ablated[:1] != order[:1]) != ablation["changed_top1"] or
                        int(ablated[:10] != order[:10]) != ablation["changed_head_order"]):
                        raise ValueError(f"Ablation contribution diagnostic differs: {dataset}/{row['position']}/{name}/drop_{label}; "
                                         f"top1={int(ablated[:1] != order[:1])} vs {ablation['changed_top1']}; "
                                         f"head={int(ablated[:10] != order[:10])} vs {ablation['changed_head_order']}")
                    counts["ablation_checks"] += 1
                counts["ranking_metric_checks"] += 1
        for name, total in totals.items():
            for key, value in total.items():
                close(value / len(records), summaries[dataset][name][key], "Dataset summary")
            if name not in ("raw", "common_affine"):
                verify_statistics(records, name, stats[dataset][name])
                counts["statistical_checks"] += 1
    for values, field in (([stats[d]["clip_selected"] for d in catalog], "holm_four_holdouts"),
                          ([v for d in catalog for v in stats[d].values()], "holm_all_twenty_holdout_comparisons")):
        largest = 0.
        for i, value in enumerate(sorted(values, key=lambda v: v["primary_project_sign_p"])):
            largest = max(largest, min(1., (len(values) - i) * value["primary_project_sign_p"]))
            close(largest, value[field], "Holm correction")
    output = {"status": "passed", **counts, "source_hashes_verified": len(source_hashes),
        "development_rankings_reconstructed": development_checks, "frozen_selection_reconstructed": True,
        "scalar_algebraically_independent_ranking": True, "all_labels_and_failures_retained": True,
        "head_and_tail_unchanged": True, "published_defaults_identical": True,
        "project_statistics_and_holm_reconstructed": True,
        "audit_script_sha256": digest(Path(__file__)),
        "frozen_choice_sha256": digest(run / "frozen_choice.json")}
    (run / "independent_audit.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run_audit(parser.parse_args().run.resolve())
