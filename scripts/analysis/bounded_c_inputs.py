"""Verified frozen inputs for C-only score-bounding experiments.

Creating the source catalog reads protocols and selections only. Historical
holdout rankings are loaded lazily when a holdout row is actually requested.
"""
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"),
               str(ROOT / "scripts/analysis")]
from bug_localization import coefficient_search as raw
from bug_localization.lightweight_hypothesis import normalize
from bug_localization.snapshot import sha256_file
from audit_bench4bl_coefficients import rank as independent_rank
from evaluate_bench4bl_coefficients import read_case
from run_multidata_coefficients import load as load_multidata, fingerprint
from run_bench4bl_coefficients import load as load_bench
from run_beetlebox500 import load as load_beetle

DEFAULT = (.5, .5, .25, 4.)


def _hash(path, hashes, expected=None):
    path = Path(path)
    digest = sha256_file(path)
    key = str(path.relative_to(ROOT))
    if expected is not None and digest != expected:
        raise ValueError(f"Frozen checkpoint changed: {key}")
    if key in hashes and hashes[key] != digest:
        raise ValueError(f"Source changed during replay: {key}")
    hashes[key] = digest
    return digest


def _read(path, hashes, expected=None):
    _hash(path, hashes, expected)
    return json.loads(Path(path).read_text())


def modern_sources():
    """Validate original frozen metadata without opening scores or metrics."""
    multi = ROOT / "results/multidata_coefficients/20261124_v1"
    protocol, plans = load_multidata(multi)
    sources = {
        dataset: dict(folder=multi / dataset, run_folder=multi,
                      protocol=protocol, rows=rows, holdout_partition="validation",
                      dataset=dataset, published_dataset=dataset,
                      published_file=multi / "analysis/validation_per_report.json")
        for dataset, rows in plans.items()
    }
    for dataset, relative, loader, partition, published in (
        ("Bench4BL", "results/bench4bl_coefficients/20261125_v1", load_bench,
         "test", "test_per_report.json"),
        ("BeetleBox", "results/beetlebox500/20261128_v1", load_beetle,
         "validation", "per_report.json"),
    ):
        folder = ROOT / relative
        protocol, rows = loader(folder)
        sources[dataset] = dict(folder=folder, run_folder=folder,
                                protocol=protocol, rows=rows,
                                holdout_partition=partition, dataset=dataset,
                                published_dataset=None,
                                published_file=folder / "analysis" / published)
    for source in sources.values():
        rows = source["rows"]
        if tuple(source["protocol"]["default_coefficients"]) != DEFAULT:
            raise ValueError("Unexpected default coefficient definition")
        if len({r["position"] for r in rows}) != len(rows):
            raise ValueError("Duplicate report positions")
        development = {r["repository"] for r in rows if r["partition"] == "development"}
        holdout = {r["repository"] for r in rows
                   if r["partition"] == source["holdout_partition"]}
        if development & holdout:
            raise ValueError("Development and holdout projects overlap")
    return sources


def _identity(row):
    return {key: row[key] for key in ("position", "dataset_row", "repository",
                                     "issue_id", "before_fix_sha", "partition")
            if key in row}


def _published(source, row, hashes):
    if row["partition"] != source["holdout_partition"]:
        return None
    path = source["published_file"]
    if "_published_rows" not in source:
        records = _read(path, hashes)
        if source["published_dataset"] is not None:
            records = records[source["published_dataset"]]
        if len({r["position"] for r in records}) != len(records):
            raise ValueError("Duplicate published report identities")
        source["_published_rows"] = {r["position"]: r for r in records}
    else:
        _hash(path, hashes)
    published = source["_published_rows"][row["position"]]
    for key in ("repository", "issue_id", "before_fix_sha", "gold"):
        if published[key] != row[key]:
            raise ValueError("Published identity or labels differ from selection")
    if source["dataset"] == "BeetleBox":
        return published["fixed"]["ABC_default"]["ranking"]
    return published["methods"]["default"]["ranking"]


def read_modern(source, row, hashes):
    """Return original Max-C order and aligned head10 z/u/p, with provenance."""
    folder, protocol = source["folder"], source["protocol"]
    for name in ("protocol.json", "selection.json"):
        _hash(source["run_folder"] / name, hashes)
    input_path = folder / "inputs" / f"{row['position']:04d}.json"
    score_path = folder / "scores" / input_path.name
    for path in (input_path, score_path):
        checksum = path.with_suffix(".sha256")
        _hash(checksum, hashes)
        _hash(path, hashes, checksum.read_text().strip())
    case = read_case(folder, row["position"])
    scored = _read(score_path, hashes)
    expected = fingerprint([hashes[str(input_path.relative_to(ROOT))],
                            protocol["reranker"], protocol["joint_reranker"]])
    if scored["input_sha256"] != expected:
        raise ValueError("Scores belong to another input or model configuration")
    order, ab = raw.rank(case, DEFAULT)
    if order != independent_rank(case, case, DEFAULT, "raw"):
        raise ValueError("Independent default ranking does not agree")
    published = _published(source, row, hashes)
    if published is not None and order != published:
        raise ValueError("Published default ranking not reproduced")
    result = dict(_identity(row), status=case["status"], gold=list(row["gold"]),
                  base=[], z=[], u=[], p=[], published_order=published)
    if case["status"] != "ok":
        return result
    a, b = normalize(case["a"]), normalize(case["b"])
    base = sorted(ab, key=lambda path: -case["max"][path])
    result.update(base=base,
                  z=[case["max"][p] for p in base[:10]],
                  u=[case["joint"][p] for p in base[:10]],
                  p=[.5 * a[p] + .5 * b[p] + .5 * case["anchor"][p]
                     for p in base[:10]])
    return result


def legacy_rows(hashes):
    """Load the audited historical SWE500, retaining its original failure."""
    folder = ROOT / "results/ab_structure_newc/20261123_fixed500"
    plans = _read(folder / "plan.json", hashes)
    selection = _read(folder / "selection.json", hashes)["samples"]
    protocol = _read(folder / "protocol.json", hashes)
    audit = _read(folder / "independent_audit.json", hashes)
    if audit["status"] != "passed" or len(plans) != 500 or len(selection) != 500:
        raise ValueError("Historical 500-report audit/cohort mismatch")
    if [p["position"] for p in plans] != list(range(1, 501)):
        raise ValueError("Historical plan positions changed")
    config = protocol["config"]
    if (config["packet_weight"], config["prior_weight"], config["head"]) != (.25, 4., 10):
        raise ValueError("Historical default C definition changed")
    results = []
    for plan, selected in zip(plans, selection):
        for key in ("position", "dataset_row", "repository", "issue_id", "before_fix_sha"):
            if plan[key] != selected[key]:
                raise ValueError("Historical plan no longer matches selection")
        feature = _read(folder / plan["feature_file"], hashes, plan["feature_sha256"])
        name = f"{plan['position']:03d}.json"
        published = _read(folder / "cases" / name, hashes, audit["case_sha256"][name])
        for key in ("position", "dataset_row", "repository", "issue_id", "before_fix_sha", "status"):
            if feature[key] != plan[key] or published[key] != plan[key]:
                raise ValueError("Historical report identity/status mismatch")
        if feature["gold"] != published["gold"]:
            raise ValueError("Historical labels changed")
        result = dict(_identity(plan), status=feature["status"],
                      gold=list(feature["gold"]), base=[], z=[], u=[], p=[],
                      published_order=[])
        if feature["status"] != "ok":
            if published["orders"].get("new_pool_new_C", []) != []:
                raise ValueError("Failed historical report has nonempty ranking")
            results.append(result)
            continue
        _hash(folder / plan["input_file"], hashes, plan["input_sha256"])
        record = _read(folder / "records" / name, hashes)
        fresh = _read(folder / record["path"], hashes, record["sha256"])
        if (fresh["input_sha256"] != plan["input_sha256"]
                or fresh["protocol_sha256"] != hashes[str((folder / "protocol.json").relative_to(ROOT))]
                or fresh["status"] != "ok"):
            raise ValueError("Historical incremental score provenance mismatch")
        joint = {p: score["score"] for p, score in feature["cached_joint"].items()}
        for score in fresh["scores"]:
            path, value = score["file_path"], score["score"]
            if path in joint and joint[path] != value:
                raise ValueError("Historical reused/fresh joint scores disagree")
            joint[path] = value
        base = feature["new_base"]
        if len(base) != len(set(base)) or set(base) != set(feature["new_AB"]):
            raise ValueError("Historical AB/Max candidate pools differ")
        z = {p: max(feature["chunks"][p]) for p in base}
        if base != sorted(feature["new_AB"], key=lambda p: -z[p]):
            raise ValueError("Historical Max C order changed")
        if not all(math.isfinite(v) for p in base for v in (z[p], joint[p], feature["prior"][p])):
            raise ValueError("Nonfinite historical scores")
        expected = sorted(base[:10], key=lambda p: -(.75*z[p] + .25*joint[p] + 4*feature["prior"][p])) + base[10:]
        if expected != published["orders"]["new_pool_new_C"]:
            raise ValueError("Historical default ranking not reproduced")
        result.update(base=base, z=[z[p] for p in base[:10]],
                      u=[joint[p] for p in base[:10]],
                      p=[feature["prior"][p] for p in base[:10]],
                      published_order=expected)
        results.append(result)
    return results
