"""Independently audit the pinned LocAgent SWE2294 run and resumable cases.

The callable ``audit_case(run_dir, record, prediction, config, model_alias,
protocol=None)`` raises on inconsistent evidence and returns a compact mapping
with ``status='passed'``, ``artifacts_sha256`` (run-relative file hashes), and
``artifacts_digest_sha256`` (the canonical digest of that mapping).  It does not need
or read gold labels, a terminal record, or the inference implementation.

The CLI verifies original body-only reports and standard SWE file labels.
``--partial`` verifies only committed terminal cases and never publishes full
benchmark metrics or declares the full cohort complete. Graph pickles are
hashed only, never loaded; no benchmark or model-generated code is executed.
"""

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
FULL_COUNT = 2294
SELECTION_SHA256 = "59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539"
DATASET_METADATA_SHA256 = "439cbd4e577f0ccab3eb4aa9f46882d93595c212b76ab8fe29b940b3abddab5e"
SELECTION_PATH = "configs/experiments/selections/swe_full2294_20261118.json"

# File-based import also works when the runner imports this script with
# importlib rather than adding scripts/analysis to sys.path.
_spec = importlib.util.spec_from_file_location(
    "_locagent_independent_smoke_audit", Path(__file__).with_name("audit_locagent.py"))
_smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_smoke)
AUTHOR_COMMIT = _smoke.AUTHOR_COMMIT
INPUT_FIELDS = _smoke.INPUT_FIELDS
author_protocol = _smoke.author_protocol
audit_trajectory = _smoke.audit_trajectory
parse_files = _smoke.parse_files
fuse_files = _smoke.fuse_files
independent_metrics = _smoke.independent_metrics
audit_model = _smoke.audit_model
require = _smoke.require
read_json = _smoke.read_json
read_jsonl = _smoke.read_jsonl
sha256 = _smoke.sha256
def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8", errors="backslashreplace")
    return hashlib.sha256(encoded).hexdigest()


# The shared trajectory validator resolves its digest from its own module.
# Rebind only this privately imported module; legacy smoke files stay intact.
_smoke.digest = digest
compare_values = _smoke.compare_values
source_inventory = _smoke.source_inventory


def _path(project, value):
    value = Path(value)
    return value if value.is_absolute() else Path(project) / value


def _valid_record(record):
    require(set(record) == INPUT_FIELDS, "Inference record must have exactly six allowed fields")
    require(isinstance(record["instance_id"], str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+", record["instance_id"]), "Unsafe instance ID")
    require(isinstance(record["repo"], str)
            and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", record["repo"]), "Invalid repository")
    require(isinstance(record["base_commit"], str)
            and re.fullmatch(r"[0-9a-f]{40}", record["base_commit"]), "Unpinned source revision")
    require(type(record["dataset_row_index"]) is int and record["dataset_row_index"] >= 0,
            "Invalid dataset row index")
    require(isinstance(record["problem_statement"], str) and record["problem_statement"].strip(),
            "Empty original problem statement")
    require(isinstance(record["source_path"], str) and Path(record["source_path"]).is_absolute(),
            "Snapshot source path must be absolute")


def graph_file_inventory(source, inventory):
    """Mirror author file nodes, including files whose AST cannot be parsed.

    build_graph inserts a file node after text decoding and *before* AST
    parsing. Syntax errors therefore do not remove that file node. It ignores
    symlinks and every directory whose relative name contains .git/.github.
    """
    valid = []
    for name in inventory:
        path = PurePosixPath(name)
        if not name.endswith(".py") or any(skip in str(path.parent) for skip in (".github", ".git")):
            continue
        full_path = source / name
        if full_path.is_symlink():
            continue
        try:
            full_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        valid.append(name)
    return valid


def localization_file_inventory(graph_files):
    """Mirror the author's get_all_nodes_by_type test exclusion independently.

    Tests remain graph nodes and count toward graph coverage. The upstream
    RepoEntitySearcher excludes them from the valid final-localization paths.
    Its broad rule also excludes words beginning with 'test' after spaces,
    underscores or slashes; preserve that behavior exactly for this audit.
    """
    return [name for name in graph_files
            if not any(word.startswith("test")
                       for word in re.split(r" |_|\/", name.split(":")[0].lower()))]


def audit_case(run_dir, record, prediction, config, model_alias, protocol=None):
    """Verify one inference-only case; return hashes suitable for its terminal.

    No terminal file is required: callers should write it only after this
    succeeds. ``artifacts_sha256`` excludes terminal/audit sidecars to avoid
    circular hashes, and includes the graph pickle without unpickling it.
    """
    run_dir = Path(run_dir).resolve()
    _valid_record(record)
    name = record["instance_id"]
    folder = run_dir / "cases" / name
    require(config["num_samples"] == 2, name + ": expected both author trajectories")
    require(prediction.get("instance_id") == name, name + ": prediction identity differs")
    require(read_json(folder / "prediction.json") == prediction, name + ": saved prediction differs")
    input_path = folder / "input.json"
    require(read_json(input_path) == record, name + ": saved inference input differs")
    source = Path(record["source_path"]).resolve()
    require(source.is_dir(), name + ": snapshot directory missing")
    inventory = source_inventory(source)
    require(bool(inventory), name + ": empty source snapshot")
    snapshot_path = source.parent / "snapshot.json"
    snapshot = read_json(snapshot_path)
    require(snapshot["repository"] == record["repo"] and snapshot["commit"] == record["base_commit"]
            and snapshot["files"] == inventory, name + ": source identity or actual file hashes differ")
    graph_files = graph_file_inventory(source, inventory)
    valid_files = localization_file_inventory(graph_files)
    proof_path = folder / "source_graph.json"
    proof = read_json(proof_path)
    compare_values(proof, {
        "instance_id": name, "base_commit": record["base_commit"], "source_path": str(source),
        "source_inventory_sha256": digest(inventory), "source_files": len(inventory),
    }, name + ".source_graph")
    graph_path = run_dir / "indexes" / "graph" / (name + ".pkl")
    graph_sha = sha256(graph_path)
    require(graph_sha == proof["graph_sha256"], name + ": graph bytes differ")
    counts = proof["node_types"]
    require(isinstance(counts, dict) and all(type(value) is int and value >= 0 for value in counts.values()),
            name + ": invalid graph node counts")
    require(set(counts) <= {"directory", "file", "class", "function"}, name + ": unknown graph node types")
    require(type(proof["graph_nodes"]) is int and proof["graph_nodes"] > 0
            and sum(counts.values()) == proof["graph_nodes"], name + ": graph node totals differ")
    require(type(proof["graph_edges"]) is int and proof["graph_edges"] > 0,
            name + ": invalid graph edge count")
    require(counts.get("directory", 0) >= 1 and counts.get("file", 0) == len(graph_files) > 0,
            name + ": graph file coverage differs")
    if "graph_files" in proof:
        require(sorted(proof["graph_files"]) == sorted(graph_files), name + ": graph file identities differ")
    if protocol is None:
        protocol = author_protocol(_path(PROJECT, config["author_checkout"]))
    sample_dirs = sorted(folder.glob("sample_*"))
    require([path.name for path in sample_dirs] == ["sample_00", "sample_01"]
            and all(path.is_dir() for path in sample_dirs), name + ": sample directories differ")
    samples = [audit_trajectory(path, record, config, protocol, model_alias, valid_files)
               for path in sample_dirs]
    payload_keys = {"model", "messages", "temperature", "top_p", "top_k", "min_p", "repeat_penalty",
                    "repeat_last_n", "seed", "stop", "max_tokens", "stream", "cache_prompt"}
    failure_prefixes = ("Context overflow:", "Generation exhausted its output budget or was truncated",
                        "Expected nonempty author Qwen text tool-call protocol", "Hard interaction limit reached without finish")
    for path in sample_dirs:
        trajectory = read_json(path / "trajectory.json")
        if trajectory["status"] == "failed":
            require(isinstance(trajectory.get("error"), str) and trajectory["error"].startswith(failure_prefixes),
                    name + ": infrastructure failure cannot be a terminal model failure")
        for call_path in path.glob("call_*.json"):
            call = read_json(call_path)
            require(set(call["payload"]) == payload_keys, name + ": unexpected raw request fields")
            if call["status"] == "failed":
                require(call.get("failure_kind") == "model" and isinstance(call.get("error"), str)
                        and call["error"].startswith(failure_prefixes), name + ": unclassified failed model call")
    require([sample["sample"] for sample in samples] == [0, 1], name + ": sample identities differ")
    for sample in samples:
        require(sample["parsed_files"] == (parse_files(sample["final_output"], valid_files)
                if sample["status"] == "ok" and sample["final_output"].strip() else []),
                name + ": independent file parsing differs")
    successful = [sample for sample in samples if sample["status"] == "ok" and sample["final_output"].strip()]
    valid_count = sum(bool(sample["parsed_files"]) for sample in successful)
    expected = {
        "instance_id": name, "base_commit": record["base_commit"],
        "status": "ok" if valid_count == config["num_samples"] else "failed",
        "ranked_files": fuse_files([sample["parsed_files"] for sample in successful]),
        "successful_trajectories": len(successful), "valid_trajectories": valid_count,
        **{key: sum(sample[key] for sample in samples) for key in ("tool_calls", "tool_errors", "parse_errors")},
    }
    compare_values(prediction, expected, name + ".prediction")
    require(all(isinstance(path, str) and path in valid_files for path in prediction["ranked_files"])
            and len(prediction["ranked_files"]) == len(set(prediction["ranked_files"])),
            name + ": invalid prediction file paths")
    artifacts = [proof_path, folder / "prediction.json", graph_path]
    for path in (input_path, folder / "index.log"):
        if path.exists():
            artifacts.append(path)
    for sample in sample_dirs:
        artifacts.extend(path for path in sorted(sample.rglob("*")) if path.is_file())
    artifact_sha256 = {path.relative_to(run_dir).as_posix(): sha256(path) for path in sorted(artifacts)}
    return {
        "status": "passed", "instance_id": name, "prediction_status": expected["status"],
        "source_inventory_sha256": digest(inventory), "snapshot_manifest_sha256": sha256(snapshot_path),
        "source_files": len(inventory), "graph_files": len(graph_files), "graph_sha256": graph_sha,
        "verified_ranked_files": expected["ranked_files"],
        "samples": [{key: value for key, value in sample.items() if key != "final_output"} for sample in samples],
        "artifacts_sha256": artifact_sha256, "artifacts_digest_sha256": digest(artifact_sha256),
    }


def _dataset_rows(project, data):
    """Read Arrow data directly, without importing the runner or dataset code."""
    import pyarrow.ipc as ipc

    dataset = _path(project, data.get("dataset_path", "datasets/swe_bench_formatted"))
    split = dataset if (dataset / "dataset_info.json").is_file() else dataset / "test"
    require(sha256(split / "dataset_info.json") == DATASET_METADATA_SHA256, "Pinned SWE metadata differs")
    require(sha256(split / "dataset_info.json") == data["dataset_metadata_sha256"], "Prepared metadata hash differs")
    require(sha256(split / "state.json") == data["dataset_state_sha256"], "Prepared dataset state hash differs")
    state = read_json(split / "state.json")
    recorded_files = {Path(item["path"]).resolve(): item for item in data["raw_source_files"]}
    expected_files = {(split / item["filename"]).resolve() for item in state["_data_files"]}
    require(len(recorded_files) == len(data["raw_source_files"]) and set(recorded_files) == expected_files,
            "Original dataset shard inventory differs")
    rows = []
    for entry in state["_data_files"]:
        path = (split / entry["filename"]).resolve()
        require(path.is_relative_to(split.resolve()), "Dataset shard escapes its split")
        require(sha256(path) == recorded_files[path]["sha256"] and path.stat().st_size == recorded_files[path]["bytes"],
                "Original dataset shard bytes differ")
        with path.open("rb") as handle:
            rows.extend(ipc.open_stream(handle).read_all().to_pylist())
    require(len(rows) == FULL_COUNT, "Original SWE dataset must contain exactly 2294 rows")
    for row in rows:
        row["issue_id"] = int(row["issue_id"])
    return rows


def audit_data(project, config, manifest):
    data_path = _path(project, config["data_manifest"])
    data = read_json(data_path)
    require(sha256(data_path) == manifest["data_manifest_sha256"], "Data manifest changed since inference")
    require(data["dataset"] in {"swe_bench_formatted", "Partha117/swe_bench_formatted"},
            "Full run must use standard SWE2294, not the author's Lite labels")
    require(data["dataset_rows"] == FULL_COUNT and data.get("dataset_split", "test") == "test"
            and data["dataset_revision"] == "dffcc648c8b2fda4b0056fa67f841e8aaabb0a92",
            "Full dataset count, revision or split differs")
    require(set(data["inference_input_fields"]) == INPUT_FIELDS, "Prepared input allowlist differs")
    records_path, gold_path = (_path(project, config[key]) for key in ("records", "gold"))
    require(records_path.resolve() != gold_path.resolve(), "Inference inputs and gold are not separate")
    require(sha256(records_path) == data["records_sha256"] == manifest["records_sha256"], "Inference records changed")
    require(sha256(gold_path) == data["gold_sha256"], "Evaluation gold changed")
    records, gold = read_jsonl(records_path), read_jsonl(gold_path)
    require(len(records) == len(gold) == FULL_COUNT, "Full records/gold denominator differs")
    selected_path = _path(project, config.get("selection_manifest", data.get("selection_manifest_path", SELECTION_PATH)))
    require(selected_path.resolve() == _path(project, data["selection_manifest_path"]).resolve()
            and sha256(selected_path) == data["selection_manifest_sha256"], "Prepared selection file differs")
    selected = read_json(selected_path)
    require(selected["selection_sha256"] == SELECTION_SHA256
            and digest(selected["samples"]) == SELECTION_SHA256, "Frozen full2294 selection differs")
    require(selected["dataset_metadata_sha256"] == DATASET_METADATA_SHA256, "Selection dataset metadata differs")
    rows = _dataset_rows(project, data)
    gold_by_id = {row["instance_id"]: row for row in gold}
    require(len(gold_by_id) == FULL_COUNT, "Duplicate full gold identity")
    require([row["dataset_row_index"] for row in records] == list(range(FULL_COUNT)),
            "Full inputs are not every original row in order")
    samples = {item["instance_id"]: item for item in data["samples"]}
    require(len(samples) == len(data["samples"]) == FULL_COUNT, "Prepared snapshot identities differ")
    expected_ids, expected_selection = [], []
    for index, (record, row) in enumerate(zip(records, rows)):
        _valid_record(record)
        name = row["repo_name"].replace("/", "__") + "-" + str(row["issue_id"])
        expected_ids.append(name)
        compare_values(record, {"instance_id": name, "repo": row["repo_name"],
            "base_commit": row["before_fix_sha"], "problem_statement": row["body"],
            "dataset_row_index": index}, name + ".original_report")
        sample = samples[name]
        snapshot_path = Path(record["source_path"]).resolve().parent / "snapshot.json"
        compare_values(sample, {"instance_id": name, "repo": record["repo"],
            "base_commit": record["base_commit"], "dataset_row_index": index, "position": index + 1,
            "source_path": record["source_path"], "source_snapshot_manifest_path": str(snapshot_path),
            "problem_statement_sha256": hashlib.sha256(row["body"].encode("utf-8", errors="backslashreplace")).hexdigest(),
        }, name + ".prepared_source")
        require(sha256(snapshot_path) == sample["source_snapshot_manifest_sha256"],
                name + ": prepared snapshot manifest changed")
        snapshot = read_json(snapshot_path)
        require(snapshot["repository"] == record["repo"] and snapshot["commit"] == record["base_commit"]
                and len(snapshot["files"]) == sample["source_file_count"], name + ": prepared snapshot identity differs")
        labels = ast.literal_eval(row["updated_files"])
        require(isinstance(labels, list) and labels and all(isinstance(path, str) and path for path in labels),
                name + ": original standard SWE labels invalid")
        require(gold_by_id[name]["gold_files"] == labels and gold_by_id[name]["base_commit"] == record["base_commit"],
                name + ": standard SWE labels/source revision differ")
        expected_selection.append({"position": index + 1, "dataset_row": index,
            "repository": row["repo_name"], "issue_id": row["issue_id"], "before_fix_sha": row["before_fix_sha"],
            "query_sha256": hashlib.sha256(json.dumps({"body": row["body"]}, sort_keys=True).encode()).hexdigest(),
            "labels_sha256": hashlib.sha256(str(row["updated_files"]).encode("utf-8", errors="backslashreplace")).hexdigest()})
        require(sample["query_sha256"] == expected_selection[-1]["query_sha256"]
                and sample["labels_sha256"] == expected_selection[-1]["labels_sha256"], name + ": prepared report/label hashes differ")
    require(len(set(expected_ids)) == FULL_COUNT and [row["instance_id"] for row in gold] == expected_ids,
            "Full gold order or identities differ")
    require(expected_selection == selected["samples"], "Original reports/labels changed from frozen selection")
    if "instance_ids" in data:
        require(data["instance_ids"] == expected_ids, "Prepared manifest identity order differs")
    if "selection_sha256" in data:
        require(data["selection_sha256"] == SELECTION_SHA256, "Prepared selection digest differs")
    return records, gold, data


def _audit_identity(project, manifest):
    config = manifest["config"]
    require(manifest["author_commit"] == AUTHOR_COMMIT, "LocAgent author commit differs")
    require(manifest["config_sha256"] == digest(config), "Run config hash differs")
    require(tuple(config[key] for key in ("num_samples", "max_steps", "max_context_tokens", "max_new_tokens", "temperature", "seed"))
            == (2, 20, 32768, 2048, 1.0, 42), "Frozen author smoke generation settings differ")
    require(set(manifest["prediction_inputs"]) == INPUT_FIELDS, "Manifest input allowlist differs")
    require(sha256(project / "src/bug_localization/locagent.py") == manifest["adapter_sha256"],
            "Original inference adapter changed since run")
    implementation = manifest["implementation_sha256"]
    require(isinstance(implementation, dict) and bool(implementation), "Missing full-run implementation hashes")
    for relative, expected in implementation.items():
        require(sha256(_path(project, relative)) == expected, "Implementation changed since run: " + relative)
    require("identity" in manifest and digest(manifest["identity"]) == manifest["identity_sha256"],
            "Run identity digest differs")
    identity = manifest["identity"]
    require(identity["config"] == {key: value for key, value in config.items() if key != "server_manifest"},
            "Stable run config and manifest disagree")
    for key in set(identity) & set(manifest) - {"identity", "identity_sha256", "config", "model"}:
        require(identity[key] == manifest[key], "Run identity and manifest disagree: " + key)
    server = read_json(_path(project, config["server_manifest"]))
    require(identity["model"] and all(server.get(key) == value for key, value in identity["model"].items()),
            "Stable model identity and server manifest disagree")
    require(identity.get("pythonhashseed") == "0", "Replay hash seed is not deterministic")
    upstream = _path(project, config["author_checkout"])
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    require(head == AUTHOR_COMMIT and not subprocess.check_output(["git", "-C", str(upstream), "diff", "HEAD", "--"]),
            "Author source checkout is not the pinned clean revision")
    return author_protocol(upstream)


def audit(run_dir, project=PROJECT, *, partial=False):
    project, run_dir = Path(project).resolve(), Path(run_dir).resolve()
    report = {
        "status": "failed", "run_dir": str(run_dir), "mode": "partial" if partial else "full",
        "scope": "Committed cases only; no full benchmark metrics" if partial else "All 2294 frozen local swe_bench_formatted reports; local LocAgent adaptation",
        "selected_instances": FULL_COUNT, "full_run_complete": False, "checks": [], "errors": [],
        "audit_method": "Independent author protocol replay, actual source/model hashes, no graph unpickling or generated code execution",
    }
    try:
        manifest = read_json(run_dir / "manifest.json")
        config = manifest["config"]
        protocol = _audit_identity(project, manifest)
        report["checks"].append("pinned author source, config, implementation and run identity")
        records, gold, _ = audit_data(project, config, manifest)
        report["checks"].append("all2294 frozen identities, original full body-only reports and separate standard SWE labels")
        report["model"] = audit_model(project, config, manifest)
        report["checks"].append("pinned author 7B weights, Q4_K_M bytes, tokenizer, server and 32768 context")
        completed, case_reports = [], []
        expected_ids = {row["instance_id"] for row in records}
        terminal_paths = list((run_dir / "cases").glob("*/terminal.json"))
        require(all(path.parent.name in expected_ids for path in terminal_paths), "Unexpected terminal case identity")
        for record in records:
            case = run_dir / "cases" / record["instance_id"]
            terminal_path = case / "terminal.json"
            if not terminal_path.exists():
                continue
            terminal = read_json(terminal_path)
            prediction = read_json(case / "prediction.json")
            result = audit_case(run_dir, record, prediction, config, manifest["model"]["model_alias"], protocol)
            compare_values(terminal, {
                "instance_id": record["instance_id"], "base_commit": record["base_commit"],
                "dataset_row_index": record["dataset_row_index"], "position": record["dataset_row_index"] + 1,
                "status": prediction["status"], "identity_sha256": manifest["identity_sha256"],
                "prediction_sha256": sha256(case / "prediction.json"),
                "audit_sha256": sha256(case / "audit.json"),
            }, record["instance_id"] + ".terminal")
            require(read_json(case / "audit.json") == result, "Saved independent case audit differs")
            require(isinstance(terminal["elapsed_seconds"], (int, float))
                    and 0 <= terminal["elapsed_seconds"] < float("inf"), "Invalid terminal elapsed time")
            completed.append(prediction)
            case_reports.append({key: value for key, value in result.items() if key not in {"artifacts_sha256", "samples"}})
        report["completed_instances"] = len(completed)
        report["pending_instances"] = FULL_COUNT - len(completed)
        report["successful_instances"] = sum(row["status"] == "ok" for row in completed)
        report["failed_instances"] = sum(row["status"] == "failed" for row in completed)
        report["cases"] = case_reports
        report["checks"].append("committed case snapshots, graph coverage/hashes, both raw trajectories and independently fused predictions")
        if partial:
            report["status_note"] = "Passed means committed artifacts are consistent; this partial audit never certifies full-run completion or full metrics"
        else:
            require(len(completed) == FULL_COUNT, "Full audit requires 2294 committed cases; use --partial while running")
            aggregate = read_jsonl(run_dir / "predictions.jsonl")
            require(aggregate == completed, "Aggregate predictions differ from ordered committed case predictions")
            metrics = independent_metrics(completed, gold)
            compare_values(read_json(run_dir / "evaluation.json"), metrics, "evaluation")
            failed_count = sum(row["status"] == "failed" for row in completed)
            summary_expected = {
                "metrics": metrics["metrics"], "denominator": FULL_COUNT,
                "selected_samples": FULL_COUNT, "attempted_samples": FULL_COUNT, "pending_samples": 0,
                "successful_samples": FULL_COUNT - failed_count, "failed_samples": failed_count,
                "status": "completed_with_failures" if failed_count else "completed", "is_final": True,
                "identity_sha256": manifest["identity_sha256"],
                "requested_trajectories": FULL_COUNT * config["num_samples"],
                **{key: sum(row[key] for row in completed) for key in (
                    "successful_trajectories", "valid_trajectories", "tool_calls", "tool_errors", "parse_errors")},
            }
            compare_values(read_json(run_dir / "summary.json"), summary_expected, "summary")
            report["independent_evaluation"] = metrics
            report["full_run_complete"] = True
            report["status_note"] = "All scheduled cases are terminal; every failed prediction remains zero in the full2294 denominator"
            report["checks"].append("full-denominator Hit@1/3/5, all-gold coverage, MRR and AP independently recomputed")
        report["identity_sha256"] = manifest["identity_sha256"]
        report["status"] = "passed"
    except Exception as error:
        report["errors"].append({"type": type(error).__name__, "message": str(error)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Audit committed cases only; do not publish full metrics")
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir, partial=args.partial)
    target = args.audit_output or args.run_dir / ("audit_partial.json" if args.partial else "audit.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"status": result["status"], "mode": result["mode"], "audit": str(target.resolve()),
                      "completed_instances": result.get("completed_instances"),
                      "pending_instances": result.get("pending_instances"), "errors": result["errors"]},
                     ensure_ascii=True, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
