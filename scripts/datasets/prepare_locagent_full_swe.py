"""Prepare the frozen SWE 2294 body-only LocAgent cohort from local artifacts.

The formatted dataset body is copied verbatim into problem_statement. It is
not claimed to be the official SWE-bench raw problem_statement. Labels remain
in a separate evaluation file and are never added to the six-field input.
Only existing source snapshots are accepted; preparation performs no downloads
and leaves full source-content verification to the runner before each case.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from bug_localization.bm25 import prepare_report
from bug_localization.snapshot import sha256_file


EXPECTED_ROWS = 2294
DATASET = "Partha117/swe_bench_formatted"
DATASET_REVISION = "dffcc648c8b2fda4b0056fa67f841e8aaabb0a92"
DATASET_RELATIVE_PATH = Path("datasets/swe_bench_formatted/test")
SELECTION_RELATIVE_PATH = Path("configs/experiments/selections/swe_full2294_20261118.json")
METADATA_SHA256 = "439cbd4e577f0ccab3eb4aa9f46882d93595c212b76ab8fe29b940b3abddab5e"
SELECTION_SHA256 = "59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539"
INPUT_FIELDS = (
    "instance_id", "repo", "base_commit", "problem_statement",
    "source_path", "dataset_row_index",
)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def selection_entry(row, position, dataset_row):
    """Match vector.select_reports and the existing full2294 fingerprints."""
    return {
        "position": position,
        "dataset_row": dataset_row,
        "repository": row["repo_name"],
        "issue_id": row["issue_id"],
        "before_fix_sha": row["before_fix_sha"],
        "query_sha256": sha256_bytes(json.dumps({"body": row.get("body")}, sort_keys=True).encode()),
        "labels_sha256": sha256_bytes(str(row.get("updated_files")).encode()),
    }


def validate_selection(rows, selection, metadata_sha256):
    if metadata_sha256 != METADATA_SHA256 or selection.get("dataset_metadata_sha256") != metadata_sha256:
        raise ValueError("Formatted SWE dataset metadata differs from the frozen cohort")
    if len(rows) != EXPECTED_ROWS or len(selection.get("samples", [])) != EXPECTED_ROWS:
        raise ValueError("The full SWE cohort must retain all 2294 rows")
    entries = [selection_entry(row, i + 1, i) for i, row in enumerate(rows)]
    checksum = sha256_bytes(json.dumps(entries, sort_keys=True).encode())
    if (entries != selection["samples"] or checksum != SELECTION_SHA256
            or selection.get("selection_sha256") != checksum):
        raise ValueError("Frozen SWE identities, order, body text, or labels changed")
    identities = {(row["repo_name"], row["issue_id"]) for row in rows}
    if len(identities) != EXPECTED_ROWS:
        raise ValueError("Duplicate repository/issue identities in the frozen cohort")
    return entries


def safe_relative_path(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or str(path) != value:
        raise ValueError("Unsafe or noncanonical relative path: " + value)
    return path


def cached_snapshot(project, repository, commit):
    """Read identity and inventory only; never invoke get_snapshot/downloads."""
    if not isinstance(repository, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid source repository")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("A full pre-fix commit is required")
    base = Path(project) / "repos" / repository / commit
    source = base / "source"
    manifest_path = base / "snapshot.json"
    if not source.is_dir() or not manifest_path.is_file():
        raise ValueError("Existing verified source snapshot is required; no download: " + str(base))
    raw = manifest_path.read_bytes()
    snapshot = json.loads(raw)
    if snapshot.get("repository") != repository or snapshot.get("commit") != commit:
        raise ValueError("Cached source snapshot identity differs: " + str(manifest_path))
    if not isinstance(snapshot.get("files"), dict) or not snapshot["files"]:
        raise ValueError("Cached source snapshot has no file inventory: " + str(manifest_path))
    return source.resolve(), manifest_path.resolve(), snapshot, sha256_bytes(raw)


def prepare_sample(project, row, entry):
    repository, issue_id, commit = row["repo_name"], row["issue_id"], row["before_fix_sha"]
    if type(issue_id) is not int or issue_id < 1:
        raise ValueError("Expected a positive local SWE issue_id")
    _, gold_files, _ = prepare_report(row, {
        "repository": repository, "issue_id": issue_id, "query_fields": ["body"],
    })
    if not isinstance(row.get("body"), str) or not row["body"].strip():
        raise ValueError("Frozen report body is empty or not text")
    if len(gold_files) != len(set(gold_files)):
        raise ValueError("Frozen gold contains duplicate paths")
    for path in gold_files:
        safe_relative_path(path)
    source, source_manifest_path, snapshot, source_manifest_sha256 = cached_snapshot(project, repository, commit)
    instance_id = repository.replace("/", "__") + "-" + str(issue_id)
    record = {
        "instance_id": instance_id,
        "repo": repository,
        "base_commit": commit,
        "problem_statement": row["body"],
        "source_path": str(source),
        "dataset_row_index": entry["dataset_row"],
    }
    if tuple(record) != INPUT_FIELDS:
        raise ValueError("Inference input field allowlist changed")
    # Missing pre-fix targets remain in gold and in the full denominator.
    missing = [path for path in gold_files if path not in snapshot["files"]]
    gold = {
        "instance_id": instance_id,
        "base_commit": commit,
        "dataset_row_index": entry["dataset_row"],
        "gold_files": gold_files,
        "label_source": "Frozen swe_bench_formatted updated_files, validated against full2294 labels_sha256; same as other local full2294 baselines",
        "missing_from_snapshot_manifest": missing,
    }
    sample = {
        "position": entry["position"],
        "instance_id": instance_id,
        "dataset_row_index": entry["dataset_row"],
        "repo": repository,
        "base_commit": commit,
        "source_path": str(source),
        "source_snapshot_manifest_path": str(source_manifest_path),
        "source_snapshot_manifest_sha256": source_manifest_sha256,
        "source_file_count": len(snapshot["files"]),
        "source_python_file_count": sum(path.endswith(".py") for path in snapshot["files"]),
        "source_archive_sha256": snapshot.get("archive_sha256"),
        "source_url": snapshot.get("source_url"),
        "problem_statement_sha256": sha256_bytes(row["body"].encode()),
        "query_sha256": entry["query_sha256"],
        "labels_sha256": entry["labels_sha256"],
    }
    return record, gold, sample


def write_verified(path, content):
    """Idempotent writes preserve an existing artifact if its bytes differ."""
    encoded = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError("Existing preparation artifact differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".preparing")
    with temporary.open("xb") as handle:
        handle.write(encoded)
    temporary.replace(path)


def prepare(project=PROJECT, output=None):
    from datasets import load_from_disk

    project = Path(project).resolve()
    output = Path(output or project / "datasets/locagent_full_swe").resolve()
    dataset_path = project / DATASET_RELATIVE_PATH
    metadata_path = dataset_path / "dataset_info.json"
    state_path = dataset_path / "state.json"
    selection_path = project / SELECTION_RELATIVE_PATH
    metadata_sha256 = sha256_file(metadata_path)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    rows = load_from_disk(str(dataset_path))
    entries = validate_selection(rows, selection, metadata_sha256)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    data_files = []
    for entry in state["_data_files"]:
        relative = safe_relative_path(entry["filename"])
        path = dataset_path / relative
        if not path.is_file() or not path.resolve().is_relative_to(dataset_path.resolve()):
            raise ValueError("Dataset data file is missing or escapes its directory")
        data_files.append({"path": str(path.resolve()), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    if not data_files:
        raise ValueError("No raw formatted dataset files were recorded")

    records, gold, samples = [], [], []
    for row, entry in zip(rows, entries):
        record, labels, sample = prepare_sample(project, row, entry)
        records.append(record)
        gold.append(labels)
        samples.append(sample)
    if len({r["instance_id"] for r in records}) != EXPECTED_ROWS:
        raise ValueError("The exported full cohort has missing or duplicate instances")

    records_path, gold_path = output / "records.jsonl", output / "gold.jsonl"
    records_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    gold_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold)
    git_head = subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "protocol": "locagent_swe_full2294_body_only_v1",
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_split": "test",
        "dataset_rows": EXPECTED_ROWS,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_metadata_path": str(metadata_path.resolve()),
        "dataset_metadata_sha256": metadata_sha256,
        "dataset_state_path": str(state_path.resolve()),
        "dataset_state_sha256": sha256_file(state_path),
        "raw_source_files": data_files,
        "selection_manifest_path": str(selection_path.resolve()),
        "selection_manifest_sha256": sha256_file(selection_path),
        "selection_sha256": selection["selection_sha256"],
        "selection": selection["selection_rule"],
        "project_counts": dict(Counter(r["repo"] for r in records)),
        "unique_source_snapshots": len({(r["repo"], r["base_commit"]) for r in records}),
        "instance_id_policy": "repo.replace('/', '__') + '-' + str(local issue_id); not an asserted author/official PR instance ID",
        "instance_ids": [r["instance_id"] for r in records],
        "inference_input_fields": list(INPUT_FIELDS),
        "report_source": "Verbatim local swe_bench_formatted body; no cleanup, deduplication, title concatenation, or report substitution",
        "original_official_problem_statement": False,
        "input_boundary": "Only body as problem_statement plus repo/base_commit/source identity; no formatted title, patches, hints, or gold",
        "source_protocol": "Existing complete pre-fix source snapshots only; missing snapshots fail preparation; no downloads or source modifications",
        "source_verification": "Preparation checks cached snapshot identity and hashes snapshot.json; runner must rehash every source file against that inventory before each case",
        "source_code_execution": False,
        "gold_source": "Frozen swe_bench_formatted updated_files, using the same validated labels as local SWE2294 baselines; no Lite patch replacement or label filtering",
        "gold_files": sum(len(g["gold_files"]) for g in gold),
        "gold_cases_missing_from_snapshot_manifest": sum(bool(g["missing_from_snapshot_manifest"]) for g in gold),
        "gold_files_missing_from_snapshot_manifest": sum(len(g["missing_from_snapshot_manifest"]) for g in gold),
        "evaluation_scope": "All 2294 frozen local formatted SWE rows, including development rows; local LocAgent adaptation, not author Lite274 or official raw SWE scores",
        "development_rows": selection.get("development_rows", []),
        "cohort_note": selection.get("cohort_note"),
        "records_path": str(records_path),
        "records_sha256": sha256_bytes(records_text.encode()),
        "gold_path": str(gold_path),
        "gold_sha256": sha256_bytes(gold_text.encode()),
        "preparation_git_head": git_head,
        "preparation_script_path": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "samples": samples,
    }
    artifacts = {
        records_path: records_text,
        gold_path: gold_text,
        output / "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    }
    # Validate every existing output before writing any new artifact.
    for path, content in artifacts.items():
        if path.exists() and path.read_bytes() != content.encode("utf-8"):
            raise ValueError("Existing preparation artifact differs: " + str(path))
    for path, content in artifacts.items():
        write_verified(path, content)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "datasets/locagent_full_swe")
    args = parser.parse_args()
    result = prepare(output=args.output)
    print(json.dumps({
        "manifest": str(args.output.resolve() / "manifest.json"),
        "instances": result["dataset_rows"],
        "unique_source_snapshots": result["unique_source_snapshots"],
        "selection_sha256": result["selection_sha256"],
        "records_sha256": result["records_sha256"],
        "gold_sha256": result["gold_sha256"],
        "gold_files_missing_from_snapshot_manifest": result["gold_files_missing_from_snapshot_manifest"],
    }, ensure_ascii=False, indent=2))
