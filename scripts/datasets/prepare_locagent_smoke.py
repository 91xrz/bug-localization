"""Prepare two pinned, real LocAgent reports and untouched pre-fix source trees.

Inference records contain only the original problem statement and source
identity. Repair patches and labels are retained separately for evaluation.
No code from the benchmark repositories is imported, built, or executed.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
from urllib.request import Request, urlopen


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from bug_localization.snapshot import get_snapshot, sha256_file


DATASET = "czlll/SWE-bench_Lite"
REVISION = "97f9af8814fe7eb15dcd9b2abaa9010e1eadda63"
PARQUET = "test-00000-of-00001.parquet"
PARQUET_SHA256 = "008ac523001de665d3f1e4f4179587dcd68dd7b2f2d5bd878a5385e3e938b59d"
PARQUET_BYTES = 1_060_864
DATASET_ROWS = 274
INSTANCE_IDS = ("psf__requests-1963", "psf__requests-2148")
INPUT_FIELDS = (
    "instance_id", "repo", "base_commit", "problem_statement",
    "source_path", "dataset_row_index",
)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def write_verified(path, text):
    """Idempotent preparation refuses to replace an existing, different artifact."""
    encoded = text.encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise ValueError(f"Existing preparation artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".preparing")
    if temporary.exists():
        raise ValueError(f"Incomplete preparation artifact exists: {temporary}")
    temporary.write_bytes(encoded)
    temporary.replace(path)


def download_dataset(path):
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/data/{PARQUET}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".part")
        if temporary.exists():
            raise ValueError(f"Incomplete dataset download exists: {temporary}")
        request = Request(url, headers={"User-Agent": "bug-localization-locagent-smoke"})
        size = 0
        with urlopen(request, timeout=45) as response, temporary.open("xb") as handle:
            while chunk := response.read(256 * 1024):
                size += len(chunk)
                if size > PARQUET_BYTES:
                    raise ValueError("Dataset download exceeds the pinned file size")
                handle.write(chunk)
        if size != PARQUET_BYTES or sha256_file(temporary) != PARQUET_SHA256:
            raise ValueError("Downloaded dataset differs from the pinned artifact")
        temporary.replace(path)
    if path.stat().st_size != PARQUET_BYTES or sha256_file(path) != PARQUET_SHA256:
        raise ValueError("Local dataset differs from the pinned author test split")
    return url


def patch_gold_files(patch):
    """Read only production-patch old paths; reject absent/new-file targets."""
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError("Author row has no production patch")
    paths = []
    for block in re.split(r"(?m)^diff --git ", patch)[1:]:
        old_headers = [line[4:] for line in block.splitlines() if line.startswith("--- ")]
        if len(old_headers) != 1:
            raise ValueError("Expected exactly one original-file header per patch block")
        header = old_headers[0]
        parsed = shlex.split(header)
        if len(parsed) != 1 or not parsed[0].startswith("a/"):
            raise ValueError("Smoke selection requires existing pre-fix production files")
        path = parsed[0][2:]
        pure = PurePosixPath(path)
        if not path or pure.is_absolute() or ".." in pure.parts or "\\" in path:
            raise ValueError("Unsafe patch path")
        if path not in paths:
            paths.append(path)
    if not paths:
        raise ValueError("No production-file labels in the author patch")
    return paths


def prepare(project=PROJECT, output=None):
    import pyarrow.parquet as pq

    project = Path(project).resolve()
    output = Path(output or project / "datasets/locagent_smoke").resolve()
    parquet_path = output / "upstream" / PARQUET
    url = download_dataset(parquet_path)
    rows = pq.read_table(parquet_path).to_pylist()
    if len(rows) != DATASET_ROWS:
        raise ValueError("Author dataset row count differs from the pinned 274 records")

    selected = [(i, row) for i, row in enumerate(rows) if row["instance_id"] in INSTANCE_IDS]
    if [row["instance_id"] for _, row in selected] != list(INSTANCE_IDS):
        raise ValueError("Fixed instances are missing, duplicated, or reordered")

    records, gold_records, sample_manifests = [], [], []
    for row_index, row in selected:
        if not isinstance(row["problem_statement"], str) or not row["problem_statement"].strip():
            raise ValueError("Original author problem statement is empty")
        source, snapshot = get_snapshot(project, row["repo"], row["base_commit"])
        gold_files = patch_gold_files(row["patch"])
        if any(path not in snapshot["files"] or not (source / path).is_file() for path in gold_files):
            raise ValueError("Selected gold file does not exist in the pinned pre-fix source tree")
        source_path = str(source.resolve())
        record = {
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "problem_statement": row["problem_statement"],
            "source_path": source_path,
            "dataset_row_index": row_index,
        }
        if tuple(record) != INPUT_FIELDS:
            raise ValueError("Inference-input allowlist changed")
        records.append(record)
        gold_records.append({
            "instance_id": row["instance_id"],
            "base_commit": row["base_commit"],
            "gold_files": gold_files,
            "label_source": "author production patch original paths; test_patch excluded",
        })

        # Keep every original field in a separate audit artifact, never the input.
        raw_name = f"audit/{row['instance_id']}.author-row.json"
        raw_path = output / raw_name
        write_verified(raw_path, json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        inventory_name = f"audit/{row['instance_id']}.source-inventory.json"
        inventory_path = output / inventory_name
        write_verified(inventory_path, json.dumps(snapshot["files"], sort_keys=True, indent=2) + "\n")
        sample_manifests.append({
            "instance_id": row["instance_id"],
            "dataset_row_index": row_index,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "source_path": source_path,
            "source_file_count": len(snapshot["files"]),
            "source_python_file_count": sum(name.endswith(".py") for name in snapshot["files"]),
            "source_inventory_path": inventory_name,
            "source_inventory_sha256": sha256_file(inventory_path),
            "source_files_digest": digest_json(snapshot["files"]),
            "source_snapshot_manifest_sha256": sha256_file(source.parent / "snapshot.json"),
            "source_archive_sha256": snapshot.get("archive_sha256"),
            "source_url": snapshot["source_url"],
            "author_row_path": raw_name,
            "author_row_sha256": sha256_file(raw_path),
            "problem_statement_sha256": hashlib.sha256(row["problem_statement"].encode()).hexdigest(),
            "gold_files": gold_files,
            "all_gold_present_before_fix": True,
        })

    inputs_path = output / "records.jsonl"
    gold_path = output / "gold.jsonl"
    write_verified(inputs_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    write_verified(gold_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in gold_records))
    git_head = subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "protocol": "locagent_author_lite_requests_smoke_v1",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "dataset_split": "test",
        "dataset_rows": DATASET_ROWS,
        "dataset_file": str(parquet_path),
        "dataset_file_url": url,
        "dataset_file_sha256": PARQUET_SHA256,
        "dataset_file_bytes": PARQUET_BYTES,
        "selection": "First two Requests records in the pinned author test split; fixed before inference",
        "instance_ids": list(INSTANCE_IDS),
        "inference_input_fields": list(INPUT_FIELDS),
        "input_boundary": "Only original problem_statement plus repo/base_commit/source identity; no patch, test_patch, hints, or gold",
        "source_protocol": "Complete unmodified GitHub archive at author base_commit; existing verified snapshots reused",
        "source_code_execution": False,
        "evaluation_scope": "Two-instance functional smoke test, not a full benchmark result",
        "records_path": str(inputs_path),
        "records_sha256": sha256_file(inputs_path),
        "gold_path": str(gold_path),
        "gold_sha256": sha256_file(gold_path),
        "preparation_git_head": git_head,
        "preparation_script_sha256": sha256_file(Path(__file__)),
        "samples": sample_manifests,
    }
    write_verified(output / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "datasets/locagent_smoke")
    args = parser.parse_args()
    result = prepare(output=args.output)
    print(json.dumps({
        "manifest": str(args.output.resolve() / "manifest.json"),
        "instances": [{key: sample[key] for key in (
            "instance_id", "dataset_row_index", "source_python_file_count", "gold_files"
        )} for sample in result["samples"]],
    }, ensure_ascii=False, indent=2))
