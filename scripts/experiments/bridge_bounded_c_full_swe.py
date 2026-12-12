"""Overlap immutable-input scoring with the parent source-integrity reread.

The scoring stage has its own truthful protocol and checkpoints. No results are
published into the parent run until the parent verification completes; promotion
retains links to the actual execution protocol and byte-preserved score records.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts/experiments/run_bounded_c_full_swe.py"
FINAL_METADATA = {"prepared_index_sha256", "sources_manifest_sha256"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError("File digest differs: " + str(path))
    return read(path)


def merge_hashes(target, incoming):
    for path, value in incoming.items():
        if path in target and target[path] != value:
            raise ValueError("Conflicting source identities: " + path)
        target[path] = value


def readonly_link(source, target):
    """Hard links are only read by this workflow; chmod would alter the parent."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not os.path.samefile(source, target):
            raise ValueError("Stage input is not the parent's hard link: " + str(target))
    else:
        os.link(source, target)


def core(protocol):
    return {k: v for k, v in protocol.items() if k not in FINAL_METADATA}


def prepare_stage(parent, expected_reports=2294, gpu=None):
    stage = parent / "scoring_stage"
    stage.mkdir(exist_ok=True)
    initial_path = stage / "parent_protocol_initial.json"
    if initial_path.exists():
        initial = read(initial_path)
        if core(read(parent / "protocol.json")) != core(initial):
            raise ValueError("Parent scientific protocol changed while preparing stage")
    else:
        initial = read(parent / "protocol.json")
        save(initial_path, initial)
    selected = read(parent / "selection.json")
    samples = selected["samples"]
    if len(samples) != expected_reports or [s["position"] for s in samples] != list(range(1, expected_reports+1)):
        raise ValueError("Incomplete parent selection")
    expected_names = {f"{p:04d}.json" for p in range(1, expected_reports+1)}
    if {p.name for p in (parent / "prepared").glob("*.json")} != expected_names:
        raise ValueError("Parent prepared inputs are not complete")
    entries, sources = [], {}
    merge_hashes(sources, initial["files_sha256"])
    for sample in samples:
        position = sample["position"]
        source = parent / "prepared" / f"{position:04d}.json"
        checksum = source.with_suffix(".sha256")
        expected = checksum.read_text().strip()
        item = checked(source, expected)
        for key in ("position", "dataset_row", "repository", "issue_id", "before_fix_sha"):
            if item[key] != sample[key]:
                raise ValueError("Prepared identity differs: " + str(position))
        readonly_link(source, stage / "prepared" / source.name)
        readonly_link(checksum, stage / "prepared" / checksum.name)
        merge_hashes(sources, item["source_hashes"])
        entries.append({"position": position, "dataset_row": item["dataset_row"],
                        "partition": item["partition"], "status": item["status"], "mode": item["mode"],
                        "path": "prepared/" + source.name, "sha256": expected})
    index_path, manifest_path = stage / "prepared_index.json", stage / "sources_sha256.json"
    stage_protocol = dict(initial)
    stage_protocol.update(execution_role="Immutable scoring stage while parent independently verifies all original sources",
                          sources_manifest="sources_sha256.json")
    override = None
    if gpu is not None:
        if type(gpu) is not int or gpu < 0:
            raise ValueError("Physical GPU override must be a nonnegative integer")
        override = {"planned_physical_gpu": initial["config"]["physical_gpu"],
                    "actual_physical_gpu": gpu,
                    "reason": "Explicit --gpu override to use available device memory without stopping other jobs"}
        stage_protocol["config"] = initial["config"] | {"physical_gpu": gpu}
        stage_protocol["execution_gpu_override"] = override
    execution = stage / "execution.json"
    if execution.exists():
        saved = read(execution)
        if saved["controller_sha256"] != digest(Path(__file__)):
            raise ValueError("Bridge implementation changed since stage was frozen")
        if checked(index_path, saved["prepared_index_sha256"]) != entries:
            raise ValueError("Stage prepared index changed")
        if checked(manifest_path, saved["sources_manifest_sha256"]) != sources:
            raise ValueError("Stage source identity set changed")
        if checked(stage / "selection.json", saved["selection_sha256"]) != selected:
            raise ValueError("Stage selection changed")
        existing_protocol = checked(stage / "protocol.json", saved["scoring_protocol_sha256"])
        stage_protocol.update(prepared_index_sha256=digest(index_path),
                              sources_manifest_sha256=digest(manifest_path))
        if existing_protocol != stage_protocol:
            raise ValueError("Stage protocol changed")
        if saved.get("execution_gpu_override") != override:
            raise ValueError("Stage execution GPU declaration changed")
        return stage
    save(index_path, entries)
    save(manifest_path, sources)
    save(stage / "selection.json", selected)
    stage_protocol.update(prepared_index_sha256=digest(index_path),
                          sources_manifest_sha256=digest(manifest_path))
    save(stage / "protocol.json", stage_protocol)
    save(execution, {"parent": str(parent), "prepared_reports": expected_reports,
                     "controller_sha256": digest(Path(__file__)),
                     "parent_initial_protocol_sha256": digest(initial_path),
                     "prepared_index_sha256": digest(index_path), "sources_manifest_sha256": digest(manifest_path),
                     "selection_sha256": digest(stage / "selection.json"),
                     "scoring_protocol_sha256": digest(stage / "protocol.json"),
                     "execution_gpu_override": override,
                     "inputs": "Hard links consumed read-only; no source file chmod or rewrite",
                     "created_unix": time.time()})
    return stage


def validate_stage_protocol(initial, stage_protocol, execution):
    """Only an explicitly recorded physical device selection may differ."""
    expected = core(initial)
    actual = core(stage_protocol)
    actual.pop("execution_role", None)
    override = actual.pop("execution_gpu_override", None)
    if override != execution.get("execution_gpu_override"):
        raise ValueError("Stage protocol and execution GPU declarations differ")
    if override is not None:
        if (set(override) != {"planned_physical_gpu", "actual_physical_gpu", "reason"} or
                override["planned_physical_gpu"] != initial["config"]["physical_gpu"] or
                type(override["actual_physical_gpu"]) is not int or override["actual_physical_gpu"] < 0 or
                not isinstance(override["reason"], str) or not override["reason"].strip()):
            raise ValueError("Invalid declared physical GPU override")
        expected["config"] = initial["config"] | {"physical_gpu": override["actual_physical_gpu"]}
    if actual != expected:
        raise ValueError("Scoring scientific protocol changed beyond declared physical GPU selection")
    return stage_protocol["config"]["physical_gpu"]


def parent_verified(parent, prepare_pid=None):
    error = parent / "error.json"
    if error.exists() and read(error).get("action") == "prepare":
        raise ValueError("Parent source verification reported an error; see error.json")
    path = parent / "preparation.json"
    if path.exists():
        if read(path)["status"] != "passed":
            raise ValueError("Parent preparation did not pass")
        return True
    if prepare_pid is not None:
        try:
            os.kill(prepare_pid, 0)
        except ProcessLookupError as exc:
            raise RuntimeError("Parent preparation exited without a successful verification record") from exc
    return False


def status(parent, state, **extra):
    data = {"stage": state, "controller": "bridge_bounded_c_full_swe", "updated_unix": time.time(), **extra}
    progress = parent / "scoring_stage/progress.json"
    if progress.exists():
        data["scoring_progress"] = read(progress)
    save(parent / "controller_status.json", data)
    print(json.dumps(data, ensure_ascii=False), flush=True)


def promote(parent, stage):
    if not parent_verified(parent):
        raise ValueError("Parent source verification must pass before promotion")
    execution = read(stage / "execution.json")
    initial = checked(stage / "parent_protocol_initial.json", execution["parent_initial_protocol_sha256"])
    stage_protocol = checked(stage / "protocol.json", execution["scoring_protocol_sha256"])
    final = read(parent / "protocol.json")
    if core(initial) != core(final):
        raise ValueError("Final parent scientific protocol differs from the actual scoring protocol")
    actual_gpu = validate_stage_protocol(initial, stage_protocol, execution)
    entries = checked(stage / "prepared_index.json", stage_protocol["prepared_index_sha256"])
    stage_progress = read(stage / "progress.json")
    if (stage_progress.get("stage") != "scoring_complete" or
            stage_progress.get("completed") != len(entries) or stage_progress.get("expected") != len(entries)):
        raise ValueError("Scoring stage is not complete")
    parent_entries = checked(parent / "prepared_index.json", final["prepared_index_sha256"])
    if entries != parent_entries:
        raise ValueError("Final parent and stage prepared indexes differ")
    sources = checked(stage / "sources_sha256.json", stage_protocol["sources_manifest_sha256"])
    parent_sources = checked(parent / final["sources_manifest"], final["sources_manifest_sha256"])
    if any(parent_sources.get(path) != sha for path, sha in sources.items()):
        raise ValueError("Stage provenance is not an exact subset of the verified parent manifest")
    if read(parent / "selection.json") != checked(stage / "selection.json", execution["selection_sha256"]):
        raise ValueError("Parent selection changed")
    parent_sha, stage_sha = digest(parent / "protocol.json"), digest(stage / "protocol.json")
    for entry in entries:
        prepared = parent / entry["path"]
        checked(prepared, entry["sha256"])
        if not os.path.samefile(prepared, stage / entry["path"]):
            raise ValueError("Stage prepared hard link changed")
        source = stage / "scored" / f"{entry['position']:04d}.json"
        source_sha = source.with_suffix(".sha256").read_text().strip()
        result = checked(source, source_sha)
        if result["prepared_sha256"] != entry["sha256"] or result["protocol_sha256"] != stage_sha:
            raise ValueError("Scoring record is bound to another actual execution input")
        if result.get("physical_gpu") != actual_gpu:
            raise ValueError("Scoring record physical GPU differs from its execution declaration")
        for key in ("position", "dataset_row", "partition", "status"):
            if result[key] != entry[key]:
                raise ValueError("Scoring identity changed")
        transported = result | {"protocol_sha256": parent_sha,
                                "scoring_result_file": str(source.relative_to(parent)),
                                "scoring_result_sha256": source_sha,
                                "scoring_protocol_sha256": stage_sha}
        target = parent / "scored" / source.name
        if target.exists() and read(target) != transported:
            raise ValueError("Refuse to replace differing parent scoring result")
        save(target, transported)
        if {k: v for k, v in read(target).items() if k not in (
                "scoring_result_file", "scoring_result_sha256", "scoring_protocol_sha256", "protocol_sha256")} != {
                k: v for k, v in result.items() if k != "protocol_sha256"}:
            raise ValueError("Promotion changed score values or metadata")
        target.with_suffix(".sha256").write_text(digest(target) + "\n")
    model = stage / "model_identity.json"
    if model.exists():
        value = read(model)
        if value["identity"] != final["model_identity"]:
            raise ValueError("Executed scorer identity differs from final parent")
        if value.get("physical_gpu") != actual_gpu:
            raise ValueError("Executed model physical GPU differs from its execution declaration")
        if (parent / model.name).exists() and read(parent / model.name) != value:
            raise ValueError("Parent model identity differs")
        save(parent / model.name, value)
    save(parent / "bridge_verification.json", {
        "status": "passed", "promoted_reports": len(entries), "source_manifest_subset_files": len(sources),
        "parent_source_verification_passed": True, "identical_scientific_protocol": True,
        "identical_prepared_index": True, "all_score_values_preserved": True,
        "actual_execution_provenance_preserved": True, "parent_protocol_sha256": parent_sha,
        "execution_gpu_override": execution.get("execution_gpu_override"),
        "scoring_protocol_sha256": stage_sha, "bridge_execution_sha256": digest(stage / "execution.json"),
        "controller_sha256": digest(Path(__file__))})
    save(parent / "progress.json", stage_progress | {"bridge_verified": True,
                                              "actual_scoring_stage": "scoring_stage"})


def run(parent, prepare_pid=None, gpu=None):
    with (parent / "bridge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status(parent, "preparing_stage")
        stage = prepare_stage(parent, gpu=gpu)
        config = read(stage / "protocol.json")["config"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(config["physical_gpu"]),
                   OMP_NUM_THREADS=str(config["cpu_threads"]), MKL_NUM_THREADS=str(config["cpu_threads"]),
                   TOKENIZERS_PARALLELISM="false")
        command = [str(ROOT / ".venv/bin/python"), str(RUNNER), "run", "--output", str(stage)]
        with (parent / "run.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    verified = parent_verified(parent, prepare_pid)
                    status(parent, "scoring", worker_pid=process.pid, parent_sources_verified=verified)
                    time.sleep(15)
                if process.returncode:
                    raise RuntimeError(f"Scoring stage failed with exit {process.returncode}; see run.log")
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
        while not parent_verified(parent, prepare_pid):
            status(parent, "awaiting_source_verification")
            time.sleep(15)
        promote(parent, stage)
        status(parent, "evaluating")
        with (parent / "evaluate.log").open("a") as log:
            subprocess.run([str(ROOT / ".venv/bin/python"), str(RUNNER), "evaluate", "--output", str(parent)],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if read(parent / "verification.json")["status"] != "passed":
            raise ValueError("Final evaluation failed verification")
        status(parent, "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-pid", type=int)
    parser.add_argument("--gpu", type=int, help="Explicit physical GPU override; retains logical cuda:0 and all scientific settings")
    args = parser.parse_args()
    parent = args.output.resolve()
    try:
        run(parent, args.prepare_pid, args.gpu)
    except BaseException:
        status(parent, "failure", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
