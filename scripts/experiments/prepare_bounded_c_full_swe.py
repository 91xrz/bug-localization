"""Prepare full SWE inputs for fixed-AB, raw-versus-bounded C comparison.

This CPU-only step preserves the audited development500 scores, reuses verified
FULL chunk scores for matching evidence on remaining reports, and prepares only
the missing evidence for subsequent inference. Old FULL rankings are not outputs.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/retrieval"),
               str(ROOT / "scripts/analysis"), str(ROOT / "scripts/experiments")]
from bug_localization.evidence_packets import file_packets
from bug_localization.lightweight_hypothesis import normalize
from bug_localization.snapshot import sha256_file
from bounded_c_inputs import legacy_rows
from run_ab_structure_c500 import extract_chunks, field, mixed_ids
from run_current_baseline import load_current, rank_fixed

CONFIG = ROOT / "configs/experiments/bounded_c_full_swe_20261202.json"
IDENTITY = ("dataset_row", "repository", "issue_id", "before_fix_sha",
            "query_sha256", "labels_sha256")
SCORE_FIELDS = ("score", "probability", "input_tokens")
DOCUMENT_FIELDS = ("chunk_id", "file_path", "embedding_text", "start_line", "end_line")


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def checked(path, hashes, expected=None, local=None):
    path = Path(path)
    key = str(path.relative_to(ROOT))
    digest = sha256_file(path)
    if expected is not None and digest != expected:
        raise ValueError("Frozen source checksum differs: " + key)
    if key in hashes and hashes[key] != digest:
        raise ValueError("Source changed during preparation: " + key)
    hashes[key] = digest
    if local is not None:
        local[key] = digest
    return digest


def checked_read(path, hashes, expected=None, local=None):
    checked(path, hashes, expected, local)
    return read(path)


def same_identity(meta, other, keys=IDENTITY):
    if any(meta[k] != other[k] for k in keys):
        raise ValueError(f"Identity mismatch for dataset row {meta['dataset_row']}")


def score_fields(score, limit):
    value = {k: score[k] for k in SCORE_FIELDS}
    if (not all(math.isfinite(value[k]) for k in ("score", "probability"))
            or not 0 <= value["probability"] <= 1
            or not 0 < value["input_tokens"] <= limit):
        raise ValueError("Invalid cached scorer output")
    return value


def verify_chunk(chunk):
    digest = hashlib.sha256(json.dumps(
        [chunk["route"], chunk["file_path"], chunk["parent_id"],
         chunk["start_byte"], chunk["end_byte"], chunk["embedding_text"]],
        ensure_ascii=False).encode()).hexdigest()
    if digest != chunk["chunk_id"]:
        raise ValueError("Cached chunk identity does not bind its exact text")


def prepare(output):
    output = Path(output).absolute()
    hashes = {}
    cfg = checked_read(CONFIG, hashes)
    definition = tuple(cfg[k] for k in ("alpha", "anchor_weight", "packet_weight",
                                        "prior_weight", "head", "clip_threshold", "minmax_eta"))
    if definition != (.5, .5, .25, 4., 10, 12., .5):
        raise ValueError("Frozen full-SWE scientific definition changed")
    bounded_audit = checked_read(ROOT / cfg["frozen_bounded_audit"], hashes)
    if bounded_audit["status"] != "passed":
        raise ValueError("Prior bounded-C selection has not passed independent audit")
    bounded_choice = checked_read(ROOT / cfg["frozen_bounded_choice"], hashes,
                                  bounded_audit["frozen_choice_sha256"])
    if (bounded_choice["clip_T"], bounded_choice["minmax_eta"]) != (cfg["clip_threshold"], cfg["minmax_eta"]):
        raise ValueError("Full-SWE parameters differ from the previously frozen development choice")
    baseline, baseline_sha = load_current()
    if baseline["id"] != "ab_structure_v1":
        raise ValueError("Require the frozen ab_structure_v1 baseline")
    baseline_run = ROOT / cfg.get("baseline_run", "results/baselines/20261122_ab_structure_v1")
    recall = ROOT / cfg.get("recall_run", "results/recall_full/20261118_swe2294_v2")
    full = ROOT / cfg.get("old_c_run", "results/reranking_full/20261119_swe2294_gpu0")
    ab_study = ROOT / cfg.get("ab_study", "results/b_lightweight/20261122_v1")
    joint_cache = ROOT / cfg.get("joint_validation_cache", "results/c_evidence_prior/20261123_validation180")
    legacy = ROOT / cfg.get("legacy_run", "results/ab_structure_newc/20261123_fixed500")
    if legacy != ROOT / "results/ab_structure_newc/20261123_fixed500":
        raise ValueError("Legacy loader requires the audited original500 run")

    # Check every required top-level dependency before creating an output folder.
    code_paths = [Path(__file__), ROOT / "scripts/experiments/run_bounded_c_full_swe.py",
                  ROOT / "scripts/analysis/bounded_c_inputs.py",
                  ROOT / "scripts/experiments/run_ab_structure_c500.py",
                  ROOT / "scripts/retrieval/run_current_baseline.py",
                  ROOT / "src/bug_localization/bounded_c.py",
                  ROOT / "src/bug_localization/evidence_packets.py",
                  ROOT / "src/bug_localization/lightweight_hypothesis.py",
                  ROOT / "src/bug_localization/reranking.py"]
    for path in code_paths:
        checked(path, hashes)
    for path in (ROOT / "configs/baselines/current.json", ROOT / "configs/baselines/ab_structure_v1.json"):
        checked(path, hashes)
    max_config = checked_read(ROOT / cfg.get("reranker_config", "configs/retrieval/reranker.json"), hashes)
    joint_config = max_config | {"max_tokens": 4096, "batch_size": 8}
    full_protocol = checked_read(full / "protocol.json", hashes)
    full_model = checked_read(full / "model.json", hashes)["identity"]
    if max_config != full_protocol["reranker"] or full_model != full_protocol["reference_model"]:
        raise ValueError("FULL model/config does not match the frozen Max scorer")
    if (max_config["max_tokens"], max_config["batch_size"], max_config["chunks_per_file"]) != (1536, 16, 3):
        raise ValueError("Unexpected Max-C scoring definition")
    joint_protocol = checked_read(joint_cache / "protocol.json", hashes)
    joint_verification = checked_read(joint_cache / "verification.json", hashes)
    joint_audit = checked_read(joint_cache / "independent_audit.json", hashes)
    if joint_verification["status"] != "passed" or joint_audit["status"] != "passed":
        raise ValueError("Joint cache has not passed independent verification")
    if joint_protocol["config"] != joint_config or joint_protocol["model"] != full_model["files_sha256"]:
        raise ValueError("Joint cache model/config differs from the target scorer")
    for name in ("model0.json", "model1.json"):
        if checked_read(joint_cache / name, hashes) != full_model:
            raise ValueError("Joint cache runtime identity differs")
    joint_protocol_sha = checked(joint_cache / "protocol.json", hashes,
                                 joint_verification["protocol_sha256"])
    joint_plans = {r["dataset_row"]: r for r in joint_protocol["sample_plan"]}
    if checked_read(baseline_run / "verification.json", hashes)["status"] != "passed":
        raise ValueError("Frozen AB baseline has not passed verification")
    baseline_sources = checked_read(baseline_run / "source_checkpoints.json", hashes)
    selection_path = ROOT / cfg["selection"]
    if selection_path != recall / "selection.json":
        raise ValueError("Require the original recall selection")
    selection = checked_read(selection_path, hashes)
    baseline_selection = checked_read(baseline_run / "selection.json", hashes)
    if selection["samples"] != baseline_selection["samples"]:
        raise ValueError("Baseline and recall sample order/identity differ")
    if len(selection["samples"]) != 2294 or [r["position"] for r in selection["samples"]] != list(range(1, 2295)):
        raise ValueError("Require all original2294 in their frozen order")
    dev = set(selection["development_rows"])
    if len(dev) != 500 or dev != set(baseline_selection["development_rows"]):
        raise ValueError("Historical development split changed")
    indexes = {}
    for name, path in (("ab", baseline_run / "samples.json"), ("full", full / "FULL/samples.json"),
                       ("a", recall / "S0/samples.json"), ("b", recall / "H0/samples.json")):
        rows = checked_read(path, hashes)
        indexes[name] = {r["dataset_row"]: r for r in rows}
        if len(rows) != 2294 or len(indexes[name]) != len(rows):
            raise ValueError("Incomplete or duplicate source index: " + name)
    recall_protocol = checked_read(recall / "protocol.json", hashes)
    prefix = "Instruct: " + recall_protocol["semantic"]["query_instruction"] + "\nQuery: "
    legacy_data = {r["dataset_row"]: r for r in legacy_rows(hashes)}
    if set(legacy_data) != dev:
        raise ValueError("Cached legacy500 does not match full-run development split")
    if dev & set(joint_plans):
        raise ValueError("Joint validation cache unexpectedly overlaps development500")
    code_hashes = {str(p.relative_to(ROOT)): hashes[str(p.relative_to(ROOT))] for p in code_paths}
    protocol = {
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "config": cfg, "baseline_id": baseline["id"], "baseline_config_sha256": baseline_sha,
        "max_config": max_config, "joint_config": joint_config, "model_identity": full_model,
        "code_sha256": code_hashes, "files_sha256": code_hashes.copy(),
        "sources_manifest": "sources_sha256.json",
        "cache_policy": "Development500 exactly audited; remaining1794 reuse only identical query/chunk content and model; joint reuse requires exact complete file packet",
        "candidate_policy": "Frozen ab_structure_v1 AB50; its own Max C top10; raw and bounded arms share every model score",
        "new_generation_or_embedding_calls": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    save(output / "protocol.json", protocol)
    save(output / "selection.json", selection)
    prepared = []
    counts = Counter()
    for meta in selection["samples"]:
        rowid, position = meta["dataset_row"], meta["position"]
        source = {key: index[rowid] for key, index in indexes.items()}
        for value in source.values():
            same_identity(meta, value)
        local = {}
        ab_path = baseline_run / source["ab"]["result_file"]
        ab_case = checked_read(ab_path, hashes, source["ab"]["result_sha256"], local)
        same_identity(meta, ab_case)
        ab_order = [r["file_path"] for r in ab_case["ranking"]]
        gold = ab_case["ground_truth"]
        partition = "development500" if rowid in dev else "remaining1794"
        item = {**meta, "partition": partition, "status": ab_case["status"],
                "gold": gold, "ab_order": ab_order, "source_hashes": local}
        if ab_case["status"] == "ok":
            prior_path = ab_study / "inputs" / f"{source['ab']['position']:04d}.json"
            features = checked_read(prior_path, hashes,
                                    baseline_sources[str(source["ab"]["position"])]["prepared_inputs"], local)
            same_identity(meta, features["sample"])
            if rank_fixed(features, baseline) != ab_order:
                raise ValueError("Frozen AB order not reproduced")
        if rowid in dev:
            cached = legacy_data[rowid]
            same_identity(meta, cached, IDENTITY[:4])
            if cached["status"] != ab_case["status"] or set(cached["gold"]) != set(gold):
                raise ValueError("Cached legacy status/labels differ")
            if set(cached["base"]) != set(ab_order):
                raise ValueError("Cached legacy candidate membership differs")
            item.update(mode="legacy_cached", cached_result={k: cached[k] for k in ("base", "z", "u", "p")},
                        expected_raw_ranking=cached["published_order"])
            counts["legacy_reports"] += 1
            counts["legacy_failures"] += cached["status"] != "ok"
            # Global legacy provenance contains the verified feature/score graph.
            item["legacy_source"] = {"run": str(legacy.relative_to(ROOT)),
                                     "position": cached["position"]}
            legacy_name = f"{cached['position']:03d}.json"
            for part in ("features", "cases", "records", "incremental_scores", "inputs"):
                key = str((legacy / part / legacy_name).relative_to(ROOT))
                if key in hashes:
                    local[key] = hashes[key]
            for name in ("plan.json", "protocol.json", "independent_audit.json"):
                key = str((legacy / name).relative_to(ROOT))
                local[key] = hashes[key]
        else:
            if ab_case["status"] != "ok" or source["b"]["status"] != "ok" or source["full"]["status"] != "ok":
                raise ValueError("Unexpected non-development upstream failure")
            full_path = full / source["full"]["result_file"]
            old = checked_read(full_path, hashes, source["full"]["result_sha256"], local)
            same_identity(meta, old)
            if old["ground_truth"] != gold:
                raise ValueError("FULL and AB labels differ")
            a_path, b_path = (recall / source[key]["result_file"] for key in ("a", "b"))
            for key, path in (("a", a_path), ("b", b_path)):
                checked(path, hashes, source[key]["result_sha256"], local)
            a_ranking, b_ranking = field(a_path, "ranking"), field(b_path, "ranking")
            query = field(a_path, "query_info")["embedding_text"]
            if not query.startswith(prefix) or query[len(prefix):] != old["query"]:
                raise ValueError("Max cache query differs from original encoder-visible report")
            ids = mixed_ids(ab_order, a_ranking, b_ranking)
            old_ids = mixed_ids(old["ab_ranking"], a_ranking, b_ranking)
            if [c for path in old["ab_ranking"] for c in old_ids[path]] != [r["chunk_id"] for r in old["scored_chunks"]]:
                raise ValueError("Historical FULL evidence selector does not reproduce")
            old_lookup = {r["chunk_id"]: r for r in old["scored_chunks"]}
            wanted = {cid for path in ab_order for cid in ids[path]} - old_lookup.keys()
            extra = {}
            if wanted:
                chunks_path = recall / source["a"]["assets"] / "chunks.json"
                expected_chunk_sha = old["source_hashes"][str(chunks_path.resolve())]
                checked(chunks_path, hashes, expected_chunk_sha, local)
                extra = extract_chunks(chunks_path, wanted)
            lookup = old_lookup | extra
            documents, cached_scores = [], {}
            for path in ab_order:
                for cid in ids[path]:
                    chunk = lookup[cid]
                    if chunk["file_path"] != path:
                        raise ValueError("Selected chunk belongs to another file")
                    verify_chunk(chunk)
                    documents.append({key: chunk[key] for key in DOCUMENT_FIELDS})
                    if cid in old_lookup:
                        cached_scores[cid] = score_fields(old_lookup[cid], 1536)
            if len({d["chunk_id"] for d in documents}) != len(documents):
                raise ValueError("Duplicate selected chunk")
            a_norm, b_norm = normalize(features["a"]), normalize(features["b"])
            prior = {path: .5*a_norm[path] + .5*b_norm[path] + .5*features["anchor"][path] for path in ab_order}
            if any(not 0 <= value <= 1.5 for value in prior.values()):
                raise ValueError("Prior score outside frozen bounds")
            cached_joint = {}
            if rowid in joint_plans:
                plan = joint_plans[rowid]
                same_identity(meta, plan, IDENTITY[:4])
                joint_input = checked_read(joint_cache / plan["input_file"], hashes, plan["input_sha256"], local)
                result_path = joint_cache / "cases" / f"{rowid:04d}.json"
                joint_result = checked_read(result_path, hashes,
                                            joint_verification["result_sha256"][str(result_path.relative_to(joint_cache))], local)
                if (joint_result["input_sha256"] != plan["input_sha256"]
                        or joint_result["protocol_sha256"] != joint_protocol_sha
                        or joint_input["query"] != old["query"]):
                    raise ValueError("Joint cache input/query/model binding differs")
                packets = {p["file_path"]: p for p in joint_input["packets"]}
                scores = {r["file_path"]: r for r in joint_result["scores"]}
                if set(packets) != set(scores):
                    raise ValueError("Incomplete cached joint scores")
                for packet in file_packets(documents):
                    path = packet["file_path"]
                    if path in packets:
                        if packet != packets[path]:
                            raise ValueError("Joint cache same-file complete packet differs")
                        cached_joint[path] = score_fields(scores[path], 4096)
                counts["joint_cache_reports"] += 1
            item.update(mode="incremental", query=old["query"], prior=prior,
                        chunk_ids=ids, documents=documents, cached_chunk_scores=cached_scores,
                        cached_joint_scores=cached_joint, expected_raw_ranking=None)
            counts["incremental_reports"] += 1
            counts["incremental_files"] += len(ab_order)
            counts["selected_chunks"] += len(documents)
            counts["cached_chunks"] += len(cached_scores)
            counts["missing_chunks"] += len(documents) - len(cached_scores)
            counts["files_missing_chunks"] += sum(any(cid not in cached_scores for cid in ids[path]) for path in ab_order)
            counts["reports_missing_chunks"] += bool(wanted)
            counts["cached_joint_files"] += len(cached_joint)
        path = output / "prepared" / f"{position:04d}.json"
        save(path, item)
        digest = sha256_file(path)
        path.with_suffix(".sha256").write_text(digest + "\n")
        prepared.append({"position": position, "dataset_row": rowid, "partition": partition,
                         "status": item["status"], "mode": item["mode"],
                         "path": str(path.relative_to(output)), "sha256": digest})
        if position % 100 == 0:
            print("Prepared", position, "/2294", dict(counts), flush=True)
    for path, digest in hashes.items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError("Source changed during preparation: " + path)
    save(output / "prepared_index.json", prepared)
    save(output / "sources_sha256.json", hashes)
    protocol["sources_manifest_sha256"] = sha256_file(output / "sources_sha256.json")
    protocol["prepared_index_sha256"] = sha256_file(output / "prepared_index.json")
    save(output / "protocol.json", protocol)
    save(output / "preparation.json", {"status": "passed", "reports": len(prepared), **dict(counts),
                                      "source_files_checked": len(hashes),
                                      "model_calls": 0, "all_original_labels_and_failures_retained": True,
                                      "joint_scoring_policy": "Worker requests only missing packets in the newly computed Max C head10"})
    print("Preparation complete", dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args().output)
