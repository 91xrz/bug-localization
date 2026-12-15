"""Replay GHRB Java Agentless from frozen buggy sources and local vectors, offline."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / p) for p in (".runtime/agentless-deps", "src", "scripts/analysis")]

from audit_agentless import (artifact_checksums, audit_retrieval, independent_combine, independent_metrics,
                             read, require, validate_generation, validate_gpu_evidence)
from bug_localization.agentless_ghrb import (
    JavaAuthorCode, _verify_smoke, build_java_chunks, build_java_structure, filter_java_irrelevant_response,
    make_java_messages, parse_java_file_response, select_samples,
)
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import prepare_report
from bug_localization.embeddings import digest
from bug_localization.ghrb_inputs import collect_files, get_snapshot
from bug_localization.snapshot import sha256_file


def verify_calls(case, record, query, structure, pool, author, identity, usage):
    calls = sorted(case.glob("call_*.json"))
    require(calls == [case / f"call_{i:03d}.json" for i in range(1, len(calls) + 1)]
            and 1 <= len(calls) == record["model_calls"] <= 2, "Missing calls or undeclared retry")
    model_ranking, retained = None, None
    candidates = set(pool)
    for number, call in enumerate(calls):
        stage, budget = (("files", 300), ("irrelevant", 2048))[number]
        messages = make_java_messages(query, structure, author, stage=stage)
        saved = read(call)
        raw, call_usage = validate_generation(saved, messages, stage, budget,
                                              identity["generation"], identity["config"])
        usage.update(call_usage)
        if raw is None:
            require(record["status"] == "failed" and number == len(calls) - 1
                    and saved["error"] == record["error"] and saved["error_type"] == record["error_type"],
                    "A failed call was retried, changed or counted successful")
            if saved["error"].startswith("Context overflow:"):
                require(saved["input_tokens"] + budget > identity["config"]["max_context_tokens"]
                        and "server_response" not in saved, "Invalid context failure")
            else:
                require("server_response" in saved, "Missing failed model response")
            break
        lines = raw.strip().split("\n")
        if stage == "files":
            model_ranking, parsed = parse_java_file_response(raw, pool)
            require(model_ranking == list(dict.fromkeys(line for line in lines if line in candidates))
                    and read(case / "file_localization.json") == {
                        "raw_response": raw, "ranking": model_ranking, "parse_audit": parsed},
                    "File prediction differs from exact lines in saved response")
        else:
            retained, parsed = filter_java_irrelevant_response(raw, pool)
            prefixes = tuple(line for line in lines if line.endswith(("/", ".java")))
            require(retained == [p for p in pool if not p.startswith(prefixes)]
                    and read(case / "irrelevant.json") == {
                        "raw_response": raw, "retained_files": retained, "parse_audit": parsed},
                    "Directory filtering differs from saved response")
    return model_ranking, retained


def audit_case(job):
    folder, identity, sample, record = job
    entry, row = sample["identity"], sample["report"]
    config, base = identity["config"], identity["base"]
    author = JavaAuthorCode(PROJECT / config["author_checkout"])
    case = folder / "cases" / f'{entry["position"]:04d}'
    require(read(case / "record.json") == record and all(record.get(k) == v for k, v in entry.items())
            and record["status"] in ("ok", "failed") and math.isfinite(record["elapsed_seconds"])
            and record["elapsed_seconds"] >= 0, "Terminal record or report identity differs")
    _, gold, query = prepare_report(row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
    source, manifest = get_snapshot(PROJECT, row["repo_name"], row["before_fix_sha"])
    docs, skipped = collect_files(source, manifest, base)
    inputs = {"query": query, "source_commit": row["before_fix_sha"],
              "candidate_files": [{"file_path": d["file_path"], "sha256": d["sha256"]} for d in docs]}
    require(read(case / "inputs.json") == inputs, "Report or source inventory differs")
    pool = [d["file_path"] for d in docs]
    structure, diagnostics = build_java_structure(docs, author)
    require(read(case / "structure.json") == structure and read(case / "java_parse_audit.json") == diagnostics,
            "Java declarations or source parsing differs")
    usage = Counter(java_parse_error_files_encountered=sum(d["parse_error"] for d in diagnostics))
    model_ranking, retained = verify_calls(case, record, query, structure, pool, author, identity, usage)
    retrieval = None
    if retained is not None:
        paths = set(retained)
        chunks, parsed = build_java_chunks([d for d in docs if d["file_path"] in paths], author)
        require(read(case / "chunks.json") == chunks and read(case / "chunk_parse_audit.json") == parsed,
                "Java chunks differ from retained source")
        if (case / "retrieval.json").exists():
            retrieval = audit_retrieval(PROJECT, config, identity["embedding"], case, query, chunks)
            usage.update(retrievals=1, source_chunks=len(chunks))
        else:
            require(record["status"] == "failed" and record["error"].startswith("Agentless embedding input exceeds"),
                    "Missing retrieval evidence")
    else:
        require(not (case / "retrieval.json").exists() and read(case / f'call_{record["model_calls"]:03d}.json')[
            "status"] == "failed", "Invalid incomplete generation")
    target = case / "result.json"
    if record["status"] == "failed":
        error = read(case / "error.json")
        require(not target.exists() and retrieval is None
                and all(error[k] == record[k] for k in (*entry, "status", "error_type", "error")),
                "Contradictory failure evidence")
        return usage
    require(model_ranking is not None and retrieval is not None and not (case / "error.json").exists()
            and folder / record["result_file"] == target and sha256_file(target) == record["result_sha256"],
            "Successful case omits a branch or its result checksum differs")
    ranking = independent_combine(model_ranking, retrieval)
    metrics = independent_metrics(ranking, gold)
    missing = sorted(set(gold) - set(pool))
    expected = {**entry, **inputs, "gold_files": gold, "missing_gold": missing, "skipped_files": skipped,
                "metrics": metrics, "model_calls": 2, "ranking": ranking, "model_ranking": model_ranking,
                "retrieval_ranking": retrieval, "retained_files": len(retained), "retrieval_chunks": len(chunks),
                "query_truncated": False, "java_parse_errors": usage["java_parse_error_files_encountered"],
                "chunk_parse_errors": sum(d["parse_error"] for d in parsed)}
    require(read(target) == expected and set(ranking) <= set(pool) and len(ranking) <= 6
            and record["metrics"] == metrics and record["indexed_files"] == len(pool)
            and record["missing_gold"] == missing and not record["query_truncated"],
            "Agentless Java ranking, merge or metrics differ")
    usage.update(verified_complete_pipelines=1)
    return usage


def audit(folder, config_path=Path("configs/experiments/agentless_ghrb_20261214.json"), *, smoke=False, workers=1):
    folder = Path(folder).resolve()
    require(1 <= workers <= 16, "Invalid worker count")
    config = read(PROJECT / config_path)
    base = read(PROJECT / config["base_config"])
    selected, selection = select_samples(PROJECT, base, config, smoke=smoke)
    provenance = read(folder / "provenance.json")
    identity = provenance["identity"]
    records, summary = read(folder / "samples.json"), read(folder / "summary.json")
    require(read(folder / "effective_config.json") == {"agentless": config, "base": base, "smoke": smoke}
            and identity["config"] == config and identity["base"] == base
            and digest(identity) == provenance["identity_sha256"] == summary["identity_sha256"],
            "Agentless Java protocol or identity differs")
    require((base["dataset"], base["split"], base["extensions"], base["query_fields"], base["top_k"])
            == ("ghrb_formatted", "test", [".java"], ["body"], 10)
            and (config["chunk_tokens"], config["chunk_overlap"], config["retrieval_chunk_limit"],
                 config["combine_top_n"], config["seed"]) == (512, 0, 100, 3, 42),
            "Java pool, retrieval or generation policy differs")
    require(read(folder / "selection.json") == selection and selection["selection_sha256"] == identity["selection_sha256"]
            and len(records) == len(selected) == (3 if smoke else 134) and summary["is_final"]
            and summary["pending_samples"] == 0, "Incomplete or changed GHRB selection")
    if not smoke:
        gate = read(folder / "smoke_gate.json")
        require(gate == summary["smoke_gate"] == _verify_smoke(PROJECT, gate["folder"], identity),
                "Smoke gate differs")
    for name, checksum in identity["implementation"].items():
        require(sha256_file(folder / "implementation" / name) == checksum
                == sha256_file(PROJECT / "src/bug_localization" / name), "Implementation changed: " + name)
    require(identity["dependency_manifest_sha256"] == sha256_file(PROJECT / ".runtime/agentless-deps/environment.json")
            and JavaAuthorCode(PROJECT / config["author_checkout"]).provenance == identity["author"],
            "Dependency manifest or author code changed")
    manifest_path = PROJECT / config["server_manifest"]
    setup = manifest_path.parent
    manifest, generation = read(manifest_path), identity["generation"]
    require(sha256_file(manifest_path) == generation["server_manifest_sha256"]
            and manifest["model_alias"] == generation["model_alias"]
            and manifest["source_model_sha256"] == generation["source_model_sha256"]
            and manifest["no_context_shift"] and manifest["thinking"] is False
            and Path(manifest["gguf_path"]).resolve() == (PROJECT / config["generation_model"]).resolve()
            and manifest["per_slot_context"] == generation["max_context_tokens"] == config["max_context_tokens"],
            "Agentless server manifest differs")
    gpu = validate_gpu_evidence(manifest, generation, identity["embedding"], config["embedding"],
                                read(setup / "gpu_verification.json"), read(setup / "server_process.json"),
                                (setup / "server.log").read_text(errors="replace"),
                                read(PROJECT / "models/Qwen3-8B/config.json")["num_hidden_layers"] + 1)
    usage = Counter()
    jobs = [(folder, identity, sample, record) for sample, record in zip(selected, records)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, counts in enumerate(executor.map(audit_case, jobs), 1):
            usage.update(counts)
            print(f"Agentless Java replay {i}/{len(records)}", flush=True)
    recomputed = aggregate_results(records, 10, len(selected))
    if recomputed["failed_samples"]:
        recomputed["status"] = "completed_with_failures"
    for key, value in recomputed.items():
        require(summary[key] == value, "Summary differs: " + key)
    artifacts = artifact_checksums(folder, workers=workers)
    verification = {"status": "passed", "complete": True, "samples": len(records),
                    "successful": recomputed["successful_samples"], "failed": recomputed["failed_samples"],
                    "pending": 0, "usage": dict(usage), "gpu": gpu, "metrics": recomputed["metrics"],
                    "metrics_successful_only": recomputed["metrics_successful_only"],
                    "selection_sha256": selection["selection_sha256"], "identity_sha256": digest(identity),
                    "samples_sha256": artifacts["samples.json"], "summary_sha256": artifacts["summary.json"],
                    "artifacts_sha256": digest(artifacts), "audit_sha256": sha256_file(Path(__file__))}
    write_json(folder / "verification_artifacts.json", artifacts)
    write_json(folder / "verification.json", verification)
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/agentless_ghrb_20261214.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    path = args.run or Path("results/ghrb_java_adaptations/20261214_v1") / (
        "smoke/agentless" if args.smoke else "agentless")
    print(json.dumps(audit(PROJECT / path, args.config, smoke=args.smoke, workers=args.workers), indent=2))
