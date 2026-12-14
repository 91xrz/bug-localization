"""Verify Agentless inputs, both model calls, cached retrieval and final scores.

The audit reconstructs source-only model inputs and uses saved embedding vectors
on CPU. It never downloads source, loads model weights, or calls model services.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import multiprocessing
from pathlib import Path
import re
import sqlite3
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
if (PROJECT / ".runtime/agentless-deps").is_dir():
    sys.path.insert(0, str(PROJECT / ".runtime/agentless-deps"))

from bug_localization.batch import aggregate_results, write_json
from bug_localization.agentless_audit_implementation import validate_implementation
from bug_localization.bm25 import collect_files, prepare_report
from bug_localization.embeddings import digest
from bug_localization.snapshot import get_snapshot, sha256_file
from bug_localization.vector import select_reports


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifact_checksums(folder, workers=1):
    """Bind verification to every committed case JSON and root input/result."""
    folder = Path(folder)
    paths = [folder / name for name in ("provenance.json", "summary.json", "samples.json",
                                        "selection.json", "effective_config.json")]
    paths.extend(sorted((folder / "cases").rglob("*.json")))
    for path in paths:
        require(path.resolve().is_relative_to(folder.resolve()), "Audit artifact escapes run directory")
        require(path.is_file(), "Missing audit artifact: " + str(path))
    if workers == 1:
        hashes = map(sha256_file, paths)
        return {path.relative_to(folder).as_posix(): checksum for path, checksum in zip(paths, hashes)}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = executor.map(sha256_file, paths)
        return {path.relative_to(folder).as_posix(): checksum for path, checksum in zip(paths, hashes)}


def independent_metrics(ranking, gold, cutoff=10):
    """Compute multi-label AP independently of the runtime metric helper."""
    gold = set(gold)
    require(bool(gold), "Missing evaluation labels")
    seen, hits, precisions = set(), [], []
    for path in ranking:
        if path in seen:
            continue
        seen.add(path)
        position = len(seen)
        if position > cutoff:
            break
        if path in gold:
            hits.append(position)
            precisions.append(len(hits) / position)
    return {
        "top_1": int(any(i <= 1 for i in hits)),
        "top_5": int(any(i <= min(5, cutoff) for i in hits)),
        "top_10": int(any(i <= min(10, cutoff) for i in hits)),
        "recall_at_k": len(hits) / len(gold),
        "reciprocal_rank_at_k": 1 / hits[0] if hits else 0.0,
        "average_precision_at_k": sum(precisions) / len(gold),
        "k": cutoff, "gold_files": len(gold), "retrieved_gold_files": len(hits),
    }


def independent_combine(model_ranking, retrieval_ranking, top_n=3):
    """Author voting, with first-appearance tie order and no filled tail."""
    order, votes = [], {}
    for path in model_ranking[:top_n] + retrieval_ranking[:top_n]:
        if path not in votes:
            order.append(path)
            votes[path] = 0
        votes[path] += 1
    return sorted(order, key=lambda path: -votes[path])


def validate_gpu_evidence(manifest, generation, embedding, embedding_config,
                          proof, process, log_text, expected_layers):
    """Check saved GPU placement evidence without requiring a live service."""
    require(type(expected_layers) is int and expected_layers > 0
            and manifest.get("model_layers") == expected_layers
            and manifest.get("gpu_only") is True
            and type(manifest.get("gpu_layers")) is int
            and manifest["gpu_layers"] >= expected_layers
            and isinstance(manifest.get("cuda_visible_devices"), str)
            and bool(manifest["cuda_visible_devices"]),
            "Generation manifest does not require all model layers on GPU")
    require(generation.get("execution") == "all_layers_gpu"
            and generation.get("gpu_layers") == expected_layers
            and generation.get("cuda_visible_devices") == manifest["cuda_visible_devices"],
            "Frozen generation identity differs from full GPU policy")
    device = embedding_config.get("device", "")
    require(isinstance(device, str) and re.fullmatch(r"cuda(?::\d+)?", device)
            and embedding.get("device") == device,
            "Embedding identity must match the configured CUDA device")
    command = manifest.get("command", [])
    require(isinstance(command, list) and command == process.get("command")
            and command.count("-ngl") == 1
            and command.index("-ngl") + 1 < len(command)
            and command[command.index("-ngl") + 1] == str(manifest["gpu_layers"]),
            "Saved server launch command differs from full GPU policy")
    require(manifest.get("flash_attention") is False and manifest.get("kv_cache") == "F16"
            and type(manifest.get("max_graph_splits")) is int
            and 0 < manifest["max_graph_splits"] <= 2
            and generation.get("flash_attention") is False and generation.get("kv_cache") == "F16"
            and generation.get("max_graph_splits") == manifest["max_graph_splits"],
            "GPU attention/KV policy must disable flash attention and use F16 with at most two graph splits")
    for option, expected in (("-fa", "off"), ("--cache-type-k", "f16"), ("--cache-type-v", "f16")):
        require(command.count(option) == 1 and command.index(option) + 1 < len(command)
                and command[command.index(option) + 1] == expected,
                "Server attention/KV command differs from verified GPU policy: " + option)
    require(not any(argument.split("=", 1)[0] in ("--no-kv-offload", "-nkvo") for argument in command),
            "Server command disables GPU KV/attention execution")
    require(proof.get("status") == "verified"
            and type(proof.get("pid")) is int and proof["pid"] > 0
            and proof["pid"] == process.get("pid")
            and proof.get("offloaded_layers") == proof.get("total_layers") == expected_layers
            and proof.get("model_sha256") == manifest["gguf_sha256"] == generation["model_sha256"]
            and proof.get("server_sha256") == manifest["server_sha256"] == generation["server_sha256"],
            "Saved GPU placement evidence differs from the model or launch identity")
    matches = list(re.finditer(r"offloaded (\d+)/(\d+) layers to GPU", log_text))
    require(bool(matches) and tuple(map(int, matches[-1].groups())) == (expected_layers, expected_layers),
            "Server startup log does not confirm full GPU layer placement")
    # Appended logs may contain earlier starts; only the latest model load can
    # establish the attention and graph placement of this server instance.
    startup_log = log_text[matches[-1].end():]
    attention = re.findall(r"flash_attn\s*=\s*(enabled|disabled)", startup_log)
    splits = re.findall(r"graph splits\s*=\s*(\d+)", startup_log)
    require(bool(attention) and attention[-1] == "disabled"
            and proof.get("flash_attention") is False and proof.get("kv_cache") == "F16",
            "GPU proof or latest startup log does not confirm disabled flash attention and F16 KV")
    require(bool(splits) and type(proof.get("graph_splits")) is int
            and proof["graph_splits"] == int(splits[-1])
            and 0 < proof["graph_splits"] <= manifest["max_graph_splits"],
            "GPU graph placement is missing, differs from proof, or indicates CPU attention fallback")
    cuda_kv = re.findall(r"CUDA\d+\s+KV buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB", startup_log)
    cpu_kv = re.findall(r"CPU\s+KV buffer size\s*=\s*(\d+(?:\.\d+)?)\s*MiB", startup_log)
    kv_types = re.findall(r"K\s+\(([^)]+)\):[^\n]*?V\s+\(([^)]+)\):", startup_log)
    require(bool(cuda_kv) and float(cuda_kv[-1]) > 0
            and not any(float(size) > 0 for size in cpu_kv)
            and bool(kv_types) and kv_types[-1] == ("f16", "f16"),
            "Latest startup log does not confirm GPU-resident F16 key/value cache")
    active = proof.get("gpu_processes", [])
    require(isinstance(active, list) and bool(active)
            and all(isinstance(line, str) and line.split(",")[0].strip() == str(proof["pid"])
                    for line in active),
            "GPU process evidence does not identify the launched server")
    return {"generation": "all_layers_gpu", "offloaded_layers": expected_layers,
            "total_layers": expected_layers, "cuda_visible_devices": manifest["cuda_visible_devices"],
            "embedding_device": device, "verified_server_pid": proof["pid"],
            "flash_attention": False, "kv_cache": "F16", "graph_splits": proof["graph_splits"],
            "max_graph_splits": manifest["max_graph_splits"],
            "kv_on_gpu": True,
            "live_process_required_for_post_run_audit": False}


def validate_generation(saved, messages, stage, max_tokens, generation, config):
    """Reject altered prompts, decoding, responses or undeclared retries."""
    request = saved["request"]
    expected = {"messages": messages, "stage": stage, "max_new_tokens": max_tokens,
                "temperature": 0, "identity": digest(generation)}
    require(request == expected, "Model request differs from source-only frozen policy")
    require(saved["request_sha256"] == digest(request), "Model request hash differs")
    payload = saved["payload"]
    expected_payload = {"model": generation["model_alias"], "messages": messages,
                        "max_tokens": max_tokens, "temperature": 0, "seed": 42,
                        "stream": False, "top_k": 0, "top_p": 1, "min_p": 0,
                        "repeat_penalty": 1.0, "cache_prompt": True,
                        "chat_template_kwargs": {"enable_thinking": False}}
    require(payload == expected_payload,
            "Actual inference payload, model, sampling or constraints differ from the frozen request")
    elapsed = saved.get("elapsed_seconds")
    require(isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed >= 0,
            "Invalid inference elapsed time")
    require(saved["status"] in ("ok", "failed"), "Unfinished model call")
    usage = {"calls": 1, "recorded_call_elapsed_seconds": elapsed,
             "input_tokens": saved.get("input_tokens", 0),
             "output_tokens": saved.get("output_tokens", 0)}
    if "server_response" in saved:
        require(saved["response_sha256"] == digest(saved["server_response"]),
                "Raw model response checksum differs")
    if saved["status"] == "failed":
        return None, usage
    response = saved["server_response"]
    choices = response["choices"]
    require(len(choices) == 1 and choices[0]["finish_reason"] == "stop"
            and not response.get("truncated"), "Truncated or multiple model completions")
    message = choices[0]["message"]
    require(not message.get("tool_calls") and isinstance(message.get("content"), str)
            and saved["response"] == message["content"], "Saved raw response differs")
    server_usage = response.get("usage", {})
    require(saved["input_tokens"] == server_usage.get("prompt_tokens")
            and saved["output_tokens"] == server_usage.get("completion_tokens"),
            "Token counts differ from the model service response")
    if "total_tokens" in server_usage:
        require(server_usage["total_tokens"] == saved["input_tokens"] + saved["output_tokens"],
                "Model service total token count is inconsistent")
    require(saved["input_tokens"] + max_tokens <= config["max_context_tokens"],
            "Successful generation exceeded its context budget")
    return saved["response"], usage


def audit_retrieval(project, config, embedding_identity, case, query, chunks):
    """Read all frozen vectors and recompute the complete candidate ranking."""
    import numpy as np
    from bug_localization.agentless_embedding import read_cached_vectors

    saved = read(case / "retrieval.json")
    fingerprint = digest(embedding_identity)
    require(saved["embedding_identity"] == fingerprint, "Embedding identity differs")
    require(saved["candidate_chunk_count"] == len(chunks)
            and saved["retrieval_chunk_limit"] == 100, "Retrieval scope or cutoff changed")
    cache = Path(saved["cache_dir"])
    cache = cache if cache.is_absolute() else project / cache
    require(read(cache / "identity.json") == embedding_identity, "Cache identity metadata differs")
    require(cache.resolve().name == fingerprint, "Cache directory identity differs")
    if not chunks:
        require(saved.get("status") == "empty_candidates" and saved["query"] is None
                and saved["documents"] == [] and saved["ranked_chunks"] == []
                and saved["ranking"] == [] and saved["candidate_chunk_count"] == 0
                and saved["new_embeddings"] == 0 and saved["cache_hits"] == 0,
                "Empty author retrieval branch fabricated candidates or embedding calls")
        return []
    audits = saved["documents"]
    require(len(audits) == len(chunks), "Missing embedding input audit")
    keys = []
    for chunk, audit in zip(chunks, audits):
        key = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        require(audit["text_sha256"] == key, "Embedding document is not source-derived")
        require(audit["original_tokens"] == audit["used_tokens"]
                and not audit["truncated"] and not audit["over_budget"]
                and audit["max_tokens"] == embedding_identity["max_tokens"]
                and 0 < audit["used_tokens"] <= audit["max_tokens"],
                "Embedding document was truncated or over budget")
        keys.append(key)
    query_audit = saved["query"]
    from bug_localization.agentless_embedding import format_query
    expected_query = format_query(query, embedding_identity["query_instruction"])
    require(query_audit["embedding_text"] == expected_query,
            "Embedding query differs from the original report and frozen instruction")
    query_key = hashlib.sha256(expected_query.encode("utf-8")).hexdigest()
    require(query_audit["text_sha256"] == query_key
            and query_audit["original_tokens"] == query_audit["used_tokens"]
            and not query_audit["truncated"] and not query_audit["over_budget"]
            and query_audit["max_tokens"] == embedding_identity["max_tokens"]
            and 0 < query_audit["used_tokens"] <= query_audit["max_tokens"]
            and query_audit["embedding_identity"] == fingerprint,
            "Embedding query hash, identity or truncation differs")
    vectors = read_cached_vectors(cache, keys, expected_identity=fingerprint)
    query_vector = read_cached_vectors(cache, [query_key], expected_identity=fingerprint)[0]
    database = sqlite3.connect((cache.resolve() / "vectors.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        for key, token_audit in zip(keys + [query_key], audits + [query_audit]):
            tokens = database.execute("SELECT tokens FROM vectors WHERE key=?", (key,)).fetchone()
            require(tokens is not None and tokens[0] == token_audit["used_tokens"],
                    "Cached token count differs from embedding input audit")
    finally:
        database.close()
    scores = vectors @ query_vector
    require(np.isfinite(scores).all(), "Nonfinite independently reconstructed cosine scores")
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))[:100]
    expected_ranking = list(dict.fromkeys(chunks[i]["file_path"] for i in order))
    require(saved["ranking"] == expected_ranking, "Retrieval file order differs from CPU cosine")
    require(len(saved["ranked_chunks"]) == len(order), "Top-chunk count differs")
    for rank, (record, index) in enumerate(zip(saved["ranked_chunks"], order), 1):
        chunk = chunks[index]
        require(record["rank"] == rank and record["chunk_index"] == index
                and record["chunk_id"] == chunk["chunk_id"]
                and record["file_path"] == chunk["file_path"]
                and record["text_sha256"] == keys[index]
                and abs(record["score"] - float(scores[index])) <= 1e-6,
                "Saved retrieval chunk identity, order or cosine differs")
    return expected_ranking


def audit_case(project, folder, config, base, identity, position, sample, record, *, author=None):
    """Run the complete original per-case audit independently of other cases."""
    from bug_localization.agentless_core import (
        AuthorCode, build_chunks, build_structure, filter_irrelevant_response,
        make_messages, parse_file_response,
    )

    project, folder = Path(project), Path(folder)
    author = author or AuthorCode(project / config["author_checkout"])
    usage, counts = Counter(), Counter()
    row, case = sample["report"], folder / "cases" / f"{position:04d}"
    expected_entry = {"position": position, "dataset_row": sample["dataset_row"],
                      "repository": row["repo_name"], "issue_id": row["issue_id"],
                      "before_fix_sha": row["before_fix_sha"]}
    require({key: record.get(key) for key in expected_entry} == expected_entry
            and read(case / "record.json") == record, "Sample identity/record differs")
    require(record["status"] in ("ok", "failed"), "Nonterminal case record")
    require(math.isfinite(record["elapsed_seconds"]) and record["elapsed_seconds"] >= 0,
            "Invalid case elapsed time")
    usage["recorded_case_elapsed_seconds"] += record["elapsed_seconds"]
    _, gold, query = prepare_report(row, {**base, "repository": row["repo_name"],
                                         "issue_id": row["issue_id"]})
    rebuilt = dict(record)
    if not (case / "inputs.json").exists():
        require(record["status"] == "failed" and (case / "error.json").exists()
                and record["model_calls"] == 0, "Missing inputs in non-preprocessing failure")
        return rebuilt, usage, counts
    manifest = project / "repos" / row["repo_name"] / row["before_fix_sha"] / "snapshot.json"
    require(manifest.is_file(), "Missing snapshot; audit never downloads source")
    source, source_manifest = get_snapshot(project, row["repo_name"], row["before_fix_sha"])
    documents, skipped = collect_files(source, source_manifest, base)
    inputs = {"query": query, "source_commit": row["before_fix_sha"],
              "candidate_files": [{"file_path": d["file_path"], "sha256": d["sha256"]}
                                  for d in documents]}
    require(read(case / "inputs.json") == inputs, "Report or candidate source identity differs")
    pool = [d["file_path"] for d in documents]
    structure = build_structure(documents, author=author)
    if (case / "structure.json").exists():
        require(read(case / "structure.json") == structure, "Saved repository structure differs")
    calls = sorted(case.glob("call_*.json"))
    require(calls == [case / f"call_{i:03d}.json" for i in range(1, len(calls) + 1)]
            and len(calls) == record["model_calls"] <= 2, "Missing calls or undeclared model retry")
    model_ranking, retained = None, None
    for number, call in enumerate(calls):
        stage, budget = (("files", 300), ("irrelevant", 2048))[number]
        messages = make_messages(query, structure, author=author, stage=stage)
        raw, call_usage = validate_generation(read(call), messages, stage, budget,
                                              identity["generation"], config)
        usage.update(call_usage)
        if raw is None:
            require(record["status"] == "failed" and number == len(calls) - 1,
                    "Failed generation was silently retried or counted successful")
            break
        if stage == "files":
            model_ranking, parsed = parse_file_response(raw, pool)
            independently_valid = list(dict.fromkeys(line for line in raw.strip().split("\n")
                                                     if line in set(pool)))
            require(model_ranking == independently_valid, "File parser differs from exact path order")
            saved = read(case / "file_localization.json")
            require(saved == {"raw_response": raw, "ranking": model_ranking, "parse_audit": parsed},
                    "File localization output differs from saved raw response")
        else:
            retained, parsed = filter_irrelevant_response(raw, pool)
            prefixes = [line for line in raw.strip().split("\n")
                        if line.endswith("/") or line.endswith(".py")]
            independently_retained = [path for path in pool
                                      if not any(path.startswith(prefix) for prefix in prefixes)]
            require(retained == independently_retained, "Irrelevant-folder filter semantics changed")
            saved = read(case / "irrelevant.json")
            require(saved == {"raw_response": raw, "retained_files": retained, "parse_audit": parsed},
                    "Irrelevant-folder output differs from saved raw response")
    retrieval_ranking = None
    if (case / "retrieval.json").exists():
        require(retained is not None, "Retrieval lacks its real directory-filter call")
        chunks = build_chunks([d for d in documents if d["file_path"] in set(retained)],
                              author=author, chunk_size=512, chunk_overlap=0)
        if (case / "chunks.json").exists():
            require(read(case / "chunks.json") == chunks, "Embedding chunks differ from historical source")
        retrieval_ranking = audit_retrieval(project, config, identity["embedding"], case, query, chunks)
        counts["retrievals"] += 1
        counts["source_chunks"] += len(chunks)
    if record["status"] == "failed":
        require((case / "error.json").exists(), "Failed case lacks error artifact")
        require(not (case / "result.json").exists(), "Failed case also has a successful result")
        return rebuilt, usage, counts
    require(len(calls) == 2 and model_ranking is not None and retrieval_ranking is not None,
            "Successful case omitted a required file-localization branch")
    result = read(case / "result.json")
    result_path = case / "result.json"
    require(record["result_file"] == result_path.relative_to(folder).as_posix()
            and record["result_sha256"] == sha256_file(result_path), "Result path/hash differs")
    expected_ranking = independent_combine(model_ranking, retrieval_ranking)
    require(result["model_ranking"] == model_ranking
            and result["retrieval_ranking"] == retrieval_ranking
            and result["ranking"] == expected_ranking and len(expected_ranking) <= 6,
            "Final ranking differs from the author's top-three vote merge")
    require(len(set(expected_ranking)) == len(expected_ranking)
            and set(expected_ranking).issubset(set(pool)), "Invalid final candidate membership")
    require(all(result[key] == value for key, value in inputs.items())
            and result["gold_files"] == gold, "Result report, candidates or gold changed")
    metrics = independent_metrics(expected_ranking, gold)
    require(result["metrics"] == record["metrics"] == metrics,
            "Per-case metrics differ from independent recomputation")
    missing_gold = sorted(set(gold) - set(pool))
    require(result["missing_gold"] == record["missing_gold"] == missing_gold
            and result["skipped_files"] == skipped, "Candidate coverage or skipped-file audit differs")
    rebuilt.update(metrics=metrics, missing_gold=missing_gold)
    counts["verified_complete_pipelines"] += 1
    return rebuilt, usage, counts


_CASE_CONTEXT = None


def initialize_case_worker(project, folder, config, base, identity):
    from bug_localization.agentless_core import AuthorCode

    global _CASE_CONTEXT
    author = AuthorCode(Path(project) / config["author_checkout"])
    require(author.provenance == identity["author"], "Worker author source identity differs")
    _CASE_CONTEXT = (Path(project), Path(folder), config, base, identity, author)


def audit_case_job(job):
    project, folder, config, base, identity, author = _CASE_CONTEXT
    position, sample, record = job
    result = audit_case(project, folder, config, base, identity, position, sample, record,
                        author=author)
    return position, result


def audit_cases(project, folder, config, base, identity, selected, records, *, workers=1,
                progress=None):
    """Preserve selection order when independently verified cases finish out of order."""
    jobs = [(position, sample, record)
            for position, (sample, record) in enumerate(zip(selected, records), 1)]
    results = [None] * len(jobs)
    completed = 0

    def accept(position, result):
        nonlocal completed
        require(1 <= position <= len(results) and results[position - 1] is None,
                "Duplicate or unexpected audit worker result")
        require(result[0]["position"] == position, "Worker returned a different sample")
        results[position - 1] = result
        completed += 1
        if progress is not None:
            progress(completed, position)

    if workers == 1:
        initialize_case_worker(project, folder, config, base, identity)
        for job in jobs:
            accept(*audit_case_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_case_worker,
                                 initargs=(project, folder, config, base, identity)) as executor:
            futures = {executor.submit(audit_case_job, job): job[0] for job in jobs}
            try:
                for future in as_completed(futures):
                    accept(*future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    require(all(result is not None for result in results), "Missing verified sample")
    usage, counts, rebuilt = Counter(), Counter(), []
    for record, case_usage, case_counts in results:
        rebuilt.append(record)
        usage.update(case_usage)
        counts.update(case_counts)
    return rebuilt, usage, counts


def audit(project, folder, *, require_complete=True, workers=1, verification_output=None):
    from bug_localization.agentless_core import AuthorCode

    require(type(workers) is int and 1 <= workers <= 64, "Audit workers must be between 1 and 64")
    project, folder = Path(project).resolve(), Path(folder).resolve()
    output = Path(verification_output) if verification_output is not None else folder / "verification.json"
    output = output.resolve()
    require(not output.is_relative_to(folder / "cases")
            and not output.is_relative_to(folder / "implementation")
            and output not in [folder / name for name in ("provenance.json", "summary.json", "samples.json",
                                                          "selection.json", "effective_config.json")],
            "Verification output cannot overwrite experiment evidence")
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    audit_sha256 = sha256_file(Path(__file__))
    implementation_checker_path = project / "src/bug_localization/agentless_audit_implementation.py"
    implementation_checker_sha256 = sha256_file(implementation_checker_path)
    progress_file = output.with_name(output.stem + "_progress.json")
    progress_state = {"status": "running", "started_at": started_at, "workers": workers,
                      "audit_script_sha256": audit_sha256, "run": str(folder)}

    def update_progress(stage, **values):
        progress_state.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(),
                              elapsed_seconds=time.monotonic() - started, **values)
        write_json(progress_file, progress_state)

    update_progress("artifact_checksums_before")
    effective = read(folder / "effective_config.json")
    config, base = effective["agentless"], effective["base"]
    provenance = read(folder / "provenance.json")
    initial_artifacts = artifact_checksums(folder, workers=workers)
    update_progress("global_checks", artifact_count=len(initial_artifacts))
    identity = provenance["identity"]
    require(provenance["identity_sha256"] == digest(identity), "Run identity hash differs")
    require(identity["config"] == config and identity["base"] == base,
            "Frozen configuration differs")
    require(base["query_fields"] == ["body"] and base["extensions"] == [".py"]
            and base["top_k"] == 10, "Common body-only Python evaluation protocol differs")
    require((config["chunk_tokens"], config["chunk_overlap"], config["retrieval_chunk_limit"],
             config["combine_top_n"], config["seed"]) == (512, 0, 100, 3, 42),
            "Frozen author chunking, retrieval, merge or sampling configuration differs")
    implementation = validate_implementation(project, folder, identity["implementation"])
    for name, expected_version in identity.get("dependencies", {}).items():
        require(version(name) == expected_version, "Audit dependency version differs: " + name)
    require(sha256_file(project / ".runtime/agentless-deps/environment.json")
            == identity["dependency_manifest_sha256"], "Frozen dependency manifest checksum differs")
    server_manifest = project / config["server_manifest"]
    require(sha256_file(server_manifest) == identity["generation"]["server_manifest_sha256"],
            "Generation server/model manifest differs")
    manifest = read(server_manifest)
    require(manifest["gguf_sha256"] == identity["generation"]["model_sha256"]
            and manifest["model_alias"] == identity["generation"]["model_alias"]
            and manifest["source_model_sha256"] == identity["generation"]["source_model_sha256"]
            and manifest["server_sha256"] == identity["generation"]["server_sha256"]
            and manifest["no_context_shift"] and manifest["thinking"] is False,
            "Frozen model or inference policy differs from server manifest")
    gpu_proof_path = server_manifest.parent / "gpu_verification.json"
    process_path = server_manifest.parent / "server_process.json"
    gpu_proof = read(gpu_proof_path)
    gpu_execution = validate_gpu_evidence(
        manifest, identity["generation"], identity["embedding"], config["embedding"],
        gpu_proof, read(process_path),
        (server_manifest.parent / "server.log").read_text(errors="replace"),
        read(project / config["generation_model"] / "config.json")["num_hidden_layers"] + 1)
    gpu_execution["evidence_sha256"] = {"server_manifest.json": sha256_file(server_manifest),
                                       "gpu_verification.json": sha256_file(gpu_proof_path),
                                       "server_process.json": sha256_file(process_path)}
    author = AuthorCode(project / config["author_checkout"])
    require(author.provenance == identity["author"], "Author source identity differs")
    selected, expected_selection = select_reports(project, config, base, max_samples=5000)
    selection = read(folder / "selection.json")
    for key in ("dataset_metadata_sha256", "selection_sha256", "samples"):
        require(selection[key] == expected_selection[key], "Frozen sample selection differs: " + key)
    require(selection["selection_sha256"] == identity["selection_sha256"], "Selection identity differs")
    records, summary = read(folder / "samples.json"), read(folder / "summary.json")
    require(len(records) <= len(selected), "Unexpected extra samples")
    if require_complete:
        require(len(records) == len(selected) and summary["pending_samples"] == 0,
                "Incomplete experiment cannot pass final verification")
    last_reported = [0.0]

    def case_progress(completed, position):
        now = time.monotonic()
        if completed == len(records) or now - last_reported[0] >= 10:
            update_progress("cases", verified_samples=completed, last_completed_position=position,
                            selected_samples=len(selected), attempted_samples=len(records))
            print(f"Agentless audit verified {completed}/{len(records)} cases", file=sys.stderr, flush=True)
            last_reported[0] = now

    update_progress("cases", verified_samples=0, selected_samples=len(selected),
                    attempted_samples=len(records))
    rebuilt, usage, counts = audit_cases(project, folder, config, base, identity,
                                         selected, records, workers=workers, progress=case_progress)
    recomputed = aggregate_results(rebuilt, 10, len(selected))
    for field in ("cutoff", "selected_samples", "attempted_samples", "successful_samples",
                  "failed_samples", "pending_samples", "metrics", "metrics_successful_only", "coverage"):
        require(summary[field] == recomputed[field], "Aggregate summary differs: " + field)
    verification = {"status": "passed" if not recomputed["pending_samples"] else "partial_verified",
                    "complete": not recomputed["pending_samples"], "samples": len(records),
                    "selected_samples": len(selected), "successful": recomputed["successful_samples"],
                    "failed": recomputed["failed_samples"], "pending": recomputed["pending_samples"],
                    "metrics": recomputed["metrics"], "usage": dict(usage), "checks": dict(counts),
                    "selection_sha256": selection["selection_sha256"],
                    "identity_sha256": provenance["identity_sha256"], "audit_inference_calls": 0,
                    "gpu_execution": gpu_execution,
                    "verification": ["frozen original reports, source snapshots and candidate inventories",
                                     "two actual source-only model requests and original responses",
                                     "irrelevant-folder filtering, source-derived chunks and cached-vector checksums",
                                     "all-candidate CPU cosine ranking and stable top-three vote merge",
                                     "independently recomputed per-case metrics and full failure denominator"]}
    if len(selected) == 2294 and not recomputed["pending_samples"]:
        full = read(project / "configs/experiments/selections/swe_full2294_20261118.json")
        require(selection["samples"] == full["samples"], "Full evaluation is not the frozen 2294 cohort")
        development = read(project / "configs/experiments/selections/crossproject_500_seed20261111.json")
        dev_rows = {r["dataset_row"] for r in development["samples"]}
        cohorts = {"all2294": rebuilt,
                   "development500": [r for r in rebuilt if r["dataset_row"] in dev_rows],
                   "remaining1794": [r for r in rebuilt if r["dataset_row"] not in dev_rows]}
        verification["cohorts"] = {key: aggregate_results(rows, 10, len(rows))["metrics"]
                                   for key, rows in cohorts.items()}
        verification["cohort_note"] = "Remaining 1794 are not claimed to be an independent blind test."
    update_progress("artifact_checksums_after")
    final_artifacts = artifact_checksums(folder, workers=workers)
    require(final_artifacts == initial_artifacts, "Run artifacts changed during independent verification")
    verification["artifact_sha256"] = final_artifacts
    require(validate_implementation(project, folder, identity["implementation"]) == implementation,
            "Audit implementation changed during verification")
    require(sha256_file(Path(__file__)) == audit_sha256, "Auditor changed during verification")
    require(sha256_file(implementation_checker_path) == implementation_checker_sha256,
            "Implementation checker changed during verification")
    verification["implementation_verification"] = implementation
    verification["audit_execution"] = {
        "started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - started, "workers": workers,
        "audit_script_sha256": audit_sha256,
        "implementation_checker_sha256": implementation_checker_sha256,
        "sample_aggregation_order": "frozen selection order",
    }
    write_json(output, verification)
    update_progress("completed", status=verification["status"], verification_file=str(output))
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Audit existing cases only; never mark an incomplete run as passed")
    parser.add_argument("--workers", type=int, default=1, help="Parallel independent CPU case verifiers")
    parser.add_argument("--verification-output", type=Path,
                        help="Alternate verification path, preserving an existing smoke gate receipt")
    arguments = parser.parse_args()
    try:
        result = audit(arguments.project, arguments.project / arguments.run,
                       require_complete=not arguments.allow_partial, workers=arguments.workers,
                       verification_output=arguments.verification_output)
    except Exception as error:
        output = (arguments.verification_output if arguments.verification_output is not None
                  else arguments.project / arguments.run / "verification.json")
        progress_file = output.resolve().with_name(output.stem + "_progress.json")
        if progress_file.is_file():
            progress = read(progress_file)
            if progress.get("status") == "running":
                progress.update(status="failed", error=str(error), error_type=type(error).__name__,
                                updated_at=datetime.now(timezone.utc).isoformat())
                write_json(progress_file, progress)
        raise
    print(json.dumps(result, indent=2))
