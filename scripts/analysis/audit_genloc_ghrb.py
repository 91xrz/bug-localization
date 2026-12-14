"""Independently audit GenLoc Java source parsing, vector ranking and tool traces."""

import hashlib
import json
from pathlib import Path
import sqlite3
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / item) for item in (
    ".runtime/genloc-deps", ".runtime/rrl-deps", ".runtime/igsil-deps", "src")]

from bug_localization import genloc
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import prepare_report, ranking_metrics
from bug_localization.bm25_ghrb import read, select_full
from bug_localization.embeddings import digest
from bug_localization.genloc_ghrb import (
    JavaAuthorCode, JavaToolbox, _exploration_messages, build_java_file_data, select_samples,
)
from bug_localization.genloc_runtime import LocalToolGenerator
from bug_localization.ghrb_inputs import collect_files, get_snapshot
from bug_localization.snapshot import sha256_file


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_vectors(database, text, audit, dimension):
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    require(audit.get("text_sha256") == key, "GenLoc Java vector text checksum differs")
    require(audit.get("original_tokens") == audit.get("used_tokens")
            and not audit.get("truncated") and not audit.get("over_budget"),
            "GenLoc Java vector was truncated or over budget")
    row = database.execute("SELECT data, checksum, tokens FROM vectors WHERE key=?", (key,)).fetchone()
    require(row is not None, "Missing GenLoc Java cached vector")
    raw, checksum, tokens = row
    require(hashlib.sha256(raw).hexdigest() == checksum and tokens == audit["used_tokens"],
            "GenLoc Java vector cache checksum/token count differs")
    import numpy as np
    vector = np.frombuffer(raw, dtype="<f4").copy()
    require(vector.shape == (dimension,) and np.isfinite(vector).all()
            and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-3,
            "GenLoc Java cached vector is invalid")
    return vector


def audit(folder, config_path=Path("configs/experiments/genloc_ghrb_20261214.json"), *, smoke=False):
    from bug_localization.genloc_embedding import CodeXEmbed

    folder = Path(folder).resolve()
    config = read(PROJECT / config_path)
    base = read(PROJECT / config["base_config"])
    selected, selection = select_samples(PROJECT, base, config, smoke=smoke)
    expected_count = 3 if smoke else 134
    provenance = read(folder / "provenance.json")
    identity = provenance["identity"]
    summary = read(folder / "summary.json")
    records = read(folder / "samples.json")
    require(digest(identity) == provenance["identity_sha256"], "GenLoc Java run identity checksum differs")
    require(identity["selection_sha256"] == selection["selection_sha256"], "GenLoc Java selection differs")
    require(len(records) == expected_count and summary["pending_samples"] == 0,
            "GenLoc Java GHRB run is incomplete")
    author = JavaAuthorCode(PROJECT / config["author_checkout"])
    generator = LocalToolGenerator(PROJECT, config)
    require(generator.identity == identity["generation"], "GenLoc Java generation server identity differs")
    embedder = CodeXEmbed(PROJECT, config["embedding"])
    require(embedder.identity == identity["embedding"], "GenLoc Java embedding identity differs")
    cache = sqlite3.connect((embedder.cache_dir / "vectors.sqlite3").as_uri() + "?mode=ro", uri=True)
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "tool_calls": 0}
    successful = 0
    parse_errors = 0
    try:
        for record, sample in zip(records, selected):
            expected = sample["identity"]
            require(all(record.get(key) == value for key, value in expected.items()),
                    "GenLoc Java sample identity differs")
            case = folder / "cases" / f'{record["position"]:04d}'
            row = sample["report"]
            _, gold, query = prepare_report(
                row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
            source, manifest = get_snapshot(PROJECT, row["repo_name"], row["before_fix_sha"])
            documents, skipped = collect_files(source, manifest, base)
            inputs = read(case / "inputs.json")
            expected_inputs = {"query": query, "source_commit": row["before_fix_sha"],
                               "candidate_files": [{"file_path": doc["file_path"], "sha256": doc["sha256"]}
                                                   for doc in documents]}
            require(inputs == expected_inputs, "GenLoc Java query/source/candidates differ")
            file_data, parse_audit = build_java_file_data(documents)
            require(read(case / "file_data.json") == file_data
                    and read(case / "java_parse_audit.json") == parse_audit,
                    "GenLoc Java method extraction differs")
            parse_errors += sum(item["parse_error"] for item in parse_audit)
            calls = sorted(case.glob("call_*.json"))
            require([path.name for path in calls] == [f"call_{i:03d}.json" for i in range(1, len(calls) + 1)],
                    "GenLoc Java model calls have gaps")
            retrieval_path = case / "retrieval.json"
            candidates = []
            if retrieval_path.exists():
                from bug_localization.genloc import first_query_chunk, shortlist
                from bug_localization.genloc_tools import build_chunks
                chunks = build_chunks(file_data, chunk_tokens=config["chunk_tokens"])
                require(read(case / "chunks.json") == chunks, "GenLoc Java retrieval chunks differ")
                retrieval = read(retrieval_path)
                query_text, query_audit = first_query_chunk(query)
                require(retrieval["query_text"] == query_text and retrieval["query_audit"] == query_audit,
                        "GenLoc Java query truncation policy differs")
                docs_audit = retrieval["embedding_documents_audit"]
                require(len(docs_audit) == len(chunks), "GenLoc Java embedding audit is incomplete")
                vectors = [read_vectors(cache, chunk["embedding_text"], item, embedder.dimension)
                           for chunk, item in zip(chunks, docs_audit)]
                query_vector = read_vectors(cache, query_text, retrieval["embedding_query_audit"],
                                            embedder.dimension)
                import numpy as np
                expected_candidates, expected_top_chunks = shortlist(
                    chunks, np.stack(vectors) @ query_vector,
                    config["retrieval_chunk_limit"], config["candidate_limit"])
                require(retrieval["candidates"] == expected_candidates
                        and retrieval["initial_ranking"] == expected_candidates
                        and retrieval["top_chunks"] == expected_top_chunks,
                        "GenLoc Java exact cosine ranking differs")
                candidates = expected_candidates

            toolbox = JavaToolbox(file_data, candidates, author)
            messages = _exploration_messages(query, author)
            events = read(case / "tool_calls.json") if (case / "tool_calls.json").exists() else []
            event_index = 0
            expected_final = None
            for iteration, path in enumerate(calls, 1):
                saved = read(path)
                request = saved["request"]
                choice = "required" if iteration == 1 else (
                    "none" if iteration == config["max_iterations"] else "auto")
                schema = author.response_format["json_schema"]["schema"] if choice == "none" else None
                require(saved["request_sha256"] == digest(request), "GenLoc Java request checksum differs")
                require(request == {
                    "messages": messages, "tools": author.tools, "tool_choice": choice,
                    "response_schema": schema, "stage": f"explore_{iteration}",
                    "temperature": config["temperature"], "max_new_tokens": config["max_new_tokens"],
                    "identity": digest(generator.identity),
                }, "GenLoc Java prompt/tools/iteration policy differs")
                seed = (config["seed"] + int(saved["request_sha256"][:8], 16)) % (2 ** 32)
                payload = {
                    "model": generator.model_alias, "messages": messages, "tools": author.tools,
                    "tool_choice": choice, "parallel_tool_calls": True,
                    "max_tokens": config["max_new_tokens"], "temperature": config["temperature"],
                    "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0,
                    "samplers": ["temperature"], "seed": seed, "stream": False,
                    "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False},
                }
                if schema is not None:
                    payload["response_format"] = {"type": "json_schema", "json_schema": {
                        "name": "genloc_ranked_files", "strict": True, "schema": schema}}
                require(saved["payload"] == payload, "GenLoc Java inference payload differs")
                usage["calls"] += 1
                usage["input_tokens"] += saved.get("input_tokens", 0)
                usage["output_tokens"] += saved.get("output_tokens", 0)
                if saved["status"] == "failed":
                    require(record["status"] == "failed" and iteration == len(calls),
                            "GenLoc Java failed call was retried or counted as success")
                    break
                assistant = saved["response"]
                tool_requests = assistant.get("tool_calls") or []
                if tool_requests:
                    require(choice != "none", "GenLoc Java called a tool in final-only iteration")
                    messages.append(assistant)
                    for call in tool_requests:
                        arguments = json.loads(call["function"]["arguments"])
                        response = toolbox.execute(call["function"]["name"], arguments)
                        event = events[event_index]
                        require(event["call_id"] == call["id"] and event["name"] == call["function"]["name"]
                                and event["arguments"] == arguments and event["response"] == response,
                                "GenLoc Java tool trace does not replay")
                        event_index += 1
                        usage["tool_calls"] += 1
                        messages.append({"role": "tool", "tool_call_id": call["id"],
                                         "name": call["function"]["name"],
                                         "content": json.dumps(response, ensure_ascii=False)})
                    continue
                require(choice != "required", "GenLoc Java first response skipped its required tool call")
                expected_final = assistant.get("content")
                messages.append(assistant)
            require(event_index == len(events), "GenLoc Java tool trace has unconsumed events")
            if record["status"] == "failed":
                require((case / "error.json").exists(), "GenLoc Java failure lacks a diagnostic")
                continue

            successful += 1
            result_path = folder / record["result_file"]
            require(sha256_file(result_path) == record["result_sha256"], "GenLoc Java result checksum differs")
            result = read(result_path)
            require(result["gold_files"] == gold and result["query"] == query
                    and result["candidate_files"] == expected_inputs["candidate_files"],
                    "GenLoc Java result inputs or labels differ")
            ranking, normalization = genloc.normalize_ranking(expected_final, file_data, author=author)
            require(result["ranking"] == ranking and result["normalization"] == normalization,
                    "GenLoc Java author final ranking normalization differs")
            require(result["metrics"] == ranking_metrics(ranking, gold, 10)
                    and result["metrics"] == record["metrics"], "GenLoc Java final metrics differ")
            require(result["initial_metrics"] == ranking_metrics(candidates, gold, 10),
                    "GenLoc Java initial-retrieval metrics differ")
            if result["skipped_files"] != skipped:
                raise ValueError("GenLoc Java skipped-file audit differs")
    finally:
        cache.close()
        embedder.close()

    recalculated = aggregate_results(records, 10, expected_count)
    require(summary["metrics"] == recalculated["metrics"], "GenLoc Java aggregate metrics differ")
    verification = {
        "status": "passed", "complete": True, "samples": len(records),
        "successful": successful, "failed": len(records) - successful, "pending": 0,
        "metrics": summary["metrics"], "metrics_successful_only": summary["metrics_successful_only"],
        "usage": usage, "java_parse_error_files_encountered": parse_errors,
        "selection_sha256": selection["selection_sha256"],
        "identity_sha256": provenance["identity_sha256"],
    }
    write_json(folder / "verification.json", verification)
    return verification


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/ghrb_java_adaptations/20261214_v1/genloc"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run_path = args.run if args.run.is_absolute() else PROJECT / args.run
    print(json.dumps(audit(run_path, smoke=args.smoke), ensure_ascii=False, indent=2))
