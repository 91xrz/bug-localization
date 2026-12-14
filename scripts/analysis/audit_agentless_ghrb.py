"""Independently audit Agentless Java inputs, prompts, retrieval and scores."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / item) for item in (".runtime/agentless-deps", "src")]

from bug_localization.agentless_core import combine_rankings, rank_chunks
from bug_localization.agentless_ghrb import (
    JavaAuthorCode, build_java_chunks, build_java_structure, filter_java_irrelevant_response,
    make_java_messages, parse_java_file_response, select_samples,
)
from bug_localization.agentless_runtime import LocalGenerator
from bug_localization.batch import aggregate_results, write_json
from bug_localization.bm25 import prepare_report, ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.ghrb_inputs import collect_files, get_snapshot
from bug_localization.snapshot import sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _load_vector(database, text, audit, dimension):
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    require(audit.get("text_sha256") == key, "Cached embedding text identity differs")
    require(audit.get("original_tokens") == audit.get("used_tokens")
            and not audit.get("truncated") and not audit.get("over_budget"),
            "Embedding input was truncated or exceeds its declared token limit")
    row = database.execute("SELECT data, checksum, tokens FROM vectors WHERE key=?", (key,)).fetchone()
    require(row is not None, "Missing Agentless Java cached vector")
    raw, checksum, tokens = row
    require(hashlib.sha256(raw).hexdigest() == checksum and tokens == audit["used_tokens"],
            "Agentless Java cache checksum/token count differs")
    import numpy as np
    vector = np.frombuffer(raw, dtype="<f4").copy()
    require(vector.shape == (dimension,) and np.isfinite(vector).all()
            and abs(float(np.linalg.norm(vector)) - 1.0) < 1e-3,
            "Agentless Java cached vector is invalid")
    return vector


def audit(run_folder, config_path, *, smoke=False):
    folder = Path(run_folder).resolve()
    config = read(PROJECT / config_path)
    base = read(PROJECT / config["base_config"])
    selected, selection = select_samples(PROJECT, base, config, smoke=smoke)
    provenance = read(folder / "provenance.json")
    identity = provenance["identity"]
    require(digest(identity) == provenance["identity_sha256"], "Agentless Java identity checksum differs")
    require(identity["selection_sha256"] == selection["selection_sha256"], "Selection identity differs")
    records = read(folder / "samples.json")
    summary = read(folder / "summary.json")
    require(len(records) == len(selected) and summary["pending_samples"] == 0,
            "Agentless Java run is incomplete")
    require(summary["attempted_samples"] == len(selected), "Attempt count differs from selection")

    author = JavaAuthorCode(PROJECT / config["author_checkout"])
    generator = LocalGenerator(PROJECT, config)
    require(generator.identity == identity["generation"], "Generation server/model identity differs")
    from bug_localization.agentless_embedding import AgentlessEmbedding
    embedder = AgentlessEmbedding(PROJECT, config["embedding"])
    require(embedder.identity == identity["embedding"], "Embedding model identity differs")
    cache = sqlite3.connect((embedder.cache_dir / "vectors.sqlite3").as_uri() + "?mode=ro", uri=True)
    usage = Counter()
    successful = 0
    tool_calls = 0
    parse_errors = 0
    try:
        for record, sample in zip(records, selected):
            expected = sample["identity"]
            require(all(record.get(key) == value for key, value in expected.items()),
                    "Agentless Java report identity differs")
            case = folder / "cases" / f'{record["position"]:04d}'
            calls = sorted(case.glob("call_*.json"))
            require([path.name for path in calls] == [f"call_{i:03d}.json" for i in range(1, len(calls) + 1)],
                    "Agentless Java model call order has gaps")
            row = sample["report"]
            _, gold, query = prepare_report(
                row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
            source, manifest = get_snapshot(PROJECT, row["repo_name"], row["before_fix_sha"])
            documents, skipped = collect_files(source, manifest, base)
            inputs = read(case / "inputs.json")
            require(inputs == {"query": query, "source_commit": row["before_fix_sha"],
                               "candidate_files": [{"file_path": doc["file_path"], "sha256": doc["sha256"]}
                                                   for doc in documents]},
                    "Agentless Java query, commit or candidate pool differs")
            structure, structure_audit = build_java_structure(documents, author)
            require(read(case / "structure.json") == structure, "Agentless Java directory structure differs")
            require(read(case / "java_parse_audit.json") == structure_audit,
                    "Agentless Java parse diagnostics differ")
            parse_errors += sum(item["parse_error"] for item in structure_audit)
            paths = [doc["file_path"] for doc in documents]
            expected_messages = [make_java_messages(query, structure, author, stage="files"),
                                 make_java_messages(query, structure, author, stage="irrelevant")]
            for call_index, call_path in enumerate(calls):
                saved = read(call_path)
                request = saved["request"]
                require(saved["request_sha256"] == digest(request), "Agentless Java request checksum differs")
                require(set(request) == {"messages", "stage", "max_new_tokens", "temperature", "identity"},
                        "Unexpected Agentless Java generation request fields")
                stage = "files" if call_index == 0 else "irrelevant"
                require(request["messages"] == expected_messages[call_index]
                        and request["stage"] == stage
                        and request["max_new_tokens"] == (300 if stage == "files" else 2048)
                        and request["temperature"] == 0
                        and request["identity"] == digest(generator.identity),
                        "Agentless Java model prompt or budget differs")
                payload = saved["payload"]
                expected_payload = {
                    "model": generator.model_alias, "messages": expected_messages[call_index],
                    "max_tokens": 300 if stage == "files" else 2048, "temperature": 0,
                    "seed": config["seed"], "stream": False, "top_k": 0, "top_p": 1,
                    "min_p": 0, "repeat_penalty": 1.0, "cache_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                require(payload == expected_payload, "Agentless Java inference payload differs")
                # Exact message replay above proves that requests are built from
                # the report and source structure only. The evaluation labels
                # are never arguments to the prompt builder.
                usage["calls"] += 1
                usage["input_tokens"] += saved.get("input_tokens", 0)
                usage["output_tokens"] += saved.get("output_tokens", 0)
            if record["status"] == "failed":
                require((case / "error.json").exists(), "Failed Agentless Java report lacks diagnostics")
                continue

            successful += 1
            result_path = folder / record["result_file"]
            require(sha256_file(result_path) == record["result_sha256"], "Agentless Java result checksum differs")
            result = read(result_path)
            require(result["gold_files"] == gold and result["query"] == query
                    and result["candidate_files"] == inputs["candidate_files"],
                    "Agentless Java result inputs/labels differ")
            localization = read(case / "file_localization.json")
            ranking, ranking_audit = parse_java_file_response(localization["raw_response"], paths)
            require(localization["ranking"] == ranking and localization["parse_audit"] == ranking_audit,
                    "Agentless Java author file-list parsing differs")
            irrelevant = read(case / "irrelevant.json")
            retained, irrelevant_audit = filter_java_irrelevant_response(irrelevant["raw_response"], paths)
            require(irrelevant["retained_files"] == retained
                    and irrelevant["parse_audit"] == irrelevant_audit,
                    "Agentless Java author irrelevant-file filter differs")
            retained_docs = [doc for doc in documents if doc["file_path"] in set(retained)]
            chunks, chunk_audit = build_java_chunks(retained_docs, author, config["chunk_tokens"],
                                                    config["chunk_overlap"])
            require(read(case / "chunks.json") == chunks
                    and read(case / "chunk_parse_audit.json") == chunk_audit,
                    "Agentless Java chunk inventory differs")
            retrieval = read(case / "retrieval.json")
            require(retrieval["embedding_identity"] == embedder.fingerprint
                    and len(retrieval["documents"]) == len(chunks),
                    "Agentless Java retrieval identity or inventory differs")
            if chunks:
                vector_audits = retrieval["documents"]
                vectors = [_load_vector(cache, chunk["text"], audit_item, embedder.dimension)
                           for chunk, audit_item in zip(chunks, vector_audits)]
                query_audit = retrieval["query"]
                query_vector = _load_vector(cache, query_audit["embedding_text"],
                                            query_audit, embedder.dimension)
                import numpy as np
                scores = np.stack(vectors) @ query_vector
                expected_files, expected_chunks = rank_chunks(chunks, scores,
                                                              config["retrieval_chunk_limit"])
            else:
                expected_files, expected_chunks = [], []
            require(retrieval["ranking"] == expected_files and retrieval["ranked_chunks"] == expected_chunks,
                    "Agentless Java retrieval ranking does not match cached vectors")
            combined = combine_rankings(ranking, expected_files, config["combine_top_n"])
            require(result["model_ranking"] == ranking and result["retrieval_ranking"] == expected_files
                    and result["ranking"] == combined and set(combined).issubset(set(paths)),
                    "Agentless Java author ranking merge or candidate pool differs")
            metrics = ranking_metrics(combined, gold, 10)
            require(result["metrics"] == metrics == record["metrics"], "Agentless Java score differs")
            tool_calls += 0
    finally:
        cache.close()
        embedder.close()

    recalculated = aggregate_results(records, 10, len(selected))
    require(summary["metrics"] == recalculated["metrics"], "Agentless Java aggregate metrics differ")
    result = {"status": "passed", "complete": True, "samples": len(records),
              "successful": successful, "failed": len(records) - successful, "pending": 0,
              "metrics": summary["metrics"], "metrics_successful_only": summary["metrics_successful_only"],
              "usage": dict(usage), "java_parse_errors": parse_errors,
              "selection_sha256": selection["selection_sha256"],
              "identity_sha256": provenance["identity_sha256"]}
    write_json(folder / "verification.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/agentless_ghrb_20261214.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT / args.config
    run_path = args.run if args.run.is_absolute() else PROJECT / args.run
    print(json.dumps(audit(run_path, config_path, smoke=args.smoke), ensure_ascii=False, indent=2))
