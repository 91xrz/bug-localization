"""Replay Java GenLoc predictions offline using source snapshots and cached vectors."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / p) for p in (
    ".runtime/genloc-deps", ".runtime/rrl-deps", ".runtime/igsil-deps", "src", "scripts/analysis")]

from audit_genloc import audit_calls, audit_retrieval, read, require
from bug_localization.batch import aggregate_results, mean_metrics, write_json
from bug_localization.bm25 import prepare_report, ranking_metrics
from bug_localization.embeddings import digest
from bug_localization.genloc_ghrb import (
    JavaAuthorCode, _exploration_messages, _verify_smoke, build_java_file_data, select_samples,
)
from bug_localization.genloc_tools import build_chunks
from bug_localization.ghrb_inputs import collect_files, get_snapshot
from bug_localization.snapshot import sha256_file


def audit_case(folder, config, base, identity, author, alias, sample, record):
    entry, row = sample["identity"], sample["report"]
    case = folder / "cases" / f'{entry["position"]:04d}'
    require(read(case / "record.json") == record and all(record.get(k) == v for k, v in entry.items()),
            "GenLoc GHRB terminal record or report identity differs")
    _, gold, query = prepare_report(row, {**base, "repository": row["repo_name"], "issue_id": row["issue_id"]})
    source, manifest = get_snapshot(PROJECT, row["repo_name"], row["before_fix_sha"])
    docs, skipped = collect_files(source, manifest, base)
    inputs = {"query": query, "source_commit": row["before_fix_sha"],
              "candidate_files": [{"file_path": d["file_path"], "sha256": d["sha256"]} for d in docs]}
    require(read(case / "inputs.json") == inputs, "GenLoc Java report or candidate inventory differs")
    files, diagnostics = build_java_file_data(docs)
    require(read(case / "file_data.json") == files and read(case / "java_parse_audit.json") == diagnostics,
            "GenLoc Java source parsing differs")
    chunks = build_chunks(files, config["chunk_tokens"])
    if chunks:
        require(read(case / "chunks.json") == chunks, "GenLoc Java chunk inventory differs")
    candidates = []
    if (case / "retrieval.json").exists():
        retrieval = audit_retrieval(PROJECT, config, identity["embedding"], case, query, chunks)
        candidates = retrieval["candidates"]
        require(record.get("initial_metrics") == ranking_metrics(candidates, gold, 10),
                "Initial retrieval metrics differ")
    else:
        require(record["status"] == "failed" and not record["model_calls"]
                and (not chunks or record["error"].startswith("CodeXEmbed input exceeds")),
                "Missing GenLoc retrieval without a recorded input failure")
    trace = audit_calls(case, query, files, candidates, author, config, identity["generation"], record, alias,
                        message_builder=_exploration_messages)
    events = trace["events"]
    usage = Counter(trace["usage"])
    usage["tool_calls"] += len(events)
    usage["method_body_calls"] += sum(e["name"] == "get_method_body" for e in events)
    usage["java_parse_error_files_encountered"] += sum(d["parse_error"] for d in diagnostics)
    if record["status"] == "failed":
        error = read(case / "error.json")
        require(error["error"] == record["error"] and error["error_type"] == record["error_type"]
                and trace["ranking"] is None and not (case / "result.json").exists(),
                "Failed GenLoc report has contradictory evidence")
        return usage
    target = case / "result.json"
    require(folder / record["result_file"] == target and sha256_file(target) == record["result_sha256"],
            "GenLoc Java result path or checksum differs")
    result = read(target)
    ranking = trace["ranking"]
    pool = {d["file_path"] for d in docs}
    require(result["ranking"] == ranking and 0 < len(ranking) == len(set(ranking)) <= 10
            and set(ranking) <= pool and result["initial_ranking"] == candidates, "GenLoc Java ranking differs")
    require(all(result[k] == v for k, v in {**inputs, **entry}.items()) and result["gold_files"] == gold
            and result["missing_gold"] == record["missing_gold"] == sorted(set(gold) - pool)
            and result["skipped_files"] == skipped and len(pool) == record["indexed_files"],
            "GenLoc Java evaluation inputs differ")
    require(result["metrics"] == record["metrics"] == ranking_metrics(ranking, gold, 10)
            and result["initial_metrics"] == record["initial_metrics"]
            and result["initial_recall_at_50"] == len(set(gold) & set(candidates)) / len(set(gold)),
            "GenLoc Java metrics differ")
    require(result["normalization"] == read(case / "normalization.json")
            and result["tool_calls"] == len(events) and result["iterations"] == record["model_calls"]
            and result["tool_errors"] == sum(not e["success"] for e in events)
            and result["method_body_calls"] == usage["method_body_calls"], "GenLoc Java tool use differs")
    return usage


@lru_cache(maxsize=1)
def _worker_author(checkout):
    return JavaAuthorCode(PROJECT / checkout)


def _replay(job):
    folder, identity, alias, sample, record = job
    config = identity["config"]
    return audit_case(folder, config, identity["base"], identity,
                      _worker_author(config["author_checkout"]), alias, sample, record)


def audit(folder, config_path=Path("configs/experiments/genloc_ghrb_20261214.json"), *, smoke=False, workers=1):
    require(1 <= workers <= 16, "Invalid worker count")
    folder = Path(folder).resolve()
    config = read(PROJECT / config_path)
    base = read(PROJECT / config["base_config"])
    selected, selection = select_samples(PROJECT, base, config, smoke=smoke)
    provenance = read(folder / "provenance.json")
    identity = provenance["identity"]
    summary, records = read(folder / "summary.json"), read(folder / "samples.json")
    require(read(folder / "effective_config.json") == {"genloc": config, "base": base}
            and identity["config"] == config and identity["base"] == base
            and digest(identity) == provenance["identity_sha256"] == summary["identity_sha256"],
            "GenLoc Java configuration or protocol identity differs")
    require(read(folder / "selection.json") == selection and selection["selection_sha256"] == identity["selection_sha256"]
            and len(records) == len(selected) == (3 if smoke else 134) and not summary["pending_samples"],
            "GenLoc Java selection differs or is incomplete")
    for name, checksum in identity["implementation"].items():
        require(sha256_file(folder / "implementation" / name) == checksum
                == sha256_file(PROJECT / "src/bug_localization" / name), "Implementation changed: " + name)
    if not smoke:
        gate = read(folder / "smoke_gate.json")
        require(gate == summary["smoke_gate"] == _verify_smoke(PROJECT, gate["folder"], identity),
                "GenLoc Java smoke evidence differs")
    author = JavaAuthorCode(PROJECT / config["author_checkout"])
    require(author.provenance == identity["author"], "GenLoc Java author source differs")
    manifest_path = PROJECT / config["server_manifest"]
    manifest = read(manifest_path)
    generation = identity["generation"]
    proof = read(manifest_path.parent / "gpu_verification.json")
    require(sha256_file(manifest_path) == generation["manifest_sha256"]
            and manifest["gguf_sha256"] == generation["model_sha256"] == proof["model_sha256"]
            and manifest["source_files_sha256"] == generation["source_files_sha256"]
            and proof["status"] == "verified" and proof["offloaded_layers"] == manifest["model_layers"]
            and proof["server_sha256"] == manifest["server_sha256"], "GenLoc generation manifest differs")
    usage = Counter()
    jobs = [(folder, identity, manifest["model_alias"], sample, record) for sample, record in zip(selected, records)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, counts in enumerate(executor.map(_replay, jobs), 1):
            usage.update(counts)
            print(f"GenLoc replay {i}/{len(records)}", flush=True)
    recalculated = aggregate_results(records, 10, len(selected))
    for field in ("selected_samples", "attempted_samples", "successful_samples", "failed_samples",
                  "pending_samples", "metrics", "metrics_successful_only", "coverage", "failures"):
        require(summary[field] == recalculated[field], "GenLoc aggregate differs: " + field)
    initial = [{"metrics": r["initial_metrics"]} for r in records if r["status"] == "ok"]
    require(summary["initial_retrieval_metrics_successful_only"] == mean_metrics(initial, len(initial), 10),
            "Initial retrieval aggregate differs")
    verification = {"status": "passed", "complete": True, "samples": len(records),
                    "successful": recalculated["successful_samples"], "failed": recalculated["failed_samples"],
                    "pending": 0, "metrics": recalculated["metrics"],
                    "metrics_successful_only": recalculated["metrics_successful_only"], "usage": dict(usage),
                    "selection_sha256": selection["selection_sha256"], "identity_sha256": digest(identity),
                    "samples_sha256": sha256_file(folder / "samples.json"),
                    "summary_sha256": sha256_file(folder / "summary.json")}
    write_json(folder / "verification.json", verification)
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/ghrb_java_adaptations/20261214_v1/genloc"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/genloc_ghrb_20261214.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(audit(PROJECT / args.run, args.config, smoke=args.smoke, workers=args.workers), indent=2))
