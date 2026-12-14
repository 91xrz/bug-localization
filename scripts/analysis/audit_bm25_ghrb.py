"""Independently replay and audit every GHRB Java BM25 index and ranking."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from bug_localization.batch import write_json
from bug_localization.bm25 import analyze_query, prepare_report, ranking_metrics, index_definition
from bug_localization.bm25_ghrb import read, select_full
from bug_localization.embeddings import digest
from bug_localization.ghrb_inputs import collect_files, get_snapshot
from bug_localization.snapshot import sha256_file


def audit(folder, config_path=Path("configs/retrieval/ghrb/bm25.json")):
    from elasticsearch import Elasticsearch

    folder = Path(folder).resolve()
    config = read(PROJECT / config_path)
    samples, selection = select_full(PROJECT, config,
                                     "results/ghrb_external/20261203_v1/selection.json")
    identity = read(folder / "run_identity.json")
    summary = read(folder / "summary.json")
    records = read(folder / "samples.json")
    if (summary["is_final"] is not True or summary["pending_samples"] != 0
            or len(records) != 134 or identity["selection_sha256"] != selection["selection_sha256"]):
        raise ValueError("BM25 GHRB result set or selection is incomplete")
    client = Elasticsearch(config["endpoint"], request_timeout=120)
    try:
        info = dict(client.info())
        if info["cluster_name"] != config["cluster_name"]:
            raise ValueError("BM25 audit connected to an unexpected Elasticsearch cluster")
        for record, sample in zip(records, samples):
            expected = sample["identity"]
            if record.get("status") != "ok" or any(record.get(key) != value for key, value in expected.items()):
                raise ValueError("BM25 sample status or identity differs")
            case = folder / "cases" / f'{record["position"]:04d}'
            result_path = case / "result.json"
            result = read(result_path)
            if sha256_file(result_path) != record["result_sha256"]:
                raise ValueError("BM25 result checksum mismatch")
            row = sample["report"]
            _, gold, query_text = prepare_report(
                row, {**config, "repository": row["repo_name"], "issue_id": row["issue_id"]})
            source, manifest = get_snapshot(PROJECT, row["repo_name"], row["before_fix_sha"])
            documents, skipped = collect_files(source, manifest, config)
            candidate_files = [{"file_path": doc["file_path"], "sha256": doc["sha256"]}
                               for doc in documents]
            inputs = read(case / "inputs.json")
            if (inputs.get("query") != query_text or inputs.get("candidate_files") != candidate_files
                    or inputs.get("source_commit") != row["before_fix_sha"]
                    or inputs.get("source_provenance") != manifest["source_provenance"]):
                raise ValueError("BM25 query, Java candidates or source provenance differs")
            if (result["candidate_files"] != candidate_files or result["skipped_files"] != skipped
                    or result["gold_files"] != gold or result["query"] != query_text):
                raise ValueError("BM25 result inputs, labels or skipped files differ")
            index = result["index"]
            fingerprint = hashlib.sha256(json.dumps({
                "definition": index_definition(config["bm25"]),
                "files": [(doc["file_path"], doc["sha256"]) for doc in documents],
            }, sort_keys=True).encode()).hexdigest()
            ownership = {"project": "bug-localization-ghrb-bm25", "repository": row["repo_name"],
                         "commit": row["before_fix_sha"], "fingerprint": fingerprint}
            if result["index_fingerprint"] != fingerprint:
                raise ValueError("BM25 index fingerprint differs")
            mapping = client.indices.get_mapping(index=index)[index]["mappings"]
            if mapping.get("_meta") != ownership or client.count(index=index)["count"] != len(documents):
                raise ValueError("BM25 index ownership or candidate count differs")
            analyzed = analyze_query(client, index, query_text)
            if len({token["token"] for token in analyzed["tokens"]}) != result["query_unique_terms"]:
                raise ValueError("BM25 query analysis token count differs")
            terms = list(dict.fromkeys(token["token"] for token in analyzed["tokens"]))[:config["max_query_terms"]]
            query = {"bool": {"should": [{"term": {"content": term}} for term in terms],
                              "minimum_should_match": 1}}
            response = client.search(index=index, query=query, size=config["top_k"],
                                     source_includes=["file_path"], track_total_hits=True,
                                     sort=[{"_score": "desc"}, {"file_path": "asc"}])
            scores = [{"rank": i, "file_path": hit["_source"]["file_path"], "score": hit["_score"]}
                      for i, hit in enumerate(response["hits"]["hits"], 1)]
            if scores != result["scores"] or response["hits"]["total"]["value"] != result["total_matching_files"]:
                raise ValueError("BM25 Elasticsearch ranking or scores do not replay")
            ranking = [item["file_path"] for item in scores]
            metrics = ranking_metrics(ranking, gold, 10)
            if ranking != result["ranking"] or metrics != result["metrics"] or metrics != record["metrics"]:
                raise ValueError("BM25 ranking or sample metrics differ")
        verification = {
            "status": "passed", "complete": True, "samples": len(records),
            "successful": len(records), "failed": 0, "pending": 0,
            "selection_sha256": selection["selection_sha256"],
            "metrics_successful_only": summary["metrics_successful_only"],
            "checks": ["frozen selection", "source/candidate SHA256", "index ownership/count",
                       "query analysis", "Elasticsearch ranking replay", "per-report and aggregate metrics"],
        }
        write_json(folder / "verification.json", verification)
        return verification
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path,
                        default=Path("results/ghrb_java_adaptations/20261214_v1/bm25"))
    args = parser.parse_args()
    run_path = args.run if args.run.is_absolute() else PROJECT / args.run
    print(json.dumps(audit(run_path), ensure_ascii=False, indent=2))
