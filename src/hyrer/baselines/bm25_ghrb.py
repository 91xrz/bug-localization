"""Full offline Java BM25 evaluation on the frozen 134-report GHRB set."""
from hyrer.paths import module_file

from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time

from hyrer.data.batch import write_json
from hyrer.retrieval.bm25 import analyze_query, index_definition, prepare_report, ranking_metrics, validate_config
from hyrer.retrieval.embeddings import digest
from hyrer.data.ghrb_inputs import collect_files, get_snapshot
from hyrer.data.snapshot import sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_full(project, base, selection_path):
    from datasets import load_from_disk

    rows = load_from_disk(str(project / "datasets" / base["dataset"]))[base["split"]]
    frozen = read(project / selection_path)
    if len(rows) != 134 or len(frozen["samples"]) != 134:
        raise ValueError("GHRB BM25 requires the complete frozen 134-report split")
    metadata = project / "datasets" / base["dataset"] / base["split"] / "dataset_info.json"
    if sha256_file(metadata) != frozen["dataset_metadata_sha256"]:
        raise ValueError("GHRB dataset metadata changed")
    samples = []
    seen = set()
    for position, row in enumerate(rows, 1):
        identity = {
            "position": position,
            "dataset_row": position - 1,
            "repository": row["repo_name"],
            "issue_id": row["issue_id"],
            "before_fix_sha": row["before_fix_sha"],
            "query_sha256": hashlib.sha256(json.dumps(
                {field: row.get(field) for field in base["query_fields"]},
                sort_keys=True).encode()).hexdigest(),
            "labels_sha256": hashlib.sha256(str(row["updated_files"]).encode()).hexdigest(),
        }
        key = identity["repository"], identity["issue_id"]
        if key in seen:
            raise ValueError("Duplicate GHRB report identity")
        seen.add(key)
        samples.append({"identity": identity, "report": row})
    manifest_samples = [item["identity"] for item in samples]
    if manifest_samples != frozen["samples"] or digest(manifest_samples) != frozen["selection_sha256"]:
        raise ValueError("GHRB report selection, query or labels changed")
    return samples, frozen


def _terminal_record(folder, sample):
    identity = sample["identity"]
    case = folder / "cases" / f'{identity["position"]:04d}'
    record_path = case / "record.json"
    if not record_path.exists():
        return None
    record = read(record_path)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("BM25 resume report identity differs")
    if record.get("status") != "ok":
        raise ValueError("BM25 only resumes complete successful report records")
    result = case / "result.json"
    if sha256_file(result) != record.get("result_sha256"):
        raise ValueError("BM25 committed result checksum differs")
    return record


def run(project, config, output, *, selection_path="data/splits/ghrb.json"):
    project = Path(project).resolve()
    config = dict(config)
    config.update(dataset="ghrb_formatted", split="test", query_fields=["body"],
                  extensions=[".java"], top_k=10)
    validate_config(config)
    if config.get("source_provider") is not None:
        raise ValueError("GHRB BM25 must use the verified buggy-commit source protocol")
    samples, selection = select_full(project, config, selection_path)
    folder = (project / output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock_file = (folder / ".lock").open("a")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

    from elasticsearch import Elasticsearch, helpers

    client = Elasticsearch(config["endpoint"], request_timeout=120)
    try:
        info = dict(client.info())
        if info.get("cluster_name") != config["cluster_name"] or not info["version"]["number"].startswith("9."):
            raise ValueError("Unexpected Elasticsearch cluster or version")
        identity = {
            "selection_sha256": selection["selection_sha256"],
            "dataset_metadata_sha256": selection["dataset_metadata_sha256"],
            "config": config,
            "method": "Elasticsearch BM25 file-level retrieval",
            "source_policy": "GHRB buggy_commit; verified local Java snapshots; UTF-8 replacement decoding",
            "candidate_policy": "all eligible Java production and test files; 2 MiB limit; shared exclusions",
            "label_policy": "all original labels retained, including non-Java and unavailable files",
            "implementation_sha256": {
                name: sha256_file(module_file(name))
                for name in ("bm25_ghrb.py", "bm25.py", "ghrb_inputs.py")
            },
            "elasticsearch": {"cluster": info["cluster_name"], "version": info["version"]["number"]},
        }
        identity_path = folder / "run_identity.json"
        if identity_path.exists():
            if read(identity_path) != identity:
                raise ValueError("BM25 resume identity differs; preserve the old run")
        else:
            write_json(identity_path, identity)
            write_json(folder / "selection.json", selection)
            write_json(folder / "effective_config.json", config)

        records = []
        for sample in samples:
            prior = _terminal_record(folder, sample)
            if prior:
                records.append(prior)
        write_json(folder / "samples.json", records)

        for position, sample in enumerate(samples, 1):
            entry = sample["identity"]
            if any(record["position"] == position for record in records):
                continue
            row = sample["report"]
            case = folder / "cases" / f"{position:04d}"
            case.mkdir(parents=True, exist_ok=True)
            write_json(folder / "progress.json", {
                **entry, "status": "running", "completed": len(records),
                "selected": len(samples), "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            started = time.monotonic()
            _, gold, query_text = prepare_report(
                row, {**config, "repository": row["repo_name"], "issue_id": row["issue_id"]})
            source, manifest = get_snapshot(project, row["repo_name"], row["before_fix_sha"])
            documents, skipped = collect_files(source, manifest, config)
            candidates = [{"file_path": doc["file_path"], "sha256": doc["sha256"]}
                          for doc in documents]
            write_json(case / "inputs.json", {
                **entry, "query": query_text, "source_commit": row["before_fix_sha"],
                "candidate_files": candidates, "source_provenance": manifest["source_provenance"],
            })

            definition = index_definition(config["bm25"])
            fingerprint = hashlib.sha256(json.dumps({
                "definition": definition,
                "files": [(doc["file_path"], doc["sha256"]) for doc in documents],
            }, sort_keys=True).encode()).hexdigest()
            safe_repository = row["repo_name"].replace("/", "-").replace("_", "-").lower()
            index = f"ghrb-bm25-{safe_repository}-{row['before_fix_sha'][:12]}-{fingerprint[:10]}"
            ownership = {"project": "bug-localization-ghrb-bm25", "repository": row["repo_name"],
                         "commit": row["before_fix_sha"], "fingerprint": fingerprint}
            definition["mappings"]["_meta"] = ownership
            if client.indices.exists(index=index):
                existing = client.indices.get_mapping(index=index)[index]["mappings"].get("_meta")
                if existing != ownership:
                    raise ValueError("Existing GHRB index has different ownership or contents")
            else:
                client.indices.create(index=index, **definition)
            count = client.count(index=index)["count"]
            if count < len(documents):
                actions = ({"_index": index,
                            "_id": hashlib.sha256(doc["file_path"].encode()).hexdigest(),
                            "_source": doc} for doc in documents)
                helpers.bulk(client, actions, chunk_size=100, max_chunk_bytes=5 * 1024 * 1024)
                client.indices.refresh(index=index)
            count = client.count(index=index)["count"]
            if count != len(documents):
                raise ValueError(f"Incomplete BM25 index {index}: {count}/{len(documents)}")
            analyzed = analyze_query(client, index, query_text)
            terms = list(dict.fromkeys(token["token"] for token in analyzed["tokens"]))
            chosen = terms[:config["max_query_terms"]]
            if not chosen:
                raise ValueError("BM25 analyzer returned no query terms")
            query = {"bool": {"should": [{"term": {"content": term}} for term in chosen],
                              "minimum_should_match": 1}}
            response = client.search(index=index, query=query, size=config["top_k"],
                                     source_includes=["file_path"], track_total_hits=True,
                                     sort=[{"_score": "desc"}, {"file_path": "asc"}])
            ranking = [hit["_source"]["file_path"] for hit in response["hits"]["hits"]]
            pool = {doc["file_path"] for doc in documents}
            if not set(ranking).issubset(pool):
                raise ValueError("BM25 ranking escaped the frozen candidate pool")
            result = {
                **entry, "dataset": "ghrb_formatted", "split": "test",
                "query": query_text, "query_fields": ["body"], "query_unique_terms": len(terms),
                "query_used_terms": len(chosen), "query_truncated": len(terms) > len(chosen),
                "source_commit": row["before_fix_sha"], "source_provenance": manifest["source_provenance"],
                "index": index, "index_fingerprint": fingerprint, "indexed_files": count,
                "candidate_files": candidates, "skipped_files": skipped,
                "gold_files": gold, "missing_gold": sorted(set(gold) - pool),
                "ranking": ranking,
                "scores": [{"rank": i, "file_path": hit["_source"]["file_path"],
                            "score": hit["_score"]}
                           for i, hit in enumerate(response["hits"]["hits"], 1)],
                "total_matching_files": response["hits"]["total"]["value"],
                "metrics": ranking_metrics(ranking, gold, 10),
                "bm25": config["bm25"], "elapsed_seconds": time.monotonic() - started,
            }
            result_path = case / "result.json"
            write_json(result_path, result)
            record = {**entry, "status": "ok", "metrics": result["metrics"],
                      "indexed_files": count, "missing_gold": result["missing_gold"],
                      "result_sha256": sha256_file(result_path),
                      "elapsed_seconds": result["elapsed_seconds"]}
            write_json(case / "record.json", record)
            records.append(record)
            records.sort(key=lambda item: item["position"])
            write_json(folder / "samples.json", records)
            summary = _summary(records, len(samples), identity["selection_sha256"])
            write_json(folder / "summary.json", summary)
            print(f"[{position}/{len(samples)}] BM25 {row['repo_name']} #{row['issue_id']} "
                  f"files={count} rank={ranking[:3]}", flush=True)

        summary = _summary(records, len(samples), identity["selection_sha256"])
        summary["status"] = "completed" if summary["pending_samples"] == 0 else "running"
        summary["is_final"] = summary["pending_samples"] == 0
        write_json(folder / "summary.json", summary)
        if summary["pending_samples"]:
            raise RuntimeError("BM25 GHRB run is incomplete")
        return summary
    finally:
        client.close()


def _summary(records, selected, selection_sha256):
    ok = [record for record in records if record["status"] == "ok"]
    fields = {
        "MAP@10": "average_precision_at_k", "MRR@10": "reciprocal_rank_at_k",
        "Top-1": "top_1", "Top-5": "top_5", "Top-10": "top_10",
        "MeanRecall@10": "recall_at_k",
    }
    metrics = {name: sum(record["metrics"][key] for record in ok) / len(ok) if ok else None
               for name, key in fields.items()}
    return {"method": "BM25", "dataset": "ghrb_formatted/test", "selected_samples": selected,
            "attempted_samples": len(records), "successful_samples": len(ok),
            "failed_samples": len(records) - len(ok), "pending_samples": selected - len(records),
            "selection_sha256": selection_sha256, "metrics_successful_only": metrics,
            "status": "running", "is_final": False}
