"""Complete shared C scores for SWE2294, then compare raw and frozen bounded C."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments"),
               str(ROOT / "scripts/analysis")]
from bug_localization.bounded_c import stable_order
from bug_localization.evidence_packets import file_packets
from bug_localization.reranking import LocalReranker
from bug_localization.snapshot import sha256_file


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError("Frozen file changed: " + str(path))
    return read(path)


def model_compatible(actual, expected):
    if actual != expected:
        difference = [k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k)]
        raise ValueError("Scorer identity differs: " + ", ".join(sorted(difference)))


def complete_scores(item, model_score, max_config, joint_config):
    """No model calls for cached/failed cases; missing inputs only otherwise."""
    counts = dict(reused_max=0, fresh_max=0, reused_joint=0, fresh_joint=0)
    if item["status"] != "ok":
        return dict(base=[], z=[], u=[], p=[], score_counts=counts)
    if item["mode"] == "legacy_cached":
        cached = item["cached_result"]
        if len(cached["base"]) != len(set(cached["base"])) or set(cached["base"]) != set(item["ab_order"]):
            raise ValueError("Cached candidate inventory differs")
        if any(len(cached[k]) != min(10, len(cached["base"])) for k in ("z", "u", "p")):
            raise ValueError("Cached head scores incomplete")
        stable_order(cached["z"], cached["u"], cached["p"], "raw")
        counts["reused_joint"] = len(item["cached_result"]["u"])
        return dict(item["cached_result"], score_counts=counts)
    if item["mode"] != "incremental":
        raise ValueError("Unknown preparation mode")
    if len(item["ab_order"]) != len(set(item["ab_order"])):
        raise ValueError("Duplicate AB candidate")
    documents = item["documents"]
    by_id = {d["chunk_id"]: d for d in documents}
    if len(by_id) != len(documents):
        raise ValueError("Duplicate selected chunk")
    expected = {cid for ids in item["chunk_ids"].values() for cid in ids}
    if set(by_id) != expected:
        raise ValueError("Incomplete selected documents")
    for path, ids in item["chunk_ids"].items():
        if not 1 <= len(ids) <= 3 or len(ids) != len(set(ids)):
            raise ValueError("Invalid per-file evidence inventory")
        if any(by_id[cid]["file_path"] != path for cid in ids):
            raise ValueError("Selected chunk belongs to another file")
    scores = dict(item["cached_chunk_scores"])
    if not set(scores) <= expected:
        raise ValueError("Unexpected cached chunk")
    missing = [d for d in documents if d["chunk_id"] not in scores]
    fresh = model_score(item["query"], [d["embedding_text"] for d in missing], max_config) if missing else []
    if len(fresh) != len(missing):
        raise ValueError("Incomplete fresh Max scores")
    counts.update(reused_max=len(scores), fresh_max=len(fresh))
    scores.update({d["chunk_id"]: s for d, s in zip(missing, fresh)})
    if not all(math.isfinite(s["score"]) for s in scores.values()):
        raise ValueError("Nonfinite model score")
    best = {p: max(scores[c]["score"] for c in ids) for p, ids in item["chunk_ids"].items()}
    if set(best) != set(item["ab_order"]):
        raise ValueError("Max score candidate inventory differs")
    base = sorted(item["ab_order"], key=lambda p: -best[p])
    head = base[:10]
    packets = file_packets([d for d in documents if d["file_path"] in head])
    packet_paths = {p["file_path"] for p in packets}
    if packet_paths != set(head):
        raise ValueError("Missing head packet")
    joint = {p: s for p, s in item.get("cached_joint_scores", {}).items() if p in packet_paths}
    missing_packets = [p for p in packets if p["file_path"] not in joint]
    fresh_joint = model_score(item["query"], [p["document"] for p in missing_packets], joint_config) if missing_packets else []
    if len(fresh_joint) != len(missing_packets):
        raise ValueError("Incomplete fresh joint scores")
    counts.update(reused_joint=len(joint), fresh_joint=len(fresh_joint))
    joint.update({p["file_path"]: s for p, s in zip(missing_packets, fresh_joint)})
    if not all(math.isfinite(s["score"]) for s in joint.values()):
        raise ValueError("Nonfinite joint score")
    return dict(base=base, z=[best[p] for p in head], u=[joint[p]["score"] for p in head],
                p=[item["prior"][p] for p in head], chunk_scores=scores, joint_scores=joint,
                joint_packets_sha256={p["file_path"]: hashlib.sha256(json.dumps(
                    {"query": item["query"], "packet": p}, sort_keys=True).encode()).hexdigest() for p in packets},
                score_counts=counts)


def run(output, limit=None):
    protocol = read(output / "protocol.json")
    config = protocol["config"]
    gpu = config["physical_gpu"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the frozen physical GPU")
    for path, digest in protocol.get("files_sha256", {}).items():
        source = Path(path) if Path(path).is_absolute() else ROOT / path
        if sha256_file(source) != digest:
            raise ValueError("Frozen dependency changed: " + str(source))
    entries = checked(output / "prepared_index.json", protocol["prepared_index_sha256"])
    checked(output / protocol["sources_manifest"], protocol["sources_manifest_sha256"])
    protocol_sha = sha256_file(output / "protocol.json")
    if len(entries) != 2294 or [r["position"] for r in entries] != list(range(1, 2295)):
        raise ValueError("Require complete original SWE2294 cohort")
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        model = None
        def infer(query, docs, scorer_config):
            nonlocal model
            if not docs:
                return []
            if model is None:
                raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                               "--format=csv,noheader,nounits"], text=True)
                free = {int(line.split(",")[0]): int(line.split(",")[1]) for line in raw.splitlines()}
                if free[gpu] < config["minimum_free_mib"]:
                    raise ValueError("Insufficient free GPU memory")
                import torch
                torch.set_num_threads(config["cpu_threads"])
                model = LocalReranker(ROOT, scorer_config)
                model_compatible(model.identity, protocol["model_identity"])
                save(output / "model_identity.json", {"physical_gpu": gpu, "identity": model.identity})
            model.config = scorer_config
            return model.score(query, docs)

        started = time.monotonic()
        done, created = 0, 0
        totals = dict(reused_max=0, fresh_max=0, reused_joint=0, fresh_joint=0)
        for entry in entries:
            position = entry["position"]
            source = output / entry["path"]
            item = checked(source, entry["sha256"])
            target = output / "scored" / f"{position:04d}.json"
            checksum = target.with_suffix(".sha256")
            if target.exists() and checksum.exists():
                result = checked(target, checksum.read_text().strip())
                if result["prepared_sha256"] != entry["sha256"] or result["protocol_sha256"] != protocol_sha:
                    raise ValueError("Scoring checkpoint provenance changed")
            else:
                before = time.monotonic()
                result = {k: item[k] for k in ("position", "dataset_row", "repository", "issue_id",
                          "before_fix_sha", "partition", "status", "gold", "ab_order")}
                result.update(complete_scores(item, infer, protocol["max_config"], protocol["joint_config"]))
                result.update(prepared_sha256=entry["sha256"], protocol_sha256=protocol_sha,
                              physical_gpu=gpu, elapsed_seconds=time.monotonic()-before)
                if item.get("expected_raw_ranking") is not None:
                    order = stable_order(result["z"], result["u"], result["p"], "raw")
                    ranking = [result["base"][i] for i in order] + result["base"][len(order):]
                    if ranking != item["expected_raw_ranking"]:
                        raise ValueError("Historical development500 ranking changed")
                save(target, result)
                checksum.write_text(sha256_file(target) + "\n")
                created += 1
            done += 1
            for key in totals:
                totals[key] += result["score_counts"][key]
            progress = dict(stage="scoring", completed=done, expected=len(entries),
                            newly_scored_this_session=created, last_position=position,
                            score_counts=totals, elapsed_session_seconds=time.monotonic()-started,
                            updated_unix=time.time())
            save(output / "progress.json", progress)
            if done % 10 == 0 or done == len(entries):
                print(json.dumps(progress), flush=True)
            if limit is not None and created >= limit:
                return
        save(output / "progress.json", progress | {"stage": "scoring_complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "evaluate", "all"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Score at most this many new records for a smoke/resume check")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        if args.action in ("prepare", "all"):
            from prepare_bounded_c_full_swe import prepare
            prepare(output)
        if args.action in ("run", "all"):
            run(output, args.limit)
        if args.action in ("evaluate", "all") and args.limit is None:
            from evaluate_bounded_c_full_swe import evaluate
            evaluate(output)
    except Exception:
        if output.exists():
            save(output / "error.json", {"action": args.action, "time": time.time(),
                                         "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
