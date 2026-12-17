"""Run the registered B and AB policy or audit it on the frozen train and validation cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bug_localization.current_b import load_current, rank_current_b


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Changed B reference: {path}")
    return raw


def replay_case(item):
    meta, ranking_sha = item
    key = f"{meta['position']:04d}"
    folder = ROOT / "results/rghr/v3"
    path = folder / "inputs" / (key + ".gz")
    inputs = json.loads(gzip.decompress(verified_bytes(path, path.with_suffix(".sha256").read_text().strip())))
    source = ROOT / "results/b_lightweight/20261122_v1/inputs" / (key + ".json")
    raw = json.loads(verified_bytes(source, inputs["inputs"]["source"]))
    if (inputs["meta"] != meta or any(raw["sample"][k] != v for k, v in meta.items())
            or inputs["paths"] != [r["file_path"] for r in raw["b"]]):
        raise ValueError(f"Unpaired B inputs at {key}")
    symbols = dict(zip(inputs["paths"], inputs["symbols"], strict=True))
    got = rank_current_b(raw["a"], raw["b"], inputs["body"], symbols)
    ref = json.loads(verified_bytes(folder / "rankings/inventory/swe" / (key + ".json"), ranking_sha))
    if ref["meta"] != meta or ref["status"] != "ok" or got != ref["methods"]["UnionPlainClip"]:
        raise ValueError(f"B, AB or prior mismatch at {key}")
    return key


def verify_reference():
    # Read only the two development populations. No evaluation labels or model calls.
    docs = ROOT / "docs/rghr/v3"
    selection = json.loads((docs / "reference.json").read_bytes())["selection"]
    receipts = json.loads((docs / "receipts.json").read_bytes())["files"]
    counts, seen = {}, set()
    with ProcessPoolExecutor(max_workers=6) as workers:
        for split, size in (("train", 600), ("validation", 400)):
            rows = json.loads(verified_bytes(ROOT / f"results/rghr/v1/{split}.json", selection[split]))
            path = f"results/rghr/v3/evaluation/inventory_{split}.json"
            ranking_sha = json.loads(verified_bytes(ROOT / path, receipts[path]))["rankings"]
            if len(rows) != size or len(ranking_sha) != size:
                raise ValueError(f"Incomplete {split} inputs")
            keys = set(workers.map(replay_case, zip(rows, ranking_sha, strict=True), chunksize=5))
            if len(keys) != size or seen.intersection(keys):
                raise ValueError("Duplicated reference cases")
            seen.update(keys)
            counts[split] = len(keys)
    return {"exact_matches": counts, "verified_fields": ["B", "AB", "prior"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true", help="Verify the tracked definition and files")
    action.add_argument("--verify-reference", action="store_true", help="Replay train and validation from local caches")
    action.add_argument("--input", type=Path, help="One JSON object containing a, b, report and symbols")
    args = parser.parse_args()
    config = load_current()
    output = {"id": config["id"], "method": config["method"], "status": "passed"}
    if args.input:
        inputs = json.loads(args.input.read_bytes())
        output.update(rank_current_b(inputs["a"], inputs["b"], inputs["report"], inputs["symbols"]))
    elif args.verify_reference:
        output.update(verify_reference())
    print(json.dumps(output, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
