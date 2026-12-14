"""Run the frozen 134-report Java GHRB BM25 baseline sequentially."""

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from bug_localization.bm25_ghrb import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/retrieval/ghrb/bm25.json")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "results/ghrb_java_adaptations/20261214_v1/bm25")
    parser.add_argument("--selection", default="results/ghrb_external/20261203_v1/selection.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run(PROJECT, config, args.output, selection_path=args.selection)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
