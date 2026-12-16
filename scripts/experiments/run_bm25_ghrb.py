"""Run the frozen 134-report Java GHRB BM25 baseline sequentially."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))

from bug_localization.batch import write_json
from bug_localization.bm25_ghrb import run


def finish_progress(folder, summary):
    """Publish completion only after the final batch summary is committed."""
    if (summary["status"] == "completed" and summary["is_final"] and not summary["pending_samples"]
            and summary["attempted_samples"] == summary["selected_samples"]):
        write_json(folder / "progress.json", {
            "status": summary["status"], "completed": summary["attempted_samples"],
            "selected": summary["selected_samples"], "updated_at": datetime.now(timezone.utc).isoformat(),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/retrieval/ghrb/bm25.json")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "results/ghrb_java_adaptations/20261214_v1/bm25")
    parser.add_argument("--selection", default="results/ghrb_external/20261203_v1/selection.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    summary = run(PROJECT, config, args.output, selection_path=args.selection)
    finish_progress(PROJECT / args.output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
