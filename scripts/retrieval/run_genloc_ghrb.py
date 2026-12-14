"""Run the Java-adapted GenLoc workflow on all frozen GHRB reports."""

import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / item) for item in (
    ".runtime/genloc-deps", ".runtime/rrl-deps", ".runtime/igsil-deps", "src")]

from bug_localization.genloc_ghrb import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/genloc_ghrb_20261214.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/ghrb_java_adaptations/20261214_v1/genloc"))
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-run", type=Path)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result = run(PROJECT, config, args.output, check_only=args.check_only,
                 smoke=args.smoke, smoke_run=args.smoke_run)
    if args.check_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        folder, summary = result
        print("Results:", folder)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary["pending_samples"]:
            raise SystemExit(2)
        if summary["failed_samples"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
