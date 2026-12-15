"""Run the Java-adapted Agentless workflow on the frozen GHRB cohort."""

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / ".runtime/agentless-deps"), str(PROJECT / "src")]
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from bug_localization.agentless_ghrb import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/agentless_ghrb_20261214.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-run", type=Path)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else PROJECT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path("results/ghrb_java_adaptations/20261214_v1")
    output = args.output or root / ("smoke/agentless" if args.smoke else "agentless")
    result = run(PROJECT, config, output, smoke=args.smoke, smoke_run=args.smoke_run or root / "smoke/agentless")
    folder, summary = result
    print("Results:", folder)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["pending_samples"]:
        raise SystemExit(2)
    if summary["failed_samples"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
