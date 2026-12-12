"""Run local Agentless complete file-level localization on smoke6 or full2294."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from bug_localization.agentless import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/agentless_full_swe_20261209_gpu.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-run', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    config = json.loads((PROJECT / args.config).read_text())
    if args.smoke:
        config['selection_manifest'] = config['smoke_selection_manifest']
    result = run(PROJECT, config, args.output, check_only=args.check_only, smoke_run=args.smoke_run)
    if args.check_only:
        print(json.dumps(result, indent=2))
    else:
        folder, summary = result
        print(json.dumps(summary, indent=2), flush=True)
        if summary['pending_samples'] or (args.smoke and summary['failed_samples']):
            raise SystemExit(1)
