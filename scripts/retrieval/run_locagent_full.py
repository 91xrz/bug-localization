"""Run or resume one frozen SWE2294 LocAgent evaluation."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / '.runtime/locagent/deps'), str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from bug_localization.locagent_full import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/locagent_full_swe_20261211.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server-manifest', type=Path)
    args = parser.parse_args()
    config = json.loads((PROJECT / args.config).read_text())
    if args.server_manifest:
        config['server_manifest'] = str(args.server_manifest)
    summary = run(PROJECT, config, PROJECT / args.output)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    raise SystemExit(0 if summary['failed_samples'] == 0 else 3)
