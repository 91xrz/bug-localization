"""Run author LocAgent with the pinned local 7B-CL model."""
import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / '.runtime/locagent/deps'),
                str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
from bug_localization.locagent import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/locagent_7b_smoke.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((PROJECT / args.config).read_text())
    summary = run(PROJECT, config, PROJECT / args.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary['successful_instances'] != summary['instances'] or summary['tool_errors'] or not summary['tool_calls']:
        raise SystemExit(1)
