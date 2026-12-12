"""Generate audited B queries with a selected local model; GPU ownership is external."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.b_generator_swap import read, run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/b_generator_swap_20261204.json'))
    parser.add_argument('--model', choices=['mistral7b', 'qwen25coder7b'], required=True)
    parser.add_argument('--positions', help='Comma-separated full-selection positions; omitted means every report')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true', help='Hash/verify model, template and inputs without loading weights')
    args = parser.parse_args()
    config = read(PROJECT / args.config)
    result = run(PROJECT, config, args.model, (PROJECT / (args.output or config['output'])).resolve(),
                 args.positions, args.preflight)
    print(json.dumps(result, ensure_ascii=False, indent=2))
