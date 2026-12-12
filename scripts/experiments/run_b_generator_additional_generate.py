"""Generate additional-model B queries in a pinned, isolated loading runtime."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / '.runtime/b_generator_additional/accelerate-1.12.0'
if not (RUNTIME / 'accelerate').is_dir():
    raise RuntimeError('Missing isolated accelerate1.12.0 runtime: ' + str(RUNTIME))
# This must precede every transformers import. Historical workers keep their
# unchanged virtual environment and do not see this additional dependency.
sys.path[:0] = [str(RUNTIME), str(PROJECT / 'src')]
from bug_localization.b_generator_additional import read, run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/b_generator_swap_additional_20261205.json'))
    parser.add_argument('--model', choices=('gemma4_12b', 'qwen25_7b'), required=True)
    parser.add_argument('--positions', help='Original full-selection positions, or every report when omitted')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    config = read(PROJECT / args.config)
    print(json.dumps(run(PROJECT, config, args.model,
        (PROJECT / (args.output or config['output'])).resolve(), args.positions, args.preflight),
        ensure_ascii=False, indent=2))
