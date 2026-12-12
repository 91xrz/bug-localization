"""Train the pinned DreamLoc network on the local Commons CSV smoke corpus."""

import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / '.runtime/dreamloc-deps'), str(PROJECT / 'src')]

from bug_localization.dreamloc import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/dreamloc_csv_smoke.json'))
    parser.add_argument('--output', type=Path, required=True,
                        help='New output directory; existing results are never overwritten.')
    args = parser.parse_args()
    import json
    config = json.loads((PROJECT / args.config).read_text(encoding='utf-8'))
    summary = run(PROJECT, config, PROJECT / args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not summary['smoke_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
