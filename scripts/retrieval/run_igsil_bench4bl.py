"""Run/resume the isolated IGSIL Java file-level adapter on the frozen Bench4BL manifest."""
import argparse
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / name) for name in ('.runtime/igsil-deps', '.runtime/rrl-deps', 'src')]
from bug_localization.igsil_bench4bl import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT / 'configs/experiments/igsil_full_bench4bl_20261203.json')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/bench4bl_external/20261203_v1/igsil')
    parser.add_argument('--limit', type=int, help='Explicit smoke prefix only; full run omits this option')
    parser.add_argument('--selection', type=Path, help='Explicit 1-50 report smoke manifest; full run uses the frozen config')
    args = parser.parse_args()
    config = json.loads((PROJECT / args.config).read_text())
    _, summary = run(PROJECT, config, args.output, limit=args.limit, selection_manifest=args.selection)
    if summary['failed_samples']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
