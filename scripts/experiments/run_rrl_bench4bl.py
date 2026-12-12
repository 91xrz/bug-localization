"""Run/resume the historical RRL model adaptation on frozen Bench4BL reports.

The parent controller owns the local model server; this command never starts a
GPU service. --preflight does not contact a model endpoint or create results.
"""

import argparse
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/rrl_full_bench4bl_20261203.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/bench4bl_external/20261203_v1/rrl')
    parser.add_argument('--positions', help='Comma-separated master-selection positions for a separate smoke run')
    parser.add_argument('--selection', type=Path, help='Frozen smoke selection, verified against the full manifest')
    parser.add_argument('--max-new-samples', type=int, help='Stop cleanly after this many new terminal cases; preserve full denominator')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    sys.path[:0] = [str(ROOT / config['dependency_path']), str(ROOT / 'src')]
    from bug_localization.rrl_bench4bl import evaluate
    def interrupted(signum, frame):
        raise KeyboardInterrupt('RRL received signal ' + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    summary = evaluate(ROOT, config, ROOT / args.output,
        positions=[int(p) for p in args.positions.split(',')] if args.positions else None,
        selection_path=args.selection, max_new_samples=args.max_new_samples, preflight=args.preflight)
    print(json.dumps({key: summary[key] for key in ('status', 'selected_samples', 'attempted_samples',
        'successful_samples', 'failed_samples', 'pending_samples') if key in summary}, ensure_ascii=False), flush=True)
    return int(summary.get('failed_samples', 0) > 0)


if __name__ == '__main__':
    raise SystemExit(main())
