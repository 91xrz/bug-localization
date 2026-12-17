"""Check the frozen SWE protocol, export a split or summarize one completed run."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.swe_protocol import SPLITS, SWEProtocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check-only', action='store_true', help='Check the tracked protocol and full selection')
    action.add_argument('--verify-source', action='store_true', help='Also check the original BLRanker split files')
    action.add_argument('--split', choices=SPLITS, help='Print report identities in original SWE order')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--selection-manifest', action='store_true', help='Export a retrieval selection with local positions')
    mode.add_argument('--samples', type=Path, help='Summarize a completed split or full 2294-report JSON array')
    args = parser.parse_args()
    if not args.split and (args.selection_manifest or args.samples):
        parser.error('--selection-manifest and --samples require --split')
    protocol = SWEProtocol()
    if args.samples:
        output = protocol.summarize(args.split, json.loads(args.samples.read_bytes()))
    elif args.selection_manifest:
        output = protocol.selection_manifest(args.split)
    elif args.split:
        output = protocol.reports(args.split)
    else:
        output = {'protocol': protocol.config['id'], 'status': 'passed', 'counts': protocol.counts}
        if args.verify_source:
            splits = protocol.verify_source()
            output['source'] = protocol.config['source_definition']
            output['groups'] = len({r['group_id'] for rows in splits.values() for r in rows})
    print(json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
