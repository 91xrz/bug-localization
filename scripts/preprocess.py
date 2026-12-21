"""Prepare single-A or legacy A/B evidence, or export the fixed SWE split manifests."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    from hyrer.config import ROOT, load_config, read_json, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source', type=Path, help='Saved raw single-A or A/Q0 similarities (.json or .json.gz)')
    mode.add_argument('--report', type=Path, help='UTF-8 original bug report')
    mode.add_argument('--splits', action='store_true', help='Export exact fixed split identities')
    parser.add_argument('--repository', type=Path, help='Already checked-out pre-fix source')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/default.yaml')
    parser.add_argument('--hypothesis', type=Path, help='Previously generated four-field hypothesis JSON')
    parser.add_argument('--single-route', action='store_true',
                        help='Single-route original-report retrieval without hypothesis B or test files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.splits:
        from hyrer.evaluation.protocol import SWEProtocol
        protocol = SWEProtocol()
        for split in protocol.counts:
            write_json(args.output/(split+'.json'), protocol.selection_manifest(split))
    elif args.single_route:
        if args.hypothesis is not None:
            parser.error('--single-route does not accept --hypothesis')
        from hyrer.pipeline import prepare_single_a
        if args.source:
            source = read_json(args.source)
        else:
            if args.repository is None:
                parser.error('--report requires --repository with pre-fix source')
            from hyrer.retrieval.prepare import prepare_single_source
            source = prepare_single_source(args.report.read_bytes().decode('utf-8'), args.repository,
                                           load_config(args.config))
        write_json(args.output, prepare_single_a(source))
    else:
        from hyrer.pipeline import prepare_abc
        if args.source:
            source = read_json(args.source)
        else:
            if args.repository is None:
                parser.error('--report requires --repository with pre-fix source')
            from hyrer.retrieval.prepare import prepare_source
            source = prepare_source(args.report.read_bytes().decode('utf-8'), args.repository,
                                    load_config(args.config),
                                    hypothesis=read_json(args.hypothesis) if args.hypothesis else None)
        write_json(args.output, prepare_abc(source))


if __name__ == '__main__':
    main()
