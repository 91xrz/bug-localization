"""Run the shared E5 reranker or replay its saved raw scores."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    from hyrer.config import ROOT, load_config, read_json, write_json, resolve
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Output of preprocess.py')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/default.yaml')
    parser.add_argument('--adapter', type=Path, help='E5 adapter directory')
    parser.add_argument('--base', action='store_true', help='Use the unadapted base-model capacity control')
    parser.add_argument('--scores', type=Path, help='Replay saved chunk and Joint scores on CPU')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.base and args.adapter:
        parser.error('--base and --adapter are mutually exclusive')
    from hyrer.reranking.inference import predict, replay
    inp = read_json(args.input)
    if args.scores:
        result = replay(inp, read_json(args.scores))
    else:
        cfg = load_config(args.config)
        rr = None
        if inp['status'] != 'failed' and inp['paths']:
            from hyrer.reranking.model import LocalReranker
            rr = LocalReranker(ROOT, cfg['reranking'])
            if not args.base:
                from hyrer.training.adapter import load_adapter
                load_adapter(rr, resolve(args.adapter or cfg['reranking']['adapter']))
        result = predict(rr, inp, cfg['reranking'], cfg['fusion'])
    write_json(args.output, result)


if __name__ == '__main__':
    main()
