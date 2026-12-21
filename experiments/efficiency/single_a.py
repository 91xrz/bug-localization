"""Measure a live single-A request on an in-memory index, optionally followed by E5."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from hyrer.config import ROOT, load_config, resolve, write_json
from hyrer.pipeline import prepare_single_a
from hyrer.reranking.inference import predict
from hyrer.retrieval.prepare import single_a_index


def measure(index, report, config, rr=None):
    """Time fresh query encoding and ranking. All model outputs are materialized on CPU."""
    import torch

    devices = {torch.device(config['retrieval']['device'])}
    if rr is not None:
        devices.add(torch.device(config['reranking']['device']))
    gpu_ids = {d.index if d.index is not None else torch.cuda.current_device()
               for d in devices if d.type == 'cuda'}
    if config['retrieval']['device'] == 'cuda':
        gpu_ids.update(range(config['retrieval'].get('gpu_count', 1)))

    def synchronize():
        for device in gpu_ids:
            torch.cuda.synchronize(device)

    timings = {}
    synchronize()
    started = perf_counter()
    inp = prepare_single_a(index.search(report, timings=timings))
    timings['retrieval_seconds'] = perf_counter() - started - timings['query_seconds']
    ranking = inp['A']
    if rr is not None:
        ranking = predict(rr, inp, config['reranking'], config['fusion'], timings=timings)['ranking']
    synchronize()
    timings['total_seconds'] = perf_counter() - started
    return dict(retrieval_backend=inp['retrieval_backend'], timings=timings,
                A=inp['A'], ranking=ranking, prior=inp['prior'],
                chunk_ids=[d['chunk_id'] for d in inp['documents']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/default.yaml')
    parser.add_argument('--adapter', type=Path, help='Include Max, Joint and fusion with this E5 adapter')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    report = args.report.read_bytes().decode('utf-8')
    rr = None
    if args.adapter:
        from hyrer.reranking.model import LocalReranker
        from hyrer.training.adapter import load_adapter
        rr = load_adapter(LocalReranker(ROOT, config['reranking']), resolve(args.adapter))
    with single_a_index(args.repository, config) as index:
        measure(index, report, config, rr)  # Warm up the models outside the measured request.
        result = measure(index, report, config, rr)
    result['adapter'] = str(args.adapter) if args.adapter else None
    write_json(args.output, result)


if __name__ == '__main__':
    main()
