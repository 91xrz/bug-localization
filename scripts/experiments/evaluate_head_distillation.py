"""Select latency optimizations on development data, then evaluate the locked student."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from run_head_distillation import (LocalReranker, encoded, evaluate, load_adapter, now, predict,
                                   rank_head, read, save, verify)
from train_c_lora import LowRankLinear
from bug_localization.bm25 import ranking_metrics
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def model_for(out, selection, device, merged=False):
    import torch
    torch.set_num_threads(6)
    original = read(ROOT / 'configs/retrieval/reranker.json')
    rr = LocalReranker(ROOT, {**original, 'device': device, 'max_tokens': selection['input_tokens']})
    if selection['adapter']:
        load_adapter(rr, selection['adapter'])
        if merged:
            replacements = [(name, module) for name, module in rr.model.named_modules() if isinstance(module, LowRankLinear)]
            with torch.no_grad():
                for name, layer in replacements:
                    weight = layer.base.weight.float() + layer.scale * (layer.lora_b @ layer.lora_a)
                    layer.base.weight.copy_(weight.to(layer.base.weight.dtype))
                    parent, _, attr = name.rpartition('.')
                    setattr(rr.model.get_submodule(parent), attr, layer.base)
    rr.model.eval()
    return rr


def optimize(out, device):
    import torch
    protocol = verify(out)
    if device != 'cuda:' + str(read(out / 'benchmark_device.json')['physical_gpu']):
        raise ValueError('Use the registered benchmark GPU')
    frozen = read(out / 'accuracy_selection.json')
    best = frozen['best']
    if sha256_file(Path(best['validation_file'])) != best['validation_sha256']:
        raise ValueError('Selected development result changed')
    rows = read(out / 'data/validation.json')
    variants = [('adapter_reference', False, best['input_tokens'], best['microbatch_tokens']),
                ('merged_same_context', True, best['input_tokens'], best['microbatch_tokens']),
                ('merged_batch8192', True, best['input_tokens'], 8192),
                ('merged_short2048', True, 2048, 8192)]
    summaries = []
    for name, merged, limit, budget in variants:
        choice = {**best, 'input_tokens': limit, 'microbatch_tokens': budget}
        rr = model_for(out, choice, device, merged)
        groups = encoded(rr, rows, limit)
        cfg = {**protocol['config'], 'fusion_weights': [best['weight']], 'microbatch_tokens': budget}
        # Warm the chosen execution path before collecting comparable timings.
        for group in [g for g in groups if g['ids']][:2]:
            predict(rr, group, budget)
        result = evaluate(rr, groups, cfg)
        path = out / 'optimization' / (name + '.json')
        save(path, result)
        metrics = result['summary'][str(best['weight'])]
        if name == 'adapter_reference' and any(abs(metrics[k] - best['metrics'][k]) > 1e-12 for k in ('MAP@10', 'Top1')):
            raise ValueError('Reloaded checkpoint does not reproduce development selection')
        summary = {'variant': name, 'merged': merged, 'input_tokens': limit, 'microbatch_tokens': budget,
                   'metrics': metrics, 'scoring_seconds': sum(r['scoring_seconds'] for r in result['records']),
                   'mean_seconds': sum(r['scoring_seconds'] for r in result['records']) / len(rows),
                   'accuracy_preserved': all(metrics[k] >= best['metrics'][k] - 1e-12 for k in ('MAP@10', 'Top1')),
                   'prediction_file': str(path.resolve()), 'prediction_sha256': sha256_file(path),
                   'query_truncated_inputs': sum(x['query_truncated'] for g in groups for x in g['lengths']),
                   'document_truncated_inputs': sum(x['document_truncated'] for g in groups for x in g['lengths'])}
        summaries.append(summary)
        print(summary, flush=True)
        del rr, groups
        gc.collect()
        torch.cuda.empty_cache()
    valid = [r for r in summaries if r['accuracy_preserved']]
    choice = min(valid, key=lambda r: r['scoring_seconds'])
    # Freeze same-data controls from development before the final labels are evaluated.
    controls = {}
    for arm in ('supervised', 'untrained_packet_control'):
        options = [c for c in frozen['candidates'] if c['arm'] == arm]
        if options:
            controls[arm] = sorted(options, key=lambda c: (-c['eligible'], -c['joint_objective'], -c['metrics']['MAP@10'], c['weight'], c['epoch']))[0]
    distilled = [c for c in frozen['candidates'] if c['arm'].startswith('distill')]
    if distilled:
        controls['best_distillation'] = sorted(distilled, key=lambda c: (-c['eligible'], -c['joint_objective'], -c['metrics']['MAP@10'], c['weight'], c['epoch']))[0]
    locked = {'selected': {**best, **{k: choice[k] for k in ('merged', 'input_tokens', 'microbatch_tokens')},
                           'optimized_validation_metrics': choice['metrics']},
              'accuracy_selection_sha256': sha256_file(out / 'accuracy_selection.json'),
              'optimization': choice, 'controls': controls, 'all_variants': summaries,
              'program_sha256': sha256_file(Path(__file__)), 'locked_at': now(),
              'benchmark_device': read(out / 'benchmark_device.json'),
              'test_analysis_plan_sha256': sha256_file(out / 'test_analysis_plan.json'),
              'test_labels_not_used': True, 'dataset_protocol_sha256': sha256_file(out / 'protocol.json')}
    if (out / 'selection_locked.json').exists():
        raise FileExistsError('Final selection is already locked')
    save(out / 'selection_locked.json', locked)
    print('Locked final student', locked['selected'], flush=True)


def test(out, device):
    import torch
    locked = read(out / 'selection_locked.json')
    if device != 'cuda:' + str(locked['benchmark_device']['physical_gpu']):
        raise ValueError('Final student must use the registered benchmark GPU')
    if locked['dataset_protocol_sha256'] != sha256_file(out / 'protocol.json'):
        raise ValueError('Final selection data differs')
    verification = read(out / 'test_baseline_verification.json')
    if verification['inputs_sha256'] != sha256_file(out / 'test_inputs.json'):
        raise ValueError('Final inputs changed')
    source = read(out / 'test_source_protocol.json')
    if source['labels_sha256'] != sha256_file(out / 'test_labels.json'):
        raise ValueError('Final labels changed')
    labels = {r['id']: r['gold'] for r in read(out / 'test_labels.json')}
    rows = [{**r, 'gold': labels[r['id']]} for r in read(out / 'test_inputs.json')]
    methods = {'student': locked['selected'], **locked['controls']}
    for method, choice in methods.items():
        target = out / 'test_predictions' / (method + '.json')
        if target.exists():
            raise FileExistsError('Refuse to overwrite final predictions: ' + method)
        rr = model_for(out, choice, device, choice.get('merged', False))
        warm = encoded(rr, [r for r in rows if r['upstream_ok']][:2], choice['input_tokens'])
        for group in warm:
            predict(rr, group, choice['microbatch_tokens'])
        results = []
        for row in rows:
            torch.cuda.synchronize(rr.model.device)
            begin = time.monotonic()
            group = encoded(rr, [row], choice['input_tokens'])[0]
            values = predict(rr, group, choice['microbatch_tokens']) if row['upstream_ok'] else []
            order = rank_head(row['head'], values, row['baseline_scores'], choice['weight']) + row['tail'] if values else []
            torch.cuda.synchronize(rr.model.device)
            seconds = time.monotonic() - begin
            if values and (set(order[:10]) != set(row['head']) or order[10:] != row['tail']):
                raise ValueError('Student changed head membership or tail')
            results.append({'position': row['position'], 'id': row['id'], 'repository': row['repository'],
                            'status': 'ok' if values else 'upstream_failed', 'scores': values, 'ranking': order,
                            'metrics': ranking_metrics(order, row['gold'], 10), 'elapsed_seconds': seconds,
                            'input_lengths': group['lengths']})
        save(target, {'method': method, 'selection': choice, 'reports': results,
             'selection_sha256': sha256_file(out / 'selection_locked.json'),
             'test_inputs_sha256': sha256_file(out / 'test_inputs.json'), 'model_identity': rr.identity,
             'physical_device': device, 'concurrency': 1,
             'timing': 'Warm per-report encoding, scoring and final head ordering; model loading and cached upstreamABC excluded',
             'total_seconds': sum(r['elapsed_seconds'] for r in results)})
        print('Final predictions saved', method, len(results), 'seconds', sum(r['elapsed_seconds'] for r in results), flush=True)
        del rr
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('optimize', 'test'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    (optimize if args.action == 'optimize' else test)(args.output.resolve(), args.device)
