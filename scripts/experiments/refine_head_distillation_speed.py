"""Isolate shorter inputs from lossy BF16 adapter merging before any final test."""
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from evaluate_head_distillation import model_for
from run_head_distillation import encoded, evaluate, now, predict, read, save, verify
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def run(out):
    import torch
    if (out / 'test_predictions').exists() or (out / 'test_teacher').exists():
        raise ValueError('No speed reselection after final evaluation begins')
    original = read(out / 'selection_locked.json')
    best = read(out / 'accuracy_selection.json')['best']
    cfg = verify(out)['config']
    rows = read(out / 'data/validation.json')
    variants = original['all_variants'].copy()
    save(out / 'speed_refinement_plan.json', {'reason': 'Merging alone changes development accuracy; isolate input-budget reductions with the validated adapter and original microbatch size.',
         'limits': [3072, 2048], 'merged': False, 'microbatch_tokens': best['microbatch_tokens'],
         'before_any_final_evaluation': True, 'started_at': now()})
    for limit in (3072, 2048):
        name = f'adapter_short{limit}'
        choice = {**best, 'input_tokens': limit}
        rr = model_for(out, choice, 'cuda:' + str(original['benchmark_device']['physical_gpu']), False)
        groups = encoded(rr, rows, limit)
        for group in [g for g in groups if g['ids']][:2]:
            predict(rr, group, best['microbatch_tokens'])
        result = evaluate(rr, groups, {**cfg, 'fusion_weights': [best['weight']], 'microbatch_tokens': best['microbatch_tokens']})
        path = out / 'optimization' / (name + '.json')
        save(path, result)
        metrics = result['summary'][str(best['weight'])]
        summary = {'variant': name, 'merged': False, 'input_tokens': limit, 'microbatch_tokens': best['microbatch_tokens'],
                   'metrics': metrics, 'scoring_seconds': sum(r['scoring_seconds'] for r in result['records']),
                   'mean_seconds': sum(r['scoring_seconds'] for r in result['records'])/len(rows),
                   'accuracy_preserved': all(metrics[k] >= best['metrics'][k] - 1e-12 for k in ('MAP@10', 'Top1')),
                   'prediction_file': str(path.resolve()), 'prediction_sha256': sha256_file(path),
                   'query_truncated_inputs': sum(x['query_truncated'] for g in groups for x in g['lengths']),
                   'document_truncated_inputs': sum(x['document_truncated'] for g in groups for x in g['lengths'])}
        variants.append(summary)
        print(summary, flush=True)
        del rr, groups
        gc.collect()
        torch.cuda.empty_cache()
    choice = min((v for v in variants if v['accuracy_preserved']), key=lambda v: v['scoring_seconds'])
    archive = out / 'selection_speed_round1.json'
    if archive.exists():
        raise FileExistsError('Speed refinement already performed')
    shutil.copy2(out / 'selection_locked.json', archive)
    selected = {**best, **{k: choice[k] for k in ('merged', 'input_tokens', 'microbatch_tokens')},
                'optimized_validation_metrics': choice['metrics']}
    save(out / 'selection_locked.json', {**original, 'selected': selected, 'optimization': choice,
         'all_variants': variants, 'prior_speed_selection_sha256': sha256_file(archive),
         'refinement_program_sha256': sha256_file(Path(__file__)), 'locked_at': now(),
         'refinement_before_final_evaluation': True})
    print('Final speed configuration:', choice, flush=True)


if __name__ == '__main__':
    run(OUT.resolve())
