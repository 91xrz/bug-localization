"""Package the locked student and verify a saved merged checkpoint round-trip."""
import argparse
import gc
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from evaluate_head_distillation import model_for
from run_head_distillation import LocalReranker, encoded, predict, read, save
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def run(out, device):
    import torch
    selection = read(out / 'selection_locked.json')['selected']
    target = out / 'selected_student'
    target.mkdir(exist_ok=False)
    files = {}
    if selection.get('merged') and selection['adapter']:
        rr = model_for(out, selection, device, merged=True)
        examples = [r for r in read(out / 'data/validation.json') if r['upstream_ok']][:2]
        groups = encoded(rr, examples, selection['input_tokens'])
        before = [predict(rr, g, selection['microbatch_tokens']) for g in groups]
        rr.model.save_pretrained(target / 'model', safe_serialization=True)
        rr.tokenizer.save_pretrained(target / 'model')
        del rr
        gc.collect()
        torch.cuda.empty_cache()
        base_cfg = read(ROOT / 'configs/retrieval/reranker.json')
        reloaded = LocalReranker(ROOT, {**base_cfg, 'model_path': str((target / 'model').resolve()),
                                      'device': device, 'max_tokens': selection['input_tokens']})
        after = [predict(reloaded, g, selection['microbatch_tokens']) for g in groups]
        if before != after:
            raise ValueError('Saved merged model changes the development smoke-test scores')
        model_path = str((target / 'model').resolve())
        adapter_path = None
        files = {str(p.relative_to(target)): sha256_file(p) for p in (target / 'model').iterdir() if p.is_file()}
    else:
        model_path = str((ROOT / 'models/Qwen3-Reranker-0.6B').resolve())
        adapter_path = selection['adapter']
        if adapter_path:
            shutil.copytree(adapter_path, target / 'adapter')
            shutil.copy2(Path(adapter_path).parent / 'protocol.json', target / 'protocol.json')
            adapter_path = str((target / 'adapter').resolve())
            files = {str(p.relative_to(target)): sha256_file(p) for p in (target / 'adapter').iterdir() if p.is_file()}
    config = {'model_path': model_path, 'adapter_path': adapter_path, 'input_tokens': selection['input_tokens'],
              'microbatch_tokens': selection['microbatch_tokens'], 'student_weight': selection['weight'],
              'scoring': 'yes/no logit difference on original report plus joint file evidence',
              'encoding': 'bug_localization.head_distillation.encode_input',
              'ranking': 'Separate per-head minmax of student and baseline scores, convex combination; ties preserve baseline order',
              'head': 10, 'tail': 'unchanged baseline tail', 'requires_frozen_ABC_scores': True,
              'merged': bool(selection.get('merged')), 'selected_arm': selection['arm'],
              'selection_sha256': sha256_file(out / 'selection_locked.json'), 'files_sha256': files}
    save(target / 'inference_config.json', config)
    save(target / 'verification.json', {'status': 'passed', 'merged_roundtrip_examples': 2 if selection.get('merged') and selection['adapter'] else 0,
         'config_sha256': sha256_file(target / 'inference_config.json'), 'program_sha256': sha256_file(Path(__file__))})
    print('Packaged selected student:', target, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    run(args.output.resolve(), args.device)
