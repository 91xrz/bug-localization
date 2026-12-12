"""Score the original 4B checkpoints on training reports without updating weights."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments'), str(Path(__file__).parent)]
from run_4b_distillation import load_model, verify
from run_head_distillation import encoded, predict, read, save, now
from train_c_lora import load_adapter
from diagnose_astra_student_capacity import comparison, summarize
from bug_localization.snapshot import sha256_file


def run(source, destination, method, device):
    import torch
    torch.set_num_threads(6)
    verify(source)
    target = destination / 'diagnostics' / method
    target.mkdir(parents=True, exist_ok=False)
    save(target / 'status.json', {'stage': 'loading', 'updated_at': now()})
    lock = read(source / 'selection_locked.json')
    choice = lock['choices'][method]
    rr = load_model(source, device)
    if choice['adapter']:
        load_adapter(rr, choice['adapter'])
    rr.model.eval()
    groups = encoded(rr, read(source / 'data/train.json'), choice['input_tokens'])
    start = time.monotonic()
    records = []
    for i, group in enumerate(groups, 1):
        row = group['row']
        scores = predict(rr, group, choice['microbatch_tokens']) if row['upstream_ok'] else []
        records.append(comparison(row, scores, choice['weight']))
        if i % 25 == 0:
            progress = {'stage': 'scoring_train', 'processed': i, 'total': len(groups), 'updated_at': now()}
            save(target / 'status.json', progress)
            print(method, progress, flush=True)
    save(target / 'train_predictions.json', records)
    val_file = Path(choice['validation_file'])
    if sha256_file(val_file) != choice['validation_sha256']:
        raise ValueError('Changed original validation predictions')
    val = []
    for row, record in zip(read(source / 'data/validation.json'), read(val_file)['records'], strict=True):
        if row['id'] != record['id']:
            raise ValueError('Validation identity mismatch')
        val.append(comparison(row, record['scores'], choice['weight']))
    summary = {'method': method, 'choice': choice, 'train': summarize(records), 'validation': summarize(val),
               'elapsed_seconds': time.monotonic() - start, 'model_identity': rr.identity,
               'source_protocol_sha256': sha256_file(source / 'protocol.json'),
               'selection_sha256': sha256_file(source / 'selection_locked.json'),
               'train_data_sha256': sha256_file(source / 'data/train.json'),
               'predictions_sha256': sha256_file(target / 'train_predictions.json'),
               'program_sha256': sha256_file(Path(__file__)), 'no_weight_updates': True}
    save(target / 'summary.json', summary)
    save(target / 'status.json', {'stage': 'completed', 'updated_at': now()})
    print(method, summary['train']['eligible_train_loss'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/head_distillation/20261129_4b_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/head_distillation/20261201_4b_signal_v1')
    parser.add_argument('--method', required=True, choices=('base_4b', 'supervised_4b', 'distilled_4b'))
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    try:
        run(args.source.resolve(), args.output.resolve(), args.method, args.device)
    except Exception as exc:
        save(args.output / 'diagnostics' / args.method / 'status.json',
             {'stage': 'failed', 'error': str(exc), 'updated_at': now()})
        raise
