"""Train independent joint-only0.6B adapters while preserving each fixed Max head."""
import argparse
import fcntl
import gc
import math
from pathlib import Path
import random
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.joint_margin_training import encode_group, packet_inputs, predict_files, replay_update, margin_mse
from bug_localization.sharded_reranking import ShardedLocalReranker, weight_files
from bug_localization.snapshot import sha256_file
from train_c_lora import install, adapter_params, load_adapter
from train_max_margin_distillation import (
    atomic_checkpoint, gradient_norm, read, save, save_adapter_atomic, tensor_hash,
    training_mode, trial_name,
)

DEFAULT = ROOT / 'results/joint_margin_distillation/20261204_v1'
CONFIG = ROOT / 'configs/experiments/joint_margin_distillation_20261204.json'
SPLITS = ('train', 'validation', 'test')
REPORT_COUNTS = {'train': 600, 'validation': 400, 'test': 1294}


def data_path(out, seed, split):
    return Path(out) / 'data' / f'seed{seed}' / f'{split}.json'


def frozen_config(cfg):
    fixed = {'model_path': 'models/Qwen3-Reranker-0.6B', 'rank': 8, 'alpha': 16,
             'epochs': 3, 'pairs_per_report': 12, 'joint_max_tokens': 4096,
             'accumulate_reports': 4, 'microbatch_tokens': 8192,
             'weight_decay': 0., 'gradient_clip': 1., 'head': 10,
             'packet_weight': .25, 'prior_weight': 4.}
    if any(cfg[k] != value for k, value in fixed.items()):
        raise ValueError('Joint training settings differ from the authorized frozen protocol')
    if cfg['seeds'] != [20261203, 20261204] or cfg['learning_rates'] != [2e-5, 5e-5]:
        raise ValueError('Joint trial budget differs')


def freeze(out):
    out = Path(out)
    if (out / 'trials').exists():
        raise ValueError('Cannot freeze a changed protocol after trial creation')
    cfg = read(CONFIG)
    frozen_config(cfg)
    manifest = read(out / 'data_manifest.json')
    source_meta = manifest['source_hashes_file']
    source_file = Path(source_meta['path'])
    if not source_file.is_absolute():
        source_file = out / source_file
    if sha256_file(source_file) != source_meta['sha256']:
        raise ValueError('Joint data source manifest changed')
    paths = [CONFIG, out / 'data_manifest.json', out / 'teacher_protocol.json',
             out / 'teacher_plan.json', out / 'data_preparation_audit.json', source_file,
             ROOT / 'configs/retrieval/reranker.json',
             *[data_path(out, seed, split) for seed in cfg['seeds'] for split in SPLITS],
             *[ROOT / 'scripts/experiments' / f'{name}.py' for name in
               ('prepare_joint_margin_distillation', 'train_joint_margin_distillation',
                'evaluate_joint_margin_distillation', 'control_joint_margin_distillation',
                'train_c_lora', 'train_max_margin_distillation')],
             ROOT / 'scripts/analysis/analyze_joint_margin_distillation.py',
             *[ROOT / 'src/bug_localization' / f'{name}.py' for name in
               ('joint_margin_data', 'joint_margin_training', 'max_margin_training',
                'head_distillation', 'reranking', 'sharded_reranking', 'evidence_packets', 'snapshot')]]
    counts = {}
    for seed in cfg['seeds']:
        label = f'seed{seed}'
        counts[label] = {}
        seen = set()
        for split in SPLITS:
            path = data_path(out, seed, split)
            rows = read(path)
            expected = manifest['data_files'][label][split]['sha256']
            if sha256_file(path) != expected or len(rows) != REPORT_COUNTS[split]:
                raise ValueError('Joint dataset file/count differs: ' + str(path))
            if any(r['id'] in seen for r in rows) or len({r['id'] for r in rows}) != len(rows):
                raise ValueError('Joint dataset report splits overlap')
            seen.update(r['id'] for r in rows)
            if any(r['fixed_max_seed'] != seed or r['split'] != split for r in rows):
                raise ValueError('Joint dataset belongs to another seed/split')
            if split == 'train' and any(r['status'] != 'ok' or len(r['pairs']) != cfg['pairs_per_report'] for r in rows):
                raise ValueError('Each training report requires twelve joint pairs')
            if split == 'test' and any(r.get('teacher_joint_scores') or r.get('pairs') or r.get('joint_hard') is not None for r in rows):
                raise ValueError('Test data must not contain joint teacher targets or difficulty')
            counts[label][split] = {'reports': len(rows), 'upstream_failed': sum(r['status'] != 'ok' for r in rows),
                                    'joint_hard': sum(r.get('joint_hard') is True for r in rows) if split != 'test' else None}
    files = {str(path.resolve()): sha256_file(path) for path in paths}
    source_hashes = read(source_file)
    if not isinstance(source_hashes, dict):
        raise ValueError('Expected explicit source hash mapping')
    for name, expected in source_hashes.items():
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        if sha256_file(path) != expected:
            raise ValueError('Joint source artifact changed: ' + name)
        files[str(path.resolve())] = expected
    model = ROOT / cfg['model_path']
    names = weight_files(model) + ['config.json', 'tokenizer.json', 'tokenizer_config.json']
    names += [name for name in ('special_tokens_map.json', 'chat_template.jinja') if (model / name).exists()]
    protocol = {'config': cfg, 'files_sha256': files,
                'model_files_sha256': {name: sha256_file(model / name) for name in names},
                'counts': counts}
    if (out / 'protocol.json').exists():
        old = read(out / 'protocol.json')
        if any(old[key] != value for key, value in protocol.items()):
            raise ValueError('Existing joint protocol differs')
        return old
    save(out / 'protocol.json', {**protocol, 'created_unix': time.time()})
    return read(out / 'protocol.json')


def verify(out):
    protocol = read(Path(out) / 'protocol.json')
    frozen_config(protocol['config'])
    for filename, expected in protocol['files_sha256'].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError('Frozen joint dependency changed: ' + filename)
    return protocol


def load_model(out, device):
    protocol = verify(out)
    cfg = protocol['config']
    base = read(ROOT / 'configs/retrieval/reranker.json')
    rr = ShardedLocalReranker(ROOT, {**base, 'model_path': cfg['model_path'], 'device': device,
                                    'batch_size': cfg['joint_batch_size'], 'max_tokens': cfg['joint_max_tokens']})
    if rr.identity['files_sha256'] != protocol['model_files_sha256']:
        raise ValueError('Joint base checkpoint changed')
    if any('lora' in name.lower() or 'adapter' in name.lower() for name, _ in rr.model.named_parameters()):
        raise ValueError('Joint initialization must be the original unadapted0.6B')
    return rr


def setup(out, device, seed):
    cfg = verify(out)['config']
    if seed not in cfg['seeds']:
        raise ValueError('Unknown frozen Max seed')
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rr = load_model(out, device)
    rows = read(data_path(out, seed, 'train'))
    if any(r['fixed_max_seed'] != seed or r['split'] != 'train' or len(r['pairs']) != cfg['pairs_per_report'] for r in rows):
        raise ValueError('Training data belong to another frozen Max seed or pair budget')
    groups = [encode_group(rr, row, cfg['joint_max_tokens']) for row in rows]
    targets = install(rr.model, cfg['rank'], cfg['alpha'])
    params = adapter_params(rr.model)
    initial_hash = tensor_hash(params)
    training_mode(rr, cfg)
    return cfg, rr, groups, targets, params, initial_hash


def fit_probe(rr, groups, cfg):
    chosen = [g for g in groups if g['row']['joint_hard']][:12]
    chosen += [g for g in groups if not g['row']['joint_hard']][:12]
    rr.model.eval()
    records = []
    for group in chosen:
        scores = predict_files(rr, group, cfg['microbatch_tokens'])
        loss = float(margin_mse(torch.tensor(scores), group['pairs']))
        comparisons = [(scores[a] - scores[b]) * target > 0 for a, b, target in group['pairs'] if target != 0]
        records.append({'id': group['id'], 'joint_hard': group['row']['joint_hard'], 'MSE': loss,
                        'strict_pair_agreement': sum(comparisons) / len(comparisons) if comparisons else None})
    agreement = [r['strict_pair_agreement'] for r in records if r['strict_pair_agreement'] is not None]
    return {'reports': len(records), 'mean_report_MSE': sum(r['MSE'] for r in records) / len(records),
            'mean_strict_pair_agreement': sum(agreement) / len(agreement) if agreement else None, 'records': records}


def profile_groups(groups, count=8):
    chosen, seen = [], set()
    candidates = sorted(groups, key=lambda g: max(map(len, g['ids'])), reverse=True)[:2]
    candidates += [g for g in groups if g['row']['joint_hard']][:3]
    candidates += [g for g in groups if not g['row']['joint_hard']][:3]
    candidates += groups
    for group in candidates:
        if group['id'] not in seen:
            chosen.append(group)
            seen.add(group['id'])
        if len(chosen) == count:
            return chosen
    raise ValueError('Insufficient distinct preflight reports')


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def profile(out, device, seed=20261203):
    cfg, rr, groups, targets, params, initial_hash = setup(out, device, seed)
    dest = Path(out) / 'profiles/initial'
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'protocol.json', {'rank': cfg['rank'], 'alpha': cfg['alpha'], 'seed': seed,
                                 'initial_adapter_sha256': initial_hash, 'config': cfg,
                                 'protocol_sha256': sha256_file(Path(out) / 'protocol.json')})
    opt = torch.optim.AdamW(params.values(), lr=cfg['learning_rates'][0], weight_decay=cfg['weight_decay'])
    timings = []
    chosen = profile_groups(groups)
    for group in chosen:
        # A second, independent whole-string construction proves the training
        # tensors match the official scorer input boundary on real documents.
        query, packets = packet_inputs(group['row'])
        texts = [f"<Instruct>: {rr.config['instruction']}\n<Query>: {query}\n<Document>: {p['document']}" for p in packets]
        direct = rr.tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)['input_ids']
        if group['ids'] != [rr.prefix + ids + rr.suffix for ids in direct]:
            raise ValueError('Joint training token IDs differ from the production prompt')
        opt.zero_grad(set_to_none=True)
        _sync(rr.model.device)
        if torch.device(rr.model.device).type == 'cuda':
            torch.cuda.reset_peak_memory_stats(rr.model.device)
        started = time.monotonic()
        loss = replay_update(rr, group, cfg['microbatch_tokens'])
        norm = gradient_norm(params)
        if norm <= 0:
            raise ValueError('Joint preflight has zero learning signal')
        torch.nn.utils.clip_grad_norm_(params.values(), cfg['gradient_clip'], error_if_nonfinite=True)
        opt.step()
        _sync(rr.model.device)
        timings.append({'id': group['id'], 'joint_hard': group['row']['joint_hard'], 'loss': loss,
                        'gradient_L2': norm, 'seconds': time.monotonic() - started, 'file_packets': len(group['ids']),
                        'max_input_tokens': max(map(len, group['ids'])),
                        'peak_allocated_mib': torch.cuda.max_memory_allocated(rr.model.device) / 2**20
                        if torch.device(rr.model.device).type == 'cuda' else None})
        print(timings[-1], flush=True)
    updated_hash = tensor_hash(params)
    if updated_hash == initial_hash:
        raise ValueError('Joint preflight did not change its adapter')
    rr.model.eval()
    expected = [predict_files(rr, group, cfg['microbatch_tokens']) for group in chosen]
    save_adapter_atomic(rr, dest / 'adapter', cfg, targets)
    reloaded = load_model(out, device)
    load_adapter(reloaded, dest / 'adapter')
    actual = [predict_files(reloaded, group, cfg['microbatch_tokens']) for group in chosen]
    if actual != expected:
        raise ValueError('Saved joint adapter changes scores after reload')
    save(dest / 'summary.json', {'status': 'passed', 'seed': seed, 'profile_reports': len(chosen),
         'timings': timings, 'initial_adapter_sha256': initial_hash, 'updated_adapter_sha256': updated_hash,
         'adapter_reload_exact_scores': True, 'production_token_ids_equal': True,
         'trainable_parameters': sum(p.numel() for p in params.values()), 'target_modules': targets,
         'largest_training_input_tokens': max(len(ids) for group in groups for ids in group['ids']),
         'mean_training_report_seconds': sum(r['seconds'] for r in timings) / len(timings)})


def restore_checkpoint(dest, rr, opt, params, cfg, reports):
    pointer_path = dest / 'resume.json'
    if not pointer_path.exists():
        return 1, 0, 0, []
    pointer = read(pointer_path)
    path = dest / pointer['path']
    if path.parent != dest or sha256_file(path) != pointer['sha256']:
        raise ValueError('Interrupted or changed joint optimizer checkpoint')
    state = torch.load(path, map_location=rr.model.device, weights_only=False)
    epoch, offset, steps, losses = (state[k] for k in ('epoch', 'offset', 'steps', 'losses'))
    if any(pointer[k] != state[k] for k in ('epoch', 'offset', 'steps')):
        raise ValueError('Joint optimizer pointer/state mismatch')
    if (not 1 <= epoch <= cfg['epochs'] + 1 or not 0 <= offset <= reports or len(losses) != offset
            or (epoch == cfg['epochs'] + 1 and offset != 0)
            or (offset < reports and offset % cfg['accumulate_reports'])
            or steps != (epoch - 1) * math.ceil(reports / cfg['accumulate_reports']) + math.ceil(offset / cfg['accumulate_reports'])):
        raise ValueError('Invalid joint optimizer progress')
    if set(state['adapter']) != set(params):
        raise ValueError('Joint optimizer adapter inventory differs')
    with torch.no_grad():
        for name, param in params.items():
            value = state['adapter'][name]
            if param.shape != value.shape or not torch.isfinite(value).all():
                raise ValueError('Invalid joint optimizer adapter tensor')
            param.copy_(value)
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    return epoch, offset, steps, losses


def run_trial(out, device, seed, lr):
    from evaluate_joint_margin_distillation import evaluate
    out = Path(out)
    cfg = verify(out)['config']
    if seed not in cfg['seeds'] or lr not in cfg['learning_rates']:
        raise ValueError('Joint trial is outside the frozen budget')
    name = trial_name(seed, lr)
    dest = out / 'trials' / name
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / 'summary.json').exists() and read(dest / 'summary.json')['status'] == 'completed':
            previous = read(dest / 'protocol.json')
            if previous['protocol_sha256'] != sha256_file(out / 'protocol.json'):
                raise ValueError('Completed joint trial belongs to another protocol')
            return
        cfg, rr, groups, targets, params, initial_hash = setup(out, device, seed)
        settings = {'name': name, 'seed': seed, 'learning_rate': lr, 'rank': cfg['rank'], 'alpha': cfg['alpha'],
                    'config': cfg, 'protocol_sha256': sha256_file(out / 'protocol.json'),
                    'initial_adapter_sha256': initial_hash, 'trainable_parameters': sum(p.numel() for p in params.values()),
                    'train_reports': len(groups), 'train_data_sha256': sha256_file(data_path(out, seed, 'train')),
                    'joint_initialization': 'original_pretrained_0.6B', 'max_adapter_loaded': False, 'model': rr.identity}
        if (dest / 'protocol.json').exists():
            previous = read(dest / 'protocol.json')
            if any(previous[k] != settings[k] for k in ('protocol_sha256', 'initial_adapter_sha256', 'seed',
                                                       'learning_rate', 'train_data_sha256')):
                raise ValueError('Joint trial resume identity mismatch')
        else:
            save(dest / 'protocol.json', settings)
        opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=cfg['weight_decay'])
        epoch0, offset0, steps, losses0 = restore_checkpoint(dest, rr, opt, params, cfg, len(groups))
        if not (dest / 'fit_epoch0.json').exists():
            if epoch0 != 1 or offset0:
                raise ValueError('Missing initial joint fit probe for resumed trial')
            save(dest / 'fit_epoch0.json', fit_probe(rr, groups, cfg))
        validation = read(data_path(out, seed, 'validation'))
        started = time.monotonic()
        try:
            for epoch in range(epoch0, cfg['epochs'] + 1):
                order = list(range(len(groups)))
                random.Random(seed + 1000003 * epoch).shuffle(order)
                order_ids = [groups[i]['id'] for i in order]
                order_path = dest / f'epoch{epoch}_order.json'
                if order_path.exists() and read(order_path) != order_ids:
                    raise ValueError('Frozen joint epoch order changed')
                save(order_path, order_ids)
                losses = list(losses0) if epoch == epoch0 else []
                first = offset0 if epoch == epoch0 else 0
                training_mode(rr, cfg)
                for offset in range(first, len(order), cfg['accumulate_reports']):
                    chosen = order[offset:offset + cfg['accumulate_reports']]
                    opt.zero_grad(set_to_none=True)
                    for i in chosen:
                        losses.append(replay_update(rr, groups[i], cfg['microbatch_tokens'], len(chosen)))
                    norm = gradient_norm(params)
                    torch.nn.utils.clip_grad_norm_(params.values(), cfg['gradient_clip'], error_if_nonfinite=True)
                    opt.step()
                    steps += 1
                    next_offset = offset + len(chosen)
                    status = {'stage': 'training', 'trial': name, 'epoch': epoch, 'processed': next_offset,
                              'reports': len(groups), 'steps': steps, 'mean_report_MSE': sum(losses) / len(losses),
                              'last_gradient_L2': norm, 'elapsed_seconds': time.monotonic() - started,
                              'updated_unix': time.time()}
                    save(dest / 'status.json', status)
                    if steps % 10 == 0:
                        print(status, flush=True)
                    if steps % 25 == 0 or next_offset == len(order):
                        atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch, next_offset, steps, losses)
                rr.model.eval()
                save_adapter_atomic(rr, dest / f'epoch{epoch}', cfg, targets)
                save(dest / f'fit_epoch{epoch}.json', fit_probe(rr, groups, cfg))
                save(dest / 'status.json', {'stage': 'validation', 'trial': name, 'epoch': epoch,
                                           'steps': steps, 'updated_unix': time.time()})
                summary = evaluate(rr, validation, out, f'{name}_epoch{epoch}', device, cfg, seed)
                save(dest / f'validation_epoch{epoch}.json', summary)
                atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch + 1, 0, steps, [])
            save(dest / 'summary.json', {'status': 'completed', 'trial': name, 'seed': seed, 'learning_rate': lr,
                 'epochs': cfg['epochs'], 'steps': steps, 'elapsed_seconds': time.monotonic() - started,
                 'initial_adapter_sha256': initial_hash, 'final_adapter_sha256': tensor_hash(params),
                 'joint_initialization': 'original_pretrained_0.6B'})
            save(dest / 'status.json', {'stage': 'completed', 'updated_unix': time.time(), 'steps': steps})
        except BaseException:
            save(dest / 'status.json', {'stage': 'failed', 'error': traceback.format_exc(), 'updated_unix': time.time()})
            raise
        finally:
            del rr, opt, params, groups
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'verify', 'profile', 'seed', 'trial'))
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == 'freeze':
        freeze(out)
    elif args.action == 'verify':
        verify(out)
    elif args.action == 'profile':
        profile(out, args.device, args.seed)
    elif args.action == 'trial':
        run_trial(out, args.device, args.seed, args.learning_rate)
    else:
        for lr in verify(out)['config']['learning_rates']:
            run_trial(out, args.device, args.seed, lr)


if __name__ == '__main__':
    main()
