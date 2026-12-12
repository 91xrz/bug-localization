"""Train bounded, reproducible file-Max Margin-MSE trials on the frozen 600 reports."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.max_margin_training import encode_group, replay_update, predict_files, margin_mse
from bug_localization.sharded_reranking import ShardedLocalReranker
from bug_localization.snapshot import sha256_file
from train_c_lora import install, adapter_params, save_adapter, load_adapter

DEFAULT = ROOT / 'results/max_margin_distillation/20261203_v1'
CONFIG = ROOT / 'configs/experiments/max_margin_distillation_20261203.json'


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def trial_name(seed, lr):
    return f'seed{seed}_lr{lr:.0e}'


def freeze(out):
    if (out / 'trials').exists():
        raise ValueError('Cannot change the protocol after trial creation')
    cfg = read(CONFIG)
    paths = [CONFIG, out / 'data_manifest.json', out / 'split_groups.json', out / 'source_hashes.json',
             *[out / 'data' / (s + '.json')
             for s in ('train', 'validation', 'test')],
             *[ROOT / 'scripts/experiments' / (n + '.py') for n in (
                 'prepare_max_margin_distillation', 'train_max_margin_distillation',
                 'evaluate_max_margin_distillation', 'control_max_margin_distillation', 'train_c_lora')],
             *[ROOT / 'src/bug_localization' / (n + '.py') for n in (
                 'max_margin_data', 'max_margin_training', 'reranking', 'sharded_reranking', 'head_distillation')]]
    rows = {s: read(out / 'data' / (s + '.json')) for s in ('train', 'validation', 'test')}
    for split, total, hard in [('train', 600, 100), ('validation', 400, 70), ('test', 1294, 228)]:
        if len(rows[split]) != total or sum(r['hard'] for r in rows[split]) != hard:
            raise ValueError('Unexpected frozen split counts')
    if any(r['status'] != 'ok' or len(r['pairs']) != cfg['pairs_per_report'] for r in rows['train']):
        raise ValueError('All600 reports must receive exactly12 teacher pairs')
    model = ROOT / cfg['model_path']
    model_hashes = {n: sha256_file(model / n) for n in
                    ('model.safetensors', 'config.json', 'tokenizer.json', 'tokenizer_config.json')}
    save(out / 'protocol.json', {'config': cfg, 'created_unix': time.time(),
         'files_sha256': {str(p.resolve()): sha256_file(p) for p in paths},
         'model_files_sha256': model_hashes,
         'counts': {s: {'reports': len(rs), 'hard': sum(r['hard'] for r in rs)} for s, rs in rows.items()}})


def verify(out):
    protocol = read(out / 'protocol.json')
    for filename, expected in protocol['files_sha256'].items():
        if sha256_file(Path(filename)) != expected:
            raise ValueError('Frozen experiment dependency changed: ' + filename)
    return protocol


def load_model(out, device):
    p = verify(out)
    cfg = p['config']
    base = read(ROOT / 'configs/retrieval/reranker.json')
    rr = ShardedLocalReranker(ROOT, {**base, 'model_path': cfg['model_path'], 'device': device,
           'batch_size': cfg['chunk_batch_size'], 'max_tokens': cfg['chunk_max_tokens']})
    if any(rr.identity['files_sha256'][k] != v for k, v in p['model_files_sha256'].items()):
        raise ValueError('Base checkpoint changed')
    return rr


def tensor_hash(params):
    digest = hashlib.sha256()
    for name, value in sorted(params.items()):
        digest.update(name.encode())
        digest.update(value.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_adapter_atomic(rr, folder, cfg, targets):
    """Publish only complete adapters; preserve interrupted folders for diagnosis."""
    if folder.exists():
        config_path, weights = folder / 'adapter_config.json', folder / 'adapter.safetensors'
        if config_path.exists() and weights.exists():
            metadata = read(config_path)
            if metadata['adapter_sha256'] != sha256_file(weights):
                raise ValueError('Existing adapter weight checksum differs')
            if tensor_hash(load_file(str(weights))) != tensor_hash(adapter_params(rr.model)):
                raise ValueError('Existing epoch adapter differs from resumed parameters')
            return
        folder.rename(folder.with_name(folder.name + '.incomplete.' + str(time.time_ns())))
    temporary = folder.with_name('.' + folder.name + '.pending.' + str(time.time_ns()))
    save_adapter(rr, temporary, cfg, targets)
    temporary.rename(folder)


def training_mode(rr, cfg):
    if cfg['gradient_checkpointing']:
        rr.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        rr.model.enable_input_require_grads()
    rr.model.train()
    if any(m.p != 0 for m in rr.model.modules() if isinstance(m, torch.nn.Dropout)):
        raise ValueError('Nonzero dropout invalidates score-gradient replay')


def setup(out, device, seed):
    cfg = verify(out)['config']
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rr = load_model(out, device)
    rows = read(out / 'data/train.json')
    groups = [encode_group(rr, row, cfg['chunk_max_tokens']) for row in rows]
    targets = install(rr.model, cfg['rank'], cfg['alpha'])
    parameters = adapter_params(rr.model)
    initial_hash = tensor_hash(parameters)
    training_mode(rr, cfg)
    return cfg, rr, groups, targets, parameters, initial_hash


def gradient_norm(parameters):
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters.values()):
        raise ValueError('Missing or nonfinite adapter gradients')
    return sum(float(p.grad.float().square().sum()) for p in parameters.values()) ** .5


def fit_probe(rr, groups, cfg):
    chosen = [g for g in groups if g['row']['hard']][:12] + [g for g in groups if not g['row']['hard']][:12]
    rr.model.eval()
    squared, signs, records = [], [], []
    for g in chosen:
        scores = predict_files(rr, g, cfg['microbatch_tokens'])
        loss = float(margin_mse(torch.tensor(scores), g['pairs']))
        agreed = []
        for left, right, target in g['pairs']:
            if target != 0:
                agreed.append((scores[left] - scores[right]) * target > 0)
        records.append({'id': g['id'], 'hard': g['row']['hard'], 'MSE': loss,
                        'strict_pair_agreement': sum(agreed) / len(agreed) if agreed else None})
        squared.append(loss)
        if agreed:
            signs.append(sum(agreed) / len(agreed))
    return {'reports': len(records), 'mean_report_MSE': sum(squared) / len(squared),
            'mean_strict_pair_agreement': sum(signs) / len(signs) if signs else None, 'records': records}


def profile(out, device):
    cfg, rr, groups, targets, params, init_hash = setup(out, device, 20261203)
    dest = out / 'profiles' / 'initial'
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'protocol.json', {'rank': cfg['rank'], 'alpha': cfg['alpha'],
                                 'initial_adapter_sha256': init_hash, 'config': cfg})
    opt = torch.optim.AdamW(params.values(), lr=cfg['learning_rates'][0], weight_decay=0.)
    chosen = sorted(groups, key=lambda g: max(map(len, g['ids'])), reverse=True)[:2]
    chosen += [g for g in groups if g['row']['hard']][:3]
    chosen += [g for g in groups if not g['row']['hard']][:3]
    timing = []
    for group in chosen:
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(rr.model.device)
        torch.cuda.reset_peak_memory_stats(rr.model.device)
        started = time.monotonic()
        loss = replay_update(rr, group, cfg['microbatch_tokens'])
        norm = gradient_norm(params)
        if norm <= 0:
            raise ValueError('Preflight has no learning signal')
        torch.nn.utils.clip_grad_norm_(params.values(), cfg['gradient_clip'], error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize(rr.model.device)
        timing.append({'id': group['id'], 'hard': group['row']['hard'], 'loss': loss,
                       'gradient_L2': norm, 'seconds': time.monotonic() - started,
                       'chunks': len(group['ids']), 'files': len(group['paths']),
                       'max_input_tokens': max(map(len, group['ids'])),
                       'peak_allocated_mib': torch.cuda.max_memory_allocated(rr.model.device) / 2**20})
        print(timing[-1], flush=True)
    rr.model.eval()
    expected = predict_files(rr, chosen[0], cfg['microbatch_tokens'])
    save_adapter_atomic(rr, dest / 'adapter', cfg, targets)
    reloaded = load_model(out, device)
    load_adapter(reloaded, dest / 'adapter')
    actual = predict_files(reloaded, chosen[0], cfg['microbatch_tokens'])
    if actual != expected:
        raise ValueError('Saved adapter changes scores after reload')
    save(dest / 'summary.json', {'status': 'passed', 'profile_reports': len(timing), 'timings': timing,
         'initial_adapter_sha256': init_hash, 'updated_adapter_sha256': tensor_hash(params),
         'adapter_reload_exact_scores': True, 'mean_training_report_seconds': sum(t['seconds'] for t in timing) / len(timing)})


def atomic_checkpoint(path, rr, opt, epoch, offset, steps, losses):
    # The small pointer is the commit: an interrupted new state leaves the old
    # optimizer checkpoint reachable and verified.
    state_path = path.with_name(f'resume_e{epoch}_n{offset}_s{steps}.pt')
    tmp = state_path.with_suffix('.tmp')
    torch.save({'adapter': {k: p.detach().cpu() for k, p in adapter_params(rr.model).items()},
                'optimizer': opt.state_dict(), 'epoch': epoch, 'offset': offset, 'steps': steps,
                'losses': losses, 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all()}, tmp)
    tmp.replace(state_path)
    save(path.with_suffix('.json'), {'path': state_path.name, 'sha256': sha256_file(state_path),
                                    'epoch': epoch, 'offset': offset, 'steps': steps})


def run_trial(out, device, seed, lr):
    from evaluate_max_margin_distillation import evaluate
    cfg = verify(out)['config']
    if seed not in cfg['seeds'] or lr not in cfg['learning_rates']:
        raise ValueError('Trial is outside the frozen budget')
    name = trial_name(seed, lr)
    dest = out / 'trials' / name
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / 'summary.json').exists():
            if read(dest / 'summary.json')['status'] == 'completed':
                return
        cfg, rr, groups, targets, params, init_hash = setup(out, device, seed)
        settings = {'name': name, 'seed': seed, 'learning_rate': lr, 'rank': cfg['rank'], 'alpha': cfg['alpha'],
                    'config': cfg, 'protocol_sha256': sha256_file(out / 'protocol.json'),
                    'initial_adapter_sha256': init_hash, 'trainable_parameters': sum(p.numel() for p in params.values()),
                    'train_reports': len(groups), 'model': rr.identity}
        if (dest / 'protocol.json').exists():
            previous = read(dest / 'protocol.json')
            if any(previous[k] != settings[k] for k in ('protocol_sha256', 'initial_adapter_sha256', 'seed', 'learning_rate')):
                raise ValueError('Trial resume identity mismatch')
        else:
            save(dest / 'protocol.json', settings)
        opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=cfg['weight_decay'])
        epoch0, offset0, steps, losses0 = 1, 0, 0, []
        resume = dest / 'resume.pt'
        if resume.with_suffix('.json').exists():
            pointer = read(resume.with_suffix('.json'))
            state_path = dest / pointer['path']
            if state_path.parent != dest or pointer['sha256'] != sha256_file(state_path):
                raise ValueError('Interrupted or changed optimizer checkpoint')
            state = torch.load(state_path, map_location=rr.model.device, weights_only=False)
            with torch.no_grad():
                for k, p in params.items():
                    p.copy_(state['adapter'][k])
            opt.load_state_dict(state['optimizer'])
            torch.set_rng_state(state['torch_rng'].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
            epoch0, offset0, steps, losses0 = (state[k] for k in ('epoch', 'offset', 'steps', 'losses'))
        elif not (dest / 'fit_epoch0.json').exists():
            save(dest / 'fit_epoch0.json', fit_probe(rr, groups, cfg))
        validation = read(out / 'data/validation.json')
        started = time.monotonic()
        try:
            for epoch in range(epoch0, cfg['epochs'] + 1):
                order = list(range(len(groups)))
                random.Random(seed + 1000003 * epoch).shuffle(order)
                save(dest / f'epoch{epoch}_order.json', [groups[i]['id'] for i in order])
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
                              'reports': len(order), 'steps': steps, 'mean_report_MSE': sum(losses) / len(losses),
                              'last_gradient_L2': norm, 'elapsed_seconds': time.monotonic() - started,
                              'updated_unix': time.time()}
                    save(dest / 'status.json', status)
                    if steps % 10 == 0:
                        print(status, flush=True)
                    if steps % 25 == 0 or next_offset == len(order):
                        atomic_checkpoint(resume, rr, opt, epoch, next_offset, steps, losses)
                rr.model.eval()
                folder = dest / f'epoch{epoch}'
                save_adapter_atomic(rr, folder, cfg, targets)
                save(dest / f'fit_epoch{epoch}.json', fit_probe(rr, groups, cfg))
                save(dest / 'status.json', {'stage': 'validation', 'trial': name, 'epoch': epoch,
                                           'steps': steps, 'updated_unix': time.time()})
                summary = evaluate(rr, validation, out, f'{name}_epoch{epoch}', device, cfg)
                save(dest / f'validation_epoch{epoch}.json', summary)
                atomic_checkpoint(resume, rr, opt, epoch + 1, 0, steps, [])
            save(dest / 'summary.json', {'status': 'completed', 'trial': name, 'seed': seed, 'learning_rate': lr,
                 'epochs': cfg['epochs'], 'steps': steps, 'elapsed_seconds': time.monotonic() - started,
                 'initial_adapter_sha256': init_hash, 'final_adapter_sha256': tensor_hash(params)})
            save(dest / 'status.json', {'stage': 'completed', 'updated_unix': time.time(), 'steps': steps})
        except BaseException:
            save(dest / 'status.json', {'stage': 'failed', 'error': traceback.format_exc(), 'updated_unix': time.time()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'profile', 'seed', 'trial'])
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=20261203)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == 'freeze':
        freeze(out)
    elif args.action == 'profile':
        profile(out, args.device)
    elif args.action == 'trial':
        run_trial(out, args.device, args.seed, args.learning_rate)
    else:
        for lr in verify(out)['config']['learning_rates']:
            run_trial(out, args.device, args.seed, lr)


if __name__ == '__main__':
    main()
