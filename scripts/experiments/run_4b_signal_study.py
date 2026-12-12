"""Run a bounded, two-seed 4B signal ablation in a persistent tmux session."""
import argparse
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_4b_distillation import load_model, training_mode, verify
from run_head_distillation import read, save, now, encoded, predict, evaluate
from train_c_lora import install, adapter_params, logits, save_adapter
from bug_localization.head_distillation import batches
from bug_localization.signal_distillation import ARMS, mine_focus, loss_terms
from bug_localization.snapshot import sha256_file

CONFIG = ROOT / 'configs/experiments/distillation_4b_signal_20261201.json'
ANALYSIS = ROOT / 'scripts/analysis/analyze_4b_signal_study.py'


def prepare(out):
    if (out / 'protocol.json').exists():
        raise FileExistsError('Protocol already frozen')
    cfg = read(CONFIG)
    source = ROOT / cfg['source']
    original = verify(source)
    audit = read(source / 'independent_audit.json')
    if audit['status'] != 'passed' or sha256_file(source / 'final_report.json') != audit['report_sha256']:
        raise ValueError('Original experiment is not audited')
    out.mkdir(parents=True, exist_ok=True)
    files = [CONFIG, Path(__file__), ANALYSIS, ROOT / 'src/bug_localization/signal_distillation.py',
             ROOT / 'scripts/analysis/diagnose_4b_training_fit.py',
             ROOT / 'scripts/analysis/diagnose_astra_student_capacity.py',
             ROOT / 'scripts/analysis/analyze_4b_distillation.py',
             ROOT / 'scripts/analysis/analyze_astra_distillation.py',
             ROOT / 'src/bug_localization/paired_statistics.py',
             ROOT / 'src/bug_localization/bm25.py',
             ROOT / 'scripts/experiments/run_4b_distillation.py',
             ROOT / 'tests/test_signal_distillation.py', source / 'protocol.json', source / 'selection_locked.json']
    for name in ['data/train.json', 'data/validation.json', 'test_inputs.json', 'test_labels.json',
                 'test_source_protocol.json', 'test_baseline_verification.json']:
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copy2(source / name, dest)
        files.append(dest)
    for name, choice in read(source / 'selection_locked.json')['choices'].items():
        if name not in ('base_4b', 'supervised_4b', 'distilled_4b'):
            continue
        files.append(Path(choice['validation_file']))
        if choice['adapter']:
            adapter = Path(choice['adapter'])
            files += [adapter / 'adapter.safetensors', adapter / 'adapter_config.json', adapter.parent / 'protocol.json']
    hashes = {**original['files_sha256'], **{str(p.resolve()): sha256_file(p) for p in files}}
    save(out / 'protocol.json', {'config': cfg, 'created_at': now(), 'files_sha256': hashes,
         'model_files_sha256': original['model_files_sha256'], 'counts': original['counts'],
         'training_projects': original['training_projects'], 'validation_projects': original['validation_projects'],
         'primary_rule_frozen_before_new_training': True,
         'historical77_already_observed': True, 'no_new_teacher_calls': True})
    save(out / 'status.json', {'stage': 'prepared_waiting_for_fit', 'updated_at': now()})
    print('Frozen four arms, two seeds, two epochs; primary and stopping rules saved.', flush=True)


def mining(out):
    protocol = verify(out)
    cfg = protocol['config']
    files = {}
    for method in ('base_4b', 'supervised_4b', 'distilled_4b'):
        folder = out / 'diagnostics' / method
        summary = read(folder / 'summary.json')
        if summary['source_protocol_sha256'] != sha256_file(ROOT / cfg['source'] / 'protocol.json'):
            raise ValueError('Fit diagnosis used another protocol')
        if summary['train_data_sha256'] != sha256_file(out / 'data/train.json'):
            raise ValueError('Fit diagnosis data changed')
        if summary['predictions_sha256'] != sha256_file(folder / 'train_predictions.json'):
            raise ValueError('Fit predictions changed')
        for name in ('summary.json', 'train_predictions.json'):
            files[str((folder / name).resolve())] = sha256_file(folder / name)
    rows = read(out / 'data/train.json')
    predictions = read(out / 'diagnostics/base_4b/train_predictions.json')
    output = []
    for row, prediction in zip(rows, predictions, strict=True):
        if row['id'] != prediction['id']:
            raise ValueError('Mining report identity mismatch')
        labels = [p in row['gold'] for p in row['head']]
        entry = mine_focus(labels, prediction['scores'], cfg['max_hard_negatives'], cfg['near_margin'])
        output.append({'id': row['id'], **entry})
    save(out / 'focus_pairs.json', output)
    files[str((out / 'focus_pairs.json').resolve())] = sha256_file(out / 'focus_pairs.json')
    save(out / 'mining_manifest.json', {'created_at': now(), 'files_sha256': files,
         'protocol_sha256': sha256_file(out / 'protocol.json'), 'eligible_reports': 312,
         'active_focus_reports': sum(bool(v['pairs']) for v in output),
         'base_top1_wrong_focus_reports': sum(bool(v['pairs']) and v['base_top1_wrong'] for v in output),
         'focus_pairs': sum(len(v['pairs']) for v in output), 'used_development_or_transfer_outcomes': False,
         'selection_inputs': ['training gold', 'untrained 4B training scores']})
    print('Frozen focus mining:', {k: v for k, v in read(out / 'mining_manifest.json').items() if k != 'files_sha256'}, flush=True)


def verify_mining(out):
    protocol = verify(out)
    manifest = read(out / 'mining_manifest.json')
    if manifest['protocol_sha256'] != sha256_file(out / 'protocol.json'):
        raise ValueError('Protocol changed after mining')
    for name, digest in manifest['files_sha256'].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError('Frozen mining/fit file changed: ' + name)
    return protocol


def update(rr, group, cfg, arm, mining_record, divisor):
    import torch
    row = group['row']
    labels = [p in row['gold'] for p in row['head']]
    scores = torch.tensor(predict(rr, group, cfg['microbatch_tokens']), device=rr.model.device, requires_grad=True)
    terms = loss_terms(scores, labels, row['teacher_ranks'], mining_record, arm,
                       cfg['teacher_weight'], cfg['protection_weight'])
    loss = sum(terms.values())
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    gradient, = torch.autograd.grad(loss / divisor, scores)
    for indices in batches(group['ids'], cfg['microbatch_tokens']):
        live = logits(rr, [group['ids'][i] for i in indices])
        if not torch.allclose(live.detach(), scores[indices].detach(), atol=1e-4, rtol=0):
            raise ValueError('Gradient replay differs from cached report scores')
        live.backward(gradient[indices])
    return {k: float(v.detach()) for k, v in terms.items()}


def profile(out, device):
    import torch
    cfg = verify_mining(out)['config']
    torch.set_num_threads(6)
    torch.manual_seed(cfg['seeds'][0])
    rr = load_model(out, device)
    groups = encoded(rr, read(out / 'data/train.json'), cfg['input_tokens'])
    eligible = [g for g in groups if 0 < sum(p in g['row']['gold'] for p in g['row']['head']) < len(g['row']['head'])]
    mined = {r['id']: r for r in read(out / 'focus_pairs.json')}
    install(rr.model, cfg['rank'], cfg['alpha'])
    parameters = list(adapter_params(rr.model).values())
    training_mode(rr, cfg)
    longest = max(eligible, key=lambda g: max(map(len, g['ids'])))
    hardest = max(eligible, key=lambda g: len(mined[g['row']['id']]['pairs']))
    selected = {g['row']['id']: g for g in (longest, hardest)}
    checks = []
    for arm in cfg['arms']:
        for group in selected.values():
            rr.model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats(rr.model.device)
            terms = update(rr, group, cfg, arm, mined[group['row']['id']], 1)
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
                raise ValueError('Invalid preflight gradient')
            norm = sum(float(p.grad.float().square().sum()) for p in parameters) ** .5
            if norm <= 0:
                raise ValueError('Zero preflight gradient')
            checks.append({'arm': arm, 'id': group['row']['id'], 'loss_terms': terms, 'gradient_norm': norm,
                           'peak_allocated_mib': torch.cuda.max_memory_allocated(rr.model.device) / 2**20})
            print('Preflight', checks[-1], flush=True)
    save(out / 'preflight.json', {'status': 'passed', 'checks': checks, 'no_weight_updates': True,
         'protocol_sha256': sha256_file(out / 'protocol.json'),
         'mining_manifest_sha256': sha256_file(out / 'mining_manifest.json'), 'finished_at': now()})


def train(out, arm, seed, device):
    import torch
    cfg = {**verify_mining(out)['config'], 'seed': seed}
    if arm not in cfg['arms'] or seed not in cfg['seeds']:
        raise ValueError('Unregistered trial')
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    name = f'{arm}_s{seed}'
    target = out / 'trials' / name
    target.mkdir(parents=True, exist_ok=False)
    save(target / 'status.json', {'stage': 'loading', 'updated_at': now()})
    rr = load_model(out, device)
    train_groups = encoded(rr, read(out / 'data/train.json'), cfg['input_tokens'])
    val_groups = encoded(rr, read(out / 'data/validation.json'), cfg['input_tokens'])
    eligible = [g for g in train_groups if 0 < sum(p in g['row']['gold'] for p in g['row']['head']) < len(g['row']['head'])]
    if len(eligible) != 312:
        raise ValueError('Eligible training reports changed')
    by_id = {r['id']: r for r in read(out / 'focus_pairs.json')}
    targets = install(rr.model, cfg['rank'], cfg['alpha'])
    parameters = adapter_params(rr.model)
    if any(getattr(m, 'p', 0) > 0 for m in rr.model.modules() if isinstance(m, torch.nn.Dropout)):
        raise ValueError('Dropout invalidates deterministic replay')
    initial = hashlib.sha256()
    for key, value in sorted(parameters.items()):
        initial.update(key.encode())
        initial.update(value.detach().cpu().numpy().tobytes())
    settings = {'name': name, 'arm': arm, 'seed': seed, 'config': cfg, 'rank': cfg['rank'], 'alpha': cfg['alpha'],
                'base_model': rr.identity, 'device': device, 'initial_adapter_sha256': initial.hexdigest(),
                'dataset_protocol_sha256': sha256_file(out / 'protocol.json'),
                'mining_manifest_sha256': sha256_file(out / 'mining_manifest.json'),
                'trainable_parameters': sum(v.numel() for v in parameters.values()),
                'eligible_training_reports': len(eligible), 'test_outcomes_opened': False}
    save(target / 'protocol.json', settings)
    optimizer = torch.optim.AdamW(parameters.values(), lr=cfg['learning_rate'], weight_decay=0.)
    eval_cfg = {**cfg, 'microbatch_tokens': cfg['inference_microbatch_tokens']}
    start = time.monotonic()
    base = evaluate(rr, val_groups, eval_cfg)
    reference = read(ROOT / cfg['source'] / 'trials/supervised_4b/validation_epoch0.json')
    for a, b in zip(base['records'], reference['records'], strict=True):
        if a['id'] != b['id'] or any(abs(x-y) > 1e-4 for x, y in zip(a['scores'], b['scores'], strict=True)):
            raise ValueError('Initial model is not matched to the original base')
    save(target / 'validation_epoch0.json', base)
    history, steps = [], 0
    rng = random.Random(seed)
    for epoch in range(1, cfg['epochs'] + 1):
        training_mode(rr, cfg)
        order = eligible.copy()
        rng.shuffle(order)
        save(target / f'epoch{epoch}_order.json', [g['row']['id'] for g in order])
        losses = []
        for offset in range(0, len(order), cfg['accumulate_reports']):
            mini = order[offset:offset + cfg['accumulate_reports']]
            optimizer.zero_grad(set_to_none=True)
            for group in mini:
                losses.append(update(rr, group, cfg, arm, by_id[group['row']['id']], len(mini)))
            norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1., error_if_nonfinite=True)
            if float(norm) <= 0:
                raise ValueError('No training gradient')
            optimizer.step()
            steps += 1
            progress = {'stage': 'training', 'epoch': epoch, 'processed': offset + len(mini), 'total': len(order),
                        'steps': steps, 'mean_loss': sum(sum(t.values()) for t in losses) / len(losses),
                        'elapsed_seconds': time.monotonic() - start, 'updated_at': now()}
            save(target / 'status.json', progress)
            if steps % 10 == 0:
                print(name, progress, flush=True)
        result = evaluate(rr, val_groups, eval_cfg)
        save(target / f'validation_epoch{epoch}.json', result)
        checkpoint = target / f'epoch{epoch}'
        save(checkpoint / 'protocol.json', {**settings, 'epoch': epoch})
        save_adapter(rr, checkpoint / 'adapter', settings, targets)
        history.append({'epoch': epoch, 'validation': result['summary'],
                        'mean_loss_terms': {k: sum(t[k] for t in losses) / len(losses) for k in losses[0]}})
        print(name, 'validation', epoch, result['summary'], flush=True)
    save(target / 'status.json', {'stage': 'training_fit_evaluation', 'updated_at': now()})
    fitted = evaluate(rr, train_groups, eval_cfg)
    save(target / 'train_final.json', fitted)
    save(target / 'summary.json', {'history': history, 'steps': steps, 'train_fit': fitted['summary'],
         'elapsed_seconds': time.monotonic() - start, 'peak_allocated_mib': torch.cuda.max_memory_allocated(rr.model.device) / 2**20})
    save(target / 'status.json', {'stage': 'completed', 'updated_at': now()})


def control(out):
    cfg = verify(out)['config']
    start = time.monotonic()
    while True:
        states = {}
        for method in ('base_4b', 'supervised_4b', 'distilled_4b'):
            path = out / 'diagnostics' / method / 'status.json'
            states[method] = read(path) if path.exists() else {'stage': 'queued'}
        if any(s['stage'] == 'failed' for s in states.values()):
            raise RuntimeError('Fitting diagnostic failed; inspect its log')
        if all(s['stage'] == 'completed' for s in states.values()):
            break
        if time.monotonic() - start > 3600:
            raise TimeoutError('Fitting diagnostic did not finish within an hour')
        save(out / 'status.json', {'stage': 'fitting_diagnostics', 'workers': states, 'updated_at': now()})
        time.sleep(5)
    if not (out / 'mining_manifest.json').exists():
        mining(out)
    verify_mining(out)
    if not (out / 'preflight.json').exists():
        save(out / 'status.json', {'stage': 'gpu_preflight', 'updated_at': now()})
        with (out / 'preflight.log').open('a') as log:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), 'profile', '--output', str(out),
                            '--device', 'cuda:1'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    preflight = read(out / 'preflight.json')
    if preflight['status'] != 'passed' or preflight['protocol_sha256'] != sha256_file(out / 'protocol.json') or preflight['mining_manifest_sha256'] != sha256_file(out / 'mining_manifest.json'):
        raise ValueError('Missing or stale GPU preflight')
    for arm in cfg['arms']:
        processes, logs = {}, []
        try:
            for gpu, seed in enumerate(cfg['seeds']):
                name = f'{arm}_s{seed}'
                status = out / 'trials' / name / 'status.json'
                if status.exists() and read(status)['stage'] == 'completed':
                    continue
                if status.parent.exists():
                    raise FileExistsError('Incomplete trial requires explicit recovery: ' + name)
                command = [sys.executable, '-u', str(Path(__file__).resolve()), 'train', '--output', str(out),
                           '--arm', arm, '--seed', str(seed), '--device', f'cuda:{gpu}']
                log = (out / f'{name}.log').open('a')
                logs.append(log)
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                processes[name] = process
                print('Started', name, 'GPU', gpu, 'PID', process.pid, flush=True)
            save(out / f'workers_{arm}.json', {n: {'pid': p.pid} for n, p in processes.items()})
            while processes:
                codes = {n: p.poll() for n, p in processes.items()}
                if any(c not in (None, 0) for c in codes.values()):
                    raise RuntimeError(f'Training failed: {codes}')
                if all(c == 0 for c in codes.values()):
                    break
                states = {n: read(out / 'trials' / n / 'status.json') if (out / 'trials' / n / 'status.json').exists()
                          else {'stage': 'initializing'} for n in processes}
                save(out / 'status.json', {'stage': 'training', 'arm': arm, 'workers': states, 'updated_at': now()})
                time.sleep(5)
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            for log in logs:
                log.close()
    for action in ('select', 'evaluate', 'report'):
        save(out / 'status.json', {'stage': action, 'updated_at': now()})
        with (out / f'{action}.log').open('a') as log:
            subprocess.run([sys.executable, '-u', str(ANALYSIS), action, '--output', str(out), '--device', 'cuda:1'],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Completed signal study; no extra trials scheduled.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'profile', 'train', 'control'))
    parser.add_argument('--output', type=Path, default=ROOT / read(CONFIG)['output'])
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            prepare(args.output.resolve())
        elif args.action == 'profile':
            profile(args.output.resolve(), args.device)
        elif args.action == 'train':
            train(args.output.resolve(), args.arm, args.seed, args.device)
        else:
            control(args.output.resolve())
    except Exception as exc:
        target = args.output / 'trials' / f'{args.arm}_s{args.seed}' if args.action == 'train' else args.output
        save(target / 'status.json', {'stage': 'failed', 'action': args.action, 'error': str(exc), 'updated_at': now()})
        raise
