"""Train matched, single-file students from the frozen pointwise pilot protocol."""
import argparse
import hashlib
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.head_distillation import batches
from bug_localization.pointwise_distillation import descending_midranks, pilot_objective
from bug_localization.snapshot import sha256_file
from run_4b_distillation import load_model, training_mode, verify
from run_head_distillation import encoded, evaluate, now, predict, read, save
from train_c_lora import adapter_params, install, logits, save_adapter

ARMS = ('gold_control', 'joint_teacher', 'pointwise_teacher')
DEFAULT_OUT = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'


def training_ranks(out, rows, arm):
    if arm == 'gold_control':
        return {r['id']: None for r in rows}, None
    if arm == 'joint_teacher':
        by_id = {}
        for row in rows:
            ranks = row['teacher_ranks']
            if not row['teacher_ok'] or sorted(ranks) != list(range(len(row['head']))):
                raise ValueError(f"Invalid joint teacher order: {row['id']}")
            by_id[row['id']] = ranks
        return by_id, None
    manifest_path = out / 'teacher_data_manifest.json'
    scores_path = out / 'data/pointwise_scores.json'
    manifest = read(manifest_path)
    if (manifest['scores_sha256'] != sha256_file(scores_path)
            or manifest['protocol_sha256'] != sha256_file(out / 'protocol.json')):
        raise ValueError('Pointwise scores or protocol differ from the teacher manifest')
    scores = read(scores_path)
    by_id = {}
    for r in rows:
        values = scores[r['id']]
        if len(values) != len(r['head']):
            raise ValueError(f"Missing pointwise teacher scores: {r['id']}")
        by_id[r['id']] = descending_midranks(values)
    return by_id, sha256_file(manifest_path)


def replay_update(rr, group, cfg, ranks, divisor):
    row = group['row']
    labels = [p in row['gold'] for p in row['head']]
    budget = cfg['microbatch_tokens']
    scores = torch.tensor(predict(rr, group, budget), device=rr.model.device, requires_grad=True)
    loss = pilot_objective(scores, labels, ranks, cfg['teacher_weight'], cfg['protection_weight'])
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite report loss')
    grad, = torch.autograd.grad(loss / divisor, scores)
    if not torch.isfinite(grad).all():
        raise ValueError('Nonfinite report score gradient')
    for ix in batches(group['ids'], budget):
        live = logits(rr, [group['ids'][i] for i in ix])
        if not torch.allclose(live.detach(), scores[ix].detach(), atol=1e-4, rtol=0):
            raise ValueError('No-grad and replay scores differ')
        live.backward(grad[ix])
    return loss.item()


def preflight(rr, groups, cfg, ranks, parameters):
    longest = max(groups, key=lambda g: max(map(len, g['ids'])))
    row_id = longest['row']['id']
    torch.cuda.reset_peak_memory_stats(rr.model.device)
    start = time.monotonic()
    loss = replay_update(rr, longest, cfg, ranks[row_id], 1)
    norm_sq = 0.
    for p in parameters.values():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError('Missing or nonfinite adapter gradient')
        norm_sq += p.grad.float().square().sum().item()
        p.grad = None
    if norm_sq == 0:
        raise ValueError('All adapter gradients are zero')
    return {'status': 'passed', 'id': row_id, 'loss': loss, 'gradient_L2': norm_sq**.5,
            'longest_input_tokens': max(map(len, longest['ids'])), 'optimizer_steps': 0,
            'peak_allocated_mib': torch.cuda.max_memory_allocated(rr.model.device) / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved(rr.model.device) / 2**20,
            'seconds': time.monotonic() - start}


def compare_probes(current, reference):
    if current['id'] != reference['id'] or len(current['scores']) != len(reference['scores']):
        raise ValueError('Different initialization probe inputs')
    if any(abs(a-b) > 1e-4 for a, b in zip(current['scores'], reference['scores'], strict=True)):
        raise ValueError('Different initial probe scores')


def run(out, action, arm, device):
    protocol = verify(out)
    cfg = protocol['config']
    rows = read(out / 'data/train.json')
    validation = read(out / 'data/validation.json')
    if len(rows) != 50 or len(validation) != 167 or len({r['id'] for r in rows + validation}) != 217:
        raise ValueError('Expected the frozen 50/167 disjoint split')
    if any(not (len(r['documents']) == len(r['head']) == 10
                and 0 < sum(p in r['gold'] for p in r['head']) < 10) for r in rows):
        raise ValueError('Ineligible or incomplete training report')
    ranks, teacher_manifest = training_ranks(out, rows, arm)
    target = out / ('profiles' if action == 'profile' else 'trials') / arm
    target.mkdir(parents=True, exist_ok=False)
    save(target / 'status.json', {'stage': 'loading', 'updated_at': now()})
    try:
        torch.set_num_threads(6)
        torch.manual_seed(cfg['seed'])
        rr = load_model(out, device)
        groups = encoded(rr, rows, cfg['input_tokens'])
        targets = install(rr.model, cfg['rank'], cfg['alpha'])
        params = adapter_params(rr.model)
        if any(m.p for m in rr.model.modules() if isinstance(m, torch.nn.Dropout)):
            raise ValueError('Nonzero dropout invalidates replay')
        initial = hashlib.sha256()
        for name, param in sorted(params.items()):
            initial.update(name.encode())
            initial.update(param.detach().cpu().numpy().tobytes())
        settings = {'arm': arm, 'seed': cfg['seed'], 'config': cfg, 'rank': cfg['rank'],
                    'alpha': cfg['alpha'], 'device': device, 'base_model': rr.identity,
                    'dataset_protocol_sha256': sha256_file(out / 'protocol.json'),
                    'teacher_data_manifest_sha256': teacher_manifest,
                    'initial_adapter_sha256': initial.hexdigest(),
                    'trainable_parameters': sum(p.numel() for p in params.values()),
                    'eligible_training_reports': len(groups), 'test_outcomes_opened': False}
        save(target / 'protocol.json', settings)
        training_mode(rr, cfg)
        check = preflight(rr, groups, cfg, ranks, params)
        save(target / 'preflight.json', check)
        print('preflight', check, flush=True)
        if action == 'profile':
            save(target / 'status.json', {'stage': 'completed', 'updated_at': now()})
            return

        val = encoded(rr, validation, cfg['input_tokens'])
        eval_cfg = {**cfg, 'microbatch_tokens': cfg['inference_microbatch_tokens']}
        if arm == 'gold_control':
            base = evaluate(rr, val, eval_cfg)
            save(target / 'validation_epoch0.json', base)
            probe = base['records'][0]
        else:
            control = out / 'trials/gold_control'
            if read(control / 'protocol.json')['initial_adapter_sha256'] != initial.hexdigest():
                raise ValueError('Different initial adapters')
            probe = evaluate(rr, val[:1], eval_cfg)['records'][0]
            compare_probes(probe, read(control / 'base_probe.json'))
        save(target / 'base_probe.json', probe)

        opt = torch.optim.AdamW(params.values(), lr=cfg['learning_rate'], weight_decay=0.)
        rng = random.Random(cfg['seed'])
        order_hashes, steps, start = {}, 0, time.monotonic()
        for epoch in range(1, cfg['epochs'] + 1):
            rr.model.train()
            order = groups.copy()
            rng.shuffle(order)
            order_path = target / f'epoch{epoch}_order.json'
            save(order_path, [g['row']['id'] for g in order])
            order_hashes[order_path.name] = sha256_file(order_path)
            losses = []
            for offset in range(0, len(order), cfg['accumulate_reports']):
                mini = order[offset:offset + cfg['accumulate_reports']]
                opt.zero_grad(set_to_none=True)
                for group in mini:
                    losses.append(replay_update(rr, group, cfg, ranks[group['row']['id']], len(mini)))
                norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
                if norm.item() == 0:
                    raise ValueError('No update gradient')
                opt.step()
                steps += 1
                status = {'stage': 'training', 'epoch': epoch, 'processed': offset + len(mini),
                          'steps': steps, 'mean_loss': sum(losses)/len(losses), 'updated_at': now()}
                save(target / 'status.json', status)
                print(status, flush=True)
        checkpoint = target / f'epoch{epoch}'
        save(checkpoint / 'protocol.json', {**settings, 'epoch': epoch})
        save_adapter(rr, checkpoint / 'adapter', settings, targets)
        save(target / 'status.json', {'stage': 'evaluating', 'updated_at': now()})
        final_val = evaluate(rr, val, eval_cfg)
        save(target / f'validation_epoch{epoch}.json', final_val)
        final_train = evaluate(rr, groups, eval_cfg)
        save(target / 'train_final.json', final_train)
        save(target / 'summary.json', {'steps': steps, 'order_sha256': order_hashes,
             'validation': final_val['summary'], 'train': final_train['summary'],
             'seconds_training_and_evaluation': time.monotonic()-start})
        save(target / 'status.json', {'stage': 'completed', 'updated_at': now()})
        print('validation', final_val['summary'], flush=True)
    except Exception as exc:
        save(target / 'status.json', {'stage': 'error', 'error': str(exc), 'updated_at': now()})
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--action', required=True, choices=('profile', 'train'))
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--output', type=Path, default=DEFAULT_OUT)
    p.add_argument('--device', default='cuda:1')
    a = p.parse_args()
    run(a.output.resolve(), a.action, a.arm, a.device)
