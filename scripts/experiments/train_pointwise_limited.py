"""Train the equal-coverage 30-report teacher pilot without changing prior trials."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch

from train_pointwise_pilot import (
    DEFAULT_OUT, adapter_params, compare_probes, descending_midranks, encoded, evaluate,
    install, load_model, now, preflight, read, replay_update, save, save_adapter, sha256_file,
    training_mode, verify,
)

ARMS = ('joint_teacher_limited', 'pointwise_teacher_limited')


def limited_ranks(out, rows, arm):
    if arm not in ARMS:
        raise ValueError('Unknown limited teacher')
    path = out / 'limited_protocol.json'
    limited = read(path)
    for name, digest in limited['files_sha256'].items():
        if sha256_file(Path(name)) != digest:
            raise ValueError('Changed limited dependency: ' + name)
    score_path = out / 'data/pointwise_scores_limited.json'
    if (limited['source_protocol_sha256'] != sha256_file(out / 'protocol.json')
            or limited['config'] != read(out / 'protocol.json')['config']
            or limited['teacher_scores_sha256'] != sha256_file(score_path)
            or limited['teacher_snapshot_sha256'] != sha256_file(out / 'teacher_training_snapshot_limited.json')):
        raise ValueError('Changed protocol, teacher snapshot or scores')
    ids = limited['teacher_ids']
    if len(set(ids)) != 30 or ids != [r['id'] for r in rows[:30]]:
        raise ValueError('Teacher coverage differs from the first 30 frozen reports')
    scores = read(score_path)
    if set(scores) != set(ids):
        raise ValueError('Teacher scores cover different reports')
    ranks = {row['id']: None for row in rows}
    for row in rows[:30]:
        i = row['id']
        if not row['teacher_ok'] or sorted(row['teacher_ranks']) != list(range(len(row['head']))):
            raise ValueError('Invalid joint teacher: ' + i)
        if len(scores[i]) != len(row['head']):
            raise ValueError('Invalid single-file teacher: ' + i)
        single = descending_midranks(scores[i])
        ranks[i] = row['teacher_ranks'] if arm == 'joint_teacher_limited' else single
    ids_hash = hashlib.sha256(json.dumps(ids, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
    return ranks, sha256_file(path), ids_hash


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
    ranks, limited_hash, ids_hash = limited_ranks(out, rows, arm)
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
                    'limited_protocol_sha256': limited_hash, 'teacher_ids_sha256': ids_hash,
                    'teacher_supervised_reports': 30,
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
        control = out / 'trials/gold_control'
        if read(control / 'protocol.json')['initial_adapter_sha256'] != initial.hexdigest():
            raise ValueError('Different initial adapters')
        probe = evaluate(rr, val[:1], eval_cfg)['records'][0]
        reference = read(control / 'base_probe.json')
        compare_probes(probe, reference)
        if probe['scores'] != reference['scores']:
            raise ValueError('Limited-arm initialization probe must match the original exactly')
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
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    run(a.output.resolve(), a.action, a.arm, a.device)
