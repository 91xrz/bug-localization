"""Train matched supplementary loss trials. This module uses train and validation only."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
import random
from statistics import mean
import time

import torch

import run_shared_lora as base
from prepare_shared_lora import ROOT, checked, read, save, require, sha
from rghr_rerank import sealed
from evaluate_shared_lora import summarize
from score_shared_lora import selected
from bug_localization.mixed_supervision import training_scale, mixed_update
from bug_localization.shared_lora import file_max, select_pairs

CONFIG = ROOT / 'configs/experiments/shared_lora_mixed_v1.json'
CFG = read(CONFIG)
OUT = ROOT / CFG['output']
PROTOCOL = OUT / 'protocol.json'
LOCK = OUT / 'selection_locked.json'
SEEDS = CFG['seeds']
ARMS = CFG['arms']


def spec(arm, seed, index):
    require(arm in ARMS and seed in SEEDS and index in (0, 1), 'Trial outside budget')
    lr, eta = ARMS[arm]['grid'][index]
    return dict(arm=arm, seed=seed, index=index, lr=lr, eta=eta)


def reused(trial):
    return trial['arm'] == 'E3' or (trial['arm'] == 'E1' and trial['seed'] == 20261203)


def folder(trial):
    if reused(trial):
        return base.trial_dir(ARMS[trial['arm']]['objective'], trial['seed'], trial['lr'])
    return OUT / 'trials' / trial['arm'] / f"seed{trial['seed']}_grid{trial['index']}"


def identity(trial, adapter):
    if reused(trial):
        return base.validation_id(ARMS[trial['arm']]['objective'], adapter)
    # The v1 scoring route E3 uses one shared adapter. Keep the new loss identity separately.
    return dict(arm='E1' if trial['arm'] == 'E1' else 'E3', method=trial['arm'], seed=trial['seed'],
                index=trial['index'], max=adapter, joint=adapter, protocol=sha(PROTOCOL), split='validation')


def calibration():
    """Rebuild the label-only sampling and raw margins from authenticated train scores."""
    pairs = read(base.OUT / 'data/pairs.json')
    teacher = read(base.OUT / 'data/teacher_scores.json')
    audits = {m: read(base.OUT / 'supervision' / m / 'audit.json') for m in ('base', 'teacher')}
    margins, sources, affected = [], Counter(), Counter()
    for row in read(base.OUT / 'data/train.json'):
        k = row['id']
        if k not in pairs:
            require(not row['positives'], 'Unexpected exclusion')
            continue
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        values = {}
        for model in audits:
            p = base.OUT / 'supervision' / model / f"{row['position']:04d}.json"
            require(sha(p) == audits[model]['cases'][p.name], 'Changed training score')
            rec = sealed(p)
            require(rec['id'] == k and rec['input_sha256'] == row['input_sha256']
                    and rec['model'] == base.model_pin(model), 'Unpaired supervision')
            paths, docs = selected(inp, pairs[k] if model == 'teacher' else None)
            order, z = file_max(paths, docs, rec['scores'])
            require(order == rec['order'] and z == rec['z'], 'Changed Max scores')
            if model == 'base':
                require(pairs[k] == select_pairs(k, order, row['gold'], base.CFG['pair_seed']),
                        'Changed positive-negative pairs')
            else:
                require(z == teacher[k], 'Teacher targets differ')
            values[model] = z
        mask_count = 0
        for pair in pairs[k]:
            a, b = pair['left'], pair['right']
            s, t = (values[m][a] - values[m][b] for m in ('base', 'teacher'))
            margins.append((s, t))
            sources['positive' if t > 0 else 'zero' if t == 0 else 'negative'] += 1
            mask_count += t <= 0
        affected[mask_count] += 1
    require(len(margins) == 7104 and len(pairs) == 592 and
            sources == Counter(positive=6497, negative=596, zero=11), 'Unverified training data')
    return dict(scale=training_scale(margins), pairs=len(margins), signs=dict(sources),
                masked_per_report={str(n): v for n, v in sorted(affected.items())})


def sources():
    require(base.verify() == CFG['source_protocol_sha256'] and SEEDS == base.CFG['seeds']
            and CFG['epochs'] == base.CFG['epochs'] == 3 and CFG['primary_fusion'] == [.25, 4.],
            'Historical shared LoRA protocol changed')
    return {str(f.relative_to(ROOT)): sha(f) for f in
            (CONFIG, Path(__file__).resolve(), ROOT / 'src/bug_localization/mixed_supervision.py')}


def freeze():
    hashes = sources()
    for split in ('train', 'validation'):
        base.check_inputs(split)
    require(all(len(x['grid']) == len({tuple(t) for t in x['grid']}) == 2 for x in ARMS.values())
            and ARMS['E5']['grid'] == ARMS['E6']['grid'], 'Unequal search budgets')
    data = calibration()
    save(PROTOCOL, dict(config=CFG, code=hashes, training=data))
    print('training protocol', sha(PROTOCOL), data, flush=True)


def verify():
    p = read(PROTOCOL)
    require(p['code'] == sources() and p['config'] == CFG, 'Supplementary training protocol changed')
    return p['training']['scale']


def train(trial, device):
    scale = verify()
    require(not reused(trial) and not LOCK.exists(), 'Outside supplementary training plan')
    arm, seed, lr = trial['arm'], trial['seed'], trial['lr']
    dest = folder(trial)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = dict(steps=444, protocol=sha(PROTOCOL))
        if (dest / 'complete.json').exists():
            require(read(dest / 'complete.json') == complete, 'Wrong completed trial')
            return
        rr = base.checked_model('label' if arm == 'E1' else 'kd', device)
        groups = base.training_set(rr, 'label' if arm == 'E1' else 'kd')
        torch.manual_seed(seed)
        cfg = base.CFG
        targets = base.install(rr.model, cfg['rank'], cfg['alpha'])
        params = base.adapter_params(rr.model)
        matching = base.trial_dir('kd', seed, lr)
        ref = read(matching / 'protocol.json')
        init = base.tensor_hash(params)
        require(ref['initial'] == init and ref['pairs'] == sha(base.OUT / 'data/pairs.json'),
                'Starting point or pairs differ')
        save(dest / 'protocol.json', dict(**trial, initial=init, pairs=ref['pairs'], protocol=sha(PROTOCOL),
                                          trainable=sum(p.numel() for p in params.values())))
        opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=cfg['weight_decay'])
        base.training_mode(rr, cfg)
        first, offset0, steps, previous = base.resume(dest, rr, params, opt)
        dev = read(base.OUT / 'data/validation.json')
        start = time.monotonic()
        for epoch in range(first, CFG['epochs'] + 1):
            order = list(groups)
            random.Random(seed + 1000003 * epoch).shuffle(order)
            require(order == read(matching / f'order{epoch}.json'), 'Report order differs')
            save(dest / f'order{epoch}.json', order)
            offset, losses = (offset0, previous) if epoch == first else (0, [])
            rr.model.train()
            while offset < len(order):
                keys = order[offset:offset+cfg['accumulate_reports']]
                opt.zero_grad(set_to_none=True)
                for k in keys:
                    params_in = (rr, groups[k], cfg['microbatch_tokens'], len(keys))
                    if arm == 'E1':
                        loss = base.update_report(*params_in)
                        losses.append((loss, loss, 0.))
                    else:
                        losses.append(mixed_update(*params_in, scale, trial['eta'], arm == 'E6'))
                norm = base.gradient_norm(params)
                torch.nn.utils.clip_grad_norm_(params.values(), cfg['gradient_clip'], error_if_nonfinite=True)
                opt.step()
                offset += len(keys)
                steps += 1
                if steps % 10 == 0 or offset == len(order):
                    total, label, kd = [mean(v) for v in zip(*losses)]
                    status = dict(epoch=epoch, steps=steps, processed=offset, total=total, label=label,
                                  kd=kd, grad_norm=norm, seconds=time.monotonic()-start)
                    base.update_status(dest / 'status.json', status)
                    print(arm, seed, trial['index'], status, flush=True)
                if steps % 25 == 0 or offset == len(order):
                    base.atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch, offset, steps, losses)
            require(len(losses) == len(order) == 592, 'Incomplete epoch')
            save(dest / f'train{epoch}.json', dict(zip(order, losses, strict=True)))
            rr.model.eval()
            path = dest / f'epoch{epoch}'
            base.save_adapter_atomic(rr, path, cfg, targets)
            adapter = sha(path / 'adapter.safetensors')
            summary = summarize(path, dev, identity(trial, adapter), 'validation', rr)
            print('development', trial, epoch, summary['metrics'], flush=True)
            base.atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch + 1, 0, steps, [])
        require(steps == complete['steps'], 'Wrong step count')
        save(dest / 'complete.json', complete)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze','train'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--index', type=int, choices=(0, 1))
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze()
    else:
        train(spec(args.arm, args.seed, args.index), args.device)
