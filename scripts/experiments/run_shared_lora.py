"""Fit KD and label-only adapters, lock a single seed, and evaluate E0-E4."""
import argparse
import fcntl
import random
import time

import torch

from prepare_shared_lora import CFG, CONFIG, OUT, ROOT, checked, read, require, save, sha
from score_shared_lora import load_scorer, finalize
from evaluate_shared_lora import summarize, predict
from train_c_lora import install, adapter_params, load_adapter
from train_max_margin_distillation import (atomic_checkpoint, gradient_norm, save_adapter_atomic,
                                           tensor_hash, training_mode, trial_name, save as update_status)
from rghr_rerank import seal, sealed
from bug_localization.shared_lora import best_trial
from bug_localization.shared_lora_training import encode_report, update_report
from bug_localization.swe_protocol import SWEProtocol
from bug_localization.current_b import load_current

PROTOCOL = OUT / 'protocol.json'
KD_LOCK = OUT / 'kd_selection.json'
LOCK = OUT / 'selection_locked.json'
RETRIEVAL = ROOT / 'results/baselines/20261122_ab_structure_v1/source_checkpoints.json'


def protocol():
    load_current()
    swe = SWEProtocol()
    require(CFG['splits'] == swe.config['id'] and CFG['fusion'] ==
            {'head': 10, 'joint_weight': .25, 'prior_weight': 4.}, 'Unknown protocol')
    src = ROOT / 'src/bug_localization'
    scripts = ROOT / 'scripts/experiments'
    files = [CONFIG, RETRIEVAL, ROOT / 'scripts/analysis/analyze_shared_lora.py',
             ROOT / 'configs/experiments/swe_protocol_v1.json', ROOT / 'configs/retrieval/reranker.json',
             ROOT / 'configs/baselines/current_b.json', ROOT / 'configs/baselines/union_plain_clip_v1.json']
    files += [src / (s + '.py') for s in ('shared_lora', 'shared_lora_training', 'max_margin_training',
              'reranking', 'sharded_reranking', 'head_distillation', 'evidence_packets', 'swe_protocol',
              'bm25', 'paired_statistics', 'current_b')]
    files += [scripts / (s + '.py') for s in ('prepare_shared_lora', 'score_shared_lora', 'evaluate_shared_lora',
              'run_shared_lora', 'control_shared_lora', 'train_c_lora', 'train_max_margin_distillation',
              'rghr_prepare', 'rghr_rerank')]
    files += [OUT / 'data' / (s + '.json') for s in ('train', 'validation', 'pairs', 'teacher_scores')]
    files += [OUT / 'supervision' / model / f for model in ('base', 'teacher')
              for f in ('model.json', 'audit.json')]
    return dict(config=CFG, sha256={str(p.relative_to(ROOT)): sha(p) for p in files})


def check_inputs(split):
    if split == 'test':
        verify_lock()
    swe = SWEProtocol()
    checkpoints = read(RETRIEVAL)
    data_path = OUT / 'data' / (split + '.json')
    rows = read(data_path)
    for row, meta in zip(rows, swe.reports(split), strict=True):
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        require(all(inp[k] == row[k] == v for k, v in meta.items()), 'Incorrect split input')
        if row['status'] == 'ok':
            require(inp['retrieval_sha256'] == checkpoints[str(row['position'])]['prepared_inputs'],
                    'Unverified original A or Q0 ranking')
    if split == 'test':
        save(OUT / 'test_inputs_locked.json', dict(lock=sha(LOCK), inputs=sha(data_path)))


def freeze():
    for role in ('base', 'teacher'):
        finalize(role)
    for split in ('train', 'validation'):
        check_inputs(split)
    save(PROTOCOL, protocol())
    print('Frozen training and selection protocol', sha(PROTOCOL))


def verify():
    require(read(PROTOCOL) == protocol(), 'Training protocol or dependencies changed')
    return sha(PROTOCOL)


def model_pin(role):
    return sha(OUT / 'supervision' / ('teacher' if role == 'teacher' else 'base') / 'model.json')


def checked_model(role, device):
    rr = load_scorer(role, device)
    ref = read(OUT / 'supervision' / ('teacher' if role == 'teacher' else 'base') / 'model.json')
    require({k: v for k, v in rr.identity.items() if k != 'device'} == ref['model'],
            'Base model or inference runtime changed')
    return rr


def trial_dir(role, seed, lr):
    return OUT / 'trials' / role / trial_name(seed, lr)


def eligible_seeds(role):
    if role == 'kd':
        return CFG['seeds']
    require(role == 'label', 'Unknown objective')
    kd = sealed(KD_LOCK)
    require(kd['protocol'] == sha(PROTOCOL) and kd['selected'] == best_trial(kd['trials']),
            'Invalid KD selection')
    return [kd['selected']['seed']]


def training_set(rr, role):
    pairs = read(OUT / 'data/pairs.json')
    targets = read(OUT / 'data/teacher_scores.json') if role == 'kd' else None
    groups = {}
    for row in read(OUT / 'data/train.json'):
        key = row['id']
        if key not in pairs:
            require(not row['positives'], 'Unexpected exclusion')
            continue
        inp = checked(ROOT / row['input_file'], row['input_sha256'])
        groups[key] = encode_report(rr, inp, pairs[key], row['gold'], CFG['chunk_max_tokens'],
                                    targets[key] if targets is not None else None)
        require(groups[key]['role'] == role and len(groups[key]['pairs']) == 12, 'Training pair mismatch')
    require(len(groups) == CFG['train_reports'] and groups.keys() == pairs.keys(), 'Training coverage')
    return groups


def resume(dest, rr, params, opt):
    if not (dest / 'resume.json').exists():
        return 1, 0, 0, []
    info = read(dest / 'resume.json')
    path = dest / info['path']
    require(path.parent == dest and sha(path) == info['sha256'], 'Changed optimizer state')
    state = torch.load(path, weights_only=True, map_location=rr.model.device)
    with torch.no_grad():
        for k, param in params.items():
            param.copy_(state['adapter'][k])
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
    return tuple(state[k] for k in ('epoch', 'offset', 'steps', 'losses'))


def validation_id(role, adapter):
    return dict(arm='E3' if role == 'kd' else 'E1', max=adapter, joint=adapter,
                protocol=sha(PROTOCOL), split='validation')


def train(role, seed, lr, device):
    version = verify()
    require(seed in eligible_seeds(role) and lr in CFG['learning_rates'], 'Trial outside selection budget')
    dest = trial_dir(role, seed, lr)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (dest / 'complete.json').is_file():
            require(read(dest / 'complete.json')['protocol'] == version, 'Different completed trial')
            return
        require(not LOCK.exists() and (role == 'label' or not KD_LOCK.exists()), 'Already locked')
        rr = checked_model(role, device)
        groups = training_set(rr, role)
        torch.manual_seed(seed)
        targets = install(rr.model, CFG['rank'], CFG['alpha'])
        params = adapter_params(rr.model)
        initial = tensor_hash(params)
        settings = dict(role=role, seed=seed, learning_rate=lr, initial=initial, protocol=version,
                        pairs=sha(OUT / 'data/pairs.json'), trainable=sum(p.numel() for p in params.values()))
        save(dest / 'protocol.json', settings)
        if role == 'label':
            previous = read(trial_dir('kd', seed, lr) / 'protocol.json')
            require(settings == dict(previous, role='label'), 'Different label and KD initialization')
        opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=CFG['weight_decay'])
        training_mode(rr, CFG)
        e0, offset0, steps, losses0 = resume(dest, rr, params, opt)
        dev = read(OUT / 'data/validation.json')
        started = time.monotonic()
        for epoch in range(e0, CFG['epochs'] + 1):
            order = list(groups)
            random.Random(seed + 1000003 * epoch).shuffle(order)
            save(dest / f'order{epoch}.json', order)
            if role == 'label':
                require(order == read(trial_dir('kd', seed, lr) / f'order{epoch}.json'), 'Training order changed')
            offset = offset0 if epoch == e0 else 0
            losses = losses0 if epoch == e0 else []
            rr.model.train()
            while offset < len(order):
                keys = order[offset:offset + CFG['accumulate_reports']]
                opt.zero_grad(set_to_none=True)
                for key in keys:
                    losses.append(update_report(rr, groups[key], CFG['microbatch_tokens'], len(keys)))
                norm = gradient_norm(params)
                torch.nn.utils.clip_grad_norm_(params.values(), CFG['gradient_clip'], error_if_nonfinite=True)
                opt.step()
                offset += len(keys)
                steps += 1
                status = dict(stage='training', role=role, seed=seed, learning_rate=lr, epoch=epoch,
                              processed=offset, steps=steps, loss=sum(losses)/len(losses), grad_norm=norm,
                              seconds=time.monotonic()-started, timestamp=time.time())
                update_status(dest / 'status.json', status)
                if steps % 10 == 0 or offset == len(order):
                    print(status, flush=True)
                if steps % 25 == 0 or offset == len(order):
                    atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch, offset, steps, losses)
            require(len(losses) == len(order), 'Incomplete epoch')
            rr.model.eval()
            folder = dest / f'epoch{epoch}'
            save_adapter_atomic(rr, folder, CFG, targets)
            adapter = sha(folder / 'adapter.safetensors')
            update_status(dest / 'status.json', dict(stage='validation', steps=steps, epoch=epoch))
            summary = summarize(folder, dev, validation_id(role, adapter), 'validation', rr)
            print('development', role, seed, lr, epoch, summary['metrics'], flush=True)
            atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch + 1, 0, steps, [])
        require(steps == 444, 'Wrong optimizer update count')
        save(dest / 'complete.json', dict(protocol=version, steps=steps))
        update_status(dest / 'status.json', dict(stage='completed', steps=steps))


def select(role):
    version = verify()
    choices = []
    validation = read(OUT / 'data/validation.json')
    for seed in eligible_seeds(role):
        for lr in CFG['learning_rates']:
            dest = trial_dir(role, seed, lr)
            require(read(dest / 'complete.json') == dict(protocol=version, steps=444), 'Trial incomplete')
            for epoch in range(1, CFG['epochs'] + 1):
                folder = dest / f'epoch{epoch}'
                adapter = sha(folder / 'adapter.safetensors')
                metadata = read(folder / 'adapter_config.json')
                require(metadata['adapter_sha256'] == adapter and
                        metadata['protocol_sha256'] == sha(dest / 'protocol.json'), 'Adapter changed')
                summary = summarize(folder, validation, validation_id(role, adapter), 'validation')
                choices.append(dict(role=role, seed=seed, learning_rate=lr, epoch=epoch,
                                    ap_sum=summary['ap_sum'], top1_hits=summary['top1_hits'],
                                    metrics=summary['metrics'], adapter=adapter,
                                    config=sha(folder / 'adapter_config.json'), summary=sha(folder / 'summary.json')))
    selected = best_trial(choices)
    print('selected', selected, flush=True)
    record = dict(protocol=version, trials=choices, selected=selected)
    if role == 'kd':
        seal(KD_LOCK, record)
    else:
        kd = sealed(KD_LOCK)['selected']
        seal(LOCK, dict(**record, kd_lock=sha(KD_LOCK), kd=kd, seed=kd['seed']))
        verify_lock()


def adapter_dir(chosen):
    return trial_dir(chosen['role'], chosen['seed'], chosen['learning_rate']) / f"epoch{chosen['epoch']}"


def verify_lock():
    version = verify()
    lock, kd = sealed(LOCK), sealed(KD_LOCK)
    require(lock['protocol'] == kd['protocol'] == version and lock['kd_lock'] == sha(KD_LOCK)
            and lock['kd'] == kd['selected'] == best_trial(kd['trials'])
            and lock['selected'] == best_trial(lock['trials'])
            and lock['seed'] == lock['kd']['seed'] == lock['selected']['seed']
            and len(kd['trials']) == 12 and len(lock['trials']) == 6, 'Invalid selection lock')
    for trial in (lock['kd'], lock['selected']):
        folder = adapter_dir(trial)
        require(sha(folder / 'adapter.safetensors') == trial['adapter']
                and sha(folder / 'adapter_config.json') == trial['config']
                and sha(folder / 'summary.json') == trial['summary'], 'Locked checkpoint changed')
    return lock


def test_identity(arm, lock):
    pins = dict(kd=lock['kd']['adapter'], label=lock['selected']['adapter'],
                base=model_pin('base'), teacher=model_pin('teacher'))
    a, b = CFG['arms'][arm]
    return dict(arm=arm, max=pins[a], joint=pins[b], split='test',
                protocol=sha(PROTOCOL), lock=sha(LOCK), seed=lock['seed'] if arm in ('E1','E2','E3') else None)


def test(arm, device, shard, shards, replay_only):
    lock = verify_lock()
    inventory = read(OUT / 'test_inputs_locked.json')
    require(inventory['lock'] == sha(LOCK), 'Test input selection changed')
    rows = checked(OUT / 'data/test.json', inventory['inputs'])
    require(len(rows) == 1294 and [r['position'] for r in rows if r['status'] == 'failed'] == [1274],
            'Unexpected official input inventory')
    identity = test_identity(arm, lock)
    folder = OUT / 'test' / arm
    reuse = OUT / 'test/E3' if arm == 'E2' else None
    if replay_only:
        summary = summarize(folder, rows, identity, 'test', reuse_folder=reuse)
        print(arm, summary['metrics'], flush=True)
        return
    role = CFG['arms'][arm][1]
    rr = checked_model(role, device)
    if role in ('kd', 'label'):
        load_adapter(rr, adapter_dir(lock['kd' if role == 'kd' else 'selected']))
    for _ in predict(folder, rows, identity, rr, shard=shard, shards=shards, reuse_folder=reuse):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['freeze', 'train', 'select', 'lock-test', 'test', 'replay'])
    p.add_argument('--role', choices=('kd', 'label'))
    p.add_argument('--seed', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--arm', choices=tuple(CFG['arms']))
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    args = p.parse_args()
    if args.action == 'freeze':
        freeze()
    elif args.action == 'train':
        train(args.role, args.seed, args.lr, args.device)
    elif args.action == 'select':
        select(args.role)
    elif args.action == 'lock-test':
        check_inputs('test')
    else:
        test(args.arm, args.device, args.shard, args.shards, args.action == 'replay')


if __name__ == '__main__':
    main()
