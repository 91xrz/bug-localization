"""One-factor E5 validation runs. One worker per visible GPU, with resumable trials."""
import argparse
import fcntl
import gc
from pathlib import Path
import random
from statistics import mean
import time

import torch
from safetensors.torch import load_file

import train_shared_mixed as mixed
from train_shared_mixed import ROOT, base, checked, mixed_update, read, require, save, sha
from evaluate_shared_lora import summarize

CONFIG = ROOT / 'configs/experiments/e5_sensitivity_v1.json'
CFG = read(CONFIG)
REF = CFG['reference']
OUT = ROOT / CFG['output']
PROTOCOL = OUT / 'protocol.json'


def settings():
    yield 'reference', REF
    for axis, values in CFG['axes'].items():
        for value in values:
            if value != REF[axis]:
                yield f'{axis}_{value}', dict(REF, **{axis: value})


def historical(setting):
    return (setting['lr'] == REF['lr'] and setting['rank'] == REF['rank']
            and setting['eta'] in (REF['eta'], .5) and setting['epoch'] <= 3)


def origin(seed, eta=.125):
    return mixed.folder(mixed.spec('E5', seed, int(eta == .5)))


def folder(name, setting, seed):
    if historical(setting):
        return origin(seed, setting['eta'])
    trial = 'extend' if setting['epoch'] > 3 else name
    return OUT / 'trials' / trial / str(seed)


def jobs():
    # Epochs four and five share the full optimizer state of the frozen run.
    for seed in CFG['seeds']:
        yield 'extend', dict(REF, epoch=5), seed
    for name, setting in settings():
        if not historical(setting) and setting['epoch'] == 3:
            for seed in CFG['seeds']:
                yield name, setting, seed


def check():
    scale = mixed.verify()
    lock = checked(mixed.LOCK, CFG['selection_sha256'])
    winner = lock['selected']['E5']
    require(lock['protocol'] == sha(mixed.PROTOCOL) and CFG['seeds'] == mixed.SEEDS
            and all(REF[k] == winner[k] for k in ('lr', 'eta', 'epoch'))
            and REF['rank'] == base.CFG['rank']
            and CFG['alpha_per_rank'] * REF['rank'] == base.CFG['alpha'], 'Different E5 reference')
    for rec in winner['per_seed']:
        seed = rec['seed']
        source = origin(seed)
        resume = read(source / 'resume.json')
        require(resume['sha256'] == CFG['resume_sha256'][str(seed)]
                and sha(source / 'epoch3/adapter.safetensors') == rec['adapter']
                and sha(source / 'epoch3/adapter_config.json') == rec['config']
                and read(source / 'epoch3/adapter_config.json')['protocol_sha256']
                == sha(source / 'protocol.json'), 'Changed E5 starting point')
    save(PROTOCOL, dict(config=CFG, source=lock['protocol'], scale=scale, code=sha(Path(__file__))))
    return scale


def identity(dest, adapter):
    return dict(arm='E3', method='E5', trial=sha(dest / 'protocol.json'),
                max=adapter, joint=adapter, protocol=sha(PROTOCOL), split='validation')


def report_order(keys, seed, epoch):
    order = list(keys)
    random.Random(seed + 1000003 * epoch).shuffle(order)
    return order


def train(name, setting, seed, dest, scale):
    source = origin(seed)
    cfg = dict(base.CFG, rank=setting['rank'], alpha=CFG['alpha_per_rank'] * setting['rank'])
    rr = base.checked_model('kd', 'cuda:0')
    groups = base.training_set(rr, 'kd')
    torch.manual_seed(seed)
    targets = base.install(rr.model, cfg['rank'], cfg['alpha'])
    params = base.adapter_params(rr.model)
    init = base.tensor_hash(params)
    ref = read(source / 'protocol.json')
    require((cfg['rank'] != REF['rank'] or init == ref['initial'])
            and ref['pairs'] == sha(base.OUT / 'data/pairs.json'), 'Unpaired training')
    save(dest / 'protocol.json', dict(seed=seed, setting=setting, alpha=cfg['alpha'],
         initial=init, trainable=sum(p.numel() for p in params.values()), pairs=ref['pairs'],
         protocol=sha(PROTOCOL), continued_from=sha(source / 'resume.json') if name == 'extend' else None))
    opt = torch.optim.AdamW(params.values(), lr=setting['lr'], weight_decay=cfg['weight_decay'])
    base.training_mode(rr, cfg)
    continuation = name == 'extend' and not (dest / 'resume.json').exists()
    start, offset0, steps, previous = base.resume(source if continuation else dest, rr, params, opt)
    if continuation:
        tensors = load_file(str(source / 'epoch3/adapter.safetensors'))
        require((start, offset0, steps, previous) == (4, 0, 444, [])
                and base.tensor_hash(params) == base.tensor_hash(tensors)
                and all(float(s['step']) == 444 for s in opt.state.values())
                and len(opt.state) == len(params), 'Wrong optimizer or adapter')
    require(steps == (start-1)*148 + offset0//4 and opt.param_groups[0]['lr'] == setting['lr'],
            'Inconsistent optimizer state')
    dev = read(base.OUT / 'data/validation.json')
    started = time.monotonic()
    for epoch in range(start, setting['epoch']+1):
        order = report_order(groups, seed, epoch)
        if epoch <= 3:
            require(order == read(source / f'order{epoch}.json'), 'Changed report order')
        save(dest / f'order{epoch}.json', order)
        offset, losses = (offset0, previous) if epoch == start else (0, [])
        rr.model.train()
        while offset < len(order):
            keys = order[offset:offset+cfg['accumulate_reports']]
            opt.zero_grad(set_to_none=True)
            for key in keys:
                losses.append(mixed_update(rr, groups[key], cfg['microbatch_tokens'],
                                           len(keys), scale, setting['eta'], False))
            norm = torch.nn.utils.clip_grad_norm_(params.values(), cfg['gradient_clip'],
                                                  error_if_nonfinite=True)
            opt.step()
            steps += 1
            offset += len(keys)
            if steps % 10 == 0 or offset == len(order):
                total, label, kd = map(mean, zip(*losses))
                status = dict(epoch=epoch, steps=steps, processed=offset, total=total, label=label,
                              kd=kd, grad_norm=float(norm), seconds=time.monotonic()-started,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20)
                base.update_status(dest / 'status.json', status)
                print(name, seed, status, flush=True)
            if steps % 25 == 0 or offset == len(order):
                base.atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch, offset, steps, losses)
        require(len(losses) == len(order) == 592 and steps == 148 * epoch, 'Incomplete epoch')
        save(dest / f'train{epoch}.json', dict(zip(order, losses, strict=True)))
        rr.model.eval()
        path = dest / f'epoch{epoch}'
        base.save_adapter_atomic(rr, path, cfg, targets)
        if epoch >= REF['epoch']:
            adapter = sha(path / 'adapter.safetensors')
            summary = summarize(path, dev, identity(dest, adapter), 'validation', rr)
            print('validation', name, seed, epoch, summary['metrics'], flush=True)
        base.atomic_checkpoint(dest / 'resume.pt', rr, opt, epoch+1, 0, steps, [])
    require(steps == 148 * setting['epoch'], 'Wrong number of steps')
    save(dest / 'complete.json', dict(protocol=sha(PROTOCOL), steps=steps))


def worker(limit):
    scale = check()
    require(torch.cuda.device_count() == 1, 'Expose exactly one GPU per worker')
    count = 0
    for name, setting, seed in jobs():
        dest = folder(name, setting, seed)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / 'worker.lock').open('a') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (dest / 'complete.json').exists():
                require(read(dest / 'complete.json') == dict(protocol=sha(PROTOCOL), steps=148*setting['epoch']),
                        'Different completed experiment')
                continue
            print('start', name, seed, setting, flush=True)
            torch.cuda.reset_peak_memory_stats()
            train(name, setting, seed, dest, scale)
            gc.collect()
            torch.cuda.empty_cache()
            count += 1
            if limit and count >= limit:
                break


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=0, help='Stop after this many new trials')
    args = parser.parse_args()
    worker(args.limit)
