"""Run a registered single-route E5 setting, keeping the original adapters read-only."""
import argparse
from io import BytesIO
import math
from time import time

import torch
from safetensors.torch import load_file

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from hyrer.training.train import train
from .common import CFG, EXP, atomic, check, receipt, save
from .fit import Journal, verify_fit
from .sensitivity_plan import (CONFIG, DEFAULT, EXISTING, REFERENCE, RUNS, SEEDS, original,
                               run_folder, training_protocol, validate_plan)
from .supervision import BASE, TRAIN, gpu, load_role, lock, peak, samples


def preflight():
    validate_plan(local=True)
    check(EXP['seeds'] == EXISTING and EXP['main'] == 'E5-20261203' and
          CFG['fusion'] == dict(head=10, joint_weight=.25, prior_weight=4.), 'Original defaults')
    frozen = read_json(BASE/'protocol.json')
    for name, path in [('base', 'base/complete.json'), ('teacher', 'teacher/complete.json'),
                       ('pairs', 'pairs.json.gz')]:
        check(frozen[name+'_sha256'] == sha256_file(BASE/path), name)
    check((frozen['eligible_reports'], frozen['pair_count']) == (591, 7092), 'Wrong examples')
    for seed in EXISTING:
        verify_fit(f'E5-{seed}')
        expected = dict(TRAIN, seed=seed, arm='E5', scale=frozen['scale'],
                        expected_reports=591, eligible_reports=591, expected_pairs=7092, pair_count=7092,
                        base_plan_sha256=frozen['base_sha256'], supervision_sha256=sha256_file(BASE/'protocol.json'),
                        mode='single_route', retrieval_backend='local_exact_cosine')
        check(read_json(original(seed)/'protocol.json') == expected ==
              dict(training_protocol(DEFAULT, seed), epochs=REFERENCE['epoch']), seed)
    return frozen


def extension_state(seed):
    """Verify the entire optimizer boundary before copying it into a separate journal."""
    src = original(seed)
    protocol = read_json(src/'protocol.json')
    summary = read_json(src/'complete.json')
    state = torch.load(src/'restart.pt', map_location='cpu', weights_only=True)
    check(state['id'] == digest([protocol, read_json(src/'model.json')]) and state['epoch'] == 4
          and state['epochs'] == summary['epochs'] and not state['losses']
          and state['cuda'] is not None and state['rng'] is not None, src)
    weights = load_file(str(src/'epoch3/adapter.safetensors'))
    check(weights.keys() == state['params'].keys() and
          all(torch.equal(v, state['params'][k]) for k, v in weights.items()), 'Different epoch 3 weights')
    opt = state['optimizer']
    groups = opt['param_groups']
    check(len(groups) == 1 and groups[0]['lr'] == protocol['learning_rate'] and
          len(opt['state']) == len(weights) and set(groups[0]['params']) == opt['state'].keys()
          and all(v['step'].item() == 444 and torch.isfinite(v['exp_avg']).all()
                  and torch.isfinite(v['exp_avg_sq']).all() for v in opt['state'].values()),
          'Incomplete AdamW state')
    return state


class ExperimentJournal(Journal):
    def __init__(self, run, seed):
        super().__init__(run_folder(run, seed))
        self.run, self.seed = run, seed

    def bind(self, protocol, identity):
        check(identity == read_json(original(EXISTING[0])/'model.json') and
              protocol == training_protocol(self.run, self.seed), 'Student or training settings differ')
        super().bind(protocol, identity)
        if self.run == DEFAULT and self.seed in EXISTING and not self.path.exists():
            # The continuation is identical except for the final epoch. Never edit the original file.
            check(dict(protocol, epochs=3) == read_json(original(self.seed)/'protocol.json'), self.seed)
            state = extension_state(self.seed)
            stream = BytesIO()
            torch.save(dict(state, id=self.id), stream)
            atomic(self.path, stream.getvalue())


def verify_training(run, seed):
    folder = run_folder(run, seed)
    protocol = training_protocol(run, seed)
    record = read_json(folder/'complete.json')
    check(record['run'] == run and record['seed'] == seed and record['failed'] == 0 and
          record['plan_sha256'] == sha256_file(CONFIG) and record['config_sha256'] == digest(CFG) and
          record['protocol_sha256'] == sha256_file(folder/'protocol.json') and
          read_json(folder/'protocol.json') == protocol and len(record['epochs']) == protocol['epochs']
          and read_json(folder/'model.json') == read_json(original(EXISTING[0])/'model.json'), folder)
    start = 0
    if run == DEFAULT and seed in EXISTING:
        check(record['epochs'][:3] == read_json(original(seed)/'complete.json')['epochs'], folder)
        start = 3
    for idx, row in enumerate(record['epochs'][start:], start+1):
        dest = folder/f'epoch{idx}'
        adapter = read_json(dest/'adapter_config.json')
        training = read_json(dest/'training.json')
        check(idx == row['epoch'] == training['epoch'] and training['seed'] == seed and
              training['objective'] == 'mixed' and training['scale'] == protocol['scale'] and
              training['reports'] == 591 and training['pairs'] == 7092 and
              math.isfinite(row['mean_loss']) and row['mean_loss'] == training['mean_loss'] and
              adapter['rank'] == protocol['rank'] and adapter['alpha'] == protocol['alpha'] and
              adapter['protocol_sha256'] == record['protocol_sha256'] and
              adapter['adapter_sha256'] == row['sha256'] == sha256_file(dest/'adapter.safetensors'), dest)
    return record


def fit(run, seed):
    preflight()
    folder = run_folder(run, seed)
    with lock(folder):
        if (folder/'complete.json').exists():
            verify_training(run, seed)
            print('Verified', run, seed, flush=True)
            return
        start = time()
        hardware = gpu()
        torch.cuda.reset_peak_memory_stats()
        print('Training', run, seed, hardware, flush=True)
        rows = samples()
        for role in ('base', 'teacher'):
            load_role(rows, role)
        config = training_protocol(run, seed)
        # Recompute the scale and counts from the frozen single-A pairs, then check them in bind().
        for key in ('eligible_reports', 'pair_count', 'mode', 'retrieval_backend'):
            config.pop(key)
        config['scale'] = None
        journal = ExperimentJournal(run, seed)
        train(rows, CFG['reranking'], config, folder, journal=journal)
        save(folder/'complete.json', receipt(start, run=run, seed=seed, hardware=hardware,
             plan_sha256=sha256_file(CONFIG), protocol_sha256=sha256_file(folder/'protocol.json'),
             epochs=journal.completed, failed=0, **peak()))
        verify_training(run, seed)
        print('Finished', run, seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', choices=[*RUNS, 'check'])
    p.add_argument('seed', type=int, nargs='?', choices=SEEDS)
    args = p.parse_args()
    if args.run == 'check':
        preflight()
        for s in EXISTING:
            extension_state(s)
        print('Verified the S3 inputs, single-A supervision, original E5 and both step-444 states.')
    elif args.seed is None:
        p.error('Specify a training seed')
    else:
        fit(args.run, args.seed)
