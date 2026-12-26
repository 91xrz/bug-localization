"""SWE test replication of the three single-route objectives, independent of the frozen run."""
from .public import ROOT, file_hash, read, require

CONFIG = ROOT/'configs/rq3-objectives.json'
PLAN = read(CONFIG)
CACHE = ROOT/'artifacts'/PLAN['name']
PUBLIC = ROOT/'results'/PLAN['name']
ARMS = tuple(PLAN['objectives'])
SEEDS = PLAN['seeds']
NEW = SEEDS[-1]
VIEWS = ('max', *PLAN['views'])
BASES = ('0.6B', '4B')
MODELS = (*BASES, *(f'{a}-{s}' for a in ARMS for s in SEEDS))
MEANS = tuple(f'{a}-mean' for a in ARMS)
FIELDS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')
ORIGINAL = ROOT/'artifacts/single'


def validate(local=False, training=None):
    require(PLAN['name'] == 'blranker-objectives' and (PLAN['split'], PLAN['mode'], PLAN['reports']) ==
            ('test', 'S3', 1294) and not PLAN['allow_selection']
            and PLAN['seeds'] == SEEDS == [20261203, 20261204, 20261205]
            and PLAN['objectives'] == dict(E1='label', E3='kd', E5='mixed')
            and [PLAN[k] for k in ('epoch','lr','rank','alpha','eta','pair_seed')] ==
            [3, 5e-5, 8, 16, .125, 20261203], 'Different replication plan')
    require(PLAN['views'] == dict(current=[.30,1.5], frozen=[.25,4.])
            and PLAN['comparisons'] == [['E1','0.6B'],['E5','E1'],['E5','E3']]
            and PLAN['statistics'] == dict(seed=20261218, repetitions=20000), 'Analysis settings changed')
    for name, target in PLAN['input_sha256'].items():
        if name.startswith('artifacts/'):
            if not local:
                continue
            if training and not (name.startswith(f'artifacts/single/models/{training}-')
                    or name.startswith('artifacts/single/supervision/base/')
                    or (training == 'E3' and name.startswith('artifacts/single/supervision/'))
                    or name.startswith(('artifacts/work/retrieval/S3/train/', 'artifacts/work/inventory/train.'))):
                continue
        require(file_hash(ROOT/name) == target, name)


def model_dir(arm, seed):
    require(arm in ARMS and seed in SEEDS, (arm,seed))
    if seed == NEW and arm == 'E5':
        return ROOT/'artifacts/blranker-sensitivity/models'/f'reference-{seed}'
    return (CACHE if seed == NEW else ORIGINAL)/'models'/f'{arm}-{seed}'


def prediction_dir(name):
    require(name in MODELS, name)
    return (CACHE if name.endswith(f'-{NEW}') else ORIGINAL)/'predictions/S3/test'/name


def contrasts():
    return [(f'{a}-{s}', b if b in BASES else f'{b}-{s}')
            for a, b in PLAN['comparisons'] for s in (*SEEDS, 'mean')]


def status():
    for arm in ARMS:
        name = f'{arm}-{NEW}'
        fit = model_dir(arm,NEW)
        path = prediction_dir(name)
        if arm=='E5':
            weight = fit/'epoch3/adapter.safetensors'
            ready = weight.exists() and file_hash(weight)==PLAN['input_sha256'][str(weight.relative_to(ROOT))]
            stage = 'reused epoch 3' if ready else 'missing or changed epoch 3'
        elif (fit/'complete.json').exists():
            stage = '3/3 epochs'
        elif (fit/'progress.json').exists():
            p = read(fit/'progress.json')
            stage = f"{p['epochs_complete']}/3 epochs, {p['processed']}/591 in next epoch"
        else:
            stage = '0/3 epochs'
        count = sum(1 for _ in (path/'cases').glob('*.json.gz'))
        receipt = path/'complete.json'
        done = f", {read(receipt)['failed']} failed" if receipt.exists() else ' (pending)'
        print(f'{name}  {stage}  SWE test {count}/1294{done}')


if __name__=='__main__':
    status()
