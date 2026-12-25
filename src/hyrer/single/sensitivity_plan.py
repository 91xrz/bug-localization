"""Single-route E5 one-factor experiment. No dependency on legacy model outputs."""
from hyrer.config import ROOT, read_json
from .public import file_hash, require

CONFIG = ROOT/'configs/rq3-sensitivity.json'
PLAN = read_json(CONFIG)
CACHE = ROOT/'artifacts'/PLAN['name']
PUBLIC = ROOT/'results'/PLAN['name']
SEEDS = PLAN['seeds']
EXISTING = PLAN['existing_seeds']
REFERENCE = PLAN['reference']
AXES = PLAN['axes']
ORIGINAL = ROOT/'artifacts/single/models'
DEFAULT = 'reference'


def settings():
    yield DEFAULT, REFERENCE
    for axis, values in AXES.items():
        for value in values:
            if value != REFERENCE[axis]:
                yield f'{axis}_{value}', dict(REFERENCE, **{axis: value})


POINTS = dict(settings())
RUNS = [k for k in POINTS if not k.startswith('epoch_')]


def validate_plan(local=False):
    require((PLAN['mode'], PLAN['split'], PLAN['objective'], PLAN['allow_selection']) ==
            ('S3', 'validation', 'mixed', False), 'Invalid single-route experiment')
    require(SEEDS == [20261203, 20261204, 20261205] and EXISTING == SEEDS[:2], 'Invalid seeds')
    require(REFERENCE == dict(lr=5e-5, rank=8, eta=.125, epoch=3) and PLAN['alpha_per_rank'] == 2
            and AXES == dict(lr=[1e-5, 2e-5, 5e-5, 1e-4], rank=[4, 8, 16, 32],
                             eta=[.0625, .125, .25, .5], epoch=[1, 2, 3, 4, 5])
            and len(POINTS) == 14 and len(RUNS) == 10, 'Changed hyperparameter grid')
    for name, h in PLAN['input_sha256'].items():
        if local or not name.startswith('artifacts/'):
            require(file_hash(ROOT/name) == h, name)


def run_for(point):
    return DEFAULT if point.startswith('epoch_') else point


def run_folder(run, seed):
    require(run in RUNS and seed in SEEDS, (run, seed))
    return CACHE/'models'/f'{run}-{seed}'


def original(seed):
    require(seed in EXISTING, seed)
    return ORIGINAL/f'E5-{seed}'


def checkpoint(point, seed):
    epoch = POINTS[point]['epoch']
    run = run_for(point)
    if run == DEFAULT and seed in EXISTING and epoch <= REFERENCE['epoch']:
        base = original(seed)
    else:
        base = run_folder(run, seed)
    return base/f'epoch{epoch}'


def prediction_folder(point, seed):
    require(point in POINTS and seed in SEEDS, (point, seed))
    if point == DEFAULT and seed == EXISTING[0]:
        return ROOT/'artifacts/single/predictions/S3/validation'/f'E5-{seed}'
    return CACHE/'predictions'/f'{point}-{seed}'


def training_protocol(run, seed):
    """Clone the measured single-A protocol, changing only the requested treatment or seed."""
    require(run in RUNS and seed in SEEDS, (run, seed))
    base = read_json(original(EXISTING[0])/'protocol.json')
    values = POINTS[run]
    return dict(base, seed=seed, learning_rate=values['lr'], rank=values['rank'],
                alpha=values['rank'] * PLAN['alpha_per_rank'], eta=values['eta'],
                epochs=max(AXES['epoch']) if run == DEFAULT else values['epoch'])
