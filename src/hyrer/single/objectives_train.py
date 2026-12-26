"""Run the two missing three-epoch fits using the same single-route trainer as v1."""
import argparse
from .common import EXP, check
from .fit import fit_registered, verify_fit
from .objectives_plan import ARMS, NEW, PLAN, SEEDS, model_dir, read, validate


def matched(arm, seed):
    folder = model_dir(arm, seed)
    expected = model_dir(arm, SEEDS[0])
    if arm == 'E5' and seed == NEW:
        from .sensitivity_train import verify_training
        run = verify_training('reference', seed)
        epochs = 5
    else:
        run = verify_fit(f'{arm}-{seed}', folder=folder)
        epochs = 3
    check(run['failed'] == 0 and read(folder/'model.json') == read(expected/'model.json') and
          read(folder/'protocol.json') == dict(read(expected/'protocol.json'), seed=seed, epochs=epochs),
          folder)
    return run['epochs'][PLAN['epoch']-1]['sha256']


def fit_extra(arm):
    check(arm in ('E1', 'E3') and EXP['seeds'] == SEEDS[:2] and EXP['objectives'] == PLAN['objectives']
          and EXP['epoch'] == PLAN['epoch'], arm)
    validate(local=True, training=arm)
    for seed in SEEDS[:2]:
        matched(arm, seed)
    fit_registered(arm, NEW, model_dir(arm, NEW))
    print(arm, NEW, 'matched epoch 3', matched(arm, NEW), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=ARMS[:2])
    fit_extra(parser.parse_args().arm)
