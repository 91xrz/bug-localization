"""Emit fresh training configurations and the validation checkpoints for the E5 sweep."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from hyrer.config import ROOT, load_config, read_json, write_json

GRID = read_json(Path(__file__).with_suffix('.json'))


def settings():
    reference = GRID['reference']
    yield 'reference', reference
    for axis, values in GRID['axes'].items():
        for value in values:
            if value != reference[axis]:
                yield f'{axis}_{value}', dict(reference, **{axis: value})


def training_plan(base):
    """One uninterrupted reference run per seed supplies every epoch comparison."""
    if base['objective'] != 'mixed':
        raise ValueError('Expected the E5 mixed objective')
    configs, checkpoints = {}, []
    for seed in GRID['seeds']:
        for name, values in settings():
            group = 'reference' if name.startswith('epoch_') else name
            run = f'{group}-{seed}'
            epochs = max(GRID['axes']['epoch']) if group == 'reference' else values['epoch']
            configs[run] = dict(base, seed=seed, learning_rate=values['lr'], rank=values['rank'],
                                alpha=GRID['alpha_per_rank'] * values['rank'], eta=values['eta'], epochs=epochs)
            checkpoints.append(dict(setting=name, seed=seed, config=run + '.yaml',
                                    adapter=f"{run}/epoch{values['epoch']}", split='validation'))
    return configs, checkpoints


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/distillation')
    args = parser.parse_args()
    configs, checkpoints = training_plan(load_config(ROOT / 'configs/training.yaml'))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, config in configs.items():
        (args.output / (name + '.yaml')).write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    write_json(args.output / 'checkpoints.json', checkpoints)
    print(f'{len(configs)} training configurations, {len(checkpoints)} validation checkpoints')


if __name__ == '__main__':
    main()
