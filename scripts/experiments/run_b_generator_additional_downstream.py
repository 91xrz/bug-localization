"""Run the additional B-model arms through the unchanged retrieval/frozen-C code.

Each invocation imports only its selected stage. In particular the distilled
stage must activate the frozen package before any live bug_localization import.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
ARMS = ('gemma4_12b', 'qwen25_7b')
OUTPUT = ROOT / 'results/b_generator_swap/20261205_additional_v1'
CONFIGS = {
    'retrieve': ROOT / 'configs/experiments/b_generator_swap_additional_20261205.json',
    'distilled': ROOT / 'configs/experiments/b_generator_swap_additional_distilled_20261205.json',
}
BACKENDS = {
    'retrieve': ROOT / 'scripts/experiments/run_b_generator_retrieval.py',
    'distilled': ROOT / 'scripts/experiments/run_b_generator_distilled.py',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_options(args):
    config_path = (ROOT / (args.config or CONFIGS[args.stage])).resolve()
    config = read(config_path)
    output = (ROOT / (args.output or config['output'])).resolve()
    if output != OUTPUT.resolve() or output != (ROOT / config['output']).resolve():
        raise ValueError('Additional round output must match its isolated configured directory')
    if set(config['arms']) != set(ARMS) or args.model not in ARMS:
        raise ValueError('Use exactly the two additional generator arms')
    if args.stage == 'retrieve':
        if args.seed is not None:
            raise ValueError('Retrieval has no scorer seed')
        source_path, source = config_path, config
    else:
        if args.seed not in (20261203, 20261204) or args.seed not in config['seeds']:
            raise ValueError('Distilled stage requires one of the two frozen seeds')
        source_path = (ROOT / config['source_config']).resolve()
        source = read(source_path)
        if (source['arms'].keys() != config['arms'].keys()
                or (ROOT / source['output']).resolve() != output
                or any(source['arms'][arm]['physical_gpu'] != config['arms'][arm]['physical_gpu'] for arm in ARMS)):
            raise ValueError('Distilled/source arm or output identity differs')
    if not args.preflight and os.environ.get('CUDA_VISIBLE_DEVICES') != str(config['arms'][args.model]['physical_gpu']):
        raise ValueError('Expose only the configured physical GPU for this arm')
    if args.positions is not None:
        values = [int(value) for value in args.positions.split(',')]
        if not values or len(set(values)) != len(values) or any(not 1 <= value <= 2294 for value in values):
            raise ValueError('Positions must be unique full-selection positions')
    return config_path, config, output, source_path


def load_backend(stage):
    if stage == 'distilled' and any(name == 'bug_localization' or name.startswith('bug_localization.') for name in sys.modules):
        raise RuntimeError('Start distilled stage in a fresh process before importing live bug_localization')
    path = BACKENDS[stage]
    spec = importlib.util.spec_from_file_location('additional_b_unchanged_' + stage, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind_entrypoint(output, arm, stage, config_path, source_path):
    value = {
        'stage': stage, 'arm': arm,
        'implementation_sha256': {
            str(Path(__file__).relative_to(ROOT)): sha(__file__),
            str(BACKENDS[stage].relative_to(ROOT)): sha(BACKENDS[stage]),
        },
        'config_file': str(config_path.relative_to(ROOT)), 'config_sha256': sha(config_path),
        'source_config_file': str(source_path.relative_to(ROOT)), 'source_config_sha256': sha(source_path),
        'execution_policy': 'Direct unchanged backend call; each stage runs in a fresh process; no scorer or generation monkeypatching',
    }
    path = output / arm / 'additional_entrypoint' / (stage + '.json')
    if path.exists() and read(path) != value:
        raise ValueError('Additional downstream entrypoint resume identity changed')
    save(path, value)
    return value


def run(args):
    config_path, config, output, source_path = validate_options(args)
    bind_entrypoint(output, args.model, args.stage, config_path, source_path)
    backend = load_backend(args.stage)
    try:
        if args.stage == 'distilled':
            return backend.run(config_path, output, args.model, args.seed, args.positions, args.preflight)
        if args.preflight:
            _, protocol, selection, rows, _ = backend.context(config_path, output, args.model)
            positions = backend.positions_from_argument(args.positions, len(selection['samples']))
            for position in positions:
                sample = selection['samples'][position - 1]
                backend.validate_generation(output / args.model, sample, rows[sample['dataset_row']])
            return {'status': 'preflight_passed', 'arm': args.model, 'selected_samples': len(positions),
                    'positions': positions, 'selection_sha256': protocol['selection_sha256'], 'model_loaded': False}
        return backend.run_retrieve(config_path, output, args.model, args.positions)
    except BaseException as error:
        save(output / args.model / 'additional_entrypoint' / (args.stage + '_interruption.json'),
             {'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
              'state': 'pending; no synthetic failure written'})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(CONFIGS), required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--model', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--positions')
    parser.add_argument('--preflight', action='store_true')
    print(json.dumps(run(parser.parse_args()), ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
