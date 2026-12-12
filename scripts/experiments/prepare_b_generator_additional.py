"""Freeze the two additional B-generator arms without altering the original run."""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.b_generator_swap import load_selection


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError('Frozen additional input changed: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    config_path = ROOT / 'configs/experiments/b_generator_swap_additional_20261205.json'
    extension_path = ROOT / 'configs/experiments/b_generator_swap_additional_distilled_20261205.json'
    config, extension = read(config_path), read(extension_path)
    root, original = ROOT / config['output'], ROOT / config['reference_root']
    selection = read(original / 'selection.json')
    if selection != read(ROOT / config['reference_recall'] / 'selection.json'):
        raise ValueError('Original selections differ')
    freeze(root / 'selection.json', selection)
    _, reports = load_selection(ROOT, config)
    assert len(reports) == 2294
    freeze(root / 'smoke_selection.json', read(original / 'smoke_selection.json'))
    freeze(root / 'primary_protocol.json', {
        'schema_version': 1, 'created_on': '2026-12-05',
        'study': 'Two additional B generation models, same full SWE and frozen C',
        'models': {a: v['model_path'] for a, v in config['arms'].items()},
        'reference': 'Original Qwen3-8B from the same audited historical generation and frozen C predictions',
        'parent_experiment': config['reference_root'],
        'selection_sha256': selection['selection_sha256'],
        'source_config_sha256': sha(config_path), 'extension_config_sha256': sha(extension_path),
        'baseline_definition_sha256': extension['baseline_definition_sha256'],
        'bundle_manifest_sha256': extension['manifest_sha256'],
        'scope': 'Run 2294 reports per new model; primary frozen test1294; train600/validation400/all2294 descriptive',
        'generation': 'Identical report-only PROMPT_DIRECT, native template, BF16 greedy, 16384 input / 1024 output; no repair/retry tuning',
        'gemma_placement': 'Full original BF16 Unified checkpoint in text-only use, fixed 24 transformer layers per GPU; no quantization or CPU/disk offload',
        'qwen_control': 'General Qwen2.5-7B-Instruct versus prior same-family Coder-7B; does not isolate a single training factor',
        'capacity_limit': 'Gemma is 12B and multimodal-capable; family comparison is also affected by capacity/training differences',
        'C': {'variants': extension['variants'], 'seeds': extension['seeds'], 'primary': 'full_distilled', 'retraining': False},
        'failure_policy': extension['reporting_policy'],
        'smoke_positions': [1, 1163, 1374],
        'original_files': 'Original run protocols, scientific code and artifacts remain frozen; additional entrypoints recorded separately',
    })
    freeze(root / 'experiment_plan.json', {
        'primary_protocol_sha256': sha(root / 'primary_protocol.json'),
        'scope': 'Full SWE2294; additional Gemma4-12B and general Qwen2.5-7B B generators; identical A, embedding and frozen C with paired seeds',
        'primary_protocol': 'primary_protocol.json', 'config': config,
        'execution': ['generate', 'retrieve', 'distilled_seed20261203', 'distilled_seed20261204', 'evaluate'],
    })
    print(json.dumps({'output': str(root), 'samples': len(reports), 'smoke': [1, 1163, 1374]}))
