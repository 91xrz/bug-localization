"""Audit additional native B generators using unchanged retrieval/C evaluators.

The additional configuration is validated directly. No old model names or
paths are substituted into it, and historical files are never modified.
"""
import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/analysis'), str(ROOT / 'src')]
import evaluate_b_generator_swap as raw
import evaluate_b_generator_distilled as distilled
import evaluate_b_generator_retrieval as retrieval
from bug_localization.b_generator_swap import load_selection, generation_settings

ARMS = {'gemma4_12b': 'gemma4_unified', 'qwen25_7b': 'qwen2'}
NEW_OUTPUT = 'results/b_generator_swap/20261205_additional_v1'
OLD_OUTPUT = 'results/b_generator_swap/20261204_v1'
GENERATION_FILES = {'src/bug_localization/b_generator_additional.py',
                    'scripts/experiments/run_b_generator_additional_generate.py'}
DOWNSTREAM_WRAPPER = 'scripts/experiments/run_b_generator_additional_downstream.py'
BACKENDS = {'retrieve': 'scripts/experiments/run_b_generator_retrieval.py',
            'distilled': 'scripts/experiments/run_b_generator_distilled.py'}
read, require, checked, save, sha = raw.read, raw.require, raw.checked, raw.save, raw.sha256_file


def validate_source_config(config):
    require(set(config['arms']) == set(ARMS), 'Expected exactly the two additional generator arms')
    require((config['dataset'], config['split'], config['expected_samples']) == ('swe_bench_formatted', 'test', 2294),
            'Expected the unchanged SWE2294 dataset')
    require(tuple(config[k] for k in ('alpha', 'anchor_weight', 'packet_weight', 'prior_weight', 'head')) ==
            (.5, .5, .25, 4., 10), 'Frozen retrieval/fusion coefficients changed')
    generation_settings(config)
    require((ROOT / config['output']).resolve() == (ROOT / NEW_OUTPUT).resolve(), 'Additional output is not isolated')
    require(config['selection'] == config['selection_manifest'], 'Generation/retrieval selections differ')


def context(config_path, output=None):
    from datasets import load_from_disk
    config_path = (ROOT / config_path).resolve()
    config = read(config_path)
    source_path = (ROOT / config['source_config']).resolve()
    source_config = read(source_path)
    validate_source_config(source_config)
    require(config['seeds'] == list(distilled.SEEDS) and config['variants'] == list(distilled.VARIANTS)
            and config['default_variant'] == 'full_distilled' and config['primary_partition'] == 'test', 'Frozen C experiment changed')
    definition = checked(ROOT / config['baseline_definition'], config['baseline_definition_sha256'])
    require(all(definition[key] == config[key] for key in ('bundle', 'manifest_sha256', 'inference_sha256', 'seeds', 'split_counts')),
            'Additional C configuration differs from registered baseline')
    selection, _ = load_selection(ROOT, source_config)
    require(selection == read(ROOT / source_config['reference_recall'] / 'selection.json'), 'Reference and additional full cohorts differ')
    require(config['selection'] == source_config['selection'] and config['output'] == source_config['output']
            and set(config['arms']) == set(ARMS), 'Additional generation/downstream identity differs')
    require(config['reference_root'] == source_config['reference_root'] == OLD_OUTPUT,
            'Additional comparison reference round changed')
    require(len(selection['development_rows']) == len(set(selection['development_rows'])) == 500
            and set(selection['development_rows']) <= set(range(2294)), 'Original development500 identity changed')
    destination = (ROOT / (output if output is not None else config['output'])).resolve()
    require(destination == (ROOT / NEW_OUTPUT).resolve(), 'Cannot write additional audit into another round')
    data = load_from_disk(str(ROOT / 'datasets' / source_config['dataset']))[source_config['split']]
    bundle = distilled.Bundle(config)
    inference = bundle.load('inference.json')
    require(bundle.hashes['inference.json'] == config['inference_sha256'], 'Registered frozen inference changed')
    distilled.validate_config(inference)
    selected = bundle.load('models/selected.json')
    for stage in ('max', 'joint'):
        for seed in distilled.SEEDS:
            model = selected[stage][str(seed)]
            require(model['seed'] == seed and model['learning_rate'] == 5e-5
                    and model['epoch'] == (3 if stage == 'max' else 2), 'Distilled checkpoint selection changed')
            name = model['adapter_path'] + '/adapter.safetensors'
            require(bundle.manifest[name]['sha256'] == model['adapter_sha256'], 'Registered adapter hash differs')
            bundle.verify(name)
    splits = {name: bundle.load(f'splits/{name}.json') for name in ('train', 'validation', 'test')}
    distilled.validate_splits(splits, config['split_counts'])
    rows = {r['position']: r for values in splits.values() for r in values}
    for sample in selection['samples']:
        row = rows[sample['position']]
        raw.assert_identity(row, sample)
        require(row['status'] in ('ok', 'failed') and row['gold'] == ast.literal_eval(data[sample['dataset_row']]['updated_files']),
                'Frozen split gold/status differs from original dataset')
    index = bundle.load('predictions/index.json')
    expected = {(v, s, split) for v in distilled.VARIANTS for s in ([None] if v == 'original_0p6b' else distilled.SEEDS)
                for split in splits}
    require(len(index) == len(expected) and {(r['variant'], r['seed'], r['split']) for r in index} == expected
            and sum(r['reports'] for r in index) == 11470, 'Frozen reference prediction inventory changed')
    return {'config': config, 'config_path': config_path, 'source_config': source_config, 'source_path': source_path,
            'selection': selection, 'data': data, 'bundle': bundle, 'inference': inference, 'selected_models': selected,
            'splits': splits, 'rows': rows, 'index': {(r['variant'], r['seed'], r['split']): r for r in index}, 'output': destination}


def verify_inventory(inventory, required, project=ROOT):
    require(isinstance(inventory, dict) and set(required) <= inventory.keys(), 'Additional implementation hashes are missing')
    for name, checksum in inventory.items():
        require(sha(project / name) == checksum, 'Additional implementation changed: ' + name)


def verify_generation_identity(folder, source_config):
    path = folder / 'generation_identity.json'
    if not path.exists():
        require(not any((folder / 'generation').glob('*.json')), 'Generation records exist without model identity')
        return None
    identity = read(path)
    arm = folder.name
    require(identity['arm'] == arm and identity['model_type'] == ARMS[arm]
            and identity['model_path'] == source_config['arms'][arm]['model_path'], 'Additional native model identity changed')
    require(identity['generation_settings'] == raw.SETTINGS and identity['prompt'] == raw.PROMPT_DIRECT,
            'Additional prompt or generation budget changed')
    verify_inventory(identity['implementation_sha256'], GENERATION_FILES)
    from transformers import AutoConfig
    from bug_localization.b_generator_additional import model_loading, PROTOCOL, ACCELERATE_VERSION, ACCELERATE_DIRECTORY
    config = AutoConfig.from_pretrained(ROOT / identity['model_path'], local_files_only=True, trust_remote_code=False)
    require(identity['protocol'] == PROTOCOL and config.model_type == identity['model_type']
            and identity['arm_config'] == source_config['arms'][arm]
            and identity['model_loading'] == model_loading(source_config, arm, config),
            'Additional native model loading/device declaration changed')
    require(identity['dependencies']['accelerate'] == ACCELERATE_VERSION
            and identity['isolated_accelerate_directory'] == source_config['isolated_accelerate'] == ACCELERATE_DIRECTORY,
            'Additional isolated generation runtime changed')
    return identity


def verify_actual_loading(record, identity):
    if record.get('error_type') == 'InputTooLong':
        require(record['status'] == 'failed' and not record['output_token_ids'], 'Overlength input executed generation')
        return
    planned, actual = identity['model_loading'], record['model_loading']
    require(actual['model_class'] == planned['model_class'] and actual['dtype'] == 'torch.bfloat16'
            and {k: str(v) for k, v in actual['device_map'].items()} == {k: str(v) for k, v in planned['device_map'].items()}
            and len(actual['gpu_names']) == len(planned['generation_devices']), 'Actual native loading differs from frozen configuration')
    info = actual['loading_info']
    require(set(info.get('missing_keys', [])) <= {'lm_head.weight'}
            and all(not info.get(key) for key in ('unexpected_keys', 'mismatched_keys', 'error_msgs')),
            'Incomplete native checkpoint loading cannot be accepted')


def verify_entrypoint(ctx, arm, stage):
    folder = ctx['output'] / arm
    path = folder / 'additional_entrypoint' / f'{stage}.json'
    has_outputs = ((folder / 'downstream_protocol.json').exists() if stage == 'retrieve'
                   else any((folder / 'distilled').glob('seed*/protocol.json')))
    if not path.exists():
        require(not has_outputs, 'Additional downstream outputs lack their entrypoint provenance')
        return None
    value = read(path)
    config_path = ctx['source_path'] if stage == 'retrieve' else ctx['config_path']
    require(value['stage'] == stage and value['arm'] == arm
            and (ROOT / value['config_file']).resolve() == config_path
            and value['config_sha256'] == sha(config_path)
            and (ROOT / value['source_config_file']).resolve() == ctx['source_path']
            and value['source_config_sha256'] == sha(ctx['source_path']), 'Additional entrypoint/config binding changed')
    verify_inventory(value['implementation_sha256'], {DOWNSTREAM_WRAPPER, BACKENDS[stage]})
    require(set(value['implementation_sha256']) == {DOWNSTREAM_WRAPPER, BACKENDS[stage]}, 'Unexpected additional backend implementation')
    return {'path': str(path), 'sha256': sha(path)}


def verify_additional_provenance(ctx, positions=None):
    records = {}
    for arm in ARMS:
        identity = verify_generation_identity(ctx['output'] / arm, ctx['source_config'])
        require(identity is None or identity['selection_sha256'] == ctx['selection']['selection_sha256'], 'Generator selection changed')
        for sample in raw.requested_samples(ctx['selection'], positions):
            path = ctx['output'] / arm / 'generation' / f"{sample['position']:04d}.json"
            if path.exists():
                value = checked(path)
                require(identity is not None and value['sample'] == sample
                        and value['identity_sha256'] == raw.digest(identity), 'Additional generation identity binding changed')
                verify_actual_loading(value, identity)
        records[arm] = {'generation_identity_sha256': raw.digest(identity) if identity else None,
                        'entrypoints': {stage: verify_entrypoint(ctx, arm, stage) for stage in BACKENDS}}
    return records


def prepare_reference(ctx, positions):
    # The reference importer accepts an explicitly supplied, already validated
    # configuration. Its old-arm-only CLI loader is deliberately not used.
    old_proof = ROOT / OLD_OUTPUT / 'reference/model_verification.json'
    new_proof = ctx['output'] / 'reference/model_verification.json'
    if old_proof.exists() and not new_proof.exists():
        proof = checked(old_proof)
        save(new_proof, proof)
        save(ctx['output'] / 'reference/model_verification_origin.json',
             {'source': str(old_proof.resolve()), 'source_sha256': sha(old_proof),
              'policy': 'Original proof reused only after identity and inode/size/mtime/ctime validation by verify_model'})
    original = raw.prepare_reference(ctx['source_config'], ctx['selection'], ctx['data'], positions)
    complete = distilled.prepare_reference(ctx, positions)
    return {'status': 'completed' if original['pending_samples'] == complete['pending_samples'] == 0 else 'partial',
            'selection_sha256': ctx['selection']['selection_sha256'], 'raw_reference': original, 'distilled_reference': complete}


def reference_signature(ctx, positions, other_root=None):
    values = []
    overlap = 0
    for sample in raw.requested_samples(ctx['selection'], positions):
        pos = sample['position']
        raw_path = ctx['output'] / 'reference/cases' / f'{pos:04d}.json'
        c_path = ctx['output'] / 'reference_distilled/cases' / f'{pos:04d}.json'
        if not raw_path.exists() or not c_path.exists():
            continue
        r, c = checked(raw_path), checked(c_path)
        value = {'sample': sample, 'status': r['status'], 'gold': r['gold'],
                 'retrieval': {s: r['rankings'][s] for s in retrieval.STAGES},
                 'C': {v: {s: {'orders': z['orders'], 'metrics': z['metrics']} for s, z in seeds.items()}
                       for v, seeds in c['variants'].items()}}
        values.append(value)
        if other_root is not None:
            p = other_root / 'reference/cases' / f'{pos:04d}.json'
            q = other_root / 'reference_distilled/cases' / f'{pos:04d}.json'
            if p.exists() and q.exists():
                old_r, old_c = checked(p), checked(q)
                raw.assert_identity(old_r, sample)
                raw.assert_identity(old_c, sample)
                require(old_r['status'] == value['status'] and old_r['gold'] == value['gold']
                        and {s: old_r['rankings'][s] for s in retrieval.STAGES} == value['retrieval']
                        and {v: {s: {'orders': z['orders'], 'metrics': z['metrics']} for s, z in seeds.items()}
                             for v, seeds in old_c['variants'].items()} == value['C'], 'Cross-round Qwen reference predictions differ')
                overlap += 1
    return {'positions': [v['sample']['position'] for v in values], 'prediction_sha256': raw.digest(values),
            'reference_model': ctx['source_config']['reference_model'], 'selection_sha256': ctx['selection']['selection_sha256'],
            'bundle_manifest_sha256': ctx['config']['manifest_sha256'], 'previous_round_verified_overlap': overlap,
            'comparison_policy': 'Compare all five generators by identical positions and same Qwen reference; use common successes, not unmatched aggregates'}


def evaluate(ctx, positions, stage='all'):
    provenance = verify_additional_provenance(ctx, positions)
    signature = reference_signature(ctx, positions, ROOT / OLD_OUTPUT)
    reports = {}
    for label, module in [('retrieval', retrieval), ('distilled', distilled)]:
        if stage not in ('all', label):
            continue
        result = module.evaluate(ctx, positions)
        result.update(additional_audit_sha256=sha(Path(__file__)), additional_provenance=provenance,
                      reference_compatibility=signature)
        folder = 'evaluation_' + label + ('_smoke' if positions else '')
        save(ctx['output'] / folder / 'comparison.json', result)
        reports[label] = {'status': result['status'], 'is_final': result['is_final'], 'path': folder + '/comparison.json'}
    complete = all(value['status'] == 'completed' for value in reports.values())
    report = {'status': 'completed' if complete else 'partial', 'is_final': complete and positions is None,
              'scope': 'smoke' if positions else 'full', 'stage': stage,
              'selected_samples': len(raw.requested_samples(ctx['selection'], positions)),
              'selection_sha256': ctx['selection']['selection_sha256'], 'seeds': list(distilled.SEEDS),
              'arms': list(ARMS), 'primary_partition': 'test1294', 'reports': reports,
              'reference_compatibility': signature, 'implementation_sha256': sha(Path(__file__)),
              'updated_at': datetime.now(timezone.utc).isoformat()}
    save(ctx['output'] / ('evaluation_additional_smoke' if positions else 'evaluation_additional') / 'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_additional_distilled_20261205.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--positions', help='Comma-separated original full positions, or smoke')
    parser.add_argument('--stage', choices=('all', 'retrieval', 'distilled'), default='all')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-reference', action='store_true')
    action.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    ctx = context(args.config, args.output)
    positions = ([r['position'] for r in read(ctx['output'] / 'smoke_selection.json')['samples']] if args.positions == 'smoke'
                 else [int(p) for p in args.positions.split(',')] if args.positions else None)
    result = prepare_reference(ctx, positions) if args.prepare_reference else evaluate(ctx, positions, args.stage)
    print(json.dumps({k: result[k] for k in ('status', 'scope', 'is_final', 'selected_samples') if k in result}), flush=True)
