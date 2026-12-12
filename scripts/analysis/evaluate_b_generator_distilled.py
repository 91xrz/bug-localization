"""Audit generator substitutions under the registered two-seed distilled C.

The frozen bundle and historical raw results are read-only. Failed executions
are excluded, valid misses retained, and seed means never select a best seed.
"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/analysis'), str(ROOT / 'scripts/experiments'), str(ROOT / 'src')]
import evaluate_b_generator_swap as raw
from analyze_max_margin_full import audit_case as audit_max, digest, packet_digests, validate_splits
from evaluate_joint_margin_distillation import audit_case as audit_joint
from run_frozen_distilled_baseline import canonical_packets, validate_input, validate_config, packet_digest, bundle_path

read, require, save, checked = raw.read, raw.require, raw.save, raw.checked
sha = raw.sha256_file
SEEDS = (20261203, 20261204)
VARIANTS = ('original_0p6b', 'max_only', 'full_distilled')
STAGES = ('Max', 'C')
METRICS = raw.METRICS


class Bundle:
    def __init__(self, config):
        self.root = ROOT / config['bundle']
        require(sha(self.root / 'manifest.json') == config['manifest_sha256'], 'Registered bundle manifest changed')
        self.manifest = read(self.root / 'manifest.json')['files']
        self.hashes = {}

    def load(self, name):
        path = bundle_path(self.root, name)
        entry = self.manifest[name]
        require(path.stat().st_size == entry['size'] and sha(path) == entry['sha256'], 'Frozen bundle file changed: ' + name)
        self.hashes[name] = entry['sha256']
        return read(path)

    def verify(self, name):
        path = bundle_path(self.root, name)
        require(sha(path) == self.manifest[name]['sha256'], 'Frozen model/adapter changed: ' + name)
        self.hashes[name] = self.manifest[name]['sha256']


def context(config_path, output=None):
    config = read(config_path)
    require(config['seeds'] == list(SEEDS) and config['variants'] == list(VARIANTS)
            and config['default_variant'] == 'full_distilled' and config['primary_partition'] == 'test', 'Frozen variant/seed policy changed')
    definition = checked(ROOT / config['baseline_definition'], config['baseline_definition_sha256'])
    require(all(definition[key] == config[key] for key in ('bundle', 'manifest_sha256', 'inference_sha256', 'seeds', 'split_counts')),
            'Extension differs from registered baseline')
    source_config, selection, data = raw.load_context(ROOT / config['source_config'])
    require(config['selection'] == source_config['selection'] and config['output'] == source_config['output']
            and set(config['arms']) == set(source_config['arms']), 'Generator experiment identity changed')
    bundle = Bundle(config)
    inference = bundle.load('inference.json')
    require(bundle.hashes['inference.json'] == config['inference_sha256'], 'Frozen inference contract changed')
    validate_config(inference)
    selected = bundle.load('models/selected.json')
    for stage in ('max', 'joint'):
        for seed in SEEDS:
            model = selected[stage][str(seed)]
            require(model['seed'] == seed and model['learning_rate'] == 5e-5
                    and model['epoch'] == (3 if stage == 'max' else 2), 'Selected checkpoint changed')
            name = model['adapter_path'] + '/adapter.safetensors'
            require(bundle.manifest[name]['sha256'] == model['adapter_sha256'], 'Registered adapter identity differs')
            bundle.verify(name)
    splits = {name: bundle.load('splits/' + name + '.json') for name in ('train', 'validation', 'test')}
    validate_splits(splits, config['split_counts'])
    rows = {r['position']: r for values in splits.values() for r in values}
    for sample in selection['samples']:
        row = rows[sample['position']]
        raw.assert_identity(row, sample)
        require(row['status'] in ('ok', 'failed') and row['gold'] == ast.literal_eval(data[sample['dataset_row']]['updated_files']),
                'Frozen split gold/status differs from original dataset')
    index = bundle.load('predictions/index.json')
    expected = {(variant, seed, split) for variant in VARIANTS
                for seed in ([None] if variant == 'original_0p6b' else SEEDS) for split in splits}
    require(len(index) == len(expected) and {(r['variant'], r['seed'], r['split']) for r in index} == expected
            and sum(r['reports'] for r in index) == 11470, 'Frozen prediction index incomplete')
    return {'config': config, 'source_config': source_config, 'selection': selection, 'data': data,
            'bundle': bundle, 'inference': inference, 'selected_models': selected, 'splits': splits, 'rows': rows,
            'index': {(r['variant'], r['seed'], r['split']): r for r in index},
            'output': (ROOT / (output if output is not None else config['output'])).resolve()}


def measured(orders, gold):
    require(set(orders) == set(STAGES), 'Expected Max and C rankings')
    return {stage: raw.independent_metrics(order, gold) for stage, order in orders.items()}


def outcome(sample, status, gold, orders, **extra):
    require(status in ('ok', 'failed'), 'Only terminal outcomes may enter denominator accounting')
    if status == 'failed':
        require(all(not order for order in orders.values()), 'Failed method retained rankings')
    return {**sample, 'status': status, 'gold': gold, 'orders': orders, 'metrics': measured(orders, gold), **extra}


def prepare_reference(ctx, positions):
    bundle, config = ctx['bundle'], ctx['config']
    root, selection = ctx['output'], ctx['selection']
    provenance = {split: bundle.load(f'provenance/max/data/{split}.json') for split in ctx['splits']}
    joint_rows = {(seed, split): bundle.load(f'provenance/joint/data/seed{seed}/{split}.json')
                  for seed in SEEDS for split in ctx['splits']}
    maximum_rows = {r['position']: r for rows in provenance.values() for r in rows}
    joints = {(seed, r['position']): r for (seed, _), rows in joint_rows.items() for r in rows}
    manifests = {}
    for key, entry in ctx['index'].items():
        variant, seed, split = key
        manifest = bundle.load(entry['directory'] + '/manifest.json')
        rows = joint_rows[(seed, split)] if variant == 'full_distilled' else provenance[split]
        require(entry['reports'] == len(rows) and manifest['rows_sha256'] == digest(rows)
                and manifest['student_sha256'] == entry['student_sha256'], 'Frozen prediction model/report inventory changed')
        if variant == 'full_distilled':
            selected = ctx['selected_models']['joint'][str(seed)]
            require(manifest['seed'] == seed and manifest['student_sha256'] == selected['joint_student_sha256']
                    and manifest['fixed_max_student_sha256'] == selected['fixed_max_student_sha256'], 'Reference mixed distilled seeds')
        if variant == 'max_only':
            require(manifest['student_sha256'] == ctx['selected_models']['joint'][str(seed)]['fixed_max_student_sha256'],
                    'Reference Max checkpoint changed')
        manifests[key] = manifest
    reference = root / 'reference_distilled'
    protocol = {'config': config, 'selection_sha256': selection['selection_sha256'],
                'bundle_manifest_sha256': config['manifest_sha256'], 'inference_sha256': config['inference_sha256'],
                'source': 'Registered frozen bundle predictions, inputs, priors, split and original training provenance',
                'failure_policy': 'Preserve original failures; exclude from denominators',
                'seed_policy': config['seed_policy'], 'raw_reference_protocol_sha256': sha(root / 'reference/protocol.json')}
    if (reference / 'protocol.json').exists():
        require(checked(reference / 'protocol.json') == protocol, 'Distilled reference import protocol changed')
    else:
        save(reference / 'protocol.json', protocol)
    requested = raw.requested_samples(selection, positions)
    for sample in requested:
        pos = sample['position']
        row = ctx['rows'][pos]
        old = checked(root / 'reference/cases' / f'{pos:04d}.json')
        raw.assert_identity(old, sample)
        require(old['status'] == row['status'] and old['gold'] == row['gold'], 'Original Qwen generation outcome differs from bundle')
        inp = bundle.load(row['input_file'])
        prior = bundle.load(row['prior_file'])
        require(bundle.hashes[row['input_file']] == row['input_sha256']
                and bundle.hashes[row['prior_file']] == row['prior_sha256'], 'Frozen split input/prior binding changed')
        packets = validate_input(inp, prior)
        require(inp['new_order'] == old['rankings']['AB'], 'Frozen Qwen distilled input changed AB candidates')
        packets_by_path = {p['file_path']: p for p in packets}
        output = {**sample, 'status': row['status'], 'gold': row['gold'], 'split': row['split'], 'variants': {},
                  'reference_protocol_sha256': sha(reference / 'protocol.json'),
                  'qwen_generation_reference_sha256': sha(root / 'reference/cases' / f'{pos:04d}.json'),
                  'input_sha256': row['input_sha256'], 'prior_sha256': row['prior_sha256']}
        cases = {}
        for variant in VARIANTS:
            output['variants'][variant] = {}
            for seed in ([None] if variant == 'original_0p6b' else SEEDS):
                key = (variant, seed, row['split'])
                entry, manifest = ctx['index'][key], manifests[key]
                name = entry['directory'] + f'/cases/{pos:04d}.json'
                case = bundle.load(name)
                source_row = joints[(seed, pos)] if variant == 'full_distilled' else maximum_rows[pos]
                require(source_row['prior'] == prior and source_row['input_sha256'] == row['input_sha256'], 'Frozen provenance input changed')
                if variant == 'full_distilled':
                    audit_joint(case, source_row, digest(manifest), packets_by_path, inp.get('query', ''))
                    maximum = cases[('max_only', seed)]
                    require(case['orders']['Max'] == maximum['orders']['Max'] and case['max_scores'] == maximum['max_scores'],
                            'Full distilled reference crossed Max seeds')
                else:
                    audit_max(case, source_row, inp, digest(manifest), packet_digests(inp) if row['status'] == 'ok' else {})
                cases[(variant, seed)] = case
                output['variants'][variant][str(seed) if seed is not None else 'independent'] = outcome(
                    sample, row['status'], row['gold'], case['orders'], seed=seed, variant=variant,
                    error=old.get('error') or old.get('generation_audit', {}).get('original_failure'),
                    source_file=name, source_sha256=bundle.hashes[name], student_sha256=entry['student_sha256'])
        current = output['variants']['original_0p6b']['independent']
        output['historical_raw_difference'] = {
            'Max_ranking_changed': current['orders']['Max'] != old['rankings']['Max'],
            'C_ranking_changed': current['orders']['C'] != old['rankings']['ABC'],
            'C_MAP10_delta': current['metrics']['C']['MAP@10'] - old['metrics_by_method']['ABC']['MAP@10'],
            'note': 'Frozen original0.6B re-evaluation and historical raw cache remain separate numerical references'}
        target = reference / 'cases' / f'{pos:04d}.json'
        if target.exists():
            require(checked(target) == output, 'Reimported distilled reference changed')
        else:
            save(target, output)
        print(f'Distilled reference {pos}/2294: {row["status"]}', flush=True)
    imported = [checked(reference / 'cases' / f"{r['position']:04d}.json") for r in selection['samples']
                if (reference / 'cases' / f"{r['position']:04d}.json").exists()]
    summary = {'status': 'completed' if len(imported) == 2294 else 'partial', 'selected_samples': 2294,
               'attempted_samples': len(imported), 'pending_samples': 2294 - len(imported),
               'successful_samples': sum(r['status'] == 'ok' for r in imported),
               'excluded_failed_samples': sum(r['status'] == 'failed' for r in imported),
               'selection_sha256': selection['selection_sha256'], 'bundle_manifest_sha256': config['manifest_sha256'],
               'historical_raw_ranking_differences': {stage: sum(r['historical_raw_difference'][stage + '_ranking_changed']
                    for r in imported) for stage in STAGES}}
    save(reference / 'summary.json', summary)
    save(reference / 'verified_sources.json', bundle.hashes)
    return summary


def audit_scores(value, inp, prior, gold, seed, variant, ctx):
    expected_seed = None if variant == 'original_0p6b' else seed
    require(value['seed'] == expected_seed and value['variant'] == variant and value['status'] == inp['status']
            and value['bundle_manifest_sha256'] == ctx['config']['manifest_sha256'], 'Distilled seed/model/status changed')
    require(value['input_content_sha256'] == digest(inp) and value['prior_content_sha256'] == digest(prior)
            and value['prior'] == prior, 'Distilled model input/prior binding changed')
    expected_adapters = {'max': None if variant == 'original_0p6b' else ctx['selected_models']['max'][str(seed)]['adapter_sha256'],
                         'joint': ctx['selected_models']['joint'][str(seed)]['adapter_sha256'] if variant == 'full_distilled' else None}
    require(value['adapter_sha256'] == expected_adapters, 'Max/joint adapters are not the same frozen seed')
    expected_base = ctx['bundle'].load(f'models/max/seed{seed}/adapter_config.json')['base_files_sha256']
    require(value['model_files_sha256'] == expected_base, 'Frozen distilled base model changed')
    packets = validate_input(inp, prior)
    if inp['status'] == 'failed':
        require(not value['chunk_scores'] and not value['max_scores'] and not value['joint_scores'], 'Failed distilled case has model scores')
        require(value['orders'] == {'Max': [], 'C': []}, 'Failed distilled case retained predictions')
        return measured(value['orders'], gold)
    documents = {d['chunk_id']: d for d in inp['documents']}
    chunks = {v['chunk_id']: v for v in value['chunk_scores']}
    require(len(chunks) == len(value['chunk_scores']) and chunks.keys() == documents.keys(), 'Distilled chunk score inventory differs')
    maximum = {}
    for cid, score in chunks.items():
        path = documents[cid]['file_path']
        require(score['file_path'] == path and math.isfinite(score['score']) and 0 < score['input_tokens'] <= 1536,
                'Invalid Max chunk or token budget')
        maximum[path] = max(maximum.get(path, -math.inf), score['score'])
    order = sorted(inp['new_order'], key=lambda path: -maximum[path])
    require(value['max_scores'] == maximum and value['orders']['Max'] == order, 'Distilled Max scores/stable ranking differ')
    head = order[:10]
    joint = {v['file_path']: v for v in value['joint_scores']}
    require(len(joint) == len(value['joint_scores']) and set(joint) == set(head), 'Joint scored a different Max head')
    lookup = {p['file_path']: p for p in packets}
    for path, score in joint.items():
        require(math.isfinite(score['score']) and 0 < score['input_tokens'] <= 4096
                and score['packet_sha256'] == packet_digest(inp['query'], lookup[path]), 'Joint token budget/packet binding changed')
        if variant == 'full_distilled':
            require(score['scoring_mode'] == 'fresh_joint' and score['source'] == 'fresh_distilled_0.6B',
                    'Distilled joint must perform fresh student inference')
    if variant == 'full_distilled':
        require(value['joint_counts'] == {'reused': 0, 'fresh': len(head)}, 'Distilled joint reused old scores')
    fused = sorted(head, key=lambda path: -(.75 * maximum[path] + .25 * joint[path]['score'] + 4 * prior[path])) + order[10:]
    require(value['orders']['C'] == fused, 'Distilled raw formula, tie order or top10 boundary changed')
    return measured(value['orders'], gold)


def means(rows, stage):
    return {metric: sum(r['metrics'][stage][metric] for r in rows) / len(rows) for metric in METRICS} if rows else None


def summarize(records, expected):
    positions = {r['position'] for r in expected}
    require(len(records) == len({r['position'] for r in records})
            and all(r['status'] in ('ok', 'failed') for r in records)
            and {r['position'] for r in records} <= positions, 'Duplicate, unexpected or pending outcomes cannot count as completed')
    good, failed = ([r for r in records if r['status'] == state] for state in ('ok', 'failed'))
    pending = len(expected) - len(records)
    return {'status': 'partial' if pending else 'completed', 'selected_samples': len(expected),
            'attempted_samples': len(records), 'successful_samples': len(good), 'excluded_failed_samples': len(failed),
            'pending_samples': pending, 'denominator': len(good), 'metrics': {s: means(good, s) for s in STAGES},
            'successful_positions': sorted(r['position'] for r in good),
            'excluded_failures': [{k: r.get(k) for k in (*raw.IDENTITY, 'error')} for r in failed],
            'failure_reasons': dict(Counter(r.get('error') or 'Original generator failure' for r in failed))}


def paired(left, right, restrict=None):
    a, b = ({r['position']: r for r in rows if r['status'] == 'ok'} for rows in (left, right))
    selected = sorted(a.keys() & b.keys() & (set(restrict) if restrict is not None else a.keys()))
    result = {'denominator': len(selected), 'positions': selected, 'methods': {}}
    for stage in STAGES:
        am, bm = means([a[p] for p in selected], stage), means([b[p] for p in selected], stage)
        differences = [a[p]['metrics'][stage]['MAP@10'] - b[p]['metrics'][stage]['MAP@10'] for p in selected]
        result['methods'][stage] = {'arm': am, 'reference': bm,
            'delta': {k: am[k] - bm[k] for k in METRICS} if selected else None,
            'AP_wins': sum(d > 1e-12 for d in differences), 'AP_ties': sum(abs(d) <= 1e-12 for d in differences),
            'AP_losses': sum(d < -1e-12 for d in differences)}
    return result


def metric_seed_mean(summaries):
    require(set(summaries) == {str(seed) for seed in SEEDS}, 'Both prespecified seeds are required')
    return {'interpretation': 'Arithmetic mean of seed metrics; no ranking ensemble or best-seed selection',
            'complete': all(s['pending_samples'] == 0 for s in summaries.values()),
            'denominators_by_seed': {seed: s['denominator'] for seed, s in summaries.items()},
            'metrics': {stage: {m: sum(s['metrics'][stage][m] for s in summaries.values()) / 2 for m in METRICS}
                        if all(s['metrics'][stage] is not None for s in summaries.values()) else None for stage in STAGES}}


def pairing_seed_mean(pairings):
    require(set(pairings) == {str(seed) for seed in SEEDS}, 'Both paired seeds are required')
    return {'denominators_by_seed': {seed: p['denominator'] for seed, p in pairings.items()},
            'methods': {stage: {field: {m: sum(p['methods'][stage][field][m] for p in pairings.values()) / 2 for m in METRICS}
                if all(p['methods'][stage][field] is not None for p in pairings.values()) else None
                for field in ('arm', 'reference', 'delta')} for stage in STAGES}}


def expected_document_ids(prepared):
    if prepared['status'] != 'ok':
        return []
    a, b = prepared['a_ranking'], prepared['b_ranking']
    pool = [r['file_path'] for r in b[:40]]
    for value in a:
        if len(pool) >= 50:
            break
        if value['file_path'] not in pool:
            pool.append(value['file_path'])
    ranks = [{r['file_path']: r['rank'] for r in values} for values in (a, b)]
    old = sorted(pool, key=lambda p: (-(1 / (60 + ranks[0][p]) + 1 / (60 + ranks[1][p])), p))
    paths = list(dict.fromkeys(old + prepared['ab_order']))
    return list(dict.fromkeys(cid for path in paths if path in set(prepared['ab_order'])
                             for cid in prepared['chunk_ids'][path]))


def audit_protocol(ctx, folder, seed, context):
    path = folder / 'distilled' / f'seed{seed}' / 'protocol.json'
    value = read(path)
    require(value['config'] == ctx['config'] and value['arm'] == folder.name and value['seed'] == seed
            and value['selection_sha256'] == ctx['selection']['selection_sha256'], 'Distilled scientific protocol changed')
    require(context is not None and value['downstream_protocol_sha256'] == context['protocol_sha256']
            and value['generation_identity_sha256'] == raw.digest(context['identity']), 'Distilled upstream model/input identity changed')
    require(value['source_config_sha256'] == sha(ROOT / ctx['config']['source_config'])
            and value['definition_sha256'] == ctx['config']['baseline_definition_sha256']
            and value['runner_sha256'] == sha(ROOT / 'scripts/experiments/run_b_generator_distilled.py'), 'Distilled frozen source changed')
    entry = 'code/scripts/experiments/run_frozen_distilled_baseline.py'
    ctx['bundle'].verify(entry)
    require(value['frozen_entrypoint_sha256'] == ctx['bundle'].manifest[entry]['sha256']
            and value['bundle_verification']['status'] == 'passed'
            and value['bundle_verification']['manifest_sha256'] == ctx['config']['manifest_sha256'], 'Frozen scorer verification changed')
    return {'value': value, 'sha256': sha(path)}


def distilled_records(ctx, arm, samples, raw_context):
    folder = ctx['output'] / arm
    result = {variant: {str(seed): [] for seed in SEEDS} for variant in ('max_only', 'full_distilled')}
    result['original_0p6b'] = {'independent': []}
    protocols = {}
    for seed in SEEDS:
        path = folder / 'distilled' / f'seed{seed}' / 'protocol.json'
        if path.exists():
            protocols[seed] = audit_protocol(ctx, folder, seed, raw_context)
    for sample in samples:
        pos = sample['position']
        gold = ctx['rows'][pos]['gold']
        for seed in SEEDS:
            path = folder / 'distilled' / f'seed{seed}' / f'{pos:04d}.json'
            if not path.exists():
                continue
            row = checked(path)
            raw.assert_identity(row, sample)
            require(row['sample'] == sample and row['seed'] == seed and row['gold'] == gold
                    and row['status'] in ('ok', 'failed') and row['protocol_sha256'] == protocols[seed]['sha256'],
                    'Distilled result identity/seed/protocol changed')
            prepared = checked(folder / 'prepared' / f'{pos:04d}.json', row['prepared_sha256'])
            generation_path = folder / 'generation' / f'{pos:04d}.json'
            checked(generation_path, row['generation_sha256'])
            generation = raw.audit_new_generation(generation_path, sample, ctx['data'][sample['dataset_row']]['body'], raw_context)
            raw.verify_new_preparation(folder, prepared, generation, sample, gold, raw_context)
            require(row['status'] == prepared['status'] == generation['status'], 'Distillation introduced a synthetic failure')
            inp, prior = row['input'], row['prior']
            require(inp['status'] == row['status'] and inp['new_order'] == prepared['ab_order']
                    and {d['chunk_id']: d for d in inp['documents']} == {d['chunk_id']: d for d in prepared['documents']}
                    and len(inp['documents']) == len(prepared['documents']) and prior == prepared.get('prior', {}),
                    'Distillation changed new-B selected evidence/prior')
            if row['status'] == 'ok':
                require(inp['query'] == prepared['query'], 'Distillation changed original query')
            raw.assert_identity(inp, sample)
            require([d['chunk_id'] for d in inp['documents']] == expected_document_ids(prepared),
                    'Frozen source-case document batching order changed')
            require(set(row['variants']) == set(VARIANTS), 'Distilled variants incomplete')
            for variant, scored in row['variants'].items():
                values = audit_scores(scored, inp, prior, gold, seed, variant, ctx)
                if variant == 'original_0p6b' and seed != SEEDS[0]:
                    first_path = folder / 'distilled' / f'seed{SEEDS[0]}' / f'{pos:04d}.json'
                    first = checked(first_path)
                    require(first['variants'][variant] == scored and first['input'] == inp and first['prior'] == prior
                            and first['prepared_sha256'] == row['prepared_sha256'], 'Original control changed or was rescored across seeds')
                    require(row['original_reused_from'] == {'path': first_path.relative_to(folder).as_posix(), 'sha256': sha(first_path)},
                            'Original control reuse provenance changed')
                    continue
                result[variant][str(seed) if variant != 'original_0p6b' else 'independent'].append(outcome(sample, row['status'], gold, scored['orders'],
                    seed=seed, variant=variant, error=generation.get('generation_error'), source_sha256=sha(path)))
            maximum, full = (row['variants'][v] for v in ('max_only', 'full_distilled'))
            require(maximum['chunk_scores'] == full['chunk_scores'] and maximum['max_scores'] == full['max_scores']
                    and maximum['orders']['Max'] == full['orders']['Max'], 'Max-only and full changed same-seed Max inference')
    return result


def evaluate(ctx, positions):
    root, selection = ctx['output'], ctx['selection']
    samples = raw.requested_samples(selection, positions)
    arms = list(ctx['config']['arms'])
    models = {'qwen3_reference': {variant: {str(s) if s is not None else 'independent': []
        for s in ([None] if variant == 'original_0p6b' else SEEDS)} for variant in VARIANTS}}
    for sample in samples:
        path = root / 'reference_distilled/cases' / f"{sample['position']:04d}.json"
        if not path.exists():
            continue
        row = checked(path)
        raw.assert_identity(row, sample)
        require(row['reference_protocol_sha256'] == sha(root / 'reference_distilled/protocol.json')
                and row['gold'] == ctx['rows'][sample['position']]['gold'], 'Imported distilled reference changed')
        for variant in VARIANTS:
            for seed, record in row['variants'][variant].items():
                require(record['metrics'] == measured(record['orders'], row['gold']), 'Imported reference metrics changed')
                models['qwen3_reference'][variant][seed].append(record)
    for arm in arms:
        rc = raw.arm_context(root / arm, ctx['source_config'], selection)
        models[arm] = distilled_records(ctx, arm, samples, rc)
    cohorts = {'all2294': samples, **{name: [s for s in samples if ctx['rows'][s['position']]['split'] == split]
        for name, split in [('train600', 'train'), ('validation400', 'validation'), ('test1294', 'test')]}}
    report = {'status': 'partial', 'scope': 'smoke' if positions else 'full', 'is_final': False,
              'selected_samples': len(samples), 'requested_positions': [s['position'] for s in samples],
              'selection_sha256': selection['selection_sha256'], 'bundle_manifest_sha256': ctx['config']['manifest_sha256'],
              'primary_partition': 'test1294', 'primary_variant': 'full_distilled', 'seeds': list(SEEDS),
              'failure_policy': 'Exclude failures; retain valid misses; pending does not count as failure or completion',
              'partition_policy': 'Test1294 primary; train600/validation400/all2294 descriptive only',
              'seed_policy': ctx['config']['seed_policy'],
              'original_control_source': 'Qwen from frozen-bundle original0p6b re-evaluation; replacement arms from the same frozen three-variant pipeline. Historical Qwen raw cache is separate.',
              'cohorts': {}}
    for name, members in cohorts.items():
        allowed = {r['position'] for r in members}
        rows = {model: {v: {s: [r for r in values if r['position'] in allowed] for s, values in byseed.items()}
                       for v, byseed in variants.items()} for model, variants in models.items()}
        cohort = {'models': {}, 'paired_vs_qwen3': {}, 'common_success': {}}
        for model, variants in rows.items():
            cohort['models'][model] = {}
            for variant, byseed in variants.items():
                summaries = {s: summarize(values, members) for s, values in byseed.items()}
                cohort['models'][model][variant] = {'seeds': summaries}
                if variant != 'original_0p6b':
                    cohort['models'][model][variant]['seed_mean'] = metric_seed_mean(summaries)
        for variant in VARIANTS:
            seed_keys = ['independent'] if variant == 'original_0p6b' else [str(s) for s in SEEDS]
            sets = [{r['position'] for r in rows[model][variant][seed] if r['status'] == 'ok'}
                    for model in rows for seed in seed_keys]
            common = set.intersection(*sets)
            cohort['common_success'][variant] = {'denominator': len(common), 'positions': sorted(common), 'paired_vs_qwen3': {}}
            for arm in arms:
                pairs = {s: paired(rows[arm][variant][s], rows['qwen3_reference'][variant][s]) for s in seed_keys}
                common_pairs = {s: paired(rows[arm][variant][s], rows['qwen3_reference'][variant][s], common) for s in seed_keys}
                cohort['paired_vs_qwen3'].setdefault(arm, {})[variant] = {'seeds': pairs}
                cohort['common_success'][variant]['paired_vs_qwen3'][arm] = {'seeds': common_pairs}
                if variant != 'original_0p6b':
                    cohort['paired_vs_qwen3'][arm][variant]['seed_mean'] = pairing_seed_mean(pairs)
                    cohort['common_success'][variant]['paired_vs_qwen3'][arm]['seed_mean'] = pairing_seed_mean(common_pairs)
        report['cohorts'][name] = cohort
    complete = all(s['pending_samples'] == 0 for variants in report['cohorts']['all2294']['models'].values()
                   for value in variants.values() for s in value['seeds'].values())
    report.update(status='completed' if complete else 'partial', is_final=complete and positions is None,
                  updated_at=datetime.now(timezone.utc).isoformat(), implementation_sha256=sha(Path(__file__)))
    destination = root / ('evaluation_distilled_smoke' if positions else 'evaluation_distilled')
    save(destination / 'comparison.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_distilled_20261204.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--positions', help='Comma-separated full positions, or smoke')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-reference', action='store_true')
    action.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    ctx = context(ROOT / args.config, args.output)
    positions = ([r['position'] for r in read(ctx['output'] / 'smoke_selection.json')['samples']] if args.positions == 'smoke'
                 else [int(p) for p in args.positions.split(',')] if args.positions else None)
    result = prepare_reference(ctx, positions) if args.prepare_reference else evaluate(ctx, positions)
    print(json.dumps({k: result[k] for k in ('status', 'scope', 'is_final', 'attempted_samples', 'pending_samples') if k in result}), flush=True)
