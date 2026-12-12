"""Freeze selected Max heads, reuse4B joint scores, and score missing train packets."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.joint_margin_data import describe_rows, fused_order, joint_pairs, teacher_labels
from bug_localization.snapshot import sha256_file
from evaluate_max_margin_distillation import (checked, digest, load_input, locked, model_identity,
                                              packet_hash, read, save)
from run_max_margin_joint4b import immutable, validate_manifest, validate_student

SOURCE_MAX = ROOT / 'results/max_margin_distillation/20261203_v1'
OUTPUT = ROOT / 'results/joint_margin_distillation/20261204_v1'
TEACHER = ROOT / 'results/reranker_capacity/20261202_full2294'
CONFIG = ROOT / 'configs/experiments/joint_margin_distillation_20261204.json'
SEEDS = (20261203, 20261204)
SPLITS = ('train', 'validation', 'test')
IDENTITY = ('dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status')


def prepare(out, source=SOURCE_MAX, seed=20261204, pairs_per_report=12):
    out, source = Path(out).resolve(), Path(source).resolve()
    ledger = {}

    def track(path, expected=None):
        path = Path(path).resolve()
        actual = sha256_file(path)
        if expected is not None and expected != actual:
            raise ValueError('Frozen source changed: ' + str(path))
        if str(path) in ledger and ledger[str(path)] != actual:
            raise ValueError('Source changed during preparation')
        ledger[str(path)] = actual
        return actual

    original = read(source / 'protocol.json')
    selection = read(source / 'selection_locked.json')
    selection_sha = track(source / 'selection_locked.json')
    if selection['protocol_sha256'] != track(source / 'protocol.json'):
        raise ValueError('Original Max selection protocol differs')
    chosen = selection['best_student']
    if chosen['learning_rate'] != 5e-5 or chosen['epoch'] != 3:
        raise ValueError('Expected already-selected Max lr5e-5 epoch3')
    selected = {m['seed']: m for m in selection['models']}
    if set(selected) != set(SEEDS):
        raise ValueError('Expected the two already-selected Max seeds')
    source_data_manifest = read(source / 'data_manifest.json')
    source_rows = {}
    for split, count in zip(SPLITS, (600, 400, 1294)):
        path = source / 'data' / (split + '.json')
        track(path, source_data_manifest['data_files'][split]['sha256'])
        source_rows[split] = read(path)
        if len(source_rows[split]) != count:
            raise ValueError('Frozen split denominator differs')
    all_rows = [r for split in SPLITS for r in source_rows[split]]
    if len({r['id'] for r in all_rows}) != 2294 or len({r['position'] for r in all_rows}) != 2294:
        raise ValueError('Duplicate or overlapping frozen reports')
    group_split = {}
    for split, rows in source_rows.items():
        for row in rows:
            if group_split.setdefault(row['group_id'], split) != split:
                raise ValueError('Original duplicate group crosses splits')
    teacher_protocol = read(TEACHER / 'protocol.json')
    teacher_protocol_sha = track(TEACHER / 'protocol.json')
    teacher_audit = read(TEACHER / 'analysis/independent_audit.json')
    teacher_model_file = TEACHER / 'arms/4B/model.json'
    teacher_model_sha = track(teacher_model_file)
    teacher_model = read(teacher_model_file)
    if teacher_audit['status'] != 'passed' or teacher_audit['protocol_sha256'] != teacher_protocol_sha:
        raise ValueError('Original4B cache is not verified')
    if teacher_model['files_sha256'] != teacher_protocol['model_files_sha256']['4B']:
        raise ValueError('Teacher model files differ from the cache protocol')
    teacher_plan = checked(TEACHER / 'plan.json', teacher_protocol['plan_sha256'])
    teacher_by_pos = {r['position']: r for r in teacher_plan}
    dev_root = source / 'joint4b_validation_20261204'
    dev_protocol = read(dev_root / 'protocol.json')
    dev_audit = read(dev_root / 'analysis/independent_audit.json')
    if dev_audit['status'] != 'passed' or dev_audit['protocol_sha256'] != track(dev_root / 'protocol.json'):
        raise ValueError('Previous development4B extension is not verified')
    if dev_protocol['teacher_model_identity_sha256'] != teacher_model_sha or dev_protocol['selection_sha256'] != selection_sha:
        raise ValueError('Development joint cache belongs to another teacher or selected Max')
    config = {**teacher_protocol['reranker'], 'model_path': 'models/Qwen3-Reranker-4B',
              'batch_size': 4, 'max_tokens': 4096, 'device': 'cuda:0'}
    if teacher_protocol['config']['joint_max_tokens'] != 4096:
        raise ValueError('Teacher joint input budget differs')
    current_reranker = read(ROOT / 'configs/retrieval/reranker.json')
    if config['instruction'] != current_reranker['instruction']:
        raise ValueError('Teacher and student instructions differ')
    files = [Path(__file__), CONFIG, source / 'data_manifest.json', source / 'split_groups.json',
             TEACHER / 'analysis/independent_audit.json', TEACHER / 'plan.json',
             dev_root / 'analysis/independent_audit.json', dev_root / 'plan.json',
             source / 'full_evaluation_20261204/analysis/independent_audit.json',
             ROOT / 'configs/retrieval/reranker.json',
             ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py',
             ROOT / 'scripts/experiments/run_max_margin_joint4b.py',
             ROOT / 'scripts/experiments/run_reranker_capacity500.py',
             *[ROOT / 'src/bug_localization' / (name + '.py') for name in
               ('joint_margin_data', 'reranking', 'sharded_reranking', 'evidence_packets', 'snapshot', 'bm25')]]
    for path in files:
        track(path)
    specifications = {}
    for fixed_seed in SEEDS:
        model = selected[fixed_seed]
        track(Path(model['adapter_path']) / 'adapter.safetensors', model['adapter_sha256'])
        specs = {}
        for split in SPLITS:
            label = (f'full_seed{fixed_seed}_train' if split == 'train' else
                     f'seed{fixed_seed}_lr5e-05_epoch3' if split == 'validation' else f'test_seed{fixed_seed}')
            folder = source / 'evaluations' / label
            manifest_path = folder / 'manifest.json'
            manifest_sha = track(manifest_path)
            manifest = read(manifest_path)
            validate_manifest(manifest, source_rows[split], label, {**current_reranker, **original['config']})
            specs[split] = {'label': label, 'manifest_file': str(manifest_path.resolve()),
                            'manifest_sha256': manifest_sha, 'manifest': manifest}
        if len({v['manifest']['student_sha256'] for v in specs.values()}) != 1:
            raise ValueError('The fixed Max model changed across splits')
        specifications[f'seed{fixed_seed}'] = specs
    prepared = {f'seed{s}': {split: [] for split in SPLITS} for s in SEEDS}
    plan = []
    for split in SPLITS:
        for row in source_rows[split]:
            inp = load_input(row)
            track(row['input_file'], row['input_sha256'])
            packets = {p['file_path']: p for p in inp['packets']}
            student_refs, needed = {}, set()
            for fixed_seed in SEEDS:
                name = f'seed{fixed_seed}'
                spec = specifications[name][split]
                path = source / 'evaluations' / spec['label'] / 'cases' / f"{row['position']:04d}.json"
                checksum = path.with_suffix('.sha256').read_text().strip()
                case = checked(path, checksum)
                track(path, checksum)
                head = validate_student(row, case, spec['manifest'])
                if {(d['chunk_id'], d['file_path']) for d in inp['documents']} != {
                        (d['chunk_id'], d['file_path']) for d in case['chunk_scores']}:
                    raise ValueError('Frozen Max chunk inventory differs')
                for value in case['joint_scores']:
                    if value['packet_sha256'] != packet_hash(inp['query'], packets[value['file_path']]):
                        raise ValueError('Baseline joint packet text differs')
                maximum = case['orders']['Max']
                item = {**row, 'split': split, 'head': head, 'max_order': maximum,
                        'max_scores': case['max_scores'],
                        'baseline_joint_scores': {v['file_path']: v['score'] for v in case['joint_scores']},
                        'baseline_final_order': case['orders']['C'], 'teacher_joint_scores': {},
                        'teacher_final_order': [], 'joint_hard': None, 'max_hard': row['hard'], 'pairs': [],
                        'fixed_max_seed': fixed_seed,
                        'fixed_max_student_sha256': spec['manifest']['student_sha256'],
                        'fixed_max_source_selection_sha256': selection_sha,
                        'max_source_case_file': str(path.resolve()), 'max_source_case_sha256': checksum,
                        'max_source_manifest_file': spec['manifest_file'],
                        'max_source_manifest_sha256': spec['manifest_sha256'],
                        'max_source_manifest_digest': digest(spec['manifest'])}
                if fused_order(maximum, item['max_scores'], item['baseline_joint_scores'], row['prior']) != item['baseline_final_order']:
                    raise ValueError('Frozen baseline joint control does not reconstruct')
                prepared[name][split].append(item)
                student_refs[name] = {'head': head, 'case_file': str(path.resolve()), 'case_sha256': checksum}
                needed.update(head)
            if split == 'test':
                # No test teacher cache/result is opened, and no joint-hard label
                # or pair is constructed for test reports.
                continue
            required = [p for p in row['paths'] if p in needed]
            hashes = {p: packet_hash(inp['query'], packets[p]) for p in required}
            if split == 'validation':
                score_file = dev_root / 'joint_scores' / f"{row['position']:04d}.json"
                score_sha = score_file.with_suffix('.sha256').read_text().strip()
                prior_scores = checked(score_file, score_sha)
                track(score_file, score_sha)
                if (prior_scores['id'] != row['id'] or prior_scores['input_sha256'] != row['input_sha256']
                        or prior_scores['protocol_sha256'] != dev_audit['protocol_sha256']
                        or prior_scores['teacher_model_identity_sha256'] != teacher_model_sha
                        or set(prior_scores['scores']) != set(required)):
                    raise ValueError('Development teacher cache provenance/head changed')
                cached = {}
                for p in required:
                    value = prior_scores['scores'][p]
                    if value['packet_sha256'] != hashes[p]:
                        raise ValueError('Development teacher packet hash changed')
                    cached[p] = {k: value[k] for k in ('file_path', 'score', 'probability', 'input_tokens', 'packet_sha256')}
                    cached[p].update(source='validation_4B_cache', source_score_file=str(score_file.resolve()),
                                     source_score_sha256=score_sha)
            else:
                entry = teacher_by_pos[row['position']]
                if entry['input_sha256'] != row['input_sha256'] or any(entry[k] != row[k] for k in IDENTITY):
                    raise ValueError('Train teacher input/identity differs')
                feature_path = TEACHER / entry['feature_file']
                feature = checked(feature_path, entry['feature_sha256'])
                track(feature_path, entry['feature_sha256'])
                if feature['gold'] != row['gold'] or feature['prior'] != row['prior']:
                    raise ValueError('Train teacher gold/prior differs')
                path = TEACHER / 'arms/4B/cases' / f"{row['position']:04d}.json"
                checksum = teacher_audit['checkpoint_sha256'][str(path.relative_to(TEACHER))]
                case = checked(path, checksum)
                track(path, checksum)
                expected = {'input_sha256': row['input_sha256'], 'feature_sha256': entry['feature_sha256'],
                            'protocol_sha256': teacher_protocol_sha, 'model_identity_sha256': teacher_model_sha,
                            'arm': '4B', 'status': 'ok'}
                if any(case[k] != v for k, v in expected.items()) or any(case[k] != row[k] for k in IDENTITY):
                    raise ValueError('Train4B joint score provenance differs')
                values = {v['file_path']: v for v in case['joint_scores']}
                if len(values) != len(case['joint_scores']) or set(values) != set(case['orders']['Max'][:10]):
                    raise ValueError('Teacher joint score inventory differs')
                cached = {p: {**values[p], 'packet_sha256': hashes[p], 'source': 'capacity_full_4B_cache',
                              'source_score_file': str(path.resolve()), 'source_score_sha256': checksum}
                          for p in required if p in values}
            if any(not math.isfinite(v['score']) or not 0 < v['input_tokens'] <= 4096 for v in cached.values()):
                raise ValueError('Invalid cached teacher score or token budget')
            plan.append({'id': row['id'], 'position': row['position'], 'split': split,
                         'input_file': row['input_file'], 'input_sha256': row['input_sha256'],
                         'required_paths': required, 'packet_hashes': hashes, 'cached_scores': cached,
                         'missing_paths': [p for p in required if p not in cached], 'students': student_refs})
    out.mkdir(parents=True, exist_ok=True)
    prepared_files = {}
    for name, splits in prepared.items():
        prepared_files[name] = {}
        for split, rows in splits.items():
            path = out / 'prepared_data' / name / (split + '.json')
            immutable(path, rows)
            prepared_files[name][split] = {'path': str(path), 'sha256': sha256_file(path), 'rows_sha256': digest(rows)}
    immutable(out / 'teacher_plan.json', plan)
    counts = {}
    for split in ('train', 'validation'):
        subset = [p for p in plan if p['split'] == split]
        counts[split] = {'reports': len(subset), 'required': sum(len(p['required_paths']) for p in subset),
                         'reused': sum(len(p['cached_scores']) for p in subset),
                         'fresh': sum(len(p['missing_paths']) for p in subset),
                         'reports_with_missing': sum(bool(p['missing_paths']) for p in subset)}
    if counts['train']['fresh'] != 2139 or counts['validation']['fresh'] != 0:
        raise ValueError('Frozen teacher missing-score count changed')
    protocol = {'source_max_output': str(source), 'output': str(out), 'seed': seed,
                'pairs_per_report': pairs_per_report, 'fixed_seeds': list(SEEDS), 'config': config,
                'source_files_sha256': ledger, 'prepared_files': prepared_files,
                'selection_sha256': selection_sha, 'teacher_plan_sha256': sha256_file(out / 'teacher_plan.json'),
                'teacher_model_identity_file': str(teacher_model_file.resolve()),
                'teacher_model_identity_sha256': teacher_model_sha,
                'teacher_protocol_file': str((TEACHER / 'protocol.json').resolve()),
                'teacher_protocol_sha256': teacher_protocol_sha, 'counts': counts,
                'policy': 'Keep both seeds existing selected Max scores, head membership/order and priors. '
                          'Reuse original4B joint scores on train/development fixed heads; infer only missing train packets. '
                          'No test teacher scores, test joint-hard labels or test pairs. Do not change original splits or files.'}
    immutable(out / 'teacher_protocol.json', protocol)
    save(out / 'teacher_status.json', {'stage': 'prepared', 'counts': counts, 'updated_unix': time.time()})
    print(json.dumps({'stage': 'prepared', 'counts': counts}), flush=True)
    return protocol


def verify(out):
    protocol = read(out / 'teacher_protocol.json')
    for path, checksum in protocol['source_files_sha256'].items():
        if sha256_file(Path(path)) != checksum:
            raise ValueError('Frozen teacher preparation source changed: ' + path)
    checked(out / 'teacher_plan.json', protocol['teacher_plan_sha256'])
    for splits in protocol['prepared_files'].values():
        for entry in splits.values():
            checked(entry['path'], entry['sha256'])
    return protocol


def validate_scores(value, entry, protocol_sha, model_sha, original_model):
    for key, expected in {'id': entry['id'], 'position': entry['position'], 'split': entry['split'],
                          'input_sha256': entry['input_sha256'], 'protocol_sha256': protocol_sha,
                          'teacher_model_identity_sha256': model_sha,
                          'required_paths': entry['required_paths']}.items():
        if value[key] != expected:
            raise ValueError('Teacher result provenance changed: ' + key)
    if set(value['scores']) != set(entry['required_paths']):
        raise ValueError('Incomplete teacher union scores')
    if value['fresh'] != len(entry['missing_paths']) or value['reused'] != len(entry['cached_scores']):
        raise ValueError('Teacher cache counts changed')
    identities = {}
    for p, score in value['scores'].items():
        if (score['file_path'] != p or score['packet_sha256'] != entry['packet_hashes'][p]
                or not math.isfinite(score['score']) or not 0 < score['input_tokens'] <= 4096):
            raise ValueError('Invalid teacher joint score')
        if p in entry['cached_scores']:
            if score != entry['cached_scores'][p]:
                raise ValueError('Cached teacher score mutated')
        else:
            if score['source'] != 'fresh_4B':
                raise ValueError('Missing fresh teacher source')
            path = score['fresh_model_identity_file']
            if path not in identities:
                identities[path] = checked(path, score['fresh_model_identity_sha256'])
            identity = identities[path]
            if model_identity(identity) != model_identity(original_model) or identity['files_sha256'] != original_model['files_sha256']:
                raise ValueError('Fresh teacher model identity differs')


def worker(out, shard, shards, device):
    import torch
    from bug_localization.sharded_reranking import ShardedLocalReranker
    torch.set_num_threads(4)
    protocol = verify(out)
    protocol_sha, model_sha = sha256_file(out / 'teacher_protocol.json'), protocol['teacher_model_identity_sha256']
    original_model = checked(protocol['teacher_model_identity_file'], model_sha)
    plan = [p for i, p in enumerate(read(out / 'teacher_plan.json')) if i % shards == shard]
    status_file = out / 'teacher_workers' / f'{shard}.json'
    with locked(out / 'teacher_workers' / f'{shard}.lock', nonblocking=True):
        scorer, processed, fresh, reused = None, 0, 0, 0
        started = time.time()
        save(status_file, {'stage': 'loading', 'pid': os.getpid(), 'processed': 0, 'total': len(plan), 'started_unix': started})
        for entry in plan:
            target = out / 'teacher_scores' / entry['split'] / f"{entry['position']:04d}.json"
            if target.exists() and target.with_suffix('.sha256').exists():
                value = checked(target, target.with_suffix('.sha256').read_text().strip())
                validate_scores(value, entry, protocol_sha, model_sha, original_model)
            else:
                scores = dict(entry['cached_scores'])
                missing = entry['missing_paths']
                if missing:
                    if scorer is None:
                        scorer = ShardedLocalReranker(ROOT, {**protocol['config'], 'device': device})
                        if (model_identity(scorer.identity) != model_identity(original_model)
                                or scorer.identity['files_sha256'] != original_model['files_sha256']):
                            raise ValueError('Fresh4B model does not match the frozen teacher')
                        if any('lora' in name.lower() or 'adapter' in name.lower() for name, _ in scorer.model.named_parameters()):
                            raise ValueError('Teacher must be an unadapted model')
                        model_file = out / 'teacher_workers' / f'{shard}_model.json'
                        immutable(model_file, scorer.identity)
                    inp = checked(entry['input_file'], entry['input_sha256'])
                    packets = {p['file_path']: p for p in inp['packets']}
                    if any(packet_hash(inp['query'], packets[p]) != entry['packet_hashes'][p] for p in missing):
                        raise ValueError('Fresh joint packet differs')
                    values = scorer.score(inp['query'], [packets[p]['document'] for p in missing])
                    if len(values) != len(missing):
                        raise ValueError('Incomplete fresh4B scoring result')
                    for path, value in zip(missing, values, strict=True):
                        scores[path] = {**value, 'file_path': path, 'packet_sha256': entry['packet_hashes'][path],
                                        'source': 'fresh_4B', 'fresh_model_identity_file': str(model_file.resolve()),
                                        'fresh_model_identity_sha256': sha256_file(model_file)}
                value = {'id': entry['id'], 'position': entry['position'], 'split': entry['split'],
                         'input_sha256': entry['input_sha256'], 'protocol_sha256': protocol_sha,
                         'teacher_model_identity_sha256': model_sha, 'required_paths': entry['required_paths'],
                         'scores': scores, 'fresh': len(missing), 'reused': len(entry['cached_scores'])}
                validate_scores(value, entry, protocol_sha, model_sha, original_model)
                save(target, value)
                target.with_suffix('.sha256').write_text(sha256_file(target) + '\n')
            processed += 1
            fresh += value['fresh']
            reused += value['reused']
            save(status_file, {'stage': 'completed' if processed == len(plan) else 'running', 'pid': os.getpid(),
                               'processed': processed, 'total': len(plan), 'fresh': fresh, 'reused': reused,
                               'started_unix': started, 'updated_unix': time.time()})
            if processed % 50 == 0 or processed == len(plan):
                print(f'shard{shard} reports={processed}/{len(plan)} fresh={fresh}', flush=True)


def finalize(out):
    protocol = verify(out)
    protocol_sha = sha256_file(out / 'teacher_protocol.json')
    model_sha = protocol['teacher_model_identity_sha256']
    original_model = checked(protocol['teacher_model_identity_file'], model_sha)
    plan = read(out / 'teacher_plan.json')
    scores, score_hashes = {}, {}
    for entry in plan:
        path = out / 'teacher_scores' / entry['split'] / f"{entry['position']:04d}.json"
        checksum = path.with_suffix('.sha256').read_text().strip()
        value = checked(path, checksum)
        validate_scores(value, entry, protocol_sha, model_sha, original_model)
        scores[(entry['split'], entry['position'])] = {p: r['score'] for p, r in value['scores'].items()}
        score_hashes[str(path.resolve())] = checksum
    data_files, counts = {}, {}
    for name, splits in protocol['prepared_files'].items():
        data_files[name], counts[name] = {}, {}
        for split, prepared in splits.items():
            rows = checked(prepared['path'], prepared['sha256'])
            output_rows = []
            for row in rows:
                if split == 'test':
                    if row['teacher_joint_scores'] or row['teacher_final_order'] or row['joint_hard'] is not None or row['pairs']:
                        raise ValueError('Test row contains teacher training signals')
                    output_rows.append(row)
                    continue
                teacher = scores[(split, row['position'])]
                value = teacher_labels(row, {p: teacher[p] for p in row['head']})
                if split == 'train':
                    value['pairs'] = joint_pairs(value, protocol['pairs_per_report'], protocol['seed'])
                output_rows.append(value)
            path = out / 'data' / name / (split + '.json')
            immutable(path, output_rows)
            data_files[name][split] = {'path': str(path), 'sha256': sha256_file(path), 'rows_sha256': digest(output_rows)}
            counts[name][split] = describe_rows(output_rows)
    source_hashes = {**protocol['source_files_sha256'], **score_hashes,
                     str((out / 'teacher_protocol.json').resolve()): protocol_sha,
                     str((out / 'teacher_plan.json').resolve()): protocol['teacher_plan_sha256']}
    immutable(out / 'source_hashes.json', source_hashes)
    manifest = {'schema_version': 1, 'source_max_output': protocol['source_max_output'],
                'seed': protocol['seed'], 'fixed_seeds': protocol['fixed_seeds'],
                'pairs_per_report': protocol['pairs_per_report'], 'data_files': data_files, 'counts': counts,
                'teacher_counts': protocol['counts'], 'teacher_protocol_sha256': protocol_sha,
                'teacher_plan_sha256': protocol['teacher_plan_sha256'],
                'source_hashes_file': {'path': str((out / 'source_hashes.json').resolve()),
                                       'sha256': sha256_file(out / 'source_hashes.json')},
                'split_policy': 'Reuse the exact old600/400/1294 rows and duplicate groups. Two seeds retain their own locked Max heads. No resampling or joint-hard-based split changes.',
                'joint_hard_definition': 'Cached original0.6B full-C leader is unlabelled; replacing only joint u with original4B makes the full-C leader gold, with fixed .75z+.25u+4p.',
                'pair_policy': 'Training only: min(12, n*(n-1)/2) unique unordered head pairs; mandatory joint-rescue anchor, gold-vs-high-unlabelled pairs, broad head coverage and other high competitors. Equal pair means then equal report means; signed raw uT[left]-uT[right], no margin sign filter or gold loss.',
                'test_policy': 'No test4B joint results or teacher-derived joint-hard/pairs. Test retains frozen Max and original0.6B joint control only.',
                'historical_scope': 'Existing report split of an observed corpus; validation used for development. Not a new blind test or project-disjoint holdout.'}
    immutable(out / 'data_manifest.json', manifest)
    audit = {'status': 'passed', 'teacher_protocol_sha256': protocol_sha,
             'data_manifest_sha256': sha256_file(out / 'data_manifest.json'),
             'source_hashes_sha256': sha256_file(out / 'source_hashes.json'),
             'counts': counts, 'teacher_counts': protocol['counts'],
             'checks': ['same frozen split identities and duplicate groups', 'selected Max model fingerprints fixed across splits',
                        'source Max and0.6B full-C controls reconstructed', 'same canonical packet hashes',
                        'all reused/fresh4B teacher hashes and model identities verified',
                        'test has no teacher joint scores or teacher-derived pairs',
                        'signed raw teacher joint differences and equal per-report pair budget']}
    immutable(out / 'data_preparation_audit.json', audit)
    save(out / 'teacher_status.json', {'stage': 'completed', 'finished_unix': time.time(),
                                      'counts': protocol['counts'], 'data_manifest_sha256': audit['data_manifest_sha256']})
    print(json.dumps({'stage': 'completed', 'counts': counts}), flush=True)
    return manifest


def run(out, source, devices, seed, pairs_per_report):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with locked(out / 'teacher_control.lock', nonblocking=True):
        prepare(out, source, seed, pairs_per_report)
        children, handles = [], []
        started = time.time()
        try:
            (out / 'teacher_logs').mkdir(exist_ok=True)
            for shard, gpu in enumerate(devices):
                handle = (out / 'teacher_logs' / f'worker{shard}.log').open('a')
                handles.append(handle)
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                           '--output', str(out), '--shard', str(shard), '--shards', str(len(devices))],
                           cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': gpu, 'TOKENIZERS_PARALLELISM': 'false'},
                           stdout=handle, stderr=subprocess.STDOUT)
                children.append(child)
            while True:
                codes = [c.poll() for c in children]
                statuses = {str(i): read(out / 'teacher_workers' / f'{i}.json') for i in range(len(devices))
                            if (out / 'teacher_workers' / f'{i}.json').exists()}
                save(out / 'teacher_status.json', {'stage': 'scoring_missing_train_packets', 'pid': os.getpid(),
                     'started_unix': started, 'updated_unix': time.time(), 'workers': statuses, 'exit_codes': codes})
                if any(code is not None and code != 0 for code in codes):
                    raise RuntimeError('Teacher worker failed; inspect teacher_logs')
                if all(code == 0 for code in codes):
                    break
                time.sleep(10)
            finalize(out)
        except BaseException:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            save(out / 'teacher_status.json', {'stage': 'failed', 'error': traceback.format_exc(), 'updated_unix': time.time()})
            raise
        finally:
            for handle in handles:
                handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'worker', 'finalize', 'run'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--source-max', type=Path, default=SOURCE_MAX)
    parser.add_argument('--seed', type=int, default=20261204)
    parser.add_argument('--pairs-per-report', type=int, default=12)
    parser.add_argument('--devices', default='0,1')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.command == 'plan':
        prepare(out, args.source_max, args.seed, args.pairs_per_report)
    elif args.command == 'worker':
        if args.shards < 1 or not 0 <= args.shard < args.shards:
            parser.error('Invalid shard index/count')
        worker(out, args.shard, args.shards, args.device)
    elif args.command == 'finalize':
        finalize(out)
    else:
        devices = [d.strip() for d in args.devices.split(',') if d.strip()]
        if not devices or len(devices) != len(set(devices)):
            parser.error('Expected distinct GPU devices')
        run(out, args.source_max, devices, args.seed, args.pairs_per_report)
