"""Swap only the joint scorer for the two locked Max students on validation400."""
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
from evaluate_max_margin_distillation import (
    DEFAULT_OUTPUT, IDENTITY, checked, digest, load_input, locked, metric_values,
    model_identity, packet_hash, read, save,
)
from run_reranker_capacity500 import max_order, rank_scores
from bug_localization.snapshot import sha256_file

TEACHER = ROOT / 'results/reranker_capacity/20261202_full2294'
ANALYZER = ROOT / 'scripts/analysis/analyze_max_margin_joint4b.py'
SEEDS = ('seed20261203', 'seed20261204')


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Existing artifact changed: ' + str(path))
    else:
        save(path, value)


def validate_manifest(manifest, rows, label, config):
    expected = {'rows_sha256': digest(rows), 'label': label, 'formula': '.75z+.25u+4p',
                'head': 10, 'chunk_max_tokens': 1536, 'joint_max_tokens': 4096,
                'config_sha256': digest(config),
                'evaluator_sha256': sha256_file(ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py'),
                'scorer_sha256': sha256_file(ROOT / 'src/bug_localization/reranking.py')}
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Student evaluation split/configuration/implementation changed')


def validate_student(row, case, manifest):
    if case['row_sha256'] != digest(row) or case['manifest_sha256'] != digest(manifest):
        raise ValueError('Student row/manifest changed')
    if any(case[k] != row[k] for k in ('id', 'position', *IDENTITY, 'hard', 'gold', 'status')):
        raise ValueError('Student report identity changed')
    if case['input_sha256'] != row['input_sha256'] or case['prior'] != row['prior']:
        raise ValueError('Student input/prior changed')
    order, z = max_order(row['paths'], case['chunk_scores'])
    if order != case['orders']['Max'] or z != case['max_scores']:
        raise ValueError('Student Max does not reproduce')
    combined = rank_scores(row['paths'], case['chunk_scores'], case['joint_scores'], row['prior'])
    if combined['ABC'] != case['orders']['C']:
        raise ValueError('Current 0.6B joint baseline does not reproduce')
    if any(metric_values(v, row['gold']) != case['metrics'][k] for k, v in case['orders'].items()):
        raise ValueError('Current student metrics changed')
    return order[:10]


def prepare(out, ext):
    from train_max_margin_distillation import verify as verify_original
    original = verify_original(out)
    selection = read(out / 'selection_locked.json')
    if selection['protocol_sha256'] != sha256_file(out / 'protocol.json'):
        raise ValueError('Student selection protocol changed')
    rows_file = out / 'data/validation.json'
    rows = read(rows_file)
    if len(rows) != 400 or sum(r['hard'] for r in rows) != 70 or any(r['status'] != 'ok' for r in rows):
        raise ValueError('Expected unchanged validation400 with70 hard reports')
    if len({r['id'] for r in rows}) != 400 or len({r['position'] for r in rows}) != 400:
        raise ValueError('Duplicate validation report')
    teacher_protocol_file = TEACHER / 'protocol.json'
    teacher_protocol = read(teacher_protocol_file)
    teacher_protocol_sha = sha256_file(teacher_protocol_file)
    audit_file = TEACHER / 'analysis/independent_audit.json'
    teacher_audit = read(audit_file)
    if teacher_audit['status'] != 'passed' or teacher_audit['protocol_sha256'] != teacher_protocol_sha:
        raise ValueError('Teacher cache audit changed')
    model_file = TEACHER / 'arms/4B/model.json'
    model = read(model_file)
    model_sha = sha256_file(model_file)
    if model['files_sha256'] != teacher_protocol['model_files_sha256']['4B']:
        raise ValueError('Teacher model hashes changed')
    cfg = {**teacher_protocol['reranker'], 'model_path': 'models/Qwen3-Reranker-4B',
           'batch_size': 4, 'max_tokens': 4096, 'device': 'cuda:0'}
    if teacher_protocol['config']['joint_max_tokens'] != 4096:
        raise ValueError('Teacher packet budget changed')
    if cfg['instruction'] != read(ROOT / 'configs/retrieval/reranker.json')['instruction']:
        raise ValueError('Teacher instruction differs from current student')
    teacher_plan = checked(TEACHER / 'plan.json', teacher_protocol['plan_sha256'])
    teacher_by_pos = {p['position']: p for p in teacher_plan}
    ledger = {}

    def track(path, expected=None):
        path = Path(path).resolve()
        actual = sha256_file(path)
        if expected is not None and expected != actual:
            raise ValueError('Frozen source changed: ' + str(path))
        ledger[str(path)] = actual
        return actual

    for p in (Path(__file__), ANALYZER, out / 'protocol.json', out / 'selection_locked.json',
              rows_file, teacher_protocol_file, model_file, audit_file, TEACHER / 'plan.json',
              ROOT / 'configs/retrieval/reranker.json',
              ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py',
              ROOT / 'scripts/experiments/run_reranker_capacity500.py',
              *[ROOT / 'src/bug_localization' / (n + '.py') for n in
                ('reranking', 'sharded_reranking', 'evidence_packets', 'bm25', 'snapshot')]):
        track(p)
    specifications = {}
    for selected in selection['models']:
        name = 'seed' + str(selected['seed'])
        if name not in SEEDS:
            raise ValueError('Unexpected student seed')
        track(Path(selected['adapter_path']) / 'adapter.safetensors', selected['adapter_sha256'])
        label = selected['trial'] + '_epoch' + str(selection['best_student']['epoch'])
        folder = out / 'evaluations' / label
        manifest_file = folder / 'manifest.json'
        manifest_sha = track(manifest_file)
        manifest = read(manifest_file)
        validate_manifest(manifest, rows, label,
                          {**read(ROOT / 'configs/retrieval/reranker.json'), **original['config']})
        specifications[name] = {'label': label, 'manifest_file': str(manifest_file.resolve()),
                                'manifest_sha256': manifest_sha}
    if set(specifications) != set(SEEDS):
        raise ValueError('Expected both selected students')
    plan = []
    for row in rows:
        inp = load_input(row)
        track(row['input_file'], row['input_sha256'])
        packets = {p['file_path']: p for p in inp['packets']}
        students, needed = {}, set()
        for name, spec in specifications.items():
            path = out / 'evaluations' / spec['label'] / 'cases' / f"{row['position']:04d}.json"
            checksum = path.with_suffix('.sha256').read_text().strip()
            case = checked(path, checksum)
            track(path, checksum)
            head = validate_student(row, case, read(spec['manifest_file']))
            if {(d['chunk_id'], d['file_path']) for d in inp['documents']} != {
                    (d['chunk_id'], d['file_path']) for d in case['chunk_scores']}:
                raise ValueError('Student scored a different chunk inventory')
            for value in case['joint_scores']:
                if value['packet_sha256'] != packet_hash(inp['query'], packets[value['file_path']]):
                    raise ValueError('Original joint input differs')
            needed.update(head)
            students[name] = {**spec, 'case_file': str(path.resolve()), 'case_sha256': checksum}
        required = [p for p in row['paths'] if p in needed]
        source = teacher_by_pos[row['position']]
        if source['input_sha256'] != row['input_sha256']:
            raise ValueError('Teacher/student report input differs')
        if any(source[k] != row[k] for k in IDENTITY):
            raise ValueError('Teacher/student report identity differs')
        feature_file = TEACHER / source['feature_file']
        feature = checked(feature_file, source['feature_sha256'])
        track(feature_file, source['feature_sha256'])
        if feature['gold'] != row['gold'] or feature['prior'] != row['prior']:
            raise ValueError('Teacher/student labels or prior differ')
        source_path = TEACHER / 'arms/4B/cases' / f"{row['position']:04d}.json"
        source_sha = teacher_audit['checkpoint_sha256'][str(source_path.relative_to(TEACHER))]
        teacher_case = checked(source_path, source_sha)
        track(source_path, source_sha)
        for k, expected in {'protocol_sha256': teacher_protocol_sha, 'model_identity_sha256': model_sha,
                            'input_sha256': row['input_sha256'], 'feature_sha256': source['feature_sha256'],
                            'arm': '4B', 'status': 'ok'}.items():
            if teacher_case[k] != expected:
                raise ValueError('Teacher score provenance changed: ' + k)
        if any(teacher_case[k] != row[k] for k in IDENTITY):
            raise ValueError('Teacher score identity differs')
        scores = {v['file_path']: v for v in teacher_case['joint_scores']}
        if len(scores) != len(teacher_case['joint_scores']):
            raise ValueError('Duplicate cached joint scores')
        hashes = {p: packet_hash(inp['query'], packets[p]) for p in required}
        cached = {p: {**scores[p], 'packet_sha256': hashes[p], 'source': 'historical_4B',
                      'source_case_file': str(source_path.resolve()), 'source_case_sha256': source_sha}
                  for p in required if p in scores}
        if any(not math.isfinite(v['score']) for v in cached.values()):
            raise ValueError('Nonfinite teacher scores')
        plan.append({'id': row['id'], 'position': row['position'], 'input_file': row['input_file'],
                     'input_sha256': row['input_sha256'], 'required_paths': required,
                     'packet_hashes': hashes, 'cached_scores': cached,
                     'missing_paths': [p for p in required if p not in cached], 'students': students})
    ext.mkdir(parents=True, exist_ok=True)
    immutable(ext / 'plan.json', plan)
    counts = {'reports': len(plan), 'model_reports': len(plan) * 2,
              'required_joint_packets': sum(len(p['required_paths']) for p in plan),
              'reused_joint_packets': sum(len(p['cached_scores']) for p in plan),
              'fresh_joint_packets': sum(len(p['missing_paths']) for p in plan),
              'reports_with_missing': sum(bool(p['missing_paths']) for p in plan)}
    protocol = {'output': str(out.resolve()), 'rows_file': str(rows_file.resolve()),
                'rows_sha256': sha256_file(rows_file), 'selection_sha256': sha256_file(out / 'selection_locked.json'),
                'teacher_model_identity_file': str(model_file.resolve()),
                'teacher_model_identity_sha256': model_sha,
                'teacher_protocol_file': str(teacher_protocol_file.resolve()),
                'teacher_protocol_sha256': teacher_protocol_sha,
                'files_sha256': ledger, 'plan_sha256': sha256_file(ext / 'plan.json'),
                'config': cfg, 'students': specifications, 'counts': counts,
                'formula': '.75z+.25u+4p', 'head': 10,
                'policy': 'Validation only. Locked student Max scores and its head10 stay fixed; '
                          'replace raw joint u with frozen pretrained4B on identical packets. '
                          'No coefficient fitting, retraining, new model selection or test evaluation.'}
    immutable(ext / 'protocol.json', protocol)
    save(ext / 'status.json', {'stage': 'prepared', **counts, 'updated_unix': time.time()})
    print(json.dumps(counts), flush=True)


def verify(ext):
    protocol = read(ext / 'protocol.json')
    for p, checksum in protocol['files_sha256'].items():
        if sha256_file(Path(p)) != checksum:
            raise ValueError('Frozen source changed: ' + p)
    checked(ext / 'plan.json', protocol['plan_sha256'])
    return protocol


def check_result(value, entry, protocol_sha, model_sha, teacher_identity=None):
    for k, expected in {'id': entry['id'], 'position': entry['position'],
                        'input_sha256': entry['input_sha256'], 'protocol_sha256': protocol_sha,
                        'teacher_model_identity_sha256': model_sha,
                        'required_paths': entry['required_paths']}.items():
        if value[k] != expected:
            raise ValueError('Resumed result changed: ' + k)
    if set(value['scores']) != set(entry['required_paths']):
        raise ValueError('Incomplete teacher joint results')
    if value['fresh'] != len(entry['missing_paths']) or value['reused'] != len(entry['cached_scores']):
        raise ValueError('Teacher result fresh/reused counts changed')
    for p, v in value['scores'].items():
        if (v.get('file_path') != p or v['packet_sha256'] != entry['packet_hashes'][p]
                or not math.isfinite(v['score'])):
            raise ValueError('Teacher joint input/score changed')
        if p in entry['cached_scores'] and v != entry['cached_scores'][p]:
            raise ValueError('Cached teacher score mutated')
        if p in entry['missing_paths']:
            if v.get('source') != 'fresh_4B':
                raise ValueError('Fresh teacher score source changed')
            identity_file = Path(v['fresh_model_identity_file'])
            fresh_identity = checked(identity_file, v['fresh_model_identity_sha256'])
            if teacher_identity is None:
                teacher_identity = checked(TEACHER / 'arms/4B/model.json', model_sha)
            if (model_identity(fresh_identity) != model_identity(teacher_identity)
                    or fresh_identity['files_sha256'] != teacher_identity['files_sha256']):
                raise ValueError('Fresh teacher model identity changed')


def worker(ext, shard, shards, device):
    import torch
    from bug_localization.sharded_reranking import ShardedLocalReranker
    torch.set_num_threads(4)
    protocol = verify(ext)
    protocol_sha = sha256_file(ext / 'protocol.json')
    model_sha = protocol['teacher_model_identity_sha256']
    original_model = read(protocol['teacher_model_identity_file'])
    plan = [p for i, p in enumerate(read(ext / 'plan.json')) if i % shards == shard]
    status_file = ext / 'workers' / f'{shard}.json'
    with locked(ext / 'workers' / f'{shard}.lock', nonblocking=True):
        scorer, processed, fresh, reused = None, 0, 0, 0
        started = time.time()
        save(status_file, {'stage': 'loading', 'processed': 0, 'total': len(plan),
                           'started_unix': started, 'pid': os.getpid()})
        for entry in plan:
            path = ext / 'joint_scores' / f"{entry['position']:04d}.json"
            if path.exists() and path.with_suffix('.sha256').exists():
                value = checked(path, path.with_suffix('.sha256').read_text().strip())
                check_result(value, entry, protocol_sha, model_sha, original_model)
            else:
                scores = dict(entry['cached_scores'])
                missing = entry['missing_paths']
                fresh_identity = {}
                if missing:
                    if scorer is None:
                        scorer = ShardedLocalReranker(ROOT, {**protocol['config'], 'device': device})
                        if model_identity(scorer.identity) != model_identity(original_model) or (
                                scorer.identity['files_sha256'] != original_model['files_sha256']):
                            raise ValueError('Fresh teacher model differs from historical4B')
                        if any('lora' in name.lower() or 'adapter' in name.lower()
                               for name, _ in scorer.model.named_parameters()):
                            raise ValueError('Joint teacher must be unadapted pretrained4B')
                        model_file = ext / 'workers' / f'{shard}_model.json'
                        immutable(model_file, scorer.identity)
                    fresh_identity = {'fresh_model_identity_file': str(model_file.resolve()),
                                      'fresh_model_identity_sha256': sha256_file(model_file)}
                    inp = checked(Path(entry['input_file']), entry['input_sha256'])
                    packets = {p['file_path']: p for p in inp['packets']}
                    for p in missing:
                        if packet_hash(inp['query'], packets[p]) != entry['packet_hashes'][p]:
                            raise ValueError('Fresh packet differs from frozen input')
                    values = scorer.score(inp['query'], [packets[p]['document'] for p in missing])
                    if len(values) != len(missing):
                        raise ValueError('Incomplete fresh4B scores')
                    for p, v in zip(missing, values, strict=True):
                        scores[p] = {**v, 'file_path': p, 'packet_sha256': entry['packet_hashes'][p],
                                     'source': 'fresh_4B', **fresh_identity}
                value = {'id': entry['id'], 'position': entry['position'],
                         'input_sha256': entry['input_sha256'], 'protocol_sha256': protocol_sha,
                         'teacher_model_identity_sha256': model_sha, 'scores': scores,
                         'required_paths': entry['required_paths'], 'fresh': len(missing),
                         'reused': len(entry['cached_scores']), 'worker_shard': shard}
                check_result(value, entry, protocol_sha, model_sha, original_model)
                save(path, value)
                path.with_suffix('.sha256').write_text(sha256_file(path) + '\n')
            processed += 1
            fresh += value['fresh']
            reused += value['reused']
            save(status_file, {'stage': 'completed' if processed == len(plan) else 'running',
                               'processed': processed, 'total': len(plan), 'fresh': fresh, 'reused': reused,
                               'started_unix': started, 'updated_unix': time.time(), 'pid': os.getpid()})
            if processed % 25 == 0 or processed == len(plan):
                print(f'shard{shard} reports={processed}/{len(plan)} fresh={fresh}', flush=True)


def control(out, ext):
    protocol = verify(ext)
    children, handles = [], []
    started = time.time()
    with locked(ext / 'control.lock', nonblocking=True):
        try:
            (ext / 'logs').mkdir(exist_ok=True)
            for shard in range(2):
                handle = (ext / 'logs' / f'worker{shard}.log').open('a')
                handles.append(handle)
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
                           '--output', str(out), '--extension', str(ext), '--shard', str(shard), '--shards', '2'],
                           cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(shard),
                                         'TOKENIZERS_PARALLELISM': 'false'},
                           stdout=handle, stderr=subprocess.STDOUT)
                children.append(child)
            while True:
                statuses = {str(i): read(ext / 'workers' / f'{i}.json')
                            for i in range(2) if (ext / 'workers' / f'{i}.json').exists()}
                codes = [c.poll() for c in children]
                save(ext / 'status.json', {'stage': 'scoring_missing_joint_packets',
                     'pid': os.getpid(), 'started_unix': started, 'updated_unix': time.time(),
                     'counts': protocol['counts'], 'workers': statuses, 'exit_codes': codes})
                if any(c is not None and c != 0 for c in codes):
                    raise RuntimeError('A teacher scoring worker failed; see logs')
                if all(c == 0 for c in codes):
                    break
                time.sleep(10)
            save(ext / 'status.json', {'stage': 'analyzing', 'started_unix': started, 'updated_unix': time.time()})
            subprocess.run([sys.executable, str(ANALYZER), '--output', str(out), '--extension', str(ext)],
                           cwd=ROOT, check=True)
            if read(ext / 'analysis/summary.json')['status'] != 'completed' or (
                    read(ext / 'analysis/independent_audit.json')['status'] != 'passed'):
                raise ValueError('Analysis/audit not completed')
            save(ext / 'status.json', {'stage': 'completed', 'started_unix': started,
                 'finished_unix': time.time(), 'counts': protocol['counts'], 'report': 'analysis/report.md'})
        except BaseException:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            save(ext / 'status.json', {'stage': 'failed', 'error': traceback.format_exc(),
                                      'updated_unix': time.time()})
            raise
        finally:
            for handle in handles:
                handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'worker', 'control'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--extension', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out = args.output.resolve()
    ext = (args.extension or out / 'joint4b_validation_20261204').resolve()
    if args.command == 'prepare':
        prepare(out, ext)
    elif args.command == 'control':
        control(out, ext)
    else:
        if args.shards < 1 or not 0 <= args.shard < args.shards:
            parser.error('Invalid shard index/count')
        worker(ext, args.shard, args.shards, args.device)


if __name__ == '__main__':
    main()
