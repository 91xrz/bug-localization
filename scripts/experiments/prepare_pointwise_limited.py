"""Freeze equal teacher coverage after provider limits prevent the planned larger pilot."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_4b_distillation import verify
from run_head_distillation import read, save, now
from collect_pointwise_teacher import exclusive, inventory
from resume_pointwise_teacher import history_for, summarize
from bug_localization.snapshot import sha256_file

out = ROOT / 'results/head_distillation/20261201_pointwise_pilot_v1'
protocol = verify(out)
cfg = protocol['config']
if (out / 'limited_protocol.json').exists():
    raise FileExistsError('The limited pilot is already frozen')
stopped = read(out / 'collection_stopped_for_small_pilot.json')
if not stopped['no_in_flight_requests_at_stop']:
    raise ValueError('Teacher collection is not stopped at a request boundary')
with exclusive(out):
    inputs = read(out / 'data/teacher_inputs.json')
    jobs = inventory(out, inputs, cfg)
    histories = [history_for(d, p, cfg['teacher_model']) for _, _, p, d in jobs]
    if any(h and h[-1]['status'] == 'started' for h in histories):
        raise ValueError('Unresolved in-flight teacher request')
    result = summarize(inputs, jobs, histories, [], cfg['max_api_attempts'])
    save(out / 'teacher_results_at_stop.json', result)
    save(out / 'teacher_results.json', result)
rows = read(out / 'data/train.json')
chosen = rows[:30]
by_id = {r['id']: r for r in result['records']}
records, scores = [], {}
for row in chosen:
    record = by_id[row['id']]
    if record['split'] != 'train' or record['head'] != row['head'] or len(record['scores']) != 10:
        raise ValueError('Incomplete or incorrectly aligned teacher report')
    records.append(record)
    scores[row['id']] = record['scores']
score_path = out / 'data/pointwise_scores_limited.json'
snapshot_path = out / 'teacher_training_snapshot_limited.json'
save(score_path, scores)
save(snapshot_path, {'records': records, 'created_at': now(), 'source_progress': {
    'scored_files': result['scored_files'], 'attempts': result['attempts']},
    'excluded_completed_report_ids': sorted(set(by_id) - set(scores))})
dependencies = [Path(__file__), ROOT / 'scripts/experiments/train_pointwise_limited.py',
    ROOT / 'scripts/experiments/train_pointwise_pilot.py', ROOT / 'src/bug_localization/pointwise_distillation.py',
    out / 'collection_stopped_for_small_pilot.json', out / 'teacher_results_at_stop.json',
    score_path, snapshot_path]
save(out / 'limited_protocol.json', {'created_at': now(), 'config': cfg,
    'source_protocol_sha256': sha256_file(out / 'protocol.json'),
    'teacher_ids': [r['id'] for r in chosen], 'teacher_scores_sha256': sha256_file(score_path),
    'teacher_snapshot_sha256': sha256_file(snapshot_path),
    'limited_arms': ['gold_control', 'joint_teacher_limited', 'pointwise_teacher_limited'],
    'files_sha256': {str(p.resolve()): sha256_file(p) for p in dependencies},
    'primary_epoch': 2, 'primary_student_weight': 1.0, 'minimum_map_gain': .003,
    'gold_training_reports': 50, 'teacher_supervised_reports': 30, 'student_development_reports': 167,
    'sampling_rule': 'First30 rows of the original frozen training order. No ranking outcomes used.',
    'reason_for_amendment': 'Persistent provider RPM rejection made the originally planned800 judgments impractical for a small pilot.',
    'amended_before_limited_teacher_students_trained': True,
    'reuse_gold_control': 'Identical50 labels, model, input, loss without teacher, initialization, report order, optimizer and26 updates.',
    'original_joint50_status': 'Retained only as a secondary reference; not the matched joint30 control.',
    'teacher_validation_status': 'Not collected; teacher quality/fidelity are training diagnostics only.',
    'scope': 'Exploratory amended pilot, one seed, already observed development set. No automatic expansion or deployment.'})
save(out / 'status.json', {'stage': 'limited_pilot_prepared', 'updated_at': now(),
     'teacher_reports': 30, 'gold_train_reports': 50, 'validation_reports': 167})
print({'teacher_reports': len(chosen), 'scored_files': result['scored_files'],
       'total_attempts': result['attempts'], 'unused_completed_reports': len(by_id) - len(chosen)}, flush=True)
