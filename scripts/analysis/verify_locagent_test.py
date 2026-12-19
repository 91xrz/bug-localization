"""Verify only the 1,294 frozen LocAgent test reports and saved predictions.

Check original report/label identities, committed case receipts and independently
recomputed metrics. Reuse prior case audits; do not reread model weights, source
trees, graph files or raw trajectories, and never mark the full audit complete.
"""
import argparse
import ast
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import audit_locagent_full as original

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.bm25 import ranking_metrics
from bug_localization.swe_protocol import SWEProtocol, FIELDS


def compare_values(actual, expected, label):
    """Keep list order/discrete values exact and the original float tolerance."""
    if isinstance(expected, dict):
        original.require(isinstance(actual, dict), label + ': expected a mapping')
        for key, value in expected.items():
            original.require(key in actual, label + ': missing ' + key)
            compare_values(actual[key], value, label + '.' + key)
    elif isinstance(expected, list):
        original.require(isinstance(actual, list), label + ': expected a list')
        original.require(len(actual) == len(expected), label + ': list length mismatch')
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            compare_values(left, right, f'{label}[{i}]')
    elif type(expected) in (int, bool):
        original.require(type(actual) is type(expected) and actual == expected, label + ': discrete value mismatch')
    else:
        original.require(not isinstance(actual, bool) or isinstance(expected, bool), label + ': unexpected boolean')
        original.compare_values(actual, expected, label)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + '\n')


def indexed(rows):
    result = {r['instance_id']: r for r in rows}
    original.require(len(result) == len(rows), 'Duplicate report identity')
    return result


def score_test(predictions, labels):
    reference = original.independent_metrics(
        [dict(p, ranked_files=p['ranked_files'][:10]) for p in predictions], labels)
    gold = indexed(labels)
    scores = []
    for prediction, ref in zip(predictions, reference['per_instance'], strict=True):
        ranking = prediction['ranked_files'] if prediction['status'] == 'ok' else []
        metrics = ranking_metrics(ranking, gold[prediction['instance_id']]['gold_files'], 10)
        compare_values(metrics['average_precision_at_k'], ref['average_precision'], 'AP@10')
        compare_values(metrics['reciprocal_rank_at_k'], ref['reciprocal_rank'], 'MRR@10')
        for k in (1, 5):
            original.require(metrics[f'top_{k}'] == ref[f'hit_at_{k}'], 'Hit metric mismatch')
        scores.append(metrics)
    return scores


def verify(run_dir, output):
    run_dir, output = run_dir.resolve(), output.resolve()
    original.require(not output.exists(), 'Use a new verification output directory')
    protocol = SWEProtocol()
    selected = protocol.reports('test')
    original.require(len(selected) == 1294, 'Wrong test cohort')
    manifest = original.read_json(run_dir / 'manifest.json')
    config = manifest['config']
    original.require(original.digest(config) == manifest['config_sha256']
                     and original.digest(manifest['identity']) == manifest['identity_sha256'], 'Run identity mismatch')
    paths = [run_dir / n for n in ('manifest.json', 'predictions.jsonl', 'evaluation.json', 'audit.json')]
    paths += [ROOT / config[k] for k in ('records', 'gold', 'data_manifest')]
    paths += [ROOT / n for n in ('configs/experiments/swe_protocol_v1.json',
              'scripts/analysis/audit_locagent_full.py', 'scripts/analysis/audit_locagent.py',
              'src/bug_localization/swe_protocol.py', 'src/bug_localization/bm25.py')]
    paths.append(Path(__file__))
    sources = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): original.sha256(p) for p in paths}
    data = original.read_json(ROOT / config['data_manifest'])
    original.require(original.sha256(ROOT / config['data_manifest']) == manifest['data_manifest_sha256']
                     and original.sha256(ROOT / config['records']) == data['records_sha256'] == manifest['records_sha256']
                     and original.sha256(ROOT / config['gold']) == data['gold_sha256'], 'Prepared input bytes changed')
    # The Arrow shard is read once to select the requested rows. Only test
    # reports and their saved cases are inspected or scored below.
    raw = original._dataset_rows(ROOT, data)
    records = original.read_jsonl(ROOT / config['records'])
    gold = indexed(original.read_jsonl(ROOT / config['gold']))
    predictions = indexed(original.read_jsonl(run_dir / 'predictions.jsonl'))
    evaluation = indexed(original.read_json(run_dir / 'evaluation.json')['per_instance'])
    prior = original.read_json(run_dir / 'audit.json')
    prior_cases = indexed(prior['cases'])
    def verify_record(meta):
        record, row = records[meta['dataset_row']], raw[meta['dataset_row']]
        original._valid_record(record)
        name = meta['repository'].replace('/', '__') + '-' + str(meta['issue_id'])
        compare_values(record, dict(instance_id=name, repo=meta['repository'], base_commit=meta['before_fix_sha'],
                                   dataset_row_index=meta['dataset_row'], problem_statement=row['body']), name + '.report')
        original.require(row['repo_name'] == meta['repository'] and row['issue_id'] == meta['issue_id']
                         and row['before_fix_sha'] == meta['before_fix_sha']
                         and hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest()
                         == meta['query_sha256'], name + ': original report differs')
        labels = gold[name]
        original.require(labels['gold_files'] == ast.literal_eval(row['updated_files'])
                         and labels['base_commit'] == meta['before_fix_sha'], name + ': gold differs')
        case = run_dir / 'cases' / name
        prediction = original.read_json(case / 'prediction.json')
        terminal = original.read_json(case / 'terminal.json')
        audit = original.read_json(case / 'audit.json')
        original.require(original.read_json(case / 'input.json') == record
                         and prediction == predictions[name], name + ': saved input/prediction differs')
        compare_values(prediction, dict(instance_id=name, base_commit=meta['before_fix_sha']), name + '.prediction')
        compare_values(terminal, dict(instance_id=name, base_commit=meta['before_fix_sha'],
            dataset_row_index=meta['dataset_row'], position=meta['position'], status=prediction['status'],
            identity_sha256=manifest['identity_sha256'], prediction_sha256=original.sha256(case / 'prediction.json'),
            audit_sha256=original.sha256(case / 'audit.json')), name + '.terminal')
        original.require(audit['status'] == 'passed' and audit['instance_id'] == name
                         and audit['prediction_status'] == prediction['status']
                         and audit['verified_ranked_files'] == prediction['ranked_files']
                         and original.digest(audit['artifacts_sha256']) == audit['artifacts_digest_sha256']
                         and prior_cases[name] == {k: v for k, v in audit.items() if k not in ('samples', 'artifacts_sha256')},
                         name + ': prior case audit differs')
        for filename in ('input.json', 'prediction.json'):
            key = f'cases/{name}/{filename}'
            original.require(original.sha256(case / filename) == audit['artifacts_sha256'][key], name + ': artifact differs')
        proof = dict(instance_id=name, prediction_sha256=terminal['prediction_sha256'],
            case_audit_sha256=terminal['audit_sha256'], terminal_sha256=original.sha256(case / 'terminal.json'))
        return prediction, labels, proof

    selected_predictions, selected_gold, proofs = [], [], {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, (meta, result) in enumerate(zip(selected, pool.map(verify_record, selected), strict=True), 1):
            prediction, labels, proof = result
            selected_predictions.append(prediction)
            selected_gold.append(labels)
            proofs[str(meta['position'])] = proof
            if i % 200 == 0 or i == len(selected):
                print(f'Checked {i}/{len(selected)} test reports', flush=True)
    expected = original.independent_metrics(selected_predictions, selected_gold)
    saved = [evaluation[p['instance_id']] for p in selected_predictions]
    compare_values(saved, expected['per_instance'], 'test.evaluation')
    differences = [dict(instance_id=r['instance_id'], field=k, saved=a[k], independent=v,
                        absolute_difference=abs(a[k]-v))
                   for a, r in zip(saved, expected['per_instance'], strict=True)
                   for k, v in r.items() if a[k] != v]
    metric_rows = score_test(selected_predictions, selected_gold)
    samples = [dict(meta, status=p['status'], gold=g['gold_files'],
                    ranking=p['ranked_files'] if p['status'] == 'ok' else [])
               for meta, p, g in zip(selected, selected_predictions, selected_gold, strict=True)]
    summary = protocol.summarize('test', samples)
    for metric, field in FIELDS.items():
        compare_values(summary['metrics'][metric], mean(r[field] for r in metric_rows), metric)
    original.require(all(original.sha256(ROOT / p) == checksum for p, checksum in sources.items()),
                     'Inputs changed during test verification')
    output.mkdir(parents=True)
    write(output / 'test1294.json', summary)
    rows = [dict(meta, status=p['status'], **{k: m[v] for k, v in FIELDS.items()})
            for meta, p, m in zip(selected, selected_predictions, metric_rows, strict=True)]
    with (output / 'test-cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(output / 'verification.json', dict(status='passed', scope='frozen_test1294', full_run_audited=False,
        checked_at=datetime.now(timezone.utc).isoformat(), run_dir=str(run_dir),
        identity_sha256=manifest['identity_sha256'], reports=1294, successful=summary['successful'],
        failed=summary['failed'], pending=0, original_full_audit_status=prior['status'],
        checks=['frozen split and original report/label identities', 'saved inputs, predictions and terminal hashes',
                'existing case audits and prior full-audit case receipts',
                'independent per-report scores, failure zeroes and @10 metrics'],
        correction='Ordered lists compared recursively; float rel_tol=1e-10, abs_tol=1e-12; discrete values exact',
        numeric_differences=differences, sources=sources, cases=proofs,
        files={name: original.sha256(output / name) for name in ('test1294.json', 'test-cases.csv')}))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/locagent/20261211_full_swe/run')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(args.run_dir, args.output)
