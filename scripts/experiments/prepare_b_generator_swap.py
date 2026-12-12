"""Freeze inputs for the full SWE B-generator replacement experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.batch import write_json
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file
from run_direct_hypothesis import PROMPT_DIRECT


def frozen(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Frozen input differs: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def prepare(config_path):
    from datasets import load_from_disk
    config = json.loads(config_path.read_text())
    output = ROOT / config['output']
    recall = ROOT / config['reference_recall']
    selection = json.loads((recall / 'selection.json').read_text())
    data = load_from_disk(str(ROOT / 'datasets' / config['dataset']))[config['split']]
    assert len(data) == len(selection['samples']) == config['expected_samples'] == 2294
    assert selection['selection_sha256'] == digest(selection['samples'])
    assert selection['dataset_metadata_sha256'] == sha256_file(ROOT / 'datasets' / config['dataset'] / config['split'] / 'dataset_info.json')
    for index, entry in enumerate(selection['samples']):
        row = data[index]
        expected = {'position': index + 1, 'dataset_row': index, 'repository': row['repo_name'],
                    'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
                    'query_sha256': hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(str(row['updated_files']).encode()).hexdigest()}
        if entry != expected:
            raise ValueError('Original report/selection mismatch')
    frozen(output / 'selection.json', selection)
    smoke_repositories = ['astropy/astropy', 'psf/requests', 'pytest-dev/pytest']
    smoke = [next(row for row in selection['samples'] if row['repository'] == repo) for repo in smoke_repositories]
    frozen(output / 'smoke_selection.json', {'samples': smoke, 'positions': [r['position'] for r in smoke],
        'selection_rule': 'First original dataset row of three predetermined projects; execution verification only',
        'full_selection_sha256': selection['selection_sha256']})
    frozen(output / 'experiment_plan.json', {
        'config': config, 'selection_sha256': selection['selection_sha256'],
        'prompt': PROMPT_DIRECT, 'prompt_sha256': hashlib.sha256(PROMPT_DIRECT.encode()).hexdigest(),
        'reference': 'Qwen3-8B BF16 original report-only functional hypothesis, existing full2294 artifacts',
        'arms': list(config['arms']), 'execution': ['generate', 'retrieve', 'score', 'evaluate'],
        'query_input': 'Only original_report=body; no code, labels, candidate rankings or enriched OB/EB/S2R',
        'template_policy': 'Native model chat template tokenized once; same semantic prompt and JSON payload; avoid duplicate BOS',
        'termination_policy': 'Use each local generation config EOS set; preserve first output and mark malformed/truncated output as failed',
        'retrieval_policy': 'Freeze A, full2294 code vectors and scoring backend; new B query and chunk scores per replacement',
        'downstream_policy': 'Recompute A50 union B50 anchors/IDF, AB top50, mixed evidence and arm-specific Max head10; raw .75z+.25u+4p',
        'inference_scope': '2294 attempted per model. Smoke cases remain in the full cohort and are reused after verified completion.',
        'reporting_policy': config['reporting_policy'],
        'historical_boundary': 'Existing historical cohorts; no claim of new blind evaluation. This uses frozen 0.6B raw C, not a future distilled model.',
        'inputs_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in (
            config_path, recall / 'selection.json', recall / 'protocol.json', recall / 'paired_protocol.json',
            ROOT / config['reference_raw'] / 'protocol.json', ROOT / config['reference_raw'] / 'verification.json',
            ROOT / 'scripts/experiments/run_direct_hypothesis.py', ROOT / 'src/bug_localization/report_hypothesis.py')},
    })
    print(json.dumps({'output': str(output), 'reports': len(data), 'smoke_positions': [r['position'] for r in smoke]}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/b_generator_swap_20261204.json')
    prepare(parser.parse_args().config.resolve())
