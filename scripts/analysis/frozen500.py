"""Inputs shared by the historical SWE 500-report comparison scripts."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / 'results'
FULL_SELECTION = PROJECT / 'configs/experiments/selections/crossproject_500_seed20261111.json'
BM25 = RESULTS / 'recall_baselines/20261112_L0_S0_H0_500'
C3 = RESULTS / 'chunk_ablation_reranking/20261112_C2_C3_500/C3'
RRL_CPU = RESULTS / 'rrl/crossproject500-cpu-retry-20261116'
RRL_GPU = RESULTS / 'rrl/crossproject500-gpu1-remaining-20261116'
IDENTITY = ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def key(entry):
    return tuple(entry[field] for field in IDENTITY)


def load_selection():
    selection = read(FULL_SELECTION)
    entries = selection['samples']
    if len(entries) != 500 or len({key(row) for row in entries}) != 500:
        raise ValueError('Expected 500 distinct frozen reports')
    return selection


def l0_case(position):
    return read(BM25 / f'L0/{position:03d}/result.json')


def rrl_case(position):
    # Both partitions number their cases from 1.
    return (RRL_CPU, position) if position <= 3 else (RRL_GPU, position - 3)


def controls():
    cpu = read(RRL_CPU / 'samples.json')
    gpu = read(RRL_GPU / 'samples.json')
    if len(cpu) != 3 or len(gpu) != 497:
        raise ValueError('Expected 3 CPU and 497 GPU RRL cases')
    return {'C3': read(C3 / 'samples.json'), 'RRL': cpu + gpu}


def validate_order(name, records, entries):
    if len(records) != len(entries):
        raise ValueError(f'Incomplete or extra records for {name}')
    for position, (record, entry) in enumerate(zip(records, entries), 1):
        if key(record) != key(entry):
            raise ValueError(f'{name} identity mismatch at {position}')
        if record['status'] not in ('ok', 'failed'):
            raise ValueError(f'Unexpected {name} status at {position}')


def outcome(left, right):
    delta = left - right
    return 'win' if delta > 1e-12 else 'loss' if delta < -1e-12 else 'tie'
