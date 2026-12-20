"""Frozen report identities, original outcomes and append-only recovery receipts."""
import json
from pathlib import Path

from ..snapshot import sha256_file
from ..swe_protocol import IDENTITY, SWEProtocol
from ..utils import digest

ROOT = Path(__file__).resolve().parents[3]
RUNS = {
    'swe-locagent': 'locagent/20261211_full_swe/run',
    'swe-agentless': 'agentless/20261209_gpu_v2/full2294',
    'swe-rrl': 'rrl/full2294-20261119',
    'swe-cosil': 'igsil/full2294-20261118',
    'ghrb-agentless': 'ghrb_java_adaptations/20261214_v1/agentless',
    'ghrb-cosil': 'ghrb_external/20261203_v1/igsil',
    'ghrb-rrl': 'ghrb_external/20261203_v1/rrl',
}
GHRB = ROOT / 'results/ghrb_external/20261203_v1/selection.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, checksum=None):
    if checksum:
        require(sha256_file(path) == checksum, f'Artifact changed: {path}')
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def reports(dataset):
    if dataset == 'swe':
        return SWEProtocol().reports('test')
    manifest = read(GHRB)
    rows = manifest['samples']
    require(dataset == 'ghrb' and len(rows) == 134 and
            digest(rows) == manifest['selection_sha256'] ==
            'b0edcece116f995083249361ac98707eecef05a08fa907fddae5762902270335', 'GHRB selection changed')
    return [{key: row[key] for key in (*IDENTITY, 'query_sha256')} for row in rows]


def instance(row):
    return row['repository'].replace('/', '__') + '-' + str(row['issue_id'])


def originals(job):
    """Yield only test identities and their baseline outcomes, never gold labels."""
    dataset, method = job.split('-')
    run = ROOT / 'results' / RUNS[job]
    if method == 'locagent':
        verification = read(ROOT / 'docs/locagent/verification.json')
        path = run / 'predictions.jsonl'
        require(verification['status'] == 'passed' and
                sha256_file(path) == verification['sources'][str(path.resolve())], 'LocAgent predictions changed')
        records = [json.loads(line) for line in path.read_text().splitlines()]
    else:
        records = read(run / 'samples.json')
    require(len(records) == (2294 if dataset == 'swe' else 134), 'Incomplete prior experiment')
    for row in reports(dataset):
        old = records[row['position'] - 1]
        if method == 'locagent':
            require(old['instance_id'] == instance(row) and old['base_commit'] == row['before_fix_sha'],
                    'LocAgent identity mismatch')
        else:
            require(all(old[k] == row[k] for k in IDENTITY), 'Prior sample identity mismatch')
        require(old['status'] in ('ok', 'failed'), 'Pending prior sample')
        yield row, old


def check_query(row, query):
    require(query.strip() and digest({'body': query}) == row['query_sha256'], 'Original report changed')


def sealed(path, value):
    if path.exists():
        require(read(path) == value, f'Resume mismatch: {path}')
    else:
        write(path, value)
