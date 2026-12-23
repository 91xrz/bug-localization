"""Build only S2 on the original SWE test partition and score it with frozen E5."""
import argparse
import csv

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .common import WORK, check, reports
from .infer import MAIN, PRED, settings

CONFIG = ROOT/'configs/s2-supplement.json'
PLAN = read_json(CONFIG)
GROUP = PLAN['name']
COHORT = WORK/'retrieval/S2/test/complete.json'
AUDIT = WORK/'audit/S2-test.json'
SCORES = PRED/'S2/test'/MAIN/'complete.json'


def preflight(*, index=True):
    check((PLAN['split'], PLAN['mode'], PLAN['rerank_mode'], PLAN['main'], PLAN['epoch']) ==
          ('test', 'S2', 'S3', MAIN, 3), 'Unexpected S2 plan')
    for rel, expected in PLAN['input_sha256'].items():
        check(sha256_file(ROOT/rel) == expected, rel)
    manifest = read_json(ROOT/'results/blranker/manifest.json')['sha256']
    for path in ('configs/blranker.yaml', 'configs/blranker-analysis.yaml',
                 'results/blranker/audit/model-files.csv', 'results/blranker/audit/retrieval.csv',
                 'results/blranker/audit/identities.csv', 'results/blranker/cases/test-metrics.csv',
                 'results/blranker/rq3/prefix.csv', 'results/blranker/rq3/paired-components.csv'):
        check(sha256_file(ROOT/path) == manifest[path], path)
    _, adapter = settings('S2', 'test', MAIN)
    check(adapter == PLAN['input_sha256'][f'artifacts/single/models/{MAIN}/epoch3/adapter.safetensors'],
          'Unexpected E5 adapter')
    rows = reports('test')
    check(len(rows) == PLAN['reports'] == 1294, 'SWE test cohort')
    if index:
        from .chunks import fingerprint, load_chunks, render
        for rel, expected in PLAN['index_sha256'].items():
            check(sha256_file(ROOT/rel) == expected, rel)
        check(read_json(WORK/'chunks/test.json')['fingerprint'] == fingerprint, 'S3 partition')
        with (ROOT/'results/blranker/audit/model-files.csv').open() as stream:
            for record in csv.DictReader(stream):
                if record['model'] in ('Qwen3-Embedding-0.6B', 'Qwen3-Reranker-0.6B'):
                    path = ROOT/'models'/record['model']/record['file']
                    check(sha256_file(path) == record['sha256'], path)
        sample = sorted({key for row in rows for key in row['files'].values()})[:32]
        for key in sample:
            for doc in load_chunks(key):
                fields = doc['structure']['clipped_fields']
                text = f"Path: {fields['path']}\nClass: {fields['class']}\n\n{doc['code']}"
                s2 = render(doc, 'S2')
                check(s2['index_text'] == text and s2['rerank_text'] == render(doc, 'S3')['index_text']
                      and s2['chunk_id'] == doc['chunk_id'], key)
    print('Checked SWE test inputs, fixed S3 partition and frozen E5.', flush=True)


def run(device):
    from .runner import PY, execute
    preflight()
    execute('index-S2', ['bash', 'scripts/blranker_index.sh', 'S2', 'test'], COHORT, device)
    execute('audit-S2-test', [PY, '-m', 'hyrer.single.audit', 'S2', 'test'], AUDIT)
    proof = read_json(AUDIT)
    check(proof['cohort_sha256'] == sha256_file(COHORT) and
          proof['success'] == PLAN['reports'] and proof['failed'] == 0, AUDIT)
    execute('eval-S2-test-'+MAIN, [PY, '-m', 'hyrer.single.infer', 'S2', 'test', MAIN], SCORES, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        preflight()
    else:
        run(args.device)
