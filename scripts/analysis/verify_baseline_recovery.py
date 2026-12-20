"""Rebuild test rankings from frozen successes and complete, verified failure-only patches."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import lru_cache
import hashlib
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from bug_localization.recovery.common import (
    GHRB, RUNS, check_query, digest, originals, read, reports, require, sha256_file, write)
from bug_localization.recovery.inference import BINARY, CONTEXT, MODELS
from bug_localization.swe_protocol import IDENTITY, FIELDS, SWEProtocol, score_ranking

NAMES = dict(locagent='LocAgent', rrl='RRL', agentless='Agentless', cosil='CoSIL')
LIMITS = dict(rrl=10, agentless=6, cosil=5)
TABLES = {'swe': ROOT / 'docs/e5-supplement/p0/test-cases.csv',
          'ghrb': ROOT / 'docs/e5-supplement/p2/ghrb-cases.csv'}


@lru_cache(maxsize=2)
def labels(dataset):
    if dataset == 'swe':
        return {r['position']: r['gold'] for r in SWEProtocol().verify_source()['test']}
    from datasets import load_from_disk
    data = load_from_disk(str(ROOT / 'datasets/ghrb_formatted'))['test']
    result = {}
    for row, meta, raw in zip(reports(dataset), read(GHRB)['samples'], data, strict=True):
        check_query(row, raw['body'])
        require((row['repository'], row['issue_id'], row['before_fix_sha']) ==
                (raw['repo_name'], raw['issue_id'], raw['before_fix_sha']) and
                hashlib.sha256(raw['updated_files'].encode()).hexdigest() == meta['labels_sha256'],
                'GHRB report or original labels changed')
        result[row['position']] = ast.literal_eval(raw['updated_files'])
    return result


def validate_ranking(ranked, method, status, *, recovered):
    require(isinstance(ranked, list) and all(isinstance(p, str) and p and not Path(p).is_absolute()
            and '..' not in Path(p).parts for p in ranked) and len(set(ranked)) == len(ranked),
            'Invalid or duplicate file ranking')
    require(len(ranked) <= LIMITS.get(method, len(ranked)), 'Method-specific file limit exceeded')
    require((status == 'ok' and (ranked or not recovered)) or (status == 'failed' and not ranked),
            'Pending status, empty recovery or nonzero failure')


def baseline(run, method, row, old, gold):
    if old['status'] == 'failed':
        return []
    if method == 'locagent':
        return old['ranked_files']
    path = run / old['result_file']
    require(path.resolve().is_relative_to(run.resolve()), 'Invalid result path')
    saved = read(path, old.get('result_sha256'))
    require(all(saved[k] == row[k] for k in IDENTITY) and saved['gold_files'] == gold
            and saved['metrics'] == old['metrics'], 'Prior prediction changed')
    return saved['ranking']


def verify_prediction(case, row):
    pred = read(case / 'prediction.json')
    require(pred['report'] == row, 'Recovery report mismatch')
    observed = {p.name: sha256_file(p) for p in case.glob('*.json') if p.name != 'prediction.json'}
    require(observed == pred['evidence'], f'Changed request or inference evidence in {case}')
    return pred


def trace(case, pred, gold):
    """Only expose counts, hit ranks and checksums in the portable correction file."""
    labels = set(gold)
    hits = [i for i, file in enumerate(pred['ranking'][:10], 1) if file in labels]
    usage = []
    for name in pred['evidence']:
        if name not in ('retrieval.json', 'routes.json', 'reformulation.json'):
            usage.append(read(case / name)['response']['usage'])
    return dict(gold_count=len(labels), hit_ranks=hits, calls=len(usage),
                prompt_tokens=sum(u['prompt_tokens'] for u in usage),
                completion_tokens=sum(u['completion_tokens'] for u in usage))


def check_run(folder, job, failed):
    manifest = read(folder / 'manifest.json')
    require(manifest['job'] == job and manifest['original_sha256'] == digest(failed)
            and manifest['failed'] == [r for r, _ in failed], 'Different original failures')
    package = ROOT / 'src/bug_localization/recovery'
    for name, sha in manifest['implementation'].items():
        path = (package / name).resolve()
        require(path.is_relative_to(package.parent) and sha256_file(path) == sha, f'Implementation changed: {name}')
    method = job.split('-')[1]
    model = method if method in ('agentless', 'locagent') else 'coder'
    server = read(folder / 'server.json')
    cmd = server['command']
    expected = {'-m': str((ROOT / MODELS[model][0]).resolve()), '--alias': model,
                '--host': '127.0.0.1', '-c': str(CONTEXT), '-np': '1'}
    require(server['model_sha256'] == MODELS[model][1] and server['binary_sha256'] == sha256_file(BINARY)
            and '--no-context-shift' in cmd and all(cmd[cmd.index(k) + 1] == v for k, v in expected.items()),
            'Wrong model, server or context settings')
    actual = {p.parent.name for p in (folder / 'cases').glob('*/prediction.json')}
    require(actual == {f'{row["position"]:04d}' for row, _ in failed}, 'Missing or extra recovery records')


def summarize(records, status_key):
    return dict(n=len(records), failed=sum(r[status_key] == 'failed' for r in records),
                **{k: mean(r['metrics'][k] if r[status_key] == 'ok' else 0 for r in records) for k in FIELDS})


def verify(job, root, *, original_only=False):
    dataset, method = job.split('-')
    folder = root / job
    run = ROOT / 'results' / RUNS[job]
    original = list(originals(job))
    failed = [(row, old) for row, old in original if old['status'] == 'failed']
    if not original_only:
        check_run(folder, job, failed)
        from bug_localization.recovery.audit import verifier
        check = verifier(job, root)
    gold = labels(dataset)
    with TABLES[dataset].open() as f:
        published = list(csv.DictReader(f))
    if method == 'locagent':
        with (ROOT / 'docs/locagent/test-cases.csv').open() as f:
            published = list(csv.DictReader(f))

    def existing(pair):
        row, old = pair
        return baseline(run, method, row, old, gold[row['position']])

    results = []
    with ThreadPoolExecutor(4) as pool:
        for (row, old), ranking, ref in zip(original, pool.map(existing, original), published, strict=True):
            pos = row['position']
            status = old['status']
            validate_ranking(ranking, method, status, recovered=False)
            prior = score_ranking(status, ranking, gold[pos])
            if status == 'ok' and 'metrics' in old:
                require(all(prior[k] == old['metrics'][v] for k, v in FIELDS.items()), 'Old score differs')
            old_ap = ref['MAP@10'] if method == 'locagent' else ref[NAMES[method] + '_AP']
            old_failed = ref['status'] == 'failed' if method == 'locagent' else ref[NAMES[method] + '_failed'] == '1'
            require(all(str(row[k]) == ref[k] for k in ('position', 'dataset_row', 'repository', 'issue_id'))
                    and abs(float(old_ap) - prior['MAP@10']) <= 1e-12 and old_failed == (status == 'failed'),
                    f'Original scores differ from published results at {pos}')
            details = {}
            if status == 'failed' and not original_only:
                case = folder / 'cases' / f'{pos:04d}'
                pred = verify_prediction(case, row)
                status, ranking = pred['status'], pred['ranking']
                validate_ranking(ranking, method, status, recovered=True)
                if status == 'ok':
                    check(case, row, old, pred)
                details = dict(**trace(case, pred, gold[pos]),
                               original_error=old.get('error', pred.get('recovery_reasons')),
                               prediction_sha256=sha256_file(case / 'prediction.json'))
                if status == 'failed':
                    details['error'] = pred['error']
            scores = score_ranking(status, ranking, gold[pos])
            results.append(dict(**row, previous=old['status'], status=status, ranking=ranking,
                                metrics=scores, **details))
    before, after = summarize(results, 'previous'), summarize(results, 'status')
    print(job, before, '->', after, flush=True)
    if not original_only:
        write(root / 'assessment' / (job + '.json'), dict(
            job=job, before=before, after=after, rows=results,
            original_sha256=sha256_file(run / ('predictions.jsonl' if method == 'locagent' else 'samples.json')),
            manifest_sha256=sha256_file(folder / 'manifest.json'), server_sha256=sha256_file(folder / 'server.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--job', choices=RUNS, required=True)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--original-only', action='store_true')
    stage.add_argument('--chunks-only', action='store_true', help='Check all cached Agentless texts against source')
    args = parser.parse_args()
    if args.chunks_only:
        from bug_localization.recovery.audit import verify_chunks
        verify_chunks(args.input.resolve(), args.job)
    else:
        verify(args.job, args.input.resolve(), original_only=args.original_only)
