"""Collect verified rankings for the fixed test sets, without modifying any original run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re

from verify_baseline_recovery import (FIELDS, IDENTITY, NAMES, ROOT, RUNS, digest, labels, read,
                                      reports, require, score_ranking, sha256_file, write)

from bug_localization.agentless_core import combine_rankings
from bug_localization.recovery.common import instance
from bug_localization.recovery.inputs import snapshot
from bug_localization.swe_protocol import SWEProtocol
from audit_locagent_full import fuse_files, localization_file_inventory

OUT = ROOT / '.runtime/external-top10-v1'
RECOVERY = ROOT / '.runtime/baseline-recovery-v1'
SINGLE = ROOT / '.runtime/blranker-single-retrieval/artifacts/single/predictions/S3'
SINGLE_SHA = {'swe': 'b1148247b85b8aac97c886596f61d40d232aeff937188298f2a039758aee75b2',
              'ghrb': '0f0a610559daf7dd3284214a5d8a454b34dbdc5a45fe2b3cb084b94ac4d1165b'}
SOURCES = {
    'swe': {'BM25': 'recall_full/20261118_swe2294_v2/L0',
            'GenLoc42': 'genloc/20261209_full_swe/seed42',
            'GenLoc43': 'genloc/20261209_full_swe/seed43',
            'BLAgent': 'blagent/recovery-20261118/dual-v4/full2294'},
    'ghrb': {'BM25': 'ghrb_java_adaptations/20261214_v1/bm25',
             'GenLoc42': 'ghrb_java_adaptations/20261214_v1/genloc',
             'BLAgent': 'ghrb_external/20261203_v1/blagent'}
}


def match(a, b, fields=IDENTITY):
    require(all(a[k] == b[k] for k in fields), f'Unpaired file ranking at {b["position"]}')


def outcome(status, ranking):
    require(status in ('failed', 'ok') and (status == 'ok' or ranking == [])
            and len(ranking) == len(set(ranking)) and all(isinstance(p, str) and p for p in ranking),
            'Pending result, nonempty failure or duplicate paths')
    return ranking if status == 'ok' else None


def saved_run(dataset, rows, name, path):
    """Load an original, checksum-bound trace for every successful report."""
    folder = ROOT / 'results' / path
    samples = read(folder / 'samples.json')
    if dataset == 'swe':
        SWEProtocol().summarize('test', samples)
    else:
        require(len(samples) == len(rows), 'Incomplete Java results')
    base = folder.parent if name == 'BM25' and dataset == 'swe' else folder

    def load(row):
        sample = samples[row['position'] - 1]
        match(sample, row)
        if sample['status'] == 'failed':
            return None
        rel = sample.get('result_file', f'cases/{row["position"]:04d}/result.json')
        target = base / rel
        require(target.resolve().is_relative_to(base.resolve()), 'Invalid result path')
        data = read(target, sample['result_sha256'])
        match(data, row)
        order = [p['file_path'] if isinstance(p, dict) else p for p in data['ranking']]
        new = score_ranking(sample['status'], order, row['gold'])
        require(all(abs(new[k] - sample['metrics'][v]) < 1e-12 for k, v in FIELDS.items()),
                f'Different {name} metrics at {target}')
        if name == 'Agentless':
            return data
        if name.startswith('GenLoc') or name == 'BLAgent':
            pool = {p['file_path'] for p in data['candidate_files']}
            source = data['initial_ranking'] if name.startswith('GenLoc') else data['candidates']
            require(set(source) <= pool, 'Off-pool retrieval')
            row['tails'][name] = source[:10]
        return outcome(sample['status'], order)

    with ThreadPoolExecutor(4) as pool:
        yield from pool.map(load, rows)


def collect_recovered(dataset, rows):
    receipt = read(ROOT / 'docs/baseline-recovery/verification.json')
    require(receipt['status'] == 'passed', 'Invalid recovery verification')
    for job, path in RUNS.items():
        ds, method = job.split('-')
        if dataset != ds:
            continue
        name = NAMES[method]
        review = read(RECOVERY / 'assessment' / (job + '.json'), receipt['jobs'][job]['assessment_sha256'])
        require(job == review['job'], 'Wrong recovery assessment')
        traces = saved_run(dataset, rows, name, path) if name == 'Agentless' else None
        if name == 'RRL':
            samples = read(ROOT / 'results' / path / 'samples.json')
        for row, case in zip(rows, review['rows'], strict=True):
            match(case, row, (*IDENTITY, 'query_sha256'))
            rank = outcome(case['status'], case['ranking'])
            require(score_ranking(case['status'], case['ranking'], row['gold']) == case['metrics'],
                    f'Unverified recovery score for {job}')
            require(case['previous'] in ('failed', 'ok') and case['status'] == 'ok', job)
            row['original'][name] = rank if case['previous'] == 'ok' else None
            if case['previous'] == 'failed':
                row['retries'][name] = rank
            if name == 'RRL' and len(rank) < 10:
                pos = row['position']
                if case['previous'] == 'failed':
                    data = read(RECOVERY / job / 'cases' / f'{pos:04d}' / 'prediction.json', case['prediction_sha256'])
                    match(data['report'], row)
                else:
                    data = read(ROOT / 'results' / path / samples[pos-1]['result_file'])
                    match(data, row)
                require(data['ranking'] == rank, 'Wrong RRL trace')
                files = data['bm25_results']['files']
                pool = snapshot(row, dataset == 'ghrb')[1]['files']
                require(set(files) <= pool.keys(), 'Invalid RRL retrieval path')
                row['tails'][name] = files[:10]
            if traces is None:
                continue
            data = next(traces)
            require((data is None) == (case['previous'] == 'failed'), 'Different Agentless failure set')
            if data is None:
                folder = RECOVERY / job / 'cases' / f'{row["position"]:04d}'
                data = read(folder / 'prediction.json', case['prediction_sha256'])
                match(data['report'], row, (*IDENTITY, 'query_sha256'))
                candidates = read(folder / 'routes.json', data['evidence']['routes.json'])['candidates_sha256']
            else:
                candidates = digest(data['candidate_files'])
            model = data['model_ranking']
            retrieval = data['retrieval_ranking']
            require(combine_rankings(model, retrieval, 3) == rank == data['ranking'], 'Wrong Agentless routes')
            row.update(model=model, retrieval=retrieval, candidates_sha256=candidates)
        print(dataset, name, 'verified', len(rows), flush=True)


def observed_files(calls, allowed):
    """One vote per tool result and path. Preserve the observation's own first-mention order."""
    return [list(dict.fromkeys(p for p in re.findall(r'[\w./-]+\.py\b', call['observation'])
                               if p in allowed)) for call in calls if call['status'] == 'ok']


def collect_locagent(rows):
    """Project modules, entities and then actual tool observations to eligible source files."""
    path = ROOT / 'results' / RUNS['swe-locagent'] / 'predictions.jsonl'
    verified = read(ROOT / 'docs/locagent/verification.json')
    require(sha256_file(path) == verified['sources'][str(path.resolve())], 'LocAgent outputs changed')
    lines = path.read_text().splitlines()
    def load(row):
        case = json.loads(lines[row['position'] - 1])
        require(case['instance_id'] == instance(row) and case['base_commit'] == row['before_fix_sha']
                and (case['status'] == 'failed') == ('LocAgent' in row['retries']), 'Wrong LocAgent report')
        base = Path('cases') / instance(row)
        receipt = verified['cases'][str(row['position'])]
        audit = read(path.parent / base / 'audit.json', receipt['case_audit_sha256'])
        require(audit['status'] == 'passed' and audit['instance_id'] == instance(row), 'Wrong LocAgent audit')
        files = snapshot(row, False)[1]['files']
        allowed = set(localization_file_inventory([p for p in files if p.endswith('.py')]))
        order = []
        # Partial predictions on failed cases are ineligible. Tool history is available for both trajectories.
        if case['status'] == 'ok':
            require(case['ranked_files'] == row['original']['LocAgent'], 'LocAgent file order changed')
            order = [p.split(':')[0] for p in case['ranked_modules'] + case['ranked_entities']
                     if p.split(':')[0] in allowed]
        if len(set(order)) < 10:
            observed = []
            for sample in range(2):
                rel = base / f'sample_{sample:02d}' / 'trajectory.json'
                trace = read(path.parent / rel, audit['artifacts_sha256'][str(rel)])
                observed.extend(observed_files(trace['tool_calls'], allowed))
            order.extend(fuse_files(observed))
        return list(dict.fromkeys(order))[:10]

    with ThreadPoolExecutor(4) as pool:
        for row, paths in zip(rows, pool.map(load, rows), strict=True):
            row['tails']['LocAgent'] = paths


def collect_hyrer(dataset, rows):
    reg = read(ROOT / 'configs/baselines/current_abc.json')
    cfg = read(ROOT / reg['definition'], reg['definition_sha256'])
    if dataset == 'swe':
        folder = ROOT / cfg['bundle']
        files = read(folder / 'manifest.json', cfg['manifest_sha256'])
        meta = read(folder / 'data/test.json', files['data/test.json'])
    else:
        folder = ROOT / 'results/e5_supplement/v1/ghrb'
        files = read(ROOT / 'docs/e5-supplement/p2/ghrb-audit.json')['cases']
    for i, row in enumerate(rows):
        key = f'{row["position"]:04d}.json'
        if dataset == 'swe':
            match(meta[i], row, (*IDENTITY, 'query_sha256', 'gold'))
            name = 'predictions/test/cases/' + key
            record = read(folder / name, files[name])
            require(record['identity']['seed'] == reg['seed'] and record['identity']['method'] == 'E5'
                    and record['identity']['input'] == meta[i]['input_sha256'], 'Wrong E5 seed/input')
        else:
            record = read(folder / 'predictions' / key, files[key])
            data = read(folder / 'inputs' / key, record['identity']['input'])
            match(data['identity']['meta'], row)
            require(record['identity']['model'] == cfg['C']['adapter_sha256'], 'Different Java E5 model')
        row['original']['E5'] = outcome(record['status'], record['ranking'])


def collect_single(dataset, rows, single):
    folder = single / ('test' if dataset == 'swe' else 'ghrb') / 'E5-20261203'
    manifest = read(folder / 'complete.json', SINGLE_SHA[dataset])
    protocol = read(folder / 'protocol.json', manifest['protocol_sha256'])
    require(protocol['mode'] == 'S3' and protocol['model'] == 'E5-20261203', 'Wrong BLRanker run')
    for row, expected in zip(rows, manifest['case_sha256'], strict=True):
        path = folder / 'cases' / f'{row["dataset_row"]:04d}.json.gz'
        require(sha256_file(path) == expected, 'BLRanker case changed')
        with gzip.open(path) as f:
            case = json.load(f)
        match(case['identity'], row, (*IDENTITY[1:], 'query_sha256'))
        require(case['model'] == protocol['model'] and case['context'] == manifest['context'],
                'BLRanker protocol mismatch')
        pred = case['prediction']
        row['original']['BLRanker'] = outcome(pred['status'], pred['ranking'])


def collect(dataset, output, single):
    gold = labels(dataset)
    rows = [dict(r, gold=gold[r['position']], original={}, retries={}, tails={}) for r in reports(dataset)]
    collect_hyrer(dataset, rows)
    collect_single(dataset, rows, single)
    print(dataset, 'both baselines verified', flush=True)
    collect_recovered(dataset, rows)
    if dataset == 'swe':
        collect_locagent(rows)
    for name, path in SOURCES[dataset].items():
        for row, rank in zip(rows, saved_run(dataset, rows, name, path), strict=True):
            row['original'][name] = rank
        print(dataset, name, 'verified', len(rows), flush=True)
    write(output / 'saved' / (dataset + '.json'), dict(rows=rows, sha256=digest(rows)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--single', type=Path, default=SINGLE)
    p.add_argument('--dataset', choices=['swe', 'ghrb', 'both'], default='both')
    args = p.parse_args()
    for ds in (['ghrb', 'swe'] if args.dataset == 'both' else [args.dataset]):
        collect(ds, args.output, args.single)
