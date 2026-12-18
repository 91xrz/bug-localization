"""Rebuild SWE test retrieval from frozen chunk scores and pre-fix source, without model calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]

from bug_localization.aggregation import aggregate_chunk_scores
from bug_localization.current_b import load_current
from bug_localization.lightweight_hypothesis import rank_variants
from bug_localization.rghr import test_role
from bug_localization.swe_protocol import CONFIG_SHA256, SWEProtocol
from prepare_shared_lora import REF, snapshot_symbols
from scripts.analysis.sweep_current_ab import BASE, features, rank, read, save, sha

BASELINE = ROOT / 'configs/baselines/shared_lora_distillation_v1.json'
RAW = ROOT / 'results/b_lightweight/20261122_v1/inputs'
HISTORICAL = {'RRF60': 'current_RRF60', 'interleave': 'balanced_pool_Border',
              'old_no_structure': 'score_a0.5_e0', 'H0_structure': 'B50_anchor_e0.5',
              'old_AB': 'score_a0.5_e0.5'}
CURRENT = {'no_structure': (.5, 0), 'no_A_score': (0, .5), 'no_B_score': (1, .5), 'AB': BASE}
INDEPENDENT = ('L0', 'A', 'A_filtered')
METHODS = (*INDEPENDENT, 'H0', *HISTORICAL, 'B', *CURRENT, 'ABC')
CONTRASTS = [('H0', 'A'), ('B', 'H0'), ('B', 'A_filtered'), ('B', 'A'),
             ('AB', 'A'), ('AB', 'B'), ('AB', 'no_structure'), ('AB', 'no_A_score'),
             ('AB', 'no_B_score'), ('old_AB', 'RRF60'), ('ABC', 'AB')]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rebuild(record, meta, gold):
    data = read(REF / record['result_file'], record['result_sha256'])
    check(all(data[k] == v for k, v in meta.items()) and data['status'] == 'ok'
          and data['candidate_fingerprint'] == record['candidate_fingerprint']
          and data['ground_truth'] == record['ground_truth'] == gold, f"Changed input {record['result_file']}")
    saved = [{k: row[k] for k in ('file_path', 'rank', 'score')} for row in data['ranking']]
    if 'assets' not in record:  # L0 stored only the lexical top ten.
        return saved
    check(data['assets'] == record['assets'] and data['file_aggregation'] == 'max', 'Changed AST64 input')
    by_file = aggregate_chunk_scores(data['chunk_scores'])['max']
    result = [dict(file_path=r['file_path'], rank=r['rank'], score=1 + r['score']) for r in by_file]
    check(result == saved, f"Max replay mismatch at {record['result_file']}")
    return result


def paths(rows):
    return [r['file_path'] for r in rows]


def replay(item):
    meta, gold, sources, bundle, inp_sha, abc_sha = item
    key = f"{meta['position']:04d}"
    inp = read(bundle / f'inputs/{key}.json', inp_sha)
    abc = read(bundle / f'test/E3/cases/{key}.json', abc_sha)
    status = sources['H0']['status']
    check(all(inp[k] == v for k, v in meta.items()) and inp['status'] == abc['status'] == status
          and abc['identity']['input'] == inp_sha and abc['identity']['arm'] == 'E3'
          and abc['identity']['split'] == 'test', f'Unpaired E3 source at {key}')
    a = rebuild(sources['S0'], meta, gold)
    ordered = paths(a)
    ranks = dict.fromkeys(METHODS, [])
    ranks.update(L0=paths(rebuild(sources['L0'], meta, gold)), A=ordered[:50],
                 A_filtered=[p for p in ordered if not test_role(p)][:50], ABC=abc['ranking'])
    if status == 'ok':
        b = rebuild(sources['H0'], meta, gold)
        raw = read(RAW / f'{key}.json', inp['retrieval_sha256'])
        check(all(raw['sample'][k] == v for k, v in meta.items()) and raw['a'] == a and raw['b'] == b
              and inp['source_sha256'] == [sources[m]['result_sha256'] for m in ('S0', 'H0')]
              and sources['S0']['assets'] == sources['H0']['assets'], f'Unpaired rankings at {key}')
        old = rank_variants(a, b, raw['anchor'], [0, .5], [0, .5])
        ranks.update({name: old[column] for name, column in HISTORICAL.items()})
        ranks['H0'] = old['B']
        body = read(REF / f'generation/{key}.json')['payload']['original_report']
        check(hashlib.sha256(json.dumps({'body': body}, sort_keys=True).encode()).hexdigest()
              == meta['query_sha256'], f'Changed body at {key}')
        symbols = snapshot_symbols(REF / sources['S0']['assets'], a, b)
        reference = dict(B=inp['B'], AB=inp['paths'], prior=inp['prior'])
        rows = features(a, b, body, symbols, reference)
        ranks['B'] = [p for p in paths(b) if not test_role(p)][:50]
        check(ranks['B'] == inp['B'], f'B replay mismatch at {key}')
        for method, params in CURRENT.items():
            ranks[method], scores = rank(rows, *params)
            if method == 'AB':
                check(ranks[method] == inp['paths'] and {p: scores[p] for p in ranks[method]} == inp['prior'],
                      f'Initial ranking or prior mismatch at {key}')
    else:
        check(key == '1274' and status == 'failed' and sources['H0']['error_type'] == 'GenerationError'
              and not any((inp['B'], inp['paths'], inp['prior'])), f'Unexpected failure at {key}')
    check(set(ranks['AB']) == set(ranks['ABC']) and all(len(r) == len(set(r)) <= 50 for r in ranks.values()),
          f'Invalid candidate set at {key}')
    return dict(**meta, gold=gold, status=status, rankings=ranks)


def inputs(swe, cfg, sources):
    bundle = ROOT / cfg['bundle']
    manifest = read(bundle / 'manifest.json', cfg['manifest_sha256'])
    entries = read(bundle / 'data/test.json', manifest['data/test.json'])
    labels = swe.verify_source()['test']
    for meta, label, entry in zip(swe.reports('test'), labels, entries, strict=True):
        pos = meta['position']
        rows = {arm: samples[pos - 1] for arm, samples in sources.items()}
        expected = 'failed' if pos == 1274 else 'ok'
        check(entry['gold'] == label['gold'] and entry['status'] == rows['H0']['status'] == expected
              and rows['L0']['status'] == rows['S0']['status'] == 'ok'
              and all(r[k] == v for r in [entry, *rows.values()] for k, v in meta.items())
              and len({r['candidate_fingerprint'] for r in rows.values() if r['status'] == 'ok'}) == 1
              and manifest[f'inputs/{pos:04d}.json'] == entry['input_sha256'], f'Unpaired report at {pos}')
        yield meta, label['gold'], rows, bundle, entry['input_sha256'], manifest[f'test/E3/cases/{pos:04d}.json']


def run(output, workers):
    swe = SWEProtocol()
    cfg = read(BASELINE)
    check(cfg['candidate_policy'] == load_current()['id'], 'Wrong B policy')
    files = {name: REF / name / 'samples.json' for name in ('L0', 'S0', 'H0')}
    jobs = list(inputs(swe, cfg, {k: read(f) for k, f in files.items()}))
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'protocol.json', dict(protocol=swe.config['id'], split='test', reports=len(jobs),
         protocol_sha256=CONFIG_SHA256, bundle=cfg['id'], manifest_sha256=cfg['manifest_sha256'],
         source_samples_sha256={k: sha(f) for k, f in files.items()}, script_sha256=sha(Path(__file__)),
         methods=METHODS, historical=HISTORICAL, current=CURRENT, independent=INDEPENDENT,
         primary='MAP@10', contrasts=CONTRASTS, repetitions=20000, seed=20261217,
         policy='Replay AST64 Max, historical fusion and UnionPlainClip. Reuse L0 top ten and E3 ranking. '
                'B failure zero for dependent methods. Overlap on paired successes. No tuning.'))
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool, (output / 'cases.jsonl').open('x') as f:
        for i, case in enumerate(pool.map(replay, jobs), 1):
            f.write(json.dumps(case, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
            if i % 50 == 0 or i == len(jobs):
                f.flush()
                print(f'{i}/{len(jobs)} in {time.monotonic() - start:.1f}s', flush=True)
    save(output / 'replay.json', {name: sha(output / name) for name in ('protocol.json', 'cases.jsonl')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    run(args.output, args.workers)
