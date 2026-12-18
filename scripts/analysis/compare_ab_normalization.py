"""Compare UnionPlainClip with UnionPlain, holding both retrieval lists and structural features fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from bug_localization.lightweight_hypothesis import normalize
from bug_localization.paired_statistics import inference
from bug_localization.swe_protocol import CONFIG_SHA256, SWEProtocol, score_ranking
from scripts.analysis.replay_ab_test import BASELINE, RAW, REF, check, inputs, load_current, snapshot_symbols
from scripts.analysis.sweep_current_ab import BASE, V3, features, rank, read, save, sha, write_table

CLIP, PLAIN = 'UnionPlainClip', 'UnionPlain'


def compare(a, b, body, symbols, reference):
    # features validates the registered B order, AB ranking and priors, and returns the
    # whole pre-truncation union in tie-break order. Only the B column may change.
    rows = features(a, b, body, symbols, reference)
    selected = set(reference['B'])
    eligible = [r for r in b if r['file_path'] in selected]
    check([r['file_path'] for r in eligible] == reference['B'], 'Unexpected B order')
    scaled = normalize(eligible) if eligible else {}
    full = [(p, av, scaled.get(p, 0.), e) for p, av, _, e in rows]
    result = {}
    for name, values in ((CLIP, rows), (PLAIN, full)):
        order, scores = rank(values, *BASE)
        result[name] = dict(B=reference['B'], AB=order, prior={p: scores[p] for p in order})
    check(result[CLIP] == reference, 'Clip does not match the frozen result')
    return result


def replay_test(item):
    meta, gold, sources, bundle, inp_sha, _ = item
    key = f"{meta['position']:04d}"
    inp = read(bundle / f'inputs/{key}.json', inp_sha)
    check(all(inp[k] == v for k, v in meta.items()) and inp['status'] == sources['H0']['status'],
          f'Unpaired input {key}')
    if inp['status'] == 'failed':
        check(key == '1274' and not inp['B'] and not inp['paths'] and not inp['prior'], 'Unexpected failure')
        return dict(**meta, gold=gold, status='failed', rankings={CLIP: [], PLAIN: []})
    raw = read(RAW / f'{key}.json', inp['retrieval_sha256'])
    body = read(REF / f'generation/{key}.json')['payload']['original_report']
    check(all(raw['sample'][k] == v for k, v in meta.items())
          and hashlib.sha256(json.dumps({'body': body}, sort_keys=True).encode()).hexdigest() == meta['query_sha256']
          and inp['source_sha256'] == [sources[m]['result_sha256'] for m in ('S0', 'H0')]
          and sources['S0']['assets'] == sources['H0']['assets'], f'Changed source {key}')
    symbols = snapshot_symbols(REF / sources['S0']['assets'], raw['a'], raw['b'])
    reference = dict(B=inp['B'], AB=inp['paths'], prior=inp['prior'])
    result = compare(raw['a'], raw['b'], body, symbols, reference)
    return dict(**meta, gold=gold, status='ok', rankings={m: result[m]['AB'] for m in result})


def development(swe, split, labels):
    receipts = read(ROOT / 'docs/rghr/v3/receipts.json')['files']
    file = f'results/rghr/v3/evaluation/inventory_{split}.json'
    hashes = read(ROOT / file, receipts[file])['rankings']
    for meta, lab, digest in zip(swe.reports(split), labels, hashes, strict=True):
        key = f"{meta['position']:04d}"
        ref = read(V3 / f'rankings/inventory/swe/{key}.json', digest)
        methods = ref['methods']
        check(ref['meta'] == meta and ref['status'] == 'ok' and methods[CLIP]['B'] == methods[PLAIN]['B'],
              f'Mismatched {split} comparison at {key}')
        yield dict(**meta, gold=lab['gold'], status='ok', rankings={m: methods[m]['AB'] for m in (CLIP, PLAIN)})


def evaluate(swe, split, cases):
    rows, values = [], {}
    for method in (CLIP, PLAIN):
        records = [dict(c, ranking=c['rankings'][method]) for c in cases]
        summary = swe.summarize(split, records)
        values[method] = [score_ranking(c['status'], c['ranking'], c['gold']) for c in records]
        hits = [len(set(c['ranking']) & set(c['gold'])) for c in records]
        rows.append(dict(split=split, method=method, n=len(records), successful=summary['successful'],
                         failed=summary['failed'], **summary['metrics'], hits50=sum(h > 0 for h in hits),
                         **{'Hit@50': mean(int(h > 0) for h in hits),
                            'MeanRecall@50': mean(h / len(set(c['gold'])) for h, c in zip(hits, records, strict=True))}))
    changes = []
    for case, clip, plain in zip(cases, values[CLIP], values[PLAIN], strict=True):
        x, y = (case['rankings'][m] for m in (CLIP, PLAIN))
        check(len(x) == len(y) <= 50 and all(len(r) == len(set(r)) for r in (x, y)), 'Invalid AB size')
        changes.append(dict(split=split, position=case['position'], repository=case['repository'],
                            issue_id=case['issue_id'], status=case['status'], clip_ap=clip['MAP@10'],
                            plain_ap=plain['MAP@10'], delta=clip['MAP@10'] - plain['MAP@10'],
                            top1_delta=clip['Top1'] - plain['Top1'], top10_delta=clip['Top10'] - plain['Top10'],
                            order_changed=int(x != y), pool_changed=int(set(x) != set(y))))
    return rows, changes


def run(out, workers):
    swe = SWEProtocol()
    cfg = read(BASELINE)
    check(load_current()['id'] == cfg['candidate_policy'], 'Changed B policy')
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'protocol.json', dict(protocol_sha256=CONFIG_SHA256, source_sha256=cfg['manifest_sha256'],
         script_sha256=sha(Path(__file__)), weights=BASE, contrast=[CLIP, PLAIN], primary='test MAP@10',
         references=['train', 'validation'], seed=20261217, repetitions=20000))
    scores, details = [], []
    labels = swe.verify_source()
    for split in ('train', 'validation'):
        rows, changes = evaluate(swe, split, list(development(swe, split, labels[split])))
        scores.extend(rows)
        details.extend(changes)
        print(split, [r['MAP@10'] for r in rows], flush=True)
    sources = {m: read(REF / m / 'samples.json') for m in ('L0', 'S0', 'H0')}
    jobs = list(inputs(swe, cfg, sources))
    cases = []
    with ProcessPoolExecutor(workers) as pool, (out / 'test.jsonl').open('x') as stream:
        for case in pool.map(replay_test, jobs):
            cases.append(case)
            stream.write(json.dumps(case, ensure_ascii=False, separators=(',', ':')) + '\n')
            if len(cases) % 100 == 0:
                print(f'{len(cases)}/{len(jobs)}', flush=True)
    rows, changes = evaluate(swe, 'test', cases)
    paired = inference([r['delta'] for r in changes], [r['repository'] for r in changes],
                       seed=20261217, repetitions=20000)
    paired.update(order_changed=sum(r['order_changed'] for r in changes),
                  pool_changed=sum(r['pool_changed'] for r in changes))
    save(out / 'paired.json', paired)
    write_table(out / 'scores.csv', scores + rows)
    write_table(out / 'cases.csv', details + changes)
    save(out / 'checksums.json', {file.name: sha(file) for file in sorted(out.iterdir())})
    print('test', [r['MAP@10'] for r in rows], paired['ci95_project_stratified_bootstrap'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.output, args.workers)
