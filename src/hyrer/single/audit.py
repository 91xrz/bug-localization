"""Independent offline checks of the frozen physical spans, rankings, and pair supervision."""
import argparse
from collections import Counter
from functools import lru_cache
import math
import multiprocessing
from time import time

import numpy as np

from hyrer.config import read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.pipeline import validate_c
from hyrer.retrieval import EXACT_BACKEND
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.chunking import span_id
from hyrer.retrieval.embeddings import digest
from .chunks import fingerprint, load_chunks, render
from .common import CFG, SPLITS, WORK, check, receipt, reports, save, sha
from .retrieve import DEST, identity, paths
from .vectors import folder, previous, queries, read_shards

AUDIT = WORK / 'audit'


def orders(scores, temperature):
    """Rebuild the three complete file orderings and the within-file top three."""
    out = dict(max=[], top3_mean=[], normalized_logsumexp=[])
    head = {}
    for path, pairs in scores.items():
        check(pairs and not test_role(path), path)
        ordered = sorted(pairs, key=lambda item: (-item[1], item[0]))
        head[path] = [cid for cid, _ in ordered[:3]]
        top = ordered[0][1]
        mean = math.fsum(s for _, s in ordered[:3]) / len(head[path])
        total = math.fsum(math.exp((s - top) / temperature) for _, s in ordered)
        lse = top + temperature * (math.log(total) - math.log(len(ordered)))
        for method, value in zip(out, (top, mean, lse), strict=True):
            out[method].append([path, value])
    for values in out.values():
        values.sort(key=lambda item: (-item[1], item[0]))
    return out, head


def verify_evidence(prepared, ranking, head):
    validate_c(prepared)
    selected = ranking[:50]
    order = [path for path, _ in selected]
    ids = [cid for path in order for cid in head[path]]
    check(prepared['status'] == 'ok' and prepared['mode'] == 'single_route'
          and prepared['retrieval_backend'] == EXACT_BACKEND
          and prepared['candidate_policy'] == 'single_A'
          and not {'B', 'AB', 'hypothesis'}.intersection(prepared), 'Unexpected retrieval policy')
    check(prepared['A'] == prepared['paths'] == order and
          [d['chunk_id'] for d in prepared['documents']] == ids, 'Candidate or evidence order changed')
    if not selected:
        check(prepared.get('empty_reason'), 'Missing empty-candidate reason')
        return
    low, high = selected[-1][1], selected[0][1]
    expected = {p: (score - low) / (high - low) if high > low else 0. for p, score in selected}
    check(prepared['prior'] == expected, 'Prior must use only the final K files')


def catalog_entry(item):
    path, key = item
    entries = []
    end = 0
    for c in load_chunks(key):
        check(c['file_path'] == path and c['start_byte'] == end and
              c['chunk_id'] == span_id(c['route'], path, c['parent_id'], end, c['end_byte'])
              and c['s3_token_count'] <= 512 and c['s3_prefix_tokens'] <= 64, key)
        end = c['end_byte']
        entries.append((c['chunk_id'], _ids[sha(render(c, _mode)['index_text'].encode())]))
    check(entries and len(entries) == len({cid for cid, _ in entries}), key)
    return key, entries


@lru_cache(maxsize=1024)
def by_id(key):
    return {c['chunk_id']: c for c in load_chunks(key)}


def cosine_error(indices, query, stored):
    """Re-evaluate with a different reduction order from ExactCosineIndex."""
    largest = 0.
    q = np.asarray(query, dtype=np.float64)
    qnorm = math.sqrt(sum(q*q))
    for start in range(0, len(indices), 512):
        x = np.asarray(_vectors[indices[start:start+512]], dtype=np.float64)
        scores = (x*q).sum(axis=1) / (qnorm * np.sqrt((x*x).sum(axis=1)))
        err = np.max(np.abs(scores - stored[start:start+len(x)]))
        check(err < 1e-12, ('Cosine mismatch', err))
        largest = max(largest, float(err))
    return largest


def verify_input(item):
    row, proof = item
    i = row['dataset_row']
    a, b = paths(_mode, row['split'], i)
    raw, record = read_json(a), read_json(b)
    check(proof['row'] == i and proof['raw'] == sha256_file(a) == record['raw_sha256'] and
          proof['candidate'] == sha256_file(b) and record['context'] == _context, i)
    for data in (raw, record):
        check(data['mode'] == _mode and data['partition'] == fingerprint and
              data['split'] == row['split'] and data['identity'] == identity(row), i)
    query, qvec = _queries[i]
    inp = record['input']
    check(proof['input'] == digest(inp) == record['input_sha256'] and
          raw['backend'] == EXACT_BACKEND and raw['query'] == query and
          row['query_sha256'] == query['query_sha256'] and
          inp['query'] == query['embedding_text'].split('\nQuery: ', 1)[1]
          and row['report'].startswith(inp['query']), i)
    scores = raw['scores']
    check(scores.keys() == row['files'].keys(), i)
    indices, values = [], []
    for path, key in row['files'].items():
        for (cid, score), (ref, idx) in zip(scores[path], _catalog[key], strict=True):
            check(cid == ref and -1.000000000001 <= score <= 1.000000000001, (i, path))
            indices.append(idx)
            values.append(score)
    error = cosine_error(indices, qvec, values)
    ranks, head = orders(scores, CFG['retrieval']['aggregation_temperature'])
    check(ranks == raw['rankings'], (i, 'File aggregation'))
    verify_evidence(inp, ranks['max'], head)
    for doc in inp['documents']:
        saved = by_id(row['files'][doc['file_path']])[doc['chunk_id']]
        check(render(saved, _mode) == doc, (i, 'Span or S3 text mismatch'))
    check(proof['files'] == len(inp['paths']) and proof['chunks'] == len(inp['documents']), i)
    return error, Counter(files=len(scores), chunks=len(values), candidates=proof['files'],
                          evidence=proof['chunks'], short=int(proof['files'] < 50),
                          empty=int(not proof['files']))


def retrieval(mode, split, workers):
    global _mode, _vectors, _ids, _catalog, _queries, _context
    started = time()
    _mode = mode
    summary = DEST/mode/split/'complete.json'
    done = read_json(summary)
    rows = reports(split)
    _context = digest([fingerprint, mode, split, CFG, sha256_file(WORK/'inventory'/f'{split}.json.gz'),
                       sha256_file(folder('S3', split)/'queries.json.gz'),
                       [sha256_file(folder(mode, part)/'complete.json')
                        for part in (*previous(mode, split), split)]])
    check(done['context'] == _context and done['config_sha256'] == digest(CFG) and
          done['success'] == len(rows) and not done['failed'], summary)
    _queries = queries(split)
    _ids, _vectors = read_shards(mode, split)
    files = sorted({item for row in rows for item in row['files'].items()})
    print('Checking spans', mode, split, len(files), flush=True)
    fork = multiprocessing.get_context('fork')
    with fork.Pool(workers) as pool:
        _catalog = dict(pool.imap_unordered(catalog_entry, files, chunksize=16))
    check(len(_catalog) == len(files), 'Duplicate version keys')
    total = Counter()
    error = 0.
    with fork.Pool(workers) as pool:
        for n, (err, counts) in enumerate(pool.imap_unordered(
                verify_input, zip(rows, done['rows'], strict=True)), 1):
            error = max(error, err)
            total.update(counts)
            if n % 100 == 0:
                print(mode, split, n, round(time()-started, 1), flush=True)
    _ids = _vectors = _catalog = _queries = None
    check(n == len(rows) and total['empty'] == done['empty'], summary)
    result = receipt(started, mode=mode, split=split, cohort_sha256=sha256_file(summary),
                     workers=workers, max_abs_cosine_error=error, versions=len(files),
                     counts=dict(total), success=n, failed=0)
    save(AUDIT/f'{mode}-{split}.json', result)
    print('Verified', result, flush=True)


def supervision():
    from .supervision import BASE, TRAIN, samples, load_role
    started = time()
    rows = samples()
    base = load_role(rows, 'base')
    teacher = load_role(rows, 'teacher')
    protocol = read_json(BASE/'protocol.json')
    pairs = read_json(BASE/'pairs.json.gz')
    check(protocol['teacher'] == TRAIN['teacher'] == teacher['model']['config']['model_path']
          == 'models/Qwen3-Reranker-4B' and protocol['pair_seed'] == TRAIN['pair_seed'] == 20261203
          and base['model']['config']['model_path'] == 'models/Qwen3-Reranker-0.6B'
          and protocol['pairs_sha256'] == sha256_file(BASE/'pairs.json.gz')
          and protocol['teacher_sha256'] == sha256_file(BASE/'teacher/complete.json')
          and protocol['base_sha256'] == sha256_file(BASE/'base/complete.json'), 'Supervision binding')
    eligible, expected, residuals = [], [], []
    categories, signs, kinds = Counter(), Counter(), Counter()
    for row in rows:
        labels = set(row['gold'])
        paths_in_pool = set(row['input']['paths'])
        pos = len(paths_in_pool & labels)
        neg = len(paths_in_pool - labels)
        actual = row['pairs']
        check(len(actual) == min(12, pos * neg) and
              {p[k] for p in actual for k in ('left', 'right')} == row['teacher_scores'].keys(),
              row['dataset_row'])
        categories['no_positive' if not pos else 'no_negative' if not neg else
                   'partial' if len(actual) < 12 else 'full'] += 1
        if actual:
            eligible.append(row['dataset_row'])
        for pair in actual:
            p, n = pair['left'], pair['right']
            check(p in labels and n not in labels, (p, n))
            b = row['base_scores'][p] - row['base_scores'][n]
            t = row['teacher_scores'][p] - row['teacher_scores'][n]
            residuals.append((b-t)**2)
            kinds[pair['kind']] += 1
            signs['positive' if t > 0 else 'negative' if t < 0 else 'zero'] += 1
            expected.append(dict(dataset_row=row['dataset_row'], **pair, base_margin=b, teacher_margin=t))
    sigma = math.sqrt(math.fsum(residuals) / len(residuals))
    check(expected == pairs and len(pairs) == protocol['pair_count']
          and eligible == protocol['eligible'] and len(eligible) == protocol['eligible_reports']
          and signs == protocol['signs'] and math.isclose(sigma, protocol['scale'], rel_tol=1e-12)
          and all(base['counts'].get(k, 0) == n for k, n in categories.items()), 'Training scale or plan')
    result = receipt(started, protocol_sha256=sha256_file(BASE/'protocol.json'), success=len(rows),
                     failed=0, reasons=dict(categories), signs=dict(signs), pairs=len(pairs),
                     eligible=len(eligible), kinds=dict(kinds), recalculated_rms=sigma)
    save(AUDIT/'supervision.json', result)
    print('Verified', result, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=(*PREFIX_MODES, 'supervision'))
    p.add_argument('splits', nargs='*')
    p.add_argument('--workers', type=int, default=5)
    args = p.parse_args()
    if args.stage == 'supervision':
        supervision()
        return
    for split in args.splits or (SPLITS if args.stage == 'S3' else ('test',)):
        check(split in SPLITS and (args.stage == 'S3' or split == 'test'), split)
        retrieval(args.stage, split, args.workers)


if __name__ == '__main__':
    main()
