"""RGHR. Replay verified frozen student batches and score changed ones only."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import mmap
from pathlib import Path
import re
from statistics import mean
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rghr_prepare import BUNDLE, CONFIG, OUT, REF, read, save, sha

SEEDS = (20261203, 20261204)
ID = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')
METRICS = {'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10', 'MAP@10': 'average_precision_at_k',
           'MRR@10': 'reciprocal_rank_at_k', 'Recall@10': 'recall_at_k'}
OUTPUT = OUT / 'rerank'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def sealed(path):
    record = read(path)
    checksum = record.pop('record_sha256')
    require(checksum == digest(record), f'Invalid sealed record {path}')
    return record


def seal(path, record):
    save(path, {**record, 'record_sha256': digest(record)})


def measure(order, gold, evaluator):
    ten, fifty = (evaluator(order, gold, k) for k in (10, 50))
    return {k: ten[v] for k, v in METRICS.items()} | {
        'Top50': int(fifty['retrieved_gold_files'] > 0), 'Recall@50': fifty['recall_at_k']}


def average(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def totals(rows):
    return {k: sum(r.get(k, 0) for r in rows) for k in sorted(set().union(*rows))}


def verify_confirmation(args):
    """Refuse to open any confirmation selection before the caller's lock is verified."""
    require(args.limit is None, 'Confirm the complete selection only')
    require(args.lock and args.lock_sha256 and sha(args.lock) == args.lock_sha256, 'Missing or changed confirmation lock')
    lock = read(args.lock)
    require((args.run, args.method) in (('frozen', 'B0'), (lock['run'], lock['method']))
            and lock['run'] != 'frozen' and lock['method'] != 'B0', 'Run or method differs from confirmation lock')
    required = {'run_rghr.py', 'rghr.py', 'rghr_rerank.py'}
    if lock['family'] != 'roles':
        required.add('rghr_evidence.py')
    require(required <= lock['code'].keys(), 'Incomplete locked code inventory')
    for name, expected in lock['code'].items():
        require(Path(name).name == name, 'Use repository basenames for locked code')
        candidates = [ROOT / d / name for d in ('scripts/experiments', 'scripts/analysis', 'src/bug_localization',
                                                'configs/experiments') if (ROOT / d / name).is_file()]
        require(len(candidates) == 1 and sha(candidates[0]) == expected, 'Locked code differs: ' + name)
    if args.run != 'frozen':
        protocol = read(OUT / 'rankings' / args.run / 'protocol.json')
        require(protocol['family'] == lock['family'] and protocol['methods'] == [lock['method']]
                and protocol['config'] == read(CONFIG)
                and {'run_rghr.py', 'rghr.py'} <= protocol['code'].keys()
                and all(lock['code'].get(k) == v for k, v in protocol['code'].items()),
                'Upstream ranking protocol differs from lock')
    return lock


class Bundle:
    """Authenticate the registry, runtime, weights and each consumed artifact."""
    def __init__(self, split, args=None):
        if split == 'test':
            require(args is not None and args.split == split, 'Confirmation lock required')
            verify_confirmation(args)
        current = read(ROOT / 'configs/baselines/current_reranking.json')
        definition = ROOT / current['definition']
        require(sha(definition) == current['definition_sha256'], 'C registration changed')
        cfg = read(definition)
        require(cfg['id'] == current['id'] == BUNDLE.name and cfg['status'] == 'frozen'
                and tuple(cfg['seeds']) == SEEDS and cfg['default_variant'] == 'full_distilled',
                'Wrong frozen pipeline or seeds')
        audit = read(OUT / 'selection_audit.json')
        self.manifest = sha(BUNDLE / 'manifest.json')
        require(self.manifest == cfg['manifest_sha256'] == audit['bundle_manifest']
                and sha(CONFIG) == audit['config']
                and (split == 'test' or sha(OUT / f'{split}.json') == audit[split]),
                'Frozen or RGHR manifest changed')
        self.files = read(BUNDLE / 'manifest.json')['files']
        for folder in ('code', 'models'):
            expected = {key for key in self.files if key.startswith(folder + '/')}
            actual = {path.relative_to(BUNDLE).as_posix() for path in (BUNDLE / folder).rglob('*')
                      if path.is_file() or path.is_symlink()}
            require(expected == actual, f'Unexpected {folder} inventory')
            for key in sorted(expected):
                self.verify(key)
        entry = BUNDLE / 'code/scripts/experiments/run_frozen_distilled_baseline.py'
        spec = importlib.util.spec_from_file_location('rghr_frozen', entry)
        self.rt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.rt)
        self.config = self.read('inference.json')
        self.rt.validate_config(self.config)
        self.rt.activate_frozen_code(BUNDLE)
        from bug_localization.bm25 import ranking_metrics
        self.evaluate = ranking_metrics
        self.split = 'train' if split == 'pilot' else split
        self.entries = {r['position']: r for r in self.read(f'splits/{self.split}.json')}
        self.selected = read(OUT / f'{split}.json')
        require(len({r['position'] for r in self.selected}) == len(self.selected)
                == (read(CONFIG)['pilot'] if split == 'pilot' else cfg['split_counts'][split]), 'Bad split size')
        require(all(r['position'] in self.entries and all(self.entries[r['position']][key] == r[key] for key in ID)
                    for r in self.selected), 'Selection differs from registered split')
        self.models = self.read('archive_validation.json')['model_fingerprints']
        index = self.read('predictions/index.json')
        for seed in SEEDS:
            for variant in ('max_only', 'full_distilled'):
                key = f'{variant}/seed{seed}'
                group, = [r for r in index if (r['seed'], r['variant'], r['split']) == (seed, variant, self.split)]
                require(group['directory'] == f'predictions/{key}/{self.split}'
                        and group['chunk_scores_source'] == f'predictions/max_only/seed{seed}/{self.split}'
                        and group['student_sha256'] == self.models[key], 'Wrong student prediction source')
        self.comparison = self.read('comparison.json')['models']

    def verify(self, rel):
        path = BUNDLE / rel
        require(not path.is_symlink() and path.stat().st_size == self.files[rel]['size']
                and sha(path) == self.files[rel]['sha256'], f'Frozen asset changed: {rel}')
        return path

    def read(self, rel):
        return read(self.verify(rel))

    def input(self, meta):
        entry = self.entries[meta['position']]
        inp, prior = (self.read(entry[k + '_file']) for k in ('input', 'prior'))
        require(all(entry[k] == inp[k] == meta[k] for k in ID)
                and inp['query_sha256'] == meta['query_sha256']
                and inp['status'] == entry['status']
                and all(self.files[entry[k + '_file']]['sha256'] == entry[k + '_sha256']
                        for k in ('input', 'prior')), 'Unpaired frozen input')
        self.rt.validate_input(inp, prior)
        return entry, inp, prior

    def predictions(self, entry, inp, prior, seed):
        name = f"{self.split}/cases/{entry['position']:04d}.json"
        max_record, full = (self.read(f'predictions/{v}/seed{seed}/{name}') for v in ('max_only', 'full_distilled'))
        for rec in (max_record, full):
            require(all(rec[k] == entry[k] for k in (*ID, 'id', 'status', 'input_sha256'))
                    and rec['prior'] == prior, 'Prediction identity mismatch')
        require(full['fixed_max_seed'] == seed
                and full['fixed_max_student_sha256'] == self.models[f'max_only/seed{seed}'], 'Wrong Max checkpoint')
        chunks, joint = max_record['chunk_scores'], full['joint_scores']
        require([(r['file_path'], r['chunk_id']) for r in chunks]
                == [(r['file_path'], r['chunk_id']) for r in inp['documents']], 'Max batch order differs')
        order, maximum = self.rt.aggregate_max(inp['new_order'], chunks)
        packets = {p['file_path']: p for p in inp['packets']}
        require([r['file_path'] for r in joint] == order[:10] and all(
            r['packet_sha256'] == self.rt.packet_digest(inp['query'], packets[r['file_path']]) for r in joint),
            'Joint packet or order mismatch')
        final = self.rt.fuse(order, maximum, {r['file_path']: r['score'] for r in joint}, prior)
        require(maximum == max_record['max_scores'] == full['max_scores']
                and order == max_record['orders']['Max'] == full['orders']['Max']
                and final == full['orders']['C'], 'Frozen raw score replay mismatch')
        metrics = measure(final, entry['gold'], self.evaluate)
        residual = max(abs(metrics[k] - full['metrics']['C'][k]) for k in METRICS)
        require(residual < 1e-12, 'Frozen metric replay mismatch')
        return chunks, joint, final, metrics, residual


def fill_slots(old, paths, additions):
    """Keep unchanged physical batch positions where possible. AB order still breaks Max ties."""
    retained = set(paths)
    slots = [doc if doc['file_path'] in retained else None for doc in old]
    incoming = iter(additions)
    for i, doc in enumerate(slots):
        if doc is None:
            slots[i] = next(incoming, None)
    slots.extend(incoming)
    # When a three-chunk file is replaced by a shorter one, move only the last
    # active rows into remaining holes instead of shifting all later batches.
    for i in range(len(slots)):
        while slots and slots[-1] is None:
            slots.pop()
        if i >= len(slots):
            break
        if slots[i] is None:
            slots[i] = slots.pop()
    return slots


def source_record(arm, position):
    """Extract only the requested report's asset metadata from the shared retrieval index."""
    with (REF / arm / 'samples.json').open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        start = mm.find(f'\n  {{\n    "position": {position},'.encode())
        end = mm.find(b'\n  }', start)
        require(0 <= start < end, 'Missing retrieval reference')
        record = json.loads(mm[start+3:end+4])
        return {k: record[k] for k in (*ID, 'query_sha256', 'result_file', 'result_sha256', 'assets')}


def new_documents(inp, order):
    added = [p for p in order if p not in set(inp['new_order'])]
    if not added:
        return []
    records = {arm: source_record(arm, inp['position']) for arm in ('S0', 'H0')}
    require(all(all(record[k] == inp[k] for k in (*ID, 'query_sha256')) for record in records.values()),
            'Retrieval context mismatch')
    # Changes in policy or ranking/source identity must not share prepared evidence.
    index = {p: OUTPUT / 'selected' / f"{inp['position']:04d}" /
             (digest(['A1_Q0_fill3_v1', records, p]) + '.json') for p in added}
    cached = {p: sealed(f)['documents'] for p, f in index.items() if f.exists()}
    missing = [p for p in added if p not in cached]
    if missing:
        for p, docs in retrieve_documents(inp, missing, records).items():
            seal(index[p], {'documents': docs})
            cached[p] = docs
    require(all(0 < len(cached[p]) <= 3 and all(d['file_path'] == p for d in cached[p]) for p in added),
            'Wrongly cached file or empty evidence')
    return [d for p in added for d in cached[p]]


def retrieve_documents(inp, added, records):
    files = {}
    for arm in ('S0', 'H0'):
        record = records[arm]
        path = REF / record['result_file']
        require(sha(path) == record['result_sha256'] and all(record[k] == inp[k] for k in (*ID, 'query_sha256')),
                'Historical retrieval does not match input')
        # The result includes other large views. Only the exact frozen ranking is needed.
        with path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            start = mm.find(b'\n  "ranking": [')
            end = mm.find(b'\n  ],', start)
            require(0 <= start < end, 'Malformed retrieval file')
            rows = json.loads(mm[mm.find(b'[', start):end + 4])
        files[arm] = {r['file_path']: r['top_chunk_ids'] for r in rows}
        if arm == 'S0':
            assets = record['assets']
        require(record['assets'] == assets, 'A and Q0 code assets differ')
    require(files['S0'].keys() == files['H0'].keys(), 'A and Q0 file inventories differ')
    selection = [(p, cid) for p in added for cid in
                 list(dict.fromkeys(files['S0'][p][:1] + files['H0'][p]))[:3]]
    wanted, found = {cid for _, cid in selection}, {}
    with (REF / assets / 'chunks.json').open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for match in re.finditer(rb'\n    "chunk_id": "([a-f0-9]{64})"', mm):
            cid = match[1].decode()
            if cid not in wanted:
                continue
            start, end = mm.rfind(b'\n  {', 0, match.start()), mm.find(b'\n  }', match.end())
            require(0 <= start < end, 'Malformed code asset')
            row = json.loads(mm[start+3:end+4])
            payload = [row[k] for k in ('route','file_path','parent_id','start_byte','end_byte','embedding_text')]
            require(row['route'] == 'blagent_ast' and cid == row['chunk_id'] and cid not in found
                    and cid == hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest(),
                    'AST64 chunk identity changed')
            found[cid] = {k: row[k] for k in ('chunk_id','file_path','embedding_text','start_line','end_line')}
    require(set(found) == wanted and all(found[cid]['file_path'] == p for p, cid in selection), 'Missing selected AST64 chunk')
    return {p: [found[cid] for path, cid in selection if path == p] for p in added}


class Students:
    def __init__(self, bundle, device):
        self.bundle, self.device, self.models = bundle, device, {}

    def supplement(self, stage, seed, query, docs, texts):
        key = digest([self.bundle.manifest, 'full_distilled', seed, stage, query, docs])
        path = OUTPUT / 'batches' / key[:2] / (key + '.json')
        if path.exists():
            record = sealed(path)
            require(record['identity'] == key, 'Wrong student batch identity')
            return record['values'], 'cached'
        values = self.score(stage, seed, query, texts)
        seal(path, {'identity': key, 'values': values})
        return values, 'fresh'

    def score(self, stage, seed, query, texts):
        if self.device == 'replay':
            raise RuntimeError(f'Uncached {stage} input requires --device cuda:N')
        from bug_localization.sharded_reranking import ShardedLocalReranker
        from train_c_lora import load_adapter
        key = stage, seed
        if key not in self.models:
            cfg = self.bundle.config
            prefix = 'chunk' if stage == 'max' else 'joint'
            model = ShardedLocalReranker(BUNDLE, {**cfg['reranker'], 'device': self.device,
                'max_tokens': cfg[prefix + '_max_tokens'], 'batch_size': cfg[prefix + '_batch_size']})
            require(model.identity['dtype'] == 'torch.bfloat16', 'Expected frozen BF16 runtime')
            self.models[key] = load_adapter(model, BUNDLE / f'models/{stage}/seed{seed}')
        try:
            return self.models[key].score(query, texts)
        except ValueError as exc:
            if 'Reranker input exceeds max_tokens' in str(exc):
                raise OverflowError(f'{stage}_input_too_long') from exc
            raise

    def peak_mib(self):
        if not self.models:
            return 0
        import torch
        return torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)


def batch_scores(stage, seed, query, old, new, reference, students, cost):
    """Slice before comparing. A changed batch is re-scored in full with its exact padding context."""
    size = 16 if stage == 'max' else 8
    field = 'embedding_text' if stage == 'max' else 'document'
    result = []
    for lo in range(0, len(new), size):
        group = new[lo:lo + size]
        if old[lo:lo + size] == group:
            values = reference[lo:lo + size]
            mode = 'replayed'
        else:
            start = time.monotonic()
            texts = [r[field] for r in group]
            if hasattr(students, 'supplement'):
                values, mode = students.supplement(stage, seed, query, group, texts)
            else:
                values, mode = students.score(stage, seed, query, texts), 'fresh'
            if mode == 'fresh':
                cost['inference_seconds'] += time.monotonic() - start
        require(len(group) == len(values), 'Missing batch scores')
        for doc, row in zip(group, values, strict=True):
            require(math.isfinite(row['score']) and 0 < row['input_tokens'] <= (1536 if stage == 'max' else 4096),
                    'Invalid score or token count')
            value = {'file_path': doc['file_path'], 'score': row['score'], 'input_tokens': row['input_tokens'], 'mode': mode}
            if stage == 'max':
                value['chunk_id'] = doc['chunk_id']
            else:
                value['packet_sha256'] = students.bundle.rt.packet_digest(query, doc)
            result.append(value)
            cost[stage + '_' + mode] += 1
            cost[stage + '_' + mode + '_tokens'] += row['input_tokens']
    return result


def rerank(students, seed, original, inp, prior, chunks, joint, cost):
    rt = students.bundle.rt
    require(original['query'] == inp['query'], 'Original report query changed')
    raw = batch_scores('max', seed, inp['query'], original['documents'], inp['documents'], chunks, students, cost)
    order, maximum = rt.aggregate_max(inp['new_order'], raw)
    original_packets = {p['file_path']: p for p in original['packets']}
    packets = {p['file_path']: p for p in inp['packets']}
    united = batch_scores('joint', seed, inp['query'], [original_packets[r['file_path']] for r in joint],
                          [packets[path] for path in order[:10]], joint, students, cost)
    final = rt.fuse(order, maximum, {r['file_path']: r['score'] for r in united}, prior)
    require(final[10:] == order[10:] and set(final) == set(inp['new_order']), 'Candidate budget changed')
    return {'ABC': final, 'Max': order, 'chunk_scores': raw, 'joint_scores': united}


def proposal(bundle, meta, args, original, prior, proposal_path):
    if args.run == 'frozen':
        require(args.method == 'B0', 'Frozen mode is B0 only')
        return original, prior
    require(sha(proposal_path) == proposal_path.with_suffix('.sha256').read_text().strip(),
            'Changed upstream ranking')
    item = read(proposal_path)
    require(item['position'] == meta['position'] and item['meta'] == meta, 'Mismatched upstream ranking')
    if original['status'] != 'ok':
        require(item['status'] == 'failed' and all(not r.get('AB') and not r.get('B') and not r.get('prior')
                for r in item.get('methods', {}).values()), 'Frozen failure unexpectedly produced candidates')
        return original, prior
    require(item['status'] == 'ok', 'Missing upstream ranking')
    base = item['methods']['B0']
    require(base['AB'] == original['new_order'] and base['prior'].keys() == prior.keys()
            and max(abs(base['prior'][p] - prior[p]) for p in prior) <= 1e-12, 'B0 AB or prior drift')
    candidate = item['methods'][args.method]
    order = candidate['AB']
    require(len(order) == len(original['new_order']) and len(set(candidate['B'])) == len(candidate['B']) <= 50,
            'Inconsistent B or AB budget')
    docs = fill_slots(original['documents'], order, new_documents(original, order))
    inp = {**original, 'new_order': order, 'documents': docs, 'packets': bundle.rt.canonical_packets(docs)}
    bundle.rt.validate_input(inp, candidate['prior'])
    return inp, candidate['prior']


class RecordedScores:
    """Read fresh scores in their original batches for a CPU-only post-run audit."""
    def __init__(self, bundle, saved):
        self.bundle = bundle
        self.saved = {key: iter(r for r in saved[rows] if r['mode'] != 'replayed')
                      for key, rows in [('max', 'chunk_scores'), ('joint', 'joint_scores')]}

    def supplement(self, stage, seed, query, docs, texts):
        rows = [next(self.saved[stage]) for _ in texts]
        mode = rows[0]['mode']
        require(mode in ('fresh', 'cached') and all(r['mode'] == mode for r in rows), 'Invalid supplement mode')
        if mode == 'cached':
            values, _ = Students(self.bundle, 'replay').supplement(stage, seed, query, docs, texts)
            return values, mode
        return rows, mode


def audit_case(bundle, meta, args, row, upstream):
    entry, original, frozen_prior = bundle.input(meta)
    inp, prior = proposal(bundle, meta, args, original, frozen_prior, upstream)
    require(row['input_sha256'] == digest(inp) and row['prior'] == prior and row['AB'] == inp['new_order'],
            'Prepared C input changed')
    for seed in SEEDS:
        expected = row['seeds'][str(seed)]
        chunks, joint, _, metrics, residual = bundle.predictions(entry, original, frozen_prior, seed)
        require(metrics == expected['baseline_metrics'] and residual == expected['replay_max_abs_residual'],
                'Baseline verification mismatch')
        if expected['status'] == 'ok':
            counter = Counter()
            actual = rerank(RecordedScores(bundle, expected), seed, original, inp, prior, chunks, joint, counter)
            require(all(expected[k] == v for k, v in actual.items()), 'Raw student score replay differs')
            require(all(expected['cost'][k] == v for k, v in counter.items() if k != 'inference_seconds'),
                    'Token or call counts differ')
        else:
            require(expected['reason'] in ('max_input_too_long', 'joint_input_too_long', 'upstream_generation_failure')
                    and expected['ABC'] == [], 'Unknown terminal failure')
        require(expected['metrics'] == measure(expected['ABC'], entry['gold'], bundle.evaluate),
                'Recorded metrics mismatch')
    require(row['metrics'] == average([s['metrics'] for s in row['seeds'].values()]), 'Seed average drift')


def process(bundle, students, meta, args, folder):
    start = time.monotonic()
    name = f"{meta['position']:04d}.json"
    path = folder / 'cases' / name
    upstream = OUT / 'rankings' / args.run / name
    lineage = {'frozen_manifest': bundle.manifest, 'upstream_sha256': None if args.run == 'frozen' else sha(upstream),
               'selection_sha256': args.selection_sha, 'run': args.run, 'method': args.method, 'split': args.split,
               'version': 1, 'position': meta['position']}
    if args.split == 'test':
        lineage['lock_sha256'] = args.lock_sha256
    if path.exists():
        row = sealed(path)
        require(row['lineage'] == lineage and row['position'] == meta['position'], 'Resume inputs changed')
        if args.audit:
            audit_case(bundle, meta, args, row, upstream)
        return row
    require(not args.audit, 'Missing case during audit')
    entry, original, frozen_prior = bundle.input(meta)
    inp, prior = proposal(bundle, meta, args, original, frozen_prior, upstream)
    seeds = {}
    for seed in SEEDS:
        chunks, joint, final, metrics, residual = bundle.predictions(entry, original, frozen_prior, seed)
        cost = Counter()
        if entry['status'] != 'ok':
            require(not (chunks or joint or final or prior), 'Frozen failure produced scores')
            result = {'status': 'failed', 'reason': 'upstream_generation_failure', 'ABC': [], 'Max': []}
        else:
            try:
                result = rerank(students, seed, original, inp, prior, chunks, joint, cost)
                if args.method == 'B0':
                    require(result['ABC'] == final, 'B0 final order drift')
                result['status'] = 'ok'
            except OverflowError as exc:
                result = {'status': 'failed', 'reason': str(exc), 'ABC': [], 'Max': []}
        result.update(cost=dict(cost), metrics=measure(result['ABC'], entry['gold'], bundle.evaluate),
                      baseline_metrics=metrics, replay_max_abs_residual=residual)
        seeds[str(seed)] = result
    cost = totals([s['cost'] for s in seeds.values()])
    cost.update(seconds=time.monotonic()-start, peak_allocated_mib=students.peak_mib())
    row = {**meta, 'status': 'ok' if all(s['status'] == 'ok' for s in seeds.values()) else 'failed',
           'lineage': lineage, 'code_sha256': args.code_sha, 'device': args.device, 'cost': cost, 'seeds': seeds,
           'AB': inp['new_order'], 'prior': prior, 'input_sha256': digest(inp),
           'metrics': average([s['metrics'] for s in seeds.values()]),
           'baseline_metrics': average([s['baseline_metrics'] for s in seeds.values()])}
    seal(path, row)
    return row


def summarize(bundle, args, rows):
    cost = totals([r['cost'] for r in rows])
    cost['peak_allocated_mib'] = max(r['cost']['peak_allocated_mib'] for r in rows)
    metrics = average([r['metrics'] for r in rows])
    baseline = average([r['baseline_metrics'] for r in rows])
    seeds, residual = {}, 0.
    complete = len(rows) == len(bundle.selected)
    for seed in map(str, SEEDS):
        values = [r['seeds'][seed] for r in rows]
        seeds[seed] = average([s['metrics'] for s in values])
        residual = max(residual, max(s['replay_max_abs_residual'] for s in values))
        if complete and args.split != 'pilot':
            expected = bundle.comparison[f'full_distilled/seed{seed}'][args.split]['methods']['C']
            actual = average([s['baseline_metrics'] for s in values])
            residual = max(residual, max(abs(actual[k] - expected[k]) for k in METRICS))
    require(residual < 1e-12, 'Frozen aggregate differs')
    return {'run': args.run, 'method': args.method, 'split': args.split, 'reports': len(rows),
            'complete_split': complete, 'failed': sum(r['status'] != 'ok' for r in rows),
            'metrics': metrics, 'baseline_metrics': baseline, 'seeds': seeds, 'cost': cost,
            'delta': {k: metrics[k]-baseline[k] for k in metrics}, 'max_abs_replay_residual': residual,
            'case_set_sha256': digest([digest(r) for r in rows])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='frozen')
    parser.add_argument('--method', default='B0')
    parser.add_argument('--split', choices=('pilot', 'train', 'validation', 'test'), required=True)
    parser.add_argument('--lock', type=Path, help='External frozen confirmation JSON for the test split')
    parser.add_argument('--lock-sha256', help='Independently recorded SHA256 of that lock')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--audit', action='store_true', help='Rebuild inputs and replay saved scores without inference.')
    parser.add_argument('--device', default='replay', help='replay refuses cache misses. cuda:N enables BF16 supplementation.')
    args = parser.parse_args()
    require(all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.@+=-]*', x) for x in (args.run, args.method)), 'Unsafe run or method')
    require(args.limit is None or args.limit > 0, 'Invalid limit')
    require(args.device == 'replay' or re.fullmatch(r'cuda:\d+', args.device), 'Choose replay or cuda:N')
    if args.split == 'test':
        verify_confirmation(args)
    args.code_sha, args.selection_sha = sha(Path(__file__)), sha(OUT/f'{args.split}.json')
    start = time.monotonic()
    bundle = Bundle(args.split, args)
    students = Students(bundle, args.device)
    folder = OUTPUT / args.run / args.method / args.split
    rows = []
    for meta in bundle.selected[:args.limit]:
        try:
            rows.append(process(bundle, students, meta, args, folder))
        except Exception as exc:
            save(folder / 'pending' / f"{meta['position']:04d}.{time.time_ns()}.json",
                 {'position': meta['position'], 'error': type(exc).__name__, 'details': str(exc),
                  'code_sha256': args.code_sha, 'status': 'pending'})
            raise
        if len(rows) % 20 == 0:
            print(f"{len(rows)}/{len(bundle.selected)} in {time.monotonic()-start:.1f}s", flush=True)
    summary = summarize(bundle, args, rows)
    if args.split == 'test':
        verify_confirmation(args)
        summary['lock_sha256'] = args.lock_sha256
        summary['failure_reasons'] = dict(Counter(r['reason'] for row in rows for r in row['seeds'].values()
                                                  if r['status'] != 'ok'))
        successful = [r for r in rows if r['status'] == 'ok']
        summary['common_success'] = {'reports': len(successful),
                                     'metrics': average([r['metrics'] for r in successful]) if successful else None,
                                     'baseline_metrics': average([r['baseline_metrics'] for r in successful]) if successful else None}
    suffix = f'.first{args.limit}' if args.limit else ''
    summary_path = folder / f'summary{suffix}.json'
    if args.audit:
        require(sealed(summary_path) == summary, 'Saved summary mismatch')
        seal(folder / f'audit{suffix}.json', {'status': 'passed', 'reports': len(rows),
            'summary_sha256': sha(summary_path), 'max_abs_replay_residual': summary['max_abs_replay_residual']})
    else:
        seal(summary_path, summary)
    print(json.dumps(summary, indent=2))
    print(f"Elapsed {time.monotonic()-start:.2f}s")


if __name__ == '__main__':
    main()
