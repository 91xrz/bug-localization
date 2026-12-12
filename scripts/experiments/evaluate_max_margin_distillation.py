"""Evaluate a Max-only student with an immutable, original 0.6B joint scorer.

The candidate pool, code packets and raw .75z+.25u+4p formula remain frozen.
Joint scores are independent per file: verified old scores may be reused even
when the student's Max head changes. New joint inputs use a separate base model.
"""
import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.bm25 import ranking_metrics
from bug_localization.evidence_packets import file_packets
from bug_localization.reranking import LocalReranker
from bug_localization.snapshot import sha256_file
from run_reranker_capacity500 import max_order, rank_scores

DEFAULT_OUTPUT = ROOT / 'results/max_margin_distillation/20261203_v1'
LEGACY = ROOT / 'results/ab_structure_newc/20261123_fixed500'
BOUNDED = ROOT / 'results/bounded_c_full_swe/20261202_v1'
METRICS = {'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10',
           'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
           'Recall@10': 'recall_at_k'}
IDENTITY = ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def checked(path, expected):
    if sha256_file(Path(path)) != expected:
        raise ValueError('Frozen file changed: ' + str(path))
    return read(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    os.replace(temporary, path)


@contextmanager
def locked(path, nonblocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def model_identity(identity):
    """Ignore machine paths/device indices, retain numerical scorer identity."""
    keys = ('files_sha256', 'torch', 'transformers', 'dtype', 'score',
            'prompt_prefix', 'prompt_suffix')
    result = {k: identity[k] for k in keys if k in identity}
    result['files_sha256'] = {k: v for k, v in result.get('files_sha256', {}).items()
                              if k not in ('special_tokens_map.json', 'chat_template.jinja')}
    if 'score' in result:
        result['score'] = result['score'].split(';', 1)[0].strip()
    return result


def student_fingerprint(rr):
    """Hash actual in-memory tensors, including frozen parameters and adapters."""
    import torch
    h = hashlib.sha256(json.dumps(model_identity(rr.identity), sort_keys=True).encode())
    for name, tensor in sorted(rr.model.state_dict().items()):
        h.update(name.encode())
        h.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        raw = tensor.detach().contiguous().reshape(-1).cpu().view(torch.uint8)
        h.update(raw.numpy().tobytes())
    return h.hexdigest()


def packet_hash(query, packet):
    # Match the historical producer's exact JSON encoding (including spaces).
    return hashlib.sha256(json.dumps({'query': query, 'packet': packet},
                                     sort_keys=True).encode()).hexdigest()


def load_input(row):
    inp = checked(Path(row['input_file']), row['input_sha256'])
    for key in IDENTITY:
        if key in inp and inp[key] != row[key]:
            raise ValueError('Report/input identity differs: ' + key)
    if inp['status'] != row['status']:
        raise ValueError('Report/input status differs')
    if row['status'] != 'ok':
        if row['paths']:
            raise ValueError('Failed report must have an empty candidate pool')
        return inp
    docs = inp['documents']
    if len({d['chunk_id'] for d in docs}) != len(docs):
        raise ValueError('Duplicate selected chunk')
    paths = row['paths']
    if len(paths) != len(set(paths)) or set(paths) != {d['file_path'] for d in docs}:
        raise ValueError('Input/candidate inventory differs')
    if set(row['prior']) != set(paths):
        raise ValueError('Candidate/prior inventory differs')
    canonical = file_packets(docs)
    given = {p['file_path']: p['document'] for p in inp['packets']}
    if len(given) != len(inp['packets']) or given != {p['file_path']: p['document'] for p in canonical}:
        raise ValueError('Joint documents differ from the frozen selected chunks')
    return {**inp, 'packets': canonical}


class JointScores:
    """Verified historical scores plus a locked cache of base-model additions."""
    def __init__(self, output, device, config, base_identity, factory=None):
        self.output, self.device = Path(output), device
        self.config = dict(config)
        self.base_identity = model_identity(base_identity)
        self.base_files = dict(base_identity.get('files_sha256', {}))
        self.factory = factory or LocalReranker
        self.scorer = None
        self.legacy = Path(config.get('legacy_joint_run', LEGACY))
        self.bounded = Path(config.get('bounded_joint_run', BOUNDED))
        self.legacy_plan = None
        self.bounded_protocol = None
        self.cache_identity = digest({'model': self.base_identity, 'all_recorded_files': self.base_files,
                                      'instruction': config['instruction'], 'max_tokens': 4096})

    def _check_source_model(self, protocol, scorer_config):
        if model_identity(protocol['model_identity']) != self.base_identity:
            raise ValueError('Historical joint scorer identity differs from the base 0.6B')
        source_files = protocol['model_identity']['files_sha256']
        if any(source_files[k] != self.base_files[k] for k in source_files.keys() & self.base_files.keys()):
            raise ValueError('Historical joint tokenizer metadata differs')
        if scorer_config['instruction'] != self.config['instruction'] or scorer_config['max_tokens'] != 4096:
            raise ValueError('Historical joint prompt or input budget differs')

    def historical(self, row, inp):
        if self.config.get('reuse_historical_joint', True) is False:
            return {}
        packets = {p['file_path']: p for p in inp['packets']}
        expected = {p: packet_hash(inp['query'], packet) for p, packet in packets.items()}
        if self.legacy_plan is None:
            protocol = read(self.legacy / 'protocol.json')
            self._check_source_model(protocol, protocol['reranker'])
            self.legacy_plan = {r['dataset_row']: r for r in read(self.legacy / 'plan.json')}
        entry = self.legacy_plan.get(row['dataset_row'])
        if entry is not None:
            feat = checked(self.legacy / entry['feature_file'], entry['feature_sha256'])
            if any(feat[k] != row[k] for k in IDENTITY):
                raise ValueError('Historical 500 joint identity differs')
            rec = read(self.legacy / 'records' / f"{entry['position']:03d}.json")
            extra_path = self.legacy / rec['path']
            extra = checked(extra_path, rec['sha256'])
            values = {**feat['cached_joint'], **{r['file_path']: r for r in extra['scores']}}
            return {p: {'score': float(values[p]['score']), 'packet_sha256': h,
                        'source': 'historical500', 'source_score_sha256': rec['sha256'],
                        'source_feature_sha256': entry['feature_sha256']}
                    for p, h in expected.items()
                    if p in values and feat['packet_inputs_sha256'].get(p) == h}
        if self.bounded_protocol is None:
            self.bounded_protocol = read(self.bounded / 'protocol.json')
            self._check_source_model(self.bounded_protocol, self.bounded_protocol['joint_config'])
        source = self.bounded / 'scored' / f"{row['position']:04d}.json"
        if not source.exists():
            return {}
        checksum = source.with_suffix('.sha256').read_text().strip()
        scored = checked(source, checksum)
        if any(scored[k] != row[k] for k in IDENTITY):
            raise ValueError('Historical full-cohort joint identity differs')
        if scored['protocol_sha256'] != sha256_file(self.bounded / 'protocol.json'):
            raise ValueError('Historical full-cohort score protocol differs')
        return {p: {'score': float(score['score']), 'packet_sha256': expected[p],
                    'source': 'historical2294', 'source_score_sha256': checksum}
                for p, score in scored.get('joint_scores', {}).items()
                if p in expected and scored.get('joint_packets_sha256', {}).get(p) == expected[p]}

    def _infer(self, query, docs):
        if self.scorer is None:
            cfg = {**read(ROOT / 'configs/retrieval/reranker.json'),
                   'model_path': 'models/Qwen3-Reranker-0.6B', 'device': self.device,
                   'max_tokens': 4096, 'batch_size': self.config.get('joint_batch_size', 8),
                   'instruction': self.config['instruction']}
            self.scorer = self.factory(ROOT, cfg)
            if model_identity(self.scorer.identity) != self.base_identity:
                raise ValueError('Fresh joint scorer differs from the original base model')
            if any('lora' in name.lower() or 'adapter' in name.lower()
                   for name, _ in self.scorer.model.named_parameters()):
                raise ValueError('The joint scorer must not contain a student adapter')
        return self.scorer.score(query, docs)

    def get(self, row, inp, head):
        packets = {p['file_path']: p for p in inp['packets']}
        if len(head) != len(set(head)) or not set(head) <= set(packets):
            raise ValueError('Invalid student Max head')
        name = hashlib.sha256(row['id'].encode()).hexdigest()
        folder = self.output / 'joint_cache' / self.cache_identity
        path = folder / (name + '.json')
        with locked(folder / (name + '.lock')):
            identity = {'id': row['id'], 'input_sha256': row['input_sha256'],
                        'scorer_sha256': self.cache_identity}
            if path.exists():
                stored = read(path)
                content_sha = stored.pop('content_sha256', None)
                if content_sha != digest(stored):
                    raise ValueError('Joint cache content checksum differs')
                if any(stored[k] != v for k, v in identity.items()):
                    raise ValueError('Joint cache identity changed')
                scores = stored['scores']
            else:
                scores = self.historical(row, inp)
            for p, value in scores.items():
                if p not in packets or value['packet_sha256'] != packet_hash(inp['query'], packets[p]):
                    raise ValueError('Cached joint input differs')
                if not math.isfinite(value['score']):
                    raise ValueError('Nonfinite cached joint score')
            missing = [p for p in head if p not in scores]
            if missing:
                values = self._infer(inp['query'], [packets[p]['document'] for p in missing])
                if len(values) != len(missing):
                    raise ValueError('Incomplete fresh joint scores')
                for p, value in zip(missing, values, strict=True):
                    if not math.isfinite(value['score']):
                        raise ValueError('Nonfinite fresh joint score')
                    scores[p] = {**value, 'packet_sha256': packet_hash(inp['query'], packets[p]),
                                 'source': 'fresh_original_0.6B'}
            content = {**identity, 'scores': scores}
            save(path, {**content, 'content_sha256': digest(content)})
            return ([{'file_path': p, **scores[p]} for p in head],
                    {'fresh': len(missing), 'reused': len(head) - len(missing)})

    def close(self):
        if self.scorer is not None:
            del self.scorer
            self.scorer = None
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def metric_values(order, gold):
    raw = ranking_metrics(order, gold, 10)
    return {name: raw[key] for name, key in METRICS.items()}


def summarize(cases):
    count = len(cases)
    methods = {method: {metric: sum(c['metrics'][method][metric] for c in cases) / count
                        if count else None for metric in METRICS}
               for method in ('Max', 'C')}
    transitions = {}
    for method in ('Max', 'C'):
        corrected = [c['id'] for c in cases
                     if c['metrics'][method]['Top1'] and not c['baseline_metrics'][method]['Top1']]
        regressed = [c['id'] for c in cases
                     if not c['metrics'][method]['Top1'] and c['baseline_metrics'][method]['Top1']]
        transitions[method] = {'corrected': len(corrected), 'regressed': len(regressed),
                               'net': len(corrected) - len(regressed),
                               'corrected_ids': corrected, 'regressed_ids': regressed}
    return {'reports': count, 'successful': sum(c['status'] == 'ok' for c in cases),
            'methods': methods, 'transitions': transitions}


def evaluate(rr, rows, out, label, device, config):
    """Return aggregate metrics; all report-level raw evidence is persisted.

    Existing labels resume only for identical in-memory model, rows and code.
    config may set chunk_batch_size, joint_batch_size and historical cache roots.
    """
    label_path = Path(label)
    if label_path.is_absolute() or '..' in label_path.parts or not label_path.parts:
        raise ValueError('Evaluation label must be a safe relative path')
    rows = list(rows)
    if len({r['id'] for r in rows}) != len(rows) or len({r['position'] for r in rows}) != len(rows):
        raise ValueError('Duplicate evaluation reports')
    out = Path(out)
    folder = out / 'evaluations' / label_path
    cfg = {**read(ROOT / 'configs/retrieval/reranker.json'),
           'instruction': rr.config['instruction'], **config}
    if cfg.get('packet_weight', .25) != .25 or cfg.get('prior_weight', 4.) != 4. or cfg.get('head', 10) != 10:
        raise ValueError('The Max experiment fixes .75z+.25u+4p and head10')
    if Path(rr.config['model_path']).name != 'Qwen3-Reranker-0.6B':
        raise ValueError('Student must use the original 0.6B base')
    if cfg['instruction'] != rr.config['instruction']:
        raise ValueError('Student instruction differs from evaluation')
    manifest = {'label': label, 'student_sha256': student_fingerprint(rr),
                'rows_sha256': digest(rows), 'config_sha256': digest(cfg),
                'evaluator_sha256': sha256_file(Path(__file__)),
                'scorer_sha256': sha256_file(ROOT / 'src/bug_localization/reranking.py'),
                'formula': '.75z+.25u+4p', 'head': 10, 'chunk_max_tokens': 1536,
                'joint_max_tokens': 4096}
    with locked(folder / 'evaluation.lock', nonblocking=True):
        manifest_path = folder / 'manifest.json'
        if manifest_path.exists() and read(manifest_path) != manifest:
            raise ValueError('Evaluation label already belongs to another model, rows or protocol')
        save(manifest_path, manifest)
        manifest_sha = digest(manifest)
        joint = JointScores(out, device, cfg, rr.identity)
        original_config = dict(rr.config)
        was_training = rr.model.training
        rr.model.eval()
        rr.config.update(batch_size=cfg.get('chunk_batch_size', 16), max_tokens=1536)
        cases, started = [], time.monotonic()
        try:
            for row in rows:
                target = folder / 'cases' / f"{row['position']:04d}.json"
                row_sha = digest(row)
                if target.exists() and target.with_suffix('.sha256').exists():
                    case = checked(target, target.with_suffix('.sha256').read_text().strip())
                    if case['manifest_sha256'] != manifest_sha or case['row_sha256'] != row_sha:
                        raise ValueError('Existing evaluation case belongs to another protocol')
                    checked(Path(row['input_file']), row['input_sha256'])
                else:
                    before = time.monotonic()
                    inp = load_input(row)
                    chunks, packets, counts = [], [], {'fresh': 0, 'reused': 0}
                    orders, z = {'Max': [], 'C': []}, {}
                    if row['status'] == 'ok':
                        values = rr.score(inp['query'], [d['embedding_text'] for d in inp['documents']])
                        if len(values) != len(inp['documents']):
                            raise ValueError('Incomplete student chunk scores')
                        chunks = [{k: d[k] for k in ('chunk_id', 'file_path')} | value
                                  for d, value in zip(inp['documents'], values, strict=True)]
                        base, z = max_order(row['paths'], chunks)
                        packets, counts = joint.get(row, inp, base[:10])
                        ranked = rank_scores(row['paths'], chunks, packets, row['prior'])
                        orders = {'Max': ranked['Max'], 'C': ranked['ABC']}
                    case = {k: row[k] for k in ('id', 'position', *IDENTITY, 'status', 'hard', 'gold')}
                    case.update(manifest_sha256=manifest_sha, row_sha256=row_sha,
                                input_sha256=row['input_sha256'], chunk_scores=chunks,
                                max_scores=z, joint_scores=packets, prior=row['prior'], orders=orders,
                                metrics={k: metric_values(v, row['gold']) for k, v in orders.items()},
                                baseline_metrics={'Max': metric_values(row['base_order'], row['gold']),
                                                  'C': metric_values(row['base_final_order'], row['gold'])},
                                joint_counts=counts, elapsed_seconds=time.monotonic() - before)
                    save(target, case)
                    target.with_suffix('.sha256').write_text(sha256_file(target) + '\n')
                cases.append(case)
                if len(cases) % 25 == 0 or len(cases) == len(rows):
                    save(folder / 'progress.json', {'label': label, 'processed': len(cases),
                                                   'total': len(rows), 'updated_unix': time.time()})
                    print(f"evaluation {label}: {len(cases)}/{len(rows)}", flush=True)
            summary = {**summarize(cases), 'label': label, 'manifest_sha256': manifest_sha,
                       'student_sha256': manifest['student_sha256'],
                       'elapsed_seconds': time.monotonic() - started,
                       'groups': {name: summarize([c for c in cases if bool(c['hard']) == hard])
                                  for name, hard in (('hard', True), ('ordinary', False))},
                       'joint_counts': {k: sum(c['joint_counts'][k] for c in cases)
                                        for k in ('fresh', 'reused')}}
            save(folder / 'summary.json', summary)
            return summary
        finally:
            rr.config = original_config
            rr.model.train(was_training)
            joint.close()


def validate_test_selection(output, adapter, label=None):
    path = Path(output) / 'selection_locked.json'
    if not path.exists():
        raise ValueError('Test evaluation requires a frozen selection and its selected adapter')
    selection = read(path)
    if selection.get('protocol_sha256') and selection['protocol_sha256'] != sha256_file(Path(output) / 'protocol.json'):
        raise ValueError('Test selection belongs to another frozen protocol')
    if adapter is None:
        if label == 'base_test':
            return
        models = selection.get('models', [])
        if selection.get('selected', {}).get('epoch') == 0 and any(
                isinstance(m, dict) and m.get('adapter_path') is None for m in models):
            return
        raise ValueError('Unadapted test model is neither the selected base nor base_test control')
    adapter = Path(adapter).resolve()
    actual = sha256_file(adapter / 'adapter.safetensors')
    # Explicit selected/checkpoint records, never arbitrary hashes in metadata.
    entries = selection.get('models', selection.get('selected', selection.get('selections', selection)))
    entries = entries if isinstance(entries, list) else [entries]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        expected = entry.get('adapter_sha256')
        named = entry.get('adapter_path', entry.get('selected_adapter', entry.get('adapter')))
        if named and expected == actual:
            candidate = Path(named)
            if not candidate.is_absolute():
                candidate = Path(output) / candidate
            if candidate.resolve() == adapter:
                return
    raise ValueError('Requested test adapter is not the frozen selected checkpoint')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--label', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.split == 'test':
        validate_test_selection(args.output, args.adapter, args.label)
    protocol_path = args.output / 'protocol.json'
    protocol = read(protocol_path) if protocol_path.exists() else {}
    cfg = protocol.get('config', protocol)
    rows = read(args.output / 'data' / (args.split + '.json'))
    # Use the trainer's audited loader so its complete base-file identity agrees
    # with adapter_config.json (including optional tokenizer metadata).
    from train_max_margin_distillation import load_model
    rr = load_model(args.output, args.device)
    if args.adapter:
        from train_c_lora import load_adapter
        load_adapter(rr, args.adapter)
    result = evaluate(rr, rows, args.output, args.label, args.device, cfg)
    print(json.dumps(result['methods'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
