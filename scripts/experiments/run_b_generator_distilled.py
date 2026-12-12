"""Apply the registered frozen distilled C to replacement-B prepared evidence.

Only stdlib and datasets are imported before the frozen scorer activates its
own package. No live-repository scorer, generator, or retrieval code is imported.
"""
import argparse
import ast
import copy
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import stat
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'query_sha256', 'labels_sha256')
VARIANTS = ('original_0p6b', 'max_only', 'full_distilled')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def source_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_sealed(path, value):
    save(path, value)
    temporary = path.with_suffix('.sha256.tmp')
    temporary.write_text(sha256_file(path) + '\n')
    temporary.replace(path.with_suffix('.sha256'))


def sealed(path):
    if not path.exists() or not path.with_suffix('.sha256').exists():
        raise ValueError('Pending or uncommitted artifact: ' + str(path))
    if sha256_file(path) != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Artifact checksum changed: ' + str(path))
    return read(path)


def load_runtime(bundle):
    path = bundle / 'code/scripts/experiments/run_frozen_distilled_baseline.py'
    spec = importlib.util.spec_from_file_location('b_swap_frozen_distilled_runtime', path)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    return runtime


class VerifiedBundleProof:
    """Reuse one full hash audit only while every file's stat/inventory is unchanged."""
    def __init__(self, bundle, manifest_sha, verification):
        self.bundle = Path(bundle).resolve()
        self.manifest_sha = manifest_sha
        self.verification = verification
        if verification['status'] != 'passed' or verification['manifest_sha256'] != manifest_sha:
            raise ValueError('Invalid full bundle verification proof')
        self.snapshot = self.stat_snapshot()

    def stat_snapshot(self):
        result = {}
        for path in self.bundle.rglob('*'):
            info = path.lstat()
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError('Unexpected file/symlink in verified frozen bundle')
            result[path.relative_to(self.bundle).as_posix()] = (
                info.st_mode, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return result

    def verify(self, bundle, expected_manifest_sha256=None):
        if (Path(bundle).resolve() != self.bundle or expected_manifest_sha256 != self.manifest_sha
                or sha256_file(self.bundle / 'manifest.json') != self.manifest_sha
                or self.stat_snapshot() != self.snapshot):
            raise ValueError('Frozen bundle changed after complete verification')
        return copy.deepcopy(self.verification)

    @contextmanager
    def reuse_for_construction(self, runtime):
        original = runtime.verify_bundle
        runtime.verify_bundle = self.verify
        try:
            yield
        finally:
            runtime.verify_bundle = original


def frozen_document_order(prepared):
    """Reproduce frozen source_case's old-RRF-pool then new-AB batch order."""
    if prepared['status'] != 'ok':
        return prepared['documents']
    a, b = prepared['a_ranking'], prepared['b_ranking']
    ar = {row['file_path']: row['rank'] for row in a}
    br = {row['file_path']: row['rank'] for row in b}
    if ar.keys() != br.keys():
        raise ValueError('A/B ranking inventories differ')
    primary = [row['file_path'] for row in b[:40]]
    for row in a:
        if len(primary) >= 50:
            break
        if row['file_path'] not in primary:
            primary.append(row['file_path'])
    old_order = sorted(primary, key=lambda p: (-(1 / (60 + ar[p]) + 1 / (60 + br[p])), p))
    pool = set(prepared['ab_order'])
    path_order = [p for p in dict.fromkeys(old_order + prepared['ab_order']) if p in pool]
    lookup = {doc['chunk_id']: doc for doc in prepared['documents']}
    if len(lookup) != len(prepared['documents']):
        raise ValueError('Duplicate prepared chunk ID')
    ids = list(dict.fromkeys(cid for path in path_order for cid in prepared['chunk_ids'][path]))
    if set(ids) != set(lookup) or any(lookup[cid]['file_path'] != path
            for path in path_order for cid in prepared['chunk_ids'][path]):
        raise ValueError('Frozen document ordering changed selected chunk membership')
    return [lookup[cid] for cid in ids]


def convert_prepared(prepared, runtime, reference_metadata=None):
    """No labels, generated hypothesis or retrieval scores enter the scorer."""
    inp = {key: prepared[key] for key in FIELDS}
    if reference_metadata is not None:
        if any(reference_metadata[key] != prepared[key] for key in FIELDS):
            raise ValueError('Frozen reference input metadata differs from current report')
        inp['partition'] = reference_metadata['partition']
    elif 'partition' in prepared:
        inp['partition'] = prepared['partition']
    inp.update(status=prepared['status'], query=prepared.get('query', ''),
               new_order=prepared['ab_order'], documents=frozen_document_order(prepared))
    prior = prepared.get('prior', {})
    inp['packets'] = runtime.canonical_packets(inp['documents'])
    runtime.validate_input(inp, prior)
    return inp, prior


class SharedMaxScorer:
    """Cache one case's exact Max call for the same seed's two joint variants."""
    def __init__(self, scorer, runtime):
        self.scorer, self.runtime = scorer, runtime
        self.identity = scorer.identity
        self.begin_case()

    def begin_case(self):
        self.key = self.values = None
        self.fresh_calls = self.reused_calls = 0

    def score(self, query, documents):
        key = self.runtime.json_digest({'query': query, 'documents': documents})
        if self.key is not None:
            if self.key != key:
                raise ValueError('Two distilled variants requested different Max inputs')
            self.reused_calls += 1
            return copy.deepcopy(self.values)
        values = self.scorer.score(query, documents)
        self.key, self.values = key, copy.deepcopy(values)
        self.fresh_calls += 1
        return values


class PairedPipelines:
    def __init__(self, runtime, bundle, seed, manifest_sha, factory=None, verification_proof=None):
        factory = factory or runtime.FrozenDistilledPipeline
        scope = verification_proof.reuse_for_construction(runtime) if verification_proof else nullcontext()
        with scope:
            self.full = factory(bundle, 'full_distilled', seed, 'cuda:0', manifest_sha)
            self.control = factory(bundle, 'max_only', seed, 'cuda:0', manifest_sha)
            if (self.full.adapter_hashes['max'] != self.control.adapter_hashes['max']
                    or self.full.scorers['max'].identity != self.control.scorers['max'].identity):
                raise ValueError('Paired variants have different distilled Max identities')
            self.shared = SharedMaxScorer(self.full.scorers['max'], runtime)
            self.full.scorers['max'] = self.control.scorers['max'] = self.shared
            self.original = None
            if seed == 20261203:
                self.original = factory(bundle, 'original_0p6b', None, 'cuda:0', manifest_sha)
                if self.original.scorers['joint'].identity != self.control.scorers['joint'].identity:
                    raise ValueError('Original-joint model identities differ')
                self.original.scorers['joint'] = self.control.scorers['joint']

    def score(self, inp, prior):
        self.shared.begin_case()
        full = self.full.score(inp, prior)
        control = self.control.score(inp, prior)
        if (full['chunk_scores'] != control['chunk_scores'] or full['max_scores'] != control['max_scores']
                or full['orders']['Max'] != control['orders']['Max']):
            raise ValueError('Paired distilled variants changed shared Max scores')
        expected = 1 if inp['status'] == 'ok' else 0
        if self.shared.fresh_calls != expected or self.shared.reused_calls != expected:
            raise ValueError('Unexpected number of shared Max inference calls')
        result = {'max_only': control, 'full_distilled': full}
        if self.original is not None:
            result['original_0p6b'] = self.original.score(inp, prior)
        return result


def verify_upstream(folder, meta, row, protocol_sha, generation_identity):
    path = folder / 'prepared' / f'{meta["position"]:04d}.json'
    prepared = sealed(path)
    generation_path = folder / 'generation' / f'{meta["position"]:04d}.json'
    generation = sealed(generation_path)
    if (any(prepared.get(key) != meta[key] for key in FIELDS) or generation['sample'] != meta
            or prepared['protocol_sha256'] != protocol_sha
            or prepared['generation_sha256'] != sha256_file(generation_path)
            or generation['identity_sha256'] != source_digest(generation_identity)
            or generation['payload'] != {'original_report': row['body']}
            or generation['payload_sha256'] != source_digest(generation['payload'])
            or generation['original_report_sha256'] != hashlib.sha256(row['body'].encode()).hexdigest()
            or prepared['gold'] != ast.literal_eval(row['updated_files'])):
        raise ValueError('Prepared evidence or generator/report lineage changed')
    if generation['status'] != prepared['status']:
        raise ValueError('Prepared status differs from generation')
    if prepared['status'] == 'failed':
        if (prepared.get('error_type') != 'GenerationError' or prepared.get('error') != generation['generation_error']
                or prepared['ab_order'] or prepared['documents'] or prepared.get('prior')):
            raise ValueError('Only empty, terminal generation failures may propagate')
    elif prepared['status'] == 'ok':
        for relative, checksum in prepared['source_hashes'].items():
            if sha256_file(ROOT / relative) != checksum:
                raise ValueError('Prepared source/chunk asset changed')
        result_path = folder / prepared['b_result_file']
        result = sealed(result_path)
        if (sha256_file(result_path) != prepared['b_result_sha256'] or result['ranking'] != prepared['b_ranking']
                or result['query'] != generation['query'] or result['generation_sha256'] != prepared['generation_sha256']
                or result['protocol_sha256'] != protocol_sha):
            raise ValueError('Prepared replacement-B ranking changed')
    else:
        raise ValueError('Unknown prepared status')
    return prepared, path


def empty_variant(runtime, config, bundle, variant, seed, inp, prior, base_hashes):
    return {'status': 'failed', 'variant': variant, 'seed': None if variant == 'original_0p6b' else seed,
            'bundle_manifest_sha256': config['manifest_sha256'],
            'input_content_sha256': runtime.json_digest(inp), 'prior_content_sha256': runtime.json_digest(prior),
            'model_files_sha256': base_hashes,
            'adapter_sha256': {'max': None if variant == 'original_0p6b' else sha256_file(bundle / f'models/max/seed{seed}/adapter.safetensors'),
                'joint': sha256_file(bundle / f'models/joint/seed{seed}/adapter.safetensors') if variant == 'full_distilled' else None},
            'prior': {}, 'chunk_scores': [], 'max_scores': {}, 'joint_scores': [],
            'orders': {'Max': [], 'C': []}, 'joint_counts': {'reused': 0, 'fresh': 0},
            'fresh_joint_requested': False}


def check_result(record, meta, prepared_sha, generation_sha, protocol_sha, seed, runtime):
    if (record['sample'] != meta or any(record.get(key) != meta[key] for key in FIELDS)
            or record['prepared_sha256'] != prepared_sha or record['generation_sha256'] != generation_sha
            or record['protocol_sha256'] != protocol_sha or record['seed'] != seed
            or set(record['variants']) != set(VARIANTS)):
        raise ValueError('Distilled result resume identity changed')
    for variant in VARIANTS:
        value = record['variants'][variant]
        expected_seed = None if variant == 'original_0p6b' else seed
        if (value['variant'] != variant or value['seed'] != expected_seed or value['status'] != record['status']
                or value['input_content_sha256'] != runtime.json_digest(record['input'])
                or value['prior_content_sha256'] != runtime.json_digest(record['prior'])):
            raise ValueError('Distilled result input/variant identity changed')


def original_from_first_seed(arm_folder, meta, inp, prior, prepared_sha, generation_sha,
                             runtime, current_protocol, base_hashes):
    path = arm_folder / 'distilled/seed20261203' / f'{meta["position"]:04d}.json'
    saved = sealed(path)
    value = saved['variants']['original_0p6b']
    protocol_path = path.parent / 'protocol.json'
    if (read(protocol_path) != {**current_protocol, 'seed': 20261203}
            or saved['protocol_sha256'] != sha256_file(protocol_path)
            or saved['seed'] != 20261203
            or value['bundle_manifest_sha256'] != current_protocol['config']['manifest_sha256']
            or value['model_files_sha256'] != base_hashes
            or value['adapter_sha256'] != {'max': None, 'joint': None}):
        raise ValueError('First-seed original control has a different frozen protocol/model')
    if (saved['sample'] != meta or saved['prepared_sha256'] != prepared_sha
            or saved['generation_sha256'] != generation_sha or saved['input'] != inp or saved['prior'] != prior
            or value['variant'] != 'original_0p6b' or value['seed'] is not None
            or value['input_content_sha256'] != runtime.json_digest(inp)
            or value['prior_content_sha256'] != runtime.json_digest(prior)):
        raise ValueError('First-seed original control differs from current input/prior')
    return copy.deepcopy(value), {'path': path.relative_to(arm_folder).as_posix(), 'sha256': sha256_file(path)}


def run(config_path, output, arm, seed, requested=None, preflight=False):
    from datasets import load_from_disk
    config = read(config_path)
    source_config = read(ROOT / config['source_config'])
    if (arm not in config['arms'] or seed not in config['seeds'] or config['seeds'] != [20261203, 20261204]
            or config['variants'] != list(VARIANTS) or config['default_variant'] != 'full_distilled'):
        raise ValueError('Frozen paired seeds/variants changed')
    definition_path = ROOT / config['baseline_definition']
    definition = read(definition_path)
    bundle = ROOT / config['bundle']
    if (sha256_file(definition_path) != config['baseline_definition_sha256']
            or definition['manifest_sha256'] != config['manifest_sha256']
            or definition['bundle'] != config['bundle']
            or sha256_file(bundle / 'inference.json') != config['inference_sha256']):
        raise ValueError('Registered frozen baseline changed')
    runtime = load_runtime(bundle)
    verification = runtime.verify_bundle(bundle, config['manifest_sha256'])
    verification_proof = VerifiedBundleProof(bundle, config['manifest_sha256'], verification)
    runtime.validate_config(read(bundle / 'inference.json'))
    selection = read(ROOT / config['selection'])
    if (selection != read(ROOT / source_config['selection'])
            or len(selection['samples']) != 2294 or source_digest(selection['samples']) != selection['selection_sha256']):
        raise ValueError('Use the unchanged complete original selection')
    dataset = ROOT / 'datasets' / source_config['dataset']
    rows = load_from_disk(str(dataset))[source_config['split']]
    if (len(rows) != 2294 or sha256_file(dataset / source_config['split'] / 'dataset_info.json')
            != selection['dataset_metadata_sha256']):
        raise ValueError('Dataset or its metadata changed')
    positions = list(range(1, 2295)) if requested is None else sorted(int(v) for v in requested.split(','))
    if not positions or len(set(positions)) != len(positions) or any(not 1 <= p <= 2294 for p in positions):
        raise ValueError('Invalid or duplicate full-selection positions')
    arm_folder = output / arm
    generation_identity = read(arm_folder / 'generation_identity.json')
    upstream_protocol_sha = sha256_file(arm_folder / 'downstream_protocol.json')
    folder = arm_folder / 'distilled' / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {'config': config, 'arm': arm, 'seed': seed,
        'selection_sha256': selection['selection_sha256'], 'bundle_verification': verification,
        'source_config_sha256': sha256_file(ROOT / config['source_config']),
        'definition_sha256': sha256_file(definition_path),
        'generation_identity_sha256': source_digest(generation_identity),
        'downstream_protocol_sha256': upstream_protocol_sha,
        'runner_sha256': sha256_file(Path(__file__)),
        'frozen_entrypoint_sha256': sha256_file(bundle / 'code/scripts/experiments/run_frozen_distilled_baseline.py'),
        'max_reuse': 'One exact query/documents Max call per case; same-seed frozen scorer shared across the two joint variants',
        'original_control': 'Compute once with frozen original_0p6b during seed20261203; seed20261204 verifies exact inputs/prior and reuses',
        'document_order': 'Frozen source_case order: old RRF60(B40 plus A-fill) files first, then new AB additions; same selected chunk IDs/text',
        'bundle_integrity': 'Full content hash audit once per process; constructors recheck manifest SHA and every path/type/device/inode/size/mtime/ctime before proof reuse',
        'failure_policy': 'Propagate terminal B-generation failure; all scorer/integrity/runtime errors stop pending'}
    with (folder / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'protocol.json').exists() and read(folder / 'protocol.json') != protocol:
            raise ValueError('Distilled resume protocol changed')
        save(folder / 'protocol.json', protocol)
        protocol_sha = sha256_file(folder / 'protocol.json')
        records, pipelines = [], None
        base_hashes = read(bundle / f'models/max/seed{seed}/adapter_config.json')['base_files_sha256']
        summary = {'status': 'running', 'arm': arm, 'seed': seed, 'selected_samples': len(positions),
                   'positions': positions, 'processed': 0, 'attempted_samples': 0,
                   'successful_samples': 0, 'failed_samples': 0,
                   'pending_samples': len(positions), 'started_at': datetime.now(timezone.utc).isoformat()}
        try:
            for position in positions:
                meta = selection['samples'][position - 1]
                row = rows[meta['dataset_row']]
                if (meta['position'] != position or meta['dataset_row'] != position - 1
                        or (row['repo_name'], row['issue_id'], row['before_fix_sha'])
                        != tuple(meta[k] for k in ('repository', 'issue_id', 'before_fix_sha'))
                        or hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest() != meta['query_sha256']
                        or hashlib.sha256(str(row['updated_files']).encode()).hexdigest() != meta['labels_sha256']):
                    raise ValueError('Selected report/query/labels changed')
                prepared, prepared_path = verify_upstream(arm_folder, meta, row, upstream_protocol_sha, generation_identity)
                reference_input = read(bundle / f'inputs/{position:04d}.json')
                inp, prior = convert_prepared(prepared, runtime, reference_input)
                reused_original = reused_from = None
                if seed == 20261204 and not preflight:
                    reused_original, reused_from = original_from_first_seed(arm_folder, meta, inp, prior,
                        sha256_file(prepared_path), prepared['generation_sha256'], runtime, protocol, base_hashes)
                path = folder / f'{position:04d}.json'
                if preflight:
                    records.append({'status': prepared['status']})
                    continue
                if path.with_suffix('.sha256').exists():
                    result = sealed(path)
                    check_result(result, meta, sha256_file(prepared_path), prepared['generation_sha256'], protocol_sha, seed, runtime)
                    if result['input'] != inp or result['prior'] != prior or result['gold'] != prepared['gold']:
                        raise ValueError('Saved distilled source evidence or labels changed')
                    if reused_original is not None and (result['variants']['original_0p6b'] != reused_original
                            or result.get('original_reused_from') != reused_from):
                        raise ValueError('Saved original-control reuse changed')
                else:
                    if path.exists():
                        archive = folder / 'incomplete' / f'{position:04d}_{time.time_ns()}.json'
                        archive.parent.mkdir(exist_ok=True)
                        path.rename(archive)
                    started = time.monotonic()
                    if prepared['status'] == 'ok':
                        if pipelines is None:
                            pipelines = PairedPipelines(runtime, bundle, seed, config['manifest_sha256'],
                                                       verification_proof=verification_proof)
                        variants = pipelines.score(inp, prior)
                    else:
                        variants = {name: empty_variant(runtime, config, bundle, name, seed, inp, prior, base_hashes)
                                    for name in VARIANTS}
                    if reused_original is not None:
                        variants['original_0p6b'] = reused_original
                    result = {**meta, 'sample': meta, 'status': prepared['status'], 'seed': seed,
                        'gold': prepared['gold'], 'query': prepared.get('query', ''),
                        'missing_gold': prepared.get('missing_gold', []), 'input': inp, 'prior': prior,
                        'variants': variants, 'prepared_sha256': sha256_file(prepared_path),
                        'generation_sha256': prepared['generation_sha256'], 'protocol_sha256': protocol_sha,
                        'distilled_max_inference_passes': 1 if prepared['status'] == 'ok' else 0,
                        'original_max_inference_passes': 1 if prepared['status'] == 'ok' and seed == 20261203 else 0,
                        'elapsed_seconds': time.monotonic() - started}
                    if reused_from is not None:
                        result['original_reused_from'] = reused_from
                    if prepared['status'] != 'ok':
                        result.update(error_type=prepared['error_type'], error=prepared['error'])
                    check_result(result, meta, sha256_file(prepared_path), prepared['generation_sha256'], protocol_sha, seed, runtime)
                    save_sealed(path, result)
                records.append(result)
                summary.update(processed=len(records), attempted_samples=len(records),
                    successful_samples=sum(r['status'] == 'ok' for r in records),
                    failed_samples=sum(r['status'] == 'failed' for r in records), pending_samples=len(positions) - len(records))
                save(folder / 'summary.json', summary)
                print(f'{arm} seed{seed} position{position}: {result["status"]}', flush=True)
        except BaseException as error:
            summary.update(status='stopped_infrastructure_failure', error_type=type(error).__name__, error=str(error),
                           processed=len(records), attempted_samples=len(records), pending_samples=len(positions) - len(records))
            save(folder / 'summary.json', summary)
            save(folder / f'error_{time.time_ns()}.json', {**summary, 'traceback': traceback.format_exc()})
            raise
        summary.update(status='preflight_passed' if preflight else 'completed', processed=len(records),
                       attempted_samples=len(records),
                       successful_samples=sum(r['status'] == 'ok' for r in records),
                       failed_samples=sum(r['status'] == 'failed' for r in records), pending_samples=0,
                       model_loaded=pipelines is not None, finished_at=datetime.now(timezone.utc).isoformat())
        save(folder / ('preflight.json' if preflight else 'summary.json'), summary)
        return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/b_generator_swap_distilled_20261204.json'))
    parser.add_argument('--model', choices=('mistral7b', 'qwen25coder7b'), required=True)
    parser.add_argument('--seed', type=int, choices=(20261203, 20261204), required=True)
    parser.add_argument('--positions')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = read(config_path)
    print(json.dumps(run(config_path, (ROOT / (args.output or config['output'])).resolve(), args.model,
                         args.seed, args.positions, args.preflight), indent=2))
