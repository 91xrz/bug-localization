"""Verify and run a self-contained frozen Max/joint distillation bundle.

Inputs are the already selected A+B candidate evidence and its file priors.
This entrypoint neither retrieves candidates nor reads repair labels.
"""
import sys

sys.dont_write_bytecode = True

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode()).hexdigest()


def packet_digest(query, packet):
    # Preserve the historical scorer's JSON representation, including spaces.
    return hashlib.sha256(json.dumps({'query': query, 'packet': packet}, sort_keys=True).encode()).hexdigest()


def bundle_path(bundle, relative):
    """Resolve only canonical relative paths without following bundle symlinks."""
    require(isinstance(relative, str) and relative and '\\' not in relative,
            'Expected a nonempty relative POSIX path')
    path = PurePosixPath(relative)
    require(not path.is_absolute() and path.as_posix() == relative
            and all(part not in ('.', '..') for part in path.parts),
            'Noncanonical or escaping bundle path: ' + relative)
    root = Path(bundle).resolve()
    candidate = root
    for part in path.parts:
        candidate = candidate / part
        require(not candidate.is_symlink(), 'Bundle symlinks are forbidden: ' + relative)
    require(candidate.resolve().is_relative_to(root), 'Bundle path escaped root: ' + relative)
    return candidate


def verify_bundle(bundle, expected_manifest_sha256=None):
    root = Path(bundle).resolve()
    require(root.is_dir(), 'Missing frozen bundle')
    manifest_path = bundle_path(root, 'manifest.json')
    checksum = sha256_file(manifest_path)
    if expected_manifest_sha256 is not None:
        require(checksum == expected_manifest_sha256, 'Bundle manifest differs from the registered version')
    manifest = read_json(manifest_path)
    require(manifest.get('schema_version') == 1 and isinstance(manifest.get('files'), dict),
            'Unsupported frozen bundle manifest')
    files = manifest['files']
    require('inference.json' in files and 'manifest.json' not in files,
            'Manifest must include inference.json and exclude itself')
    total_bytes = 0
    for relative, expected in files.items():
        path = bundle_path(root, relative)
        require(isinstance(expected, dict) and type(expected.get('size')) is int
                and expected['size'] >= 0 and isinstance(expected.get('sha256'), str)
                and re.fullmatch('[0-9a-f]{64}', expected['sha256']) is not None,
                'Invalid manifest entry: ' + relative)
        require(path.is_file() and path.stat().st_size == expected['size'],
                'Missing file or changed size: ' + relative)
        require(sha256_file(path) == expected['sha256'], 'Frozen file changed: ' + relative)
        total_bytes += expected['size']
    actual_files = set()
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'Bundle contains a symlink: ' + str(path))
        require(path.is_file() or path.is_dir(), 'Unexpected bundle object: ' + str(path))
        if path.is_file():
            actual_files.add(path.relative_to(root).as_posix())
    require(actual_files == set(files) | {'manifest.json'}, 'Unlisted or missing bundle files')
    return {'status': 'passed', 'bundle': str(root), 'manifest_sha256': checksum,
            'files': len(files), 'bytes': total_bytes}


def validate_config(config):
    require(config.get('schema_version') == 1, 'Unsupported inference configuration')
    fixed = {'chunk_max_tokens': 1536, 'joint_max_tokens': 4096,
             'chunk_batch_size': 16, 'joint_batch_size': 8, 'head': 10,
             'packet_weight': .25, 'prior_weight': 4.}
    require(all(config.get(key) == value for key, value in fixed.items()),
            'Frozen input lengths, batch sizes or fusion parameters changed')
    require(config.get('seeds') == [20261203, 20261204], 'Frozen seed inventory changed')
    require(config.get('default_variant') == 'full_distilled', 'Expected the complete distilled baseline')
    require(config.get('model_path') == 'models/Qwen3-Reranker-0.6B', 'Unexpected base checkpoint')
    require(config.get('original_joint_cache') == 'original_joint_cache/index.json'
            and config.get('joint_cache_policy') == 'match exact prepared input and packet; original joint only; infer missing',
            'Frozen original-joint cache policy changed')
    variants = {
        'original_0p6b': {'max_adapter': None, 'joint_adapter': None},
        'max_only': {'max_adapter': 'models/max/seed{seed}', 'joint_adapter': None},
        'full_distilled': {'max_adapter': 'models/max/seed{seed}',
                           'joint_adapter': 'models/joint/seed{seed}'}}
    require(config.get('variants') == variants, 'Frozen variant definitions changed')
    reranker = config.get('reranker', {})
    require(reranker.get('top_n_files') == 50 and reranker.get('chunks_per_file') == 3
            and reranker.get('evaluation_k') == 10
            and isinstance(reranker.get('instruction'), str) and reranker['instruction'].strip(),
            'Invalid candidate or prompt configuration')


def canonical_packets(documents):
    grouped = {}
    for doc in documents:
        grouped.setdefault(doc['file_path'], []).append((doc['chunk_id'], doc['embedding_text']))
    return [{'file_path': path, 'chunk_ids': [key for key, _ in sorted(items)],
             'document': 'File: ' + path + '\n\n' + '\n\n'.join(
                 f'[Code fragment {index}]\n{text}'
                 for index, (_, text) in enumerate(sorted(items), 1))}
            for path, items in sorted(grouped.items())]


def validate_input(inp, prior, packet_builder=canonical_packets):
    require(isinstance(inp, dict) and isinstance(prior, dict), 'Expected input and file-prior objects')
    require(isinstance(inp.get('status'), str) and inp['status'], 'Missing input status')
    paths, docs, packets = (inp.get(key) for key in ('new_order', 'documents', 'packets'))
    require(isinstance(paths, list) and isinstance(docs, list) and isinstance(packets, list),
            'Missing candidate evidence lists')
    require(all(isinstance(path, str) and path for path in paths)
            and len(paths) == len(set(paths)) and len(paths) <= 50, 'Invalid candidate paths')
    require(set(prior) == set(paths)
            and all(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1.5
                    for score in prior.values()),
            'Prior must contain one finite number in [0, 1.5] for every candidate')
    if inp['status'] != 'ok':
        require(not paths and not docs and not packets and not prior,
                'Failed input must keep an empty candidate pool and evidence')
        return []
    require(paths and isinstance(inp.get('query'), str) and inp['query'].strip(),
            'Successful input requires candidates and the original query')
    require(all(isinstance(doc, dict) and isinstance(doc.get('chunk_id'), str) and doc['chunk_id']
                and isinstance(doc.get('file_path'), str)
                and isinstance(doc.get('embedding_text'), str) and doc['embedding_text'].strip()
                for doc in docs), 'Invalid selected code chunk')
    require(len({doc['chunk_id'] for doc in docs}) == len(docs), 'Duplicate selected chunk identity')
    counts = Counter(doc['file_path'] for doc in docs)
    require(set(counts) == set(paths) and all(count <= 3 for count in counts.values()),
            'Expected one to three selected code chunks per candidate file')
    expected = packet_builder(docs)
    require(all(isinstance(packet, dict) and isinstance(packet.get('file_path'), str)
                for packet in packets), 'Invalid joint code packet')
    given = {packet['file_path']: packet for packet in packets}
    require(len(given) == len(packets) and given == {packet['file_path']: packet for packet in expected},
            'Joint packets differ from the canonical selected code evidence')
    return expected


def aggregate_max(paths, chunks):
    require(len(paths) == len(set(paths)), 'Duplicate candidate path')
    maximum = {}
    ids = set()
    for chunk in chunks:
        key, path, score = chunk['chunk_id'], chunk['file_path'], chunk['score']
        require(key not in ids and path in paths and type(score) in (int, float) and math.isfinite(score),
                'Invalid or duplicate scored chunk')
        ids.add(key)
        maximum[path] = max(maximum.get(path, -math.inf), score)
    require(set(maximum) == set(paths), 'Missing scored candidate file')
    return sorted(paths, key=lambda path: -maximum[path]), maximum


def fuse(max_order, maximum, joint, prior):
    require(len(max_order) == len(set(max_order)) and set(max_order) == set(maximum) == set(prior),
            'Max/prior candidate inventory differs')
    head = max_order[:10]
    require(set(joint) == set(head), 'Joint scores must cover exactly the Max head ten')
    require(all(type(value) in (int, float) and math.isfinite(value)
                for values in (maximum, joint, prior) for value in values.values()),
            'Nonfinite or invalid ranking score')
    return sorted(head, key=lambda path: -(.75 * maximum[path] + .25 * joint[path] + 4 * prior[path])) + max_order[10:]


def activate_frozen_code(bundle):
    code = bundle_path(bundle, 'code')
    require((code / 'src/bug_localization').is_dir()
            and (code / 'scripts/experiments/train_c_lora.py').is_file(), 'Missing frozen scorer/adapter implementation')
    for name, module in list(sys.modules.items()):
        if name == 'train_c_lora' or name == 'bug_localization' or name.startswith('bug_localization.'):
            location = getattr(module, '__file__', None)
            require(location is not None and Path(location).resolve().is_relative_to(code),
                    'A live-repository scorer is already imported; run the frozen entrypoint in a fresh process')
    sys.path[:0] = [str(code / 'src'), str(code / 'scripts/experiments')]


class FrozenOriginalJointCache:
    """Reuse recorded original-model scores only for exactly matching inputs."""

    def __init__(self, bundle, index_path, base_files_sha256, instruction, joint_max_tokens):
        self.bundle = Path(bundle).resolve()
        self.index = read_json(bundle_path(self.bundle, index_path))
        require(self.index.get('schema_version') == 1
                and self.index.get('base_files_sha256') == base_files_sha256
                and self.index.get('instruction') == instruction
                and self.index.get('joint_max_tokens') == joint_max_tokens == 4096,
                'Frozen original-joint cache scorer identity or prompt differs')
        require(isinstance(self.index.get('entries'), dict)
                and all(isinstance(key, str) and re.fullmatch('[0-9a-f]{64}', key)
                        and isinstance(value, str) for key, value in self.index['entries'].items()),
                'Invalid frozen joint-cache index')

    def lookup(self, inp, packets, head):
        digest = json_digest(inp)
        relative = self.index['entries'].get(digest)
        if relative is None:
            return {}
        case = read_json(bundle_path(self.bundle, relative))
        require(case.get('input_content_sha256') == digest
                and isinstance(case.get('input_file_sha256'), str)
                and re.fullmatch('[0-9a-f]{64}', case['input_file_sha256'])
                and isinstance(case.get('scores'), dict)
                and isinstance(case.get('source_predictions'), list),
                'Frozen joint-cache input identity differs')
        for path, value in case['scores'].items():
            require(path in packets and isinstance(value, dict) and value.get('file_path') == path
                    and value.get('packet_sha256') == packet_digest(inp['query'], packets[path]),
                    'Frozen joint-cache packet differs from current query/code evidence')
            require(type(value.get('score')) in (int, float) and math.isfinite(value['score']),
                    'Nonfinite frozen joint-cache score')
        return {path: {**case['scores'][path], 'scoring_mode': 'cached_original_joint',
                       'reused_from': relative}
                for path in head if path in case['scores']}


def encoded_joint_length(scorer, query, document):
    text = f"<Instruct>: {scorer.config['instruction']}\n<Query>: {query}\n<Document>: {document}"
    ids = scorer.tokenizer([text], add_special_tokens=False, padding=False, truncation=False)['input_ids'][0]
    return len(scorer.prefix) + len(ids) + len(scorer.suffix)


class FrozenDistilledPipeline:
    def __init__(self, bundle, variant=None, seed=None, device='cuda:0', expected_manifest_sha256=None,
                 fresh_joint=False):
        self.bundle = Path(bundle).resolve()
        self.verification = verify_bundle(self.bundle, expected_manifest_sha256)
        self.config = read_json(self.bundle / 'inference.json')
        validate_config(self.config)
        self.variant = variant or self.config['default_variant']
        require(self.variant in self.config['variants'], 'Unknown frozen variant')
        require(seed in self.config['seeds'] or (seed is None and self.variant == 'original_0p6b'),
                'Select an explicit recorded seed; do not choose the best test seed')
        self.seed = seed
        self.fresh_joint = bool(fresh_joint)
        activate_frozen_code(self.bundle)
        from bug_localization.evidence_packets import file_packets
        from bug_localization.sharded_reranking import ShardedLocalReranker
        from train_c_lora import load_adapter
        self.packet_builder = file_packets
        self.scorers, self.adapter_hashes = {}, {}
        for stage in ('max', 'joint'):
            length = self.config['chunk_max_tokens' if stage == 'max' else 'joint_max_tokens']
            batch = self.config['chunk_batch_size' if stage == 'max' else 'joint_batch_size']
            reranker = {**self.config['reranker'], 'model_path': self.config['model_path'],
                        'device': device, 'max_tokens': length, 'batch_size': batch}
            scorer = ShardedLocalReranker(self.bundle, reranker)
            template = self.config['variants'][self.variant][stage + '_adapter']
            adapter = bundle_path(self.bundle, template.format(seed=seed)) if template else None
            if adapter:
                load_adapter(scorer, adapter)
            self.scorers[stage] = scorer
            self.adapter_hashes[stage] = sha256_file(adapter / 'adapter.safetensors') if adapter else None
        require(self.scorers['max'].identity['files_sha256'] == self.scorers['joint'].identity['files_sha256'],
                'Max and joint base checkpoints differ')
        self.original_joint_cache = None
        if self.adapter_hashes['joint'] is None and not self.fresh_joint:
            self.original_joint_cache = FrozenOriginalJointCache(
                self.bundle, self.config['original_joint_cache'], self.scorers['joint'].identity['files_sha256'],
                self.scorers['joint'].config['instruction'], self.config['joint_max_tokens'])

    def score(self, inp, prior):
        packets = validate_input(inp, prior, self.packet_builder)
        result = {'status': inp['status'], 'variant': self.variant, 'seed': self.seed,
                  'bundle_manifest_sha256': self.verification['manifest_sha256'],
                  'input_content_sha256': json_digest(inp), 'prior_content_sha256': json_digest(prior),
                  'model_files_sha256': self.scorers['max'].identity['files_sha256'],
                  'adapter_sha256': dict(self.adapter_hashes), 'prior': dict(prior),
                  'chunk_scores': [], 'max_scores': {}, 'joint_scores': [], 'orders': {'Max': [], 'C': []},
                  'joint_counts': {'reused': 0, 'fresh': 0}, 'fresh_joint_requested': self.fresh_joint}
        for key in ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
            if key in inp:
                result[key] = inp[key]
        if inp['status'] != 'ok':
            return result
        docs, paths = inp['documents'], inp['new_order']
        scored = self.scorers['max'].score(inp['query'], [doc['embedding_text'] for doc in docs])
        require(len(scored) == len(docs), 'Incomplete Max scores')
        chunks = [{**value, 'chunk_id': doc['chunk_id'], 'file_path': doc['file_path']}
                  for doc, value in zip(docs, scored, strict=True)]
        require(all(0 < value['input_tokens'] <= 1536 for value in chunks), 'Invalid Max input length')
        maximum_order, maximum = aggregate_max(paths, chunks)
        head = maximum_order[:10]
        packet_lookup = {packet['file_path']: packet for packet in packets}
        reused = {}
        if self.adapter_hashes['joint'] is None and not self.fresh_joint:
            require(self.original_joint_cache is not None, 'Missing original-joint cache')
            reused = self.original_joint_cache.lookup(inp, packet_lookup, head)
        for path, value in reused.items():
            length = encoded_joint_length(self.scorers['joint'], inp['query'], packet_lookup[path]['document'])
            require(0 < length <= 4096, 'Cached joint input exceeds the frozen token budget')
            require('input_tokens' not in value or value['input_tokens'] == length,
                    'Cached joint input token count differs')
            if 'input_tokens' not in value:
                value.update(input_tokens=length, input_tokens_source='reencoded_frozen_prompt')
        missing = [path for path in head if path not in reused]
        joint_values = (self.scorers['joint'].score(inp['query'], [packet_lookup[path]['document'] for path in missing])
                        if missing else [])
        require(len(joint_values) == len(missing), 'Incomplete fresh joint scores')
        fresh = {path: {**value, 'file_path': path, 'packet_sha256': packet_digest(inp['query'], packet_lookup[path]),
                        'scoring_mode': 'fresh_joint',
                        'source': 'fresh_original_0.6B' if self.adapter_hashes['joint'] is None else 'fresh_distilled_0.6B'}
                 for path, value in zip(missing, joint_values, strict=True)}
        combined = {**reused, **fresh}
        joint_scores = [combined[path] for path in head]
        require(all(0 < value['input_tokens'] <= 4096 for value in joint_scores), 'Invalid joint input length')
        order = fuse(maximum_order, maximum, {v['file_path']: v['score'] for v in joint_scores}, prior)
        result.update(chunk_scores=chunks, max_scores=maximum, joint_scores=joint_scores,
                      orders={'Max': maximum_order, 'C': order},
                      joint_counts={'reused': len(reused), 'fresh': len(missing)})
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--manifest-sha256', help='Optional registered manifest identity')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--variant', choices=('original_0p6b', 'max_only', 'full_distilled'))
    parser.add_argument('--seed', type=int, choices=(20261203, 20261204))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fresh-joint', action='store_true',
                        help='Diagnostic: bypass recorded original-model joint scores and infer every head file')
    parser.add_argument('--input-json', type=Path)
    parser.add_argument('--prior-json', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify_bundle(args.bundle, args.manifest_sha256), ensure_ascii=False))
        return
    require(args.input_json and args.prior_json and args.output, 'Provide input, prior and a new output file')
    require(not args.output.exists() and not args.output.is_symlink(), 'Output already exists')
    require(not args.output.resolve().is_relative_to(args.bundle.resolve()), 'Write predictions outside the frozen bundle')
    inp, prior = read_json(args.input_json), read_json(args.prior_json)
    validate_input(inp, prior)
    pipeline = FrozenDistilledPipeline(args.bundle, args.variant, args.seed, args.device, args.manifest_sha256,
                                       fresh_joint=args.fresh_joint)
    result = pipeline.score(inp, prior)
    result.update(input_file_sha256=sha256_file(args.input_json), prior_file_sha256=sha256_file(args.prior_json))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output.resolve()), 'variant': pipeline.variant, 'seed': pipeline.seed,
                      'top1': result['orders']['C'][:1]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
