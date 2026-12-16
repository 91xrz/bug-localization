"""Run the frozen HyRER full-distilled C scorer on all frozen GHRB reports.

GHRB's long reports exceed the SWE input budgets, so this adapter preserves the
complete report and selected code evidence while allowing a fixed 6144-token
context and smaller local batches. No report or code text is silently truncated.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/retrieval'))
SOURCE = ROOT / 'results/multidata_coefficients/20261124_v1'
BUNDLE = ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1'
DEFAULT_OUTPUT = ROOT / 'results/hyrer/ghrb_20261214_full'
SEEDS = (20261203, 20261204)
SMOKE_POSITIONS = (1, 22, 93)
CONTEXT_BUDGET = 6144
BATCH_SIZE = 4


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def save(path, value, *, canonical=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    if canonical:
        temporary.write_bytes(canonical_json(value))
    else:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                             encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(canonical_json(value)).hexdigest()


def legacy_fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def build_case_input(row, source_input, source_score, baseline_config):
    """Rebuild label-free frozen AB candidates using the registered baseline."""
    from run_current_baseline import rank_fixed
    from bug_localization.evidence_packets import file_packets
    from bug_localization.lightweight_hypothesis import normalize

    if source_input.get('status') != source_score.get('status'):
        raise ValueError('GHRB source input and C-score status differ')
    identity = {key: row[key] for key in ('position', 'dataset_row', 'repository',
                                           'issue_id', 'before_fix_sha')}
    identity['id'] = f"{row['repository']}#{row['issue_id']}@{row['before_fix_sha']}"
    if source_input['status'] != 'ok':
        if source_input['status'] != 'failed':
            raise ValueError('Unknown GHRB upstream status')
        inp = {'status': 'failed', 'query': '', 'new_order': [], 'documents': [],
               'packets': [], **identity}
        return inp, {}, source_score.get('error')

    order = rank_fixed(source_input, baseline_config)
    if not order or len(order) > 50 or len(order) != len(set(order)):
        raise ValueError('Frozen AB candidate ranking is empty, duplicated, or over 50 files')
    identifiers = source_input.get('ids')
    source_documents = source_input.get('documents')
    if not isinstance(identifiers, dict) or not isinstance(source_documents, list):
        raise ValueError('Missing frozen GHRB selected-code evidence')
    lookup = {document['chunk_id']: document for document in source_documents}
    if len(lookup) != len(source_documents):
        raise ValueError('Duplicate frozen GHRB chunk identity')
    documents = []
    for path in order:
        chunk_ids = identifiers.get(path)
        if not isinstance(chunk_ids, list) or not 1 <= len(chunk_ids) <= 3:
            raise ValueError('Frozen AB candidate must have one to three selected chunks')
        for chunk_id in chunk_ids:
            document = lookup.get(chunk_id)
            if document is None or document.get('file_path') != path:
                raise ValueError('Missing or misattributed frozen GHRB code chunk')
            documents.append({key: document[key] for key in
                              ('chunk_id', 'file_path', 'embedding_text')})

    a, b = normalize(source_input['a']), normalize(source_input['b'])
    anchor = source_input['anchor']
    prior = {path: .5 * a[path] + .5 * b[path] + .5 * anchor[path] for path in order}
    if any(not 0 <= value <= 1.5 for value in prior.values()):
        raise ValueError('GHRB C prior is outside the frozen [0, 1.5] range')
    inp = {'status': 'ok', 'query': row['body'], 'new_order': order,
           'documents': documents, 'packets': file_packets(documents), **identity}
    return inp, prior, None


def source_artifacts(rows):
    """Validate and fingerprint the previously audited GHRB retrieval evidence."""
    from run_current_baseline import load_current

    audit_path = SOURCE / 'analysis/verification.json'
    if read(audit_path).get('status') != 'passed':
        raise ValueError('The saved 134-report GHRB retrieval study has not passed audit')
    selection = read(SOURCE / 'selection.json')['GHRB']
    if len(selection) != 134 or [row['position'] for row in selection] != list(range(1, 135)):
        raise ValueError('Expected the frozen 134-report GHRB source selection')
    baseline, baseline_sha = load_current()
    source_protocol = read(SOURCE / 'protocol.json')
    source_hashes = {}
    cases = []
    for row in rows:
        pos = row['position']
        input_path = SOURCE / 'GHRB/inputs' / f'{pos:04d}.json'
        score_path = SOURCE / 'GHRB/scores' / f'{pos:04d}.json'
        for path in (input_path, score_path):
            marker = path.with_suffix('.sha256')
            if not marker.is_file() or marker.read_text().strip() != sha256_file(path):
                raise ValueError('GHRB upstream checkpoint checksum mismatch: ' + str(path))
        source_input, source_score = read(input_path), read(score_path)
        expected_score_sig = legacy_fingerprint([sha256_file(input_path),
                            source_protocol['reranker'], source_protocol['joint_reranker']])
        if source_score.get('input_sha256') != expected_score_sig:
            raise ValueError('GHRB old C score does not match its prepared input and scorer settings')
        inp, prior, error = build_case_input(row, source_input, source_score, baseline)
        # Labels remain only in selection.json. Neither input nor prior contains gold files.
        if 'gold' in inp or 'gold' in prior:
            raise ValueError('Labels leaked into model input')
        index = {'position': pos, 'dataset_row': row['dataset_row'],
                 'repository': row['repository'], 'issue_id': row['issue_id'],
                 'before_fix_sha': row['before_fix_sha'], 'status': inp['status'],
                 'error': error, 'input_file': f'inputs/{pos:04d}.json',
                 'prior_file': f'priors/{pos:04d}.json',
                 'input_sha256': json_sha(inp), 'prior_sha256': json_sha(prior),
                 'source_input_sha256': sha256_file(input_path),
                 'source_score_sha256': sha256_file(score_path)}
        cases.append((index, inp, prior))
        source_hashes[str(pos)] = {'input': index['source_input_sha256'],
                                   'score': index['source_score_sha256']}
    return selection, baseline, baseline_sha, cases, source_hashes, audit_path


def context_preflight(cases):
    """Count exact frozen-prompt tokens with the pinned bundle tokenizer on CPU."""
    from transformers import AutoTokenizer

    config = read(BUNDLE / 'inference.json')
    tokenizer = AutoTokenizer.from_pretrained(BUNDLE / config['model_path'],
                                               local_files_only=True,
                                               trust_remote_code=False)
    prefix = tokenizer.encode('<|im_start|>system\nJudge whether the Document meets the requirements '
                              'based on the Query and the Instruct provided. Note that the answer can '
                              'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n',
                              add_special_tokens=False)
    suffix = tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                              add_special_tokens=False)
    instruction = config['reranker']['instruction']
    reports = []
    for index, inp, _prior in cases:
        if inp['status'] != 'ok':
            reports.append({'position': index['position'], 'status': 'failed',
                            'chunk_documents': 0, 'joint_packets': 0,
                            'max_chunk_tokens': 0, 'max_joint_tokens': 0,
                            'chunk_inputs_over_1536': 0, 'joint_inputs_over_4096': 0})
            continue
        def count(document):
            text = f'<Instruct>: {instruction}\n<Query>: {inp["query"]}\n<Document>: {document}'
            return len(prefix) + len(tokenizer(text, add_special_tokens=False,
                                                truncation=False)['input_ids']) + len(suffix)
        chunk_lengths = [count(doc['embedding_text']) for doc in inp['documents']]
        packet_lengths = [count(packet['document']) for packet in inp['packets']]
        reports.append({'position': index['position'], 'status': 'ok',
                        'chunk_documents': len(chunk_lengths), 'joint_packets': len(packet_lengths),
                        'max_chunk_tokens': max(chunk_lengths, default=0),
                        'max_joint_tokens': max(packet_lengths, default=0),
                        'chunk_inputs_over_1536': sum(length > 1536 for length in chunk_lengths),
                        'joint_inputs_over_4096': sum(length > 4096 for length in packet_lengths)})
    observed_chunk = max((row['max_chunk_tokens'] for row in reports), default=0)
    observed_joint = max((row['max_joint_tokens'] for row in reports), default=0)
    model_config = read(BUNDLE / config['model_path'] / 'config.json')
    positions = model_config.get('max_position_embeddings')
    if not isinstance(positions, int) or CONTEXT_BUDGET > positions:
        raise ValueError('GHRB context adaptation exceeds the frozen model positional capacity')
    if max(observed_chunk, observed_joint) > CONTEXT_BUDGET:
        raise ValueError(f'GHRB prompt requires more than the frozen {CONTEXT_BUDGET}-token adaptation')
    return {'status': 'passed', 'tokenizer_files_sha256': {
                name: sha256_file(BUNDLE / config['model_path'] / name)
                for name in ('tokenizer.json', 'tokenizer_config.json')},
            'model_max_position_embeddings': positions,
            'runtime_context_tokens': CONTEXT_BUDGET, 'runtime_batch_size': BATCH_SIZE,
            'max_chunk_tokens_observed': observed_chunk,
            'max_joint_tokens_observed': observed_joint,
            'over_1536_chunk_inputs': sum(row['chunk_inputs_over_1536'] for row in reports),
            'over_4096_joint_inputs': sum(row['joint_inputs_over_4096'] for row in reports),
            'full_report_and_selected_code_are_never_truncated': True,
            'per_report': reports}


def method_identity(seed=SEEDS[0]):
    from run_current_baseline import load_current

    if seed not in SEEDS:
        raise ValueError('Unknown frozen HyRER seed')
    _baseline, baseline_sha = load_current()
    analysis_protocol = SOURCE / 'analysis/protocol.json'
    audit_path = SOURCE / 'analysis/verification.json'
    return {'method': 'HyRER full-distilled local adaptation',
            'dataset': 'GHRB formatted test, all 134 frozen reports',
            'source_study': str(SOURCE.relative_to(ROOT)),
            'source_analysis_protocol_sha256': sha256_file(analysis_protocol),
            'source_analysis_audit_sha256': sha256_file(audit_path),
            'registered_AB_config_sha256': baseline_sha,
            'runner_sha256': sha256_file(Path(__file__)),
            'frozen_bundle': str(BUNDLE.relative_to(ROOT)),
            'bundle_manifest_sha256': sha256_file(BUNDLE / 'manifest.json'),
            'variant': 'full_distilled', 'seeds': [seed],
            'candidate_policy': 'Registered AB top-50 rebuilt from saved A/B rankings and anchors. '
                                'Per file use the saved A-first then B chunk selection, capped at three.',
            'C_query': 'Complete original GHRB report body, as in the frozen full-distilled contract. '
                       'The older embedding-truncated query is not reused for C.',
            'C_prior': '.5*N(A)+.5*N(B)+.5*E over the rebuilt frozen AB top-50.',
            'scoring': 'Frozen full-distilled Max and joint adapters, fresh inference for both stages, '
                       'same .75*z+.25*u+4*p fusion on Max top-10; stable ties.',
            'GHRB_context_adaptation': {'max_input_tokens': CONTEXT_BUDGET,
                                       'joint_input_tokens': CONTEXT_BUDGET,
                                       'chunk_batch_size': BATCH_SIZE,
                                       'joint_batch_size': BATCH_SIZE,
                                       'policy': 'Increase local input cap only as needed for complete '
                                                 'report and code evidence; no silent truncation.'},
            'failure_policy': 'Preserve upstream report failures at zero; stop on model, source, '
                              'context, or integrity errors.',
            'evaluation': 'One preselected training seed, all original labels, all 134 reports.'}


def require_smoke_gate(smoke_folder, identity):
    folder = Path(smoke_folder).resolve()
    receipt_path = folder / 'verification.json'
    if not receipt_path.is_file():
        raise ValueError('Full HyRER GHRB run requires an independently audited smoke run')
    receipt, previous = read(receipt_path), read(folder / 'protocol.json')
    if (receipt.get('status') != 'passed' or receipt.get('selected_reports') != 3 or
            receipt.get('completed_reports') != 3 or receipt.get('seeds') != identity['seeds'] or
            receipt.get('all_predictions_audited') is not True):
        raise ValueError('HyRER GHRB smoke must pass for all three reports with the selected seed')
    expected = {path.relative_to(folder).as_posix() for path in folder.rglob('*')
                if path.is_file() and path.name not in ('verification.json', '.run.lock')
                and not path.name.endswith('.tmp')}
    sealed = receipt.get('artifact_sha256', {})
    if set(sealed) != expected or any(sha256_file(folder / name) != checksum
                                      for name, checksum in sealed.items()):
        raise ValueError('HyRER GHRB smoke artifacts changed after independent audit')
    if previous.get('method_identity') != identity or previous.get('mode') != 'smoke':
        raise ValueError('HyRER GHRB smoke method identity differs from the full run')
    return {'folder': str(folder), 'verification_sha256': sha256_file(receipt_path),
            'method_identity_sha256': json_sha(identity)}


def prepare_output(folder, mode, smoke_run=None, *, seed=SEEDS[0]):
    identity = method_identity(seed)
    if mode == 'smoke':
        selected_positions = set(SMOKE_POSITIONS)
        if len(selected_positions) != 3:
            raise ValueError('Invalid frozen smoke positions')
    else:
        selected_positions = None
    all_rows = read(SOURCE / 'selection.json')['GHRB']
    if selected_positions is None:
        rows = all_rows
    else:
        rows = [row for row in all_rows if row['position'] in selected_positions]
        if [row['position'] for row in rows] != list(SMOKE_POSITIONS):
            raise ValueError('Frozen long-report smoke selection is incomplete')
    source_selection, baseline, baseline_sha, cases, source_hashes, source_audit = source_artifacts(rows)
    if len(cases) != len(rows):
        raise ValueError('Prepared GHRB case count differs')
    protocol = {'schema_version': 1, 'mode': mode, 'selected_reports': len(rows),
                'selection_sha256': json_sha(rows), 'method_identity': identity,
                'source_audit_sha256': sha256_file(source_audit),
                'source_case_hashes': source_hashes,
                'source_study_protocol_sha256': sha256_file(SOURCE / 'protocol.json'),
                'baseline_config_sha256': baseline_sha}
    if mode == 'full':
        if smoke_run is None:
            raise ValueError('Full HyRER GHRB run requires --smoke-run')
        protocol['smoke_gate'] = require_smoke_gate(smoke_run, identity)
    folder.mkdir(parents=True, exist_ok=True)
    protocol_path = folder / 'protocol.json'
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError('Existing HyRER GHRB directory has a different frozen protocol')
    if not protocol_path.exists():
        save(protocol_path, protocol)
        save(folder / 'selection.json', rows)
        for index, inp, prior in cases:
            # Both worker and independent audit check the exact bytes against json_sha.
            save(folder / index['input_file'], inp, canonical=True)
            save(folder / index['prior_file'], prior, canonical=True)
        save(folder / 'case_index.json', [item[0] for item in cases])
        preflight = context_preflight(cases)
        save(folder / 'context_preflight.json', preflight)
        save(folder / 'preparation_state.json', {
            'status': 'passed', 'protocol_sha256': sha256_file(protocol_path),
            'case_index_sha256': sha256_file(folder / 'case_index.json'),
            'selection_sha256': sha256_file(folder / 'selection.json'),
            'preflight_sha256': sha256_file(folder / 'context_preflight.json'),
            'runner_sha256': sha256_file(Path(__file__)),
            'source_protocol_sha256': protocol['source_study_protocol_sha256'],
            'source_case_hashes': source_hashes,
            'reports': len(rows), 'preflight_status': preflight['status']})
    else:
        # Revalidate every prepared input against the same frozen source on resume.
        if read(folder / 'case_index.json') != [item[0] for item in cases]:
            raise ValueError('Prepared HyRER GHRB case index changed')
        for index, inp, prior in cases:
            if read(folder / index['input_file']) != inp or read(folder / index['prior_file']) != prior:
                raise ValueError('Prepared HyRER GHRB model input changed')
        state_path, preflight_path = folder / 'preparation_state.json', folder / 'context_preflight.json'
        if state_path.is_file() and preflight_path.is_file():
            state = read(state_path)
            if state.get('protocol_sha256') != sha256_file(protocol_path):
                raise ValueError('Prepared HyRER protocol checksum mismatch')
            if read(preflight_path).get('status') != 'passed':
                raise ValueError('HyRER GHRB context preflight has not passed')
        else:
            # Recover cleanly if token preflight was interrupted after the
            # immutable label-free inputs had already been written.
            preflight = context_preflight(cases)
            save(preflight_path, preflight)
            save(state_path, {
                'status': 'passed', 'protocol_sha256': sha256_file(protocol_path),
                'case_index_sha256': sha256_file(folder / 'case_index.json'),
                'selection_sha256': sha256_file(folder / 'selection.json'),
                'preflight_sha256': sha256_file(preflight_path),
                'runner_sha256': sha256_file(Path(__file__)),
                'source_protocol_sha256': protocol['source_study_protocol_sha256'],
                'source_case_hashes': source_hashes,
                'reports': len(rows), 'preflight_status': preflight['status']})
    return protocol


def run_worker(folder, seed):
    """Fresh-process model worker. It imports only the frozen bundle implementation."""
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise ValueError('HyRER GHRB inference requires physical GPU 0')
    sys.path.insert(0, str(ROOT / 'scripts/experiments'))
    import run_frozen_distilled_baseline as frozen

    protocol = read(folder / 'protocol.json')
    if protocol['method_identity']['seeds'] != [seed]:
        raise ValueError('Worker seed differs from the prepared HyRER run')
    preflight = read(folder / 'context_preflight.json')
    if (preflight.get('status') != 'passed' or
            max(preflight.get('max_chunk_tokens_observed', CONTEXT_BUDGET + 1),
                preflight.get('max_joint_tokens_observed', CONTEXT_BUDGET + 1)) > CONTEXT_BUDGET or
            preflight.get('runtime_context_tokens') != CONTEXT_BUDGET or
            preflight.get('runtime_batch_size') != BATCH_SIZE):
        raise ValueError('HyRER GHRB context preflight does not authorize model inference')
    if protocol['method_identity']['bundle_manifest_sha256'] != sha256_file(BUNDLE / 'manifest.json'):
        raise ValueError('Frozen HyRER model bundle changed')
    pipeline = frozen.FrozenDistilledPipeline(
        BUNDLE, variant='full_distilled', seed=seed, device='cuda:0',
        expected_manifest_sha256=protocol['method_identity']['bundle_manifest_sha256'],
        fresh_joint=True)
    if pipeline.config['default_variant'] != 'full_distilled':
        raise ValueError('Unexpected frozen model variant')
    for scorer in pipeline.scorers.values():
        scorer.config.update(max_tokens=CONTEXT_BUDGET, batch_size=BATCH_SIZE)
    model_record = {
        'verification': pipeline.verification, 'variant': pipeline.variant,
        'seed': seed, 'adapter_sha256': pipeline.adapter_hashes,
        'model_files_sha256': pipeline.scorers['max'].identity['files_sha256'],
        'device': pipeline.scorers['max'].identity['device'],
        'gpu': pipeline.scorers['max'].identity['gpu'],
        'runtime_context_tokens': CONTEXT_BUDGET, 'runtime_batch_size': BATCH_SIZE}
    model_path = folder / f'seed{seed}' / 'model.json'
    if model_path.exists() and read(model_path) != model_record:
        raise ValueError('Existing HyRER model identity differs from this frozen run')
    if not model_path.exists():
        save(model_path, model_record)
    index = read(folder / 'case_index.json')
    seed_folder = folder / f'seed{seed}'
    save(seed_folder / 'status.json', {'status': 'running', 'seed': seed,
         'selected_reports': len(index), 'completed_reports': 0, 'started_unix': time.time()})
    for number, item in enumerate(index, 1):
        input_path, prior_path = folder / item['input_file'], folder / item['prior_file']
        if sha256_file(input_path) != item['input_sha256'] or sha256_file(prior_path) != item['prior_sha256']:
            raise ValueError('Prepared model input or prior checksum mismatch')
        target = seed_folder / 'cases' / f"{item['position']:04d}.json"
        marker = target.with_suffix('.sha256')
        if target.exists() or marker.exists():
            if not target.is_file() or not marker.is_file() or marker.read_text().strip() != sha256_file(target):
                raise ValueError('Existing HyRER prediction checkpoint is incomplete or corrupt')
            case = read(target)
            if (case.get('input_file_sha256') != item['input_sha256'] or
                    case.get('prior_file_sha256') != item['prior_sha256'] or
                    case.get('seed') != seed):
                raise ValueError('Existing HyRER prediction checkpoint identity differs')
        else:
            inp, prior = read(input_path), read(prior_path)
            case_started = time.monotonic()
            result = adapted_score(pipeline, frozen, inp, prior)
            result['elapsed_seconds'] = time.monotonic() - case_started
            result.update(input_file_sha256=item['input_sha256'], prior_file_sha256=item['prior_sha256'])
            target.parent.mkdir(parents=True, exist_ok=True)
            save(target, result)
            marker.write_text(sha256_file(target) + '\n', encoding='utf-8')
            case = result
        save(seed_folder / 'status.json', {'status': 'running', 'seed': seed,
             'selected_reports': len(index), 'completed_reports': number,
             'position': item['position'], 'repository': item['repository'],
             'top1': case.get('orders', {}).get('C', [])[:1]})
        print(f"HyRER GHRB seed={seed} {number}/{len(index)} position={item['position']} "
              f"{item['repository']} status={case['status']}", flush=True)
    save(seed_folder / 'status.json', {'status': 'completed', 'seed': seed,
         'selected_reports': len(index), 'completed_reports': len(index),
         'finished_unix': time.time()})


def adapted_score(pipeline, frozen, inp, prior):
    """Use the frozen scoring and fusion with the GHRB-only expanded input cap."""
    packets = frozen.validate_input(inp, prior, pipeline.packet_builder)
    result = {'status': inp['status'], 'variant': pipeline.variant, 'seed': pipeline.seed,
              'bundle_manifest_sha256': pipeline.verification['manifest_sha256'],
              'input_content_sha256': frozen.json_digest(inp),
              'prior_content_sha256': frozen.json_digest(prior),
              'model_files_sha256': pipeline.scorers['max'].identity['files_sha256'],
              'adapter_sha256': dict(pipeline.adapter_hashes), 'prior': dict(prior),
              'chunk_scores': [], 'max_scores': {}, 'joint_scores': [],
              'orders': {'Max': [], 'C': []}, 'joint_counts': {'reused': 0, 'fresh': 0},
              'fresh_joint_requested': True, 'runtime_context_tokens': CONTEXT_BUDGET,
              'runtime_batch_size': BATCH_SIZE}
    for key in ('id', 'position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
        if key in inp:
            result[key] = inp[key]
    if inp['status'] != 'ok':
        return result
    documents, paths = inp['documents'], inp['new_order']
    chunk_values = pipeline.scorers['max'].score(inp['query'],
                                                  [doc['embedding_text'] for doc in documents])
    if len(chunk_values) != len(documents):
        raise ValueError('Incomplete GHRB Max chunk scores')
    chunks = [{**value, 'chunk_id': doc['chunk_id'], 'file_path': doc['file_path']}
              for doc, value in zip(documents, chunk_values, strict=True)]
    if any(not 0 < value['input_tokens'] <= CONTEXT_BUDGET for value in chunks):
        raise ValueError('GHRB Max scorer exceeded its audited context cap')
    max_order, maximum = frozen.aggregate_max(paths, chunks)
    head = max_order[:10]
    packet_lookup = {packet['file_path']: packet for packet in packets}
    joint_values = pipeline.scorers['joint'].score(
        inp['query'], [packet_lookup[path]['document'] for path in head])
    if len(joint_values) != len(head):
        raise ValueError('Incomplete GHRB joint scores')
    joint_scores = [{**value, 'file_path': path,
                     'packet_sha256': frozen.packet_digest(inp['query'], packet_lookup[path]),
                     'scoring_mode': 'fresh_joint', 'source': 'fresh_distilled_0.6B'}
                    for path, value in zip(head, joint_values, strict=True)]
    if any(not 0 < value['input_tokens'] <= CONTEXT_BUDGET for value in joint_scores):
        raise ValueError('GHRB joint scorer exceeded its audited context cap')
    joint = {value['file_path']: value['score'] for value in joint_scores}
    order = frozen.fuse(max_order, maximum, joint, prior)
    result.update(chunk_scores=chunks, max_scores=maximum, joint_scores=joint_scores,
                  orders={'Max': max_order, 'C': order},
                  joint_counts={'reused': 0, 'fresh': len(joint_scores)})
    return result


def run(output, *, mode, smoke_run=None, seed=SEEDS[0]):
    folder = Path(output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare_output(folder, mode, smoke_run, seed=seed)
        if read(folder / 'context_preflight.json').get('status') != 'passed':
            raise ValueError('HyRER GHRB context preflight failed')
        save(folder / 'status.json', {'status': 'running', 'mode': mode,
             'selected_reports': protocol['selected_reports'], 'seeds': [seed],
             'started_unix': time.time()})
        command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                   '--output', str(folder), '--seed', str(seed)]
        completed = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0'}, check=False)
        if completed.returncode != 0:
            save(folder / 'status.json', {'status': 'stopped', 'mode': mode,
                 'seed': seed, 'returncode': completed.returncode,
                 'selected_reports': protocol['selected_reports'],
                 'message': 'Worker stopped. Preserve committed checkpoints and diagnose before resume.'})
            raise RuntimeError(f'HyRER GHRB model worker failed for seed {seed}')
        save(folder / 'status.json', {'status': 'completed', 'mode': mode,
             'selected_reports': protocol['selected_reports'], 'seeds': [seed],
             'finished_unix': time.time()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-run', type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.worker:
        if args.seed is None:
            raise ValueError('Worker requires an explicit frozen seed')
        run_worker(args.output.resolve(), args.seed)
        return
    run(args.output, mode='smoke' if args.smoke else 'full', smoke_run=args.smoke_run,
        seed=args.seed if args.seed is not None else SEEDS[0])


if __name__ == '__main__':
    main()
