"""Audited, report-only B generator replacement with native HF chat templates."""
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from .batch import write_json
from .embeddings import digest
from .model_files import required_model_files
from .report_hypothesis import FIELDS, parse_hypothesis
from .snapshot import sha256_file

PROJECT = Path(__file__).resolve().parents[2]
FROZEN_PROMPT_SOURCE = PROJECT / 'scripts/experiments/run_direct_hypothesis.py'
_spec = importlib.util.spec_from_file_location('b_swap_frozen_direct_hypothesis', FROZEN_PROMPT_SOURCE)
_frozen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_frozen)
PROMPT_DIRECT = _frozen.PROMPT_DIRECT
PROTOCOL = 'b_generator_native_hf_bf16_v1'
SETTINGS = {'max_input_tokens': 16384, 'max_new_tokens': 1024, 'dtype': 'bfloat16',
            'attention_implementation': 'sdpa', 'do_sample': False, 'num_beams': 1,
            'repetition_penalty': 1.0, 'seed': 42, 'enable_thinking': False}
IDENTITY_FIELDS = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def report_sha(report):
    return hashlib.sha256(report.encode('utf-8')).hexdigest()


def generation_settings(config):
    actual = {key: config.get(key) for key in SETTINGS}
    if actual != SETTINGS:
        raise ValueError('B generator replacement requires the frozen prompt/output/runtime budgets')
    return actual


def load_selection(project, config):
    from datasets import load_from_disk
    path = project / config['selection_manifest']
    selection = read(path)
    dataset = project / 'datasets' / config['dataset']
    rows = load_from_disk(str(dataset))[config['split']]
    samples = selection['samples']
    if (len(rows) != config['expected_samples'] or len(samples) != len(rows)
            or sha256_file(dataset / config['split'] / 'dataset_info.json') != selection['dataset_metadata_sha256']
            or digest(samples) != selection['selection_sha256']):
        raise ValueError('Frozen full B-generator dataset or selection changed')
    selected = []
    for position, (entry, row) in enumerate(zip(samples, rows), 1):
        expected = {'position': position, 'dataset_row': position - 1,
                    'repository': row['repo_name'], 'issue_id': row['issue_id'],
                    'before_fix_sha': row['before_fix_sha'],
                    'query_sha256': hashlib.sha256(json.dumps({'body': row.get('body')}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()}
        if entry != expected or not isinstance(row['body'], str) or not row['body'].strip():
            raise ValueError('Frozen B-generator report/query/label identity changed')
        selected.append((entry, row['body']))
    return selection, selected


def parse_positions(text, total):
    if text is None:
        return list(range(1, total + 1))
    values = [int(value) for value in text.split(',')]
    if not values or len(set(values)) != len(values) or any(v < 1 or v > total for v in values):
        raise ValueError('Positions must be unique valid full-selection positions')
    return sorted(values)


class NativeGenerator:
    """Load only tokenizer/config during preflight; load BF16 weights on demand."""
    def __init__(self, project, config, arm, selection):
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        self.settings = generation_settings(config)
        self.path = project / config['arms'][arm]['model_path']
        names = required_model_files(self.path)
        names = sorted(set(names) | {p.name for p in self.path.iterdir()
            if p.is_file() and (p.suffix in {'.json', '.jinja', '.model'} or p.name == 'tokenizer.model.v3')})
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        self.model_config = AutoConfig.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        if self.model_config.model_type not in {'mistral', 'qwen2'}:
            raise ValueError('Only the frozen local Mistral/Qwen2 text-model arms are supported')
        self.native_generation = GenerationConfig.from_pretrained(self.path, local_files_only=True)
        eos = self.native_generation.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]
        if not self.eos_ids or any(type(v) is not int for v in self.eos_ids):
            raise ValueError('Native generation config lacks valid EOS tokens')
        self.pad_id = self.native_generation.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.eos_token_id
        if self.settings['max_input_tokens'] + self.settings['max_new_tokens'] > self.model_config.max_position_embeddings:
            raise ValueError('Frozen generation budgets exceed native model context')
        self.model = None
        self.identity = {
            'protocol': PROTOCOL, 'arm': arm, 'arm_config': config['arms'][arm],
            'model_path': config['arms'][arm]['model_path'], 'model_type': self.model_config.model_type,
            'model_files_sha256': {name: sha256_file(self.path / name) for name in names},
            'prompt': PROMPT_DIRECT, 'prompt_sha256': report_sha(PROMPT_DIRECT),
            'prompt_source_sha256': sha256_file(FROZEN_PROMPT_SOURCE),
            'chat_template': self.tokenizer.chat_template,
            'chat_template_sha256': digest(self.tokenizer.chat_template),
            'tokenizer_class': type(self.tokenizer).__name__, 'generation_settings': self.settings,
            'eos_token_ids': self.eos_ids, 'pad_token_id': self.pad_id,
            'native_generation_config': self.native_generation.to_dict(),
            'selection_sha256': selection['selection_sha256'],
            'dependencies': {name: version(name) for name in ('torch', 'transformers', 'tokenizers', 'safetensors')},
            'implementation_sha256': {str(path.relative_to(project)): sha256_file(path) for path in (
                Path(__file__), project / 'scripts/experiments/run_b_generator_generate.py',
                project / 'src/bug_localization/report_hypothesis.py',
                project / 'src/bug_localization/model_files.py')},
        }

    def tokenize(self, payload):
        return self.tokenizer.apply_chat_template(
            [{'role': 'system', 'content': PROMPT_DIRECT},
             {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
            tokenize=True, return_dict=True, return_tensors='pt', add_generation_prompt=True,
            enable_thinking=False)

    def complete(self, inputs):
        import torch
        from transformers import AutoModelForCausalLM, GenerationConfig, set_seed
        if self.model is None:
            if not torch.cuda.is_available():
                raise RuntimeError('The B generator requires its assigned CUDA GPU')
            self.model = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True,
                trust_remote_code=False, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda:0').eval()
        set_seed(42)
        # Use an explicit neutral generation config: Qwen's repository default
        # repetition penalty (1.1) must not silently differ from the other arm.
        settings = GenerationConfig(do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=1024, use_cache=True, eos_token_id=self.eos_ids,
            pad_token_id=self.pad_id, bos_token_id=self.model_config.bos_token_id)
        tensor_inputs = {key: value.to('cuda:0') for key, value in inputs.items()}
        input_length = tensor_inputs['input_ids'].shape[1]
        with torch.inference_mode():
            output = self.model.generate(**tensor_inputs, generation_config=settings, logits_to_keep=1)
        token_ids = output[0, input_length:].detach().cpu().tolist()
        if not token_ids:
            raise RuntimeError('Model returned no generated tokens')
        if token_ids[-1] not in self.eos_ids and len(token_ids) < self.settings['max_new_tokens']:
            raise RuntimeError('Model stopped before EOS without exhausting the output budget')
        return {'raw': self.tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                'output_token_ids': token_ids, 'output_tokens': len(token_ids),
                'finished': token_ids[-1] in self.eos_ids,
                'cuda_device': torch.cuda.get_device_name(0)}


def checksum_path(path):
    return path.with_suffix('.sha256')


def persist_record(path, record):
    write_json(path, record)
    temporary = checksum_path(path).with_suffix('.sha256.tmp')
    temporary.write_text(sha256_file(path) + '\n', encoding='ascii')
    temporary.replace(checksum_path(path))


def validate_record(path, sample, report, identity):
    marker = checksum_path(path)
    if not marker.exists() or sha256_file(path) != marker.read_text().strip():
        raise ValueError('B generation record checksum mismatch or uncommitted record')
    record = read(path)
    payload = {'original_report': report}
    if (any(record.get(key) != sample[key] for key in IDENTITY_FIELDS)
            or record.get('sample') != sample or record.get('payload') != payload
            or record.get('original_report_sha256') != report_sha(report)
            or record.get('payload_sha256') != digest(payload)
            or record.get('identity_sha256') != digest(identity)):
        raise ValueError('B generation record identity/payload changed')
    attempt = (path.parent.parent / record['attempt']).resolve()
    if not attempt.is_relative_to((path.parent.parent / 'attempts').resolve()):
        raise ValueError('B generation attempt escaped its run directory')
    for name, checksum in record['attempt_files_sha256'].items():
        artifact = (attempt / name).resolve()
        if not artifact.is_relative_to(attempt) or sha256_file(artifact) != checksum:
            raise ValueError('B generation attempt checksum changed')
    if record['status'] == 'ok':
        parsed = parse_hypothesis(record['raw'], record['finished'])
        if (parsed != record['hypothesis'] or record['generation_error'] is not None
                or record['query'] != '\n'.join(parsed[field] for field in ('context', 'functionality', 'logic'))):
            raise ValueError('B generation parsed query changed')
    elif record['status'] == 'failed':
        if (record['error_type'] not in {'InputTooLong', 'TruncatedOutput', 'HypothesisSchemaError'}
                or not record['generation_error'] or record['query'] or any(record['hypothesis'].values())):
            raise ValueError('Unexpected B generation failure outcome')
        if record['error_type'] == 'InputTooLong':
            if record['input_tokens'] <= identity['generation_settings']['max_input_tokens']:
                raise ValueError('Invalid B generation input-budget failure')
        elif record['error_type'] == 'TruncatedOutput':
            if record['finished']:
                raise ValueError('Finished B generation marked as truncated')
        else:
            try:
                parse_hypothesis(record['raw'], record['finished'])
            except ValueError:
                pass
            else:
                raise ValueError('Valid B generation marked as a schema failure')
    else:
        raise ValueError('B generation record is not terminal')
    return record


def generate_one(generator, folder, sample, report):
    identity = generator.identity
    path = folder / 'generation' / f'{sample["position"]:04d}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if checksum_path(path).exists():
        if not path.exists():
            raise ValueError('B generation commit marker has no record')
        return validate_record(path, sample, report, identity)
    attempts = folder / 'attempts' / f'{sample["position"]:04d}'
    attempts.mkdir(parents=True, exist_ok=True)
    attempt_number = 1
    while (attempts / f'{attempt_number:04d}').exists():
        attempt_number += 1
    attempt = attempts / f'{attempt_number:04d}'
    attempt.mkdir()
    if path.exists():
        path.rename(attempt / 'previous_uncommitted_record.json')
    payload = {'original_report': report}
    started = time.monotonic()
    record = {**{key: sample[key] for key in IDENTITY_FIELDS}, 'sample': sample,
              'payload': payload, 'payload_sha256': digest(payload),
              'original_report_sha256': report_sha(report), 'identity_sha256': digest(identity),
              'config': generator.settings, 'raw': '', 'finished': False, 'output_token_ids': [],
              'output_tokens': 0, 'query': '', 'hypothesis': dict.fromkeys(FIELDS, ''),
              'generation_error': None, 'attempt': attempt.relative_to(folder).as_posix()}
    try:
        inputs = generator.tokenize(payload)
        input_ids = inputs['input_ids'][0].tolist()
        record.update(input_tokens=len(input_ids), input_token_ids_sha256=digest(input_ids))
        write_json(attempt / 'request.json', record)
        if len(input_ids) > generator.settings['max_input_tokens']:
            record.update(status='failed', error_type='InputTooLong', generation_error='Input exceeds limit')
        else:
            response = generator.complete(inputs)
            write_json(attempt / 'response.json', response)
            record.update(response)
            if not response['finished']:
                record.update(status='failed', error_type='TruncatedOutput', generation_error='Hypothesis generation truncated')
            else:
                try:
                    hypothesis = parse_hypothesis(response['raw'], True)
                except ValueError as error:
                    record.update(status='failed', error_type='HypothesisSchemaError', generation_error=str(error))
                else:
                    record.update(status='ok', hypothesis=hypothesis,
                        query='\n'.join(hypothesis[field] for field in ('context', 'functionality', 'logic')))
        record['elapsed_seconds'] = time.monotonic() - started
        record['attempt_files_sha256'] = {p.name: sha256_file(p) for p in sorted(attempt.glob('*.json'))}
        persist_record(path, record)
        return record
    except BaseException as error:
        write_json(attempt / 'infrastructure_error.json', {'status': 'pending', 'error_type': type(error).__name__,
            'error': str(error), 'traceback': traceback.format_exc(), 'elapsed_seconds': time.monotonic() - started})
        raise


def run(project, config, arm, output, positions=None, preflight=False):
    selection, selected = load_selection(project, config)
    selected_positions = parse_positions(positions, len(selected))
    folder = output / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.generation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generator = NativeGenerator(project, config, arm, selection)
        target = folder / 'generation_identity.json'
        if target.exists():
            if read(target) != generator.identity:
                raise ValueError('B generation resume identity changed')
        else:
            if any((folder / 'generation').glob('*.json')):
                raise ValueError('Generation records exist without their identity')
            write_json(target, generator.identity)
        status = {'arm': arm, 'identity_sha256': digest(generator.identity),
                  'requested_positions': selected_positions, 'selected_samples': len(selected_positions),
                  'started_at': datetime.now(timezone.utc).isoformat(), 'status': 'running'}
        if preflight:
            counts = [len(generator.tokenize({'original_report': selected[p - 1][1]})['input_ids'][0])
                      for p in selected_positions]
            status.update(status='preflight_passed', model_loaded=False,
                          max_input_tokens_observed=max(counts),
                          inputs_above_budget=sum(n > generator.settings['max_input_tokens'] for n in counts))
            write_json(folder / 'generation_preflight.json', status)
            return status
        records = []
        try:
            for position in selected_positions:
                sample, report = selected[position - 1]
                record = generate_one(generator, folder, sample, report)
                records.append(record)
                status.update(processed=len(records), successful=sum(r['status'] == 'ok' for r in records),
                              failed=sum(r['status'] == 'failed' for r in records), pending=len(selected_positions) - len(records))
                write_json(folder / 'generation_status.json', status)
                print(f'{arm} position {position}/{len(selected)}: {record["status"]}', flush=True)
        except BaseException as error:
            status.update(status='stopped_infrastructure_failure', error_type=type(error).__name__, error=str(error),
                          processed=len(records), pending=len(selected_positions) - len(records))
            write_json(folder / 'generation_status.json', status)
            raise
        status.update(status='completed', finished_at=datetime.now(timezone.utc).isoformat())
        write_json(folder / 'generation_status.json', status)
        return status
