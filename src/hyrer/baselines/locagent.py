"""Pinned LocAgent tools and prompts with a bounded, local Qwen inference loop.

The upstream graph, sparse retrieval, tool schemas, response conversion, output
parser and reciprocal-rank fusion are reused without editing their source.
Gold labels are read only after all predictions have been written.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from hyrer.data.snapshot import sha256_file, snapshot_inventory

AUTHOR_COMMIT = '4935b557326c154bad8e8dcf3747cc8d32d1f387'
MODEL_REVISION = '28e5a47fc0436a8bd18999262eea7e0464341c23'
INPUT_FIELDS = {'instance_id', 'repo', 'base_commit', 'problem_statement',
                'source_path', 'dataset_row_index'}
TOOL_NAMES = {'search_code_snippets', 'get_entity_contents', 'explore_tree_structure'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8', errors='backslashreplace')).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def request_json(endpoint, route, payload=None, timeout=60):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(endpoint + route, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def validate_inputs(records):
    if not records or len({r['instance_id'] for r in records}) != len(records):
        raise ValueError('Empty or duplicate input instances')
    for record in records:
        if set(record) != INPUT_FIELDS:
            raise ValueError('Inference input must contain only the six allowlisted fields')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+', record['instance_id']):
            raise ValueError('Unsafe instance ID')
        if not re.fullmatch(r'[0-9a-f]{40}', record['base_commit']):
            raise ValueError('Full pre-fix commit required')
        if not record['problem_statement'].strip():
            raise ValueError('Empty original problem statement')


def task_instruction(record):
    from util.prompts import general_prompt
    from util.prompts.pipelines import auto_search_prompt
    statement = record['problem_statement'].strip().split('\n')
    return (
        auto_search_prompt.TASK_INSTRUECTION.format(package_name=record['instance_id'].split('_')[0])
        + general_prompt.PR_TEMPLATE.format(title=statement[0], description='\n'.join(statement[1:]).strip())
        + 'IMPORTANT: You should ONLY interact with the environment provided to you AND NEVER ASK FOR HUMAN HELP.\n'
        + "Don't include any lambda functions!\n"
        + 'You should NOT modify any files!\n'
    )


def prepare_upstream(project, config, output):
    upstream = (project / config['author_checkout']).resolve()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=upstream, text=True).strip()
    dirty = subprocess.check_output(['git', 'diff', 'HEAD', '--'], cwd=upstream)
    if revision != AUTHOR_COMMIT or dirty:
        raise ValueError('LocAgent author checkout differs from pinned clean commit')
    sys.path.insert(0, str(upstream))
    for name, subdir in [('GRAPH_INDEX_DIR', 'graph'), ('BM25_INDEX_DIR', 'bm25')]:
        directory = output / 'indexes' / subdir
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    # Disable LiteLLM's optional remote model-cost map fetch. All generation is local.
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    os.environ['TIKTOKEN_CACHE_DIR'] = str(project / '.runtime/locagent/deps/litellm/llms/tokenizers')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    return upstream


def prepare_issue(record, output):
    from dependency_graph import RepoEntitySearcher, RepoDependencySearcher
    from dependency_graph.build_graph import build_graph, NODE_TYPE_FILE, NODE_TYPE_CLASS, NODE_TYPE_FUNCTION
    from plugins.location_tools.repo_ops import repo_ops
    from plugins.location_tools.retriever.bm25_retriever import build_code_retriever_from_repo
    source = Path(record['source_path']).resolve()
    # get_snapshot's adjacent manifest certifies the entire pre-fix source tree.
    manifest = json.loads((source.parent / 'snapshot.json').read_text())
    inventory = snapshot_inventory(source)
    if (manifest['commit'] != record['base_commit'] or manifest['repository'] != record['repo']
            or manifest['files'] != inventory):
        raise ValueError('Source snapshot provenance or inventory mismatch')
    graph = build_graph(str(source), global_import=True)
    graph_path = Path(os.environ['GRAPH_INDEX_DIR']) / (record['instance_id'] + '.pkl')
    with graph_path.open('wb') as handle:
        pickle.dump(graph, handle)
    # Equivalent to set_current_issue's graph setup, using the verified local snapshot.
    repo_ops.CURRENT_ISSUE_ID = record['instance_id']
    repo_ops.CURRENT_INSTANCE = {k: record[k] for k in ('instance_id', 'repo', 'base_commit')}
    repo_ops.REPO_SAVE_DIR = str(output / 'playground' / record['instance_id'])
    repo_ops.DP_GRAPH = graph
    repo_ops.DP_GRAPH_ENTITY_SEARCHER = RepoEntitySearcher(graph)
    repo_ops.DP_GRAPH_DEPENDENCY_SEARCHER = RepoDependencySearcher(graph)
    for attr, kind in [('ALL_FILE', NODE_TYPE_FILE), ('ALL_CLASS', NODE_TYPE_CLASS), ('ALL_FUNC', NODE_TYPE_FUNCTION)]:
        setattr(repo_ops, attr, repo_ops.DP_GRAPH_ENTITY_SEARCHER.get_all_nodes_by_type(kind))
    persist = Path(os.environ['BM25_INDEX_DIR']) / record['instance_id']
    build_code_retriever_from_repo(str(source), persist_path=str(persist))
    proof = {'instance_id': record['instance_id'], 'base_commit': record['base_commit'],
             'source_path': str(source), 'source_inventory_sha256': digest(inventory),
             'source_files': len(inventory), 'graph_nodes': len(graph), 'graph_edges': graph.number_of_edges(),
             'node_types': dict(Counter(d.get('type') for _, d in graph.nodes(data=True))),
             'graph_sha256': sha256_file(graph_path)}
    return repo_ops, proof


class LocalModel:
    def __init__(self, project, config):
        self.config = config
        self.endpoint = config['inference_endpoint'].rstrip('/')
        parsed = urlparse(self.endpoint)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.path or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('LocAgent requires a local HTTP server root')
        manifest_path = project / config['server_manifest']
        self.manifest = json.loads(manifest_path.read_text())
        self.alias = self.manifest['model_alias']
        props = request_json(self.endpoint, '/props')
        if (Path(props['model_path']).resolve() != Path(self.manifest['gguf_path']).resolve()
                or props['total_slots'] != 1
                or props['default_generation_settings']['n_ctx'] != config['max_context_tokens']):
            raise ValueError('Running server differs from configured model/context/slots')
        if sha256_file(Path(self.manifest['gguf_path'])) != self.manifest['gguf_sha256']:
            raise ValueError('Model checksum mismatch')
        if (self.manifest['source_revision'] != MODEL_REVISION
                or self.manifest['source_repository'] != 'czlll/Qwen2.5-Coder-7B-CL'):
            raise ValueError('Expected the pinned author 7B-CL model')
        command = self.manifest['command']
        process_info = json.loads((manifest_path.parent / 'server_process.json').read_text())
        process = Path('/proc') / str(process_info['pid'])
        actual_command = (process / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        if (actual_command != command or '--no-context-shift' not in command
                or self.manifest['no_context_shift'] is not True):
            raise ValueError('Server process or context policy changed')
        if sha256_file(Path(self.manifest['server_binary'])) != self.manifest['server_sha256']:
            raise ValueError('Server binary checksum mismatch')
        self.identity = {'server_manifest': str(manifest_path), 'server_manifest_sha256': sha256_file(manifest_path),
                         'model_alias': self.alias, 'gguf_sha256': self.manifest['gguf_sha256'],
                         'source_revision': MODEL_REVISION}

    def complete(self, messages, tools, path, seed):
        from util.runtime.fn_call_converter import convert_fncall_messages_to_non_fncall_messages, STOP_WORDS
        # Always convert the canonical history. Do not append tool descriptions to
        # an already converted system prompt again at every interaction.
        wire = convert_fncall_messages_to_non_fncall_messages(messages, tools, add_in_context_learning_example=False)
        payload = {'model': self.alias, 'messages': wire, 'temperature': self.config['temperature'],
                   'top_p': 0.8, 'top_k': 0, 'min_p': 0, 'repeat_penalty': 1.05,
                   'repeat_last_n': self.config['max_context_tokens'], 'seed': seed, 'stop': STOP_WORDS,
                   'max_tokens': self.config['max_new_tokens'], 'stream': False, 'cache_prompt': True}
        record = {'status': 'running', 'payload': payload, 'request_sha256': digest(payload)}
        write_json(path, record)
        started = time.monotonic()
        try:
            template = request_json(self.endpoint, '/apply-template', payload)
            tokenized = request_json(self.endpoint, '/tokenize', {
                'content': template['prompt'], 'add_special': True, 'parse_special': True})
            count = len(tokenized['tokens'])
            record.update(input_tokens=count, rendered_prompt_sha256=digest(template['prompt']))
            if count + payload['max_tokens'] > self.config['max_context_tokens']:
                raise ValueError(f'Context overflow: {count}+{payload["max_tokens"]}>{self.config["max_context_tokens"]}')
            response = request_json(self.endpoint, '/v1/chat/completions', payload,
                                    timeout=self.config['request_timeout'])
            record.update(server_response=response, response_sha256=digest(response))
            choice = response['choices'][0]
            if choice['finish_reason'] != 'stop' or response.get('truncated'):
                raise ValueError('Generation exhausted its output budget or was truncated')
            content = choice['message'].get('content')
            if not content or choice['message'].get('tool_calls'):
                raise ValueError('Expected nonempty author Qwen text tool-call protocol')
            record['status'] = 'ok'
            return response
        except Exception as error:
            record.update(status='failed', error_type=type(error).__name__, error=str(error))
            raise
        finally:
            record['elapsed_seconds'] = time.monotonic() - started
            write_json(path, record)


def trajectory(record, repo_ops, model, config, folder, sample):
    from litellm import ModelResponse, Message
    from util.runtime import function_calling
    from util.runtime.fn_call_converter import convert_non_fncall_messages_to_fncall_messages
    from util.actions.action_parser import ResponseParser
    from util.actions.action import ActionType
    from util.prompts.pipelines.auto_search_prompt import FAKE_USER_MSG_FOR_LOC
    folder.mkdir(parents=True, exist_ok=False)
    tools = function_calling.get_tools(True, True, True, simple_desc=False)
    parser = ResponseParser()
    messages = [{'role': 'system', 'content': function_calling.SYSTEM_PROMPT},
                {'role': 'user', 'content': task_instruction(record)}]
    result = {'status': 'running', 'sample': sample, 'tool_calls': [], 'final_output': '', 'steps': 0}
    start = time.monotonic()
    try:
        for step in range(1, config['max_steps'] + 1):
            result['steps'] = step
            if step == config['max_steps']:
                messages.append({'role': 'user', 'content': 'The Maximum number of interation has been reached, please generate your final output with required format and use <finish></finish> to exit.'})
            reply = model.complete(messages, tools, folder / f'call_{step:03d}.json', config['seed'] + sample * 100 + step)
            raw = reply['choices'][0]['message']['content']
            messages.append({'role': 'assistant', 'content': raw})
            try:
                converted = convert_non_fncall_messages_to_fncall_messages([{'role': 'assistant', 'content': raw}], tools)[0]
                parsed_response = ModelResponse(**reply)
                parsed_response.choices[0].message = Message(**converted)
                actions = parser.parse(parsed_response)
                actions = actions if isinstance(actions, list) else [actions]
            except Exception as error:
                result.setdefault('parse_errors', []).append({'step': step, 'error': str(error)})
                messages.append({'role': 'user', 'content': 'OBSERVATION:\nInvalid function call: ' + str(error)})
                continue
            finished = [a for a in actions if a.action_type == ActionType.FINISH]
            if finished:
                result.update(status='ok', final_output=finished[0].thought)
                return result
            calls = converted.get('tool_calls') or []
            if not calls:
                messages.append({'role': 'user', 'content': FAKE_USER_MSG_FOR_LOC})
                continue
            for ordinal, call in enumerate(calls):
                name = call['function']['name']
                arguments = json.loads(call['function']['arguments'])
                if name not in TOOL_NAMES:
                    raise ValueError('Unexpected executable tool: ' + name)
                event = {'step': step, 'ordinal': ordinal, 'name': name, 'arguments': arguments}
                captured = io.StringIO()
                try:
                    # Dispatch only original named functions with JSON arguments;
                    # never execute Python produced by the model or eval tool text.
                    with redirect_stdout(captured), redirect_stderr(captured):
                        observation = str(getattr(repo_ops, name)(**arguments))
                    event['status'] = 'ok'
                except Exception as error:
                    observation = f'{type(error).__name__}: {error}'
                    event.update(status='error', error=observation)
                event.update(observation=observation, diagnostics=captured.getvalue())
                result['tool_calls'].append(event)
                write_json(folder / f'tool_{step:03d}_{ordinal:02d}.json', event)
                messages.append({'role': 'tool', 'name': name, 'tool_call_id': call['id'],
                                 'content': 'OBSERVATION:\n' + observation})
        result.update(status='failed', error='Hard interaction limit reached without finish')
        return result
    except Exception as error:
        if not is_model_failure(error):
            raise
        result.update(status='failed', error_type=type(error).__name__, error=str(error))
        return result
    finally:
        result['elapsed_seconds'] = time.monotonic() - start
        write_json(folder / 'trajectory.json', {**result, 'messages': messages, 'tools': tools})


def evaluate(predictions, gold):
    if not predictions or len({p['instance_id'] for p in predictions}) != len(predictions):
        raise ValueError('Empty or duplicate prediction instances')
    gold_by_id = {g['instance_id']: g for g in gold}
    if len(gold_by_id) != len(gold) or set(gold_by_id) != {p['instance_id'] for p in predictions}:
        raise ValueError('Gold/prediction identities differ')
    totals = Counter()
    rows = []
    for prediction in predictions:
        expected = set(gold_by_id[prediction['instance_id']]['gold_files'])
        if not expected:
            raise ValueError('Empty gold file set')
        ranked = prediction['ranked_files'] if prediction['status'] == 'ok' else []
        if len(ranked) != len(set(ranked)):
            raise ValueError('Duplicate ranked files')
        ranks = [i for i, p in enumerate(ranked, 1) if p in expected]
        scores = {'reciprocal_rank': 1 / ranks[0] if ranks else 0,
                  'average_precision': sum(j / rank for j, rank in enumerate(ranks, 1)) / len(expected)}
        for k in (1, 3, 5):
            scores[f'hit_at_{k}'] = int(bool(expected.intersection(ranked[:k])))
            scores[f'all_gold_at_{k}'] = int(expected.issubset(ranked[:k]))
        totals.update(scores)
        rows.append({'instance_id': prediction['instance_id'], 'gold_files': sorted(expected),
                     'ranked_files': ranked, 'status': prediction['status'], **scores})
    return {'denominator': len(predictions), 'metrics': {k: v / len(predictions) for k, v in totals.items()},
            'per_instance': rows, 'metric_note': 'Full denominator; failed cases score zero. all_gold_at_k requires every gold file, with no gold truncation. AP divides by the number of gold files.'}


def run(project, config, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if (config['num_samples'], config['max_steps'], config['max_context_tokens'], config['max_new_tokens'], config['temperature'], config['seed']) != (2,20,32768,2048,1.0,42):
        raise ValueError('LocAgent must use the frozen two-trajectory 7B protocol')
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('Set PYTHONHASHSEED=0 before running LocAgent')
    output.mkdir(parents=True, exist_ok=False)
    records = read_jsonl(project / config['records'])
    validate_inputs(records)
    upstream = prepare_upstream(project, config, output)
    model = LocalModel(project, config)
    provenance = {'config': config, 'author_commit': AUTHOR_COMMIT, 'upstream': str(upstream),
                  'records_sha256': sha256_file(project / config['records']), 'model': model.identity,
                  'data_manifest_sha256': sha256_file(project / config['data_manifest']),
                  'runtime_python': sys.version, 'prediction_inputs': sorted(INPUT_FIELDS),
                  'dependencies': {name: version(name) for name in (
                      'numpy', 'scipy', 'networkx', 'libcst', 'tree-sitter', 'litellm',
                      'llama-index-core', 'llama-index-retrievers-bm25', 'bm25s',
                      'tokenizers', 'pydantic', 'openai')},
                  'adapter_sha256': sha256_file(Path(__file__)),
                  'config_sha256': digest(config),
                  'adaptations': ['Q4_K_M author weights', 'bounded context and hard interaction limit',
                                  'local llama.cpp API and named tool dispatch',
                                  'tool descriptions inserted once per request, not repeatedly in stored history']}
    write_json(output / 'manifest.json', provenance)
    predictions = []
    for record in records:
        # A fresh process prevents author graph/index caches leaking between issues.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('fork')) as worker:
            prediction = worker.submit(_localize_case, project, config, output, record).result()
        predictions.append(prediction)
        with (output / 'predictions.jsonl').open('a') as handle:
            handle.write(json.dumps(prediction, ensure_ascii=True) + '\n')
    # Evaluation opens gold only after every model invocation and prediction is committed.
    scores = evaluate(predictions, read_jsonl(project / config['gold']))
    write_json(output / 'evaluation.json', scores)
    summary = {'instances': len(records), 'successful_instances': sum(p['status'] == 'ok' for p in predictions),
               'requested_trajectories': len(records) * config['num_samples'],
               'successful_trajectories': sum(p['successful_trajectories'] for p in predictions),
               'valid_trajectories': sum(p['valid_trajectories'] for p in predictions),
               'tool_calls': sum(p['tool_calls'] for p in predictions),
               'tool_errors': sum(p['tool_errors'] for p in predictions),
               'parse_errors': sum(p['parse_errors'] for p in predictions), **scores}
    write_json(output / 'summary.json', summary)
    return summary


MODEL_FAILURE_PREFIXES = (
    'Context overflow:',
    'Generation exhausted its output budget or was truncated',
    'Expected nonempty author Qwen text tool-call protocol',
    'Hard interaction limit reached without finish',
)


def is_model_failure(error):
    return isinstance(error, ValueError) and str(error).startswith(MODEL_FAILURE_PREFIXES)


def _localize_case(project, config, output, record):
    from util.process_output import get_loc_results_from_raw_outputs, merge_sample_locations
    model = LocalModel(project, config)
    folder = output / record['instance_id']
    folder.mkdir()
    print('Preparing ' + record['instance_id'], flush=True)
    with (folder / 'index.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        repo_ops, proof = prepare_issue(record, output)
    write_json(folder / 'source_graph.json', proof)
    samples = []
    for sample in range(config['num_samples']):
        print(f"Localizing {record['instance_id']} sample {sample + 1}/{config['num_samples']}", flush=True)
        result = trajectory(record, repo_ops, model, config, folder / f'sample_{sample:02d}', sample)
        samples.append(result)
        print(json.dumps({'instance_id': record['instance_id'], 'sample': sample, 'status': result['status'],
                          'steps': result['steps'], 'error': result.get('error')}), flush=True)
    successful = [s['final_output'] for s in samples if s['status'] == 'ok' and s['final_output'].strip()]
    ranked_files, ranked_modules, ranked_entities = [], [], []
    valid_trajectories = 0
    if successful:
        parsed = get_loc_results_from_raw_outputs(record['instance_id'], successful)
        valid_trajectories = sum(bool(files) for files in parsed[0])
        ranked_files, ranked_modules, ranked_entities = merge_sample_locations(*parsed, ranking_method='mrr')
    all_complete = valid_trajectories == config['num_samples']
    prediction = {'instance_id': record['instance_id'], 'base_commit': record['base_commit'],
                  'status': 'ok' if all_complete else 'failed',
                  'ranked_files': ranked_files, 'ranked_modules': ranked_modules,
                  'ranked_entities': ranked_entities, 'successful_trajectories': len(successful),
                  'valid_trajectories': valid_trajectories,
                  'tool_calls': sum(len(s['tool_calls']) for s in samples),
                  'tool_errors': sum(t['status'] != 'ok' for s in samples for t in s['tool_calls']),
                  'parse_errors': sum(len(s.get('parse_errors', [])) for s in samples)}
    write_json(folder / 'prediction.json', prediction)
    return prediction
