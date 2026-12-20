"""Complete Agentless's two branches without accepting a truncated completion."""
from contextlib import closing

from . import chunks, vectors
from .common import digest, read, require, sha256_file, write
from .inputs import original_query, validate_paths
from .trees import directories, fenced_grammar, pages, render, select_files
from .. import agentless_core, agentless_ghrb
from ..embeddings import digest as model_digest


def saved_reply(path, stage, query):
    call = read(path)
    request = call['request']
    require(request['stage'] == stage and model_digest(request) == call['request_sha256']
            and request['messages'] == call['payload']['messages']
            and query in request['messages'][-1]['content'], 'Different Agentless request')
    if call['status'] == 'failed':
        require(call['error'].startswith(('Context overflow:', 'Generation truncated or output budget exhausted')),
                'Unexpected Agentless failure')
        return None
    reply = call['server_response']
    choice, = reply['choices']
    require(call['status'] == 'ok' and model_digest(reply) == call['response_sha256']
            and not reply.get('truncated') and choice['finish_reason'] == 'stop'
            and choice['message']['content'] == call['response'], 'Invalid reused completion')
    return call['response']


def filterable_directories(paths):
    """A shared root cannot be irrelevant without discarding the entire repository."""
    low, high = min(paths), max(paths)
    return [p for p in directories(paths) if not (low.startswith(p) and high.startswith(p))]


def predict_directories(paths, query, author, folder, client):
    allowed = filterable_directories(paths)
    if not allowed:
        return '```\n```', []

    def messages(subset):
        tree = 'Each line lists a parent directory and its immediate subfolders.\n' + render(subset, folders=True)
        prompt = author.irrelevant_prompt.format(problem_statement=query, structure=tree)
        prompt += ('\nReturn at most 16 existing irrelevant directories. Keep every possibly relevant directory. '
                   'Do not repeat descendants. An empty fenced block is allowed if none are safe to ignore.')
        return [dict(role='system', content=author.system_prompt), dict(role='user', content=prompt)]

    parts = pages(allowed, messages, client.count, reserve=2048)
    require(len(parts) <= 8, 'Unexpected directory page count')
    replies = []
    for i, part in enumerate(parts):
        raw = client.generate(folder / f'directories_{i:02d}.json', messages(part), 2048,
                              grammar=fenced_grammar(part, directories=True), repeat_penalty=1.05)
        emitted = raw.strip().splitlines()[1:-1]
        require(len(emitted) <= 16 and set(emitted) <= set(part), 'Unrecognized directory')
        replies.append(raw)
    return '\n'.join(replies), [len(p) for p in parts]


def inputs(row, run, java):
    case = run / 'cases' / f'{row["position"]:04d}'
    data = read(case / 'inputs.json')
    require(row['before_fix_sha'] == data['source_commit'], 'Agentless commit mismatch')
    query = original_query(row, java, data['query'])
    items = data['candidate_files']
    paths = validate_paths(row, java, items)
    return case, query, items, paths


def generate(row, old, run, folder, client):
    java = isinstance(row['issue_id'], str)
    case, query, items, paths = inputs(row, run, java)
    author = chunks.author(java)
    parse = agentless_ghrb.parse_java_file_response if java else agentless_core.parse_file_response
    first = case / 'call_001.json'
    raw = saved_reply(first, 'files', query)
    reused = {}
    file_pages = []
    model = parse(raw, paths)[0] if raw else []
    if model:
        reused['files'] = sha256_file(first)
    else:
        def prompt(subset):
            tree = 'Each line lists a directory followed by its files.\n' + render(subset)
            content = author.file_prompt.format(problem_statement=query, structure=tree)
            return [dict(role='system', content=author.system_prompt), dict(role='user', content=content)]

        model, _, _, file_pages = select_files(paths, prompt, lambda text: parse(text, paths)[0], client, folder)

    second = case / 'call_002.json'
    response = saved_reply(second, 'irrelevant', query) if second.exists() else None
    directory_pages = []
    if response is None:
        response, directory_pages = predict_directories(paths, query, author, folder, client)
    else:
        reused['irrelevant'] = sha256_file(second)
    filter_paths = agentless_ghrb.filter_java_irrelevant_response if java else agentless_core.filter_irrelevant_response
    retained, audit = filter_paths(response, paths)
    return dict(report=row, candidates_sha256=digest(items), model_ranking=model, reused=reused,
                file_pages=file_pages, directory_pages=directory_pages,
                prefixes=audit['accepted_prefixes'], retained_sha256=digest(retained))


def retrieve(row, run, folder, route, database, embedder):
    java = isinstance(row['issue_id'], str)
    _, query, items, paths = inputs(row, run, java)
    prefixes = tuple(route['prefixes'])
    retained = [item for item in items if not item['file_path'].startswith(prefixes)]
    require(route['report'] == row and route['candidates_sha256'] == digest(items)
            and route['retained_sha256'] == digest([d['file_path'] for d in retained]),
            'Agentless filter or input changed')
    nodes = [node for item in retained for node in chunks.fetch(database, item)]
    ranking, evidence = embedder.retrieve(query, nodes)
    write(folder / 'retrieval.json', evidence)
    model = route['model_ranking']
    combined = agentless_core.combine_rankings(model, ranking, 3)
    require(set(combined) <= set(paths) and len(combined) <= 6, 'Invalid Agentless ranking')
    return dict(ranking=combined, model_ranking=model, retrieval_ranking=ranking,
                retained_files=len(retained), retrieval_chunks=len(nodes))


def resources(stack, output, gpu):
    vectors.copy_cache(output.parent)
    database = stack.enter_context(closing(vectors.chunk_db(output.parent, output.name)))
    encoder = stack.enter_context(vectors.FullQueryEmbedding(
        vectors.ROOT, vectors.config(output.parent, gpu)))
    return database, encoder
