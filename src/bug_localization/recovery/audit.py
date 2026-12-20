"""Offline checks on newly generated evidence. No model requests or label access."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from itertools import batched
import json
from pathlib import Path
import re
import sqlite3
from types import SimpleNamespace

from .common import ROOT, RUNS, digest, instance, read, require, sha256_file, write
from .inference import CONTEXT
from .trees import render


def rebuild_batch(location, java, batch):
    from . import chunks
    from .inputs import source_document
    author = chunks.author(java)
    count = 0
    with closing(sqlite3.connect(location.as_uri() + '?mode=ro', uri=True)) as db:
        for base, item in batch:
            doc = source_document(base, item, java)
            if java:
                nodes, _ = chunks.agentless_ghrb.build_java_chunks([doc], author)
            else:
                nodes = chunks.agentless_core.build_chunks([doc], author=author)
            saved = list(chunks.fetch(db, item))
            require(saved == [{k: node[k] for k in ('file_path', 'chunk_id', 'text')} for node in nodes],
                    'Agentless cached text differs from independently split pre-fix source')
            count += len(nodes)
    return count


def verify_chunks(root, job, workers=8):
    """Reparse every unique source individually, outside the batched preparation."""
    from . import chunks
    require(job in ('ghrb-agentless', 'swe-agentless'), 'Expected an Agentless job')
    folder = root / 'chunks' / job
    db = (folder / 'chunks.sqlite3').resolve()
    java = job.startswith('ghrb')
    manifest = read(folder / 'manifest.json')
    sources = chunks.inventory(job)
    require(manifest['keys_sha256'] == digest(sorted(sources)) and
            manifest['author'] == chunks.author(java).provenance, 'Wrong Agentless source set or checkout')
    checksum = sha256_file(db)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = sum(pool.map(partial(rebuild_batch, db, java), batched(sources.values(), 64)))
    require(checksum == sha256_file(db), 'Chunk store changed during replay')
    result = dict(job=job, files=len(sources), chunks=count, database_sha256=checksum,
                  manifest_sha256=sha256_file(folder / 'manifest.json'))
    write(root / 'assessment' / (job + '-chunks.json'), result)
    print(result, flush=True)


def reply(path, model, *, query=None, allow_length=False):
    call = read(path)
    request, response = call['request'], call['response']
    require(digest(response) == call['sha256'] and request['model'] == model and
            response['usage']['prompt_tokens'] + request['max_tokens'] <= CONTEXT, 'Wrong inference receipt')
    choice, = response['choices']
    if query is not None:
        require(any(query in m['content'] for m in request['messages']), 'Original report missing')
    if allow_length and choice['finish_reason'] == 'length':
        return ''
    require(choice['finish_reason'] == 'stop' and not response.get('truncated')
            and not choice['message'].get('tool_calls'), 'Truncated or incomplete reply')
    return choice['message']['content']


def locagent_check(run, receipts, case, row, old, pred):
    import audit_locagent_full as audit
    from . import locagent
    original = run / 'cases' / instance(row)
    proof = read(original / 'audit.json', receipts[str(row['position'])]['case_audit_sha256'])
    data = read(original / 'input.json', proof['artifacts_sha256'][f'cases/{instance(row)}/input.json'])
    source = Path(data['source_path'])
    files = read(source.parent / 'snapshot.json', proof['snapshot_manifest_sha256'])['files']
    valid = audit.localization_file_inventory([p for p in files if p.endswith('.py') and '.git' not in str(Path(p).parent)])
    samples = []
    for i, prior in enumerate(proof['samples']):
        paths = prior['parsed_files']
        calls = sorted(case.glob(f'trajectory_{i}_*.json'))
        if paths:
            require(not calls, 'Replaced a successful trajectory')
        else:
            last = original / f'sample_{i:02d}/call_{prior["steps"]:03d}.json'
            history = read(last, proof['artifacts_sha256'][last.relative_to(run).as_posix()])['payload']['messages']
            require(1 <= len(calls) <= 2, 'Invalid trajectory call count')
            observed = list(dict.fromkeys(p for m in history[2:] for p in
                                re.findall(r'[\w./-]+\.py\b', m['content']) if p in valid))
            for attempt, call in enumerate(calls):
                require(not paths and call.name == f'trajectory_{i}_{attempt}.json', 'Resampled a successful finish')
                request = read(call)['request']
                examples = observed[:80] if attempt else []
                require(request['seed'] == 42 + 100 * i + prior['steps'] + 1000 * attempt
                        and request['max_tokens'] == 512 and
                        any(request['messages'] == locagent.final_messages(history, cap, examples)
                            for cap in (20000, 10000, 4000, 1000)), 'Changed trajectory prompt or seed')
                raw = reply(call, 'locagent', allow_length=True)
                if raw.strip().endswith('<function=finish>\n</function>'):
                    paths = audit.parse_files(raw.split('<function=finish>')[0], valid)
        require(paths and all(p in valid and not (source / p).is_symlink() and
                              sha256_file(source / p) == files[p] for p in paths), 'Invalid localization path')
        samples.append(paths)
    require(len(samples) == 2 and samples == pred['trajectories'] and audit.fuse_files(samples) == pred['ranking'],
            'Wrong LocAgent trajectory count, order or reciprocal-rank fusion')


def rrl_check(run, java, case, row, old, pred):
    from . import rrl
    from ..rrl_index import search_index
    _, (author, tools, _) = rrl.setup()
    query, workspace, paths, fingerprint = rrl.inputs(row, run, java)
    files = sorted(case.glob('call_*.json'))
    require(5 <= len(files) == pred['model_calls'] <= 24 and fingerprint == pred['index_fingerprint'],
            'RRL call count or index changed')
    replies = [json.loads(reply(p, 'coder', query=query if i == 0 else None)) for i, p in enumerate(files)]
    require(replies[0] == pred['extracted_info'] == read(case / 'reformulation.json')['information']
            and replies[1] == {'function_call': 'extract_relevant', 'args': {}}, 'Missing query reformulation')
    k = {f'get_bm25_top{n}': n for n in (10, 20, 30)}[replies[2]['function_call']]
    text = tools.build_bm25_query(SimpleNamespace(extracted_info=replies[0], extracted_option='all'))
    hits, _ = search_index(workspace, text, k)
    require(hits and hits == pred['bm25_results']['files'] and set(hits) <= paths, 'RRL retrieval changed')
    seen = [r['args']['file_path'] for r in replies[3:] if r.get('function_call') == 'view_file']
    require(set(seen) <= paths and set(pred['viewed_files']) <= set(seen), 'Invalid RRL view')
    ranks = [r['ranked_files'] for r in replies if 'ranked_files' in r]
    require(read(files[-1])['request']['messages'][0]['content'] == author.ANSWER_REVIEW_SYSTEM_PROMPT
            and ranks[0] == pred['initial_ranking'] and pred['self_review_completed']
            and list(dict.fromkeys(ranks[-1]))[:10] == pred['ranking'] and set(pred['ranking']) <= paths,
            'RRL review or final ranking changed')


def check_pages(case, paths, sizes, query, model, parse):
    planned = range(len(sizes)) if len(sizes) > 1 else ()
    require(1 <= len(sizes) <= 8 and sum(sizes) == len(paths) and all(size > 0 for size in sizes)
            and sorted(case.glob('page_*.json')) == [case / f'page_{i:02d}.json' for i in planned],
            'Incomplete tree coverage or unrecorded retries')
    start, nominated = 0, []
    if len(sizes) > 1:
        for i, size in enumerate(sizes):
            subset = paths[start:start + size]
            file = case / f'page_{i:02d}.json'
            require(render(subset) in read(file)['request']['messages'][-1]['content'], 'Wrong directory page')
            found = parse(reply(file, model, query=query))
            require(found and set(found) <= set(subset), 'Unexpected page nomination')
            nominated.extend(dict.fromkeys(found))
            start += size
    pool = nominated or paths
    require(render(pool) in read(case / 'files.json')['request']['messages'][-1]['content'], 'Missing finalists')
    ranked = parse(reply(case / 'files.json', model, query=query))
    require(ranked and set(ranked) <= set(pool), 'File outside the presented candidates')
    return list(dict.fromkeys(ranked)), pool


def cosil_check(run, java, case, row, old, pred):
    from . import cosil
    query, paths, imports = cosil.inputs(row, run, java)
    parse = cosil.localizer(java, paths, imports)._parse_top5_file
    files, pool = check_pages(case, paths, pred['page_sizes'], query, 'coder', lambda raw: parse(None, raw))
    prompt = read(case / 'reflection.json')['request']['messages'][-1]['content']
    require(files == pred['initial'] and all(f'file: {p}\n {imports(p, None)}\n' in prompt for p in files),
            'CoSIL import evidence changed')
    ranked = parse(None, reply(case / 'reflection.json', 'coder', query=query))
    require(list(dict.fromkeys(ranked)) == pred['ranking'] and set(ranked) <= set(pool)
            and pred['model_calls'] == len(list(case.glob('page_*.json'))) + 2 <= 12,
            'CoSIL reflection or call budget changed')


def vector_ranking(root, nodes, record, identity, query):
    """Use the frozen document identity even when the query needs extra positions."""
    from ..agentless_embedding import format_query, read_cached_vectors, text_sha256
    from ..embeddings import digest as fingerprint
    docs_id = fingerprint(identity)
    require(record['embedding_identity'] == docs_id and record['retrieval_chunk_limit'] == 100
            and Path(record['cache_dir']).resolve() == (root / 'vectors' / docs_id).resolve(),
            'Wrong retrieval model, cache or cutoff')
    if not nodes:
        require(record.get('status') == 'empty_candidates' and record['query'] is None and
                not record['documents'] and not record['ranked_chunks'], 'Invented empty-branch candidates')
        return []
    text = format_query(query, identity['query_instruction'])
    audit = record['query']
    keys = [text_sha256(node['text']) for node in nodes]
    query_budget = 32768 if audit['original_tokens'] > identity['max_tokens'] else identity['max_tokens']
    query_id = fingerprint(dict(identity, max_tokens=query_budget))
    require(audit['embedding_text'] == text and audit['embedding_identity'] == query_id
            and audit['text_sha256'] == text_sha256(text) and audit['max_tokens'] == query_budget
            and keys == [doc['text_sha256'] for doc in record['documents']], 'Changed vector inputs')
    for doc in [audit, *record['documents']]:
        require(not doc['truncated'] and not doc['over_budget']
                and 0 < doc['original_tokens'] == doc['used_tokens'] <= doc['max_tokens']
                and (doc is audit or doc['max_tokens'] == identity['max_tokens']), 'Invalid embedding budget')
    docs = read_cached_vectors(root / 'vectors' / docs_id, keys, expected_identity=docs_id)
    q = read_cached_vectors(root / 'vectors' / query_id, [audit['text_sha256']], expected_identity=query_id)[0]
    scores = docs @ q
    order = sorted(range(len(nodes)), key=lambda i: (-float(scores[i]), i))[:100]
    for rank, (saved, idx) in enumerate(zip(record['ranked_chunks'], order, strict=True), 1):
        require(saved['rank'] == rank and saved['chunk_index'] == idx and saved['text_sha256'] == keys[idx]
                and saved['chunk_id'] == nodes[idx]['chunk_id'] and saved['file_path'] == nodes[idx]['file_path']
                and abs(saved['score'] - float(scores[idx])) < 1e-6, 'Changed retrieved chunk or cosine')
    return list(dict.fromkeys(nodes[idx]['file_path'] for idx in order))


def agentless_check(run, java, db, root, identity, case, row, old, pred):
    from audit_agentless import independent_combine
    from . import agentless as a
    source, query, items, paths = a.inputs(row, run, java)
    route = read(case / 'routes.json')
    branches = {k: v for k, v in pred['evidence'].items() if k not in ('routes.json', 'retrieval.json')}
    require(route['report'] == row and digest(items) == route['candidates_sha256']
            and route['evidence'] == branches and route['status'] == 'ok', 'Candidate or generation mismatch')
    parse = a.agentless_ghrb.parse_java_file_response if java else a.agentless_core.parse_file_response
    first = a.saved_reply(source / 'call_001.json', 'files', query)
    model = parse(first, paths)[0] if first else []
    reused = {}
    if model:
        reused['files'] = sha256_file(source / 'call_001.json')
        require(not route['file_pages'] and not (case / 'files.json').exists(), 'Replaced existing file choice')
    else:
        model, _ = check_pages(case, paths, route['file_pages'], query, 'agentless', lambda raw: parse(raw, paths)[0])
    second = source / 'call_002.json'
    raw = a.saved_reply(second, 'irrelevant', query) if second.exists() else None
    if raw is not None:
        reused['irrelevant'] = sha256_file(second)
        require(not route['directory_pages'] and not list(case.glob('directories_*.json')), 'Replaced existing filter')
    else:
        dirs, start, answers = a.filterable_directories(paths), 0, []
        for i, size in enumerate(route['directory_pages']):
            file = case / f'directories_{i:02d}.json'
            subset = dirs[start:start + size]
            require(render(subset, folders=True) in read(file)['request']['messages'][-1]['content'],
                    'Wrong directory filtering page')
            response = reply(file, 'agentless', query=query)
            require(set(response.strip().splitlines()[1:-1]) <= set(subset), 'Directory outside page')
            answers.append(response)
            start += size
        require(start == len(dirs), 'Missing directory page')
        raw = '\n'.join(answers) if dirs else '```\n```'
    require(route['reused'] == reused, 'Changed previous responses')
    prefixes = tuple(dict.fromkeys(line for line in raw.splitlines()
                                   if line.endswith(('/', '.java' if java else '.py'))))
    retained = [d for d in items if not d['file_path'].startswith(prefixes)]
    require(list(prefixes) == route['prefixes'] and len(retained) == pred['retained_files']
            and digest([d['file_path'] for d in retained]) == route['retained_sha256'], 'Changed filter')
    nodes = [node for d in retained for node in a.chunks.fetch(db, d)]
    record = read(case / 'retrieval.json')
    require(len(nodes) == pred['retrieval_chunks'] == record['candidate_chunk_count'], 'Changed chunk count')
    ranking = vector_ranking(root, nodes, record, identity, query)
    require(model == route['model_ranking'] == pred['model_ranking']
            and ranking == record['ranking'] == pred['retrieval_ranking']
            and independent_combine(model, ranking) == pred['ranking'],
            'Agentless route, cosine order or vote merge changed')


def verifier(job, root):
    dataset, method = job.split('-')
    run = ROOT / 'results' / RUNS[job]
    java = dataset == 'ghrb'
    if method == 'locagent':
        receipts = read(ROOT / 'docs/locagent/verification.json')['cases']
        return partial(locagent_check, run, receipts)
    if method == 'agentless':
        from .vectors import chunk_db
        proof = root / 'assessment' / (job + '-chunks.json')
        if not proof.is_file():
            verify_chunks(root, job)
        saved = read(proof)
        folder = root / 'chunks' / job
        require(saved['job'] == job and saved['database_sha256'] == sha256_file(folder / 'chunks.sqlite3')
                and saved['manifest_sha256'] == sha256_file(folder / 'manifest.json'), 'Changed chunk database')
        identity = read(run / 'provenance.json')['identity']['embedding']
        return partial(agentless_check, run, java, chunk_db(root, job), root, identity)
    return partial(rrl_check if method == 'rrl' else cosil_check, run, java)
