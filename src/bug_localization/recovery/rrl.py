"""Use the pinned author agent with turn-specific JSON and tool schemas."""
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

from .. import rrl, rrl_ghrb, rrl_index
from .common import ROOT, digest, read, require, sha256_file
from .inference import CONTEXT, ModelFailure
from .inputs import original_query, validate_paths
from .trees import quote, vocabulary


def extraction_grammar():
    # The original example contains unescaped quotes in code. Decode valid JSON
    # directly, including empty optional fields and an ordered identifiers list.
    names = ['explanation', 'path', 'filename', 'identifiers', 'code snippet', 'stacktrace', 'error_message']
    parts = []
    for i, name in enumerate(names):
        parts.append(quote(('{' if not i else ', ') + quote(name) + ': '))
        parts.append({'explanation': 'description', 'identifiers': 'ids'}.get(name, 'value'))
    return 'root ::= ' + ' '.join(parts) + ' "}"\n' + r'''description ::= "\"" char+ "\""
value ::= "\"" char* "\""
ids ::= "[" (value (", " value){0,15})? "]"
char ::= [^"\\\x00-\x1F] | "\\" ["\\nrt]'''


def tools(*allowed):
    return 'root ::= ' + ' | '.join(quote(json.dumps(dict(function_call=name, args={}))) for name in allowed)


def actions(paths, view=True):
    root = 'root ::= rank'
    if view:
        root += ' | ' + quote('{"function_call": "view_file", "args": {"file_path": "') + ' path ' + quote('"}}')
        root += ' | ' + quote('{"function_call": "view_readme", "args": {}}')
    return (root + '\nrank ::= ' + quote('{"ranked_files": ["') + ' path (' + quote('", "') +
            ' path){0,9} ' + quote('"]}') + '\n' + vocabulary(paths, as_json=True))


class StructuredChat:
    def __init__(self, client, case, paths, author):
        self.client, self.case, self.author = client, case, author
        self.calls = 0
        self.failed_calls, self.truncated_calls = [], []
        self.tools = [extraction_grammar(), tools('extract_relevant'),
                      tools('get_bm25_top10', 'get_bm25_top20', 'get_bm25_top30')]
        self.full, self.rank = actions(paths), actions(paths, False)
        self.views = {False: 0, True: 0}
        self.reviewed = False

    def __call__(self, messages, **kwargs):
        review = messages[0]['content'] == self.author.ANSWER_REVIEW_SYSTEM_PROMPT
        self.reviewed |= review
        step = self.calls
        if step < len(self.tools):
            grammar = self.tools[step]
        elif self.views[review] >= 5 or self.calls >= 20 or (
                sum(len(m['content']) for m in messages) > 30000
                and self.client.count(messages) > CONTEXT - 3072):
            grammar = self.rank
        else:
            grammar = self.full
        if step == 0:
            message = messages[-1]['content'].replace('print("hello world")', "print('hello world')")
            messages = messages[:-1] + [dict(messages[-1], content=message +
                '\nUse short fragments. Keep each field under 120 characters, including stacktrace '
                'and code snippet. Escape JSON strings.')]
        if self.calls >= 24:
            raise rrl.BudgetExceeded('Exceeded 24 RRL calls')
        self.calls += 1
        try:
            reply = self.client.generate(self.case / f'call_{self.calls:03d}.json', messages, 2048,
                                         grammar=grammar, repeat_penalty=1.05)
            parsed = json.loads(reply)
        except ModelFailure as error:
            raise rrl.BudgetExceeded(str(error)) from error
        except Exception as error:
            # The upstream retry loop catches Exception and treats transport errors
            # as no-ops. Use its guarded adapter to propagate infrastructure faults.
            raise rrl_ghrb.InfrastructureError(str(error)) from error
        if parsed.get('function_call') in ('view_file', 'view_readme'):
            self.views[review] += 1
        return reply


@lru_cache(maxsize=1)
def setup():
    rrl_index.set_runtime(ROOT)
    config = dict(read(ROOT / 'configs/experiments/rrl_full_swe.json'),
                  context_tokens=CONTEXT, max_output_tokens=2048)
    return config, rrl.load_author(ROOT, config)[:3]


def inputs(row, run, java):
    if java:
        case = run / 'cases' / f'{row["position"]:05d}'
        receipt = read(case / 'completion.json')
        path = (run / receipt['payload_file']).with_name('inputs.json')
        record = read(path, receipt['attempt_files_sha256'][path.relative_to(case).as_posix()])
        workspace = Path(record['workspace']).resolve()
        require(workspace.is_relative_to((run / 'workspaces').resolve()), 'External workspace')
    else:
        case = run / 'cases' / f'{row["position"]:04d}'
        record = read(case / 'inputs.json')
        workspace = case / 'workspace'
    query = original_query(row, java, record['query'])
    items = record['candidates']
    paths = validate_paths(row, java, items)
    require(digest(items) == record['candidate_fingerprint'], 'Candidate identity changed')
    docs = []
    for item in items:
        name = item['file_path']
        file = workspace / name
        require(not file.is_symlink() and file.resolve().is_relative_to(workspace.resolve()),
                'RRL candidate escaped the workspace')
        raw = file.read_bytes()
        docs.append(dict(file_path=name, content=raw.decode('utf-8')))
    if (workspace / 'README.md').exists():
        require(sha256_file(workspace / 'README.md') == record['auxiliary_readme_sha256'], 'README changed')
    # Require a verified existing index. prepare_index checks document contents,
    # JVM identity and every index file before returning a cache hit.
    require((workspace / 'indexes').is_dir(), 'Original Lucene index is missing')
    proof = rrl_index.prepare_index(ROOT, workspace, docs)
    require(proof['cache_hit'], 'Expected the frozen index')
    return query, workspace, set(paths), proof['fingerprint']


def recover(row, old, run, folder, client):
    config, (author, author_tools, path_utils) = setup()
    java = isinstance(row['issue_id'], str)
    query, workspace, paths, index = inputs(row, run, java)
    chat = StructuredChat(client, folder, paths, author)
    context, search = author.RunContext, rrl_index.search_index
    folder.mkdir(exist_ok=True, parents=True)

    def make_context(**kwargs):
        return context(**dict(kwargs, dataset='ghrb' if java else 'swe'))

    with (folder / 'author.log').open('a') as log, redirect_stdout(log), redirect_stderr(log), \
            patch.object(rrl, 'LocalChat', lambda *args: chat), patch.object(author, 'RunContext', make_context), \
            patch.object(rrl_index, 'search_index', lambda *a: rrl_ghrb.guarded_search(search, *a)):
        try:
            result = rrl.run_agent(author, author_tools, path_utils, config=dict(config, _repository=row['repository']),
                                   query=query, repo_dir=workspace, candidates=paths, folder=folder)
        except (ValueError, rrl.BudgetExceeded) as error:
            if isinstance(error, rrl.BudgetExceeded) or str(error) in rrl_ghrb.MODEL_FAILURE_MESSAGES:
                raise ModelFailure(str(error)) from error
            raise
    require(chat.reviewed and result['extracted_info'] and result['bm25_results']['files']
            and result['self_review_completed'] and set(result['ranking']) <= paths,
            'Incomplete RRL workflow')
    return dict(result, index_fingerprint=index)
