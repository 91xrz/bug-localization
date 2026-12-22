"""Label-free Top-10 file selection for the two originally capped local adaptations."""
import ast
from functools import lru_cache

from .agentless_core import AuthorCode, RETRIEVAL_DEPTH, combine_rankings
from .igsil_ghrb import java_prompt, java_structure
from .recovery.common import ROOT, RUNS, digest, read, require, sha256_file
from .recovery.inference import CONTEXT, ModelFailure
from .recovery.inputs import original_query, snapshot, source_document, validate_paths
from .recovery.trees import pages, render, vocabulary

CONFIG = ROOT / 'configs/experiments/external_top10.json'
CFG = read(CONFIG)
K = CFG['file_limit']
BUDGET = CFG['max_tokens']
require(K == CFG['agentless']['combine_top_n'] == 10 and
        CFG['agentless']['retrieval_chunk_limit'] == RETRIEVAL_DEPTH, 'Wrong Top-10 protocol')


def agentless_vote(model, retrieved):
    """Recount at depth ten *before* cutting the stable Counter result to ten."""
    return combine_rankings(model, retrieved, CFG['agentless']['combine_top_n'])[:K]


def inputs(dataset, row):
    """Reuse the common pre-fix file inventory. Its inputs.json carries no evaluation labels."""
    java = dataset == 'ghrb'
    base = ROOT / 'results' / RUNS[f'{dataset}-agentless']
    data = read(base / 'cases' / f'{row["position"]:04d}' / 'inputs.json')
    require(set(data) == {'query', 'source_commit', 'candidate_files'}
            and data['source_commit'] == row['before_fix_sha'], 'Wrong pre-fix input')
    query = original_query(row, java, data['query'])
    paths = validate_paths(row, java, data['candidate_files'])
    source, _ = snapshot(row, java)
    by_name = {item['file_path']: item for item in data['candidate_files']}

    def imports(path):
        doc = source_document(source, by_name[path], java)
        if java:
            return java_structure([doc])[1][path]
        return [line for line in doc['content'].splitlines()
                if line.startswith('import') or line.startswith('from') and 'import' in line]

    return query, paths, imports, digest(data['candidate_files'])


@lru_cache(maxsize=1)
def cosil_templates():
    cfg = CFG['cosil']
    path = ROOT / cfg['author_prompts']
    require(sha256_file(path) == cfg['prompts_sha256'], 'CoSIL prompt source changed')
    names = {'file_system_prompt_without_tool', 'bug_report_template', 'file_summary',
             'file_guidence_prmpt_without_tool', 'file_reflection_prompt'}
    return {target.id: ast.literal_eval(node.value) for node in ast.parse(path.read_text()).body
            if isinstance(node, ast.Assign) for target in node.targets
            if isinstance(target, ast.Name) and target.id in names}


@lru_cache(maxsize=1)
def agentless_template():
    author = AuthorCode()
    return author.system_prompt, author.file_prompt


def messages(method, java, query, paths, initial=None, relations=None):
    # Modify templates before filling them. Never rewrite numbers or paths in the issue.
    target = min(K, len(paths))
    tree = 'Each line lists a directory followed by its files.\n' + render(paths)
    if method == 'agentless':
        system, template = agentless_template()
        template = template.replace('at most 5 files', f'{target} distinct files')
        if java:
            template = template.replace('Python', 'Java').replace('.py', '.java')
            system = system.replace('Python', 'Java')
        content = template.format(problem_statement=query, structure=tree)
    else:
        require(method == 'cosil', 'Unknown file localizer')
        t = cosil_templates()
        system = t['file_system_prompt_without_tool'].replace('top-5', f'top-{target}')
        # Both turns have the same report and tree prefix, with no chat history across reports.
        prefix = t['bug_report_template'].format(problem_statement=query, structure=tree)
        if initial is None:
            guide = t['file_guidence_prmpt_without_tool'].format(
                pre_select_num=min(len(paths), CFG['cosil']['preselect']), top_n=target)
            tail = guide + t['file_summary'].replace('top-5', f'top-{target}')
        else:
            template = t['file_reflection_prompt']
            # Use the report/tree above once, then supply the actual initial paths and imports.
            tail = (template.split('### GitHub Problem Description ###')[0]
                    + '### Files To Be Ranked ###' + template.split('### Files To Be Ranked ###')[1])
            tail = tail.replace('find 5 relevent', f'find {len(initial)} relevent')
            tail = tail.replace('return top 5 files', f'return top {target} files')
        example = lambda n: '\n'.join(f'file{i}.py' for i in range(1, n + 1))
        tail = tail.replace(example(5), example(target))
        if java:
            tail = java_prompt(tail)
        if initial is not None:
            tail = tail.format(pre_files=initial, import_content=relations)
        content = prefix + tail
    content += f'\nReturn {target} distinct existing paths, one per line. Do not repeat paths.'
    return [dict(role='system', content=system), dict(role='user', content=content)]


def grammar(paths):
    # Constrain the syntax and legal vocabulary, never the relative order.
    return ('root ::= "```\\n" (path "\\n"){' + str(min(len(paths), K)) + '} "```"\n'
            + vocabulary(paths))


def parse(raw, paths):
    lines = raw.strip().splitlines()
    require(lines[0] == lines[-1] == '```' and len(lines) == min(len(paths), K) + 2
            and set(lines[1:-1]) <= set(paths), 'Invalid constrained file response')
    return list(dict.fromkeys(lines[1:-1]))


def localize(method, dataset, row, ask, count):
    """Return a CoSIL ranking or the *model branch* of Agentless, before retrieval fusion."""
    query, paths, imports, fingerprint = inputs(dataset, row)

    def prompt(subset, initial=None, relations=None):
        return messages(method, dataset == 'ghrb', query, subset, initial, relations)

    def select(stage, choices, request):
        return parse(ask(stage, request, grammar(choices)), choices)

    parts = pages(paths, prompt, count, reserve=4096 if method == 'cosil' else BUDGET)
    if len(parts) > CFG['max_pages']:
        raise ModelFailure('Source tree exceeds page budget')
    choices = paths
    if len(parts) > 1:
        choices = []
        for i, subset in enumerate(parts):
            choices.extend(select(f'page_{i:02d}', subset, prompt(subset)))
    first = select('files', choices, prompt(choices))
    result = dict(candidates_sha256=fingerprint, page_sizes=list(map(len, parts)), initial=first)
    if method == 'cosil':
        relations = ''.join(f'file: {p}\n {imports(p)}\n' for p in first)
        request = prompt(choices, first, relations)
        if count(request) + BUDGET > CONTEXT:
            choices = first
            request = prompt(choices, first, relations)
        result['reflected'] = select('reflection', choices, request)
        # Repeated paths get one vote. Retain genuine nominations only, in initial order.
        result['ranking'] = list(dict.fromkeys(result['reflected'] + first))[:K]
    return result
