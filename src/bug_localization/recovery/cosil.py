"""Bound the tree prompt while retaining the upstream CoSIL file and import-reflection turns."""
from functools import lru_cache
import logging
import sys
import types

from .common import ROOT, read, require
from .inference import CONTEXT, ModelFailure
from .inputs import original_query, snapshot, source_document, validate_paths
from .trees import fenced_grammar, render, select_files

sys.path[:0] = [str(ROOT / '.runtime' / name) for name in ('igsil-deps', 'rrl-deps')]
from .. import bm25, igsil_ghrb

MARKER = '__COSIL_RECOVERY_SOURCE_TREE__'


@lru_cache(maxsize=1)
def author():
    config = read(ROOT / 'configs/experiments/igsil_full_ghrb_20261203.json')
    return igsil_ghrb.load_author(ROOT, config)[0]


def inputs(row, run, java):
    source, manifest = snapshot(row, java)
    if java:
        case = run / 'cases' / f'{row["position"]:05d}'
        receipt = read(case / 'completed.json')
        name, = [p for p in receipt['files_sha256'] if p.endswith('/input.json')]
        data = read(case / name, receipt['files_sha256'][name])
        require(all(data['selection_entry'][k] == v for k, v in row.items()), 'Mismatched Java input')
        query = original_query(row, java, data['query'])
        items = data['candidate_files']
    else:
        query = original_query(row, java)
        documents, _ = bm25.collect_files(source, manifest, read(ROOT / 'configs/retrieval/bm25.json'))
        items = [dict(file_path=d['file_path'], sha256=d['sha256']) for d in documents]
    paths = validate_paths(row, java, items)
    by_path = {d['file_path']: d for d in items}

    def imports(path, instance):
        doc = source_document(source, by_path[path], java)
        if java:
            return igsil_ghrb.java_structure([doc])[1][path]
        return [line for line in doc['content'].splitlines()
                if line.startswith('import') or line.startswith('from') and 'import' in line]

    return query, paths, imports


def localizer(java, paths, imports):
    # Bind the original function to this report without modifying upstream files,
    # loading historical gold-bearing structures, or changing the process cwd.
    parent = igsil_ghrb.java_localizer(author(), {}) if java else author().CoSIL
    original = parent.file_localize_with_g
    scope = dict(original.__globals__, show_project_structure=lambda _: MARKER,
                 get_all_of_files=lambda _: paths, get_imports_of_file=imports)
    fn = types.FunctionType(original.__code__, scope, original.__name__, original.__defaults__, original.__closure__)
    return type('PagedCoSIL', (parent,), {'file_localize_with_g': fn})


def recover(row, old, run, folder, client):
    java = isinstance(row['issue_id'], str)
    query, paths, imports = inputs(row, run, java)
    agent = localizer(java, paths, imports)(str(row['position']), {}, query, client.model, logging.getLogger(__name__))
    stages = []
    finalists = []
    sizes = []

    class Decoder:
        def codegen(self, message, num_samples=1):
            require(num_samples == 1 and len(stages) < 2 and MARKER in message[-1]['content'],
                    'Unexpected CoSIL prompt or call count')

            def prompt(subset):
                tree = 'Each line lists a directory followed by its files.\n' + render(subset)
                return message[:-1] + [dict(message[-1], content=message[-1]['content'].replace(MARKER, tree))]

            if not stages:
                ranked, raw, selected, lengths = select_files(
                    paths, prompt, agent._parse_top5_file, client, folder, reserve=4096)
                finalists.extend(selected)
                sizes.extend(lengths)
                stages.append(ranked)
            else:
                # Preserve all first-order imports, even when they require a smaller final tree.
                choices = finalists if client.count(prompt(finalists)) + 512 <= CONTEXT else stages[0]
                raw = client.generate(folder / 'reflection.json', prompt(choices), 512,
                                      grammar=fenced_grammar(choices))
                stages.append(agent._parse_top5_file(raw))
            return [{'response': raw}]

    with igsil_ghrb.model_factory(lambda **kw: Decoder()):
        ranked, _, _ = agent.file_localize_with_g()
    require(len(stages) == 2 and stages[-1] == ranked and set(ranked) <= set(paths),
            'CoSIL did not reflect on the proposed files')
    if not 1 <= len(ranked) <= 5:
        raise ModelFailure('CoSIL did not produce a valid top-five list')
    return dict(ranking=list(dict.fromkeys(ranked)), initial=stages[0], page_sizes=sizes,
                model_calls=2 + (len(sizes) if len(sizes) > 1 else 0))
