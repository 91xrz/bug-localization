"""Lossless tree pagination and path-constrained responses for file-level localization."""
from collections import defaultdict
import json
from pathlib import PurePosixPath

from .common import require
from .inference import CONTEXT, ModelFailure


def quote(text):
    return json.dumps(text, ensure_ascii=False)


def vocabulary(paths, name='path', *, as_json=False):
    """Factor common directory prefixes instead of repeating them for every file."""
    groups = defaultdict(list)
    for path in sorted(set(paths)):
        parent, slash, leaf = path.rpartition('/')
        if as_json:
            require('"' not in path and '\\' not in path, 'Unexpected JSON path delimiter')
        groups[parent + slash].append(leaf)
    require(groups, 'Empty candidate vocabulary')
    rules = []
    for parent, names in groups.items():
        suffixes = ' | '.join(map(quote, names))
        rules.append(quote(parent) + ' (' + suffixes + ')' if parent and names != [''] else
                     quote(parent) if names == [''] else '(' + suffixes + ')')
    return name + ' ::= ' + ' | '.join(rules)


def fenced_grammar(paths, *, directories=False):
    body = 'path ("\\n" path){0,4} "\\n"' if not directories else '(path "\\n"){0,16}'
    return 'root ::= "```\\n" ' + body + ' "```"\n' + vocabulary(paths)


def directories(paths):
    return sorted({str(parent) + '/' for p in paths for parent in PurePosixPath(p).parents
                   if str(parent) != '.'})


def render(paths, *, folders=False):
    """Use every name. Group siblings to avoid repeating long Java package prefixes."""
    grouped = defaultdict(list)
    for p in paths:
        parent, slash, leaf = p.rstrip('/').rpartition('/')
        grouped[parent + slash].append(leaf + ('/' if folders else ''))
    return '\n'.join((parent or './') + '  ' + ' '.join(names) for parent, names in grouped.items())


def pages(paths, messages, count, *, reserve):
    """Partition only when over budget, preserving candidate order and the full report."""
    if count(messages(paths)) + reserve <= CONTEXT:
        return [paths]
    if len(paths) <= 1:
        raise ModelFailure('Report and a single source path exceed context')
    mid = len(paths) // 2
    return (pages(paths[:mid], messages, count, reserve=reserve)
            + pages(paths[mid:], messages, count, reserve=reserve))


def select_files(paths, make_messages, parse, client, folder, *, reserve=1024, max_pages=8):
    """Ask the same model to merge page nominations, without a lexical or label-based cutoff."""
    def ask(name, candidates):
        raw = client.generate(folder / f'{name}.json', make_messages(candidates), 512,
                              grammar=fenced_grammar(candidates))
        ranked = list(dict.fromkeys(parse(raw)))
        require(0 < len(ranked) <= 5 and set(ranked) <= set(candidates), 'File response outside page')
        return ranked, raw

    parts = pages(paths, make_messages, client.count, reserve=reserve)
    if len(parts) > max_pages:
        raise ModelFailure('Directory tree exceeds the bounded page budget')
    finalists = paths
    if len(parts) > 1:
        finalists = []
        for i, part in enumerate(parts):
            ranking, _ = ask(f'page_{i:02d}', part)
            finalists.extend(ranking)
    ranked, raw = ask('files', finalists)
    return ranked, raw, finalists, [len(part) for part in parts]
