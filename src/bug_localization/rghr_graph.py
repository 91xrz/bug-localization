"""Snapshot-scoped, static Python dependencies for repository-grounded retrieval.

Only syntax is shared across snapshots. No target module is imported or executed.
All lines are one-based and inclusive. File-level edges are cross-file only.
"""
import ast
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import warnings

PROJECT = Path(__file__).resolve().parents[2]
GRAPH_ROOT = PROJECT / 'results/rghr/v1/graphs'
SCHEMA = 'rghr-python-v1'
MODULE = '<module>'


def graph_path(position, root=GRAPH_ROOT):
    return Path(root) / f'{int(position):04d}.json.gz'


def load_graph(position, root=GRAPH_ROOT):
    path = graph_path(position, root)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_suffix('.sha256').read_text().strip():
        raise ValueError(f'Graph checksum mismatch: {path}')
    graph = json.loads(gzip.decompress(raw))
    if graph['position'] != int(position) or graph['schema'] != SCHEMA:
        raise ValueError(f'Graph identity mismatch: {path}')
    return graph


def _chain(node):
    """Preserve the receiver. Never resolve an unknown attribute by suffix."""
    attrs = []
    while isinstance(node, ast.Attribute):
        attrs.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return '.'.join([node.id, *reversed(attrs)])
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == 'super' and not node.args and not node.keywords):
        return '.'.join(['super()', *reversed(attrs)])
    return ''


def _short(text, n):
    return ' '.join((text or '')[:n * 2].split())[:n]


def parse_source(raw):
    """Extract local syntax facts, keyed only by source bytes and parser version."""
    text = raw.decode('utf-8-sig')
    result = {'symbols': [], 'classes': {}, 'imports': [], 'calls': [],
              'shadow': {}, 'error': None, 'comments': '', 'doc': ''}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError) as error:
        result['error'] = type(error).__name__
        return result
    result['doc'] = _short(ast.get_docstring(tree, clean=False), 400)
    lines = text.split('\n')
    comments = []
    for line in lines:
        line = line.lstrip()
        if line.startswith('#') and len(line) > 12 and not line.startswith(('#!', '# coding', '# -*-', '# Copyright')):
            comments.append(line[1:].strip())
            if len(comments) >= 8:
                break
    result['comments'] = _short(' '.join(comments), 512)
    stack = [(tree, '')]
    shadow = defaultdict(set)
    while stack:
        node, scope = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qual = f'{scope}.{node.name}' if scope else node.name
            first = node.body[0]
            # AST column numbers are UTF-8 byte offsets, including a one-line body.
            end = lines[first.lineno - 1].encode()[:first.col_offset].decode()
            signature = _short(' '.join([*lines[node.lineno - 1:first.lineno - 1], end]), 256)
            result['symbols'].append([qual, node.lineno, node.end_lineno, signature,
                                      _short(ast.get_docstring(node, clean=False), 240)])
            if isinstance(node, ast.ClassDef):
                result['classes'][qual] = [_chain(base) for base in node.bases]
            else:
                args = node.args
                shadow[qual].update(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                                      args.vararg, args.kwarg) if a)
            # Defaults, decorators and annotations are not calls made by this body.
            stack.extend((child, qual) for child in reversed(node.body))
            continue
        if isinstance(node, ast.Import):
            for item in node.names:
                result['imports'].append([scope, 0, item.name, '', item.asname or ''])
            continue
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                result['imports'].append([scope, node.level, node.module or '', item.name, item.asname or ''])
            continue
        if isinstance(node, ast.Call):
            result['calls'].append([scope, _chain(node.func), node.lineno])
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                shadow[scope].add(node.id)
            continue
        if isinstance(node, (ast.Constant, ast.Lambda)):
            continue
        stack.extend((child, scope) for child in ast.iter_child_nodes(node))
    result['shadow'] = {k: sorted(v) for k, v in shadow.items()}
    result['symbols'].sort(key=lambda row: (row[1], row[0]))
    return result


def module_name(path):
    parts = path[:-3].split('/')
    if parts[0] in ('src', 'lib') and len(parts) > 1:
        parts = parts[1:]
    if parts[-1] == '__init__':
        parts.pop()
    return '.'.join(parts)


def _absolute(path, module, level, name):
    if not level:
        return name
    package = module.split('.') if path.endswith('/__init__.py') else module.split('.')[:-1]
    if len(package) < level:
        return None
    return '.'.join(package[:len(package) + 1 - level] + ([name] if name else []))


def resolve_snapshot(files):
    """Resolve explicit local definitions, import bindings and unique class chains.

    Ambiguous roots, arbitrary receivers, unknown re-exports and star bindings
    abstain. No path from a different snapshot participates in name resolution.
    """
    modules = {path: module_name(path) for path in files}
    counts = Counter(modules.values())
    paths = {m: p for p, m in modules.items() if m and counts[m] == 1}
    definitions, aliases, shadows = set(), {}, set()
    imports, inherits, calls, local = set(), set(), set(), set()
    detail, stats = [], Counter()
    parents = {}
    for path, facts in files.items():
        duplicate = Counter(row[0] for row in facts['symbols'])
        for qual, n in duplicate.items():
            if n == 1:
                definitions.add((path, qual))
            else:
                stats['ambiguous_definitions'] += 1
        for scope, names in facts['shadow'].items():
            shadows.update((path, scope, name) for name in names)
        for scope, level, name, entity, alias in facts['imports']:
            base = _absolute(path, modules[path], level, name)
            if not base:
                stats['unresolved_import'] += 1
                continue
            fullname = base + '.' + entity if entity and entity != '*' else base
            target = paths.get(fullname) or paths.get(base)
            if target and target != path:
                imports.add((path, target))
            if entity == '*':
                stats['star_import'] += 1
                continue
            key = (path, scope, alias or entity or base.split('.')[0])
            binding = fullname if alias or entity else base.split('.')[0]
            if key in aliases and aliases[key] != binding:
                aliases[key] = None
            else:
                aliases[key] = binding

    @lru_cache(maxsize=100000)
    def absolute(name, depth=0):
        if depth > 6:
            return None
        parts = name.split('.')
        for i in range(len(parts) - 1, 0, -1):
            target = paths.get('.'.join(parts[:i]))
            if not target:
                continue
            tail = '.'.join(parts[i:])
            key = (target, '', parts[i])
            if key in shadows:
                return None
            if (target, tail) in definitions and key not in aliases:
                return target, tail
            prefix = aliases.get(key)
            if prefix:
                return absolute('.'.join([prefix, *parts[i+1:]]), depth + 1)
            return None
        return None

    @lru_cache(maxsize=150000)
    def resolve(path, scope, chain):
        name, _, suffix = chain.partition('.')
        if name in ('self', 'cls', 'super()') and suffix and '.' not in suffix:
            cls = scope.rpartition('.')[0]
            if cls not in files[path]['classes']:
                return None
            owner = (path, cls)
            if name == 'super()':
                owner = parents.get(owner)
            for _ in range(8):
                if owner is None:
                    break
                candidate = (owner[0], owner[1] + '.' + suffix)
                if candidate in definitions:
                    return candidate
                owner = parents.get(owner)
            return None
        while True:
            key = (path, scope, name)
            if key in shadows:
                return None
            qual = scope + '.' + chain if scope else chain
            if key in aliases:
                if not aliases[key] or (path, qual) in definitions:
                    return None
                return absolute(aliases[key] + ('.' + suffix if suffix else ''))
            if (path, qual) in definitions:
                return path, qual
            if not scope:
                return None
            scope = scope.rpartition('.')[0]
            # A method has no implicit class namespace for bare names.
            while scope and scope in files[path]['classes']:
                scope = scope.rpartition('.')[0]

    for path, facts in files.items():
        for child, bases in facts['classes'].items():
            for base in bases:
                target = resolve(path, child.rpartition('.')[0], base) if base else None
                if not target or target[1] not in files[target[0]]['classes']:
                    continue
                if len(bases) == 1:
                    parents[(path, child)] = target
                if target[0] != path:
                    inherits.add((path, target[0]))
                detail.append([path, child, *target])
    resolve.cache_clear()
    for path, facts in files.items():
        for source, chain, line in facts['calls']:
            stats['call_sites'] += 1
            if not chain:
                stats['dynamic_expression'] += 1
                continue
            target = resolve(path, source, chain)
            if not target:
                stats['unresolved_attribute' if '.' in chain else 'unresolved_name'] += 1
                continue
            stats['resolved'] += 1
            edges = local if path == target[0] else calls
            edges.add((path, source or MODULE, *target, line))
    resolve.cache_clear()
    absolute.cache_clear()
    return {'schema': SCHEMA, 'modules': modules,
            'symbols': {p: f['symbols'] for p, f in files.items()},
            'comments': {p: f['comments'] for p, f in files.items()},
            'module_docs': {p: f['doc'] for p, f in files.items()},
            'calls': sorted(calls), 'local_calls': sorted(local),
            'imports': sorted(imports), 'inherits': sorted(inherits),
            'class_bases': sorted(detail),
            'parse_errors': {p: f['error'] for p, f in files.items() if f['error']},
            'resolution_counts': dict(stats)}


def contains(graph):
    """Yield file, containing scope and child name without duplicating each symbol on disk."""
    for path, symbols in graph['symbols'].items():
        for qual, *_ in symbols:
            yield path, qual.rpartition('.')[0] or MODULE, qual
