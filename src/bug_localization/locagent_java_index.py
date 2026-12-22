"""Verified Java inventories and Tree-sitter declarations for LocAgent on GHRB."""
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

from .recovery.common import ROOT, RUNS, digest, read, reports, require, sealed, sha256_file
from .recovery.inputs import original_query, snapshot, validate_paths
from .rghr import test_role

OUT = ROOT / '.runtime/locagent-ghrb-v1'
TYPES = {'class_declaration', 'interface_declaration', 'enum_declaration', 'record_declaration',
         'annotation_type_declaration'}
METHODS = {'method_declaration', 'constructor_declaration', 'compact_constructor_declaration',
           'annotation_type_element_declaration'}


@lru_cache(maxsize=1)
def syntax():
    from tree_sitter import Language, Parser, Query
    import tree_sitter_java
    lang = Language(tree_sitter_java.language())
    names = TYPES | METHODS | {'import_declaration', 'package_declaration', 'method_invocation',
                               'object_creation_expression', 'formal_parameter', 'variable_declarator'}
    return Parser(lang), Query(lang, '\n'.join(f'({name}) @node' for name in sorted(names)))


def parse_java(code):
    """Capture type, overload, declaration boundaries, imports and calls without compiling a repo."""
    from tree_sitter import QueryCursor
    parser, query = syntax()
    raw = code.encode()
    # Byte offsets avoid the unstable Python point objects of some Tree-sitter builds.
    starts = [0] + [match.end() for match in re.finditer(b'\n', raw)]
    root = parser.parse(raw).root_node
    nodes = QueryCursor(query).captures(root).get('node', [])
    package, imports, items, stack = '', [], [], []
    occurrences = Counter()

    def value(node):
        return raw[node.start_byte:node.end_byte].decode() if node is not None else ''

    def type_name(node):
        return re.split(r'[<\[\s]', value(node), 1)[0].rsplit('.', 1)[-1]

    for node in sorted(nodes, key=lambda n: (n.start_byte, -n.end_byte)):
        kind = node.type
        while stack and node.start_byte >= stack[-1][0]:
            stack.pop()
        current = stack[-1][1] if stack else None
        if kind == 'package_declaration':
            package = re.sub(r'\s+', '', value(node).rsplit('package', 1)[-1].strip(';'))
        elif kind == 'import_declaration':
            imp = re.sub(r'^import\s+(static\s+)?', '', value(node)).strip(';')
            imports.append(re.sub(r'\s+', '', imp))
        elif kind in TYPES | METHODS:
            name = value(node.child_by_field_name('name'))
            if not name:
                continue
            owner = current['id'] if current else ''
            key = owner + '.' + name if owner else name
            occurrences[key] += 1
            ident = key if occurrences[key] == 1 else key + '#' + str(occurrences[key])
            parents = []
            for child in node.named_children:
                if child.type == 'superclass':
                    parents.extend(type_name(n) for n in child.named_children)
                elif child.type in ('super_interfaces', 'extends_interfaces'):
                    parents.extend(type_name(n) for group in child.named_children if group.type == 'type_list'
                                   for n in group.named_children)
            body = node.child_by_field_name('body')
            signature = raw[node.start_byte:body.start_byte if body else node.end_byte].decode().strip()
            item = dict(id=ident, name=name, owner=owner, kind='class' if kind in TYPES else 'function',
                        start=bisect_right(starts, node.start_byte), end=bisect_right(starts, node.end_byte),
                        signature=signature, bases=parents, calls=[], variables={})
            items.append(item)
            stack.append((node.end_byte, item))
        elif current and kind in ('formal_parameter', 'variable_declarator'):
            source = node.parent if kind == 'variable_declarator' else node
            name = value(node.child_by_field_name('name'))
            typ = type_name(source.child_by_field_name('type'))
            if name and typ:
                current['variables'][name] = typ
        elif current and kind == 'method_invocation':
            name = value(node.child_by_field_name('name'))
            obj = node.child_by_field_name('object')
            qualifier = value(obj).split('.')[-1] if obj and obj.type in ('identifier', 'field_access', 'this', 'super') else ''
            if name:
                current['calls'].append([qualifier, name])
        elif current and kind == 'object_creation_expression':
            typ = type_name(node.child_by_field_name('type'))
            if typ:
                current['calls'].append(['new', typ])
    return dict(code=code, package=package, imports=imports, items=items, syntax_error=root.has_error)


def inputs(row):
    path = ROOT / 'results' / RUNS['ghrb-agentless'] / f'cases/{row["position"]:04d}/inputs.json'
    data = read(path)
    require(set(data) == {'query', 'source_commit', 'candidate_files'} and
            data['source_commit'] == row['before_fix_sha'], 'Unexpected inference input')
    query = original_query(row, True, data['query'])
    items = data['candidate_files']
    source, manifest = snapshot(row, True)
    paths = validate_paths(row, True, items)
    require(set(paths) == {p for p in manifest['files'] if p.endswith('.java')},
            'Candidate set differs from the complete pre-fix Java tree')
    return query, source, items


def index_version():
    return dict(parser_sha256=sha256_file(Path(__file__)), tree_sitter=version('tree-sitter'),
                tree_sitter_java=version('tree-sitter-java'), reports_sha256=digest(reports('ghrb')))


def cache_path(folder, key):
    return folder / 'sources' / key[:2] / (key + '.json.gz')


def prepare_report(job):
    folder, row = job
    query, source, items = inputs(row)
    source = source.resolve()
    records = {}
    for item in items:
        path, key = item['file_path'], item['sha256']
        candidate = source / path
        require(not candidate.is_symlink() and candidate.resolve().is_relative_to(source),
                'Invalid source path')
        raw = candidate.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == key, 'Java source checksum mismatch')
        if test_role(path):
            continue
        file = cache_path(folder, key)
        if not file.exists():
            parsed = parse_java(raw.decode('utf-8', 'replace').replace('\r\n', '\n'))
            parsed['source_sha256'] = key
            encoded = json.dumps(parsed, ensure_ascii=False, separators=(',', ':')).encode()
            file.parent.mkdir(exist_ok=True, parents=True)
            temporary = file.with_suffix(f'.{os.getpid()}.tmp')
            temporary.write_bytes(gzip.compress(encoded, compresslevel=2, mtime=0))
            temporary.replace(file)
        records[path] = [key, sha256_file(file)]
    require(len(records) >= 10, 'Insufficient source paths for a ten-file experiment')
    result = dict(report=row, candidates_sha256=digest(items), total_files=len(items), query=query, records=records)
    target = folder / 'reports' / f'{row["position"]:04d}.json'
    sealed(target, result)
    return row['position'], sha256_file(target), len(items), len(records)


def prepare(output=OUT, workers=8):
    folder = output / 'index'
    sealed(folder / 'manifest.json', index_version())
    rows = reports('ghrb')
    checked = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, checksum, total, eligible in pool.map(prepare_report, ((folder, row) for row in rows)):
            checked[str(i)] = checksum
            print(f'GHRB {i:03d} verified {total} files, indexed {eligible}', flush=True)
    require(len(checked) == len(rows) == 134, 'Missing Java inventories')
    sealed(folder / 'complete.json', checked)


def load_report(output, row, checksums):
    folder = output / 'index'
    pos = row['position']
    record = read(folder / 'reports' / f'{pos:04d}.json', checksums[str(pos)])
    require(record['report'] == row, 'Mismatched Java case')
    original_query(row, True, record['query'])
    docs = {}
    for path, (key, checksum) in record['records'].items():
        compressed = cache_path(folder, key).read_bytes()
        require(hashlib.sha256(compressed).hexdigest() == checksum, 'Parsed Java changed')
        data = json.loads(gzip.decompress(compressed))
        require(data['source_sha256'] == key and not test_role(path), 'Source ID or filtering mismatch')
        docs[path] = data
    return record, docs
