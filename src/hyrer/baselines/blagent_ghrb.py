"""GHRB input boundary for the frozen Java BLAgent tools and prompts.

Uses all original labels, body text (already containing the title), and locally
verified unpatched buggy-commit sources. Never applies production/test patches.
"""
from functools import lru_cache
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from types import SimpleNamespace

from hyrer.data.batch import write_json
from hyrer.retrieval.bm25 import prepare_report, validate_config
from hyrer.retrieval.embeddings import digest
from hyrer.data.ghrb_inputs import collect_files, get_snapshot
from hyrer.retrieval.languages import parser_for_language
from hyrer.data.snapshot import sha256_file
from hyrer.baselines import blagent_bench4bl as java_tools
from hyrer.baselines.blagent_bench4bl import (
    JAVA_PROTOCOL, JAVA_PROMPT_PROTOCOL, JavaCodePruner, JavaSourceIntegrityError,
)

GHRB_PROTOCOL = 'blagent_ghrb_buggy_java_v1'
SOURCE_FALLBACK_PROTOCOL = 'ghrb_java_partial_declarations_full_evidence_v1'
_source_context = ContextVar('ghrb_blagent_source_context', default=None)


def parse_with_diagnostics(source):
    raw = source.encode('utf-8')
    parser = parser_for_language('java')
    tree = parser.parse(raw)
    root = tree.root_node
    errors = []

    def visit(node):
        if node.type == 'ERROR' or node.is_missing:
            errors.append({'kind': 'ERROR' if node.type == 'ERROR' else 'missing_' + node.type,
                           'start_byte': node.start_byte, 'end_byte': node.end_byte,
                           'start_line': node.start_point[0] + 1, 'end_line': node.end_point[0] + 1,
                           'start_column': node.start_point[1] + 1, 'end_column': node.end_point[1] + 1})
            return
        for child in node.children:
            if child.has_error or child.is_missing or child.type == 'ERROR':
                visit(child)

    if root.has_error:
        visit(root)
    return raw, root, errors


def record_source_fallback(source, stage, errors):
    context = _source_context.get()
    if context is None:
        return  # Standalone CPU/tool checks have no experiment case directory.
    sources, case, audit = context
    text_hash = hashlib.sha256(source.encode('utf-8')).hexdigest()
    matches = sources.get(text_hash)
    if not matches:
        raise JavaSourceIntegrityError('Fallback source was not in the frozen candidate inventory')
    event = {'stage': stage, 'reason': 'source_contains_java_syntax_errors',
             'candidate_files': matches, 'decoded_text_sha256': text_hash, 'error_ranges': errors,
             'representation': 'partial_declarations' if stage == 'skeleton' else 'full_original_source'}
    audit['events'].append(event)
    audit['fallback_calls'] = len(audit['events'])
    audit['affected_files'] = sorted({item['file_path'] for e in audit['events'] for item in e['candidate_files']})
    audit['affected_file_count'] = len(audit['affected_files'])
    write_json(case / 'java_source_fallbacks.json', audit)


@contextmanager
def source_context(documents, case):
    sources = {}
    for document in documents:
        key = hashlib.sha256(document['content'].encode('utf-8')).hexdigest()
        sources.setdefault(key, []).append({'file_path': document['file_path'], 'source_sha256': document['sha256']})
    audit = {'protocol': SOURCE_FALLBACK_PROTOCOL, 'fallback_calls': 0,
             'affected_file_count': 0, 'affected_files': [], 'events': []}
    write_json(case / 'java_source_fallbacks.json', audit)
    token = _source_context.set((sources, case, audit))
    try:
        yield
    finally:
        _source_context.reset(token)


def audit_source_fallbacks(case, documents):
    audit = json.loads((case / 'java_source_fallbacks.json').read_text())
    by_text = {}
    for document in documents:
        key = hashlib.sha256(document['content'].encode('utf-8')).hexdigest()
        by_text.setdefault(key, []).append(document)
    if audit['protocol'] != SOURCE_FALLBACK_PROTOCOL or audit['fallback_calls'] != len(audit['events']):
        raise JavaSourceIntegrityError('GHRB source-fallback protocol/count changed')
    affected = set()
    for event in audit['events']:
        matches = by_text.get(event['decoded_text_sha256'], [])
        expected = [{'file_path': d['file_path'], 'source_sha256': d['sha256']} for d in matches]
        if not expected or event['candidate_files'] != expected:
            raise JavaSourceIntegrityError('GHRB source-fallback candidate identity changed')
        _, root, errors = parse_with_diagnostics(matches[0]['content'])
        if not root.has_error or errors != event['error_ranges']:
            raise JavaSourceIntegrityError('GHRB source-fallback diagnostic changed')
        stage = event['stage']
        representation = {'skeleton': 'partial_declarations', 'EAR_evidence': 'full_original_source'}.get(stage)
        if (representation is None or event['representation'] != representation
                or event['reason'] != 'source_contains_java_syntax_errors'):
            raise JavaSourceIntegrityError('Unexpected GHRB source-fallback behavior')
        affected.update(d['file_path'] for d in matches)
    if sorted(affected) != audit['affected_files'] or len(affected) != audit['affected_file_count']:
        raise JavaSourceIntegrityError('GHRB source-fallback affected file count changed')
    return audit


def extract_java_signature_tree(source):
    raw, root, errors = parse_with_diagnostics(source)
    if not root.has_error:
        return java_tools.extract_java_signature_tree(source)
    record_source_fallback(source, 'skeleton', errors)
    lines = ['/* Java syntax errors in original source; partial declaration skeleton.']
    lines.extend(f' * {e["kind"]}: lines {e["start_line"]}-{e["end_line"]}, '
                 f'columns {e["start_column"]}-{e["end_column"]}.' for e in errors)
    lines.append(' */')

    def visit(node, depth):
        if node.type in java_tools.TYPE_NODES | java_tools.METHOD_NODES:
            body = node.child_by_field_name('body')
            stop = body.start_byte if body is not None else node.end_byte
            if any(e['start_byte'] < stop and e['end_byte'] >= node.start_byte for e in errors):
                return  # Never invent a declaration from a malformed header.
            signature = raw[node.start_byte:stop].decode('utf-8').strip()
            lines.append('  ' * depth + signature + (' {' if body is not None else ''))
            if node.type in java_tools.METHOD_NODES:
                if body is not None:
                    lines[-1] += ' /* ... */ }'
                return
            if body is not None:
                for member in body.named_children:
                    visit(member, depth + 1)
                lines.append('  ' * depth + '}')
            return
        if node.type in {'program', 'enum_body_declarations'}:
            for child in node.named_children:
                visit(child, depth)

    visit(root, 0)
    return '\n'.join(lines) + '\n'


class GHRBJavaCodePruner:
    """For intentionally invalid fixtures, retain the complete decoded source."""
    def __init__(self, source, chunks):
        self.source, self.chunks = source, chunks

    def prune(self):
        _, root, errors = parse_with_diagnostics(self.source)
        if not root.has_error:
            return JavaCodePruner(self.source, self.chunks).prune()
        for chunk in self.chunks:
            anchor = chunk.split('[CODE]', 1)[-1].strip()
            if anchor and anchor not in self.source:
                raise JavaSourceIntegrityError('Java evidence anchor does not occur in the source')
        record_source_fallback(self.source, 'EAR_evidence', errors)
        return self.source


@contextmanager
def java_author_modules(project, config):
    with java_tools.java_author_modules(project, config) as (modules, hashes):
        agent = modules['agent']
        original = agent.extract_signature_tree
        agent.extract_signature_tree = extract_java_signature_tree
        try:
            yield {**modules, 'pruner': SimpleNamespace(CodePruner=GHRBJavaCodePruner)}, hashes
        finally:
            agent.extract_signature_tree = original


def load_selection(project, config):
    """Verify every frozen row without the legacy 5,000-report selector limit."""
    from datasets import load_from_disk
    base = json.loads((project / config['base_config']).read_text())
    validate_config(base)
    if (base['dataset'] != 'ghrb_formatted' or base['split'] != 'test'
            or base.get('source_provider') is not None
            or base['query_fields'] != ['body'] or base['extensions'] != ['.java']
            or base['top_k'] != 10 or config['java_protocol'] != JAVA_PROTOCOL
            or config['dataset_protocol'] != GHRB_PROTOCOL):
        raise ValueError('Require the explicit GHRB unpatched buggy-commit/Java/body-only/@10 protocol')
    selection = json.loads((project / config['selection_manifest']).read_text())
    dataset_path = project / 'datasets' / base['dataset']
    data = load_from_disk(str(dataset_path))[base['split']]
    if sha256_file(dataset_path / base['split'] / 'dataset_info.json') != selection['dataset_metadata_sha256']:
        raise ValueError('GHRB dataset metadata changed')
    actual, selected, seen = [], [], set()
    for position, entry in enumerate(selection['samples'], 1):
        if entry['position'] != position or entry['dataset_row'] in seen:
            raise ValueError('Duplicate row or nonsequential frozen selection')
        seen.add(entry['dataset_row'])
        row = data[entry['dataset_row']]
        expected = {'position': position, 'dataset_row': entry['dataset_row'],
                    'repository': row['repo_name'], 'issue_id': row['issue_id'],
                    'before_fix_sha': row['before_fix_sha'],
                    'query_sha256': hashlib.sha256(json.dumps(
                        {field: row.get(field) for field in base['query_fields']}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()}
        if expected != entry:
            raise ValueError('Frozen GHRB report/query/label identity changed')
        actual.append(expected)
        selected.append({'dataset_row': entry['dataset_row'], 'report': row})
    if not actual or digest(actual) != selection['selection_sha256']:
        raise ValueError('GHRB selection checksum mismatch')
    if config.get('require_full_dataset') and (len(actual) != len(data)
            or seen != set(range(len(data))) or len(data) != 134):
        raise ValueError('Full GHRB run must contain every one of the 134 reports')
    return base, selected, selection


@lru_cache(maxsize=1)
def source_documents(project, repository, commit, serialized_base):
    """Reuse a verified local buggy-commit snapshot within one worker."""
    base = json.loads(serialized_base)
    source, manifest = get_snapshot(project, repository, commit)
    documents, skipped = collect_files(source, manifest, base)
    return documents, skipped, digest(manifest)


def case_inputs(project, row, base):
    _, gold, query = prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
    documents, skipped, source_hash = source_documents(project, row['repo_name'], row['before_fix_sha'],
                                                        json.dumps(base, sort_keys=True))
    inputs = {'query': query, 'gold_files': gold,
              'candidate_files': [{'file_path': d['file_path'], 'sha256': d['sha256']} for d in documents],
              'source_commit': row['before_fix_sha'], 'source_inventory_sha256': source_hash,
              'source_semantics': 'GHRB unpatched buggy_commit; no production or test patch applied',
              'dataset_protocol': GHRB_PROTOCOL,
              'java_source_fallback_protocol': SOURCE_FALLBACK_PROTOCOL,
              'java_protocol': JAVA_PROTOCOL}
    return gold, query, documents, skipped, inputs
