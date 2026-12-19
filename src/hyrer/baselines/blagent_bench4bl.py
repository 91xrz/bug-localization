"""BLAgent's frozen SAS/EAR pipeline with explicit Bench4BL Java tools.

The author checkout and historical Python adapter remain unchanged. Java
signatures and evidence pruning use Tree-sitter. Active prompts use Java
examples; retrieval, decision flow, budgets and recovery use the prior adapter.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from hyrer.baselines import blagent
from hyrer.retrieval.bm25 import collect_files, prepare_report, validate_config
from hyrer.retrieval.embeddings import digest
from hyrer.retrieval.languages import parser_for_language
from hyrer.data.snapshot import get_snapshot, sha256_file

JAVA_PROTOCOL = 'blagent_bench4bl_java_treesitter_v1'
JAVA_PROMPT_PROTOCOL = 'blagent_java_active_prompts_v1'
TYPE_NODES = {'class_declaration', 'interface_declaration', 'enum_declaration',
              'record_declaration', 'annotation_type_declaration'}
METHOD_NODES = {'method_declaration', 'constructor_declaration',
                'compact_constructor_declaration', 'annotation_type_element_declaration'}


class JavaSourceIntegrityError(RuntimeError):
    """Stop the worker; source/tool failures are not model failure outcomes."""


def java_prompt_bindings(modules):
    """Adapt only the four prompts actually used by the frozen SAS/EAR flow."""
    examples = {
        'STRUCTURAL_SYSTEM_PROMPT': (
            'Bug:\nCalling `new SettingsPrinter(null).toString()` throws '
            '`NullPointerException` at `SettingsPrinter.java:42` when formatting an unset value.\n\n'
            'Augmented:\nIn `SettingsPrinter.toString`, formatting an unset value causes '
            '`NullPointerException`. The likely error is a null-unsafe comparison such as '
            '`current.equals(defaultValue)`. Suspected faulty logic is in '
            '`com/example/config/SettingsPrinter.java`.\n'),
        'BEHAVIORAL_SYSTEM_PROMPT': (
            'Bug:\nA Java service hangs during shutdown after creating an `ExecutorService` '
            'and submitting a long-running task. Expected exit after the shutdown timeout, '
            'but the process stays alive.\n\n'
            'Augmented:\nA Java service hangs during shutdown while a background task is still '
            'running. Expected termination after the configured timeout, but the process remains '
            'alive. The issue likely involves the service shutdown path and '
            '`java.util.concurrent.ExecutorService` task termination.\n'),
    }
    bindings = []
    for name, example in examples.items():
        original = getattr(modules['queries'], name)
        instructions, separator, _ = original.partition('Example:\n')
        output_at = original.rfind('Output only the rewritten query text.')
        if not separator or output_at < 0:
            raise JavaSourceIntegrityError('Author query prompt structure changed')
        adapted = instructions.replace('Python', 'Java').replace('python', 'java')
        adapted = adapted.replace('`__init__`, `from_pretrained`, `__repr__`', '`parse`, `readValue`, `toString`')
        adapted = adapted.replace('`sklearn.linear_model`', '`com.example.config`')
        adapted = adapted.replace('`torch.nn.functional`', '`java.util.concurrent`')
        adapted = adapted.replace('`sklearn/utils/validation.py`', '`com/example/config/SettingsPrinter.java`')
        adapted += 'Example:\n' + example + original[output_at:]
        bindings.append((modules['queries'], name, original, adapted))
    for name in ('RANKER_AGENT_PROMPT', 'EVIDENCE_ANCHORED_RERANKER_PROMPT'):
        original = getattr(modules['prompts'], name)
        adapted = original.replace('.py', '.java').replace('Python', 'Java').replace('python', 'java')
        bindings.append((modules['prompts'], name, original, adapted))
    return bindings


def _parse(source):
    raw = source.encode('utf-8')
    tree = parser_for_language('java').parse(raw)
    if tree.root_node.has_error:
        raise JavaSourceIntegrityError('Java Tree-sitter parse error; refusing a partial skeleton or evidence projection')
    return raw, tree.root_node


def extract_java_signature_tree(source):
    """Return source-derived type/method signatures, never method bodies."""
    raw, root = _parse(source)
    lines = []

    def visit(node, depth):
        if node.type in TYPE_NODES | METHOD_NODES:
            body = node.child_by_field_name('body')
            stop = body.start_byte if body is not None else node.end_byte
            signature = raw[node.start_byte:stop].decode('utf-8').strip()
            lines.append('  ' * depth + signature + (' {' if body is not None else ''))
            if node.type in METHOD_NODES:
                if body is not None:
                    lines[-1] += ' /* ... */ }'
                return
            for child in node.named_children:
                if child != body:
                    continue
                for member in child.named_children:
                    visit(member, depth + 1)
            if body is not None:
                lines.append('  ' * depth + '}')
            return
        # Only declaration containers can expose members at the current scope.
        # In particular, an anonymous class in a field initializer or enum
        # constant must not have its methods relabeled as enclosing-type methods.
        if node.type in {'program', 'enum_body_declarations'}:
            for child in node.named_children:
                visit(child, depth)

    visit(root, 0)
    # package-info.java may have no types. Its declarations remain real source.
    if not lines:
        lines = [raw[n.start_byte:n.end_byte].decode('utf-8') for n in root.named_children
                 if n.type in {'package_declaration', 'import_declaration'}]
    return '\n'.join(lines) + ('\n' if lines else '')


class JavaCodePruner:
    """Keep full methods overlapping evidence; collapse other method bodies.

    Imports, type headers, fields, comments, and anchor bytes are preserved.
    Anchors use the same first exact match convention as the Python author
    pruner, but a missing anchor is an explicit failure, never silent removal.
    """
    def __init__(self, source, chunks):
        self.raw, self.root = _parse(source)
        self.spans = []
        self.anchors = []
        for chunk in chunks:
            anchor = chunk.split('[CODE]', 1)[-1].strip().encode('utf-8')
            if not anchor:
                continue
            start = self.raw.find(anchor)
            if start < 0:
                raise JavaSourceIntegrityError('Java evidence anchor does not occur in the source')
            self.spans.append((start, start + len(anchor)))
            self.anchors.append(anchor)

    def prune(self):
        replacements = []

        def visit(node):
            if node.type in METHOD_NODES:
                body = node.child_by_field_name('body')
                overlaps = any(start < node.end_byte and stop > node.start_byte
                               for start, stop in self.spans)
                if overlaps:
                    return  # Preserve an anchored method, including nested code.
                if body is not None:
                    replacements.append((body.start_byte, body.end_byte, b'{ /* ... */ }'))
                    return
            for child in node.named_children:
                visit(child)

        visit(self.root)
        result = self.raw
        for start, stop, replacement in sorted(replacements, reverse=True):
            result = result[:start] + replacement + result[stop:]
        if any(anchor not in result for anchor in self.anchors):
            raise JavaSourceIntegrityError('Java pruning removed a retrieved evidence anchor')
        return result.decode('utf-8')


@contextmanager
def java_author_modules(project, config):
    modules, hashes = blagent.author_modules(project, config)
    agent = modules['agent']
    original = agent.extract_signature_tree
    bindings = java_prompt_bindings(modules)
    prompt_identity = {'protocol': JAVA_PROMPT_PROTOCOL, 'language': 'java',
        'scope': 'two query prompts and SAS/EAR prompts only; Java examples; author files unchanged',
        'prompts': {name: {'author_sha256': hashlib.sha256(before.encode()).hexdigest(),
                           'effective_sha256': hashlib.sha256(after.encode()).hexdigest()}
                    for _, name, before, after in bindings}}
    try:
        agent.extract_signature_tree = extract_java_signature_tree
        for module, name, _, adapted in bindings:
            setattr(module, name, adapted)
        yield {**modules, 'pruner': SimpleNamespace(CodePruner=JavaCodePruner),
               'java_prompt_identity': prompt_identity}, hashes
    finally:
        agent.extract_signature_tree = original
        for module, name, before, _ in bindings:
            setattr(module, name, before)


def load_selection(project, config):
    """Verify every frozen row without the legacy 5,000-report selector limit."""
    from datasets import load_from_disk
    base = json.loads((project / config['base_config']).read_text())
    validate_config(base)
    if (base['dataset'] != 'bench4bl_formatted' or base['split'] != 'test'
            or base['source_provider'] != 'bench4bl_release'
            or base['query_fields'] != ['title', 'body'] or base['extensions'] != ['.java']
            or base['top_k'] != 10 or config['java_protocol'] != JAVA_PROTOCOL):
        raise ValueError('Require the explicit Bench4BL release/Java/title+body/@10 protocol')
    selection = json.loads((project / config['selection_manifest']).read_text())
    dataset_path = project / 'datasets' / base['dataset']
    data = load_from_disk(str(dataset_path))[base['split']]
    if sha256_file(dataset_path / base['split'] / 'dataset_info.json') != selection['dataset_metadata_sha256']:
        raise ValueError('Bench4BL dataset metadata changed')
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
            raise ValueError('Frozen Bench4BL report/query/label identity changed')
        actual.append(expected)
        selected.append({'dataset_row': entry['dataset_row'], 'report': row})
    if not actual or digest(actual) != selection['selection_sha256']:
        raise ValueError('Bench4BL selection checksum mismatch')
    if config.get('require_full_dataset') and (len(actual) != len(data)
            or seen != set(range(len(data))) or len(data) != 9459):
        raise ValueError('Full Bench4BL run must contain every one of the 9,459 reports')
    return base, selected, selection


@lru_cache(maxsize=1)
def source_documents(project, repository, commit, serialized_base):
    """Reuse an already-verified release within one worker, without changing it."""
    base = json.loads(serialized_base)
    source, manifest = get_snapshot(project, repository, commit,
        source_provider='bench4bl_release', source_dataset=base['dataset'])
    documents, skipped = collect_files(source, manifest, base)
    return documents, skipped, digest(manifest)


def case_inputs(project, row, base):
    _, gold, query = prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
    documents, skipped, source_hash = source_documents(project, row['repo_name'], row['before_fix_sha'],
                                                        json.dumps(base, sort_keys=True))
    inputs = {'query': query,
              'candidate_files': [{'file_path': d['file_path'], 'sha256': d['sha256']} for d in documents],
              'source_commit': row['before_fix_sha'], 'source_inventory_sha256': source_hash,
              'source_semantics': 'author release commit; not a per-bug pre-fix commit',
              'java_protocol': JAVA_PROTOCOL}
    return gold, query, documents, skipped, inputs
