"""Validate historical Agentless code without restoring shared working files.

The offline audit reconstructs results with current code whose hashes match the
run. GenLoc's online tool generator is never used by that audit. Its shared
module may have changed only in the two GenLoc classes, provided the imports,
request_json function and all other module statements remain identical in AST.
Historical implementation snapshots always retain their full-file hash checks.
"""
import ast
import hashlib
from pathlib import Path
import re

from .snapshot import sha256_file


_GENLOC_MODULE = 'genloc_runtime.py'
_GENLOC_CLASSES = {'LocalToolGenerator', 'SampleFailure'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _ast_hash(nodes):
    tree = ast.Module(body=nodes, type_ignores=[])
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _genloc_signatures(path):
    """Read source as data and fingerprint the code Agentless can depend on."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    functions = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == 'request_json']
    _require(len(functions) == 1, 'Expected one shared request_json function: ' + str(path))
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    remaining = [node for node in tree.body
                 if not (isinstance(node, ast.ClassDef) and node.name in _GENLOC_CLASSES)]
    return {'request_json_ast_sha256': _ast_hash(functions),
            'imports_ast_sha256': _ast_hash(imports),
            'non_genloc_class_code_ast_sha256': _ast_hash(remaining)}


def validate_implementation(project, folder, expected_hashes):
    """Verify every frozen module and return evidence for the current audit.

    All current module hashes must match the run except genloc_runtime.py.
    That exception additionally requires unchanged imports, request_json, and
    module-level code outside the named GenLoc classes. It never relaxes the
    checks on run/implementation or executes source from that directory.
    """
    project, folder = Path(project).resolve(), Path(folder).resolve()
    current_root = project / 'src/bug_localization'
    frozen_root = folder / 'implementation'
    _require(isinstance(expected_hashes, dict) and bool(expected_hashes),
             'Missing frozen implementation identity')
    for name, checksum in expected_hashes.items():
        _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*\.py', name),
                 'Invalid implementation module name: ' + str(name))
        _require(isinstance(checksum, str) and re.fullmatch(r'[0-9a-f]{64}', checksum),
                 'Invalid implementation checksum: ' + name)
    _require(frozen_root.resolve().is_relative_to(folder),
             'Frozen implementation directory escapes run directory')
    _require({path.name for path in frozen_root.glob('*.py')} == set(expected_hashes),
             'Frozen implementation module set differs from run identity')
    frozen_hashes, current_hashes, differences = {}, {}, {}
    compatibility = None
    for name, expected in expected_hashes.items():
        frozen, current = frozen_root / name, current_root / name
        _require(frozen.resolve().is_relative_to(frozen_root.resolve()) and frozen.is_file(),
                 'Frozen implementation missing or escapes snapshot: ' + name)
        _require(current.resolve().is_relative_to(current_root.resolve()) and current.is_file(),
                 'Current implementation missing or escapes source directory: ' + name)
        frozen_hashes[name] = sha256_file(frozen)
        _require(frozen_hashes[name] == expected, 'Frozen implementation checksum differs: ' + name)
        current_hashes[name] = sha256_file(current)
        if current_hashes[name] == expected:
            continue
        _require(name == _GENLOC_MODULE, 'Runtime implementation changed: ' + name)
        historical, active = _genloc_signatures(frozen), _genloc_signatures(current)
        _require(historical['imports_ast_sha256'] == active['imports_ast_sha256'],
                 'Shared GenLoc imports changed')
        _require(historical['request_json_ast_sha256'] == active['request_json_ast_sha256'],
                 'Shared request_json implementation changed')
        _require(historical['non_genloc_class_code_ast_sha256']
                 == active['non_genloc_class_code_ast_sha256'],
                 'Shared GenLoc module code changed outside allowed classes')
        differences[name] = {
            'run_sha256': expected, 'current_sha256': current_hashes[name],
            'reason': 'GenLoc classes may differ; the offline Agentless audit does not import this module',
        }
        compatibility = historical
    return {
        'status': 'verified', 'snapshot_modules': len(frozen_hashes),
        'snapshot_sha256': frozen_hashes, 'current_sha256': current_hashes,
        'current_differences': differences,
        'genloc_compatibility': compatibility,
        'policy': ('All historical snapshots and current reconstruction modules are hash-checked. '
                   'Only named GenLoc classes may differ in genloc_runtime.py, with unchanged '
                   'shared imports, request_json and remaining module code.'),
    }
