"""Historical audit accepts irrelevant GenLoc changes without weakening hashes."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.agentless_audit_implementation import validate_implementation


SHARED = '''"""Shared inference helper."""
import json
import urllib.request


def request_json(endpoint, path, payload=None, timeout=600):
    return json.loads(endpoint + path)


class LocalToolGenerator:
    def complete(self):
        return 'original GenLoc behavior'
'''


class AgentlessImplementationAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name)
        self.folder = self.project / 'run'
        self.current = self.project / 'src/bug_localization'
        self.frozen = self.folder / 'implementation'
        self.current.mkdir(parents=True)
        self.frozen.mkdir(parents=True)
        self.expected = {}
        for name, content in {'agentless_core.py': 'def combine():\n    return 3\n',
                              'genloc_runtime.py': SHARED}.items():
            for root in (self.current, self.frozen):
                (root / name).write_text(content)
            self.expected[name] = hashlib.sha256(content.encode()).hexdigest()

    def tearDown(self):
        self.temporary.cleanup()

    def validate(self):
        return validate_implementation(self.project, self.folder, self.expected)

    def change_current_shared(self, content):
        (self.current / 'genloc_runtime.py').write_text(content)

    def test_unchanged_run_has_no_compatibility_exception(self):
        proof = self.validate()
        self.assertEqual(proof['status'], 'verified')
        self.assertEqual(proof['snapshot_sha256'], self.expected)
        self.assertEqual(proof['current_sha256'], self.expected)
        self.assertEqual(proof['current_differences'], {})
        self.assertIsNone(proof['genloc_compatibility'])

    def test_genloc_class_changes_preserve_historical_identity(self):
        content = SHARED.replace('original GenLoc behavior', 'recoverable GenLoc errors')
        content += '\n\nclass SampleFailure(ValueError):\n    pass\n'
        self.change_current_shared(content)
        proof = self.validate()
        difference = proof['current_differences']['genloc_runtime.py']
        self.assertEqual(difference['run_sha256'], self.expected['genloc_runtime.py'])
        self.assertEqual(difference['current_sha256'], hashlib.sha256(content.encode()).hexdigest())
        self.assertEqual(proof['snapshot_sha256'], self.expected)
        self.assertIsNotNone(proof['genloc_compatibility']['request_json_ast_sha256'])

    def test_changed_historical_snapshot_is_rejected_even_if_current_is_original(self):
        (self.frozen / 'genloc_runtime.py').write_text(SHARED + '\n# modified archive\n')
        with self.assertRaisesRegex(ValueError, 'Frozen implementation checksum differs'):
            self.validate()

    def test_changed_current_reconstruction_module_is_rejected(self):
        (self.current / 'agentless_core.py').write_text('def combine():\n    return 4\n')
        with self.assertRaisesRegex(ValueError, 'Runtime implementation changed: agentless_core.py'):
            self.validate()

    def test_changed_shared_request_function_is_rejected(self):
        self.change_current_shared(SHARED.replace('endpoint + path', 'path + endpoint'))
        with self.assertRaisesRegex(ValueError, 'Shared request_json implementation changed'):
            self.validate()

    def test_changed_shared_import_is_rejected(self):
        self.change_current_shared(SHARED.replace('import json', 'import json as replacement'))
        with self.assertRaisesRegex(ValueError, 'Shared GenLoc imports changed'):
            self.validate()

    def test_added_global_statement_is_rejected(self):
        self.change_current_shared(SHARED + '\nrequest_json = lambda *args: None\n')
        with self.assertRaisesRegex(ValueError, 'module code changed outside allowed classes'):
            self.validate()

    def test_missing_shared_function_is_rejected(self):
        self.change_current_shared(SHARED.replace('def request_json(', 'def replacement('))
        with self.assertRaisesRegex(ValueError, 'Expected one shared request_json'):
            self.validate()

    def test_missing_snapshot_module_is_rejected(self):
        (self.frozen / 'genloc_runtime.py').unlink()
        with self.assertRaisesRegex(ValueError, 'Frozen implementation module set differs'):
            self.validate()

    def test_extra_snapshot_module_is_rejected(self):
        (self.frozen / 'extra.py').write_text('pass\n')
        with self.assertRaisesRegex(ValueError, 'Frozen implementation module set differs'):
            self.validate()

    def test_snapshot_symlink_outside_archive_is_rejected(self):
        target = self.frozen / 'genloc_runtime.py'
        target.unlink()
        target.symlink_to(self.current / 'genloc_runtime.py')
        with self.assertRaisesRegex(ValueError, 'escapes snapshot'):
            self.validate()


if __name__ == '__main__':
    unittest.main()
