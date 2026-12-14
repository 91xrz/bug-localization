from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.rrl_compat import LEGACY_RRL_SHA256, verify_reference_implementation
from bug_localization.snapshot import sha256_file


class RrlCompatibilityTests(unittest.TestCase):
    def test_historical_and_current_sources_are_verified(self):
        source = PROJECT / 'src/bug_localization'
        legacy = {'rrl.py': LEGACY_RRL_SHA256, 'rrl_index.py': sha256_file(source / 'rrl_index.py')}
        verify_reference_implementation(legacy, source)
        current = {name: sha256_file(source / name) for name in ('rrl.py', 'rrl_index.py', 'utils.py')}
        verify_reference_implementation(current, source)
        with self.assertRaisesRegex(ValueError, 'rrl.py'):
            verify_reference_implementation({'rrl.py': '0' * 64}, source)

    def test_compatibility_rejects_further_runner_or_helper_changes(self):
        source = PROJECT / 'src/bug_localization'
        for name, old, new in [('rrl.py', 'max_calls', 'max_steps'),
                               ('utils.py', 'sort_keys=True', 'sort_keys=False')]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                for filename in ('rrl.py', 'utils.py'):
                    shutil.copy2(source / filename, target / filename)
                path = target / name
                path.write_text(path.read_text().replace(old, new))
                with self.assertRaisesRegex(ValueError, 'rrl.py'):
                    verify_reference_implementation({'rrl.py': LEGACY_RRL_SHA256}, target)


if __name__ == '__main__':
    unittest.main()
