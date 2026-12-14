import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.utils import digest


class DigestTests(unittest.TestCase):
    def test_frozen_ascii_identity_and_key_order(self):
        expected = 'd8497d9d82770a70729261095aa98f7ef5154d7af499f8037b6ca250296785a6'
        self.assertEqual(digest({'b': 2, 'a': 1}), expected)
        self.assertEqual(digest({'a': 1, 'b': 2}), expected)

    def test_frozen_unicode_identity_preserves_ascii_escaping(self):
        value = {'报告': '修复🙂', 'paths': ['src/中文.py'], 'empty': None}
        self.assertEqual(digest(value), 'f16593031ce4ffd48c307eea7f53b57872b990f6a1c620ddafaacb0ffbaaa62f')

    def test_nested_changes_and_sequence_order_change_identity(self):
        value = {'files': ['a.py', 'b.py'], 'options': {'limit': 10}}
        self.assertNotEqual(digest(value), digest({**value, 'files': ['b.py', 'a.py']}))
        self.assertNotEqual(digest(value), digest({**value, 'options': {'limit': 5}}))


if __name__ == '__main__':
    unittest.main()
