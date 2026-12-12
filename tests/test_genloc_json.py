"""Regression coverage for lossless persistence of GenLoc model JSON."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / p) for p in
               ('.runtime/genloc-deps', '.runtime/rrl-deps', '.runtime/igsil-deps', 'src')]
from bug_localization.genloc import write_json
from bug_localization.batch import write_json as original_write_json
from bug_localization.genloc_tools import normalize_ranking


class GenLocJSONTests(unittest.TestCase):
    def test_valid_unicode_bytes_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            value = {'text': '中文😄', 'literal': r'\uD83D', 'nested': [1, None, True]}
            original_write_json(folder / 'old.json', value)
            write_json(folder / 'new.json', value)
            self.assertEqual((folder / 'new.json').read_bytes(), (folder / 'old.json').read_bytes())

    def test_lone_surrogates_roundtrip_as_escapes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'audit.json'
            value = {'high': '\ud83d', 'low': '\ude04', 'literal': r'\ud83d', 'unicode': '中文😄'}
            write_json(path, value)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), value)
            self.assertFalse(path.with_suffix('.json.tmp').exists())

    def test_model_normalization_surrogate_does_not_lose_ranking(self):
        files = [{'filepath': 'src/_pytest/terminal.py', 'filename': 'terminal.py', 'methods': []}]
        raw = json.dumps({'analysis_of_the_bug_report': 'Source literal \ud83d',
                          'ranked_list': [{'file': 'src/_pytest/terminal.py',
                                           'justification': 'Handles \ud83d in source'}]})
        ranking, normalization = normalize_ranking(raw, files)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'normalization.json'
            write_json(path, normalization)
            self.assertEqual(json.loads(path.read_text()), normalization)
            self.assertEqual(ranking, ['src/_pytest/terminal.py'])


if __name__ == '__main__':
    unittest.main()
