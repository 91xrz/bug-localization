import tempfile
from pathlib import Path
import unittest

from hyrer.baselines.locagent import is_model_failure, write_json, digest


class LocAgentContractTests(unittest.TestCase):
    def test_infrastructure_errors_cannot_be_scored_as_model_failures(self):
        self.assertTrue(is_model_failure(ValueError('Context overflow: 50000')))
        self.assertTrue(is_model_failure(ValueError('Generation exhausted its output budget or was truncated')))
        self.assertFalse(is_model_failure(OSError('HTTP 500')))
        self.assertFalse(is_model_failure(ValueError('Source snapshot provenance or inventory mismatch')))

    def test_saved_model_output_can_contain_unpaired_surrogates(self):
        import json
        value={'text':'output\ud800'}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'response.json'
            write_json(path,value)
            self.assertEqual(json.loads(path.read_text()),value)
            self.assertEqual(digest(json.loads(path.read_text())),digest(value))
