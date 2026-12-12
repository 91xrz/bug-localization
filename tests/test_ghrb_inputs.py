import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bug_localization.ghrb_inputs import collect_files, get_snapshot


class GHRBInputsTests(unittest.TestCase):
    def test_invalid_utf8_keeps_candidate_but_source_tampering_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            repository, commit = 'owner/example', 'a' * 40
            root = project / 'datasets/GHRB_sources'
            folder = root / repository / commit
            source = folder / 'source'
            source.mkdir(parents=True)
            raw = b'class Example { /* \xff */ }'
            (source / 'Example.java').write_bytes(raw)
            (root / 'repository_aliases.json').write_text(json.dumps({repository: repository}))
            manifest = {'repository': repository, 'canonical_repository': repository,
                        'commit': commit, 'source': str(source),
                        'archive_sha256': 'b' * 64, 'source_url': 'local-fixture',
                        'files': {'Example.java': hashlib.sha256(raw).hexdigest()}}
            (folder / 'snapshot.json').write_text(json.dumps(manifest))
            verified, data = get_snapshot(project, repository, commit)
            docs, skipped = collect_files(verified, data, {
                'extensions': ['.java'], 'exclude_directories': [], 'max_file_bytes': 1000})
            self.assertEqual(len(docs), 1)
            self.assertEqual(skipped, [])
            self.assertIn('\ufffd', docs[0]['content'])
            self.assertEqual(docs[0]['sha256'], hashlib.sha256(raw).hexdigest())
            (source / 'Example.java').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'contents changed'):
                get_snapshot(project, repository, commit)


if __name__ == '__main__':
    unittest.main()
