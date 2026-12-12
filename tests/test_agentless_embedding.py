"""Check model substitution boundaries and replayable Agentless retrieval."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.agentless_embedding import (
    AgentlessEmbedding, QUERY_INSTRUCTION, rank_chunks, read_cached_vectors, text_sha256,
)


class WhitespaceTokenizer:
    def __call__(self, texts, **kwargs):
        assert kwargs['truncation'] is False
        return {'input_ids': [list(range(len(text.split()) + 1)) for text in texts]}


class FakeEncoder(AgentlessEmbedding):
    def _load_tokenizer(self):
        self.tokenizer = WhitespaceTokenizer()

    def _infer_batch(self, texts):
        if not hasattr(self, 'inferred'):
            self.inferred = []
        self.inferred.extend(texts)
        output = []
        for text in texts:
            values = np.array([1 + len(text), 1 + text.count('a'), 1 + text.count('b')], dtype=np.float32)
            output.append(values / np.linalg.norm(values))
        return np.stack(output)


class AgentlessEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        self.model = self.project / 'models/fake'
        self.model.mkdir(parents=True)
        (self.model / 'config.json').write_text(json.dumps({'hidden_size': 3, 'max_position_embeddings': 32768}))
        (self.model / 'model.safetensors').write_bytes(b'test-only-fake-model')
        (self.model / 'tokenizer.json').write_text('{}')
        (self.model / 'tokenizer_config.json').write_text('{}')
        self.config = {'model_path': 'models/fake', 'max_tokens': 64, 'embedding_batch_size': 2, 'device': 'cpu'}

    def tearDown(self):
        self.tmp.cleanup()

    def test_query_instruction_document_identity_and_duplicates(self):
        with FakeEncoder(self.project, self.config) as encoder:
            docs = encoder.encode(['a b', 'a b', 'different metadata a b'])
            self.assertEqual(encoder.inferred, ['a b', 'different metadata a b'])
            np.testing.assert_array_equal(docs[0], docs[1])
            vector, audit = encoder.query('a b')
            self.assertEqual(audit['embedding_text'], f'Instruct: {QUERY_INSTRUCTION}\nQuery: a b')
            self.assertNotEqual(audit['text_sha256'], text_sha256('a b'))
            self.assertFalse(audit['truncated'])
            self.assertEqual(audit['original_tokens'], audit['used_tokens'])
            self.assertEqual(encoder.misses, 3)
            self.assertEqual(vector.shape, (3,))

    def test_cache_replay_requires_no_model_or_tokenizer_and_detects_corruption(self):
        with FakeEncoder(self.project, self.config) as encoder:
            original = encoder.encode(['first text', 'second text'])
            directory, identity = encoder.cache_dir, encoder.fingerprint
        # Base implementation cannot load our fake model/tokenizer: all hits
        # must be readable without either loader or any inference.
        with AgentlessEmbedding(self.project, self.config) as encoder:
            np.testing.assert_array_equal(encoder.encode(['first text', 'second text']), original)
            self.assertIsNone(encoder.model)
            self.assertIsNone(encoder.tokenizer)
        keys = [text_sha256('first text'), text_sha256('second text')]
        np.testing.assert_array_equal(read_cached_vectors(directory, keys, expected_identity=identity), original)
        with self.assertRaisesRegex(ValueError, 'frozen embedding identity'):
            read_cached_vectors(directory, keys, expected_identity='other-model')
        db = sqlite3.connect(directory / 'vectors.sqlite3')
        db.execute('UPDATE vectors SET data=? WHERE key=?', (b'broken', keys[0]))
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, 'checksum'):
            read_cached_vectors(directory, keys, expected_identity=identity)

    def test_over_budget_report_is_rejected_before_source_inference(self):
        config = dict(self.config, max_tokens=4)
        with FakeEncoder(self.project, config) as encoder:
            with self.assertRaisesRegex(ValueError, 'no silent truncation'):
                encoder.retrieve('long report', [{'file_path': 'a.py', 'text': 'source'}])
            self.assertFalse(hasattr(encoder, 'inferred'))
            self.assertTrue(encoder.last_audit[0]['over_budget'])
            self.assertTrue((encoder.cache_dir / 'length_errors.jsonl').is_file())

    def test_model_or_query_protocol_change_cannot_reuse_old_cache(self):
        with FakeEncoder(self.project, self.config) as encoder:
            encoder.encode(['a b'])
            old_identity = encoder.fingerprint
        (self.model / 'model.safetensors').write_bytes(b'changed-model')
        with FakeEncoder(self.project, self.config) as encoder:
            self.assertNotEqual(encoder.fingerprint, old_identity)
            encoder.encode(['a b'])
            self.assertEqual(encoder.misses, 1)
            changed_model_identity = encoder.fingerprint
        with FakeEncoder(self.project, dict(self.config, query_instruction='Another instruction')) as encoder:
            self.assertNotEqual(encoder.fingerprint, changed_model_identity)

    def test_top100_cutoff_precedes_file_aggregation_and_ties_are_stable(self):
        chunks = [{'file_path': 'a.py', 'text': str(i), 'chunk_id': str(i)} for i in range(100)]
        chunks.append({'file_path': 'b.py', 'text': 'outside', 'chunk_id': 'outside'})
        files, ranked = rank_chunks(chunks, [1.] * 101)
        self.assertEqual(files, ['a.py'])
        self.assertEqual([r['chunk_index'] for r in ranked], list(range(100)))
        with self.assertRaisesRegex(ValueError, 'cosine'):
            rank_chunks(chunks, [float('nan')] * 101)

    def test_complete_retrieval_is_independently_replayable(self):
        chunks = [
            {'file_path': 'pkg/a.py', 'text': 'Metadata: pkg/a.py aaaaa', 'chunk_id': 'c0'},
            {'file_path': 'pkg/b.py', 'text': 'Metadata: pkg/b.py bbb', 'chunk_id': 'c1'},
            {'file_path': 'pkg/a.py', 'text': 'Metadata: pkg/a.py ab', 'chunk_id': 'c2'},
        ]
        with FakeEncoder(self.project, self.config) as encoder:
            files, audit = encoder.retrieve('a failure', chunks)
            keys = [audit['query']['text_sha256']] + [d['text_sha256'] for d in audit['documents']]
            vectors = read_cached_vectors(encoder.cache_dir, keys, expected_identity=encoder.fingerprint)
            replay_files, replay_ranks = rank_chunks(chunks, vectors[1:] @ vectors[0])
            self.assertEqual(files, replay_files)
            self.assertEqual(audit['ranked_chunks'], replay_ranks)
            self.assertEqual(audit['new_embeddings'], 4)
            _, cached_audit = encoder.retrieve('a failure', chunks)
            self.assertEqual(cached_audit['new_embeddings'], 0)
            self.assertEqual(cached_audit['cache_hits'], 4)
            self.assertTrue(all(d['cache_hit'] for d in cached_audit['documents']))

    def test_empty_index_returns_empty_ranking_without_encoder_or_query_work(self):
        # Base class deliberately has no usable test tokenizer/model assets;
        # empty source retrieval must return before either is loaded.
        with AgentlessEmbedding(self.project, self.config) as encoder:
            files, audit = encoder.retrieve('report', [])
            self.assertEqual(files, [])
            self.assertEqual(audit['status'], 'empty_candidates')
            self.assertIsNone(audit['query'])
            self.assertEqual(audit['documents'], [])
            self.assertEqual(audit['ranked_chunks'], [])
            self.assertEqual(audit['candidate_chunk_count'], 0)
            self.assertEqual(audit['new_embeddings'], 0)
            self.assertEqual(audit['cache_hits'], 0)
            self.assertEqual(audit['embedding_identity'], encoder.fingerprint)
            self.assertIsNone(encoder.tokenizer)
            self.assertIsNone(encoder.model)


if __name__ == '__main__':
    unittest.main()
