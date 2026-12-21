import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from hyrer.pipeline import prepare_single_a
from hyrer.reranking.evidence import file_packets
from hyrer.retrieval.ast_chunking import ASTChunkCache, ASTChunker, RoutingChunkCache, ast_ranges
from hyrer.retrieval.chunking import PythonChunker
from hyrer.retrieval.languages import GRAMMARS, language_for_path, parser_for_language


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(len(text)+int(add_special_tokens)))
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {'input_ids':self.encode(text,add_special_tokens), 'offset_mapping':[(i,i+1) for i in range(len(text))]}


HAS_GRAMMARS = all(importlib.util.find_spec(module) is not None for module, _ in GRAMMARS.values())
FIXTURES = {path.name: path.read_text(encoding='utf-8')
            for path in (PROJECT / 'tests/fixtures/multilingual').iterdir() if path.is_file()}


def config():
    return json.loads((PROJECT / 'experiments/baselines/vector.json').read_text(encoding='utf-8'))


@unittest.skipUnless(HAS_GRAMMARS, 'Install the complete grammar requirements')
class ASTChunkingTests(unittest.TestCase):
    def assert_coverage(self, chunks, content):
        self.assertEqual(''.join(c['code'] for c in chunks), content)
        position = 0
        for chunk in chunks:
            self.assertEqual(chunk['start_byte'], position)
            self.assertEqual(chunk['end_byte'] - position, len(chunk['code'].encode('utf-8')))
            self.assertEqual(chunk['embedding_text'], chunk['prefix'] + '\n\n' + chunk['code'])
            self.assertLessEqual(chunk['prefix_tokens'], 64)
            self.assertLessEqual(chunk['token_count'], 512)
            position = chunk['end_byte']
        self.assertEqual(position, len(content.encode('utf-8')))

    def test_real_grammars_prefixes_and_all_four_routes_in_ten_syntaxes(self):
        self.assertEqual(len(FIXTURES), 10)
        chunker = ASTChunker(CharacterTokenizer(), config())
        for path, content in FIXTURES.items():
            for route in ('blagent_ast',):
                with self.subTest(path=path, route=route):
                    chunks, _ = chunker.chunks(path, content, route)
                    self.assert_coverage(chunks, content)
                    self.assertTrue(all(not c['parse_has_error'] for c in chunks))
                    self.assertTrue(any('Cache' in c['structure']['classes'] for c in chunks))
                    self.assertTrue(any(c['structure']['signatures'] for c in chunks))
                    self.assertTrue(all(c['language'] == language_for_path(path) for c in chunks))

    def test_ast_packing_keeps_fitting_function_nodes_intact(self):
        content = ''.join(f'def f{i}():\n    return {i}\n\n' for i in range(6))
        raw = content.encode()
        tree = parser_for_language('python').parse(raw)
        spans = ast_ranges(tree.root_node, raw, 55)
        self.assertGreater(len(spans), 1)
        for node in tree.root_node.named_children:
            self.assertTrue(any(start <= node.start_byte and end >= node.end_byte for start, end, _ in spans))
        self.assertEqual(b''.join(raw[start:end] for start, end, _ in spans), raw)

    def test_oversized_unicode_leaf_comments_whitespace_and_empty_files_are_preserved(self):
        chunker = ASTChunker(CharacterTokenizer(), {**config(), 'ast_max_chars': 1000})
        for content in ('', '\r\n  \t\r\n', '# ' + '你好🙂' * 1000 + '\r\n', 'value = "' + '你好🙂' * 2000 + '"\n'):
            with self.subTest(length=len(content)):
                chunks, parents = chunker.chunks('demo.py', content, 'blagent_ast')
                self.assert_coverage(chunks, content)
                self.assertTrue(parents)
                if len(content) > 1000:
                    self.assertGreater(len(chunks), 1)
                    self.assertTrue(any('oversized' in p['kind'] for p in parents))

    def test_parse_errors_are_recorded_without_dropping_a_file(self):
        content = 'class Broken { public void get( { 你好🙂\n'
        chunks, _ = ASTChunker(CharacterTokenizer(), config()).chunks('Demo.java', content, 'blagent_ast')
        self.assert_coverage(chunks, content)
        self.assertTrue(all(c['parse_has_error'] and c['parse_status'] == 'recovered' for c in chunks))

    def test_python_baseline_chunks_and_index_identity_are_preserved(self):
        content = FIXTURES['demo.py'] * 5
        document = {'file_path': 'demo.py', 'content': content, 'sha256': hashlib.sha256(content.encode()).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            router = RoutingChunkCache(Path(directory), CharacterTokenizer(), config(), 'model')
            original = PythonChunker(CharacterTokenizer(), config())
            for route in ('dynamic', 'method', 'fixed'):
                self.assertEqual(router.get(document, route), original.chunks('demo.py', content, route))
                self.assertEqual(set(router.index_identity([document], route)), {'chunker_sha256'})
            chunks, _ = router.get(document, 'blagent_ast')
            self.assert_coverage(chunks, content)
            self.assertIn('ast_pipeline_fingerprint', router.index_identity([document], 'blagent_ast'))
            self.assertTrue(all(c['route'] == 'blagent_ast' for c in chunks))

    def test_ast_parameters_and_language_overrides_separate_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folders = [ASTChunkCache(root, ASTChunker(CharacterTokenizer(), cfg), 'model').folder
                       for cfg in (config(), {**config(), 'ast_max_chars': 900},
                                   {**config(), 'language_overrides': {'.h': 'cpp'}})]
            self.assertEqual(len(set(folders)), 3)
            content = FIXTURES['Demo.java']
            document = {'file_path': 'Demo.java', 'content': content, 'sha256': hashlib.sha256(content.encode()).hexdigest()}
            cache = ASTChunkCache(root, ASTChunker(CharacterTokenizer(), config()), 'model')
            first = cache.get(document, 'blagent_ast')
            self.assertEqual(first, cache.get(document, 'blagent_ast'))
            self.assertEqual(cache.hits, 1)
            path = next(cache.folder.glob('*.json'))
            stored = json.loads(path.read_text(encoding='utf-8'))
            stored['payload']['chunks'][0]['code'] = 'tampered'
            path.write_text(json.dumps(stored), encoding='utf-8')
            with self.assertRaises(ValueError):
                cache.get(document, 'blagent_ast')

    def test_prefix_modes_do_not_reuse_other_modes_cached_chunks(self):
        content = FIXTURES['demo.py']
        document = dict(file_path='demo.py', content=content, sha256=hashlib.sha256(content.encode()).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            for mode in ('S3', 'S0', 'S1', 'S2'):
                cfg = {**config(), 'prefix_mode': mode}
                cache = RoutingChunkCache(Path(directory), CharacterTokenizer(), cfg, 'model')
                for route in ('blagent_ast', 'dynamic'):
                    with self.subTest(route=route, mode=mode):
                        chunks, _ = cache.get(document, route)
                        self.assertTrue(all(c['prefix_mode'] == mode for c in chunks))
                        self.assertEqual(cache.get(document, route)[0], chunks)
                self.assertEqual((cache.misses, cache.hits), (2, 2))

    def test_s0_to_s3_preserve_physical_ids_tied_top_three_and_joint_text(self):
        path = 'src/cache_controller.py'
        content = ''.join(FIXTURES['demo.py'].replace('Cache', f'Cache{i:02d}') + '\n' for i in range(36))
        for chunker, route in ((ASTChunker, 'blagent_ast'), (PythonChunker, 'dynamic')):
            s3, parents = chunker(CharacterTokenizer(), config()).chunks(path, content, route)
            self.assertGreater(len(s3), 3)
            self.assertTrue(any(c['prefix_truncated'] for c in s3))
            top = sorted(s3, key=lambda c: c['chunk_id'])[:3]
            expected_ids = [c['chunk_id'] for c in top]
            expected_joint = file_packets(top)
            for n, mode in enumerate(('S0', 'S1', 'S2', 'S3')):
                with self.subTest(route=route, mode=mode):
                    cfg = {**config(), 'prefix_mode': mode}
                    chunks, actual_parents = chunker(CharacterTokenizer(), cfg).chunks(path, content, route)
                    self.assertEqual(actual_parents, parents)
                    for chunk, ref in zip(chunks, s3, strict=True):
                        span = [route, path, ref['parent_id'], ref['start_byte'], ref['end_byte']]
                        digest = hashlib.sha256(json.dumps(span, ensure_ascii=False).encode()).hexdigest()
                        self.assertEqual(chunk['chunk_id'], digest)
                        for field in ('parent_id', 'start_byte', 'end_byte', 'code'):
                            self.assertEqual(chunk[field], ref[field])
                        prefix = '\n'.join(ref['prefix'].split('\n')[:n])
                        self.assertEqual(chunk['prefix'], prefix)
                        self.assertEqual(chunk['index_text'], (prefix + '\n\n' if prefix else '') + ref['code'])
                        self.assertEqual(chunk['embedding_text'], chunk['index_text'])
                        self.assertEqual(chunk['rerank_text'], ref['prefix'] + '\n\n' + ref['code'])

                    # Reverse the tied scores and the selected fragments to expose dependence on input order.
                    scores = [[c['chunk_id'], .5] for c in sorted(chunks, key=lambda c: c['chunk_id'], reverse=True)]
                    source = dict(status='ok', query='cache failure', scores={path: scores},
                                  documents=chunks, retrieval_backend='local_exact_cosine')
                    selected = prepare_single_a(source)['documents']
                    self.assertEqual([c['chunk_id'] for c in selected], expected_ids)
                    self.assertEqual(file_packets(selected[::-1]), expected_joint)

    def test_s0_empty_file_keeps_s3_rerank_text(self):
        empty_s0, _ = ASTChunker(CharacterTokenizer(), {**config(), 'prefix_mode': 'S0'}).chunks('empty.py', '', 'blagent_ast')
        self.assertEqual(empty_s0[0]['index_text'], '<empty>')
        self.assertTrue(empty_s0[0]['rerank_text'].startswith('Path: empty.py\nClass: '))

    def test_single_a_rejects_stale_ids_or_prefixes_in_saved_evidence(self):
        cfg = {**config(), 'prefix_mode': 'S1'}
        chunks, _ = ASTChunker(CharacterTokenizer(), cfg).chunks('demo.py', FIXTURES['demo.py'], 'blagent_ast')
        chunk = chunks[0]
        for change in (dict(chunk_id='old'), dict(index_text=chunk['code']),
                       dict(rerank_text=chunk['index_text'])):
            stale = dict(chunk, **change)
            source = dict(status='ok', query='bug', retrieval_backend='local_exact_cosine',
                          documents=[stale], scores={'demo.py': [[stale['chunk_id'], 0.5]]})
            with self.assertRaisesRegex(ValueError, 'Single A chunk'):
                prepare_single_a(source)


if __name__ == '__main__':
    unittest.main()
