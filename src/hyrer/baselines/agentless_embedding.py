"""Local Qwen embeddings for Agentless's author-formatted retrieval chunks.

The caller supplies the exact metadata-aware node text produced by the frozen
Agentless/LlamaIndex representation. This module does not reuse AST64 vectors,
alter document text, or truncate queries. Qwen's instructed query embedding is
an explicit model adaptation; the author's cosine Top-100 chunk retrieval and
first-occurrence file aggregation are retained.
"""

import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import time

from hyrer.retrieval.embeddings import digest
from hyrer.model_files import required_model_files
from hyrer.data.snapshot import sha256_file


QUERY_INSTRUCTION = (
    'Given a bug report, retrieve source code that contains the bug and needs '
    'to be modified to fix it.'
)


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def format_query(body, instruction=QUERY_INSTRUCTION):
    """Pure query formatting for independent source-to-vector replay."""
    if not isinstance(body, str):
        raise TypeError('Agentless query must be text')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Agentless Qwen query instruction is required')
    return 'Instruct: ' + instruction + '\nQuery: ' + body


def _validate_vector(raw, checksum, dimension):
    import numpy as np

    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError('Agentless embedding cache checksum mismatch')
    vector = np.frombuffer(raw, dtype='<f4').copy()
    if (vector.shape != (dimension,) or not np.isfinite(vector).all()
            or abs(float(np.linalg.norm(vector)) - 1.0) > 1e-3):
        raise ValueError('Invalid Agentless cached normalized vector')
    return vector


def read_cached_vectors(cache_dir, keys, *, expected_identity=None):
    """Load checksummed vectors without loading a tokenizer, model, or CUDA.

    An independent auditor should pass the fingerprint frozen in the run
    provenance as ``expected_identity``, then reconstruct every text/key from
    the historical source and original report before calling this function.
    """
    import numpy as np

    cache_dir = Path(cache_dir).resolve()
    identity = json.loads((cache_dir / 'identity.json').read_text())
    fingerprint = digest(identity)
    if cache_dir.name != fingerprint:
        raise ValueError('Agentless cache directory/identity mismatch')
    if expected_identity is not None and fingerprint != expected_identity:
        raise ValueError('Agentless cache differs from frozen embedding identity')
    vectors = []
    database = sqlite3.connect((cache_dir / 'vectors.sqlite3').as_uri() + '?mode=ro', uri=True)
    try:
        for key in keys:
            stored = database.execute(
                'SELECT data, checksum, tokens FROM vectors WHERE key=?', (key,)
            ).fetchone()
            if stored is None:
                raise ValueError('Missing Agentless cached vector: ' + key)
            raw, checksum, tokens = stored
            if not isinstance(tokens, int) or not 0 < tokens <= identity['max_tokens']:
                raise ValueError('Invalid Agentless cached token length')
            vectors.append(_validate_vector(raw, checksum, identity['dimension']))
    finally:
        database.close()
    return np.stack(vectors) if vectors else np.empty((0, identity['dimension']), dtype=np.float32)


def rank_chunks(chunks, scores, limit=100):
    """Apply the author's chunk cutoff *before* ordered unique file mapping."""
    import numpy as np

    scores = np.asarray(scores, dtype=np.float32)
    if scores.shape != (len(chunks),) or not np.isfinite(scores).all():
        raise ValueError('Invalid Agentless cosine score vector')
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError('Agentless retrieval limit must be a positive integer')
    order = sorted(range(len(chunks)), key=lambda i: (-float(scores[i]), i))[:limit]
    files, seen, ranked = [], set(), []
    for rank, i in enumerate(order, 1):
        chunk = chunks[i]
        path = chunk['file_path']
        if not isinstance(path, str) or not path:
            raise ValueError('Agentless chunk has no file path')
        if path not in seen:
            files.append(path)
            seen.add(path)
        ranked.append({
            'rank': rank, 'chunk_index': i,
            'chunk_id': chunk.get('chunk_id'), 'file_path': path,
            'text_sha256': text_sha256(chunk['text']), 'score': float(scores[i]),
        })
    return files, ranked


class AgentlessEmbedding:
    """Lazy local-only encoder with an independent content-addressed cache.

    ``config`` is the embedding subconfiguration. Required model assets are
    hashed before any cache access; device/dtype and runtime versions are part
    of the identity. CPU runs are supported explicitly and never silently
    substituted after a CUDA error.
    """

    def __init__(self, project, config):
        self.project = Path(project).resolve()
        self.config = dict(config)
        model_path = config.get('model_path', 'models/Qwen3-Embedding-0.6B')
        self.path = (self.project / model_path).resolve()
        self.device = str(config.get('device', 'cpu'))
        self.dtype_name = config.get('dtype', 'float32' if self.device == 'cpu' else 'bfloat16')
        if self.dtype_name not in ('float32', 'float16', 'bfloat16'):
            raise ValueError('Agentless embedding dtype must be float32, float16 or bfloat16')
        if self.device != 'cpu' and self.device != 'cuda' and not (
                self.device.startswith('cuda:') and self.device[5:].isdigit()):
            raise ValueError('Agentless embedding device must be cpu or cuda[:index]')
        self.max_tokens = config.get('max_tokens', 8192)
        self.batch_size = config.get('embedding_batch_size', 8)
        self.query_instruction = config.get('query_instruction', QUERY_INSTRUCTION)
        self.retrieval_chunk_limit = config.get('retrieval_chunk_limit', 100)
        for name, value in (('max_tokens', self.max_tokens), ('embedding_batch_size', self.batch_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError('Invalid Agentless embedding ' + name)
        if not isinstance(self.query_instruction, str) or not self.query_instruction.strip():
            raise ValueError('Agentless Qwen query instruction is required')
        if self.retrieval_chunk_limit != 100:
            raise ValueError('Frozen Agentless retrieval uses exactly Top-100 chunks')
        model_config = json.loads((self.path / 'config.json').read_text())
        if self.max_tokens > model_config['max_position_embeddings']:
            raise ValueError('Agentless token budget exceeds local model context')
        self.dimension = model_config['hidden_size']
        hashes = {name: sha256_file(self.path / name) for name in required_model_files(self.path)}
        # Optional tokenizer/config artifacts can affect loading despite not
        # being essential to the shared safetensors discovery function.
        for name in ('special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt'):
            if (self.path / name).is_file():
                hashes[name] = sha256_file(self.path / name)
        self.identity = {
            'method': 'Agentless-local-Qwen-exact-author-node-text-v1',
            'model_path': str(model_path), 'files_sha256': hashes,
            'dimension': self.dimension, 'dtype': self.dtype_name, 'device': self.device,
            'pooling': 'last_nonpadding_token', 'normalization': 'L2 in float32',
            'padding_side': 'left', 'attention': 'sdpa',
            'document_preprocessing': 'exact caller-provided MetadataMode.EMBED text',
            'query_instruction': self.query_instruction,
            'query_template': 'Instruct: {instruction}\nQuery: {query}',
            'max_tokens': self.max_tokens, 'embedding_batch_size': self.batch_size,
            'overflow_policy': 'explicit_error_no_truncation',
            'torch': version('torch'), 'transformers': version('transformers'),
            'tokenizers': version('tokenizers'),
            'implementation_sha256': sha256_file(Path(__file__)),
        }
        self.fingerprint = digest(self.identity)
        self.cache_dir = self.project / config.get('cache_dir', 'cache/agentless_embeddings') / self.fingerprint
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        identity_path = self.cache_dir / 'identity.json'
        try:
            with identity_path.open('x') as handle:
                json.dump(self.identity, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
        except FileExistsError:
            if json.loads(identity_path.read_text()) != self.identity:
                raise ValueError('Existing Agentless cache identity differs')
        self.database = sqlite3.connect(self.cache_dir / 'vectors.sqlite3', timeout=120)
        self.database.execute('PRAGMA journal_mode=WAL')
        self.database.execute('PRAGMA busy_timeout=120000')
        self.database.execute(
            'CREATE TABLE IF NOT EXISTS vectors ('
            'key TEXT PRIMARY KEY, data BLOB NOT NULL, checksum TEXT NOT NULL, '
            'tokens INTEGER NOT NULL)'
        )
        self.database.commit()
        self.tokenizer = self.model = None
        self.hits = self.misses = 0
        self.last_audit = []
        self.closed = False

    def _load_tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.path), local_files_only=True, trust_remote_code=False,
                padding_side='left',
            )
            self.tokenizer.model_max_length = 10**9

    def load_model(self):
        if self.model is None:
            import torch
            from transformers import AutoModel

            if self.device.startswith('cuda') and not torch.cuda.is_available():
                raise ValueError('CUDA unavailable; explicitly configure CPU instead')
            self._load_tokenizer()
            self.model = AutoModel.from_pretrained(
                str(self.path), local_files_only=True, trust_remote_code=False,
                dtype=getattr(torch, self.dtype_name), attn_implementation='sdpa',
            ).to(self.device).eval()

    def _infer_batch(self, texts):
        import torch
        import torch.nn.functional as functional

        self.load_model()
        encoded = self.tokenizer(
            texts, padding=True, truncation=False, add_special_tokens=True,
            return_tensors='pt',
        )
        if encoded['input_ids'].shape[1] > self.max_tokens:
            raise ValueError('Agentless embedding input exceeds token budget; no truncation')
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        if not bool(encoded['attention_mask'][:, -1].all()):
            raise ValueError('Agentless Qwen last-token pooling requires left padding')
        with torch.inference_mode():
            hidden = self.model(**encoded, use_cache=False).last_hidden_state
            output = functional.normalize(hidden[:, -1].float(), p=2, dim=1).cpu().numpy()
        return output

    def encode(self, texts, *, query=False):
        """Embed exact texts, optionally formatting each as a Qwen query."""
        import numpy as np

        if self.closed:
            raise ValueError('Agentless embedding cache is closed')
        texts = list(texts)
        if any(not isinstance(text, str) for text in texts):
            raise TypeError('Agentless embedding inputs must be strings')
        if query:
            texts = [self.query_text(text) for text in texts]
        if not texts:
            self.last_audit = []
            return np.empty((0, self.dimension), dtype=np.float32)
        keys = [text_sha256(text) for text in texts]
        unique = dict(zip(keys, texts))
        vectors, lengths, missing, cached = {}, {}, [], set()
        for key, text in unique.items():
            row = self.database.execute(
                'SELECT data, checksum, tokens FROM vectors WHERE key=?', (key,)
            ).fetchone()
            if row is None:
                missing.append((key, text))
            else:
                raw, checksum, tokens = row
                if not isinstance(tokens, int) or not 0 < tokens <= self.max_tokens:
                    raise ValueError('Invalid Agentless cached token length')
                vectors[key] = _validate_vector(raw, checksum, self.dimension)
                lengths[key] = tokens
                cached.add(key)
                self.hits += 1
        if missing:
            self._load_tokenizer()
            for start in range(0, len(missing), 128):
                items = missing[start:start + 128]
                tokens = self.tokenizer(
                    [text for _, text in items], padding=False, truncation=False,
                    add_special_tokens=True,
                )['input_ids']
                for (key, _), ids in zip(items, tokens):
                    lengths[key] = len(ids)
        self.last_audit = [
            {'text_sha256': key, 'original_tokens': lengths[key], 'used_tokens': lengths[key],
             'max_tokens': self.max_tokens, 'truncated': False, 'cache_hit': key in cached,
             'over_budget': lengths[key] > self.max_tokens}
            for key in keys
        ]
        if any(not 0 < length <= self.max_tokens for length in lengths.values()):
            with (self.cache_dir / 'length_errors.jsonl').open('a') as handle:
                handle.write(json.dumps({'time_unix': time.time(), 'inputs': self.last_audit}) + '\n')
            raise ValueError(
                f'Agentless embedding input exceeds {self.max_tokens} tokens or is empty; '
                'no silent truncation'
            )
        for start in range(0, len(missing), self.batch_size):
            items = missing[start:start + self.batch_size]
            output = self._infer_batch([text for _, text in items])
            if np.asarray(output).shape != (len(items), self.dimension):
                raise ValueError('Agentless embedding model returned an invalid shape')
            for (key, _), vector in zip(items, output):
                raw = np.asarray(vector, dtype='<f4').tobytes()
                checksum = hashlib.sha256(raw).hexdigest()
                _validate_vector(raw, checksum, self.dimension)
                self.database.execute(
                    'INSERT OR IGNORE INTO vectors VALUES (?, ?, ?, ?)',
                    (key, raw, checksum, lengths[key]),
                )
                # A concurrent worker can have committed the same text first.
                # Return the authoritative cached vector so audits replay it.
                stored = self.database.execute(
                    'SELECT data, checksum, tokens FROM vectors WHERE key=?', (key,)
                ).fetchone()
                if stored[2] != lengths[key]:
                    raise ValueError('Concurrent Agentless token-length mismatch')
                vectors[key] = _validate_vector(stored[0], stored[1], self.dimension)
                self.misses += 1
            self.database.commit()
            done = min(start + self.batch_size, len(missing))
            if start == 0 or done % 256 < self.batch_size or done == len(missing):
                print(f'Agentless embeddings: {done}/{len(missing)} new texts; cached={len(cached)}', flush=True)
        return np.stack([vectors[key] for key in keys])

    def query_text(self, body):
        return format_query(body, self.query_instruction)

    def query(self, body):
        text = self.query_text(body)
        vector = self.encode([text])[0]
        audit = dict(self.last_audit[0], embedding_text=text, embedding_identity=self.fingerprint)
        return vector, audit

    def retrieve(self, query, chunks):
        """Return (file ranking, replayable audit) for filtered source chunks."""
        started = time.monotonic()
        chunks = list(chunks)
        if not chunks:
            # The author's empty VectorStoreIndex returns no retrieved nodes.
            # Preserve that completed branch without an unnecessary encoder
            # call; the independent directory-prediction route can still rank
            # files, and two empty routes form a valid zero-hit prediction.
            return [], {
                'status': 'empty_candidates',
                'embedding_identity': self.fingerprint,
                'cache_dir': str(self.cache_dir.resolve()),
                'query': None, 'documents': [], 'candidate_chunk_count': 0,
                'retrieval_chunk_limit': self.retrieval_chunk_limit,
                'ranking_policy': 'cosine_descending_stable_chunk_order_top100_then_unique_files',
                'ranked_chunks': [], 'ranking': [], 'cache_hits': 0,
                'new_embeddings': 0, 'elapsed_seconds': time.monotonic() - started,
            }
        for chunk in chunks:
            if not isinstance(chunk.get('text'), str) or not isinstance(chunk.get('file_path'), str):
                raise ValueError('Agentless chunks require exact text and file_path')
        old_hits, old_misses = self.hits, self.misses
        # Validate/encode the report before paying to embed the whole source.
        query_vector, query_audit = self.query(query)
        documents = self.encode([chunk['text'] for chunk in chunks])
        document_audit = list(self.last_audit)
        scores = documents @ query_vector
        files, ranked = rank_chunks(chunks, scores, self.retrieval_chunk_limit)
        return files, {
            'embedding_identity': self.fingerprint, 'cache_dir': str(self.cache_dir.resolve()),
            'query': query_audit, 'documents': document_audit,
            'candidate_chunk_count': len(chunks),
            'retrieval_chunk_limit': self.retrieval_chunk_limit,
            'ranking_policy': 'cosine_descending_stable_chunk_order_top100_then_unique_files',
            'ranked_chunks': ranked, 'ranking': files,
            'cache_hits': self.hits - old_hits, 'new_embeddings': self.misses - old_misses,
            'elapsed_seconds': time.monotonic() - started,
        }

    def release_model(self):
        """Release model memory while retaining the cache connection."""
        had_model = self.model is not None
        self.model = None
        if had_model:
            gc.collect()
            if self.device.startswith('cuda'):
                import torch
                torch.cuda.empty_cache()

    def close(self):
        if not self.closed:
            self.release_model()
            self.database.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
