"""Reuse the original Agentless vectors privately, extending only overlength queries."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from .common import ROOT, digest, read, require, sealed, sha256_file
from . import chunks
from ..agentless_embedding import AgentlessEmbedding
from ..embeddings import digest as embedding_digest

CONFIG = ROOT / 'configs/experiments/agentless_full_swe_20261209_gpu.json'


def config(output, gpu):
    return dict(read(CONFIG)['embedding'], cache_dir=str(output / 'vectors'), device=f'cuda:{gpu}')


def chunk_db(output, job):
    folder = output / 'chunks' / job
    manifest = read(folder / 'manifest.json')
    for name, checksum in manifest['implementation'].items():
        path = Path(chunks.__file__) if name == 'chunks.py' else ROOT / 'src/bug_localization' / name
        require(sha256_file(path) == checksum, 'Agentless chunk implementation changed')
    db = sqlite3.connect((folder / 'chunks.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)
    keys = [key for key, in db.execute('SELECT key FROM chunks ORDER BY key')]
    require(digest(keys) == manifest['keys_sha256'], 'Incomplete chunk cache')
    return db


def copy_cache(output):
    """SQLite snapshot, so missing vectors never change the historical cache."""
    reference = read(ROOT / 'results/agentless/20261209_gpu_v2/full2294/provenance.json')['identity']['embedding']
    fingerprint = embedding_digest(reference)
    source = ROOT / read(CONFIG)['embedding']['cache_dir'] / fingerprint
    require(read(source / 'identity.json') == reference, 'Original Agentless vector identity changed')
    target = output / 'vectors' / fingerprint
    sealed(target / 'identity.json', reference)
    database = target / 'vectors.sqlite3'
    if database.exists():
        require((target / 'snapshot.json').exists(), 'Existing vector cache without snapshot receipt')
        return
    temp = target / 'snapshot.partial'
    with closing(sqlite3.connect((source / 'vectors.sqlite3').resolve().as_uri() + '?mode=ro', uri=True)) as src, \
            closing(sqlite3.connect(temp)) as dest:
        src.backup(dest)
        require(dest.execute('PRAGMA quick_check').fetchone() == ('ok',), 'Invalid copied cache')
        count, = dest.execute('SELECT count(*) FROM vectors').fetchone()
    sealed(target / 'snapshot.json', dict(initial_rows=count, initial_sha256=sha256_file(temp)))
    temp.replace(database)


class FullQueryEmbedding(AgentlessEmbedding):
    def query(self, body):
        self._load_tokenizer()
        ids = self.tokenizer(self.query_text(body), truncation=False)['input_ids']
        if len(ids) <= self.max_tokens:
            return super().query(body)
        # The model has 32768 native positions. Encode the entire original report
        # in an independent namespace, keeping the document vectors unchanged.
        self.release_model()
        with AgentlessEmbedding(self.project, dict(self.config, max_tokens=32768)) as expanded:
            return expanded.query(body)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    copy_cache(args.output.resolve())
