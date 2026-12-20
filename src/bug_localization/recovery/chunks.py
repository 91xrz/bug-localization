"""Build Agentless's unmodified per-file chunks once per (path, source SHA) on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from itertools import batched
import json
from pathlib import Path
import sqlite3
import sys
import zlib

from .common import ROOT, RUNS, digest, originals, read, require, sealed, sha256_file

sys.path.insert(0, str(ROOT / '.runtime/agentless-deps'))
from .. import agentless_core, agentless_ghrb


@lru_cache(maxsize=2)
def author(java):
    checkout = ROOT / '.runtime/external-baselines/agentless-code'
    return (agentless_ghrb.JavaAuthorCode if java else agentless_core.AuthorCode)(checkout)


def file_key(item):
    return digest([item['file_path'], item['sha256']])


def inventory(job):
    java = job == 'ghrb-agentless'
    run = ROOT / 'results' / RUNS[job]
    sources = {}
    for row, old in originals(job):
        if old['status'] != 'failed':
            continue
        case = run / 'cases' / f'{row["position"]:04d}'
        inputs = read(case / 'inputs.json')
        require(inputs['source_commit'] == row['before_fix_sha'], 'Wrong source commit')
        base = ROOT / ('datasets/GHRB_sources' if java else 'repos') / row['repository'] / row['before_fix_sha']
        snapshot = read(base / 'snapshot.json')
        require(snapshot['commit'] == row['before_fix_sha'] and snapshot['repository'] == row['repository'],
                'Wrong snapshot')
        for item in inputs['candidate_files']:
            name = item['file_path']
            require(snapshot['files'][name] == item['sha256'] and not Path(name).is_absolute()
                    and '..' not in Path(name).parts, 'Candidate file identity differs')
            sources.setdefault(file_key(item), (base / 'source', item))
    return sources


def build(batch):
    docs = []
    for key, (base, item) in batch:
        raw = (base / item['file_path']).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == item['sha256'], 'Source file changed')
        java = item['file_path'].endswith('.java')
        content = raw.decode('utf-8', 'replace') if java else raw.decode('utf-8-sig')
        docs.append(dict(item, content=content))
    # One file can appear with several different contents within a batch.
    # Group by occurrence to preserve the upstream unique-path invariant.
    groups = []
    for d in docs:
        for group in groups:
            if d['file_path'] not in group:
                break
        else:
            group = {}
            groups.append(group)
        group[d['file_path']] = d
    for group in groups:
        if java:
            nodes, _ = agentless_ghrb.build_java_chunks(group.values(), author(True))
        else:
            nodes = agentless_core.build_chunks(group.values(), author=author(False))
        for d in group.values():
            d['texts'] = []
        for node in nodes:
            group[node['file_path']]['texts'].append(node['text'])
    values = []
    for d in docs:
        texts = d['texts']
        values.append((file_key(d), digest(texts), zlib.compress(json.dumps(texts).encode(), 2)))
    return values


def fetch(database, item):
    row = database.execute('SELECT checksum, payload FROM chunks WHERE key=?', (file_key(item),)).fetchone()
    require(row is not None, 'Run the Agentless chunk preparation first')
    texts = json.loads(zlib.decompress(row[1]))
    require(digest(texts) == row[0], 'Cached chunks changed')
    path = item['file_path']
    for index, text in enumerate(texts):
        yield dict(file_path=path, text=text, chunk_id=hashlib.sha256(
            (path + '\0' + str(index) + '\0' + text).encode()).hexdigest())


def prepare(job, output, workers):
    folder = output / 'chunks' / job
    folder.mkdir(exist_ok=True, parents=True)
    sources = inventory(job)
    paths = [Path(__file__), Path(agentless_core.__file__), Path(agentless_ghrb.__file__)]
    sealed(folder / 'manifest.json', dict(files=len(sources), keys_sha256=digest(sorted(sources)),
           implementation={p.name: sha256_file(p) for p in paths}, author=author(job.startswith('ghrb')).provenance))
    with sqlite3.connect(folder / 'chunks.sqlite3') as db:
        db.execute('CREATE TABLE IF NOT EXISTS chunks (key TEXT PRIMARY KEY, checksum TEXT, payload BLOB)')
        for key, in db.execute('SELECT key FROM chunks'):
            del sources[key]
        print(job, len(sources), 'new files', flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, values in enumerate(pool.map(build, batched(sources.items(), 64)), 1):
                db.executemany('INSERT INTO chunks VALUES (?, ?, ?)', values)
                if i % 16 == 0:
                    db.commit()
                    print(job, i * 64, '/', len(sources), flush=True)
    print(job, 'complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    for job in ('swe-agentless', 'ghrb-agentless'):
        prepare(job, args.output.resolve(), args.workers)
