"""Only new query vectors go to the isolated study cache. Never initialize a writable baseline cache."""
import argparse
import hashlib
import time
import numpy as np

from rghr_prepare import ROOT, REF, OUT, read, sha, save, manifests
from bug_localization.embeddings import LocalEmbedder
from bug_localization.report_hypothesis import parse_hypothesis


def run(split, encoder):
    import torch
    for i, meta in enumerate(read(OUT/f'{split}.json')):
        t = time.monotonic()
        pos = meta['position']
        target = OUT / 'views' / f'{pos:04d}.json'
        gen = REF / 'generation' / target.name
        prior = REF / 'hypothesis_query_vectors' / target.name
        g = read(gen)
        if any(g['sample'][k] != value for k, value in meta.items()):
            raise ValueError('generation identity')
        if g['generation_error']:
            save(target, {'position':pos,'status':'failed','reason':g['generation_error'],'generation_sha256':sha(gen)})
            continue
        q = read(prior)
        h = parse_hypothesis(g['raw'], g['finished'])
        c, f, l = (h[k] for k in ('context','functionality','logic'))
        if (sha(gen) != q['generation_sha256'] or q['query'] != g['query']
                or g['query'] != '\n'.join((c,f,l)) or h != g['hypothesis']
                or q['embedding_identity'] != encoder.identity):
            raise ValueError(f'query identity {pos}')
        if target.exists():
            old = read(target)
            if old['generation_sha256'] != sha(gen) or old['query_sha256'] != sha(prior):
                raise ValueError('query drift')
            continue
        texts = [c,f,l,f+'\n'+l]
        control = i == 0
        if control:
            vector, info = encoder.query(g['query'])
            if not np.array_equal(vector, q['vector']) or info != q['query_info']:
                raise ValueError('Q0 singleton mismatch')
        views = {}
        for name, text in zip(['C','F','L','FL'], texts):
            v, info = encoder.query(text)
            views[name] = {'info':info, 'vector':v.tolist(), 'sha256':hashlib.sha256(v.astype('<f4').tobytes()).hexdigest()}
        save(target, {'position':pos, 'status':'ok','generation_sha256':sha(gen),
              'query_sha256':sha(prior), 'encoder':encoder.fingerprint,
              'views':views, 'verified_control':control,'seconds':time.monotonic()-t,
              'vram_mib':torch.cuda.max_memory_allocated()/2**20})
        if i%20 == 0:
            print(split, i+1, pos, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('splits', nargs='+', choices=['pilot','train','validation'])
    args = parser.parse_args()
    manifests()
    config = read(ROOT / 'configs/retrieval/cache_20261113/swe_0.6B.json')
    model = OUT / config['model_path']
    model.parent.mkdir(parents=True,exist_ok=True)
    if not model.exists():
        model.symlink_to((ROOT/config['model_path']).resolve(),target_is_directory=True)
    encoder = LocalEmbedder(OUT,config | {'gpu_count':1})
    # Views are persisted atomically per report. Keep singleton lookup scratch in RAM.
    import sqlite3
    encoder.close()
    encoder.database = sqlite3.connect(":memory:")
    encoder.database.execute("CREATE TABLE vectors(key TEXT PRIMARY KEY, data BLOB, checksum TEXT)")
    try:
        for split in args.splits:
            run(split,encoder)
    finally:
        encoder.close()
