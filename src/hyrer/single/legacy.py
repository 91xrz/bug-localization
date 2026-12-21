"""Read-only compatibility check for historical Qwen document vectors, never rankings."""
import sqlite3
import os
from pathlib import Path
from time import time
import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.retrieval.embeddings import digest
from .common import check, save, sha, WORK, receipt

# The original encoder and its new refactoring have identical last-token BF16
# pooling, normalization, tokenizer options and length checks. Never auto-accept edits.
OLD = 'a9daae2c14b9776e37647999d9a883cdc116b6ec1539c76f600b00ddd1b0068c'
CURRENT = 'b1b30dba80474da3d5873a87385720987d3f4ca2484e0ef6bd864eba79d0eec4'
FOLDERS = ('f4d436b7dd6e3e784ecd4f1622daf24e996a734278821bc35ae55f28781ce5bb',
           'c686d774e2241cd23e566db55e98244fa1765229561648f09e9c792bbc50a5b5')


def sources(identity):
    base = Path(os.environ.get('BLR_LEGACY',ROOT/'artifacts/legacy-embeddings'))
    for devices,folder in enumerate(FOLDERS,1):
        path = base/folder
        if not path.is_dir():
            continue
        old = read_json(path/'model.json')
        check(identity['encoder_sha256']==CURRENT and identity['gpu_count']==1, identity)
        check(digest(old)==folder and old==dict(identity,encoder_sha256=OLD,gpu_count=devices,
                                                 gpu=identity['gpu']*devices), path)
        yield path


def readonly(db):
    con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    con.execute('PRAGMA query_only=1')
    con.execute('PRAGMA mmap_size=34359738368')
    return con


def checked(result):
    raw,checksum=result
    check(len(raw)==4096 and sha(raw)==checksum,'Corrupt cached embedding')
    vector=np.frombuffer(raw,dtype='<f4')
    check(abs(np.linalg.norm(vector)-1)<1e-3,'Non-normalized cached embedding')
    return vector


def main():
    started=time()
    smoke = next((ROOT/'cache/embeddings').glob('*/model.json'))
    identity=read_json(smoke)
    fresh=readonly(smoke.parent/'vectors.sqlite3')
    keys=list(fresh.execute('SELECT key,data,checksum FROM vectors ORDER BY key'))
    results={}
    for path in sources(identity):
        print('Checking',path.name,flush=True)
        database=path/'vectors.sqlite3'
        # Sequentially warm the read-only SQLite file before random lookups on HDD.
        with database.open('rb') as stream:
            while stream.read(8<<20):
                pass
        conn=readonly(database)
        cos=[]
        for key,data,checksum in keys:
            old=conn.execute('SELECT data,checksum FROM vectors WHERE key=?',(key,)).fetchone()
            if old:
                a,b=checked(old),checked((data,checksum))
                cos.append(float((a@b)/(np.linalg.norm(a)*np.linalg.norm(b))))
        stats=dict(keys=len(keys),overlap=len(cos),min_cosine=min(cos,default=None),
                   median_cosine=float(np.median(cos)) if cos else None,
                   bytes=database.stat().st_size)
        print(path.name,stats,flush=True)
        results[path.name]=stats
        conn.close()
    save(WORK/'legacy-check.json',receipt(started,encoder=identity,databases=results))


if __name__=='__main__':
    main()
