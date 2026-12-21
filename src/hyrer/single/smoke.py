"""Two training-only raw-snapshot smoke runs and independent cache/replay comparisons."""
import argparse
from contextlib import closing
from time import time
import numpy as np
from hyrer.config import ROOT,read_json
from hyrer.pipeline import validate_c,prepare_single_a
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import LocalEmbedder,digest
from hyrer.retrieval.prepare import SingleAIndex
from hyrer.retrieval.vector import ExactCosineIndex
from .common import CFG, WORK, check, reports, receipt, save
from .inventory import snapshot_root
from .retrieve import candidate, compact_index, paths, snapshot
from .vectors import queries

CASES={'flask':1155,'requests':1162}


def fixtures():
    base=ROOT/'artifacts/smoke'
    base.mkdir(parents=True,exist_ok=True)
    for row in reports('train'):
        for name,i in CASES.items():
            if row['dataset_row']==i:
                (base/(name+'.txt')).write_text(row['report'],encoding='utf-8')
                folder=base/name
                if not folder.exists():
                    folder.symlink_to((snapshot_root(row)/'source').resolve())
                check(folder.resolve()==(snapshot_root(row)/'source').resolve(),folder)


def audit():
    started=time()
    rows={r['dataset_row']:r for r in reports('train') if r['dataset_row'] in CASES.values()}
    catalog,matrix=compact_index('S3','train',list(rows.values()))
    qs=queries('train')
    details={}
    for name,row_id in CASES.items():
        row=rows[row_id]
        fresh=read_json(ROOT/'artifacts/smoke'/f'{name}.json')
        cached=candidate('S3','train',row)
        raw=read_json(paths('S3','train',row_id)[0])
        validate_c(fresh)
        for inp in (fresh,cached):
            check(len(inp['paths'])==min(50,len(row['files'])) and not any(test_role(p) for p in inp['paths'])
                  and not set(inp).intersection({'AB','B','hypothesis'}) and inp['query']==cached['query'],name)
        docs,vecs=snapshot(row,catalog,matrix,'S3',full=True)
        query,vector=qs[row_id]
        class Recorded:
            def query(self,report,use_cache=True):
                check(report==row['report'],name)
                return vector,query
        repeated=SingleAIndex(Recorded(),list(row['files']),docs,ExactCosineIndex(vecs),row['excluded']).search(row['report'])
        check(repeated['scores']==raw['scores'] and prepare_single_a(repeated)==cached,name)
        a,b=map(lambda x:{d['chunk_id'] for d in x['documents']},(fresh,cached))
        details[name]=dict(row=row_id,files=len(cached['paths']),chunks=len(b),fresh_chunks=len(a),
            common_chunks=len(a&b),common_files=len(set(fresh['paths'])&set(cached['paths'])),
            same_order=fresh['paths']==cached['paths'],same_head=fresh['paths'][:10]==cached['paths'][:10],
            same_vector_replay=True,exact_raw_scores=len(docs),input_sha256=digest(cached))
    save(WORK/'smoke.json',receipt(started,comparisons=details,success=len(details),failed=0))
    print(details,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures',action='store_true')
    opts=parser.parse_args()
    fixtures() if opts.fixtures else audit()
