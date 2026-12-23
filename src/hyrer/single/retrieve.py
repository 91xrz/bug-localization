"""Exact single-route search, untruncated scores and three full file orderings."""
import argparse
from functools import lru_cache
import multiprocessing
from time import time, perf_counter

from hyrer.config import read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.pipeline import prepare_single_a, validate_c
from hyrer.retrieval import EXACT_BACKEND
from hyrer.retrieval.aggregation import AGGREGATIONS
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from hyrer.retrieval.vector import retrieve_exact
from .chunks import load_chunks, render, fingerprint
from .common import CFG, WORK, SPLITS, check, save, sha, reports, receipt
from .vectors import folder, previous, queries, read_shards

DEST = WORK/'retrieval'


def paths(mode, split, row_id):
    base=DEST/mode/split
    return tuple(base/sub/f'{row_id:04d}.json.gz' for sub in ('raw','inputs'))


def candidate(mode,split,row):
    _,filename=paths(mode,split,row['dataset_row'])
    record=read_json(filename)
    check(record['identity']==identity(row) and record['mode']==mode and record['split']==split, filename)
    inp=record['input']
    check(record['input_sha256']==digest(inp),filename)
    validate_c(inp)
    return inp


def identity(row):
    return {k:row[k] for k in ('dataset_row','repository','issue_id','before_fix_sha',
                               'query_sha256','snapshot_sha256')}


def compact_index(mode, split, rows):
    ids,vecs=read_shards(mode,split)
    catalog={}
    for key in sorted({key for r in rows for key in r['files'].values()}):
        chunks=load_chunks(key)
        catalog[key]=[(c['chunk_id'],c['start_line'],c['end_line'],
                       ids[sha(render(c,mode)['index_text'].encode())]) for c in chunks]
    return catalog,vecs


@lru_cache(maxsize=2300)
def documents(key,mode):
    return [render(c,mode) for c in load_chunks(key)]


def snapshot(row, catalog, vecs, mode, full=False):
    refs,indices=[],[]
    for path,key in row['files'].items():
        check(not test_role(path),path)
        entries=catalog[key]
        indices.extend(e[3] for e in entries)
        if full:
            refs.extend(documents(key,mode))
        else:
            refs.extend(dict(file_path=path,chunk_id=cid,start_line=a,end_line=b)
                        for cid,a,b,_ in entries)
    return refs, vecs[indices] if refs else None


def assemble(row, mode, catalog, vecs, query_info, query_vector):
    check(query_info['query_sha256']==row['query_sha256'],row['issue_id'])
    query=query_info['embedding_text'].split('\nQuery: ',1)[1]
    check(row['report'].startswith(query) and query.strip(),row['issue_id'])
    started=perf_counter()
    refs,matrix=snapshot(row,catalog,vecs,mode)
    inventory=[dict(file_path=p) for p in row['files']]
    scores={p:[] for p in row['files']}
    rankings={name:[] for name in AGGREGATIONS}
    evidence=[]
    if refs:
        found=retrieve_exact(inventory,refs,matrix,query_vector,
                             temperature=CFG['retrieval']['aggregation_temperature'])
        for item in found['chunk_scores']:
            scores[item['file_path']].append([item['chunk_id'],item['cosine_similarity']])
        for name,items in found['aggregations'].items():
            rankings[name]=[[item['file_path'],item['score']] for item in items['ranking']]
        for item in found['ranking'][:50]:
            selected=set(item['top_chunk_ids'])
            evidence.extend(doc for doc in documents(row['files'][item['file_path']],mode)
                            if doc['chunk_id'] in selected)
    source=dict(status='ok',mode='single_route',query=query,retrieval_backend=EXACT_BACKEND,
                scores=scores,documents=evidence)
    prepared=prepare_single_a(source)
    check(prepared['paths']==[p for p,_ in rankings['max'][:50]],'File ranking drift')
    check(len(prepared['paths'])==min(50,len(row['files'])) and
          not any(k in prepared for k in ('hypothesis','B','AB')), 'Invalid single-route output')
    common=dict(identity=identity(row),split=row['split'],mode=mode,partition=fingerprint)
    raw=dict(**common,backend=EXACT_BACKEND,query=query_info,scores=scores,rankings=rankings,
             retrieval_seconds=perf_counter()-started)
    return raw,dict(**common,input=prepared,input_sha256=digest(prepared))


def process(row):
    row_id=row['dataset_row']
    rawfile,inpfile=paths(_mode,row['split'],row_id)
    if inpfile.exists():
        inp=candidate(_mode,row['split'],row)
        saved=read_json(inpfile)
        check(saved['context']==_context and saved['raw_sha256']==sha256_file(rawfile),inpfile)
    else:
        raw,saved=assemble(row,_mode,_catalog,_vecs,*_queries[row_id])
        save(rawfile,raw)
        saved.update(raw_sha256=sha256_file(rawfile),context=_context)
        save(inpfile,saved)
        inp=saved['input']
    return dict(row=row_id,files=len(inp['paths']),chunks=len(inp['documents']),
                raw=saved['raw_sha256'],candidate=sha256_file(inpfile),input=saved['input_sha256'])


def build(mode,split,workers):
    global _mode,_catalog,_vecs,_queries,_context
    started=time()
    rows=reports(split)
    _mode=mode
    _context=digest([fingerprint,mode,split,CFG,
                     sha256_file(WORK/'inventory'/f'{split}.json.gz'),
                     sha256_file(folder('S3',split)/'queries.json.gz'),
                     [sha256_file(folder(mode,p)/'complete.json') for p in (*previous(mode,split),split)]])
    _queries=queries(split)
    check(len(_queries)==len(rows),split)
    print('Loading verified index',mode,split,flush=True)
    _catalog,_vecs=compact_index(mode,split,rows)
    print('Versions',len(_catalog),'vectors',len(_vecs),flush=True)
    results=[]
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for i,status in enumerate(pool.imap_unordered(process,rows),1):
            results.append(status)
            if i%25==0 or i==len(rows):
                print(mode,split,i,'/',len(rows),round(time()-started,2),flush=True)
    results.sort(key=lambda r:r['row'])
    check([r['row'] for r in results]==[r['dataset_row'] for r in rows],split)
    save(DEST/mode/split/'complete.json',receipt(started,workers=workers,context=_context,mode=mode,
         split=split,rows=results,success=len(rows),failed=0,empty=sum(not r['files'] for r in results)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=PREFIX_MODES)
    p.add_argument('split',choices=SPLITS)
    p.add_argument('--workers',type=int,default=6)
    opt=p.parse_args()
    build(opt.mode,opt.split,opt.workers)
