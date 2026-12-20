"""Hold both historical query vectors fixed to isolate local vs archived cosine retrieval."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from prepare_e5_index import AB_PROTOCOL, INDEX, REF, SOURCE, vectors
from run_e5_online import (BUNDLE, OUT, assemble, checked, digest, index_key, load_index, read, registration,
                           require, retrieve, schedule, sealed, sha, source_json, verify)
from bug_localization.frozen_abc import prepare_abc
from report_e5_sensitivity import DOC, write_json


def check_one(args):
    row, checksum, original_hash, instruction = args
    pos = row['position']
    key = index_key(row)
    idx = load_index(key, {key:checksum})
    path = BUNDLE / f'retrieval/{pos:04d}.json.gz'
    require(sha(path)==original_hash, 'Changed reference retrieval')
    raw = source_json(path)
    frozen = prepare_abc(raw)
    scores = {cid:vals for group in raw['scores'].values() for cid,*vals in group}
    report = raw['query']
    if raw['status']=='failed':
        require(pos==1274, 'Unexpected reference failure')
        sample = checked(REF / 'S0/samples.json',read(AB_PROTOCOL)['source_samples_sha256']['S0'])[pos-1]
        a = checked(REF/sample['result_file'],sample['result_sha256'])
        report = a['query_info']['embedding_text'].split('\nQuery: ',1)[1]
    query = 'Instruct: '+instruction+'\nQuery: '+report
    data, expected = vectors().execute('SELECT data,checksum FROM vectors WHERE key=?',
                                     (hashlib.sha256(query.encode()).hexdigest(),)).fetchone()
    require(hashlib.sha256(data).hexdigest()==expected, 'Changed historical report vector')
    a, va = retrieve(idx,np.frombuffer(data,dtype='<f4'))
    archived = np.array([scores[d['chunk_id']] for d in idx['docs']])
    out = dict(position=pos, chunks=len(va), A_error=float(np.max(np.abs(va-archived[:,0]))),
               A=[r['file_path'] for r in a[:50]]==frozen['A'])
    if raw['status']=='ok':
        saved = read(REF/f'hypothesis_query_vectors/{pos:04d}.json')
        vector = np.asarray(saved['vector'],dtype='<f4')
        require(all(saved['sample'][k]==v for k,v in row.items())
                and saved['query']=='\n'.join(raw['hypothesis'][f] for f in ('context','functionality','logic'))
                and hashlib.sha256(vector.tobytes()).hexdigest()==saved['vector_sha256'],
                'Unpaired Q0 vector')
        b, vb = retrieve(idx,vector)
        fresh = assemble(idx,a,b,raw['report'],report)
        out.update(B_error=float(np.max(np.abs(vb-archived[:,1]))),
                   B=fresh['B']==frozen['B'], AB=fresh['paths']==frozen['paths'],
                   evidence=fresh['documents']==frozen['documents'])
        if fresh['prior'].keys()==frozen['prior'].keys():
            out['prior_error']=max(abs(fresh['prior'][p]-v) for p,v in frozen['prior'].items())
    require(max(out['A_error'],out.get('B_error',0.))<2e-5,'Unexpected snapshot or vector discrepancy')
    return out


def main(output,workers):
    manifest=verify(registration())
    indices=read(OUT/'indices.json')
    instruction=checked(REF/'protocol.json',SOURCE)['semantic']['query_instruction']
    jobs=[(r,indices[index_key(r)],manifest[f"retrieval/{r['position']:04d}.json.gz"],instruction)
          for r,_ in schedule()]
    with ProcessPoolExecutor(workers) as pool:
        rows=[]
        for i,row in enumerate(pool.map(check_one,jobs),1):
            rows.append(row)
            if i%100==0:
                print('checked',i,flush=True)
    receipts=[sealed(INDEX/(k+'.json')) for k in indices]
    result=dict(indices=sha(OUT/'indices.json'), snapshots=len(indices), reports=len(rows),
                indexed_chunks=sum(r['chunks'] for r in receipts), report_chunks=sum(r['chunks'] for r in rows),
                inventory=digest(rows), builder=sha(ROOT/'scripts/experiments/prepare_e5_index.py'),
                replay=sha(Path(__file__)), manifest=sha(BUNDLE/'manifest.json'),
                errors={k:max(r.get(k,0.) for r in rows) for k in ('A_error','B_error','prior_error')},
                comparison={k:dict(n=sum(k in r for r in rows),
                    different=sorted(r['position'] for r in rows if k in r and not r[k]))
                    for k in ('A','B','AB','evidence')})
    print(result,flush=True)
    output.mkdir(exist_ok=True,parents=True)
    write_json(output/'index-replay.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--output',type=Path,default=DOC)
    args=parser.parse_args()
    main(args.output,args.workers)
