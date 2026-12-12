"""Bench4BL project-held-out raw/normalized coefficient study, with cached code vectors."""
import argparse
import ast
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_multidata_coefficients import read,save,fingerprint,checkpoint,checked_resume,structure
from bug_localization.snapshot import sha256_file,get_snapshot
from bug_localization.structural_matching import feature_identity
from bug_localization.embeddings import LocalEmbedder

CACHE=ROOT/'results/embedding_cache/20261113/queue/bench4bl_0.6B'


def prepare(out):
    from datasets import load_from_disk
    out.mkdir(parents=True,exist_ok=False)
    data=load_from_disk(str(ROOT/'datasets/bench4bl_formatted'))['test']
    grouped=defaultdict(list)
    for index,row in enumerate(data):grouped[row['repo_name']].append((index,row))
    selected=[]
    for repository,rows in sorted(grouped.items()):
        selected.extend(sorted(rows,key=lambda ir:fingerprint([20261125,repository,ir[1]['issue_id'],ir[1]['before_fix_sha']]))[:20])
    projects=sorted(grouped,key=lambda p:fingerprint([20261125,'project_split',p]))
    dev=set(projects[:int(.7*len(projects))])
    counts={p:sum(r['repo_name']==p for _,r in selected) for p in dev}
    folds={};fold_sizes=[0]*5
    for p in sorted(dev,key=lambda p:(-counts[p],fingerprint([20261125,'fold',p]))):
        fold=min(range(5),key=lambda i:(fold_sizes[i],i));folds[p]=fold;fold_sizes[fold]+=counts[p]
    samples=[]
    for i,(index,row) in enumerate(sorted(selected,key=lambda ir:(ir[1]['repo_name'],ir[0])),1):
        body='\n'.join(row.get(k) or '' for k in ('title','body')).strip()
        samples.append({'position':i,'dataset_row':index,'repository':row['repo_name'],'issue_id':row['issue_id'],
            'before_fix_sha':row['before_fix_sha'],'source_revision_role':row['source_revision_role'],
            'release_tag':row['release_tag'],'body':body,'gold':ast.literal_eval(row['updated_files']),
            'unresolved_gold_count':row['unresolved_gold_count'],'partition':'development' if row['repo_name'] in dev else 'test',
            'fold':folds.get(row['repo_name']),'query_sha256':fingerprint(body)})
    duplicates=defaultdict(set)
    for r in samples:duplicates[fingerprint(' '.join(r['body'].split()))].add(r['partition'])
    if any(len(v)>1 for v in duplicates.values()):raise ValueError('Duplicate query crosses project partitions')
    assert len(samples)==783 and len(projects)==46
    warm=read(CACHE/'inputs.json');status=read(CACHE/'status.json')
    if status['status']!='completed' or status['snapshot_complete']!=690:raise ValueError('Incomplete historical corpus cache')
    semantic=warm['semantic']|{'gpu_count':1}
    reranker=read(ROOT/'configs/retrieval/reranker.json')
    protocol={'dataset':'bench4bl_formatted','reports':len(samples),'projects':len(projects),'seed':20261125,
        'sample_rule':'At most20 per project by identity hash; all46 projects; no label/outcome filtering; not full9459',
        'selection_sha256':fingerprint(samples),'structure':feature_identity(),
        'ab_alphas':[0,.25,.5,.75,1],'anchor_weights':[0,.25,.5,1,2],
        'packet_weights':[0,.25,.5,.75,1], 'raw_prior_weights':[0,.5,1,2,4,6,8,16],
        'normalized_prior_weights':sorted(set([i/10 for i in range(11)]+[1/3])),
        'default_coefficients':[.5,.5,.25,4],
        'historical_raw_transfer':[0,1,.7,6],
        'historical_source':'results/multidata_coefficients/20261124_v1',
        'normalization':'Z=minmax(z), U=minmax(u) over fixed A50 union B50; constants=>0; P=(alpha*N(A)+(1-alpha)*N(B)+gamma*E)/(1+gamma)',
        'normalized_score':'(1-eta)*((1-beta)*Z+beta*U)+eta*P; all effective weights in [0,1] and sum1',
        'candidate_policy':'Rebuild AB50 for each alpha/gamma; Max-C original top10 only; same fixed score inventory for all settings',
        'selection_objective':'Report-mean MAP@10. Five development project folds: select raw/norm coefficients on other4 folds, evaluate held-out fold. Choose highest pooled OOF family among default/raw/normalized; exact ties prefer default, then normalized. Refit selected family using development reports only.',
        'stability':'200 project bootstrap selections and grid neighbors within0.005 development MAP of best; descriptive, not coefficient confidence intervals',
        'test_policy':'Freeze family, fitted raw/norm parameters and historical-transfer parameters before any test metric; no validation-based retuning',
        'statistics':'Paired report/project-cluster bootstrap; five prespecified MAP contrasts vs default (strategy/raw/norm/raw_transfer/norm_transfer), Holm family; other metrics secondary',
        'source_policy':'Official author release groups, not per-bug before-fix revisions; all labels including unresolved markers retained',
        'failure_policy':'Empty query and generation limit/format failures kept as zero; integrity/infrastructure failures stop and remain pending',
        'cache_policy':'Verified cached code/A vectors from two-GPU warm run; new B query misses use same weights/tokenizer/precision on one GPU. Execution difference recorded, no bitwise claim across device arrangements.',
        'semantic':semantic,'cached_semantic':warm['semantic'],'base':warm['candidates'],
        'reranker':reranker,'joint_reranker':reranker|{'max_tokens':4096,'batch_size':8},
        'generation':read(ROOT/'configs/experiments/report_hypothesis_crossproject180.json'),
        'references':{'fusion':'https://arxiv.org/abs/2210.11934','selection_bias':'https://www.jmlr.org/papers/v11/cawley10a.html'},
        'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [CACHE/'inputs.json',CACHE/'model.json',CACHE/'selection.json',ROOT/'datasets/bench4bl_formatted/conversion_report.json']},
        'code_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'src/bug_localization/normalized_fusion.py',ROOT/'scripts/experiments/run_multidata_coefficients.py']}}
    save(out/'protocol.json',protocol);save(out/'selection.json',samples)
    save(out/'selection_summary.json',{'reports':len(samples),'projects':len(projects),'fold_sizes':fold_sizes,
        'partitions':{phase:{'reports':sum(r['partition']==phase for r in samples),'projects':len({r['repository'] for r in samples if r['partition']==phase})} for phase in ('development','test')},
        'unresolved_label_reports':sum(r['unresolved_gold_count']>0 for r in samples),'all_unresolved_reports':sum(all(p.startswith('__bench4bl_unresolved_gold__/') for p in r['gold']) for r in samples)})
    print(read(out/'selection_summary.json'),flush=True)


def load(out):
    p,rows=read(out/'protocol.json'),read(out/'selection.json')
    if fingerprint(rows)!=p['selection_sha256'] or feature_identity()!=p['structure']:raise ValueError('Frozen selection/features changed')
    for f,h in (p['code_sha256']|p['source_sha256']).items():
        if sha256_file(ROOT/f)!=h:raise ValueError('Changed frozen source '+f)
    return p,rows


def generate(out):
    from run_direct_hypothesis import Generator
    p,rows=load(out);model=Generator(p['generation']);save(out/'generation_identity.json',model.identity)
    for row in rows:
        path=out/'generation'/f"{row['position']:04d}.json";sig=fingerprint([row['body'],model.identity])
        if checked_resume(path,sig) is None:
            try:
                if not row['body']:result={'status':'failed','error':'Empty original report'}
                else:
                    result=model.generate(row['body']);result={'status':'failed' if result['generation_error'] else 'ok',**result}
            except ValueError as error:
                if str(error)!='Input exceeds limit':raise
                result={'status':'failed','error':str(error)}
            checkpoint(path,result,sig)
        save(out/'generation_progress.json',{'completed':row['position'],'expected':len(rows)})
        print('generation',row['position'],len(rows),flush=True)


class CachedCorpusEmbedder(LocalEmbedder):
    """Read old compatible vectors; keep new query writes in a separate cache."""
    def __init__(self,project,config,reference):
        super().__init__(project,config)
        previous=reference['identity']
        for key in ('model_path','files_sha256','dimension','pooling','normalization','dtype','device','embedding_batch_size','max_tokens','torch','transformers','encoder_sha256'):
            if self.identity[key]!=previous[key]:raise ValueError('Incompatible cached encoder '+key)
        path=project/'cache/embeddings'/reference['fingerprint']/'vectors.sqlite3'
        self.previous=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        self.previous.execute('PRAGMA mmap_size=1073741824')
        self.required_cached=False;self.old_hits=0

    def encode(self,texts):
        vectors={};missing={};keys=[hashlib.sha256(t.encode()).hexdigest() for t in texts]
        for key,text in zip(keys,texts):
            if key in vectors or key in missing:continue
            stored=self.previous.execute('SELECT data,checksum FROM vectors WHERE key=?',(key,)).fetchone()
            if stored:
                raw,checksum=stored
                if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError('Old vector cache checksum mismatch')
                vector=np.frombuffer(raw,dtype='<f4').copy()
                if vector.shape!=(self.dimension,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector)-1)>1e-3:raise ValueError('Invalid old vector')
                vectors[key]=vector;self.old_hits+=1
            else:missing[key]=text
        if missing and self.required_cached:raise ValueError('Missing warmed code/original query vector')
        if missing:
            for key,value in zip(missing,super().encode(list(missing.values()))):vectors[key]=value
        return np.stack([vectors[key] for key in keys])

    def close(self):
        self.previous.close();super().close()


def retrieve(out):
    from bug_localization.ast_chunking import RoutingChunkCache
    from bug_localization.bm25 import collect_files
    from bug_localization.aggregation import aggregate_chunk_scores
    from run_ab_structure_c500 import mixed_ids
    p,rows=load(out);reference=read(CACHE/'model.json')
    encoder=CachedCorpusEmbedder(ROOT,p['semantic'],reference)
    chunk_cache=RoutingChunkCache(ROOT,encoder.tokenizer,p['cached_semantic'],reference['fingerprint'])
    identity={'query_encoder':encoder.identity,'cached_encoder':reference,'policy':p['cache_policy']}
    save(out/'embedding_identity.json',identity)
    grouped=defaultdict(list)
    for row in rows:grouped[(row['repository'],row['before_fix_sha'])].append(row)
    symbols={};completed=0
    for (repo,commit),items in grouped.items():
        pending=[]
        for row in items:
            gp=out/'generation'/f"{row['position']:04d}.json";gen=read(gp)
            if sha256_file(gp)!=gp.with_suffix('.sha256').read_text().strip():raise ValueError('Generation checksum changed')
            sig=fingerprint([row,p['structure'],identity,sha256_file(gp)])
            target=out/'inputs'/f"{row['position']:04d}.json"
            if checked_resume(target,sig) is not None:completed+=1;continue
            if gen['status']!='ok':
                checkpoint(target,{'status':'failed','error':gen.get('generation_error',gen.get('error'))},sig);completed+=1;continue
            pending.append((row,gen,sig,target))
        if not pending:continue
        source,manifest=get_snapshot(ROOT,repo,commit,source_provider='bench4bl_release',source_dataset='bench4bl_formatted')
        docs,skipped=collect_files(source,manifest,p['base']);chunks=[]
        for doc in docs:
            cc,_=chunk_cache.get(doc,'blagent_ast');chunks.extend(cc)
        encoder.required_cached=True
        vectors=encoder.encode([c['embedding_text'] for c in chunks]);norms=np.linalg.norm(vectors,axis=1)
        lookup={c['chunk_id']:c for c in chunks}
        for row,gen,sig,target in pending:
            rankings=[];query_info=None
            for text,require in ((row['body'],True),(gen['query'],False)):
                encoder.required_cached=require
                vector,info=encoder.query(text)
                cosine=(vectors@vector)/(norms*np.linalg.norm(vector))
                scores=[{'chunk_id':c['chunk_id'],'file_path':c['file_path'],'cosine_similarity':float(v)} for c,v in zip(chunks,cosine)]
                ranked=aggregate_chunk_scores(scores,.1)['max'];rankings.append([{**r,'score':r['score']+1} for r in ranked])
                if query_info is None:query_info=info
            a,b=rankings;pool={r['file_path'] for ranks in (a[:50],b[:50]) for r in ranks};ids=mixed_ids(sorted(pool),a,b)
            features,matches=structure(row['body'],pool,source,manifest,symbols)
            prefix='Instruct: '+p['semantic']['query_instruction']+'\nQuery: '
            if not query_info['embedding_text'].startswith(prefix):raise ValueError('Unexpected original query wrapper')
            checkpoint(target,{'status':'ok','a':a,'b':b,'anchor':features,'matches':matches,
                'query':query_info['embedding_text'][len(prefix):],'query_info':query_info,
                'ids':ids,'documents':[lookup[c] for f in sorted(ids) for c in ids[f]],
                'source_provenance':manifest['bench4bl_source'],'snapshot_sha256':fingerprint(manifest),
                'missing_gold':sorted(set(row['gold'])-{d['file_path'] for d in docs}),
                'chunks':len(chunks),'code_vectors_sha256':hashlib.sha256(vectors.astype('<f4').tobytes()).hexdigest()},sig)
            completed+=1;save(out/'retrieval_progress.json',{'completed':completed,'expected':len(rows),'position':row['position'],
                'old_vector_hits':encoder.old_hits,'new_query_vectors':encoder.misses})
            print('retrieval',completed,len(rows),'position',row['position'],flush=True)
    encoder.close()
    save(out/'retrieval_progress.json',{'completed':completed,'expected':len(rows)})


def rerank(out):
    from bug_localization.reranking import LocalReranker
    from bug_localization.evidence_packets import file_packets
    p,rows=load(out);model=None
    for row in rows:
        ip=out/'inputs'/f"{row['position']:04d}.json";item=read(ip)
        if sha256_file(ip)!=ip.with_suffix('.sha256').read_text().strip():raise ValueError('Input checksum changed')
        sig=fingerprint([sha256_file(ip),p['reranker'],p['joint_reranker']]);target=out/'scores'/ip.name
        if checked_resume(target,sig) is None:
            if item['status']!='ok':checkpoint(target,{'status':'failed','error':item.get('error')},sig)
            else:
                if model is None:
                    model=LocalReranker(ROOT,p['reranker']);save(out/'reranker_identity.json',model.identity)
                start=time.monotonic();model.config=p['reranker']
                values=model.score(item['query'],[d['embedding_text'] for d in item['documents']])
                chunks={d['chunk_id']:v['score'] for d,v in zip(item['documents'],values)}
                packets=file_packets(item['documents']);model.config=p['joint_reranker']
                values=model.score(item['query'],[d['document'] for d in packets])
                checkpoint(target,{'status':'ok','max':{f:max(chunks[c] for c in ids) for f,ids in item['ids'].items()},
                    'joint':{d['file_path']:v['score'] for d,v in zip(packets,values)},'chunk_scores':chunks,'seconds':time.monotonic()-start},sig)
        save(out/'rerank_progress.json',{'completed':row['position'],'expected':len(rows)})
        print('rerank',row['position'],len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','generate','retrieve','rerank'],required=True)
    args=parser.parse_args();globals()[args.stage](args.output.resolve())
