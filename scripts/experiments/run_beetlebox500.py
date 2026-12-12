"""Fixed BeetleBox500 transfer, with project-held-out optional local tuning."""
import argparse
import ast
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_multidata_coefficients import read,save,fingerprint,checkpoint,checked_resume,structure
from run_bench4bl_coefficients import CachedCorpusEmbedder
from bug_localization.snapshot import sha256_file,get_snapshot
from bug_localization.structural_matching import feature_identity

CACHE=ROOT/'results/embedding_cache/20261115_beetlebox/beetlebox_test_0.6B'
SEED=20261128


def select_samples(data,count=500):
    """Round-robin projects; order within each project uses identity, never labels."""
    by=defaultdict(list)
    for index,row in enumerate(data):by[row['repo_name']].append((index,row))
    ordered={p:sorted(rs,key=lambda ir:fingerprint([SEED,p,ir[1]['issue_id'],ir[1]['before_fix_sha'],ir[0]])) for p,rs in by.items()}
    projects=sorted(ordered,key=lambda p:fingerprint([SEED,'sample_order',p]))
    if sum(map(len,ordered.values()))<count:raise ValueError('Insufficient reports')
    selected=[];position=0
    while len(selected)<count:
        for p in projects:
            if position<len(ordered[p]):selected.append(ordered[p][position])
            if len(selected)==count:break
        position+=1
    return selected


def project_partitions(selected,known_projects=()):
    """Approximately half the projects, stratified by primary language, for development."""
    languages=defaultdict(Counter)
    for _,r in selected:languages[r['repo_name']][r['language'].lower()]+=1
    groups=defaultdict(list)
    for repo,counter in languages.items():groups[counter.most_common(1)[0][0]].append(repo)
    quota={lang:len(repos)//2 for lang,repos in groups.items()};target=len(languages)//2
    for lang in sorted(groups,key=lambda k:(-len(groups[k]),fingerprint([SEED,k]))):
        if sum(quota.values())>=target:break
        if len(groups[lang])%2:quota[lang]+=1
    dev=set()
    known={p.casefold() for p in known_projects}
    for lang,repos in groups.items():
        ordered=sorted(repos,key=lambda p:(p.casefold() not in known,fingerprint([SEED,'split',p])))
        if sum(p.casefold() in known for p in repos)>quota[lang]:raise ValueError('Known-project allocation exceeds development quota')
        dev.update(ordered[:quota[lang]])
    return dev


def shard(row,stage,workers=2):
    if stage=='generate':key=row['body']
    elif stage=='retrieve':key=[row['repository'],row['before_fix_sha']]
    elif stage=='rerank':return (row['position']-1)%workers
    else:raise ValueError('Unknown shard stage')
    return int(fingerprint(key)[:16],16)%workers


def prepare(out):
    from datasets import load_from_disk
    out.mkdir(parents=True,exist_ok=False)
    data=load_from_disk(str(ROOT/'datasets/BeetleBox/test'));selected=select_samples(data)
    known=[]
    previous_paths=[ROOT/'results/multidata_coefficients/20261124_v1/selection.json',ROOT/'results/bench4bl_coefficients/20261125_v1/selection.json']
    for path in previous_paths:
        x=read(path);known.extend(sum(x.values(),[]) if isinstance(x,dict) else x)
    known_projects={r['repository'].casefold() for r in known}
    dev=project_partitions(selected,known_projects)
    counts=Counter(r['repo_name'] for _,r in selected);folds={};sizes=[0]*5
    for repo in sorted(dev,key=lambda p:(-counts[p],fingerprint([SEED,'fold',p]))):
        fold=min(range(5),key=lambda i:(sizes[i],i));folds[repo]=fold;sizes[fold]+=counts[repo]
    samples=[]
    for i,(index,row) in enumerate(sorted(selected,key=lambda ir:(ir[1]['repo_name'],ir[0])),1):
        body='\n'.join(row.get(k) or '' for k in ('title','body')).strip()
        samples.append({'position':i,'dataset_row':index,'repository':row['repo_name'],'issue_id':row['issue_id'],
            'issue_url':row['issue_url'],'before_fix_sha':row['before_fix_sha'],'language':row['language'].lower(),
            'body':body,'query_sha256':fingerprint(body),'gold':ast.literal_eval(row['updated_files']),
            'partition':'development' if row['repo_name'] in dev else 'validation','fold':folds.get(row['repo_name']),
            'previously_observed_project':row['repo_name'].casefold() in known_projects})
    duplicates=defaultdict(set)
    for r in samples:duplicates[fingerprint(' '.join(r['body'].split()))].add(r['partition'])
    if any(len(v)>1 for v in duplicates.values()):raise ValueError('Duplicate report crosses partitions')
    old_bodies={' '.join(r['body'].split()) for r in known}
    overlap=[r['position'] for r in samples if ' '.join(r['body'].split()) in old_bodies]
    if overlap:raise ValueError('Selected reports overlap prior coefficient evaluations')
    warm=read(CACHE/'inputs.json');status=read(CACHE/'status.json')
    if status['status']!='completed' or status['query_complete']!=len(data) or status['snapshot_complete']!=8066:
        raise ValueError('Require completed BeetleBox test corpus preparation')
    if any(not (ROOT/'repos'/r['repository']/r['before_fix_sha']/'snapshot.json').exists() for r in samples):
        raise ValueError('Missing selected source; retain selection, prepare sources before scoring')
    if warm['candidates']['dataset']!='BeetleBox' or warm['candidates']['split']!='test':raise ValueError('Wrong cache dataset')
    semantic=warm['semantic']|{'gpu_count':1}
    reranker=read(ROOT/'configs/retrieval/reranker.json')
    source_files=[CACHE/'inputs.json',CACHE/'model.json',CACHE/'selection.json',*previous_paths,
                  ROOT/'datasets/BeetleBox/test/dataset_info.json',ROOT/'datasets/BeetleBox/test/state.json']
    protocol={'dataset':'BeetleBox','source_split':'cleaned test8955','reports':500,'seed':SEED,'projects':len(counts),
        'sample_rule':'Project round-robin with identity-hashed order; no language/file-label/outcome eligibility filtering',
        'partition_rule':'Project-disjoint approximately half development/validation, stratified by dataset primary language; previously evaluated projects assigned to development where present',
        'selection_sha256':fingerprint(samples),'structure':feature_identity(),'language_overrides':{},
        'default_coefficients':[.5,.5,.25,4],'head':10,'evaluation_k':10,
        'ab_alphas':[.25,.5,.75],'anchor_weights':[0,.25,.5,.75],
        'packet_weights':[0,.25,.5,.75],'prior_weights':[0,1,2,4,6,8],
        'adjustment_policy':'Five development project folds. Fit highest training MAP within the288-setting neighborhood, prefer default on ties. Accept an adjustment only if pooled OOF MAP improves by>=.005 with OOF Top1 and Top10 not below default. Refit on all development. Freeze before validation; otherwise keep default.',
        'evaluation_policy':'Report all500 for the already-fixed default and fixed stage ablations. Any fitted candidate is evaluated only on reserved validation projects; no tuned all500 score advertised as independent testing.',
        'primary_contrasts':['default_minus_Max_all500','default_minus_joint_without_prior_all500','selected_minus_default_validation'],
        'statistics':'Paired project sign permutation, report/project bootstrap, Holm across three primary MAP contrasts; other analyses descriptive',
        'candidate_policy':'All registered source extensions, no label-based candidate filtering. Score all A50 union B50 once; rebuild AB50 and Max C top10 for each coefficient setting.',
        'query_policy':'Original issue title+body. B generation sees report only. C sees original encoder-visible text without embedding instruction.',
        'failure_policy':'Generation empty/limit/format failures retained as zero; source/integrity/infrastructure errors stop and stay pending. No fallback and no replacements.',
        'label_policy':'All original updated_files retained, including documents, added/absent files and unsupported extensions; report candidate coverage separately.',
        'source_policy':'Exact dataset before_fix_sha, full cached snapshot hash verification; no test or fix patch applied',
        'cache_policy':'Reuse verified warmed code/A vectors on matching model weights/tokenizer/pooling. Query cache misses use same BF16 model on one GPU; device layout difference recorded.',
        'physical_gpus':[0,1],'workers':2,'semantic':semantic,'cached_semantic':warm['semantic'],'base':warm['candidates'],
        'reranker':reranker,'joint_reranker':reranker|{'max_tokens':4096,'batch_size':8},
        'generation':read(ROOT/'configs/experiments/report_hypothesis_crossproject180.json'),
        'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in source_files},
        'code_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in [Path(__file__),ROOT/'scripts/experiments/run_bench4bl_coefficients.py',ROOT/'scripts/experiments/run_multidata_coefficients.py',ROOT/'src/bug_localization/coefficient_search.py']}}
    save(out/'protocol.json',protocol);save(out/'selection.json',samples)
    summary={'reports':500,'projects':dict(counts),'languages':dict(Counter(r['language'] for r in samples)),
        'partitions':{phase:{'reports':sum(r['partition']==phase for r in samples),'projects':sorted({r['repository'] for r in samples if r['partition']==phase}),
                            'languages':dict(Counter(r['language'] for r in samples if r['partition']==phase))} for phase in ('development','validation')},
        'development_fold_sizes':sizes,'exact_query_overlap_with_prior_coefficient_runs':overlap,
        'previously_observed_projects':sorted({r['repository'] for r in samples if r['previously_observed_project']}),
        'all_selected_source_manifests_present':True,'existing_cache_snapshots':status['snapshot_complete']}
    save(out/'selection_summary.json',summary);print(summary,flush=True)


def load(out):
    p,rows=read(out/'protocol.json'),read(out/'selection.json')
    if fingerprint(rows)!=p['selection_sha256'] or feature_identity()!=p['structure']:raise ValueError('Frozen selection/features changed')
    for name,checksum in (p['code_sha256']|p['source_sha256']).items():
        if sha256_file(ROOT/name)!=checksum:raise ValueError('Frozen dependency changed '+name)
    return p,rows


def progress(out,stage,worker,done,total,**extra):
    save(out/f'{stage}_worker{worker}_progress.json',{'completed':done,'expected':total,'updated_unix':time.time(),**extra})


def generate(out,worker):
    from run_direct_hypothesis import Generator
    p,rows=load(out);rows=[r for r in rows if shard(r,'generate',p['workers'])==worker]
    model=Generator(p['generation']);save(out/f'generation_identity_worker{worker}.json',model.identity)
    for done,row in enumerate(rows,1):
        path=out/'generation'/f"{row['position']:04d}.json";sig=fingerprint([row['body'],model.identity])
        if checked_resume(path,sig) is None:
            try:
                if not row['body']:value={'status':'failed','error':'Empty report'}
                else:
                    value=model.generate(row['body']);value={'status':'failed' if value['generation_error'] else 'ok',**value}
            except ValueError as error:
                if str(error)!='Input exceeds limit':raise
                value={'status':'failed','error':str(error)}
            checkpoint(path,value,sig)
        progress(out,'generate',worker,done,len(rows),position=row['position'])
        print('generation',worker,done,len(rows),flush=True)


def retrieve(out,worker):
    from bug_localization.ast_chunking import RoutingChunkCache
    from bug_localization.bm25 import collect_files
    from bug_localization.aggregation import aggregate_chunk_scores
    from run_ab_structure_c500 import mixed_ids
    p,rows=load(out);rows=[r for r in rows if shard(r,'retrieve',p['workers'])==worker]
    reference=read(CACHE/'model.json');encoder=CachedCorpusEmbedder(ROOT,p['semantic'],reference)
    cache=RoutingChunkCache(ROOT,encoder.tokenizer,p['cached_semantic'],reference['fingerprint'])
    identity={'query_encoder':encoder.identity,'cached_encoder':reference,'policy':p['cache_policy']}
    save(out/f'embedding_identity_worker{worker}.json',identity)
    groups=defaultdict(list)
    for row in rows:groups[(row['repository'],row['before_fix_sha'])].append(row)
    symbols={};completed=0
    for (repo,commit),items in groups.items():
        pending=[]
        for row in items:
            gp=out/'generation'/f"{row['position']:04d}.json";generated=read(gp)
            if sha256_file(gp)!=gp.with_suffix('.sha256').read_text().strip():raise ValueError('Generation changed')
            target=out/'inputs'/gp.name;sig=fingerprint([row,p['structure'],identity,sha256_file(gp)])
            if checked_resume(target,sig) is not None:completed+=1;continue
            if generated['status']!='ok':
                checkpoint(target,{'status':'failed','error':generated.get('generation_error',generated.get('error'))},sig);completed+=1;continue
            pending.append((row,generated,sig,target))
        if not pending:continue
        source,manifest=get_snapshot(ROOT,repo,commit)
        documents,skipped=collect_files(source,manifest,p['base']);chunks=[]
        for d in documents:
            cc,_=cache.get(d,'blagent_ast');chunks.extend(cc)
        encoder.required_cached=True;vectors=encoder.encode([c['embedding_text'] for c in chunks]);norms=np.linalg.norm(vectors,axis=1)
        lookup={c['chunk_id']:c for c in chunks};candidate_paths={d['file_path'] for d in documents}
        for row,generated,sig,target in pending:
            ranks=[];query_info=None
            for text,require in ((row['body'],True),(generated['query'],False)):
                encoder.required_cached=require;query,info=encoder.query(text)
                cos=(vectors@query)/(norms*np.linalg.norm(query))
                chunk_scores=[{'file_path':c['file_path'],'chunk_id':c['chunk_id'],'cosine_similarity':float(v)} for c,v in zip(chunks,cos)]
                ranking=aggregate_chunk_scores(chunk_scores,.1)['max'];ranks.append([{**r,'score':r['score']+1} for r in ranking])
                if query_info is None:query_info=info
            a,b=ranks;pool={r['file_path'] for ranking in (a[:50],b[:50]) for r in ranking};ids=mixed_ids(sorted(pool),a,b)
            anchor,matches=structure(row['body'],pool,source,manifest,symbols)
            prefix='Instruct: '+p['semantic']['query_instruction']+'\nQuery: '
            if not query_info['embedding_text'].startswith(prefix):raise ValueError('Original query wrapper mismatch')
            value={'status':'ok','repository':repo,'before_fix_sha':commit,'position':row['position'],
                'a':a,'b':b,'anchor':anchor,'matches':matches,'query':query_info['embedding_text'][len(prefix):],
                'query_info':query_info,'ids':ids,'documents':[lookup[c] for f in sorted(ids) for c in ids[f]],
                'snapshot_sha256':fingerprint(manifest),'missing_gold':sorted(set(row['gold'])-candidate_paths),
                'file_count':len(documents),'chunk_count':len(chunks),'candidate_extensions':dict(Counter(Path(x).suffix.lower() for x in candidate_paths)),
                'structure_languages':dict(Counter(m['language'] for m in matches.values())),
                'structure_parse_error_files':sum(m['parse_has_error'] for m in matches.values()),
                'code_vectors_sha256':hashlib.sha256(vectors.astype('<f4').tobytes()).hexdigest()}
            checkpoint(target,value,sig);completed+=1
            progress(out,'retrieve',worker,completed,len(rows),position=row['position'],old_vector_hits=encoder.old_hits,new_query_vectors=encoder.misses)
            print('retrieval',worker,completed,len(rows),'position',row['position'],flush=True)
    encoder.close();progress(out,'retrieve',worker,completed,len(rows))


def rerank(out,worker):
    from bug_localization.reranking import LocalReranker
    from bug_localization.evidence_packets import file_packets
    p,rows=load(out);rows=[r for r in rows if shard(r,'rerank',p['workers'])==worker];model=None
    for done,row in enumerate(rows,1):
        ip=out/'inputs'/f"{row['position']:04d}.json";item=read(ip)
        if sha256_file(ip)!=ip.with_suffix('.sha256').read_text().strip():raise ValueError('Retrieval input changed')
        target=out/'scores'/ip.name;sig=fingerprint([sha256_file(ip),p['reranker'],p['joint_reranker']])
        if checked_resume(target,sig) is None:
            if item['status']!='ok':checkpoint(target,{'status':'failed','error':item.get('error')},sig)
            else:
                if model is None:
                    model=LocalReranker(ROOT,p['reranker']);save(out/f'reranker_identity_worker{worker}.json',model.identity)
                start=time.monotonic();model.config=p['reranker'];values=model.score(item['query'],[d['embedding_text'] for d in item['documents']])
                chunks={d['chunk_id']:v['score'] for d,v in zip(item['documents'],values)}
                packets=file_packets(item['documents']);model.config=p['joint_reranker'];values=model.score(item['query'],[d['document'] for d in packets])
                checkpoint(target,{'status':'ok','max':{f:max(chunks[c] for c in ids) for f,ids in item['ids'].items()},
                    'joint':{d['file_path']:v['score'] for d,v in zip(packets,values)},'chunk_scores':chunks,'seconds':time.monotonic()-start},sig)
        progress(out,'rerank',worker,done,len(rows),position=row['position']);print('rerank',worker,done,len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','generate','retrieve','rerank'],required=True);parser.add_argument('--worker',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    if args.stage=='prepare':prepare(args.output.resolve())
    else:globals()[args.stage](args.output.resolve(),args.worker)
