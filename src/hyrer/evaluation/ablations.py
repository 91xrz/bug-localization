"""Minimal reproductions of the retained route, evidence and score controls."""
from hyrer.pipeline import prepare_abc, retrieval
from hyrer.retrieval.candidates import test_role, _scale
from hyrer.retrieval.structure import normalize


def b_candidates(rows):
    paths=[r['file_path'] for r in rows if not test_role(r['file_path'])][:50]
    if not paths:
        return [],{}
    normalized=normalize(rows)
    scores={p:normalized[p] for p in paths}
    if not any(scores.values()):
        scores=_scale({r['file_path']:r['score'] for r in rows},paths)
    paths=sorted(paths,key=lambda p:-scores[p])
    return paths,_scale(scores,paths)


def prepare_variant(source, route='AB', blocks='C3'):
    if route not in ('AB','A','A_filtered','B') or blocks not in ('C1','C2','C3'):
        raise ValueError('Unknown route or evidence selection')
    if route=='AB' and blocks=='C3':
        return prepare_abc(source)
    if source['status']=='failed' and route not in ('A','A_filtered'):
        return dict(status='failed',query='',paths=[],prior={},documents=[],B=[])
    a=retrieval(source['scores'],0)
    aid={r['file_path']:r['top_chunk_ids'] for r in a}
    b=retrieval(source['scores'],1) if source['status']=='ok' else []
    bid={r['file_path']:r['top_chunk_ids'] for r in b}
    if route=='A':
        paths=list(aid)[:50]; prior=normalize(a); blocks='C1'
    elif route=='A_filtered':
        paths,prior=b_candidates(a); blocks='C1'
    elif route=='B':
        paths,prior=b_candidates(b); blocks='C2'
    else:
        prepared=prepare_abc(source); paths,prior=prepared['paths'],prepared['prior']
    lookup={d['chunk_id']:d for d in source['documents']}
    if len(lookup)!=len(source['documents']):
        raise ValueError('Duplicate evidence IDs')
    documents=[]
    for path in paths:
        ids=aid[path] if blocks=='C1' else bid[path]
        if blocks=='C3':ids=list(dict.fromkeys(aid[path][:1]+bid[path]))[:3]
        for cid in ids:
            if cid not in lookup or lookup[cid]['file_path']!=path:
                raise ValueError('Variant requires the full matching AST64 evidence inventory')
            documents.append(lookup[cid])
    return dict(status='ok',query=source['query'],paths=paths,prior={p:prior[p] for p in paths},
                documents=documents,candidate_policy=route)


def component_rankings(inp, rec):
    from hyrer.reranking.inference import replay
    replay(inp,rec)
    order,z,u=rec['order'],rec['z'],rec['u']
    p=inp['prior']
    weights={'Max':(1,0,0),'Joint':(0,1,0),'Prior':(0,0,1),
             'Max+Prior':(1,0,4),'Max+Joint':(.75,.25,0),
             'Joint+Prior':(0,.25,4),'E5':(.75,.25,4)}
    return {name:sorted(order[:10],key=lambda f:-(a*z[f]+b*u[f]+c*p[f]))+order[10:]
            for name,(a,b,c) in weights.items()}
