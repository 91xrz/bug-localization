"""Trace every gold path and top prediction to retrieval, admission and fusion."""
from collections import defaultdict

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from .common import check, WORK
from .infer import MAIN, PRED, case_path
from .retrieve import DEST, paths


def evidence_rows(data):
    audited = {r['position']:r for r in read_json(WORK/'inventory/label-audit.json.gz')
               if r['split']==data.split}
    proofs = read_json(DEST/'S3'/data.split/'complete.json')['rows']
    scores = read_json(PRED/'S3'/data.split/MAIN/'complete.json')['case_sha256']
    for i,(ref,proof,checksum) in enumerate(zip(data.refs,proofs,scores,strict=True)):
        raw, inp = paths('S3',data.split,ref['dataset_row'])
        source = case_path('S3',data.split,MAIN,ref)
        check(sha256_file(raw) == proof['raw'] and sha256_file(inp) == proof['candidate']
              and sha256_file(source) == checksum, source)
        raw = read_json(raw)
        inp = read_json(inp)['input']
        prediction = read_json(source)['prediction']
        top = raw['rankings']['max']
        a = {p:rank for rank,(p,_) in enumerate(top,1)}
        mx = {p:rank for rank,p in enumerate(prediction['order'],1)}
        final = {p:rank for rank,p in enumerate(prediction['ranking'],1)}
        check(data.cases['Full'][i]['ranking'] == prediction['ranking'] and
              inp['paths'] == data.cases['A'][i]['ranking'], source)
        documents = defaultdict(list)
        for d,value in zip(inp['documents'],prediction['chunks'],strict=True):
            documents[d['file_path']].append((d['chunk_id'],value))
        original = audited[ref['position']]
        labels = ref['gold']
        chosen = dict.fromkeys(labels + inp['paths'][:1] + prediction['order'][:1] + prediction['ranking'][:1])
        for path in chosen:
            z = prediction['z'].get(path)
            u = prediction['u'].get(path)
            p = inp['prior'].get(path)
            value = .75*z+.25*u+4*p if u is not None else None
            selected = documents[path]
            scope = ('missing' if path in original['missing'] else
                     'other' if path in original['other'] else
                     'test_role' if path in original['filtered'] else
                     'outside_pool' if path not in mx else
                     'outside_head' if path not in prediction['u'] else 'head')
            check((path in a) == (scope not in ('missing','other','test_role'))
                  and (path in mx) == bool(selected) == (path in final)
                  and (u is None) == (mx.get(path,51)>10)
                  and (not selected or max(x[1] for x in selected)==z), (ref['position'],path))
            yield dict(position=ref['position'],dataset_row=ref['dataset_row'],repository=ref['repository'],
                       issue_id=ref['issue_id'], path=path, gold=int(path in labels), scope=scope,
                       A_rank=a.get(path), Max_rank=mx.get(path), Full_rank=final.get(path),
                       cosine=top[a[path]-1][1] if path in a else None, z=z, u=u, p=p, fused=value,
                       selected_ids=[x[0] for x in selected], selected_logits=[x[1] for x in selected])
