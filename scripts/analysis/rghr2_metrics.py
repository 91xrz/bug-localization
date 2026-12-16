"""Offline labels and paired evaluation. Forbidden from opening the SWE test split."""
import argparse
import ast
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from rghr2_data import CFG, ROOT, OUT, EXTERNAL, INTERNAL, read, check, sha, save, ident, manifest
from rghr_statistics import measures, vector, inference, holm, BUNDLE
from bug_localization.rghr import test_role

def labels(split,rows):
    if split in INTERNAL:
        label_rows=read(BUNDLE/'splits'/('train.json' if split=='pilot' else split+'.json'))
        lookup={r['position']:r for r in label_rows}
        for m in rows:
            check(all(lookup[m['position']][k]==v for k,v in m.items() if k!='query_sha256'),'Unpaired SWE report')
        return [set(lookup[m['position']]['gold']) for m in rows]
    check(split in EXTERNAL,'Unknown dataset')
    import pyarrow as pa
    folder='lca_py_formatted' if split=='lca' else 'BeetleBox'
    path,=list((ROOT/'datasets'/folder/'test').glob('*.arrow'))
    table=pa.ipc.open_stream(pa.memory_map(str(path))).read_all().select(['issue_id','repo_name','before_fix_sha','updated_files'])
    result=[]
    for m in rows:
        row=table.slice(m['dataset_row'],1).to_pylist()[0]
        check(row['repo_name']==m['repository'] and row['issue_id']==m['issue_id'] and
              row['before_fix_sha']==m['before_fix_sha'],'External pairing')
        result.append(set(ast.literal_eval(row['updated_files'])))
    return result

def predictions(split,run):
    rows=manifest(split)
    preds=[]
    for m in rows:
        f=OUT/'rankings'/run/(ident(split,m)+'.json')
        check(sha(f)==f.with_suffix('.sha256').read_text().strip(),'Changed prediction')
        x=read(f)
        check(x['meta']==m and x['status']=='ok','Prediction identity')
        methods=x['methods']
        check(not preds or methods.keys()==preds[0].keys(),'Arms')
        for v in methods.values():
            check(set(v['B'])==set(methods['B0']['B']) and set(v['AB'])==set(v['prior']) and
                  all(0<len(v[k])==len(set(v[k]))<=50 for k in ('B','AB')),'Budget')
        preds.append(methods)
    return rows,preds,labels(split,rows)

def summary(rows,preds,gold):
    check(len(rows)==len(preds)==len(gold) and all(gold),'Denominator')
    output={}
    for name in preds[0]:
        output[name]={}
        for stage in ['B','AB']:
            ranks=[r[name][stage] for r in preds]
            v=np.array([measures(r,g) for r,g in zip(ranks,gold)])
            if name=='B0':
                ref=v.copy()
            else:
                ref=base[stage]
            d=v-ref
            ap=d[:,0]
            projects={p:float(np.mean([a for a,m in zip(ap,rows) if m['repository']==p])) for p in sorted(set(m['repository'] for m in rows))}
            stats=dict(means=vector(v.mean(axis=0)),delta=vector(d.mean(axis=0)),
                       wins=int((ap>1e-12).sum()),losses=int((ap< -1e-12).sum()),
                       ties=int((abs(ap)<=1e-12).sum()),macro=float(np.mean(list(projects.values()))),projects=projects,
                       top1_fixed=int((d[:,2]>0).sum()),top1_lost=int((d[:,2]<0).sum()),
                       rank_changed=sum(x!=r['B0'][stage] for x,r in zip(ranks,preds)),
                       values=v.tolist())
            output[name][stage]=stats
            if name=='B0':
                if stage=='B': base={}
                base[stage]=v
    return output

def compare(report,rows,pairs):
    repos=[m['repository'] for m in rows]
    result={}
    for first,ref in pairs:
        for stage in ('B','AB'):
            a,b=(np.array(report[name][stage]['values']) for name in (first,ref))
            d=(a-b)[:,0]
            result[f'{first}-{ref}-{stage}']=inference(d,repos,seed=CFG['seed'],repetitions=CFG['repetitions'])
    holm(result.values())
    return result

def evaluate(split,run):
    rows,preds,gold=predictions(split,run)
    out=summary(rows,preds,gold)
    save(OUT/'evaluation'/f'{run}_{split}.json',dict(n=len(rows),methods=out))
    print(split,len(rows),run,'B MAP / AB MAP / AB recall50 / wins losses / AB macro delta')
    for key,v in out.items():
        b,t=v['B'],v['AB']
        print('%-17s %.6f %.6f %.6f %3d %3d %+.5f'%(key,b['means']['MAP@10'],t['means']['MAP@10'],t['means']['Recall@50'],t['wins'],t['losses'],t['macro']))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('run')
    a.add_argument('splits',nargs='+',choices=tuple(CFG['reports']))
    opts=a.parse_args()
    for split in opts.splits:evaluate(split,opts.run)
