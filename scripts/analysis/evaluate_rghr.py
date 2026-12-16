"""Fixed-denominator offline evaluation and leave-one-project-out reselection."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from rghr_prepare import OUT,BUNDLE,read,save,sha,CFG
from bug_localization.bm25 import ranking_metrics

FIELDS = ['MAP','MRR','Top1','Top5','Top10','Top50','Recall10','Recall50']


def metrics(paths, gold):
    if len(paths)>50 or len(paths)!=len(set(paths)):
        raise ValueError('Invalid output')
    m=ranking_metrics(paths,gold,10)
    coverage=len(set(paths)&gold)
    return [m['average_precision_at_k'],m['reciprocal_rank_at_k'],m['top_1'],m['top_5'],
            m['top_10'],int(coverage>0),m['recall_at_k'],coverage/len(gold)]


def summarize(runs, split, candidates=None):
    rows=read(OUT/f'{split}.json')
    labels={s['position']:s for s in read(BUNDLE/f"splits/{'train' if split=='pilot' else split}.json")}
    repos=np.array([m['repository'] for m in rows])
    table=defaultdict(list)
    for m in rows:
        n=m['position']
        gold=set(labels[n]['gold'])
        if any(labels[n][k]!=m[k] for k in ['repository','before_fix_sha','issue_id','dataset_row']):
            raise ValueError('Identity mismatch')
        for j, run in enumerate(runs):
            p=OUT/f'rankings/{run}/{n:04d}.json'
            if sha(p)!=p.with_suffix('.sha256').read_text().strip():
                raise ValueError('Changed prediction')
            pred=read(p)
            if pred['meta']!=m or pred['status'] not in ('ok','failed'):
                raise ValueError('Incomplete prediction')
            for method, values in pred['methods'].items():
                if method=='B0' and j>0:
                    continue
                if candidates and method!='B0' and method not in candidates:
                    continue
                table[method].append([metrics(values[s],gold) for s in ('B','AB')])
    if any(len(v)!=len(rows) for v in table.values()) or (candidates and set(candidates)-table.keys()):
        raise ValueError('Mismatched method coverage')
    data={k:np.array(v) for k,v in table.items()}
    base=data['B0']
    result={}
    for name,x in data.items():
        report={}
        for i,s in enumerate(['B','AB']):
            d=x[:,i,0]-base[:,i,0]
            report[s]=dict(zip(FIELDS,x[:,i].mean(axis=0).tolist()))
            project={str(k):float(d[repos==k].mean()) for k in sorted(set(repos))}
            report[s].update(delta=float(d.mean()),macro=float(np.mean(list(project.values()))),
                             wins=int(sum(d>1e-12)),losses=int(sum(d< -1e-12)),projects=project,
                             corrected=int(np.sum(x[:,i,2]>base[:,i,2])),broken=int(np.sum(x[:,i,2]<base[:,i,2])))
        result[name]=report
    if split=='test':
        # This split only describes the locked pair. Never fit a new selector.
        lock=read(OUT/'freeze.json')
        if (runs!=[lock['run']] or candidates!=[lock['method']]
                or sha(OUT/'test.json')!=lock['test_sha256'] or len(rows)!=1294):
            raise ValueError('Wrong confirmation selection')
        return {'runs':runs,'split':split,'reports':len(rows),'methods':result,
                'confirmed':lock['method'],'lock_sha256':sha(OUT/'freeze.json')}
    def select(mask):
        scores={k:v[mask].mean(axis=0) for k,v in data.items()}
        eligible=[k for k,v in scores.items() if (v[:,7]>=scores['B0'][:,7]-CFG['recall_tolerance']).all()
                  and v[0,0]>=scores['B0'][0,0]-1e-12]
        return min(eligible,key=lambda k:(-scores[k][1,0],-scores[k][0,0],k))
    folds={}
    combined=np.zeros_like(base)
    for repo in sorted(set(repos)):
        pick=select(repos!=repo)
        combined[repos==repo]=data[pick][repos==repo]
        folds[str(repo)]={'selected':pick,'n':int(sum(repos==repo)),
                         'AB_delta':float((data[pick]-base)[repos==repo,1,0].mean())}
    return {'runs':runs,'split':split,'reports':len(rows),'methods':result,'selected':select(np.ones(len(rows),bool)),
            'folds':folds,'out_of_fold_AB_delta':float((combined-base)[:,1,0].mean())}


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',nargs='+',required=True)
    ap.add_argument('--split',choices=['pilot','train','validation','test'],required=True)
    ap.add_argument('--methods',nargs='+')
    ap.add_argument('--name')
    args=ap.parse_args()
    if args.split=='test':
        lock=read(OUT/'freeze.json')
        if args.run!=[lock['run']] or args.methods!=[lock['method']]:
            raise ValueError('Confirmation scope')
    report=summarize(args.run,args.split,args.methods)
    name=args.name or '+'.join(args.run)
    save(OUT/'evaluation'/f'{name}_{args.split}.json',report)
    for k,r in report['methods'].items():
        print('%25s'%k,*['%.6f'%r[s][m] for s,m in [('B','MAP'),('AB','MAP'),('AB','delta'),('AB','macro'),
              ('AB','Top1'),('AB','Recall50')]],r['AB']['wins'],r['AB']['losses'])
    if args.split!='test':
        print(report['selected'],report['out_of_fold_AB_delta'])
