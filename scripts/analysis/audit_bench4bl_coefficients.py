"""Independently reconstruct frozen Bench4BL test rankings and metrics."""
import argparse
import json
from pathlib import Path
import sys
import math
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_bench4bl_coefficients import load,read,save
from bug_localization.snapshot import sha256_file


def rank(item,scores,coef,family):
    if item['status']!='ok':return []
    alpha,gamma,beta,weight=coef
    norm=[];ranks=[]
    for rows in (item['a'],item['b']):
        hi,lo=rows[0]['score'],rows[min(49,len(rows)-1)]['score']
        norm.append({r['file_path']:0. if hi==lo else min(1.,max(0.,(r['score']-lo)/(hi-lo))) for r in rows})
        ranks.append({r['file_path']:r['rank'] for r in rows})
    prior={f:alpha*norm[0][f]+(1-alpha)*norm[1][f]+gamma*e for f,e in item['anchor'].items()}
    ab=sorted(prior,key=lambda f:(-prior[f],ranks[1][f],ranks[0][f],f))[:50]
    base=sorted(ab,key=lambda f:(-scores['max'][f],ab.index(f)))
    if family=='raw':combined={f:(1-beta)*scores['max'][f]+beta*scores['joint'][f]+weight*prior[f] for f in base[:10]}
    elif family=='normalized':
        signals=[]
        for name in ('max','joint'):
            hi,lo=max(scores[name].values()),min(scores[name].values())
            signals.append({f:0. if hi==lo else (value-lo)/(hi-lo) for f,value in scores[name].items()})
        combined={f:(1-weight)*((1-beta)*signals[0][f]+beta*signals[1][f])+weight*prior[f]/(1+gamma) for f in base[:10]}
    else:raise ValueError('Unknown score family')
    result=sorted(base[:10],key=lambda f:(-combined[f],base.index(f)))+base[10:]
    if set(result[:10])!=set(base[:10]) or result[10:]!=base[10:]:raise ValueError('Head/tail invariant failed')
    return result


def metrics(order,gold):
    if len(order)!=len(set(order)):raise ValueError('Duplicate file')
    gold=set(gold);hits=[i for i,f in enumerate(order[:10],1) if f in gold];h50=len(set(order[:50])&gold)
    return {'MAP@10':sum(j/i for j,i in enumerate(hits,1))/len(gold),'MRR@10':1/hits[0] if hits else 0.,
        'Top1':float(1 in hits),'Top5':float(any(i<=5 for i in hits)),'Top10':float(bool(hits)),
        'Recall@10':len(hits)/len(gold),'Top50':float(h50>0),'Recall@50':h50/len(gold)}


def main(out):
    _,rows=load(out);analysis=out/'analysis';source_hashes={str(p):sha256_file(p) for p in analysis.glob('*') if p.is_file()}
    choice=read(analysis/'frozen_choice.json');summaries=read(analysis/'summary.json');saved=read(analysis/'test_per_report.json')
    transfer=read(out/'historical_transfer.json');p=read(out/'protocol.json')
    expected={'default':('raw',p['default_coefficients']),'raw_selected':('raw',choice['fitted']['raw']),
        'normalized_selected':('normalized',choice['fitted']['normalized']),
        'strategy':(choice['strategy']['family'],choice['strategy']['coefficients']),
        'raw_transfer':('raw',p['historical_raw_transfer']),'normalized_transfer':('normalized',transfer['normalized'])}
    label_rows={r['position']:r for r in rows};totals=defaultdict(lambda:defaultdict(float));checks=0;hashes=0
    if len(saved)!=sum(r['partition']=='test' for r in rows):raise ValueError('Test denominator changed')
    for row in rows:
        for part in ('generation','inputs','scores'):
            path=out/part/f"{row['position']:04d}.json"
            if sha256_file(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Changed checkpoint')
            hashes+=1
    for row in saved:
        meta=label_rows[row['position']]
        if meta['partition']!='test' or meta['gold']!=row['gold']:raise ValueError('Label/split mismatch')
        item=read(out/'inputs'/f"{row['position']:04d}.json");scores=read(out/'scores'/f"{row['position']:04d}.json")
        for name,method in row['methods'].items():
            family,coefs=expected[name]
            if family!=method['family'] or coefs!=method['coefficients']:raise ValueError('Non-frozen test coefficient')
            order=rank(item,scores,coefs,family);values=metrics(order,row['gold'])
            if order!=method['ranking'] or any(abs(values[k]-method['metrics'][k])>1e-12 for k in values):raise ValueError('Independent reconstruction differs')
            for key,value in values.items():totals[name][key]+=value
            checks+=1
    for name,values in totals.items():
        if any(abs(value/len(saved)-summaries[name][key])>1e-12 for key,value in values.items()):raise ValueError('Summary mismatch')
    if any(sha256_file(Path(path))!=checksum for path,checksum in source_hashes.items()):raise ValueError('Original analysis changed')
    save(out/'independent_audit.json',{'status':'passed','checkpoint_hashes':hashes,'test_method_rankings':checks,
        'test_reports':len(saved),'raw_and_normalized_scalar_reconstruction':True,'all_gold_and_failures_retained':True,
        'analysis_unchanged':True,'frozen_choice_sha256':sha256_file(analysis/'frozen_choice.json')})
    print('Independent audit passed',checks,'rankings',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);main(parser.parse_args().run.resolve())
