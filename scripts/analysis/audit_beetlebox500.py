"""Independent audit of fixed full-cohort and reserved-validation BeetleBox results."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments'),str(ROOT/'scripts/analysis')]
from run_beetlebox500 import load,read,save
from audit_bench4bl_coefficients import rank,metrics
from bug_localization.snapshot import sha256_file


def audit(out):
    p,rows=load(out);analysis=out/'analysis';choice=read(analysis/'frozen_choice.json');v=read(analysis/'verification.json')
    if sha256_file(analysis/'frozen_choice.json')!=v['choice_sha256']:raise ValueError('Frozen choice changed')
    records=read(analysis/'per_report.json');summary=read(analysis/'summary.json')
    if len(records)!=len(rows):raise ValueError('Report denominator changed')
    checks=0;hashes=0;totals=defaultdict(lambda:defaultdict(float));val_totals=defaultdict(lambda:defaultdict(float));val_n=0
    default=p['default_coefficients'];a,g,b,w=default
    coefs={'Max_C':[a,g,0,0],'joint_without_prior':[a,g,b,0],'prior_without_joint':[a,g,0,w],'ABC_default':default}
    before={str(f):sha256_file(f) for f in analysis.iterdir() if f.is_file()}
    for meta,record in zip(rows,records):
        for key in ('position','dataset_row','repository','issue_id','before_fix_sha','partition','gold'):
            if meta[key]!=record[key]:raise ValueError('Report identity/label mismatch')
        for part in ('generation','inputs','scores'):
            path=out/part/f"{meta['position']:04d}.json"
            if sha256_file(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Checkpoint changed')
            hashes+=1
        item=read(out/'inputs'/f"{meta['position']:04d}.json");scores=read(out/'scores'/f"{meta['position']:04d}.json")
        if item['status']!=scores['status'] or item['status']!=record['status']:raise ValueError('Status changed')
        orders={}
        if item['status']=='ok':
            if any(item[k]!=meta[k] for k in ('position','repository','before_fix_sha')):raise ValueError('Source identity mismatch')
            orders['A']=[r['file_path'] for r in item['a'][:50]];orders['B']=[r['file_path'] for r in item['b'][:50]]
            # Independently derive the AB score and tie rules.
            normalized=[];ranks=[]
            for rs in (item['a'],item['b']):
                hi,lo=rs[0]['score'],rs[min(49,len(rs)-1)]['score']
                normalized.append({r['file_path']:0. if hi==lo else min(1.,max(0.,(r['score']-lo)/(hi-lo))) for r in rs})
                ranks.append({r['file_path']:r['rank'] for r in rs})
            prior={f:a*normalized[0][f]+(1-a)*normalized[1][f]+g*e for f,e in item['anchor'].items()}
            orders['AB']=sorted(prior,key=lambda f:(-prior[f],ranks[1][f],ranks[0][f],f))[:50]
        else:orders.update(A=[],B=[],AB=[])
        for name,coef in coefs.items():orders[name]=rank(item,scores,coef,'raw')
        for name,order in orders.items():
            expected=record['fixed'][name];m=metrics(order,meta['gold'])
            if order!=expected['ranking'] or any(abs(m[k]-expected['metrics'][k])>1e-12 for k in m):raise ValueError('Fixed ranking/metric reconstruction differs')
            for key,value in m.items():totals[name][key]+=value
            checks+=1
        if meta['partition']=='validation':
            val_n+=1
            for key,value in record['fixed']['ABC_default']['metrics'].items():val_totals['default'][key]+=value
            for name in ('selected','development_best_candidate'):
                expected=record['adjustments'][name]
                if expected['coefficients']!=choice[name]:raise ValueError('Non-frozen adjustment')
                order=rank(item,scores,choice[name],'raw');m=metrics(order,meta['gold'])
                if order!=expected['ranking'] or any(abs(m[k]-expected['metrics'][k])>1e-12 for k in m):raise ValueError('Adjusted ranking differs')
                for key,value in m.items():val_totals[name][key]+=value
                checks+=1
        elif 'adjustments' in record:raise ValueError('Tuned development results presented as testing')
    for name,values in totals.items():
        if any(abs(total/len(rows)-summary['fixed_all500'][name][key])>1e-12 for key,total in values.items()):raise ValueError('Full-cohort summary differs')
    for name,values in val_totals.items():
        if any(abs(total/val_n-summary['reserved_validation'][name][key])>1e-12 for key,total in values.items()):raise ValueError('Validation summary differs')
    if any(sha256_file(Path(f))!=h for f,h in before.items()):raise ValueError('Analysis changed during audit')
    save(out/'independent_audit.json',{'status':'passed','reports':len(rows),'validation':val_n,'checkpoint_hashes':hashes,
        'independent_method_rankings':checks,'fixed500_and_reserved_adjustment_scopes_verified':True,
        'source_and_label_identity_verified':True,'frozen_choice_sha256':sha256_file(analysis/'frozen_choice.json')})
    print('Independent audit passed',checks,'rankings',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);audit(parser.parse_args().run.resolve())
