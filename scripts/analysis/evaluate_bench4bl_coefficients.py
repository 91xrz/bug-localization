"""Grouped development selection, stability, then untouched Bench4BL test projects."""
import argparse
from collections import Counter
import csv
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_bench4bl_coefficients import load,read,save,fingerprint
from bug_localization.snapshot import sha256_file
from bug_localization import coefficient_search as raw
from bug_localization import normalized_fusion as bounded
from bug_localization.paired_statistics import inference


def grids(p):
    ab=list(itertools.product(p['ab_alphas'],p['anchor_weights']))
    cc={name:list(itertools.product(p['packet_weights'],p[key])) for name,key in
        [('raw','raw_prior_weights'),('normalized','normalized_prior_weights')]}
    coefficients={name:[a+c for a in ab for c in pairs] for name,pairs in cc.items()}
    return ab,cc,coefficients


def best(values,coefficients,default):
    return min(range(len(coefficients)),key=lambda i:(-float(values[i]),tuple(coefficients[i])!=tuple(default),sum(coefficients[i]),coefficients[i]))


def read_case(folder,position):
    paths=[folder/part/f'{position:04d}.json' for part in ('inputs','scores')]
    for path in paths:
        if sha256_file(path)!=path.with_suffix('.sha256').read_text().strip():raise ValueError('Changed scored checkpoint')
    x,y=[read(p) for p in paths]
    if x['status']!=y['status']:raise ValueError('Scoring status mismatch')
    if x['status']!='ok':return {'status':'failed'}
    case={**{k:x[k] for k in ('status','a','b','anchor')},**{k:y[k] for k in ('max','joint')}}
    raw.validate_case(case)
    if set(y['chunk_scores'])!={d['chunk_id'] for d in x['documents']}:raise ValueError('Missing chunk scores')
    if any(max(y['chunk_scores'][cid] for cid in ids)!=y['max'][path] for path,ids in x['ids'].items()):raise ValueError('Max score mismatch')
    return case


def historical_transfer(out):
    p,_=load(out);ab,cc,coeff=grids(p);source=ROOT/p['historical_source']
    target=out/'historical_transfer.json'
    if target.exists():raise ValueError('Historical transfer already frozen')
    oldplan=read(source/'selection.json');means={};provenance={}
    for dataset,rows in oldplan.items():
        selected=[r for r in rows if r['partition']=='development'];total=np.zeros(len(coeff['normalized']))
        for row in selected:
            case=read_case(source/dataset,row['position'])
            values,_=bounded.evaluate_grid(case,row['gold'],ab,cc['normalized']);total+=values[:,0]
            for part in ('inputs','scores'):
                path=source/dataset/part/f"{row['position']:04d}.json";provenance[str(path)]=sha256_file(path)
        means[dataset]=total/len(selected)
    average=np.mean(list(means.values()),axis=0);chosen=best(average,coeff['normalized'],(.5,.5,.5,1/3))
    save(target,{'normalized':coeff['normalized'][chosen],'normalized_effective_weights':bounded.weights(coeff['normalized'][chosen]),
        'raw':p['historical_raw_transfer'],'selection':'Equal dataset mean MAP on historical development only, before Bench4BL scoring/evaluation',
        'historical_development_MAP':{k:float(v[chosen]) for k,v in means.items()},
        'sources_sha256':provenance,'created_unix':time.time(),'analysis_code_sha256':sha256_file(Path(__file__)),
        'normalized_code_sha256':sha256_file(ROOT/'src/bug_localization/normalized_fusion.py')})
    target.with_suffix('.sha256').write_text(sha256_file(target)+'\n')
    print('Historical transfer frozen',coeff['normalized'][chosen],flush=True)


def grouped_selection(matrices,folds,coefficients,defaults):
    """No test observations are accepted by this function."""
    folds=np.asarray(folds)
    default_index=coefficients['raw'].index(tuple(defaults['raw']))
    oof={'default':matrices['raw'][:,default_index,0].copy(),
         'raw':np.zeros(len(folds)),'normalized':np.zeros(len(folds))}
    decisions=[]
    for fold in sorted(set(folds)):
        train=folds!=fold;valid=~train
        if not train.any() or not valid.any():raise ValueError('Empty development fold')
        choices={}
        for family,m in matrices.items():
            index=best(m[train,:,0].mean(axis=0),coefficients[family],defaults[family])
            oof[family][valid]=m[valid,index,0]
            choices[family]={'coefficients':coefficients[family][index],'training_n':int(train.sum()),
                             'validation_n':int(valid.sum()),'fold_MAP':float(oof[family][valid].mean())}
        decisions.append({'fold':int(fold),'choices':choices})
    priority={'default':0,'normalized':1,'raw':2}
    family=min(oof,key=lambda k:(-float(oof[k].mean()),priority[k]))
    final={k:coefficients[k][best(m[:,:,0].mean(axis=0),coefficients[k],defaults[k])] for k,m in matrices.items()}
    return {'selected_family':family,'fitted':final,'OOF_MAP':{k:float(v.mean()) for k,v in oof.items()},'folds':decisions}


def stability(matrix,rows,coefficients,default):
    rng=np.random.default_rng(20261125);projects=sorted({r['repository'] for r in rows})
    means=matrix[:,:,0].mean(axis=0);chosen=best(means,coefficients,default)
    groups=[np.array([i for i,r in enumerate(rows) if r['repository']==p]) for p in projects]
    totals=np.array([matrix[g,:,0].sum(axis=0) for g in groups]);sizes=np.array([len(g) for g in groups])
    frequencies=Counter()
    for _ in range(200):
        sample=rng.integers(0,len(groups),len(groups));v=totals[sample].sum(axis=0)/sizes[sample].sum()
        frequencies[best(v,coefficients,default)]+=1
    eligible=np.flatnonzero(means>=means[chosen]-.005-1e-12)
    ranges=np.asarray([coefficients[i] for i in eligible])
    return {'bootstrap_repetitions':200,'selection_frequencies':[
        {'coefficients':coefficients[i],'count':n} for i,n in frequencies.most_common(20)],
        'development_maximum':float(means[chosen]),'best_coefficients':coefficients[chosen],
        'within_0_005_count':len(eligible),'within_0_005_parameter_min':ranges.min(axis=0).tolist(),
        'within_0_005_parameter_max':ranges.max(axis=0).tolist(),
        'interpretation':'Descriptive selection stability, not a confidence region or a reason to use test labels'}


def statistics(differences,repositories):
    d=np.asarray(differences);groups=[np.flatnonzero(np.array(repositories)==p) for p in sorted(set(repositories))]
    sums=np.array([d[g].sum() for g in groups]);counts=np.array([len(g) for g in groups]);rng=np.random.default_rng(20261125)
    sample=rng.integers(0,len(groups),(5000,len(groups)))
    boot=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)
    if len(groups)<=18:
        bits=((np.arange(2**len(groups))[:,None]>>np.arange(len(groups)))&1)*2-1
        null=bits@sums/len(d);pv=float((np.abs(null)>=abs(d.mean())-1e-15).mean());method='exact project sign permutation'
    else:
        signs=rng.choice([-1,1],(20000,len(groups)));null=signs@sums/len(d)
        pv=float((1+(np.abs(null)>=abs(d.mean())-1e-15).sum())/(len(null)+1));method='project sign permutation Monte Carlo'
    base=inference(d,repositories,seed=20261125,repetitions=5000)
    return base|{'ci95_project_cluster_bootstrap':np.quantile(boot,[.025,.975]).tolist(),
        'primary_project_sign_p':pv,'primary_test':method,'project_count':len(groups)}


def summary(values,baseline):
    values=np.asarray(values);baseline=np.asarray(baseline)
    return {'n':len(values),**dict(zip(raw.METRICS,values.mean(axis=0).tolist())),
        'corrected_top1':int((values[:,2]>baseline[:,2]).sum()),'broken_top1':int((values[:,2]<baseline[:,2]).sum()),
        'AP_wins':int((values[:,0]>baseline[:,0]+1e-12).sum()),'AP_losses':int((values[:,0]<baseline[:,0]-1e-12).sum())}


def evaluate(out):
    p,rows=load(out);ab,cc,coeff=grids(p);analysis=out/'analysis';analysis.mkdir(exist_ok=False)
    tp=out/'historical_transfer.json';transfer=read(tp)
    if sha256_file(tp)!=tp.with_suffix('.sha256').read_text().strip():raise ValueError('Historical transfer changed')
    if transfer['analysis_code_sha256']!=sha256_file(Path(__file__)):raise ValueError('Analyzer changed after historical choice')
    save(analysis/'protocol.json',{'parent_sha256':sha256_file(out/'protocol.json'),'analysis_sha256':sha256_file(Path(__file__)),
        'historical_transfer_sha256':sha256_file(tp),'primary_metric':'MAP@10','family_selection':'Five project folds on development only',
        'primary_p':'Project sign permutation; requires exchangeable symmetric independent project contrasts',
        'five_primary_contrasts':['strategy','raw_selected','normalized_selected','raw_transfer','normalized_transfer']})
    development=[r for r in rows if r['partition']=='development'];test=[r for r in rows if r['partition']=='test']
    matrices={k:[] for k in coeff};ab_values=[];failures=Counter()
    for i,row in enumerate(development,1):
        item=read_case(out,row['position']);failures['development']+=item['status']!='ok'
        for family,library in [('raw',raw),('normalized',bounded)]:
            values,av=library.evaluate_grid(item,row['gold'],ab,cc[family]);matrices[family].append(values)
            for index in (0,len(coeff[family])-1):
                order,pool=library.rank(item,coeff[family][index])
                np.testing.assert_allclose(values[index],raw.metric(order,row['gold']),atol=1e-12,rtol=0)
            if family=='raw':ab_values.append(av)
        if i%50==0:print('Development grids',i,len(development),flush=True)
    matrices={k:np.stack(v) for k,v in matrices.items()};ab_values=np.stack(ab_values)
    defaults={'raw':tuple(p['default_coefficients']),'normalized':(.5,.5,.5,1/3)}
    selection=grouped_selection(matrices,[r['fold'] for r in development],coeff,defaults)
    ab_choice=ab[best(ab_values[:,:,0].mean(axis=0),ab,(.5,.5))]
    stability_results={k:stability(m,development,coeff[k],defaults[k]) for k,m in matrices.items()}
    chosen=selection['selected_family']
    strategy={'family':'raw','coefficients':defaults['raw']} if chosen=='default' else {'family':chosen,'coefficients':selection['fitted'][chosen]}
    choice=selection|{'strategy':strategy,'AB_initial_choice':ab_choice,'created_unix':time.time(),
        'test_metrics_read':False,'normalized_effective_weights':bounded.weights(selection['fitted']['normalized']),
        'historical_transfer':transfer['normalized'],'stability':stability_results}
    save(analysis/'frozen_choice.json',choice);choice_sha=sha256_file(analysis/'frozen_choice.json')
    for family,m in matrices.items():
        with (analysis/(family+'_development_grid.csv')).open('w',newline='') as handle:
            writer=csv.writer(handle);writer.writerow(['alpha','structure_ratio','packet_weight','prior_weight',*raw.METRICS])
            writer.writerows([*c,*v] for c,v in zip(coeff[family],m.mean(axis=0)))
    methods={'default':('raw',defaults['raw']),'raw_selected':('raw',selection['fitted']['raw']),
        'normalized_selected':('normalized',selection['fitted']['normalized']),
        'strategy':(strategy['family'],strategy['coefficients']),
        'raw_transfer':('raw',p['historical_raw_transfer']),'normalized_transfer':('normalized',transfer['normalized'])}
    values={k:[] for k in methods};ab_test={'default':[],'selected':[]};records=[]
    for row in test:
        item=read_case(out,row['position']);failures['test']+=item['status']!='ok'
        record={k:row[k] for k in ('position','repository','issue_id','before_fix_sha','source_revision_role','gold','unresolved_gold_count')}
        record['status']=item['status'];record['methods']={}
        for name,(family,coef) in methods.items():
            library=raw if family=='raw' else bounded;order,pool=library.rank(item,coef);v=raw.metric(order,row['gold']);values[name].append(v)
            record['methods'][name]={'family':family,'coefficients':coef,'ranking':order,'metrics':dict(zip(raw.METRICS,v.tolist()))}
            if name=='default':ab_test['default'].append(raw.metric(pool,row['gold']))
        _,pool=raw.rank(item,tuple(ab_choice)+(.25,4));ab_test['selected'].append(raw.metric(pool,row['gold']))
        records.append(record)
    summaries={k:summary(v,values['default']) for k,v in values.items()}
    summaries['AB_initial']={k:summary(v,ab_test['default']) for k,v in ab_test.items()};summaries['failures']=dict(failures)
    stats={k:statistics(np.asarray(values[k])[:,0]-np.asarray(values['default'])[:,0],[r['repository'] for r in test]) for k in methods if k!='default'}
    previous=0.
    for i,name in enumerate(sorted(stats,key=lambda k:stats[k]['primary_project_sign_p'])):
        previous=max(previous,min(1.,(len(stats)-i)*stats[name]['primary_project_sign_p']));stats[name]['holm_five_MAP_tests']=previous
    save(analysis/'summary.json',summaries);save(analysis/'statistics.json',stats);save(analysis/'test_per_report.json',records)
    save(analysis/'verification.json',{'status':'passed','reports':len(rows),'development':len(development),'test':len(test),
        'frozen_choice_sha256':choice_sha,'choice_unchanged':sha256_file(analysis/'frozen_choice.json')==choice_sha,
        'source_revision_role':'author release, not per-bug before-fix','full_candidate_replay':True,'all_labels_and_failures_retained':True})
    lines=['# Bench4BL系数选择结果','',
        f"783条、46项目；开发{len(development)}条/32项目，测试{len(test)}条/14项目。每项目最多20条；不是全9459条。源码为作者发布版本。",
        '',f"开发项目交叉验证选择的方案：{strategy}。",'',
        f"归一化候选的实际AB权重(A/B/E)：{choice['normalized_effective_weights']['AB']}；C权重(Z/U/P)：{choice['normalized_effective_weights']['C']}。",'',
        '| 方案 | 测试MAP@10 | Top1 | Top10 | ΔMAP | 校正p（项目置换） |','|---|---:|---:|---:|---:|---:|']
    for name in methods:
        m=summaries[name];s=stats.get(name,{})
        lines.append(f"| {name} | {m['MAP@10']:.6f} | {m['Top1']:.2%} | {m['Top10']:.2%} | {m['MAP@10']-summaries['default']['MAP@10']:+.6f} | {s.get('holm_five_MAP_tests',1):.6f} |")
    s=stats['strategy'];delta=summaries['strategy']['MAP@10']-summaries['default']['MAP@10']
    conclusion='所选方案在保留项目上优于默认，获得本批实验支持。' if delta>0 and s['holm_five_MAP_tests']<.05 else '本批保留项目尚未提供所选方案优于默认的显著证据，不能据此宣布最佳系数。'
    lines+=['',conclusion,'',
        '理论支持归一化与凸组合这一形式；具体数值由开发选参决定。完整开发网格、分折选择和200次项目重采样的选择频率保存在同目录。不能把搜索范围内最大值称为全局或跨数据集最优。',
        '', '所有未映射标签继续计入分母；生成失败保留零分。历史迁移系数在Bench4BL评分前已冻结，未用本次测试数据挑选。',
        '', '[融合形式与归一化的文献依据](https://arxiv.org/abs/2210.11934)；[选参过拟合与独立评价](https://www.jmlr.org/papers/v11/cawley10a.html)。']
    (analysis/'report.md').write_text('\n'.join(lines)+'\n');print(conclusion,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--stage',choices=['transfer','evaluate'],required=True);args=parser.parse_args()
    (historical_transfer if args.stage=='transfer' else evaluate)(args.run.resolve())
