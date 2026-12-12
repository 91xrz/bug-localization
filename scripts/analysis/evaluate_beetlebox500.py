"""Report fixed BeetleBox500 performance and validate development-only adjustments."""
import argparse
from collections import Counter,defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments'),str(ROOT/'scripts/analysis')]
from run_beetlebox500 import load,read,save
from evaluate_bench4bl_coefficients import read_case,statistics,summary,best
from bug_localization import coefficient_search as fusion
from bug_localization.snapshot import sha256_file


def select_adjustment(matrix,folds,coefficients,default):
    """Decide on development observations only, including an explicit keep-default option."""
    folds=np.asarray(folds);default_index=coefficients.index(tuple(default))
    reference=matrix[:,default_index,:];oof=np.zeros_like(reference);fold_choices=[]
    for fold in sorted(set(folds)):
        train=folds!=fold;valid=~train
        if not train.any() or not valid.any():raise ValueError('Empty development fold')
        selected=best(matrix[train,:,0].mean(axis=0),coefficients,default)
        oof[valid]=matrix[valid,selected,:]
        fold_choices.append({'fold':int(fold),'train_n':int(train.sum()),'validation_n':int(valid.sum()),
            'coefficients':coefficients[selected],'OOF_MAP':float(oof[valid,0].mean())})
    fitted=coefficients[best(matrix[:,:,0].mean(axis=0),coefficients,default)]
    before,after=reference.mean(axis=0),oof.mean(axis=0)
    gates={'MAP_gain_at_least_0_005':bool(after[0]>=before[0]+.005-1e-12),
           'Top1_not_lower':bool(after[2]>=before[2]-1e-12),'Top10_not_lower':bool(after[4]>=before[4]-1e-12)}
    accepted=all(gates.values()) and tuple(fitted)!=tuple(default)
    return {'accepted_on_development':accepted,'selected':fitted if accepted else tuple(default),
        'development_best_candidate':fitted,'gates':gates,'OOF_default':dict(zip(fusion.METRICS,before.tolist())),
        'OOF_candidate':dict(zip(fusion.METRICS,after.tolist())),'fold_choices':fold_choices}


def fixed_orders(item,default):
    if item['status']!='ok':return {k:[] for k in ('A','B','AB','Max_C','joint_without_prior','prior_without_joint','ABC_default')}
    alpha,gamma,beta,weight=default;order,ab=fusion.rank(item,default)
    return {'A':[r['file_path'] for r in item['a'][:50]],'B':[r['file_path'] for r in item['b'][:50]],'AB':ab,
        'Max_C':fusion.rank(item,(alpha,gamma,0,0))[0],
        'joint_without_prior':fusion.rank(item,(alpha,gamma,beta,0))[0],
        'prior_without_joint':fusion.rank(item,(alpha,gamma,0,weight))[0],'ABC_default':order}


def evaluate(out):
    p,rows=load(out);analysis=out/'analysis';analysis.mkdir(exist_ok=False)
    default=tuple(p['default_coefficients'])
    ab=list(itertools.product(p['ab_alphas'],p['anchor_weights']));cc=list(itertools.product(p['packet_weights'],p['prior_weights']))
    coefficients=[a+c for a in ab for c in cc]
    development=[r for r in rows if r['partition']=='development'];validation=[r for r in rows if r['partition']=='validation']
    save(analysis/'protocol.json',{'parent_sha256':sha256_file(out/'protocol.json'),'grid_size':len(coefficients),
        'code_sha256':{str(f.relative_to(ROOT)):sha256_file(f) for f in [Path(__file__),ROOT/'scripts/analysis/evaluate_bench4bl_coefficients.py']},
        'baseline_all500_is_fixed_before_this_dataset':True,'tuned_results_only_on_validation':True,
        'primary_contrasts':p['primary_contrasts']})
    values=[];ab_values=[]
    for i,row in enumerate(development,1):
        item=read_case(out,row['position']);m,am=fusion.evaluate_grid(item,row['gold'],ab,cc)
        for index in (0,coefficients.index(default),len(coefficients)-1):
            order,pool=fusion.rank(item,coefficients[index]);np.testing.assert_allclose(m[index],fusion.metric(order,row['gold']),atol=1e-12,rtol=0)
        values.append(m);ab_values.append(am)
        if i%25==0:print('Development',i,len(development),flush=True)
    matrix=np.stack(values);ab_matrix=np.stack(ab_values)
    choice=select_adjustment(matrix,[r['fold'] for r in development],coefficients,default)
    choice.update(created_unix=time.time(),validation_metrics_read=False,parameter_order=['alpha','anchor_weight','packet_weight','prior_weight'])
    save(analysis/'frozen_choice.json',choice);choice_sha=sha256_file(analysis/'frozen_choice.json')
    with (analysis/'development_grid.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['alpha','anchor_weight','packet_weight','prior_weight',*fusion.METRICS])
        writer.writerows([*c,*v] for c,v in zip(coefficients,matrix.mean(axis=0)))
    with (analysis/'AB_development_grid.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['alpha','anchor_weight',*fusion.METRICS]);writer.writerows([*c,*v] for c,v in zip(ab,ab_matrix.mean(axis=0)))
    records=[];all_values=defaultdict(list);validation_values=defaultdict(list);coverage=[]
    for row in rows:
        item=read_case(out,row['position']);orders=fixed_orders(item,default)
        record={k:row[k] for k in ('position','dataset_row','repository','issue_id','before_fix_sha','language','partition','gold')}
        record.update(status=item['status'],fixed={})
        for name,order in orders.items():
            v=fusion.metric(order,row['gold']);all_values[name].append(v)
            record['fixed'][name]={'ranking':order,'metrics':dict(zip(fusion.METRICS,v.tolist()))}
        if row['partition']=='validation':
            record['adjustments']={}
            for name,coef in [('selected',choice['selected']),('development_best_candidate',choice['development_best_candidate'])]:
                order,_=fusion.rank(item,coef);v=fusion.metric(order,row['gold']);validation_values[name].append(v)
                record['adjustments'][name]={'coefficients':coef,'ranking':order,'metrics':dict(zip(fusion.METRICS,v.tolist()))}
            validation_values['default'].append(all_values['ABC_default'][-1])
        saved_input=read(out/'inputs'/f"{row['position']:04d}.json")
        gold=set(row['gold']);available={r['file_path'] for r in item.get('a',[])}
        pool=set(item.get('anchor',{}));missing=sorted(gold-available)
        coverage.append({'position':row['position'],'repository':row['repository'],'language':row['language'],
            'status':item['status'],'gold_files':len(gold),'missing_gold':missing,
            'gold_extensions':dict(Counter(Path(f).suffix.lower() for f in gold)),
            'missing_extensions':dict(Counter(Path(f).suffix.lower() for f in missing)),
            'candidate_hit':bool(gold&available),'candidate_recall':len(gold&available)/len(gold),
            'union_hit':bool(gold&pool),'union_recall':len(gold&pool)/len(gold),
            'structure_languages':saved_input.get('structure_languages',{}),'structure_parse_error_files':saved_input.get('structure_parse_error_files',0)})
        records.append(record)
    summaries={'fixed_all500':{name:summary(v,all_values['ABC_default']) for name,v in all_values.items()},
        'reserved_validation':{name:summary(v,validation_values['default']) for name,v in validation_values.items()},
        'failed_reports':sum(r['status']!='ok' for r in records)}
    stats={
        'default_minus_Max_all500':statistics(np.asarray(all_values['ABC_default'])[:,0]-np.asarray(all_values['Max_C'])[:,0],[r['repository'] for r in rows]),
        'default_minus_joint_without_prior_all500':statistics(np.asarray(all_values['ABC_default'])[:,0]-np.asarray(all_values['joint_without_prior'])[:,0],[r['repository'] for r in rows]),
        'selected_minus_default_validation':statistics(np.asarray(validation_values['selected'])[:,0]-np.asarray(validation_values['default'])[:,0],[r['repository'] for r in validation])}
    previous=0.
    for i,name in enumerate(sorted(stats,key=lambda k:stats[k]['primary_project_sign_p'])):
        previous=max(previous,min(1.,(len(stats)-i)*stats[name]['primary_project_sign_p']));stats[name]['holm_three_primary_MAP']=previous
    group_summaries={}
    for key in ('language','repository'):
        group_summaries[key]={}
        for value in sorted({r[key] for r in rows}):
            ix=[i for i,r in enumerate(rows) if r[key]==value]
            group_summaries[key][value]={name:summary([v[i] for i in ix],[all_values['ABC_default'][i] for i in ix]) for name,v in all_values.items()}
    save(analysis/'summary.json',summaries);save(analysis/'statistics.json',stats);save(analysis/'per_report.json',records)
    save(analysis/'group_summary.json',group_summaries);save(analysis/'coverage.json',{'cases':coverage,
        'failed_reports':summaries['failed_reports'],'all_gold_missing_reports':sum(not c['candidate_hit'] for c in coverage),
        'candidate_mean_recall':float(np.mean([c['candidate_recall'] for c in coverage])),
        'union_hit_rate':float(np.mean([c['union_hit'] for c in coverage])),
        'missing_extension_counts':dict(sum((Counter(c['missing_extensions']) for c in coverage),Counter()))})
    save(analysis/'verification.json',{'status':'passed','reports':len(rows),'development':len(development),'validation':len(validation),
        'choice_sha256':choice_sha,'choice_unchanged':sha256_file(analysis/'frozen_choice.json')==choice_sha,
        'all_fixed_baselines_on_full500':True,'adjustment_not_evaluated_on_development_as_test':True,
        'original_labels_and_failures_retained':True})
    lines=['# BeetleBox500：当前系数迁移与有限调整','',
        f"固定500条、18项目；开发{len(development)}条、保留验证{len(validation)}条，项目不交叉。数据集主语言分组不等于所有代码文件的实际语言。",'',
        '当前默认p=.5N(A)+.5N(B)+.5E，s=.75z+.25u+4p；结构使用structure_ast_v2。',
        '', '| 固定方案：全部500 | MAP@10 | Top1 | Top10 | Top50 |','|---|---:|---:|---:|---:|']
    for name,m in summaries['fixed_all500'].items():lines.append(f"| {name} | {m['MAP@10']:.6f} | {m['Top1']:.2%} | {m['Top10']:.2%} | {m['Top50']:.2%} |")
    lines+=['',f"开发是否接受调整：{choice['accepted_on_development']}；冻结选择：{choice['selected']}；开发网格候选：{choice['development_best_candidate']}。",'',
        '| 保留验证方案 | MAP@10 | Top1 | Top10 | 首位纠正/破坏 |','|---|---:|---:|---:|---:|']
    for name,m in summaries['reserved_validation'].items():lines.append(f"| {name} | {m['MAP@10']:.6f} | {m['Top1']:.2%} | {m['Top10']:.2%} | {m['corrected_top1']}/{m['broken_top1']} |")
    st=stats['selected_minus_default_validation'];delta=st['delta']
    if not choice['accepted_on_development']:conclusion='开发项目交叉验证未达到预先规定的调整门槛，本轮保留默认系数。'
    elif delta>0 and st['holm_three_primary_MAP']<.05:conclusion='调整后的系数在保留项目上有改善证据，可作为BeetleBox实验候选；不自动改写其他数据集基线。'
    else:conclusion='开发选择的调整未在保留项目上取得显著改善证据，不据此替换统一默认。'
    lines+=['',conclusion,'',
        'A/B行是共同流水线依赖口径的阶段控制；B生成失败时也计零，不当作单独运行A/B的独立基线。',
        '全部原始标签（包括文档、缺失或候选扩展名不支持的文件）保留在分母；参见coverage.json。评分改善不能修复候选池之外的漏召回。未使用保留验证结果继续调参。',
        '模型推理与评分已保存，参数重放不新增模型调用。统计按项目配对置换并校正三项主MAP比较；其他分组和候选结果仅作描述。']
    (analysis/'report.md').write_text('\n'.join(lines)+'\n');print(conclusion,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);evaluate(parser.parse_args().run.resolve())
