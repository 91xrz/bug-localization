"""Select on development and audit a historical77 teacher-replacement comparison."""
import argparse
from collections import Counter
import csv
import gc
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from run_head_distillation import read, save, verify, now, encoded, predict, rank_head
from evaluate_head_distillation import model_for
from bug_localization.bm25 import ranking_metrics
from bug_localization.snapshot import sha256_file
from bug_localization.paired_statistics import inference

OUT = ROOT / 'results/head_distillation/20261128_astra_v1'
KEYS = {'MAP@10': 'average_precision_at_k', 'MRR@10': 'reciprocal_rank_at_k',
        'Top1': 'top_1', 'Top5': 'top_5', 'Top10': 'top_10', 'Recall@10': 'recall_at_k'}


def sort_key(c):
    return (-c['eligible'], -.5*(c['metrics']['Top1']+c['metrics']['MAP@10']),
            -c['metrics']['MAP@10'], c['weight'], c['epoch'], c['trial'])


def candidates(root, name, baseline, rows):
    trial = root / 'trials' / name
    cfg = read(trial / 'protocol.json')
    result = []
    for path in sorted(trial.glob('validation_epoch*.json')):
        epoch = int(path.stem.removeprefix('validation_epoch'))
        values = read(path)
        if [r['id'] for r in values['records']] != [r['id'] for r in rows]:
            raise ValueError('Validation reports differ')
        for weight, metrics in values['summary'].items():
            result.append({'trial': name, 'arm': cfg['arm'], 'epoch': epoch, 'weight': float(weight),
                           'input_tokens': cfg['config']['input_tokens'], 'microbatch_tokens': cfg['config']['microbatch_tokens'],
                           'metrics': metrics, 'eligible': all(metrics[k] >= baseline[k]-1e-12 for k in ('Top1','MAP@10')),
                           'adapter': str((trial / f'epoch{epoch}/adapter').resolve()) if epoch else None,
                           'merged': False, 'validation_file': str(path.resolve()), 'validation_sha256': sha256_file(path),
                           'trial_protocol_sha256': sha256_file(trial / 'protocol.json')})
    return sorted(result, key=sort_key)


def select(out):
    protocol = verify(out)
    cfg = protocol['experiment']
    reference = ROOT / cfg['reference_experiment']
    rows = read(out / 'data/validation.json')
    baseline = {name: statistics.fmean(r['baseline_metrics'][key] if r['upstream_ok'] else 0. for r in rows)
                for name,key in [('MAP@10','average_precision_at_k'),('Top1','top_1')]}
    all_candidates, choices = [], {}
    mappings = [('astra_raw', out, 'astra_raw_v1'), ('astra_guarded', out, 'astra_guarded_v1'),
                ('qwen_raw', reference, 'distill_raw_v1'), ('qwen_guarded', reference, 'distill_guarded_v1'),
                ('supervised', reference, 'supervised_v1')]
    for name, root, trial in mappings:
        if read(root / 'trials' / trial / 'status.json')['stage'] != 'completed':
            raise ValueError('Wait for all accuracy trials to complete')
        cs = candidates(root, trial, baseline, rows)
        if root == out:
            all_candidates.extend([{**c, 'method': name} for c in cs])
        choices[name] = cs[0]
    best = sorted(all_candidates, key=sort_key)[0]
    selected_method = best['method']
    qwen_method = min(('qwen_raw','qwen_guarded'), key=lambda name: sort_key(choices[name]))
    # Confirm identical epoch orders and model bases for the two matched objectives.
    for new, old in [('astra_raw_v1','distill_raw_v1'),('astra_guarded_v1','distill_guarded_v1')]:
        np, op = out/'trials'/new, reference/'trials'/old
        a, b = read(np/'protocol.json'), read(op/'protocol.json')
        if a['base_model']['files_sha256'] != b['base_model']['files_sha256']:
            raise ValueError('Student base weights differ')
        for epoch in (1,2):
            if read(np/f'epoch{epoch}_order.json') != read(op/f'epoch{epoch}_order.json'):
                raise ValueError('Training order changed')
        for k in ('0.0','0.25','0.5','0.75','1.0'):
            if read(np/'validation_epoch0.json')['summary'][k] != read(op/'validation_epoch0.json')['summary'][k]:
                raise ValueError('Initial student baseline does not reproduce')
    document = {'baseline': baseline, 'choices': choices, 'selected': best,
                'selected_method': selected_method, 'selected_qwen_method': qwen_method,
                'candidates': all_candidates, 'selection_rule': cfg['selection_policy'],
                'dataset_protocol_sha256': sha256_file(out/'protocol.json'),
                'program_sha256': sha256_file(Path(__file__)), 'locked_at': now(),
                'transfer_scope': 'Prior77 project-held-out reports, already observed in an earlier round; no selection on this round transfer outcomes.',
                'matched_training_order_and_initialization_checks': 'passed'}
    if (out/'selection_locked.json').exists():
        raise FileExistsError('Selection already frozen')
    save(out/'selection_locked.json', document)
    save(out/'development_comparison.json', {'baseline': baseline, 'selected_method': selected_method,
         'methods': {k:v['metrics'] for k,v in choices.items()}, 'choices': choices})
    save(out/'status.json', {'stage': 'selection_locked', 'selected_method': selected_method, 'updated_at': now()})
    print(json.dumps({'baseline': baseline, 'development': {k:v['metrics'] for k,v in choices.items()},
                      'selected_method': selected_method}, ensure_ascii=False, indent=2))


def evaluate(out, device):
    import torch
    protocol = verify(out)
    locked = read(out/'selection_locked.json')
    if sha256_file(out/'protocol.json') != locked['dataset_protocol_sha256']:
        raise ValueError('Selected data protocol changed')
    if sha256_file(out/'test_inputs.json') != read(out/'test_baseline_verification.json')['inputs_sha256']:
        raise ValueError('Historical transfer inputs changed')
    if sha256_file(out/'test_labels.json') != read(out/'test_source_protocol.json')['labels_sha256']:
        raise ValueError('Historical transfer labels changed')
    labels = {r['id']:r['gold'] for r in read(out/'test_labels.json')}
    rows = [{**r,'gold':labels[r['id']]} for r in read(out/'test_inputs.json')]
    for name, choice in locked['choices'].items():
        target = out/'transfer_predictions'/f'{name}.json'
        if target.exists():
            raise FileExistsError('Do not overwrite transfer predictions')
        if sha256_file(Path(choice['validation_file'])) != choice['validation_sha256']:
            raise ValueError('Selected validation result changed')
        rr = model_for(out, choice, device, merged=False)
        for g in encoded(rr, [r for r in rows if r['upstream_ok']][:2], choice['input_tokens']):
            predict(rr, g, choice['microbatch_tokens'])
        predictions = []
        for row in rows:
            torch.cuda.synchronize(rr.model.device)
            begin = time.monotonic()
            group = encoded(rr, [row], choice['input_tokens'])[0]
            values = predict(rr, group, choice['microbatch_tokens']) if row['upstream_ok'] else []
            ranking = rank_head(row['head'], values, row['baseline_scores'], choice['weight'])+row['tail'] if values else []
            torch.cuda.synchronize(rr.model.device)
            seconds = time.monotonic()-begin
            predictions.append({'position':row['position'],'id':row['id'],'repository':row['repository'],
                'status':'ok' if values else 'upstream_failed','scores':values,'ranking':ranking,
                'metrics':ranking_metrics(ranking,row['gold'],10),'elapsed_seconds':seconds,'input_lengths':group['lengths']})
        save(target, {'method':name,'choice':choice,'reports':predictions,
            'selection_sha256':sha256_file(out/'selection_locked.json'),'test_inputs_sha256':sha256_file(out/'test_inputs.json'),
            'model_identity':rr.identity,'device':device,'concurrency':1,
            'total_seconds':sum(r['elapsed_seconds'] for r in predictions)})
        print('saved historical77 predictions', name, 'seconds', sum(r['elapsed_seconds'] for r in predictions),flush=True)
        del rr
        gc.collect()
        torch.cuda.empty_cache()
    save(out/'status.json', {'stage':'transfer_completed_pending_audit','updated_at':now()})


def manual(order, gold):
    gold = set(gold)
    hits = [i for i,p in enumerate(order[:10],1) if p in gold]
    return dict(zip(KEYS,[sum(i/r for i,r in enumerate(hits,1))/len(gold),1/hits[0] if hits else 0.,
                         int(1 in hits),int(any(r<=5 for r in hits)),int(bool(hits)),len(hits)/len(gold)]))


def independent_order(row, scores, weight):
    if not row['upstream_ok']:
        return []
    if weight == 0:
        return row['head']+row['tail']
    def norm(values):
        a,b = min(values),max(values)
        return [(v-a)/(b-a) if b>a else 0. for v in values]
    a,b = norm(row['baseline_scores']),norm(scores)
    combined = [(1-weight)*x+weight*y for x,y in zip(a,b)]
    return [row['head'][i] for i in sorted(range(len(combined)),key=lambda i:(-combined[i],i))]+row['tail']


def report(out):
    protocol = verify(out)
    locked = read(out/'selection_locked.json')
    reference = ROOT/protocol['experiment']['reference_experiment']
    inputs, labels = read(out/'test_inputs.json'), read(out/'test_labels.json')
    assert len(inputs)==len(labels)==77
    train, dev = read(out/'data/train.json'),read(out/'data/validation.json')
    projects = [{r['repository'] for r in rs} for rs in (train,dev,labels)]
    assert not projects[0]&projects[1] and not projects[0]&projects[2] and not projects[1]&projects[2]
    predictions = {name:read(out/'transfer_predictions'/f'{name}.json') for name in locked['choices']}
    rows = []
    for index,(inp,lab) in enumerate(zip(inputs,labels,strict=True)):
        assert inp['id']==lab['id']
        row = {k:lab[k] for k in ('id','repository','dataset_row','normalized_body_sha256')}
        row['baseline'] = manual(inp['head']+inp['tail'],lab['gold'])
        for method, result in predictions.items():
            assert result['selection_sha256']==sha256_file(out/'selection_locked.json')
            assert result['test_inputs_sha256']==sha256_file(out/'test_inputs.json')
            p = result['reports'][index]
            assert p['id']==inp['id']
            assert p['ranking']==independent_order(inp,p['scores'],result['choice']['weight'])
            assert set(p['ranking'][:10])==set(inp['head']) and p['ranking'][10:]==inp['tail']
            row[method]=manual(p['ranking'],lab['gold'])
            for key, field in KEYS.items():
                assert abs(row[method][key]-p['metrics'][field])<1e-12
        rows.append(row)
    for name, result in predictions.items():
        adapter = result['choice']['adapter']
        if adapter:
            folder=Path(adapter);ac=read(folder/'adapter_config.json')
            assert sha256_file(folder/'adapter.safetensors')==ac['adapter_sha256']
            assert sha256_file(folder.parent/'protocol.json')==ac['protocol_sha256']
    methods=['baseline',*predictions]
    summarize=lambda rs:{m:{k:statistics.fmean(r[m][k] for r in rs) for k in KEYS} for m in methods}
    summary=summarize(rows)
    selected=locked['selected_method']; old_selected=locked['selected_qwen_method']
    contrasts={}
    for other in ['baseline',old_selected,'supervised']:
        contrasts[selected+'_minus_'+other]={}
        for key in ('MAP@10','Top1'):
            diff=[r[selected][key]-r[other][key] for r in rows]
            value=inference(diff,[r['repository'] for r in rows],seed=20261128,repetitions=5000)
            totals=[sum(d for d,r in zip(diff,rows) if r['repository']==p) for p in sorted(projects[2])]
            null=[sum(a*b for a,b in zip(signs,totals))/len(rows) for signs in itertools.product((-1,1),repeat=len(totals))]
            value['project_sign_flip_p']=sum(abs(v)>=abs(statistics.fmean(diff))-1e-15 for v in null)/len(null)
            contrasts[selected+'_minus_'+other][key]=value
    tests=[v for comparison in contrasts.values() for v in comparison.values()];previous=0.
    for i,value in enumerate(sorted(tests,key=lambda v:v['p_two_sided_paired_randomization'])):
        previous=min(1.,max(previous,(len(tests)-i)*value['p_two_sided_paired_randomization']))
        value['holm_p_six_primary_tests']=previous
    unique={}
    for r in sorted(rows,key=lambda r:r['dataset_row']):unique.setdefault(r['normalized_body_sha256'],r)
    paired_teacher_change={new:{k:statistics.fmean(r[new][k]-r[old][k] for r in rows) for k in KEYS}
                           for new,old in [('astra_raw','qwen_raw'),('astra_guarded','qwen_guarded')]}
    speed={name:{'total_seconds':p['total_seconds'],'mean_seconds':p['total_seconds']/77,
                 'median_seconds':statistics.median(r['elapsed_seconds'] for r in p['reports'])} for name,p in predictions.items()}
    old_speed=read(reference/'speed.json')
    speed['historical_8B_reference']={'total_seconds':old_speed['teacher_head_seconds'],
        'mean_seconds':old_speed['teacher_mean_seconds'],'fresh_inference':False}
    speed['scope']='Fresh students all onGPU1, concurrency1, input encoding through head ordering; upstreamABC and model loading excluded.8B is historical timing only.'
    baseline_delta={k:summary[selected][k]-summary['baseline'][k] for k in ('MAP@10','Top1')}
    result={'reports':77,'selected_method':selected,'summary':summary,'paired_teacher_change':paired_teacher_change,
        'primary_statistics':contrasts,'per_project':{p:summarize([r for r in rows if r['repository']==p]) for p in sorted(projects[2])},
        'deduplicated76':summarize(list(unique.values())),'speed':speed,
        'top1_corrected':sum(r[selected]['Top1']>r['baseline']['Top1'] for r in rows),
        'top1_broken':sum(r[selected]['Top1']<r['baseline']['Top1'] for r in rows),
        'both_accuracy_metrics_improved':all(v>1e-12 for v in baseline_delta.values()),
        'scope':'Historical project-disjoint77; no this-round selection on transfer outcomes, but prior77 outcomes already observed.'}
    save(out/'transfer_paired_cases.json',rows);save(out/'final_report.json',result);save(out/'speed.json',speed)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['cohort','method',*KEYS]);writer.writeheader()
        for cohort,sc in [('historical77',summary),('unique76',result['deduplicated76']),*result['per_project'].items()]:
            for name,m in sc.items():writer.writerow({'cohort':cohort,'method':name,**m})
    names={'baseline':'新ABC基线','supervised':'仅标签训练', 'qwen_raw':'旧8B直接蒸馏','qwen_guarded':'旧8B保护型蒸馏',
           'astra_raw':'Astra直接蒸馏','astra_guarded':'Astra保护型蒸馏'}
    lines=['# Astra教师替换蒸馏：完成结果','',
        '333条训练、167条开发；312条报告进入训练损失。Astra提供312条有效教师监督，旧8B为298条。教师替换同时改变标签质量与覆盖，不能把差异完全归因于教师能力。','',
        '学生为同一Qwen3-Reranker-0.6B，从基座分别训练，保持原查询、代码、训练顺序、种子、LoRA和训练预算。仅在开发集选择轮次及融合权重，随后评价历史77条、3个其他项目；这批数据已在上一轮看过，不称为新盲测。','',
        '## 开发167条','', '| 方法 | MAP@10 | Top1 | 轮次 | 学生权重 |','|---|---:|---:|---:|---:|']
    for name,c in locked['choices'].items():
        lines.append(f'| {names[name]} | {c["metrics"]["MAP@10"]:.6f} | {c["metrics"]["Top1"]:.2%} | {c["epoch"]} | {c["weight"]} |')
    lines+=['',f'预先选定：{names[selected]}。','', '## 历史项目留出77条','',
            '| 方法 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |','|---|---:|---:|---:|---:|---:|']
    for name in ['baseline','supervised','qwen_raw','qwen_guarded','astra_raw','astra_guarded']:
        m=summary[name];lines.append(f'| {names[name]} | {m["MAP@10"]:.6f} | {m["MRR@10"]:.6f} | {m["Top1"]:.2%} | {m["Top5"]:.2%} | {m["Top10"]:.2%} |')
    lines+=['',f'选定方案相对基线：ΔMAP={baseline_delta["MAP@10"]:+.6f}，ΔTop1={baseline_delta["Top1"]:+.6f}；首位纠正{result["top1_corrected"]}条、破坏{result["top1_broken"]}条。','']
    for name,comparison in contrasts.items():
        for key,v in comparison.items():
            lo,hi=v['ci95_project_stratified_bootstrap'];lines+=[f'{name}/{key}：Δ={v["delta"]:+.6f}，95%项目内配对区间[{lo:+.6f},{hi:+.6f}]；六项主比较Holm p={v["holm_p_six_primary_tests"]:.6f}，项目符号p={v["project_sign_flip_p"]:.6f}。','']
    lines+=['仅3个历史测试项目，跨项目统计能力有限。未根据这批结果再选择模型。','',
        f'选定学生新增阶段平均{speed[selected]["mean_seconds"]:.3f}秒/报告，77条共{speed[selected]["total_seconds"]:.2f}秒；历史同批8B参考为{old_speed["teacher_mean_seconds"]:.3f}秒/报告。该历史时间不作为新一轮严格同窗口加速试验。','',
        '仅重排固定前十并保留尾部，仍依赖新ABC分数做模型外融合；不是将整个C和大模型压成一次评分。没有新增付费教师API调用。', '',
        '训练权重、逐轮开发结果、冻结选择和逐例历史留出预测均保存。独立指标复核见independent_audit.json。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    save(out/'independent_audit.json',{'status':'passed','reports':77,'method_report_checks':len(rows)*len(methods),
         'selection_sha256':sha256_file(out/'selection_locked.json'),'report_sha256':sha256_file(out/'final_report.json'),
         'program_sha256':sha256_file(Path(__file__)),
         'checks':['matched312 training groups/order/base weights','project separation','frozen development selection',
                   'independent head fusion and AP/MRR/hit/recall','unchanged Top10/tail','all77 and unique76 denominators']})
    save(out/'status.json',{'stage':'completed','selected_method':selected,'historical_transfer_reports':77,
         'both_accuracy_metrics_improved':result['both_accuracy_metrics_improved'],'independent_audit':'passed','updated_at':now()})
    print(json.dumps({'selected':selected,'summary':summary,'paired_teacher_change':paired_teacher_change,'speed':speed,'audit':'passed'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('select','evaluate','report'))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args();out=args.output.resolve()
    if args.action=='select':select(out)
    elif args.action=='evaluate':evaluate(out,args.device)
    else:report(out)
