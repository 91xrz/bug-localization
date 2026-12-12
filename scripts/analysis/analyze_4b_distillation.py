"""Development selection and audited historical77 evaluation for4B students."""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import itertools
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_4b_distillation import read,save,now,verify,load_model
from run_head_distillation import encoded,predict,rank_head
from evaluate_head_distillation import model_for as small_model
from train_c_lora import load_adapter
from bug_localization.bm25 import ranking_metrics
from bug_localization.snapshot import sha256_file
from bug_localization.paired_statistics import inference

OUT=ROOT/'results/head_distillation/20261129_4b_v1'
KEYS={'MAP@10':'average_precision_at_k','MRR@10':'reciprocal_rank_at_k','Top1':'top_1',
      'Top5':'top_5','Top10':'top_10','Recall@10':'recall_at_k'}
NAMES={'baseline':'新ABC基线','base_06b':'0.6B未训练＋基线','supervised_06b':'0.6B仅标签训练＋基线',
       'astra_06b':'0.6B Astra蒸馏＋基线','base_4b_pure':'4B未训练独立头部评分',
       'base_4b':'4B未训练＋基线','supervised_4b':'4B仅标签训练＋基线','distilled_4b':'4B Astra蒸馏＋基线'}


def choice_key(c):
    m=c['metrics']
    return (-c['eligible'],-.5*(m['Top1']+m['MAP@10']),-m['MAP@10'],c['weight'],c['epoch'])


def choices(root,trial,baseline,rows,epochs,size):
    result=[];settings=read(root/'trials'/trial/'protocol.json');cfg=settings['config']
    for epoch in epochs:
        path=root/'trials'/trial/f'validation_epoch{epoch}.json';data=read(path)
        if [r['id'] for r in data['records']]!=[r['id'] for r in rows]:raise ValueError('Development cohort changed')
        for w,metrics in data['summary'].items():
            result.append({'trial':trial,'epoch':epoch,'weight':float(w),'model_size':size,
                'model_path':cfg['model_path'],'input_tokens':cfg['input_tokens'],
                'microbatch_tokens':cfg.get('inference_microbatch_tokens',cfg['microbatch_tokens']),
                'arm':settings['arm'] if epoch else 'untrained','merged':False,'metrics':metrics,
                'eligible':all(metrics[k]>=baseline[k]-1e-12 for k in ('MAP@10','Top1')),
                'adapter':str((root/'trials'/trial/f'epoch{epoch}/adapter').resolve()) if epoch else None,
                'validation_file':str(path.resolve()),'validation_sha256':sha256_file(path)})
    return sorted(result,key=choice_key)


def select(out):
    protocol=verify(out);cfg=protocol['config'];rows=read(out/'data/validation.json')
    for t in cfg['trials']:
        if read(out/'trials'/t['name']/'status.json')['stage']!='completed':raise ValueError('Training is incomplete')
    baseline={k:statistics.fmean(r['baseline_metrics'][v] if r['upstream_ok'] else 0. for r in rows)
              for k,v in [('MAP@10','average_precision_at_k'),('Top1','top_1')]}
    original=ROOT/cfg['reference_original'];small=ROOT/cfg['reference_06b']
    mappings={'base_4b':(out,'supervised_4b',[0],'4B'),
              'supervised_4b':(out,'supervised_4b',list(range(1,cfg['epochs']+1)),'4B'),
              'distilled_4b':(out,'astra_guarded_4b',list(range(1,cfg['epochs']+1)),'4B'),
              'base_06b':(original,'supervised_v1',[0],'0.6B'),
              'supervised_06b':(original,'supervised_v1',[1,2],'0.6B'),
              'astra_06b':(small,'astra_guarded_v1',[1,2],'0.6B')}
    selected={};grid={}
    for name,(root,trial,epochs,size) in mappings.items():
        candidates=choices(root,trial,baseline,rows,epochs,size);selected[name]=candidates[0];grid[name]=candidates
    selected['base_4b_pure']=next(c for c in grid['base_4b'] if c['weight']==1.)
    a=read(out/'trials/supervised_4b/validation_epoch0.json')
    b=read(out/'trials/astra_guarded_4b/validation_epoch0.json')
    if a['summary']!=b['summary']:raise ValueError('Initial4B baselines differ')
    for epoch in (1,2):
        schedules=[read(root/'trials'/trial/f'epoch{epoch}_order.json') for root,trial in
                   [(out,'supervised_4b'),(out,'astra_guarded_4b'),(small,'astra_guarded_v1')]]
        if schedules[0]!=schedules[1] or schedules[0]!=schedules[2]:raise ValueError('Effective training groups/order changed')
    recommended=min(('base_4b','supervised_4b','distilled_4b'),key=lambda n:choice_key(selected[n]))
    lock={'choices':selected,'recommended_method':recommended,'selected':selected[recommended],
        'distilled_method':'distilled_4b','baseline':baseline,'all_development_candidates':grid,
        'dataset_protocol_sha256':sha256_file(out/'protocol.json'),'program_sha256':sha256_file(Path(__file__)),
        'locked_at':now(),'policy':cfg['selection_policy'],'historical77_not_used_for_this_selection':True,
        'scope':'Historical77 already observed in previous rounds; this is a project-disjoint paired transfer check.'}
    if (out/'selection_locked.json').exists():raise FileExistsError('Selection is already locked')
    save(out/'selection_locked.json',lock)
    save(out/'development_comparison.json',{'baseline':baseline,'recommended':recommended,
        'methods':{n:c['metrics'] for n,c in selected.items()},'choices':selected})
    save(out/'status.json',{'stage':'selection_locked','recommended':recommended,'updated_at':now()})
    print({n:(c['epoch'],c['weight'],c['metrics']) for n,c in selected.items()},flush=True)


def model(out,choice,device):
    if choice['model_size']=='0.6B':return small_model(out,choice,device,False)
    rr=load_model(out,device)
    if choice['adapter']:load_adapter(rr,choice['adapter'])
    rr.model.eval()
    return rr


def evaluate(out,device):
    import torch
    torch.set_num_threads(6);lock=read(out/'selection_locked.json');verify(out)
    if lock['dataset_protocol_sha256']!=sha256_file(out/'protocol.json'):raise ValueError('Protocol changed')
    raw=read(out/'test_inputs.json');labs=read(out/'test_labels.json')
    if sha256_file(out/'test_inputs.json')!=read(out/'test_baseline_verification.json')['inputs_sha256']:raise ValueError('Transfer input changed')
    if sha256_file(out/'test_labels.json')!=read(out/'test_source_protocol.json')['labels_sha256']:raise ValueError('Transfer labels changed')
    rows=[{**r,'gold':l['gold']} for r,l in zip(raw,labs,strict=True)]
    assert len(rows)==77 and [r['id'] for r in raw]==[r['id'] for r in labs]
    for name,choice in lock['choices'].items():
        if name=='base_4b_pure':continue
        target=out/'transfer_predictions'/f'{name}.json'
        if target.exists():raise FileExistsError('Do not overwrite final predictions')
        rr=model(out,choice,device)
        for g in encoded(rr,rows[:2],choice['input_tokens']):predict(rr,g,choice['microbatch_tokens'])
        records=[]
        for row in rows:
            torch.cuda.synchronize(rr.model.device);start=time.monotonic()
            group=encoded(rr,[row],choice['input_tokens'])[0]
            scores=predict(rr,group,choice['microbatch_tokens']) if row['upstream_ok'] else []
            order=rank_head(row['head'],scores,row['baseline_scores'],choice['weight'])+row['tail'] if scores else []
            torch.cuda.synchronize(rr.model.device)
            records.append({'id':row['id'],'position':row['position'],'repository':row['repository'],
                'scores':scores,'ranking':order,'metrics':ranking_metrics(order,row['gold'],10),
                'elapsed_seconds':time.monotonic()-start,'input_lengths':group['lengths']})
        save(target,{'method':name,'choice':choice,'records':records,'total_seconds':sum(r['elapsed_seconds'] for r in records),
            'selection_sha256':sha256_file(out/'selection_locked.json'),'inputs_sha256':sha256_file(out/'test_inputs.json'),
            'model_identity':rr.identity,'device':device,'concurrency':1})
        print('saved historical77',name,'seconds',sum(r['elapsed_seconds'] for r in records),flush=True)
        if name=='base_4b':
            pure=[]
            for row,record in zip(rows,records,strict=True):
                order=rank_head(row['head'],record['scores'],row['baseline_scores'],1.)+row['tail']
                pure.append({**record,'ranking':order,'metrics':ranking_metrics(order,row['gold'],10)})
            save(out/'transfer_predictions/base_4b_pure.json',{'method':'base_4b_pure','choice':lock['choices']['base_4b_pure'],
                'records':pure,'selection_sha256':sha256_file(out/'selection_locked.json'),'inputs_sha256':sha256_file(out/'test_inputs.json'),
                'model_identity':rr.identity,'device':device,'concurrency':1,'timing_reused_from':'base_4b',
                'total_seconds':sum(r['elapsed_seconds'] for r in records)})
        del rr;gc.collect();torch.cuda.empty_cache()
    save(out/'status.json',{'stage':'transfer_completed_pending_audit','updated_at':now()})


def manual(order,gold):
    gold=set(gold);hit=[i for i,p in enumerate(order[:10],1) if p in gold]
    return dict(zip(KEYS,[sum(i/r for i,r in enumerate(hit,1))/len(gold),1/hit[0] if hit else 0.,
        int(1 in hit),int(any(r<=5 for r in hit)),int(bool(hit)),len(hit)/len(gold)]))


def independent_order(row,scores,w):
    if w==0:return row['head']+row['tail']
    norm=lambda v:[(s-min(v))/(max(v)-min(v)) if max(v)>min(v) else 0. for s in v]
    a,b=norm(row['baseline_scores']),norm(scores);s=[(1-w)*x+w*y for x,y in zip(a,b)]
    return [row['head'][i] for i in sorted(range(len(s)),key=lambda i:(-s[i],i))]+row['tail']


def report(out):
    protocol=verify(out);lock=read(out/'selection_locked.json')
    inputs,labs=read(out/'test_inputs.json'),read(out/'test_labels.json')
    train,dev=read(out/'data/train.json'),read(out/'data/validation.json')
    repos=[{r['repository'] for r in rows} for rows in (train,dev,labs)]
    assert not repos[0]&repos[1] and not repos[0]&repos[2] and not repos[1]&repos[2]
    norm=lambda text:hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()
    textsets=[{norm(r['query']) for r in rows if r['query']} for rows in (train,dev)]
    assert not textsets[0]&textsets[1]
    assert not (textsets[0]|textsets[1])&{r['normalized_body_sha256'] for r in labs}
    predictions={n:read(out/'transfer_predictions'/f'{n}.json') for n in lock['choices']}
    for n,r in predictions.items():
        assert r['selection_sha256']==sha256_file(out/'selection_locked.json')
        assert r['inputs_sha256']==sha256_file(out/'test_inputs.json')
        if r['choice']['adapter']:
            a=Path(r['choice']['adapter']);c=read(a/'adapter_config.json')
            assert sha256_file(a/'adapter.safetensors')==c['adapter_sha256']
            assert sha256_file(a.parent/'protocol.json')==c['protocol_sha256']
            assert r['model_identity']['files_sha256']==c['base_files_sha256']
    rows=[]
    for i,(inp,lab) in enumerate(zip(inputs,labs,strict=True)):
        assert inp['id']==lab['id'];assert norm(inp['query'])==lab['normalized_body_sha256']
        row={k:lab[k] for k in ('id','repository','dataset_row','normalized_body_sha256')}
        row['baseline']=manual(inp['head']+inp['tail'],lab['gold'])
        for name,result in predictions.items():
            r=result['records'][i];assert r['id']==inp['id']
            assert r['ranking']==independent_order(inp,r['scores'],result['choice']['weight'])
            assert set(r['ranking'][:10])==set(inp['head']) and r['ranking'][10:]==inp['tail']
            row[name]=manual(r['ranking'],lab['gold'])
            for k,v in KEYS.items():assert abs(row[name][k]-r['metrics'][v])<1e-12
        rows.append(row)
    methods=['baseline',*predictions]
    summary=lambda subset:{m:{k:statistics.fmean(r[m][k] for r in subset) for k in KEYS} for m in methods}
    overall=summary(rows);primary={}
    for base in ('baseline','astra_06b','supervised_4b','base_4b'):
        primary['distilled_4b_minus_'+base]={}
        for key in ('MAP@10','Top1'):
            delta=[r['distilled_4b'][key]-r[base][key] for r in rows]
            value=inference(delta,[r['repository'] for r in rows],seed=20261129,repetitions=5000)
            totals=[sum(d for d,r in zip(delta,rows) if r['repository']==p) for p in sorted(repos[2])]
            null=[sum(s*t for s,t in zip(signs,totals))/77 for signs in itertools.product((-1,1),repeat=3)]
            value['project_sign_flip_p']=sum(abs(n)>=abs(statistics.fmean(delta))-1e-15 for n in null)/len(null)
            primary['distilled_4b_minus_'+base][key]=value
    tests=[v for c in primary.values() for v in c.values()];previous=0.
    for i,v in enumerate(sorted(tests,key=lambda v:v['p_two_sided_paired_randomization'])):
        previous=min(1.,max(previous,(len(tests)-i)*v['p_two_sided_paired_randomization']));v['holm_p_eight_primary']=previous
    unique={}
    for r in sorted(rows,key=lambda r:r['dataset_row']):unique.setdefault(r['normalized_body_sha256'],r)
    speed={n:{'total_seconds':r['total_seconds'],'mean_seconds':r['total_seconds']/77,
              'median_seconds':statistics.median(s['elapsed_seconds'] for s in r['records']),
              'timing_reused_from':r.get('timing_reused_from')} for n,r in predictions.items()}
    diagnostics={m:{'top1_corrected':sum(r[m]['Top1']>r['baseline']['Top1'] for r in rows),
        'top1_broken':sum(r[m]['Top1']<r['baseline']['Top1'] for r in rows)} for m in predictions}
    result={'reports':77,'scope':protocol['config']['evaluation_policy'],'summary':overall,
        'primary_statistics':primary,'recommended_on_development':lock['recommended_method'],
        'deduplicated76':summary(list(unique.values())),
        'per_project':{p:summary([r for r in rows if r['repository']==p]) for p in sorted(repos[2])},
        'diagnostics':diagnostics,'speed':speed,
        'distillation_both_metrics_improved_vs_baseline':all(overall['distilled_4b'][k]>overall['baseline'][k]+1e-12 for k in ('MAP@10','Top1'))}
    save(out/'final_paired_cases.json',rows);save(out/'final_report.json',result);save(out/'speed.json',speed)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['cohort','method',*KEYS]);writer.writeheader()
        for group,values in [('historical77',overall),('unique76',result['deduplicated76']),*result['per_project'].items()]:
            for name,metrics in values.items():writer.writerow({'cohort':group,'method':name,**metrics})
    lines=['# Qwen3-Reranker-4B蒸馏：完成结果','',
        '相同Astra500教师数据，333训练/167开发，312条进入梯度。比较4B未训练、仅标签与Astra保护型蒸馏；真实标签和教师目标不进入推理输入。', '',
        '仅在开发集选择轮次和融合权重，再评价历史77条、3个项目。这些报告已用于早前诊断，不称作新盲测。', '',
        '## 开发167条','', '| 方法 | MAP@10 | Top1 | 轮次 | 学生权重 |','|---|---:|---:|---:|---:|']
    for name,c in lock['choices'].items():lines.append(f'| {NAMES[name]} | {c["metrics"]["MAP@10"]:.6f} | {c["metrics"]["Top1"]:.2%} | {c["epoch"]} | {c["weight"]} |')
    lines+=['',f'按开发集选出的应用候选：{NAMES[lock["recommended_method"]]}。蒸馏主比较仍固定为distilled_4b。', '',
        '## 历史项目留出77条','', '| 方法 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |','|---|---:|---:|---:|---:|---:|']
    for name in ['baseline','base_06b','supervised_06b','astra_06b','base_4b_pure','base_4b','supervised_4b','distilled_4b']:
        m=overall[name];lines.append(f'| {NAMES[name]} | {m["MAP@10"]:.6f} | {m["MRR@10"]:.6f} | {m["Top1"]:.2%} | {m["Top5"]:.2%} | {m["Top10"]:.2%} |')
    lines+=['',f'4B蒸馏首位纠正/破坏：{diagnostics["distilled_4b"]}。','']
    for label,stats in primary.items():
        for key,v in stats.items():
            lo,hi=v['ci95_project_stratified_bootstrap']
            lines+=[f'{label}/{key}: Δ={v["delta"]:+.6f}, 95%项目内配对区间[{lo:+.6f},{hi:+.6f}], 八项主比较Holm p={v["holm_p_eight_primary"]:.6f}, 项目符号p={v["project_sign_flip_p"]:.6f}。','']
    lines+=['仅3个历史评价项目，项目级检验分辨率有限；未根据此结果改选模型。', '',
        '## 推理耗时','', '| 方法 | 77条秒数 | 平均秒/报告 |','|---|---:|---:|']
    for name,s in speed.items():
        if s['timing_reused_from']:continue
        lines.append(f'| {NAMES[name]} | {s["total_seconds"]:.2f} | {s["mean_seconds"]:.3f} |')
    lines+=['','全部学生在GPU1单并发、模型预热后测量编码/评分/排序；排除模型加载和缓存的A/B/C。仅改变既有前十内部排序，未把整个C替换为4B。4B纯评分与融合控制共享同一组原始分数，未重复推理。','',
        '4B使用分片权重、BF16、Q/V LoRA和梯度检查点；通过显存/梯度预检后才正式训练。微批次和内存执行与旧0.6B可不同，但报告有效批次、样本和损失定义保持一致。','',
        '权重、完整开发曲线、冻结选择与逐报告预测均已保存；独立复算见independent_audit.json。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    save(out/'independent_audit.json',{'status':'passed','reports':77,'method_report_checks':77*len(methods),
        'selection_sha256':sha256_file(out/'selection_locked.json'),'report_sha256':sha256_file(out/'final_report.json'),
        'program_sha256':sha256_file(Path(__file__)),
        'checks':['frozen data/weights/selection','project and normalized-text separation','independent fusion and metrics',
                  'head membership/tail invariance','all77 and unique76','cached0.6B and4B model identities']})
    save(out/'status.json',{'stage':'completed','updated_at':now(),'recommended_on_development':lock['recommended_method'],
        'distillation_both_metrics_improved':result['distillation_both_metrics_improved_vs_baseline'],'independent_audit':'passed'})
    print({'summary':overall,'speed':speed,'audit':'passed'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('select','evaluate','report'))
    p.add_argument('--output',type=Path,default=OUT);p.add_argument('--device',default='cuda:1');a=p.parse_args()
    if a.action=='select':select(a.output.resolve())
    elif a.action=='evaluate':evaluate(a.output.resolve(),a.device)
    else:report(a.output.resolve())
