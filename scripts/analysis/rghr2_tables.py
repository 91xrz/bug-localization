"""Rebuild the publication tables from already evaluated experiments. No ranking or tuning."""
from collections import Counter
from pathlib import Path
import csv
import io
import math
import statistics
import numpy as np

from rghr2_inference import (CFG, OUT, DEST, ROOT, protocol, check, read, sha, ident,
                             EXTERNAL, manifest, generation)
from rghr2_data import seal
from rghr_statistics import METRICS

DOC = ROOT/'docs/rghr/v2'
MAIN = ('B0','P90','NoF','Edge','Exact','Trace','P90_Edge','P90_halfEdge','P90_Trace','BandRole','BandTrace')
COMMENT = dict(B0='正式方法或其外部同口径回放',P90='检验标签与路径的相关性',NoF='上一轮方案',
               Edge='仅普通调用图',Exact='只使用同参数证据',Trace='外部主方法，无路径先验',
               P90_Edge='同路径规则下的普通图',P90_halfEdge='匹配粗图系数',
               P90_Trace='开发阶段主方法，含路径先验',BandRole='保留原 B 前十成员的角色对照',
               BandTrace='保留原 B 前十成员及分数集合',P90_Aligned='同调用内允许不同参数供证')


def write_csv(name, data):
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator='\n')
    for row in data:
        w.writerow(['' if x is None else (f'{x:.9f}' if isinstance(x,float) else x) for x in row])
    seal(DOC/name,buf.getvalue().encode('utf-8-sig'))


def timing(split):
    table = Counter()
    original = Counter()
    query = Counter()
    max_residual = 0.
    n = 0
    for m in manifest(split):
        tag = ident(split,m)
        for group in ('traces','evidence','rankings/trace1'):
            table[group] += read(OUT/group/(tag+'.json'))['seconds']
        if split in EXTERNAL:
            rec = read(OUT/'external'/tag/'receipt.json')
            hyp = read(generation(split,m))
            original[hyp['origin']] += 1
            if hyp['origin']=='new':
                table['8B_in'] += hyp['input_tokens']
                table['8B_out'] += hyp['output_tokens']
            for i, (a,b) in enumerate(rec['queries']):
                key = ('A','Q0','F','L')[i]
                query[key+'_tokens'] += b
                query[key+'_trimmed'] += int(a!=b)
            max_residual = max(max_residual, rec['historical_max_residual'] or 0.)
            for key in ('seconds', 'chunks','nfiles','parser_errors'):
                table['external_'+key] += rec[key]
            for i, val in enumerate(rec['reuse']):
                table[('cache_dual','cache_single','cache_miss')[i]] += val
        n += 1
    return dict(n=n, totals=dict(table), query=dict(query), origin=dict(original), max_residual=max_residual)


def stats_table(families):
    pairs = [['分析组','数据','比较','n','MAP差','分层下限','分层上限','项目整群下限','项目整群上限',
              '双侧随机化p','Holm p','胜','平','负','项目宏增量','去最大收益','去收益前十','留一项目最小',
              '留一项目最大','排名改变','共同成功','共同成功差','单文件差','多文件差','有关联差','无关联差',
              'Top1纠正','Top1损失','新增正确@10','丢失正确@10','新增正确@50','丢失正确@50']]
    for family, split, tests in families:
        for label, t in tests.items():
            leave = list(t['leave_one_project_out'].values())
            per_seed = list(t['per_seed'].values())
            def d(group):
                return t['groups'][group].get('difference',{}).get('MAP@10')
            pairs.append([family,split,label,t['n'],t['delta'],*t['ci95_project_stratified_bootstrap'],
                          *t['ci95_project_cluster_resampling'],t['p_two_sided_paired_randomization'],t['p_holm'],
                          t['wins'],t['ties'],t['losses'],t['macro_project_delta'],t['delta_without_largest_gain'],
                          t['delta_without_10_largest_gains'],min(leave),max(leave),t['ranking_changed_reports'],
                          t['groups']['common_success']['n'],*[d(k) for k in ('common_success','single','multi','linked','unlinked')],
                          *[statistics.mean(c[k] for c in per_seed) for k in ('corrected_top1','broken_top1','new_gold@10',
                                                                           'lost_gold@10','new_gold@50','lost_gold@50')]])
    write_csv('paired.csv',pairs)


def main():
    lock = protocol()
    data = {}
    tests = []
    for family in ('development','development_c','external','external_c'):
        result = read(DEST/(family+'.json'))
        check(result['lock'] == sha(OUT/'protocol.json'),'Method changed')
        for split, record in result['reports'].items():
            tests.append((family,split,record['paired']))
            data.setdefault(split,{})['c' if family.endswith('_c') else 'retrieval'] = record
    tests.extend(('report1',s,stats) for s,stats in read(DEST/'matched.json').items())
    stats_table(tests)
    groups = [['数据','分组','样本','算法','阶段',*METRICS,'MAP差对B0','胜','平','负']]
    progress = [['实验编号','数据','样本','算法','状态','B MAP','AB MAP','ABC MAP','B差','AB差','ABC差',
                 'AB Top1','AB Top10','AB Top50','AB Recall10','AB Recall50','AB胜','AB平','AB负','AB宏增量',
                 '共用整组B打分秒','C新增推理秒','后续用途','备注']]
    all_runs = [['轮次','数据','样本','算法','阶段',*METRICS,'MAP差对B0','胜','平','负','Top1纠正','Top1破坏','排序改变']]
    cost = [['数据','阶段','项目','值']]
    for split in ('pilot','train','validation','lca','bb'):
        tm = timing(split)
        for label in ('totals','query','origin'):
            cost.extend([split,label,k,v] for k,v in tm[label].items())
        if split=='bb':
            cost.append([split,'双路复算','历史分数最大误差',tm['max_residual']])
        c_values = {}
        for section, r in data.get(split,{}).items():
            roles = r['roles']
            for arm, entries in roles['methods'].items():
                for stage, info in entries.items():
                    for group, m in info['groups'].items():
                        n = roles['counts'][group]
                        groups.append([split,group,n,arm,stage,*[m['means'][k] for k in METRICS],m['delta'],
                                       m['wins'],n-m['wins']-m['losses'],m['losses']])
                    if stage=='ABC':
                        c_values[arm] = info['groups']['all']
            for arm, item in r['costs'].items():
                cost.extend([split,'ABC/'+arm,k,v] for k,v in item['cost'].items())
                if item.get('peak_mib') is not None:
                    cost.append([split,'ABC/'+arm,'peak_mib',item['peak_mib']])
        for run in ('line1','guard1','trace1','report1'):
            path = OUT/'evaluation'/f'{run}_{split}.json'
            if not path.exists():
                check(split in EXTERNAL and run!='trace1','Missing evaluation')
                continue
            table=read(path)
            for arm, stages in table['methods'].items():
                for stage, v in stages.items():
                    all_runs.append([run,split,table['n'],arm,stage,*[v['means'][k] for k in METRICS],
                                     v['delta']['MAP@10'],v['wins'],v['ties'],v['losses'],
                                     v['top1_fixed'],v['top1_lost'],v['rank_changed']])
            if run!='trace1':
                continue
            for j, arm in enumerate((*MAIN, 'P90_Aligned'),1):
                if arm not in table['methods']:
                    continue
                b, ab = (table['methods'][arm][k] for k in ('B','AB'))
                c = c_values.get(arm,{})
                fresh = data.get(split,{}).get('c',{}).get('costs',{}).get(arm,{}).get('cost',{}).get('inference_seconds')
                if c:
                    n = table['n']
                    all_runs.append([run,split,n,arm,'ABC',*[c['means'][k] for k in METRICS],
                                     c['delta'],c['wins'],n-c['wins']-c['losses'],c['losses'],None,None,None])
                progress.append([f'{split}-{j:02d}',split,table['n'],arm,'含双种子C' if c else 'B与AB完成',
                                 b['means']['MAP@10'],ab['means']['MAP@10'],c.get('means',{}).get('MAP@10'),
                                 b['delta']['MAP@10'],ab['delta']['MAP@10'],c.get('delta'),
                                 *[ab['means'][k] for k in ('Top1','Top10','Top50','Recall@10','Recall@50')],
                                 ab['wins'],ab['ties'],ab['losses'],ab['macro'],tm['totals']['rankings/trace1'],fresh,
                                 {'B0':'基线','Trace':'解释分析','P90':'分组对照','Edge':'简单对照','P90_Trace':'仅开发对照'}.get(arm,'归档'),
                                 COMMENT[arm]])
    write_csv('progress.csv',progress)
    write_csv('runs.csv',all_runs)
    write_csv('groups.csv',groups)
    write_csv('cost.csv',cost)
    targets = read(DEST/'test_targets_abc.json')
    output = [['数据','项目','报告','修复前版本','路径','类别','阶段','方法','名次1','名次2']]
    for split, record in targets.items():
        for t in record['tests']:
            for arm, stages in t['ranks'].items():
                for stage, orders in stages.items():
                    output.append([split,t['repository'],t['issue_id'],t['before_fix_sha'],t['path'],t['kind'],
                                   stage,arm,orders[0],orders[1] if len(orders)>1 else None])
    write_csv('test_targets.csv',output)
    print('rows',len(progress)-1,len(all_runs)-1,len(groups)-1,len(output)-1)


if __name__=='__main__':
    main()
