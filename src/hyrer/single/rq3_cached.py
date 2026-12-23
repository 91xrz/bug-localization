"""Offline fixed-head and training-stage comparisons on existing, sealed predictions."""
from math import isclose
import subprocess
import sys
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .cohort import mean
from .common import EXP, atomic, check, receipt, save
from .infer import MAIN
from .public import csv_rows
from .replay import METRICS
from .rq3_figure import heatmap
from .rq3_grid import validation_grid
from .rq3_queue import CACHE, CONFIG, GROUP, PLAN, PUBLIC, preflight
from .rq3_records import load, evaluate, source_rankings, terms_rankings, add_means
from .status import refresh
from .tables import Book


def book_for(title,intro):
    return Book(GROUP,title,intro,root=ROOT/'results')


def finish(book,stage,started,n):
    atomic(PUBLIC/(stage+'.md'), ('\n'.join(book.lines).strip()+'\n').encode())
    save(CACHE/f'{stage}.json',receipt(started,success=n,failed=0,plan=sha256_file(CONFIG),
         page=sha256_file(PUBLIC/(stage+'.md'))))
    refresh()


def summary(name, metrics):
    return dict(method=name,n=len(metrics[name]['Top1']),**{k:mean(v) for k,v in metrics[name].items()})


def max_full_rows(metrics,arms):
    names = ['0.6B']+[f'{arm}-{s}' for arm in arms for s in (*EXP['seeds'],'mean')]
    for name in names:
        row = dict(method=name,n=len(metrics[name]['Top1']))
        for stage,key in [('Max','Max-'+name),('Full',name)]:
            row.update({stage+'_'+m:mean(metrics[key][m]) for m in METRICS})
        for k in ('Top10','Recall@10','Top50','Recall@50'):
            check(metrics[name][k]==metrics['Max-'+name][k],(name,k))
        row['gain_pp'] = 100*(row['Full_MAP@10']-row['Max_MAP@10'])
        yield row


def max_full_table(book,key,metrics,arms):
    data = list(max_full_rows(metrics,arms))
    book.file(key,'Max 与 Full 各阶段全量指标',data)
    book.lines.extend(['## 纯 Max 与完整融合的同模型比较','',
        'Max 为各自的文件最高片段分排序。Full 为各自前十经过 Joint 和先验融合后的排序。'
        'mean 先在每条报告上平均两种子的指标。增量为同一行 Full 相对 Max 的 MAP@10 变化。','',
        '|模型|Max MAP@10|Full MAP@10|增量 pp|Max Top-1|Full Top-1|共同 Recall@10|',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for r in data:
        book.lines.append(f"|{r['method']}|{r['Max_MAP@10']:.2%}|{r['Full_MAP@10']:.2%}|"
                          f"{r['gain_pp']:+.3f}|{r['Max_Top1']:.2%}|{r['Full_Top1']:.2%}|{r['Full_Recall@10']:.2%}|")
    book.lines.append('')


def order_rows(records,rankings,*,include_pool=False):
    for i,r in enumerate(records):
        row = dict(position=r['position'],dataset_row=r['dataset_row'],input_sha256=r['input_sha256'])
        if include_pool:
            row.update(A=r['pool'])
        yield dict(**row,**{name:[j+1 for j in ranks[i]] for name,ranks in rankings.items()})


def ap_rows(records,metrics):
    for i,r in enumerate(records):
        yield dict(position=r['position'],dataset_row=r['dataset_row'],repository=r['repository'],
                   issue_id=r['issue_id'],**{m:v['MAP@10'][i] for m,v in metrics.items()})


def cached_inputs(rebuild=False):
    records = load('cached',rebuild=rebuild)
    rankings = {**terms_rankings(records),**source_rankings(records)}
    check(rankings['Full']==rankings[MAIN] and rankings['Max']==rankings['Max-'+MAIN],MAIN)
    metrics = evaluate(records,rankings)
    add_means(metrics,EXP['objectives'])
    for key in ('terms','objectives'):
        for r in csv_rows(f'rq3/{key}.csv'):
            check(all(isclose(mean(metrics[r['method']][m]),float(r[m]),abs_tol=1e-12)
                      for m in METRICS),r['method'])
    by_pos = {r['position']:(r,i) for i,r in enumerate(records)}
    for row in csv_rows('cases/test-metrics.csv'):
        name = row['method']
        if name not in metrics:
            continue
        pos = int(row['position'])
        r,i = by_pos[pos]
        check(row['input_sha256']==r['input_sha256'] and int(row['dataset_row'])==r['dataset_row']
              and all(isclose(metrics[name][m][i],float(row[m]),abs_tol=1e-12) for m in METRICS),
              (pos,name))
    return records, rankings, metrics


def publish_cached(*,rebuild=False):
    started = time()
    preflight()
    records,rankings,metrics = cached_inputs(rebuild)
    validation = load('validation',rebuild=rebuild)
    grid,regions,evidence = validation_grid(validation)
    book = book_for('3.4.3 与 3.5　固定前十的评分组合和各目标的纯 Max 成绩',
        'S3 候选与完整修复标签不变。主种子为 E5-20261203 第三轮。'
        '所有七种组合均由同一组 Max 前十入围，尾部沿用 Max 顺序。')
    terms = []
    for name,formula in PLAN['terms'].items():
        row = summary(name,metrics)
        row.update(formula=formula,gap_pp=100*(mean(metrics['Full']['MAP@10'])-row['MAP@10']))
        check(all(metrics[name][k]==metrics['Max'][k] for k in ('Top10','Recall@10')),name)
        terms.append(row)
        print('Term',name,row['MAP@10'],row['Top1'],flush=True)
    book.add('terms','七种非空组合',terms,
             columns=['method','formula','MAP@10','MRR@10','Top1','Top5','Top10','Recall@10','gap_pp'],
             note='gap_pp 是 Full 减本行的 MAP@10 差值。仅用先验时按 A 的原始次序处理同分。'
                  'Joint 单独排序与 0.25u 的排序一致。去 Max 保留 0.25u + 4p。')
    max_full_table(book,'original-max-full',metrics,EXP['objectives'])
    book.file('cached-orders','各模型及七种组合的完整顺序，数值为在 A 中从 1 开始的名次',
              order_rows(records,rankings,include_pool=True))
    book.file('cached-ap','SWE 测试集逐报告 AP@10，含双种子均值',ap_rows(records,metrics))
    book.lines.extend(['## 开发集敏感性','',
        '![开发集 MAP@10 热力图](validation-heatmap.svg)','',
        '冻结后追加分析，仅使用 400 条开发报告，每格固定前十，按 (1−β)z + βu + λp 重排。'
        '局部邻域取 β ∈ [0.15, 0.35] 和 λ ∈ [3, 5]。within_default 表示与冻结点的绝对差不超过 0.5 个百分点，'
        'within_best 表示与整张网格的最高值差距不超过 0.5 个百分点。未用网格结果选择权重。',''])
    book.file('validation-grid','全部 357 组参数和分数',grid)
    book.file('validation-regions','全网格及 25 组邻域的汇总，各 MAP 值为原始比例',regions)
    book.file('validation-head','开发集 Max 前十按名次存储的路径和 z、u、p',evidence)
    heatmap(grid,PUBLIC/'validation-heatmap.svg')
    subprocess.run([sys.executable,'scripts/render_rq3_figure.py'],cwd=ROOT,check=True)
    print('Development sensitivity',regions,flush=True)
    finish(book,'cached',started,len(records))


if __name__=='__main__':
    publish_cached()
