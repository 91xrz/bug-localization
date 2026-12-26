"""SWE-bench three-seed training objective comparison at fixed checkpoints and fusion weights."""
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

from .common import atomic, save
from .objectives_data import collect, training_rows
from .objectives_figure import render
from .objectives_plan import (ARMS, CACHE, FIELDS, MEANS, MODELS, PLAN, PUBLIC, SEEDS, VIEWS,
                              contrasts, require)
from .objectives_verify import FILES, manifest, verify
from .paired import TestBank
from .tables import csv_file

TITLES = {'current':'当前报告权重 β=0.30、λ=1.5','frozen':'原冻结权重 β=0.25、λ=4','max':'仅 Max'}
NAMES = {'E1':'E1 仅标签监督','E3':'E3 仅分差蒸馏','E5':'E5 联合监督'}


def reduce_seeds(group):
    """Average within each report. Never pool model scores or count a report three times."""
    for arm in ARMS:
        runs = [group[f'{arm}-{s}'] for s in SEEDS]
        group[arm+'-mean'] = [{k:fmean(m[k] for m in trial) for k in FIELDS}
                              for trial in zip(*runs,strict=True)]


def summaries(view, group):
    maps = {k:fmean(m['MAP@10'] for m in items) for k,items in group.items()}
    for method,metrics in group.items():
        n = len(metrics)
        require(n==PLAN['reports'], (method,n))
        trials = [maps[f'{method[:2]}-{s}'] for s in SEEDS] if method in MEANS else []
        yield dict(view=view, method=method, n=n, failed=0, **{k:fmean(m[k] for m in metrics) for k in FIELDS},
                   top1_count=None if trials else sum(m['Top1'] for m in metrics),
                   MAP_sd=stdev(trials) if trials else None, first_two_MAP=fmean(trials[:2]) if trials else None,
                   change_pp=100*(maps[method]-fmean(trials[:2])) if trials else None,
                   gap_4B_pp=100*(maps['4B']-maps[method]))


def case_rows(inputs, group):
    for method, metrics in group.items():
        for src,m in zip(inputs,metrics,strict=True):
            yield dict(method=method,position=src['position'],dataset_row=src['dataset_row'],
                       repository=src['repository'],issue_id=src['issue_id'],**m)


def paper_rows(index):
    for method in ('4B','0.6B',*MEANS):
        row = dict(method=method,n=PLAN['reports'])
        for view in VIEWS:
            item = index[view,method]
            row[view+'_MAP'] = item['MAP@10']
            row[view+'_gap_pp'] = item['gap_4B_pp']
        yield row


def table(index, tests):
    lines = ['# SWE-bench 测试集上的三种子训练目标对照','',
             '固定 S3 单路检索和第 3 轮。三个目标各有三个种子，每个模型独立评估全部 1,294 条报告。'
             '新增 20261205 的 3,882 份预测，九份适配器共 11,646 份预测，失败数为 0。'
             '通用 0.6B 和 4B 教师各用一份原始预测。','',
             '![三种子均值、各模型的 MAP@10 与配对差值](objectives.svg)','',
             '## 表 7　不同训练目标对 0.6B 模型的影响','',
             '|模型|Max MAP@10|当前融合 MAP@10|与教师差距（百分点）|原融合 MAP@10|与教师差距（百分点）|',
             '|---|---:|---:|---:|---:|---:|']
    for r in paper_rows(index):
        name = r['method']
        title = NAMES[name[:2]] if name in MEANS else name
        gap = lambda v: '—' if name=='4B' else f"{r[v+'_gap_pp']:+.3f}"
        lines.append(f"|{title}|{r['max_MAP']:.6f}|{r['current_MAP']:.6f}|{gap('current')}|"
                     f"{r['frozen_MAP']:.6f}|{gap('frozen')}|")
    lines += ['','各训练目标列三种子均值。教师差距按同一列的 4B 减去对应模型计算。'
              '当前报告权重为 β=0.30、λ=1.5，原冻结权重为 β=0.25、λ=4。']
    for view in ('current','max','frozen'):
        lines += ['', '## '+TITLES[view], '',
                  '|训练目标|20261203|20261204|20261205|三种子平均 MAP@10|种子标准差|三种子的首位命中数|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            models = [index[view,f'{arm}-{s}'] for s in SEEDS]
            mean = index[view,arm+'-mean']
            cells = [NAMES[arm], *(f"{r['MAP@10']:.6f}" for r in models),
                     f"{mean['MAP@10']:.6f}", f"{mean['MAP_sd']:.6f}",
                     ' / '.join(str(r['top1_count']) for r in models)]
            lines.append('|'+'|'.join(cells)+'|')
        lines += ['', '|三种子均值比较|差值（百分点）|逐项 95% 区间|胜 / 平 / 负|原始 p|Holm p|',
                  '|---|---:|---:|---:|---:|---:|']
        for r in tests:
            if r['view']!=view or r['left'] not in MEANS:
                continue
            cells = [r['left'][:2]+' − '+r['right'].removesuffix('-mean'),f"{r['delta_pp']:+.3f}",
                     f"[{r['low_pp']:+.3f}, {r['high_pp']:+.3f}]",f"{r['wins']} / {r['ties']} / {r['losses']}",
                     f"{r['p_raw']:.6f}", f"{r['p_holm']:.6f}"]
            lines.append('|'+'|'.join(cells)+'|')
    lines += ['', '对每条报告先平均三个种子的 AP@10，再对 1,294 条报告配对。按项目分层的配对自助抽样和双侧配对随机化检验各 20,000 次，'
              '种子 20261218。每种排名下的三项对照各含三个种子和均值，共 12 项检验一起做 Holm 校正。'
              '区间反映报告抽样的不确定性，种子标准差为三个模型的样本标准差。','',
              '[表 7](table7.csv) · [全部指标](summary.csv) · [配对检验](paired.csv) · [训练记录](training.csv) · [推理记录](runs.csv)','',
              '逐报告指标按[当前融合](current-cases.csv)、[Max](max-cases.csv)、[原冻结融合](frozen-cases.csv)分列。','']
    return '\n'.join(lines)


def publish_tables(folder, inputs, metrics):
    bank = TestBank([r['repository'] for r in inputs],root=CACHE/'tests',options=PLAN['statistics'])
    index, tests = {}, []
    for view,group in metrics.items():
        require(tuple(group)==MODELS,view)
        reduce_seeds(group)
        csv_file(folder/f'{view}-cases.csv',case_rows(inputs,group))
        for row in summaries(view,group):
            index[view,row['method']] = row
        values = {name:[m['MAP@10'] for m in items] for name,items in group.items()}
        tests.extend(dict(view=view,**t) for t in bank.family('objectives_three_seeds_'+view,contrasts(),values))
        print('Computed 12 paired tests for',view,flush=True)
    csv_file(folder/'summary.csv',index.values())
    csv_file(folder/'paired.csv',tests)
    csv_file(folder/'table7.csv',paper_rows(index))
    (folder/'table.md').write_text(table(index,tests),encoding='utf-8')
    render(folder,index,tests)


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=CACHE) as temp:
        folder = Path(temp)
        csv_file(folder/'training.csv',training_rows())
        publish_tables(folder,*collect(folder))
        save(folder/'manifest.json',manifest(folder))
        verify(folder)
        for name in (*FILES,'manifest.json'):
            atomic(PUBLIC/name,(folder/name).read_bytes())


if __name__=='__main__':
    main()
