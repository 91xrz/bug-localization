"""Validated numeric tables. CSV metrics use [0,1], Markdown metrics are percentages."""
import csv
from io import StringIO
import json
import math
from numbers import Integral, Real

import numpy as np

from hyrer.config import ROOT
from .common import atomic, check
from .replay import METRICS

OUTPUT = ROOT/'results/blranker'
PERCENT = {*METRICS, 'completion', 'A', 'Full', 'BLAgent', 'LocAgent_post', 'fraction',
           'head_overlap', 'pool_overlap', 'evidence_overlap', 'same_top1', 'NoJoint_MAP@10'}
STAT_COLUMNS = ['scope','left','right','n','delta_pp','low_pp','high_pp','wins','ties','losses',
                'p_raw','p_holm','tests']
COLUMNS = {
    'method':'方法', 'arm':'目标', 'mode':'索引', 'seed':'种子', 'n':'报告数', 'dataset':'数据集',
    'scope':'范围', 'left':'左项', 'right':'右项', 'delta_pp':'差值 pp', 'low_pp':'95% 下界',
    'high_pp':'95% 上界', 'wins':'胜', 'ties':'平', 'losses':'负', 'tests':'族大小',
    'failed_by_seed':'各种子失败', 'successful_by_seed':'各种子成功', 'completion':'完成率',
    'additional_calls':'追加调用', 'changed':'变动列表', 'removed':'移除路径', 'budget':'预算',
    'gained':'新增首位', 'lost':'丢失首位', 'net':'净增首位', 'failed':'失败', 'success':'成功',
    'from_method':'起点', 'to_method':'终点', 'from_rank':'原首个命中', 'miss':'未命中',
    'project':'项目', 'LocAgent_post':'补跑 LocAgent', 'stage':'阶段', 'epoch':'轮次',
    'label':'条目', 'value':'数值', 'reference':'参照', 'quantity':'量', 'model':'模型',
    'seconds':'秒', 'minutes':'分钟', 'files':'文件', 'chunks':'块', 'split':'划分',
    'sign':'分差符号', 'pairs':'文件对', 'reports':'报告', 'metric':'指标',
    'short':'不足 50', 'empty':'空结果', 'mean_loss':'平均损失', 'fraction':'比例',
    'top1_count':'首位命中数', 'max_mean':'Max 均值（秒）', 'joint_mean':'Joint 均值（秒）',
    'score_mean':'评分均值（秒）', 'transfer':'来源',
    'mean_s':'均值 s', 'median_s':'中位数 s', 'p95_s':'P95 s', 'allocated_GiB':'峰值 GiB',
    'reserved_GiB':'预留峰值 GiB', 'Top1':'Top-1', 'Top5':'Top-5', 'Top10':'Top-10',
    'short_H':'不足 H', 'NoJoint_MAP@10':'同宽去 Joint MAP@10', 'Joint_pp':'Joint 增量 pp',
    'vs_Max_pp':'相对 Max pp', 'divisor':'蒸馏除数', 'kd_weight':'原始 MSE 权重',
    'cumulative_seconds':'累计秒数', 'peak_allocated':'显存峰值（字节）',
    'batch_group':'分组', 'changed_files':'分数变动文件数', 'mean_abs':'平均绝对差', 'max_abs':'最大绝对差',
    'first_changed':'首位变化', 'set_changed':'前十集合变化', 'Top1_gained':'首位新增',
    'Top1_lost':'首位丢失', 'Top10_gained':'前十新增', 'Top10_lost':'前十丢失',
    'Top50':'Top-50', 'low_s':'95% 下界 s', 'high_s':'95% 上界 s',
}


def number(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, Real):
        check(math.isfinite(value), 'Nonfinite result cell')
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return '' if value is None else value


def csv_file(path, data):
    data = iter(data)
    first = next(data)
    keys = list(first)
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    def write(row):
        check(row.keys() == first.keys(), (path, row.keys() ^ first.keys()))
        writer.writerow({k:number(row[k]) for k in keys})
    write(first)
    for row in data:
        write(row)
    atomic(path, stream.getvalue().encode())


def display(key, value):
    v = number(value)
    if isinstance(v, Real):
        if key in PERCENT:
            return f'{100*v:.2f}%'
        if key.startswith('p_'):
            return f'{v:.6f}'
        if key.endswith('_pp'):
            return f'{v:+.3f}'
        if key.endswith('_s') or key.endswith('_error'):
            return f'{v:.6g}'
        if not isinstance(v, Integral):
            return f'{v:.4f}'
    return str(v).replace('|', '\\|').replace('\n', ' ')


class Book:
    def __init__(self, group, title, intro, root=OUTPUT):
        self.path = root/group
        self.lines = [f'# {title}', '', intro, '',
            '表中准确率和覆盖率为百分数，CSV 保留 0 到 1 的原始值。差值为左项减右项，pp 表示百分点。'
            '空白表示不适用。未额外注明时，全体报告为分母，失败计零。', '']
        self.tables = {}

    def add(self, key, title, rows, *, columns=None, note=''):
        data = list(rows)
        check(key not in self.tables and data, key)
        self.tables[key] = data
        csv_file(self.path/(key+'.csv'), data)
        columns = columns or list(data[0])
        self.lines.extend([f'## {title}', '', f'[完整 CSV]({key}.csv)', ''])
        if note:
            self.lines.extend([note, ''])
        self.lines.append('|' + '|'.join(COLUMNS.get(k,k) for k in columns) + '|')
        self.lines.append('|' + '|'.join('---' for _ in columns) + '|')
        for row in data:
            self.lines.append('|' + '|'.join(display(k,row[k]) for k in columns) + '|')
        self.lines.append('')

    def stats(self, key, title, results, *, note=''):
        family = results[0]['family']
        check(all(t['family'] == family and t['tests'] == len(results) for t in results), family)
        self.add(key, title, results, columns=STAT_COLUMNS, note=(
            f'检验族 `{family}`。逐报告 AP@10 按项目分层配对自助法及双侧随机化各 20,000 次，'
            '随机种子 20261218。区间为逐项 95% 区间，p_holm 在本族内调整。胜平负以 1e-12 为容差。'
            'CSV 的 test_id 相同表示复用同一原始检验。'+note))

    def file(self, key, text, rows):
        csv_file(self.path/(key+'.csv'), rows)
        self.lines.extend([f'[{text}]({key}.csv)', ''])

    def finish(self):
        atomic(self.path/'table.md', ('\n'.join(self.lines).strip()+'\n').encode())
