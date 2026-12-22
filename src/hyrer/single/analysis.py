"""Verified offline analysis from sealed input, prediction and development receipts."""
from collections import Counter
import csv
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .cohort import Cohort, mean
from .common import CFG, EXP, WORK, SIZES, check, receipt, reports, save
from .comparisons import rq1
from .components import rq2, rq3, band
from .diagnostics import evidence_rows, leader_summary
from .infer import FREEZE, MAIN, CAPACITY, ARMS, PRED
from .ledger import audit_tables
from .paired import PLAN
from .public import publish
from .replay import build, METRICS, REPLAY, scored
from .resources import rq4
from .retrieve import paths
from .status import refresh
from .tables import Book, OUTPUT, number, csv_file


def development(frozen, data):
    check(frozen['trials'] == 1 and frozen['fusion'] == CFG['fusion'] and
          frozen['epoch'] == EXP['epoch'] == 3 and frozen['main'] == MAIN == PLAN['main']
          and frozen['config_sha256'] == digest(CFG) and
          frozen['validation_sha256'] == sha256_file(PRED/'S3/validation'/MAIN/'complete.json'),
          'Development protocol changed')
    book = Book('validation', '唯一开发集确认与部署检查点',
                '主模型在训练前已指定为 E5-20261203 第 3 轮。开发集只确认一次预设的 0.75z + 0.25u + 4p。'
                '未扫描其他融合系数，未用其他种子、测试集或 Java 指标更换检查点。')
    book.add('confirmation', '全体开发报告上的确认', [data.summary(k) for k in ('A','Max','Full')])
    book.file('lock', '冻结时间、权重、系数与输入指纹', [dict(
        model=MAIN, epoch=frozen['epoch'], trials=frozen['trials'], **frozen['fusion'],
        adapter_sha256=frozen['adapter_sha256'], validation_sha256=frozen['validation_sha256'],
        code=frozen['code'], frozen_at=frozen['ended_utc'], lock_sha256=sha256_file(FREEZE))])
    book.finish()


def aggregate_reference(data):
    groups = ('max','top3_mean','normalized_logsumexp')
    train = {k:[] for k in groups}
    for row in reports('train'):
        path = paths('S3','train',row['dataset_row'])[0]
        raw = read_json(path)
        for k in groups:
            ranked = [p for p,_ in raw['rankings'][k][:50]]
            train[k].append(scored(ranked,row['gold'])['metrics'])
    table = []
    for name in groups:
        table.append(dict(split='train', method=name, n=SIZES['train'],
                          **{k:mean([r[k] for r in train[name]]) for k in METRICS}))
    for split in ('validation','test','ghrb'):
        for name in groups:
            row = data[split].summary('A' if name=='max' else name)
            table.append(dict(split=split, method=name, n=row['n'], **{k:row[k] for k in METRICS}))
    return table


def cases(data):
    rows = []
    for i, row in enumerate(data.refs):
        a, full = data.cases['A'][i], data.cases['Full'][i]
        old, new = a['first_rank'], full['first_rank']
        reachable = len(set(row['gold']).intersection(row['files']))
        if full['status'] != 'ok':
            group = '请求失败'
        elif not reachable:
            group = '索引内无标签'
        elif not new:
            group = '合格但未进候选'
        elif new > 10:
            group = '候选命中但未入前十'
        elif new > 1:
            group = '前十命中但非首位'
        else:
            group = '首位命中'
        event = ('保持首位' if old == new == 1 else '失去首位' if old == 1 else
                 '升至首位' if new == 1 else '均未首位')
        rows.append(dict(split=data.split, position=row['position'], dataset_row=row['dataset_row'],
                         repository=row['repository'], issue_id=row['issue_id'], before_fix_sha=row['before_fix_sha'],
                         group=group, event=event, gold=row['gold'], reachable=reachable,
                         A_band=band(old), A_rank=old or None, A_path=a['first_path'],
                         Full_band=band(new), Full_rank=new or None, Full_path=full['first_path'],
                         A_top1=a['ranking'][0] if a['ranking'] else '',
                         Full_top1=full['ranking'][0] if full['ranking'] else '',
                         A_AP=a['metrics']['MAP@10'], Full_AP=full['metrics']['MAP@10'],
                         input_sha256=data.records['S3'][i]['input_sha256']))
    check(len(rows) == data.n and sum(r['group']=='首位命中' for r in rows)
          == sum(data.metrics['Full']['Top1']), 'Case analysis denominator')
    return rows


def case_tables(data):
    book = Book('cases', '逐报告回放与未命中归类',
                '以原始修复标签中最先命中的路径计算名次。空名次表示未命中。每条报告只计入一个结果类别，'
                '另列首位得失。分类只描述排序结果，不推断代码故障的根因。')
    book.add('aggregation', '全部 S3 逐块分数的三种文件聚合', aggregate_reference(data),
             note='训练、开发及 Java 的额外行仅提供原始检索记录。正式聚合对照使用 SWE 测试集。')
    for split, cohort in data.items():
        book.file(split+'-metrics', split+' 逐报告指标与首个命中（含离线回放）', cohort.rows())
        if split not in ('test','ghrb'):
            continue
        events = cases(cohort)
        counts = Counter(r['group'] for r in events)
        summary = [dict(dataset=split, group=key, n=n, fraction=n/cohort.n,
                        gained=sum(r['group']==key and r['event']=='升至首位' for r in events),
                        lost=sum(r['group']==key and r['event']=='失去首位' for r in events))
                   for key,n in sorted(counts.items())]
        book.add(split+'-groups', split+' 结果分类与首位得失', summary)
        book.file(split+'-diagnostics', split+' 全部报告分类及新旧首位路径', events)
        leaders = [] if split=='test' else None
        book.file(split+'-files', split+' 全部原标签与各阶段首位路径的名次、片段 ID 和评分',
                  evidence_rows(cohort,leaders))
        book.lines.extend(['A_rank 包括第 50 名以后的原始文件排名。只有入围文件才有 u 与 fused。'
                           'selected_logits 与 selected_ids 按检索块序一一对应。空白表示该项未参与评分。', ''])
        if leaders is not None:
            book.add('aggregation-profile','SWE 三种检索聚合的首位文件特征',leader_summary(leaders,cohort),
                     note='统计每条报告的首位文件含多少物理块。首位得失相对检索 Max，one_chunk 是首位'
                          '只有一块的报告数。最后一列为直接按全部块计算归一化 LogSumExp 的最大绝对偏差。')
            book.file('aggregation-leaders','逐报告三种聚合的首位文件、块数与分数',leaders)
        chosen = {}
        for row in events:
            if row['event'] != '保持首位':
                key = (row['group'], row['event'], row['A_band'])
                chosen.setdefault(key, row)
        if chosen:
            book.add(split+'-examples', split+' 按原始顺序抽取的案例', chosen.values(),
                     columns=['position','repository','issue_id','group','event','A_band','Full_band'],
                     note='按结果类别、首位得失及原检索名次档分组，取每组第一条。省略两者首位均正确的组。'
                          '完整路径见 CSV，所有报告的分类均已单独保留。')
    book.finish()


def validate_outputs(book):
    for key, expected in book.tables.items():
        path = book.path/(key+'.csv')
        with path.open(newline='') as stream:
            for row, original in zip(csv.DictReader(stream), expected, strict=True):
                check(row == {k:str(number(v)) for k,v in original.items()}, path)
                if 'p_holm' in row:
                    check(sum(int(row[k]) for k in ('wins','ties','losses')) == int(row['n'])
                          and 0 < float(row['p_raw']) <= float(row['p_holm']) <= 1
                          and float(row['low_pp']) <= float(row['high_pp']), path)
                for k in METRICS:
                    if k in row:
                        check(0 <= float(row[k]) <= 1, (path,k))
    for path in book.path.glob('*.csv'):
        check(f'({path.name})' in (book.path/'table.md').read_text(), ('Unlinked table',path))


def end_checks(data, books):
    swe, java = data['test'], data['ghrb']
    for group, expected in [('rq1', {'original':8, 'recovered':8, 'paired-original':7,
                                    'paired-recovered':7, 'paired-filtered':7}),
                            ('rq2', {'ranking':7, 'paired':5, 'decomposition':2, 'transitions':8}),
                            ('rq3', {'prefix':6, 'aggregation':3, 'objectives':10,
                                     'paired-objectives':9, 'terms':5, 'paired-components':13}),
                            ('rq4', {'projects':14, 'transfer':2, 'paired-transfer':1,
                                     'paired-original':6, 'paired-recovered':3, 'capacity':5,
                                     'ratios':3, 'training':6, 'checkpoints':18})]:
        for table,n in expected.items():
            check(len(books[group].tables[table]) == n, (group, table))
    check(len(swe.records['S3'][0]['times']) == 10 and len(ARMS) == 6 and len(CAPACITY) == 5,
          'Missing evaluations')
    for split in ('test','ghrb','validation'):
        obj = data[split]
        check(obj.n == SIZES[split], split)
        for k in ('A','Full'):
            check(len(obj.ap[k]) == obj.n, k)
    for item in books.values():
        validate_outputs(item)
    # Cross-reference the exact main-model cells shared by all four questions.
    for group, key in [('rq1','original'), ('rq2','ranking'), ('rq3','prefix'), ('rq4','capacity')]:
        cell = next(r for r in books[group].tables[key] if r['method']=='Full')
        check(cell['MAP@10'] == swe.summary('Full')['MAP@10'], (group,key))
    same = [r for r in books['rq3'].tables['objectives'] if r['method'] == MAIN][0]
    check(same['MAP@10'] == swe.summary('Full')['MAP@10'] and
          books['rq4'].tables['transfer'][1]['MAP@10'] == java.summary('Full')['MAP@10'],
          'Model alias mismatch')


def analyze():
    started = time()
    frozen = read_json(FREEZE)
    audit_tables(all_modes=True)
    data = {}
    for split in ('validation','ghrb','test'):
        modes = EXP['prefix_modes'] if split == 'test' else ('S3',)
        records = {mode:build(mode, split) for mode in modes}
        data[split] = Cohort(split, reports(split), records)
    development(frozen, data['validation'])
    case_tables(data)
    books = {}
    for i, action in enumerate((rq1,rq2,rq3,rq4),1):
        print('Building tables and paired comparisons', i, flush=True)
        books[f'rq{i}'] = action(data['test'], data['ghrb']) if i == 4 else action(data['test'])
    end_checks(data, books)
    # A result already sealed as an independent stage must agree bit-for-bit on every CSV.
    for name in ('rq1', 'rq3', 'ghrb'):
        previous = WORK/'verified'/f'{name}-tables.json'
        if previous.exists():
            dest = books['rq4' if name=='ghrb' else name].path
            proof = read_json(previous)
            check(proof['lock_sha256'] == sha256_file(FREEZE), name)
            for file, old in proof['outputs'].items():
                if file.endswith('.csv'):
                    check(old == sha256_file(dest/file), ('Stage/final mismatch', file))
    publish()
    sources = {str(p.relative_to(WORK)):sha256_file(p) for p in sorted(REPLAY.glob('*/*/complete.json'))}
    meta = receipt(started, analysis_plan_sha256=digest(PLAN), lock_sha256=sha256_file(FREEZE),
                   success=4, failed=0, replay=sources, raw_tests={
                       split:sorted(data[split].bank.used) for split in ('test','ghrb')})
    for group, book in books.items():
        result = {p.name:sha256_file(p) for p in sorted(book.path.iterdir()) if p.is_file()}
        save(WORK/'analysis'/(group+'.json'), dict(meta, group=group, outputs=result))
    save(WORK/'analysis/complete.json', meta)
    refresh()
    print('Verified RQ1–RQ4', {s:len(keys) for s,keys in meta['raw_tests'].items()}, flush=True)


if __name__ == '__main__':
    analyze()
