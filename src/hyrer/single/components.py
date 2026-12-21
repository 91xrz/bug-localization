"""RQ2 gain decomposition and RQ3 structure, aggregation, training and evidence contrasts."""
from collections import Counter
import numpy as np

from hyrer.config import read_json
from .cohort import mean
from .common import EXP, RUN, WORK, check
from .comparisons import history
from .paired import FAMILIES, objective_contrasts
from .replay import INTERNAL, FIXED
from .tables import Book

BINS = ('1', '2–10', '11–50', 'miss')


def band(rank):
    return BINS[3] if not rank else BINS[0] if rank == 1 else BINS[1] if rank <= 10 else BINS[2]


def transitions(data, origin, target):
    before, after = data.cases[origin], data.cases[target]
    events = Counter((band(a['first_rank']), band(b['first_rank']))
                     for a,b in zip(before, after, strict=True))
    check(sum(events.values()) == data.n and all(events['miss', k] == events[k, 'miss'] == 0
          for k in BINS[:-1]), 'Unchanged candidates cannot gain or lose coverage')
    rows = []
    for k in BINS:
        cells = {col:events[k,col] for col in BINS}
        rows.append(dict(from_method=origin, to_method=target, from_rank=k, **cells, n=sum(cells.values())))
    change = data.first_changes(target, origin)
    check(change['gained'] == events['2–10','1'] + events['11–50','1']
          and change['lost'] == events['1','2–10'] + events['1','11–50'], target)
    return rows, dict(from_method=origin, to_method=target, **change,
                      from_2_to_10=events['2–10','1'], from_11_to_50=events['11–50','1'],
                      lost_to_2_to_10=events['1','2–10'], lost_to_11_to_50=events['1','11–50'])


def decomposition(data):
    result = []
    for k in ('MAP@10','Top1'):
        a, mid, full = (data.metrics[name][k] for name in ('A','M','Full'))
        inclusion, reorder, total = mid-a, full-mid, full-a
        check(np.allclose(inclusion+reorder,total,rtol=0,atol=1e-14), k)
        result.append(dict(metric=k, n=data.n, entry_pp=100*mean(inclusion),
                           rerank_pp=100*mean(reorder), total_pp=100*mean(total)))
    return result


def positions(data):
    for i,ref in enumerate(data.refs):
        row = dict(position=ref['position'], dataset_row=ref['dataset_row'], repository=ref['repository'],
                   issue_id=ref['issue_id'], gold=ref['gold'])
        for name in ('A','M','Max','Full'):
            x = data.cases[name][i]
            row.update({name+'_rank':x['first_rank'] or None, name+'_band':band(x['first_rank']),
                        name+'_path':x['first_path'], name+'_AP':x['metrics']['MAP@10'],
                        name+'_top1':x['ranking'][0] if x['ranking'] else ''})
        yield dict(row, entry_AP=row['M_AP']-row['A_AP'], rerank_AP=row['Full_AP']-row['M_AP'],
                   total_AP=row['Full_AP']-row['A_AP'])


def rq2(data):
    book = Book('rq2', 'RQ2　同一候选内的重排与收益分解',
                'S3 候选、片段、先验与原始报告逐条相同。通用 0.6B、4B、8B 与 Full 采用各自的 Max 前十、'
                '相同的 Joint 和融合系数。8B 仅作容量对照。M 在 Max 选出的前十内按 A 顺序排列。')
    book.add('ranking', '固定候选评测', [data.summary(k) for k in INTERNAL],
             note='逐报告断言候选集合、Top-50 和 Recall@50 一致。未命中候选的报告保留在全分母内。')
    book.stats('paired', '同候选主比较',
               data.bank.family('rq2_shared_pool', FAMILIES['rq2_shared_pool'], data.ap),
               note='Full 对 M 和 Max 的检验统一见 RQ3 组件族。')
    book.add('decomposition', '先更换入围文件，再调序', decomposition(data),
             note='entry 为 M−A，rerank 为 Full−M，总计为 Full−A。等式逐条成立，分解依赖比较顺序。')
    matrix, changes = [], []
    for origin in ('A','Max'):
        rows, delta = transitions(data, origin, 'Full')
        matrix.extend(rows)
        changes.append(delta)
    book.add('transitions', '首个修复文件名次转移', matrix,
             note='行为原名次，列为 Full 名次。miss 表示候选未命中。多文件修复的首个命中文件可能改变。')
    book.add('head-changes', '新增首位与丢失首位', changes,
             note='from 列按升至首位前的名次分组，lost_to 列按丢失首位后的名次分组。')
    book.file('positions', '逐报告首个命中、首位文件与 AP 分解', positions(data))
    history(book, data)
    book.finish()
    return book


def overlap(left, right):
    a, b = set(left), set(right)
    return len(a & b) / len(a | b) if a or b else 1.


def overlap_rows(records):
    result = []
    for mode in ('S0','S1'):
        pairs = list(zip(records['S3'], records[mode], strict=True))
        def stats(a,b):
            x,y = a['cases']['A']['ranking'], b['cases']['A']['ranking']
            return (overlap(x,y), overlap(x[:10],y[:10]), overlap(a['chunk_ids'],b['chunk_ids']),
                    int(x[:1] == y[:1]))
        values = np.array([stats(*pair) for pair in pairs])
        result.append(dict(mode=mode, reference='S3', n=len(pairs),
                           **dict(zip(('pool_overlap','head_overlap','evidence_overlap','same_top1'),
                                      values.mean(axis=0), strict=True))))
    return result


def supervision_rows():
    audit = read_json(WORK/'audit/supervision.json')
    protocol = read_json(RUN/'supervision/protocol.json')
    result = [dict(label=k, value=v) for k,v in [
        ('训练报告', audit['success']), ('有效报告',audit['eligible']),
        ('没有正例',audit['reasons'].get('no_positive',0)), ('没有负例',audit['reasons'].get('no_negative',0)),
        ('有效但不足 12 对',audit['reasons'].get('partial',0)), ('文件对总数',audit['pairs']),
        ('教师分差为正',audit['signs'].get('positive',0)), ('教师分差为零',audit['signs'].get('zero',0)),
        ('教师分差为负',audit['signs'].get('negative',0)), ('σ（训练分差残差的 RMS）',protocol['scale'])]]
    for name in ('high','boundary','coverage','fill'):
        result.append(dict(label=name, value=audit['kinds'].get(name,0)))
    return result


def rq3(data):
    book = Book('rq3', 'RQ3　检索与重排组件对照',
                '所有组件均在相同测试报告上评价。除明确列出的训练目标外，所用 E5 均为 20261203 第 3 轮。'
                '结构对照只改变索引前缀，重排统一读取 S3 文本，不按变体重训。')
    prefix = []
    for mode in ('S0','S1','S3'):
        for name in ('A','Full'):
            target = name if mode=='S3' else mode+'-'+name
            prefix.append(dict(mode=mode, **data.summary(target)))
    book.add('prefix', '结构上下文与检索、端到端结果', prefix,
             note='S0 只有正文，S1 有路径，S3 另含类与签名。物理区间和块标识按 S3 预算预先固定。')
    book.add('overlap', '结构变化后的候选重合', overlap_rows(data.records),
             note='按报告计算候选文件、检索前十与入选块 ID 的交并比后取均值。末列为检索首位文件相同的报告比例。')
    book.add('aggregation', 'S3 原始逐块余弦的文件级聚合',
             [data.summary(k) for k in ('A','top3_mean','normalized_logsumexp')],
             note='A 取最大值。top3_mean 取最多三个最高分的均值。归一化 LogSumExp 用所有块，温度为 0.1。')
    book.add('supervision', '一次性 4B 教师监督与训练资格', supervision_rows(),
             note='正负号按教师对正确文件与负文件的 Max 分差定义，保留全部符号。')
    targets = ['0.6B'] + [f'{arm}-{seed}' for arm in EXP['objectives'] for seed in (*EXP['seeds'],'mean')]
    book.add('objectives', '训练目标和双种子结果', [data.summary(k) for k in targets],
             note='各目标固定第 3 轮。mean 在每条报告上对两个种子的指标取平均，不合并排名。'
                  'E1 只用标签，E3 为未缩放的分差 MSE，E5 为标签与经 σ 校准的分差损失。')
    book.file('objective-cases', '各目标单种子和双种子均值的逐报告 AP@10',
              (dict(position=ref['position'], dataset_row=ref['dataset_row'],
                    **{k:data.ap[k][i] for k in targets}) for i,ref in enumerate(data.refs)))
    book.stats('paired-objectives', '目标对照与双种子均值检验',
               data.bank.family('rq3_objectives', objective_contrasts(), data.ap))
    book.add('evidence', '相同候选上的单片段和最多三个片段',
             [data.summary(k) for k in ('Single','Max')],
             note='Single 按原检索块序取第一个片段的原始重排分，Max 取文件内最大值。均无 Joint 或先验。'
                  '此处只回放准确率，没有单独计时。')
    terms = [dict(data.summary(k), **data.first_changes('Full', k)) for k in FIXED]
    book.add('terms', '固定 Max 前十的评分项消融', terms,
             note='新增和丢失均以 Full 相对该行计算。NoJoint 使用 0.75z + 4p，NoPrior 使用 0.75z + 0.25u。'
                  '逐条验证 Top-10、Recall@10 和尾部顺序不变。')
    book.stats('paired-components', '结构、文件聚合、证据与固定前十的对照',
               data.bank.family('rq3_components', FAMILIES['rq3_components'], data.ap))
    book.finish()
    return book
