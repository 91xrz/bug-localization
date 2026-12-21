"""Tables for system-level comparisons, budgets, project sensitivity and the historical reference."""
from collections import Counter
import numpy as np

from hyrer.evaluation.protocol import FIELDS
from .cohort import mean
from .common import check
from .paired import FAMILIES, PLAN, holm
from .tables import Book


def system_row(method, n, failed, scores, seed='', additional_calls=0, **extra):
    failures = [int(v) for v in failed.split('/')]
    check(all(0 <= count <= n for count in failures), method)
    return dict(method=method, seed=seed, n=n, failed_by_seed=failed,
                successful_by_seed='/'.join(str(n-count) for count in failures),
                completion=1-sum(failures)/(n*len(failures)), additional_calls=additional_calls,
                **extra, **{k:scores[k] for k in FIELDS})


def external_tables(book, data):
    swe = data.split == 'test'
    for version, title, family, note in [
        ('original', '原预算端到端结果', 'rq1_original' if swe else 'rq4_external',
         '按已有本地适配、候选范围、输出长度与预算引用原始表格。不同系统的差异不能单独归因于重排器。'),
        ('recovered', '历史失败请求追加预算后', 'rq1_recovered' if swe else 'rq4_recovered_additional',
         '仅历史失败请求有机会补跑，原本成功的预测不变。追加调用数沿用历史记录。未补跑的方法仍用原值。'),
        ('filtered', '辅助分析 · 原预算已保存列表统一移除测试路径', 'aux_'+data.split+'_filtered',
         '仅对已保存的原始有序路径做 test_role 过滤。无法补充未保存的尾部或模拟检索前剔除。'
         '变动列表和移除路径按种子分列，结果不替换原预算主表。')]:
        rows = []
        vectors = {'Full':data.ap['Full']}
        for name, versions in data.external.items():
            record = versions[version]
            vectors[name] = record['ap']
            extra = {k:record[k] for k in ('changed','removed')} if version == 'filtered' else {}
            rows.append(system_row(name, data.n, record['failed_by_seed'], record['summary'],
                                   record['seed'], record['additional_calls'], **extra))
        extra = dict(changed='', removed='') if version == 'filtered' else {}
        rows.append(system_row('Full', data.n, data.failures['Full'], data.summary('Full'),
                               '20261203', **extra))
        if swe:
            note += ' GenLoc 沿用 42 和 43 逐报告均值，完成率取两个种子的平均值。'
        book.add(version, title, rows, note=note)
        names = FAMILIES.get(family, list(data.external))
        note = ''
        if version == 'recovered' and not swe:
            note = '仅对发生追加预算的三法检验。其余方法的检验和调整值见原预算表。'
            check(set(names) == {r['method'] for r in rows if r['additional_calls']}, family)
        else:
            check(set(names) == set(data.external), family)
        comparisons = data.bank.family(family, [('Full',name) for name in names], vectors)
        book.stats('paired-'+version, title+'的配对差值', comparisons, note=note)
    book.file('external-cases', '逐报告 AP、历史失败标志与身份', data.external_rows())


def history(book, data):
    vectors = dict(data.ap)
    rows = []
    contrasts = []
    for name, record in data.history.items():
        vectors[name] = record['ap']
        new = 'Full' if name.endswith('+C') or name == 'old-E5' else 'A'
        contrasts.append((new, name))
        rows.append(dict(method=name, n=data.n, failed_by_seed=record['failed_by_seed'],
                         **record['summary']))
    for name in ('A','Full'):
        summary = data.summary(name)
        rows.append({k:summary[k] for k in rows[0]})
    book.add('history', '辅助分析 · 旧 HyRER 与本次新方法', rows,
             note='old- 开头的行引用原有全分母结果，旧 E5 指 AB+C。旧候选范围、先验、训练输入或检索后端'
                  '与本次不同，不能把差值归为单一模块的效应。')
    book.stats('paired-history', '新旧路线逐例比较',
               data.bank.family('aux_'+data.split+'_history', contrasts, vectors))


def projects(book, data):
    hist = data.external
    repos = np.asarray(data.repos)
    counts = Counter(data.repos)
    check(len(counts) == 12 and counts.most_common(1)[0][0] == 'django/django', counts)
    baseline = PLAN['best_original_external']
    post = PLAN['best_recovered_external']
    vectors = {name:data.ap[name] for name in ('A','Full')}
    vectors.update({baseline:np.asarray(hist[baseline]['original']['ap']),
                    post+'_post':np.asarray(hist[post]['recovered']['ap'])})
    overall, details, paired = [], [], []
    scopes = [(p, repos == p) for p in sorted(counts)]
    scopes += [('without-Django', repos != 'django/django'), ('all', np.ones(data.n, dtype=bool))]
    for scope, mask in scopes:
        m = {k:mean(v[mask]) for k,v in vectors.items()}
        overall.append(dict(project=scope, n=int(mask.sum()), **m, vs_A_pp=100*(m['Full']-m['A']),
                            vs_BLAgent_pp=100*(m['Full']-m[baseline]),
                            vs_LocAgent_post_pp=100*(m['Full']-m[post+'_post'])))
        if scope != 'all':
            for name in ('A', baseline, post+'_post'):
                paired.append(data.bank.compare('Full', name, vectors, scope=scope, mask=mask))
        for method, versions in hist.items():
            for version in ('original', 'recovered'):
                values = np.asarray(versions[version]['ap'])
                score = mean(values[mask]) if scope != 'all' else versions[version]['summary']['MAP@10']
                details.append(dict(project=scope, n=int(mask.sum()), method=method, budget=version,
                                    **{'MAP@10':score}, Full=m['Full'], delta_pp=100*(m['Full']-score)))
    book.add('projects', 'SWE 各项目 MAP@10 与剔除最大项目后的结果', overall,
             note='各列使用全局固定的对照。差值为 Full 相对该列方法。12 个测试项目均见于训练，'
                  '项目内报告少时不确定性更大。all 为报告加权汇总。')
    book.file('project-external', '各项目对所有外部法的逐预算差值', details)
    book.stats('paired-projects', '辅助分析 · 各项目与去除 Django',
               holm(paired, 'aux_projects'),
               note='全体报告的三项对比直接引用 RQ1 与 RQ2。去除 Django 不影响主表。')


def rq1(data):
    book = Book('rq1', 'RQ1　SWE 端到端文件定位',
                'Full 为单路 S3 与固定 E5 主模型。所有外部方法均沿用既有输出，未启动外部推理。'
                '原预算、事后追加请求和路径范围核验分开列示。')
    external_tables(book, data)
    book.finish()
    return book
