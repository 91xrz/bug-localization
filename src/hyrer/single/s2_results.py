"""Verify supplementary S2 inputs and predictions, then extend the RQ3 component family once."""
from pathlib import Path
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .cohort import Cohort, fields, mean
from .common import WORK, check, reports, receipt, save
from .infer import MAIN
from .paired import FAMILIES, TestBank, holm
from .public import csv_rows
from .replay import METRICS, build
from .resources import GIB, summary_seconds
from .s2_prefix import inspect_inputs
from .s2_queue import AUDIT, COHORT, GROUP, PLAN, SCORES, preflight
from .s2_verify import MODES, manifest, methods, verify
from .status import refresh
from .tables import Book

CACHE = WORK/GROUP
VECTORS = WORK/'vectors/S2/test/complete.json'


def merged_inputs(data):
    old = {r['method']:r for r in csv_rows('rq3/prefix.csv')}
    inputs = {}
    values = {}
    metrics = csv_rows('cases/test-metrics.csv')
    for mode in MODES:
        if mode == 'S2':
            for ref, record in zip(data.refs, data.records[mode], strict=True):
                inputs[ref['position'],mode] = record['input_sha256']
            continue
        for name in methods(mode):
            group = [r for r in metrics if r['method']==name]
            for ref,r in zip(data.refs, group, strict=True):
                key = (ref['position'], mode)
                check(int(r['position'])==ref['position'] and int(r['dataset_row'])==ref['dataset_row']
                      and r['input_sha256']==inputs.setdefault(key,r['input_sha256']),key)
            row = old[name]
            check(row['mode']==mode and int(row['n'])==data.n and row['failed_by_seed']=='0',name)
            values[name] = {k:[float(r[k]) for r in group] for k in METRICS}
            check(all(mean(values[name][k])==float(row[k]) for k in METRICS),name)
    values.update(data.metrics)
    return values, inputs


def extend_family(bank, values):
    plan = PLAN['analysis']
    prior = csv_rows('rq3/paired-components.csv')
    check([[r['left'],r['right']] for r in prior]==FAMILIES[plan['extend']] and
          all(r['family']==plan['extend'] for r in prior), 'Unexpected original RQ3 tests')
    # Preserve the published raw tests exactly. Only the family adjustment changes.
    for r in prior:
        for key in ('n','wins','ties','losses'):
            r[key] = int(r[key])
        for key in ('delta_pp','low_pp','high_pp','p_raw'):
            r[key] = float(r[key])
    ap = {name:v['MAP@10'] for name,v in values.items()}
    additional = [bank.compare(a,b,ap) for a,b in plan['add']]
    return holm(prior+additional,plan['family'])


def first(values):
    for left,right in PLAN['analysis']['add']:
        delta = [int(a)-int(b) for a,b in zip(values[left]['Top1'],values[right]['Top1'],strict=True)]
        yield dict(left=left,right=right,gained=delta.count(1),lost=delta.count(-1),net=sum(delta))


def adjacent(summary, stats):
    by_name = {r['method']:r for r in summary}
    comparisons = {(r['left'],r['right']):r for r in stats}
    previous = None
    for mode in MODES:
        row = dict(mode=mode, reference=previous, n=by_name[methods(mode)[0]]['n'])
        baselines = methods(previous) if previous else (None,None)
        for kind,name,before in zip(('A','Full'),methods(mode),baselines,strict=True):
            metrics = ('MAP@10','Top1','Top50','Recall@50') if kind=='A' else ('MAP@10','Top1','Recall@10')
            row.update({kind+'_'+k:by_name[name][k] for k in metrics})
            test = comparisons[name,before] if before else {}
            row.update({kind+'_'+k:test.get(k) for k in ('delta_pp','p_holm')})
        yield row
        previous = mode


def rankings(data):
    for ref,r in zip(data.refs,data.records['S2'],strict=True):
        paths = r['cases']['A']['ranking']
        order = {p:i for i,p in enumerate(paths,1)}
        yield dict(**fields(ref), input_sha256=r['input_sha256'], A=paths,
                   Full=[order[p] for p in r['cases']['Full']['ranking']])


def paired_cases(data):
    """One row per original report, with zero AP and a blank rank for absent labels."""
    old = {(int(r['position']),r['method']):r for r in csv_rows('cases/test-metrics.csv')}
    for ref,record in zip(data.refs,data.records['S2'],strict=True):
        result = dict(position=ref['position'], dataset_row=ref['dataset_row'],
                      repository=ref['repository'], issue_id=ref['issue_id'])
        for mode in MODES:
            for stage,method in zip(('A','Full'),methods(mode),strict=True):
                if mode=='S2':
                    case = record['cases'][stage]
                    rank, ap = case['first_rank'] or None, case['metrics']['MAP@10']
                else:
                    row = old[ref['position'],method]
                    rank, ap = row['first_rank'], row['MAP@10']
                result[f'{mode}_{stage}_rank'] = rank
                result[f'{mode}_{stage}_AP@10'] = ap
        yield result


def runs():
    proof = read_json(AUDIT)
    protocol = read_json(SCORES.parent/'protocol.json')
    done = read_json(SCORES)
    vectors = read_json(VECTORS)
    registry = {}
    for row in csv_rows('audit/model-files.csv'):
        registry.setdefault(row['model'],{})[row['file']] = row['sha256']
    for identity, name in ((vectors['encoder'],'Qwen3-Embedding-0.6B'),
                           (protocol['model_identity'],'Qwen3-Reranker-0.6B')):
        check(identity['files_sha256']==registry[name] and identity['dtype']=='torch.bfloat16',name)
    check(vectors['query_count']==0 and done['files']==proof['counts']['candidates'] and
          done['chunks']==proof['counts']['evidence'] and not done['empty'] and not protocol['online'],
          'S2 reranking inputs')
    for stage,path,label in [('vectors',VECTORS,'index-S2'),('retrieval',COHORT,'index-S2'),
                             ('audit',AUDIT,'audit-S2-test'),('rerank',SCORES,'eval-S2-test-'+MAIN)]:
        result = read_json(path)
        job = read_json(WORK/'runs'/f'{label}.json')
        check(job['status']=='ok' and not result['failed'] and result['seconds']>0,stage)
        source_root = Path(job['log']).parents[2]
        yield dict(stage=stage,unit='texts' if stage=='vectors' else 'reports',
                   success=result['success'], failed=result['failed'], seconds=result['seconds'],
                   started_utc=result['started_utc'], ended_utc=result['ended_utc'],
                   device=job['device'], peak_allocated=result.get('peak_allocated'),
                   peak_reserved=result.get('peak_reserved'), start_code=job['start_code'],
                   end_code=result['code'], config_sha256=result['config_sha256'],
                   source_sha256=result.get('context',proof['cohort_sha256']),
                   receipt=str(path.relative_to(ROOT)), receipt_sha256=sha256_file(path),
                   command=job['command'].replace(str(source_root)+'/', ''), log=f'artifacts/logs/{label}.log')


def publish(data, values, stats, profiles, overlaps):
    book = Book(GROUP, 'SWE 结构上下文补充实验', (
        '1,294 条原始测试报告，12 个项目。S0 为正文，S1 增加路径，S2 继续增加类名，S3 再增加函数签名。'
        '四档均复用 S3 切块和查询向量，独立按文件内 Max 取最多 50 个文件，每文件至多 3 块。'
        'Full 使用各档自己的证据与检索先验，重排文本固定为 S3。E5-20261203 第三轮按开发集冻结的 '
        '0.75z + 0.25u + 4p 重排 Max 前十。S3 的两行沿用原名 A 和 Full。'), root=ROOT/'results')
    book.add('prefix','四档检索与端到端结果', [
        dict(mode=m, method=name, n=data.n, failed_by_seed=data.failures.get(name,'0'),
             **{k:mean(values[name][k]) for k in METRICS}) for m in MODES for name in methods(m)],
        note='Top-50 表示至少命中一个原标签的报告比例。Recall@50 为逐报告原标签覆盖率的均值。')
    book.file('adjacent','每档一行的论文表格数据，含相对上一档的差值与 17 项校正值',
              adjacent(book.tables['prefix'],stats))
    book.stats('paired','RQ3 结构与评分项的扩展检验族',stats,
        note='沿用[原 13 项](../blranker/rq3/paired-components.csv)的原始检验，'
             '将涉及 S2 的 4 项加入同一族后统一校正。旧表保留当时的 13 项校正值。')
    book.add('first','相邻两档的首位命中变化',first(values))
    book.add('inputs','逐块核查与实际入选证据',profiles,
        columns=['mode','n','files','chunks','candidates','evidence','with_class','with_signature','clipped'],
        note='文件和块按报告累计。candidates 和 evidence 分别是入选文件和入选块。'
             '后三列统计入选块元数据中有类名、有函数签名以及完整 S3 前缀曾裁短的次数。'
             '各档按原分块的裁剪结果逐字核对索引及重排文本。')
    book.add('overlap','相邻档位纯检索结果的重合度',overlaps,
        note='按报告求前 50 个文件、前 10 个文件、入选块 ID 的 Jaccard 系数，再取均值。最后一列为首位路径相同比例。')
    timings = [dict(position=ref['position'], dataset_row=ref['dataset_row'],**r['times'][MAIN])
               for ref,r in zip(data.refs,data.records['S2'],strict=True)]
    proof = read_json(SCORES)
    book.add('cost','S2 缓存候选后的 E5 重排耗时',[
        dict(success=proof['success'],failed=proof['failed'],
             max_mean=mean([r['max'] for r in timings]),joint_mean=mean([r['joint'] for r in timings]),
             **summary_seconds([r['total'] for r in timings]), allocated_GiB=proof['peak_allocated']/GIB,
             reserved_GiB=proof['peak_reserved']/GIB)],
        note='重排耗时包含 Max、Joint 和融合，未计查询与检索。索引与逐块复核分别记录在运行表中。')
    book.file('cases','S2 逐报告命中位置和指标',data.rows())
    book.file('paired-cases','四档逐报告首个命中名次与 AP@10 并排对照。名次为空表示前 50 未命中',paired_cases(data))
    book.file('file-rankings','S2 完整排名。A 列列出文件路径，Full 按重排顺序列出从 1 开始的 A 序号',rankings(data))
    book.file('timings','逐报告重排耗时（秒）和峰值显存（字节）',timings)
    book.file('runs','运行、版本、失败数、命令、日志与校验值',runs())
    book.finish()
    save(book.path/'manifest.json',manifest())
    verify()
    return book.path


def analyze():
    started = time()
    preflight(index=False)
    refs = reports('test')
    data = Cohort('test', refs, {'S2':build('S2','test')}, objectives=False, include_external=False)
    check(len(set(data.repos))==12 and data.n==1294,'SWE projects')
    values, inputs = merged_inputs(data)
    profiles, overlaps = inspect_inputs(refs,inputs)
    bank = TestBank(data.repos,root=CACHE/'tests')
    stats = extend_family(bank,values)
    path = publish(data,values,stats,profiles,overlaps)
    save(CACHE/'complete.json',receipt(started,success=data.n,failed=0,
         manifest=sha256_file(path/'manifest.json'),tests=sorted(bank.used),
         scores=sha256_file(SCORES),cohort=sha256_file(COHORT)))
    refresh()


if __name__ == '__main__':
    analyze()
