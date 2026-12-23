"""Matched mixed-loss comparison and verified publication of the RQ3 extension."""
import math
from pathlib import Path
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .common import EXP, WORK, atomic, check, receipt, save
from .fit import CONTROL, MODELS, verify_fit
from .infer import ARMS, CONTROLS, MAIN, PRED
from .rq3_cached import ap_rows, book_for, cached_inputs, max_full_table, order_rows
from .rq3_queue import CACHE, CONFIG, PLAN, PUBLIC, WIDTH, preflight
from .rq3_records import add_means, evaluate, load, source_rankings
from .rq3_stats import extend
from .status import refresh
from .supervision import BASE


def jobs():
    yield 'rq3-width',WIDTH/'complete.json'
    for name in CONTROLS:
        yield 'fit-'+name,MODELS/name/'complete.json'
        yield 'eval-S3-test-'+name,PRED/'S3/test'/name/'complete.json'


def runs():
    for label,path in jobs():
        job = read_json(WORK/'runs'/f'{label}.json')
        data = read_json(path)
        root = Path(job['log']).parents[2]
        log = f'artifacts/logs/{label}.log'
        check(job['name']==label and job['status']=='ok' and job['exit_code']==0 and
              Path(job['expected']).relative_to(root)==path.relative_to(ROOT)
              and job['log']==str(root/log) and (ROOT/log).stat().st_size>0 and
              (ROOT/log).with_suffix('.exit').read_text().strip()=='0' and
              not data['failed'] and data['seconds']>0 and
              data['peak_reserved']>=data['peak_allocated']>0 and
              str(job['device'])==data['hardware']['device'],label)
        yield dict(stage=label,device=job['device'],success=data['success'],failed=data['failed'],
            seconds=data['seconds'],peak_allocated=data['peak_allocated'],peak_reserved=data['peak_reserved'],
            hardware=data['hardware']['info'],torch=data['hardware']['torch'],cuda=data['hardware']['cuda'],
            started_utc=data['started_utc'],ended_utc=data['ended_utc'],start_code=data['start_code'],
            end_code=data['code'],config_sha256=data['config_sha256'],protocol_sha256=data['protocol_sha256'],
            receipt=str(path.relative_to(ROOT)),receipt_sha256=sha256_file(path),
            command=job['command'].replace(str(root)+'/',''),log=log,log_sha256=sha256_file(ROOT/log))


def training():
    original = BASE/'protocol.json'
    source = read_json(original)
    expected = set()
    for seed in PLAN['control']['seeds']:
        reference = MODELS/f'E5-{seed}'
        orders = {}
        for arm in ('E5',CONTROL):
            name = f'{arm}-{seed}'
            root = MODELS/name
            record = verify_fit(name)
            spec = read_json(root/'protocol.json')
            check(read_json(root/'model.json')==read_json(reference/'model.json')
                  and spec['supervision_sha256']==sha256_file(original)
                  and spec['base_plan_sha256']==source['base_sha256']
                  and spec['pair_count']==source['pair_count'] and
                  record['success']==spec['eligible_reports']==source['eligible_reports'] and not record['failed']
                  and spec['teacher']==source['teacher']=='models/Qwen3-Reranker-4B'
                  and spec['eta']==PLAN['control']['eta'] and spec['pair_seed']==source['pair_seed']
                  and spec.get('calibration_rms',spec['scale'])==source['scale'],name)
            for e in record['epochs']:
                folder = root/f"epoch{e['epoch']}"
                loss = read_json(folder/'losses.json.gz')
                order = loss['report_order']
                if not expected:
                    expected.update(order)
                values = loss['losses']
                check(len(order)==len(values)==len(expected)==spec['eligible_reports']
                      and set(order)==expected and order==orders.setdefault(e['epoch'],order)
                      and all(math.isfinite(v) and v>=0 for v in values)
                      and e['mean_loss']==sum(values)/len(values),folder)
                yield dict(model=name,arm=arm,seed=seed,epoch=e['epoch'],reports=len(values),pairs=spec['pair_count'],
                    pair_seed=spec['pair_seed'],teacher=spec['teacher'],eta=spec['eta'],rms=source['scale'],
                    divisor=spec['scale'],kd_weight=spec['eta']/spec['scale']**2,
                    mean_loss=e['mean_loss'],cumulative_seconds=e['cumulative_seconds'],
                    peak_allocated=e['peak_allocated'],peak_reserved=e['peak_reserved'],
                    order_sha256=digest(order),loss_sha256=sha256_file(folder/'losses.json.gz'),
                    protocol_sha256=record['protocol_sha256'],supervision_sha256=spec['supervision_sha256'],
                    checkpoint=str((folder/'adapter.safetensors').relative_to(ROOT)),sha256=e['sha256'])


def combined(records,controls):
    origin = read_json(PRED/'S3/test'/MAIN/'protocol.json')
    for name in CONTROLS:
        spec = read_json(PRED/'S3/test'/name/'protocol.json')
        check(all(spec[k]==origin[k] for k in ('cohort_sha256','config','fusion','lock_sha256','warmup',
                  'model_identity')) and not spec['online'] and
              spec['adapter_sha256']==verify_fit(name)['epochs'][-1]['sha256'],name)
    for r,c in zip(records,controls,strict=True):
        check({k:v for k,v in r.items() if k!='models'}=={k:v for k,v in c.items() if k!='models'}
              and list(c['models'])==list(CONTROLS),r['position'])
        source = {**r['models'],**c['models']}
        for name in ('0.6B',*ARMS,*CONTROLS):
            model = source[name]
            yield dict(position=r['position'],dataset_row=r['dataset_row'],input_sha256=r['input_sha256'],
                       model=name,z=model['z'],u=model['u'],prediction_sha256=model['source'])


def timings(controls):
    for r in controls:
        for name,model in r['models'].items():
            yield dict(position=r['position'],dataset_row=r['dataset_row'],input_sha256=r['input_sha256'],
                       model=name,files=len(r['pool']),**model['times'])


def analyze():
    from .rq3_verify import manifest, verify
    started = time()
    preflight()
    for stage in ('cached','width-results'):
        finished = read_json(CACHE/f'{stage}.json')
        check(finished['success']==1294 and finished['plan']==sha256_file(CONFIG) and
              finished['page']==sha256_file(PUBLIC/f'{stage}.md'),stage)
    records,_,metrics = cached_inputs()
    controls = load('controls',rebuild=True)
    orders = source_rankings(controls)
    metrics.update(evaluate(controls,orders))
    add_means(metrics,[CONTROL])
    arms = (*EXP['objectives'],CONTROL)
    names = ['0.6B']+[f'{arm}-{s}' for arm in arms for s in (*EXP['seeds'],'mean')]
    values = {prefix+name:metrics[prefix+name] for name in names for prefix in ('Max-','')}
    stats = extend('objectives',records,values)
    train = list(training())
    rms = train[0]['rms']
    book = book_for('3.5　文件级 Max、完整排序与无缩放对照',
        '对冻结 S3 的 1,294 条测试报告逐条配对。每个模型使用自己的 Max 顺序和自己的前十 Joint 分数。'
        '主模型为 E5-20261203 第三轮。双种子均值用于报告训练波动。')
    max_full_table(book,'max-full',values,arms)
    book.lines.extend(['## 缩放对照的解释','',
        'E5 与 NoScale 保持同一学生、原始 4B 教师分差、标签项、文件对、三轮训练顺序和 η=0.125。'
        f'实测 σ={rms:.9f}。E5 的蒸馏项为 η·((Δ学生−Δ教师)/σ)²，NoScale 只移除分母。'
        f'因此 NoScale 对原始分差平方误差的相对权重是 E5 的 {rms**2:.4f} 倍。'
        '本对照只检验固定 η 下的效应，不能区分缩放与改变相对权重，也不能据此推断重新调 η 后的效果。'
        '两组损失的绝对值不作跨组比较。',''])
    book.stats('paired-objectives','训练目标的配对检验',stats,
        note='保留 9 项原 Full 检验。新增 12 项纯 Max 对照和 3 项 E5 与 NoScale 的 Full 对照。'
        'mean 比较按同报告两种子指标的均值计算，样本量仍为 1,294。')
    book.add('training','逐轮训练记录',train,
        columns=['model','epoch','reports','pairs','divisor','kd_weight','mean_loss','cumulative_seconds'],
        note='kd_weight 为原始分差平方误差的系数。CSV 含适配器位置、指纹、损失与报告次序指纹。')
    book.add('runs','新增 GPU 任务',runs(),columns=['stage','device','success','failed','seconds','peak_allocated'],
        note='时间为各任务墙钟秒数，显存以字节计。训练成功数按每轮有效报告计。')
    book.file('control-orders','两个 NoScale 种子的 Max 与 Full 文件排序，按 cached-orders.csv 中 A 的名次从 1 编号',
              order_rows(controls,orders))
    book.file('objective-ap','各训练目标和阶段的逐报告 AP@10',ap_rows(records,values))
    book.file('objective-scores','各模型的全部 z、前十 u 和预测指纹，按各自 Max 顺序记录',combined(records,controls))
    book.file('control-timings','逐报告 NoScale 计时，使用封存候选，不含查询与检索',timings(controls))
    atomic(PUBLIC/'analysis.md', ('\n'.join(book.lines).strip()+'\n').encode())
    save(PUBLIC/'manifest.json',manifest())
    verify()
    save(CACHE/'analysis.json',receipt(started,success=len(records),failed=0,plan=sha256_file(CONFIG),
         manifest=sha256_file(PUBLIC/'manifest.json'),inputs={label:sha256_file(path) for label,path in jobs()}))
    refresh()


if __name__=='__main__':
    analyze()
