"""CPU replay for the H sweep, paired controls, and measured Joint timing segments."""
from collections import defaultdict
from math import isclose
from statistics import median, quantiles
from time import time

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .cohort import mean
from .common import check
from .infer import MAIN
from .rq3_cached import ap_rows, book_for, cached_inputs, finish, order_rows, summary
from .rq3_queue import CONFIG, PLAN, WIDTH, preflight
from .rq3_padding import reconstruct, diagnostics
from .rq3_records import evaluate, reweight
from .rq3_stats import extend
from .rq3_verify import verify_width
from .rq3_width import COHORT, ORIGINAL, SLICES, validate


def protocol():
    original = read_json(ORIGINAL/'protocol.json')
    spec = read_json(WIDTH/'protocol.json')
    done = read_json(WIDTH/'complete.json')
    check(spec==dict(config_sha256=sha256_file(CONFIG),
          original_sha256=sha256_file(ORIGINAL/'complete.json'),cohort_sha256=sha256_file(COHORT),
          hardware=original['hardware'],adapter_sha256=original['adapter_sha256'],
          slices=[list(s) for s in SLICES],warmup=original['warmup'],model=MAIN)
          and original['online'] and done['context']==digest(spec)
          and sha256_file(WIDTH/'protocol.json')==done['protocol_sha256']
          and done['hardware']==spec['hardware'] and done['success']==1294 and not done['failed'],
          'Incompatible Joint timings, hardware or model')
    return done


def method(h,joint=True):
    if h==10:
        return 'Full' if joint else 'NoJoint'
    return f'H{h}' + ('' if joint else '-NoJoint')


def variants(m,p,u,widths):
    for h in widths:
        for joint in (True,False):
            rank = reweight(m['order'],m['z'],u,p,wz=.75,wu=.25 if joint else 0,wp=4,h=h)
            check(rank[h:]==m['order'][h:] and sorted(rank[:h])==sorted(m['order'][:h]),h)
            yield method(h,joint),rank


def width_inputs(records,original):
    done = protocol()
    timings,logits,pilots = [],[],[]
    orders = defaultdict(list)
    for i,(r,h) in enumerate(zip(records,done['case_sha256'],strict=True)):
        path = WIDTH/'cases'/f"{r['dataset_row']:04d}.json.gz"
        check(sha256_file(path)==h,path)
        item = read_json(path)
        m = r['models'][MAIN]
        order,p = m['order'],r['prior']
        paths = [r['pool'][j] for j in order]
        pred = dict(order=paths,u=dict(zip(paths[:10],m['u'],strict=True)))
        validate(item,r,done['context'],m['source'],pred)
        u = [item['u'][k] for k in paths]
        probe = [item['probe'][k] for k in paths[:5]]
        ranks = dict(variants(m,p,u,PLAN['widths']))
        for name,rank in ranks.items():
            if name in original:
                check(rank==original[name][i],(path,name))
            orders[name].append(rank)
        pilot = reweight(order,m['z'],probe,p,wz=.75,wu=.25,wp=4,h=5)
        pilots.append(pilot)
        diff = [abs(v-w) for v,w in zip(probe,u[:5],strict=True)]
        prefix = dict(position=r['position'],dataset_row=r['dataset_row'],input_sha256=r['input_sha256'])
        logits.append(dict(**prefix,A_indices=[j+1 for j in order],z=m['z'],u=u,p=[p[j] for j in order],
                           probe_5=probe,source_sha256=m['source'],extension_sha256=h))
        t = item['timing']
        t10 = m['times']['joint']
        t20 = t10+t['11-20']
        timings.append(dict(**prefix,files=len(order),h5_s=t['h5'],h10_s=t10,
            extra_11_20_s=t['11-20'],extra_21_50_s=t['21-50'],h20_s=t20,h50_s=t20+t['21-50'],
            probe_changed=sum(v>0 for v in diff),probe_abs_max=max(diff,default=0.),
            probe_order_changed=int(pilot!=ranks['H5']),probe_first_changed=int(pilot[:1]!=ranks['H5'][:1]),
            peak_allocated=item['peak_allocated'],peak_reserved=item['peak_reserved']))
    for k in ('peak_allocated','peak_reserved'):
        check(done[k]==max(t[k] for t in timings),k)
    for label,column in [('h5','h5_s'),('11-20','extra_11_20_s'),('21-50','extra_21_50_s')]:
        check(isclose(done['stage_seconds'][label],sum(t[column] for t in timings),abs_tol=1e-9),label)
    check(done['files']==sum(t['files'] for t in timings) and
          done['probe']==sum(min(5,t['files']) for t in timings) and
          done['added']==sum(max(t['files']-10,0) for t in timings),'Joint file counts')
    return orders,timings,logits,done,pilots


def width_rows(metrics,timings):
    max_ap = mean(metrics['Max']['MAP@10'])
    for h in PLAN['widths']:
        key = method(h)
        row = summary(key,metrics)
        control = summary(method(h,False),metrics)
        times = [t[f'h{h}_s'] for t in timings]
        yield dict(H=h,**row,**{'NoJoint_'+k:v for k,v in control.items() if k not in ('method','n')},
                   vs_Max_pp=100*(row['MAP@10']-max_ap),
                   Joint_pp=100*(row['MAP@10']-control['MAP@10']),
                   files=sum(min(h,t['files']) for t in timings),short_H=sum(h>t['files'] for t in timings),
                   mean_s=mean(times),median_s=median(times),p95_s=quantiles(times,n=20,method='inclusive')[-1],
                   timing={5:'probe',10:'archived',20:'10+11:20',50:'10+11:20+21:50'}[h])


def gold_ranks(records,orders):
    """Positions of all original labels. A rank of null denotes absence from the file pool."""
    for i,r in enumerate(records):
        row = dict(position=r['position'],dataset_row=r['dataset_row'],repository=r['repository'],
                   issue_id=r['issue_id'],gold=r['gold'])
        for name,ranks in orders.items():
            index = {r['pool'][j]:rank for rank,j in enumerate(ranks[i],1)}
            row[name] = [index.get(p) for p in r['gold']]
        yield row


def transitions(orders,metrics):
    for left,right in [('Full','Joint'),('Full','NoMax'),('Full','NoJoint'),('Full','H5'),
                       ('H20','Full'),('H50','Full'),('H50','H20')]:
        pairs = list(zip(orders[left],orders[right],strict=True))
        row = dict(left=left,right=right,n=len(pairs),
                   first_changed=sum(a[0]!=b[0] for a,b in pairs),
                   set_changed=sum(set(a[:10])!=set(b[:10]) for a,b in pairs))
        for k in ('Top1','Top10'):
            delta = [a-b for a,b in zip(metrics[left][k],metrics[right][k],strict=True)]
            row[k+'_gained'] = delta.count(1)
            row[k+'_lost'] = delta.count(-1)
        yield row


def publish_width():
    started = time()
    preflight()
    records,cached,metrics = cached_inputs()
    orders,timings,logits,done,pilots = width_inputs(records,cached)
    batches,shape = diagnostics(reconstruct(records,rebuild=False),logits)
    probe = summary('timing-probe',evaluate(records,{'timing-probe':pilots}))
    tested = evaluate(records,orders)
    for name in ('Full','NoJoint'):
        check(tested[name]==metrics[name],name)
    metrics.update(tested)
    stats = extend('components',records,metrics)
    book = book_for('3.4.2　Joint 入围宽度与推理时间',
        '冻结 E5-20261203 第三轮和 S3 输入。按 Max 前 H 个文件重排，候选不足 H 时取全部。'
        '前缀外保持 Max 顺序。完整公式为 0.75z + 0.25u + 4p，同宽去 Joint 为 0.75z + 4p。')
    rows = list(width_rows(metrics,timings))
    book.add('width','Joint 阶段准确率与时间',rows,
        columns=['H','MAP@10','Top1','Top5','Top10','Recall@10','NoJoint_MAP@10','Joint_pp',
                 'vs_Max_pp','mean_s','median_s','p95_s','short_H'],
        note='Joint 增量为同宽加入 Joint 的 MAP@10 变化，相对 Max 的增量还包含先验的影响。'
        '时间仅覆盖 Joint 阶段。不足 H 表示候选少于 H 的报告数。H=10 对应统计表中的 Full。')
    book.lines.extend([
        f"完整候选共有 {done['files']:,} 个文件。原始前十的 Joint 分保持不变，新增 {done['added']:,} 个文件的分数。"
        'H=5 的准确率也使用原始前十分数。在同一张卡上独立测量 H=5，H=10 采用原始实测时间。'
        'H=20 和 H=50 逐报告在 H=10 上依次加第 11–20 名和第 21–50 名的实测时间。'
        '这些和是分段执行的估计，不能等同于一次性批处理的耗时或端到端延迟。','',
        '## 独立测时副本的一致性','',
        f"H=5 的测时副本只用于一致性检查。共 {done['probe']:,} 个重复打分文件中，"
        f"{sum(t['probe_changed'] for t in timings):,} 个分数与原值不同，最大绝对差 "
        f"{max(t['probe_abs_max'] for t in timings):.6g}。按测时副本重放会改变 "
        f"{sum(t['probe_order_changed'] for t in timings)} 条报告的前五排序，其中 "
        f"{sum(t['probe_first_changed'] for t in timings)} 条会改变首位文件。"
        f"测时副本的 MAP@10 为 {probe['MAP@10']:.4%}，Top-1 为 {probe['Top1']:.4%}。"
        '正式 H=5 继续使用原前十的分数，隔离改变入围范围本身的影响。',''])
    book.add('batch-check','前五文件两次打分时的批次形状检查',shape,
        note='按文档字符长度稳定排序，每批至多 4 个文件。形状由实际批量和补齐后的 token 长度决定。'
        'same_batch 表示同一组文件，same_shape 表示其他文件变化但形状相同，different_shape 表示形状变化。'
        '绝对差按两个批次下原始 Joint 分之差的绝对值计算。')
    book.file('batch-lengths','按 Max 顺序的前十文档字符数、总 token 数和前五文件复核分组',batches)
    book.file('timing-probe','测时副本的诊断指标，不纳入正式宽度比较',[probe])
    book.file('width-timings','逐报告各分段时间、有效文件数和重复打分误差',timings)
    book.file('joint-scores','主模型全部 z、u、p 和前五测时副本，数组按 Max 对齐，A_indices 从 1 开始',logits)
    book.file('width-orders','完整文件顺序，按 cached-orders.csv 的 A 名次索引',order_rows(records,orders))
    book.file('width-ap','各宽度及同宽去 Joint 的逐报告 AP@10',ap_rows(records,tested))
    ranks = {k:cached[k] for k in PLAN['terms']}
    ranks.update(orders)
    book.add('transitions','由右项切换到左项时的命中变化',transitions(ranks,metrics),
        note='首位变化与前十集合变化均按报告计。新增和丢失按有无命中分别统计。仅作描述，不增设检验。')
    book.file('gold-ranks','每条报告的完整标签和各标签的实际名次，未召回记为 null',gold_ranks(records,ranks))
    book.stats('paired-components','组件消融与宽度检验',stats,
               note='保留 S2 扩展族 17 项原始统计，加入 2 项前十消融、3 项宽度比较和 3 项同宽去 Joint。'
                    'H=10 的去 Joint 检验已含在原表中。')
    for row in rows:
        print('H',row['H'],row['MAP@10'],row['Top1'],row['Joint_pp'],row['mean_s'],flush=True)
    verify_width()
    finish(book,'width-results',started,len(records))


if __name__=='__main__':
    publish_width()
