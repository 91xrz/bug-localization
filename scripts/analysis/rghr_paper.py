"""Render the locked comparison and uncertainty intervals from audited pairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from rghr_statistics import read, RUN, ROOT, METRICS

DOCS=ROOT/'docs/rghr'
STAGES=['B','AB','ABC']


def intervals(data, label):
    """Static, scalable forest plot. Values expressed in MAP percentage points."""
    high=max(5,math.ceil(max(v['ci95_project_stratified_bootstrap'][1] for v in data.values())*20)*5)
    low=min(0,math.floor(min(v['ci95_project_stratified_bootstrap'][0] for v in data.values())*20)*5)
    def pos(p):
        return 155+(p-low)/(high-low)*605
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="376" viewBox="0 0 1100 376">',
         '<rect width="1100" height="376" fill="#ffffff"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="#17354b">',
         f'<text x="35" y="44" font-size="25" font-weight="700">{label} · MAP@10 变化</text>',
         '<text x="35" y="80" font-size="16">NoF 相对冻结基线，单位为百分点。横线为项目内配对 Bootstrap 95% 置信区间。</text>',
         '<text x="802" y="119" font-size="16">均值差　 [95% 置信区间]</text>']
    for tick in range(low,high+1,5):
        x=pos(tick)
        svg.extend([f'<path d="M{x} 105 V316" stroke="{("#658292" if tick==0 else "#d9e4e9")}"/>',
                    f'<text x="{x}" y="345" font-size="16" text-anchor="middle">{tick}</text>'])
    for i,key in enumerate(STAGES):
        d=data[key]
        y=152+i*68
        color='#007868' if key=='AB' else '#275887'
        a,b=[100*x for x in d['ci95_project_stratified_bootstrap']]
        mean=100*d['delta']
        svg.extend([f'<text x="36" y="{y+7}" font-size="21" font-weight="600">{key}</text>',
                    f'<path d="M{pos(a)} {y} H{pos(b)}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>',
                    f'<circle cx="{pos(mean)}" cy="{y}" r="9" fill="{color}" stroke="white" stroke-width="2"/>',
                    f'<text x="800" y="{y+6}" font-size="18" fill="{color}">{mean:+.2f}　[{a:+.2f}, {b:+.2f}]</text>'])
    return '\n'.join(svg+['</g></svg>',''])


def statistics(split):
    test=split=='test'
    run='confirm1' if test else 'controlled1'
    if test:
        lock=read(RUN/'freeze.json')
        if lock['method']!='NoF' or lock['run']!=run:
            raise ValueError('Unsupported confirmation scope')
    for group,arm in [(run,'NoF'),('frozen','B0')]:
        p=RUN/f'rerank/{group}/{arm}/{split}'
        summary=read(p/'summary.json')
        audit=read(p/'audit.json')
        if (not summary['complete_split'] or audit['status']!='passed'
                or audit['summary_sha256']!=hashlib.sha256((p/'summary.json').read_bytes()).hexdigest()):
            raise ValueError('Incomplete C audit')
    records=[]
    for path in (RUN/'stats'/run).glob(split+'_*.json'):
        r=read(path)
        if r['baseline']=='B0' and 'NoF' in r['complete_abc'] and (test or 'P90' in r['complete_abc']):
            records.append(r)
    if len(records)!=1:
        raise ValueError('Need one complete, paired contrast family')
    return records[0]['comparisons']['NoF'],run


def render(split):
    data,run=statistics(split)
    n=data['AB']['n']
    label='冻结确认' if split=='test' else '开发集探索'
    title=f'{label} · {n:,} 条报告'
    fig=f'{split}_paired.svg'
    (DOCS/fig).write_text(intervals(data,title))
    s=[f'# {title}','','![三个阶段的配对差异]('+fig+')','',
       '主指标为 AB MAP@10。B 和 AB 各一份预测，ABC 按报告对两个固定种子求均值。每个指标均保留全部样本，失败计零。','',
       '## 全样本结果','','| 阶段 | 方案 | '+' | '.join(METRICS)+' |','|---|---|'+'---:|'*len(METRICS)]
    for stage,d in data.items():
        for arm,name in [('baseline','B0'),('method','NoF')]:
            s.append(f'| {stage} | {name} | '+' | '.join(f"{d["overall"][arm][m]:.6f}" for m in METRICS)+' |')
    s+=['','## 配对推断与集中度','','每一阶段使用 20,000 次按项目分层的配对 Bootstrap 和 20,000 次双侧符号随机化。'+
        ('Holm 仅校正锁定的三个阶段 MAP。' if split=='test' else '本表校正族为两种方法相对 B0 的三阶段 MAP，共六项。此前筛选未包含在内，开发集只用于探索。'),
        '','| 阶段 | ΔMAP | 95% 区间 | Holm p | 胜 / 平 / 负 | 排名改变 | 项目宏平均差 | 删去任一项目的差值范围 | 去最大收益样本 |',
        '|---|---:|---|---:|---|---:|---:|---|---:|']
    for k in STAGES:
        d=data[k]
        lo,hi=d['ci95_project_stratified_bootstrap']
        drops=list(d['leave_one_project_out'].values())
        s.append(f"| {k} | {d['delta']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {d['p_holm']:.6f} | "
                 f"{d['wins']} / {d['ties']} / {d['losses']} | {d['actual_change_rate']:.2%} | "
                 f"{d['macro_project_delta']:+.6f} | [{min(drops):+.6f}, {max(drops):+.6f}] | {d['delta_without_largest_gain']:+.6f} |")
    s+=['','| 阶段 | 种子 | Top1 纠正 / 破坏 | @10 新增 / 丢失正确文件 | @50 新增 / 丢失正确文件 | MAP@10 原→新 |',
        '|---|---|---:|---:|---:|---|']
    for k in STAGES:
        for seed,v in data[k]['per_seed'].items():
            s.append(f"| {k} | {seed} | {v['corrected_top1']} / {v['broken_top1']} | {v['new_gold@10']} / {v['lost_gold@10']} | "
                     f"{v['new_gold@50']} / {v['lost_gold@50']} | {v['baseline']['MAP@10']:.6f} → {v['method']['MAP@10']:.6f} |")
    s+=['','## 项目与报告分组','','以下为逐组 MAP@10 差值。调用关系分组按 B0 首位与其后九个文件之间有无可解析的直接调用，一条边任一方向即可。失败无排名时归入未知组。','',
        '| 组别 | 报告 | ΔB | ΔAB | ΔABC |','|---|---:|---:|---:|---:|']
    for field,group in [('by_project',{k:k for k in sorted(data['AB']['by_project'])}),
                        ('groups',{'single':'单文件','multi':'多文件','linked':'有调用','unlinked':'无已解析调用',
                                   'unknown_graph':'无法分组','common_success':'共同成功'})]:
        for name,human in group.items():
            vals=[data[k][field][name] for k in STAGES]
            if not any(x['n'] for x in vals):
                continue
            sizes=[str(v['n']) for v in vals]
            counts=sizes[0] if len(set(sizes))==1 else ' / '.join(sizes)
            s.append(f'| {human} | {counts} | '+' | '.join(f"{v['difference']['MAP@10']:+.6f}" if v['n'] else '—' for v in vals)+' |')
    s+=['','## 排名变化案例','','逐阶段各取 AP 变化最大的两个正例和反例。原始排名与新排名采用同一份真实文件集合。ABC 展示两个种子的首位，AP 变化取两种子均值。','',
        '| 阶段 | 项目与报告 | ΔAP | 真实路径 | 原首位 | 新首位 |','|---|---|---:|---|---|---|']
    for k in STAGES:
        d=data[k]
        for x in d['improvements'][:2]+d['regressions'][:2]:
            def paths(xs):
                return '<br>'.join('`'+p+'`' for p in xs)
            s.append(f"| {k} | {x['repository']} #{x['issue_id']} | {x['ap_delta']:+.4f} | {paths(x['gold'])} | "
                     f"{paths([a[0] if a else '∅' for a in x['before']])} | {paths([a[0] if a else '∅' for a in x['after']])} |")
    summary=read(RUN/f'rerank/{run}/NoF/{split}/summary.json')
    cost=summary['cost']
    s+=['','## 额外成本与失败','',
        f"完整系统上游或模型失败 {summary['failed']} 条。分种子合计，Max 补算 {cost['max_fresh']:,} 块、复用 {cost['max_replayed']:,} 块，"
        f"Joint 补算 {cost['joint_fresh']:,} 包、复用 {cost['joint_replayed']:,} 包。"
        f"补算输入共 {cost['joint_fresh_tokens']+cost['max_fresh_tokens']:,} tokens。累计推理 {cost['inference_seconds']:.1f} GPU 进程秒，单进程峰值分配 {cost['peak_allocated_mib']:.0f} MiB。"
        '这一成本是同一系统变更候选后的增量复算开销。','']
    if split=='test':
        rows=read(RUN/'test.json')
        queries=[read(RUN/f"confirmation_logic/{m['position']:04d}.json") for m in rows]
        scored=[read(RUN/f"rankings/{run}/{m['position']:04d}.json") for m in rows]
        valid=[x for x in scored if x['status']=='ok']
        times=[q['seconds'] for q in queries if q['status']=='ok']
        s+=[f"独立 logic 查询 {len(times):,} 条，合计 {sum(q['info']['used_tokens'] for q in queries if 'info' in q):,} 输入 tokens。"
            f"单例编码中位数 {1000*median(times):.1f} ms，包含读取生成记录和身份校验。"
            f"共计分 {sum(x['chunks'] for x in valid):,} 块，Q0 最大残差 {max(x['max_error'] for x in valid):.2g}。"
            f"矩阵内积到排名核验中位数 {1000*median(x['ranking_seconds'] for x in valid):.1f} ms，"
            f"含图、块、向量读取的整例中位数 {median(x['seconds'] for x in valid):.2f} 秒。未新增生成式 LLM 调用。",'']
        for q in queries:
            if q['status']!='ok':
                s.append(f"原始位置 {q['meta']['position']} 的上游生成失败，原因为 {q['reason']}。两臂均保留并计零。")
    (DOCS/f'{split}.md').write_text('\n'.join(s)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['validation','test'])
    render(ap.parse_args().split)
