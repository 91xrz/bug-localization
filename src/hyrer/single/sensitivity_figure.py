"""Paper table and a four-panel plot of within-seed development differences."""
import math
import subprocess
import sys

from .sensitivity_plan import ROOT, AXES, DEFAULT, REFERENCE, SEEDS
from .sensitivity_verify import FROZEN, FUSIONS

LABELS = dict(lr='学习率', rank='LoRA 秩', eta='蒸馏系数 η', epoch='训练轮次')
LR_TEXT = {1e-5:'1e−5', 2e-5:'2e−5', 5e-5:'5e−5', 1e-4:'1e−4'}


def label(axis, value):
    return LR_TEXT[value] if axis == 'lr' else str(value)


def point_at(axis, value):
    return DEFAULT if value == REFERENCE[axis] else f'{axis}_{value}'


def description(row):
    if row['setting'] == DEFAULT:
        return '默认配置'
    axis = row['setting'].split('_')[0]
    return LABELS[axis]+' '+label(axis, row[axis])


def table(summary, tests):
    by_name = {r['setting']:r for r in summary}
    beta, weight = FUSIONS[summary[0]['fusion']]
    training = 'training.csv' if summary[0]['fusion'] == FROZEN else '../training.csv'
    lines = [f'# 单路 BLRanker 训练超参数敏感性（β={beta:.2f}、λ={weight:g}）', '',
             'SWE 开发集 400 条。默认配置为学习率 5e−5、LoRA 秩 8、η=0.125、第 3 轮。'
             '每次只改变一个因素，LoRA 始终保持 α/r=2。三列种子均为独立模型的完整融合 MAP@10。', '',
             '![三种子开发集 MAP@10 相对默认配置的变化](sensitivity.svg)', '',
             '## 各种子与平均结果', '',
             '|配置|20261203|20261204|20261205|均值|种子标准差|差值（百分点）|95% 区间（百分点）|Holm p|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        cells = [description(r), *(f"{r[f'MAP_{s}']:.6f}" for s in SEEDS),
                 f"{r['MAP@10']:.6f}", f"{r['MAP_sd']:.6f}"]
        t = tests.get(r['setting'])
        cells.extend([f"{t['delta_pp']:+.3f}", f"[{t['low_pp']:+.3f}, {t['high_pp']:+.3f}]",
                      f"{t['p_holm']:.5f}"] if t else ['—']*3)
        lines.append('|'+'|'.join(cells)+'|')
    lines.extend(['', '每份报告先取三个种子的 AP@10 均值，再减去默认配置的对应均值。'
                  '按项目分层的配对自助法与双侧配对随机化检验各 20,000 次。'
                  '区间为逐项 95% 区间，13 个 p 值统一做 Holm 校正。种子标准差为样本标准差。', '',
                  '## 默认配置的训练轨迹', '',
                  '|轮次|累计更新步数|平均训练损失|Max MAP@10|完整 MAP@10|MRR@10|Top-1|Top-5|Top-10|Recall@10|',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for e in AXES['epoch']:
        r = by_name[point_at('epoch',e)]
        cells = [str(e), str(e*148), *(f'{r[k]:.6f}' for k in ('mean_loss','Max_MAP@10','MAP@10','MRR@10')),
                 *(f'{r[k]:.3%}' for k in ('Top1','Top5','Top10','Recall@10'))]
        lines.append('|'+'|'.join(cells)+'|')
    lines.extend(['', '训练损失按当轮每次更新前的 591 条有效报告取均值，仅在损失定义相同的设置之间比较。'
                  f'每个模型独立选择 Max 前十，再用 {1-beta:.2f}z + {beta:.2f}u + {weight:g}p 融合。所有结果仅用于开发集分析。', '',
                  '[完整指标](sensitivity.csv) · [单种子](sensitivity-seeds.csv) · '
                  '[逐报告](sensitivity-cases.csv) · [配对检验](sensitivity-paired.csv) · '
                  f'[训练记录]({training}) · [矢量图](sensitivity.pdf)', ''])
    return '\n'.join(lines)


def figure(summary, tests):
    rows = {r['setting']:r for r in summary}
    base = rows[DEFAULT]
    def changes(row):
        return [100*(row[f'MAP_{s}']-base[f'MAP_{s}']) for s in SEEDS]
    bounds = [v for row in summary for v in changes(row)]
    bounds += [t[key] for t in tests.values() for key in ('low_pp','high_pp')]
    step = next(x for x in (.1,.2,.25,.5,1,2,5,10,20,50,100) if (max(bounds)-min(bounds))/x <= 7)
    low, high = math.floor(min(bounds)/step-.15), math.ceil(max(bounds)/step+.15)
    ink, muted, line, teal = '#112f43', '#486378', '#dbe4ea', '#00796f'
    colors = ('#345da8', '#c16b14', '#87569e')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="530" viewBox="0 0 1460 530">',
             '<title>单路 BLRanker 在开发集上各超参数相对默认值的 MAP@10 差值（百分点）</title>',
             '<rect width="1460" height="530" fill="white"/>',
             '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']
    def text(x, y, s, size=16, color=ink, anchor='middle', weight=400):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                     f'font-size="{size}" font-weight="{weight}">{s}</text>')
    def path(d, color, width=1, fill='none', extra=''):
        parts.append(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{width}" {extra}/>')
    def mark(x, y, i):
        if i == 3:
            parts.append(f'<circle cx="{x}" cy="{y}" r="6.1" fill="{teal}" stroke="white" stroke-width="1.6"/>')
        else:
            shape = ('m-5 4 5 -9 5 9 z', 'm-4 -4 h8 v8 h-8 z', 'm-5 0 5 -5 5 5 -5 5 z')[i]
            path(f'M{x} {y} '+shape, colors[i], 1.8, 'white')
    beta, weight = FUSIONS[base['fusion']]
    text(38,48,'单路 BLRanker 训练超参数敏感性',27,anchor='start',weight=700)
    text(510,48,f'β = {beta:.2f}    λ = {weight:g}',18,muted,'start',600)
    text(38,83,f"SWE 开发集 400 条   /   完整融合 MAP@10 相对默认配置的变化（百分点）",17,muted,'start')
    for i, s in enumerate(SEEDS):
        x = 794+i*147
        mark(x,44,i)
        text(x+15,50,s,16,anchor='start')
    path('M1228 44 h36',teal,2.6)
    mark(1246,44,3)
    text(1276,50,'三种子均值',17,teal,'start',700)
    text(1415,83,f"默认配置均值  {base['MAP@10']:.6f}",17,muted,'end')
    def y(v):
        return 413-249*(v/step-low)/(high-low)
    x0 = 89
    for tick in range(low,high+1):
        text(72,y(tick*step)+5,'0' if tick == 0 else f'{tick*step:+.2f}'.replace('-', '−'),15,muted,'end')
    for axis, levels in AXES.items():
        w = 75*len(levels)
        text(x0+w/2,133,LABELS[axis],21,weight=700)
        for tick in range(low,high+1):
            path(f'M{x0} {y(tick*step)}h{w}', line if tick else muted, 1 if tick else 1.3,
                 extra='' if tick else 'stroke-dasharray="5 5"')
        data = [(x0+75*(i+.5),value,point_at(axis,value)) for i,value in enumerate(levels)]
        path('M'+' L'.join(f"{x} {y(rows[k]['delta_pp'])}" for x,_,k in data),teal,2.6)
        for x,value,k in data:
            r = rows[k]
            if k != DEFAULT:
                t = tests[k]
                a,b = y(t['low_pp']),y(t['high_pp'])
                path(f'M{x-6} {a}h12 M{x} {a}V{b} M{x-6} {b}h12',teal,1.7)
                for i,v in enumerate(changes(r)):
                    mark(x+(-18,-9,15)[i],y(v),i)
            mark(x,y(r['delta_pp']),3)
            text(x,445,label(axis,value),16,teal if k == DEFAULT else ink,weight=700 if k==DEFAULT else 400)
        x0 += w+22
    path('M38 468 H1420',line)
    text(38,505,'绿色刻度标出默认配置，各种子与自身默认值比较。竖线表示按项目分层、按报告配对的 95% 自助法区间。',16,muted,'start')
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'


def render(summary, paired, folder):
    tests = {r['left']:r for r in paired}
    (folder/'table.md').write_text(table(summary, tests), encoding='utf-8')
    svg = folder/'sensitivity.svg'
    svg.write_text(figure(summary, tests), encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT/'scripts/render_rq3_figure.py'), str(svg)], check=True)
