"""Two-panel paper figure for the current fixed fusion on SWE test."""
import math
import subprocess
import sys

from .objectives_plan import ROOT, SEEDS


def figure(index, tests):
    view = 'current'
    metrics = {method:r for (v,method),r in index.items() if v==view}
    means = [t for t in tests if t['view']==view and t['left'].endswith('-mean')]
    ink, muted, grid, teal = '#112f43','#486378','#dbe4ea','#00796f'
    colors = ('#345da8','#bb6216','#87569e')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1460" height="564" viewBox="0 0 1460 564">',
             '<title>单路 BLRanker 在 SWE-bench 测试集上的训练目标对照</title>',
             '<rect width="1460" height="564" fill="white"/>',
             '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']

    def text(x,y,value,size=16,color=ink,anchor='start',weight=400):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                     f'font-size="{size}" font-weight="{weight}">{value}</text>')

    def line(x,y,x2,y2,color=grid,width=1):
        parts.append(f'<path d="M{x} {y} L{x2} {y2}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    def point(x,y,seed=None):
        if seed is None:
            parts.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="{teal}" stroke="white" stroke-width="1.6"/>')
        else:
            symbol = ('m-5 4 5 -9 5 9 z','m-4 -4 h8 v8 h-8 z','m-5 0 5 -5 5 5 -5 5 z')[seed]
            parts.append(f'<path d="M{x} {y} {symbol}" fill="white" stroke="{colors[seed]}" stroke-width="2"/>')

    def axis(x1,x2,values):
        low,high = math.floor(min(values)-.14), math.ceil(max(values)+.14)
        def project(value):
            return x1+(value-low)/(high-low)*(x2-x1)
        for v in range(low,high+1):
            x = project(v)
            line(x,174,x,449, muted if v==0 else grid,1.5 if v==0 else 1)
            text(x,478,v,15,muted,'middle')
        return project

    text(35,45,'单路 BLRanker 训练目标对照',28,weight=700)
    text(36,79,'SWE-bench 测试集 1,294 条   /   第 3 轮   /   β = 0.30   λ = 1.5',17,muted)
    for j,name in enumerate([*SEEDS,'均值']):
        x = 858+j*150
        point(x,45,j if j<3 else None)
        text(x+15,51,name,16)
    line(35,104,1425,104)
    line(683,122,683,484)
    text(36,145,'完整融合 MAP@10（%）',21,weight=700)
    text(716,145,'三种子均值差（百分点）',21,weight=700)
    text(1270,145,'差值',16,muted,'end')
    text(1410,145,'Holm p',16,muted,'end')
    left = axis(193,535,[r['MAP@10']*100 for r in metrics.values()])
    methods = [('0.6B','通用 0.6B'),('E1-mean','E1  仅标签监督'),('E3-mean','E3  仅分差蒸馏'),
               ('E5-mean','E5  联合监督'),('4B','4B 教师')]
    for i,(name,label) in enumerate(methods):
        y = 193+i*59
        text(36,y+6,label,17)
        line(193,y,535,y)
        avg = metrics[name]['MAP@10']*100
        if name.endswith('-mean'):
            for j,s in enumerate(SEEDS):
                value = metrics[f'{name[:2]}-{s}']['MAP@10']*100
                point(left(value),y+(-18,-6,18)[j],j)
            point(left(avg),y+6)
        else:
            line(left(avg),y-9,left(avg),y+9,ink,4)
        text(649,y+6,f'{avg:.3f}%',17,ink,'end',600)
    right = axis(855,1170,[0.,*(r[k] for r in means for k in ('low_pp','high_pp'))])
    for i,r in enumerate(means):
        y = 218+i*94
        text(716,y+6,r['left'][:2]+' − '+r['right'].removesuffix('-mean'),17)
        lo,hi = right(r['low_pp']),right(r['high_pp'])
        line(lo,y,hi,y,teal,2.4)
        for x in (lo,hi):
            line(x,y-7,x,y+7,teal,2)
        point(right(r['delta_pp']),y)
        text(1270,y+6,f"{r['delta_pp']:+.3f}",17,teal,'end',600)
        text(1410,y+6,f"{r['p_holm']:.5f}",17,ink,'end')
    line(35,501,1425,501)
    text(35,538,'深色短线为通用模型。右图横线为按项目分层、按报告配对的逐项 95% 自助法区间。每项比较含三个种子和均值，共 12 项检验做 Holm 校正。',16,muted)
    parts.append('</g></svg>')
    return '\n'.join(parts)+'\n'


def render(folder,index,tests):
    path = folder/'objectives.svg'
    path.write_text(figure(index,tests),encoding='utf-8')
    subprocess.run([sys.executable,str(ROOT/'scripts/render_rq3_figure.py'),str(path)],check=True)
