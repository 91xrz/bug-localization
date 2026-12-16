"""Static, data-driven external comparison for the research report."""
from xml.sax.saxutils import escape

from rghr2_inference import DEST, ROOT, read
from rghr2_data import seal


def figure():
    reports = [read(DEST/(n+'.json'))['reports'] for n in ('external','external_c')]
    roles = read(DEST/'test_targets_abc.json')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="634" viewBox="0 0 1140 634" role="img" aria-labelledby="title desc">',
           '<title id="title">调用与参数证据的外部迁移</title>',
           '<desc id="desc">两个外部队列比较 Trace 与 B0 在三个排序阶段的差异，并列出定义测试函数的目标文件前十命中数。</desc>',
           '<rect width="1140" height="634" fill="#fff"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif">']
    ink, grey, teal, purple = '#132f44','#526c7c','#007869','#69468e'

    def text(x,y,value,size=16,color=ink,anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(value)}</text>')

    def line(x1,y1,x2,y2,color='#d2e0e6',width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')

    text(40,44,'调用与参数证据能否跨项目迁移？',27,weight=700)
    text(40,78,'Trace 相对原方法 B0 的 MAP@10 变化，单位为百分点。横线表示 95% 项目整群重采样区间。',17,grey)
    pos = lambda v: 450 + v*82
    for k in range(-2,7):
        x=pos(k)
        line(x,119,x,363,'#708a9d' if k==0 else '#e1eaef',2 if k==0 else 1)
        text(x,110,f'{k:+d}' if k else '0',14,grey,'middle')
    for dy,split,cohort,label,color in [(0,'lca','Long Code Arena','50 条 · 48 个项目',teal),(129,'bb','BeetleBox','114 条 · 4 个项目',purple)]:
        text(40,156+dy,cohort,18,color,weight=700)
        text(40,183+dy,label,14,grey)
        for j,stage in enumerate(('B','AB','ABC')):
            t=reports[int(stage=='ABC')][split]['paired']['Trace-B0-'+stage]
            lo,hi=(100*z for z in t['ci95_project_cluster_resampling'])
            value=t['delta']*100
            y=143+dy+36*j
            text(245,y+6,stage,16,ink,'middle',600)
            line(pos(lo),y,pos(hi),y,color,2.5)
            for z in (lo,hi):
                line(pos(z),y-5,pos(z),y+5,color,2)
            svg.append(f'<circle cx="{pos(value)}" cy="{y}" r="6.5" fill="{color}" stroke="white" stroke-width="1.1"/>')
            text(1090,y+6,f'{value:+.3f}',17,color,'end',600)
    line(37,235,1102,235)
    line(37,380,1102,380)
    text(40,416,'修复前含测试函数定义的 Python 目标文件',21,weight=700)
    text(40,444,'两套队列共 36 个目标。数值为前十命中数，ABC 按两个种子平均。',16,grey)
    methods=[('B0','原方法'),('P90','强降权'),('Trace','调用和参数证据'),('BandTrace','分段保护')]
    for idx,(key,desc) in enumerate(methods):
        x=243+idx*237
        text(x,480,desc,16,ink,'middle',600)
        for j,stage in enumerate(('B','AB','ABC')):
            y=506+34*j
            number=sum(roles[k]['summary'][key][stage]['test_def']['10']['hits'] for k in roles)
            if idx==0:
                text(46,y+6,stage,16,ink,weight=600)
            line(x-86,y,x+55,y,'#e7edf1',11)
            line(x-86,y,x-86+141*number/36,y,'#b95531' if key=='P90' else '#347e8d',11)
            text(x+90,y+6,f'{number:g}',16,ink,'end',600)
    text(40,618,'外部 AB 的 12 项预定比较经 Holm 校正后均未显著。子集统计仅用于解释测试路径的风险。',15,grey)
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__=='__main__':
    seal(ROOT/'docs/rghr/v2/external.svg',figure().encode())
