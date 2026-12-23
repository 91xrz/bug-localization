"""Data-driven, self-contained vector heatmap of development-only sensitivity."""
from math import ceil, floor

from .common import atomic, check

COLORS = ('#232757','#244c83','#197887','#25a48e','#91cf87','#fbe477')


def shade(t):
    t = min(1.,max(0.,t))*(len(COLORS)-1)
    i = min(int(t),len(COLORS)-2)
    def rgb(c):
        return bytes.fromhex(c[1:])
    return '#'+bytes(round(a+(b-a)*(t-i)) for a,b in
                     zip(rgb(COLORS[i]),rgb(COLORS[i+1]),strict=True)).hex()


def heatmap(grid, path):
    xs = sorted({r['beta'] for r in grid})
    ys = sorted({r['prior_weight'] for r in grid},reverse=True)
    cells = {(r['beta'],r['prior_weight']):r for r in grid}
    check(len(xs)==21 and len(ys)==17 and len(cells)==len(grid)==357,'Invalid grid')
    base, = (r for r in grid if r['default'])
    local = [100*r['MAP@10'] for r in grid if r['local']]
    values = [100*r['MAP@10'] for r in grid]
    low,high = floor(min(values)*4)/4,ceil(max(values)*4)/4
    ink,muted = '#10293d','#425b6c'
    w,h,x0,y0 = 48,30,99,122
    width,height = w*len(xs),h*len(ys)
    lines = ['<svg width="1250" height="790" viewBox="0 0 1250 790" xmlns="http://www.w3.org/2000/svg">',
             '<title>开发集融合敏感性，固定 Max 前十，逐格为 400 条报告的 MAP@10</title>',
             '<defs><linearGradient id="bar" x1="0" y1="1" x2="0" y2="0">']
    lines.extend(f'<stop offset="{i/(len(COLORS)-1):g}" stop-color="{c}"/>' for i,c in enumerate(COLORS))
    lines += ['</linearGradient></defs>','<rect width="1250" height="790" fill="white"/>',
              '<g font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif">']
    def text(x,y,s,size=16,anchor='middle',weight=400,color=ink,extra=''):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                     f'font-weight="{weight}" fill="{color}" {extra}>{s}</text>')
    def outline(x,y,dx,dy,stroke,thickness,extra=''):
        lines.append(f'<rect x="{x}" y="{y}" width="{dx}" height="{dy}" fill="none" '
                     f'stroke="{stroke}" stroke-width="{thickness}" {extra}/>')
    text(42,47,'融合权重对开发集 MAP@10 的影响',28,'start',700)
    text(1208,45,'SWE-bench  /  开发集 400 条',17,'end',500,muted)
    text(42,82,'固定 E5 的 Max 前十，在入围文件内按 (1 − β) z + βu + λp 排序',17,'start',400,muted)
    text(1169,98,'MAP@10 (%)',15,weight=600)
    for j,lam in enumerate(ys):
        y = y0+j*h
        text(x0-15,y+h/2+5,f'{lam:.1f}',15,'end',600 if lam==4 else 400)
        for i,beta in enumerate(xs):
            x = x0+i*w
            r = cells[beta,lam]
            v = 100*r['MAP@10']
            color = shade((v-low)/(high-low))
            lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" '
                         f'stroke="#ffffff" stroke-opacity=".6" stroke-width="1">'
                         f'<title>β={beta:.2f}, λ={lam:.1f}, MAP@10={v:.4f}%</title></rect>')
            if r['default'] or v==max(values):
                if r['default']:
                    outline(x+1,y+1,w-2,h-2,'white',4)
                    outline(x+1,y+1,w-2,h-2,ink,2)
                text(x+w/2,y+h/2+4,f'{v:.2f}',12,weight=700)
    for i,beta in enumerate(xs):
        text(x0+i*w+w/2,y0+height+25,f'{beta:.2f}',14,weight=700 if beta==.25 else 400)
    text(x0+width/2,693,'Joint 权重 β',18,weight=600)
    text(0,0,'检索先验权重 λ',18,weight=600,extra=f'transform="translate(31,{y0+height/2}) rotate(-90)"')
    cols = [xs.index(r['beta']) for r in grid if r['local']]
    rows = [ys.index(r['prior_weight']) for r in grid if r['local']]
    region = x0+min(cols)*w,y0+min(rows)*h,len(set(cols))*w,len(set(rows))*h
    outline(*region,'white',3.5)
    outline(*region,ink,2,'stroke-dasharray="7 5"')
    lines.append(f'<rect x="1140" y="{y0}" width="19" height="{height}" fill="url(#bar)"/>')
    for i in range(round((high-low)*4)+1):
        v = high-i/4
        y = y0+(high-v)/(high-low)*height
        lines.append(f'<path d="M1160 {y}h6" stroke="{muted}"/>')
        text(1171,y+5,f'{v:.2f}',14,'start')
    lines.append('<path d="M42 717h1166" stroke="#ccdae1"/>')
    outline(45,744,26,18,ink,2)
    text(84,759,f"冻结点  β = {base['beta']:.2f}，λ = {base['prior_weight']:.1f}，MAP@10 = {100*base['MAP@10']:.2f}%",16,'start')
    outline(597,744,26,18,ink,2,'stroke-dasharray="5 3"')
    text(636,759,f'局部邻域  {len(local)} 组，MAP@10 范围 {min(local):.2f}%–{max(local):.2f}%',16,'start')
    text(1208,759,f'网格最高 {max(values):.2f}%',16,'end',500,muted)
    lines.append('</g></svg>')
    atomic(path, ('\n'.join(lines)+'\n').encode())
