"""Generate the development sensitivity figure from the published grid, stdlib only."""
import csv
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / 'docs/e5-supplement/p0'


def color(delta):
    a, b = ((176, 68, 35), 2.6) if delta < 0 else ((15, 116, 132), .65)
    return '#%02x%02x%02x' % tuple(round(247 + (v-247)*min(1., abs(delta)/b)) for v in a)


def render():
    with (BASE / 'validation-weights.csv').open() as f:
        data = {(float(r['beta']), float(r['prior_weight'])): 100*float(r['delta_map'])
                for r in csv.DictReader(f)}
    x = sorted({b for b, _ in data})
    y = sorted({w for _, w in data})
    assert len(data) == len(x)*len(y) == 378
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="642" viewBox="0 0 1040 642" role="img">',
             '<title>E5 · 开发集 400 条 · 相对冻结配置的 MAP@10 变化（百分点）</title>',
             '<rect width="1040" height="642" fill="white"/>',
             '<g font-family="Noto Sans CJK SC, sans-serif" fill="#193049">']
    def label(x, y, text, size=14, anchor='middle'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{text}</text>')
    label(30, 39, 'E5 融合权重敏感性', 24, 'start')
    label(1010, 38, '开发集 400 条　·　ΔMAP@10（百分点）', 16, 'end')
    label(35, 87, 'λ', 18)
    for i, b in enumerate(x):
        label(110+i*43, 87, f'{b:.2f}')
    label(1000, 87, 'β', 18)
    for j, w in enumerate(y):
        cy = 110 + 25*j
        label(70, cy+5, f'{w:g}', anchor='end')
        for i, b in enumerate(x):
            cx = 110 + 43*i
            d = data[b, w]
            lines.append(f'<rect x="{cx-21}" y="{cy-12}" width="42" height="24" fill="{color(d)}">'
                         f'<title>β={b:g}, λ={w:g}　{d:+.4f}</title></rect>')
            if (b, w) == (.25, 4):
                lines.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="none" stroke="#193049" stroke-width="3"/>')
            if (b, w) == max(data, key=data.get):
                lines.append(f'<path d="M{cx} {cy-8}l8 8 -8 8 -8 -8Z" fill="white" stroke="#193049"/>')
    for i, d in enumerate([-2.6, -2, -1.5, -1, -.5, 0, .15, .3, .45, .65]):
        lines.append(f'<rect x="{88+48*i}" y="583" width="48" height="13" fill="{color(d)}"/>')
        label(112+48*i, 616, f'{d:g}', 13)
    label(620, 594, '○  冻结配置     β = 0.25，λ = 4', 15, 'start')
    label(620, 619, '◇  开发集最高点     β = 0.20，λ = 1.5', 15, 'start')
    return '\n'.join(lines + ['</g></svg>', ''])


if __name__ == '__main__':
    (BASE/'grid.svg').write_text(render())
