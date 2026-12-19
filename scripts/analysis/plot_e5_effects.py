"""Draw the SWE paired contrasts from the public tables. No model assets needed."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[2] / 'docs/e5-supplement'
GROUPS = (
    ('C 组件', 'p0/test-components', 6),
    ('推理权重', 'p0/test-weights', 3),
    ('完整流程', 'p1/routes', 8),
    ('选块', 'p1/blocks', 4),
    ('分数范围', 'p1/bounds', 2),
    ('重排深度', 'p2/depth', 2),
    ('重排器容量', 'p2/capacity', 6),
    ('B 生成器', 'p2/generators', 4),
)
LABELS = {
    'Max': 'z', 'Joint': 'u', 'Prior': 'p', 'Max+Prior': '(z + 4p)',
    'Max+Joint': '(.75z + .25u)', 'Joint+Prior': '(.25u + 4p)',
    'E3_grid': '(.55, 3)', 'E3_beta': '(.55, 4)', 'E3_lambda': '(.25, 3)', 'default': '(.25, 4)',
    'A_filtered+C': '同过滤 A+C', 'clip12': '截断 T=12', 'minmax': 'min-max η=.5',
    'K10': 'K=10', 'K20': 'K=20', 'K50': 'K=50',
    'C1_Max': 'C1 Max', 'C2_Max': 'C2 Max', 'C3_Max': 'C3 Max',
}


def contrasts():
    for label, file, size in GROUPS:
        with (DOCS / (file + '-paired.csv')).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != size or any(r['n'] != '1294' for r in rows):
            raise ValueError(f'Different statistical family: {file}')
        # Retain the published eight-way Holm adjustment for the four AB+C contrasts.
        if file == 'p1/routes':
            rows = [r for r in rows if r['left'] == 'AB+C']
        yield label, rows


def render():
    groups = list(contrasts())
    count = sum(len(rows) for _, rows in groups)
    height = 183 + 34 * count + 10 * len(groups)
    ink, muted, teal, rust = '#173246', '#425c6d', '#00696c', '#ae431f'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1190" height="{height}" '
           f'viewBox="0 0 1190 {height}" role="img">',
           '<title>SWE 测试集的配对 MAP@10 差值、逐项 95% 区间与 Holm 校正 p 值</title>',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif">']

    def text(x, y, label, *, anchor='start', size=16, color=ink, weight=400):
        out.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(label)}</text>')

    def xval(value):
        if not -4 <= value <= 7:
            raise ValueError('Confidence interval outside plot range')
        return round(522 + 36*value, 3)

    def number(value):
        return f'{value:.3f}'.replace('-', '−')

    text(22, 37, 'SWE 测试集的配对差值', size=25, weight=700)
    text(1166, 37, '1,294 份报告　·　失败计零　·　ΔMAP@10 × 100', anchor='end', size=17)
    text(22, 70, '正值表示前一种方法的 MAP 更高。横线为逐项 95% 区间。实心点表示该表内 Holm 校正后 p < .05。', color=muted)
    for x, label, anchor in [(22,'实验','start'), (148,'两种方法相减','start'), (848,'差值','end'),
                             (955,'95% 区间','middle'), (1166,'Holm p','end')]:
        text(x, 110, label, anchor=anchor, weight=700)
    for m in range(-4, 8):
        text(xval(m), 110, str(m).replace('-', '−'), anchor='middle', color=muted, size=14)
    y = 122
    for group_id, (label, rows) in enumerate(groups):
        bottom = y + 34*len(rows)
        if group_id % 2 == 0:
            out.append(f'<rect x="10" y="{y}" width="1170" height="{bottom-y}" fill="#eff5f7"/>')
        for m in range(-4, 8):
            stroke = '#78919e' if m == 0 else '#dce6eb'
            out.append(f'<path d="M{xval(m)} {y}V{bottom}" stroke="{stroke}"/>')
        text(22, y+23, label, color=muted, weight=700)
        for row in rows:
            desc = ' − '.join(LABELS.get(row[k], row[k]) for k in ('left', 'right'))
            delta, low, high = [100*float(row[k]) for k in ('delta', 'low', 'high')]
            p = float(row['holm'])
            color = teal if delta > 0 else rust
            fill = color if p < .05 else '#ffffff'
            cy = y + 17
            text(148, cy+6, desc)
            out.append(f'<path d="M{xval(low)} {cy}H{xval(high)}" stroke="{color}" '
                       'stroke-width="3" stroke-linecap="round"/>')
            out.append(f'<circle cx="{xval(delta)}" cy="{cy}" r="4.5" fill="{fill}" '
                       f'stroke="{color}" stroke-width="2.4"/>')
            text(848, cy+6, ('+' if delta > 0 else '') + number(delta), anchor='end', color=color, weight=700)
            text(955, cy+6, f'[{number(low)}, {number(high)}]', anchor='middle')
            text(1166, cy+6, f'{p:.5f}', anchor='end', weight=700 if p < .05 else 400)
            y += 34
        y += 10
    text(22, y+22, '各组使用原表完整比较族。完整流程只画 AB+C 的四项对照，p 值仍按八项校正。权重括号内依次为 β、λ。', color=muted, size=15)
    text(22, y+48, 'C 组件均固定 Max 前十。重排器容量中的 E5 为联合训练的 0.6B，其他容量为原始模型。', color=muted, size=15)
    return '\n'.join([*out, '</g></svg>', ''])


if __name__ == '__main__':
    (DOCS / 'effects.svg').write_text(render())
