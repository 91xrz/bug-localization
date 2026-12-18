"""Draw the five model contrasts from the public test table without local model artifacts."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[2] / 'docs/shared-lora-mixed'
LABELS = {'E1': '仅标签', 'E3': '纯蒸馏', 'E5': '联合训练', 'E6': '冲突过滤'}


def plot(rows):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 500" width="1140" height="500" '
           'role="img" aria-labelledby="title description">',
           '<title id="title">四种训练方法的测试集 MAP@10 配对差值</title>',
           '<desc id="description">两个种子各自的差值、均值和按报告分层抽样的区间。'
           '冲突过滤相对联合训练的差值在两个种子上方向不同。</desc>',
           '<rect width="1140" height="500" fill="white"/>',
           '<g font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" fill="#17334b">']
    def text(x, y, value, size=16, color='#17334b', anchor='start', weight='normal'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{escape(value)}</text>')
    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1:g} {y1:g} L{x2:g} {y2:g}" stroke="{color}" stroke-width="{width}"/>')
    def x(v):
        return 394 + 33750*float(v)
    def marker(px, py, kind):
        if kind == 'mean':
            svg.append(f'<circle cx="{px:g}" cy="{py}" r="6" fill="#143b56" stroke="white" stroke-width="1.5"/>')
        elif kind == '20261203':
            svg.append(f'<circle cx="{px:g}" cy="{py}" r="4.6" fill="#00887d"/>')
        else:
            svg.append(f'<rect x="{px-4:g}" y="{py-4}" width="8" height="8" fill="#c45c23"/>')
    text(28, 40, '联合训练与冲突过滤的测试集表现', 25, weight='bold')
    text(28, 72, '左组减右组的 MAP@10 差值，单位为百分点', 16, '#52687a')
    for i, kind in enumerate(('20261203', '20261204', 'mean')):
        px = (605, 748, 903)[i]
        if kind == 'mean':
            line(px-15, 66, px+15, 66, '#143b56', 2.5)
        marker(px, 66, kind)
        text(px+20, 72, '均值与 95% 区间' if kind == 'mean' else kind, 15)
    line(28, 92, 1112, 92, '#c0cfd8')
    text(28, 122, '比较', 15, '#52687a')
    text(931, 122, '均值', 15, '#52687a', 'end')
    text(1095, 122, 'Holm 校正 p', 15, '#52687a', 'end')
    for tick in (-.4, 0., .4, .8, 1.2):
        px = x(tick/100)
        text(px, 122, f'{tick:+.1f}' if tick else '0', 14, '#52687a', 'middle')
        line(px, 134, px, 431, '#8095a3' if tick == 0 else '#e0e8ec', 1.5 if tick == 0 else 1)
    for i, row in enumerate(rows):
        y = 164 + i*59
        a, b = row['contrast'].split('-')
        text(28, y+5, f'{a} {LABELS[a]} − {b} {LABELS[b]}', 16)
        lo, hi = x(row['lo']), x(row['hi'])
        line(lo, y, hi, y, '#143b56', 2.5)
        for px in (lo, hi):
            line(px, y-5, px, y+5, '#143b56', 2)
        marker(x(row['delta']), y, 'mean')
        marker(x(row['delta_20261203']), y-13, '20261203')
        marker(x(row['delta_20261204']), y+13, '20261204')
        text(931, y+6, f"{100*float(row['delta']):+.3f}", 17, anchor='end', weight='bold')
        text(1095, y+6, f"{float(row['holm']):.4f}", 17, anchor='end')
    line(28, 438, 1112, 438, '#c0cfd8')
    text(28, 474, '1,294 条报告，每条先对两个种子的差值取平均。区间按项目分层抽样，五项检验共同校正。', 16, '#52687a')
    return '\n'.join(svg + ['</g></svg>', ''])


def main():
    with (DOCS / 'test-paired.csv').open() as src:
        svg = plot(list(csv.DictReader(src)))
    (DOCS / 'intervals.svg').write_text(svg)


if __name__ == '__main__':
    main()
