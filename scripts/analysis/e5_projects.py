"""Post-hoc project-level robustness from the public SWE test AP table alone."""
import argparse
import csv
from itertools import product
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from e5_supplement import ROOT, EXTERNAL, REPS, SEED, read, require, sha, write_csv


def summarize(cases):
    repos = np.array([r['repository'] for r in cases])
    names = sorted(set(repos))
    require(len(names) == 12, 'Wrong project set')
    signs = np.array(list(product([-1, 1], repeat=len(names))))
    by_project, by_method = [], []
    for method in EXTERNAL:
        delta = np.array([float(r['E5_AP']) - float(r[method + '_AP']) for r in cases])
        means = []
        for name in names:
            select = repos == name
            d = delta[select]
            means.append(d.mean())
            rng = np.random.default_rng(SEED)
            boots = np.concatenate([rng.choice(d, (200, len(d))).mean(1) for _ in range(REPS // 200)])
            low, high = np.quantile(boots, [.025, .975])
            by_project.append(dict(method=method, repository=name, n=len(d), delta=d.mean(), low=low, high=high,
                                   wins=int(sum(d > 1e-12)), ties=int(sum(abs(d) <= 1e-12)),
                                   losses=int(sum(d < -1e-12)), contribution=d.sum()/len(cases),
                                   excluding_project=delta[~select].mean()))
        macro = np.mean(means)
        # Enumerate the full null distribution including the observed sign pattern.
        null = np.abs((signs * means).mean(axis=1))
        by_method.append(dict(method=method, n_projects=len(names), micro=delta.mean(), macro=macro,
                              positive=int(sum(d > 1e-12 for d in means)), patterns=len(null),
                              p=np.mean(null >= abs(macro)-1e-15)))
    prior = 0.
    for i, t in enumerate(sorted(by_method, key=lambda x: x['p'])):
        prior = max(prior, min(1., (len(by_method)-i)*t['p']))
        t['holm'] = prior
    return by_project, by_method


def render(rows):
    rows = sorted((r for r in rows if r['method'] == 'BLAgent'), key=lambda r: -r['n'])
    base = '#1b344a'
    accent = '#006d71'
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="630" viewBox="0 0 1060 630" role="img">',
           '<title>各项目中 E5 相对 BLAgent 的 MAP@10 差值及逐项 95% 区间</title>',
           '<rect width="1060" height="630" fill="white"/>',
           '<g font-family="Noto Sans CJK SC, sans-serif">']

    def label(x, y, text, *, size=15, anchor='middle', fill=base):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{fill}">'
                   f'{escape(text)}</text>')

    def scale(v):
        return round(410+900*v, 2)

    label(25, 36, 'E5 相对 BLAgent 的 MAP@10 差值', size=23, anchor='start')
    label(1030, 36, 'SWE 测试集　·　1,294 条报告', anchor='end')
    label(25, 79, '项目', anchor='start')
    label(274, 79, '报告数', anchor='end')
    label(580, 79, '项目内 ΔMAP@10 与逐项 95% 区间')
    label(922, 79, 'ΔMAP', anchor='end')
    label(1031, 79, '去除后 Δ', anchor='end')
    for i in range(12):
        if i % 2 == 0:
            svg.append(f'<rect x="15" y="{94+36*i}" width="1030" height="36" fill="#f2f6f9"/>')
    for v in range(-1, 6):
        x = scale(v/10)
        color = '#728697' if v == 0 else '#d1dce3'
        svg.append(f'<path d="M{x},94 V526" stroke="{color}"/>')
        label(x, 548, '0' if not v else f'{v/10:+.1f}', size=14)
    for i, row in enumerate(rows):
        y = 112 + 36*i
        lo, hi = scale(row['low']), scale(row['high'])
        require(290 < lo <= hi <= 860, 'Update axis bounds')
        label(25, y+5, row['repository'], anchor='start')
        label(274, y+5, str(row['n']), anchor='end')
        svg.append(f'<path d="M{lo},{y} H{hi} M{lo},{y-5}v10 M{hi},{y-5}v10" stroke="{accent}" stroke-width="2"/>')
        svg.append(f'<circle cx="{scale(row["delta"])}" cy="{y}" r="5" fill="{accent}"/>')
        label(922, y+5, f'{row["delta"]:+.4f}', anchor='end', fill=accent)
        label(1031, y+5, f'{row["excluding_project"]:+.4f}', anchor='end')
    label(25, 584, '每行按本项目的报告配对重采样。区间未做多重校正，小样本的估计不稳定。', size=14, anchor='start')
    label(25, 610, '最右列为排除该项目后其余测试报告的平均差值。所有项目合计为 +0.0709。', size=14, anchor='start')
    return '\n'.join(svg + ['</g></svg>', ''])


def run(dest):
    source = ROOT / 'docs/e5-supplement/p0/test-cases.csv'
    require(sha(source) == read(source.with_name('protocol.json'))['files'][source.name], 'Changed AP table')
    with source.open() as stream:
        rows, macro = summarize(list(csv.DictReader(stream)))
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest/'project-paired.csv', rows)
    write_csv(dest/'project-macro.csv', macro)
    (dest/'project-delta.svg').write_text(render(rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args().output)
