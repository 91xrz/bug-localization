"""Quantify the training signal removed by strict teacher filtering, without using development or test."""
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'scripts/analysis')]
from train_shared_mixed import OUT, PROTOCOL, base, calibration, read, save, require, verify
from rghr_rerank import sealed
from analyze_shared_lora import table


def analyze():
    scale = verify()
    require(calibration() == read(PROTOCOL)['training'], 'Training margins changed')
    pairs = read(base.OUT / 'data/pairs.json')
    targets = read(base.OUT / 'data/teacher_scores.json')
    groups = defaultdict(list)
    for row in read(base.OUT / 'data/train.json'):
        key = row['id']
        if key not in pairs:
            continue
        student = sealed(base.OUT / 'supervision/base' / f"{row['position']:04d}.json")['z']
        for pair in pairs[key]:
            pos, neg = pair['left'], pair['right']
            s, t = (m[pos] - m[neg] for m in (student, targets[key]))
            group = 'positive' if t > 0 else 'negative' if t < 0 else 'zero'
            item = dict(report=key, student=s, teacher=t, label=math.log1p(math.exp(-s)), kd=((s-t)/scale)**2)
            for name in (['all', group] if t > 0 else ['all', group, 'masked']):
                groups[name].append(item)
    results = []
    for name in ('all', 'positive', 'negative', 'zero', 'masked'):
        values = groups[name]
        results.append(dict(group=name, reports=len({v['report'] for v in values}), pairs=len(values),
                            avg_student=mean(v['student'] for v in values), avg_teacher=mean(v['teacher'] for v in values),
                            base_correct=sum(v['student'] > 0 for v in values),
                            mean_label=mean(v['label'] for v in values), mean_kd=mean(v['kd'] for v in values),
                            fraction_label=sum(v['label'] for v in values)/sum(v['label'] for v in groups['all']),
                            fraction_kd=sum(v['kd'] for v in values)/sum(v['kd'] for v in groups['all'])))
    require(abs(results[0]['mean_kd'] - 1) < 1e-12 and results[-1]['pairs'] == 607, 'Wrong calibration')
    dest = OUT / 'analysis/train'
    save(dest / 'calibration.json', dict(scale=scale, groups=results))
    table(dest / 'calibration.csv', results)
    return results


if __name__ == '__main__':
    for row in analyze():
        print(row)
