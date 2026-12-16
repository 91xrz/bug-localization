"""Compare one audited HyRER seed with the existing six GHRB runs, read-only."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/analysis')]
from audit_hyrer_ghrb import SOURCE, read, require, save, sha256_file
from bug_localization.bm25 import ranking_metrics

PREVIOUS = ROOT / 'results/ghrb_java_adaptations/20261214_v1'
DEFAULT = ROOT / 'results/hyrer/ghrb_20261215_current'
METRICS = ('MAP@10', 'MRR@10', 'Top-1', 'Top-5', 'Top-10', 'MeanRecall@10')
FIELDS = ('average_precision_at_k', 'reciprocal_rank_at_k', 'top_1', 'top_5', 'top_10', 'recall_at_k')
COLUMNS = ('AP@10', 'RR@10', 'hit_at_1', 'hit_at_5', 'hit_at_10', 'recall_at_10')


def score(paths, gold):
    raw = ranking_metrics(paths, gold, 10)
    return {key: raw[field] for key, field in zip(METRICS, FIELDS)}


def mean(rows):
    return {k: statistics.mean(r[k] for r in rows) for k in METRICS}


def compare(rows, reference):
    deltas = [r['HyRER']['MAP@10'] - r[reference]['MAP@10'] for r in rows]
    return {'delta_MAP@10': statistics.mean(deltas),
            'better': sum(d > 1e-12 for d in deltas), 'tied': sum(abs(d) <= 1e-12 for d in deltas),
            'worse': sum(d < -1e-12 for d in deltas),
            'extra_top1_hits': sum(r['HyRER']['Top-1'] - r[reference]['Top-1'] for r in rows)}


def csv_out(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    run = root / 'full'
    proof = read(run / 'verification.json')
    require(proof['status'] == 'passed' and proof['complete'] and proof['all_predictions_audited']
            and proof['completed_reports'] == proof['successful_reports'] == 134 and len(proof['seeds']) == 1,
            'Expected one fully successful, audited 134-report trial')
    for name, sha in proof['artifact_sha256'].items():
        require(sha256_file(run / name) == sha, 'Changed HyRER artifact ' + name)
    prev = read(PREVIOUS / 'report.json')
    require(prev['status'] == 'completed' and prev['reports'] == 134, 'Missing six-way final report')
    previous = [m['name'] for m in prev['methods'].values()]
    require(len(previous) == 6 and all(m['audited'] for m in prev['methods'].values()), 'Incomplete reference set')
    selection = read(run / 'selection.json')
    records = read(run / 'per_report.json')
    index = read(run / 'case_index.json')
    require(len(records) == len(selection) == 134, 'Unexpected HyRER rows')
    coverage = {'reports': 0, 'candidate_files': 0, 'selected_files': 0, 'selected_chunks': 0,
                'A_queries_truncated': 0}
    rows = []
    for i, (entry, rec) in enumerate(zip(selection, records, strict=True)):
        fields = ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')
        identity = {k: entry[k] for k in fields}
        inputs = read(run / 'inputs' / f'{i + 1:04d}.json')
        bm = read(PREVIOUS / 'bm25' / 'cases' / f'{i + 1:04d}' / 'result.json')
        require(i == rec['dataset_row'] == entry['dataset_row'] and rec['seed'] == proof['seeds'][0]
                and rec['status'] == 'ok' and rec['gold'] == entry['gold'] == bm['gold_files']
                and inputs['query'] == entry['body'] == bm['query']
                and all(inputs[k] == bm[k] == v for k, v in identity.items()), 'GHRB input differs')
        snapshot = ROOT / 'datasets/GHRB_sources' / entry['repository'] / entry['before_fix_sha'] / 'snapshot.json'
        pool = read(snapshot)['files']
        cached = SOURCE / 'GHRB' / index[i]['input_file']
        retrieval = read(cached)
        require(sha256_file(cached) == index[i]['source_input_sha256']
                and retrieval['snapshot_sha256'] == sha256_file(snapshot)
                and pool == {d['file_path']: d['sha256'] for d in bm['candidate_files']}
                and all({d['file_path'] for d in retrieval[branch]} == set(pool) for branch in ('a', 'b'))
                and set(inputs['new_order']) <= set(pool), 'Different Java inventory or retrieval source')
        coverage['reports'] += 1
        coverage['candidate_files'] += len(pool)
        coverage['selected_files'] += len(inputs['new_order'])
        coverage['selected_chunks'] += len(inputs['documents'])
        coverage['A_queries_truncated'] += int(retrieval['query_info']['truncated'])
        rows.append({**identity, 'A+B': score(inputs['new_order'], entry['gold']),
                     'Max': score(rec['max_ranking'], entry['gold']),
                     'HyRER': score(rec['ranking'], entry['gold']),
                     'top1_file': rec['ranking'][0], 'common': True})
    with (PREVIOUS / 'per_case.csv').open(encoding='utf-8-sig') as f:
        for old in csv.DictReader(f):
            row = rows[int(old['dataset_row'])]
            name = old['method']
            require(name in previous and name not in row and old['audited'] == 'True'
                    and all(row[k] == old[k] for k in ('issue_id', 'repository', 'before_fix_sha'))
                    and old['status'] in ('ok', 'failed'), 'Invalid previous terminal record')
            row['common'] &= old['status'] == 'ok'
            row[name] = {key: float(old[c]) if old['status'] == 'ok' else 0.0 for key, c in zip(METRICS, COLUMNS)}
    shared = [r for r in rows if r['common']]
    require([r['dataset_row'] for r in shared] == prev['common_success_rows'], 'Changed common subset')
    tables = {}
    for subset, pool in [('all_reports', rows), ('common_success', shared)]:
        tab = {m: mean([r[m] for r in pool]) for m in ['A+B', 'Max', 'HyRER'] + previous}
        for old in prev['methods'].values():
            expected = old[subset]['metrics_at_10']
            require(all(math.isclose(expected[k], tab[old['name']][k], abs_tol=1e-12) for k in METRICS),
                    'Previous scores changed')
        tables[subset] = {'n': len(pool), 'scores': tab,
                          'paired': {m: compare(pool, m) for m in ['A+B', 'Max', 'BLAgent']}}
    audited = read(run / 'summary.json')['stage_metrics']
    for name, key in [('HyRER', 'C'), ('Max', 'Max')]:
        for col, alias in zip(METRICS, ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')):
            require(math.isclose(tables['all_reports']['scores'][name][col], audited[key][alias], abs_tol=1e-12),
                    'Independent recomputation disagrees with the HyRER audit')
    projects = []
    for repo in sorted({r['repository'] for r in rows}):
        project = [r for r in rows if r['repository'] == repo]
        projects.append({'repository': repo, 'n': len(project), **mean([r['HyRER'] for r in project]),
                         'BLAgent_MAP@10': statistics.mean(r['BLAgent']['MAP@10'] for r in project),
                         **compare(project, 'BLAgent')})
    csv_out(root / 'by_project.csv', projects)
    csv_out(root / 'per_case.csv', [
        {**{k: r[k] for k in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'common', 'top1_file')},
         **r['HyRER'], **{m + '_AP@10': r[m]['MAP@10'] for m in ('A+B', 'Max', 'BLAgent')},
         'delta_AP@10_vs_BLAgent': r['HyRER']['MAP@10'] - r['BLAgent']['MAP@10']} for r in rows])
    save(root / 'comparison.json', {'seed': proof['seeds'][0], 'coverage': coverage,
                                    'verification_sha256': sha256_file(run / 'verification.json'),
                                    'reference_sha256': sha256_file(PREVIOUS / 'report.json'), **tables})
    out = ['# HyRER 在 GHRB 上的单种子试跑', '',
           f'使用当前 A+B 初排与完整蒸馏的 BLRanker 0.6B，训练种子为 {proof["seeds"][0]}。134 条均成功。'
           'A+B 复用已核验的检索分数和代码块，Max 逐块打分，HyRER 在 Max 前十名中融合联合评分和初排分数。', '']
    for subset, title in [('all_reports', '全部报告，执行失败计零'), ('common_success', '七种方法共同成功的报告')]:
        t = tables[subset]
        out += [f'## {title}（{t["n"]} 条）', '',
                '| 方法或阶段 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | 平均召回率@10 |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for name, values in t['scores'].items():
            out.append(f'| {name} | ' + ' | '.join(f'{values[k]:.4f}' for k in METRICS) + ' |')
        out.append('')
        for name, pair in t['paired'].items():
            out.append(f'- 对比 {name}，HyRER 的 MAP@10 变化为 {pair["delta_MAP@10"]:+.4f}，'
                       f'逐条 AP@10 有 {pair["better"]} 条提高、{pair["tied"]} 条持平、{pair["worse"]} 条下降。')
        out.append('')
    out += ['## 解释范围', '',
            f'A/B 检索沿用 512 词元编码预算，A 路有 {coverage["A_queries_truncated"]} 条报告触发长度上限。'
            '重排阶段将输入上限设为 6,144 词元，保留完整报告和已选代码。'
            '本次沿用既有参数，未在 GHRB 上重新调参。GHRB 曾参与历史系数研究，且本次只测一个训练种子。', '',
            '[逐条对照](per_case.csv) · [分项目结果](by_project.csv) · [审计记录](full/verification.json) · '
            '[逐条排名](full/per_report.json) · [上轮六法结果](../../ghrb_java_adaptations/20261214_v1/report.md)', '']
    (root / 'comparison.md').write_text('\n'.join(out), encoding='utf-8')
    return tables


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(report(args.root)['all_reports']['scores']['HyRER']))
