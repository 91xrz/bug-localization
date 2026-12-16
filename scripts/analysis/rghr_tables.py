"""Refresh the Chinese RGHR progress ledger from complete, audited local runs."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/rghr/v1'
DOCS = ROOT / 'docs/rghr'
FAMILIES = ('semantic1', 'graph1', 'roles2', 'ground1', 'controlled1')
TITLES = dict(zip((*FAMILIES, 'confirm1'),
                  ('语义分解', '调用与传播', '路径角色', '职责与消融', '固定角色先验', '冻结确认')))
SPLITS = {'pilot': ('先导', 96), 'train': ('训练', 600), 'validation': ('开发', 400), 'test': ('确认', 1294)}
KEYS = {'MAP@10':'MAP', 'MRR@10':'MRR', 'Top1':'Top1', 'Top5':'Top5', 'Top10':'Top10',
        'Top50':'Top50', 'Recall@10':'Recall10', 'Recall@50':'Recall50'}
SEEDS = ('20261203', '20261204')
ID = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sealed(path):
    row = read(path)
    checksum = row.pop('record_sha256')
    check(digest(row) == checksum, f'Changed C record {path}')
    return row, checksum


def confirmation():
    """Do not open confirmation rankings or labels before both full C audits exist."""
    lock_path = RUN / 'freeze.json'
    lock = read(lock_path)
    check((lock['run'], lock['method']) == ('confirm1', 'NoF'), 'Unexpected confirmation scope')
    report = RUN / 'evaluation/confirm1_test.json'
    check(report.is_file(), 'Missing confirmed B/AB evaluation')
    for name in ('frozen/B0', 'confirm1/NoF'):
        folder = RUN / 'rerank' / name / 'test'
        receipt, _ = sealed(folder / 'audit.json')
        check(receipt['status'] == 'passed' and receipt['reports'] == 1294 and
              receipt['summary_sha256'] == sha(folder / 'summary.json'), 'Incomplete confirmation audit')
        summary, _ = sealed(folder / 'summary.json')
        check(summary['complete_split'] and summary['lock_sha256'] == sha(lock_path), 'Confirmation lock changed')
    check(sha(RUN / 'test.json') == lock['test_sha256'], 'Confirmed selection changed')
    check(set(read(report)['methods']) == {'B0', 'NoF'}, 'Confirmation includes extra methods')


def c_summary(run, method, split, meta):
    """An in-progress run contributes no C values. Verify every completed pair."""
    folder = RUN / 'rerank' / run / method / split
    if not all((folder / f'{f}.json').exists() for f in ('summary', 'audit')):
        return None
    audit, _ = sealed(folder / 'audit.json')
    summary, _ = sealed(folder / 'summary.json')
    check(audit['status'] == 'passed' and audit['summary_sha256'] == sha(folder / 'summary.json') and
          summary['complete_split'] and audit['reports'] == summary['reports'] == len(meta) and
          (summary['run'], summary['method'], summary['split']) == (run, method, split) and
          summary['max_abs_replay_residual'] < 1e-12, f'Bad C receipt {folder}')
    residuals, hashes, changes = [], [], Counter()
    by_project = defaultdict(list)
    for m in meta:
        row, key = sealed(folder / f"cases/{m['position']:04d}.json")
        check(all(row[k] == m[k] for k in ID) and set(row['seeds']) == set(SEEDS), 'C identity mismatch')
        hashes.append(key)
        d = row['metrics']['MAP@10'] - row['baseline_metrics']['MAP@10']
        residuals.append(d)
        by_project[m['repository']].append(d)
        changes['wins'] += int(d > 1e-12)
        changes['losses'] += int(d < -1e-12)
        for seed in SEEDS:
            part = row['seeds'][seed]
            diff = part['metrics']['Top1'] - part['baseline_metrics']['Top1']
            changes['corrected'] += int(diff > 0) / len(SEEDS)
            changes['broken'] += int(diff < 0) / len(SEEDS)
    check(summary['case_set_sha256'] == digest(hashes) and
          abs(mean(residuals) - summary['delta']['MAP@10']) < 1e-12, 'C pairing changed')
    summary.update(changes, macro=mean(mean(diff) for diff in by_project.values()))
    return summary


def strategy(run, method):
    if method == 'B0':
        return '基线', '冻结参照'
    if method == 'NoF':
        return '确认', '逻辑分与入边权重，保留 P90'
    if method == 'P90':
        return '关键对照', '仅调整测试文件角色'
    if method in ('G1_out10@0.25', 'G4.3@0.5', 'G4f.3@0.5', 'R_path@0.5',
                  'Target@0.5', 'File@0.25', 'B5', 'Degree', 'Shuffle', 'Directory', 'NoEdge'):
        return '保留对照', '用于增量或归因分析'
    return '暂不扩展', TITLES[run] + '探索或消融'


def collect(run, split, meta, frozen, reference):
    summary = read(RUN / 'evaluation' / f'{run}_{split}.json')
    check(summary['reports'] == len(meta) and summary['split'] == split and summary['runs'] == [run],
          'Wrong evaluation identity')
    methods = summary['methods']
    check(methods['B0'] == reference, 'B0 metric drift')
    seconds, failed = 0., 0
    for m in meta:
        p = RUN / 'rankings' / run / f"{m['position']:04d}.json"
        check(sha(p) == p.with_suffix('.sha256').read_text().strip(), 'Unsealed ranking')
        r = read(p)
        check(r['meta'] == m and r['status'] in ('ok', 'failed') and methods.keys() <= r['methods'].keys(),
              'Mismatched retrieval reports')
        seconds += r['seconds']
        failed += int(r['status'] == 'failed')
    for method, record in methods.items():
        c = frozen if method == 'B0' else c_summary(run, method, split, meta)
        note, detail = strategy(run, method)
        row = {'id': f'{run}/{method}/{split}', 'run':run, 'method':method, 'split':split,
               'reports':len(meta), 'status':'ABC 已审计' if c else 'B、AB 已完成',
               'next':note, 'remarks':detail, 'retrieval_failed':failed,
               'family_seconds':seconds, 'family_arms':len(methods)}
        for stage in ('B','AB','ABC'):
            if stage == 'ABC' and c is None:
                continue
            stage_data = c if stage == 'ABC' else record[stage]
            for k, src in KEYS.items():
                if stage == 'ABC':
                    value, base = c['metrics'][k], c['baseline_metrics'][k]
                    check(abs(base - frozen['metrics'][k]) < 1e-12, 'Inconsistent frozen C reference')
                else:
                    value, base = record[stage][src], reference[stage][src]
                check(math.isfinite(value) and 0 <= value <= 1, 'Invalid metric')
                row[f'{stage}_{k}'] = value
                row[f'{stage}_delta_{k}'] = value-base
            for key in ('wins','losses','macro','corrected','broken'):
                row[f'{stage}_{key}'] = stage_data[key]
            row[f'{stage}_ties'] = len(meta) - stage_data['wins'] - stage_data['losses']
        if c is not None:
            row['ABC_failed'] = c['failed']
            row['C_source'] = ('frozen' if method == 'B0' else run) + f'/{method}/{split}'
            for seed in SEEDS:
                row[f'ABC_MAP@10_{seed}'] = c['seeds'][seed]['MAP@10']
            names = ['seconds','inference_seconds','peak_allocated_mib']
            names += [f'{stage}_{mode}{suffix}' for stage in ('max','joint')
                      for mode in ('fresh','replayed','cached') for suffix in ('','_tokens')]
            for k in names:
                row['C_'+k] = c['cost'].get(k, 0)
        yield row


def results(confirmed):
    if confirmed:
        confirmation()
    audit = read(RUN / 'selection_audit.json')
    for split in ('pilot', 'train', 'validation', *(['test'] if confirmed else [])):
        path = RUN / f'{split}.json'
        if split != 'test':
            check(sha(path) == audit[split], 'Changed manifest')
        meta = read(path)
        check(len(meta) == len({v['position'] for v in meta}) == SPLITS[split][1], 'Split cardinality changed')
        frozen = c_summary('frozen','B0',split,meta)
        check(frozen is not None, 'Missing frozen C audit')
        runs = ('confirm1',) if split == 'test' else FAMILIES
        reference = read(RUN / 'evaluation' / f'{runs[0]}_{split}.json')['methods']['B0']
        for run in runs:
            yield from collect(run, split, meta, frozen, reference)


def fmt(value, signed=False):
    if value is None:
        return '—'
    return f'{value:+.5f}' if signed else f'{value:.5f}'


def progress(rows, confirmed):
    index = {(r['split'],r['run'],r['method']):r for r in rows}
    lines = ['# RGHR 实验进度', '',
             'NoF 是选定的确认方法，P90 是隔离测试路径角色影响的关键对照。'
             '开发集曾多次用于筛选。训练先导 96 条包含在训练 600 条内，不叠加计数。',
             '', f'[完整数据表](results.csv) 收录 {len(rows)} 条实验记录，每组保留自己的 B0 行。'
             '空白或“—”表示该组合没有完整审计的 C 结果。'
             '各阶段差值均相对同划分的原始 B0 系统，失败计零。',
             '', '## 主要方法', '',
             '| 划分与数量 | 实验 | B MAP@10 | AB MAP@10 | ΔAB | ABC MAP@10 | ΔABC | AB Top1 / 10 / 50 | 后续 |',
             '|---|---|---:|---:|---:|---:|---:|---|---|']
    selected = [('pilot','roles2',x) for x in ('B0','R_path@0.5')]
    selected += [('train','controlled1',x) for x in ('B0','P90','NoF')]
    selected += [('validation',r,m) for r,m in (
        ('controlled1','B0'),('semantic1','B5'),('graph1','G1_out10@0.25'),
        ('graph1','G4.3@0.5'),('graph1','G4f.3@0.5'),('roles2','R_path@0.5'),
        ('ground1','P75'),('controlled1','P90'),('controlled1','File@0.25'),
        ('controlled1','Target@0.5'),('controlled1','NoF'))]
    if confirmed:
        selected += [('test','confirm1',x) for x in ('B0','NoF')]
    for key in selected:
        r = index[key]
        label = SPLITS[r['split']][0]
        scores = ' / '.join(f"{r['AB_Top'+str(k)]:.2%}" for k in (1,10,50))
        metrics = ' | '.join(fmt(r.get(k), 'delta' in k) for k in
                             ('B_MAP@10','AB_MAP@10','AB_delta_MAP@10','ABC_MAP@10','ABC_delta_MAP@10'))
        lines.append(f"| {label} {r['reports']} | {r['method']} | {metrics} | {scores} | {r['next']} |")
    lines += ['', '## 计算与覆盖', '',
              '下表为同一实验组全部参数共享的逐报告耗时之和，包含读取缓存和生成排名。'
              '多个进程可重叠运行，不能换算成单臂延迟。编码、构图和 C 另计。', '',
              '| 实验组 | 每划分方法数（含 B0） | 先导秒 | 训练秒 | 开发秒 |',
              '|---|---:|---:|---:|---:|']
    for run in FAMILIES:
        members = [index[s,run,'B0'] for s in ('pilot','train','validation')]
        times = ' | '.join(f"{r['family_seconds']:.1f}" for r in members)
        lines.append(f"| {run} · {TITLES[run]} | {members[0]['family_arms']} | {times} |")
    lines += ['', 'C 只计通过逐报告审计的结果。补算量按两种子的实际新推理相加，复用的评分单列在 CSV。'
              '冻结基线的回放成本也单列在 CSV，同一来源不可按重复行相加。',
              '', '| 划分 | 方法 | Max 补算块 | Joint 补算文件 | 补算输入 tokens | 推理秒 | 逐例合计秒 | 峰值 MiB |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r.get('C_source') and r['method'] != 'B0':
            tokens = r['C_max_fresh_tokens'] + r['C_joint_fresh_tokens']
            lines.append(f"| {SPLITS[r['split']][0]} | {r['method']} | {r['C_max_fresh']:,} | "
                         f"{r['C_joint_fresh']:,} | {tokens:,} | {r['C_inference_seconds']:.1f} | "
                         f"{r['C_seconds']:.1f} | {r['C_peak_allocated_mib']:.0f} |")
    lines += ['', '## 读表说明', '',
              '- ABC 指标先分别计算两个训练种子再取均值。AP 胜平负按逐报告种子均值计算，首位纠正与破坏为种子计数的均值。'
              'CSV 的 macro 表示各项目 ΔMAP@10 的算术平均。',
              '- 组内共享秒数仅按 run 与 split 计一次。P90 同时出现在职责实验和固定先验实验中，'
              '只有具备相应 C 输入审计的行才会填入 ABC。',
              '- [角色偏倚与配对统计](confounds.md) · [关系诊断](diagnostics.md) · [ABC 复算](rerank.md) · '
              '[表格生成脚本](../../scripts/analysis/rghr_tables.py)']
    if confirmed:
        lines.append('- 确认只报告已冻结的 NoF 和 B0。测试语料此前已被观察，不能解释成新的盲测。')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-confirmed', action='store_true')
    args = parser.parse_args()
    rows = list(results(args.include_confirmed))
    check(len({r['id'] for r in rows}) == len(rows), 'Duplicate result ID')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    f = io.StringIO(newline='')
    writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:(f'{v:.10f}' if isinstance(v,float) else v) for k,v in row.items()})
    md = progress(rows, args.include_confirmed)
    for name, text in [('results.csv',f.getvalue()), ('progress.md',md)]:
        path = DOCS / name
        temp = path.with_suffix('.tmp')
        temp.write_text(text, encoding='utf-8')
        temp.replace(path)
    print(len(rows), 'rows,', len(fields), 'fields,', len({r['C_source'] for r in rows if r.get('C_source')}), 'C audits')


if __name__ == '__main__':
    main()
