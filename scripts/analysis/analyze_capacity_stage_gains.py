"""CPU-only, post-hoc accounting of frozen Max and raw-C capacity gains.

This compares each model's own Max head; additive metric differences and frozen
head ablations are descriptive, not causal effects or a matched-head experiment.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / 'results/reranker_capacity/20261202_full2294'
SMALL = ROOT / 'results/bounded_c_full_swe/20261202_v1/per_report.json'
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')
SOURCE_METRICS = dict(zip(METRICS, ('average_precision_at_k', 'reciprocal_rank_at_k',
                                  'top_1', 'top_5', 'top_10', 'recall_at_k')))
IDENTITY = ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'partition', 'status')
PATTERNS = ('oldMax0_newMax0', 'oldMax0_newMax1', 'oldMax1_newMax0', 'oldMax1_newMax1')
ABLATIONS = ('both_alone_succeed', 'joint_alone_only', 'prior_alone_only', 'both_needed')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def metrics(order, gold):
    require(len(order) == len(set(order)), 'Duplicate ranked path')
    labels = set(gold)
    require(bool(labels), 'Missing labels')
    hits = [i for i, path in enumerate(order[:10], 1) if path in labels]
    return {'MAP@10': sum(i / rank for i, rank in enumerate(hits, 1)) / len(labels),
            'MRR@10': 1 / hits[0] if hits else 0., 'Top1': int(1 in hits),
            'Top5': int(any(rank <= 5 for rank in hits)), 'Top10': int(bool(hits)),
            'Recall@10': len(hits) / len(labels)}


def decomposition(old_max, old_final, new_max, new_final):
    stage1 = new_max - old_max
    old_refinement = old_final - old_max
    new_refinement = new_final - new_max
    stage2_difference = new_refinement - old_refinement
    final_delta = new_final - old_final
    residual = stage1 + stage2_difference - final_delta
    require(abs(residual) < 1e-12, 'Non-additive stage decomposition')
    return {'stage1_Max_delta': stage1, 'small_refinement_gain': old_refinement,
            'large_refinement_gain': new_refinement, 'stage2_gain_difference': stage2_difference,
            'final_delta': final_delta, 'identity_residual': residual}


def new_top1_pattern(old_max, old_final, new_max, new_final):
    if old_final or not new_final:
        return None
    return f'oldMax{int(bool(old_max))}_newMax{int(bool(new_max))}'


def rank_head(base, z, u, prior, include_u=True, include_prior=True):
    require(set(base[:10]) == set(u), 'Joint scores do not cover own Max head')
    scores = {p: .75 * z[p] + (.25 * u[p] if include_u else 0.) +
              (4 * prior[p] if include_prior else 0.) for p in base[:10]}
    ix = {p: i for i, p in enumerate(base)}
    return sorted(base[:10], key=lambda p: (-scores[p], ix[p])) + base[10:]


def stage2_rescue(base, final, gold, z, u, prior):
    """Correct final vs incorrect Max leader; ablations re-rank the whole same head."""
    labels = set(gold)
    if not base or base[0] in labels or final[0] not in labels:
        return None
    g, n = final[0], base[0]
    a, b, c = .75 * (z[g] - z[n]), .25 * (u[g] - u[n]), 4 * (prior[g] - prior[n])
    total = a + b + c
    require(a <= 0. and total > 0., 'Invalid rescue margin against Max leader')
    no_u = rank_head(base, z, u, prior, include_u=False)
    no_prior = rank_head(base, z, u, prior, include_prior=False)
    prior_alone = no_u[0] in labels
    joint_alone = no_prior[0] in labels
    label = ('both_alone_succeed' if prior_alone and joint_alone else
             'joint_alone_only' if joint_alone else
             'prior_alone_only' if prior_alone else 'both_needed')
    return {'correct_winner': g, 'wrong_Max_leader': n,
            'correct_winner_Max_rank': base.index(g) + 1,
            'margin_components': {'0.75_delta_z': a, '0.25_delta_u': b,
                                  '4_delta_prior': c, 'sum': total},
            'correct_scores': {'z': z[g], 'u': u[g], 'prior': prior[g]},
            'wrong_scores': {'z': z[n], 'u': u[n], 'prior': prior[n]},
            'drop_u_Top1': int(prior_alone), 'drop_prior_Top1': int(joint_alone),
            'drop_u_winner': no_u[0], 'drop_prior_winner': no_prior[0],
            'ablation_pattern': label}


def invariant(base, final):
    require(set(base[:10]) == set(final[:10]), 'C changed own Max Top10 membership')
    require(base[10:] == final[10:], 'C changed tail')
    require(len(base) == len(final) == len(set(base)), 'Invalid ranking length')


def assert_metrics(computed, saved, source=False):
    for key, value in computed.items():
        other = saved[SOURCE_METRICS[key] if source else key]
        require(abs(value - other) < 1e-12, f'Saved metric differs: {key}')


def reconstruct_large(case, inp, feat):
    ab = inp['new_order']
    require(case['orders']['AB'] == ab, 'Large AB order differs from input')
    require(set(feat['prior']) == set(ab), 'Prior inventory differs')
    docs = {d['chunk_id']: d['file_path'] for d in inp['documents']}
    require(len(docs) == len(inp['documents']), 'Duplicate input chunks')
    scores = {r['chunk_id']: r for r in case['chunk_scores']}
    require(len(scores) == len(case['chunk_scores']) and set(scores) == set(docs), 'Chunk inventory mismatch')
    grouped = defaultdict(list)
    for cid, score in scores.items():
        require(score['file_path'] == docs[cid], 'Chunk file changed')
        require(math.isfinite(score['score']), 'Nonfinite chunk score')
        grouped[docs[cid]].append(score['score'])
    require(set(grouped) == set(ab), 'Candidate inventory changed')
    z = {p: max(values) for p, values in grouped.items()}
    ix = {p: i for i, p in enumerate(ab)}
    base = sorted(ab, key=lambda p: (-z[p], ix[p]))
    u = {r['file_path']: r['score'] for r in case['joint_scores']}
    require(len(u) == len(case['joint_scores']), 'Duplicate joint file')
    require(all(math.isfinite(v) for v in [*u.values(), *feat['prior'].values()]), 'Nonfinite joint/prior')
    final = rank_head(base, z, u, feat['prior'])
    require(case['orders']['Max'] == base and case['orders']['ABC'] == final, 'Large ranking reconstruction differs')
    invariant(base, final)
    return base, final, z, u


def position(order, path):
    return order.index(path) + 1 if path in order else None


def transition(old, new):
    return 'gain' if new > old else 'loss' if new < old else 'unchanged'


def analyze_one(small, inp, feat, cases):
    for other in [inp, feat, *cases.values()]:
        require(all(small[k] == other[k] for k in IDENTITY), 'Report identity/status mismatch')
    for other in cases.values():
        require(all(other[k] == feat[k] == inp[k] for k in ('query_sha256', 'labels_sha256')), 'Query/label identity mismatch')
    require(set(small['gold']) == set(feat['gold']), 'Gold files differ')
    require(small['ab_order'] == inp['new_order'], 'Small/large AB candidate order differs')
    old_base, old_final = small['methods']['Max']['ranking'], small['methods']['raw']['ranking']
    require(old_base == small['base'] and set(old_base) == set(inp['new_order']), 'Small Max pool differs')
    invariant(old_base, old_final)
    require(all(len(small[k]) == len(old_base[:10]) for k in ('z', 'u', 'p')), 'Small score alignment differs')
    old_z = dict(zip(old_base[:10], small['z']))
    old_u = dict(zip(old_base[:10], small['u']))
    require(all(math.isfinite(v) for v in [*old_z.values(), *old_u.values(), *small['p']]), 'Nonfinite small score')
    require(all(abs(p - feat['prior'][f]) < 1e-12 for f, p in zip(old_base[:10], small['p'])), 'Small/large prior differs')
    require(rank_head(old_base, old_z, old_u, feat['prior']) == old_final, 'Small raw-C reconstruction differs')
    gold = feat['gold']
    old_metrics = {'Max': metrics(old_base, gold), 'C': metrics(old_final, gold)}
    assert_metrics(old_metrics['Max'], small['methods']['Max']['metrics'])
    assert_metrics(old_metrics['C'], small['methods']['raw']['metrics'])
    require(old_metrics['Max']['Top10'] == old_metrics['C']['Top10'], 'Small Top10 changed')
    row = {k: small[k] for k in IDENTITY}
    row.update(gold=gold, small={'metrics': old_metrics, 'Max_head': old_base[:10], 'C_head': old_final[:10]}, arms={})
    for arm, case in cases.items():
        base, final, z, u = reconstruct_large(case, inp, feat)
        met = {'Max': metrics(base, gold), 'C': metrics(final, gold)}
        assert_metrics(met['Max'], case['metrics']['Max'], True)
        assert_metrics(met['C'], case['metrics']['ABC'], True)
        require(met['Max']['Top10'] == met['C']['Top10'], 'Large Top10 changed')
        trans = {key: transition(old_metrics['C'][key], met['C'][key]) for key in METRICS}
        pattern = new_top1_pattern(old_metrics['Max']['Top1'], old_metrics['C']['Top1'], met['Max']['Top1'], met['C']['Top1'])
        winner = final[0] if final and final[0] in set(gold) else None
        win = None if winner is None else {'file': winner, 'old_max_rank': position(old_base, winner),
               'old_final_rank': position(old_final, winner), 'new_max_rank': position(base, winner), 'new_final_rank': 1}
        new_head_gold = [p for p in base[:10] if p in set(gold) and p not in old_base[:10]]
        row['arms'][arm] = {'metrics': met, 'Max_head': base[:10], 'C_head': final[:10],
            'stage_delta': {key: decomposition(old_metrics['Max'][key], old_metrics['C'][key],
                                             met['Max'][key], met['C'][key]) for key in METRICS},
            'transitions': trans, 'new_top1_pattern': pattern,
            'old_head_gold_covered': bool(old_metrics['Max']['Top10']),
            'head_membership_changed': set(base[:10]) != set(old_base[:10]), 'winning_gold': win,
            'new_head_gold': [{'file': p, 'old_max_rank': position(old_base, p),
                              'old_final_rank': position(old_final, p), 'new_max_rank': position(base, p),
                              'new_final_rank': position(final, p)} for p in new_head_gold],
            'stage2_rescue': stage2_rescue(base, final, gold, z, u, feat['prior']) if pattern else None}
    return row


def counted_positions(rows, predicate):
    positions = [r['position'] for r in rows if predicate(r)]
    return {'count': len(positions), 'positions': positions}


def summarize(rows):
    result = {'reports': len(rows), 'successful_reports': sum(r['status'] == 'ok' for r in rows), 'arms': {}}
    for arm in ('4B', '8B'):
        new = [r for r in rows if r['arms'][arm]['new_top1_pattern']]
        rescues = [r for r in new if r['arms'][arm]['stage2_rescue']]
        item = {'aggregate_metrics': {name: {key: statistics.fmean(
                    (r['small'] if name.startswith('0.6B') else r['arms'][arm])['metrics'][name.split('_')[1]][key]
                    for r in rows) for key in METRICS} for name in ('0.6B_Max', '0.6B_C', arm + '_Max', arm + '_C')},
                'aggregate_stage_decomposition': {key: {part: statistics.fmean(r['arms'][arm]['stage_delta'][key][part] for r in rows)
                    for part in rows[0]['arms'][arm]['stage_delta'][key]} for key in METRICS},
                'transitions': {key: {kind: counted_positions(rows, lambda r, k=key, t=kind: r['arms'][arm]['transitions'][k] == t)
                    for kind in ('gain', 'loss')} for key in ('Top1', 'Top10')},
                'head_membership_changed': sum(r['arms'][arm]['head_membership_changed'] for r in rows),
                'new_top1': {'count': len(new),
                    'patterns': {p: counted_positions(new, lambda r, p=p: r['arms'][arm]['new_top1_pattern'] == p) for p in PATTERNS},
                    'old_head_gold_missing': counted_positions(new, lambda r: not r['arms'][arm]['old_head_gold_covered']),
                    'old_head_gold_covered': counted_positions(new, lambda r: r['arms'][arm]['old_head_gold_covered']),
                    'winner_newly_entered_head': counted_positions(new, lambda r: r['arms'][arm]['winning_gold']['old_max_rank'] > 10),
                    'winner_old_Max_rank_counts': dict(sorted(Counter(r['arms'][arm]['winning_gold']['old_max_rank'] for r in new).items())),
                    'winner_new_Max_rank_counts': dict(sorted(Counter(r['arms'][arm]['winning_gold']['new_max_rank'] for r in new).items()))},
                'new_top1_stage2_rescues': {'count': len(rescues), 'positions': [r['position'] for r in rescues],
                    'ablations': {p: counted_positions(rescues, lambda r, p=p: r['arms'][arm]['stage2_rescue']['ablation_pattern'] == p) for p in ABLATIONS},
                    'margin_component_positive': {c: sum(r['arms'][arm]['stage2_rescue']['margin_components'][c] > 0 for r in rescues)
                        for c in ('0.75_delta_z', '0.25_delta_u', '4_delta_prior')},
                    'margin_component_mean': {c: statistics.fmean(r['arms'][arm]['stage2_rescue']['margin_components'][c] for r in rescues) if rescues else None
                        for c in ('0.75_delta_z', '0.25_delta_u', '4_delta_prior', 'sum')}}}
        for key in ('Top1', 'Top10'):
            t = item['transitions'][key]
            t['net'] = t['gain']['count'] - t['loss']['count']
        result['arms'][arm] = item
    return result


def report_markdown(summary):
    lines = ['# 两阶段重排的容量差异：冻结结果的描述性拆分', '',
        '对照为0.6B全量结果的raw方法。第一阶段对AB候选文件的片段打分，以最大分数z排序并选择本模型Top10；第二阶段只在该Top10内按0.75z+0.25u+4p重排。p为固定AB先验。', '',
        '下面的等式是指标差异的精确加法拆分，不是因果归因：最终差异 = Max差异 +（大模型融合增益 − 0.6B融合增益）。各模型使用各自的Max头部，不能据此将联合打分能力和候选变化完全分离。', '']
    for cohort, data in summary['cohorts'].items():
        lines += [f'## {cohort}（{data["reports"]}条）', '', '| 模型 | 指标 | Max差异 | 大模型融合增益 | 0.6B融合增益 | 融合增益之差 | 最终差异 |', '|---|---|---:|---:|---:|---:|---:|']
        for arm, d in data['arms'].items():
            for metric in ('MAP@10', 'MRR@10', 'Top1'):
                x = d['aggregate_stage_decomposition'][metric]
                lines.append(f'| {arm} | {metric} | {100*x["stage1_Max_delta"]:+.3f} | {100*x["large_refinement_gain"]:+.3f} | {100*x["small_refinement_gain"]:+.3f} | {100*x["stage2_gain_difference"]:+.3f} | {100*x["final_delta"]:+.3f} |')
        lines += ['', '表中差异均为百分点。', '', '| 模型 | Top10新增/丢失 | Top1新增/丢失 | 新Top1中旧Top10无gold | 大模型Max已Top1正确 | 大模型融合救回 |', '|---|---:|---:|---:|---:|---:|']
        for arm, d in data['arms'].items():
            t, n = d['transitions'], d['new_top1']
            rescues = d['new_top1_stage2_rescues']['count']
            lines.append(f'| {arm} | {t["Top10"]["gain"]["count"]}/{t["Top10"]["loss"]["count"]} | {t["Top1"]["gain"]["count"]}/{t["Top1"]["loss"]["count"]} | {n["old_head_gold_missing"]["count"]} | {n["count"]-rescues} | {rescues} |')
        lines += ['', '| 模型 | 旧Max错/新Max错 | 旧Max错/新Max对 | 旧Max对/新Max错 | 旧Max对/新Max对 |', '|---|---:|---:|---:|---:|']
        for arm, d in data['arms'].items():
            counts = ' | '.join(str(d['new_top1']['patterns'][p]['count']) for p in PATTERNS)
            lines.append(f'| {arm} | {counts} |')
        lines += ['', '以上四类只包含0.6B最终Top1错误、大模型最终Top1正确的报告。判断Max是否正确使用任一gold，不能用最终获胜gold自身的Max排名替代。', '',
                  '| 模型 | u和p各自单独保留均成功 | 仅保留u成功 | 仅保留p成功 | 两项都保留才成功 |', '|---|---:|---:|---:|---:|']
        for arm, d in data['arms'].items():
            counts = ' | '.join(str(d['new_top1_stage2_rescues']['ablations'][p]['count']) for p in ABLATIONS)
            lines.append(f'| {arm} | {counts} |')
        lines += ['', '消融仅针对“新Top1且大模型Max错误、融合后正确”的子集；固定该大模型Max Top10及已有分数，分别去掉0.25u或4p，0.75z保持。成功以消融后首位是否任一gold判断。它是事后诊断，不是新训练、调参或独立评测。', '']
    lines += ['## 验证与解释范围', '',
              '逐条重算全部指标、4B/8B的Max及融合排序、0.6B的raw融合排序；验证相同报告/标签/AB候选顺序、0.6B头部先验与大模型先验一致，并检查全部模型融合前后Top10成员及尾部顺序不变。0.6B的Max顺序采用冻结全量结果，本文未从全部原始片段分数重新计算它。', '',
              '新增Top10来自第一阶段入选集合改变。新Top1既可能来自第一阶段把正确文件排到首位，也可能来自第二阶段相对分差的翻转。不同模型绝对logit分数不作校准置信度比较；正确文件无需绝对分数提高，错误竞争文件分数下降也能改善排名。0.6B历史缓存/增量打分与大模型运行的批处理来源不同；本报告是既有全量结果的比较。', '',
              '全部2294条保留共同失败的1条并按零分计入；remaining1794为预先划分的剩余报告，不另行筛选成功样本。原始位置列表、各文件排名、分差分量与消融首位详见summary.json和per_report.json。', '']
    return '\n'.join(lines)


def write_csv(path, rows):
    fields = ['position', 'partition', 'repository', 'issue_id', 'arm', 'Top1_transition', 'Top10_transition',
              'new_top1_pattern', 'old_head_gold_covered', 'winning_gold', 'old_max_rank', 'old_final_rank',
              'new_max_rank', 'new_final_rank', 'stage2_rescue', 'ablation_pattern']
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for arm, data in row['arms'].items():
                winner = data['winning_gold'] or {}
                rescue = data['stage2_rescue'] or {}
                writer.writerow({**{k: row[k] for k in fields[:4]}, 'arm': arm,
                    'Top1_transition': data['transitions']['Top1'], 'Top10_transition': data['transitions']['Top10'],
                    'new_top1_pattern': data['new_top1_pattern'], 'old_head_gold_covered': data['old_head_gold_covered'],
                    'winning_gold': winner.get('file'), **{k: winner.get(k) for k in fields[10:14]},
                    'stage2_rescue': bool(rescue), 'ablation_pattern': rescue.get('ablation_pattern')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, default=FULL)
    parser.add_argument('--small', type=Path, default=SMALL)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.full / 'stage_gains_20261203'
    small_rows = read(args.small)
    require(len(small_rows) == 2294 and {r['position'] for r in small_rows} == set(range(1, 2295)), 'Expected full2294')
    rows, input_hashes = [], {}
    for small in small_rows:
        pos = small['position']
        paths = {'input': args.full / f'inputs/{pos:04d}.json', 'feature': args.full / f'features/{pos:04d}.json',
                 **{arm: args.full / f'arms/{arm}/cases/{pos:04d}.json' for arm in ('4B', '8B')}}
        data = {k: read(path) for k, path in paths.items()}
        rows.append(analyze_one(small, data['input'], data['feature'], {arm: data[arm] for arm in ('4B', '8B')}))
        input_hashes[str(pos)] = {k: sha(path) for k, path in paths.items()}
        for arm in ('4B', '8B'):
            require(data[arm]['input_sha256'] == input_hashes[str(pos)]['input'], 'Input hash mismatch')
            require(data[arm]['feature_sha256'] == input_hashes[str(pos)]['feature'], 'Feature hash mismatch')
        if pos % 500 == 0:
            print(f'Audited {pos}/2294', flush=True)
    require(Counter(r['partition'] for r in rows) == {'development500': 500, 'remaining1794': 1794}, 'Partition mismatch')
    require([r['position'] for r in rows if r['status'] != 'ok'] == [1274], 'Unexpected failed reports')
    summary = {'analysis': 'Frozen own-head descriptive stage accounting', 'small_reference': str(args.small.resolve()),
        'formula': 'final_delta = (large_Max-small_Max) + ((large_C-large_Max)-(small_C-small_Max))',
        'cohorts': {name: summarize(subset) for name, subset in {
            'all2294': rows, 'remaining1794': [r for r in rows if r['partition'] == 'remaining1794']}.items()}}
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'summary.json', summary)
    save(output / 'per_report.json', rows)
    write_csv(output / 'transitions.csv', rows)
    (output / 'report.md').write_text(report_markdown(summary))
    verification = {'passed': True, 'reports': len(rows), 'failed_positions': [1274],
        'models_checked': ['0.6B_raw', '4B', '8B'], 'head_set_changes_Max_to_C': dict.fromkeys(('0.6B', '4B', '8B'), 0),
        'tail_changes_Max_to_C': dict.fromkeys(('0.6B', '4B', '8B'), 0),
        'large_Max_rankings_recomputed': 4588, 'all_C_rankings_recomputed': 6882,
        'small_Max_source': 'Frozen full2294 Max rankings; not rederived from all chunk scores by this script',
        'same_report_gold_AB_inventory': True, 'small_head_prior_matches_large': True,
        'small_source_sha256': sha(args.small), 'script_sha256': sha(Path(__file__)),
        'max_additive_identity_error': max(abs(d['identity_residual']) for r in rows for a in r['arms'].values() for d in a['stage_delta'].values()),
        'source_sha256': input_hashes,
        'output_sha256': {name: sha(output / name) for name in ('summary.json', 'per_report.json', 'transitions.csv', 'report.md')}}
    save(output / 'verification.json', verification)
    print(json.dumps({k: {arm: {'Top1': d['transitions']['Top1']['net'], 'Top10': d['transitions']['Top10']['net'],
                              'new_top1': d['new_top1']['count'], 'stage2_rescues': d['new_top1_stage2_rescues']['count']}
                          for arm, d in cohort['arms'].items()} for k, cohort in summary['cohorts'].items()}, indent=2))


if __name__ == '__main__':
    main()
