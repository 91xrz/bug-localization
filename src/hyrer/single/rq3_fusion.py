"""Replay two fixed BLRanker fusions with the original S3 scores and repair labels."""
from statistics import fmean

from hyrer.config import ROOT, read_json
from hyrer.evaluation.protocol import FIELDS, score_ranking
from hyrer.reranking.inference import fuse_scores
from .common import CFG, check
from .infer import MAIN
from .paired import TestBank, holm
from .public import check_inputs, close, csv_rows, file_hash
from .rq3_queue import CACHE, PUBLIC
from .rq3_stats import signed_rows
from .rq3_verify import rows
from .tables import Book

WEIGHTS = {'默认': (0.25, 4.0), '开发集最高点': (0.30, 1.5)}
DATASETS = {'test': 'SWE 测试', 'ghrb': 'GHRB 全量', 'validation': 'SWE 开发'}


def replay(split, gold):
    job, = [r for r in signed_rows('results/blranker/audit/jobs.csv')
            if r['name'] == f'S3-{split}-{MAIN}']
    receipt = ROOT / job['receipt']
    check(file_hash(receipt) == job['receipt_sha256'], receipt)
    run = read_json(receipt)
    check(run['model'] == MAIN and run['success'] == len(gold) and not run['failed'], split)
    refs = (r for r in csv_rows('audit/identities.csv') if r['split'] == split)
    original = (r for r in signed_rows(f'results/blranker/cases/{split}-metrics.csv')
                if r['method'] == 'Full')
    for ref, old, checksum in zip(refs, original, run['case_sha256'], strict=True):
        pos, row = int(ref['position']), int(ref['dataset_row'])
        path = receipt.parent / 'cases' / f'{row:04d}.json.gz'
        check(file_hash(path) == checksum, path)
        saved = read_json(path)
        pred = saved['prediction']
        check(all(str(v) == ref[k] for k, v in saved['identity'].items()) and
              saved['candidate_sha256'] == old['input_sha256'] and saved['context'] == run['context']
              and pos == int(old['position']) and row == int(old['dataset_row'])
              and pred['status'] == old['status'] == 'ok' and pred['fusion'] == CFG['fusion'], path)
        result = {}
        for name, (beta, weight) in WEIGHTS.items():
            ranking = fuse_scores(pred['order'], pred['z'], pred['u'], saved['prior'],
                                  head=10, joint_weight=beta, prior_weight=weight)
            check(set(ranking[:10]) == set(pred['order'][:10]) and ranking[10:] == pred['order'][10:], path)
            values = score_ranking('ok', ranking, gold[pos])
            if name == '默认':
                check(ranking == pred['ranking'] and all(close(values[k], old[k]) for k in FIELDS), path)
            hits = [i for i, p in enumerate(ranking[:10], 1) if p in gold[pos]]
            result[name] = dict(values, hits=hits, first=ranking[0])
        yield dict(dataset=DATASETS[split], position=pos, dataset_row=row, repository=ref['repository'],
                   issue_id=ref['issue_id'], gold_count=len(gold[pos])), result


def main():
    check(MAIN == 'E5-20261203' and CFG['fusion'] == dict(head=10, joint_weight=.25, prior_weight=4.), MAIN)
    gold, _ = check_inputs()
    grid = {(float(r['beta']), float(r['prior_weight'])): r for r in rows('validation-grid')}
    summary, paired, cases = [], [], []
    for split, dataset in DATASETS.items():
        refs, results = zip(*replay(split, gold[split]), strict=True)
        for name, (beta, weight) in WEIGHTS.items():
            avg = {k: fmean(r[name][k] for r in results) for k in FIELDS}
            if split == 'validation':
                check(all(close(avg[k], grid[beta, weight][k]) for k in FIELDS), name)
            summary.append(dict(dataset=dataset, method=name, beta=beta, prior_weight=weight,
                                n=len(refs), failed=0, **avg, top1_count=sum(r[name]['Top1'] for r in results)))
        for ref, result in zip(refs, results, strict=True):
            a, b = result['默认'], result['开发集最高点']
            cases.append(dict(ref, default_AP=a['MAP@10'], candidate_AP=b['MAP@10'],
                              delta_AP=b['MAP@10']-a['MAP@10'], default_Top1=a['Top1'],
                              candidate_Top1=b['Top1'], default_first=a['first'], candidate_first=b['first'],
                              default_hits=a['hits'], candidate_hits=b['hits']))
        if split != 'validation':
            bank = TestBank([r['repository'] for r in refs], root=CACHE/'fusion-tests')
            for metric in ('MAP@10', 'Top1'):
                values = {name: [r[name][metric] for r in results] for name in WEIGHTS}
                test = bank.compare('开发集最高点', '默认', values, scope=f'{split}/{metric}')
                paired.append(dict(dataset=dataset, metric=metric, **test))
    holm(paired, 'fusion_transfer')
    book = Book('fusion', 'BLRanker 融合权重对照',
                '默认配置为 β=0.25、λ=4。β=0.30、λ=1.5 来自 [SWE 开发集网格](../validation-grid.csv) 的最高点。'
                '这是冻结后的补充分析，两个评测集均只比较这两组权重，原配置保持不变。', root=PUBLIC)
    book.add('summary', '全量结果与开发集复核', summary,
             columns=['dataset', 'method', 'n', 'MAP@10', 'MRR@10', 'Top1', 'top1_count', 'Top5', 'Top10', 'Recall@10'],
             note='固定 S3 单路检索与 E5-20261203 第 3 轮，复用原始分数。按 (1−β)z + βu + λp 重排 Max 前十，'
                  '同分沿用 Max 顺序。保留所有修复标签，三组均无失败。前十集合、Top-10 和 Recall@10 逐条不变。')
    book.add('paired', '开发集最高点相对默认配置的变化', paired,
             columns=['dataset', 'metric', 'delta_pp', 'low_pp', 'high_pp', 'wins', 'ties', 'losses', 'p_raw', 'p_holm'],
             note='差值和逐项 95% 区间以百分点计。按项目分层配对自助抽样和双侧配对随机化各 20,000 次，'
                  '种子 20261218。四项检验一起做 Holm 校正。Top1 的胜、负分别为新增和丢失的首位命中。')
    book.file('cases', '逐报告 AP@10、首位预测和前十内的修复文件名次', cases)
    book.lines.append('在 BLRanker 工作目录下用原始预测缓存复算 `PYTHONPATH=src .venv/bin/python -B -m hyrer.single.rq3_fusion`。')
    book.finish()
    print(book.path / 'table.md')


if __name__ == '__main__':
    main()
