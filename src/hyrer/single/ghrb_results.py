"""Independent CPU replay of the additional GHRB same-pool comparisons."""
from time import time

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .cohort import Cohort, mean
from .common import WORK, check, receipt, reports, save
from .ghrb_queue import PLAN, GROUP, JAVA, EXTRA, CONFIG, preflight
from .ghrb_verify import METHODS, verify, file_hashes
from .infer import MAIN
from .paired import TestBank
from .public import csv_rows
from .replay import build
from .resources import GIB, summary_seconds
from .status import refresh
from .tables import Book


CACHE = WORK/GROUP


def resource_rows(data):
    runs, timings, summary = [], [], []
    expected = read_json(WORK/'audit/S3-ghrb.json')['counts']
    registry = {}
    for row in csv_rows('audit/model-files.csv'):
        registry.setdefault(row['model'], {})[row['file']] = row['sha256']
    for name in (EXTRA[0], EXTRA[1], MAIN, EXTRA[2]):
        folder = JAVA/name
        protocol = read_json(folder/'protocol.json')
        done = read_json(folder/'complete.json')
        identity = protocol['model_identity']
        base = 'Qwen3-Reranker-' + ('4B' if name == '4B' else '0.6B')
        check(identity['files_sha256'] == registry[base] and identity['dtype'] == 'torch.bfloat16'
              and protocol['config']['batch_size'] == 8 and protocol['config']['joint_batch_size'] == 4
              and done['files'] == expected['candidates'] and done['chunks'] == expected['evidence']
              and done['empty'] == expected['empty'] == 0, name)
        adapted = name.startswith(('E1-', 'E5-'))
        label = 'Full' if name == MAIN else name
        runs.append(dict(method=label, model=name, transfer='原评测' if name == MAIN else '补跑',
                         seed=20261203 if adapted else None, epoch=3 if adapted else None,
                         success=done['success'], failed=done['failed'], files=done['files'],
                         chunks=done['chunks'], started_utc=done['started_utc'], ended_utc=done['ended_utc'],
                         seconds=done['seconds'], setup_s=done['preparation_seconds'],
                         hardware=done['hardware']['info'], device=done['hardware']['device'],
                         torch=identity['torch'], transformers=identity['transformers'],
                         start_code=done['start_code'], end_code=done['code'], base_model=base,
                         adapter_sha256=protocol['adapter_sha256'], config_sha256=done['config_sha256'],
                         lock_sha256=protocol['lock_sha256'], cohort_sha256=protocol['cohort_sha256'],
                         protocol_sha256=done['protocol_sha256'], receipt_sha256=sha256_file(folder/'complete.json'),
                         prediction_dir=str(folder.relative_to(ROOT)),
                         command=f"CUDA_VISIBLE_DEVICES={done['hardware']['device']} python -m hyrer.single.infer S3 ghrb {name}",
                         log=f'artifacts/logs/eval-S3-ghrb-{name}.log'))
        group = []
        for ref, record in zip(data.refs, data.records['S3'], strict=True):
            group.append(dict(position=ref['position'], dataset_row=ref['dataset_row'],
                              method=label, **record['times'][name]))
        timings.extend(group)
        stages = {key: mean([t[key] for t in group]) for key in ('max', 'joint', 'scoring')}
        summary.append(dict(method=label, success=done['success'], failed=done['failed'],
                            max_mean=stages['max'], joint_mean=stages['joint'], score_mean=stages['scoring'],
                            **summary_seconds([t['total'] for t in group]),
                            allocated_GiB=done['peak_allocated']/GIB, reserved_GiB=done['peak_reserved']/GIB))
    return runs, timings, summary


def rankings(data):
    for i, row in enumerate(data.refs):
        paths = data.cases['A'][i]['ranking']
        positions = {p: k for k, p in enumerate(paths, 1)}
        yield dict(position=row['position'], dataset_row=row['dataset_row'], repository=row['repository'],
                   issue_id=row['issue_id'], before_fix_sha=row['before_fix_sha'],
                   input_sha256=data.records['S3'][i]['input_sha256'], A=paths,
                   **{name:[positions[p] for p in data.cases[name][i]['ranking']] for name in METHODS[1:]})


def analyze():
    started = time()
    preflight()
    refs = reports('ghrb')
    original = read_json(ROOT/'data/splits/ghrb.json')['samples']
    for row, frozen in zip(refs, original, strict=True):
        check(all(row[k] == v for k, v in frozen.items()), row['dataset_row'])
    records = build('S3', 'ghrb', workers=2, stage=GROUP)
    data = Cohort('ghrb', refs, {'S3': records}, include_external=False)
    check(len(set(data.repos)) == 16 and data.n == 134, 'Java report membership changed')
    bank = TestBank(data.repos, root=CACHE/'tests')
    stats = bank.family(PLAN['family'], PLAN['contrasts'], data.ap)
    runs, timings, costs = resource_rows(data)
    book = Book(GROUP, 'GHRB 补充实验　通用模型与同种子 E1、E5', (
        '全部 16 个 Java 项目，134 条报告。A 和 Full 沿用原 S3 检索和已冻结的 E5-20261203 第 3 轮预测。'
        '通用 0.6B、E1-20261203 第 3 轮和通用 4B 分别在同样的候选和片段上推理。'
        '各模型用自己的 Max 前十计算 Joint，统一按 0.75z + 0.25u + 4p 调序。未在 GHRB 上调参。'),
        root=ROOT/'results')
    book.add('ranking', '同候选定位准确率', [
        dict(data.summary(name), top1_count=int(data.metrics[name]['Top1'].sum())) for name in METHODS],
        note='Top-50 和 Recall@50 逐报告保持不变。保留没有修复文件入选的报告，以及缺失和范围外的标签。')
    book.stats('paired', '补充比较的 AP@10 配对检验', stats,
               note='这五项组成独立补充检验族。原始 Full 对 A 的检验保留在'
                    '[主实验](../blranker/rq4/paired-transfer.csv)，不并入本族。')
    book.add('first', '首位命中的变化', [
        dict(left=l, right=r, **data.first_changes(l, r)) for l, r in PLAN['contrasts']],
        note='新增、丢失均为左项相对右项的报告数。多文件报告按任一修复文件命中计算。')
    book.add('cost', '缓存候选后的重排耗时与显存', costs, note=(
        '均值、中位数和 P95 是从候选输入到最终排名的秒数，包含 Max、Joint、融合和同步。'
        '评分只计 Max 与 Joint。预热同序 3 条，BF16，批次为 8 块与 4 个文件。'
        '各次计时在共享服务器的不同时段进行，未计查询编码和检索。设备及起止时间见运行记录。'))
    book.file('cases', '逐报告命中位置、指标与输入指纹', (r for r in data.rows() if r['method'] in METHODS))
    book.file('file-rankings', '完整排名。A 列列出路径，其余方法按顺序列出路径在 A 中的序号，从 1 开始', rankings(data))
    book.file('timings', '逐报告计时（秒）与峰值显存（字节）', timings)
    book.file('runs', '命令、日志、权重、代码、原始评分位置与硬件', runs)
    book.finish()
    save(book.path/'manifest.json', dict(plan=sha256_file(CONFIG), sha256=file_hashes()))
    verify()
    save(CACHE/'complete.json', receipt(started, reports=data.n, success=len(EXTRA), failed=0,
         manifest=sha256_file(book.path/'manifest.json'), tests=sorted(bank.used),
         predictions=read_json(WORK/'verified'/GROUP/'complete.json')['sources']))
    refresh()


if __name__ == '__main__':
    analyze()
