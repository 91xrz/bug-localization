"""Export identities and supervision details without scoring any held-out rankings."""
from collections import Counter, defaultdict
from importlib.metadata import version, PackageNotFoundError
import platform

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import digest
from .audit import AUDIT
from .cohort import fields
from .common import CFG, WORK, SPLITS, EXP, SIZES, check, reports
from .components import supervision_rows
from .external import csv_rows
from .resources import scoring_costs
from .provenance import jobs
from .supervision import BASE, data_path
from .tables import Book, OUTPUT, csv_file


def retrieval_checks(mode, split):
    proof = WORK/'retrieval'/mode/split/'complete.json'
    row = read_json(AUDIT/f'{mode}-{split}.json')
    check(sha256_file(proof) == row['cohort_sha256'] and row['config_sha256'] == digest(CFG)
          and row['success'] == SIZES[split] and row['failed'] == 0
          and row['max_abs_cosine_error'] < 1e-12 and (row['mode'],row['split']) == (mode,split), proof)
    return dict(mode=mode, split=split, success=row['success'], failed=row['failed'],
                **row['counts'], max_abs_error=row['max_abs_cosine_error'],
                cohort_sha256=row['cohort_sha256'])


def ids():
    for split in SPLITS:
        for row in reports(split):
            yield dict(split=split, **fields(row), original_gold=row['gold'])


def supervision_data():
    audit = read_json(AUDIT/'supervision.json')
    check(audit['protocol_sha256'] == sha256_file(BASE/'protocol.json') and
          audit['config_sha256'] == digest(CFG) and audit['success'] == 600, 'Missing supervision audit')
    protocol = read_json(BASE/'protocol.json')
    check(sha256_file(BASE/'pairs.json.gz') == protocol['pairs_sha256'], 'Pair file changed')
    by_row = defaultdict(list)
    for pair in read_json(BASE/'pairs.json.gz'):
        by_row[pair['dataset_row']].append(pair)
    cases, pairs = [], []
    for row in reports('train'):
        base = read_json(data_path('base', row))
        teacher = read_json(data_path('teacher', row))
        plan = base['plan']
        selected = by_row[row['dataset_row']]
        check(len(selected) == len(plan['pairs']) and base['input_sha256'] == teacher['input_sha256'],
              row['dataset_row'])
        signs = Counter()
        for p in selected:
            pos, neg = p['left'], p['right']
            diff = p['teacher_margin']
            signs['positive' if diff > 0 else 'negative' if diff < 0 else 'zero'] += 1
            pairs.append(dict(position=row['position'], **p,
                              base_pos=base['scores'][pos], base_neg=base['scores'][neg],
                              teacher_pos=teacher['scores'][pos], teacher_neg=teacher['scores'][neg]))
        cases.append(dict(position=row['position'], dataset_row=row['dataset_row'],
                          repository=row['repository'], issue_id=row['issue_id'],
                          input_sha256=base['input_sha256'], reason=plan['reason'],
                          positives=plan['positives'], negatives=plan['negatives'],
                          pairs=len(selected), positive=signs['positive'], negative=signs['negative'],
                          zero=signs['zero'], teacher_files=len(teacher['order']),
                          teacher_chunks=len(teacher['chunks']),
                          base_s=base['seconds'], teacher_s=teacher['seconds']))
    check(len(pairs) == audit['pairs'] and sum(bool(r['pairs']) for r in cases) == audit['eligible'],
          'Incomplete supervision ledger')
    return cases, pairs


def environment():
    yield dict(package='python', version=platform.python_version())
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if '==' not in line or line.startswith('#'):
            continue
        name = line.split('==',1)[0]
        try:
            value = version(name)
        except PackageNotFoundError:
            value = 'not installed in experiment environment'
        yield dict(package=name, version=value)


def audit_tables(all_modes=False):
    book = Book('audit', '数据、分块与训练监督审计',
                '所有计数均来自当前单路实验。文件与块按快照报告计次，不同报告可共用一个物理文件版本。')
    rows = csv_rows(OUTPUT/'audit/filtering.csv')
    for row in rows:
        row.update({k:int(v) for k,v in row.items() if k != 'split'})
    book.add('filtering', '文件范围与标签可达性', rows,
             note='files 为合格文件，excluded 为被 test_role 排除的文件。missing 在修复前快照中不存在，'
                  'other 是其他范围限制，filtered 是被测试规则排除的标签。affected 指受测试规则影响的报告，'
                  'unreachable 指最终没有可达标签，lost_last 指因测试规则失去最后一个标签。'
                  'Java 缺失路径另核对上游压缩包。所有原始标签保留在分母中。')
    book.lines.extend(['[逐报告可达性](filtering-reports.csv)', ''])
    book.file('identities', '报告、原始标签、查询与快照标识', ids())
    checks = [retrieval_checks('S3', split) for split in SPLITS]
    if all_modes:
        checks.extend(retrieval_checks(m, 'test') for m in EXP['prefix_modes'] if m != 'S3')
    book.add('retrieval', '逐块相似度及候选检查', checks, columns=list(checks[0])[:-1],
             note='独立检查物理区间、向量分片、所有余弦值、三种完整文件顺序、候选、前三块和先验。'
                  'short 指不足 50 个文件的报告数。max_abs_error 为采用不同求和顺序的余弦绝对偏差上界。')
    book.add('supervision', '标签采样和教师差值', supervision_rows(),
             note='high、boundary、coverage、fill 为高分、截断边界、覆盖与不足补齐的文件对数。'
                  'E1 的监督输入不含教师得分，E3 和 E5 共享同一份教师记录。')
    book.add('scoring', '共享监督耗时', scoring_costs(),
             note='n 包括没有训练对的报告。scored 仅统计有文件需要打分的报告。')
    cases, pairs = supervision_data()
    book.file('supervision-cases', '600 条训练报告的采样状态、输入指纹和评分耗时', cases)
    book.file('pairs', '全部文件对、采样来源、双方得分及分差', pairs)
    book.file('environment', '实验环境的实际依赖版本', environment())
    runs, models = jobs(all_modes)
    book.file('jobs', '任务、代码提交、命令、输入指纹、耗时、显存与日志', runs)
    book.file('model-files', '模型和分词器文件的 SHA-256', models)
    book.lines.extend(['start_code 与 end_code 分别来自启动记录和完成凭据。空白为当时没有记录的字段。'
                       '显存以字节计，GPU 型号来自实际模型身份，硬件信息可用时列出设备 UUID。'
                       '各任务可同时运行，各自的墙钟时间不能直接相加作为工作流耗时。', ''])
    book.finish()
    print('Verified and exported inventory, retrieval and supervision', len(cases),len(pairs),flush=True)


if __name__ == '__main__':
    audit_tables()
