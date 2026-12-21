"""Check the training ledger and summarize measured offline/online costs."""
import math
import random

import numpy as np
from safetensors.torch import load_file
import torch

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.statistics import inference, time_ratio_interval
from .common import CFG, EXP, WORK, RUN, SPLITS, check, reports
from .comparisons import external_tables, history, projects
from .fit import MODELS, verify_fit
from .infer import ARMS, CAPACITY, MAIN, PRED
from .paired import OPTIONS, FAMILIES
from .replay import STAGES
from .supervision import BASE, TRAIN
from .tables import Book

GIB = 2**30
MIB = 2**20


def training_keys():
    frozen = read_json(BASE/'protocol.json')
    valid = set(frozen['eligible'])
    rows = reports('train')
    keys = [f"{r['repository']}#{r['issue_id']}@{r['before_fix_sha']}" for r in rows
            if r['dataset_row'] in valid]
    check(len(keys) == len(set(keys)) == frozen['eligible_reports'], 'Training groups')
    return keys


def epoch_check(name, epoch, keys):
    dest = MODELS/name/f'epoch{epoch}'
    protocol = read_json(dest.parent/'protocol.json')
    frozen = read_json(BASE/'protocol.json')
    model = read_json(dest.parent/'model.json')
    train = read_json(dest/'training.json')
    weights = read_json(dest/'adapter_config.json')
    scores = read_json(dest/'losses.json.gz')
    arm, seed = name.split('-')
    order = keys.copy()
    random.Random(int(seed) + 1000003*epoch).shuffle(order)
    values = scores['losses']
    check(scores['report_order'] == order and len(values) == train['reports'] == len(keys)
          and all(math.isfinite(x) and x >= 0 for x in values)
          and sum(values)/len(values) == train['mean_loss'], dest)
    check(protocol['base_plan_sha256'] == sha256_file(BASE/'base/complete.json') ==
          frozen['base_sha256'] and protocol['eligible_reports'] == len(keys)
          and protocol['pair_count'] == frozen['pair_count'] == train['pairs']
          and protocol['seed'] == train['seed'] == int(seed)
          and protocol['objective'] == train['objective'] == EXP['objectives'][arm]
          and protocol['arm'] == arm and protocol['pair_seed'] == 20261203
          and protocol['epochs'] == 3 and protocol['learning_rate'] == 5e-5
          and protocol['eta'] == (.125 if arm == 'E5' else 0.)
          and protocol['scale'] == train['scale'] == (None if arm == 'E1' else frozen['scale'])
          and protocol['teacher'] == (None if arm == 'E1' else EXP['teacher'])
          and protocol.get('supervision_sha256') == (None if arm == 'E1' else sha256_file(BASE/'protocol.json'))
          and protocol['mode'] == 'single_route' and protocol['retrieval_backend'] == 'local_exact_cosine',
          'Protocol mismatch: '+name)
    for key in ('gradient_checkpointing','gradient_clip','weight_decay','accumulate_reports','microbatch_tokens'):
        check(protocol[key] == TRAIN[key], key)
    file = dest/'adapter.safetensors'
    check(weights['adapter_sha256'] == sha256_file(file) and weights['rank'] == protocol['rank'] == 8
          and weights['alpha'] == protocol['alpha'] == 16 and weights['base_files_sha256'] ==
          model['files_sha256'] and weights['instruction'] == CFG['reranking']['instruction']
          and weights['protocol_sha256'] == sha256_file(dest.parent/'protocol.json'), dest)
    state = load_file(str(file), device='cpu')
    expected = {target+'.lora_'+letter for target in weights['targets'] for letter in ('a','b')}
    check(expected == state.keys() and state and all(t.endswith(('.q_proj','.v_proj'))
          for t in weights['targets']), 'Invalid LoRA targets')
    for key, tensor in state.items():
        check(tensor.ndim == 2 and tensor.shape[0 if key.endswith('lora_a') else 1] == 8
              and tensor.dtype == torch.float32 and torch.isfinite(tensor).all().item()
              and torch.count_nonzero(tensor).item() > 0, (name, epoch, key))
    return dict(arm=arm, seed=int(seed), epoch=epoch, reports=len(keys), pairs=train['pairs'],
                mean_loss=train['mean_loss'], sigma=train['scale'], parameters=sum(t.numel() for t in state.values()),
                adapter_MiB=file.stat().st_size/MIB, path=str(file.relative_to(ROOT)),
                sha256=weights['adapter_sha256'], losses_sha256=sha256_file(dest/'losses.json.gz'))


def training():
    keys = training_keys()
    rows, checkpoints = [], []
    for name in ARMS:
        done = verify_fit(name)
        protocol = read_json(MODELS/name/'protocol.json')
        previous = 0.
        for epoch, record in enumerate(done['epochs'],1):
            verified = epoch_check(name, epoch, keys)
            duration = record['cumulative_seconds'] - previous
            check(duration > 0 and verified['sha256'] == record['sha256'] and
                  done['success'] == len(keys) and not done['failed'], name)
            checkpoints.append(dict(verified, epoch_s=duration, cumulative_s=record['cumulative_seconds'],
                                    peak_GiB=record['peak_allocated']/GIB))
            previous = record['cumulative_seconds']
        rows.append(dict(model=name, device=done['hardware']['device'], reports=len(keys),
                         pairs=protocol['pair_count'], failed=done['failed'], epochs=protocol['epochs'],
                         seconds=done['seconds']+done['resumed_seconds'],
                         minutes=(done['seconds']+done['resumed_seconds'])/60,
                         allocated_GiB=done['peak_allocated']/GIB, reserved_GiB=done['peak_reserved']/GIB,
                         adapter_MiB=checkpoints[-1]['adapter_MiB'], start_code=done['start_code'],
                         protocol_sha256=done['protocol_sha256'], epoch3=checkpoints[-1]['path'],
                         log=f'artifacts/logs/fit-{name}.log'))
    check(len(checkpoints) == len({r['sha256'] for r in checkpoints}) == 18, 'LoRA checkpoint grid')
    return rows, checkpoints


def index_costs():
    result = []
    for mode in EXP['prefix_modes']:
        for split in SPLITS if mode == 'S3' else ('test',):
            c = read_json(WORK/'chunks'/f'{split}.json')
            v = read_json(WORK/'vectors'/mode/split/'complete.json')
            r = read_json(WORK/'retrieval'/mode/split/'complete.json')
            fresh = v['origins'].get('fresh', 0)
            shard_s = sum(x['seconds'] for x in v['shards'])
            result.append(dict(mode=mode, split=split, n=r['success'], failed=r['failed'],
                               new_files=c['success'] if mode == 'S3' else 0,
                               new_chunks=c['chunks'] if mode == 'S3' else 0,
                               chunk_s=c['seconds'] if mode == 'S3' else 0., cached=v['success']-fresh,
                               encoded=fresh, shard_s=shard_s, vector_wall_s=v['seconds'],
                               query_s=v['query_seconds'], retrieval_s=r['seconds'],
                               allocated_GiB=v['peak_allocated']/GIB, reserved_GiB=v['peak_reserved']/GIB))
    return result


def scoring_costs():
    out = []
    for role in ('base','teacher'):
        summary = read_json(BASE/role/'complete.json')
        c = summary['counts']
        out.append(dict(model=role, n=summary['success'], scored=c['scored_reports'], failed=summary['failed'],
                        files=c['files'], chunks=c['chunks'], pairs=c['pairs'], scoring_s=summary['scoring_seconds'],
                        seconds=summary['seconds'], allocated_GiB=summary['peak_allocated']/GIB,
                        reserved_GiB=summary['peak_reserved']/GIB))
    return out


def summary_seconds(x):
    return dict(mean_s=float(np.mean(x)), median_s=float(np.median(x)), p95_s=float(np.quantile(x, .95)))


def online(book, data):
    stages, total, times = [], [], {}
    per_case = []
    gpu = None
    for name in CAPACITY:
        key = 'Full' if name == MAIN else name
        summary = read_json(PRED/'S3/test'/name/'complete.json')
        gpu = gpu or summary['hardware']
        check(gpu == summary['hardware'], 'Hardware comparison')
        raw = [r['times'][name] for r in data.records['S3']]
        times[key] = {k:np.array([row[k] for row in raw]) for k in raw[0]}
        for i, row in enumerate(raw):
            ref = data.refs[i]
            per_case.append(dict(position=ref['position'], dataset_row=ref['dataset_row'], method=key,
                                 status=data.cases[key][i]['status'], **row))
        for stage in (*STAGES, 'scoring', 'other'):
            stages.append(dict(method=key, stage=stage, n=data.n, **summary_seconds(times[key][stage])))
        accuracy = data.summary(key)
        total.append(dict(method=key, success=summary['success'], failed=summary['failed'],
                          **{m:accuracy[m] for m in ('MAP@10','MRR@10','Top1','Top5','Top10','Recall@10')},
                          **summary_seconds(times[key]['total']), scoring_s=float(np.mean(times[key]['scoring'])),
                          allocated_GiB=summary['peak_allocated']/GIB, reserved_GiB=summary['peak_reserved']/GIB,
                          resident_GiB=summary['resident_bytes']/GIB, warm_and_setup_s=summary['preparation_seconds'],
                          device=gpu['info'].split(',')[0]))
    book.add('capacity', '同卡准确率与端到端成本', total, columns=list(total[0])[:-3],
             note='向量索引预先就绪。各行从重新编码报告计时，预热同序 3 条，随后测完整测试集。'
                  'Max 每批 8 块，Joint 每批 4 个文件，BF16。scoring_s 仅为 Max 加 Joint 的均值。'
                  '峰值为 PyTorch allocated，包含驻留的查询编码器。设备 '+gpu['info']+'。')
    book.add('stages', '在线各阶段时延', stages,
             note='retrieval 含精确余弦、文件聚合、取块和先验。scoring 与 Max、Joint 重叠，'
                  'other 为校验、组装及同步等剩余开销。总时长直接实测，不能把各项 P95 相加。')
    book.file('timings', '逐报告请求耗时（秒）与显存（字节）', per_case)
    extra = times['Full']['total'] - times['A']['total']
    interval = inference(extra, data.repos, **OPTIONS)['ci95_project_stratified_bootstrap']
    book.add('latency', '主模型相对单独计时的 A 增加的延迟',
             [dict(method='Full−A', n=data.n, **summary_seconds(extra), low_s=interval[0], high_s=interval[1])],
             note='先对齐报告再逐例相减。区间对平均差按项目分层配对自助抽样 20,000 次。')
    ratios = []
    for other in EXP['capacity']:
        x, y = times['Full'], times[other]
        lo, hi = time_ratio_interval(x['scoring'], y['scoring'], data.repos, **OPTIONS)
        ratios.append(dict(method='Full', reference=other, n=data.n,
                           scoring_ratio=x['scoring'].mean()/y['scoring'].mean(),
                           low_ratio=lo, high_ratio=hi, total_ratio=x['total'].mean()/y['total'].mean(),
                           allocated_ratio=x['allocated'].max()/y['allocated'].max(),
                           reserved_ratio=x['reserved'].max()/y['reserved'].max(),
                           delta_pp=100*np.mean(data.ap['Full']-data.ap[other])))
    book.add('ratios', '主模型与原始模型的成本比', ratios,
             note='分子均为 Full。评分与端到端比用均值之比，显存比用峰值之比。区间为评分均值比的'
                  '配对分层自助法 95% 区间。精度差以 MAP@10 百分点计，显著性检验见 RQ2。')


def offline(book):
    inventory = read_json(WORK/'inventory/complete.json')
    book.add('index', '离线索引与批量候选生成', index_costs(),
             note=f"另有清单核验 {inventory['seconds']:.2f} 秒。各项为实际作业时间，跨阶段可能并行。"
                  '物理文件版本和块只在首次出现时计数。vector_wall_s 包含收集、去重、模型加载、'
                  '分片写入和查询编码。shard_s 含缓存读取或新编码，query_s 为查询编码子项。'
                  'S3 重用已有向量，此表不估算冷启动全量编码成本。S0 与 S1 共用已保存的查询。')
    book.add('supervision', '基础模型与唯一 4B 教师的离线监督成本', scoring_costs(),
             note='scored 是实际送入模型的报告数。scoring_s 为逐报告计时之和，seconds 含加载和写盘。')
    rows, checkpoints = training()
    book.add('training', '六次 LoRA 训练', rows, columns=list(rows[0])[:-4],
             note='每次均为 3 轮。训练时间包括加载模型和本次监督、优化、保存，不含队列等待。'
                  '适配器大小仅计该轮 safetensors。完整 CSV 含提交、日志、配置指纹和第 3 轮路径。')
    book.add('checkpoints', '各轮适配器与损失记录', checkpoints,
             columns=['arm','seed','epoch','reports','pairs','mean_loss','epoch_s','adapter_MiB'],
             note='第 1 轮时长含初始化。不同目标的损失数值不可直接比较。完整 CSV 含 18 份权重路径与 SHA-256。')


def java_tables(book, java):
    check(len(set(java.repos)) == 16, 'Java projects')
    book.add('transfer', 'GHRB 同候选零样本重排', [java.summary(k) for k in ('A', 'Full')])
    book.stats('paired-transfer', 'GHRB 同候选配对增益',
               java.bank.family('rq4_transfer', FAMILIES['rq4_transfer'], java.ap))
    external_tables(book, java)
    history(book, java)


def rq4(swe, java):
    book = Book('rq4', 'RQ4　项目差异、Java 零样本迁移与计算开销',
                'SWE 为同项目不同问题的划分。GHRB 为 16 个 Java 仓库的 134 条报告，'
                '直接使用冻结的 SWE 权重、同一融合公式与 test_role，未用 Java 调参。')
    projects(book, swe)
    java_tables(book, java)
    online(book, swe)
    offline(book)
    book.finish()
    return book
