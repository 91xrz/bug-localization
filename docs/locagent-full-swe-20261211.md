# LocAgent 7B 运行记录与测试集核验

同一 7B-CL 量化模型的 [GHRB Java 适配与 134 条结果](external-top10/locagent-ghrb.md)另行列出。[跨数据集十文件总表](external-top10/README.md)包含两套数据，以下保留原 SWE 实验范围。

[补跑结果](baseline-recovery/README.md#locagent)保留原成功的 846 条排名，补齐 448 条缺失轨迹对应的报告。完整测试集 MAP@10 从 .496333 提高到 .723609。下文记录原预算下的核验。

**2026-12-19 完成正式测试集 1,294 条核验：846 成功、448 失败、0 待处理。** [核验记录](locagent/verification.json)为 `passed`，范围明确为 `frozen_test1294`。检查原报告和标签、划分身份、已保存预测、终态及既有逐例审计凭据，独立复算逐例指标和统一 @10 成绩。未重验模型文件、源码树、图或完整轨迹，不将本次核验写成全量独立审计通过。本轮只使用 seed 42，作者 Lite274 与此处范围不同。

2026-12-14 的 HTTP 500 中断之后，12-15 已补齐最后 11 条。原运行记录为 2,294 条终态、1,488 成功、806 失败。[全量审计](../results/locagent/20261211_full_swe/run/audit.json)仍保留旧失败状态：比较器对整份逐例列表做精确相等比较，未递归应用已有的浮点容差。[补充诊断](../results/locagent/20261211_full_swe/run/score_verification_20261215.json)记录三条 AP 的浮点求和差异；其中只有 `django__django-14802` 属于正式测试集，保存值 .7305555555555556，独立值 .7305555555555555。

[测试集核验入口](../scripts/analysis/verify_locagent_test.py)保持列表顺序、身份、排名和离散值精确相等，对嵌套浮点指标使用原有 `rel_tol=1e-10, abs_tol=1e-12`。原始预测、评分、冻结实现和全量控制器状态均保留，不调用模型。核验记录保存每条测试报告的预测、终态及既有审计文件校验值。

## 正式计分

以下使用[统一协议](evaluation.md)按 @10 重算，全部原始修复标签保留，失败计零。测试集与 E5 主表使用同一份 1,294 条清单。

| 范围 | 成功 / 失败 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 测试 1,294 | 846 / 448 | .496333 | .541610 | 49.459% | 60.433% | 60.896% | 55.884% |

原始 `evaluation.json` 的 AP/MRR 未指定截断，本表从测试报告的原排名另算 @10，排名不足十个文件时保留实际长度。单例需要两条轨迹均给出有效定位才记成功，失败案例即使保留了一条有效轨迹的部分排名，正式评价仍计零。[测试指标](locagent/test1294.json) · [逐报告六项指标](locagent/test-cases.csv)。

LocAgent 的测试集描述性成绩已补入[外部方法表](external-baselines.md#本轮蒸馏测试集-1294-条)。原 P0 六法配对及稳健性分析保持原范围，本次仅核验这 1,294 条报告。

第 22 例曾暴露图中测试文件与允许输出路径的差异。修正独立审计中的候选过滤后，前 21 例审计一致，第 22 例使用已存两条轨迹补交。见[版本迁移](../results/locagent/20261211_full_swe/maintenance/20261211-test-file-audit/transition.json)及[恢复前 22 例复核](../results/locagent/20261211_full_swe/maintenance/20261211-test-file-audit/audit_partial_after.json)。恢复时先检查服务与原始运行身份，再使用原控制器。

## 数据和协议

| 项目 | 固定设置 |
| --- | --- |
| 全量清单 | `configs/experiments/selections/swe_full2294_20261118.json`，SHA256 `59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539` |
| 报告 | 本地`Partha117/swe_bench_formatted`全部2294行、原顺序，逐字复制`body`，不拼接PR标题 |
| 源码 | 2174个已有修复前快照，每例重新校验清单及实际全部文件哈希 |
| 标签 | 同项目其他SWE2294基线的`updated_files`；存独立gold文件，不进入模型或工具输入 |
| 模型 | 作者`czlll/Qwen2.5-Coder-7B-CL`，revision `28e5a47fc0436a8bd18999262eea7e0464341c23` |
| 量化文件 | Q4_K_M，SHA256 `dfd775b59f90314af78499db0f18e895cdd4a165e473364e8d8148e158fee687` |
| 推理 | 32768上下文，单并发，temperature1.0、top_p0.8、repeat_penalty1.05，每次最多2048输出token |
| 轨迹 | 每例2条，每条最多20次请求；原始工具和提示词，倒数排名融合；两条都产生有效定位才记成功 |
| 随机性 | seed42，按sample/step派生种子，PYTHONHASHSEED=0；不跨问题使用前一问题的历史 |
| 故障 | 上下文、输出预算和未正常结束计模型失败；HTTP、源码、索引、写盘或审计错误停止并保留pending |

本地没有独立的官方全量原始SWE记录，因此这里准确称为formatted body-only协议，不冒称官方`problem_statement`逐字原文。该批数据含历史开发样本，不称为新的盲测集。

共3802个标签文件，其中39条报告的50个目标文件未出现在修复前快照清单中。它们仍保留在标签与分母中，不因不可定位而剔除。沿用作者完整Python图和检索自身的过滤策略；它与其他方法的候选池实现未必完全一致，跨方法比较时需注明。文件级输出不补齐Top10，也不把无排序集合当成排名。

这仍是使用作者权重的本地量化适配，区别于作者BF16、131072上下文的原论文配置。源码、工具说明、提示词、解析和倒数排名融合均沿用[已验收冒烟版本](../configs/experiments/locagent_7b_smoke.json)，旧冒烟代码与产物不修改。

## GPU与长任务恢复

专属服务在GPU1加载29/29层，F16 KV，flash关闭，graph splits=2；真实接口已返回文本。初始化占约6632MiB，加载后GPU1剩约5440MiB。其他实验的服务未停止或修改。证据见[服务清单](../results/locagent/setup-20261211-full/server_manifest.json)和[GPU核验](../results/locagent/setup-20261211-full/gpu_verification.json)。

全量入口为独立模块：逐例fork隔离作者图和检索缓存，每20秒写进度。每例完成后先独立审核完整请求、工具事件、解析与排名，再原子提交`terminal.json`。恢复时验证固定代码、数据、模型与配置，以及已完成案例全部证据哈希；终态不重采样。被中断的案例保留尝试目录，重建相同代码图后回放已完成模型响应，只有未完成请求重新提交。请求内容不一致会停止，不能把旧响应接到新上下文。

每例最长7200秒，单请求最长600秒；超时作为基础设施异常停止，保留未完成案例。单实例需要两条有效轨迹，任一轨迹的模型失败会使该实例在完整分母中计零。工具的可恢复查询错误保留在轨迹中，不删除。全部推理结束后才读取gold计算指标；所有2294行均保留。

写JSON时转义孤立Unicode代理字符，避免大型批次在保存模型响应时因字符编码中断；恢复哈希保持对有效Unicode的原有定义。独立审计使用相同编码约定，旧smoke代码仍保持原文件哈希。

## 测试集核验复算

以下命令仅读取已有结果，按固定测试清单检查 1,294 条，不启动模型服务。输出使用新目录。原 `audit_locagent_full.py` 属于冻结实现，测试核验使用修正列表比较的入口。

```bash
.venv/bin/python -B tests/test_locagent_test_verification.py
.venv/bin/python -B scripts/analysis/verify_locagent_test.py \
  --run-dir results/locagent/20261211_full_swe/run \
  --output /tmp/locagent-test1294-recheck
```

输出为 `verification.json`、`test1294.json` 和 `test-cases.csv`。全量运行记录不随此命令更新。

## 历史推理入口

```bash
.venv/bin/python scripts/datasets/prepare_locagent_full_swe.py

# 已启动时不重复运行；本脚本不会接管已占用端口。
.venv/bin/python scripts/datasets/prepare_locagent_server.py \
  --start --gpu-layers 29 --context 32768 --visible-gpu 1 --port 8106 \
  --output results/locagent/setup-20261211-full

PYTHONHASHSEED=0 .venv/bin/python -u scripts/experiments/control_locagent_full_swe.py \
  --config configs/experiments/locagent_full_swe_20261211.json \
  --output results/locagent/20261211_full_swe

# 运行中只审核已经提交的案例，不发布全量指标。
.venv/bin/python scripts/analysis/audit_locagent_full.py \
  --run-dir results/locagent/20261211_full_swe/run --partial
```

结果按完整2294分母计算Hit@1/3/5、all-gold@1/3/5、MRR和AP均值（MAP）。all-gold要求所有gold文件在Top-k，AP分母使用全部gold文件数。完整失败实例计零；不报告“只保留成功案例”的主要成绩。独立审计重建原始工具调用和消息历史并重算文件指标；细粒度函数/模块结果仅为诊断，不在本次验收范围。
