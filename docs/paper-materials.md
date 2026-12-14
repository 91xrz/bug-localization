# 论文证据与复现材料

首页和导航见[文档索引](README.md)，正式结论见[实验总览](experiment-overview.md)。本页对应HyRER论文主张、冻结模型、实验结果和需另行备份的机器证据。历史材料合并前的原文可从本地清理备份恢复。

## 正文论证与稳定结果

| 论文部分 | 主要材料 | 复现接口 |
|---|---|---|
| 方法定义与版本边界 | [A+B+C主方法](main-method.md)、[算法变体](method-variants.md) | `configs/baselines/current.json`、`configs/baselines/current_reranking.json` |
| 数据、标签与指标 | [数据集](datasets.md)、[评测](evaluation.md) | `configs/experiments/selections/`中的冻结身份清单 |
| A/B候选、C重排与消融 | [A/B实验](ab-experiments.md)、[C实验](c-experiments.md) | 各冻结实验配置及本地原始逐例结果/审计 |
| 正式两阶段蒸馏 | [BLRanker报告](blranker-distillation.md)、[冻结推理合同](frozen-distilled-baseline-20261204.md) | 冻结包`manifest.json`、`inference.json`、`splits/`、`predictions/index.json` |
| B生成器敏感性 | [五模型对照](b-generator-experiments.md) | 两轮生成/检索配置及配对`comparison.json` |
| 参数与跨数据集 | [系数泛化](coefficient-generalization.md)、[GHRB迁移](ghrb-external-20261203.md) | 冻结开发/验证身份、逐例分数和独立审计 |
| 外部基线 | [SWE结果表](external-baselines.md#5-本地-swe-实测)、[历史500条配对表](external-comparison-500.md)、[IGSIL对照表](igsil-baseline.md) | 逐例运行产物、模型/源码身份、失败记录与审计 |

正式C是`full_distilled_0p6b_20261204_v1`：600/400/1,294训练/开发/测试，两个训练种子分别保持Max/Joint配对，测试主结果取两种子指标均值，不集成。测试1,294条上原始0.6B、仅Max、完整蒸馏MAP分别为0.691513、0.724345、0.732448；Top1分别66.461%、71.329%、72.604%。完整合同和核验步骤见冻结版本页。

## 当前执行状态

| 实验 | 状态与正式处理 |
|---|---|
| Agentless/SWE 2,294 | 2,160成功、134失败、0待处理；12月14日全量独立审计和失败补审通过，失败计零 |
| GenLoc/SWE | seed42/43各2,294条且均审计通过；seed44取消；报告两次结果与均值 |
| LocAgent/SWE | 运行中；最后核对于2026-12-14 18:40仍为2,261条终态，1,466成功、795失败、33待处理；不作为最终成绩 |
| GHRB外部复现 | RRL/IGSIL/BLAgent三法已完成134条；按成功样本报告，同时披露失败数和84条共同成功集 |
| Bench4BL外部方法 | 三种方法各3条冒烟通过；全量9,459条未启动，只作为可执行性检查 |

相关工作和数据来源保留BLAZE论文、数据集说明及共享动态分块参考，但不再把BLAZE列为本地效果比较；详见[BLAZE清理记录](blaze-archive.md)。

## 另行备份的实验资产

Git不含本机`results/`、`datasets/`、`models/`、`repos/`、`cache/`。复现实验至少另存冻结包、逐例预测、提示/请求/响应、训练监督、运行协议、来源SHA256和独立审计。历史结果仍在本机符号链接目标下；本次未改动这些资产。清理前代码与文档可从`codex/backup/pre-slim-20261214`恢复，未提交工作区的字节级快照位于`.local/maintenance/20261214-repository-cleanup/`。

## 复核

清理前基线回归在本地逐模块独立进程执行，165个模块、1,015项全部通过；整理后的同一套测试会再次运行并在最终交付中给出结果。语法、JSON、Markdown相对链接、锚点、冻结配置身份和`git diff --check`也须在整理后复核。不同外部方法依赖版本冲突，因此不通过一个Python进程批量import所有适配器。
