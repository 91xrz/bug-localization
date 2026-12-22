# HyRER 文件级缺陷定位实验

给定一份缺陷报告和修复前的源码，哪些非测试文件最可能需要修改？HyRER 用报告原文和由报告推测的功能分别检索，再用代码证据对候选文件排序。本仓库记录论文的方法、实验设计、结果与复现材料。

[方法与公式](docs/main-method.md) · [实验总览](docs/experiment-overview.md) · [评测协议](docs/evaluation.md) · [实验索引](docs/README.md) · [复现说明](docs/paper-materials.md)

**当前基线已冻结为 [HyRER ABC · E5](docs/frozen-abc/README.md)**，使用单一种子 20261203。版本与权重校验值见[默认登记](configs/baselines/current_abc.json)。

## 方法

| 阶段 | 输入与处理 |
|---|---|
| A · 原始报告检索 | 用报告正文检索修复前的 AST64 代码块，按文件内最高分取前 50 个文件。 |
| B · 功能假设引导检索 | 用 Qwen3-8B 从报告生成功能假设。按完整假设检索，用 [UnionPlainClip](docs/current-b.md) 保留原分数标尺，跳过测试路径并补足候选。 |
| C · 证据重排 | [E5 标签与蒸馏联合训练](docs/shared-lora-mixed/README.md)得到的 0.6B 模型逐块评分，再用同一模型对 Max 前十中每个文件的代码块联合评分，融合两种分数与初排先验。 |

A、B 合并后先排除测试路径，再计算结构匹配分，按融合分保留最多 50 个文件交给 C。若修复目标也包含测试文件，这一步可能排除正确答案。相关案例见[跨数据集分析](docs/rghr/v2/README.md)。

## SWE 冻结基线

[固定划分](configs/experiments/swe_protocol_v1.json)覆盖 12 个 Python 项目，训练、开发、测试分别有 600、400、1,294 条报告。下表给出同一份 E5 适配器的结果。测试中有一条上游失败，按零分计入。

| 划分 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Recall@10 | 首位命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 开发 | 0.739905 | 0.803874 | 72.250% | 91.500% | 94.250% | 88.864% | 289 |
| 测试 | **0.764178** | **0.826416** | **75.193%** | 92.117% | 94.822% | 88.932% | 973 |

E5 在[双种子对照](docs/shared-lora-mixed/README.md)的开发集上选中学习率 5e-5、蒸馏权重 0.125、第 3 轮。基线采用该设置下开发集得分最高的种子。双种子测试均值为 0.763631。五项方法比较经 Holm 校正后均未达到 0.05 显著性水平。

开发集已多次用于选型，测试集中有 286 条曾用于早期实验。原 [E0–E4 单种子实验](docs/shared-lora/README.md)和[历史双适配器实验](docs/blranker-distillation.md)各自保留原始结果。

## E5 补充实验

[本地论文方法十文件对照](docs/external-top10/README.md)与[可编辑总表](docs/external-top10/comparison.xlsx)覆盖 SWE 测试集和 GHRB。CoSIL、Agentless 已按十文件设置重跑，[LocAgent 的 Java 适配](docs/external-top10/locagent-ghrb.md)补入 GHRB 全部 134 条。表中分列原预算、失败补跑、保留原名次追加候选和重新推理的结果。

[蒸馏超参数、查询改写与推理成本](docs/e5-additional/README.md)覆盖双种子开发集敏感性和同卡计时。1,294 条测试报告上，功能假设相对普通改写的完整 MAP@10 高 0.004916，Holm 校正后 p=0.1652。索引就绪时，功能假设组成功请求的平均端到端耗时为 6.456 秒。[分阶段结果与同负载重排对照](docs/e5-additional/query-and-time.md)另列。

[外部方法失败样本补跑](docs/baseline-recovery/README.md)单列 SWE 和 GHRB 的修正排名、完整分母指标与新增推理预算。原来成功的报告保留原排名。

[组件消融、参数敏感性、外部检验和分项目结果](docs/e5-supplement/README.md)均采用上述冻结版本。测试集上，完整 E5 相对逐块 Max 的 MAP@10 提高 0.019549，相对本地 BLAgent 提高 0.070920。外部六项比较与训练损失的五项对照分别校正。[旧结果索引](docs/e5-supplement/legacy/README.md)按候选池、模型和样本范围分列。

[完整流程与选块](docs/e5-supplement/p1/README.md)及[重排深度、模型容量、生成器与 Java 迁移](docs/e5-supplement/p2/README.md)另列。SWE 上 AB+C 比 B+C 高 0.001331，GHRB 上 E5 比 BLAgent 高 0.028468，两项差异均未达显著。

新增 GPU 对照采用每种方法独立组批的完整推理。[配对差值图](docs/e5-supplement/effects.svg)汇总主要对照。[数值复核](docs/e5-supplement/numerics/README.md)记录了四项对组批方式敏感的显著性结论。

## 复现

```bash
.venv/bin/python -B scripts/experiments/run_current_abc.py --check-config
.venv/bin/python -B tests/test_frozen_abc.py
```

有本地冻结包时，使用 `--replay` 可从两路代码块相似度重建排名。详见[逐阶段指标、模型校验和单条推理](docs/frozen-abc/README.md)。本地模型与 `results/` 下的实验文件未随仓库分发。
