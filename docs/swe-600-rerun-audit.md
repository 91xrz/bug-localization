# SWE 旧 500 条实验迁移清单

2026-12-16 首次核对，2026-12-18 更新。按[固定划分](evaluation.md)迁移早期的 SWE 实验。[当前 ABC 基线](frozen-abc/README.md)已冻结为 E5、种子 20261203。以下保留 E3 和历史双评分器各自的选型记录。

**四个权重均已复核。** [初排](coefficient-generalization.md#unionplainclip-初排权重复核)沿用 α=.5、γ=.5。[共享 E3 的重排实验](c-weights/README.md)在训练 600 条筛选、开发 400 条选择后得到 β=.55、λ=3，相对原值的增益未达显著。已完成去联合项、去先验和仅 Max 对照。原测试结果仍对应 β=.25、λ=4。[E5 补充实验](e5-supplement/README.md)已在相同划分上复核 C 组件和推理权重，并补齐[固定候选的选块](e5-supplement/p1/README.md#双路选块)、[重排深度](e5-supplement/p2/README.md#重排深度-k)和[分项目外部比较](e5-supplement/p0/README.md#12-个项目)。下文保留实验设计时的建议和历史缓存范围。

## 旧数据用到了哪些报告

按 `dataset_row` 对齐[全量清单](../configs/experiments/selections/swe_full2294_20261118.json)，核对仓库、issue、修复前提交和清单中可用的指纹。各行有包含关系，不能逐列相加。

| 历史范围 | 训练 600 | 开发 400 | 测试 1,294 | 影响 |
|---|---:|---:|---:|---|
| [旧 500](../configs/experiments/selections/crossproject_500_seed20261111.json) | 129 | 85 | 286 | AB 权重、C 先验、模块消融 |
| [其中早期 180](../configs/experiments/selections/crossproject_180_seed20261110.json) | 42 | 37 | 101 | 报告增强、直接推测等探索 |
| [其中新增 320](../configs/experiments/selections/crossproject_new320_seed20261111.json) | 87 | 48 | 185 | 早期扩样及对照 |
| [其中 C 试选 45](../results/c3_improvement_pilot/20261119/development45.json) | 13 | 9 | 23 | 选 β |
| [其中 C 确认 90](../results/c3_improvement_pilot/20261119/confirmation90.json) | 21 | 14 | 55 | 与上行互斥 |
| 旧 500 以外的 1,794 | 471 | 315 | 1,008 | 旧验证范围 |
| [另取的 C 验证 180](../results/c_evidence_prior/20261123_validation180/protocol.json) | 50 | 30 | 100 | 在 1,794 内，与早期 180 不同 |

只给旧 500 追加 100 条会保留 371 条非训练报告。若仅有旧 500 的逐例缓存，最多能复用 129 条训练记录，另有 471 条要找全量缓存或补算。旧 500 第 308 条上游失败对应全量第 1,274 条，属于测试集。旧 [333/167](blranker-distillation.md#数据划分与旧-500-条的关系)也只是旧 500 的内部划分。

**统一口径**　训练 600 用于试跑、拟合和筛选候选配置。开发 400 用于确定超参数、检查点及比较方案。两者分开报告，特别是模型已经训练过的 600 条只能反映样本内表现。锁定配置后才用测试 1,294 做正式比较。重做实验不能消除历史观察，仍需披露测试中 286 条参与过旧 500，其他报告也有全量实验记录。

## 四个系数和重排深度的来源

初排先验为 `p = α N(A) + (1−α) N(B) + γ E`。C 在逐块 Max 的前 K 名内按 `(1−β) z + β u + λ p` 排序。z 是逐块最高分，u 是同文件多块联合分。下表区分最初选值与后来的敏感性分析。

| 当前值 | 旧实验实际做了什么 | 新划分的处理建议 |
|---|---|---|
| **α=.5、γ=.5** | [原 B 粗搜](../configs/experiments/b_lightweight_20261122.json)在旧 500 比较 α∈{0,.25,.5}、γ∈{0,.1,.25,.5} 等方案，有 MAP 和命中率门槛。[选中记录](../results/b_lightweight/20261122_v1/frozen_choice.json)明确只用旧 500。后续 252 组按 MAP 选出 (.5,.6)，未采用。 | 用当前 B 在过滤后的并集重算 E，比较默认值、无 E、A 单路、B 单路和权重网格。保留 MAP@10、Hit@50、MeanRecall@50、候选集合变化数。A 单路直接取原 A50。 |
| **λ=4** | [先验实验](../scripts/experiments/run_conservative_reranking.py)在旧 500 交叉比较聚合温度 {0,1,2,4} 和 λ∈{0,2,4,8}，要求原命中首位的损失不超过 5%。[选中](../results/conservative_reranking/20261123_v3/choices.json)温度 0（Max）、λ=4，尚未加入联合项。 | 与 β 一起复核，至少保留 λ=0、4 和旧版敏感性分析中的 6。旧版 λ=6 的提升不能直接外推到蒸馏模型。 |
| **β=.25** | [联合评分试选](../scripts/experiments/run_evidence_packets.py)只用旧 500 中的 45 条，在 {0,.25,.5,1} 中按 MAP 和首位损失选出 [.25](../results/evidence_packets/20261123_v2/choice.json)。后来才合入 λ=4。 | 固定同一模型、同一候选和 Max 前十，比较 `z`、`z+4p`、`.75z+.25u`、`.75z+.25u+4p`。四组共用分数。可另列 `.75z+4p`，它与 `z+4p` 含义不同。 |
| **K=10** | [旧深度扫描](../scripts/analysis/sweep_c_rerank_depth.py)比较 10、15、20、30、40、50，分别报告旧 500 和另取的 180。10 是参照预算，未按网格最高分选 K。 | 若仅固定计算预算，说明理由即可。若主张深度效果，优先比较 10、20、50，补算前十之外的 Joint，评价始终用 @10。 |

[旧系数扫描](../scripts/analysis/sweep_stage_coefficients.py)分阶段执行。AB 网格为 21×12，C 网格为 21×18。后者在旧结构池和原始 0.6B 上的[样本内最高点](../results/coefficient_sensitivity/20261124_historical_v1/c_summary.json)为 (β=.70, λ=2)，未用于定稿。两张网格不能证明四个默认值联合最优。若只做敏感性分析，可保留冻结值，报告它们在新划分上的表现及附近变化。

## 哪些分数可以直接用

逐条比对[第三轮排名](../results/rghr/v3/rankings/inventory/swe/)中的 B0 和 UnionPlainClip。训练 **600/600**、开发 **400/400** 的 AB 文件集合都变了。即使只看两套候选共有的文件，也有 530 条训练、365 条开发报告出现至少一个先验分变化。

| 目标 | 已核对的本地记录 | 还需做什么 |
|---|---|---|
| 当前 B 与 AB | [第三轮结果](rghr/v3/runs.csv)已覆盖训练、开发。默认 AB MAP@10 分别为 .712049、.692363。 | 用[原始排名和符号缓存](../scripts/retrieval/run_current_b.py)做 CPU 回放。先复现默认值，再扫 α、γ。无需重新生成功能假设或向量。 |
| 共享 E3，训练 600 和开发 400 | 已补齐[训练分数](../results/coefficient_sensitivity/20261217_shared_e3_train600_v1/train_scores/cases/)，复用所选检查点的开发分数。 | [378 组权重、9 组开发复核与消融](c-weights/README.md)已完成。K 超过 10 时仍需补算额外 Joint 分数。 |
| 历史双评分器 C，训练 600 | 第三轮该方案只保存了开发集完整 C。[共享 LoRA 的训练缓存](../results/shared_lora_distillation/v1/supervision/base/)有 600 条**原始 0.6B** 的逐块分，可做无联合项的基座对照。 | 若要完整替换旧 500 的 C 表，需补齐当前候选下两个种子的 Max、Joint。每条最多 50 个文件，K=10 时共需覆盖 12,000 个文件与种子的联合分。两套学生与基座分开计分。 |
| 历史双评分器 C，开发 400 | [逐例缓存](../results/rghr/v3/rerank/inventory/UnionPlainClip/validation/cases/)有两种子的逐块分、先验和 8,000 份前十 Joint 分。[默认 ABC](../results/rghr/v3/rerank/inventory/UnionPlainClip/validation/summary.json)为 .728522。 | 候选和 Max 前十不变时，β、λ 及上述四组消融可用 CPU 回放。相对 K=10，K=20、50 分别多需覆盖 8,000、31,874 份联合分，先核对可复用缓存。 |
| 历史双评分器 C，测试 1,294 | [已报告测试结果](experiment-overview.md)覆盖 B0 和 NoF。 | 只有单独报告历史双评分器时才需补其 UnionPlainClip 正式评测。共享 LoRA 的 E3 是另一组模型，单独报告。 |

**复用范围**　只改 β、λ 时可以固定候选、选块和模型，直接重放已存分数。若改动 α、γ，须重建候选和先验，核对选块、模型、种子、查询及批次，按[原复用规则](rghr/v3/reproduction.md)补分。共享 E3 使用一个种子，历史双评分器使用两个种子的指标均值。各组模型失败计零，配对差值和区间在新分组内重算。

共享 E3 只在逐块 Max 上训练，β 和 λ 用于推理和选模。历史双评分器的 [Joint 难例及配对](../src/bug_localization/joint_margin_data.py)还依赖融合结果。若按新系数重做历史训练，需要重新核对这些训练对。

## 其余实验的取舍

| 处理 | 涉及实验 | 理由 |
|---|---|---|
| 已补选块 | [C1/C2/C3](e5-supplement/p1/README.md#双路选块)与[历史召回×选块](c-experiments.md) | 已在新 AB 池上比较 A 三块、Q0 三块和 A 首块加 Q0 补足。完整 C 的两项差异未达显著。历史的召回×选块交互实验仍属于旧池。未比较块数，不能声称三块最优。 |
| 已重跑检索阶段 | [1,294 条 A/B 检索消融与双路互补](ab-test/README.md) | 已分列原始 A、当前 B、AB 和冻结 ABC，并从初排去掉 E 后重建前 50。若要分析 E 对完整系统的影响，还需分别评测固定候选去掉先验中的 E，以及重建候选后再运行 C。 |
| 已分组复算 | [外部方法](external-baselines.md)、旧召回、旧结构池、[原始容量与生成器](e5-supplement/legacy/README.md) | 历史版本按身份分组，生成器单列成功子集。[当前 B 下的容量与生成器](e5-supplement/p2/README.md#重排器容量)已重建对应输入和下游排名。 |
| 沿用现有实验 | [BLRanker 学习率与轮次](blranker-distillation.md)、[共享 LoRA](shared-lora/README.md)、[RGHR 三轮](rghr/README.md) | 已采用 600/400 划分。双评分器按开发 Top-1 再 MAP 选模，共享 LoRA 按开发 MAP 优先，不能混用。共享训练中 592 条能构造文件对，训练集诊断仍保留全部 600 条。 |
| 有迁移论点才重选 | [GHRB/SWE 共享系数](coefficient-generalization.md)、[截断 T=12 与归一化 η=.5](../results/bounded_c/20261202_v2/frozen_choice.json) | 涉及旧 SWE 500 按项目拆出的 221/279，结构版本和目标也不同。若保留跨项目选择，在训练 600 内按项目留出，再复核迁移。600/400 共享项目。BeetleBox 的 500 条独立于 SWE。 |
| 保留历史记录 | A 的 43 组增强、B40+A/RRF60、早期提示词、生成式 8B 头排、Astra、旧 333/167 蒸馏 | 这些分支未进入当前方法。AST64、Top50、每文件最多三块等可注明为固定设置，若要声称预算最优需另做对照。 |

## 已从全量记录复算的旧方法

下表为按新名单汇总的 MAP@10，均覆盖训练 600 和开发 400，未重新推理。最后五行使用原 B 的结构池。容量对照来自不同批次，仅作描述。

| 记录 | 训练 600 | 开发 400 |
|---|---:|---:|
| [L0 原文 BM25](../results/recall_full/20261118_swe2294_v2/L0/samples.json) | .315890 | .300848 |
| [S0 原始 A](../results/recall_full/20261118_swe2294_v2/S0/samples.json) | .511329 | .486118 |
| [H0 原始 B](../results/recall_full/20261118_swe2294_v2/H0/samples.json) | .536348 | .520727 |
| [F 旧 RRF60](../results/reranking_full/20261119_swe2294_gpu0/F/samples.json) | .552791 | .525171 |
| [R0 原文选块与 Max](../results/reranking_full/20261119_swe2294_gpu0/R0/samples.json) | .651932 | .612443 |
| [FULL 旧混合池与 Max](../results/reranking_full/20261119_swe2294_gpu0/FULL/samples.json) | .660761 | .620740 |
| [原 B 结构初排](../results/baselines/20261122_ab_structure_v1/samples.json) | .628264 | .600396 |
| [原始 0.6B Max](../results/bounded_c_full_swe/20261202_v1/per_report.json) | .661465 | .621612 |
| [原始 0.6B 三项融合](../results/bounded_c_full_swe/20261202_v1/per_report.json) | .692863 | .663409 |
| [4B 三项融合](../results/reranker_capacity/20261202_full2294/analysis/per_report.json) | .743804 | .728180 |
| [8B 三项融合](../results/reranker_capacity/20261202_full2294/analysis/per_report.json) | .746792 | .726885 |

前三条命令核对冻结包、生成训练清单和复算 S0。最后一条用本地缓存核对当前 B、AB 和先验。表中前七行可换用各自的 `samples.json`。0.6B 两行按 `methods.Max.ranking`、`methods.raw.ranking` 和原始标签重算。4B 与 8B 分别对 `metrics.4B_C` 和 `metrics.8B_C` 的逐报告 MAP@10 取均值。

```bash
python3 -B scripts/experiments/swe_protocol.py --verify-source
python3 -B scripts/experiments/swe_protocol.py --split train --selection-manifest > train600.selection.json
python3 -B scripts/experiments/swe_protocol.py --split train --samples results/recall_full/20261118_swe2294_v2/S0/samples.json
.venv/bin/python -B scripts/retrieval/run_current_b.py --verify-reference
```

不要按组内序号关联全量缓存，也不要沿用旧输入中的 `partition: development500` 判断归属。[旧 500 比较](../scripts/analysis/frozen500.py)、[旧系数扫描](../scripts/analysis/sweep_stage_coefficients.py)和[第三轮 C 入口](../scripts/experiments/rghr3_c.py)分别绑定历史清单、旧候选和开发 400。新实验按协议读取分组，使用独立输出目录，原始报告、冻结包和历史成绩保持原样。
