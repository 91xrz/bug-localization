# 正式实验与状态

`python scripts/evaluate.py --tables` 从[已登记的证据](../results/provenance.json)生成五组表格。各组 `metrics.csv` 保留数据集、划分、范围、项目、方法、种子、样本数、各种子失败数和六项 [0,1] 指标。RQ5 的 `timing.csv` 使用秒与 MiB。

| 研究问题 | 内容 | 表格 |
|---|---|---|
| RQ1 | SWE 测试集上的 BM25、RRL、CoSIL、GenLoc、BLAgent、Agentless、LocAgent 和 E5 | [外部比较](../results/rq1/table.md) |
| RQ2 | A/B/AB 路线、C1/C2/C3 选块、Max/Joint/先验、E1/E3/E5/E6 损失、功能假设与普通改写 | [消融](../results/rq2/table.md) |
| RQ3 | β/λ、归一化、K=10/20/50、0.6B/4B/8B、B 生成器、Joint 筛选与蒸馏参数 | [敏感性](../results/rq3/table.md) |
| RQ4 | SWE 12 个项目、GHRB 16 个项目的 134 份报告及共同成功子集 | [泛化](../results/rq4/table.md) |
| RQ5 | 训练、开发评价、Max/Joint 评分、索引就绪时的端到端耗时与固定输入的重排成本 | [效率](../results/rq5/table.md) |

## 评价口径

SWE 的训练、开发、测试集固定为 600、400、1,294 条。AP@10 的分母是全部原始修复文件，包括缺失于源码或候选池的目标。模型失败计零，未完成或数据完整性错误阻止正式评分。完整分母用 `scope=all` 标记。共同成功、各方法自身成功和长度相近等子集只用于辅助分析。

冻结 E5 采用种子 20261203。双种子实验先分别评分，再按报告等权平均。各方法独立完整组批。增量复用版的四项显著性结论在完整组批下未复现，不用于正式表。硬件、依赖和组批变化可能影响接近同分的排序。

配对分析使用逐报告 AP 差，按项目分层进行 20,000 次配对自助抽样，另做 20,000 次双侧配对随机化检验。95% 区间为逐项区间。原比较和外部方法补跑使用种子 20261218，新增查询、蒸馏和计时实验使用 20261220。各组 Holm 校正范围见下文。

## 补充实验

### RQ1 与 RQ4 · 追加预算后，外部方法的分数如何变化

原始结果和原检验保留。只对原先失败的 **731 条方法与报告组合** 补跑，保留 4,847 条原成功排名，包括未命中项。七组共新增 2,203 次生成请求。调整包括压缩 LocAgent 轨迹、扩大 RRL 上下文、对 Agentless 和 CoSIL 的目录树分页并约束路径输出。取得有效排名仍可能得零分。完整分母的合并结果在 CSV 中标记为 `experiment=recovery, view=post_hoc`，引用时应注明额外预算。

- [SWE](../results/rq1/table.md#post-hoc-retries-of-failed-predictions) 的 LocAgent、Agentless、RRL 和 CoSIL 共补跑 626 条。LocAgent 的 448 条原失败均获得排名，396 条前十命中。使用全部 1,294 条时，冻结 E5 相对补跑后 LocAgent 的 MAP@10 差为 +0.040569，95% 区间为 [+0.025102, +0.055861]。
- [GHRB](../results/rq4/table.md#post-hoc-retries-of-failed-predictions) 的 Agentless、CoSIL 和 RRL 共补跑 105 条。主比较始终使用全部 134 条。原六法共同成功的 75 条仍保留在 `scope=common`。补跑后六法共同成功 132 条，另两条为 GenLoc 失败。两次交集的样本组成不同。

[原 SWE 检验](../results/rq1/external-paired.csv)保留六法比较族。新增[事后配对检验](../results/rq1/recovery/paired.csv)分别对 SWE 七法和 GHRB 六法校正。两组数据共用一份[修正排名](../results/rq1/recovery/corrections.jsonl)、[调用预算](../results/rq1/recovery/summary.csv)、[失败原因](../results/rq1/recovery/failure-groups.csv)、[分项目变化](../results/rq1/recovery/projects.csv)与[核验记录](../results/rq1/recovery/verification.json)。

### RQ2 · 功能假设和普通改写

同一 Qwen3-8B 只读取缺陷报告。功能假设推测待定位的职责和逻辑，普通改写保留原文的标识符、触发条件、错误和预期行为。两组独立生成、检索、重排，C 始终使用报告原文。提示词、输出结构与解析方式共同变化。[两组提示词](../results/rq5/online-audit.json)和[完整配置](../experiments/efficiency/inference.json)均可查阅。

在[全部 1,294 份报告](../results/rq2/table.md#functional-hypothesis-versus-plain-rewrite)上，功能假设相对普通改写的 MAP@10 差在 B、AB、ABC 三阶段依次为 −0.004833、+0.008386、+0.004916。完整流程净增 9 次首位命中。三项差异经 Holm 校正后均未达显著。共同成功的 1,292 条另作一组校正。Max 和两路 B 查询长度相差不超过 10 个编码词元的 146 条子集只作描述。

[候选重叠分析](../results/rq2/query-overlap.csv)中，两路分别过滤测试路径再取前十。原文 A 完全未命中的 99 条共同成功报告里，功能假设补回 37 条，普通改写补回 22 条。此处两路并集至多包含 20 个文件，正式 AB 排名仍由融合分决定。[逐报告得分](../results/rq2/query-cases.csv) · [配对检验](../results/rq2/query-paired.csv) · [重叠明细](../results/rq2/query-overlap-cases.csv)

### RQ3 · 蒸馏参数

在 400 条开发报告上，每次只改学习率、LoRA 秩、蒸馏权重 η 或轮次之一。秩变化时固定 α/r=2。14 种设置各用 20261203 和 20261204 两个种子，28 个验证点中 8 个来自已有检查点，20 个为新增。共复核 11,200 条预测。

[参考设置](../results/rq3/table.md#e5-distillation-on-the-validation-split)为学习率 5e-5、秩 8、η=0.125、第 3 轮。双种子平均 MAP@10 为 0.739342，η=0.0625 仅低 0.000719。13 项相对参考点的比较统一校正，最小校正 p 值为 0.0546。开发集曾反复用于选型，检验仅作探索。该实验没有重新选择测试模型。

![两种子开发集 MAP@10 相对参考设置的变化及逐项配对区间](../results/rq3/sensitivity.svg)

[论文图 PDF](../results/rq3/sensitivity.pdf) · [训练损失与各项指标](../results/rq3/sensitivity.csv) · [检查点](../results/rq3/sensitivity-seeds.csv) · [逐报告得分](../results/rq3/sensitivity-cases.csv) · [核验记录](../results/rq3/sensitivity-audit.json)

### RQ5 · 在线请求与同负载重排

两项实验均在同一张 RTX 4090 上以 BF16 串行执行。图中时间的统计单位为每份报告的秒数。

![查询效果、端到端时间分解和固定输入的重排成本](../results/rq5/inference.svg)

**在线请求**从套用聊天模板前计时到排序融合完成，包含生成、检索和重排。模型常驻，排除模型加载、预热、索引构建与加载、网络和结果写盘。两组交替先后顺序，Max/Joint 批量为 16/8。成功请求的均值分别为 6.456 和 6.105 秒。只对共同成功的 1,292 条配对时，功能假设平均多用 0.351 秒。表中 `total_all` 计入全部失败尝试。CPU 精确余弦检索与存档检索有舍入差异，功能假设组 1,293 条成功报告的最终前十顺序和全部 1,294 条 AP 均与冻结结果一致。

**固定输入重排**按项目比例抽取 192 条报告，四个评分器共享逐块文本和冻结 E5 的 Max 前十 Joint 文本，批量统一为 8/4。第二轮反转模型和报告顺序。每份报告先取两轮均值再汇总，共 1,536 次测量。4B 和 8B 耗时分别为 E5 的 4.13 倍和 6.80 倍。计时只覆盖分词和评分。各模型独立选择 Joint 文件时的定位效果见 [RQ3 容量实验](../results/rq3/capacity.csv)。

[论文图 PDF](../results/rq5/inference.pdf) · [在线明细](../results/rq5/online-cases.csv) · [在线耗时比](../results/rq5/online-ratio.csv) · [检索复核](../results/rq5/index-replay.json) · [同负载明细](../results/rq5/matched-cases.csv) · [同负载耗时比](../results/rq5/matched-ratios.csv) · [输入与模型核验](../results/rq5/matched-audit.json)

## 当前状态

[机器可读状态](../results/status.json)分别记录原始运行和补充实验。LocAgent 原 2,294 条推理已结束，正式测试集原有 846 条成功、448 条失败。补跑只覆盖测试失败项。GenLoc SWE 种子 42 和 43 均已完成。训练和推理的长期队列、服务管理与原始缓存留在实验环境中。
