# HyRER 论文实验索引

[方法与公式](main-method.md) · [实验总览](experiment-overview.md) · [数据与标签](datasets.md) · [划分与指标](evaluation.md) · [复现材料](paper-materials.md) · [代码与配置](project-layout.md)

**当前基线**　[HyRER ABC · E5 单种子](frozen-abc/README.md) · [版本登记](../configs/baselines/current_abc.json) · [分阶段复算结果](frozen-abc/replay.json)

**补充实验**　[E5 总表](e5-supplement/README.md) · [外部配对与 12 项目比较](e5-supplement/p0/README.md#外部方法) · [历史结果分组](e5-supplement/legacy/README.md) · [复现步骤](e5-supplement/reproduction.md)

**蒸馏与推理**　[学习率、LoRA 秩、蒸馏权重和轮次](e5-additional/README.md) · [普通改写、端到端耗时与同卡重排](e5-additional/query-and-time.md) · [复现步骤](e5-additional/reproduction.md)

## 检索与重排

| 研究问题 | 实验记录 |
|---|---|
| 旧 500 条实验换成训练 600 后，哪些参数和消融需要复查？ | [选参来源、缓存覆盖与重跑清单](swe-600-rerun-audit.md) |
| 训练 600 条筛选的权重在开发 400 条上效果如何？ | [初排 α、γ](coefficient-generalization.md#unionplainclip-初排权重复核) · [E3 训练集筛选](c-weights/README.md) · [E5 开发集敏感性与测试固定对照](e5-supplement/p0/README.md#β-与-λ) |
| 原报告与功能假设找到了哪些不同的文件？ | [1,294 条检索消融与双路互补](ab-test/README.md) · [E5 单路与双路完整流程](e5-supplement/p1/README.md) · [历史实验](ab-experiments.md) · [历史 A+B 基线](current-baseline.md) |
| 代码怎样分块、编码和聚合到文件？ | [语义检索与结构解析](semantic-retrieval.md) · [检索服务](semantic-retrieval.md#服务准备) |
| 换用不同的功能假设生成器有何影响？ | [当前 E5 五法比较](e5-supplement/p2/README.md#b-生成器替换) · [历史结果和生成成本](b-generator-experiments.md) |
| 选块、联合评分、初排先验和模型容量分别有什么作用？ | [E5 组件](e5-supplement/p0/README.md#c-组件) · [选块与分数上下限](e5-supplement/p1/README.md#双路选块) · [当前候选的深度与容量](e5-supplement/p2/README.md) · [历史 C 实验](c-experiments.md) |
| 新候选上，共享 LoRA 与仅标签训练的差异有多大？ | [五组对照、选模与复现](shared-lora/README.md) |
| 真实标签与教师分差联合训练有何收益？过滤教师错误是否有帮助？ | [双种子对照与冲突过滤](shared-lora-mixed/README.md) |
| 历史两阶段蒸馏各自带来多少增益？ | [BLRanker 训练与选模](blranker-distillation.md) · [冻结模型与推理](frozen-distilled-baseline-20261204.md) |

## B 阶段选型

| 实验 | 比较内容 | 结果与复现 |
|---|---|---|
| [第一轮](rghr/README.md) | 区分测试路径降权与调用图的贡献 | [B0 与 NoF 的测试结果](rghr/test.md) · [复现](rghr/reproduction.md) |
| [第二轮](rghr/v2/README.md) | 调用行、实参与异常分支的作用，测试文件也可能是修复目标时的风险 | [案例](rghr/v2/examples.md) · [复现](rghr/v2/reproduction.md) |
| [第三轮](rghr/v3/README.md) | 限定为非测试目标后，比较过滤时机、候选补位和归一化方式 | [UnionPlainClip 定稿规则](current-b.md) · [开发集逐例得分](rghr/v3/cases.csv) · [复现](rghr/v3/reproduction.md) |

第一轮在 SWE 测试集上比较了 B0 和 NoF。第二、三轮的 SWE 实验仅使用训练集和开发集。三轮的对照方案和评价范围见[实验总览](experiment-overview.md)。

## 外部对比与迁移

| 范围 | 实验记录 |
|---|---|
| SWE 与 GHRB 十文件对照 | [本地论文方法总表](external-top10/README.md) · [Excel](external-top10/comparison.xlsx) · [LocAgent Java 全量实验](external-top10/locagent-ghrb.md) · [历史输出长度](external-top10/historical.md) · [复核与运行](external-top10/reproduction.md) |
| SWE 外部对比 | [模型与预算](external-baselines.md) · [1,294 条测试集](external-baselines.md#本轮蒸馏测试集-1294-条) · [2,294 条全量描述](external-baselines.md#全量-2294-条) |
| SWE 与 GHRB 失败样本补跑 | [修正结果与方法](baseline-recovery/README.md) · [逐条排名](baseline-recovery/corrections.jsonl) · [复核命令](baseline-recovery/reproduction.md) |
| SWE 各方法运行记录 | [GenLoc 双种子](genloc-full-swe-20261209.md) · [Agentless](agentless-full-swe-20261205.md) · [LocAgent 测试集核验](locagent-full-swe-20261211.md) |
| 早期 500 条配对实验 | [RRL](external-comparison-500.md) · [IGSIL / CoSIL](igsil-baseline.md) |
| 跨项目与跨语言 | [GHRB 上的 E5 与六法比较](e5-supplement/p2/README.md#ghrb-跨语言迁移) · [系数泛化](coefficient-generalization.md) · [GHRB 协议与历史试跑](ghrb-external-20261203.md) |
| 数据与候选覆盖 | [BeetleBox 标签诊断](dataset-diagnostics.md) · [LCA 150 条测试集](datasets.md#lca) · [Bench4BL 发布版本](datasets.md#bench4bl-作者原始包)及[小样本验证](external-baselines.md#bench4bl-冒烟验证) |
| 历史材料 | [BLAZE 归档与保留范围](blaze-archive.md) |

各篇中的 `results/` 链接指向本地实验文件。仅凭仓库可完成的核对见[复现说明](paper-materials.md)。
