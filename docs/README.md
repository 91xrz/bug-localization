# 项目文档入口

项目研究文件级缺陷定位：A对原始报告检索，B从报告生成独立功能推测并检索，C用修复前代码证据重排A+B候选。本文只做导航；方法定义、正式成绩、数据口径和历史证据分别维护在对应专题。

## 新接手项目

1. 先读[主方法](main-method.md)，再看[技术变体](method-variants.md)和[A+B初排注册](current-baseline.md)。
2. 按[本地复现流程与实验状态](experiment-overview.md)了解正式结果和缺口；需要复现实验材料时查[论文材料清单](paper-materials.md)。
3. 查[数据集与标签](datasets.md)、[指标](evaluation.md)和[项目目录](project-layout.md)。原始数据、模型、源码快照和运行产物需要独立准备。

## 研究专题

| 主题 | 入口 |
|---|---|
| A/B候选检索、结构初排及历史消融 | [A/B实验记录](ab-experiments.md) |
| B生成模型替换 | [五模型SWE对照](b-generator-experiments.md) |
| C重排、容量、融合及失效 | [C实验记录](c-experiments.md) |
| 训练与蒸馏 | [BLRanker两阶段方法](blranker-distillation.md)、[冻结推理包](frozen-distilled-baseline-20261204.md) |
| 参数与跨数据集迁移 | [系数泛化](coefficient-generalization.md) |
| BeetleBox标签/候选缺口 | [数据诊断](dataset-diagnostics.md) |
| 外部论文方法 | [基线状态与主表](external-baselines.md)、[500条历史配对表](external-comparison-500.md)、[IGSIL配对表](igsil-baseline.md) |
| 已退役BLAZE | [清理记录与本地归档映射](blaze-archive.md) |

## 数据与运行

- [SWE、BeetleBox、GHRB与数据来源](datasets.md)
- [Bench4BL适配](bench4bl.md)、[LCA 150条测试集](lca.md)
- [语义检索、切块及结构解析](semantic-retrieval.md)、[Elasticsearch](elasticsearch.md)
- [GHRB三方法正式结果与协议](ghrb-external-20261203.md)、[Bench4BL外部冒烟](bench4bl-external-20261203.md)
- [GenLoc全量结果（seed42/43审计通过）](genloc-full-swe-20261209.md)、[Agentless全量审计](agentless-full-swe-20261205.md)、[LocAgent全量运行](locagent-full-swe-20261211.md)

历史实验的逐例排名、输入、日志及审计位于本地`results/`，不随Git分发。清理前的文档与未提交源码可从分支`codex/backup/pre-slim-20261214`或`.local/maintenance/20261214-repository-cleanup/working-tree-before.tar.gz`恢复。
