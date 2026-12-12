# 文档索引

项目主线为 **A 原报告语义检索＋B 功能推测语义检索＋C 代码证据重排**。整理日期：2026-12-12。先读[实验总览](experiment-overview.md)了解近期结果、当前冻结方案与待补范围，再读[方法变体定义](method-variants.md)、[方法流程](main-method.md)和下方专题报告；返回[项目首页](../README.md)。

历史记录保留各自实验日期、候选协议、实验键与指标。本文采用“B40＋A补足候选池／RRF初排”“结构分数初排”“逐块Max重排”“Max＋联合证据＋初排先验重排”等技术名称，后者还须注明原始logit或有界融合、重排范围及模型尺寸。`FULL`、`C3`等历史键按对应实验解释。文档中的 `results/` 等链接指向本地资产，需要另行准备。

## 阅读入口与状态

| 要了解的内容 | 入口 |
| --- | --- |
| 论文写作与实验材料归档 | [论文材料清单：正文证据、复现文件与本地资产](paper-materials.md) |
| 已完成实验、关键结果与取舍 | [实验总览：按研究路线归纳](experiment-overview.md) |
| 后续蒸馏／C重排实验默认起点与两个对照 | [完整蒸馏0.6B冻结包、输入合同和预测归档（12/4）](frozen-distilled-baseline-20261204.md) |
| 12月3—4日完成的两阶段分差蒸馏 | [Max分差蒸馏](max-margin-distillation-20261203.md)、[固定Max后的联合分差蒸馏](joint-margin-distillation-20261204.md)；测试1,294条完整蒸馏MAP 0.732448、Top1 72.604% |
| 12月6—7日完成的四款B生成器替换 | [Mistral／Qwen Coder](b-generator-swap-20261204.md)、[Gemma／Qwen通用版](b-generator-additional-20261205.md)；均完成全量流程，按测试共同成功样本比较 |
| 外部基线当前状态 | [GHRB三个方法已完成134条](ghrb-external-20261203.md)；[Bench4BL仅冒烟](bench4bl-external-20261203.md)；[Agentless全量推理完成、独立审计中止，待验收](agentless-full-swe-20261205.md) |
| LocAgent 作者7B本地适配 | [SWE全量2294条已启动（12/11）](locagent-full-swe-20261211.md)；[7B-CL Q4／32k冒烟：2例4轨迹完成](locagent-7b-smoke.md) |
| 各方法的技术定义与版本边界 | [方法变体定义](method-variants.md)、[A+B+C 方法流程](main-method.md)、[结构初排 ab_structure_v1 注册](current-baseline.md) |
| 12月1日结束的训练探索 | [4B训练信号](distillation-4b-signal-20261201.md)、[单文件教师缩小版对照](pointwise-teacher-pilot-20261201.md) |
| 12月2—3日完成的模型容量实验 | [0.6B／4B／8B逐块Max与三项原始分数融合：固定500条](reranker-capacity500-20261202.md)、[4B／8B全量2,294条](reranker-capacity-full-20261202.md) |
| 12月2日完成的有界融合实验 | [中心截断与归一化定义](c-bounded-scores-20261202.md)、[0.6B原始／有界融合全量2,294条](c-bounded-full-swe-20261202.md) |
| 后续研究建议与探索性回放 | [研究方向](research-directions-20261201.md)，与正式验证成绩分别解释 |

下面保留方法、复现指南和关键结果。已被覆盖的日期汇总、旧草稿及小批过程记录移入仅本地的 `.local/docs-archive/`，不再随仓库上传；研究结论见[早期探索汇总](experiment-overview.md#已结束的早期探索)，独有协议已并入对应专题。

## 主线方法与使用

- [方法变体定义：候选池、初排、证据与重排公式](method-variants.md)
- [A+B+C：文件级缺陷定位流程](main-method.md)
- [结构分数初排 ab_structure_v1：冻结基线与注册说明](current-baseline.md)
- [项目文件说明](project-layout.md)
- [A+B+C 文件级缺陷定位论文大纲](paper-outline.md)
- [历史 Requests 44 条检索对照复现](reproduction-requests44.md)
- [Elasticsearch 安装与启停](elasticsearch.md)

## 数据集与基础表示

- [已下载数据集：论文复用情况与选型建议（12/3）](dataset-selection-20261203.md)
- [GHRB134外部复现：RRL、IGSIL／CoSIL、BLAgent协议与状态（12/3）](ghrb-external-20261203.md)；[RRL运行入口](rrl-full-ghrb-20261203.md)
- [本地数据与评测口径](datasets.md)
- [使用 Bench4BL](bench4bl.md)
- [LCA 缺陷定位数据](lca.md)
- [语义检索与分块](semantic-retrieval.md)
- [BLagent 风格 AST 分块基线](blagent-ast.md)
- [Chunk 到文件的三种聚合](file-aggregation.md)
- [多语言结构匹配 structure_ast_v2](multilingual-structural-matching.md)
- [BM25 与四种语义切块评测](evaluation.md)

## 结构分数初排与 Max／联合证据／先验重排

- [A 原报告语义检索：分层改进实验](a-semantic-improvements.md)
- [B 的轻量改进：论文依据与 CPU 实验（2026-11-22）](b-lightweight-improvements.md)
- [结构初排 ab_structure_v1＋逐块Max重排：固定500条配对实验（2026-11-23）](ab-structure-c500.md)
- [结构初排 ab_structure_v1＋Max／联合证据／先验原始分数融合：固定500条（2026-11-23）](ab-structure-newc500.md)
- [B40＋A补足候选池＋Max／联合证据／先验原始分数融合：500条验证](c-evidence-prior500.md)
- [三项原始分数融合的排名变化、信号消融与代码证据](c-evidence-prior500-mechanism.md)
- [0.6B／4B／8B逐块Max与三项原始分数融合：固定500条（12/2）](reranker-capacity500-20261202.md)
- [4B／8B三项原始分数融合：SWE全量2,294条（12/3完成）](reranker-capacity-full-20261202.md)

## 系数选择与跨数据集迁移

- [SWE全量2,294：0.6B原始logit／中心截断有界融合固定参数实验（12/2）](c-bounded-full-swe-20261202.md)
- [C分数有界化：固定结构初排与Max前十、中心截断与归一化对照（12/2）](c-bounded-scores-20261202.md)
- [AB 与 C 系数检查：历史数据诊断，外部数据待明确](stage-coefficient-sensitivity-20261124.md)
- [GHRB/SWE多数据集系数：结果、冻结协议与复现](multidata-coefficient-results-20261125.md)
- [Bench4BL系数与归一化：结果、选择依据与冻结协议](bench4bl-coefficient-results-20261125.md)
- [BeetleBox500：结果、有限调参与冻结协议](beetlebox500-results-20261128.md)
- [BeetleBox标签关联、候选范围与排序失效分析（11/29）](beetlebox500-failure-analysis-20261129.md)
- [BeetleBox低分复核与重排深度诊断（12/1）](beetlebox-diagnosis-20261201.md)
- [GHRB/SWE共同系数迁移到Bench4BL与BeetleBox（12/1）](shared-coefficient-transfer-20261201.md)

## 查询生成、召回与历史融合

- [不补全报告直接生成功能推测](direct-report-hypothesis.md)
- [B生成模型替换：Mistral7B／Qwen2.5-Coder7B与原Qwen3-8B，全量2,294条（12/4）](b-generator-swap-20261204.md)
- [追加B生成模型：Gemma-4-12B-it／Qwen2.5-7B-Instruct（12/5）](b-generator-additional-20261205.md)
- [500 条报告的无重排对比：L0 / S0 / H0](recall-baselines-500.md)
- [SWE 全量 L0 / S0 / H0（2026-11-18）](recall-full-swe.md)
- [B 功能推测对原报告语义 Top50 的补充分析](top50-complementarity.md)
- [BM25 与 AST 的文件级 RRF 融合](hybrid-retrieval.md)

## C 重排、消融与扩展

- [Qwen3 语义检索后重排](semantic-reranking.md)
- [500 条报告扩展实验](semantic-reranking-500.md)
- [C/D 混合召回实验（500 条）](mixed-recall-reranking.md)
- [SWE全量：B40＋A补足候选池、RRF初排与逐块Max重排（2026-11-19）](reranker-full-swe.md)
- [固定 C 候选池的代码块选择对照（500 条）](chunk-ablation-reranking.md)
- [A / B / A+B / A+B+C 模块消融（固定 500 条）](module-ablation-500.md)
- [500 条模块消融：固定等权 RRF](module-ablation-rrf500.md)
- [C3 四组补充实验结果](c3-supplement-results.md)
- [C3 离线失效归因与下一轮验证方案](c3-failure-attribution-and-next-validation.md)
- [0.6B → 8B联合重排：扩到500条与机制分析](c3-joint500-analysis.md)
- [去掉 0.6B、直接使用 8B 重排：固定 500 条](direct8b-reranking-500.md)

## 强模型教师、训练与蒸馏

- [完整蒸馏0.6B冻结版本：默认起点、原始／仅Max对照、全部划分与预测（12/4）](frozen-distilled-baseline-20261204.md)
- [Max分差蒸馏（12/3）](max-margin-distillation-20261203.md)、[固定Max后的联合分差蒸馏（12/4）](joint-margin-distillation-20261204.md)
- [结构初排＋0.6B三项原始分数融合后接生成式8B：历史SWE500](ab-newc-8b500-20261125.md)
- [Astra开发100条](astra-dev100-20261128.md)、[教师500条数据与导出包](astra-teacher500-20261128.md)
- [8B→0.6B头部重排蒸馏](head-distillation-20261128.md)
- [Astra→0.6B蒸馏](astra-distillation-20261128.md)、[学生容量与训练方式诊断](astra-student-capacity-analysis-20261128.md)
- [4B基座、仅标签与Astra蒸馏对照](distillation-4b-20261129.md)
- [教师纠错、知识传递与训练充分性诊断](distillation-transfer-diagnosis-20261201.md)
- [4B训练信号：八次训练结果与停止决定](distillation-4b-signal-20261201.md)
- [单文件教师对照：缩小版完成结果](pointwise-teacher-pilot-20261201.md)
- [单文件蒸馏技术审查：输入、损失、评价和部署限制](pointwise-distillation-technical-audit-20261201.md)，原审查截点早于上述完成结果

## 外部方法与本地适配

- [Bench4BL：RRL、IGSIL／CoSIL与BLAgent冒烟通过，全量暂缓（12/3）](bench4bl-external-20261203.md)；实现说明：[RRL](rrl-full-bench4bl-20261203.md)、[IGSIL](igsil-full-bench4bl-20261203.md)、[BLAgent](blagent-bench4bl-smoke-20261203.md)
- [外部论文对比基线](external-baselines.md)
- [BLAZE、RRL 与本项目的 500 条对比](external-comparison-500.md)
- [BLAZE 发布编码器基线](blaze-baseline.md)
- [BLAZE 全量 SWE 评测（2026-11-19）](blaze-full-swe.md)
- [RRL 最小对比实验](rrl-baseline.md)
- [RRL 全量 SWE 评测（2026-11-19）](rrl-full-swe.md)
- [IGSIL / CoSIL 文件级实验](igsil-baseline.md)
- [IGSIL 文件级全量评测（2026-11-18）](igsil-full-swe.md)
- [BLAgent 复现与对比](blagent-baseline.md)
- [GenLoc 本地模型小批实现](genloc-pilot.md)
- [GenLoc SWE全量：seed42已审计，seed43收尾后结束，seed44取消](genloc-full-swe-20261209.md)
- [Agentless完整文件级定位：GPU全量推理完成，独立审计待通过](agentless-full-swe-20261205.md)

## 历史结论与文档维护

- [切块实验结论](chunking-conclusions.md)
- [已结束的早期探索与负结果](experiment-overview.md#已结束的早期探索)
- [参照系数的历史选择依据](c-evidence-prior500.md#参照系数的历史选择依据)
- [早期两轮LoRA训练协议与负结果](distillation-transfer-diagnosis-20261201.md#历史lora训练与负结果)

新实验的过程日志和自动报告放入 `results/`，稳定结论更新已有专题；避免新增重复日期汇总。`.local/docs-archive/` 和 `docs/archive/` 由 Git 忽略。已上传文件须以删除改动提交后才会从远端当前版本移除；Git 历史仍可恢复旧版。
