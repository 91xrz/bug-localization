# 外部基线与本地复现

[十文件对照与全部方法总表](external-top10/README.md)单列 CoSIL、Agentless 扩大输出深度后的推理结果和 [LocAgent 的 GHRB 全量实验](external-top10/locagent-ghrb.md)。[Excel 工作簿](external-top10/comparison.xlsx)可直接对照原预算与调整后结果。

[失败样本补跑](baseline-recovery/README.md)列出 LocAgent、RRL、Agentless 和 CoSIL 在新增预算下的排名与指标。下表保留原预算的结果。

[本地 SWE 实测](#5-本地-swe-实测)按统一清单重算。各方法保留论文工作流与本地模型替换之间的差异，完整分母包含失败。历史 500 条用于方法开发，仅在对应的配对报告中展示。

## 1 复现范围

| 方法 | 本地模型与预算 | 协议与审计 |
|---|---|---|
| RRL | Qwen2.5-Coder-7B-Instruct Q4_K_M，16,384 上下文，每次最多 1,024 tokens，最多 24 次调用，温度 0、seed 42 | [全量配置](../configs/experiments/rrl_full_swe.json)，作者改写、Lucene BM25、文件查看和自检。[历史 500 条](external-comparison-500.md)的 GPU 部分提供源码、模型及运行身份 |
| IGSIL / CoSIL | 同一 7B 量化权重，32,768 上下文，每次最多 2,048 tokens，seed 42，作者温度 | [全量配置](../configs/experiments/igsil_full_swe.json)，保留文件级图搜索及 Top5 上限。[500 条与等截断比较](igsil-baseline.md) |
| BLAgent | Qwen3-8B BF16，双槽各 32,768，最多 36 次调用，Embedding-0.6B AST64 | [dual-v4 配置](../configs/experiments/blagent_full2294_dual_v4.json)，[运行](../scripts/experiments/run_blagent_parallel.py)和[独立审计](../scripts/analysis/audit_blagent.py) |
| GenLoc | Qwen3-8B BF16 与 CodeXEmbed-400M，最多 9 次请求 | [两种子、工具预算及原始审计](genloc-full-swe-20261209.md) |
| Agentless | Qwen3-8B Q4_K_M 与 Qwen3-Embedding-0.6B | [两路合并、失败计数和补审](agentless-full-swe-20261205.md) |
| LocAgent | 作者 7B-CL Q4_K_M，32,768 上下文，每例两条轨迹 | [SWE 正式测试 1,294 条核验](locagent-full-swe-20261211.md)，保留原全量审计状态。另有 [GHRB 134 条 Java 适配](external-top10/locagent-ghrb.md) |

RRL 全量启动时对比历史 GPU 497 条的实现、配置、GGUF、分词器及服务设置。共享 JSON 哈希函数迁移由[旧实现核验](../src/bug_localization/rrl_compat.py)约束。RRL 使用逐报告 Lucene 索引，图搜索和向量检索另有独立配置。

BLAgent 的 bounded-v2 恢复协议沿用作者查询改写、SAS 和 EAR。SAS 最多 15 轮，必须有真实骨架读取，最多两次温度 0 的纠正。EAR 超出上下文时按两文件比较对前五归并排序，dual-v4 约束结果是输入路径的完整排列。工作进程按奇偶位置分区，模型请求种子按内容与配置派生。[初版 500 条](../results/blagent/crossproject500-20261118/summary.json)在处理 112 条后停止。正式全量运行使用[原队列入口](../scripts/experiments/queue_blagent_recovery.py)，必须按[dual-v4 协议](../results/blagent/recovery-20261118/dual-v4/queue_protocol.json)指定全量和回归配置。默认 v2 仅作历史兼容。旧恢复案例见[三例清单](../configs/experiments/selections/blagent_recovery3_dual_20261118.json)，不能将开发回放与全量混报。

## 2 论文与公开材料

### 2.1 BLAZE（相关工作与数据来源）

- **论文：** *Cross-Language and Cross-Project Bug Localization via Dynamic Chunking and Hard Example Learning*，IEEE Transactions on Software Engineering，2025。[DOI](https://doi.org/10.1109/TSE.2025.3579574)。
- **作者材料：** [Zenodo 发布包](https://zenodo.org/records/15122980)包含源码、数据、训练和推理程序及约 440 MB 的权重；发布包标 CC BY 4.0。[Hugging Face 模型](https://huggingface.co/bug-localization/BLAZE)标 MIT。两处许可分别按对应资产记录，不推断为全部第三方依赖的许可。
- **论文数据：** BeetleBox、SWE-bench 和 Ye 数据。当前本机使用 [BLAZE 格式化 SWE-bench](https://huggingface.co/datasets/Partha117/swe_bench_formatted)；BeetleBox 已执行本地完全重复记录去重；Ye 的版本、筛选和提交映射仍有未解决差异，见 [数据说明](datasets.md)。
- **研究背景：** 报告到文件的语义检索与动态分块。公开编码器缺少训练程序中的残差适配器，不能将本地编码器适配等同于论文完整流程。
- **保留范围：** `references/blaze/processor.py` 仍用于共享动态分块的边界回归测试，并保留作者与许可说明。专用模型、检索、实验和转换脚本已移除；本地历史结果仅作[归档追溯](blaze-archive.md)，不进入正文或附录的效果表。

### 2.2 RRL

- **论文：** *Reformulate, Retrieve, Localize: Agents for Repository-Level Bug Localization*，BoatSE 2026（ICSE workshop）。[论文](https://arxiv.org/abs/2512.07022)。应按 workshop 论文引用，不写为 ICSE 主会论文。
- **作者源码：** [gencau/boatse-query-reformulation](https://github.com/gencau/boatse-query-reformulation)，Apache-2.0。作者配置使用 Qwen3-Coder-30B / Qwen2.5-Coder-32B 和 Ollama；具体权重变体、量化与模型标签应按冻结的配置记录，不把同一系列的不同模型视为相同权重。

### 2.3 BLAgent

- **论文：** *Agentic RAG for File-Level Bug Localization*，2026，TOSEM 已接收。[论文 v2](https://arxiv.org/html/2605.17965v2)、[DOI](https://doi.org/10.1145/3830238)。引用时保留实际采用的论文版本。
- **作者源码：** [afifaniks/BLAgent](https://github.com/afifaniks/BLAgent)。已确认源码公开，尚未确认仓库 LICENSE，暂不归为许可已核实的完全开源基线。

### 2.4 LocAgent

- **论文：** *LocAgent: Graph-Guided LLM Agents for Code Localization*，ACL 2025。[正式论文](https://aclanthology.org/2025.acl-long.426/)。
- **作者源码与权重：** [gersteinlab/LocAgent](https://github.com/gersteinlab/LocAgent)，Apache-2.0；[Qwen2.5-Coder-7B-CL](https://huggingface.co/czlll/Qwen2.5-Coder-7B-CL)、[Qwen2.5-Coder-32B-CL](https://huggingface.co/czlll/Qwen2.5-Coder-32B-CL)权重公开。7B 模型卡标 MIT；32B 模型卡的明确许可及完整训练材料尚待核实，不能由代码许可代推模型许可。

### 2.5 Agentless

- **论文：** *Agentless: Demystifying LLM-based Software Engineering Agents*，FSE 2025。[DOI](https://doi.org/10.1145/3715754)。
- **作者源码与产物：** [OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless)，MIT；作者发布 SWE-bench Lite / Verified 的完整运行产物。官方 GPT/Claude 配置依赖闭源模型，代码开放不等于原实验全开放。

### 2.6 IGSIL / CoSIL

- **论文：** *Issue Localization via LLM-Driven Iterative Code Graph Searching*，ASE 2025 Research Papers。[会议页面](https://conf.researchr.org/details/ase-2025/ase-2025-papers/110/Issue-Localization-via-LLM-Driven-Iterative-Code-Graph-Searching)称方法 IGSIL；[论文预印本 v3](https://arxiv.org/html/2503.22424v3)和代码仓库称 CoSIL。应固定所用版本与引用，不把两种名称当作两篇独立论文。
- **作者源码：** [ZhonghaoJiang/CoSIL](https://github.com/ZhonghaoJiang/CoSIL)为本轮核查的新版本；[ZJU-CTAG/CoSIL](https://github.com/ZJU-CTAG/CoSIL)明确为旧版本。应冻结实际使用的仓库和 commit，避免混用两版脚本及结果。源码公开，许可证尚未确认。

### 2.7 Retrieval-Oriented Code Representations

- **论文：** *Retrieval-Oriented Code Representations in Agentic Bug Localization*，2026 年预印本。[论文](https://arxiv.org/abs/2607.11046)。本轮未核实正式会议或期刊录用信息，引用时标为预印本。
- **作者源码：** [gencau/code-representations](https://github.com/gencau/code-representations)，Apache-2.0。发布材料尚未下载试跑；具体生成模型、可重用摘要或索引以及完整运行依赖，需在接入前继续检查。

### 2.8 BRaIn

- **论文：** *Improved IR-Based Bug Localization with Intelligent Relevance Feedback*，ICPC 2025。[论文](https://arxiv.org/abs/2501.10542)。
- **作者源码：** [asifsamir/BRaIn](https://github.com/asifsamir/BRaIn)。源码与运行步骤公开，尚未确认明确 LICENSE。作者使用本地 LLaMA 3 8B、Mistral v0.3 7B、Qwen1.5 7B；各模型需分别核实原始许可，不能统一称为 MIT 或 Apache-2.0。

### 2.9 BLUiR

- **论文：** *Improving Bug Localization using Structured Information Retrieval*，ASE 2013。[作者论文 PDF](https://mattlease.com/papers/saha-ase13.pdf)、[DOI](https://doi.org/10.1109/ASE.2013.6693093)。
- **代码来源：** [Bench4BL](https://github.com/exatoa/Bench4BL)提供其修改后的 BLUiR 源码及运行包，并说明用统一格式导出各工具结果。这是 Bench4BL 的适配版本；本轮未确认明确源码许可，不能直接标为作者原样、许可已核实的完整开源实现。该方法不需要神经模型权重。

### GenLoc

采用论文 *Towards Explorative IRBL: Combining Semantic Retrieval with LLM-driven Iterative Code Exploration* 的[arXiv v3](https://arxiv.org/html/2508.00253v3)及[固定作者代码](https://github.com/seal-hub/Towards-Explorative-IRBL/tree/92e4dd4aea0b35f31b80f160e1f59e643a81a71d)，正式会议为[ISSTA 2026](https://conf.researchr.org/details/issta-2026/issta-2026-research-papers/60/Towards-Explorative-IRBL-Combining-Semantic-Retrieval-with-LLM-driven-Iterative-Code)。本地实现不需训练专用权重或执行项目测试，但必须实际运行初始候选获取、文件名搜索、方法名搜索、签名读取、方法体读取五工具；探索范围为整个允许的修复前源码集合，不能缩为初始Top-50。

## 3 跨数据集适配

[GHRB 的 Java 协议](ghrb-external-20261203.md)按执行成功样本评价。六种方法另在共同成功的 75 条上比较。84 条共同成功报告仅用于早期 RRL、CoSIL 和 BLAgent 三法对照。修复前源码和标签规则见[数据来源](datasets.md)。

### Bench4BL 冒烟验证

RRL、IGSIL 和 BLAgent 各 3/3 成功。[九次运行核验](../results/bench4bl_external/20261203_v1/smoke_audit_rrl_igsil_blagent.json)检查共同输入、全部标签、候选、排名和 @5/@10 指标，BLAgent 另验工具及 EAR 排列。作者发布版本与逐缺陷提交含义不同。9,459 条全量实验未启动，不能由此给出全量性能。

| 方法 | 本地复现设置 | Bench4BL所需适配 |
| --- | --- | --- |
| RRL | 作者agent；Qwen2.5-Coder-7B-Instruct Q4_K_M；16,384上下文、1,024输出、24次调用；文件Top10 | Java文件语料与作者发布版本源码；保留作者Lucene检索和代理流程 |
| IGSIL／CoSIL | 作者文件级定位及imports反思；相同7B Q4_K_M；32,768上下文、最多2,048输出；有序Top5 | Java目录显示、答案后缀、提示示例及Java import解析；不扩成函数级实验 |
| BLAgent | 作者查询、SAS及EAR流程；Qwen3-8B BF16、双slot各32,768上下文；Qwen3-Embedding-0.6B AST64检索；历史bounded-v2恢复协议 | Java Tree-sitter代码骨架与证据裁剪，实际使用的四条提示改为Java语言及示例；保留原有调用预算和检索流程 |

[统一准备](../scripts/experiments/prepare_bench4bl_external.py)、[范围控制](../scripts/experiments/control_bench4bl_external.py)及[冒烟审计](../scripts/analysis/audit_bench4bl_smoke.py)保留原执行范围。

## 4 评测与结果核验

按修复前提交、报告正文和修改文件标签对齐输入。保留原始请求、工具访问、模型版本、候选范围与实际排名长度。完整执行后再检查独立审计，未处理的基础设施故障不计为模型失败。计分见[评测协议](evaluation.md)。

## 5 本地 SWE 实测

本地 `swe_bench_formatted` 共 2,294 条缺陷报告，覆盖 12 个项目。按数据行、仓库、issue 和修复前提交核对样本，逐报告汇总文件排名。失败报告计零。Top-k 表示前 k 名至少命中一个修复文件的报告比例。外部方法均为本地适配版。[全量清单](../configs/experiments/selections/swe_full2294_20261118.json) · [指标定义](evaluation.md)

### 全量 2,294 条

以下两张表中标为 B0 的 HyRER 均使用[原 B 的 A+B 结构初排](current-baseline.md)和 0.6B 重排器。未蒸馏组使用原始 0.6B，BLRanker 组使用同一种子配对的 Max 与 Joint 蒸馏模型，再对两个种子取指标均值。全量汇总含 600 条蒸馏训练报告和 400 条开发选模报告，仅作描述。未蒸馏行使用冻结包同批重评值，与同包蒸馏行配对。早期容量实验另有 MAP@10 0.687220 的历史记录。[冻结包分组结果](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/comparison.json) · [历史容量实验](c-experiments.md)

| Method | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | 全量运行状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BM25 | 0.330662 | 0.381720 | 25.501% | 56.146% | 67.306% | 完成，2,294 成功 |
| RRL | 0.544551 | 0.615516 | 54.795% | 70.183% | 72.973% | 完成，2,115 成功、179 失败 |
| CoSIL（IGSIL 文件级） | 0.505310 | 0.580812 | 51.003% | 69.442% | 69.442% | 完成，2,290 成功、4 失败 |
| Agentless（本地8B适配） | 0.504831 | 0.572806 | 48.692% | 72.145% | 72.842% | 12月14日验收通过，2,160成功、134失败 |
| GenLoc（seed 42/43均值） | 0.597674 | 0.685551 | 62.337% | 76.874% | 78.596% | 两种子均审计通过；分别2,250/2,249成功 |
| BLAgent | 0.693666 | 0.773068 | 70.837% | 85.310% | 87.446% | 完成，2,290 成功、4 失败 |
| HyRER（B0，未蒸馏） | 0.687038 | 0.758854 | 65.911% | 88.928% | 92.066% | 完成，2,293 成功、1 失败 |
| **HyRER（B0，BLRanker）** | **0.727479** | **0.801238** | **72.210%** | **90.432%** | **93.810%** | 两个种子均完成，各 2,293 成功、1 失败 |

GenLoc seed 42/43 均已完成并通过独立审计，seed 44 已取消。两种子MAP@10为0.597811/0.597537，均值0.597674；Top-1为62.467%/62.206%，均值62.337%。失败分别44/45条，完整分母均为2,294，不构成三种子重复。CoSIL 的文件级实现最多返回五个文件，因此 Top-5 等于 Top-10。[GenLoc 运行进度](../results/genloc/20261209_full_swe/controller_status.json) · [CoSIL 输出规则](igsil-baseline.md)

Agentless于2026年12月14日验收通过，使用原冻结全量预测，失败计零。其两路各取前三文件合并，最终最多6个唯一文件，保留实际输出长度。原始证据见[全量验收](../results/agentless/20261209_gpu_v2/full2294/verification.json)。其他方法保留各自原核对日期。

### 本轮蒸馏测试集 1,294 条

按[统一协议](evaluation.md#获取清单与复核)从各方法的全量逐报告结果中取[同一份冻结测试清单](../configs/experiments/swe_protocol_v1.json)。该集合与本轮 600 条训练、400 条开发报告分开，其中 286 条曾用于早期 500 条实验。GenLoc 按 seed 42/43 分别计分后取指标均值。两者均为 1,270 成功、24 失败，失败计入 1,294 完整分母。B0 行沿用更换 B 前的冻结输入。UnionPlainClip 的 E0、E1、E3 来自[早期单种子实验](shared-lora/README.md)，当时预定主方法为 E3。E5 来自[现行单种子冻结包](frozen-abc/README.md)。见[划分与历史重叠](blranker-distillation.md)。

| Method | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.346728 | 0.396297 | 28.053% | 56.182% | 67.388% |
| RRL | 0.549225 | 0.616757 | 54.714% | 70.788% | 73.725% |
| CoSIL（IGSIL 文件级） | 0.506836 | 0.580023 | 51.159% | 68.856% | 68.856% |
| Agentless（本地8B适配） | 0.501421 | 0.567117 | 47.836% | 71.947% | 72.720% |
| GenLoc（seed 42/43均值） | 0.597106 | 0.681833 | 62.172% | 76.198% | 78.130% |
| LocAgent（作者7B量化适配） | 0.496333 | 0.541610 | 49.459% | 60.433% | 60.896% |
| BLAgent | 0.693258 | 0.768319 | 70.325% | 84.930% | 87.326% |
| HyRER（B0，未蒸馏） | 0.691513 | 0.759668 | 66.461% | 88.176% | 91.577% |
| HyRER（B0，BLRanker） | 0.732448 | 0.802175 | 72.604% | 90.070% | 93.431% |
| HyRER（UnionPlainClip，E0） | 0.735882 | 0.799877 | 71.793% | 90.263% | 93.045% |
| HyRER（UnionPlainClip，E1 标签训练） | 0.759091 | 0.820237 | 74.111% | 92.427% | 94.977% |
| HyRER（UnionPlainClip，E3 共享蒸馏） | 0.756483 | 0.818770 | 74.034% | 91.654% | 94.822% |
| **HyRER（UnionPlainClip，E5 冻结版）** | **0.764178** | **0.826416** | **75.193%** | **92.117%** | **94.822%** |

E5 相对 BLAgent 的 ΔMAP@10 为 +0.070920，按项目分层的配对 95% 区间为 [+0.054762, +0.086820]。六个外部 MAP 对照各自的 Holm p 均为 0.00030。详见[配对检验、逐报告记录与 12 项目表](e5-supplement/p0/README.md#外部方法)，另附[剔除历史 500 交集和共同成功子集的复核](e5-supplement/p0/README.md#失败与历史重叠的敏感性)。

Agentless在同一冻结测试清单中为1,218成功、76失败，主指标以1,294条为分母。[测试分组核验](../results/agentless/20261209_gpu_v2/acceptance_20261214/test1294.json)绑定已通过的全量验收与原始逐例记录。

LocAgent 在同一测试清单中为 846 成功、448 失败。[测试集核验](locagent-full-swe-20261211.md)保留原始预测和失败，按统一 @10 重新导出。本行是测试集描述性成绩，不纳入原 P0 六项配对及其稳健性分析；全量独立审计仍保留原失败记录。

各行可按 `dataset_row` 在本地逐报告记录中复核。HyRER 各组均使用最终融合排名 `C`。[单种子测试记录](shared-lora/cases.csv)按全量 position 对齐，dataset_row 等于 position 减一。B0 完整蒸馏按 `20261203` 和 `20261204` 两个种子等权平均。[BM25](../results/recall_full/20261118_swe2294_v2/L0/samples.json) · [RRL](../results/rrl/full2294-20261119/samples.json) · [CoSIL](../results/igsil/full2294-20261118/samples.json) · [GenLoc seed42](../results/genloc/20261209_full_swe/seed42/verification.json) · [seed43](../results/genloc/20261209_full_swe/seed43/verification.json) · [BLAgent](../results/blagent/recovery-20261118/dual-v4/full2294/samples.json) · [HyRER 预测索引](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/predictions/index.json)
