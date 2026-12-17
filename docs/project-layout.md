# 实验代码与配置

下表按[论文方法](main-method.md)列出各阶段对应的实现。脚本路径相对于仓库根目录，Python 模块位于 [src/bug_localization/](../src/bug_localization/)。运行环境、所需数据和核验命令见[复现说明](paper-materials.md)。

## SWE 实验流程

| 环节 | 实现与配置 | 输入或输出 |
|---|---|---|
| 数据划分 | [swe_protocol.py](../scripts/experiments/swe_protocol.py) · [固定清单](../configs/experiments/swe_protocol_v1.json) | 训练 600、开发 400、测试 1,294 条报告的身份与分组 |
| 修复前快照与分块 | [snapshot.py](../src/bug_localization/snapshot.py) · [ast_chunking.py](../src/bug_localization/ast_chunking.py) | 按提交读取源码，提取 AST64 代码块 |
| B 的功能假设生成 | [run_direct_hypothesis.py](../scripts/experiments/run_direct_hypothesis.py) · [report_hypothesis.py](../src/bug_localization/report_hypothesis.py) | 仅从报告生成假设，将三个字段拼成完整查询 |
| A 与 B 的语义检索 | [run_vector_batch.py](../scripts/retrieval/run_vector_batch.py) · [embeddings.py](../src/bug_localization/embeddings.py) · [vector.py](../src/bug_localization/vector.py) | 两路分别编码原始报告和功能假设，共用代码块表示 |
| 定稿 B 与 A+B 初排 | [run_current_b.py](../scripts/retrieval/run_current_b.py) · [current_b.json](../configs/baselines/current_b.json) | [UnionPlainClip](current-b.md) 从完整排名生成 B、AB 与初排先验 |
| C 的训练与选模 | [实验入口](../scripts/experiments/control_shared_lora.py) · [配置](../configs/experiments/shared_lora_distillation_v1.json) · [配对统计](../scripts/analysis/analyze_shared_lora.py) | [共享 LoRA](shared-lora/README.md) 只在 Max 上训练，E3 的两个评分环节共用一个适配器 |
| C 的选块与重排 | [evidence_packets.py](../src/bug_localization/evidence_packets.py) · [reranking.py](../src/bug_localization/reranking.py) · [共享模型推理](../scripts/experiments/run_frozen_shared_lora.py) | 输入选定的代码块和对应先验，默认使用 E3 评分 |
| 指标与统计 | [bm25.py](../src/bug_localization/bm25.py) · [batch.py](../src/bug_localization/batch.py) · [paired_statistics.py](../src/bug_localization/paired_statistics.py) | 逐报告计分、失败计数、配对差值和区间 |

## 对照实验

- [原 B 的 A+B 初排](current-baseline.md)使用 [current.json](../configs/baselines/current.json) 和 [run_current_baseline.py](../scripts/retrieval/run_current_baseline.py)。这组候选用于[历史双适配器蒸馏](blranker-distillation.md)。[current_reranking.json](../configs/baselines/current_reranking.json) 单独指定 C 的冻结包。
- [多语言结构匹配](../scripts/retrieval/run_structural_matching.py)使用 `structure_ast_v2`，与 [v1 轻量声明扫描](../src/bug_localization/lightweight_hypothesis.py)的结果分列。
- [GHRB 迁移实验](ghrb-external-20261203.md)的运行脚本包括 [BM25](../scripts/experiments/run_bm25_ghrb.py)、[HyRER](../scripts/experiments/run_hyrer_ghrb.py) 和 [GenLoc](../scripts/retrieval/run_genloc_ghrb.py)。其他数据适配见 [Bench4BL](../src/bug_localization/bench4bl.py) 和 [LCA](../src/bug_localization/lca.py)。
- 历史 RRL 结果依赖 [utils.py](../src/bug_localization/utils.py) 的 JSON 序列化方式。[rrl_compat.py](../src/bug_localization/rrl_compat.py) 核对摘要函数迁移前后的实现，避免将其他源码变化计入同一实验。

## 目录

| 路径 | 内容 |
|---|---|
| [configs/](../configs/) | 方法版本、检索参数、实验清单与环境依赖 |
| [scripts/datasets/](../scripts/datasets/) · [scripts/retrieval/](../scripts/retrieval/) | 准备数据、源码和模型服务，运行检索与外部方法 |
| [scripts/experiments/](../scripts/experiments/) · [scripts/analysis/](../scripts/analysis/) | 训练、推理、对照实验、结果复算与核验 |
| [scripts/figures/](../scripts/figures/) · [docs/](README.md) | 图表生成脚本、实验记录和部分逐报告得分 |
| [tests/](../tests/) · [references/](../references/) | 测试样例与第三方参考材料 |
| `datasets/`、`repos/`、`models/`、`cache/`、`results/`、`.runtime/`、`.venv/` | 数据、源码、模型、中间结果和运行环境，均在本地单独保存 |
