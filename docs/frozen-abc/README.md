# HyRER 三阶段冻结基线

**2026-12-18 起，默认版本为 `hyrer_abc_e5_v1`。** A 沿用原始报告检索，B 沿用 UnionPlainClip，C 采用 E5 联合训练的单份 LoRA，种子为 20261203。后续实验以这一版本为参照。

[默认登记](../../configs/baselines/current_abc.json) · [版本定义与校验值](../../configs/baselines/hyrer_abc_e5_v1.json) · [统一入口](../../scripts/experiments/run_current_abc.py) · [逐阶段复算结果](replay.json) · [训练对照](../shared-lora-mixed/README.md)

## 固定的推理流程

| 环节 | 冻结内容 |
|---|---|
| A 原始报告 | 用 Qwen3-Embedding-0.6B 检索修复前的 AST64 代码块。按文件内最高相似度取原始前 50 名，A 不补位。 |
| B 功能假设 | Qwen3-8B 仅从原报告生成假设。将 context、functionality、logic 拼成 Q0，检索同一代码库。按 [UnionPlainClip](../current-b.md) 跳过测试路径并补足最多 50 个文件。 |
| AB 初排 | 对过滤后的并集重算结构匹配，按 $0.5N(A)+0.5N(B)+0.5E$ 保留最多 50 个文件。先取 A 最优块，再用 Q0 去重补齐，每文件最多 3 块。 |
| C 共享评分 | Qwen3-Reranker-0.6B 加一份 E5 适配器，逐块评分得到文件 Max 分数 $z$。同一模型对 Max 前十逐文件拼接评分得到 $u$，按 $0.75z+0.25u+4p$ 重排前十，其余顺序保持不变。 |

E5 训练使用 592 条报告的 7,104 个文件对，同时学习标签方向和全部教师分差。分差除以 4.9077237351，蒸馏权重 0.125，学习率 5e-5，第 3 轮。推理无需 4B 教师。详见[损失与选模协议](../shared-lora-mixed/README.md#训练数据与损失)。

## 如何选择单一种子

先沿用双种子实验在 400 条开发报告上选定的 E5 设置。再在这组设置中按开发集 MAP@10 选择一份权重，精确 AP 总和相同时优先首位命中数，仍相同则取较小种子。

| 种子 | 开发集 MAP@10 | 开发集首位命中 | 用途 |
|---|---:|---:|---|
| **20261203** | **0.739905** | **289** | 冻结基线 |
| 20261204 | 0.738779 | 288 | 保留在补充实验档案 |

本次基线采纳发生在双种子实验完成后。测试成绩沿用已评估的同一检查点，未用测试分数挑种子。E5 的双种子测试均值为 0.763631，单种子基线为 0.764178。五项预定比较经 Holm 校正后均未达到 0.05 显著性水平。原 E0–E4 实验仍按当时预定的 E3 报告。

## 复算结果

| 环节 | 开发 MAP@10 | 测试 MAP@10 | 测试 MRR@10 | 测试 Top1 | 测试 Top5 | 测试 Top10 | 测试 Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.486118 | 0.512469 | 0.562814 | 39.104% | 78.671% | 86.785% | 79.051% |
| B | 0.641248 | 0.680161 | 0.737452 | 63.215% | 88.408% | 93.045% | 86.925% |
| AB | 0.692363 | 0.713583 | 0.772180 | 67.774% | 90.031% | 93.431% | 87.295% |
| **ABC · E5** | **0.739905** | **0.764178** | **0.826416** | **75.193%** | **92.117%** | **94.822%** | **88.932%** |

测试集共 1,294 条，E5 首位命中 973 条。位置 1274 的报告触发 B 生成输入长度限制，A 的独立结果保留，B、AB、ABC 均按零分计入。划分见[评测协议](../evaluation.md)。逐例分数见[开发集](../shared-lora-mixed/validation-cases.csv)和[测试集](../shared-lora-mixed/test-cases.csv)中的 `E5_20261203_*` 列。

[E5 补充实验](../e5-supplement/README.md)在同一适配器上分析融合项、权重、外部对比、分项目指标及训练与推理时间。补充实验不改变以上登记。

## 使用与核验

以下命令在仓库根目录运行。只检查版本定义、代码和公开表格时，无需下载模型或实验输出。

```bash
.venv/bin/python -B scripts/experiments/run_current_abc.py --check-config
.venv/bin/python -B tests/test_frozen_abc.py
```

本地冻结包在 `results/frozen_baselines/hyrer_abc_e5_v1/`。包含唯一适配器 `models/E5/adapter.safetensors`、训练与选模记录、代码快照、开发与测试的原始 A/Q0 余弦分数、代码证据和 E5 逐例分数。三份基座模型保留在 `models/`，由版本定义固定文件校验值。完整校验需要本地模型。CPU 复算从已保存的两路相似度开始，不重新生成假设或调用神经模型。

```bash
.venv/bin/python -B scripts/experiments/run_current_abc.py --check-only
.venv/bin/python -B scripts/experiments/run_current_abc.py --replay --workers 10
```

单条复评会重建 AB，实际加载 E5，逐一核对代码块分数、Max、Joint 和最终排名。下面的报告编号是全量清单位置。输出路径必须尚不存在。

```bash
.venv/bin/python -B scripts/experiments/run_current_abc.py --case 2 \
  --device cuda:0 --output results/abc_case_0002.json
```

新报告可用 `--input-json` 传入 JSON 或压缩 JSON。输入从两路检索模型的分数开始，格式可参考包内的 `retrieval/0002.json.gz`。需要提供 `status`、原文 `report`、编码预算内的 C 查询 `query`、修复前声明 `symbols`、代码块 `documents` 和 `scores`。后者按文件路径映射到全部 `[chunk_id, 原报告余弦分数, Q0 余弦分数]`。两路必须覆盖相同的代码块。详见[组装逻辑](../../src/bug_localization/frozen_abc.py)和[检索环境](../semantic-retrieval.md)。

已有 UnionPlainClip 的 C 输入时可使用 `--prepared-json`，或通过默认重排入口传入同一份文件。输入应包含 `status`、`query`、`paths`、`prior` 和 `documents`。

```bash
.venv/bin/python -B scripts/experiments/run_current_reranking.py \
  --input-json results/frozen_baselines/hyrer_abc_e5_v1/inputs/0003.json \
  --output results/abc_prepared_0003.json
```

[打包脚本](../../scripts/experiments/build_frozen_abc.py)需要原 A/B 检索缓存、修复前快照和共享 LoRA 实验目录。它从选模锁和校验记录恢复指定权重，验证全部 1,694 条输入与排名，并拒绝覆盖不同版本。历史结构初排、双适配器和 E3 的复现实验分别使用各自的原始登记。旧双适配器命令请显式传入 `--legacy`。
