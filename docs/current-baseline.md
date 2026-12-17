# 原 B 的 A+B 结构初排实验

2026-11-22 固定的 `ab_structure_v1` 将两路语义分数与结构匹配分融合。早期实验中称为“新 AB”。[BLRanker 蒸馏实验](blranker-distillation.md)使用这批候选，分别评测原始 0.6B、仅 Max 蒸馏和完整蒸馏。

**版本差异**　本页的 B 直接取功能假设检索的前 50 个文件。论文定稿使用 [UnionPlainClip](current-b.md)，会跳过测试路径、补齐 B 候选，并在过滤后的并集上重算结构分。两版的初排先验不能混用。[历史名称对照](main-method.md#历史名称与版本差异)列出了各次实验的组合。

## 冻结定义

- 原报告语义检索为 A，完整功能假设检索为原 B（B0）。
- 候选范围：A Top50 与 B Top50 的去重并集；最终输出最多50个文件。
- 分数：`0.5*N(A) + 0.5*N(B) + 0.5*E`。
- `N(s)=clip((s-s50)/(s1-s50),0,1)`；不足50时使用末位，全同分时为零。
- E 沿用已验证实现：完整原报告body中的名称与修复前源码的函数/类声明匹配，按并集范围内IDF加权；路径/模块匹配、过滤规则和声明扫描器均冻结。
- 平局按 B 名次、A 名次、文件路径处理。
- 生成或检索依赖失败保留报告并计零，不回退到另一条路线；基础设施和完整性错误停止执行。
- 固定的是 `score_a0.5_e0.5` 组合，不是只在B Top50内改排序的消融版本。

[基线配置](../configs/baselines/current.json)指定了[版本定义与依赖校验和](../configs/baselines/ab_structure_v1.json)。该版本固定初排参数，未重新选参。

## 复算历史排名

从仓库根目录核对配置、实现和历史实验记录。`--check-only` 不调用模型，但会校验 `results/b_lightweight/20261122_v1/` 下的 7 份 JSON 文件。文件名和摘要列在[版本定义](../configs/baselines/ab_structure_v1.json)的 `files_sha256` 中。

```bash
python3 -B scripts/retrieval/run_current_baseline.py --check-only
```

已有 `results/b_lightweight/20261122_v1/` 中的 A/B 分数、结构特征和参考记录时，可将逐报告结果写入一个尚不存在的目录。

```bash
.venv/bin/python -B scripts/retrieval/run_current_baseline.py \
  --output results/baselines/ab_structure_v1_replay
```

脚本重建每条报告的初排结果，并与原实验中已核验的排名和指标核对。历史导出保存在[参考目录](../results/baselines/20261122_ab_structure_v1)。输出包括 `cases/*/result.json`、`samples.json`、`summary.json`、`protocol.json` 和 `verification.json`。这一步不调用模型，也不执行 C 阶段。

## 早期 500 / 1,794 条划分的结果

| 范围 | 总报告 | MAP@10 | Top10 | Top50 |
|---|---:|---:|---:|---:|
| 开发集 | 500 | 0.620474 | 91.60% | 97.60% |
| 固定参数后验证 | 1,794 | 0.622239 | 90.52% | 97.27% |
| 全量 | 2,294 | 0.621854 | 90.76% | 97.34% |

全量成功2,293、失败1条；失败计入分母。1,794条此前已被观察，不称作全新盲测集。相对旧融合的验证MAP差值为+0.070244，95%配对区间[+0.060016,+0.080623]，完整证据见[轻量改进研究](ab-experiments.md)与[补充配对检验](../results/b_lightweight/20261122_v1/robustness_vs_previous.json)。
