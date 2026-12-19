# E5 补充实验复算

[结果索引](README.md) · [运行入口](../../scripts/experiments/run_e5_supplement.py) · [冻结登记](../../configs/baselines/current_abc.json)

在仓库根目录运行。仅核对公开表格时无需模型和本地实验目录。

```bash
.venv/bin/python -B tests/test_e5_supplement.py
.venv/bin/python -B tests/test_frozen_abc.py
```

完整仓库测试还涉及其他基线的独立依赖目录。当前机器上，测试发现期间会有旧版解析器目录进入搜索路径。全套测试先加载[项目指定版本](../../requirements.txt)的 `tree_sitter`，保留各基线环境原样。

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -B - <<'PY'
import tree_sitter
import unittest

suite = unittest.defaultTestLoader.discover("tests")
result = unittest.TextTestRunner().run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
PY
```

## 完整复算

有本地实验资产时，`results/e5_supplement/v1/` 存放冻结分数复算、历史对照、增量评分、GHRB 和抽查记录。`results/e5_supplement/v2/` 存放 **SWE 新增 GPU 对照的正式独立评分**。两版共用相同输入，在各自目录逐条保存分数、输入指纹和排名。[数值复核](numerics/README.md)说明两版的用途和差异。E5 登记、原始报告清单及上游缓存均保留原样。

如已有全部本地结果，只需第一条命令。它禁用 GPU，重新汇总两版评分、分项目统计、历史结果、计时和抽查，逐字节核对公开 CSV、JSON、SVG 的内容及文件清单。

```bash
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --check-tables

# 单独重放某一版的本地表格
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --replay results/e5_supplement/v1/analysis
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --native --replay results/e5_supplement/v2/analysis
```

从已有冻结包、上游生成与检索记录、历史实验和模型开始，依次运行下列命令。运行新推理得到的计时和原始记录文件摘要会变化，核对同一批预测才适用上面的逐字节检查。

```bash
# v1 先复算 P0、整理历史容量表，再在物理 GPU 0、1 上按报告分片
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --last legacy
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --first routes

# 对每个项目抽两条独立评分，等待两个进程均成功
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B scripts/experiments/check_e5_batches.py --score E5 &
first=$!
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -B scripts/experiments/check_e5_batches.py --score 8B && wait "$first"

# v2 对五组新增对照做全量独立评分并核对抽查记录
.venv/bin/python -B scripts/experiments/run_e5_supplement.py --native
```

`--first` 和 `--last` 按下表选择起止阶段，默认从头到尾。`--native` 仅含 routes、blocks、depth、capacity、generators，分别要求相同阶段的 v1 逐报告记录、分析表和独立抽查记录。已单独完成起始阶段 GPU 评分时，`--first-scored` 从该组的 CPU 复核开始。中断后可从当前阶段复跑，读取已核验记录。表格在 `analysis/<阶段>/`，日志在 `logs/`。现有表格只接受完全相同的结果。校验失败、身份不符或缺失终态记录会停止汇总。重放时使用生成分数时的脚本版本。

| 阶段 | 复算内容和输入 |
|---|---|
| p0 | [组件、网格、外部方法、项目与日志](../../scripts/analysis/e5_supplement.py)。需要本地 E5 冻结包、七份外部逐报告记录以及训练、调度日志。[来源清单](p0/protocol.json) |
| legacy | [B0 历史分组](../../scripts/analysis/e5_legacy.py)。[原始输入和审计](legacy/sources.json) |
| routes | [准备单路与选块输入](../../scripts/experiments/prepare_e5_views.py)。需要冻结包的两路全量相似度，以及原始 S0 索引和修复前 AST64 证据。 |
| blocks | 固定 AB 候选和先验，计算 A 前三、Q0 前三。v1 另读取上一步的已验证同输入分数。 |
| bounds | 只读冻结 C 分数，复算 T=12 和 η=.5。 |
| depth | 固定 Max。v1 仅补第 11 至 50 名的 Joint。v2 分别对前 20、前 50 完整评分，并复算有无 Max 筛选的对照。 |
| capacity | [重排器容量](../../scripts/experiments/e5_capacity.py)。需要 E0、E4 冻结包、旧 8B 审计和对应输入、新输入及本地 Qwen3-Reranker-8B。 |
| generators | [生成器替换](../../scripts/experiments/e5_generators.py)。需要两轮生成记录、完整检索排名、修复前快照及代码块。 |
| ghrb | [Java 迁移](../../scripts/experiments/e5_ghrb.py)。需要 GHRB 134 条的生成、检索、源文件快照及六法审计。 |

## 单项分析

以下单项命令便于检查某张表，输出需指定新路径。[权重敏感性图](../../scripts/analysis/plot_e5_weights.py)读取开发网格。[配对效果图](../../scripts/analysis/plot_e5_effects.py)读取八张公开的配对表，使用各表原有的 Holm 校正结果。两图均随 `--check-tables` 在临时目录重建后核对。

```bash
# 两个种子和两档蒸馏权重的训练成本，以及测试四个分片的评分耗时
.venv/bin/python -B scripts/analysis/e5_supplement.py --training-search --output results/e5_supplement/costs_replay

# 开发和测试分数上的六个历史有界化公式
.venv/bin/python -B scripts/analysis/analyze_e5_views.py bounds-history --output results/e5_supplement/bounds_history_replay

# 两种组批方式的抽查记录
.venv/bin/python -B scripts/experiments/check_e5_batches.py --analyze results/e5_supplement/batch-check.csv
```

[外部稳健性检查](../../scripts/analysis/e5_robustness.py)单独运行，使用 P0 表中的同一份外部输入。输出需指定新路径。

```bash
.venv/bin/python -B scripts/analysis/e5_robustness.py --output results/e5_supplement/robustness_replay
```

[逐项目区间、逐个排除项目和项目等权检验](../../scripts/analysis/e5_projects.py)只读取公开 AP 表，独立输出图和两份 CSV。图中逐项区间对各项目单独按报告重采样 20,000 次。项目等权统计量的双侧检验枚举全部符号组合。

```bash
.venv/bin/python -B scripts/analysis/e5_projects.py --output results/e5_supplement/projects_replay
```

[Max 筛选与融合分](../../scripts/analysis/e5_max_gate.py)的单独命令只复算 v1 增量对照。正式表由 v2 的 depth 阶段调用相同排序函数生成，K=10 和 K=50 使用各自完整批次的 Joint 分数。

```bash
.venv/bin/python -B scripts/analysis/e5_max_gate.py --output results/e5_supplement/gate_replay
```

[固定 Joint 分数的深度复核](../../scripts/analysis/e5_depth_effects.py)只读 v2 的 depth 记录和冻结分数。把每份联合分按所有适用深度分别截取前缀，单列七项事后配对。

```bash
.venv/bin/python -B scripts/analysis/e5_depth_effects.py --output results/e5_supplement/depth_fixed_replay
```

[旧生成器统一重算](../../scripts/analysis/e5_legacy_generators.py)需要在 generators 输入已准备好之后执行，以校验新旧 B 用到相同的生成记录。旧结果读取两轮实验各自的逐报告双种子最终排名。

```bash
.venv/bin/python -B scripts/analysis/e5_legacy_generators.py --output results/e5_supplement/old_generators_replay
```

## 分数复用和复核

正式表使用[独立评分](../../scripts/experiments/score_e5_native.py)和[重放分析](../../scripts/analysis/analyze_e5_native.py)。每条报告的每个新增方法独立按文本长度稳定排序，E5 的 Max / Joint 批量为 16 / 8，8B 为 4 / 2。每个对照在还原输入顺序后单独构造 Max 前十，按该方法的实际分数重排。深度实验只重算变化的 Joint。相同输入的已冻结整组对照保持原样。每张正式表都保留逐报告 AP、失败状态、配对统计、运行摘要和计时，另附相对增量版的差异。

[增量评分](../../scripts/experiments/score_e5_views.py)在同一模型、同一报告查询和同一评分阶段内复用逐项分数。Max 按带有路径和文本内容的块 ID 匹配，Joint 按完整拼接文本的摘要匹配。对每种方法分别按其实际候选计算文件 Max，以输入顺序破平，再从各自的前十生成 Joint 输入。缓存只节省相同证据的前向计算。旧初排名次、先验、Max 前十和最终排名均不用于新候选的决策。GHRB 全量重算 E5 分数。

增量版复用已记录的单项 logit，新增项的物理批次与整组独立运行可能不同。BF16 会受批次填充和计算顺序影响，不能保证两种组批方式逐位一致。增量耗时不用于比较模型速度。P0 开销表使用原冻结实验的完整计时，v2 的计时表按新增方法单列。所有耗时只针对各自评分阶段。

[重建与配对脚本](../../scripts/analysis/analyze_e5_views.py)先验证输入、模型、评分记录和冻结来源，再从逐块分构造 Max、从拼接分重排。K=10 必须逐条复现冻结排名。检索阶段另与原始 [A/B 测试 AP](../ab-test/ap.csv) 对齐，按全量位置关联。所有模型输出只允许明确成功或已核验的上游失败。

## 独立整批复核

[整批评分脚本](../../scripts/experiments/check_e5_batches.py)在每个项目内将全量位置 i 按字符串 `20261218:i` 的 SHA-256 从小到大排列，取前两条。共 24 条，抽取过程不看标签或效果。单路、固定选块、生成器及 8B 各自整批推理，K=20、50 独立组批评估全部 Joint。C3 对照须逐分复现冻结结果。每个新增方法的全量独立评分还会与该方法的 24 条抽查逐项比对，若有分数或排名差异，停止汇总。抽查过程不更换模型、权重或候选。
