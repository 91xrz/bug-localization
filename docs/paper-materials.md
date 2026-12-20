# 论文实验复现说明

[实验总览](experiment-overview.md)汇总主要结论，[实验索引](README.md)按研究问题列出各次实验。复现时先确定比较的是哪一版 B、哪组报告，以及要从逐例得分、已存排名还是原始输入开始。

| 复现目标 | 所需材料 | 可以核对的内容 |
|---|---|---|
| 复算开发集结果 | 仓库内的 [CSV](rghr/v3/cases.csv) 和 [SWE 划分](../configs/experiments/swe_protocol_v1.json) | 400 条报告的 B、AB、ABC 平均得分 |
| 重建排名与指标 | 对应实验的本地检索结果、分数或冻结包 | 候选、排序、分组和失败计分 |
| 重新运行模型 | 数据集、修复前源码、模型、检索服务和对应版本的依赖 | 从报告生成假设、检索、重排及评测 |

以下 Bash 命令从仓库根目录运行。示例使用 Python 3.12，`.venv/bin/python` 指向安装了相关依赖的虚拟环境。文档中指向 `results/` 的链接仅在备有相应实验文件时可用。

## 复核现行 ABC 基线

[现行版本](frozen-abc/README.md)的唯一权重为 E5、种子 20261203。前两条命令仅需要仓库文件，第三条从本地冻结包的两路原始相似度重建开发集与测试集的 A、B、AB、ABC 排名。阶段分数见[复算记录](frozen-abc/replay.json)。

```bash
.venv/bin/python -B scripts/experiments/run_current_abc.py --check-config
.venv/bin/python -B tests/test_frozen_abc.py
.venv/bin/python -B scripts/experiments/run_current_abc.py --replay
```

## 复核补充实验

[蒸馏超参数与推理对照](e5-additional/README.md)提供两种复核方式。使用仓库内逐报告表可以复算双种子开发集指标、提示词差值和两项计时。具备训练对、模型和代码索引时，可以[从原始输入重跑](e5-additional/reproduction.md)。

[分阶段复现命令](e5-supplement/reproduction.md)说明公开表核验、CPU 缓存复算、GPU 独立评分和断点恢复。新结果写入独立目录。[数值复核](e5-supplement/numerics/README.md)保留增量结果，原有 B0、E3、双种子结果见[旧结果索引](e5-supplement/legacy/README.md)。

[LocAgent 测试集核验](locagent-full-swe-20261211.md#测试集核验复算)检查固定的 1,294 条报告与已存预测，再导出统一 @10 指标。[测试汇总](locagent/test1294.json)、[逐报告指标](locagent/test-cases.csv)与[核验凭据](locagent/verification.json)记录本次范围，原始模型预测和全量审计状态保持不变。

## 复核共享 LoRA

[原 E0–E4 五组对照](shared-lora/README.md)使用 UnionPlainClip 和在开发集选定的单一种子。训练与测试的入口为 [control_shared_lora.py](../scripts/experiments/control_shared_lora.py)。拿到本轮冻结包后，以下命令会校验模型与输入，再从原始分数重建 6,470 份测试预测。

```bash
.venv/bin/python -B scripts/experiments/run_frozen_shared_lora.py --replay
```

## 复算开发集结果

仅需 Python 标准库。先核对 SWE 划分，再将 [第三轮逐报告得分](rghr/v3/cases.csv) 中的开发样本与清单对齐。表中 ABC 的 AP@10 已在每条报告内对两个训练种子取均值。

```bash
python3 -B scripts/experiments/swe_protocol.py --check-only
PYTHONPATH=src python3 -B - <<'PY'
import csv
from statistics import fmean
from bug_localization.swe_protocol import SWEProtocol

with open("docs/rghr/v3/cases.csv", encoding="utf-8-sig") as f:
    rows = [r for r in csv.DictReader(f) if r["划分"] == "validation"]
expected = SWEProtocol().reports("validation")
assert len(rows) == len(expected) == 400
assert sorted(int(r["报告位置"]) for r in rows) == [r["position"] for r in expected]
for method in ("B0", "NoF", "UnionClip", "UnionPlainClip"):
    for stage in ("B", "AB", "ABC"):
        column = f"{stage}_{method}_AP10"
        print(method, stage, f"{fmean(float(r[column]) for r in rows):.6f}")
PY
```

UnionPlainClip 的三项 MAP@10 依次为 **0.641248、0.692363、0.728522**。完整对照见[第三轮结果](rghr/v3/README.md)。这里从已保存的 AP@10 求均值，未重新计算单条报告的排名或 AP。该表只记录 B 选型。现行 E5 的 1,294 条测试记录见[补充实验逐例得分](shared-lora-mixed/test-cases.csv)中的 `E5_20261203_*` 列。

## 核对划分和实现

以下检查使用仓库中的配置、代码和测试样例，无需模型、GPU 或本地实验数据。清单导出与新排名计分见[评测协议](evaluation.md#获取清单与复核)。

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_swe_protocol.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests -p 'test_frozen_reports.py' -v
```

以下命令校验[定稿 B 的配置](../configs/baselines/current_b.json)与实现，另需安装[依赖清单](../requirements.txt)中的 NumPy。

```bash
.venv/bin/python -B scripts/retrieval/run_current_b.py --check-only
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_current_b.py' -v
```

## 从本地文件复核排名

以下检查均在 CPU 上读取已有文件，可按所备材料分别运行。

| 命令参数或脚本 | 本地输入 | 复核范围 |
|---|---|---|
| `--verify-reference` | `results/rghr/v1/` 的训练与开发清单、`results/rghr/v3/` 的输入和排名、`results/b_lightweight/20261122_v1/inputs/` | 逐例重建 UnionPlainClip 的 B、AB 和先验，共 600 条训练、400 条开发报告 |
| `run_current_baseline.py --check-only` | `results/b_lightweight/20261122_v1/` 下的 7 份记录 | 校验[历史 A+B](current-baseline.md) 的配置、实现及原实验文件指纹 |
| `--verify-source` | BLRanker 冻结包的 `manifest.json` 和 `splits/` | 2,294 条报告的原始划分、重复分组与标签 |
| `verify_distilled_predictions.py` | 完整的 [BLRanker 冻结包](frozen-distilled-baseline-20261204.md)，含模型、输入和预测 | 校验模型与配置，从原 B 的已存分数重建 15 组、11,470 份预测及其指标 |

```bash
.venv/bin/python -B scripts/retrieval/run_current_b.py --verify-reference
.venv/bin/python -B scripts/retrieval/run_current_baseline.py --check-only
.venv/bin/python -B scripts/experiments/swe_protocol.py --verify-source
.venv/bin/python -B scripts/analysis/verify_distilled_predictions.py
```

冻结包位于 `results/frozen_baselines/full_distilled_0p6b_20261204_v1/`，包含[校验记录](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/archive_validation.json)、[预测索引](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/predictions/index.json)和[分组结果](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/comparison.json)。只校验包内容可运行 `.venv/bin/python -B scripts/experiments/run_current_reranking.py --legacy --check-only`。完整预测复核已包含这一步。

## 从原始输入运行实验

1. 按[数据修订与标签](datasets.md)准备报告和源码。SWE 使用格式化版的 `body` 和对应的修复前提交。按[固定划分](evaluation.md)取样，保留原数据行号。
2. 按[环境配置](../configs/environment/)和[依赖清单](../requirements.txt)准备模型与检索服务。按[检索设置](semantic-retrieval.md)生成 AST64 代码块，分别检索原报告和完整功能假设，保留两路完整文件排名和块分数。
3. 按[定稿 B](current-b.md)生成候选和初排先验。按[三阶段方法](main-method.md)选块，使用[共享 LoRA](shared-lora/README.md)进行 Max 和 Joint 评分。若重现第三轮 B 选型，则使用两个种子的[历史 BLRanker](frozen-distilled-baseline-20261204.md)，并按新候选重建受影响的输入与分数。历史冻结包自带的输入只复现原 B。
4. 按[评测协议](evaluation.md)计分。共享 LoRA 报告单一种子，历史双种子实验对各自指标取均值。外部方法的模型、调用预算和输出长度见[对比实验](external-baselines.md)。

[第三轮运行记录](rghr/v3/reproduction.md)列出选型实验的实际命令和所依赖的前两轮缓存。[蒸馏实验](blranker-distillation.md)另列教师分数、训练监督和检查点选择。原始数据、源码快照、模型、缓存和逐例运行文件均需另行准备，仅克隆仓库无法重跑全部实验。

## 离线回归与历史版本

外部方法使用不同版本的依赖。已有实验环境和各方法依赖目录时，可在 Bash 中逐模块运行测试。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for file in tests/test_*.py; do
  deps=src
  if [[ $file == tests/test_genloc_*.py ]]; then
    deps=src:.runtime/genloc-deps:.runtime/rrl-deps:.runtime/igsil-deps
  fi
  PYTHONPATH="$deps" .venv/bin/python -B -m unittest discover -s tests -p "${file##*/}" || exit 1
done
```

历史脚本、报告生成器与旧文档可按路径查阅提交 `2634a68` 或 `7f56411`，例如 `git show 2634a68:docs/top50-complementarity.md`。旧生成器会写入当时的文档路径，复跑时使用对应版本的单独目录。另见[历史 500 条配对复算](external-comparison-500.md#产物与复算)和 [BLAZE 归档](blaze-archive.md)。
