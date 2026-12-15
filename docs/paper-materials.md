# 论文证据与复现材料

首页和导航见[文档索引](README.md)，正式结论见[实验总览](experiment-overview.md)。本页对应HyRER论文主张、冻结模型、实验结果和需另行备份的机器证据。

## 正文论证与稳定结果

| 论文部分 | 主要材料 | 复现接口 |
|---|---|---|
| 方法定义与版本边界 | [A+B+C主方法](main-method.md) | `configs/baselines/current.json`、`configs/baselines/current_reranking.json` |
| 数据、标签与指标 | [数据集](datasets.md)、[评测](evaluation.md) | `configs/experiments/selections/`中的冻结身份清单及冻结包 `splits/` |
| A/B候选、C重排与消融 | [A/B实验](ab-experiments.md)、[C实验](c-experiments.md) | 各冻结实验配置及本地原始逐例结果/审计 |
| 正式两阶段蒸馏 | [BLRanker报告](blranker-distillation.md)、[冻结推理配置](frozen-distilled-baseline-20261204.md) | 冻结包`manifest.json`、`inference.json`、`splits/`、`predictions/index.json` |
| B生成器敏感性 | [五模型对照](b-generator-experiments.md) | 两轮生成/检索配置及配对`comparison.json` |
| 参数与跨数据集 | [系数泛化](coefficient-generalization.md)、[GHRB迁移](ghrb-external-20261203.md) | 冻结开发/验证身份、逐例分数和独立审计 |
| 外部基线 | [SWE结果表](external-baselines.md#5-本地-swe-实测)、[历史500条配对表](external-comparison-500.md)、[IGSIL对照表](igsil-baseline.md) | 逐例运行产物、模型/源码身份、失败记录与审计 |

## 只读复核

在项目根目录运行。首轮核验只读取现有资料，使用 CPU，不生成新预测。

```bash
.venv/bin/python -B scripts/retrieval/run_current_baseline.py --check-only
.venv/bin/python -B scripts/experiments/run_current_reranking.py --check-only
.venv/bin/python -B scripts/analysis/verify_distilled_predictions.py
```

- A+B 登记在 [current.json](../configs/baselines/current.json)。需要逐例复算时，给同一入口指定 `--output` 和不存在的目录，去掉 `--check-only`。复算会核对原始分数、结构特征、排名和分组指标。
- C 登记在 [current_reranking.json](../configs/baselines/current_reranking.json)。第二条校验完整包，第三条包含第二条校验，并核对 15 个预测组的模型、关联 Max 来源、前十融合和指标。仅做一次完整复核时可跳过第二条。模型重推理使用[单独的输入及先验](frozen-distilled-baseline-20261204.md)。
- [归档验收](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/archive_validation.json)、[预测索引](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/predictions/index.json)和[分组对照](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/comparison.json)对应 `full_distilled_0p6b_20261204_v1`。更改实现、参数或输入时另建版本，保留原始指纹和审计。
- [外部主表](external-baselines.md#5-本地-swe-实测)按原始数据行、仓库、issue 和修复前提交取相同范围。只用通过审计的终态。历史 500 条分析按[配对报告](external-comparison-500.md#产物与复算)重建。

## 离线回归

外部方法的依赖版本不同。已有项目环境和各方法依赖目录时，在 Bash 中逐模块使用独立进程。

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

## 资产和历史版本

Git 跟踪源代码、冻结配置、身份清单和说明。`results/`、`datasets/`、`models/`、`repos/`、`cache/`、`.runtime/` 和 `.venv/` 独立维护。本机前五项为符号链接。迁移时要备份实际数据，包括冻结包、训练监督、逐例预测、服务身份、提示和响应、独立审计及检查点。没有这些文件时可阅读版本说明和运行部分单元测试，无法核对完整实验。

历史试验脚本、报告生成器与旧版文档可从 `2634a68` 或 `7f56411` 按路径查阅。用 `git show 2634a68:docs/top50-complementarity.md` 读取旧文件。旧报告生成器按当时的文档路径写入，仅在单独导出的对应版本使用。相关工作与数据发布许可见[外部方法](external-baselines.md)，退役运行和历史清单见[本地归档映射](blaze-archive.md)。
