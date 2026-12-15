# HyRER 文件级缺陷定位

HyRER 从报告和修复前源码生成文件排名。A 用原报告检索，B 从报告生成功能推测并独立检索。两路候选经结构匹配初排后，C 用 BLRanker 对代码块和文件内联合证据评分。

在 SWE 的 1,294 条冻结测试报告上，完整蒸馏的 MAP@10 为 **0.732448**，Top‑1 为 **72.604%**。两个训练种子按指标取均值，失败计零。该划分来自已观察语料。详见[正式结果](docs/experiment-overview.md)与[划分及指标](docs/evaluation.md)。

## 首次使用

从项目根目录运行。核心包位于 `src/`，依赖清单见 [requirements.txt](requirements.txt) 和 [环境配置](configs/environment/)。新环境可先创建 Python 3.12 虚拟环境并按所用平台安装依赖。外部方法另有版本限制，见[复现指南](docs/paper-materials.md)。

```bash
PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_frozen_reports.py' -v
```

上述单元测试使用小型样例。服务器上已准备实验资产时，可继续做离线核验。

```bash
.venv/bin/python -B scripts/retrieval/run_current_baseline.py --check-only
.venv/bin/python -B scripts/analysis/verify_distilled_predictions.py
```

第一条校验 A+B 注册和依赖指纹。第二条校验 BLRanker 冻结包、模型和推理配置，并从保存的分数重算全部 11,470 份预测。实际生成与检索还需要数据、修复前快照、模型和 Elasticsearch，均需单独准备。

## 阅读顺序

1. [主方法与版本](docs/main-method.md)说明候选、选块、评分与阶段边界。
2. [实验总览](docs/experiment-overview.md)给出正式结论和未完成范围，[外部方法](docs/external-baselines.md)列出两个数据范围的主表。
3. [复现材料](docs/paper-materials.md)对应数据、配置、脚本与原始证据。[目录说明](docs/project-layout.md)和[专题索引](docs/README.md)提供代码及研究问题入口。
