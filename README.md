# HyRER：文件级缺陷定位

HyRER先用原始缺陷报告A与报告生成的功能推测B分别检索修复前源码，再将候选合并并按结构分数初排，最后以代码证据C重排。当前正式C为冻结的两阶段蒸馏Qwen3-Reranker-0.6B。核心公式、输入边界和版本定义见[方法说明](docs/main-method.md)。

## 快速开始

```bash
source .venv/bin/activate
python -m pip check
PYTHONPATH=src python -B -m unittest discover -s tests -p 'test_frozen_distilled_baseline.py' -v
.venv/bin/python scripts/retrieval/run_current_baseline.py --check-only
.venv/bin/python scripts/experiments/run_current_reranking.py --check-only
```

首个校验A+B注册及代码哈希；第二个校验BLRanker冻结包的清单、模型和推理入口。实际运行需要本地数据、源码快照、模型及Elasticsearch；这些资产不随Git分发。

## 项目入口

- [实验总览](docs/experiment-overview.md)：正式结果、实验边界和待办状态。
- [复现材料](docs/paper-materials.md)：论文证据、冻结版本和需要另行备份的实验资产。
- [数据与评价](docs/datasets.md)、[指标定义](docs/evaluation.md)。
- [实验及代码索引](docs/README.md)、[目录说明](docs/project-layout.md)。

当前冻结C版本`full_distilled_0p6b_20261204_v1`在相同1,294条测试集上，完整蒸馏MAP@10为0.732448、Top1为72.604%；原始0.6B及仅Max蒸馏分别为0.691513、0.724345 MAP。该划分来自已观察SWE语料，不是全新盲测。其余正式结果按各自数据、失败分母和模型适配说明分别报告。

近期B阶段实验与GHRB扩展仍在工作区，包括生成器替换、GHRB BM25、HyRER及GenLoc相关实现；状态以各自配置和运行产物为准。清理历史文件前均先核对当前入口和活动实验，不因旧论文清单将其视为废弃。

数据来源、相关工作与共享动态分块引用保留。已退役BLAZE专用实现的代码快照和约3.05GB历史产物另行本地归档，见[清理记录](docs/blaze-archive.md)。本次清理前完整工作区可从`codex/backup/pre-slim-20261214`或本地归档包恢复；不会自动推送任何更改。
