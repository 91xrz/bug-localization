# HyRER

Hypothesis-guided Retrieval and Evidence Reranking for file-level bug localization.

HyRER 根据缺陷报告和修复前源码定位待修改文件：A 检索原始报告，B 生成功能假设并补充候选，C 用一个共享 LoRA 模型融合逐块 Max、同文件 Joint 和初排先验。

[方法](docs/method.md) · [正式实验与状态](docs/experiments.md) · [复现指南](docs/reproduction.md)

## 安装与快速核验

Python 3.12。先按机器环境安装 PyTorch，再安装本仓库依赖：

```bash
python -m pip install -r requirements.txt
python scripts/evaluate.py --check-tables
python scripts/preprocess.py --splits --output artifacts/splits
PYTHONPATH=src python -m unittest discover -s tests
```

公开 CSV、固定报告身份与表格核验不需要模型或 GPU。数据集、源码快照、基础模型、E5 适配器与逐例原始推理缓存需另行准备；本仓库不包含这些大文件。

## 正式版本

默认方法为 **HyRER ABC · E5**，种子 `20261203`，共享 Qwen3-Reranker-0.6B 适配器，β=0.25、λ=4、K=10。SWE 划分固定为 600/400/1,294；测试中 1 条上游失败计零。

| 划分 | 报告数 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 开发 | 400 | 0.739905 | 0.803874 | 0.722500 | 0.915000 | 0.942500 | 0.888635 |
| 测试 | 1,294 | 0.764178 | 0.826416 | 0.751932 | 0.921175 | 0.948223 | 0.889318 |

所有指标使用 [0,1]。开发集多次用于选型，测试集有 286 条参加过早期实验，因此不能称为全新盲测。

## 仓库结构

```text
configs/             默认推理、训练、评价配置和模型身份
data/splits/         固定 SWE 与 GHRB 报告清单
src/hyrer/           retrieval、hypothesis、reranking、training、evaluation
scripts/             preprocess.py、train.py、run.py、evaluate.py
experiments/         baselines、ablation、sensitivity、efficiency
results/rq1–rq5/     正式 CSV、逐例证据和统一生成的表格
docs/                method.md、experiments.md、reproduction.md
tests/               方法、评价和迁移回归测试
```

临时产物写到 `artifacts/`。`results/` 仅保存可版本控制的论文结果。`python scripts/evaluate.py --tables` 从证据表重建五个研究问题的统一表格，`--check-tables` 检查来源校验值和表格一致性。

| 研究问题 | 正式表格 |
|---|---|
| RQ1：与外部方法比较 | [效果与覆盖](results/rq1/table.md) |
| RQ2：路线、选块、C 组件与训练损失 | [消融](results/rq2/table.md) |
| RQ3：融合权重、深度、容量与生成器 | [敏感性](results/rq3/table.md) |
| RQ4：分项目与 GHRB Java 迁移 | [泛化](results/rq4/table.md) |
| RQ5：训练与推理成本 | [效率](results/rq5/table.md) |

LocAgent 已完成 2,294 条推理，并通过正式 1,294 条测试集的独立计分与凭据核验；测试 MAP@10 为 0.496333。该核验不等同于全量模型、源码和轨迹审计通过，详见[当前状态](results/status.json)。

目录组织参考同类论文公开仓库 [BLAgent](https://github.com/afifaniks/BLAgent)、[Agentless](https://github.com/OpenAutoCoder/Agentless)、[LocAgent](https://github.com/gersteinlab/LocAgent) 和 [GenLoc](https://github.com/seal-hub/Towards-Explorative-IRBL)，集中提供方法代码、固定配置、复现入口和结果。旧 500/1,794 条实验、双学生实现、NoF 与调用图创新、RRF/B40+A、搜索控制器和阶段记录保留在 Git 历史（清理前提交 `4a86f69`）。LocAgent 自身的图是对照方法的一部分，因此保留其最小适配。

许可证尚未指定，见 [LICENSE](LICENSE)。第三方实现、模型和数据各自遵守原作者的条款。
