# BLRanker 与结构感知单路检索

**本分支新增[嵌入模型与测试文件对照](results/embedding/README.md)**。同一批 1,294 条 SWE 报告上，保留测试文件时 CodeXEmbed-400M 的 MAP@10 最高（58.51%）。排除后 Qwen3-Embedding-0.6B 最高（67.73%），与 CodeXEmbed 的差异未达显著。详见[六组排名与离线复核](docs/embedding-study.md)。

本分支用于文件级缺陷定位实验。原始缺陷报告检索最多 50 个非测试源文件，每个文件保留最相关的至多 3 个片段。BLRanker 用同一份 0.6B LoRA 适配器对片段独立评分，再对入围的前 10 个文件合并阅读。预测对象是修复路径，不能据此认定根因。

[实验进度与实际命令](EXPERIMENT_STATUS.md) · [完整复现说明](docs/blranker-reproduction.md) · [资产复用清单](docs/blranker-reuse.md) · [事先登记的判断与统计规则](docs/blranker-protocol.md) · [数据及监督审计](results/blranker/audit/table.md)

## 实验边界

- 固定 SWE-bench 训练 600、开发 400、测试 1,294，另有 GHRB 134 条。按修复前快照建库，保留全部原始修复标签和失败报告。
- S3 使用路径、类与函数签名。S0 和 S1 共用物理区间及重排文本。精确余弦与文件内 Max 产生候选，先验仅由最终候选归一化。
- Qwen3-Reranker-4B 是唯一教师。E1、E3、E5 共享一份采样记录，各训两个种子、三轮。主模型预先固定为 E5-20261203 第 3 轮。通用 0.6B、4B、8B 使用新版输入独立推理。
- 外部论文沿用本地适配的既有结果。原请求预算、历史追加预算与新增路径范围核验分别列示。新系统不发出改写或智能体请求。

## 快速入口

以下完整工作流需要本地数据和模型。准备路径和恢复方法见[复现说明](docs/blranker-reproduction.md)。实际进度以完成凭据为准。

```bash
bash scripts/blranker.sh --check
bash scripts/blranker.sh --status
bash scripts/blranker.sh --devices 0 1
```

|资料|位置|
|---|---|
|方法、训练、外部结果和统计配置|[blranker.yaml](configs/blranker.yaml)、[training-single-a.yaml](configs/training-single-a.yaml)、[blranker-external.json](configs/blranker-external.json)、[blranker-analysis.yaml](configs/blranker-analysis.yaml)|
|分块、共享监督、运行、回放和核验|[src/hyrer/single](src/hyrer/single) 与原有 retrieval、reranking、training、evaluation 模块|
|研究结果与逐报告数据|[results/blranker](results/blranker)，只在核验后记录为完成|
|全量向量、源码片段、逐块余弦与候选|`artifacts/work/`，备份在 `artifacts/single/cache/`|
|LoRA 权重、分差及逐报告 Max、Joint 和计时|`artifacts/single/{models,supervision,predictions}/`|

## 历史 HyRER

[原始 ABC 使用说明](README-HyRER.md)保留旧配置、权重及五个研究问题的入口。旧 `results/rq1` 至 `results/rq5` 的数值均属于历史实验。单路实验使用 `scripts/blranker.sh` 和上述独立配置。

许可证状态见 [LICENSE](LICENSE)。第三方模型、源码和数据遵循各自条款。
