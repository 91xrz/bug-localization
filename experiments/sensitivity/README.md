# 参数、容量与生成器

```bash
python experiments/sensitivity/run.py --input artifacts/input.json --scores artifacts/scores.json \
  --beta 0 .25 .5 1 --prior-weight 0 2 4 8 --output artifacts/weights.json
```

权重可在固定原始分数上复算。增大 K 必须修改 `fusion.head` 后重新调用 `scripts/run.py`，完整评分新的 Joint 前缀，不能把缺失 Joint 分数当成零。容量替换需同时修改 `reranking.model_path`、模型对应的组批预算，并加 `--base` 使用无适配器的基础模型；E5 与原始模型是不同实验臂。生成器替换需重新生成假设、完整检索和重排，保留该生成器自身失败样本。

冻结表包括独立推理、固定 Joint 分数深度对照、共同成功生成器分析，范围必须分列。详见 [RQ3](../../results/rq3/table.md)。新实验使用单独配置与 `artifacts/` 目录，正式测试结果不用于重新选参。

加 `--normalization` 重放固定 T=12 中心截断与 η=.5 的逐项 min-max；后者用精确有理数保持同分顺序。加 `--full-scores artifacts/k50.json` 比较 Max 筛选、Joint 全候选和保留原系数的移除消融。

非默认生成器保留原生模板、EOS、BF16 与显式 greedy 参数：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/sensitivity/generate.py --arm mistral7b \
  --report data/report.txt --output artifacts/mistral.json
```

成功时另写 `artifacts/mistral-hypothesis.json`，传给预处理的 `--hypothesis`。Mistral、Qwen2.5-Coder 使用单 GPU；Gemma 固定双 GPU、Qwen2.5-7B 指定 GPU1，设备规则与模型路径见 [generators.json](generators.json)。模型超限、截断或无效 JSON 输出失败记录；基础设施错误直接停止。

## 蒸馏训练参数

按[单因素设计](distillation.json)生成可用于 `scripts/train.py` 的 YAML 文件和 `checkpoints.json`。只生成配置时无需模型。下面的例子用[已准备的监督数据](../../docs/reproduction.md#3-单适配器训练)训练参考组。

```bash
python experiments/sensitivity/distillation.py
python scripts/train.py --data artifacts/supervision.json \
  --config artifacts/distillation/reference-20261203.yaml \
  --output artifacts/distillation/reference-20261203
```

全新训练共用 20 份配置。每个种子的参考组连续训练 5 轮，检查点覆盖第 1 至 5 轮。其余 9 组各训练 3 轮，固定训练对、教师分数和 α/r=2。按清单将 28 个适配器分别传给 `scripts/run.py --adapter`，在相同的 400 份开发输入上执行完整 Max 和 Joint。评价指定 `--split validation`。两个种子的指标等权平均。

[已发布的实验](../../results/rq3/sensitivity-seeds.csv)复用了 8 个历史验证点，参考组从第 3 轮的第 444 步恢复优化器和随机状态续训。其余 20 个验证点来自新增训练。[原始训练记录和复现说明](../../docs/reproduction.md#重做模型实验)给出了历史检查点要求。
