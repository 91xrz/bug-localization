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
