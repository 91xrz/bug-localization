# 效率

```bash
python experiments/efficiency/summarize.py artifacts/predictions/*.json --output artifacts/timing.json
```

统计 `scripts/run.py` 输出的成功报告 C 评分秒数，失败数另外保留。该时间不包括 A/B 检索、假设生成、模型加载或失败案例。GPU 基准应固定硬件、精度、批次、预热和并发。正式原始计时、训练/开发拆分和显存见 [RQ5](../../results/rq5/table.md)，不得用 C 评分时间声称端到端延迟。
