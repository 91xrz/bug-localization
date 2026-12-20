# 效率

```bash
python experiments/efficiency/summarize.py artifacts/predictions/*.json --output artifacts/timing.json
```

统计 `scripts/run.py` 输出的成功报告 C 评分秒数，失败数另外保留。该时间不包括 A/B 检索、假设生成、模型加载或失败案例。GPU 基准应固定硬件、精度、批次、预热和并发。正式原始计时、训练/开发拆分和显存见 [RQ5](../../results/rq5/table.md)，不得用 C 评分时间声称端到端延迟。

## 在线请求和固定输入重排

```bash
python experiments/efficiency/plan.py
python experiments/efficiency/plan.py --bundle artifacts/hyrer_abc_e5_v1
```

第一条只用固定清单、原始成功状态和[实验配置](inference.json)，在 `artifacts/efficiency-plan.json` 输出请求顺序、预热位置与两轮重排名单。第二条可选，需原始冻结包，含 `manifest.json`、`inputs/` 和 `predictions/test/cases/`。它会重放冻结 E5 的逐块和联合分数，核对 192 条测量输入和 3 条预热输入的文本摘要。

- [在线请求](../../results/rq5/online-audit.json)使用同一 GPU 常驻三个模型。两组各预热 3 条，再按打乱的报告顺序交替先后。计时包括模板、生成、两路编码、CPU FP32 精确余弦检索、组装、重排和融合。显存为 PyTorch 已分配峰值。`total` 仅计成功请求，`total_all` 包括生成失败的尝试。阶段与子阶段不可重复相加。
- [同负载重排](../../results/rq5/matched-audit.json)从有效输入按项目比例用最大余数法分配名额，项目内无放回抽样。所有模型使用相同的逐块文本和冻结 E5 的 Max 前十联合文本，Max/Joint 批量为 8/4。第二轮反转模型及报告顺序。先在每份报告内平均，再计算均值、中位数、P95 和耗时比。

[复现指南](../../docs/reproduction.md#重做模型实验)提供原始索引准备、在线生成与计时程序。重做计时需保留独立生成、同步 GPU 和索引预加载的边界。
