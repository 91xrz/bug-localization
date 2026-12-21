# 效率与绘图

## 新 A 单路计时

在同一个修复前快照上分别测 A 和 A + E5。两条命令均调用与 `scripts/preprocess.py --single-route` 相同的索引、精确余弦和选块逻辑。传入的配置和适配器应与对应的预测运行一致。

```bash
python experiments/efficiency/single_a.py --report data/report.txt --repository data/source --output artifacts/single-a/time-a.json
python experiments/efficiency/single_a.py --report data/report.txt --repository data/source --adapter artifacts/single-a/e5/epoch3 --output artifacts/single-a/time-e5.json
```

每次调用先建好文档向量索引，用同一条报告预热一次，再实测一次。实测绕过查询向量缓存，重新计算检索和重排分数。输出包含后端、A 的路径与块 ID、先验、最终排名、查询编码和检索耗时、总耗时。加载适配器并有候选时还会记录 Max、Joint 和融合耗时。单次检查可核对输入与排名，正式汇总需覆盖相应实验的全部报告。

## 旧 ABC 在线请求和固定输入重排

```bash
python experiments/efficiency/plan.py
python experiments/efficiency/plan.py --bundle artifacts/hyrer_abc_e5_v1
python experiments/efficiency/plot.py
```

第一条只用固定清单、原始成功状态和[实验配置](inference.json)，在 `artifacts/efficiency-plan.json` 输出请求顺序、预热位置与两轮重排名单。第二条可选，需原始冻结包（含 `manifest.json`、`inputs/` 和 `predictions/test/cases/`），会重放冻结 E5 的逐块和联合分数，核对 192 条测量输入和 3 条预热输入的文本摘要。第三条从已发布 CSV 在 `artifacts/figures/` 下重建 RQ3 与 RQ5 图表（依赖 Matplotlib 3.11.2）。

- [在线请求](../../results/rq5/online-audit.json)使用同一 GPU 常驻三个模型。两组各预热 3 条，再按打乱的报告顺序交替先后。计时包括模板、生成、两路编码、CPU FP32 精确余弦检索、组装、重排和融合。显存为 PyTorch 已分配峰值。`total` 仅计成功请求，`total_all` 包括生成失败的尝试。阶段与子阶段不可重复相加。
- [同负载重排](../../results/rq5/matched-audit.json)从有效输入按项目比例用最大余数法分配名额，项目内无放回抽样。所有模型使用相同的逐块文本和冻结 E5 的 Max 前十联合文本，Max/Joint 批量为 8/4。第二轮反转模型及报告顺序。先在每份报告内平均，再计算均值、中位数、P95 和耗时比。

汇总表见 [RQ5](../../results/rq5/table.md)，完整重做边界见[复现指南](../../docs/reproduction.md#重做模型实验)。
