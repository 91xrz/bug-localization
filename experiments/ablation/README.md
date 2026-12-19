# 正式消融

```bash
python experiments/ablation/run.py --input artifacts/raw.json --route AB --blocks C1 --output artifacts/c1.json
python scripts/run.py --input artifacts/c1.json --output artifacts/c1-scores.json
python experiments/ablation/run.py --input artifacts/input.json --scores artifacts/scores.json --output artifacts/components.json
```

路线取 A、A_filtered、B 或 AB，选块取 C1（A 前三）、C2（B 前三）、C3（A 第一加 B 补至三）。A 不作测试路径过滤；A_filtered 使用与 B 相同的过滤和补位。不同路线/选块需要从完整相似度和完整证据重建，不能只传主线截取后的块。即使 B 失败，A 对照仍需要独立保留的报告 query、A 分数和源码证据。

各方法独立完整组批评分。固定分数的 C 组件消融只重排同一 Max 前十，包括 z、u、p、z+4p、.75z+.25u、.25u+4p 和 E5。E1/E3/E5/E6 训练目标由 `scripts/train.py` 的 `objective` 选择。表格见 [RQ2](../../results/rq2/table.md)。
