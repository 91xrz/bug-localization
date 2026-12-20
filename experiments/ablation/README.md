# 正式消融

```bash
python experiments/ablation/run.py --input artifacts/raw.json --route AB --blocks C1 --output artifacts/c1.json
python scripts/run.py --input artifacts/c1.json --output artifacts/c1-scores.json
python experiments/ablation/run.py --input artifacts/input.json --scores artifacts/scores.json --output artifacts/components.json
```

路线取 A、A_filtered、B 或 AB，选块取 C1（A 前三）、C2（B 前三）、C3（A 第一加 B 补至三）。A 不作测试路径过滤；A_filtered 使用与 B 相同的过滤和补位。不同路线/选块需要从完整相似度和完整证据重建，不能只传主线截取后的块。即使 B 失败，A 对照仍需要独立保留的报告 query、A 分数和源码证据。

各方法独立完整组批评分。固定分数的 C 组件消融只重排同一 Max 前十，包括 z、u、p、z+4p、.75z+.25u、.25u+4p 和 E5。E1/E3/E5/E6 训练目标由 `scripts/train.py` 的 `objective` 选择。表格见 [RQ2](../../results/rq2/table.md)。

## 功能假设与普通改写

两组均用 Qwen3-8B，关闭思考、贪心解码，输入上限 16,384 词元，生成上限 1,024 词元。[功能假设](../../src/hyrer/hypothesis/generation.py)将 context、functionality、logic 三字段换行拼接。[普通改写](../efficiency/inference.json)直接使用去除首尾空白的英文输出。生成截断、超限或解析失败时，该组各阶段按零分计入全量分母。两组独立编码 A、B 查询，C 使用原始报告。

[逐报告表](../../results/rq2/query-cases.csv)保留 B、AB、Max、ABC 四阶段。[主检验](../../results/rq2/query-paired.csv)只比较 B、AB 和 ABC。完整流程以 `scope=all` 的 1,294 条为准。共同成功和长度相近子集另列。请求顺序与两组提示词见[效率实验](../efficiency/README.md)。
