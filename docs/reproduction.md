# 复现指南

所有命令从仓库根目录运行，Python 3.12。`requirements.txt` 记录现有测试环境的直接依赖；PyTorch 按 CUDA/CPU 环境单独安装。模型推理的参考环境为 torch 2.11.0+cu128、transformers 5.19.0、BF16/SDPA。精确分数复现还依赖硬件、组批和模型文件身份。

## 1. 公开表与划分

```bash
python scripts/evaluate.py --check-tables
python scripts/preprocess.py --splits --output artifacts/splits
PYTHONPATH=src python -m unittest discover -s tests
```

表格检查只用标准库；训练、模型推理和部分回归测试需要安装依赖。`data/splits/swe_full.json` 保存 2,294 条原始身份与查询/标签指纹，`protocol.json` 固定 600/400/1,294 的位置，禁止重新采样。源码为 `before_fix_sha`，报告只用 `body`，不拼接可能含修复信息的 PR 标题。

## 2. 预处理和推理

准备本地 Qwen3-Embedding-0.6B、Qwen3-8B、Qwen3-Reranker-0.6B，放在配置指定目录；准备 `models/HyRER-E5/adapter.safetensors` 与 `adapter_config.json`。原冻结适配器校验值为 `d6efdfac60cccb36597f739afe99f06c2f1be2aa1f9bad07abe11deb0c60be29`，完整身份见 [checkpoint.json](../configs/checkpoint.json)。模型与适配器当前未随仓库分发。

启动与 `configs/default.yaml` 一致的 Elasticsearch 9.5.5，准备已检出修复前提交的源码树和 UTF-8 报告：

```bash
python scripts/preprocess.py --report data/report.txt --repository data/source \
  --output artifacts/input.json
python scripts/run.py --input artifacts/input.json --output artifacts/prediction.json
```

已经保存四字段功能假设时可加 `--hypothesis artifacts/hypothesis.json`。预处理按完整 A/Q0 分数生成候选与选块；单条交互调用遇到模型超限报错，由批量调用方显式登记模型失败，不能丢弃这条报告。

已有原始相似度可以完全在 CPU 重建正式输入：

```bash
python scripts/preprocess.py --source artifacts/raw.json.gz --output artifacts/input.json
python scripts/run.py --input artifacts/input.json --scores artifacts/scores.json \
  --output artifacts/replayed.json
```

原始格式：`status, report, query, hypothesis, symbols, documents, scores`；`scores` 是 `{file_path: [[chunk_id, cosine_A, cosine_Q0], ...]}`，`documents` 含 `file_path/chunk_id/embedding_text`。`query` 是原报告经编码预算截取的可见文本，`symbols` 来自修复前源码。失败输入保留 A 分数，仅含 `[chunk_id, cosine_A]`，功能假设和 C 文档为空。准备输入与模型输入不含标签。

原始预测包含 `status/chunks/order/z/u/ranking`。重放重新计算逐文件 Max 和融合，拒绝不一致的保存排名；它不等于重新运行 GPU。旧包可通过上述原始格式读取，旧包里的代码校验值属于清理前实现，不伪造为新实现的校验值。

## 3. 单适配器训练

准备 600 条 JSON 数组，每条包含固定身份 `position/dataset_row/repository/issue_id/before_fix_sha/query_sha256`、原始 `gold` 和上述 `input`。标签仅在训练/评价文件中保存。输入必须包含全部训练报告，程序核对固定身份、标签和 592 条有效监督报告。

```bash
python scripts/train.py --data artifacts/train.json --prepare --output artifacts/supervision.json
python scripts/train.py --data artifacts/supervision.json --output artifacts/e5
```

监督准备需要基础 0.6B 与 4B 教师；先按基础 Max 和标签选对，再仅对选中对涉及的教师文档评分，保留冻结组批。正式数据上训练 scale 必须与配置一致。训练输出每轮 Q/V 适配器，正式设置固定使用第三轮；测试集不参与训练或选参。E1/E3/E6 可在单独配置中将 `objective` 改为 `label/kd/filtered`，其余参数和种子按 RQ2 对照表设定，分别写新目录。

## 4. 评价与正式对照

评价输入为 JSON 数组，每条包含固定报告身份、`status`、`ranking` 和原始 `gold`。失败必须给空排名。可以传完整 2,294 条结果，程序只在指定划分内评分；缺行、重复、未完成或标签改变会被拒绝。

```bash
python scripts/evaluate.py --predictions artifacts/predictions.json --split test \
  --output artifacts/metrics.json
python scripts/evaluate.py --tables
```

[外部对照](../experiments/baselines/README.md)、[消融](../experiments/ablation/README.md)、[敏感性](../experiments/sensitivity/README.md) 与 [效率](../experiments/efficiency/README.md) 各自提供最小入口。基线是本地模型适配，不能表述为原论文配置分数。

GHRB 迁移另复制默认配置，将 `retrieval.extensions` 改为 `[.java]`，使用冻结的 134 条报告与对应未修补 Java 源码；声明名称使用 Tree-sitter，A/B/C 参数不重新选择。用 `python scripts/evaluate.py --dataset ghrb --predictions artifacts/ghrb.json` 计分，保留全量分母。

仅克隆仓库可以复核公开结果、固定划分与 CPU 方法行为。模型训练、从报告端到端推理和外部基线重跑还需要本地数据、快照、模型和上游依赖；本次目录清理没有重新执行完整 GPU 实验。
