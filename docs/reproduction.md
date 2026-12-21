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

### 新 A 单路检索

训练、开发和测试都用 `--single-route` 生成候选。先按路径排除测试文件，再用原始报告检索。这个入口只需要本地嵌入模型，使用 NumPy 在 CPU 上按行计算 float64 精确余弦，无需启动 Elasticsearch 或加载假设生成器。文件同分按路径排序，块同分按物理区间 ID 排序。先验直接用入选文件的原始余弦分数计算。

```bash
python scripts/preprocess.py --single-route --report data/report.txt --repository data/source --output artifacts/single-a/input.json
python scripts/run.py --input artifacts/single-a/input.json --adapter artifacts/single-a/e5/epoch3 --output artifacts/single-a/prediction.json
```

第二条命令需要已训练的新适配器。测试未微调的基座时，用 `--base` 替换 `--adapter` 和路径。在线计时见[单路入口](../experiments/efficiency/README.md#新-a-单路计时)。

`retrieval.prefix_mode` 默认为 S3，也可设为 S0、S1 或 S2。所有模式按 S3 预算切分，块 ID 仅取路线、路径、父块编号与起止字节。检索只编码 `index_text`，训练、教师、Max 和 Joint 都读完整 S3 的 `rerank_text`。S0 的空白块用 `<empty>` 编码。分块和编码实现的指纹已变化，首次运行会生成新缓存，旧目录保留。

`--single-route --source` 只接收标明 `retrieval_backend=local_exact_cosine` 的单路原始分数，每行包含块 ID 和原始余弦。旧 ES 分数、来源不明的分数及旧预测需要重算。不要把旧候选直接加上后端标记。新 A 的预测重放还校验查询、候选顺序、先验、块 ID 和两种文本的指纹。

### 旧 ABC 复现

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

准备 600 条 JSON 数组，每条包含固定身份 `position/dataset_row/repository/issue_id/before_fix_sha/query_sha256`、原始 `gold` 和上述 `input`。使用原始全量清单的 `position`。程序核对全部训练报告的身份和标签，拒绝混合新 A 与旧 ABC 输入。

新 A 自动使用 [training-single-a.yaml](../configs/training-single-a.yaml)。每条报告最多采 12 个不同正负对，不足 12 对时全部保留。无正例或无负例的报告不参与成对训练。每条报告先按实际对数平均损失，再按报告等权更新。混合目标的尺度由本次训练集的基础与教师分差重算。有效报告数、总对数和尺度写入 `protocol.json` 和每轮 `training.json`。旧 ABC 的 592 条和 7,104 对只描述历史实验，旧配置保留其冻结尺度。传入 `--config` 会覆盖自动选择。

```bash
python scripts/train.py --data artifacts/single-a/train.json --prepare --output artifacts/single-a/supervision.json
python scripts/train.py --data artifacts/single-a/supervision.json --output artifacts/single-a/e5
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

仅克隆仓库可以复核公开结果、固定划分与 CPU 方法行为。模型训练、从报告端到端推理和外部基线重跑还需要本地数据、快照、模型和上游依赖。

## 5. 逐例复核与绘图

### 从仓库内的逐报告记录复算

```bash
python scripts/evaluate.py --check-tables
PYTHONPATH=src python -m unittest tests/test_evaluation.py tests/test_results.py
python experiments/baselines/replay_recovery.py
python experiments/efficiency/plan.py
```

第一条检查[证据文件](../results/provenance.json)的 SHA-256 和五组统一表格。第二条用固定清单复算查询与蒸馏指标、计时均值和分位数、外部方法补跑及各组分母；安装 NumPy 后还会复算配对区间、双侧随机化检验和耗时比区间。第三条使用 NumPy，单独重建七组补跑的各项结果和两组 Holm 检验。第四条无需模型即可重建两种提示词的请求顺序与同负载重排样本，详见[效率实验](../experiments/efficiency/README.md)。

图表可从已发布的 CSV 重建（绘图额外依赖 Matplotlib 3.11.2），以下命令在 `artifacts/figures/` 下生成 SVG、PDF 和 PNG，不覆盖发布图原件：

```bash
python -m pip install matplotlib==3.11.2
python experiments/efficiency/plot.py
```

### 重做模型实验

- [蒸馏训练配置](../experiments/sensitivity/README.md#蒸馏训练参数)可直接交给 `scripts/train.py`。参考点的两种子第 3 轮需与单种子冻结测试分开评价。
- [查询对照](../experiments/ablation/README.md#功能假设与普通改写)与[效率实验](../experiments/efficiency/README.md)使用独立生成、无查询缓存的在线流程。普通单条推理的缓存与 Elasticsearch 服务会改变计时条件。
- [外部方法补跑](../experiments/baselines/README.md#失败样本补跑)需要原始请求、轨迹、作者代码、修复前源码和各方法的本地模型。公开证据可复核已记录的命中名次和分数，独立核对文件与真实标签的关系还需要原始标签。

两个计时核验记录中的 GPU UUID 使用相同算法计算的 SHA-256 摘要，可用于核对两组测量是否来自同一张显卡。
