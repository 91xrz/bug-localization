# 文件级定位评测协议

## SWE 固定划分

SWE 的主实验、A/B/C 消融和外部方法对比统一使用 [`swe_600_400_1294_v1`](../configs/experiments/swe_protocol_v1.json)。本地 `swe_bench_formatted/test` 是存放全部 2,294 条报告的目录。实验分组按[全量清单](../configs/experiments/selections/swe_full2294_20261118.json)中的原始位置固定，沿用 BLRanker 冻结包的逐条归属。更换方法、训练种子、难例定义或发生运行失败时都不重新抽样。

| 分组 | 报告数 | 用途 |
|---|---:|---|
| `train` | 600 | 训练、构造监督、拟合参数。小规模试跑从此组取样并标明范围。 |
| `validation` | 400 | 比较方案，选择提示词、超参数和检查点。开发集已多次使用。 |
| `test` | 1,294 | 方法、配置、种子和选模规则锁定后做正式评价。测试成绩不用于调整方案或挑种子。 |

**主表报告测试集 MAP@10**，同时列出 MRR@10、Top-1/5/10、Recall@10 和成功、失败数。训练、开发、全量 2,294 条分列，后者仅作描述。检索可补报 Hit@50 和 MeanRecall@50。[共享 LoRA 实验](shared-lora/README.md)只报告开发集锁定的种子 `20261203`。划分清单内的两枚种子用于校验历史数据来源。历史双适配器 BLRanker 的 Max、Joint 按 `20261203`、`20261204` 同种子配对，分别计分后取指标均值。外部方法保留预先登记的种子和输出长度。

原划分按项目与当时的 Max 难例状态分层。仓库与 issue 相同、规范化正文相同或非空规范化查询相同的报告按传递关系归组。2,275 组中有 19 对重复报告，均未跨划分。12 个项目均跨划分，测试中有 286 条曾进入旧 500 条实验。结论限于已观察语料上的报告级留出。旧 500/1,794 和 333/167 仅用于解释历史结果。详见[划分与历史重叠](blranker-distillation.md#数据划分与旧-500-条的关系)。跨数据集实验沿用[各自的项目留出协议](coefficient-generalization.md)。

## 获取清单与复核

从仓库根目录运行[评测脚本](../scripts/experiments/swe_protocol.py)。以下命令只需 Python 3.12 标准库和仓库文件。将 `validation` 换为 `train` 或 `test` 可取对应分组。

```bash
python3 -B scripts/experiments/swe_protocol.py --check-only
python3 -B scripts/experiments/swe_protocol.py --split validation
python3 -B scripts/experiments/swe_protocol.py --split validation --selection-manifest > validation.selection.json
```

- 默认清单只含身份和正文指纹。全量 `position` 从 1 开始，`dataset_row` 从 0 开始。Python 入口为 [`SWEProtocol().reports(split)`](../src/bug_localization/swe_protocol.py)。
- 使用 [`select_reports`](../src/bug_localization/vector.py) 的检索入口可将第三条命令的输出用作 `selection_manifest`。该格式将 `position` 改为组内连续序号，`full_positions` 保存对应全量位置，`dataset_row` 保持不变。清单中的标签指纹仅供数据核验。跨实验按原始数据行和报告身份对齐，不能按组内序号关联全量缓存。

有本地实验资产时，可核验原冻结包的划分、分组和标签，或从已审计的逐例结果复算指定分组。以下以 BM25 为例。

```bash
python3 -B scripts/experiments/swe_protocol.py --verify-source
python3 -B scripts/experiments/swe_protocol.py --split test --samples results/recall_full/20261118_swe2294_v2/L0/samples.json
```

`--samples` 每次读取一个方法、一个种子的 JSON 数组，须包含指定分组或全部 2,294 条。每条保留 `position`、`dataset_row`、`repository`、`issue_id`、`before_fix_sha` 和 `status`。支持两类评测记录。

- 新排名在评测时附上原始顺序的 `gold` 文件列表和 `ranking` 路径列表。入口校验标签指纹后重算指标。正常完成用 `ok`，模型失败用 `failed` 和空排名。
- 已审计的 `samples.json` 可直接提供 `metrics`（`k=10`），失败时该字段缺省或为空。汇总只检查身份、覆盖与指标一致性。原始标签、执行证据和故障分类仍需上游审计。

## 样本身份与标签

以报告为评价单位，同一报告可以关联多个文件。运行前核对数据行、仓库、issue、修复前提交和报告、标签及候选文件指纹。SWE 查询取 `body`，不拼入可能来自 PR 的标题。推测生成只读报告，检索及重排使用修复前快照，不读取修复补丁或标签。其他数据的标题、提交和标签映射见[数据来源](datasets.md)。

## 指标与分母

- AP@10 是前 10 位中相关文件各位置 precision 的和除以全部相关文件数；MAP@10 是其样本平均值。
- RR@10 是前 10 位首个相关文件排名的倒数，未命中为 0；MRR@10 是其样本平均值。无截断的 MRR 与 MRR@10 口径不同。
- Top-1/5/10 表示前 K 位至少命中一个相关文件的样本比例。Recall@10 是命中的相关文件数除以该报告全部相关文件数，再取样本平均。

[指标实现](../src/bug_localization/bm25.py)对重复路径只计一次。全部标签包括候选集中缺失或修复时新增的文件。短排名不补位，未命中仍是一次有效的零分评价。原 BLRanker 的上游失败报告（全量位置 1274）留在测试集。其他方法按各自实际结果计分。

[十文件对照](external-top10/README.md)在评分前单独生成新的候选排名。评分函数保持原定义。保留原顺序追加候选、逐条等长截断和混合检索的结果各自单列。

| 实验 | 主分母 | 失败与配对 |
|---|---|---|
| SWE 主实验、外部主表与消融 | 该组全部报告 | 模型或上游生成失败计零，成功子集仅作补充 |
| [E5 五款 B 生成器](e5-supplement/p2/README.md#b-生成器替换) | 测试 1,294 条 | 主表失败计零，另在五种生成器都成功的 1,232 条上配对 |
| 历史 [B 生成器替换](b-generator-experiments.md) | 各生成器成功数 | 另报失败数，差值仅在该对模型共同成功样本上计算 |
| [GHRB 外部复现](ghrb-external-20261203.md) | 各方法成功数 | 六法共同成功 75 条，早期三法共同成功 84 条 |
| [GHRB 冻结 E5](e5-supplement/p2/README.md#ghrb-跨语言迁移) | 全部 134 条 | E5 全成功。外部方法在全量失败计零及六法共同成功 75 条上分别与 E5 配对 |
| 未完成、基础设施故障或身份不符 | 不给最终成绩 | 保留待处理记录及审计证据，不能删样或当作未命中 |

## 配对推断

同一实验内对齐身份后再求逐报告 AP 差值。项目内按报告重采样的区间条件于现有项目构成，按项目整体重采样描述项目间波动。检验、次数和 Holm 比较族沿用各自协议，见[配对统计](../src/bug_localization/paired_statistics.py)。描述性差值不能代替配对检验，不显著不能证明等效。

## 历史 Requests 44 条检索检查

历史对比运行：`results/comparison/20261016_112957_714562/`。范围是本地 SWE-bench 格式化测试集中 `psf/requests` 的全部 44 条报告。BM25 及四种语义切块均完成 44 条，失败为 0；未启用 RRF。此次复用先前已完成的 BM25 原始结果，语义四路实际重新运行，并逐条核对清单、候选和查询。

| 路线 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | MeanRecall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.4596 | 0.5080 | 0.2727 | 0.8182 | 0.9318 | 0.8632 |
| 动态块 | 0.5650 | 0.6082 | 0.4091 | 0.8636 | 0.9545 | 0.9276 |
| 方法块 | 0.5239 | 0.5684 | 0.4091 | 0.7727 | 0.9091 | 0.8949 |
| 固定块 400 tokens | 0.5466 | 0.5606 | 0.3409 | 0.8864 | 0.9318 | 0.9176 |
| BLagent AST | **0.6297** | **0.6526** | **0.4773** | 0.8636 | **0.9545** | **0.9418** |

BM25 查询最多 512 个不同词，语义查询含指令最多 512 个模型 tokens。该批只用于复核基础检索，后续评测在[实验总览](experiment-overview.md)按范围列出。
