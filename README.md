# BLRanker 与结构感知单路检索

**本分支新增[嵌入模型与测试文件对照](results/embedding/README.md)**。同一批 1,294 条 SWE 报告上，保留测试文件时 CodeXEmbed-400M 的 MAP@10 最高（58.51%）。排除后 Qwen3-Embedding-0.6B 最高（67.73%），与 CodeXEmbed 的差异未达显著。详见[六组排名与离线复核](docs/embedding-study.md)。

本分支用于文件级缺陷定位实验。原始缺陷报告检索最多 50 个非测试源文件，每个文件保留最相关的至多 3 个片段。BLRanker 用同一份 0.6B LoRA 适配器对片段独立评分，再对入围的前 10 个文件合并阅读。预测对象是修复路径，不能据此认定根因。

[中文实验报告](results/blranker/EXPERIMENT_REPORT.md) · [实验进度与实际命令](EXPERIMENT_STATUS.md) · [完整复现说明](docs/blranker-reproduction.md) · [资产复用清单](docs/blranker-reuse.md) · [实验口径说明](docs/blranker-protocol.md)

## 从结果开始

[SWE-bench 测试集三种子训练目标对照](results/blranker-objectives/README.md)新增 20261205 的 E1、E3、E5 全量预测，共 3,882 份，零失败。当前融合权重下，E1、E3、E5 的三种子 MAP@10 均值分别为 0.749092、0.746563、0.756026。见[三种子表 7](results/blranker-objectives/table.md)、[配对检验](results/blranker-objectives/paired.csv)和[复现说明](docs/blranker-objectives.md)。

[单路 E5 三种子训练超参数实验](results/blranker-sensitivity/README.md)覆盖学习率、LoRA 秩、蒸馏系数和第 1 至 5 轮，共 14 个配置、42 个评估点。按当前报告权重，开发集三种子平均 MAP@10 从默认的 0.725925 提高至 η=0.25 时的 0.728191，13 项比较经 Holm 校正后均未达显著。详见[当前报告权重](results/blranker-sensitivity/b030_l1p5/table.md)和[原冻结权重](results/blranker-sensitivity/table.md)。

[RQ3 补充实验](results/rq3-supplement/README.md)覆盖四种入围宽度、固定前十的七种评分组合、开发集敏感性、融合权重对照、表 7（含 4B 教师）和双种子无缩放训练。E5 相对 E1 的双种子平均 MAP@10 增量在纯 Max 阶段为 1.221 个百分点，在原默认融合权重 `(β=0.25, λ=4)` 下为 0.557 个百分点，在开发集最高点权重 `(β=0.30, λ=1.5)` 下为 0.911 个百分点。所有新增测试零失败，32 份归档输出均已从独立归档重建并比对通过。

[H 与延迟](results/rq3-supplement/width-results.md) · [七种组合](results/rq3-supplement/cached.md) · [开发集热力图 PDF](results/rq3-supplement/validation-heatmap.pdf) · [融合权重对照 (0.30, 1.5)](results/rq3-supplement/fusion/table.md) · [表 7（含 4B 教师）](results/rq3-supplement/README.md#表-7-不同训练目标对-06b-模型的影响及其与-4b-教师的差距) · [各目标 Max 和 Full](results/rq3-supplement/analysis.md) · [超参敏感性说明](docs/blranker-sensitivity.md) · [归档指纹](docs/rq3-supplement.sha256)

[S0 至 S3 结构对照](results/s2-supplement/README.md)已补齐全部 1,294 条 SWE 测试报告的 S2。在原冻结默认权重 `(β=0.25, λ=4)` 同口径下，加入类名后纯检索 MAP@10 为 66.20%、Full 为 75.09%（首位命中 949 条）；再加入函数签名，S3 纯检索 MAP@10 为 67.73%、Full 为 75.47%（首位命中 946 条）。S3 切换为开发集最高点融合权重 `(β=0.30, λ=1.5)` 后，Full MAP@10 升至 75.48%、首位命中升至 950 条。见[四档汇总](results/s2-supplement/adjacent.csv)与[完整表格](results/s2-supplement/table.md)。

[GHRB 补充实验](results/ghrb-supplement/README.md)新增通用 0.6B、E1 和通用 4B 的 402 份预测。在原默认权重 `(β=0.25, λ=4)` 同口径下，通用 0.6B、E1、E5 和通用 4B 的 MAP@10 依次为 60.13%、62.60%、64.42% 和 64.48%；E5 相对通用 0.6B 提高 4.291 个百分点，相对 E1 提高 1.825 个百分点，与通用 4B 接近（−0.060 个百分点）。E5 改用开发集最高点权重 `(β=0.30, λ=1.5)` 后，GHRB MAP@10 进一步升至 **64.88%**（首位命中 95 条，见[融合权重对照](results/rq3-supplement/fusion/table.md)）。详见[补充表格与逐报告数据](results/ghrb-supplement/table.md)。

采用开发集最高点融合权重 `0.70z + 0.30u + 1.5p`（β=0.30、λ=1.5；原冻结默认 `0.75z + 0.25u + 4p` 归档见各结果目录），SWE 测试集的 MAP@10 从单路检索的 67.73% 提高至 **75.48%**，首位命中由 813 条增至 **950 条**。Java 同候选重排的 MAP@10 从 54.15% 提高至 **64.88%**（首位 74 → 95 条）。与旧 HyRER 双路 AB+C 相比，单路系统在 SWE 上低 0.934 个百分点。统一 `0.70z + 0.30u + 1.5p` 口径下，E5 相对 E1 的双种子平均增益为 0.911 个百分点（原默认权重为 0.557 个百分点）。各组负结果、失败和分母均保留。

下表使用同一张 RTX 4090 和同一批 1,294 条 SWE 测试报告。耗时从预热后的查询编码起算，峰值分配显存含查询编码器，各行均无失败。通用 0.6B、BLRanker 与通用 4B 的准确率按 `0.70z + 0.30u + 1.5p` 统一回放；通用 8B 未封存逐文件原始分数，沿用原默认 `0.75z + 0.25u + 4p` 口径（以 `*` 标注）。

|方法|MAP@10|首位命中数|平均秒数|峰值显存（GiB）|
|---|---:|---:|---:|---:|
|纯检索 A|67.73%|813|0.117|1.135|
|通用 0.6B|71.32%|885|1.773|2.479|
|BLRanker|75.48%|950|1.916|2.483|
|通用 4B|77.13%|981|7.745|9.308|
|通用 8B*|77.66%|982|12.608|17.240|

|研究问题|表格与逐报告数据|
|---|---|
|RQ1 端到端比较|[原预算、历史追加预算与路径范围对照](results/blranker/rq1/table.md) · [逐报告外部对照](results/blranker/rq1/external-cases.csv)|
|RQ2 同候选重排|[准确率、收益拆分、名次转移和旧路线](results/blranker/rq2/table.md) · [逐报告命中与 AP 分解](results/blranker/rq2/positions.csv)|
|RQ3 组件与目标|[结构前缀、文件聚合、监督、证据及固定前十](results/blranker/rq3/table.md) · [双种子逐例成绩](results/blranker/rq3/objective-cases.csv)|
|RQ3 补充 S2|[四档检索和重排说明](results/s2-supplement/README.md) · [完整表格](results/s2-supplement/table.md) · [逐报告并排结果](results/s2-supplement/paired-cases.csv)|
|RQ3 追加对照|[宽度、组合与双种子说明](results/rq3-supplement/README.md) · [融合权重对照](results/rq3-supplement/fusion/table.md) · [表 7](results/rq3-supplement/table7.csv) · [逐轮记录](results/rq3-supplement/training.csv) · [输出清单](results/rq3-supplement/manifest.json)|
|RQ4 迁移与开销|[项目、GHRB、在线及离线成本](results/blranker/rq4/table.md) · [同卡对比](results/blranker/rq4/capacity.csv) · [逐报告时间和显存](results/blranker/rq4/timings.csv)|
|RQ4 补充 GHRB|[Java 同候选五法对比说明](results/ghrb-supplement/README.md) · [完整表格](results/ghrb-supplement/table.md) · [逐报告指标](results/ghrb-supplement/cases.csv)|
|审计和案例|[数据、监督和运行清单](results/blranker/audit/table.md) · [完整案例数据](results/blranker/cases/table.md) · [SWE](results/blranker/cases/test-analysis.md) · [Java](results/blranker/cases/ghrb-analysis.md)|

[开发确认](results/blranker/validation/table.md)固定的部署文件为 `artifacts/single/models/E5-20261203/epoch3/adapter.safetensors`。在本服务器，`artifacts/single` 指向 `/data/xrz/bug-localization/blranker-single-v1`。另见[六次训练与日志](results/blranker/rq4/training.csv)、[全部 18 份权重位置与 SHA-256](results/blranker/rq4/checkpoints.csv)及[任务命令、输入身份与版本](results/blranker/audit/jobs.csv)。

## 实验边界

- 固定 SWE-bench 训练 600、开发 400、测试 1,294，另有 GHRB 134 条。按修复前快照建库，保留全部原始修复标签和失败报告。
- 四档检索文本从 S0 正文开始，S1 加路径、S2 再加类名、S3 再加函数签名。四档共用物理区间及 S3 重排文本，精确余弦与文件内 Max 产生各自的候选，先验仅由本档最终候选归一化。
- Qwen3-Reranker-4B 是唯一教师。E1、E3、E5 共享一份采样记录，各训两个种子、三轮。主模型预先固定为 E5-20261203 第 3 轮。通用 0.6B、4B、8B 使用新版输入独立推理。
- 外部论文沿用本地适配的既有结果。原请求预算、历史追加预算与新增路径范围核验分别列示。新系统不发出改写或智能体请求。

## 快速入口

核验已提交的[结果清单](results/blranker/manifest.json)只需 Python 3.12 标准库。若当前环境没有 `python` 命令，可执行 `PYTHONPATH=src python3 -m hyrer.single.public`。

```bash
bash scripts/blranker.sh --check-results
bash scripts/blranker_ghrb.sh --check-results
bash scripts/blranker_s2.sh --check-results
bash scripts/blranker_rq3.sh --check-results
```

有本批归档和本地模型时，`bash scripts/blranker.sh --check-archives` 会在独立临时目录禁用 GPU，重建结果并比对指纹。本次复现已确认 75 份 CSV 和 7 份 Markdown 表格逐字节一致。已有输入与评分时，`bash scripts/blranker.sh --analysis` 用 CPU 重放。详见[复现说明](docs/blranker-reproduction.md)与[四份归档的 SHA-256](docs/blranker-archives.sha256)。从头执行完整实验或恢复中断任务使用以下命令。

```bash
bash scripts/blranker.sh --check
bash scripts/blranker.sh --status
bash scripts/blranker.sh --devices 0 1
```

## 仓库结构与文件导航

本仓库同时保留**当前 BLRanker 单路实验资产**与**历史 HyRER 双路只读参照**（外部基线原表与旧路线结果由 [manifest.json](results/blranker/manifest.json) 锁定校验，请勿删除或移动）。

|目录 / 文件|用途|当前 BLRanker 资产|历史 HyRER 资产（只读参照）|
|---|---|---|---|
|根目录|主入口与状态|[README.md](README.md)、[EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md)|[README-HyRER.md](README-HyRER.md)|
|`configs/`|运行与训练配置|[blranker.yaml](configs/blranker.yaml)、[training-single-a.yaml](configs/training-single-a.yaml)、[blranker-external.json](configs/blranker-external.json)、[blranker-analysis.yaml](configs/blranker-analysis.yaml)、[s2-supplement.json](configs/s2-supplement.json)、[ghrb-supplement.json](configs/ghrb-supplement.json)、[rq3-supplement.json](configs/rq3-supplement.json)、[rq3-sensitivity.json](configs/rq3-sensitivity.json)|[default.yaml](configs/default.yaml)、[training.yaml](configs/training.yaml)、[evaluation.yaml](configs/evaluation.yaml)、[checkpoint.json](configs/checkpoint.json)|
|`scripts/`|命令行入口|[blranker.sh](scripts/blranker.sh)、[blranker_index.sh](scripts/blranker_index.sh)、[blranker_supervision.sh](scripts/blranker_supervision.sh)、[blranker_s2.sh](scripts/blranker_s2.sh)、[blranker_ghrb.sh](scripts/blranker_ghrb.sh)、[blranker_rq3.sh](scripts/blranker_rq3.sh)、[blranker_sensitivity.sh](scripts/blranker_sensitivity.sh)、[render_rq3_figure.py](scripts/render_rq3_figure.py)|[preprocess.py](scripts/preprocess.py)、[train.py](scripts/train.py)、[run.py](scripts/run.py)、[evaluate.py](scripts/evaluate.py)（单路与旧路共用底层入口）|
|`results/`|已核验结果与报告|[results/blranker/](results/blranker/EXPERIMENT_REPORT.md)、[results/s2-supplement/](results/s2-supplement/README.md)、[results/ghrb-supplement/](results/ghrb-supplement/README.md)、[results/rq3-supplement/](results/rq3-supplement/README.md)（含 [fusion/](results/rq3-supplement/fusion/table.md) 与 [table7](results/rq3-supplement/table7.csv)）|`results/rq1`–`rq5`、[provenance.json](results/provenance.json)|
|`docs/`|说明与归档校验|[blranker-reproduction.md](docs/blranker-reproduction.md)、[blranker-reuse.md](docs/blranker-reuse.md)、[blranker-protocol.md](docs/blranker-protocol.md)、[blranker-sensitivity.md](docs/blranker-sensitivity.md) 及四份 `*.sha256`|[method.md](docs/method.md)、[experiments.md](docs/experiments.md)、[reproduction.md](docs/reproduction.md)|
|`src/hyrer/`|核心实现|[src/hyrer/single/](src/hyrer/single) 与共用 retrieval / reranking / training / evaluation|hypothesis、baselines 等模块|
|`data/splits/`|固定数据划分|SWE（600/400/1,294）与 GHRB（134）固定清单，新旧实验共用|同左|
|`tests/`|回归测试|150+ 项单元与表格回放测试（含 S2、GHRB、RQ3 补充与超参敏感性核验）|同左|
|`artifacts/`|本地产物（不入库）|`artifacts/work/`（向量与检索）、`artifacts/single/`（权重、监督、预测、归档）|`artifacts/legacy-*`（只读挂载）|

## 历史 HyRER

[原始 ABC 使用说明](README-HyRER.md)保留旧配置、权重及五个研究问题的入口。旧 `results/rq1` 至 `results/rq5` 的数值均属于历史实验。单路实验使用 `scripts/blranker.sh`（以及补充脚本 `blranker_s2.sh`、`blranker_ghrb.sh`、`blranker_rq3.sh`）和上述独立配置。

许可证状态见 [LICENSE](LICENSE)。第三方模型、源码和数据遵循各自条款。
