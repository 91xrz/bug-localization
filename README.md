# BLRanker 与结构感知单路检索

本分支用于文件级缺陷定位实验。原始缺陷报告检索最多 50 个非测试源文件，每个文件保留最相关的至多 3 个片段。BLRanker 用同一份 0.6B LoRA 适配器对片段独立评分，再对入围的前 10 个文件合并阅读。预测对象是修复路径，不能据此认定根因。

[中文实验报告](results/blranker/EXPERIMENT_REPORT.md) · [实验进度与实际命令](EXPERIMENT_STATUS.md) · [完整复现说明](docs/blranker-reproduction.md) · [资产复用清单](docs/blranker-reuse.md) · [事先登记的判断与统计规则](docs/blranker-protocol.md)

## 从结果开始

[RQ3 补充实验](results/rq3-supplement/README.md)覆盖四种入围宽度、固定前十的七种评分组合、开发集敏感性和双种子无缩放训练。E5 相对 E1 的双种子平均 MAP@10 增量在纯 Max 阶段为 1.221 个百分点，完整融合后为 0.557 个百分点。前者在 24 项校正后显著，后者未达显著。E5 相对 NoScale 的差异随种子改变方向。所有新增测试零失败，32 份输出均已从独立归档重建并比对通过。

[H 与延迟](results/rq3-supplement/width-results.md) · [七种组合](results/rq3-supplement/cached.md) · [开发集热力图 PDF](results/rq3-supplement/validation-heatmap.pdf) · [各目标 Max 和 Full](results/rq3-supplement/analysis.md) · [归档指纹](docs/rq3-supplement.sha256)

[S0 至 S3 结构对照](results/s2-supplement/README.md)已补齐全部 1,294 条 SWE 测试报告的 S2。加入类名后，纯检索 MAP@10 为 66.20%，Full 为 75.09%，Full 首位命中 949 条。再加入函数签名，S3 的 Full MAP@10 为 75.47%，首位命中 946 条。两次相邻改动的纯检索 MAP@10 增益均显著，端到端增益均未达显著。见[四档汇总](results/s2-supplement/adjacent.csv)与[统一校正的 17 项检验](results/s2-supplement/paired.csv)。

[GHRB 补充实验](results/ghrb-supplement/README.md)新增通用 0.6B、E1 和通用 4B 的 402 份预测。固定相同候选后，E5 相对通用 0.6B 的 MAP@10 提高 4.291 个百分点，五项 Holm 校正后 p 为 0.01325。E5 相对 E1 和 4B 的差异均未达显著。详见[补充表格与逐报告数据](results/ghrb-supplement/table.md)。

SWE 测试集的 MAP@10 从单路检索的 67.73% 提高至 75.47%，首位命中由 813 条增至 946 条。Java 同候选重排的 MAP@10 从 54.15% 提高至 64.42%。与旧 HyRER 双路 AB+C 相比，单路系统在 SWE 上低 0.947 个百分点。E5 相对 E1 的双种子平均增益为 0.557 个百分点，Holm 校正后未达显著。各组负结果、失败和分母均保留。

下表使用同一张 RTX 4090 和同一批 1,294 条 SWE 测试报告。耗时从预热后的查询编码起算，峰值分配显存含查询编码器。各行均无失败。

|方法|MAP@10|首位命中数|平均秒数|峰值显存（GiB）|
|---|---:|---:|---:|---:|
|纯检索 A|67.73%|813|0.117|1.135|
|通用 0.6B|72.06%|891|1.773|2.479|
|BLRanker|75.47%|946|1.916|2.483|
|通用 4B|77.00%|974|7.745|9.308|
|通用 8B|77.66%|982|12.608|17.240|

|研究问题|表格与逐报告数据|
|---|---|
|RQ1 端到端比较|[原预算、历史追加预算、路径范围和配对检验](results/blranker/rq1/table.md) · [逐报告外部对照](results/blranker/rq1/external-cases.csv)|
|RQ2 同候选重排|[准确率、收益拆分、名次转移和旧路线](results/blranker/rq2/table.md) · [逐报告命中与 AP 分解](results/blranker/rq2/positions.csv)|
|RQ3 组件与目标|[结构前缀、文件聚合、监督、证据及固定前十](results/blranker/rq3/table.md) · [双种子逐例成绩](results/blranker/rq3/objective-cases.csv)|
|RQ3 补充 S2|[四档检索和重排表格](results/s2-supplement/table.md) · [逐报告并排结果](results/s2-supplement/paired-cases.csv) · [S2 完整排名](results/s2-supplement/file-rankings.csv)|
|RQ4 迁移与开销|[项目、GHRB、在线及离线成本](results/blranker/rq4/table.md) · [同卡对比](results/blranker/rq4/capacity.csv) · [逐报告时间和显存](results/blranker/rq4/timings.csv)|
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

|资料|位置|
|---|---|
|方法、训练、外部结果和统计配置|[blranker.yaml](configs/blranker.yaml)、[training-single-a.yaml](configs/training-single-a.yaml)、[blranker-external.json](configs/blranker-external.json)、[blranker-analysis.yaml](configs/blranker-analysis.yaml)|
|分块、共享监督、运行、回放和核验|[src/hyrer/single](src/hyrer/single) 与原有 retrieval、reranking、training、evaluation 模块|
|研究结果与逐报告数据|[results/blranker](results/blranker)，准确率在 CSV 中为原始比例，Markdown 中为百分数|
|RQ3 追加对照|[配置](configs/rq3-supplement.json)、[一键入口](scripts/blranker_rq3.sh)、[逐轮记录](results/rq3-supplement/training.csv)、[五项 GPU 作业](results/rq3-supplement/runs.csv)、[输出清单](results/rq3-supplement/manifest.json)|
|全量向量、源码片段、逐块余弦与候选|`artifacts/work/`，备份在 `artifacts/single/cache/`|
|LoRA 权重、分差及逐报告 Max、Joint 和计时|`artifacts/single/{models,supervision,predictions}/`|

## 历史 HyRER

[原始 ABC 使用说明](README-HyRER.md)保留旧配置、权重及五个研究问题的入口。旧 `results/rq1` 至 `results/rq5` 的数值均属于历史实验。单路实验使用 `scripts/blranker.sh` 和上述独立配置。

许可证状态见 [LICENSE](LICENSE)。第三方模型、源码和数据遵循各自条款。
