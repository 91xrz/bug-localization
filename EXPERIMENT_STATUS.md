# BLRanker 单路检索实验进度

**2026 年 12 月 23 日，RQ3 追加的 8 项任务全部完成并通过独立复现。** 两次无缩放训练保存 6 份新权重。共新增 2,588 份完整测试预测，另对主模型 1,294 条报告补齐 51,561 个 Joint 分。所有新增 GPU 作业零失败。开发集 357 点、7 种评分组合、4 个入围宽度和双种子 Max 与 Full 结果均已核验。全表累计 67 项已完成。

[补充中文报告](results/rq3-supplement/README.md) · [执行配置](configs/rq3-supplement.json) · [GPU 作业](results/rq3-supplement/runs.csv) · [逐轮权重](results/rq3-supplement/training.csv) · [全指标表](results/rq3-supplement/max-full.csv) · [32 份文件清单](results/rq3-supplement/manifest.json) · [归档指纹](docs/rq3-supplement.sha256)

**2026 年 12 月 23 日追加的 S2 结构对照已完成并通过隔离复现。** SWE 的 1,294 条报告全部成功。S2 纯检索 MAP@10 为 66.20%，Full 为 75.09%。S0 至 S3 仅改变索引前缀，共用相同物理分块与完整 S3 重排文本。见[补充报告](results/s2-supplement/README.md) · [逐档表](results/s2-supplement/adjacent.csv) · [运行记录](results/s2-supplement/runs.csv) · [复现配置](configs/s2-supplement.json)。

**2026 年 12 月 22 日追加的 GHRB 同候选比较已完成并通过独立复现。** 通用 0.6B、E1-20261203 第 3 轮和通用 4B 各完成 134 条，合计 402 份新增预测，零失败。原 A 和 E5 的成绩冻结复用。[补充报告](results/ghrb-supplement/README.md) · [准确率与检验](results/ghrb-supplement/table.md) · [运行与日志](results/ghrb-supplement/runs.csv)

**原核心实验已完成并核验，2026 年 12 月 22 日。** 下表前 50 项为原核心实验，随后 4 项为 GHRB 补充。原有 6 次训练共保存 18 份权重，14 组正式评测共 16,062 份预测，零失败。已通过 150 项回归测试、全量余弦与排名重放，以及不使用原统计缓存的独立 CPU 复现。过去已完成的外部论文实验直接复用。

[中文报告](results/blranker/EXPERIMENT_REPORT.md) · [40 项作业记录](results/blranker/audit/jobs.csv) · [六次训练](results/blranker/rq4/training.csv) · [检查点](results/blranker/rq4/checkpoints.csv) · [开发冻结](results/blranker/validation/lock.csv) · [复现说明](docs/blranker-reproduction.md) · [归档 SHA-256](docs/blranker-archives.sha256)

本次基线为 `codex/hyrer-release@56d1752`，工作树为 `/home/xrz/IRBL/bug-localization/.runtime/blranker-single-retrieval`，分支为 `experiment/blranker-single-retrieval`。以下命令在该工作树执行。服务器使用北京时间。仅记录已经核验的完成项。

- 数据盘独立目录 `artifacts/single/` 指向 `/data/xrz/bug-localization/blranker-single-v1/`。本地 NVMe 上的 `artifacts/work/`、`cache/` 仅用于本次运行。所有旧结果与模型均保留。
- 固定主模型为 E5、20261203、第 3 轮。400 条开发数据仅确认一次默认融合，不按测试结果选型。训练种子均为 20261203、20261204，采样种子恒为 20261203。
- 方案文件 SHA-256 为 `420b935a03bfe8afaa012a64d282c6394a0ee8da3a5aaa5f7d56934e9cd6250d`。采用用户补充的六次训练与 8B 对照，跳过附录可选试验。

|阶段|进度|命令和产物|
|---|---|---|
|仓库及环境|已审计|外层 139ce19 原有 HyRER 指针差异保持不变。两张 4090，64 个逻辑 CPU，251 GiB RAM|
|初次预检|通过，130 项中 16 项因历史外部依赖跳过|PYTHONPATH=src:../../.runtime/genloc-deps .venv/bin/python -B -m unittest discover -s tests，artifacts/logs/verified-tests.log|
|最终回归|150 项全部通过，无跳过|[本地依赖和测试命令](docs/blranker-reproduction.md)，artifacts/logs/final-tests.log|
|单路原始快照冒烟|通过 2/2|scripts/preprocess.py --single-route --config configs/blranker.yaml，artifacts/smoke/{flask,requests}.json，artifacts/logs/smoke-raw.log|

## 运行入口

- 文件清单与分块使用 `python -m hyrer.single.inventory`、`python -m hyrer.single.chunks SPLIT`。三组索引分别通过 `bash scripts/blranker_index.sh MODE SPLIT...` 生成。
- 共享监督使用 `CUDA_VISIBLE_DEVICES=1 bash scripts/blranker_supervision.sh`。训练分两条队列，`python -m hyrer.single.runner 0` 与 `python -m hyrer.single.runner 1`。E1 只依赖基础分数和文件对，E3 与 E5 等待所有 4B 监督封存。每个训练命令、代码提交及退出状态见 `artifacts/work/runs/fit-*.json`。
- 评测使用 `python -m hyrer.single.evaluate_queue 0` 与 `python -m hyrer.single.evaluate_queue 1`。队列日志为 `artifacts/logs/eval0.log` 和 `eval1.log`。第一个队列负责开发确认、冻结、SWE 同卡计时，第二个队列负责 Java、其余五份适配器和两种结构对照。入口与逐项命令见 `artifacts/work/runs/`。
- 全部预测完成后以 `bash scripts/blranker.sh --verify` 核验数据、重放和出表。已做过深度核验时可用 `bash scripts/blranker.sh --analysis` 仅重放，仓库内的表格可用 `bash scripts/blranker.sh --check-results` 只读核验。详见[复现说明](docs/blranker-reproduction.md)。
- 用 `PYTHONPATH=src .venv/bin/python -m hyrer.single.status` 刷新下表。命令中的 python 指当前工作树的 .venv 解释器，模块入口需要 PYTHONPATH=src。

<!-- run-table -->
## 执行进度

最近核对时间 2026-12-23T15:09:28+08:00。表中完成状态以写入完成凭据为准。下方历史记录反映各阶段当时的状态。

|任务|状态|已写入 / 计划|日志（artifacts/logs/）|产物目录|
|---|---|---:|---|---|
|清单核验|已完成|2428 / 2428|`inventory.log`|`artifacts/work/inventory/`|
|分块 train|已完成|36486 / 36486|`chunks.log`|`artifacts/work/chunks/`|
|S3 train|已完成|600 / 600|`s3.log`|`artifacts/work/retrieval/S3/train/`|
|S3 逐块复核 train|已完成|600 / 600|`audit-s3.log`|`artifacts/work/audit/`|
|分块 validation|已完成|5766 / 5766|`chunks.log`|`artifacts/work/chunks/`|
|S3 validation|已完成|400 / 400|`s3.log`|`artifacts/work/retrieval/S3/validation/`|
|S3 逐块复核 validation|已完成|400 / 400|`audit-dev.log`|`artifacts/work/audit/`|
|分块 test|已完成|7627 / 7627|`chunks.log`|`artifacts/work/chunks/`|
|S3 test|已完成|1294 / 1294|`s3.log`|`artifacts/work/retrieval/S3/test/`|
|S3 逐块复核 test|已完成|1294 / 1294|`audit-s3.log`|`artifacts/work/audit/`|
|分块 ghrb|已完成|71340 / 71340|`chunks.log`|`artifacts/work/chunks/`|
|S3 ghrb|已完成|134 / 134|`s3.log`|`artifacts/work/retrieval/S3/ghrb/`|
|S3 逐块复核 ghrb|已完成|134 / 134|`audit-s3.log`|`artifacts/work/audit/`|
|外部原表导入|已完成|13 / 13|`external-reuse.log`|`artifacts/work/external-reuse/`|
|路径过滤辅助核验（含 GenLoc 各种子）|已完成|14 / 14|`fairness.log`|`artifacts/work/fairness/`|
|共享监督 base|已完成|600 / 600|`supervision.log`|`artifacts/single/supervision/base/`|
|共享监督 teacher|已完成|600 / 600|`supervision.log`|`artifacts/single/supervision/teacher/`|
|文件对及校准尺度|已完成|1 / 1|`supervision.log`|`artifacts/single/supervision/`|
|文件对与尺度复核|已完成|1 / 1|`audit-supervision.log`|`artifacts/work/audit/`|
|训练 E5-20261203|已完成|3 / 3|`fit-E5-20261203.log`|`artifacts/single/models/E5-20261203/`|
|训练 E5-20261204|已完成|3 / 3|`fit-E5-20261204.log`|`artifacts/single/models/E5-20261204/`|
|训练 E1-20261203|已完成|3 / 3|`fit-E1-20261203.log`|`artifacts/single/models/E1-20261203/`|
|训练 E1-20261204|已完成|3 / 3|`fit-E1-20261204.log`|`artifacts/single/models/E1-20261204/`|
|训练 E3-20261203|已完成|3 / 3|`fit-E3-20261203.log`|`artifacts/single/models/E3-20261203/`|
|训练 E3-20261204|已完成|3 / 3|`fit-E3-20261204.log`|`artifacts/single/models/E3-20261204/`|
|S3-validation-E5-20261203|已完成|400 / 400|`eval-S3-validation-E5-20261203.log`|`artifacts/single/predictions/S3/validation/E5-20261203/`|
|开发集融合冻结|已完成|1 / 1|`freeze.log`|`artifacts/single/selection/`|
|S3-test-A|已完成|1294 / 1294|`eval-S3-test-A.log`|`artifacts/single/predictions/S3/test/A/`|
|S3-test-0.6B|已完成|1294 / 1294|`eval-S3-test-0.6B.log`|`artifacts/single/predictions/S3/test/0.6B/`|
|S3-test-4B|已完成|1294 / 1294|`eval-S3-test-4B.log`|`artifacts/single/predictions/S3/test/4B/`|
|S3-test-8B|已完成|1294 / 1294|`eval-S3-test-8B.log`|`artifacts/single/predictions/S3/test/8B/`|
|S3-test-E1-20261203|已完成|1294 / 1294|`eval-S3-test-E1-20261203.log`|`artifacts/single/predictions/S3/test/E1-20261203/`|
|S3-test-E1-20261204|已完成|1294 / 1294|`eval-S3-test-E1-20261204.log`|`artifacts/single/predictions/S3/test/E1-20261204/`|
|S3-test-E3-20261203|已完成|1294 / 1294|`eval-S3-test-E3-20261203.log`|`artifacts/single/predictions/S3/test/E3-20261203/`|
|S3-test-E3-20261204|已完成|1294 / 1294|`eval-S3-test-E3-20261204.log`|`artifacts/single/predictions/S3/test/E3-20261204/`|
|S3-test-E5-20261203|已完成|1294 / 1294|`eval-S3-test-E5-20261203.log`|`artifacts/single/predictions/S3/test/E5-20261203/`|
|S3-test-E5-20261204|已完成|1294 / 1294|`eval-S3-test-E5-20261204.log`|`artifacts/single/predictions/S3/test/E5-20261204/`|
|S0 向量分片|已完成（已写 127 个分片）|1 / 1|`index-S0.log`|`artifacts/work/vectors/S0/test/`|
|S0 检索|已完成|1294 / 1294|`index-S0.log`|`artifacts/work/retrieval/S0/test/`|
|S0 逐块复核|已完成|1294 / 1294|`audit-S0-test.log`|`artifacts/work/audit/`|
|S0-test-E5-20261203|已完成|1294 / 1294|`eval-S0-test-E5-20261203.log`|`artifacts/single/predictions/S0/test/E5-20261203/`|
|S1 向量分片|已完成（已写 136 个分片）|1 / 1|`index-S1.log`|`artifacts/work/vectors/S1/test/`|
|S1 检索|已完成|1294 / 1294|`index-S1.log`|`artifacts/work/retrieval/S1/test/`|
|S1 逐块复核|已完成|1294 / 1294|`audit-S1-test.log`|`artifacts/work/audit/`|
|S1-test-E5-20261203|已完成|1294 / 1294|`eval-S1-test-E5-20261203.log`|`artifacts/single/predictions/S1/test/E5-20261203/`|
|S3-ghrb-E5-20261203|已完成|134 / 134|`eval-S3-ghrb-E5-20261203.log`|`artifacts/single/predictions/S3/ghrb/E5-20261203/`|
|RQ1 表格与统计|已完成|1 / 1|`analysis.log`|`results/blranker/rq1/`|
|RQ2 表格与统计|已完成|1 / 1|`analysis.log`|`results/blranker/rq2/`|
|RQ3 表格与统计|已完成|1 / 1|`analysis.log`|`results/blranker/rq3/`|
|RQ4 表格与统计|已完成|1 / 1|`analysis.log`|`results/blranker/rq4/`|
|S3-ghrb-0.6B|已完成|134 / 134|`eval-S3-ghrb-0.6B.log`|`artifacts/single/predictions/S3/ghrb/0.6B/`|
|S3-ghrb-E1-20261203|已完成|134 / 134|`eval-S3-ghrb-E1-20261203.log`|`artifacts/single/predictions/S3/ghrb/E1-20261203/`|
|S3-ghrb-4B|已完成|134 / 134|`eval-S3-ghrb-4B.log`|`artifacts/single/predictions/S3/ghrb/4B/`|
|GHRB 补充比较|已完成|1 / 1|`ghrb-analysis.log`|`results/ghrb-supplement/`|
|S2 向量分片|已完成（已写 137 个分片）|1 / 1|`index-S2.log`|`artifacts/work/vectors/S2/test/`|
|S2 检索|已完成|1294 / 1294|`index-S2.log`|`artifacts/work/retrieval/S2/test/`|
|S2 逐块复核|已完成|1294 / 1294|`audit-S2-test.log`|`artifacts/work/audit/`|
|S2-test-E5-20261203|已完成|1294 / 1294|`eval-S2-test-E5-20261203.log`|`artifacts/single/predictions/S2/test/E5-20261203/`|
|S2 结构对照补充|已完成|1 / 1|`s2-analysis.log`|`results/s2-supplement/`|
|Joint 入围宽度|已完成|1294 / 1294|`rq3-width.log`|`artifacts/single/rq3-supplement/joint/`|
|训练 NoScale-20261203|已完成|3 / 3|`fit-NoScale-20261203.log`|`artifacts/single/models/NoScale-20261203/`|
|S3-test-NoScale-20261203|已完成|1294 / 1294|`eval-S3-test-NoScale-20261203.log`|`artifacts/single/predictions/S3/test/NoScale-20261203/`|
|训练 NoScale-20261204|已完成|3 / 3|`fit-NoScale-20261204.log`|`artifacts/single/models/NoScale-20261204/`|
|S3-test-NoScale-20261204|已完成|1294 / 1294|`eval-S3-test-NoScale-20261204.log`|`artifacts/single/predictions/S3/test/NoScale-20261204/`|
|七项组合、纯 Max 与开发集热力图|已完成|1 / 1|`rq3-cached.log`|`results/rq3-supplement/`|
|入围宽度与耗时|已完成|1 / 1|`rq3-width-results.log`|`results/rq3-supplement/`|
|训练对照与统计复核|已完成|1 / 1|`rq3-analysis.log`|`results/rq3-supplement/`|

同一条目有部分写入但无完成凭据时，应先看对应日志和进程。训练保存最近一次优化器状态，每轮保存独立的适配器。

<!-- run-table-end -->

## 2026-12-21 23:26 +08

- 清单审计 blrk-inventory 退出码 0，耗时 296.55 秒。日志 `artifacts/logs/inventory.log`，逐报告源码与排除路径在 `artifacts/work/inventory/{split}.json.gz`。Java 的四个缺失路径另查上游压缩包，3 个 XML 在原包内，1 个 Java 路径不在原包内。
- 分块 blrk-chunks 使用 14 个进程，运行 `for s in train validation test ghrb; do python -m hyrer.single.chunks "$s"; done`。各阶段有独立完成记录。向量和检索通过 `scripts/blranker_index.sh S3 train validation test ghrb` 顺序执行，写入 `artifacts/work/{vectors,retrieval}/S3/`。

## 2026-12-21 23:30 +08

- S3 训练分块已完成 36486/36486 个文件版本、1263029 个物理块，约 459 秒，详见 `artifacts/work/chunks/train.json`。训练索引正在按精确文本匹配，`blrk-s3` 日志 `artifacts/logs/s3.log`。
- 两个历史向量库抽查结果在 `artifacts/work/legacy-check.json`。历史 SWE 库 1720/1720 命中，最低余弦 0.999062。单卡库 1719/1720，最低余弦 0.999749。复用实际历史向量会保留 BF16 组批差异。
- 监督入口为 `CUDA_VISIBLE_DEVICES=1 bash scripts/blranker_supervision.sh`，先在相同向量下核对原始检索和批处理，再按报告保存基础与教师记录至 `artifacts/single/supervision/{base,teacher}/`。日志 `artifacts/logs/supervision.log`。

## 2026-12-21 23:35 +08

- S3 训练和开发候选完成 600/600 与 400/400。训练 271318 条不同代码文本全部从同模型缓存读出，报告重新编码。固定向量下 Flask、Requests 共 1723 块精确分数与候选重放一致。另行从原始快照按不同 BF16 批次编码时，203 个入选块重合 200 个、候选文件集合相同、Requests 的前十顺序不同。以封存的索引和候选为正式输入。详见 `artifacts/work/smoke.json`。
- 监督会话已开始基础评分。训练恢复单测验证参数、随机状态、AdamW 动量和下一步更新与不中断运行相同。训练调用 `python scripts/train.py --single-experiment --arm E5 --seed 20261203`，六项仅替换目标和种子。恢复间隔为 10 个优化器步，每轮另存文件与逐报告损失。

## 2026-12-21 23:39 +08

- SWE 的 S3 候选完成 600 + 400 + 1294，每个划分都已生成原始分数和清单，无测试集调参。GHRB 分块进行中。
- 按用户后续要求，直接引用现有本地适配结果。最初的离线逐例复核在 SWE BM25、RRL 检查后已停止，未触发任何外部推理。使用 `python -m hyrer.single.external` 按身份导入原表及每报告 AP，日志 `artifacts/logs/external-reuse.log`，13 个方法与数据集组合均已对齐。补跑只沿用已有记录。
- 新增 `python -m hyrer.single.fairness` 只对保存的列表移除测试路径后发生变化的报告计分。原有成绩与新过滤结果隔离，`artifacts/work/fairness/`。历史补跑和本次的分布差异核验均不替代原主表。

## 2026-12-21 23:46 +08

- 全量 S3 结束，四个划分共 2428/2428，零失败，零空候选。训练、开发、测试、Java 分别有 29886、19937、64501、6691 个候选文件。四组去重后新增代码文本均复用通过模型与文本校验的本地向量，所有报告重新编码。
- 外部表导入完成 13/13。新增过滤核验使用 14 份保存的列表，均已完成，日志 `artifacts/logs/fairness.log`。原预算 LocAgent 没有需要移除的测试路径。
- 训练进程分别由 `blrk-train0`、`blrk-train1` 管理，每个种子单列日志。基础文件对和 4B 监督在 `blrk-supervision` 中依次生成。

## 2026-12-21 23:55 +08

- 基础 0.6B 已打分 600/600，591 条形成 7092 个文件对，9 条无正例。没有无负例或部分对报告。4B 监督仅覆盖采样文件，正在进行。第一项 E1 已写入恢复点。
- S3 向量复核命令为 `python -m hyrer.single.audit S3`，开发集单独在 `artifacts/logs/audit-dev.log`，其余三个划分在 `artifacts/logs/audit-s3.log`。400 条开发报告、4515303 条块相似度已通过复核，最大余弦绝对误差小于 2e-15。
- 评测队列入口为 `python -m hyrer.single.evaluate_queue 0` 和 `python -m hyrer.single.evaluate_queue 1`，均等待全部六个检查点。0 号设备在 400 条开发集上确认与冻结后实测 A、主模型、0.6B、4B 和 8B。1 号设备待冻结后做 Java 迁移、其余种子及结构消融。预检日志为 `artifacts/logs/online-preflight.log`。

## 2026-12-21 23:57 +08

- 全部 S3 余弦与候选复核完成。训练 6780743 块、开发 4515303 块、测试 14530107 块、Java 1745555 块。逐块绝对误差均小于 2.5e-15，三种聚合排名均和原始保存结果一致。凭据位于 `artifacts/work/audit/S3-*.json`。
- 一键入口 `bash scripts/blranker.sh --check` 在本机核对通过，日志 `artifacts/logs/check-entry.log`。可用 `bash scripts/blranker.sh --status` 从完成记录刷新本表。正式作业目前由独立持久队列运行，不重复提交。

## 2026-12-22 00:08 +08

- 共享监督和独立核验均通过，`artifacts/single/supervision/protocol.json` 记录 591 条、7092 对、σ = 4.993699015553988。4B 只读 7998 个入选文件、22406 个块，分差为正 6477、为负 600、为零 15。教师总时间 1102.62 秒，评分 1068.34 秒。六项训练共用同一批采样，E1 不读教师分数。
- `python -m hyrer.single.audit supervision` 在 600 条上独立复核通过，日志 `artifacts/logs/audit-supervision.log`。用 `python -m hyrer.single.ledger` 导出 [审计结果](results/blranker/audit/table.md)、完整 [文件对](results/blranker/audit/pairs.csv) 和逐报告状态。日志 `artifacts/logs/ledger.log`。
- E1 主种子仍在第一轮，E5 主种子于 00:07 启动。两者检查点目录分别为 `artifacts/single/models/E1-20261203/`、`artifacts/single/models/E5-20261203/`。4B 监督与这两项任务均未读取开发或测试成绩。

## 2026-12-22 00:09 +08

- 第一轮 E1-20261203 的 591 条训练顺序、逐条损失、平均值 0.3166897063、Q/V LoRA 参数形状与权重指纹已核对通过。适配器 1146880 参数、4.38645 MiB，位于 `artifacts/single/models/E1-20261203/epoch1/`。同一轮次的 E5-20261203 已保存优化器步恢复点。

## 2026-12-22 00:14 +08

- 四个 RQ 的构造样例联测已通过，只在临时目录核验，不计入实验成绩。正式出表需 `artifacts/single/selection/frozen.json`、所有评测完成记录和 S0/S1 复核凭据，命令为 `bash scripts/blranker.sh --analysis` 或深度核验 `bash scripts/blranker.sh --verify`。本时点尚未出正式成绩。
- 本地回归共 143 项，全部通过，无跳过，日志 `artifacts/logs/all-tests-offline.log`。首轮缺两个历史作者源码路径跳过 16 项，接入本地源码后还缺 GenLoc 分词依赖，补充原有 rrl-deps 后通过。额外依赖路径只用于测试，未加入训练与推理进程。

## 2026-12-22 00:18 +08

- `python -m hyrer.single.archive inputs` 生成 `artifacts/single/cache/blranker-inputs.tar`，5346744320 字节。127917 个文件均回读校验通过。SHA-256 为 `e42a00e5b30bcc7a9cb9ce8e130f4be926562f2b6b15fffe6867b12443d6670d`。逐文件明细在 `artifacts/single/manifests/inputs.json.gz`，日志 `artifacts/logs/archive-inputs.log`。
- 标准库检查已能从 CSV 核实 2428 条报告身份、原标签和全部文件对的采样资格与尺度。完整公开表核验入口为 `bash scripts/blranker.sh --check-results`，需等正式出表后使用。

## 2026-12-22 00:23 +08

- 完成已运行阶段的 [命令与版本记录](results/blranker/audit/jobs.csv) 及 [模型文件清单](results/blranker/audit/model-files.csv)。完整推理和训练成功后由分析流程补齐。
- 旧假设生成和结构加分的导入移到旧 ABC 入口内。改动仅影响何时加载历史模块，评分、选块、训练及先验公式不变。独立进程导入核验和 146 项测试均通过，详见 `artifacts/logs/isolated-tests.log`。
- `python -m hyrer.single.export train 1155 artifacts/examples/train-1155` 已验证可直接取出原始分数、输入、基础和教师逐块得分。日志 `artifacts/logs/example-export.log`。

## 2026-12-22 00:27 +08

- 本机执行 `bash scripts/blranker.sh --prepare-only` 命中 22 项已有记录，未再启动向量或监督计算。四个 S3 完成凭据、两份模型评分凭据、训练对与协议共 8 份 SHA-256 前后一致。日志 `artifacts/logs/prepare-resume.log`。
- [复现说明](docs/blranker-reproduction.md) 和新版 README 已整理。历史 README 使用同一 Git 内容标识保存在 [README-HyRER.md](README-HyRER.md)。原外层指针差异仍为原始 M HyRER，旧发布工作树仍干净。

## 2026-12-22 00:51 +08

- 训练完成 1/6。E1-20261203 用时 3642.1 秒，三轮平均损失 0.316690、0.200654、0.147356。全部 591 条报告顺序和 3 份权重均核验通过。第 3 轮权重摘要以 8007a0855c 开头。
- E5-20261203 已核验前两轮，已完成轮次的逐报告训练顺序与相同种子的 E1 一致。E5-20261204 已自动接续 0 号设备。

## 2026-12-22 01:10 +08

- 训练完成 2/6。预指定 E5-20261203 的三轮平均损失分别为 0.463984、0.314651、0.233712，单次耗时 3614.9 秒。第 3 轮权重为 `artifacts/single/models/E5-20261203/epoch3/adapter.safetensors`，SHA-256 为 `22ecbbff55d60d7a9f101baf863a8bdbd395b19f7a8a7cddb2550102cd834052`。
- 在 CPU 上将此权重装入原始 Qwen3-Reranker-0.6B，112 个张量共 1146880 个参数与磁盘逐一相等，所有模型参数冻结。只做加载检查，未读取新模型测试结果。日志 `artifacts/logs/adapter-load.log`。
- E5-20261204 已进入第 2 轮，E1-20261204 在第 1 轮。两项均沿用相同文件对。

## 2026-12-22 01:53 +08

- 训练完成 3/6。E5-20261204 用时 3646.5 秒，三轮平均损失 0.473279、0.316561、0.248388。第 3 轮摘要以 e19eb10661 开头，两份 E5 的全部轮次均通过核验。
- E1-20261204 已进入第三轮。E3-20261203 接续 0 号设备，启动前显卡负载检查等待一分钟。E3 的协议记录同一训练集 RMS，优化使用原始分差的均方误差。

## 2026-12-22 02:13 +08

- 训练完成 4/6。E1-20261204 用时 3612.3 秒，三轮平均损失 0.322589、0.204775、0.153620。第 3 轮权重摘要以 f1f29ebd63 开头。E1、E5 双种子全部完成。
- E3-20261203 已完成首轮，E3-20261204 已写入恢复点。已验证 13/18 份轮次权重和逐报告顺序。

## 2026-12-22 02:54 +08

- 训练完成 5/6。E3-20261203 用时 3645.1 秒，三轮平均分差 MSE 为 15.354331、10.879828、8.451924。第 3 轮权重摘要以 649f048658 开头。0 号训练队列退出码 0。
- E3-20261204 第三轮进行中。已验证 17/18 份适配器和各轮逐报告记录。开发集任务仍等待全部训练完成。

## 2026-12-22 03:11 +08

- **六次 LoRA 训练全部结束并通过核验。** E3-20261204 用时 3617.9 秒，原分差 MSE 为 15.518164、11.022650、8.444519。两个队列退出码均为 0。每轮均检查 591 条报告的次序与逐条损失、7092 对绑定、协议、训练目标、LoRA 形状和散列。18 份权重互不相同，单份 4.38645 MiB。总计 21778.81 秒单卡作业时间，两卡并行。
- [六次训练](results/blranker/rq4/training.csv) 与 [18 份权重位置和指纹](results/blranker/rq4/checkpoints.csv) 已发布。核验入口为 `hyrer.single.resources.training`，日志 `artifacts/logs/checkpoints.log`。
- 03:09:30 已启动 400 条开发报告的唯一确认。首批 66 条的输入、原始逐块分数回放及计时结构已验证，尚未计算完整开发集成绩。测试和迁移等待冻结。

## 2026-12-22 03:23 +08

- 开发集 400/400 完成，全部成功。03:21:54 确认并冻结唯一一次预设融合，A、Max、Full 的开发 MAP@10 依次为 64.48%、71.81%、72.23%。固定主模型文件 SHA-256 与 `artifacts/single/selection/frozen.json` 一致。结果在[确认表](results/blranker/validation/table.md)。
- `python -m hyrer.single.stage validation` 已逐报告验证 400 条线上与离线排名。再取第一个开发样本 2（dataset_row），通过 export 和原始 scripts/run.py 的 --scores 入口复核 146 个块、50 个 z 和 10 个 u，输出完全一致。见 `artifacts/logs/stage-validation.log` 与 `artifacts/logs/validation-example.log`。
- 后续评测已在冻结后启动，未使用测试和 Java 调参。

## 2026-12-22 03:31 +08

- GHRB 134/134 完成，零失败。通过 `python -m hyrer.single.stage ghrb` 逐报告回放及统计，日志 `artifacts/logs/stage-ghrb.log`。A 与 Full 的 MAP@10 为 54.145% 和 64.420%，配对差 10.275 个百分点，95% 区间 [5.881, 14.898]。相对原预算 BLAgent 和旧 ABC 的差均未达显著。
- [迁移表](results/blranker/rq4/table.md)和[Java 案例](results/blranker/cases/ghrb-analysis.md)已单独验收。622 个标签均有逐路径证据，331 个标签来自同一报告。全量分析将另核对这 11 份迁移 CSV 的一致性。RQ4 的项目和效率部分仍待其余推理。
- 同卡独立实测 A 1294/1294 完成，零失败，逐报告在线时间合计 151.514 秒，日志 `artifacts/logs/eval-S3-test-A.log`。SWE 主模型与 E1-20261203 正在并行推理。

## 2026-12-22 03:38 +08

- 补充独立核验的跨表引用、项目样本与胜平负检查，避免归档时读取自身仍在写入的日志。12 项回放及表格测试通过，日志 `artifacts/logs/verifier-tests.log`。两卡一键流程也已模拟开发确认异常退出，均能及时报错，可按原命令恢复。6 项工作流测试通过，日志 `artifacts/logs/workflow-tests.log`。
- 以上改动不改变训练、推理、融合、样本或统计约定。已封存的开发确认和 Java 预测保持原样。

## 2026-12-22 04:14 +08

- S3 的 E1-20261203 和主 E5-20261203 各 1,294 条全部成功。主模型与 A 都在同一 RTX 4090 上独立计时，主模型在线用时合计 2,479.61 秒。0.6B 与 E1 第二种子正在并行处理。
- `python -m hyrer.single.stage rq1` 核验通过。日志 `artifacts/logs/stage-rq1.log`，逐报告回放 `artifacts/work/verified/rq1/cases.json.gz`，7 份 CSV 与 Markdown 的指纹保存在 `artifacts/work/verified/rq1-tables.json`。[RQ1 主表](results/blranker/rq1/table.md)中 Full 的 MAP@10 为 75.471%，相对原预算 BLAgent、追加预算 LocAgent、过滤后 BLAgent 分别增加 6.145、3.110、4.860 个百分点。三组逐报告差与 Holm 校正另由标准库核对通过。
- 新 A 与 Full 首位命中 813 和 946 条。旧 AB+C 的 MAP@10 为 76.418%，新 Full 低 0.947 个百分点。项目和新旧对比已由固定主模型回放生成中间表，位于 `artifacts/work/verified/primary/`。RQ2 和 RQ4 仍等待容量对照实测。

## 2026-12-22 04:18 +08

- [中文报告](results/blranker/EXPERIMENT_REPORT.md)已补充 RQ1、固定主模型的收益分解、项目与新旧比较。额外复核 SWE 的 39 项项目及 4 项历史比较，逐报告 AP 差、胜平负与校正均一致。中间表和两份逐文件记录的核对值为 `artifacts/work/verified/primary-checks.json`。
- [SWE 案例](results/blranker/cases/test-analysis.md)及[逐文件记录](results/blranker/cases/test-files.csv)覆盖全部 2,057 个修复标签，保留 25 个快照缺失、185 个池外、232 个未入围及 1,615 个入围的标签。所有实验组按报告评价，不使用逐路径计数替换指标。

## 2026-12-22 04:56 +08

- E1 两个种子及原始 0.6B 均已完成 SWE 1,294 条推理，失败均为 0。通过原始预测中的最终文件序列、原始标签与完成清单独立核对 AP 和首位命中，结果保存在 `artifacts/work/verified/independent/`。0.6B、E1-20261203、E1-20261204 的 MAP@10 分别为 72.060%、74.980%、75.361%，首位命中分别为 891、938、944。训练目标完整检验仍待其他种子。
- A、Full、0.6B 的同卡端到端均值分别为 0.1171、1.9162、1.7726 秒。4B 运行中，已核对同一 GPU、开发锁、候选、查询编码器、BF16、预热行号和批次。1 号设备正在运行 E3-20261203。

## 2026-12-22 05:24 +08

- E3-20261203 独立检查通过，共 1,294 条，MAP@10 为 75.308%，首位命中 947 条，失败 0。第二个种子已自动接续。4B 的预热和同卡条件检查通过。
- 新版检查流程更新后的完整测试为 148 项通过，0 项跳过，日志 `artifacts/logs/post-verifier-tests.log`。

## 2026-12-22 06:44 +08

- E3 双种子与第二个 E5 均完成。六个适配器各 1,294 条、合计 7,764 条，失败为 0。逐个核对输入摘要、全部逐块分数数目、Max 与 Joint 的路径、最终排名、原始标签和用时。抽离最终排名单独计算逐报告 AP 后，经预先登记的 9 项训练目标比较与 Holm 校正，输出[训练目标逐报告表](results/blranker/rq3/objective-cases.csv)和[完整配对表](results/blranker/rq3/paired-objectives.csv)。独立核对版本保留在 `artifacts/work/verified/independent/`，待 RQ3 完整出表再比较。
- E1、E3、E5 双种子均值分别为 75.170%、75.247%、75.727%。E1 优于基础 0.6B，E5 相对 E1 和 E3 的均值比较经校正后均未达显著。E5 第二种子为 75.984%，依约保持主种子 75.471% 的部署决策。
- S0 正在编码 260,019 个去重文本，日志 `artifacts/logs/index-S0.log`。4B 评测进行中。RQ3 组件族及容量表仍未完成。

## 2026-12-22 07:06 +08

- S0 索引与检索 1,294/1,294。260,019 个去重正文新编码，向量阶段 1,189.41 秒，使用已核验的查询向量与 44,595 个相同物理文件版本。
- `python -m hyrer.single.audit S0 test` 核验 14,530,107 个块分数，最大绝对偏差 2.22×10⁻¹⁵，零空结果。日志 `artifacts/logs/audit-S0-test.log`，凭据 `artifacts/work/audit/S0-test.json`。另从原始字段检查 176,938 个入选片段均为纯正文索引、S3 重排，97,245 个与 S3 同一报告的共同块逐字段一致。E5 重排仍在运行。

## 2026-12-22 07:47 +08

- 4B 在同一 GPU 上评测 1,294 条全部成功。MAP@10 为 77.002%，首位命中 974 条。在线实测合计 10,022.42 秒，均值 7.7453 秒，峰值分配 9.308 GiB。已复核同批 64,501 个文件、177,949 个片段和全部输入摘要。8B 作业已启动。
- S0 完整重排 1,294 条全部成功。S0 的 A 和 Full 分别为 60.245% 和 74.123%，首位命中 691 和 929 条。S1 正在编码 277,787 个路径加正文的去重文本，物理分块保持不变。
- `python -m hyrer.single.export test 1` 分别导出 S0 主模型和 S3 原始 4B 的首份测试输入。使用 `python scripts/run.py --scores` 回放 139 与 142 个块、各 50 个 z、10 个 u，均与原始排序相同。日志为 `artifacts/logs/test-example.log`。

## 2026-12-22 07:49 +08

- 8B 在同一物理设备上完成 3 次预热并写入首批正式预测。已逐项核对三种原始重排模型与主模型的硬件、精度、批次、候选、开发锁、预热报告。
- 增强 `--check-results`，从逐项时延与显存独立验证各阶段、P95、Full−A 配对增量和评分成本比。12 项局部测试通过，含损坏计时表的拦截检查。日志 `artifacts/logs/cost-tests.log`。正式成本表仍等待 8B 完成。

## 2026-12-22 08:11 +08

- S1 索引与检索 1,294/1,294。277,787 个去重文本新编码，向量阶段 1,285.44 秒。与 S0、S3 的物理分区摘要相同。全部模式使用相同报告查询。
- `python -m hyrer.single.audit S1 test` 复核 14,530,107 个块分数，最大绝对偏差 2.89×10⁻¹⁵，零空结果。另逐一核对 177,479 个入选片段的路径、正文及 S3 重排文本，与 S3 同一报告共有 118,897 个相同片段。S1 A 的 MAP@10 为 65.026%，前 50 命中 1,272 条。日志 `artifacts/logs/audit-S1-test.log`。
- `python -m hyrer.single.archive structural` 已生成 `artifacts/single/cache/blranker-structural.tar`，3,953,264,640 字节，5,708 个成员回读通过，SHA-256 为 `443e23d5dc2a155042c83cf5c8ccf0aa39415db751bd9611dbbd7ddcafdf22cf`。清单 `artifacts/single/manifests/structural.json.gz`，日志 `artifacts/logs/archive-structural.log`。
- S1 重排及原始 8B 评测运行中。

## 2026-12-22 08:48 +08

- S1 重排 1,294/1,294，零失败，1 号队列退出码为 0。`python -m hyrer.single.stage rq3` 在 S3、S0、S1 上逐份核对入围集合和完整预测。日志 `artifacts/logs/stage-rq3.log`，表格指纹 `artifacts/work/verified/rq3-tables.json`。两份训练目标 CSV 与先前从原始排名独立生成的文件逐字节一致。独立核对三组前缀与全部 13 项组件检验通过。
- [RQ3 完整表格](results/blranker/rq3/table.md)已发布。S0、S1、S3 的完整 MAP@10 为 74.123%、74.884%、75.471%。相对单段的 Max 增加 2.055 个百分点，完整公式相对去 Joint 和去先验分别增加 0.515 与 0.764 个百分点，去先验的差在校正后未达显著。文件级 Max 与前三平均未分出显著差异。
- 14 项正式评测中已有 13 项写入完成凭据。剩下 8B 的全量评测仍在运行。

## 2026-12-22 08:51 +08

- 从原始逐块分数用未平移的 `0.1 × log(mean(exp(s/0.1)))` 复核全部 794,212 个 SWE 测试文件，最大绝对误差 1.67×10⁻¹⁶。该检查只读取现有结果，不改温度或增加模型对照。新增[首位文件特征](results/blranker/cases/aggregation-profile.csv)和[逐例明细](results/blranker/cases/aggregation-leaders.csv)。3,882 个首位及命中状态与正式 RQ3 一致，重新导出的全部修复路径明细与已提交的 CSV 逐字节一致。
- 回放和表格测试 13 项全部通过，含对非首位文件得分损坏的拦截。日志 `artifacts/logs/aggregation-tests.log`。已将 RQ3 完整结果、无显著差异的比较与失败分析写入[中文报告](results/blranker/EXPERIMENT_REPORT.md)。

## 2026-12-22 08:54 +08

- 核验复现流程时发现最初的离线分析从已有过滤汇总表读数。已改为直接读取 `artifacts/work/inventory/label-audit.json.gz` 和报告身份重建，保留 Java 压缩包中的 3 条范围外路径。在空目录生成的两份过滤 CSV 和预备任务清单均与 Git 版本逐字节一致。
- 调整运行命令的路径还原，使换工作树后仍按原执行目录转换相对路径。无模型与评分改动。完整回归 150 项全部通过，无跳过，详见 `artifacts/logs/archive-path-tests.log`。

## 2026-12-22 08:57 +08

- 新增 `bash scripts/blranker.sh --check-archives`。已验证隔离导出的 Git 源码能从临时目录加载，未包含任何 `results/blranker`，且还原逻辑拒绝覆盖已有文件。13 项回放和归档测试通过，日志 `artifacts/logs/archive-restoration-tests.log`。全量跨目录复现要等 8B、正式出表和 inference 归档之后执行。

## 2026-12-22 12:26 +08

- 最后的 8B 作业于 12:23:20 写入完成凭据，两条评测队列退出码均为 0。8B 在 1,294 条上全部成功，MAP@10 为 77.657%，首位命中 982 条，在线计时合计 16,314.16 秒。14 份评测累计 16,062 份预测，0 失败。每份独立从保存的路径列表与原始标签计算汇总并记录 `artifacts/work/verified/independent/`，未改用其他种子。
- 12:24 启动 `bash scripts/blranker.sh --verify`，日志为 `artifacts/logs/verify.log` 和 `artifacts/logs/analysis.log`。正在对 6 份检索记录、训练监督、预测、全部表格再次核验，暂未标记为最终验收。
- 评测队列结束后无本实验 GPU 任务。计时为同一物理卡、非独占整机条件。结束时观察到的新 GPU 任务在该设备的正式评测完成之后才启动，另一张卡的使用与本次部分时段可能并行。原 HyRER 发布工作树仍干净，外层工作树原有 Git 链接差异和运行期间新增的 `external_top10` 相关未跟踪项均未触碰。

## 2026-12-22 12:31 +08

- `bash scripts/blranker.sh --verify` 于 12:30:05 成功结束，总用时 352.67 秒，凭据 `artifacts/work/runs/workflow.json`。复核 6 份检索集合、56,631,922 个逐块余弦，最大绝对差 2.89×10⁻¹⁵。600 份监督、7,092 个文件对、18 份适配器和 14 组预测均通过。2,428 条报告身份及全部标签与原划分一致。
- 已生成 [RQ1](results/blranker/rq1/table.md)、[RQ2](results/blranker/rq2/table.md)、[RQ3](results/blranker/rq3/table.md)、[RQ4](results/blranker/rq4/table.md) 及[逐报告明细](results/blranker/cases/table.md)。4 份结果凭据共对应 52 份 CSV 和 Markdown，逐一比对指纹通过。SWE 86 组及 Java 17 组不同的配对检验已执行，跨表复用相同原始检验。历史、项目、案例及已独立验收的结果一致。外部模型未调用。
- `bash scripts/blranker.sh --check-results` 和仅加载标准库的 `PYTHONPATH=src .venv/bin/python -S -B -m hyrer.single.public` 均通过。40 个任务的日志与凭据均存在，逐份校验通过。15 项前期准备任务只记录完成时的代码版本，启动版本留空。禁用 GPU 后的最终回归 150 项全部通过，无跳过，见 `artifacts/logs/final-tests.log`。
- `python -m hyrer.single.archive inference` 已封存评测与训练产物，回读 16,240 个成员，319,098,880 字节。SHA-256 为 `9eedc09a1cfd01392a93591b790fc1393eeb788f8afc63c5631f4bac1bf95f35`，见 `artifacts/logs/archive-inference.log`。下一步从三组输入归档在独立空目录做整套 CPU 复现。

## 2026-12-22 12:35 +08

- `bash scripts/blranker.sh --check-archives` 退出码为 0，日志 `artifacts/logs/reproduce.log`。从 `d040146` 单独导出 Git 代码，在空目录中禁用 GPU，恢复 inputs、structural、inference 共 149,865 个成员，未解包 analysis 或使用预存统计缓存。75 份 CSV、7 份 Markdown 表格和 20 项输入清单均逐字节通过，累计 102 项。空目录在核验后自动清理。
- 用 `python -m hyrer.single.export` 与 `python scripts/run.py --scores` 核验训练行 1155 的监督导出和测试行 1 的容量对照。四组重排输入逐字节一致，各模型分别从缓存还原全部 50 个候选的顺序，见 `artifacts/logs/final-example.log`。
- 手写的同卡成本、阶段时长、评分比和主比较表已逐格校对，全部 50 个进度项的输出目录和日志均在。正式报告见[中文实验报告](results/blranker/EXPERIMENT_REPORT.md)。

## 2026-12-22 12:36 +08

- `python -m hyrer.single.archive analysis` 已在提交 `e6b3aaf` 上封存统计、回放、结果、报告与日志。回读 376 个成员，67,993,600 字节，日志为 `artifacts/logs/archive-analysis.log`。归档内 86 份结果文件与本工作树逐文件一致。
- 四组归档共 150,241 个成员、9,687,101,440 字节，均在写入时逐成员回读。独立执行 `sha256sum -c` 已通过四个整包的校验。目录为 `/data/xrz/bug-localization/blranker-single-v1/cache`，清单见 [blranker-archives.sha256](docs/blranker-archives.sha256)。18 份权重和 40 份任务凭据已核对，记录中的 17 个阶段代码版本均可在分支历史中追溯。
- 本次正式训练、推理、统计与归档任务均已结束。未启动可选实验，未合并或推送。历史 HyRER 工作树、旧结果及划分未修改。

## 2026-12-22 19:54 +08

- 原核心实验随后按要求推送至 `origin/experiment/blranker-single-retrieval@037ddeb`。本次 GHRB 是其后的独立补充。固定 E1 与 E5 同为种子 20261203、第 3 轮。三组新推理不训练、不用 GHRB 选参、不更改候选或外部方法。先运行通用 0.6B，再运行 E1 和 4B。
- [补充配置](configs/ghrb-supplement.json)记录同候选五项比较及原输入指纹。Full 对通用 0.6B、通用 0.6B 对 A、E1 对通用 0.6B、Full 对 E1、Full 对 4B 为一个新增 Holm 族，沿用每项 20,000 次按项目分层配对 Bootstrap 与 20,000 次双侧配对随机化，种子 20261218。原 Full 对 A 的检验保持不变。
- `bash scripts/blranker_ghrb.sh --check` 通过。已核对所有 134 条输入和 E5 预测摘要、开发锁、E1 适配器及原结果清单。补跑命令为 `bash scripts/blranker_ghrb.sh --device 1`，总日志 `artifacts/logs/ghrb-queue.log`，分模型日志 `artifacts/logs/eval-S3-ghrb-<模型>.log`。逐例原分在 `artifacts/single/predictions/S3/ghrb/<模型>/cases/`。原来同卡运行的 E5 只读复用。
- 19:52 观察到 1 号卡空闲但服务器可用内存接近零。先等待可用内存恢复再加载模型，沿用按报告写入的断点。

## 2026-12-22 20:03 +08

- 持久会话 `blrk-ghrb-queue` 已启动。首次运行使用 `21443d6` 的推理入口，队列结束后单独运行 `bash scripts/blranker_ghrb.sh --analysis`。新入口可在一条命令中完成推理与分析，见[复现说明第 8 节](docs/blranker-reproduction.md)。目前主机内存与交换空间均接近耗尽，1 号卡空闲，等待主机内存恢复，尚无新增预测。
- 按原候选路径与标签独立重建 A 和 E5 的所有排名。核对 6,691 个文件、17,962 个片段、622 个原标签，134 条报告的所有指标均与原表一致。首次补充测试 5 项通过，覆盖候选顺序、不可达标签、断点和设备等待。新比较将单独输出至 `results/ghrb-supplement/`。

## 2026-12-22 20:51 +08

- 主机内存恢复，1 号卡在 20:46:21 开始执行通用 0.6B。该模型已于 20:50 写入 134 份预测，全部成功，重排请求合计 223.50 秒。已核验候选、每份预测的全部片段分、Max、Joint、融合与原始标签。独立复核日志 `artifacts/logs/ghrb-audit-06.log`。
- 通用 0.6B 的 MAP@10 为 60.128%，首位命中 88 条，Full 相对它提高 4.291 个百分点，27 胜、92 平、15 负。五项 Holm 检验等待另外两个模型。回归测试 155 项全部通过，无跳过，日志 `artifacts/logs/ghrb-full-tests.log`。原结果 `bash scripts/blranker.sh --check-results` 仍通过。

## 2026-12-22 20:57 +08

- E1-20261203 第 3 轮已完成 134 条，零失败。独立逐例复核 MAP@10 为 62.595%，首位命中 88 条，较通用 0.6B 新增 7 条、丢失 7 条。E5 相对 E1 增加 1.825 个百分点，22 胜、98 平、14 负。见 `artifacts/logs/ghrb-audit-e1.log`。
- 4B 于 20:55:48 启动。在 4B 推理期间已按补充计划将其余 4 对的原始统计保存在 `artifacts/work/ghrb-supplement/tests/`。这次只预计算原始统计，待五组结果齐备再作统一 Holm 校正。

## 2026-12-22 21:20 +08

- 4B 于 21:14:02 完成 134/134，零失败。三份新推理及总队列均以 0 退出。全部使用 1 号 RTX 4090、相同预热样本和批次。原 E5 和三份新推理的硬件指纹与输入校验通过，原始模型身份、分词器、适配器与对应 SWE 评测一致。额外导出原始行 0，四组模型的输入逐字节相同，逐块分、z、u 和排名均可离线重建。
- `bash scripts/blranker_ghrb.sh --analysis` 已完成，见 `artifacts/logs/ghrb-analysis.log` 和 `artifacts/work/ghrb-supplement/complete.json`。独立复查 670 份排名、536 份计时与原始标签，见 `artifacts/logs/ghrb-audit-all.log`。先前的 4 项原始统计与出表值一致。五项校正中 E5 对通用 0.6B 的增益显著，差 4.291 个百分点，pH 为 0.01325。E5 对 E1 差 +1.825，对 4B 差 −0.060 个百分点，均未达显著。
- `bash scripts/blranker_ghrb.sh --archive` 封存 859 个成员，160,348,160 字节，见 `artifacts/logs/ghrb-archive.log`、`artifacts/single/cache/blranker-ghrb-supplement.tar` 和 `artifacts/single/manifests/ghrb-supplement.json.gz`。[整包 SHA-256](docs/ghrb-supplement.sha256) 通过核对。未改写原核心实验四组归档。
- `bash scripts/blranker_ghrb.sh --check-archives` 从 `58f15c1` 提交导出代码，禁用 GPU，从空目录重建 8 份 CSV 和 1 份 Markdown 表格，结果逐字节一致。见 `artifacts/logs/ghrb-reproduce.log`。补充与原实验各自的 `--check-results` 均通过。新增工作按阶段本地提交，未推送。

## 2026-12-23 10:59 +08　S2 补充对照

- 已复核原计划 §5.1、S3 切块指纹、1,294 条 SWE 测试输入、原报告向量、基础模型、开发集冻结记录与 E5-20261203 第三轮适配器。30 项冒烟测试和 `bash scripts/blranker_s2.sh --check` 通过。
- 本次新增 S2 索引和 E5 重排。索引按 S0 正文、S1 加路径、S2 再加类名、S3 再加签名递进，统一保留原 S3 正文及物理边界，重排统一使用 S3 文本。仅 S2 重新编码、计算候选与先验。保留其他档位及全部外部基线结果。
- 在查看 S2 结果前固定 `configs/s2-supplement.json`。S2 对 S1、S3 对 S2 各检验 A 和 Full 的逐报告 AP@10。将四项与原 RQ3 结构及评分项的 13 项原始检验合并后统一做 17 项 Holm 校正。原 13 项表格及原校正值保持不变。
- 运行与续跑用 `bash scripts/blranker_s2.sh --predict --device 1`，队列日志 `artifacts/logs/s2-queue.log`，各阶段输出见进度表。待预测与 CPU 核验后单独发布至 `results/s2-supplement/`。

## 2026-12-23 11:13 +08　核对既有索引和回放规则

- 已逐块核实原 S0、S1、S3 的 44,595 个文件版本、1,608,492 个物理代码块。检索文本去重后各为 260,019、277,787、291,887 条，全部匹配对应向量键。已对照每一条原候选输入及原发布的输入指纹，三档合计 532,366 个入选片段的检索文本及完整 S3 重排文本一致。
- 运行 `bash scripts/blranker.sh --check-results` 和 `bash scripts/blranker_ghrb.sh --check-results`，原表均通过只读核验。159 项离线回归测试通过，日志见 `artifacts/logs/s2-cpu-tests.log`。
- S2 在 1 号卡编码 280,078 个唯一文本，按完成分片断点续跑。索引完成后将用 `bash scripts/blranker_s2.sh --check-index` 独立核验各档文本键。

## 2026-12-23 11:26 +08　S2 纯检索完成，冻结 E5 评分中

- `bash scripts/blranker_s2.sh --check-index` 已验证全部四档索引文本键。S2 共 280,078 个唯一文本，137 个分片，复用原报告向量。索引日志见 `artifacts/logs/index-S2.log`，四档文本核对见 `artifacts/logs/s2-index-keys.log`。
- 1,294 条报告全量通过，复核 794,212 个文件和 14,530,107 个逐块余弦分数，最大绝对误差 3.11×10⁻¹⁵。入选 64,501 个文件、177,743 个块，9 份报告不足 50 个文件，0 份为空。原标签均保留。独立校验值见 `artifacts/work/audit/S2-test.json`。
- 纯检索 MAP@10 为 66.2021%，Top-1 为 786/1,294，Top-50 为 1,263/1,294，Recall@50 为 94.7631%。已与 SWE 划分协议和按原标签直接计算的指标核对，临时汇总见 `artifacts/work/s2-supplement/verified-retrieval.json`。
- E5-20261203 第三轮在 1 号卡预热通过，按原顺序逐例评分，日志见 `artifacts/logs/eval-S2-test-E5-20261203.log`。160 项回归测试通过，日志 `artifacts/logs/s2-tests-e0101d8.log`。

## 2026-12-23 12:03 +08　S2 评分完成

- `bash scripts/blranker_s2.sh --predict --device 1` 的索引、逐块复核和重排三阶段均以 0 退出。1,294 份预测的报告身份、候选指纹、独立片段分数、文件级 Max 及 Joint 记录数量已核对。四档 E5 协议中的权重、融合、预热顺序、配置与基础模型身份一致。
- 下一步运行 `bash scripts/blranker_s2.sh --analysis`。将按完整原始标签计算每个报告的两组排名并合并四档名次，随后再从归档独立复现。

## 2026-12-23 12:08 +08　S2 全部完成，归档独立复现通过

- `bash scripts/blranker_s2.sh --analysis` 和 `bash scripts/blranker_s2.sh --check-results` 均通过。核对 1,294 个原始报告身份、2,588 个 S2 排名、四档 710,109 个入选块的实际文本、全部时间记录和 17 项检验。终版纯检索与前期独立汇总一致。日志 `artifacts/logs/s2-analysis.log`。
- S2 纯检索 MAP@10 66.20%，Top-1 60.74%，Top-50 97.60%，Recall@50 94.76%。Full MAP@10 75.09%，Top-1 73.34%，Recall@10 88.70%。S2 比 S1 的纯检索差值 +1.176 pp，Full 差值 +0.208 pp。S3 比 S2 分别 +1.523 pp、+0.378 pp。统一校正后两次纯检索差异显著，Full 均未达显著。保留 S3 原主配置。
- `bash scripts/blranker_s2.sh --archive` 封存 8,076 个文件，共 2,378,536,960 字节。数据盘位置 `artifacts/single/cache/blranker-s2-supplement.tar`，清单 `artifacts/single/manifests/s2-supplement.json.gz`，[归档摘要](docs/s2-supplement.sha256)。日志 `artifacts/logs/s2-archive.log`。
- `bash scripts/blranker_s2.sh --check-archives` 从 `e50b562` 独立导出，移除补充表与统计缓存的依赖，禁用 GPU，重建 12 个 CSV 和 1 份 Markdown 表格，全部逐字节一致。日志 `artifacts/logs/s2-restore.log`。160 项回归测试和主实验、GHRB 只读核验均通过，见 `artifacts/logs/s2-tests-e50b562.log`。用 `hyrer.single.export test 9` 导出的真实样例位于 `artifacts/work/s2-supplement/example-9/`。
- [中文结果与案例](results/s2-supplement/README.md) · [分档指标](results/s2-supplement/adjacent.csv) · [17 项差异、区间、胜平负及校正](results/s2-supplement/paired.csv) · [逐报告并排核对](results/s2-supplement/paired-cases.csv)。已结束本批全部任务，原主表、外部对照、历史分支与原始标签未修改。

## 2026-12-23 12:58 +08　追加前十评分、入围宽度及损失对照

- 已核对 S3 输入、原始预测、训练监督、开发冻结、0.6B 权重与两份 E5 的 3 轮适配器。训练与恢复冒烟测试 20 项通过，日志 `artifacts/logs/rq3-supplement-smoke.log`。固定方案见 `configs/rq3-supplement.json`，原六次训练、原表和外部方法保持原样。
- 选一组无 σ 的联合损失对照 NoScale，用原两种子各训练 3 轮并以第三轮评测。只将 KD 的除数改为 1，保留实测 RMS 校验、η=0.125 和 7,092 对带符号教师分差。首队列 `python -m hyrer.single.rq3_queue --lane 0 --device 1` 跑 20261203，第二队列 `--lane 1 --device 0` 先补入围宽度再跑 20261204。队列日志 `artifacts/logs/rq3-lane{0,1}.log`。
- H=5 和 H=10 的准确率均复用原前十，H=5 单独计时。第 11–20、21–50 名各计一次新增 Joint。按实际可用文件数截断，前缀以外保留 Max 顺序。预设同宽去 Joint 对照。原组件 17 项增加 8 项，训练目标 9 项增加 15 项，分别重新计算族内 Holm 值。
- 仅在 400 条开发报告对 β=0…1、λ=0…8 做描述性网格回放。固定原主模型和系数，保留所有网格点。离线输出独立写入 `results/rq3-supplement/`。

## 2026-12-23 13:08 +08　原始分数回放与开发集敏感性

- 0 号卡上的 Joint 扩展及 1 号卡上的 NoScale-20261203 训练正常运行。前五个文件只为测时而独立打分，H=5 指标仍从冻结的前十重放。原主实验与本轮 Joint 使用同一物理卡和相同批次设置。
- `python -m hyrer.single.rq3_records` 核对 400 条开发报告及 1,294 条测试报告上原始 0.6B 和六个适配器的逐块 Max、文件顺序、原 Full、耗时与指纹，日志 `artifacts/logs/rq3-replay.log`。已用 `python -m hyrer.single.rq3_cached` 生成[七种组合及纯 Max 对照](results/rq3-supplement/cached.md)，日志 `artifacts/logs/rq3-cached.log`。
- 新增 Joint-only MAP@10 73.9433%，NoMax 74.6439%，原有五行及各模型 Full 均与封存结果一致。E1、E3、E5 纯 Max 的双种子均值分别为 72.9735%、73.3942%、74.1945%。
- [开发集网格](results/rq3-supplement/validation-grid.csv)全 357 项完成。原点 72.2334%，局部 25 项为 72.1339% 至 72.6500%。全网格最高 72.9968%，不据此改动主配置。[矢量热力图](results/rq3-supplement/validation-heatmap.pdf)已回读检查。

## 2026-12-23 13:26 +08　宽度扩展与独立复查完成

- `rq3-width` 已完成全部 1,294 条，失败 0。墙钟 1,259.78 秒，峰值分配 1,484,478,976 字节。64,501 个候选全部具备 Joint 分，沿用原 12,940 个前十分数，新增 51,561 个，原始证据与计时存放于 `artifacts/single/rq3-supplement/joint/`。日志 `artifacts/logs/rq3-width.log`。
- 运行 `bash scripts/blranker_rq3.sh --width-results`，日志 `artifacts/logs/rq3-width-results.log`。[H=5、10、20、50 的 MAP@10](results/rq3-supplement/width-results.md) 分别为 75.37%、75.47%、75.63%、75.63%，Joint 平均秒数为 0.123、0.230、0.448、1.051，后两项由分段实测相加。H=10 相对同宽去 Joint 提升 0.515 pp，25 项 Holm 校正后 p=0.01425。与另三个宽度的差异均未达显著。
- 对 6,470 个 H=5 计时副本用原分词器复原批次。批量和补齐后长度都相同时 1,247 个文件的分数全部一致，各种差异都发生在形状改变时。独立 H=5 改变 36 条报告的前五顺序及 6 条的首位，副本 MAP@10 为 75.4803%。按预先约定仍从原始前十重放正式 H=5，保留[逐文件分数](results/rq3-supplement/joint-scores.csv)、[批次复查](results/rq3-supplement/batch-check.csv)与[计时副本](results/rq3-supplement/timing-probe.csv)。
- 原有 17 项检验保留原始统计量，追加 8 项后重新对 25 项校正。已独立重建七种组合和全部宽度排序，核验原始修复标签、逐报告 AP、胜平负、时间、Holm 校正。两份无缩放对照正分别在 GPU 1、0 运行，20261203 已完成首轮，已比对首轮 E5 与 NoScale 的报告次序完全一致。

## 2026-12-23 13:35 +08　逐报告核验与复现入口

- 已补充[前十命中变化](results/rq3-supplement/transitions.csv)和[完整修复标签的逐方案名次](results/rq3-supplement/gold-ranks.csv)。H=10 扩展至 H=20 仅 1 条报告改变首位，前十分别新增和丢失 9 条、7 条。H=20 至 50 的首位命中不变。固定前十后 Full 相对去 Joint 新增 16 条首位命中、丢失 5 条。
- [一键入口](scripts/blranker_rq3.sh)及[复现说明第 10 节](docs/blranker-reproduction.md)已加入。已用原发布文件对直接复算 591 条报告、7,092 个文件对、RMS=4.993699015553988 和 E5 两种子的 6 轮排序指纹，结果一致。原主实验、GHRB 补充和 S2 补充三组 `--check-results` 检查通过。172 项单元测试全部通过，日志 `artifacts/logs/rq3-tests.log`。
- 两种子无缩放训练仍在运行。两次完整测试、最终 24 项训练目标校正与补充归档重放均待执行。

## 2026-12-23 14:05 +08　首组训练完成，第二组进入第三轮

- `NoScale-20261203` 已完成 3 轮训练，591/591 有效报告，失败 0，墙钟 3,672.15 秒，峰值分配 2,361,679,360 字节。使用 `artifacts/single/models/NoScale-20261203/epoch3/adapter.safetensors`，指纹前缀 `5b78c72b2bfb`。已进入 `python -m hyrer.single.infer S3 test NoScale-20261203`，前 128 份输出通过 S3 输入身份、权重与逐块有限值检查，尚未汇总结果。
- `NoScale-20261204` 已完成 2 轮，第三轮运行中。两组累计已保存 5 份适配器，训练协议与报告顺序已核验。阶段日志、命令和结果见上表、`artifacts/work/runs/` 及 `artifacts/logs/rq3-lane{0,1}.log`。
- [3.4.2 和 3.4.3 数值及案例](results/rq3-supplement/README.md)已与 CSV 核对。无缩放对照与完整 3.5 检验待两组评测后统一汇总。

## 2026-12-23 14:26 +08　两种子训练完毕，均在测试中

- `NoScale-20261204` 已完成全部三轮，每轮 591 条报告、7,092 对样本，失败 0，墙钟 3,726.48 秒，峰值分配 2,361,679,360 字节。第三轮权重位于 `artifacts/single/models/NoScale-20261204/epoch3/adapter.safetensors`，指纹前缀 `701ebd376757`。
- [E5 与 NoScale 逐轮记录](results/rq3-supplement/training.csv)已核对 12 份适配器、损失及逐轮顺序指纹。按同一种子和轮次匹配时，仅蒸馏分母相关设置改变，原始监督指纹不变。
- 两种子均已按相同 S3 队列启动 `python -m hyrer.single.infer S3 test NoScale-<种子>`。已核验两份第三轮权重和首批逐报告输出。全部测试完成后再计算两种子汇总、扩展训练检验族并归档。

## 2026-12-23 15:06 +08　正式预测与统计已核验，补充归档已封存

- 两种子 NoScale 均完成 1,294/1,294 条测试，合计 2,588 份预测、355,898 个片段分，失败 0。测试墙钟分别为 2,304.05 和 2,340.01 秒。新增五个 GPU 作业的耗时、显存、开始与结束版本、输入协议、日志均见[运行记录](results/rq3-supplement/runs.csv)。
- `bash scripts/blranker_rq3.sh --analysis` 已从原始分数生成并核验全部结果。日志 `artifacts/logs/rq3-full-replay.log`、`rq3-analysis.log`。E5−NoScale 双种子均值在 Max 为 +0.349 pp，在 Full 为 +0.241 pp，24 项 Holm 校正后均未达显著。两种子差值方向相反。[全部训练对照](results/rq3-supplement/analysis.md)与[逐例 AP](results/rq3-supplement/objective-ap.csv)已保留。
- `bash scripts/blranker_rq3.sh --check-results` 和三个旧结果核验命令均通过，见 `artifacts/logs/rq3-check-results.log`。导出 NoScale-20261203 原始数据行 1，已从 50 个文件、142 个片段和 10 个 Joint 文档核验原排序。原版 SWE、Java、S2 和划分均无改动。
- `bash scripts/blranker_rq3.sh --archive` 已封存并逐项回读 15,200 个文件，414,771,200 字节。[归档指纹](docs/rq3-supplement.sha256)，日志 `artifacts/logs/rq3-archive.log`。下一步独立空目录回放。

## 2026-12-23 15:09 +08　追加实验全部完成并通过隔离复现

- `bash scripts/blranker_rq3.sh --check-archives` 已从 `6eb5d15` 导出不含 RQ3 补充表的干净代码，逐文件恢复 15,200 个归档成员。禁用 GPU，不带补充统计缓存，重建 26 份 CSV、3 份 Markdown 表和 SVG、PDF、PNG 三份热力图。32 个文件指纹全部一致，清单 SHA-256 为 `8904ad242cbce92c4fd680fc5861792855905747a4ecb620e2b00df280456298`。日志 `artifacts/logs/rq3-restore.log`，退出码 0。
- [中文总结](results/rq3-supplement/README.md)已覆盖 3.4.2、3.4.3、3.5 及缩放对照。表格、案例、差值、区间、校正 p 与文件链接均逐项核验。训练目标的 E5−E1 双种子平均增量从纯 Max 的 +1.221 pp 变为 Full 的 +0.557 pp，校正 p 分别为 0.00120、0.21149。原主模型 E5-20261203 第三轮保留。
- 主实验、GHRB、S2 及 RQ3 追加实验共 67 项均有完成凭据。8 个追加条目全部结束，未重跑本地适配论文，未更新主分支或远程。

## 2026-12-26 12:26 +08　SWE-bench 测试集补齐三种子训练目标对照

- 固定 S3 候选和第 3 轮。E1、E3 用 20261205 各训练 444 步，E5 复用同种子的默认配置检查点（η=0.125）。两次训练完成后，运行期间更新的启动脚本在退出时报错。重新执行训练命令后均通过已有权重校验，最终适配器张量与训练断点逐项一致。
- E1、E3、E5 各新增 1,294 份测试预测，合计 3,882 份，零失败。加入前两个种子后，九个模型在当前融合下的分组平均 MAP@10 分别为 0.749092、0.746563、0.756026。部署模型仍为 E5-20261203。
- [三种子表 7](results/blranker-objectives/table.md)分列 Max、当前融合和原冻结融合。[复核命令](docs/blranker-objectives.md)可从片段分和 Joint 分重建九个适配器、两个通用基线的排名，复算 36 项配对检验。原双种子与 NoScale 的结果保留在 [RQ3 补充实验](results/rq3-supplement/README.md)。
