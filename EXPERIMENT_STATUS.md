# BLRanker 单路检索实验进度

本次基线为 `codex/hyrer-release@56d1752`，工作树为 `/home/xrz/IRBL/bug-localization/.runtime/blranker-single-retrieval`，分支为 `experiment/blranker-single-retrieval`。以下命令在该工作树执行。服务器使用北京时间。仅记录已经核验的完成项。

- 数据盘独立目录 `artifacts/single/` 指向 `/data/xrz/bug-localization/blranker-single-v1/`。本地 NVMe 上的 `artifacts/work/`、`cache/` 仅用于本次运行。所有旧结果与模型均保留。
- 固定主模型为 E5、20261203、第 3 轮。400 条开发数据仅确认一次默认融合，不按测试结果选型。训练种子均为 20261203、20261204，采样种子恒为 20261203。
- 方案文件 SHA-256 为 `420b935a03bfe8afaa012a64d282c6394a0ee8da3a5aaa5f7d56934e9cd6250d`。采用用户补充的六次训练与 8B 对照，跳过附录可选试验。

|阶段|进度|命令和产物|
|---|---|---|
|仓库及环境|已审计|外层 139ce19 原有 HyRER 指针差异保持不变。两张 4090，64 个逻辑 CPU，251 GiB RAM|
|预检|通过，130 项中 16 项因历史外部依赖跳过|PYTHONPATH=src:../../.runtime/genloc-deps .venv/bin/python -B -m unittest discover -s tests，artifacts/logs/verified-tests.log|
|单路原始快照冒烟|通过 2/2|scripts/preprocess.py --single-route --config configs/blranker.yaml，artifacts/smoke/{flask,requests}.json，artifacts/logs/smoke-raw.log|
|数据与过滤审计|清单 2428/2428，121219 个唯一合格源码版本待逐内容核验|python -m hyrer.single.inventory，artifacts/work/inventory/|
|S3|训练开发 1000/1000，测试与跨语言进行中，日志 artifacts/logs/chunks.log，命令 python -m hyrer.single.chunks SPLIT|训练 600，开发 400，测试 1294，GHRB 134|
|监督|基础评分进行中|0.6B Max 采样和一次 4B 评分|
|LoRA|0/6|E5、E1、E3 各两次，保存全部 18 个轮次|
|开发冻结|待执行|仅 400 条，主 E5|
|SWE 推理|待执行|六个适配器和三个原始重排器|
|S0、S1|待执行|固定 S3 物理区间，重排统一 S3|
|GHRB 与计时|待执行|Java 零样本，SWE 同卡实测|
|外部复用与四个 RQ|待执行|原预算和事后补跑分列，逐例回放与配对统计|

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
