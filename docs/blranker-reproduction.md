# 复现单路检索与 BLRanker

根目录为本分支的独立工作树。运行时保持原仓库、旧结果及已封存模型只读。控制参数见[单路配置](../configs/blranker.yaml)、[训练配置](../configs/training-single-a.yaml)和[统计约定](blranker-protocol.md)。所有命令从本工作树根目录执行。

## 1　选择复现层级

|目的|入口|需要的资产|
|---|---|---|
|核实已提交的表格、标签、名次、校正与实测成本|`bash scripts/blranker.sh --check-results`|完整出表后的 Git 文件，Python 3.12 标准库|
|从归档单独重建整套结果，并逐文件核对|`bash scripts/blranker.sh --check-archives`|同一提交的代码、完整表格、三份输入归档和清单、基础模型、相同依赖环境，临时磁盘空间约 12 GiB|
|确认本地资产与原始报告身份|`bash scripts/blranker.sh --check`|基础模型、快照和数据集；未导入历史输出时还需保存的路径列表|
|查看阶段、命令、日志与输出|`bash scripts/blranker.sh --status`|本次运行的完成凭据和进度文件|
|用原始评分重放并生成 CSV 和 Markdown|`bash scripts/blranker.sh --analysis`|完整本次实验产物、模型本地目录与 Python 依赖，无需 GPU|
|再核对每个块的余弦值、全部文件对与源标签|`bash scripts/blranker.sh --verify`|上一行加数据集、分片与原位置的配置|
|仅准备共享训练监督|`bash scripts/blranker.sh --prepare-only --devices 0 1`|本地输入、兼容 GPU 和独立输出位置|
|完整执行或断点恢复|`bash scripts/blranker.sh --devices 0 1`|同上。单卡顺序执行可用 `--devices 0`|

已发布表格用 `--check-results` 只读核验。该入口独立检查每组比较的逐例差和 Holm 校正，也从五组逐报告计时明细核对时延分位数、阶段总和、峰值显存、配对额外时延和成本比。它不重新调用模型或重新抽样。若要重建原始置信区间与随机化检验，在全新工作树中解包第 5 节所列前三组归档后使用 `--analysis`。

重新运行正式实验请使用新的工作树和独立的空产物目录。对中断任务执行同一命令会沿用已有凭据和同一份封存输入。不要在已有手动训练或评测队列仍运行时重复提交整个流程。

## 2　环境和只读资产

本服务器使用 Python 3.12、PyTorch 2.11.0+cu128、Transformers 5.19.0 和两张 NVIDIA RTX 4090。见[运行依赖清单](../results/blranker/audit/environment.csv)。从头安装时先按硬件配置对应的 PyTorch，再按 `requirements.txt` 准备依赖。现有工作树的 `.venv` 指向已有环境。运行脚本启用本地模型和数据集离线模式，禁用分词器并发，每进程分别限制 OpenMP、OpenBLAS 与 MKL 的线程数。

在**空白工作树**中连接相同的服务器输入时可使用以下命令。链接均不带强制覆盖选项。独立复现可以让新的 `artifacts/single` 直接位于该工作树。数据盘上应另选全新目的地。

```bash
set -eu
base=/data/xrz/bug-localization
mkdir -p artifacts/logs artifacts/work
ln -sT "$base/models" models
ln -sT "$base/datasets" datasets
ln -sT "$base/repos" repos
ln -sT "$base/results" artifacts/legacy-results
ln -sT "$base/cache/embeddings" artifacts/legacy-embeddings
mkdir artifacts/single
```

本次实际的 `artifacts/single` 链接到 `/data/xrz/bug-localization/blranker-single-v1`。既有 `models`、`datasets`、`repos`、`results` 与 `cache/embeddings` 从不作为新实验的写入目标。工作树根目录 `cache` 是新建的冒烟缓存。基础模型目录为 Qwen3-Embedding-0.6B 和 Qwen3-Reranker-0.6B、4B、8B，完整文件摘要见[模型清单](../results/blranker/audit/model-files.csv)。

- SWE 输入为 `datasets/swe_bench_formatted/test` 和 `repos/<owner>/<repo>/<before_fix_sha>/{snapshot.json,source/}`。报告在原始格式化数据集中的行号固定，依照 `data/splits/protocol.json` 划分。
- Java 输入为 `datasets/ghrb_formatted/test`、`datasets/GHRB_sources/repository_aliases.json` 与同目录下的仓库快照。保留原始 ZIP 检查 Java 以外的标签。重建时快照元数据中记录的来源路径需要解析到相应的 source 目录。已封存数据重放不必重新物化仓库。
- 原预算、追加预算与逐例 AP 来自 Git 的旧结果表。仅新增过滤敏感性检查需要 `artifacts/legacy-results` 下的已存预测，精确路径在 `configs/blranker-external.json`。可用 `BLR_RESULTS` 指向这些路径的根。已有 `artifacts/work/fairness` 时复用校验过的输出。无外部模型调用。
- `artifacts/legacy-embeddings` 下只接纳通过编码器和数据校验的向量，可用 `BLR_LEGACY` 改路径。缺失文本才计算新向量。历史 BF16 批次和新批次的尾数可能不同。需要逐例复现本批结果时使用封存分片与查询向量。

## 3　正式流程和恢复

```bash
bash scripts/blranker.sh --check
tmux new-session -d -s blranker-repro -c "$PWD" 'bash scripts/blranker.sh --devices 0 1 >> artifacts/logs/workflow.log 2>&1'
bash scripts/blranker.sh --status
```

按指定设备的物理编号启动，子进程只看到一张 GPU。若显存或利用率显示已有任务，队列等待。首次执行会核对样本和快照，构造两条训练报告的原始冒烟输入。随后按训练、开发、测试、Java 顺序构建 S3，审计所有保存的余弦、文件聚合、块序和先验，并预检长开发查询。已有历史外部结果按身份接入。本次实际执行的各阶段可部分并行，见[命令和时间](../results/blranker/audit/jobs.csv)。

基础模型用 Max 在 S3 训练候选上采样，固定 seed 20261203。4B 只评分被采到的文件，监督协议保留全部符号，按文件对而非报告计算分差残差 RMS。无正例、无负例报告不进入训练，存在不足 12 对时保留全部有效对。所有损失先在报告内平均，每步累积至多 4 条。第 1、2、3 轮都存权重，每 10 个优化器步更新包括优化器和随机状态的恢复文件。

两条训练队列分别是 E1-20261203、E5-20261204、E3-20261203 和 E5-20261203、E1-20261204、E3-20261204。全量训练核对后第一条评测队列确认 400 条开发报告，写入唯一 `selection/frozen.json`。其后 A、主模型、原始 0.6B、4B、8B 在同一张物理卡上独立计时。另一条队列等待冻结，运行 Java、其余五个检查点、S0 和 S1。两个索引变体只在测试快照上重新编码代码，沿用已封存的查询向量和物理分块。

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 仅在手工分阶段恢复时使用。下列命令分别给出共享监督、单次训练与一个评测的入口。
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --single-experiment --prepare
CUDA_VISIBLE_DEVICES=1 python scripts/train.py --single-experiment --arm E5 --seed 20261203
CUDA_VISIBLE_DEVICES=0 python -m hyrer.single.infer S3 test E5-20261203
```

`artifacts/work/runs` 存任务最近一次运行状态，`history` 存已退出的尝试，日志为 `artifacts/logs/<任务名>.log`。先检查对应 `.exit` 和完成凭据，空退出文件意味着命令还没有记录退出码。收到系统中断时，已写完的向量分片、监督记录、各轮适配器、报告预测均可复用。更换数据、模型文件、训练协议、设备或计时批次时不要接续旧实验。身份不符、缺文件和未完成任务会停止核验，不能当成零分报告。

## 4　逐报告重放与扩展

原始数据集的 `dataset_row` 从 0 开始，`position` 从 1 开始。SWE 的 position 为未划分前的全局位置。Java 有自己的行号空间。关键索引见[身份表](../results/blranker/audit/identities.csv)。每个导出示例使用一个新目录，避免覆盖。

```bash
export PYTHONPATH=src
python -m hyrer.single.export train 1155 artifacts/example-train-1155
python -m hyrer.single.export test 1 artifacts/example-test-1 --model E5-20261203
python scripts/run.py --input artifacts/example-test-1/input.json \
  --scores artifacts/example-test-1/scores.json --output artifacts/example-test-1/replayed.json
```

`input.json` 可直接交给原有单报告入口。`scores.json` 含逐块原分、Max 顺序、z、u 与实际最终排名，`joint.json` 保留按物理标识拼接的文件文本，`measurement.json` 保存硬件计时关联信息。训练报告另有 base 与 teacher 两份记录。离线重算可改变已评分前十内的融合，扩大 Joint 范围或更换片段会需要对应的新评分。

对一条新 Python 报告独立推理时指定单路配置和新权重。Java 的正式批处理入口在 `hyrer.single.inventory` 选择 .java。以下默认配置的单仓库示例选择 .py。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/preprocess.py --single-route \
  --config configs/blranker.yaml --report report.txt --repository /path/to/pre-fix-source \
  --output artifacts/new-input.json
CUDA_VISIBLE_DEVICES=0 python scripts/run.py --config configs/blranker.yaml \
  --adapter artifacts/single/models/E5-20261203/epoch3 \
  --input artifacts/new-input.json --output artifacts/new-scores.json
```

## 5　中间产物、统计和归档

|相对工作树的目录|主要文件与用途|
|---|---|
|`artifacts/work/inventory/`|每个划分的报告、修复标签、快照身份、路径到文件版本的映射及排除原因|
|`artifacts/work/chunks/<分块指纹>/`|按源码版本存原文、裁剪后的结构字段、行号、字节区间及物理块 ID。通过 `hyrer.single.chunks.load_chunks(key)` 读取|
|`artifacts/work/vectors/<模式>/<划分>/`|分片 .npy、文本 SHA-256、编码器身份、旧向量来源。S3 的 queries 保存查询向量、截断信息与时长|
|`artifacts/work/retrieval/<模式>/<划分>/`|raw 与 inputs 各一份 `{dataset_row:04d}.json.gz`。raw 保存全量块分数和三种完整文件顺序，inputs 保存选中路径、先验、块原文和索引及重排文本|
|`artifacts/single/supervision/`|base 与 teacher 的逐报告分数，`pairs.json.gz`、`protocol.json` 为最终采样与尺度|
|`artifacts/single/models/<目标>-<种子>/`|protocol、model、progress、restart.pt、各 epoch 下的适配器、训练摘要与按实际报告顺序保存的 losses|
|`artifacts/single/predictions/<模式>/<划分>/<模型>/`|protocol、complete 与逐例 cases，含输入摘要、块标识、分数、排名、用时、峰值显存|
|`artifacts/work/replay/`|逐报告所有正式对照的排名、命中位置、各指标及计时|
|`artifacts/work/analysis/tests/`|按项目顺序和差值数组复用的原始配对统计，Holm 调整按研究问题族单独写表|
|`results/blranker/`|Git 中可复核的核验表、开发决策、逐报告指标、四组研究结果及辅助表|

原始 AP@10 以全部去重的修复路径数作分母，查询失败保留且计零。Top-50 记录是否至少命中一次，Recall@50 逐报告计算再平均。CSV 的准确率为 0 到 1，Markdown 展示百分数。检验以 AP@10 为主，差值乘 100 后为百分点。置信区间按每项比较分别计算。两种子均值先在同一报告内计算，每个训练目标仍为 1294 个观测。详细检验族和辅助比较规则见[判断规则](blranker-protocol.md)。

为便于迁移，可以在阶段结束后单独存档。先完成共享监督和 S3 核验，再存 inputs。structural 要求已核对 S0、S1。inference 和 analysis 在四个研究问题的表格通过验收后保存。在独立实验中，同一分组已有归档时只读回校验。

```bash
export PYTHONPATH=src
python -m hyrer.single.archive inputs
python -m hyrer.single.archive structural
python -m hyrer.single.archive inference
python -m hyrer.single.archive analysis
python -m hyrer.single.archive inputs --verify-only
```

数据盘的 `artifacts/single/cache/blranker-<组>.tar` 只收录本次产物，清单在 `artifacts/single/manifests/<组>.json.gz`。每个成员都在写入后逐一回读。inputs 包含 S3 索引、候选、监督、已导入的外部表和额外过滤核验。structural 保存测试集 S0、S1。inference 保存模型目录、开发集锁与预测，analysis 保存回放、运行记录、统计、日志和表格快照。归档不含基础模型和原仓库全量源码。

本次四个文件共 9.02 GiB。数据盘目录为 `/data/xrz/bug-localization/blranker-single-v1/cache`。下表对应本次已核验的发布版本。完整指纹见[归档 SHA-256](blranker-archives.sha256)。

|分组|文件数|字节数|归档时提交|
|---|---:|---:|---|
|inputs|127,917|5,346,744,320|`797fdbc`|
|structural|5,708|3,953,264,640|`57ab579`|
|inference|16,240|319,098,880|`5de00f5`|
|analysis|376|67,993,600|`e6b3aaf`|

```bash
checksums="$PWD/docs/blranker-archives.sha256"
(cd /data/xrz/bug-localization/blranker-single-v1/cache && sha256sum -c "$checksums")
```

2026 年 12 月 22 日从提交 `d040146` 使用前三组归档完成了独立复现。日志为 `artifacts/logs/reproduce.log`。75 份 CSV 和 7 份 Markdown 表格的 SHA-256 与正式版本完全一致。手写报告和案例分析随 analysis 保存，另有 Git 版本记录。

在本分支发布结果后，可直接执行 `bash scripts/blranker.sh --check-archives`。该入口在 `artifacts/` 内新建临时目录，导出 Git HEAD 中除 `results/blranker` 以外的文件，校验并解包 inputs、structural、inference 三组。它禁用 GPU，不读取 analysis 归档或现有统计缓存，重新核验逐例预测和原始统计，在临时目录生成全部 CSV 和表格，最后比较发布清单中每份文件的 SHA-256。临时目录在退出时自动清理。因环境版本也写入表格，跨环境时需要单独确认环境清单差异。

在新工作树重放已有 GPU 结果时，先配置只读模型输入，确保本地 `artifacts/work` 和 `artifacts/single` 是空白目录。校验本批发布的归档 SHA-256 后解包前三组即可。不要解包到原运行目录。如下命令中的 archive 指向已校验的数据盘归档文件夹。

```bash
archive=/data/xrz/bug-localization/blranker-single-v1/cache
for part in inputs structural inference; do
  tar --keep-old-files --no-same-owner -xf "$archive/blranker-$part.tar"
done
bash scripts/blranker.sh --analysis
bash scripts/blranker.sh --check-results
```

## 6　单元测试

本服务器的历史外部方法使用独立依赖。下列变量只在测试进程中设置，不能带入训练或推理。没有外部作者源码时相应封装测试会被跳过。单路部分可用 `PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_blranker*.py'` 和 `-p test_single_experiment.py` 分别检验。

```bash
runtime=/home/xrz/IRBL/bug-localization/.runtime
env GENLOC_AUTHOR_CHECKOUT="$runtime/external-baselines/genloc-code" \
    AGENTLESS_AUTHOR_CHECKOUT="$runtime/external-baselines/agentless-code" \
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 \
    PYTHONPATH="src:$runtime/genloc-deps:$runtime/rrl-deps:$runtime/agentless-deps" \
    .venv/bin/python -B -m unittest discover -s tests -v
```

## 7　长评测期间的分阶段验收

单独表格可以在全部依赖满足时提前核验。开发确认后用 `python -m hyrer.single.stage validation`，Java 预测完整后用 `python -m hyrer.single.stage ghrb`。SWE 的 A 和主模型均写满时可用 `python -m hyrer.single.stage rq1`，S0/S1 检索及评分、基础 0.6B 和全部六个适配器均完成时可用 `python -m hyrer.single.stage rq3`。这些命令只读评分，均要求已存在开发集锁。Java 子表先写入 `artifacts/work/verified/ghrb`，最后归入 RQ4。

一键流程直接在所有作业完成后出表。若存在提前验收的结果，最终汇总会逐 CSV 对比其指纹，发现差异则停止。正式统计计划和每项比较的报告集合在两种用法下相同。

## 8　追加的 GHRB 通用模型与 E1 对照

这组补充比较以已封存的单路实验为输入。入口为 `scripts/blranker_ghrb.sh`，独立的[配置](../configs/ghrb-supplement.json)固定候选、开发锁、训练产物、原结果清单和统计族。原 RQ4 的 Full 对 A 和外部论文表格继续保留。补充对照只新增通用 0.6B、与主模型同种子同轮次的 E1-20261203 和通用 4B，不生成新监督。

|目标|命令|
|---|---|
|仅检查冻结输入及原 E5 预测| `bash scripts/blranker_ghrb.sh --check` |
|依次补跑缺少的模型并完成离线分析| `bash scripts/blranker_ghrb.sh --device 1` |
|只补跑推理| `bash scripts/blranker_ghrb.sh --predict --device 1` |
|从逐块分数与 Joint 分数回放，核对原 A、E5 并出表| `bash scripts/blranker_ghrb.sh --analysis` |
|仅从 Git 内的完整排名与标签复核成绩、配对差、校正和耗时| `bash scripts/blranker_ghrb.sh --check-results` |
|单独保存 GHRB 补充归档| `bash scripts/blranker_ghrb.sh --archive` |
|从补充归档在隔离目录中用 CPU 重建所有补充表格| `bash scripts/blranker_ghrb.sh --check-archives` |

按服务器实际情况选空闲设备。本次用原 GHRB 评测的 1 号卡。加载前检查主机可用内存和 GPU 使用情况，按报告保存预测。中断后用同一设备重复该命令。原始记录在 `artifacts/single/predictions/S3/ghrb/<模型>/`，分析在 `artifacts/work/ghrb-supplement/`，表格在 `results/ghrb-supplement/`。每个文件的独立评分、合并阅读输入和完整预测也可按第 4 节的方法导出，例如 `PYTHONPATH=src .venv/bin/python -m hyrer.single.export ghrb 0 artifacts/ghrb-0-base --model 0.6B`。

在新工作树中追加推理时，先按第 5 节校验并解包原 inputs 和 inference 两组，接入原基础模型。单独核验补充归档时，只需将 `blranker-ghrb-supplement.tar` 和 `ghrb-supplement.json.gz` 分别放入 `artifacts/single/cache/`、`artifacts/single/manifests/`，保留同版本代码、依赖、已提交的结果与本地模型链接。补充包内保存 Java 全部检索记录、原始模型预测、E1 和 E5 检查点以及开发确认凭据。复现时禁用 GPU，排除补充表格与统计缓存，重新计算配对区间与检验。

## 9　追加 S2 结构对照

按方案 §5.1 在原 SWE 测试集上补齐 S2。单独的[补充配置](../configs/s2-supplement.json)锁定输入、模型和比较顺序。原始配置中仍只列首批完成的 S0、S1、S3。原版 RQ3 与补充表分别保存。

|模式|索引中位于正文之前的字段|重排输入|
|---|---|---|
|S0|无，空白正文用 `<empty>`|S3|
|S1|Path|S3|
|S2|Path、Class|S3|
|S3|Path、Class、Signature|S3|

共用 S3 的 512 词元预算、裁剪后的字段、物理区间、块 ID 和原始报告向量。去掉某个前缀字段时保留原正文。代码本身仍可能包含类名或函数定义。没有对应声明时，前缀以 `<module>` 和 `<none>` 表示缺少类名和函数签名。四档的候选、入选块、归一化先验独立计算，统一由冻结的 E5-20261203 第三轮重排。

|目的|命令|
|---|---|
|核对原样本、基础模型、适配器、查询指纹和真实分块样本| `bash scripts/blranker_s2.sh --check` |
|只运行 S2 编码、检索、逐块复核、预测，再续跑可跳过已有凭据的阶段| `bash scripts/blranker_s2.sh --predict --device 1` |
|在全量分片与原分块上独立核对四档索引文本键| `bash scripts/blranker_s2.sh --check-index` |
|从已保存预测重建所有补充表，复核四档入选片段的实际文本| `bash scripts/blranker_s2.sh --analysis` |
|顺序完成预测与出表，已有成果可断点续跑| `bash scripts/blranker_s2.sh --device 1` |
|只用 Git 文件和 Python 标准库核对标签、排名、指标、检验族和计时| `bash scripts/blranker_s2.sh --check-results` |
|独立封存，已存在的归档仅回读| `bash scripts/blranker_s2.sh --archive` |
|在空目录排除补充表和统计缓存，用 CPU 从补充归档重建并比对结果| `bash scripts/blranker_s2.sh --check-archives` |

在全新工作树补跑预测时，先按第 5 节恢复原 inputs、structural、inference 三组资产和本地模型。脚本仅补 S2，不训练、不触发外部基线。索引、逐块原始分数及入选输入分别在 `artifacts/work/vectors/S2/test/`、`artifacts/work/retrieval/S2/test/raw/`、`artifacts/work/retrieval/S2/test/inputs/`。预测保存在 `artifacts/single/predictions/S2/test/E5-20261203/`。进度和日志路径可用 `bash scripts/blranker.sh --status` 查看。

以下示例以原数据行 1 为例导出完整证据。目标目录须尚不存在。

```bash
PYTHONPATH=src .venv/bin/python -m hyrer.single.export test 1 artifacts/s2-report-1 --mode S2 --model E5-20261203
```

单独复现补充表需要对应版本的代码和原始 Git 结果、本地模型与原环境、`artifacts/single/cache/blranker-s2-supplement.tar` 及 `artifacts/single/manifests/s2-supplement.json.gz`。补充包内含四档实际入选文本、S2 向量及逐块分数、预测、运行记录、开发冻结及 E5 三轮检查点。复现时重新按 1,294 条报告身份对齐，以原标签重算 S2 的两个完整排名和逐报告指标。S2 对 S1、S3 对 S2 在 A 和 Full 上新增四项检验。与原 13 项的原始 p 值一起做 17 项 Holm 校正，原比较的区间、胜平负及原始 p 值保持原样。已发布的原表仍为 13 项校正。


## 10　追加前十消融、入围宽度与训练目标对照

本次追加内容使用 [RQ3 固定配置](../configs/rq3-supplement.json)。它记录原始 S3 队列、训练监督、开发集确认、预测和 E5 检查点的指纹，以及检验族和完整开发集网格。原始论文对照沿用已发表格中的记录。补充任务不运行其他方法，也不进行模型选择。

|目的|命令|
|---|---|
|核查封存输入、训练配置、E5 两种子三轮权重与基础模型|`bash scripts/blranker_rq3.sh --check`|
|从原逐块分数重建七项组合、原训练目标 Max 与 Full、开发集热力图|`bash scripts/blranker_rq3.sh --cached`|
|补齐 H 的 Joint 分数、跑两次无缩放训练及相应 S3 测试，再统一出表|`bash scripts/blranker_rq3.sh --devices 0 1`|
|按相同顺序在原始计时卡串行执行|`bash scripts/blranker_rq3.sh --devices 0`|
|已完成宽度扩展和原分数回放，重建宽度表与 25 项检验|`bash scripts/blranker_rq3.sh --width-results`|
|从已存全部逐块预测重新生成所有补充表和图，仅使用 CPU|`bash scripts/blranker_rq3.sh --analysis`|
|用 Git 中的原表与补充结果、Python 3.12 标准库独立逐条复核|`bash scripts/blranker_rq3.sh --check-results`|
|将独立重建统计所需的原始输入、各轮检查点和追加预测封存到数据盘|`bash scripts/blranker_rq3.sh --archive`|
|用不含本轮结果表的干净代码和补充归档重建全部输出，逐文件比对|`bash scripts/blranker_rq3.sh --check-archives`|

### 输入和恢复

在新工作树中重新执行 GPU 部分时，先按第 5 节恢复原 inputs 和 inference 两个包及模型，保留 Git 中的原版和 S2 结果。存量实验的 GPU 输出应放在相互独立的目录。第一张卡承担 H=5 测时、11–20、21–50 增量和 NoScale-20261204，第二张承担 NoScale-20261203。严格合并 H=10 的原始时间与新增时间时核对同一卡、驱动、CUDA 和 PyTorch。本轮使用原始 E5 计时的 GPU 0。补算宽度前，GPU 进程按主实验的前三条报告预热。更换物理机器时可用下述独立 CPU 重放复核已记录的时间。

命令记录在 `artifacts/work/runs/`，运行日志及退出码在 `artifacts/logs/`。可在 tmux 中执行上表命令，重复同一命令时跳过已有完成凭据的作业。训练状态按每 40 条报告和每轮结束时保存，推理按报告独立落盘，恢复时先验证已有数据。`bash scripts/blranker.sh --status` 从完成凭据和已写文件数刷新 [进度](../EXPERIMENT_STATUS.md)。仅在需要分卡恢复时使用以下命令。

```bash
PYTHONPATH=src .venv/bin/python -m hyrer.single.rq3_queue --lane 0 --device 1
PYTHONPATH=src .venv/bin/python -m hyrer.single.rq3_queue --lane 1 --device 0
bash scripts/blranker_rq3.sh --analysis
```

两条队列分别保留自己的运行锁。每个 NoScale 模型固定三轮，训练顺序与对应种子的 E5 逐轮一致。保留 σ 的训练集校验，仅把蒸馏分母改为 1，η 仍为 0.125。每个种子的第 3 轮权重参与测试，未按开发或测试成绩更换检查点。

### 不依赖 GPU 的重算

- 补充结果目录为 `results/rq3-supplement/`。用 `position` 连接表，`dataset_row` 从 0 开始。`cached-orders.csv` 的 A 列为原文件路径。所有排序数组中的序号均指向 A 的 **1 起始名次**，先从序号还原路径再对照 [未经筛选的标签](../results/blranker/audit/identities.csv)。同一输入还可用 `input_sha256` 校对。
- `joint-scores.csv` 的 `A_indices`、`z`、`u`、`p` 全部按主模型的 Max 顺序对齐。第 1–10 名的 u 取自原始预测，其余来自 `artifacts/single/rq3-supplement/joint/cases/`。`probe_5` 是 H=5 实测副本，仅检查重复评分。`width-timings.csv` 提供三个新增时间段和原 H=10 秒数。H=20 与 H=50 用逐报告求和后再统计分位数。`batch-lengths.csv` 记录按字符长度分批后核查形状所需的长度。`gold-ranks.csv` 保留各标签在每个方案中的名次，缺失为 `null`。
- `objective-scores.csv` 中各模型的 z 对齐于**自身**的 Max 排名，u 仅覆盖其前十。按 `cached-orders.csv` 和 `control-orders.csv` 的 `Max-模型名` 列把 z、u 映射回 A，再与按 A 对齐的先验配合。原始逐块 logits、片段 ID、位置及输入保留在 `artifacts/single/predictions/S3/test/<模型>/cases/` 和 `artifacts/work/retrieval/S3/test/inputs/`。在保留原逐块余弦和索引证据的工作树中可按下例导出一条完整报告，目标目录须尚不存在。
- `validation-head.csv` 仅含 400 条开发报告的 Max 前十。每格按 `(1−β)z + βu + λp` 重新排序。同分保留 Max 次序。β 从 0 至 1 步长 0.05，λ 从 0 至 8 步长 0.5。网格只作事后描述。绘图使用系统的 librsvg、Cairo、DejaVu Sans 和 Noto Sans CJK SC，重新生成 PDF 与 PNG 时需保留相同版本和字体。
- `--check-results` 独立重建全网格和所有测试排序的指标，核查入围集合、未命中标签、时间与分位数、监督对的符号和 RMS、种子对应的训练次序、胜平负与 Holm 校正。新增比较只有 8 项组件和 15 项训练检验，原有 17 项和 9 项保留原始 p、区间及检验指纹。若要重算新增检验的抽样过程，使用 `--check-archives`，其中不含原统计缓存。

```bash
PYTHONPATH=src .venv/bin/python -m hyrer.single.export test 1 artifacts/rq3-report-1 --mode S3 --model NoScale-20261203
```

独立 CPU 复现只需相应 Git 版本、上述环境、0.6B 本地模型与分词器、`artifacts/single/cache/blranker-rq3-supplement.tar` 及 `artifacts/single/manifests/rq3-supplement.json.gz`。恢复时先逐文件校验，重新生成 [结果清单](../results/rq3-supplement/manifest.json)，最后与已发布的清单逐字节比对。该补充包用于复核统计与中间分数，重训时的完整监督仍由原 inputs 包提供。

### 表 7 的 4B 教师

[表 7](../results/rq3-supplement/table7.csv)和[教师逐报告分数](../results/rq3-supplement/teacher-cases.csv)单独补算，保留原 RQ3 归档和检验族。只用仓库中的数据和 Python 标准库即可复核。

```bash
PYTHONPATH=src python3 -BS -m hyrer.single.rq3_teacher --check
```

按 `cached-orders.csv` 的 A 列对齐每个文件的最高片段分 `z_in_A_order`，降序排列，同分保留 A 的顺序。完整融合仅在教师自己的前十内使用 `0.75z + 0.25u + 4p`。其中 `u_in_Max_order` 按教师的 Max 前十排列，先验从 `joint-scores.csv` 的 `A_indices` 和 `p` 按文件对应。两阶段都以每份报告的全部修复文件为 AP@10 的分母。学生行取自 [max-full.csv](../results/rq3-supplement/max-full.csv)。

若需从原始片段分数重新生成两份 CSV，在已有 RQ3 补充包输入的环境中，另备原 inference 包中的 `artifacts/single/predictions/S3/test/4B/`，运行以下命令。程序核对原测试任务及每条预测的 SHA-256，并用冻结的 SWE 评测程序重新评分。

```bash
PYTHONPATH=src .venv/bin/python -B -m hyrer.single.rq3_teacher
```
