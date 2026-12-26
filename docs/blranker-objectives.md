# 单路 BLRanker 三种子测试集复现

本次补跑针对 SWE-bench 的 **1,294 条测试报告**。原实验的 20261203、20261204 两个种子保留原始预测，新增种子 20261205。三个目标均使用第 3 轮的独立适配器。测试集只评估固定配置。原有[开发集敏感性实验](../results/blranker-sensitivity/README.md)的 400 条报告独立统计。

## 训练设置

[补跑配置](../configs/rq3-objectives.json)登记了测试与训练划分、模型、输入记录、配对检验和两套融合权重。[原始训练配置](../configs/training-single-a.yaml)保持不变。固定学习率 5e−5、Q/V LoRA 秩 8、α=16、梯度累积 4 份报告，每轮 148 步。原 600 条训练报告中 591 条有可用监督，采样种子 20261203 固定，每条 12 对。训练种子控制初始适配器和每轮报告次序。

|训练目标|20261205 的权重来源|监督与损失|
|---|---|---|
|E1|从 0.6B 基座训练 3 轮|仅标签，训练不载入教师分数|
|E3|从 0.6B 基座训练 3 轮|仅拟合 4B 教师的有符号分差|
|E5|复用同一种子默认训练轨迹的第 3 轮|标签损失加经过原训练集 RMS 缩放的分差损失，η=0.125|

E5 的[逐轮记录](../results/blranker-sensitivity/training.csv)中选择 `run=reference`、`seed=20261205`、`epoch=3`。这条轨迹共训练 5 轮，第 3 轮与原三轮设置采用相同参数、固定学习率和第 444 步停止位置。后续两轮的更新没有写回第 3 轮文件。核对模型身份、训练协议、每轮样本次序及权重哈希。E1、E3 使用同一个原始训练程序和断点机制，所有新增文件都写入 `artifacts/blranker-objectives/`。

## 测试与统计

1. 使用原 S3 单路候选，逐条核对身份、候选顺序、文本证据、检索先验和标签。每个模型独立计算全部片段分数，再合并阅读该模型 Max 排名前十的文件。片段和合并阅读批量分别为 8 和 4。每个测试任务预热 3 份报告，预热不计入结果。
2. 对同一份输出分别报告 Max、当前报告融合 `0.70z + 0.30u + 1.5p`、原冻结融合 `0.75z + 0.25u + 4p`。其中 z 是文件最高片段分，u 是合并阅读分，p 是检索先验。融合只重排前十，平分沿用前一阶段的次序。原有两种子的单模型结果及通用 0.6B、4B 基线从原始分数重建。
3. 所有修复路径保留在 AP@10 和 Recall@10 分母。每份报告先按三个种子平均各项指标，再对 1,294 条报告求平均。首位命中数分种子列出。三次训练的样本标准差用于描述种子间波动。
4. 以同一份报告配对，对 E1 减通用 0.6B、E5 减 E1、E5 减 E3 三个对照分别计算各个种子和三种子均值的 MAP@10 差。按项目分层配对自助抽样和双侧配对随机化检验各 20,000 次，随机种子 20261218。区间为逐项 95% 区间，各排名方式的 12 项检验分别做 Holm 校正。原双种子和 NoScale 对照仍按各自原检验范围归档。

## 命令

在单路工作树根目录使用[原实验环境](blranker-reproduction.md)。训练和推理依赖本地 0.6B 基座、封存监督、训练与测试候选、原始测试输出、开发集确认记录和 E5 第三种子默认权重。已完成的训练和推理会校验原有记录，未完成的任务从已有进度继续。每组的两个命令可在两张空闲显卡上分别运行。

```bash
bash scripts/blranker_objectives.sh --train E1 0
bash scripts/blranker_objectives.sh --train E3 1

bash scripts/blranker_objectives.sh --test E1 0
bash scripts/blranker_objectives.sh --test E3 1

bash scripts/blranker_objectives.sh --test E5 0 1
bash scripts/blranker_objectives.sh --status
bash scripts/blranker_objectives.sh --analysis
```

只有一张显卡时依次运行各项任务，每次只传一个可用设备编号。传入多张卡时，按报告序号在设备间分配整条报告，每条报告只由一张卡推理。多卡并行用于缩短补跑时间，在线延迟仍使用原来的独占单卡测量。分析需要 NumPy、librsvg 和 Cairo，结果经复核后发布到[三种子实验目录](../results/blranker-objectives/README.md)。

## 不用显卡的独立复核

```bash
bash scripts/blranker_objectives.sh --check-results
bash scripts/blranker_objectives.sh --statistics
```

第一条只需 Python 3.12 标准库。从 [inputs.csv](../results/blranker-objectives/inputs.csv) 读取每条报告的候选、先验和片段归属，从 [scores.jsonl.gz](../results/blranker-objectives/scores.jsonl.gz) 读取片段分和各自前十顺序的 Joint 分。文件序号从 0 开始。复核程序重新排序，核对原始修复标签、全部指标、均值、逐项差值、胜平负和校正后的 p 值。第二条使用 NumPy 重新抽样，核对全部 36 组区间和原始 p 值。
