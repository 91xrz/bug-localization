# 单路 BLRanker 训练超参数复现

这组实验在原部署版本冻结后补做，使用 [S3 单路配置](../configs/blranker.yaml)和 [E5 联合监督](../configs/training-single-a.yaml)。[实验登记](../configs/rq3-sensitivity.json)固定训练材料、开发报告、原模型、原验证结果及两个断点的 SHA-256。程序将新产物写入独立目录，保留原先的部署决策和测试结果。

## 四组单因素设置

|因素|取值|默认值|保持不变的条件|
|---|---|---|---|
|学习率|1e−5、2e−5、5e−5、1e−4|5e−5|秩 8、η=0.125、第 3 轮|
|LoRA 秩 r|4、8、16、32|8|α=2r，学习率 5e−5、η=0.125、第 3 轮|
|蒸馏系数 η|0.0625、0.125、0.25、0.5|0.125|训练集 RMS 标尺、学习率 5e−5、秩 8、第 3 轮|
|训练轮次|1、2、3、4、5|3|学习率 5e−5、秩 8、η=0.125，读取同一训练轨迹|

四组共享同一个默认点，每个种子有 14 种不同配置，10 条训练轨迹。训练种子为 20261203、20261204、20261205。所有模型使用 Qwen3-Reranker-0.6B，冻结基座，只调整 Q/V LoRA。每个种子控制初始化和报告顺序。同一轮、同一种子的所有配置应有相同的报告次序。

从固定的 600 条训练报告中，591 条同时包含修复文件与其他文件。另 9 条没有正例。使用原先的采样种子 20261203，每条有效报告固定 12 对，共 7,092 对。4B 教师分差和原始 0.6B 分差残差的 RMS 为 4.993699015553988。每对的损失为

$$
\operatorname{softplus}(-\Delta z) + \eta ((\Delta z-\Delta t)/\sigma)^2 .
$$

其中 $\Delta z$ 和 $\Delta t$ 分别是学生和教师对同一对文件的 Max 分差。先按报告平均，再对每次更新的报告等权平均。四档 η 都使用同一 $\sigma$。[NoScale 对照](../results/rq3-supplement/README.md)将除数改为 1，单独报告。按 4 条报告累积梯度，最后一组用 3 条，每轮共 148 步。

## 两套融合权重

本组训练实验的登记配置沿用原权重 β=0.25、λ=4。另按[融合权重补算](../results/rq3-supplement/fusion/table.md)增加一组固定权重 β=0.30、λ=1.5，具体取值来自原主种子第 3 轮的 357 格开发集网格。第二组在实验运行期间追加，只用作探索性复核。两套权重在各自的 14 个配置间保持不变，共用原始逐块分数、各模型的 Max 前十、Joint 分和检索先验。

程序核对原主种子在两种权重下的全部开发指标与原网格一致。每套权重内的 13 项比较各自做 Holm 校正，区间和检验以本套权重下相同种子的默认训练配置为参照。两套分析共用 400 份报告。没有根据每个检查点重新调整融合权重。

## 权重与开发集的复用

- 20261203、20261204 的默认配置读取原第 1 至 3 轮权重。程序核对第 444 步的适配器张量、AdamW 一阶和二阶矩、随机状态及训练记录，在新目录恢复到第 4 轮，续训到第 740 步。
- 20261205 从初始模型开始连续训练 5 轮。三种子的 9 个非默认学习率、秩和 η 设置均从初始模型开始，各训 3 轮。新增轮次共 2×2 + 5 + 9×3×3 = 90，含原来 6 轮共 96 轮。
- 秩 16、种子 20261204 的训练在队列重启后，从第 2 轮已处理 240 条报告的断点恢复（累计第 208 步）。核对了训练次序、三轮损失记录和第 444 步的最终权重。
- 原 20261203 默认配置已有开发集评分，直接校验和回放。其余 41 个检查点在同一批 400 条报告上独立推理。输入固定为单路原报告检索的 S3 非测试候选，最多 50 个文件，每个文件最多 3 块。不同模型分别计算自己的 Max 前十及其 Joint 分，按 $0.75z + 0.25u + 4p$ 和 $0.70z + 0.30u + 1.5p$ 分别融合。Max 每批 8 块，Joint 每批 4 个文件，分数并列时保留上一阶段顺序。
- 评价分母保留完整修复标签。对每条报告先平均三个种子的 AP@10，再计算该配置减默认点的配对差值。按项目分层进行 20,000 次自助抽样，另做 20,000 次双侧配对随机化检验，随机种子 20261220。13 项检验统一做 Holm 校正。区间为逐项 95% 区间，反映报告抽样不确定性。种子波动用三次独立训练的样本标准差描述。开发集已用于多项分析，检验只作探索性解释。

## 执行与复核

在单路分支的项目根目录运行。核验公开结果仅需要 Python 3.12 标准库，无需本地模型、原始代码库或显卡。

```bash
bash scripts/blranker_sensitivity.sh --check-results
```

此命令核对原记录的身份和修复标签、96 份训练记录、每轮报告次序和三种子设置。再用 `inputs.csv` 中的候选顺序、先验与片段归属，以及 `scores.jsonl.gz` 中的逐块分和按本模型 Max 前十排列的 Joint 分，从头重建 16,800 份预测。最后核对两套权重的逐报告得分、42 个验证结果、三种子均值、相对差值、胜平负和 Holm 校正。详见[当前报告权重](../results/blranker-sensitivity/b030_l1p5/table.md)和[原冻结权重](../results/blranker-sensitivity/table.md)。

安装 NumPy 后可单独重新抽样计算两套原始 p 值及区间。

```bash
PYTHONPATH=src .venv/bin/python -B -m hyrer.single.sensitivity_verify --statistics
```

重新训练需要原单路实验的 S3 训练和开发输入、固定的监督、原两个 E5 模型及其 `restart.pt`、原开发集预测、选择锁和本地 0.6B 基座。输入清单及哈希见[配置](../configs/rq3-sensitivity.json)。沿用[原环境](blranker-reproduction.md)，绘图另用系统 librsvg 和 Cairo。多卡时每张卡依次运行独立任务，单卡时只传一个设备编号。

```bash
bash scripts/blranker_sensitivity.sh --check
bash scripts/blranker_sensitivity.sh --devices 0 1
bash scripts/blranker_sensitivity.sh --status
bash scripts/blranker_sensitivity.sh --analysis
```

`--devices` 会在训练、推理后执行分析。中断后用相同命令继续，训练每 10 次更新保存进度，每轮保存权重，推理逐报告写入。原始产物在 `artifacts/blranker-sensitivity/{models,predictions,logs}`。只重算表格、检验和图时使用 `--analysis`。程序在临时目录验证所有结果后才发布到 [results/blranker-sensitivity](../results/blranker-sensitivity/README.md)。

[汇总与逐轮表](../results/blranker-sensitivity/table.md) · [所有指标](../results/blranker-sensitivity/sensitivity.csv) · [逐种子和权重](../results/blranker-sensitivity/sensitivity-seeds.csv) · [逐报告](../results/blranker-sensitivity/sensitivity-cases.csv) · [检验](../results/blranker-sensitivity/sensitivity-paired.csv)
