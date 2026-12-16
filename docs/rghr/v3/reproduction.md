# 复现、冻结与计算口径

[研究总结](README.md) · [算法](method.md) · [案例](examples.md) · [本轮配置](../../../configs/experiments/rghr_v3.json)

## 数据和冻结对象

- 沿用 600 训练、400 开发、1,294 正式测试的划分。96 条先导样本为原固定项目分层训练子集，不另计入总数。SWE 实验入口只接受 pilot、train、validation，未生成正式测试预测或用其选择参数。旧冻结清单中已有测试集摘要，复制清单不会读取其中的单条标签。
- [NoF 的既有冻结清单](nof_freeze.json) SHA256 为 `91f31aabd9df9f741d6479c691c430be20abcf58e14017faefcf940c20c3539d`。[研究参照凭证](reference.json) SHA256 为 `7039347e1da8dfb2800e535ff4f008a5fb1ca6b5cbb0c8475b70a13c8b860d29`。校验原有实现、配置、模型包清单、开发结果和双种子审计，再核对训练与开发的成员和互斥性。正式 B0 与 NoF 均保留。
- 依赖现有的 `results/rghr/v1`、`v2`、原始 A/B 完整排名、每块五视角分数、AST64 代码块、修复前源码及图缓存、原始假设与 `results/frozen_baselines/full_distilled_0p6b_20261204_v1`。本轮输出写到 `results/rghr/v3`。缓存摘要不一致会停止，原有文件保留。干净环境需要先按照[一轮说明](../reproduction.md)和[二轮说明](../v2/reproduction.md)准备相同数据。只调用评分函数不需要实验产物。
- [外部比较清单](stress_protocol.json) SHA256 为 `cb099e30deeb8cc5d33ffaf41f423857b4f478f4710ec29b13d0cc789a94af7e`。在产生本轮外部排名前锁定了两套队列、13 个 B/AB 方案、5 个 ABC 方案、比较项和评分代码。沿用此前见过的 LCA 50 条与 BeetleBox 的 Python 主语言 114 条。两套均与 SWE 项目分离，沿用各自原候选范围、报告和全部 updated_files。LCA 使用正文，BeetleBox 沿用标题与正文。测试路径可能是同时添加的回归测试。所有不可检索目标继续留在分母中。
- 独立测试证据实验的[训练选择清单](transfer_protocol.json) SHA256 为 `168cdb7cfcfddfc7e97e994a367a049882f64106a3b97d161fcbaea7ec8b1141`。此组只跑 SWE 的训练和开发。未利用外部结果改变已锁定的任一外部排名。

## 实际命令

按依赖关系合并书写，工作目录是仓库根目录。实验可按报告继续。本次使用物理 GPU 1，随后也使用空闲的 GPU 0，进程内编号均为 0。运行过的组有单独的日志和首批 150 条校验记录。报告以 400 条完整结果为准。重放同一目录会校验已有记录和批次，新的测时及绝对成本与缓存状态有关。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=.venv/bin/python
exp=scripts/experiments
ana=scripts/analysis
v3=results/rghr/v3

"$py" -B "$exp/rghr3_data.py" pilot train validation
"$py" -B "$exp/rghr3_rank.py" pilot train validation
"$py" -B "$ana/rghr3_eval.py" exclusion pilot train validation
"$py" -B "$exp/rghr3_calibrate.py" pilot train validation
"$py" -B "$ana/rghr3_eval.py" calibration pilot train validation
"$py" -B "$exp/rghr3_scope.py" pilot train validation
"$py" -B "$exp/rghr3_inventory.py" pilot train validation
"$py" -B "$ana/rghr3_eval.py" inventory pilot train validation
"$py" -B "$exp/rghr3_controls.py" pilot train validation
"$py" -B "$ana/rghr3_eval.py" support pilot train validation
"$py" -B "$ana/rghr3_stats.py"
"$py" -B "$ana/rghr3_path_effects.py"
"$py" -B "$ana/rghr3_strata.py"
"$py" -B "$ana/rghr3_examples.py"

"$py" -B "$exp/rghr3_external.py" prepare
"$py" -B "$exp/rghr3_external.py" seal
lock=cb099e30deeb8cc5d33ffaf41f423857b4f478f4710ec29b13d0cc789a94af7e
"$py" -B "$exp/rghr3_external.py" run --sha "$lock"
"$py" -B "$exp/rghr3_blocks.py" --sha "$lock"
"$py" -B "$ana/rghr3_stress.py"
"$py" -B "$ana/rghr3_audit.py"
"$py" -B "$ana/rghr3_plain.py"
OMP_NUM_THREADS=1 "$py" -B "$ana/rghr3_benchmark.py"

"$py" -B "$exp/rghr3_transfer.py" pilot train
"$py" -B "$ana/rghr3_eval.py" transfer pilot train
"$py" -B "$exp/rghr3_transfer_lock.py"
"$py" -B "$exp/rghr3_transfer.py" validation
"$py" -B "$ana/rghr3_eval.py" transfer validation
"$py" -B "$ana/rghr3_transfer_stats.py"
"$py" -B "$exp/rghr3_roles.py" pilot train validation
"$py" -B "$ana/rghr3_eval.py" roles pilot train validation
"$py" -B "$ana/rghr3_roles.py"
```

外部 B/AB 的单独汇总由以下命令生成，调用与内部相同的评价逻辑。

```bash
PYTHONPATH=scripts/analysis "$py" -B - <<'PY'
from rghr3_eval import evaluation
for cohort in ("lca", "bb"):
    evaluation("stress", cohort, external=True)
PY
```

```bash
export CUDA_VISIBLE_DEVICES=1
"$py" -B "$exp/rghr3_c.py" --group exclusion --prefetch
"$py" -B "$exp/rghr3_c.py" --group inventory --prefetch
"$py" -B "$exp/rghr3_c.py" --group exclusion RemoveAll FilterBoth PlainBoth FilterB
"$py" -B "$exp/rghr3_matched_c.py" --group inventory --limit 150 UnionClip UnionPlainClip PostClip UnionFull
"$py" -B "$exp/rghr3_matched_c.py" --group inventory UnionClip UnionPlainClip PostClip UnionFull CorpusFull CorpusPlain
"$py" -B "$exp/rghr3_transfer_c.py"
"$py" -B "$exp/rghr3_external_c.py" lca --sha "$lock"
"$py" -B "$exp/rghr3_external_c.py" bb --sha "$lock"

"$py" -B "$ana/rghr3_eval.py" exclusion validation --abc FilterB FilterBoth PlainBoth RemoveAll
"$py" -B "$ana/rghr3_eval.py" inventory validation --abc UnionClip UnionPlainClip PostClip UnionFull CorpusFull CorpusPlain
"$py" -B "$ana/rghr3_eval.py" transfer validation --abc TestEither
"$py" -B "$ana/rghr3_stats.py" --abc
"$py" -B "$ana/rghr3_strata.py" --abc
"$py" -B "$ana/rghr3_transfer_stats.py" --abc
"$py" -B "$ana/rghr3_stress.py" --abc
"$py" -B "$ana/rghr3_shift.py"
"$py" -B "$ana/rghr3_attribution.py" validation lca bb
"$py" -B "$ana/rghr3_finalists.py"
"$py" -B "$ana/rghr3_tables.py"
"$py" -B "$ana/rghr3_figure.py"
"$py" -B "$ana/rghr3_cases.py"
"$py" -B "$ana/rghr3_check.py"

PYTHONPATH=src:tests "$py" -B -m unittest discover -s tests -p 'test_rghr*.py'
PYTHONPATH=src:tests "$py" -B -m unittest test_frozen_reports test_frozen_distilled_baseline test_lightweight_hypothesis test_report_hypothesis
```

调度时，在 GPU 1 的 exclusion 流程尚在计算 FilterBoth 时，又在 GPU 0 分担 FilterB 和 PlainBoth 的记录。主流程遇到相同的记录会检查后复用。这些命令属于成本记录，按上面的顺序重放已覆盖同一批样本。TestEither 也在 GPU 0 上执行。

```bash
CUDA_VISIBLE_DEVICES=0 "$py" -B "$exp/rghr3_c.py" --group exclusion FilterB
CUDA_VISIBLE_DEVICES=0 "$py" -B "$exp/rghr3_c.py" --group exclusion --limit 200 PlainBoth
CUDA_VISIBLE_DEVICES=0 "$py" -B "$exp/rghr3_tail.py"
```

尾部辅助任务只补算尚未完成的样本，使用主流程相同的评分器和完整输入摘要。它在第 251 至 400 条之间逆序执行，在正序任务接近前退出。辅助任务不产生评价值，主流程按原始顺序重新加载并审计全体报告。

## 候选、选块和重排

B、A 分别最多 50，AB 最多 50。保留不满 50 的原始样本，不补入测试文件来凑数。开发集 Flask #5014 和 #5063 各只能返回 33 个实现候选，Requests #6028 为 21 个。训练集有 5 条不足 50。每个方案的短列表数在 runs.csv 中。原始 B0 和 NoF 的标签与分母保持不变。

复用原始 A1 与 Q0 顺序补足去重后至多三个块。对每个冻结种子分别计算 Max，当前 Max 前十再计算 Joint。保留未改变块的物理批次位置，inventory 和 transfer 使用 RemoveAll 的批次位置作为参照，逐项验证选中块及按文件归并后的 Joint 输入不变。相同位置不代表允许复用分数。仅当模型、种子、阶段、查询、整批文档内容与顺序摘要全部一致时复用。不同批次重新打分。Max 同分按当前 AB 顺序处理。最终按冻结公式对前十重排，其余沿用 Max 次序。两组种子为 20261203、20261204。保存逐报告摘要和聚合审计，另从实际块分、Joint 分与先验重建 ABC。

`*_last` 是对既有阶段输出删除测试路径的诊断。此时只有最终列表变短，上游模型没有处理新候选，不将它记成补足预算后的完整新系统。成本表中“补算”是本次运行实际产生的额外计算，先运行的组承担较多缓存创建成本。各组对同一 GPU 有并发使用，逐报告累计秒不可相加当作总墙钟耗时。

## 统计口径

AP@10 在各命中位置累积 Precision，除以该报告所有目标文件数。MRR@10 只看第一个命中。Top-k 是至少一个命中的报告比例，MeanRecall 对每个报告等权平均。ABC 先在每个报告内平均两种子的指标，再进行配对检验和胜平负统计。Top-1 纠正、破坏以及新增与丢失文件数对两个种子取平均，可能出现半个单位。报告 AP 差绝对值不超过 1e−12 计平。失败以零进入主分母，另列共同成功组。

在每个数据集、阶段和比较族内做 20,000 次项目内分层配对 Bootstrap 及双侧配对随机化，随机种子 20261216。另把整个项目作为抽样单位给出整群区间。初始五项、后续十项、其他探索、随机图、回传、末尾删除和机制分解按各自比较族进行 Holm 校正。外部按阶段跨两个队列校正。训练选择的项目留出只有一个合并对比，给出原始 p 值。分族校正没有消除开发集重复探索带来的选择偏差。

项目留出从其他项目的训练报告选择方案，候选为 NoF、FilterB、FilterBoth、PlainBoth、RemoveAll、UnionClip、UnionPlainClip、PostClip、UnionFull。要求训练 B MAP 不低于 NoF 且 B、AB 的 Recall@50 各下降至多 .0025，随后最大化训练 AB MAP。用选中方法给留出项目的开发报告评分，ABC 不参与选择。候选集合本身已经结合开发经验，因此只是稳定性分析。

## 工程复核

独立回放最初误用另一种 JSON 序列化核对原始报告，摘要校验拒绝继续。改回旧版查询的序列化规则后，训练和开发共 1,000 条完全对齐。新增单测中有一条最初带入了结构项，随后用空报告单独检验 A 的标尺。两次修正都发生在核验层，没有改动候选算法、历史分数或样本选择。

测试证据回传的 C 入口首次启动时在同一解释器加载了工作区的检索代码和冻结评分器，冻结校验在任何报告进入模型前中止。将训练锁验证移到独立进程，使用新的布局凭证后完成重跑。保留首次失败的日志和布局文件。

上述摘要用于复核原始产物。全新重算若包含计时信息，会产生不同文件摘要。新实验应使用独立输出位置，按相同程序先封存输入和配置，随后使用新凭证校验，原始锁和审计数据保持只读。

对观察到的最高点估计追加了七个 ABC 配对比较，按独立的探索族做 Holm 校正，标在 paired.csv 的 post_selection 组。主表中的预列十项与这一组分开报告。重排结果、表格和程序摘要记录于同目录的 `receipts.json`。
