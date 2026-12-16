# 复现与审计

运行日期为 2026-12-15 至 16 日，使用仓库 `.venv`、本地 Qwen3-Embedding-0.6B、原有 Qwen3-8B 功能假设和冻结的两组蒸馏学生。相关配置见 [rghr_v2.json](../../../configs/experiments/rghr_v2.json)。中间产物保存在工作区 `results/rghr/v2`，下文用 `V2` 表示。已有 V1 数据和原始模型只读。复现需要数据、快照、模型和向量缓存，不是只凭 Git 中的源代码就能运行。

## 数据范围与顺序

1. 沿用原 600 训练、400 开发与 1,294 正式测试划分。本轮只读训练和开发的标签与排名。原始样本编号不连续，不能按数字大小猜测其划分。首轮用训练中原有按项目分层的 96 条 pilot，结果包含于 600 条，不另行相加。400 条在本轮及此前研究中多次使用。
2. [Long Code Arena](https://arxiv.org/pdf/2406.11612) 取本地格式化 Python 集全部 50 条，48 个项目。输入为原始 issue 正文，保留空白，与历史假设请求严格匹配。`manifests/lca.json` 是早期未采用的标题拼接草案，实际锁定 `lca_body.json`。BeetleBox 取仓库既有 500 条抽样中主语言为 Python 的全部 114 条，涵盖 Ansible 29、ccxt 29、LangChain 28、ONNX 28。按原约定使用 issue 标题加正文，不使用 PR 标题。两套集合与 SWE 项目无交集，彼此共享 ccxt。164 个 issue URL 唯一，BeetleBox 有两条报告共用一个修复前快照。
3. [LCA 数据说明](https://huggingface.co/datasets/JetBrains-Research/lca-bug-localization)和[本地数据审查](../../dataset-diagnostics.md)有助于解释 `updated_files`。它是修复时的变更目标，可能包含新增用例、非源码或辅助修改。BeetleBox 存在历史 issue 关联质量风险。数据独立于本次 SWE 选择，但旧实验用过其中的请求和代码缓存，不能声称整个研究过程从未接触过它们。两套队列的分母固定为 50 和 114，预先指定的主结果分别报告。
4. LCA 沿用 Python 的 `.py` 与 `.pyi`，BeetleBox 沿用原多语言候选扩展名。两者各自在所有算法之间固定候选范围，仅对 `.py` 解析调用。BeetleBox 历史 A/B 排名通过代码向量逐字节检查，Max 最大分数差不到 $1.8\times10^{-7}$。重新计算原 HyRER 结构项和 AB，未直接混入历史外部实验的不同融合规则。原标签完整保留，测试路径子集分析另列。
5. 在外部方法排名产生前锁定了 11 个 B/AB 臂、6 个 ABC 臂、主比较、主指标、源代码和输入摘要。`V2/protocol.json` 的 SHA256 为 `d448c70f424c43c9518302bc38fa02c4eda04f7f22f4f03b4b1386a680d8c2cc`。外部 C 适配器单独用每例实现摘要和输入摘要追踪，未包含在初始代码清单。外部指标出现后追加的 `report1` 只在 SWE 训练和开发做机制分析。未用外部指标选择权重或重新生成外部方案。

## 实际命令

下列按依赖关系整理，同一轮的多个划分可在一条命令中执行。运行命令时位于仓库根目录。已有内容经校验后复用，冲突时停止。保留原始产物，换实现应使用新实验目录和新协议。

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=.venv/bin/python
exp=scripts/experiments
ana=scripts/analysis

"$py" -B "$exp/rghr2_data.py"
"$py" -B "$exp/rghr2_extract.py" pilot
"$py" -B "$exp/rghr2_extract.py" train validation
"$py" -B "$exp/rghr2_rank.py" pilot train validation
"$py" -B "$ana/rghr2_metrics.py" line1 pilot train validation
"$py" -B "$exp/rghr2_guard.py" pilot train validation
"$py" -B "$ana/rghr2_metrics.py" guard1 pilot train validation
CUDA_VISIBLE_DEVICES=1 "$py" -B "$exp/rghr2_c.py" --group guard1 P90_Aligned P90_Edge
"$py" -B "$exp/rghr2_trace.py" pilot train validation
"$py" -B "$exp/rghr2_transfer.py" pilot train validation
"$py" -B "$ana/rghr2_metrics.py" trace1 pilot train validation
"$py" -B "$exp/rghr2_lock.py" seal
CUDA_VISIBLE_DEVICES=1 "$py" -B "$exp/rghr2_c.py" --group trace1 P90_Trace P90_halfEdge Trace Edge BandTrace
```

外部的无标签预处理和开发计算曾并行。正向主进程执行下列两条命令。大集合另用 `rghr2_shard.py` 以互不重叠的后缀反向加速，复现时只要主进程即可。生成阶段复用 47 条 LCA 及全部 114 条 BeetleBox 原请求，另补 3 条本地 8B，只写 `V2/generation_local`。

```bash
CUDA_VISIBLE_DEVICES=0 "$py" -B "$exp/rghr2_external.py" lca
CUDA_VISIBLE_DEVICES=1 "$py" -B "$exp/rghr2_external.py" bb
key=d448c70f424c43c9518302bc38fa02c4eda04f7f22f4f03b4b1386a680d8c2cc
for split in bb lca; do
    "$py" -B "$exp/rghr2_extract.py" "$split" --workers 8
    "$py" -B "$exp/rghr2_trace.py" "$split"
    "$py" -B "$exp/rghr2_lock.py" "$split" --sha "$key"
    "$py" -B "$ana/rghr2_metrics.py" trace1 "$split"
done
CUDA_VISIBLE_DEVICES=1 "$py" -B "$exp/rghr2_external_c.py" bb --sha "$key"
CUDA_VISIBLE_DEVICES=0 "$py" -B "$exp/rghr2_external_c.py" lca --sha "$key"
```

```bash
for split in pilot train validation; do
    "$py" -B "$exp/rghr2_report.py" "$split"
    "$py" -B "$ana/rghr2_metrics.py" report1 "$split"
done
"$py" -B "$ana/rghr2_inference.py" external development development_c external_c
"$py" -B "$ana/rghr2_checks.py" roles
"$py" -B "$ana/rghr2_checks.py" matched
"$py" -B "$ana/rghr2_checks.py" roles_c
"$py" -B "$ana/rghr2_tables.py"
"$py" -B "$ana/rghr2_attribution.py"
"$py" -B "$ana/rghr2_figure.py"
PYTHONPATH=src "$py" -B -m unittest discover -s tests -p 'test_rghr*.py'
```

## 口径、缓存与耗时

- `V2/evidence/{swe,lca,bb}` 记录原 B 路径、调用位置、函数、参数、用法与块分数。`V2/traces` 中每个视角的 `winners` 可通过 `row` 回查前一文件的行号、调用类型和函数。`V2/rankings` 存 B 前五十、AB 前五十和先验。`V2/stats` 记录逐报告差值、项目、两个种子、置信区间和失败。`V2/logs` 保留运行日志。对于没有足够候选的仓库取实际文件数，任何方法均不补虚拟文件。
- AP@10 用前十中每个命中位置的精度之和除以原始全部目标文件数。MeanRecall 按报告平均。Top-k 是报告级任一目标命中率。文件级命中数的单位是报告与文件对。C 先对两个种子分别算指标，再在同一报告内平均，最后跨报告平均。种子不当作独立报告。
- 所有推断用固定种子 20261215、20,000 次项目内配对 Bootstrap 和配对符号随机化检验。外部 AB 每套 6 个对照合为 12 项做 Holm 校正。B 和 ABC 各自作为次要比较族。开发与训练的相同阶段合并成探索性比较族，追加的 32 个 `report1` 对照另作一族。LCA 大多项目仅一例，分层抽样近乎退化，另给按项目整群抽取并按对应报告数加权的区间。BeetleBox 只有四个项目，两种区间都不能代表广泛的新项目。
- 正式 ABC 的 Max 输入沿用 A 第一块及原完整假设 Q0 后续去重块，每文件最多三块。排名变化时保留可复用的实际批次位置，候选变化时补选并重算。Joint 使用实际 Max 前十的规范化证据包。外部从空历史分数开始，同批次内容、模型、种子和查询摘要一致时才复用。每条记录用保存分数回放并再次逐批核验。候选集不等、重复文件或旧缓存冲突立即报错。
- 冻结入口首次遇到开发包提前导入的冲突。已将载入隔离到新进程，原失败日志 `c-guard1-1797350933.log` 保留。离线测试目标汇总首次序列化时存在混合键类型，改为字符串键后重跑统计。两次均发生在基础设施或报表阶段，没有删除报告。输入超限、生成失败、基础设施中断分开记录。查询编码器按原上限截断 LCA 22 条、BeetleBox 40 条原始报告，Q0、F、L 均无截断。C 使用编码器实际可见的原始报告文本，逐条复核 token 数。
- 开发 400 条的语法与调用对齐耗时 69.62 秒，追踪同一形参耗时 5.71 秒，另有先行 96 条 pilot 的暖缓存。训练对应耗时 106.60 和 8.51 秒。开发 trace1 同时算完所有分支的逐报告评分计时合计 4.21 秒，约 10.5 毫秒/条，不含加载和向量检索。外部 LCA 和 BeetleBox 预处理各进程内逐条耗时之和为 2,196 和 2,840 秒，工作进程存在重叠。外部共 4,323,663 个块实例，旧向量库命中 4,316,345 个，其余 7,318 个交给隔离的本地缓存和编码器。
- 新增的三条本地生成共 2,532 输入和 419 输出 token。两条独立向量查询在外部共使用 21,192 token。未调用付费 API。语法缓存约 302 MiB，证据约 547 MiB，参数追踪约 12 MiB，外部基线与块约 490 MiB。详见[成本表](cost.csv)。计数包括重复快照和报告。C 的 fresh 表示该次运行首次算出的批次，不同臂按执行顺序复用，不能按它们直接比较冷启动成本。
