# 两个 B 阶段模块的来源与创新性

2026-12-15 · 冻结确认后的文献核对与补充对照

在核对的原论文及公开实现中，尚未找到与 NoF 完整打分公式完全一致的先例。现有证据只能支持具体组合的差异，无法证明首创，也没有在统一实验设置下证明优于这些外部系统。

## 1　文件角色降权

[Agentless 的文件定位入口](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/fl/localize.py#L45-L50)在定位前调用[递归过滤函数](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/util/preprocess_data.py#L401-L407)，从目录树中移除名称以 test 开头的键。当前 P90 由训练首位错误诊断引出，路径规则不同，在原 B 前 50 内将判定为测试路径的文件的归一化语义分乘 0.1。仍可入选，仍可提供调用证据。A 与结构特征照常参与融合。

[SWE-bench 的数据构建函数](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/collect/utils.py#L308-L329)按路径关键词区分修复变更和测试变更。其匹配规则与本地启发式不同。这里引用的是公开构建代码，未将补丁引入评分。当前数据中命中本地测试角色的标签为训练 0/1,020、开发 0/725、确认 0/2,057。该现象说明评价范围与路径先验高度一致，不能推断生产环境中测试缺陷罕见。

### 保留 10% 的分数有额外价值吗

以原先相同的路径规则，追加一个候选不变的对照。仅将测试角色在 B 的归一化分数置零，再按原方式映回和融合。A 与结构项仍然有效。两臂都保留 B50，故此处不构成对 Agentless 的完整复现或直接比较。所有排序在读取对应划分标签前完成，逐例核对了 B0、P90 的排名和 AB 先验。

| 划分 | 阶段 | B0 | P90 | 归零 | P90 减归零 | P90 胜 / 平 / 负 |
|---|---|---:|---:|---:|---:|---|
| 训练 600 | B | .536348 | .686137 | .686194 | −.000056 | 0 / 599 / 1 |
| 训练 600 | AB | .628264 | .705025 | .706505 | −.001480 | 0 / 580 / 20 |
| 开发 400 | B | .520727 | .640832 | .641248 | −.000417 | 0 / 399 / 1 |
| 开发 400 | AB | .600396 | .677725 | .680421 | −.002696 | 0 / 381 / 19 |

指标为 MAP@10。开发 AB 的分层配对 Bootstrap 95% 区间为 [−.004450, −.001259]，双侧配对随机化在 B、AB 两项内 Holm 校正后 p≈.00010，各 20,000 次。开发集曾多次使用，此处仅描述事后对照。没有用归零方案重新选型、补跑 C 或访问测试数据。保留测试角色少量分数在此样本上没有显示额外收益。归零只减少测试角色自身的 B 信号，不能用本数据推断测试目标存在时的优劣。

[补充分析脚本](../../scripts/analysis/rghr_path_control.py)采用六个 CPU 进程，训练和开发首次分析分别耗时 1.73 和 1.12 秒。[训练结果](../../results/rghr/v1/stats/role_zero/train.json)和[开发结果](../../results/rghr/v1/stats/role_zero/validation.json)独立于原选型表。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B scripts/analysis/rghr_path_control.py
```

## 2　独立逻辑查询与入边支持

[CosFL 原文](https://arxiv.org/html/2411.17230v1)描述多粒度检索。作者的[提示模板](https://github.com/IntHelloWorld/CosFL/blob/a3782298fae4ed24f80b2c7651aedff67198e00a/Diagnose/prompt.py)包含 context、functionality 和 logic。其[检索器](https://github.com/IntHelloWorld/CosFL/blob/a3782298fae4ed24f80b2c7651aedff67198e00a/Retrieve/retriever.py#L106-L166)将 logic 作为独立的描述查询，在开启描述检索时将命中描述的分数加到相应方法。原 HyRER [生成模块](../../src/bug_localization/report_hypothesis.py)也已说明 CosFL 的启发。字段定义和单独使用 logic 的思想均应明确引用。

近似的图方法有 [HitMore](https://weiqin-zou.github.io/papers/IST2025.pdf) 的多文件依赖扩展，以及 [SpIDER §4.2](https://aclanthology.org/2026.emnlp-main.1938.pdf) 的稠密种子、结构邻域及固定预算替换。前者从初步识别的可疑文件出发，使用控制流、数据流和历史共变。后者在主方法里对包含邻域做语义过滤及 LLM 选择，也研究了调用边。

HyRER [冻结评分器](../../scripts/experiments/rghr_confirm.py#L74-L97)保留完整 Q0，独立的 logic 查询直接检索 AST64 代码块，用文件 Max 得到 L。非测试目标仅在具有静态跨文件入边时额外加分。目标入度固定，最强来源等价于调用者出度最小的那一项。无入边时保留原语义通道。该式可以用预计算的文件权重乘以 L 表示，调用方和报告的相关性并未进入计算。适合称为“以静态调用特征加权的逻辑匹配”。不能描述为“沿报告相关入口验证出真实缺陷链”。

[真实边与保度重连](edge_controls.md)的开发 AB 差异为 +0.053 个百分点，区间跨零。[NoF 对 P90](ablation.md)的训练和开发 AB 差值方向相反，开发 ABC 点估计还低了 0.154 个百分点。当前较有支撑的贡献是固定预算下的组合设计及区分文件角色、度数和具体调用关系的实证分析。
