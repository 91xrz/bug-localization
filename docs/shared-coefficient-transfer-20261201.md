# GHRB/SWE共同参数在Bench4BL与BeetleBox上的验证

2026-12-01，使用此前冻结的GHRB/SWE共同参数，在Bench4BL原测试251条和BeetleBox原保留验证245条上完成CPU重放。**共同原始参数在两个数据集上都没有提高MAP；BeetleBox的Top1略升，但MAP、Top10和Recall下降。补充的共同归一化参数也没有MAP收益。当前证据不支持替换默认。**

## 固定参数与评价范围

原始共同参数来自[源冻结选择](../results/multidata_coefficients/20261124_v1/analysis/frozen_choice.json)的`shared=(0,1,.7,6)`，由GHRB与SWE开发MAP等权选择：

```text
p = N(B) + E
s = .3 z + .7 u + 6 p
```

默认对照为`p=.5N(A)+.5N(B)+.5E; s=.75z+.25u+4p`。

补充归一化方案来自此前[历史迁移冻结记录](../results/bench4bl_coefficients/20261125_v1/historical_transfer.json)，同样只使用GHRB/SWE开发集选择，参数为`(α,γ,β,η)=(0,.5,.75,.4)`：

```text
P = (2/3) N(B) + (1/3) E
S = .15 Z + .45 U + .4 P
```

Z/U在完整A50∪B50并集内分别做min-max归一化，全同分设0；这不是softmax。α=0仍保留A参与候选并集和代码块选择。

Bench4BL使用原`test`251条、14项目；BeetleBox使用原`validation`245条、9项目。两批均无失败，原标签全部保留。每组参数都重新选择AB Top50、构建Max C排序，再调整该排序前十，因此不同参数间Top10可以变化。没有用目标成绩重新选参，也没有新增模型调用。

## 结果

| 数据集 | 方案 | MAP@10 | ΔMAP | Top1 | Top10 | Recall@10 |
|---|---|---:|---:|---:|---:|---:|
| Bench4BL 251条 | 默认 | **0.445954** | — | **59.36%** | **78.09%** | **56.18%** |
| Bench4BL 251条 | 共同原始参数 | 0.445527 | −0.000427 | 55.78% | 77.29% | 56.05% |
| Bench4BL 251条 | 共同归一化参数 | 0.443603 | −0.002351 | 55.78% | 77.29% | 56.05% |
| BeetleBox 245条 | 默认 | **0.287406** | — | 35.10% | **63.27%** | **41.09%** |
| BeetleBox 245条 | 共同原始参数 | 0.279277 | −0.008129 | **36.33%** | 62.86% | 40.00% |
| BeetleBox 245条 | 共同归一化参数 | 0.278416 | −0.008990 | 35.92% | 62.86% | 40.00% |

共同原始参数在Bench4BL首位纠正5条、破坏14条，净少9条正确首位；在BeetleBox纠正15条、破坏12条，净多3条。BeetleBox首位命中增加与MAP下降并不矛盾：Top1只判断首个文件是否命中，MAP还评价其他标注文件的位置和覆盖。

共同原始参数的MAP差值项目整体bootstrap 95%区间：Bench4BL为[−0.007605,+0.006473]，BeetleBox为[−0.035638,+0.015529]。归一化方案区间分别为[−0.008985,+0.003908]、[−0.036053,+0.014386]。四项MAP对比的项目符号置换检验经Holm校正均为1，没有显著改善证据；也不能据此证明方案等效或必然更差。

## 核验、边界与复现

Bench4BL三种方案逐条复现历史迁移成绩；BeetleBox默认逐条复现，新增了固定共同参数的迁移对比。核验通过992个输入/评分文件哈希、1488组独立排名及指标重构，998组排名与既有发布结果精确一致。

这些保留集的历史成绩已被观察过，本次是固定参数迁移复验，不是全新盲测。Bench4BL源码为作者发布版本；BeetleBox沿用原始标签，保留此前诊断出的候选覆盖及标签关联限制。结果不应跨数据集直接比较绝对高低。

完整产物位于[本次报告](../results/shared_coefficient_transfer/20261201_v2/report.md)、[汇总](../results/shared_coefficient_transfer/20261201_v2/summary.json)、[统计](../results/shared_coefficient_transfer/20261201_v2/statistics.json)、[逐报告排名](../results/shared_coefficient_transfer/20261201_v2/per_report.json)、[逐项目结果](../results/shared_coefficient_transfer/20261201_v2/per_project.json)及[核验记录](../results/shared_coefficient_transfer/20261201_v2/verification.json)。

从项目根目录使用新输出目录复现：

```bash
.venv/bin/python scripts/analysis/replay_shared_coefficient_transfer.py \
  --output results/shared_coefficient_transfer/<new-run>
```
