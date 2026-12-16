# 案例核验和失败归因

所有行号都在相应报告的修复前快照中核验。报告 ID 和内部 `position` 分列，避免不同数据集编号重叠。提及目标文件时只使用离线标签评估排序，不将目标文件输入检索器。

## 同一份静态证据能解释什么

| 训练案例 | 快照与实际观测 | 可支持的结论 |
|---|---|---|
| Astropy #13306，位置 21 | `b3fa7702635b`，`astropy/table/tests/test_operations.py` 第 1739 行调用 `table.unique(t, key2, keep=True)`。`astropy/table/operations.py` 第 828 行检查 `keep not in ('first', 'last', 'none')`，第 829 行抛出 ValueError | 常量 True 满足列出的条件。报告标题讨论 `vstack` 的类型转换，不能据此推断它运行了这个测试里的 `unique`，更不能认定此异常就是根因 |
| Astropy #14539，位置 61 | `c0a24c1dc957`，`astropy/io/fits/tests/test_diff.py` 第 429 行传入 `Column("D", format="J")`。`astropy/io/fits/column.py` 第 651–652 行在 `format is None` 时抛出 ValueError | 该常量与这个分支不相容。去掉此处异常贡献，文件仍可用其他匹配证据得分 |

第一例还说明，测试文件既可能是可复用的调用示例，也可能刻意传入非法值来验证错误处理。即便条件成立，也只能报告“这条仓库调用提供了条件一致的证据”。

## 控制粗图强度后的一正一负

本节比较 `P90_Trace` 和 `P90_halfEdge`，两者都给普通调用支持 0.125 的系数。只有前者增加同参数证据。因而可以区分“调用支持减半”与“增加精细证据”两种变化。这里逐项解释 AB，排序名次从 1 开始。

**改善。** SymPy #14774，位置 2033，快照 `8fc63c2d7175`。报告涉及反三角函数的 LaTeX 打印。`sympy/physics/vector/printing.py` 第 87 行调用 `self._needs_function_brackets(expr.args[0])`。接收端 `sympy/printing/latex.py` 第 218 行在条件中读取 `expr`。精细支持 $X=0.25148$，增加约 0.03144 个归一化 B 分数单位。目标文件从 AB 第 2 位升到首位，超过 `sympy/functions/elementary/trigonometric.py`，AP 增加 0.5。这个获胜证据没有异常项。

**退化。** Matplotlib #22931，位置 999，快照 `e779b97174ff`。报告讨论虚线样式回归。`lib/matplotlib/collections.py` 第 615 行调用 `mlines._get_dash_pattern(ls)`。`lib/matplotlib/lines.py` 第 35 行检查形参 `style` 是否为字符串。$X=0.48317$，增加约 0.06040。这个确实参与实现的文件超过了修复目标 `lib/matplotlib/backend_bases.py`，后者从第 1 降到第 2，AP 降低 0.5。此例说明匹配实现职责仍可能偏离缺陷修复位置。

**强度混杂。** Django #15648，位置 765。普通图排序将 `django/utils/decorators.py` 放在 `django/contrib/syndication/views.py` 前面。将普通图权重减半时，目标已升至第一位，加入精细支持后首位不变。若只看完整组合相对满权重普通图的 +0.5 AP，会误判为精细参数的贡献。

## 当测试文件也是目标

- Long Code Arena 的 Google JAX #7564，位置 13，快照 `3386e77cfa68`。`tests/pjit_test.py` 在 B0 的 AB 排第 4，P90 降至第 12，Trace 回到第 4，BandTrace 排第 6。
- AWS Chalice #6878，位置 44，快照 `a36ad3f9b413`。两个目标 `tests/functional/test_package.py` 和 `tests/unit/deploy/test_packager.py` 原为第 5、7，P90 后为第 14、18，Trace 为第 6、8。报告级 Top-10 只要求命中一个目标，容易掩盖这种多文件损失。
- BeetleBox 的 ONNX #3237，位置 436，仅标注 `onnx/backend/test/report/coverage.py`。它位于测试目录中，预修复文件没有以 `test` 开头的函数定义。路径分类不等价于真实单元测试功能。本轮按路径和源码定义两种口径同时报告。

## 完整系统中损失发生在哪里

[逐组复算](attribution.csv)按同一报告、同一模型种子检查每个实际 Max 和 Joint 分数。若 Max 前十顺序和各自两种模型分数完全相同，最终顺序差只能来自冻结公式中的 AB 先验。其余情形记录为前十成员变化、前十顺序变化或同顺序但分数变化，不能把这些组的全部变化都归给候选召回。所有分类贡献之和必须等于实测 MAP 差。分组统计单位是报告与模型种子的组合，显著性检验仍按报告配对。

| 对比 | AB 集合改变报告数 | 固定前十顺序和模型分数的 MAP 差贡献，百分点 | 其余贡献，百分点 | 总差，百分点 |
|---|---:|---:|---:|---:|
| 开发 P90_Trace − P90_Edge | 42 | +0.0186 | −0.0017 | +0.0169 |
| 开发 P90_Trace − P90 | 173 | −0.1028 | −0.1236 | −0.2264 |
| LCA Trace − B0 | 17 | −0.0642 | +0.0119 | −0.0522 |
| BeetleBox Trace − B0 | 25 | −0.5282 | −0.0370 | −0.5653 |

**跨语言案例。** ONNX #4515，BeetleBox 位置 423，快照 `e9fa40e08c36`。修复前 `onnx/version_converter.py` 第 8 行导入本地扩展，第 170 行调用 `C.convert_version(model_str, target_version)`。`onnx/version_converter/convert.cc` 第 10 和 111 行分别定义转换接口和内部转换方法。图里有从 Python 测试到 Python 接口的调用，静态图未连接本地扩展到 C++。该例的最强参数证据位于 Python 的 `model` 类型检查，第 161–162 行，异常条件状态为未知。

两个模型种子的 Max 前十、Max 与 Joint 得分及 AB 文件集合都不变。融合先验中，Python 接口从 0.8652 升到 0.9267，C++ 目标从 1.0000 降到 0.9707。冻结 C 使用 `0.75 Max + 0.25 Joint + 4 prior`。相对差距收窄足以使 Python 接口超过 C++ 目标，两个种子的 AP 均从 1 降到 0.5。单例占这套数据 ABC 净损失约 77.6%。删除此例仅作敏感性检查，原始 114 条分母不变。

BeetleBox 其余四个 AP 下降的报告为 Ansible #61615、LangChain #4833 和 ONNX #3328、#1556。最后一条的两个种子发生 Max 前十成员变化，另三条仅在一个种子出现同分数、不同先验的 AP 损失。不能用一条 ONNX 快照断言所有混合语言项目都会退化。
