# 开发集探索 · 400 条报告

![三个阶段的配对差异](validation_paired.svg)

主指标为 AB MAP@10。B 和 AB 各一份预测，ABC 按报告对两个固定种子求均值。每个指标均保留全部样本，失败计零。

## 全样本结果

| 阶段 | 方案 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Top50 | Recall@10 | Recall@50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AB | B0 | 0.600396 | 0.667819 | 0.540000 | 0.827500 | 0.905000 | 0.967500 | 0.827075 | 0.921846 |
| AB | NoF | 0.683929 | 0.755186 | 0.657500 | 0.897500 | 0.930000 | 0.970000 | 0.858478 | 0.927090 |
| ABC | B0 | 0.691302 | 0.769191 | 0.680000 | 0.885000 | 0.920000 | 0.967500 | 0.845870 | 0.921846 |
| ABC | NoF | 0.710087 | 0.786169 | 0.702500 | 0.895000 | 0.920000 | 0.970000 | 0.845454 | 0.927090 |
| B | B0 | 0.520727 | 0.575985 | 0.417500 | 0.800000 | 0.872500 | 0.965000 | 0.794542 | 0.917543 |
| B | NoF | 0.654528 | 0.717938 | 0.592500 | 0.882500 | 0.920000 | 0.965000 | 0.858959 | 0.917543 |

## 配对推断与集中度

每一阶段使用 20,000 次按项目分层的配对 Bootstrap 和 20,000 次双侧符号随机化。本表校正族为两种方法相对 B0 的三阶段 MAP，共六项。此前筛选未包含在内，开发集只用于探索。

| 阶段 | ΔMAP | 95% 区间 | Holm p | 胜 / 平 / 负 | 排名改变 | 项目宏平均差 | 删去任一项目的差值范围 | 去最大收益样本 |
|---|---:|---|---:|---|---:|---:|---|---:|
| B | +0.133800 | [+0.113957, +0.154353] | 0.000300 | 192 / 202 / 6 | 100.00% | +0.129380 | [+0.118336, +0.140474] | +0.131630 |
| AB | +0.083534 | [+0.068835, +0.099268] | 0.000300 | 154 / 243 / 3 | 100.00% | +0.078474 | [+0.075448, +0.088779] | +0.082072 |
| ABC | +0.018785 | [+0.011768, +0.026775] | 0.000300 | 64 / 326 / 10 | 100.00% | +0.023352 | [+0.015300, +0.020932] | +0.017579 |

| 阶段 | 种子 | Top1 纠正 / 破坏 | @10 新增 / 丢失正确文件 | @50 新增 / 丢失正确文件 | MAP@10 原→新 |
|---|---|---:|---:|---:|---|
| B | retrieval | 72 / 2 | 50 / 1 | 0 / 0 | 0.520727 → 0.654528 |
| AB | retrieval | 48 / 1 | 20 / 0 | 9 / 0 | 0.600396 → 0.683929 |
| ABC | 20261203 | 12 / 2 | 1 / 1 | 9 / 0 | 0.692155 → 0.712972 |
| ABC | 20261204 | 9 / 1 | 1 / 1 | 9 / 0 | 0.690448 → 0.707203 |

## 项目与报告分组

以下为逐组 MAP@10 差值。调用关系分组按 B0 首位与其后九个文件之间有无可解析的直接调用，一条边任一方向即可。失败无排名时归入未知组。

| 组别 | 报告 | ΔB | ΔAB | ΔABC |
|---|---:|---:|---:|---:|
| astropy/astropy | 17 | +0.077951 | +0.119528 | +0.037255 |
| django/django | 148 | +0.160131 | +0.097302 | +0.024721 |
| matplotlib/matplotlib | 32 | +0.084313 | +0.057269 | +0.016927 |
| mwaskom/seaborn | 4 | +0.187500 | +0.041667 | +0.000000 |
| pallets/flask | 2 | +0.083333 | +0.083333 | +0.041667 |
| psf/requests | 8 | +0.053175 | +0.038889 | +0.063492 |
| pydata/xarray | 19 | +0.219199 | +0.026488 | +0.013513 |
| pylint-dev/pylint | 10 | +0.179048 | +0.112937 | +0.045311 |
| pytest-dev/pytest | 20 | +0.180308 | +0.106667 | +0.015417 |
| scikit-learn/scikit-learn | 40 | +0.094544 | +0.040433 | -0.000536 |
| sphinx-doc/sphinx | 33 | +0.132423 | +0.159706 | +0.012133 |
| sympy/sympy | 67 | +0.100632 | +0.057466 | +0.010330 |
| 单文件 | 298 | +0.125445 | +0.079317 | +0.018082 |
| 多文件 | 102 | +0.158212 | +0.095854 | +0.020842 |
| 有调用 | 324 | +0.122310 | +0.075711 | +0.013466 |
| 无已解析调用 | 76 | +0.182787 | +0.116884 | +0.041463 |
| 共同成功 | 400 | +0.133800 | +0.083534 | +0.018785 |

## 排名变化案例

逐阶段各取 AP 变化最大的两个正例和反例。原始排名与新排名采用同一份真实文件集合。ABC 展示两个种子的首位，AP 变化取两种子均值。

| 阶段 | 项目与报告 | ΔAP | 真实路径 | 原首位 | 新首位 |
|---|---|---:|---|---|---|
| B | django/django #16873 | +1.0000 | `django/template/defaultfilters.py` | `tests/template_tests/filter_tests/test_join.py` | `django/template/defaultfilters.py` |
| B | django/django #15525 | +0.8571 | `django/core/serializers/base.py` | `tests/serializers/test_natural.py` | `django/core/serializers/base.py` |
| B | django/django #13085 | -0.5000 | `django/core/management/commands/compilemessages.py` | `django/core/management/commands/compilemessages.py` | `django/core/management/commands/makemessages.py` |
| B | sphinx-doc/sphinx #10097 | -0.5000 | `sphinx/domains/std.py` | `sphinx/domains/std.py` | `sphinx/writers/latex.py` |
| AB | django/django #11270 | +0.6667 | `django/core/management/templates.py` | `tests/admin_scripts/tests.py` | `django/core/management/templates.py` |
| AB | django/django #16749 | +0.6667 | `django/core/handlers/asgi.py` | `tests/requests_tests/tests.py` | `django/core/handlers/asgi.py` |
| AB | pydata/xarray #6599 | -0.5000 | `xarray/core/computation.py` | `xarray/core/computation.py` | `xarray/core/dataarray.py` |
| AB | sphinx-doc/sphinx #11510 | -0.0500 | `sphinx/directives/other.py` | `sphinx/io.py` | `sphinx/io.py` |
| ABC | astropy/astropy #8292 | +0.5000 | `astropy/units/equivalencies.py` | `astropy/units/tests/test_equivalencies.py`<br>`astropy/units/tests/test_equivalencies.py` | `astropy/units/equivalencies.py`<br>`astropy/units/equivalencies.py` |
| ABC | django/django #13620 | +0.5000 | `django/core/management/__init__.py` | `tests/user_commands/management/commands/mutually_exclusive_required.py`<br>`tests/user_commands/management/commands/mutually_exclusive_required.py` | `django/core/management/__init__.py`<br>`django/core/management/__init__.py` |
| ABC | scikit-learn/scikit-learn #13142 | -0.2500 | `sklearn/mixture/base.py` | `sklearn/mixture/base.py`<br>`sklearn/mixture/base.py` | `sklearn/mixture/base.py`<br>`sklearn/mixture/gaussian_mixture.py` |
| ABC | sphinx-doc/sphinx #8459 | -0.2500 | `sphinx/ext/autodoc/typehints.py` | `sphinx/ext/autodoc/typehints.py`<br>`sphinx/ext/autodoc/typehints.py` | `sphinx/ext/autodoc/__init__.py`<br>`sphinx/ext/autodoc/typehints.py` |

## 额外成本与失败

完整系统上游或模型失败 0 条。分种子合计，Max 补算 32,268 块、复用 76,462 块，Joint 补算 1,664 包、复用 5,984 包。补算输入共 21,994,822 tokens。累计推理 586.0 GPU 进程秒，单进程峰值分配 5062 MiB。这一成本是同一系统变更候选后的增量复算开销。

