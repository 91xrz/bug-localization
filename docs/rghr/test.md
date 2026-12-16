# 冻结确认 · 1,294 条报告

![三个阶段的配对差异](test_paired.svg)

主指标为 AB MAP@10。B 和 AB 各一份预测，ABC 按报告对两个固定种子求均值。每个指标均保留全部样本，失败计零。

## 全样本结果

| 阶段 | 方案 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Top50 | Recall@10 | Recall@50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AB | B0 | 0.625516 | 0.689106 | 0.568006 | 0.850850 | 0.901082 | 0.971406 | 0.826298 | 0.933858 |
| AB | NoF | 0.705125 | 0.767375 | 0.673107 | 0.884853 | 0.925039 | 0.972952 | 0.858863 | 0.936735 |
| ABC | B0 | 0.732448 | 0.802175 | 0.726043 | 0.900696 | 0.934312 | 0.971406 | 0.866518 | 0.933858 |
| ABC | NoF | 0.743454 | 0.811853 | 0.735317 | 0.910355 | 0.933926 | 0.972952 | 0.866122 | 0.936735 |
| B | B0 | 0.547134 | 0.604866 | 0.451314 | 0.814529 | 0.890263 | 0.962133 | 0.815020 | 0.923123 |
| B | NoF | 0.678453 | 0.735648 | 0.628284 | 0.884853 | 0.931994 | 0.962133 | 0.872164 | 0.923123 |

## 配对推断与集中度

每一阶段使用 20,000 次按项目分层的配对 Bootstrap 和 20,000 次双侧符号随机化。Holm 仅校正锁定的三个阶段 MAP。

| 阶段 | ΔMAP | 95% 区间 | Holm p | 胜 / 平 / 负 | 排名改变 | 项目宏平均差 | 删去任一项目的差值范围 | 去最大收益样本 |
|---|---:|---|---:|---|---:|---:|---|---:|
| B | +0.131318 | [+0.119976, +0.142404] | 0.000150 | 611 / 652 / 31 | 99.92% | +0.117177 | [+0.113045, +0.141694] | +0.130732 |
| AB | +0.079609 | [+0.070600, +0.088687] | 0.000150 | 446 / 831 / 17 | 99.92% | +0.078555 | [+0.066483, +0.087107] | +0.079052 |
| ABC | +0.011006 | [+0.007700, +0.014499] | 0.000150 | 163 / 1103 / 28 | 99.69% | +0.012894 | [+0.009950, +0.012230] | +0.010563 |

| 阶段 | 种子 | Top1 纠正 / 破坏 | @10 新增 / 丢失正确文件 | @50 新增 / 丢失正确文件 | MAP@10 原→新 |
|---|---|---:|---:|---:|---|
| B | retrieval | 239 / 10 | 150 / 3 | 0 / 0 | 0.547134 → 0.678453 |
| AB | retrieval | 144 / 8 | 88 / 0 | 14 / 1 | 0.625516 → 0.705125 |
| ABC | 20261203 | 20 / 3 | 6 / 3 | 14 / 1 | 0.730966 → 0.743718 |
| ABC | 20261204 | 13 / 6 | 5 / 7 | 14 / 1 | 0.733930 → 0.743189 |

## 项目与报告分组

以下为逐组 MAP@10 差值。调用关系分组按 B0 首位与其后九个文件之间有无可解析的直接调用，一条边任一方向即可。失败无排名时归入未知组。

| 组别 | 报告 | ΔB | ΔAB | ΔABC |
|---|---:|---:|---:|---:|
| astropy/astropy | 53 | +0.082498 | +0.066378 | +0.011089 |
| django/django | 479 | +0.162410 | +0.101943 | +0.012407 |
| matplotlib/matplotlib | 104 | +0.070066 | +0.050000 | -0.000960 |
| mwaskom/seaborn | 13 | +0.047131 | +0.031502 | +0.050000 |
| pallets/flask | 6 | +0.165972 | +0.143904 | +0.005208 |
| psf/requests | 25 | +0.054311 | +0.032402 | +0.010167 |
| pydata/xarray | 63 | +0.170962 | +0.079602 | +0.018931 |
| pylint-dev/pylint | 32 | +0.066416 | +0.078751 | -0.015092 |
| pytest-dev/pytest | 67 | +0.228431 | +0.196301 | +0.030346 |
| scikit-learn/scikit-learn | 130 | +0.111298 | +0.037988 | +0.006139 |
| sphinx-doc/sphinx | 105 | +0.166808 | +0.081496 | +0.021564 |
| sympy/sympy | 217 | +0.079822 | +0.042396 | +0.004932 |
| 单文件 | 985 | +0.134378 | +0.080176 | +0.008932 |
| 多文件 | 309 | +0.121563 | +0.077803 | +0.017617 |
| 有调用 | 1054 | +0.112893 | +0.070199 | +0.009959 |
| 无已解析调用 | 239 | +0.213124 | +0.121440 | +0.015667 |
| 无法分组 | 1 | +0.000000 | +0.000000 | +0.000000 |
| 共同成功 | 1293 | +0.131420 | +0.079671 | +0.011014 |

## 排名变化案例

逐阶段各取 AP 变化最大的两个正例和反例。原始排名与新排名采用同一份真实文件集合。ABC 展示两个种子的首位，AP 变化取两种子均值。

| 阶段 | 项目与报告 | ΔAP | 真实路径 | 原首位 | 新首位 |
|---|---|---:|---|---|---|
| B | django/django #16877 | +0.8889 | `django/template/defaultfilters.py` | `tests/template_tests/filter_tests/test_escape.py` | `django/template/defaultfilters.py` |
| B | astropy/astropy #8519 | +0.8750 | `astropy/units/function/core.py` | `astropy/units/tests/test_logarithmic.py` | `astropy/units/function/core.py` |
| B | django/django #11910 | -0.5000 | `django/db/migrations/autodetector.py` | `django/db/migrations/autodetector.py` | `django/db/backends/sqlite3/schema.py` |
| B | django/django #12796 | -0.5000 | `django/core/management/commands/makemigrations.py` | `django/core/management/commands/makemigrations.py` | `django/db/migrations/loader.py` |
| AB | django/django #11555 | +0.8000 | `django/db/models/sql/compiler.py` | `tests/queries/tests.py` | `django/db/models/sql/compiler.py` |
| AB | django/django #11559 | +0.8000 | `django/db/models/sql/compiler.py` | `tests/queries/tests.py` | `django/db/models/sql/compiler.py` |
| AB | django/django #10097 | -0.5000 | `django/core/validators.py` | `django/core/validators.py` | `django/contrib/auth/validators.py` |
| AB | django/django #12009 | -0.5000 | `django/bin/django-admin.py` | `django/bin/django-admin.py` | `django/core/management/__init__.py` |
| ABC | django/django #12273 | +0.5833 | `django/db/models/base.py` | `tests/basic/models.py`<br>`tests/basic/models.py` | `django/db/models/base.py`<br>`django/db/models/base.py` |
| ABC | sympy/sympy #16632 | +0.5833 | `sympy/parsing/sympy_parser.py` | `sympy/parsing/tests/test_implicit_multiplication_application.py`<br>`sympy/parsing/tests/test_implicit_multiplication_application.py` | `sympy/parsing/sympy_parser.py`<br>`sympy/parsing/sympy_parser.py` |
| ABC | matplotlib/matplotlib #23047 | -0.5000 | `lib/matplotlib/axes/_axes.py` | `lib/matplotlib/axes/_axes.py`<br>`lib/matplotlib/axes/_axes.py` | `lib/matplotlib/pyplot.py`<br>`lib/matplotlib/pyplot.py` |
| ABC | sympy/sympy #11831 | -0.5000 | `sympy/sets/sets.py` | `sympy/sets/sets.py`<br>`sympy/sets/sets.py` | `sympy/sets/fancysets.py`<br>`sympy/sets/fancysets.py` |

## 额外成本与失败

完整系统上游或模型失败 1 条。分种子合计，Max 补算 104,396 块、复用 251,182 块，Joint 补算 7,024 包、复用 18,836 包。补算输入共 73,361,332 tokens。累计推理 2157.4 GPU 进程秒，单进程峰值分配 5089 MiB。这一成本是同一系统变更候选后的增量复算开销。

独立 logic 查询 1,293 条，合计 88,479 输入 tokens。单例编码中位数 147.8 ms，包含读取生成记录和身份校验。共计分 25,546,005 块，Q0 最大残差 6.4e-07。矩阵内积到排名核验中位数 55.6 ms，含图、块、向量读取的整例中位数 3.28 秒。未新增生成式 LLM 调用。

原始位置 1274 的上游生成失败，原因为 Input exceeds limit。两臂均保留并计零。
