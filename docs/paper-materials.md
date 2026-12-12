# 论文与正式实验材料清单

整理日期：2026-12-12（北京时间）。本页按论文用途串联需要随 Git 保存的报告、配置、实现和验证材料；完整专题索引见[文档索引](README.md)，实验结论见[实验总览](experiment-overview.md)。已有文件保持原路径，便于复用文档链接、配置和实验记录中的来源。

## 正文与正式结果的阅读顺序

| 论文用途 | 主要材料 | 配套配置与实现 |
| --- | --- | --- |
| 研究问题、方法定义与版本边界 | [论文大纲](paper-outline.md)、[A+B+C 方法](main-method.md)、[技术变体与历史名称](method-variants.md) | [A+B 初排注册](../configs/baselines/current.json)、[项目结构及入口](project-layout.md) |
| 数据集、样本身份和指标 | [数据口径](datasets.md)、[评价指标](evaluation.md)、[数据集选型](dataset-selection-20261203.md) | [SWE 全量2,294条清单](../configs/experiments/selections/swe_full2294_20261118.json)、[历史500条清单](../configs/experiments/selections/crossproject_500_seed20261111.json) |
| 当前完整方法与蒸馏主结果 | [两阶段蒸馏总述](blranker-distillation.md)、[冻结版本与使用说明](frozen-distilled-baseline-20261204.md)、[Max分差蒸馏](max-margin-distillation-20261203.md)、[联合分差蒸馏](joint-margin-distillation-20261204.md) | [C阶段注册](../configs/baselines/current_reranking.json)、[冻结版本定义](../configs/baselines/full_distilled_0p6b_20261204_v1.json)、[冻结入口](../scripts/experiments/run_current_reranking.py)、[模型核验](../scripts/experiments/verify_frozen_distilled_models.py) |
| SWE 外部方法对比 | [已核对的全量与1,294条测试成绩](external-baselines.md#5-本地-swe-实测)、[历史500条比较](external-comparison-500.md) | `scripts/retrieval/` 的各方法入口、`scripts/analysis/audit_*.py` 的独立审计；逐例证据仍在本地 `results/` |
| C模型容量与融合方式 | [0.6B有界融合全量](c-bounded-full-swe-20261202.md)、[4B／8B容量全量](reranker-capacity-full-20261202.md)、[固定500条容量配对](reranker-capacity500-20261202.md) | [有界融合配置](../configs/experiments/bounded_c_full_swe_20261202.json)、[容量配置](../configs/experiments/reranker_capacity_full_20261202.json)、相应 `run_`／`evaluate_`／`analyze_` 脚本 |
| B生成模型替换 | [Mistral／Qwen Coder](b-generator-swap-20261204.md)、[Gemma／Qwen通用版](b-generator-additional-20261205.md) | [首轮蒸馏对照配置](../configs/experiments/b_generator_swap_distilled_20261204.json)、[追加配置](../configs/experiments/b_generator_swap_additional_distilled_20261205.json)、`src/bug_localization/b_generator_*.py` 及对应实验／评价脚本 |
| 跨数据集与跨语言迁移 | [GHRB三种外部方法](ghrb-external-20261203.md)、[多数据集系数研究](multidata-coefficient-results-20261125.md)、[多语言结构匹配](multilingual-structural-matching.md) | `configs/experiments/*ghrb*.json`、`configs/retrieval/ghrb/`、对应运行／审计脚本 |
| 模块消融与机制解释 | [历史模块消融](module-ablation-500.md)、[结构候选与C配对](ab-structure-newc500.md)、[联合证据与先验机制](c-evidence-prior500-mechanism.md) | [正式实验待补项](experiment-overview.md#当前正式实验待补范围2026-12-09)；历史消融不能直接替代最终冻结蒸馏版本的同条件消融 |

当前C冻结版本为 `full_distilled_0p6b_20261204_v1`，保留原始0.6B、仅Max蒸馏、完整蒸馏三组。训练／开发／测试为600／400／1,294条，两个训练种子20261203、20261204在Max与联合阶段配对，按种子报告再取指标均值。测试成绩与全量2,294条的描述性成绩分开，披露历史500条的使用和重叠，不将既往观察过的语料称为全新盲测。

## 仍需区分的运行状态

以下是2026-12-12材料核对时的状态，后续进度以各专题链接的控制器记录和独立审计为准。

| 材料 | 已具备的证据 | 正式论文中的处理 |
| --- | --- | --- |
| [GenLoc全量](genloc-full-swe-20261209.md) | seed42已通过审计；seed43运行中；已决定取消seed44 | 可引用已审计seed42；两个种子均完整通过审计后再报告两次均值，不称三次重复 |
| [Agentless全量](agentless-full-swe-20261205.md) | GPU冒烟通过；全量推理已处理2,294条，2,160成功、134失败；独立审计中止 | 保留实现、配置和原始证据，待审计通过后再纳入正式对比 |
| [LocAgent全量](locagent-full-swe-20261211.md) | 全量运行中，每报告两条轨迹；已有小批验证和逐例审计 | 完整运行与全量审计通过前，不把部分进度当成最终成绩 |
| [Bench4BL外部方法](bench4bl-external-20261203.md) | 三方法各3条冒烟；9,459条全量未启动 | 仅作为可执行性验证 |
| [GHRB最终方法](experiment-overview.md#当前正式实验待补范围2026-12-09) | 外部三方法已完成134条；本项目最终蒸馏方法尚待统一评测 | 历史系数实验与最终方法成绩分开 |
| [BLAZE全量](blaze-full-swe.md) | 全量暂停，历史500条另有结果 | 全量主表保持NA，历史500条结果不替代全量 |

## 附录、负结果与研究取舍

下列材料保留其原始日期和适用范围，用于方法演进、有效性威胁或附录，不自动升级为当前正式结果或待执行计划。

| 用途 | 材料 |
| --- | --- |
| 强教师与头部蒸馏探索 | [8B头排](ab-newc-8b500-20261125.md)、[Astra开发100条](astra-dev100-20261128.md)、[教师500条](astra-teacher500-20261128.md)、[头部蒸馏](head-distillation-20261128.md)、[Astra蒸馏](astra-distillation-20261128.md)、[学生容量诊断](astra-student-capacity-analysis-20261128.md) |
| 训练对照与停止依据 | [4B蒸馏](distillation-4b-20261129.md)、[训练信号](distillation-4b-signal-20261201.md)、[迁移诊断](distillation-transfer-diagnosis-20261201.md)、[单文件教师小试](pointwise-teacher-pilot-20261201.md)、[技术审查](pointwise-distillation-technical-audit-20261201.md) |
| 系数迁移与失效分析 | [Bench4BL系数](bench4bl-coefficient-results-20261125.md)、[BeetleBox结果](beetlebox500-results-20261128.md)、[失效分析](beetlebox500-failure-analysis-20261129.md)、[后续诊断](beetlebox-diagnosis-20261201.md)、[共享系数迁移](shared-coefficient-transfer-20261201.md) |
| 设计建议与历史图示 | [研究方向](research-directions-20261201.md)、[方法变体](method-variants.md)、[图表目录](figures/)；既有C3图示对应历史方案，正式论文图需核对最终冻结方法 |

## Git保存范围与另行备份的资产

| 内容 | 保存方式 |
| --- | --- |
| `docs/`、`docs/figures/`、根目录README | 随Git保存方法说明、冻结协议、关键结果、研究边界和已有文档图表 |
| `configs/`、`requirements.txt` | 随Git保存实验参数、已登记的样本清单、版本哈希和环境说明；历史环境记录不等同当前机器的完整环境 |
| `src/bug_localization/`、`scripts/` | 随Git保存实现、数据准备、运行、分析、审计、绘图及实验恢复脚本；恢复脚本需按原记录使用，不能当作通用启动入口 |
| `tests/`及夹具 | 随Git保存验证材料；移除整目录忽略规则，继续忽略 `__pycache__/` 等生成缓存 |
| `results/` | 逐例预测、输入、原始请求／响应、冻结包、审计和运行日志另行备份，不随Git提交 |
| `datasets/`、`models/`、`repos/`、`cache/` | 数据、模型、修复前源码和缓存另行准备与备份，不随Git提交 |
| `.venv/`、`.runtime/`、`.idea/`、`.local/docs-archive/` | 本机环境、服务、IDE配置和已归档过程草稿留在本地 |

当前机器的 `results/`、`datasets/`、`models/`、`repos/`、`cache/` 是指向 `/data/xrz/bug-localization/` 对应目录的符号链接。Git提交完成不等于这些实验资产已备份；从仓库新建环境时也不会自动获得它们。

需要另行保存的关键证据至少包括：

- `results/frozen_baselines/full_distilled_0p6b_20261204_v1/` 完整冻结包，尤其是 `manifest.json`、`inference.json`、`splits/{train,validation,test}.json`、`comparison.json`、`predictions/`、`provenance/`、模型与输入；同级封存记录及核验目录也需保留。600／400／1,294条的具体划分仍在此包，Git中的版本定义只登记计数和身份。
- Max／联合蒸馏的训练监督、选模锁、联合选模修正记录；B生成器替换的两轮最终比较；GHRB成功样本和共同集合报告。原始路径见[实验总览的产物索引](experiment-overview.md#原始结果与复现入口)。
- 各外部方法的冻结运行计划、配置和代码身份、逐例排名、失败记录、请求／响应与独立审计。GenLoc另保留 `STOP_AFTER_SEED43.json`；原三种子配置和运行计划作为历史记录保留，恢复时须同时保留这份两种子修订。

## 提交前检查

本次检查通过531个Python文件的语法、125个JSON文件的解析、文档本地路径及当前C注册的定义／清单／推理配置哈希。160个测试模块共990项：989项通过，1项因本地未准备BLAZE发布分词器而跳过。检查仅验证已有实现和材料，不代表重跑了正式实验或完成Agentless全量审计。

不同外部方法使用隔离的本地依赖目录。直接在同一进程加载全部测试会混用Tree-sitter版本；本次采用逐模块独立进程，并为源代码和GenLoc可选依赖补充导入路径。已有本机依赖齐备时，可从项目根目录按以下方式复核：

```bash
(
  for test_file in tests/test_*.py; do
    test_imports=src
    case "$test_file" in
      tests/test_genloc_*.py)
        test_imports="$test_imports:.runtime/genloc-deps:.runtime/rrl-deps:.runtime/igsil-deps"
        ;;
    esac
    PYTHONPATH="$test_imports" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      LITELLM_LOCAL_MODEL_COST_MAP=True CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 \
      .venv/bin/python -B -m unittest discover -s tests -p "${test_file##*/}" -v || exit 1
  done
)
```

部分测试需要另行准备的本地分词器、作者代码或实验资产；本地检查通过不代表空目录克隆后可以立即执行完整实验。
