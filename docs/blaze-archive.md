# BLAZE 清理与历史归档

2026-12-14按项目范围移除 BLAZE 专用模型适配、检索、实验调度、审计、配置、测试和训练数据转换脚本。
本地模型权重与可重建的专用向量缓存已清理；正文、附录及现役结果表不再列入其对比。
数据集来源、相关工作引用及共享动态分块的[原始参考代码](../references/blaze/README.md)保留。

历史资产集中保存于 `results/archive/blaze-20261214/`，不随 Git 上传，需另行备份：

| 归档内路径 | 内容 |
| --- | --- |
| `results/blaze/` | 冒烟、500条、全量部分进度、GHRB部分进度、日志、协议及历次清理记录 |
| `results/blaze-repair-20261116/` | 修复运行、原始逐例记录及合并结果 |
| `results/external_comparison/20261116_blaze_rrl_500/` | 原始混合对比，含全部历史方法 |
| `results/igsil/crossproject500*-comparison-20261116/` | 原始 IGSIL 混合对比 |
| `docs/`、`retired_source/` | 清理前报告、专用代码、配置、测试及未提交版本快照，仅供追溯 |
| `model_metadata/`、`model_manifest.json` | 模型小文件、权重身份与校验和，不含已删除权重 |
| `.runtime/blaze-ghrb-20261214-es/` | 已中止的专用检索节点记录 |

[路径映射](../results/archive/blaze-20261214/manifest.json)记录原位置和归档位置，
[文件校验和](../results/archive/blaze-20261214/SHA256SUMS.json)用于检查完整性。
历史文件内容、哈希和内部路径字段原样保留；查看其中的旧绝对路径或相对路径时按映射定位。
`retired_source/` 是审计快照，不能作为现役入口运行。

[500 条合并记录](../results/archive/blaze-20261214/results/blaze-repair-20261116/merged500/summary.json)包含修复后合并的三条路线。[SWE 全量进度](../results/archive/blaze-20261214/results/blaze/full2294-20261119/summary.json)停在 184/2,294，[GHRB 全量进度](../results/archive/blaze-20261214/results/blaze/ghrb_20261214_full/summary.json)停在 33/134。两批均未完成，不能作为正式效果。

共享 `digest()` 已迁移至 [utils.py](../src/bug_localization/utils.py)，保留排序键、ASCII转义和默认JSON分隔符，
保证既有 RRL 清单及缓存身份不变。Embedding缓存原有的UTF-8 JSON规则继续独立保留。
RRL历史实现校验只接受这次已核对的导入及来源记录调整；后续其他修改仍需重新核验。

现役500条比较脚本直接核查RRL、IGSIL和项目方法，输出不再依赖归档基线。
新结果入口见[RRL比较](external-comparison-500.md)和[IGSIL比较](igsil-baseline.md)。
`configs/experiments/recall_full_swe.json` 中的 `blaze-repair-local` 是仍被其他实验使用的19200共享检索服务身份，
因此保留原服务、配置和 `.runtime/blaze-repair-es/` 数据目录。
GHRB／Bench4BL冻结协议生成器中的历史排除项也保留，以便原协议逐字核验；它们不提供BLAZE运行入口。

首次清理后，15 个相关测试模块共 91 项全部通过。三份500条比较报告已从原始排名重算，
保留方法的分组指标、分项目指标及配对结果与历史记录完全一致，未调用模型。
首次核验覆盖 1,559 项原始文件，含后续验证材料的清单共 1,562 项。
验证记录见[verification.json](../results/archive/blaze-20261214/validation/verification.json)。
