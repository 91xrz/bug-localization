# 共享动态分块算法的来源

保留的 `processor.py` 由用户提供，内容未修改；它是本项目动态分块的算法参考，
`tests/test_vector.py` 只提取其中的纯 DP 方法，核对递推、行号边界及相同代价下的断点。
不导入或执行原文件的外部依赖与注释清理逻辑，运行实现位于 `src/bug_localization/chunking.py`。

来源：Partha Chakraborty、Mahmoud Alfadel、Meiyappan Nagappan，
*BLAZE: Cross-Language and Cross-Project Bug Localization via Dynamic Chunking and Hard Example Learning*，TSE 2025。
作者发布包：<https://zenodo.org/records/15122980>（CC BY 4.0）；
论文：<https://doi.org/10.1109/TSE.2025.3579574>。
SHA-256：`549994613b8a7fa15611a065cbd7d57cd8fdcae2cf8dd6758e85544b5891c922`。

2026-12-14已删除专用训练数据转换脚本 `convert_to_chunks.py` 和本地基线实现，
历史快照见[清理与归档说明](../../docs/blaze-archive.md)。
原代码的 llama-index、loguru、tree_sitter_languages 等旧依赖不加入当前项目 requirements。
