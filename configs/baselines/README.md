# 基线登记

新实验统一读取 [current_abc.json](current_abc.json)。当前版本为 [hyrer_abc_e5_v1](hyrer_abc_e5_v1.json)，固定原始报告检索、UnionPlainClip 及 E5 的 20261203 适配器。使用方法和逐阶段成绩见[三阶段冻结基线](../../docs/frozen-abc/README.md)。

| 文件 | 作用 |
|---|---|
| [current_abc.json](current_abc.json) | 完整 ABC 默认版本，也是默认 C 重排入口读取的登记 |
| [current_b.json](current_b.json) | 当前 B 与 AB 融合规则，受完整版本的校验值约束 |
| [current.json](current.json) | 原 B 候选下的历史结构初排，供原实验复算 |
| [current_reranking.json](current_reranking.json) | 原 B 下的历史双适配器，供 `--legacy` 和 RGHR 复算 |
| [shared_lora_distillation_v1.json](shared_lora_distillation_v1.json) | E0–E4 对照与原单种子 E3 冻结包 |
