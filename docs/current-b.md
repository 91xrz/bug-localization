# HyRER 的 B 阶段与候选融合 · UnionPlainClip

2026-12-16 冻结 `union_plain_clip_v1`。[HyRER 三阶段定稿](main-method.md)采用此版本作为 B，定位范围限定为非测试文件。NoF 保留为前一轮研究参照，UnionClip 保留为增加独立 logic 查询及调用证据的消融。[原 B 的 A+B 初排](current-baseline.md)和 [C 冻结包](frozen-distilled-baseline-20261204.md)中的历史预测保留了当时的候选与先验。

[默认注册](../configs/baselines/current_b.json) · [版本定义与 SHA256](../configs/baselines/union_plain_clip_v1.json) · [评分接口](../src/bug_localization/current_b.py) · [命令行入口](../scripts/retrieval/run_current_b.py) · [选型实验](rghr/v3/README.md)

## 冻结规则

1. 沿用 Qwen3-8B 的原报告直接推测提示词。依次用换行连接 context、functionality、logic 组成完整查询 Q0。保留 logic 文本，不做独立 logic 编码，不使用 conflict 或调用图。
2. 使用修复前快照、Qwen3-Embedding-0.6B、AST64 和块相似度最大值计算原始文件排名。A 来自原始报告，B 来自 Q0。保留完整排名以供补位。
3. 路径转为小写后，若目录分量为 `test`、`tests` 或 `testing`，或文件名以 `test_` 开头或以 `_test.py` 结尾，则该路径没有候选资格。只过滤候选，不修改源码和标签。当测试文件也可能是目标时，过滤会带来[漏召回风险](rghr/v2/README.md)。
4. 按 Q0 原始顺序选出前 50 个合格文件。以原始 Q0 前 50 的最高、最低分作极差归一并截到 [0,1]。补入文件的初始 B 分为零。若选中分数全为零，则用合格列表内原始分数重新归一。相等的极值对应零分，平局保持原始顺序。
5. 保持原 A 前 50 和原始标尺，不补 A。将 A50 与新 B50 合并，**先移除测试路径，再计算并集内的结构匹配 E**。沿用轻量声明扫描器与原始报告。融合先验为 `0.5 N(A) + 0.5 N(B) + 0.5 E`，B 在选中列表上再归一。并集内缺席通路记零。同分先看 B 名次，B50 外按原 Q0 顺序，再看 A 名次与路径。
6. 返回 B、AB 两份排名与 AB 先验，每份最多 50 个文件。合格文件不足时保留短列表，无合格文件时返回空列表。沿用上游失败计零、基础设施故障停下排查的原则。接入 C 时使用当前 AB、当前先验和原始 A1 与 Q0 选块，输入改变时重新计算受影响的 Max 和 Joint。

**复现边界**　本版本直接返回 `AB` 和 `prior`。旧版 A+B 的结构分基于另一组候选，不能与筛选后的 B 文件列表混用。旧版 C 冻结包自带的候选及预测仍对应当时的输入。

## 使用与核验

```bash
.venv/bin/python -B scripts/retrieval/run_current_b.py --check-only
.venv/bin/python -B scripts/retrieval/run_current_b.py --verify-reference
```

第一条命令需要 Python、NumPy 和仓库内的配置、代码与校验文件。第二条命令只读本地第三轮研究缓存与原始 A、B 排名，逐例核对训练 600 和开发 400 条报告的 B、AB、prior。冻结时 1,000 条全部精确一致。两条命令均无需 GPU 或模型调用。

新报告先按上面的规则完成检索，再调用 `rank_current_b(a, b, report, symbols)`，也可以将四项输入写入 JSON，运行 `scripts/retrieval/run_current_b.py --input input.json`。其中 a 和 b 是同一快照按分数降序排列的完整列表，每行包含 `file_path`、从 1 开始的 `rank` 和 `score`。路径使用以斜杠分隔的仓库相对路径。report 是原始报告正文，symbols 按文件路径保存修复前的函数名和类名，可用 `lightweight_hypothesis.definitions` 生成。接口不接收标签、旧结构分或修复补丁。

## 采用依据与限制

B 选型时固定历史双适配器，后续[共享 LoRA 实验](shared-lora/README.md)单独报告。400 条开发报告上，B、AB、ABC 的 MAP@10 分别为 **0.641248、0.692363、0.728522**，AB 与 ABC 的 MeanRecall@50 均为 0.946831。相对 NoF，B 单路降低 1.328 个百分点，AB 提高 0.843 个百分点，完整 ABC 提高 1.843 个百分点。选择依据是固定 A 后的完整系统表现和实现成本。与有图 UnionClip 的 ABC 差异经多重比较校正后未达显著。

开发集已经多轮使用。以上为选型记录，本次冻结没有使用 1,294 条正式测试报告。[逐报告得分](rghr/v3/cases.csv)和[复算示例](paper-materials.md#复算开发集结果)可用于核对以上均值。
