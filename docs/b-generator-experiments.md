# B 阶段生成模型替换实验

本页保留 B0 与双适配器的历史实验。[当前 UnionPlainClip 与 E5](e5-supplement/p2/README.md#b-生成器替换)复用相同的生成记录，重新构建初排、证据和重排结果。[旧结果统一重算](e5-supplement/legacy/README.md#两轮生成器实验统一分母)另给出五法共同成功 1,232 条和失败计零 1,294 条的结果。

两轮各在 SWE 2,294 条上替换生成器。A、Embedding、结构初排、数据划分和冻结 C 保持一致。Qwen3-8B 的预测在两轮逐条核对后复用。主比较只用 1,294 条测试报告中的成功样本，失败另报。原始 0.6B、仅 Max 蒸馏和双阶段蒸馏共用同一组生成结果。

## 生成有效性和成本

| 生成器 | 全量成功 / 失败 | 输入 tokens | 输出 tokens | 合计生成秒数 | 设备 |
|---|---:|---:|---:|---:|---|
| Qwen3-8B | 2,293 / 1 | — | — | — | 复用已冻结参照 |
| Mistral-7B-Instruct-v0.3 | 2,262 / 32 | 2,517,400 | 440,080 | 9,531 | 单卡 |
| Qwen2.5-Coder-7B-Instruct | 2,293 / 1 | 2,111,858 | 231,344 | 4,664 | 单卡 |
| Gemma-4-12B-it | 2,223 / 71 | 2,371,147 | 449,055 | 37,654 | 两卡分层 |
| Qwen2.5-7B-Instruct | 2,287 / 7 | 2,111,858 | 297,906 | 6,528 | 单卡 |

逐臂汇总 `generation/` 下 2,294 个终态文件的 `input_tokens`、`output_tokens` 和 `elapsed_seconds`，包含失败记录。计时不含下游检索和 C，不能直接换算成 GPU 小时。Gemma 保留完整 BF16 权重，0–23 层和嵌入、输出头在第一张卡，24–47 层和末层归一化在第二张卡。各模型采用自己的分词器，token 数和字符覆盖量没有固定换算关系。

## 测试集三种 C 配置

| B生成模型 | 测试成功／排除失败 | 原始0.6B C MAP@10 | 仅Max蒸馏 C MAP@10 | 双阶段蒸馏 C MAP@10 | 双阶段蒸馏 Top1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 1,293／1 | 0.692047 | 0.724905 | 0.733014 | 72.66% |
| Mistral-7B-Instruct-v0.3 | 1,278／16 | 0.685392 | 0.715052 | 0.721512 | 70.58% |
| Qwen2.5-Coder-7B-Instruct | 1,293／1 | 0.689897 | 0.719433 | 0.728870 | 72.51% |
| Gemma-4-12B-it | 1,250／44 | 0.698238 | 0.734323 | 0.739517 | 73.52% |
| Qwen2.5-7B-Instruct | 1,290／4 | 0.690663 | 0.722924 | 0.727544 | 71.55% |

两种蒸馏配置取 20261203、20261204 两个配对种子的指标算术平均。Qwen3 的 0.733014 排除 1 条失败，[冻结主表](blranker-distillation.md)的 0.732448 将该条计零。

## 与 Qwen3 在共同成功样本上配对

| 替换模型 | 配对样本数 | 同样本Qwen3 MAP@10 | 替换后MAP@10 | ΔMAP@10 | ΔTop1（百分点） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mistral7B | 1,278 | 0.733239 | 0.721512 | −0.011727 | −2.15 |
| Qwen2.5-Coder7B | 1,293 | 0.733014 | 0.728870 | −0.004144 | −0.15 |
| Gemma-4-12B-it | 1,250 | 0.734421 | 0.739517 | +0.005096 | +0.84 |
| Qwen2.5-7B-Instruct | 1,290 | 0.732393 | 0.727544 | −0.004849 | −1.05 |

Gemma在相同1,250条上的B检索MAP增加0.059518，AB初排增加0.024170，最终双阶段蒸馏C增加0.005096；两个C种子的最终MAP增量均为正，但完整流程的增益小于检索阶段，且全量生成失败更多。通用Qwen在配对B／AB／最终C上的MAP均低于Qwen3。两款新增生成器上的双阶段蒸馏C均高于各自原始0.6B及仅Max蒸馏对照的点估计；模型替换与C蒸馏是不同的比较。

本轮三模型共同成功测试集为1,247条；在该集合上Gemma最终C的两seed均值为0.738891，Qwen3为0.733782，通用Qwen为0.729413。与前轮的1,278条共同集合不同，不能直接拼成五模型统一样本排名。两轮Qwen3的2,294条参照预测及冻结包身份已核验一致。当前正式报告提供配对指标和胜负计数，未提供显著性检验，因此不声称Gemma已被证明稳定优于Qwen3，也不据此更换已冻结默认配置。

## 输入、失败与重算规则

输入只包含原始报告`body`，不含目录、源码、标签、候选排名、修复补丁或OB／EB／S2R补全文本。保留原`PROMPT_DIRECT`指令和四字段JSON：`conflict/context/functionality/logic`；B检索查询仍仅拼接`context + functionality + logic`。

共同生成配置为BF16、贪心、单束、重复惩罚1.0，输入上限16,384 tokens、输出上限1,024 tokens，单例推理；不进行重试改写或提示词搜索。保存首个输出及解析结果，超长输入、截断或无效JSON明确记为执行失败；OOM、权重／缓存损坏、未知程序异常保持未完成并停止。各模型tokenizer不同，所以相同token预算不代表相同字符覆盖量，报告会记录实际长度及超限情况。

每个模型使用本地原生聊天模板，保持指令内容相同。Mistral模板本身包含BOS，不能像旧Qwen专用入口一样在模板之后再次添加special tokens；新入口只tokenize一次。CPU核对证实这一修改不改变Qwen3原始输入token序列。结束条件使用各模型本地generation config的EOS集合，避免把正常结束误判为截断。

更换B后必须重算B向量、B排名、A50∪B50结构分数、初排Top50、双路选块及C分数；旧B的候选、前十或分数不可直接移植。C固定为`full_distilled_0p6b_20261204_v1`及原始0.6B、仅Max、完整蒸馏三对照，不重新训练或调参。冻结入口见[使用说明](frozen-distilled-baseline-20261204.md)。

## 复核路径

| 轮次 | 控制器与配置 | 原始评测 |
|---|---|---|
| Mistral、Coder | [调度](../scripts/experiments/control_b_generator_swap.py)、[生成和检索](../configs/experiments/b_generator_swap_20261204.json)、[蒸馏](../configs/experiments/b_generator_swap_distilled_20261204.json) | [B 与 A+B](../results/b_generator_swap/20261204_v1/evaluation_retrieval/comparison.json)、[三个 C 对照](../results/b_generator_swap/20261204_v1/evaluation_distilled/comparison.json) |
| Gemma、通用 Qwen | [调度](../scripts/experiments/control_b_generator_additional.py)、[生成和检索](../configs/experiments/b_generator_swap_additional_20261205.json)、[蒸馏](../configs/experiments/b_generator_swap_additional_distilled_20261205.json) | [B 与 A+B](../results/b_generator_swap/20261205_additional_v1/evaluation_retrieval/comparison.json)、[三个 C 对照](../results/b_generator_swap/20261205_additional_v1/evaluation_distilled/comparison.json)、[追加审计](../results/b_generator_swap/20261205_additional_v1/evaluation_additional/comparison.json) |

另有[查询机制试验](../scripts/experiments/run_query_mechanism_pilot.py)，其候选和问题设定独立，不计入这两轮替换对照。
