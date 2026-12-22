# Agentless：完整文件级定位的本地模型复现

[十文件版](external-top10/README.md)将文件选择和两路投票深度同时扩大到十项，并单列仅重投票和保留旧顺序的对照。

[后续补跑](baseline-recovery/README.md#agentless)覆盖冻结 SWE 测试集内的 76 条失败和 GHRB Java 的 51 条失败，单独保存重评结果。下文的全量验收记录保持原值。

<!-- agentless-acceptance-20261214 -->

**2026年12月14日完成全量独立验收。** 本地SWE共2,294条，2,160成功、134失败、0待处理。[全量验收记录](../results/agentless/20261209_gpu_v2/full2294/verification.json)为`passed`，并通过[失败补充核验](../results/agentless/20261209_gpu_v2/full2294/failure_verification.json)。[验收汇总](../results/agentless/20261209_gpu_v2/acceptance_20261214/acceptance.json)保存恢复依据与产物身份，可按本地适配版纳入正式比较。

原审计在`genloc_runtime.py`的整文件哈希检查处中止。差异来自GenLoc的类定义更新，Agentless调用的`request_json`、导入语句及其余模块级代码的AST一致。运行目录内全部11份实现快照均与provenance严格匹配，当前用于重建结果的其他10个模块也匹配。2026年12月12日是相关改动的提交日期，实际修改发生时间不能仅由该日期确定。

此次使用32个CPU工作进程并行逐条核验原始报告、修复前源码、候选文件、两次生成记录、目录过滤、检索文本块、缓存向量、完整余弦排序、投票合并与评价指标，新增模型调用为0。并发数只影响审计耗时，模型推理配置保持原记录。普通源码可直接运行当前审计入口。原始预测、失败样本和汇总指标保持原值。

134条失败均有原始证据。130条的第二次生成达到2,048 token输出上限，4条查询超过8,192 token嵌入上限，已用本地分词器复算。失败样本在下表各自完整分母内计零。测试1,294条取自当前冻结蒸馏划分，与历史开发使用情况一并披露。

| 评测范围 | 成功／失败 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全量2,294条 | 2,160／134 | 0.504831 | 0.572806 | 48.692% | 72.145% | 72.842% |
| 冻结测试1,294条 | 1,218／76 | 0.501421 | 0.567117 | 47.836% | 71.947% | 72.720% |

全量指标来自[独立验收](../results/agentless/20261209_gpu_v2/full2294/verification.json)，测试指标来自[1,294条分组核验](../results/agentless/20261209_gpu_v2/acceptance_20261214/test1294.json)。本轮仍定义为Agentless完整文件级定位本地适配版，模型与候选协议见下文。

六例 GPU 冒烟全部通过后启用 v2 全量协议。CPU 运行与早期 GPU 注意力回退批次仅作历史故障记录。[初次审计失败日志](../results/agentless/20261209_gpu_v2/full_audit.log)和上文验收材料一并保留。

## 固定方法

作者代码：OpenAutoCoder/Agentless，MIT，固定commit `5ce5888b9f149beaace393957a55ea8ee46c9f71`。
直接抽取并校验作者提示词、Python解析器、目录树渲染和simple文档构造函数；作者checkout保持原样。

每报告执行：

1. 报告正文与修复前目录树输入模型，按作者提示输出至多5个有序可疑文件；一次贪心生成，最多300新tokens。
2. 独立输入同一正文和目录树，预测无关目录；一次贪心生成，最多2,048新tokens。
3. 按作者字面前缀规则过滤目录，在保留文件上使用作者的正文与路径／类／函数元数据表示，LlamaIndex的512-token、零重叠分块。
4. 以完整原始报告生成查询向量，按余弦选Top100代码块，再按首次出现顺序聚合文件。
5. 两路各取前三个文件，按出现次数合并；同票保留首次插入顺序。输出最多6个唯一文件，不补足Top10。

无关目录覆盖全部候选时，遵照作者空索引检索行为，检索分支返回空列表，仍按上述规则与模型分支合并；不重新开放被过滤的文件、不增加生成调用。两路都为空时正常输出空排名并计零。

此实验止于文件级定位。函数／行定位、补丁生成和测试不属于本轮范围。

## 本地适配与评价

| 条件 | 本轮 |
|---|---|
| 生成模型 | Qwen3-8B，现有BF16权重本地转Q4_K_M；关闭thinking |
| 推理后端 | 既有固定llama.cpp，GPU0完整37/37层，独立端口8105，单slot，32K上下文，F16 KV，普通CUDA注意力；关闭自动适配，核验无注意力CPU回退 |
| 嵌入模型 | Qwen3-Embedding-0.6B，GPU1，BF16，批次2，末token池化与L2归一化 |
| 嵌入输入 | 文档保留作者分块文本；查询使用本项目既有Qwen检索指令；8,192-token上限，超长明确失败，不截断 |
| 文件池 | 共同Python候选，保留测试文件与无函数文件；大小、编码过滤遵循既有协议 |
| 报告 | 仅body，不使用独立PR title、补丁或修复标签 |
| 样本 | 冻结全量2,294条，与既有外部基线完全相同；另报历史500及其余1,794 |
| 计分 | 全部修改文件标签、共同MAP@10/MRR@10/Top1/5/10；短排名照实计分，失败留在全分母计零 |

原论文使用GPT-4o与text-embedding-3-small；本轮应称“Agentless完整文件级定位本地适配版”，不宣称重现原论文权重或分数。
作者默认去除测试文件，与本轮共同候选协议不同；路径精确匹配后增加稳定去重以避免重复计分。
不会复用AST64向量冒充作者表示。新向量以模型身份和完整嵌入文本哈希缓存。

作者依赖未完整固定，本轮独立冻结兼容版本。分块器、元数据抑制、真实提示及模型身份写入provenance。
不依据小批定位分数调提示、换样本或选模型；冒烟只验证端到端可执行性、合法输出、两路真实运行和独立核验。

## 冒烟与全量门槛

复用预先冻结的六项目首条清单：Requests1142、Flask4045、Pylint4175、Pytest10051、Django10087、Sphinx10021。
均属开发用途，不称独立盲测。六条均完成两次生成、过滤、检索与合并，且独立核验通过，才进入全量。
全量启动核对方法、模型、依赖、实现及冒烟产物哈希；样本清单之外的协议变化不能复用门槛。

普通模型输出／上下文失败计零；网络、模型服务、缓存校验和、源码等基础设施异常停止任务，不能批量当模型失败。
断点恢复核对身份，保留完整请求、原始响应、输入候选、过滤结果、检索缓存校验和、排名和逐例计分。

## 入口与产物

- 配置：`configs/experiments/agentless_full_swe_20261209_gpu.json`；12月5日旧配置仅作历史记录。
- 服务准备：`scripts/datasets/prepare_agentless_server.py --start`。
- 自动流程：`scripts/experiments/control_agentless_full_swe.py`，顺序执行冒烟、审计、全量、审计。
- 单阶段入口：`scripts/retrieval/run_agentless.py`，`--smoke`用于六条，正式全量需`--smoke-run`。
- 独立核验使用`scripts/analysis/audit_agentless.py`，CPU重算支持`--workers 32`，完整失败证据由`scripts/analysis/audit_agentless_failures.py`补审。
- 运行目录：`results/agentless/20261209_gpu_v2/smoke6`及`full2294`。
- GPU放置核验保存在`results/agentless/setup-20261209-gpu-v2/gpu_verification.json`。

在项目根目录可直接复跑验收。两个入口均使用现存产物，模型调用数为0。下列命令将复核结果保存到新目录，保留已封存验收文件及其哈希引用。

```bash
agentless_recheck_dir=$(mktemp -d results/agentless/20261209_gpu_v2/recheck-XXXXXX)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/analysis/audit_agentless.py \
  --run results/agentless/20261209_gpu_v2/full2294 --workers 32 \
  --verification-output "$agentless_recheck_dir/verification.json"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/analysis/audit_agentless_failures.py \
  --run results/agentless/20261209_gpu_v2/full2294 \
  --output "$agentless_recheck_dir/failure_verification.json"
```
