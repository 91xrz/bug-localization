# E5 蒸馏与推理补充实验复现

[结果与解读](README.md) · [冻结 ABC](../frozen-abc/README.md) · [原双种子选模](../shared-lora-mixed/README.md)

## 公开证据

在项目根目录执行。第一条检查训练设计、查询来源、检索、计时边界和失败处理。第二条用公开逐报告表复算结果，不需要下载模型。仅使用 Python 标准库也可运行第二条，装有 NumPy 时还会重算 MAP@10 的配对区间和随机化检验。

```bash
.venv/bin/python -B tests/test_e5_additional.py
.venv/bin/python -B tests/test_e5_additional_results.py
```

安装 Matplotlib 和 NumPy 后，运行 `.venv/bin/python -B scripts/analysis/plot_e5_additional.py` 可从表格重新生成 SVG 和 PDF。

## 本地材料与环境

使用原 SWE 600/400/1,294 划分和本地模型。执行前需要原始检索实验 `results/recall_full/20261118_swe2294_v2` 的代码块、候选清单与只读向量库，`results/shared_lora_distillation/{v1,mixed_v1}` 的固定输入、训练对、教师分数、选模锁和优化器状态，冻结 ABC 包与原 8B 容量实验的模型凭据。目录和权重校验见[基线登记](../../configs/baselines/hyrer_abc_e5_v1.json)。新训练和推理原始文件分别写入 `.runtime/e5-sensitivity-v1/`、`.runtime/e5-inference-v1/`。

实测机器使用 Intel Xeon Platinum 8336C，32 个物理核，64 个逻辑核。计时的显卡为 RTX 4090，显存 24,564 MiB，驱动 550.120，功率上限 450 W。软件环境为 Python 3.12.3、PyTorch 2.11.0+cu128、Transformers 5.19.0 和 NumPy 2.5.4。[推理记录](online-audit.json)和[容量记录](matched-audit.json)包含相同的物理卡标识。

以下示例指定一张空闲 RTX 4090。计时任务按顺序执行，保持单个请求在途。每个进程只暴露一张卡。训练可在另一张空闲卡上另启同一训练命令，两个进程通过文件锁认领不同试验。

```bash
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
.venv/bin/python -B scripts/experiments/run_current_abc.py --check-only
```

## 蒸馏参数

[配置](../../configs/experiments/e5_sensitivity_v1.json)把旧版 E5 的学习率、秩、蒸馏权重、轮次固定为 5e-5、8、0.125、3。每次仅改变一项，秩变化时保持 LoRA 的 α/r=2。参考点在四条曲线中共享，17 个坐标对应 14 种不同设置。两个训练种子为 20261203 和 20261204。固定每个种子的报告顺序、每份报告的 12 个文件对、4B 教师分差和训练集确定的缩放常数。每次 AdamW 更新累积 4 条报告，每轮 148 步。

| 运行内容 | 每个种子的验证点 | 来源 |
|---|---:|---|
| 参考参数的第 1、2、3 轮，η=0.5 的第 3 轮 | 4 | 逐条核验旧版 E5 原始分数及检查点 |
| 参考参数的第 4、5 轮 | 2 | 从第 444 步恢复 LoRA、AdamW 动量和随机状态 |
| 另三档学习率、三档秩、两档 η 的第 3 轮 | 8 | 从基座重新训练，每个组合固定训练三轮 |

两个种子合计新增 52 个训练轮次和 20 个开发集评分点。训练只用 592 条含正样本的报告，计 7,104 对。每个验证点以同一份适配器执行完整 Max 和 Joint。先按种子分别计算指标，再在同一报告内等权平均。训练过程不访问测试集。

为解释训练变化，另从已保存的分数和损失复算两组诊断量。表中 `Max_MAP@10` 是只按逐块最大分排序的结果。`train_label`、`train_kd` 和 `train_total` 是对应轮次中 592 条训练报告在各自更新前记录的标签项、已缩放的蒸馏项和加权和。训练目标为 `train_label + η × train_kd`。换 η 时总损失的权重随之改变，两个分量可分别比较。

```bash
.venv/bin/python -Bu scripts/experiments/train_e5_sensitivity.py
.venv/bin/python -Bu scripts/analysis/report_e5_sensitivity.py
```

训练入口可用 `--limit 1` 只执行下一个完整试验。中断后重新运行会校验状态并从最近检查点继续。分析入口的 `--progress` 只复核已完成的双种子对照，不生成最终表。

## 提示词对照与端到端计时

[推理配置](../../configs/experiments/e5_inference_v1.json)固定两组生成预算、运行顺序、分析指标和容量实验抽样规则。功能假设使用 [PROMPT_DIRECT](../../scripts/experiments/run_direct_hypothesis.py)，拼接 context、functionality 和 logic。改写组将同一报告改为一条英文检索查询，保留原文中的标识符、触发条件、报错与预期行为。两者送入 B 路的文本都要求最多 210 个英文单词。该长度由提示词约束，编码器另有 512 词元的硬上限。生成器只看到原始报告，均使用 BF16、贪心解码、关闭思考、最多 16,384 个输入词元和 1,024 个生成词元。

```bash
.venv/bin/python -Bu scripts/experiments/prepare_e5_index.py --workers 7
.venv/bin/python -Bu scripts/analysis/check_e5_index.py
.venv/bin/python -Bu scripts/experiments/run_e5_online.py
.venv/bin/python -Bu scripts/analysis/report_e5_inference.py online
```

1. 从经校验的 AST64 分块、修复前声明和代码向量建立每份快照的精确检索索引。逐块检查内容标识、文件哈希和向量校验值。索引准备可提前在 CPU 上执行。[固定历史查询向量的复算](index-replay.json)单独检查更换检索实现对余弦、候选与选块的影响。历史相似度仅用于核验。
2. 三个模型常驻同一张卡。每组预热三条，随后按固定种子打乱的报告顺序执行，在相邻报告间交换两组的先后。两组分别执行聊天模板、分词、生成和解析，独立编码原文与 B 查询，计算两路全量余弦并按文件取 Max，执行 UnionPlainClip、结构匹配与选块，最后以原文为 C 查询执行冻结 E5。Max 与 Joint 批量分别为 16 和 8。
3. 计时从套用聊天模板之前开始，到最后的排序融合返回为止，各阶段边界都同步 GPU。检索包含编码、检索与组装，重排包含逐块、联合评分及融合。总耗时按每条实际墙钟测量。模型加载、预热、预建索引读取与校验、结果落盘在区间外，单列相关记录。该口径适用于索引已就绪的串行请求。
4. 对保留的查询向量在相同索引上重新检索，再从逐块分数和 Joint 分数重建最终排名。核对原报告向量在两组间一致，记录本地 FP32 余弦检索与原 Elasticsearch 结果的差异。新测量不复用历史生成文本、查询向量、排名或 C 分数。
5. 生成失败的报告按零分进入完整分母。另列共同成功报告和两条 B 查询经编码后长度相差不超过 10 个词元的子集。长度取决于生成结果，子集只作描述。基础设施错误或缺失证据会阻止发布。
6. 为解释 B 与 AB 上差值的变化，事后在共同成功的报告中分析候选重叠。A 和 B 都先过滤测试路径再分别取前 10 或 50。统计交集大小、Jaccard 系数、A 完全没有命中时 B 至少找回一个修复文件的报告数、两路各自独有的修复文件总数以及并集召回率。这里的并集允许多达两倍的文件数，与实际 AB 融合排序分开解读。

### 检索实现复核

预建的索引保存在 `.runtime/e5-inference-v1/index/`，共 99.73 GiB。利用已有分块和向量，7 个 CPU 进程并行准备全部快照用时 1,432.76 秒。该时间只覆盖内容、声明和向量核验及本地索引写入，首次从源码分块和生成向量的耗时另计。索引文件、计时和校验凭据保留在本地，复算逐报告表不需要这些大文件。

固定存档查询向量后，测试报告对应的 1,257 份快照共有 24,692,893 个块。按报告计，A 路复核 25,551,252 个块，B 路排除原本生成失败的第 1274 条。与原检索服务相比，本地实现的最大绝对余弦误差在 A、B 路分别为 3.40×10⁻⁷、3.09×10⁻⁷。以下为全部排名或选块差异，均未改变 A、B、AB 的前十。原实现和在线复算的最终排序另见[逐例复核](online-replay.csv)。

| 全局位置 | 项目 | 固定查询向量时的差异 |
|---:|---|---|
| 412 | django | AB 文件未变，替换了一个证据块 |
| 723 | django | A 第 13、14 名互换 |
| 2192 | sympy | A 第 28、29 名互换 |
| 2217 | sympy | B 第 40、41 名互换，AB 第 50 个文件由 `sympy/core/function.py` 变为 `sympy/printing/pretty/stringpict.py` |

## RQ5 固定工作量计时

```bash
.venv/bin/python -Bu scripts/experiments/benchmark_e5_capacity.py
.venv/bin/python -Bu scripts/analysis/report_e5_inference.py capacity
```

按可用冻结输入的项目占比用最大余数法分配 192 个名额，在项目内无放回抽取。抽样不读修复标签和命中情况。所有模型对相同的逐块输入和冻结 E5 Max 前十对应的联合输入打分。使用相同的分词器、提示词、长度排序、BF16、SDPA、Max 批量 8 和 Joint 批量 4。原始 0.6B、4B、8B 与带适配器的 E5 各预热三条，完成一轮后反转模型和报告顺序再测一轮。各轮先同步 GPU，逐例记录打分耗时和进程分配的显存峰值。每条记录核验输入摘要、词元数、行数和重复评分摘要。计时前后检查同卡计算进程。

每份报告先平均两轮秒数，再在 192 个平均值上计算均值、中位数、P95 和合计，保留两轮的全部记录。固定 Joint 输入使工作量一致，这些分数不用于比较定位效果。实际按各自 Max 结果选择 Joint 的精度见[容量实验](../e5-supplement/p2/README.md#重排器容量)。

## 统计

按项目分层对报告进行 20,000 次配对自助抽样，报告逐项 95% 区间。MAP@10 另做 20,000 次双侧配对随机化检验。蒸馏 13 项相对参考点的比较属于一个 Holm 校正族，提示词在 B、AB、ABC 三个阶段的比较属于另一个族。共同成功集单独校正，Max 仅供诊断。时间比使用配对报告上的均值之比。报告抽样区间没有估计跨硬件或跨训练种子的方差。开发集已用于历史选模，测试集已有 286 条参加过早期实验，补充对照不更改冻结基线。
