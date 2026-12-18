# BLRanker 0.6B 冻结模型与推理复现

2026-12-04 的[两阶段蒸馏实验](blranker-distillation.md)固定了三组 C 评分器。冻结包保存[原 B 的 A+B 初排](current-baseline.md)生成的候选、先验和代码证据。当前 [UnionPlainClip](current-b.md) 使用重新训练的[共享 LoRA 冻结包](shared-lora/README.md#使用冻结模型)，下列命令仅适用于历史双适配器。

[冻结包说明](../results/frozen_baselines/full_distilled_0p6b_20261204_v1/README.md) · [模型配置](../configs/baselines/current_reranking.json) · [版本定义与 SHA256](../configs/baselines/full_distilled_0p6b_20261204_v1.json)

## 三组固定组合

| 名称 | 第一阶段Max | 联合评分 | 用途 |
|---|---|---|---|
| `original_0p6b` | 原始0.6B | 原始0.6B | 原始对照 |
| `max_only` | Max蒸馏适配器 | 原始0.6B | 隔离Max贡献 |
| `full_distilled` | Max蒸馏适配器 | 联合蒸馏适配器 | 论文采用的 C 模型 |

Max固定学习率5e-5、第3轮；联合固定学习率5e-5、第2轮。联合选择采用已修正的开发集并列规则，旧2e-5检查点仅作为历史记录保留。

保存两个随机种子20261203、20261204的四个适配器；同一seed的Max与联合适配器配对。两阶段分别从独立原始0.6B模型加载适配器，不能叠加。评估时报告两个种子及均值，不选测试表现更好的种子，不组成集成。只有原始0.6B对照是一份确定性模型。

## 输入与评分规则

- 候选为固定AB初排的最多50个文件。每文件先取A检索第一块，再按B检索块顺序追加去重，最多三块。
- Max对所有已选代码块评分，每文件取最高原始`yes/no` logit差。完整提示输入最多1536 tokens，批量16。
- 联合文档由同一文件的已选块按chunk_id字典序排列并拼接，每块一次；输入最多4096 tokens，批量8。超长报错，不静默截断。
- 使用原始报告查询、官方提示、BF16、SDPA。先验为原AB分数`p=0.5N(A)+0.5N(B)+0.5E`，范围[0,1.5]。
- 仅重排Max前十：`0.75z + 0.25u + 4p`，后续文件按Max尾部原样接回。Max同分保留AB顺序，融合同分保留Max顺序。
- 自定义适配器格式为`c_lora_qv_v1`，不是PEFT。冻结入口使用包内`ShardedLocalReranker`和适配器加载实现。
- 两个旧对照沿用原实验的联合分数缓存策略：基础模型、指令、完整输入和联合代码包身份均匹配才复用，缺失项再推理。完整蒸馏的联合分始终由学生模型实际计算。输出明确记录缓存命中与新推理数量。

详细参数见包内`inference.json`。输入JSON保存实际报告、代码文本、块身份及联合文档，先验另存`priors/`；推理不依赖原实验目录。包提供C阶段推理，新报告仍需先按冻结规则生成AB候选和代码证据。

## 保存内容与核验

基础模型、tokenizer和四个适配器均保存独立副本。包内无软链接或共享硬链接。模型身份、代码、配置、输入和结果均由`manifest.json`逐文件记录SHA256。

`splits/{train,validation,test}.json`保留600／400／1,294条划分、报告身份、修复标签、分组及包内输入路径。三组方案全部划分的逐报告原始分数、排名、指标已保存：原始2,294条＋仅Max两种子4,588条＋完整蒸馏两种子4,588条，共**11,470条模型－报告记录**，详见`predictions/index.json`。完整蒸馏的逐块分数通过同seed的仅Max预测关联，不重复存储。

本次补齐了最终联合模型两个种子的600条训练预测，仅用于归档，不参与选模或泛化结论。原有上游失败报告保留、计零。原始训练监督、文件对、协议、选择锁、教师补分记录与联合选模修正记录保存在`provenance/`；历史绝对路径仅用于溯源。

复测发现旧对照的历史联合评分与当前重新推理分数可有差异；已核对模型、提示、分词器与代码身份一致，历史全文件批次与当前Max头十批次的成员及padding不同。这符合BF16数值随批次变化的表现，但未另行证明全部差异仅由此引起。因此将原对照实际使用的联合缓存也保存到`original_joint_cache/`，保留原有分数与成绩，不用重新推理结果覆盖历史。显式`--fresh-joint`用于无缓存诊断，应另行报告。

离线核验覆盖全部11,470条预测的身份、划分、模型指纹、分数融合及指标复算；真实模型复测覆盖三个组合、双种子、训练／开发／测试样例与原失败样例。完整核验记录在包外同级的`full_distilled_0p6b_20261204_v1_verification/`，封存记录为`full_distilled_0p6b_20261204_v1_receipt.json`。

## 复现单条报告的推理

在仓库根目录校验本地冻结包的文件和模型。

```bash
.venv/bin/python scripts/experiments/run_current_reranking.py --legacy --check-only
```

下例用完整蒸馏模型处理包内第一条报告，显式指定种子和新的输出路径。

```bash
.venv/bin/python scripts/experiments/run_current_reranking.py --legacy \
  --seed 20261203 \
  --input-json results/frozen_baselines/full_distilled_0p6b_20261204_v1/inputs/0001.json \
  --prior-json results/frozen_baselines/full_distilled_0p6b_20261204_v1/priors/0001.json \
  --output results/new_experiment/seed20261203_case0001.json
```

增加`--variant original_0p6b`或`--variant max_only`运行对照；第二个训练种子用`--seed 20261204`。训练新模型时使用适配器副本，以保留冻结权重。若冻结包保存在其他目录，可运行包内的 `code/scripts/experiments/run_frozen_distilled_baseline.py --bundle <新位置>`，完整环境清单位于包内`environment/`。

## 原 B 输入下的测试成绩

同一1,294条测试集，训练模型取两个种子均值。

| 指标 | 原始0.6B | 仅Max蒸馏 | 完整蒸馏 | 累计变化 |
|---|---:|---:|---:|---:|
| 最终Top1 | 66.461% | 71.329% | 72.604% | +6.144个百分点 |
| Top5 | 88.176% | 90.224% | 90.070% | +1.893个百分点 |
| Top10 | 91.577% | 93.431% | 93.431% | +1.855个百分点 |
| MAP@10 | 0.691513 | 0.724345 | 0.732448 | +0.040935 |

联合蒸馏额外Top1收益为1.275个百分点，未达到其单独预设的2个百分点目标。测试报告来自已观察的语料，12 个项目均跨划分。以上成绩只适用于包内输入，详见[评测协议](evaluation.md)和[预测复核](paper-materials.md#从本地文件复核排名)。
