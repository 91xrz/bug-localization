# 教师纠错、知识传递与训练充分性：已有产物的离线诊断

2026-12-01。补充此前技术审查：当前已有**缩小版**的三组完整结果，均使用 50 条金标报告，两个教师组仅对同一 30 条报告额外使用教师监督；其余 20 条只用金标。固定一个种子、两轮、26 次更新，在历史开发 167 条评价。原计划的 800 个单文件评分未全部收集，也没有新单文件教师的独立开发/测试评分。本次只读取代码、存档教师分数和学生预测，重算指标与分数级损失；未启动模型推理、训练或 API 请求。原审查在 17:55 的“未完成”描述保留为历史截点，本报告使用之后已完成的缩小版产物。[实际教师覆盖代码:34](../scripts/experiments/train_pointwise_limited.py#L34)、[实验结果范围:3](../results/head_distillation/20261201_pointwise_pilot_v1/limited_report.md#L3)。

## 1. 教师是否能纠正学生原本答错的报告

**能，但“当前答错”不等于学生结构上永远无法解决；教师的优势还必须检查是否产生了可训练的严格偏好。** 离线按同一候选集合、同一金标和同分规则逐例配对，不用不同样本的平均 Top1 相减推测纠错能力。[学生同分规则:13](../src/bug_localization/head_distillation.py#L13)、[教师评价代码:80](../scripts/analysis/analyze_pointwise_limited.py#L80)。

| 样本 | 初始 4B 首位正确 | 联合教师首位正确 | 联合教师纠正初始错误 | 联合教师把初始正确改错 |
|---|---:|---:|---:|---:|
| 当前教师监督的训练 30 条 | 27 | 29 | 2 | 0 |
| 历史开发 167 条 | 120 | 139 | 25 | 6 |

167 条使用旧联合教师和本轮初始 4B 的已存结果；不是新单文件教师的成绩，也不是新盲测。基座错的 47 条中有 13 条头部根本没有金标，任何仅重排前十的模型都无法救回。数据：[开发记录](../results/head_distillation/20261201_pointwise_pilot_v1/data/validation.json#L2)、[初始学生预测](../results/head_distillation/20261201_pointwise_pilot_v1/trials/gold_control/validation_epoch0.json#L2)。复算方法：对 head 中 student scores 最大者和 teacher_ranks 最小者分别判定路径是否在 gold 中，交叉计数。[分数定义:135](../scripts/experiments/train_c_lora.py#L135)、[路径标签构造:53](../scripts/experiments/train_pointwise_pilot.py#L53)。

单文件教师在训练 30 条也是 29/30，表面纠正 2 条、破坏 0 条，但两个纠正的性质不同：

| 原始学生错例 | 单文件教师的判断 | 能否提供明确首位纠错偏好 | 蒸馏后学生 |
|---|---|---|---|
| Django #15278 | 正确的 sqlite3/schema.py 得 50，学生原第一 base/schema.py 得 25；正确文件是教师唯一最高分 | 能，正确文件胜过错误首位 | 仍错。正确文件减原错误首位的学生分差为 −0.75 → −0.5625；仅金标对照也为 −0.5625。 |
| Astropy #7008 | 七个文件同为最高 25 分，包括两个头部金标和学生原错误首位 state.py | 对这组并列文件**不能**。指标按原 ABC 次序打破同分后恰好首位正确；训练丢弃并列对 | 仍错。不能把该教师的 Top1 命中计作已经给学生一个确定纠错答案。 |

另一个初始错例 Xarray #7147，联合教师给正确文件首位，单文件教师没有首位纠正。因此，新单文件教师对这三个原始首位错误只有**一个明确且正确的最高分纠错信号**。两个教师学生和仅金标对照在这 30 条训练报告上都仍是 27/30；联合教师的两个纠错机会也未转为学生 Top1 改善。上述判断是针对首位，不能据此说整份排列毫无新信息。[单文件分数 Astropy:218](../results/head_distillation/20261201_pointwise_pilot_v1/data/pointwise_scores_limited.json#L218)、[单文件分数 Django:314](../results/head_distillation/20261201_pointwise_pilot_v1/data/pointwise_scores_limited.json#L314)、[初始 Django 分数:844](../results/head_distillation/20261201_pointwise_pilot_v1/base_train.json#L844)、[最终 Django 分数:844](../results/head_distillation/20261201_pointwise_pilot_v1/trials/pointwise_teacher_limited/train_final.json#L844)、[同分不配对:27](../src/bug_localization/pointwise_distillation.py#L27)。

## 2. 教师知识是否有效传给学生

分三层回答：**梯度通道是通的；训练内排序拟合有微小变化；尚未观察到超出金标对照的定位纠错收益。** 损失使用的是教师严格排序、名次折扣和标签过滤；分差尺度、自然语言理由和逐片段证据标注并没有进入目标，不能把“教师推理知识”统称为已传递。[教师目标:27](../src/bug_localization/pointwise_distillation.py#L27)、[重放反传:51](../scripts/experiments/train_pointwise_pilot.py#L51)、[限定版实际调用:120](../scripts/experiments/train_pointwise_limited.py#L120)。

对同一 30 条报告，用每个模型已保存的十个分数计算**相同**单文件教师目标：只取实际保留的 guarded_pairs，按每报告权重归一化，再对 30 报告取平均；下表教师损失未乘 0.5。不将动态训练日志当作同一检查点的目标值。

| 同一单文件教师目标 | 初始 4B | 仅金标 | 联合教师学生（30 条覆盖） | 单文件教师学生（30 条覆盖） |
|---|---:|---:|---:|---:|
| 教师偏好损失，越低越好 | 0.190200 | 0.181460 | 0.182056 | 0.179873 |
| 与单文件教师全部严格对一致率 | 82.31% | 82.42% | 82.44% | 82.54% |
| 与单文件教师正负严格对一致率 | 97.12% | 97.21% | 97.02% | 97.21% |

教师损失由本次离线复算，其余一致率与既有报告逐项吻合。两者口径不同：损失剔除逆金标偏好并按名次加权；报告的一致率跳过同分，但保留其他严格偏好且按报告平均。未把候选对当成独立报告。数据源为 [30 条教师分数](../results/head_distillation/20261201_pointwise_pilot_v1/data/pointwise_scores_limited.json#L2)、[基座分数](../results/head_distillation/20261201_pointwise_pilot_v1/base_train.json#L2)、[金标组分数](../results/head_distillation/20261201_pointwise_pilot_v1/trials/gold_control/train_final.json#L2)、[联合组分数](../results/head_distillation/20261201_pointwise_pilot_v1/trials/joint_teacher_limited/train_final.json#L2)、[单文件组分数](../results/head_distillation/20261201_pointwise_pilot_v1/trials/pointwise_teacher_limited/train_final.json#L2)；目标定义见 [pilot_objective:35](../src/bug_localization/pointwise_distillation.py#L35)，一致率算法见 [agreement:129](../scripts/analysis/analyze_pointwise_pilot.py#L129)。

单文件学生确实比金标组更贴近加权教师目标一点，但降低损失的大部分变化仅用金标也能出现；正负排序一致率相同。30 条中初始学生已经有 90% Top1、97.12% 的正负教师一致率，新增明确纠错机会很少。金标同样会要求正确文件高于负文件，所以“训练后变好”不能自动归因于教师知识。正确对照是相同标签训练加不加教师项。[相同报告与初值:58](../scripts/experiments/train_pointwise_limited.py#L58)、[教师子集赋值:40](../scripts/experiments/train_pointwise_limited.py#L40)、[标签对照无教师:24](../scripts/experiments/train_pointwise_pilot.py#L24)。

开发 167 条上，单文件学生相对仅金标学生多纠正 **0** 条首位、多破坏 **0** 条；MAP 差为 −0.00062，95% 配对报告区间 [−0.00299,+0.00112]。所有学生相对基座均为纠正 1 条、破坏 1 条，故没有看到教师特有的首位纠错。不能由这个小样本把教师增益证明为零，也没有证据称其稳定有效。[开发配对结果:18](../results/head_distillation/20261201_pointwise_pilot_v1/limited_report.md#L18)。

## 3. 学生是否已训练充分

**现有证据不足以认定充分；也不能把失败唯一归因于训练轮数。** 单文件教师目标只覆盖 30 份报告，每份仅在两轮中各提供一次报告级监督；全 50 份报告一起做 26 次更新。训练逐步更新存在，没有“表面训练实际梯度断了”的证据，但参数更新不等于吸收了关键错例。[训练循环:109](../scripts/experiments/train_pointwise_limited.py#L109)、[重放路径:51](../scripts/experiments/train_pointwise_pilot.py#L51)、[已有权重核验:37](../results/head_distillation/20261201_pointwise_pilot_v1/checkpoint_integrity.json#L37)。

- 单文件组第一轮在线平均总损失 0.700984，第二轮 0.662451，降低约 5.5%。它是每轮过程中不同参数状态下的混合损失，不是固定模型的完整训练集曲线；两点下降不能证明已到平台。[第一轮日志:15](../results/head_distillation/20261201_pointwise_pilot_v1/pointwise_teacher_limited.log#L15)、[第二轮日志:28](../results/head_distillation/20261201_pointwise_pilot_v1/pointwise_teacher_limited.log#L28)。
- 全训练 50 条，基座与三组学生 Top1 都为 42/50；训练 MAP 从基座 0.811583 到单文件学生 0.817000。教师已明确选对的 Django 错例仍未翻转，说明关键纠错没有学会。训练内某些位置有改善，不能说完全没有学习。[基座训练结果](../results/head_distillation/20261201_pointwise_pilot_v1/base_train.json#L2)、[单文件训练汇总:14](../results/head_distillation/20261201_pointwise_pilot_v1/trials/pointwise_teacher_limited/summary.json#L14)。
- 当前只保存最终第二轮的完整训练/开发预测，未保存逐轮教师项、关键 margin、纠错吸收率曲线，也没有多种子或更长预算的匹配结果。无法区分优化尚未充分、教师信号太少、相互作用的损失项或模型表示限制。[只在循环后评估:134](../scripts/experiments/train_pointwise_limited.py#L134)。

若以后继续实验，首先应把“学会了没有”变成可检查的量：预先固定教师严格正确、学生原本错误的报告和文件对，按检查点记录教师项、正确文件对错误首位的 margin、训练纠错率及同预算金标对照。使用固定上限的训练预算曲线，再看开发集迁移；不要根据开发集反复加轮直到出好分。能在训练错例上学会但开发无增益，才更支持泛化问题；增加固定预算后仍学不会，需要检查目标冲突、信号表示和优化，而不是继续无界训练。本次未实施这些后续实验。[现有偏好筛选:27](../src/bug_localization/pointwise_distillation.py#L27)、[目前固定门槛](../results/head_distillation/20261201_pointwise_pilot_v1/limited_report.md#L52)。

## 历史LoRA训练与负结果

2026-11-20 的两轮实验直接训练 **Qwen3-Reranker-0.6B 的 C 阶段评分**，目标是区分同一报告的修复文件与未修改文件；它们没有教师排序监督，与上文及后续的前十头排蒸馏分别解释。A/B 检索、候选、代码块、文件 Max 聚合和平局规则固定，最终均决定**不替换原 C3**。未修改文件只是基于补丁标签的弱负例，不代表人工确认的无关文件或非故障原因。

### 第一轮：词法负例

训练使用 BeetleBox train 的 160 条（Airflow 51、PostHog 54、Odoo 55），验证为整项目隔离的 LocalStack 32 条。只输入报告正文和修复前源码，修复路径仅用于构造标签或计分，PR 标题、补丁文本与修复后代码不输入模型。训练池须同时有正负例，这一筛选不应用于最终测试。每报告最多取 3 个源码中存在的修复文件，从词法预选的前 18 个未修改文件中按窗口／路径相关度选 4 个负例，各文件最多选 2 段；共 260 个正文件、640 个负文件、1,701 个报告／块对。验证同样注入正例，因此抽样池 MAP 不等于真实检索流程的 MAP。

两轮共用 Q/V LoRA，rank=8、alpha=16、学习率 5e-5、每 4 报告更新一次，固定 2 轮共 80 步；第一轮更新 1,146,880 个参数，含验证耗时 446 秒，不含数据准备及端到端检索。使用原评分指令、yes/no logit 差、文件 Max 与同报告正负相对排序，训练时报告和代码各限 512 tokens，不把正文件中的所有块标成故障块。SWE 评价复用真实 C3 查询、至多 50 候选文件、每文件至多 3 块和 1536 tokens 上限，不注入正例。

第一轮 SWE90 从历史开发 500 的九个项目各按身份选 10 条，排除 development45 与 confirmation90；测试项目与 BeetleBox 训练／验证隔离，但不是时间盲测。1 条上游失败在两组均计零，89 条实际评分共 12,328 个块输入。另在 LoRA 主测试预测前冻结 LCA47 诊断：训练的 260 个正文件有 49 个路径似测试，而 SWE 的 154 个标注路径没有，故不能把压低测试文件直接解释为定位能力。LCA 与 SWE 不合并、不择优、不用于选训练轮次。

| 第一轮范围 | 基座 MAP@10 | LoRA MAP@10 | 配对差及 95% 区间 | Top-1 基座 → LoRA |
| --- | ---: | ---: | --- | --- |
| LocalStack32，注入正例的验证池 | 0.470366 | 0.497950 | +0.027584，不作主推断 | 未作主比较 |
| SWE90，历史九项目 | 0.682872 | 0.662475 | −0.020398 [−0.057049, +0.017218] | 58 → 55 |
| LCA47，45 项目 | 0.574786 | 0.609943 | +0.035157 [−0.003448, +0.078864] | 32 → 32 |

SWE 按项目内报告配对重采样，LCA 按项目整体重采样。SWE 的 AP 胜／平／负为 14/56/20，首位纠正 6 条、破坏 9 条，Top-10 仍为 84/90；LCA 为 15/22/10，Top-10 仍为 45/47。训练／验证提高没有转化为 SWE 端到端收益，LCA 的正差也未排除零。预设机制诊断将候选内修复文件与原候选顺序最靠前的五个未改文件配对，平局计半，再按报告平均：SWE86 的 635 对胜率仅从 86.23% 到 86.57%，LCA46 的 543 对从 73.51% 到 75.36%；不能由此证明故障因果能力，也不能把抽样池与真实候选池的绝对值直接相减。

### 第二轮：受限池困难负例

保持相同训练报告顺序、260 个正文件及其证据、LocalStack32 验证、训练器和种子 20261120，从同一未微调基座重新初始化。在同一词法预选范围内用基座逐块评分、文件 Max 排序，取前 4 个未改文件；严格超过至少一个正例才算实际反超，补足项不算误判。这仍是受限候选池挖掘，没有为训练仓库运行完整 A+B+C。扩展池为 3,103 文件／4,969 块，640 个负例名额中替换 398 个、涉及 155/160 报告；超过至少一个正例的负例由 173 增至 299，超过全部正例的由 91 增至 192。107 条有实际反超负例，只有 53 条能集齐四个。

第二轮从历史 500 中再排除第一轮 SWE90，剩余 275 条，按固定种子从九项目各取 10 条；三组均成功，12,390 个基座块分数及文件排序复现。两轮的 SWE90 清单不同，绝对 MAP 不能跨轮直接相减。LCA47 已用于第一轮诊断，第二轮复用冻结输入与基座／旧 LoRA 分数，不再作为新盲测。

| 第二轮 SWE90 同批对照 | MAP@10 | MRR@10 | Top-1 | Top-10 |
| --- | ---: | ---: | ---: | ---: |
| 基座 C3 | 0.646790 | 0.715970 | 51/90 | 86/90 |
| 第一轮 LoRA | 0.624206 | 0.690648 | 49/90 | 86/90 |
| 第二轮 LoRA | 0.630111 | 0.680556 | 48/90 | 84/90 |
| 次要：开发集冻结 w=0.5 的分数插值 | 0.641082 | 0.706389 | 48/90 | 87/90 |

第二轮相对第一轮 ΔMAP +0.005905 [−0.030766,+0.043764]，相对基座 −0.016679 [−0.065520,+0.031509]，纠正 8 个首位、破坏 11 个；受限挖掘未确立稳定收益。LocalStack 抽样验证的基座／第一轮／第二轮 MAP 为 0.470366／0.497950／0.533022，SWE89 的固定 635 对胜率为 82.57%／83.91%／84.12%；文件区分改善仍不足以保证头部正确。LCA47 三组 MAP 为 0.574786／0.609943／0.613322，第二轮相对第一轮 +0.003379 [−0.021709,+0.029039]，相对基座 +0.038535 [−0.010500,+0.091469]，区间均包含零。

次要保护方案在独立历史 development45 上，按 `(1−w)*base+w*new` 从 `{0,0.25,0.5,1}` 选择；要求最多丢一条原正确首位、找回不少于丢失，再最大化 MAP，同分取较小 w，保留 w=0 作为拒用选项。在读新测试表现前冻结 w=0.5：开发集 MAP 0.641878→0.684608，找回 3 条、无丢失；SWE90 却找回 3 条、丢失 6 条，ΔMAP −0.005708 [−0.034829,+0.023159]，保护效果未迁移。该插值需要两套文件分数，不是一次推理或缩放 LoRA 权重；主比较始终使用未插值模型。

### LoRA复现与审计入口

所有入口位于 `scripts/experiments/`。第一轮依次使用 `prepare_c_lora_training.py`、`evaluate_c_lora.py prepare`、`train_c_lora.py`、`evaluate_c_lora.py base/lora/summarize`；外部诊断为 `evaluate_c_lora_lca.py prepare/base/lora/summarize`。第二轮使用 `mine_c_lora_round2.py`、`train_c_lora.py --data results/c_lora/round2/data --output results/c_lora/round2/training`、`evaluate_c_lora_round2.py prepare/base/lexical/hard/summarize`，保护方案为 `c_lora_round2_anchor.py prepare/calibrate/evaluate`，LCA 为 `evaluate_c_lora_round2_lca.py`。斜线分隔的阶段须按顺序分别执行；复现时为准备、训练和评价设置新的对应输入／输出目录，避免覆盖冻结结果。

`results/c_lora/round1/`、`round2/` 分别保留 `data/audit.json`、`training/protocol.json`、适配器、`evaluation/selection.json`、`evaluation/paired_summary.json` 和 `lca47/paired_summary.json`；第二轮另有 `training_comparison.json`、`anchor/protocol.json` 及 `anchor/paired_intervals.json`。独立审计入口 `scripts/analysis/audit_c_lora.py` 检查输入及评分校验和、文件 Max、平局顺序、逐例 AP 和困难对胜率。两轮负结果保留，不在 SWE90 或 LCA47 上追选参数；真实 C3 候选与头部目标是当时的后续假说，不能记成已验证结论。
