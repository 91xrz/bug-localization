# 单文件教师蒸馏技术审查

> 后续状态：本页保留12月1日17:55的技术审查快照；同日18:51已完成缩小版三组训练，未达到继续条件。最终执行范围及学生结果见[单文件教师对照](pointwise-teacher-pilot-20261201.md)。下文“尚无结果”仅指原审查截点，技术限制仍按具体发现解释。

**审查对象：** 2026-12-01 的 Qwen3-Reranker-4B 前十重排试验；追溯旧 Astra 500 条联合教师数据，区别于更早的其他训练配方。**证据截点：** 北京时间 17:55 的采集状态为 313/800 个文件，最后读取的完整报告汇总含 31 条训练报告。此时标签对照和联合教师学生已完成，单文件教师学生没有检查点或最终开发结果。后续后台进度不包含在这个快照。审查未启动、重启或暂停任何实验，未调用教师、未修改代码或数据。

核查使用冻结代码、原始请求结构、真实数据文件、本地源码快照、已有权重和预测，而不是把方案文档当作运行结果。23 个冻结依赖的哈希一致；另外运行了 5 个仅使用小张量/模拟评分器的损失与梯度单元测试，全部通过。参见 [冻结清单生成:97](../scripts/experiments/prepare_pointwise_pilot.py#L97)、[哈希核验:60](../scripts/experiments/run_4b_distillation.py#L60)、[目标与梯度测试:18](../tests/test_pointwise_distillation.py#L18)、[采集状态字段:74](../scripts/experiments/resume_pointwise_teacher.py#L74)、[三组完成判据:95](../scripts/experiments/finish_pointwise_pilot.py#L95)。

## 审查发现

| 性质 | 发现 | 影响 |
|---|---|---|
| 已确认，部署前须处理 | 实验训练和开发一致，但仓库通用评分入口不是实验入口。相同 800 份文本，两种编码方式得到的 token ID 序列 **800/800 不同**；通用重排另有逐片段取最大值的路径。见第 8 节。 | 不能仅凭加载相同 LoRA 就认为部署复现了实验；尚未测量对排名的影响。 |
| 已确认的评估实现问题 | 教师分析中的 `joint_student_vs_pointwise_teacher` 实际比较两位教师，没有读学生预测。见第 9 节。 | 该字段不能解读为学生拟合率。不影响独立计算的学生 Top1/MAP 或真正的学生一致率。 |
| 已确认，限制效果结论 | 本轮没有新独立测试；30 条教师诊断报告属于已观察的 167 条开发报告，单文件学生在审查截点尚无结果。见第 7、9 节。 | 不能报告单文件学生获胜、真正泛化，或把 30 与 167 当成两份独立验证。 |
| 已确认的输入现象，是否时序泄漏待核实 | 历史 500 份报告中 7 份正文含行首 Git 补丁头，其中 5 份补丁头指向金标路径；本轮 167 条开发中分别有 3 份、2 份。候选代码本身能追溯至修复前快照。见第 7 节。 | 模型可能读到用户已经指出的答案。不能直接指控拼入修复后代码，也不能宣称仅凭症状完成定位。 |
| 已确认的设计取舍 | 原始教师分数只用来生成序数偏好；分差大小和理由不参与损失，代码片段是输入而非逐片段标签。见第 3、4、10 节。 | 目前测的是“真实标签 + 由教师排序筛出的偏好”的增益，不是分数、概率分布或推理过程的蒸馏。 |
| 潜在偏差 | 训练只选前十有正有负、历史教师有效且不裁剪的报告。联合教师与单文件教师可比较的严格候选对不同，输入、提示及输出形式也同时改变。见第 1、5、6 节。 | 胜负不能单独归因于跨文件推理，也不能外推到全仓检索、前十未命中或超长报告。 |

## 1. 教师和学生各自看到了什么

| 一次模型前向/请求 | 实际文本 | 未作为输入 |
|---|---|---|
| 旧联合教师 Astra | 报告正文 + 同一固定前十的**所有**路径及选中代码片段。路径按字典序展示，不是 ABC 名次；输出十文件排列和一段说明。[请求构造:41](../src/bug_localization/responses_reranking.py#L41)、[旧请求逐字复核:127](../scripts/analysis/export_astra_teacher500.py#L127) | 金标、ABC 分数、尾部文件。它可以跨文件比较，这是单文件学生没有的上下文。 |
| 新单文件教师 Astra | 同一报告正文 + **一个**学生文件证据包；另有“修改是否必要、局部因果证据、0/25/50/75/100 锚点”的指令，输出一个整数及一句依据。[提示:8](../src/bug_localization/pointwise_teacher.py#L8)、[实际请求:24](../src/bug_localization/pointwise_teacher.py#L24)、[请求字段白名单式构造:86](../scripts/experiments/collect_pointwise_teacher.py#L86) | 另九个文件、原名次、金标和其他请求的得分。采集清单含索引、仓库等管理字段，不等于实际发给模型。 |
| 4B 学生 | yes/no 系统模板、任务指令、报告正文、一个文件证据包。文件路径和每个已选片段可见，不是完整文件；十个文件各算一个分数，十个分数仅在损失中汇合。[打包:21](../src/bug_localization/evidence_packets.py#L21)、[编码:26](../src/bug_localization/head_distillation.py#L26)、[逐文件编码:152](../scripts/experiments/run_head_distillation.py#L152)、[训练边界:51](../scripts/experiments/train_pointwise_pilot.py#L51) | 金标、教师分数/名次/解释、ABC 分数、尾部、修复差异。ABC 原第一在满足条件时参与**训练目标**，不进输入文本。 |

对 50 条训练和 30 条教师诊断逐文件核对：800/800 的路径、报告和证据包分别与对应学生记录一致，编码长 219–3924，未裁剪。**相同的是可见业务文本，不是系统指令、token 序列或输出任务。** 更正此前“每个文件三个代码片段”的说法：训练的 500 个文件里，460 个有三段、9 个有两段、31 个只有一段。开发全 167 条不做这层长度筛选；按原 tokenizer 和预算复算，4 条报告的 24/1670 个输入裁过报告，没有裁代码。[筛选与导出:53](../scripts/experiments/prepare_pointwise_pilot.py#L53)、[长度预算与首尾裁剪:34](../src/bug_localization/head_distillation.py#L34)、[冻结输入记录](../results/head_distillation/20261201_pointwise_pilot_v1/data/teacher_inputs.json#L2)。

## 2. 参与损失的是哪个学生分数

令最后位置的词表 logit 为 z。学生对文件 i 的分数严格为 **sᵢ = float32(z_yes) − float32(z_no)**：左填充，yes/no 各须为不同的单 token。训练、梯度重放、保存的实验预测都用这个实数，没有先取 sigmoid。通用评分 API 同时返回 score 与 sigmoid(score) 两字段，这不是本试验的训练调用。sigmoid 在数学上单调，但把概率代回后面的分差会改变损失与梯度。[token 约束:49](../src/bug_localization/sharded_reranking.py#L49)、[实际 logits:135](../scripts/experiments/train_c_lora.py#L135)、[损失实参:55](../scripts/experiments/train_pointwise_pilot.py#L55)、[通用概率字段:137](../src/bug_localization/reranking.py#L137)。

## 3. 完整的实际目标

以下都是**同一份报告内**的量。I 为十个候选；yᵢ 指路径是否在真实修改文件集合中，P、N 为头部正、负集合；b 为 ABC 原第一。定义 h(x)=log(1+exp(x))。令 π 按当前学生分数降序排列，同分保留原下标。AP_head(π) 在前十内按命中的 precision 求和，除以 |P|。对每个正负对 (p,n)，aₚₙ=max(0.001, |AP_head(π交换p,n)−AP_head(π)|)。a 根据 **detach 后的当前学生排序**算出，不回传经过排序/换位的梯度。[AP 权重实现:70](../src/bug_localization/head_distillation.py#L70)、[真实标签项:97](../src/bug_localization/head_distillation.py#L97)。

```text
L_hit   = log Σ(i∈I) exp(sᵢ) − log Σ(p∈P) exp(sₚ)
L_AP    = Σ(p∈P,n∈N) aₚₙ h(sₙ−sₚ) / Σ(p∈P,n∈N) aₚₙ
L_keep  = 1[b∈P] · Σ(n∈N) h(sₙ−s_b) / |N|

E       = {(i,j): rᵢ < rⱼ 且 (yᵢ=1 或 yⱼ=0)}
wᵢⱼ     = (0.2 若 yᵢ=yⱼ，否则 1) / log₂(rᵢ+2)
L_T     = Σ((i,j)∈E) wᵢⱼ h(sⱼ−sᵢ) / Σ((i,j)∈E) wᵢⱼ
          没有教师或 E 为空时取 0

L_report = 0.65 L_hit + 0.35 L_AP + 0.25 L_keep + 0.50 L_T
L_step   = 当前这一小组报告的 L_report 的算术平均
```

r 为从 0 开始的教师名次：旧联合排列直接映射，新单文件按分数降序取并列平均名次。代码先用 ranks=None 调用旧目标，取得前三项，再**只加一次**教师项。L_hit 奖励分给任意真实修复文件的总 softmax 质量，不指定多修复时的唯一第一；L_keep 是软约束，不是锁死原第一。报告组内通常 4 条、每轮最后 2 条按实际组长除。各项分别归一化，最后的四个系数不是“训练数据百分比”。[保护项:127](../src/bug_localization/head_distillation.py#L127)、[新目标:27](../src/bug_localization/pointwise_distillation.py#L27)、[当前系数:17](../configs/experiments/pointwise_pilot_20261201.json#L17)、[实际组长及反传:166](../scripts/experiments/train_pointwise_pilot.py#L166)。

## 4. 教师信息保留与丢弃

| 信息 | 存档和当前训练用途 |
|---|---|
| 单文件原始 0–100 分 | 原始请求/响应、路径、分数和理由有存档。完整训练清单才导出对齐的十个整数；训练读取后立即换成 midrank。**原分没有销毁，但数值尺度未用于训练。** [采集落盘:220](../scripts/experiments/collect_pointwise_teacher.py#L220)、[训练导出:39](../scripts/experiments/finish_pointwise_pilot.py#L39)、[读取与转换:35](../scripts/experiments/train_pointwise_pilot.py#L35)。 |
| 分差、排序、并列 | 分差只决定大于、小于或相等。保持序位和并列不变的严格单调变换不改变目标；100 比 99 高不天然弱于 100 比 25 高。权重取决于优胜者名次及双方标签，而不是分差大小。[midrank:10](../src/bug_localization/pointwise_distillation.py#L10)、[权重:27](../src/bug_localization/pointwise_distillation.py#L27)。 |
| 旧联合教师排列和说明 | 排列反转成与原候选对齐的名次；没有每文件标量或概率。说明保存但不作为蒸馏目标；第 11 名起是继承的尾部，不是教师判断。[旧导出:166](../scripts/analysis/export_astra_teacher500.py#L166)、[范围标记:190](../scripts/analysis/export_astra_teacher500.py#L190)。 |
| 单文件教师理由、片段证据 | 只存一句面向用户的依据，不能等同于完整推理链。教师和学生都读代码，但每个文件只给一个分；无逐片段分数、支持/反对标签或经核验的引用区间。理由不作学生输入、生成目标或打分权重。[输出字段:27](../src/bug_localization/pointwise_teacher.py#L27)、[理由校验:47](../src/bug_localization/pointwise_teacher.py#L47)、[学生训练读取:24](../scripts/experiments/train_pointwise_pilot.py#L24)。 |

## 5. 配对规则与边界情况

- **金标对：** P×N 全取，不随机抽负例，不跨报告配对。未修改只代表未列入该修复，不等于该文件与故障机制无关。多个修复文件都标正，金标项不在正例内部强造先后。头部全负或全正的报告不能进入此目标；开发评价不因此删报告。[标签来源:100](../src/bug_localization/bm25.py#L100)、[训练资格:54](../scripts/experiments/prepare_pointwise_pilot.py#L54)、[金标对:101](../src/bug_localization/head_distillation.py#L101)。
- **教师对：** 同报告每个无序对最多进一次。正排负前保留；负排正前仅从教师项丢掉，金标项仍按正确方向训练。正正、负负的严格偏好保留，乘 0.2；同分不造方向。全并列或过滤后为空即退化为标签对照；其他教师错误（如把两个负例的“相关程度”排反）不能靠二元金标识别。[配对和归一化:27](../src/bug_localization/pointwise_distillation.py#L27)、[并列/全冲突测试:32](../tests/test_pointwise_distillation.py#L32)。
- **评价同分不同于训练同分：** 训练不监督并列内部；正式排名同分回退 ABC 原顺序。教师分析另外计算首位并列率、随机打破首位并列的期望 Top1 和上下界；没有对所有指标都做随机打破。两教师的一致率也可能基于不同的严格对。[排序回退:13](../src/bug_localization/head_distillation.py#L13)、[一致率:144](../scripts/analysis/analyze_pointwise_pilot.py#L144)、[教师首位并列:185](../scripts/analysis/analyze_pointwise_pilot.py#L185)。

## 6. 真实样本量、重复和负例占比

一条报告是 **1 个训练组、10 个单文件输入、最多 45 个无序比较**，不是 45 个独立样本。若头部有 m 个正例，金标对恰为 m(10−m)。所有比较复用同一组十个分数；梯度重放是为了节省显存，不是又采了一批文件。50 报告每轮各用一次，2 轮、每组至多 4 报告，共 26 次优化。[训练组校验:101](../scripts/experiments/train_pointwise_pilot.py#L101)、[重放:51](../scripts/experiments/train_pointwise_pilot.py#L51)、[逐轮顺序:155](../scripts/experiments/train_pointwise_pilot.py#L155)。

下列统计独立从[冻结 50 条训练记录](../results/head_distillation/20261201_pointwise_pilot_v1/data/train.json#L2)按[金标构造:53](../scripts/experiments/train_pointwise_pilot.py#L53)和[教师配对:27](../src/bug_localization/pointwise_distillation.py#L27)复算：

- **输入级：** 50 个不同报告，500 个不同的“报告＋文件文档”；文件文档单独去重为 497 个。每报告内无重复候选。从旧训练集复用的是同一批数据，不是新收集的独立报告。候选中 65 正、435 负（87% 负）。41 条报告只有一个正例，7 条有两个，1 条有三个，1 条有七个；37/50 触发首位保护。
- **配对级：** 金标有 523 个正负对。对于同批旧联合教师，2250 个候选对中，500 个正确方向正负对保留、23 个冲突对被教师项过滤；另有 1696 个负负对、31 个正正对。保留的 2227 对里同标签占 77.55%，但按每份报告归一化后，同标签在**教师项内部**的平均权重只有 26.25%。500 个与金标同向的对被两项有意使用；1727 个同类偏好才是二元标签本身未给的先后。
- **单文件教师不能套用联合教师的统计。** 只取在截点已完整的冻结训练顺序前 30 条作示例（不是完整 50 条结论）：1350 个比较里 366 个同分、14 个逆金标、300 个正胜负、644 个负负、26 个正正。同标签的每报告平均教师权重为 19.91%。数据来自[逐文件已有评分](../results/head_distillation/20261201_pointwise_pilot_v1/teacher_results.json#L2)，并列计算见 [midrank:10](../src/bug_localization/pointwise_distillation.py#L10)。
- **结论：** 没有发现大量完全重复的报告输入；存在大量共享同一报告和文件的**相关比较**。负例占多数，但上述计数及权重都**不是实际梯度贡献率**，不能据此断言负例压倒正例。还要考虑 softplus 的当前 margin、其他损失项及报告内归一化；0.2 也不是给同类对规定 20% 的上限。[实际损失:35](../src/bug_localization/pointwise_distillation.py#L35)。

旧数据切勿混用分母：500 份报告、499 个有效联合排列；333 训练/167 开发，其中 312 个训练报告头部有正有负。不是 500 个可训练报告，也不是 4990 个独立 Bug。本轮实际用的是其中 50 份，训练未覆盖的报告不是本轮新测试集。[导出计数:242](../scripts/analysis/export_astra_teacher500.py#L242)、[旧训练过滤:117](../scripts/experiments/run_4b_distillation.py#L117)、[本轮抽样:68](../scripts/experiments/prepare_pointwise_pilot.py#L68)。

## 7. 数据隔离、修复时点和泄漏风险

**已确认隔离。** 旧 500 按仓库分为 6 个训练项目、3 个开发项目，不按单文件随机分。本轮 50 条来自训练侧；167 条开发全保留；教师诊断 30 条是开发子集、每项目 10 条。核验三类报告标识、项目与规范化正文交集；未发现训练、开发、历史 77 的跨组项目或规范化全文完全重复。单文件训练分数只导出训练 ID，不把 30 条开发分送入训练。金标与文档可同存一条 JSON，但编码器只读 query、documents。旧数据源目录名是 SWE 格式化数据的 test，不改变这 500 条已被本研究用于训练/开发的事实。[按项目切分:55](../scripts/experiments/run_head_distillation.py#L55)、[精确正文交集:203](../scripts/analysis/export_astra_teacher500.py#L203)、[本轮拆分复核:48](../scripts/analysis/analyze_pointwise_pilot.py#L48)、[仅导出训练分数:39](../scripts/experiments/finish_pointwise_pilot.py#L39)、[模型读取:152](../scripts/experiments/run_head_distillation.py#L152)。

**没有发现把修复后源码当候选证据。** 独立对 499 条有效旧记录核对仓库和 before_fix_sha；4990 个候选文件实例的字节哈希均与对应快照清单一致；去掉路径/签名前缀后，14196 段代码正文均能在相应版本文件中找到。复核的对象是数据声明的前置提交，没有独立重建每个项目所有修复提交的时间线。updated_files 作为金标单独提取；代码还显式防止把可能含修复 PR 信息的 SWE title 作为查询字段。[快照约束:34](../src/bug_localization/snapshot.py#L34)、[候选构造:74](../scripts/experiments/run_head_distillation.py#L74)、[教师证据的来源校验:86](../scripts/analysis/export_astra_teacher500.py#L86)、[报告字段约束:28](../src/bug_localization/bm25.py#L28)、[金标与报告分离:100](../src/bug_localization/bm25.py#L100)。

**报告文本本身确有答案线索。** 在旧 500 中按完整路径字面匹配，107 条正文提到至少一个金标路径；7 条有行首 `diff --git `，其中 5 条补丁头直接指向金标。当前训练 50 中为 10 条提及路径、0 条补丁头；开发 167 中为 26 条提及路径、3 条补丁头，2 条命中金标。例如 [matplotlib #24362 的实际输入:13](../results/astra_reranking/20261128_teacher500_v1/prepared/0056.json#L13) 给出了唯一金标 gridspec.py 的补丁。路径可能来自原始堆栈或报告者诊断；是否为事后编辑、是否等于最终补丁并未证实。这里只查了明确的文本形式，不把上述计数当作所有泄漏的上界。[报告处理:103](../src/bug_localization/bm25.py#L103)、[实际进入请求的原文:132](../scripts/analysis/export_astra_teacher500.py#L132)。

**不是新盲测。** 本轮门槛只看已观察开发集。另有历史 77 条独立项目报告用于其他实验，内部有一对规范化正文相同（requests #2674/#2678，去重 76），不属于本轮三组比较；不能补作本轮盲测。精确去重也不保证无语义近重复、无公开题预训练暴露或无历史方法开发影响。固定前十意味着 13/167 的开发报告一个金标也没召回，不可能靠这一级排序救回。[历史 77 来源:112](../scripts/experiments/run_head_distillation.py#L112)、[历史去重政策:95](../scripts/experiments/prepare_head_distillation_test.py#L95)、[历史 500 使用边界:127](../scripts/experiments/run_head_distillation.py#L127)、[本轮工程门槛:365](../scripts/analysis/analyze_pointwise_pilot.py#L365)。

## 8. LoRA 是否更新，训练与推理是否一致

**梯度路径。** 冻结基座，只替换 Q/V 投影，A 随机、B 初始为零，rank=8、alpha=16；AdamW 只接 LoRA 参数（学习率 2e−5、weight decay=0）。先在无模型计算图的十个分数上求 dL/ds，再对相同输入重算 live logits，检查与原值绝对误差不超过 1e−4 后执行 live.backward(dL/ds)。预检要求每个适配器梯度存在且有限、总范数非零；每次更新前检查总范数、裁剪至 1 后 step。**第一次 B 为零时 A 的初始梯度可为零是正常现象**；实现没有声称每一张量在每一步均非零。[LoRA 初始化/冻结:30](../scripts/experiments/train_c_lora.py#L30)、[重放和预检:51](../scripts/experiments/train_pointwise_pilot.py#L51)、[优化更新:155](../scripts/experiments/train_pointwise_pilot.py#L155)。

**检查点证据。** gold_control、joint_teacher 使用同样的初始适配器哈希和两轮报告顺序，各完成 26 步、各有 2949120 个可训练参数；预检梯度 L2 各为 0.120803 和 0.641449。只读检查两份实际权重：每组 72 个初始全零的 B 矩阵全部变为非零，最终 B 合计范数分别为 0.182195、0.200002。这证明两组确实更新，不只是训练日志写了 step。**单文件组只能确认其代码会走相同路径，不能代替该组实证。** [参数与保存:61](../scripts/experiments/train_c_lora.py#L61)、[初值记录:121](../scripts/experiments/train_pointwise_pilot.py#L121)、[标签组实际预检:5](../results/head_distillation/20261201_pointwise_pilot_v1/trials/gold_control/preflight.json#L5)、[联合组实际预检:5](../results/head_distillation/20261201_pointwise_pilot_v1/trials/joint_teacher/preflight.json#L5)、[标签组步数:2](../results/head_distillation/20261201_pointwise_pilot_v1/trials/gold_control/summary.json#L2)、[联合组步数:2](../results/head_distillation/20261201_pointwise_pilot_v1/trials/joint_teacher/summary.json#L2)。

**本实验内部一致。** 训练和开发共用 encoded、predict、logits，4096 输入预算、8192 微批 token 预算；开发用 eval，训练排除了非零 dropout。开发主结果只按学生分数排序（权重 1，min-max 不改变严格顺序）；并列用 ABC 原顺序，不是教师或金标破平。对两个已完成学生的各 50 训练＋167 开发、以及初始基座的 167 开发，共 601 个方法×报告条目，从保存的原分和金标重算 Top1、AP@10、Top10，零项不一致。正式 AP@10 分母是全部金标数；训练 AP 权重的分母是头部正例数，两者用途不同。[评估链路:152](../scripts/experiments/run_head_distillation.py#L152)、[配置:10](../configs/experiments/pointwise_pilot_20261201.json#L10)、[排序融合:13](../src/bug_localization/head_distillation.py#L13)、[正式指标:48](../src/bug_localization/bm25.py#L48)。

**不能推广为“任意推理入口一致”。** 用本地 4B tokenizer 纯分词对照，800/800 个未裁剪文件输入，实验分段编码再拼接与通用入口整串编码的 ID 序列均不同。通用入口遇超长报错，实验按配额首尾裁剪；若再用通用 rerank，还可能把多个片段单独打分后取最大值，而非一次读完整文件证据包。实验保存权重后直接在**内存中的模型**上评估，最终审计检查权重哈希，不是重新加载后逐分复测。这不推翻现有开发指标，但阻止把它当作部署回归证明。[实验编码:30](../src/bug_localization/head_distillation.py#L30)、[通用编码:125](../src/bug_localization/reranking.py#L125)、[通用聚合:173](../src/bug_localization/reranking.py#L173)、[内存评估:180](../scripts/experiments/train_pointwise_pilot.py#L180)、[权重审计:271](../scripts/analysis/analyze_pointwise_pilot.py#L271)。

## 9. 是否有只用真实标签的对照

**有，而且本轮是匹配的对照。** gold_control 直接返回 ranks=None，有与其余两组相同的 L_hit、L_AP、L_keep，没有 L_T；联合教师和单文件教师各自只用自己的一套排序信号，不会同时喂给学生。三组目标是相同 50 条、同种子、初始化、学习率、轮次和样本顺序。标签组因共享入选条件使用的是“历史教师有效”的同一批报告，但其梯度不使用教师输出。不要把旧版本名为 supervised 的臂直接当作当前 gold_control：旧实现对 supervised 不加首位保护。[三组读取逻辑:20](../scripts/experiments/train_pointwise_pilot.py#L20)、[共用损失:35](../src/bug_localization/pointwise_distillation.py#L35)、[匹配检查:143](../scripts/experiments/train_pointwise_pilot.py#L143)、[旧保护条件:127](../src/bug_localization/head_distillation.py#L127)。

| 固定开发 167，epoch 2，学生权重 1 | Top1 | MAP@10 | 证据 |
|---|---:|---:|---|
| 仅金标＋共同保护 | 71.8563% | 0.714416 | [完成汇总:7](../results/head_distillation/20261201_pointwise_pilot_v1/trials/gold_control/summary.json#L7) |
| 金标＋旧联合教师 | 72.4551% | 0.717271 | [完成汇总:7](../results/head_distillation/20261201_pointwise_pilot_v1/trials/joint_teacher/summary.json#L7) |
| 金标＋新单文件教师 | 未核实到完成结果 | 不报告 | [运行顺序与完成判断:83](../scripts/experiments/finish_pointwise_pilot.py#L83) |

工程门槛要求单文件学生**分别**对两个对照达到 Top1 不降、MAP@10 至少加 0.003，不是挑最好一轮或以联合教师自身的 500 条成绩代替学生成绩。每报告 bootstrap 不覆盖训练种子和新项目不确定性。Top10 固定集合下不变，不是本轮区别模型的指标。[门槛:365](../scripts/analysis/analyze_pointwise_pilot.py#L365)、[重采样单位:98](../scripts/analysis/analyze_pointwise_pilot.py#L98)。

**确认的评估字段错误。** 教师质量分支把 `agreement(single, joint, rows)` 存入名为 `joint_student_vs_pointwise_teacher` 的字段；其中 joint 是旧**联合教师**名次的相反数，single 是单文件教师原分，没有读取联合教师训练出的 4B 学生。该字段应解释为“教师对教师”；真正的学生偏好拟合在 fidelity 分支中用各组保存的学生预测另算。建议对导出字段更名或注明旧名，并用刻意不同的教师、学生数组测试；主成绩和工程门槛不读取此字段。[joint/single 赋值:186](../scripts/analysis/analyze_pointwise_pilot.py#L186)、[错误字段:198](../scripts/analysis/analyze_pointwise_pilot.py#L198)、[真正的学生一致率:357](../scripts/analysis/analyze_pointwise_pilot.py#L357)、[门槛来源:365](../scripts/analysis/analyze_pointwise_pilot.py#L365)。

## 10. 现有数据能否换一种蒸馏方法

这里的“能复用”是指**已有数据字段足够构造目标**，不等于当前训练器已经实现，亦不等于已有质量或效果证据。[联合标签实际字段:190](../scripts/analysis/export_astra_teacher500.py#L190)、[单文件输出契约:24](../src/bug_localization/pointwise_teacher.py#L24)、[现训练器转换点:35](../scripts/experiments/train_pointwise_pilot.py#L35)。

| 目标 | 旧联合教师 500 条 | 新单文件教师评分 | 技术判断 |
|---|---|---|---|
| Margin-MSE，例如 ((sᵢ−sⱼ)−α(tᵢ−tⱼ))² | **不能恢复教师真实分差**。用 −rank 的差是人为构造的名次间距，不能称作原始 margin。 | **已评分且对齐的训练文件对可用**，不需重新请求。用保存的整数而非 midrank，并对尺度 α 作明确假设。 | 锚点是序数，100−75 未被证明等价于 50−25；独立请求也没有共享的隐式 logit 尺度。不要直接用 0–100 原分差去强迫学生 logit 同尺度。 |
| 文件列表上的 KL，例如 KL(softmax(t/τₜ) ∥ softmax(s/τₛ)) | 可以指定 rank-to-score 或 rank-to-weight 映射构造**代理分布**；原始教师概率不存在。 | **同一报告十个分数齐备**即可构造软分布；并列给相同质量，全同分给均匀分布。只在训练报告使用。 | 教师整数不是概率或词表 logits；这是人为温度下的文件分布，不是教师原生分布。全同分时 KL 可能迫使学生均匀，和现有“不给教师监督”不同；需事先决定是否屏蔽。 |
| 片段级直接证据监督 | 已保存片段 ID/文本和列表说明，但没有逐片段教师标注。 | 每文件一分一句，无结构化片段 ID、分数或支持区间。 | **不能直接做可信的逐片段监督。** 可把文件标签用于多实例弱监督；从理由抽取引用或用训练侧补丁对齐只能构造弱标签，需要核验，并且补丁不能作为推理输入。直接证据监督另需可靠片段标注。 |

关键边界：499 个旧有效排列不是 499 组新分数；也不能把初排分数栏当作 Astra 的分数。训练、开发边界不会因为换损失而消失。证据包中保留 chunk_id 和正文，足以重新对齐**素材**，不能据此反推出教师当时依赖了哪一段。[原始档案字段:190](../scripts/analysis/export_astra_teacher500.py#L190)、[片段标识与拼接:13](../src/bug_localization/evidence_packets.py#L13)、[单文件分数导出:44](../scripts/experiments/finish_pointwise_pilot.py#L44)。

## 建议，按优先级

1. **先验证可部署性，不必重标。** 定义唯一的文件证据打包、token 编码、长度预算、评分和同分规则。用已保存适配器重载后与原实验逐文件、逐报告比较；记录 token ID 是否一致、最大 logit 偏差、排名是否变动。这是针对第 8 节已实测的入口差异，不是要求改当前实验成绩。[通用编码:125](../src/bug_localization/reranking.py#L125)、[现有加载器:76](../scripts/experiments/train_c_lora.py#L76)。
2. **把数据线索与效果拆开。** 固定当前实验主口径，附报有补丁头、明确金标路径和其余报告的成绩；对可获得的 issue 版本核实修复前时间点。将已看过的 167/77 称为开发/历史评估；真正的最终验证另设项目或时间留出。[报告字段:100](../src/bug_localization/bm25.py#L100)、[历史划分:127](../scripts/experiments/run_head_distillation.py#L127)。
3. **先量化教师到底教了什么，再换损失。** 在相同样本、相同严格比较对上，分开报告正负、正正、负负、并列和冲突率，并量化各项对分数的梯度；同时保留全 167 条主指标及前十有金标的条件指标。仅凭负例条数，不足以决定是否删掉负负对。[当前配对:27](../src/bug_localization/pointwise_distillation.py#L27)、[现有一致率统计:129](../scripts/analysis/analyze_pointwise_pilot.py#L129)。
4. **扩展目标时保留可解释对照。** 原分、原排列、并列掩码、金标、证据 ID 分开保留；将 Margin-MSE、列表 KL 与现有 ordinal 和 gold_control 比较，提前冻结尺度/温度、冲突与全并列策略。对两种教师共享同一训练报告，勿因分数齐全与否偷换样本；片段监督独立报告弱标签质量。这些是后续设计，**本次没有实施或启动**。[现行监督边界:24](../scripts/experiments/train_pointwise_pilot.py#L24)、[当前无可用偏好时的行为:38](../src/bug_localization/pointwise_distillation.py#L38)。
