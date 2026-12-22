# GHRB Java 迁移实验

[十文件对照](external-top10/README.md)已在原六法之外加入 [LocAgent 的 Java 适配](external-top10/locagent-ghrb.md)，按全部 134 条与两套基线比较，失败计零。[Excel 工作簿](external-top10/comparison.xlsx)包括分项目结果与逐例命中名次。本页保留原始实验的成功子集。

[后续失败样本补跑](baseline-recovery/README.md)在原 134 条报告上重评 Agentless、CoSIL 和 RRL，单列修改的适配逻辑、逐项排名和完整分母指标。下文保留原实验范围与成功子集。

[当前 E5 迁移结果](e5-supplement/p2/README.md#ghrb-跨语言迁移)使用同一份报告、标签和六法外部审计。E5 在全部 134 条上的 MAP@10 为 .638205，在六法共同成功的 75 条上为 .642638。两种范围相对 BLAgent 的配对区间均包含零。下文保留早期外部复现与原 B 的单种子试跑。

SWE 为主实验。GHRB 的 134 条报告来自 16 个 Java 项目，用于迁移评估。首轮六法对照包含 BM25、RRL、CoSIL、GenLoc、BLAgent 和 Agentless。后续 HyRER 单种子试跑单独保存，首轮结果保持不变。

RRL、CoSIL（本地目录名 `igsil`）和 BLAgent 复用 12 月 3 日同一份清单上的全量结果。BM25、GenLoc 和 Agentless 使用同一批修复前源码和报告。BM25 已在上一轮完成，GenLoc 完整运行并复核后才启动 Agentless。

## HyRER 原 B 的单种子试跑

2026 年 12 月 16 日，[原 B 的结构初排](current-baseline.md)和完整蒸馏 BLRanker 0.6B 使用训练种子 `20261203` 完成 134 条，全部通过核验。A/B 复用已核验的两路检索分数和代码块。A 路有 40 条触发 512 词元的检索编码上限。重排阶段重新评分，输入上限 6,144 词元，最长 5,955 词元，保留原始完整报告和已选代码。未根据本轮结果选参。

| 全部 134 条 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|---:|
| A+B 初排 | 0.5051 | 0.6023 | 69 | 95 | 110 |
| Max 逐块评分 | 0.5843 | 0.6934 | 85 | 104 | 113 |
| HyRER 最终排名 | 0.5892 | 0.7028 | 85 | 108 | 113 |
| BLAgent | 0.6097 | 0.7213 | 92 | 102 | 106 |

Top-k 列为命中报告数。相对 BLAgent，HyRER 首位少命中 7 条，前五多命中 6 条，前十多命中 7 条。七法共同成功的 75 条中，HyRER 和 BLAgent 的 MAP@10 分别为 0.5879 和 0.5992。

[七法对照与逐阶段结果](../results/hyrer/ghrb_20261215_current/comparison.md) · [逐条结果](../results/hyrer/ghrb_20261215_current/per_case.csv) · [分项目结果](../results/hyrer/ghrb_20261215_current/by_project.csv) · [独立复核](../results/hyrer/ghrb_20261215_current/full/verification.json)

## 六种方法的结果

[完整报告](../results/ghrb_java_adaptations/20261214_v1/report.md) · [指标对照表](../results/ghrb_java_adaptations/20261214_v1/comparison.csv) · [804 条逐例记录](../results/ghrb_java_adaptations/20261214_v1/per_case.csv) · [分项目结果](../results/ghrb_java_adaptations/20261214_v1/by_project.csv)

每种方法都处理了 134 条报告。下表的前三项指标按各方法成功执行的报告计算。最后一列仅使用六种方法均成功的 75 条报告。这 75 条覆盖 12 个项目，其中 38 条来自 RocketMQ。

| 方法 | 成功 | 失败 | MAP@10 | MRR@10 | Top-1 | 共同 75 条 MAP@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 134 | 0 | 0.208937 | 0.271038 | 17.91% | 0.215926 |
| RRL | 123 | 11 | 0.435428 | 0.541225 | 49.59% | 0.439902 |
| CoSIL | 91 | 43 | 0.404784 | 0.498535 | 45.05% | 0.381907 |
| GenLoc | 132 | 2 | 0.526573 | 0.651377 | 59.09% | 0.537030 |
| BLAgent | 134 | 0 | 0.609737 | 0.721286 | 68.66% | 0.599177 |
| Agentless | 83 | 51 | 0.370256 | 0.458032 | 38.55% | 0.383222 |

GenLoc 的 2 条失败均为最终回复格式错误。[GenLoc 核验记录](../results/ghrb_java_adaptations/20261214_v1/genloc/verification.json)包含 625 次模型调用和 551 次工具调用。Agentless 在 42 条报告上因项目树和报告输入加预留输出超过 32,768 个词元而失败，涉及 OpenAPI Generator 15 条、AssertJ 4 条和 Checkstyle 23 条。另有 9 条在筛选无关目录时耗尽 2,048 个输出词元。两者都保留失败记录，未用中间排名补分。

[Agentless 核验记录](../results/ghrb_java_adaptations/20261214_v1/agentless/verification.json)覆盖 134 条报告，包含 226 次模型请求记录和 83 次检索。输入超限的请求在实际生成前终止。BM25 的 `Hakky54_sslcontext-kickstart-167` 按原配置从 854 个不同查询词项中取前 512 个。

## 固定输入和评价口径

- 数据：本地`ghrb_formatted/test`全部134条，按原始顺序，不按标签、检索结果或成功与否筛选；源码共129个修复前快照。
- 来源：GHRB版本`49729ca84ef96a5921eab9f189afc3cad7c82128`；本地已采集的报告标题及正文。`body`字段已含标题，查询只读取`body`，不重复拼接标题。
- 源码：GHRB原始`buggy_commit`，不应用修复补丁或测试补丁；运行时离线校验已下载源码的身份和文件SHA。仓库改名按已验证的别名表读取。
- 候选：共同Java文件集合，包含测试源码；沿用既有GHRB实验的UTF-8替换解码，保留原始字节SHA；每个方法记录实际候选清单。
- 标签：保留全部622个文件标签，包括3个XML标签以及修复中新增、在修复前无法召回的文件。不因源码中没有标签文件而移除报告或缩小AP分母。
- 每种方法仅用成功执行的样本计算 MAP、MRR、Hit 和 Recall，报告 @5 和 @10。单列失败数量，有效排名未命中标签仍保留零分。CoSIL 原生最多返回 5 个文件，Agentless 最多返回 6 个文件，均不补齐。另报同样本比较和全量失败计零的结果。基础设施、源码完整性或未知程序错误会停止运行并保留未完成状态。
- 成绩对应本次使用的模型和 Java 适配配置。各方法共用输入和评价规则，保留各自的模型和调用预算。

## 三个方法的具体配置

| 方法 | 模型和运行配置 | 算法及语言适配 |
| --- | --- | --- |
| RRL | Qwen2.5-Coder-7B-Instruct，Q4_K_M；上下文16,384，单次输出1,024，最多24次调用 | 作者检索代理及Lucene BM25，k1=0.9、b=0.4；原始报告输入，Java修复前源码工作区 |
| IGSIL／CoSIL | 同一Qwen2.5-Coder-7B量化模型；上下文32,768，单次输出2,048，最多12次调用 | 作者文件级定位流程；Java导入提取和语言提示适配；保留作者Top5输出和提示中的测试文件偏好 |
| BLAgent | Qwen3-8B BF16，单槽上下文32,768，输出2,048；最多36次调用／15轮代理；两个并行槽 | Qwen3-Embedding-0.6B AST64检索；作者查询改写、SAS及EAR；Java Tree-sitter骨架和证据裁剪；沿用bounded-v2输出修复与证据预算 |

SAS 和 EAR 都属于 BLAgent 原有流程，本实验未追加生成式头部排序。GHRB中存在故意不可编译的Java测试夹具；它们仍保留在候选中。GHRB专属适配在解析错误时输出可解析声明及错误范围，EAR证据保留完整原文并沿用原有长度预算；正常Java仍使用既有工具。每次容错记录原文件与解码文本SHA、路径和错误范围。Checkstyle首条的3,425个候选已完整CPU检查，其中37个语法异常文件的骨架／EAR容错及审计均通过，未改源码或标签。

## 执行与核验

结果根目录：[`results/ghrb_external/20261203_v1`](../results/ghrb_external/20261203_v1/)。完整选择清单、原始来源记录、协议、授权范围分别为`selection.json`、`source_revisions.json`、`protocol.json`、`execution_scope.json`。

输入预检中，Checkstyle首轮目录提示36,138 tokens加2,048输出超过IGSIL固定32,768上下文，因此在任何模型调用之前把第三个冒烟项目改为Jackson-core；完整134条及模型预算不变，修改记录保存在`smoke_selection_revision.json`。先运行预先选定的Gson、jsoup、Jackson-core各首条报告，验证真实模型调用、工具、候选、标签、指标与完成记录；三组均通过后执行全134条。RRL和IGSIL分别使用两块GPU并行，之后BLAgent使用双GPU。模型服务由控制器管理，实验支持完成记录校验和中断后续跑。

最终状态（2026-12-03 18:11，Asia/Shanghai）：三个方法全134条已执行完毕并通过独立核验。RRL123成功／11失败，IGSIL91成功／43失败，BLAgent134成功／0失败；成功样本为主指标分母，三方法共同成功的84条另列配对结果。成功样本报告已标记`is_final=true`。

运行进度见[`launch/status.json`](../results/ghrb_external/20261203_v1/launch/status.json)；三组逐例结果分别位于`rrl/`、`igsil/`、`blagent/`。全量结束后控制器自动生成各方法`independent_audit.json`及原始完整执行记录的`comparison.json`。这些底层记录沿用运行开始时的分母规则用于一致性核验；[三法对比结果](../results/ghrb_external/20261203_v1/reporting_success_only/report.md)按修订协议以各自成功数为分母。修订记录为`reporting_revision.json`，只有三组全量执行及审计完成后才标为最终结果。冒烟汇总见[`smoke/comparison.json`](../results/ghrb_external/20261203_v1/smoke/comparison.json)，仅用于证明执行正确，不作为论文性能结论。

适配相关40项自动检查全部通过，覆盖输入完整性、源码变更拒绝、上下文／失败分类、Java容错、完成记录与恢复、控制器范围和冒烟门槛。

IGSIL完整首轮提示的离线预检发现42/134超过固定32,768上下文（包含2,048输出预留）：OpenAPI Generator15、AssertJ4、Checkstyle23。这些报告仍按原输入／预算执行，若因超长失败则从该方法的指标分母中排除；42只描述首轮容量限制，不预测整个流程最终失败总数。详见`igsil_first_prompt_preflight.json`。

## 新增 Java 适配

[BM25 全量](../results/ghrb_java_adaptations/20261214_v1/bm25/summary.json)完成 134/134 条，MAP@10 为 0.208937，Top1 为 17.91%。[独立核验](../results/ghrb_java_adaptations/20261214_v1/bm25/verification.json)通过，覆盖索引归属、候选与源码身份、查询分析、排名回放及逐例指标。此处的分母与三法共同成功的 84 条不同。

| 适配 | 入口 | 复核 |
|---|---|---|
| BM25 | [运行](../scripts/experiments/run_bm25_ghrb.py) | [审计](../scripts/analysis/audit_bm25_ghrb.py) |
| GenLoc | [运行](../scripts/retrieval/run_genloc_ghrb.py) | [审计](../scripts/analysis/audit_genloc_ghrb.py) |
| Agentless | [运行](../scripts/retrieval/run_agentless_ghrb.py) | [审计](../scripts/analysis/audit_agentless_ghrb.py) |

GenLoc 使用作者 Java 版的提示、五种工具和结果解析规则，从 Java 声明构造检索块，保留无方法的文件、语法不完整的测试夹具和原始报告文本。以 Qwen3-8B BF16 和 CodeXEmbed-400M 在本地运行，初检最多 50 个候选文件，最终输出最多 10 个文件。

Agentless 将项目树、声明提取、文件提示和路径筛选适配到 Java。沿用每块 512 个词元、零重叠和检索前 100 个块的规则。文件级模型预测和检索各取前三个文件，按票数合并，平票保持第一次出现的顺序，最多 6 个文件。使用 Qwen3-8B Q4_K_M 和 Qwen3-Embedding-0.6B。服务准备步骤生成独立的 `results/agentless/setup_ghrb_20261214/server_manifest.json`。

两种方法均使用种子 42，分别先跑固定的三条冒烟报告并离线回放，再用独立目录跑全部 134 条。完整的[汇总脚本](../scripts/analysis/report_ghrb_java.py)会检查清单、逐条结果、失败记录和审计文件，分别列出各方法成功样本、六法共同成功样本、全部 134 条三种口径。

## 研究结论的适用范围

GHRB 的 16 个项目使用 Java，与 SWE 的 Python 项目形成跨项目、跨语言对照。134 条报告在项目间分布不均，结果同时按总体和项目报告。单一目标语言的结果不足以说明其他语言上的表现。

全部 134 条报告曾用于[系数研究](coefficient-generalization.md)，其中 56 条用于开发，78 条用于验证，验证结果也已查看。GHRB 因此属于已观察的迁移数据。本次 HyRER 试跑沿用 SWE 确定的方案，未根据 GHRB 的对比结果选参。报告正文来自后来采集的 GitHub 页面，可能与缺陷提交时的文本有差异。
