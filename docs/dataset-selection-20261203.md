# 已下载数据集的论文复用情况与选型建议

核查日期：2026-12-03。选型标准是缺陷定位论文的实际采用情况、与本项目文件级任务的可比性，以及本地报告和历史源码的准备程度。以下是代表性论文核查，不是完整文献计量排名；论文引用一个数据集、将同名工具作为基线，不等于实际使用该数据集。

**当前采用用户确定的设计：SWE 本地2,294条作为主实验，GHRB完整134条作为单独的跨数据集／跨语言迁移RQ。** 先运行RRL、IGSIL／CoSIL、BLAgent本地复现版，自己的C阶段和蒸馏实验确定后再补GHRB方法结果。Bench4BL保留已通过的冒烟验证，不启动9,459条全量。下文文献采用范围是选型依据，不代表所有数据集都要跑。

GHRB执行协议和状态见[GHRB外部复现实验](ghrb-external-20261203.md)。此前确定的排除范围继续有效：不补 BLAZE 方法，不补生成式多文件联合／头部排序。论文只在此用作数据采用证据。

## 本地范围与建议

| 数据集 | 本地实际范围 | 论文采用情况 | 建议与尚缺条件 |
| --- | --- | --- | --- |
| Bench4BL | 作者51项目原包已下载；已适配46项目、9,459条评价报告，源码按作者发布版本读取 | 经典IRBL基准，有复现研究及后续方法论文采用 | 当前系数研究783条；外部复现仅冒烟通过，**全量暂不跑**。若引用特定论文分数，另需对齐其筛选和测试划分 |
| SWE-bench 格式化版 | 2,294条，已有全量结果；此前作者CSV核查可一对一映射Lite的300个实例 | Lite被多篇近期文件级定位论文采用，部分论文也用Verified | **主实验采用本地2,294条**；与论文分数直接比较时才另行对齐官方Lite300输入。Verified 500作为有明确对比需要时的补充 |
| Ye六项目派生版 | 22,709条；全部缺少修复前SHA，修复后SHA非空；没有随包源码 | 传统IRBL中反复采用的六项目数据族 | **优先准备的第三套基准**；核查修复提交、父提交及项目仓库，再冻结评价划分 |
| BugLocator四项目 | 3,479条报告XML齐全；仅SWT 3.1的98条配齐源码 | BugLocator、BLUiR及其他经典方法采用完整集或明确子集 | 适合经典对照，但四项目正式评测需补其他源码；SWT98与Bench4BL旧项目重叠 |
| LCA bug localization | 人工核验test共150条，Java/Python/Kotlin各50；所需源码已准备 | 原始基准外，RRL及后续代码检索研究采用 | **适合多语言补充**；150条就是完整人工核验测试集，不是需要扩成训练集的小试 |
| GHRB | 当前134个有效缺陷，源码及已有全量结果齐全 | GenLoc采用131条；FlexFL采用子集做方法级定位 | **作为第二数据集的独立迁移RQ，先补三个外部复现版全134条**；引用他人分数前核对134与131的实例差异 |
| BeetleBox | train 10,191；本地清洗test 8,955；已评测500条 | 原始论文及后续研究采用，但部分使用单项目或跨项目子集 | **降低全量扩跑优先级**；保留已有结果。若作为正式主表，先冻结候选、标签和去重协议 |

“完整数据集”在正式评价中首先指**完整的预定测试集**：Lite300、Verified500、LCA150均可能是完整标准测试集，不因为不足上千条就需要混入其他划分。本项目历史自选SWE500则不是Verified500。Ye目录名`train`也不能代替文献中的训练／测试协议。

## 传统IRBL基准的采用证据

| 数据族 | 代表性原始来源／后续论文 | 实际采用范围 |
| --- | --- | --- |
| Bench4BL | [Bench4BL，ISSTA 2018](https://darkrsw.github.io/papers/ISSTA2018.pdf)、[作者发布库](https://github.com/exatoa/Bench4BL) | 原始51项目、10,017条，复现六种IRBL方法；一篇论文中的六种方法不算六篇独立采用论文 |
| Bench4BL | [An Extensive Study on Smell-Aware Bug Localization，JSS 2021](https://arxiv.org/abs/2104.10953) | 在Bench4BL上扩展气味信息与缺陷定位研究 |
| Bench4BL | [BRaIn，ICPC 2025](https://arxiv.org/abs/2501.10542) | 筛选为42系统、4,683条，并按时间分成3,727训练／956测试；不能把本地9,459条与其956条分数直接比较 |
| Ye | [Learning to Rank Relevant Files for Bug Reports Using Domain Knowledge，FSE 2014；作者数据说明](https://openscience.us/repo/issues/bugfiles.html) | AspectJ、Birt、Eclipse Platform UI、JDT、SWT、Tomcat；依据修复提交的第一父提交取得修复前代码 |
| Ye | [Tracking Buggy Files，TSE 2022；作者复现库](https://github.com/mfejzer/tracking_buggy_files) | 明确要求下载Ye六项目原始数据并提供复现路线 |
| BugLocator | [BugLocator，ICSE 2012](https://soarsmu.github.io/papers/research/Zhou2012WhereShouldTheBugsBeFixed.pdf) | Eclipse3,075、AspectJ286、SWT98、ZXing20，合计3,479 |
| BugLocator | [BLUiR，ASE 2013](https://mattlease.com/papers/saha-ase13.pdf) | 明确复用BugLocator同一四项目数据 |
| BugLocator | [Compositional Vector Space Models，ICSME 2014](https://who.paris.inria.fr/Julia.Lawall/wang_icsme.pdf) | 使用Eclipse、AspectJ、SWT三项目3,459条，排除仅20条的ZXing |

另有2026年预印本[Noisy Issues, Noisy Results](https://arxiv.org/html/2611.05314v1)明确将Zhou／BugLocator、Ye、Bench4BL归为广泛使用的数据集，将GHRB、BeetleBox归为较新数据集。这支持成熟度上的区分；不据此宣称精确使用篇数或排名。该文对五套数据做噪声审计，方法效果比较主要在Ye上，不能算作在每套数据上都新增了一次定位方法评测。

### Ye与BugLocator的本地限制

Ye本地各项目数量为AspectJ593、Birt4,168、Eclipse Platform UI6,488、JDT6,259、SWT4,147、Tomcat1,054。22,709条的`before_fix_sha`全部为空；4,873条`body`为空但`title`非空。需先核查`after_fix_sha`是否确为对应修复提交及其父提交语义，不能未经核验直接补写SHA；不能直接删空正文，也不能照搬SWE的body-only查询规则。数据来源和版本见[本地数据说明](datasets.md)。

BugLocator本地四份XML不等于四项目源码齐全。[原包说明](../datasets/BugLocator/README.txt)确认只有SWT 3.1源码已准备。它采用固定发布版本，与Ye逐缺陷修复前版本协议不同；单独SWT98只能称为SWT子集结果。

## SWE-bench应采用哪个协议

| 文件级定位论文 | 实际评价范围 | 不能忽略的差异 |
| --- | --- | --- |
| [BLAgent，TOSEM接受版v2](https://arxiv.org/html/2605.17965v2) | Lite300 | 文中另一个同模型LocAgent对照仅182条，不能把该列当作300条 |
| [LocAgent，ACL 2025](https://aclanthology.org/2025.acl-long.426.pdf) | 从Lite300筛至274条，剔除没有既有函数修改的实例 | Acc@k要求全部相关位置在前k内，与任一相关文件命中的Hit@k不同 |
| [IGSIL／CoSIL，v3](https://arxiv.org/html/2503.22424v3) | Lite300＋Verified500，均报告文件级指标 | 文件级和函数级结果分开，不能用摘要中的函数级命中率作文件级成绩 |
| [GenLoc，v3](https://arxiv.org/html/2508.00253v3) | Lite300，含文件级Accuracy、MAP@10、MRR@10 | 仍须对齐查询、候选和标签规则 |
| [RRL，BoatSE 2026](https://arxiv.org/html/2512.07022v1) | Lite300＋LCA150 | 文中SWE按每例1文件统计且排除测试文件，不等于本项目的全部patch文件标签协议 |

[官方Lite说明](https://www.swebench.com/lite.html)定义了300条子集。因此，若希望与近期文件级定位论文建立共同评价范围，优先对齐Lite有直接依据；Verified可按所选对照论文再加入，两者存在重叠，不能视为800条独立样本。

本地已有[Lite映射核查](genloc-pilot.md)：以RRL作者CSV为参照，实例身份、base commit及patch文件集合均为300／300匹配，源码也已存在。但报告正文只有39条逐字一致，规范化后299条一致；且此检查尚待独立对照官方冻结数据。不能直接把2,294条结果改名为官方Lite结果。正式对齐需冻结官方实例、原始`problem_statement`、`base_commit`和`patch`标签，统一候选范围；报告文本不同的查询生成、报告向量及重排结果应按官方输入重新计算，兼容的源码和代码向量可复用。

## 较新补充基准的用途

- **LCA**：[原始论文](https://arxiv.org/abs/2406.11612)、[RRL正式论文](https://doi.org/10.1145/3786161.3788460)及[Retrieval-Oriented Code Representations](https://arxiv.org/abs/2607.11046)提供实际采用证据。价值在于人工核验和Java／Python／Kotlin覆盖。完整范围是150条test，原始train/dev不能合并成新的独立评价集；本地准备见[LCA说明](lca.md)。
- **GHRB**：[原始数据论文](https://arxiv.org/abs/2310.13229)初版76条，[当前官方库](https://github.com/coinse/GHRB)为134有效缺陷，[GenLoc](https://arxiv.org/html/2508.00253v3)采用131条。[FlexFL作者库](https://github.com/ZJU-CTAG/FlexFL)另有方法级子集实验，不能直接作为文件级同条件比较。已有本项目全量结果见[多数据集结果](multidata-coefficient-results-20261125.md)。
- **BeetleBox**：并非只有原始研究使用；[C2C](https://arxiv.org/html/2609.38402v1)采用Elasticsearch326条，[Cross-Project Bug Localization](https://arxiv.org/html/2610.17578v1)采用Ansible、LocalStack等项目进行迁移研究。这些不同子集不证明统一的8,955条测试协议已广泛复用。本地500条诊断已发现候选类型覆盖问题及少量标签关联疑点，详见[诊断记录](beetlebox-diagnosis-20261201.md)。优先级下调依据是本次选型目标与协议准备成本，不是已有方法分数高低。

## 对待补实验清单的影响

1. 先补Bench4BL冻结方法的完整评价；同时准备SWE官方Lite协议，保留已完成的2,294条实验和相应消融。
2. 若增加传统IRBL正式基准，优先准备Ye完整报告—修复提交—修复前源码映射，并按目标对照论文确定测试划分。不会默认把22,709条全当测试。
3. 若重点验证多语言迁移，补LCA150条的同一冻结方法；GHRB134条已有结果继续保留。
4. BeetleBox由原先全量缺口中的重点项降为备选；BugLocator不只凭SWT98就新增“四项目全量实验”。

以上是建议优先级，具体规模缺口仍可查[实验总览](experiment-overview.md)。无需因为数据已下载，就把每套数据、训练划分和探索性子集全部补跑。
