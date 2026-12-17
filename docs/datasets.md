# 论文实验数据与标签

主实验使用 SWE-bench 格式化版。其余数据用于跨项目与跨语言对照、标签诊断或小样本验证。数据集和模型需另行准备。下表中的样本数对应[实验使用的版本](#实验数据版本)，每项结果的评价范围见[评测协议](evaluation.md)。

## 数据集与用途

| 数据集 | 规模 | 实验用途与限制 |
|---|---|---|
| SWE-bench formatted | 2,294 条，12 个 Python 项目 | [主实验](experiment-overview.md)、消融与外部对比。与官方 Lite 300、Verified 500 的实例范围不同 |
| GHRB | 134 条，16 个 Java 项目 | [跨语言迁移](ghrb-external-20261203.md)。数据曾用于系数选择和验证 |
| BeetleBox | 清洗后测试集 8,955 条 | [固定 500 条诊断](dataset-diagnostics.md)分析配置、模板等文件的覆盖及 issue 与 PR 的关联 |
| Bench4BL | 51 个包中适配 46 个项目，共 9,459 条 | 按作者发布版本取源码。外部方法各完成[三例验证](external-baselines.md#bench4bl-冒烟验证) |
| LCA | 人工核验测试集 150 条，Java、Python、Kotlin 各 50 条 | 按 PR 的 base SHA 构建快照。原 train、dev 有重叠 |
| Ye / BugLocator | Ye 派生版 22,709 条，BugLocator 四个项目 3,479 条 | Ye 缺修复前 SHA，划分也有差异。BugLocator 仅配齐 SWT 源码 |

## SWE 主实验

[格式化数据](https://huggingface.co/datasets/Partha117/swe_bench_formatted)的 `test` 目录包含全部 2,294 条报告。[固定划分](../configs/experiments/swe_protocol_v1.json)按原始报告身份分出训练 600 条、开发 400 条和测试 1,294 条。清单导出及组内序号与原始行号的对应关系见[划分复核](evaluation.md#获取清单与复核)。

- 查询取 `body`，其中已含原始问题标题。单独的 `title` 可能来自修复 PR，不拼入查询。
- 检索和重排使用 `before_fix_sha` 对应的修复前源码。功能假设只由报告生成。
- 修复文件标签来自 `updated_files`，用 `ast.literal_eval` 解析列表字符串。候选中缺失的标签仍计入评价分母。

## 本地存储格式

下列三份数据按 Hugging Face `save_to_disk` 格式保存在仓库根目录下。其他数据的准备方式见各自小节。

```text
datasets/
├── BeetleBox/
│   ├── dataset_dict.json
│   ├── train/
│   └── test/
├── swe_bench_formatted/
│   ├── dataset_dict.json
│   └── test/
└── ye/
    ├── dataset_dict.json
    └── train/
```

划分目录保留 `data-*.arrow`、`dataset_info.json` 和 `state.json`。只有 Parquet 文件时，需要先转换为上述本地格式。

## Bench4BL 作者原始包

原始文件另存于 `datasets/Bench4BL/`，不属于上述已接入的 HF 数据集。官方来源为 [exatoa/Bench4BL](https://github.com/exatoa/Bench4BL)，按作者脚本列出的51个项目包获取；`_archives/` 保留TAR，`data/<组>/<项目>/` 保存解压内容，`metadata/` 保存作者说明、下载清单及日志。实际完成状态与逐包SHA256以根目录的 `download_status.json` 为准。

**适配后的数据已另存为 `datasets/bench4bl_formatted/`**：46个现代项目、9,459份评价报告、690份发布版本注册信息，可用于当前BM25、Java AST和模块2。

[下载脚本](../scripts/datasets/download_bench4bl.py)保存原始包，[转换脚本](../scripts/datasets/prepare_bench4bl.py)将报告与发布版本注册到独立目录。源码在运行时从对应版本 Git 对象读取，检索配置见 [Java 路线](../configs/retrieval/bench4bl/)。

### 发布版本、候选与标签

- `Previous` 的5个旧项目（共558份报告）尚未自动转换：缺少相同格式的 `bugs.txt`，部分版本和已有源码目录不一致。例如PDE元数据写4.5，但源码目录是PDE_4_4；不能自行猜测映射。它们继续保存在原始目录中。
- `test` 表示评价语料，没有人为制造训练/测试划分。

**此处使用作者发布版本分组，不是逐缺陷修复前提交。** 从 `versions.txt` 解析精确tag，从 `bugs.txt` 读取作者报告分组，再在本地Git对象库中解析提交。为兼容现有入口，`before_fix_sha` 暂存该发布提交；真正含义同时写入 `source_revision`、`source_revision_role`、`snapshot_protocol` 及结果 `source_provenance`，不得把它解释成SWE-bench式修复前SHA。

标题与正文来自作者 `bugrepo/repository.xml`，按XML语义保留，不使用补丁、fixdate或标签作为查询。默认使用标题和正文；未合并重复报告的描述。只使用作者 `bugs.txt` 的 `all` 清单，不额外纳入XML中未被作者选用的报告，也不重新筛选“容易”样本。

将作者的 `org.example.Type.java` 映射到对应版本中唯一的路径后缀，如 `src/main/java/org/example/Type.java`；已是相对路径时先做精确匹配。保留测试文件，候选不按标签筛选。不存在或有多个候选时，不猜测、更不删除报告；用独立缺失标记保留该gold，并在 `label_mapping_json` 保存原名、原因与所有歧义候选。它不会参与检索，只会按现有缺失gold规则计入指标分母。

全量转换的38,217个标签中，31,196个唯一映射成功，6,969个在指定发布版本中未找到，52个有歧义；1,794份报告至少有一个未解决标签，其中621份全部标签未解决。结果必须同时查看覆盖率，不能忽略这些记录，也不能直接与采用其他过滤/重命名规则的论文数字比较。原始标签始终另存，后续若研究重命名映射，应产生新数据版本。

使用 [prepare_bench4bl.py](../scripts/datasets/prepare_bench4bl.py) 读取作者本地 Git 对象，原包迁移时按转换注册文件调整根路径。参见[检索配置](../configs/retrieval/bench4bl/)、[783 条参数实验](coefficient-generalization.md)和[外部方法冒烟验证](external-baselines.md#bench4bl-冒烟验证)。

## LCA

Long Code Arena 实验使用 **150 条人工核验测试报告**，Java、Python、Kotlin 各 50 条。原始数据来自 [JetBrains Research](https://huggingface.co/datasets/JetBrains-Research/lca-bug-localization)，论文为 [Long Code Arena (2024)](https://arxiv.org/abs/2406.11612)。固定 HF 修订为 `f2bb26a1c3320ccc1d7b02d2630077ff327a80f6`。

运行 `python scripts/datasets/prepare_lca.py` 可准备数据。它只读取本地压缩包和 Git 对象，不联网、不 checkout、不执行仓库中的程序。ZIP 路径经过校验；归档工作区中的符号链接保存为普通文本，**实验不读取这个工作区**。源码由 Git 对象按精确 `base_sha` 提取，跳过符号链接与子模块，逐 blob 校验 Git SHA1，并保存源码 SHA256 清单。已有缓存被修改时拒绝复用。

`before_fix_sha` 对应作者的 PR `base_sha`，不能替换为 `head_sha`、仓库 HEAD 或标签版本。查询只由原始 issue 标题和正文构成，不使用 diff、补丁或修复 PR 标题。标签保留原始 `changed_files`，仅去除重复项；即便某个标签不在修复前版本或候选文件中，也保留在评价分母中。

兼容字段 `issue_id` 使用 **LCA 原始行 ID**，不等于 GitHub issue 编号。原始 `issue_url`、`pull_url`、`text_id` 另行保留，避免同一 issue 对应多个 PR 时被错误去重。

仅转换测试划分。原始训练／开发数据保留在原目录；作者发布包未覆盖其中所有项目，不能当作源码齐全的数据集。`dev` 包含 `train` 与 `test`，不得混合后当作独立样本。测试集来源不同也不保证与 BeetleBox 等数据无交叉，跨数据集训练前应按仓库、issue 和提交去重。

默认 Python 候选为 `.py/.pyi`；Java 和 Kotlin 配置使用 `.java/.kt/.kts`，保留混合项目中的两种语言。标准的候选大小、二进制、排除目录规则仍然适用。Kotlin AST 使用 `tree-sitter-kotlin==1.1.0`；不需要下载额外模型。

使用 [audit_lca.py](../scripts/datasets/audit_lca.py) 核验全部 150 份快照及标签覆盖。分语言配置在 [configs/retrieval/lca](../configs/retrieval/lca/)。历史 C3 使用其中 Python 的 47 条固定留出，不能外推至全部 150 条。

## GHRB 来源与准备

[GHRB官方仓库](https://github.com/coinse/GHRB)固定提交为`49729ca84ef96a5921eab9f189afc3cad7c82128`。按`verified_bug/*.json`有效清单导出134条缺陷、16个Java项目；废弃的`checkstyle_checkstyle-10857`不计入，未采用陈旧派生表中的135条。浅克隆保留该版本全部文件，不代表完整Git历史；`ghrb_formatted/test`中的`test`仅为评价语料目录名，不构成预先划定的训练／测试集。

| 本地位置 | 内容 |
| --- | --- |
| `datasets/GHRB/` | 原始元数据、生产／测试补丁和工具；347个普通跟踪文件生成SHA256清单 |
| `datasets/GHRB_acquisition/` | 133份不同issue的原始页面、提取正文、来源和下载校验、转换审计、`compatibility_check.json` |
| `datasets/ghrb_formatted/` | 转换为 Hugging Face 格式的 134 条记录 |
| `repos/` | 未施加补丁的修复前源码快照；当前134条对应129个快照 |

官方仓库未包含其元数据引用的`bug_report_all/`正文或完整项目源码，单独clone不等于准备完成。采集仅提取元数据指定GitHub issue的原始标题和Markdown正文，保存页面SHA256；`body`已包含标题，查询只读`body`，不加入评论、PR描述、提交消息、测试信息或补丁。正文为下载时版本，未自动恢复到修复前编辑历史；部分issue创建于2021年9月之前，不能据收集日期推断模型未见过。

- **标签：** 生产补丁的修改前路径，共622个文件实例（619 Java、3 XML），不混入测试补丁。保留70个修复中新建文件及`added_file`标记，它们来自OpenAPI Generator #20887和Nacos #10755，在修复前源码不可召回；仅Java候选也不能覆盖3个XML标签。OpenAPI的一条补丁含331个标签，不据补丁大小删样本或按模型结果缩小AP分母。
- **身份和去重：** 134条对应133份issue；`sslcontext-kickstart-197`与`-217`共用issue 196，仍是两条缺陷。为避免通用选择器按`(repo_name, issue_id)`误删，适配`issue_id`为GHRB缺陷键，真实编号另存`original_issue_number`。划分数据时须把相同issue及相同／近重复正文分在同一侧。
- **报告和源码仓库：** `jackson-core-923`和`jackson-databind-3418`的issue属于其他仓库，查询按元数据issue URL，源码按PR仓库获取，不能强求相同。更名／迁移按已核验别名表处理；issue重定向不自动证明源码仓库映射，快照身份和SHA检查不能放宽。
- **修复前源码：** 使用原始`buggy_commit`，不施加生产或测试补丁。作者CLI默认buggy检出还会施加新增测试补丁，本实验跳过这一步，避免引入修复过程中新增的信息；需要运行测试时另建隔离目录。

准备与CPU输入检查入口：

```bash
.venv/bin/python scripts/datasets/prepare_ghrb.py
.venv/bin/python scripts/datasets/check_ghrb_compatibility.py
```

准备脚本拒绝覆盖已有输出，复跑指定新的`--output`目录；正文缓存经校验复用，失败不得导出悄悄缩小的集合。基础检索配置为`configs/retrieval/ghrb/bm25.json`及`vector.json`，默认Gson一条，用于功能检查，不是完整A+B+C实验配置。

旧兼容性报告“完整AB/C不能直接切换”仅描述2026-11-24首次下载时状态：当时只完成Gson217个Java文件、1,655块的CPU检查，未运行模型，也未下载全量源码。后续多语言结构、独立入口和源码适配已经推进；当前129个快照、外部复现执行与**仅成功样本的最新计分规则**以[GHRB外部实验](ghrb-external-20261203.md)为准。历史系数实验的冻结划分和全分母结果仍按[原结果协议](coefficient-generalization.md)解释，不追溯改分。

## 实验数据版本

| 数据集 | 划分 | 记录数 | 原始下载元数据中的 HF 修订 |
| --- | --- | ---: | --- |
| BeetleBox | train | 10,191 | `ba0088aad87bd53632cb7d92c00a086551f908ea` |
| BeetleBox，清洗后 | test | 8,955 | 原始输入同上，执行下述清洗 |
| SWE-bench 格式化版 | test | 2,294 | `dffcc648c8b2fda4b0056fa67f841e8aaabb0a92` |
| Ye 派生版，内部名 `apache_bugs` | train | 22,709 | `b40a330ed5d54bbd0329878674ec2e892ab7c694` |
| Bench4BL，本地作者发布版本适配 | test（评价语料） | 9,459 | 本地51包中的46个现代项目；精确tag/SHA与文件映射见转换审计 |
| GHRB，本地报告补全适配 | test（评价语料） | 134 | 官方Git提交`49729ca84ef96a5921eab9f189afc3cad7c82128`；正文采集版本见下载审计 |

复算已报告的结果时，按表中修订获取数据，并核对对应实验的报告清单。

## 来源

- [BeetleBox](https://huggingface.co/datasets/bug-localization/BeetleBox)
- [BLAZE 格式化的 SWE-bench](https://huggingface.co/datasets/Partha117/swe_bench_formatted)
- [SWE-bench 官方原始数据](https://huggingface.co/datasets/SWE-bench/SWE-bench)：字段与格式化版不同。
- [BLAZE 作者发布包](https://zenodo.org/records/15122980)：[作者 readme](https://zenodo.org/records/15122980/files/readme.md?download=1) 将 Ye 数据标为 `Dataset.zip/apache_bugs`；本地目录为 `datasets/ye`。
- [Ye 原始 bugfiles 发布说明](https://openscience.us/repo/issues/bugfiles.html)：包含 AspectJ、Birt、Eclipse Platform UI、JDT、SWT 和 Tomcat。

## BeetleBox 清洗

原始本地测试集为 10,445 条。仅按全部字段完全相同去重，保留第一次出现及其原始顺序，删除 1,490 条重复记录；将保留记录中 7 个 `body=null` 改为空字符串。最终为 8,955 条。

字段类型、文件标签和提交 SHA 保留。不按空正文删除样本，不过滤测试、文档等修改文件；训练数据未进行去重或正文填充。评测时需说明使用这一清洗版，避免将结果直接当作原始测试集上的结果。

## 已知限制

- BeetleBox 数据卡文字与当前 HF 划分规模不一致。
- Ye 的 `before_fix_sha`、`issue_url`、`pull_url` 全部为空，部分 `body` 为空。需先核实修复前提交，再构建快照。
- Ye 的 22,709 条记录保存为 `train`，与 BLAZE 论文报告的 16,314 条测试数据存在差异，筛选规则尚待核实。存储划分名称不等于实际实验用途。

## 数据验证

以下检查需要同时准备 BeetleBox、SWE-bench 格式化版和 Ye。仅复算 SWE 开发集均值时可直接使用[仓库内的逐例得分](paper-materials.md#复算开发集结果)。

```bash
.venv/bin/python -B scripts/environment/verify_environment.py --check-data
```

Windows PowerShell 使用相应的虚拟环境路径。

```powershell
.\.venv\Scripts\python.exe -B scripts\environment\verify_environment.py --check-data
```

脚本检查划分、样本数、首条样本标签和 BeetleBox 测试集正文空值，将检查结果写入 `results/environment/verification.json`。仅检查环境时省略 `--check-data`。
