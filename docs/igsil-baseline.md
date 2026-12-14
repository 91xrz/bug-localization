# IGSIL / CoSIL 文件级实验

更新：2026-11-16。接入 ASE 2025 *Issue Localization via LLM-Driven Iterative Code Graph Searching* 的作者文件级流程。会议页面使用 IGSIL，作者仓库和预印本使用 CoSIL；这两个名称指同一项工作。论文和资源见 [ASE 会议页面](https://conf.researchr.org/details/ase-2025/ase-2025-papers/110/Issue-Localization-via-LLM-Driven-Iterative-Code-Graph-Searching)、[作者仓库](https://github.com/ZhonghaoJiang/CoSIL)及 [预印本 v3](https://arxiv.org/html/2503.22424v3)。

## 当前实现及其边界

固定作者仓库 commit `0568e423735b399d5b089996961fea9ae142e4c7`，调用其 `CoSIL.file_localize_with_g`：依据缺陷正文和项目文件结构生成候选，再收集候选文件的 import 信息，按作者提示进行图上下文反思与文件排序。源码快照来自现有修复前 SHA，目录结构和 Python 文件由作者 `parse_python_file` 解析，避免作者脚本对工作区执行 git checkout 或联网克隆。模型请求适配到本机 OpenAI 兼容服务，保留作者提示词、顺序和文件定位阶段；每次请求及回复单独记录。

**这是作者文件级定位阶段，不是完整的文件＋函数级 IGSIL 流程。** 作者程序默认从文件级输出再进入函数级定位；当前项目目标是文件级排名，因此不运行函数级搜索，也不将文件级结果称为完整端到端复现。不得把此路线与论文函数级结果直接比较。

| 项目 | 本实验设置及与作者差别 |
| --- | --- |
| 模型 | 本地 Qwen2.5-Coder-7B-Instruct，Q4_K_M GGUF；作者论文也有 7B 实验，但原文描述 vLLM 本地部署，当前量化及 llama.cpp 后端不同 |
| 推理资源 | 物理 GPU 1，`CUDA_VISIBLE_DEVICES=1`，服务监听 `127.0.0.1:8098`；32,768 上下文，每次输出最多 2,048 token，seed 42；超过上下文或输出截断记失败 |
| 样本 | 默认 Requests 的 3 条功能检查；500 条固定清单与项目现有对照相同，SWE 格式化版仅 body，使用修复前 SHA |
| 候选文件 | 共用项目 `.py` 候选与排除规则，保留测试文件；作者 `CoSIL_localize_file.py` 会额外过滤测试文件，本实验为统一候选而未应用该过滤 |
| 输出 | 作者文件级提示要求按相关性输出前 5 个文件；保留实际输出顺序，去重、验证路径且最多 5 项，不补造至 10 项。MAP@10、MRR@10、Top-10 对该方法基于最多 5 项；Top-10 必然等于 Top-5，不能将它理解为已经检索了 10 个文件 |
| 失败 | 只在合法路径、非空排名和模型正常完成时标成功；格式错误、截断、超上下文或服务错误均保存原因并按 0 计入主分母 |
| 许可证 | 作者仓库源码公开，但本轮未发现明确 LICENSE；不能将其标记成许可已核实的完全开源实现。模型和依赖许可单独核查 |

当前模型每次请求的输入、输出、token 用量及耗时保存在 `call_*.json`；`author.log` 保存作者阶段记录，`result.json` 保存正文、候选文件哈希、标签、原始顺序和指标。标签只在模型定位完成后用于评价，不传入提示或筛选候选。原始测试文件也保持在共同候选中，不依据答案修改范围。

## 功能检查

Requests 三条：#1142、#1327、#1339，**3/3 成功**，每条生成 5 个合法有序文件；见 `results/igsil/requests3-smoke-20261116/`。随后使用固定 500 条清单的前 3 条：Astropy #12880、#13398、#13404，**3/3 成功**，输出分别为 5、2、4 个文件；逐条核对与项目既有 L0 的原报告、共同候选文件及标签一致。见 `results/igsil/crossproject3-smoke-20261116/`。这些功能检查不能作为正式性能结论。

## 500 条运行

2026-11-16 已完成 500 条，成功 498 条、失败 2 条；tmux 为 `irbl-igsil-500`，模型服务为 `irbl-igsil-server`。清单哈希与 RRL、项目方法相同：`0eb6d67e8c56c1207ad7419e9b5b9e1b9f53f1a839a2df5c0fc7d285e903d2e8`。结果保存在 `results/igsil/crossproject500-20261116/`，日志为 `results/igsil/logs/crossproject500.log`。

2026-12-14使用 `scripts/analysis/compare_igsil500.py` 重算保留的方法对比：核查清单、报告、候选、标签与排名，生成 `results/igsil/crossproject500-comparison-20261214/comparison.json`，并给出对 RRL 和 C3 的配对 AP 胜平负。原始历史对比见[归档说明](blaze-archive.md)。500 条中有两条失败，主指标仍以 500 为分母；498 条成功报告的正文、候选清单、标签与项目原对照逐条一致。

### 已完成结果

IGSIL 最多输出 5 个文件，因此以下统一按前 5 个文件比较；AP@5 的分母是该报告全部真实修复文件数，失败报告按 0 计入，共 500 条。结果及逐条核查由 `scripts/analysis/compare_igsil_top5.py` 生成，见 `results/igsil/crossproject500-top5-comparison-20261214/comparison.json`。

| 方法 | 成功／总数 | MAP@5 | MRR@5 | Top-1 | Top-5 | MeanRecall@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 项目 C3 | 499/500 | 0.630226 | 0.710067 | 59.0% | 88.0% | 0.784879 |
| RRL 7B 适配 | 455/500 | 0.549136 | 0.621200 | 56.6% | 69.6% | 0.615403 |
| IGSIL 文件级 7B 适配 | 498/500 | 0.508605 | 0.587333 | 51.0% | 71.6% | 0.618344 |

按逐报告 AP@5，IGSIL 对 C3 为 114 胜、189 平、197 负；对 RRL 为 114 胜、240 平、146 负。三种方法均成功的 455 条中，C3、RRL、IGSIL 的 MAP@5 分别为 0.634904、0.603446、0.508938；这只是诊断子集，不代替完整 500 条的主结果。

此前使用的 @10 指标如下：

| 方法 | 成功／总数 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 | MeanRecall@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 项目原报告语义 S0 | 500/500 | 0.497061 | 0.547949 | 37.2% | 78.2% | 86.4% | 0.781496 |
| IGSIL 文件级 7B 适配 | 498/500 | 0.508605 | 0.587333 | 51.0% | 71.6% | 71.6% | 0.618344 |
| RRL 7B 适配 | 455/500 | 0.558219 | 0.626476 | 56.6% | 69.6% | 73.6% | 0.660983 |
| 项目原报告＋重排 A | 500/500 | 0.634115 | 0.702862 | 58.0% | 86.6% | 91.4% | 0.842519 |
| 项目 C3 | 499/500 | 0.646211 | 0.716477 | 59.0% | 88.0% | 92.6% | 0.852094 |

IGSIL 的 Top-10 必然等于 Top-5，因为它最多输出 5 项。C3 相对 IGSIL 的 MAP@10 高 0.137606、Top-1 高 8.0 个百分点、Top-5 高 16.4 个百分点；以逐报告 AP 统计，**IGSIL 对 C3 为 111 胜、174 平、215 负**（失败均按 0）。IGSIL 对 RRL 为 112 胜、227 平、161 负。RRL 有 45 条失败，IGSIL 有 2 条失败。双方都成功的 455 条中，IGSIL 和 RRL MAP@10 分别为 0.508938、0.613428；该子集不代替完整分母主结果。

新增 320 条中，IGSIL MAP@10 为 0.519078，C3 为 0.653455，RRL 为 0.586722；这 320 条也属于开发分析清单，不能称为独立盲测。按项目 MAP，C3 在 9 个项目均高于 IGSIL；IGSIL 在 pytest、Sphinx 高于 RRL，其余 7 个项目低于 RRL。这些仅是本批点估计，没有做显著性检验。

2 条失败为 Pylint #7080 和 Sphinx #10353：模型没有返回属于对应仓库候选集合的有效排名，原始请求、回复和失败记录分别位于对应 `cases/0351/`、`cases/0433/`。不能简单将它们标记为成功或删除。498 条成功中实际输出的文件数量分别为 5 项 377 条、4 项 81 条、3 项 25 条、2 项 10 条、1 项 5 条。

本次 500 条已用于方法开发，并非独立盲测。GPU 服务和批次运行时可能与正在进行的其他任务共享 GPU 1；资源与总耗时需要单独记录，不能直接与其他模型的时间比较。

```bash
tmux attach -t irbl-igsil-500
tail -f results/igsil/logs/crossproject500.log
```

复算 `compare_igsil500.py` 前先按[RRL比较说明](external-comparison-500.md#产物与复算)生成 `results/external_comparison/rrl_project500/comparison.json`；也可用 `--baseline` 指定另一个已核验的比较文件。

入口：`scripts/retrieval/run_igsil.py`；配置：`configs/retrieval/igsil.json`。当前环境在 `.runtime/igsil-deps/` 安装 `libcst==1.8.6`，并复用 `.runtime/rrl-deps/` 的 `tiktoken`、`anthropic` 等依赖；模型服务复用之前构建的 CUDA llama.cpp 和已校验的 Qwen 7B GGUF。依赖及模型准备不修改原有项目虚拟环境。代码使用公开仓库接口，不把本地适配称为作者原始运行环境。
