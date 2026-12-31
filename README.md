# BLRanker

BLRanker 是单路缺陷定位的公开代码包。仓库只保留从 SWE 数据准备到检索、训练、推理和评测的核心流程。数据、模型、适配器、缓存和运行输出都在运行时准备。

公开结构参考了 [Agentless](https://github.com/OpenAutoCoder/Agentless)、[LocAgent](https://github.com/gersteinlab/LocAgent)、[BLAgent](https://github.com/afifaniks/BLAgent) 和 [GenLoc](https://github.com/seal-hub/Towards-Explorative-IRBL) 的公开代码组织方式。

## Method

当前配置使用 S3 AST 分块、Qwen3-Embedding-0.6B、本地精确余弦检索、Qwen3-Reranker-0.6B 和 E5 Q/V LoRA 训练。最终调序只作用于 Max 排名前十的文件。

融合分数为

```text
0.70 * Max + 0.30 * Joint + 1.5 * retrieval_prior
```

训练使用 Qwen3-Reranker-4B 作为教师模型，默认训练三轮。当前分支只包含这一套配置。

## Installation

需要 Python 3.12。PyTorch 请根据本机 CUDA 版本安装合适的官方构建，然后安装本包。

```bash
python -m pip install -e .
```

模型默认从本地目录加载，目录位置由 `configs/blranker.yaml` 指定。模型下载地址如下。

- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
- [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B)

## Dataset

默认数据源是与当前单路实验字段一致的 [Partha117/swe_bench_formatted](https://huggingface.co/datasets/Partha117/swe_bench_formatted)。上游数据集是 [SWE-bench](https://huggingface.co/datasets/princeton-nlp/SWE-bench)。

准备命令会下载 SWE 元数据，并在运行目录中生成 600 条训练、400 条验证和 1,294 条测试记录。划分使用固定种子和仓库分层规则。随后运行 `retrieve` 时，程序根据每条记录的 `before_fix_sha` 从 GitHub codeload 下载源码快照。

```bash
blranker prepare
```

默认运行目录为 `.runtime/blranker`。可以用 `--runtime` 或配置文件中的 `data.runtime_root` 修改位置。

## Complete workflow

先准备数据，再构建三个划分的单路检索输入。源码快照会由 `retrieve` 在需要时下载。

```bash
blranker prepare
blranker retrieve --split train
blranker retrieve --split validation
blranker retrieve --split test
```

训练监督和 E5 适配器。

```bash
blranker train
```

训练结果写入 `.runtime/blranker/training/adapter`。公开分支不附带预训练适配器，第三轮适配器由上述命令生成。

使用第三轮适配器完成测试集推理和评测。

```bash
blranker infer --split test \
  --adapter .runtime/blranker/training/adapter/epoch3
blranker evaluate --split test \
  --predictions .runtime/blranker/predictions/test.json
```

基座模型对照可以直接运行。

```bash
blranker infer --split test --base
```

推理输出和评测 JSON 都保存在运行目录中，不会写入公开代码文件。

## Runtime inputs and outputs

`prepare` 生成运行时数据清单。`retrieve` 生成单路候选和代码证据。`train` 生成监督记录、训练协议和 Q/V LoRA 适配器。`infer` 生成每条报告的文件排名。`evaluate` 计算 MAP@10、MRR@10、Top1、Top5、Top10 和 Recall@10。

评测使用划分内全部报告作为分母，失败记录计为零分。源代码目录、模型目录、缓存、适配器、结果和日志都属于运行时内容。

现有论文实验使用的冻结划分清单没有放入公开分支。公开包会按配置重新生成确定性划分，因此完整流程和默认方法保持一致，运行结果可能与历史论文表格存在差异。

## Citation

使用本代码包时，请同时引用 BLRanker 单路实验论文和 SWE-bench 数据集论文。

## License

详见 [LICENSE](LICENSE)。
