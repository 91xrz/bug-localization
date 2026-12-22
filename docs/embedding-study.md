# 复现嵌入模型与测试文件对照

[六组结果](../results/embedding/README.md)采用 `experiment/blranker-single-retrieval` 在提交 `5de00f5` 的单路 S3 检索。对照实验单独保存于 `codex/embedding-test-files`。训练、开发与重排流程均保持原样。

## 从排名复核结果

在分支根目录用 Python 3.12、NumPy 2.5.4 和 PyYAML 6.0.3 执行下列命令。此步无需模型、数据盘、GPU 或网络。

```bash
PYTHONPATH=src python -m hyrer.embedding_study.evaluate --check
```

程序从 [SWE 划分](../data/splits/protocol.json)、[原始标签](../results/blranker/audit/identities.csv)、[文件清单计数](../results/blranker/audit/filtering-reports.csv)和[六组逐报告前 50 名](../results/embedding/rankings.json.gz)重新算分、抽样和校正，再逐字节核对四份 CSV。压缩文件是 JSON 数组。每条记录的 `dataset_row` 对应原始数据行，`source` 和 `tests` 是两类候选的数量。`nomic_keep` 等六个字段为按名次排列的完整路径列表。

## 输入和模型

从修复前快照取 Python 文件，沿用 [BLRanker 的 S3 设置](../configs/blranker.yaml)。每个输入保留路径、类、签名和代码。AST 初始预算为 1,500 字符，结构前缀最多 64 个 Qwen 词元，完整块最多 512 个。报告只用正文，沿用基线在含指令的 512 词元内实际送入的正文片段，400 条报告被截短。三种模型读取相同的正文与代码字符串。Nomic 和 CodeXEmbed 按自己的分词器计数，允许在 8,192 的上限内编码同一段文本。超过上限会停止并报错。本设计衡量在已有 S3 分块上替换编码器的效果，分块和长报告边界仍取决于 Qwen 分词器。

|嵌入模型|查询|文档|池化|维度|
|---|---|---|---|---:|
|[Nomic Embed Text v1](https://huggingface.co/nomic-ai/nomic-embed-text-v1)|`search_query: ` 加正文|`search_document: ` 加 S3|有效词元均值|768|
|[CodeXEmbed-400M](https://huggingface.co/Salesforce/SFR-Embedding-Code-400M_R)|正文|S3|首位 CLS|1,024|
|[Qwen3-Embedding-0.6B](../configs/blranker.yaml)|原缺陷定位指令加正文|S3|末位有效词元|1,024|

Nomic 使用 BLAgent 所选的原模型和模型卡推荐的检索前缀。CodeXEmbed 使用本地 [GenLoc 配置](../experiments/baselines/genloc.json)对应的 Salesforce 权重。三组均使用 BF16 前向和 float32 池化归一化。Nomic、CodeXEmbed 在每个 8,192 条的分片中按长度排序，批次为 96。Qwen 保留原单路查询及非测试文件向量，另按文本校验值复用 167,870 个测试代码块向量，补算 4 个。复用条件见[旧缓存校验](../src/hyrer/single/legacy.py)。对照保留了模型各自的输入协议，未运行 BLAgent 或 GenLoc 的查询改写、工具调用或重排。

## 重新编码和检索

使用[单路实验环境](blranker-reproduction.md)与同一份 S3 产物。保持旧产物只读。以下命令以本机相邻工作树为例，在新的空白工作树中准备链接。已准备好的目录可直接进入编码步骤。

```bash
set -eu
old=../blranker-single-retrieval/artifacts/work
mkdir -p artifacts/work
ln -sT ../../.venv .venv
ln -sT ../../models models
ln -sT ../../repos repos
ln -sT ../../../cache/embeddings artifacts/legacy-embeddings
for d in inventory chunks vectors; do
    ln -sT "$(realpath "$old/$d")" "artifacts/work/$d"
done
ln -sT "$(realpath "$old/retrieval/S3/test")" artifacts/s3-reference
```

`models` 下需有 Qwen 和 GenLoc 的本地模型。GenLoc 还使用其固定版本的 `manifest.json` 和 `custom_code`。未准备 Nomic 时可按以下方式取得固定版本。编码器会校验本地模型文件。

```bash
.venv/bin/hf download nomic-ai/nomic-embed-text-v1 \
    model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt \
    --revision 3ac47f125a41961d13b397d0332866be2f9152e1 \
    --local-dir artifacts/embedding/models/nomic-embed-text-v1
```

以下为等价的串行执行顺序。使用空闲的单张 RTX 4090。CodeXEmbed 单独加载原 [GenLoc 依赖](../experiments/baselines/requirements/genloc.txt)。本机使用相邻的依赖目录。所有新文本、向量与中间排名写在 `artifacts/embedding`。如有兼容的已完成分片，编码时会校验并复用。

```bash
set -eu
export PYTHONPATH=src HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=8
.venv/bin/python -m hyrer.embedding_study.corpus source --workers 8
.venv/bin/python -m hyrer.embedding_study.corpus tests --workers 26
.venv/bin/python -m hyrer.embedding_study.qwen queries source tests --fill
.venv/bin/python -m hyrer.embedding_study.encode nomic queries source tests
PYTHONPATH=src:../genloc-deps:../rrl-deps:../igsil-deps \
    .venv/bin/python -m hyrer.embedding_study.encode codex queries source tests
.venv/bin/python -m hyrer.embedding_study.rank qwen --verify-qwen
.venv/bin/python -m hyrer.embedding_study.rank nomic
.venv/bin/python -m hyrer.embedding_study.rank codex
.venv/bin/python -m hyrer.embedding_study.evaluate
.venv/bin/python -m hyrer.embedding_study.evaluate --check
```

`rank qwen --verify-qwen` 逐报告核对非测试文件的全部 Max 分数和排序。`evaluate` 会更新本工作树的 `results/embedding` 下的排名、CSV 和来源记录。更换设备或重新组批可能引入浮点尾差。原始结果以提交的排名为准。
