# 实验资产核对与复用边界

2026-12-21 在 star-MU72-SU0-00 盘点。外层研究仓库的 Git 链接仍指向 69fbf55，现场干净的发布工作树已到 56d1752，本分支以较新的发布工作树为起点。原始指针及两个旧工作树均未改写。

|资产|判定|处理|
|---|---|---|
|data/splits 与 datasets/{swe_bench_formatted,ghrb_formatted}|直接复用|验证原始行号、项目、问题号、修复前 SHA、查询与原始标签串。GHRB 的 body 已是标题与正文|
|repos 与 datasets/GHRB_sources|只读复用|固定 snapshot.json，对相同路径和内容散列只切块一次。按语言、大小、目录、test_role 先筛选，保留原始标签|
|models/Qwen3-Embedding-0.6B 及三档 Qwen3-Reranker|直接复用基础模型|本地 BF16，禁用下载，记录文件摘要和运行环境。8B 仅测容量及效率|
|cache/chunks、旧检索排名与 ABC 候选|不可直接复用|旧缓存缺少新版物理区间 ID 和裁剪后字段。重建 S3 分块，共用边界构造 S0、S1|
|cache/embeddings 下 f4d436b7 与 c686d774|有条件只读复用|逐文本散列匹配，核验权重、分词器、编码算法、精度、维度、单位范数与向量校验值，记录来源。缺失文本新编码，统一在本地重新计算精确余弦|
|旧 4B 分数、文件对、LoRA 与校准尺度|重新计算|统一 S3 训练候选，基础 Max 选对，4B 只评入选文件。E1 独立使用标签，E3 使用原始分差，E5 用实测尺度|
|results/rq1、rq4、服务器历史外部结果和补跑|按身份及口径逐项复核后复用|SWE 七法、Java 六法，保留失败、原预算、额外预算、GenLoc 各种子。另从保存的排名离线过滤测试路径|
|results/frozen_baselines/hyrer_abc_e5_v1 与历史路线|只作旧方法参照|不覆盖旧代码、结果、向量库、权重。旧 A_filtered 与 ABC 分开标注|
|聚合、单段、M、前十去项、转移、项目与配对统计|从新分数离线计算|保留各块及文件原始分数，先校验完整公式逐例回放|

已核实发布版提供 collect_source_files、ExactCosineIndex、prepare_single_a、固定区间 span_id、S3 裁剪后前缀、独立 rerank_text、aggregate_chunk_scores、select_pairs、training_scale、按报告求均值及原始分数回放。单报告入口没有全量任务调度、旧向量只读接入、监督断点及四个 RQ 出表功能，本分支补充。原 training.yaml 仅供历史 ABC 使用，新实验使用 training-single-a.yaml。

## 实际复用结果

- 后续 [S2 补充实验](../results/s2-supplement/README.md)直接复用 1,294 条原始报告的查询向量、S3 裁剪与物理区间、开发集冻结及 E5-20261203 第三轮。S2 独立编码 280,078 个去重文本，重建候选和先验，再对 177,743 个入选块重排。S0、S1、S3 沿用原预测和 13 个原始检验，只新增 4 个配对检验并统一做 Holm 校正。

- S3 的 586,330 个去重代码文本向量均命中兼容缓存。2,428 条原始查询重新编码，独立生成逐块余弦、文件排名、候选及先验。S0 与 S1 共用 S3 物理分块与查询，新编码 260,019 和 277,787 个文本，详见[索引清单](../results/blranker/rq4/index.csv)。
- 从单路训练输入得到 591 条有监督的报告和 7,092 个文件对。一次 4B 评分供 E3 和 E5 共用，E1 使用同一份采样结果。6 次训练、18 份适配器及 14 组正式预测均来自新流程。见[监督审计](../results/blranker/audit/table.md)与[训练记录](../results/blranker/rq4/training.csv)。
- 七个 SWE 与六个 Java 外部方法的原预算、既有追加预算成绩均直接沿用。只对保存列表中受过滤影响的报告额外计算过滤后分数。与新方法的逐报告配对检验另行生成。未发出外部推理请求，未改写原表。详见 [SWE 对照](../results/blranker/rq1/table.md)与 [Java 对照](../results/blranker/rq4/table.md)。
