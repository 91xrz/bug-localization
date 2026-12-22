# 逐报告回放与未命中归类

以原始修复标签中最先命中的路径计算名次。空名次表示未命中。每条报告只计入一个结果类别，另列首位得失。分类只描述排序结果，不推断代码故障的根因。

表中准确率和覆盖率为百分数，CSV 保留 0 到 1 的原始值。差值为左项减右项，pp 表示百分点。空白表示不适用。未额外注明时，全体报告为分母，失败计零。

## 全部 S3 逐块分数的三种文件聚合

[完整 CSV](aggregation.csv)

训练、开发及 Java 的额外行仅提供原始检索记录。正式聚合对照使用 SWE 测试集。

|划分|方法|报告数|MAP@10|MRR@10|Top-1|Top-5|Top-10|Recall@10|Top-50|Recall@50|
|---|---|---|---|---|---|---|---|---|---|---|
|train|max|600|68.39%|75.46%|64.67%|88.33%|94.17%|87.32%|98.50%|96.35%|
|train|top3_mean|600|68.81%|76.06%|65.83%|89.00%|94.50%|87.41%|98.17%|95.99%|
|train|normalized_logsumexp|600|46.36%|52.24%|39.33%|70.00%|80.00%|71.34%|95.50%|91.84%|
|validation|max|400|64.48%|71.29%|61.00%|86.00%|91.75%|85.29%|96.25%|93.23%|
|validation|top3_mean|400|64.48%|70.96%|59.00%|87.50%|92.25%|85.37%|96.75%|93.26%|
|validation|normalized_logsumexp|400|42.01%|47.77%|35.75%|63.75%|76.75%|68.68%|92.00%|87.03%|
|test|max|1294|67.73%|73.36%|62.83%|87.25%|92.35%|86.05%|98.22%|95.33%|
|test|top3_mean|1294|67.64%|73.37%|62.75%|87.33%|92.66%|86.60%|98.15%|95.14%|
|test|normalized_logsumexp|1294|44.87%|49.64%|36.09%|68.86%|79.29%|71.83%|94.59%|90.30%|
|ghrb|max|134|54.15%|64.13%|55.22%|75.37%|85.07%|73.90%|94.03%|86.80%|
|ghrb|top3_mean|134|53.23%|62.54%|51.49%|78.36%|83.58%|73.12%|91.79%|85.21%|
|ghrb|normalized_logsumexp|134|31.11%|39.08%|29.10%|52.24%|61.94%|50.16%|80.60%|72.15%|

[validation 逐报告指标与首个命中（含离线回放）](validation-metrics.csv)

[ghrb 逐报告指标与首个命中（含离线回放）](ghrb-metrics.csv)

## ghrb 结果分类与首位得失

[完整 CSV](ghrb-groups.csv)

|数据集|group|报告数|比例|新增首位|丢失首位|
|---|---|---|---|---|---|
|ghrb|候选命中但未入前十|6|4.48%|0|0|
|ghrb|前十命中但非首位|26|19.40%|0|3|
|ghrb|合格但未进候选|8|5.97%|0|0|
|ghrb|首位命中|94|70.15%|23|0|

[ghrb 全部报告分类及新旧首位路径](ghrb-diagnostics.csv)

[ghrb 全部原标签与各阶段首位路径的名次、片段 ID 和评分](ghrb-files.csv)

A_rank 包括第 50 名以后的原始文件排名。只有入围文件才有 u 与 fused。selected_logits 与 selected_ids 按检索块序一一对应。空白表示该项未参与评分。

## ghrb 按原始顺序抽取的案例

[完整 CSV](ghrb-examples.csv)

按结果类别、首位得失及原检索名次档分组，取每组第一条。省略两者首位均正确的组。完整路径见 CSV，所有报告的分类均已单独保留。

|position|repository|issue_id|group|event|A_band|Full_band|
|---|---|---|---|---|---|---|
|4|FasterXML/jackson-core|FasterXML_jackson-core-1415|前十命中但非首位|均未首位|2–10|2–10|
|7|FasterXML/jackson-databind|FasterXML_jackson-databind-3868|候选命中但未入前十|均未首位|2–10|11–50|
|8|FasterXML/jackson-databind|FasterXML_jackson-databind-3962|前十命中但非首位|失去首位|1|2–10|
|9|FasterXML/jackson-databind|FasterXML_jackson-databind-4050|首位命中|升至首位|2–10|1|
|26|OpenAPITools/openapi-generator|OpenAPITools_openapi-generator-16050|合格但未进候选|均未首位|miss|miss|
|36|OpenAPITools/openapi-generator|OpenAPITools_openapi-generator-21899|首位命中|升至首位|11–50|1|
|39|alibaba/nacos|alibaba_nacos-9024|前十命中但非首位|均未首位|11–50|2–10|
|53|apache/rocketmq|apache_rocketmq-6651|候选命中但未入前十|均未首位|11–50|11–50|

[test 逐报告指标与首个命中（含离线回放）](test-metrics.csv)

## test 结果分类与首位得失

[完整 CSV](test-groups.csv)

|数据集|group|报告数|比例|新增首位|丢失首位|
|---|---|---|---|---|---|
|test|候选命中但未入前十|39|3.01%|0|0|
|test|前十命中但非首位|286|22.10%|0|46|
|test|合格但未进候选|21|1.62%|0|0|
|test|索引内无标签|2|0.15%|0|0|
|test|首位命中|946|73.11%|179|0|

[test 全部报告分类及新旧首位路径](test-diagnostics.csv)

[test 全部原标签与各阶段首位路径的名次、片段 ID 和评分](test-files.csv)

A_rank 包括第 50 名以后的原始文件排名。只有入围文件才有 u 与 fused。selected_logits 与 selected_ids 按检索块序一一对应。空白表示该项未参与评分。

## SWE 三种检索聚合的首位文件特征

[完整 CSV](aggregation-profile.csv)

统计每条报告的首位文件含多少物理块。首位得失相对检索 Max，one_chunk 是首位只有一块的报告数。最后一列为直接按全部块计算归一化 LogSumExp 的最大绝对偏差。

|方法|报告数|first_hits|median_chunks|one_chunk|same_path_as_max|新增首位|丢失首位|max_abs_error|
|---|---|---|---|---|---|---|---|---|
|max|1294|813|39.0000|30|1294|0|0||
|top3_mean|1294|812|40.0000|69|1031|75|76||
|normalized_logsumexp|1294|467|6.0000|372|547|50|396|1.66533e-16|

[逐报告三种聚合的首位文件、块数与分数](aggregation-leaders.csv)

## test 按原始顺序抽取的案例

[完整 CSV](test-examples.csv)

按结果类别、首位得失及原检索名次档分组，取每组第一条。省略两者首位均正确的组。完整路径见 CSV，所有报告的分类均已单独保留。

|position|repository|issue_id|group|event|A_band|Full_band|
|---|---|---|---|---|---|---|
|2|astropy/astropy|12057|前十命中但非首位|失去首位|1|2–10|
|4|astropy/astropy|12544|前十命中但非首位|均未首位|2–10|2–10|
|15|astropy/astropy|13075|前十命中但非首位|均未首位|11–50|2–10|
|22|astropy/astropy|13390|首位命中|升至首位|2–10|1|
|51|astropy/astropy|14309|候选命中但未入前十|均未首位|11–50|11–50|
|172|django/django|11278|合格但未进候选|均未首位|miss|miss|
|174|django/django|11281|候选命中但未入前十|均未首位|2–10|11–50|
|708|django/django|15272|索引内无标签|均未首位|miss|miss|
|1027|matplotlib/matplotlib|23742|首位命中|升至首位|11–50|1|
