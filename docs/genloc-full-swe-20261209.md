# GenLoc 文件级定位复现

seed 42 与 43 均完成独立审计，分别 44 和 45 条模型失败，完整分母计零。按[停止计划](../results/genloc/20261209_full_swe/STOP_AFTER_SEED43.json)取消 seed 44。两个种子分别计分，再对指标取均值。见[汇总](../results/genloc/20261209_full_swe/summary.json)、[42 审计](../results/genloc/20261209_full_swe/seed42/verification.json)及[43 审计](../results/genloc/20261209_full_swe/seed43/verification.json)。

| 范围 | seed | 成功 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 |
|---|---|---:|---:|---:|---:|---:|---:|
| 全量 2,294 | 42 | 2250 | 0.597811 | 0.686168 | 62.467% | 76.765% | 78.727% |
| 全量 2,294 | 43 | 2249 | 0.597537 | 0.684933 | 62.206% | 76.983% | 78.466% |
| 全量 2,294 | 均值 | — | 0.597674 | 0.685551 | 62.337% | 76.874% | 78.596% |
| 测试 1,294 | 42 | 1270 | 0.594796 | 0.681483 | 62.287% | 75.811% | 77.975% |
| 测试 1,294 | 43 | 1270 | 0.599417 | 0.682183 | 62.056% | 76.584% | 78.284% |
| 测试 1,294 | 均值 | — | 0.597106 | 0.681833 | 62.172% | 76.198% | 78.130% |

seed 42 曾在第 1,402 条因孤立 Unicode 代理码元无法保存而暂停。写入器改用 JSON 转义，复用三次已保存调用重放，请求和响应字节未变。[实现修订记录](../results/genloc/20261209_full_swe/amendments/)保留原始证据。历史六例仅作工具与模型服务检查，不能替代正式结果。

## 固定协议

| 项目 | 设置 |
| --- | --- |
| 清单 | `configs/experiments/selections/swe_full2294_20261118.json`，12项目、2,174个唯一修复前快照 |
| 清单SHA256 | `59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539` |
| 输入 | 原始报告body、各自before_fix_sha、共同Python候选池，含测试及无函数文件 |
| 作者代码 | `92e4dd4aea0b35f31b80f160e1f59e643a81a71d`；作者方法解析、五个工具及路径恢复 |
| 生成 | Qwen3-8B BF16，temperature=1.0，关闭thinking，32768上下文，每次最多4096输出tokens |
| 工具预算 | 最多9次请求；第一次required，第2–8次auto，第9次none；保留v3原生工具协议 |
| 嵌入 | 固定CodeXEmbed-400M，GPU1、float32、CLS＋L2、batch8 |
| 初始检索 | 方法体、cl100k_base 300-token零重叠分块、块前路径、精确余弦Top300块去重后最多50文件 |
| 输出 | 作者路径恢复后再次去重，最多10个真实文件；不补齐排名 |
| 计分 | 每次均以2294作分母，模型失败计零；按12月12日修订，seed42、43分别计分再求均值和样本标准差（ddof=1），不取命中并集 |

这仍是 **GenLoc-local：Qwen3-8B BF16＋CodeXEmbed-400M** 的本地模型适配，不是作者GPT模型的原论文分数复现。正式种子不复用冒烟预测，兼容的源码嵌入缓存可复用。

## GPU和执行

实验期间与 Agentless 共享两张RTX4090。GenLoc生成模型按层分配到GPU0/1，比例1:1；保留BF16权重、F16 KV及单请求槽。采用普通CUDA注意力并关闭自动fit。启动核验确认37/37层GPU放置、两卡F16 KV、graph splits=3及两卡实际进程；证据见 [GPU核验](../results/genloc/setup-20261209-full/gpu_verification.json)。CPU映射的模型文件和主机辅助缓冲区不等于Transformer层在CPU推理。

服务启动时分别占GPU0约10,454MiB、GPU1约10,648MiB；嵌入模型按需加载。[真实接口探针](../results/genloc/setup-20261209-full/gpu_native_tool_probe.json)验证了原生工具调用、结果回填及最终JSON输出，探针不计入实验成绩。与其它任务并行时耗时受共享负载影响，不用历史小批时间承诺全量完成日期。

六例冒烟门槛是：全部处理完成、独立审计通过、至少一例成功且确实执行工具。已记录的输出格式或预算失败可以保留，不以删除失败或重采样的方式通过门槛。服务、显存、缓存、源码和身份异常会停止控制器，保留未完成样本，不能把基础设施故障批量计为定位失败。

启动前39项GenLoc行为检查通过，涵盖全量选择、失败分母、候选外工具探索、上下文预算、断点续跑、GPU放置及多种子汇总。全量选择实际读取核验2294/2294，全部2174个快照清单存在；每例运行和审计继续校验实际文件内容。

```bash
# 模型服务未运行时启动；端口已占用会拒绝替换现有进程。
.venv/bin/python scripts/datasets/prepare_genloc_server.py \
  --start --visible-gpus 0,1 --split-mode layer --tensor-split 1,1 \
  --main-gpu 0 --flash-attention off --fit off --batch-size 512 \
  --verify-gpu --port 8101 --output results/genloc/setup-20261209-full

# 控制器有独占锁；同配置恢复会核对已完成结果，不重复采样。
.venv/bin/python -u scripts/experiments/control_genloc_full_swe.py \
  --config configs/experiments/genloc_full_swe_20261209.json \
  --output results/genloc/20261209_full_swe
```

正式运行的实现、配置和模型身份已冻结。终态成功和模型失败不重跑；中断及基础设施请求先归档到`request_attempts`，再以相同请求和派生seed恢复。CLI退出码0表示完成无失败，3表示完整但含样本失败，2表示未完成，1表示异常。控制器仅允许完整结果进入审计及下一种子；最终还核对纳入汇总的两个种子除seed之外的协议、模型和实现身份相同。

## 产物

- [全量配置](../configs/experiments/genloc_full_swe_20261209.json)、[冻结运行计划](../results/genloc/20261209_full_swe/run_plan.json)。
- [六例验证](../results/genloc/20261209_full_swe/smoke6)，独立审计保存`verification.json`。
- [seed42](../results/genloc/20261209_full_swe/seed42)、[seed43](../results/genloc/20261209_full_swe/seed43)：各自保存`summary.json`、`samples.json`、`progress.json`及完整逐例证据，完成审计后保存`verification.json`。seed44已取消，不要求存在对应结果目录。
- 每例保留报告、候选源码哈希、方法及分块、初始检索、原始请求/响应、工具轨迹和最终排序；独立审计从源码与向量缓存复算，不额外调用模型。
- 顶层`summary.json`只在seed42、43全部运行及审计完成后生成；记录seed44取消，不声称完成三次重复。运行中不发布部分样本作为全量指标。
