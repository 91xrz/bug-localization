# GenLoc：SWE 全量实验（seed42/43完成，seed44取消）

**当前结果（2026-12-14核对）：** seed42与seed43均覆盖2,294条并通过独立审计，分别2,250/2,249成功、44/45失败、0待处理。两次独立运行MAP@10为0.597811/0.597537，Top1为62.467%/62.206%；按预设报告规则取均值0.597674/62.337%，不合并命中。seed44已取消。汇总与逐种子审计见[`summary.json`](../results/genloc/20261209_full_swe/summary.json)、[`seed42 verification`](../results/genloc/20261209_full_swe/seed42/verification.json)、[`seed43 verification`](../results/genloc/20261209_full_swe/seed43/verification.json)。

以下按时间记录恢复和实现修订，均为历史过程证据；状态描述不覆盖上述最终结果。

**2026-12-12用户调整：seed43完成并通过独立审计后结束，取消seed44。该决定已经执行，seed42和seed43均已完成，不声称完成三次重复。

持久化指令见[停止计划](../results/genloc/20261209_full_swe/STOP_AFTER_SEED43.json)，实时进度见[控制器状态](../results/genloc/20261209_full_swe/controller_status.json)。原配置和运行计划保留作历史记录；原控制器入口检测到停止计划时也转交收尾流程，因此再次启动旧入口不会恢复seed44。收尾脚本为`scripts/experiments/finish_genloc_seed43.py`，它只等待当前seed43、执行审计及两次结果汇总。8项控制器检查通过，包括原进程持续运行、未完成结果不能进入汇总、PID重用识别及旧入口遵守停止计划。审计进程继承运行锁，避免收尾控制器意外退出后并发启动重复审计。

2026-12-09，按用户要求启动全量实验。原计划为本地 SWE 格式化版全部 **2,294 条 × 3 个种子（42、43、44）**，合计6,882次正式定位；12月12日按上方用户指令缩减为seed42、43。使用既有原始顺序冻结清单，不根据命中或运行成功情况筛选样本。这批数据包含历史开发样本，不称为新的盲测集。

**2026-12-11 11:33（北京时间）恢复记录：** seed42曾于12月10日18:42在第1,402条（pytest #5281）停止，终态为1,401/2,294条：1,374成功、27失败、893待处理。该报告涉及Unicode源码字面量，模型最终JSON中的未成对代理字符在解析后写入`normalization.json`时触发UTF-8编码异常。推理服务保持正常，seed43/44尚未启动。

已修复GenLoc产物写入：将此类码元保存为JSON转义，保留解析后的内容；有效UTF-8输出字节不变。改动限定在`genloc.py`的本地写入器，共享`batch.py`、模型参数和请求身份保持不变。42项行为检查通过。第1,402条在临时目录复用已保存的3次成功调用回放，**新增模型调用为0**，原请求和响应文件字节一致，排序正常保存。

修复前的源码、provenance、汇总、控制器状态和第1,402条完整目录均已归档；已完成样本的请求、工具、输入、记录及结果保存了校验清单。旧/新实现哈希与生效身份记入[seed42修订记录](../results/genloc/20261209_full_swe/seed42/amendments/unicode_json_20261211/receipt.json)，并由独立审计核验。smoke6作相同身份修订。控制器恢复后先核对既有六例并审计，再继续seed42；终态成功和失败不重新采样。

截止停止点，**已处理1,401条、失败计零**的描述性MAP@10为0.588692、Top1为62.0271%、Top10为77.5874%；这不是2294全量或三种子均值，尚未完成全量独立审计。[实时状态](../results/genloc/20261209_full_swe/controller_status.json)优先于本段历史截点。

**2026-12-09 17:09（北京时间）启动状态：新六例冒烟6/6成功、0失败，独立审计通过；控制器已进入seed42的全量运行。** 审计重建了全部6条检索及21次工具调用，包括1次方法体调用；工具返回的6次可恢复错误保留在轨迹中。小批只验证执行流程，不据此推断全量效果。

当前执行状态以 [控制器状态](../results/genloc/20261209_full_swe/controller_status.json) 为准。当时seed42已审计、seed43运行中；该截点已由顶部最终汇总取代。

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

这仍是 **GenLoc-local：Qwen3-8B BF16＋CodeXEmbed-400M** 的本地模型适配，不是作者GPT模型的原论文分数复现。完整方法差异见[小批协议与复现边界](genloc-full-swe-20261209.md)。正式种子不复用冒烟预测，兼容的源码嵌入缓存可复用。

## GPU和执行

与当前Agentless实验共享两张RTX4090。GenLoc生成模型按层分配到GPU0/1，比例1:1；保留BF16权重、F16 KV及单请求槽。采用普通CUDA注意力并关闭自动fit。启动核验确认37/37层GPU放置、两卡F16 KV、graph splits=3及两卡实际进程；证据见 [GPU核验](../results/genloc/setup-20261209-full/gpu_verification.json)。CPU映射的模型文件和主机辅助缓冲区不等于Transformer层在CPU推理。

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

运行中的实现、配置和模型身份已冻结。终态成功和模型失败不重跑；中断及基础设施请求先归档到`request_attempts`，再以相同请求和派生seed恢复。CLI退出码0表示完成无失败，3表示完整但含样本失败，2表示未完成，1表示异常。控制器仅允许完整结果进入审计及下一种子；最终还核对纳入汇总的两个种子除seed之外的协议、模型和实现身份相同。

## 产物

- [全量配置](../configs/experiments/genloc_full_swe_20261209.json)、[冻结运行计划](../results/genloc/20261209_full_swe/run_plan.json)。
- [六例验证](../results/genloc/20261209_full_swe/smoke6)，独立审计保存`verification.json`。
- [seed42](../results/genloc/20261209_full_swe/seed42)、[seed43](../results/genloc/20261209_full_swe/seed43)：各自保存`summary.json`、`samples.json`、`progress.json`及完整逐例证据，完成审计后保存`verification.json`。seed44已取消，不要求存在对应结果目录。
- 每例保留报告、候选源码哈希、方法及分块、初始检索、原始请求/响应、工具轨迹和最终排序；独立审计从源码与向量缓存复算，不额外调用模型。
- 顶层`summary.json`只在seed42、43全部运行及审计完成后生成；记录seed44取消，不声称完成三次重复。运行中不发布部分样本作为全量指标。
