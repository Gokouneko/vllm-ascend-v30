# G5.39 分块续写对四卡 PCP 的影响（4 路背景，Qwen3-30B-A3B，ACLGraph）

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `615f0ef7fe5f658e6c395734a7ce2dc3bc6ed5a6`，运行使用其后继 `21ecd8f19` 的 `--four-streams`（G5.39 代码未变，仅借用该档位开关）
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，gmu 0.975，`HCCL_SOCKET_IFNAME=enp196s0f0`，D 侧 `FULL_DECODE_ONLY`
结果：`/workspace/m0/pcp-results/g539-bg4-run1`；`G539_REVIEW`，102 trial，逐字节复核

## 结论

**102/102 trial 完成，`G539_REVIEW`，离线复核与 `summary.json` 逐字节一致。** 同一 8192 token 续写被 D 侧切成 1/2/4 步：

- 四卡 PCP 相对本地执行在三种切法下都明显降 TPOT：单步 **−4.07 ms（−14.8%）**、两步 −3.84 ms（−13.7%）、四步 −3.47 ms（−12.3%），均 6/6 种子更快。
- 但**分块本身不带来额外收益**：相对单步 PCP，两步 TPOT **+0.83 ms（+3.6%，0/6 更快）**，四步 **+1.42 ms（+6.1%，0/6 更快）**。
- 分块同时抬高续写等待：两步 append TTFT **+71.1 ms**、四步 **+211.2 ms**（均 0/6 更快）。
- 结论：开 PCP 的收益来自削掉一次混步停顿；把 8192 拆成多步只会增加一次额外的调度/交换开销，**不应为降 TPOT 而开 chunked prefill**。

| 切法 | PCP vs native TPOT Δ | 降幅 | faster | PCP vs 单步 PCP | TTFT vs 单步 PCP |
|---:|---:|---:|---:|---:|---:|
| 1 步 | −4.073 ms | −14.82% | 6/6 | — | — |
| 2 步 | −3.835 ms | −13.66% | 6/6 | +0.831 ms（0/6） | +71.1 ms |
| 4 步 | −3.465 ms | −12.25% | 6/6 | +1.420 ms（0/6） | +211.2 ms |

- 两步/四步相对“本地单步”的总收益仍为 −3.24 / −2.65 ms，但都小于单步 PCP 的 −4.07 ms。
- `mixed_ms` 与 `exchange_ms`：两步/四步的混步总时长分别比单步多 +67.6 / +191.7 ms，是 TTFT 变差的主因。

## 为什么是 4 路

默认 399 trial（4/16 路）在 `graph-1` 的 trial 001 失败：16 路 + 8192 单步、发起卡 184 块，D11 在建 HCCL 组时 `HCCL error: out of memory`，未进入计时。失败目录 `g539-run1` 保留。

G5.39 的 `--single-owner` 在代码中被显式禁止（只允许 G5.38），无法用单发起卡释放助手预算；因此改用 `--four-streams` 正式档：单发起卡 D11、148 块、只捕获 `[4,5]`，助手各 132 块。该档完整跑通 8192。本报告只覆盖 **4 路背景**。

## 配置

| 项目 | 值 |
|---|---|
| 规模 | 1P（NPU14）+ 4D（NPU6/7/10/11），TP=1/本地专家 |
| 部署 | graph-1、graph-2、graph-4 三套串行；阈值 0 / 4096 / 2048 |
| 负载 | 4 路背景，各 128 token 输出；续写 8192 token、输出 32 token |
| 种子 | 6 个共享种子（39987–39992） |
| 试验 | 102 = 3 套 ×（3 预热 + 24 计时 + 6 校验 + 1 关组） |
| 显存 | 发起卡 148 块、助手 132 块，12 MiB/块；HCCL 80 MB |
| 状态 | `G539_REVIEW`（退出码 1，预期） |

## 精度

目标续写 `append` 在所有臂上均判分正确：每套部署 5 臂 × 6 种子 = 30/30，三套合计 90/90；`first_changes` 中没有任何 `turn=append` 的差异，即 PCP 与原生、原生重复臂、PCP 重复臂之间的目标输出一致。

输出差异只出现在 reuse 与背景流：两步/四步切法下 native vs pcp 在 reuse 轮次 position 17/26 有差异（每档 2 个 case），另有 1 个 case 的背景流不同；`pcp1_vs_pcp2` 在两步/四步各有 1 个背景流不同；`audit_vs_pcp` 有 1–2 个背景流差异。reuse 因 `reuse_leaked=true`（答案提前泄露）只有 1/6 个 case 可比，其余在汇总中排除，属预期。

`same_outputs` 并非全 true（单步 5/6、两步 3–5/6、四步 3–5/6），但变化均落在背景流或不可比的 reuse 上，目标续写不受影响。

`review_reasons`：`bg4_background_changed`、`bg4_incomplete_windows`、`bg4_reuse_changed`、`bg4_reuse_excluded`、`bg4_trajectory_changed`、`diagnostic_only`、`four_streams_only`，均为四路档与复用泄露的已知标记。

## 限制

- 仅 4 路背景；16 路在 64 GiB 卡上不可行（8192 单步建链 HCCL OOM）。
- 仅 Qwen3-30B-A3B BF16、单机 5 卡、TP=1/本地专家、8192 历史、8192 续写。
- 分块收益结论只针对“历史已就绪、单次续写”；不同历史/多会话流量不适用。
- 三套部署串行，跨部署机器负载变化可能带来小幅波动；每档 6 种子、12 对。

## 产物

- 摘要：`pcp-live-g539-run1-summary.json`（337,319 B，sha256 `418224d0…`）；xz 32,376 B（sha256 `7556977a…`），单段
- 目录：`/workspace/m0/pcp-results/g539-bg4-run1/`，`G539_REVIEW`，`g539_verify.py` 逐字节一致
- 16 路失败现场：`/workspace/m0/pcp-results/g539-run1/`（graph-1，HCCL OOM）
