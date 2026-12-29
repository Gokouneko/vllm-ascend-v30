# G5.38 五档续写长度（4 路背景）：四卡 PCP 的 TPOT 降幅（Qwen3-30B-A3B，ACLGraph）

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `21ecd8f19c168b1cac20faf760d92a557b251394`，`G538.md`
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，`--gpu-memory-utilization 0.975`，`HCCL_SOCKET_IFNAME=enp196s0f0`，D 侧 `FULL_DECODE_ONLY`，捕获 `[4,5]`
结果：`/workspace/m0/pcp-results/g538-bg4-run1`；`G538_REVIEW`，166 trial，逐字节复核

## 结论

**166/166 trial 完成，`G538_REVIEW`，离线复核与 `summary.json` 逐字节一致。** 这是新方法（`21ecd8f19`）的 `--four-streams` 正式档：固定 8192 历史、单个发起卡 D11、4 路背景，五个续写长度全部跑通，且每个长度都稳定降低 TPOT（6/6 种子、12/12 对更快），精度无丢分。

| 新增 token | native TPOT | PCP TPOT | Δ | 降幅 | append TTFT Δ |
|---:|---:|---:|---:|---:|---:|
| 2048 | 22.374 | 21.503 | −0.871 | −3.89% | −86.8 ms |
| 3072 | 23.033 | 21.805 | −1.228 | −5.33% | −145.3 ms |
| 4096 | 23.951 | 22.274 | −1.677 | −7.00% | −210.7 ms |
| 6144 | 25.687 | 22.937 | −2.750 | −10.71% | −345.5 ms |
| 8192 | 27.828 | 23.690 | **−4.137** | **−14.87%** | −498.6 ms |

- `best_observed` 的绝对与相对最优都是 **8192**
- `warm_plus_ttft` 差值：2048 −33.2、3072 −91.9、4096 −156.7、6144 −291.1、8192 −444.4 ms
- 降幅随长度单调放大，与 G5.23/G5.37 的“混步停顿被削掉”机制一致

## 配置

| 项目 | 值 |
|---|---|
| 规模 | 1P（NPU14）+ 4D（NPU6/7/10/11），TP=1/本地专家 |
| 档位 | `--four-streams`：4 路背景，长度 2048/3072/4096/6144/8192 |
| 发起卡 | 仅 D11；`memory.owners=[11]`，`owner_blocks=148`、`helper_blocks=132` |
| 试验 | 166 = 15 预热 + 120 计时 + 30 独立校验 + 1 关组 |
| 模型上限 | 16640；D 预算 8320 |
| 图模式 | `FULL_DECODE_ONLY`，`captured=[4,5]`（`four_streams_only`） |
| 状态 | `G538_REVIEW`（退出码 1，预期） |

该档使用同组已完成冒烟的显存计划：发起卡 148 块、只捕获 4/5 路；助手各 132 块且不捕获图。8192 档没有触发 OOM。

## 精度

| 长度 | append (both/n/lost) | reuse (both/n/excluded) |
|---:|---|---|
| 2048 | 12/12/0 | 4/4/8 |
| 3072 | 12/12/0 | 0/0/12 |
| 4096 | 12/12/0 | 2/2/10 |
| 6144 | 12/12/0 | 2/2/10 |
| 8192 | 12/12/0 | 2/2/10 |

`review_reasons` 为各档 `reuse_excluded`、`trajectory_changed`，以及 `diagnostic_only`、`four_streams_only`。reuse 排除主要来自答案提前泄露，剩余可比组全部 `both_correct`。

## 与 16 路口径的区别

- 本报告只覆盖 **4 路背景**。`--four-streams` 与 16 路、`--smoke` 互斥，runbook 明确该档“仅用于 4 路，同一部署内比较长度”。
- 16 路在 64 GiB 卡上不可行：8192 档（发起卡 184 块）在首个 16 路 PCP 建链时报 `HCCL error: out of memory`；6144 档（168 块）在助手 D6 的 QKV 投影报 `NPU out of memory`（申请 22 MiB、free 39.02 MiB、已分配 59.92 GiB）。两轮均未进入计时，失败目录保留。
- 不能把本报告的五档曲线与含 16 路的旧轮或 G5.36 直接拼接；`by_background` 只有 `"4"`。

## 限制

- 仅 Qwen3-30B-A3B BF16、单机 5 卡、TP=1/本地专家、8192 历史、单次续写、单发起卡（D11）。
- 每长度每种子 2 对，共 12 对；不能外推到 16 路或多发起卡。
- `warm_ms` 为历史 KV 预传，发生在测量窗口前；`warm+TTFT` 只作诊断。

## 产物

- 摘要：`pcp-live-g538-run1-summary.json`（752,098 B，sha256 `a85f968e…`）；xz 84,392 B（sha256 `f8021105…`），两段 75,000 + 9,392 B
- 目录：`/workspace/m0/pcp-results/g538-bg4-run1/`，`G538_REVIEW`，`g538_verify.py` 逐字节一致
- 失败现场：`g538-run1`（8192/16 路，HCCL OOM）、`g538-short-run1`（6144/16 路，NPU OOM）
