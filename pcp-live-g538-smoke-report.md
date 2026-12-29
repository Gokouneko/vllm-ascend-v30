# G5.38 冒烟：不同续写长度下四卡 PCP 的 TPOT 降幅（Qwen3-30B-A3B，ACLGraph）

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `56c1f927418c6f469cd7d662e2bed2d34c00104b`，`examples/disaggregated_prefill_v1/pcp_live_g1/G538.md`
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，`--gpu-memory-utilization 0.975`，`HCCL_SOCKET_IFNAME=enp196s0f0`，D 侧 `FULL_DECODE_ONLY`，捕获 `[4,5]`
结果：`/workspace/m0/pcp-results/g538-smoke2`；`G538_SMOKE_REVIEW`（退出码 1，预期）

## 结论

**冒烟执行、显存和精度证据正常。41/41 trial 完成，`groups_closed=1`，离线复核与 `summary.json` 逐字节一致。**

固定 8192 历史、4 路背景解码、插入一次续写，续写长度从 2048 增到 8192 时 PCP 的 TPOT 降幅单调扩大：

| 新增 token | native TPOT | PCP TPOT | Δ | 降幅 | append TTFT Δ |
|---:|---:|---:|---:|---:|---:|
| 2048 | 22.921 | 22.185 | −0.736 | −3.21% | −91.2 ms |
| 3072 | 23.504 | 22.362 | −1.142 | −4.86% | −142.2 ms |
| 4096 | 24.285 | 22.708 | −1.578 | −6.50% | −216.4 ms |
| 6144 | 26.026 | 23.309 | −2.717 | −10.44% | −353.3 ms |
| 8192 | 28.046 | 24.269 | **−3.777** | **−13.47%** | −490.8 ms |

每档只有 1 个种子、2 对，全部 2/2 更快；`best_observed` 的绝对与相对最优长度都是 **8192**。这只是冒烟观测，不能据此定开启阈值。

## 执行与显存

- 图模式 `effective_mode=FULL_DECODE_ONLY`，`captured=[4,5]`；每条试次 `before` 为 `4: 33/33`，`after` 为 `5: 31/31` 与 `4: 58/58`，无缺图或静默回退。
- `mixed_tokens=8196`（4096+4 背景流时为 4100，按长度变化），`prime_tokens=1`，`reuse_tokens=128`。
- 显存：发起卡 148 块、助手 132 块，块大小 12 MiB，HCCL 缓冲 80 MB；`max_model_len=16640`，D 预算 8320。全部 5 个长度（含 8192）无 OOM。
- 第一次冒烟（D=10/11/13/15）因 die13 被他人 `sglang` 占用 55.5 GiB 在启动阶段失败；改用 D=6/7/10/11、P=14 后完成，非代码问题。

## 精度

- `append`：5 档全部 `2/2 both_correct`，`lost=0`、`gained=0`。
- `reuse`：5 档均为 `n=0 / excluded=2`。冒烟只有 1 个种子，且答案在复用请求前已泄露，属于预期的无可比样本，**复用精度无结论**。
- `review_reasons`：`bg4_u{2048,3072,4096}_trajectory_changed`（采样输出正常分叉）、5 档 `reuse_excluded`、`smoke_only`。

## 限制

- 仅 Qwen3-30B-A3B BF16、单机、TP=1/本地专家、4 路背景、1 个种子；16 路与多长度对照需完整 661 trial 轮次，本轮未跑。
- 冒烟不覆盖 16 路显存峰值，8192 档在完整轮次使用 184 块发起卡预算，冒烟为 148 块。
- `warm_ms` 为历史 KV 预传，发生在测量窗口前；`warm+TTFT` 在 4096 档为 −160.4 ms、8192 档 −438.7 ms，仅作诊断。

## 产物

- 摘要：`pcp-live-g538_smoke-run1-summary.json`（sha256 `39133657…`）；xz 23,956 B（sha256 `c10c447a…`），单段。
- 目录：`/workspace/m0/pcp-results/g538-smoke2/`，`G538_SMOKE_REVIEW`，`g538_verify.py` 逐字节一致。
