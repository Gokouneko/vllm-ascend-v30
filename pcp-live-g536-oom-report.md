# G5.36 显存与 OOM 问题记录

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `5d07a435`，`examples/disaggregated_prefill_v1/pcp_live_g1/G536.md`
环境：P=NPU8、D=NPU4–7，Qwen3-30B-A3B BF16（48 层、32 Q / 4 KV 头、本地专家），TP=1，vLLM 0.34.0 / vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，8192 历史 + 4096 续写，`HCCL_SOCKET_IFNAME=enp196s0f0`，P 卡保持 Eager
结论：**冒烟（4 路背景）在 0.97 下通过，图模式确实回放；但完整 370 trial 在 64 GiB 卡上没有可用的统一显存利用率——Eager 的 16 路需要 ≥0.975 才有足够 KV，而图模式的 4 路 PCP 混步需要 ≤0.97 才有足够激活余量。两者交集为空，完整对照暂时无法在现有硬件/长度下完成。**

## 1. 冒烟结果（0.97，graph-first）

24 trial（graph 12 + eager 12），状态 `G536_SMOKE_REVIEW`；`g536_verify.py` 与 `summary.json` **逐字节一致**。

- 图模式 `effective_mode=FULL_DECODE_ONLY`，`captured=[4,5]`；每条 trial 的 `before` 为 `4: steps 32 / replays 32`，`after` 为 `5: 31/31` 与 `4: 59/59`，没有缺图或静默回退。
- 4 路背景、1 个种子（39987）的时延（A=Eager/native，B=Eager/warm，C=Graph/native，D=Graph/warm+pcp）：

| 指标 | A | B | C | D | D−C | (D−C)−(B−A) |
|---|---:|---:|---:|---:|---:|---:|
| `bg_tpot_mean_ms` | 78.598 | 79.004 | 24.413 | 22.886 | −1.526 | −1.933 |
| `append_ttft_ms` | 468.98 | 261.696 | 408.369 | 196.878 | −211.491 | −4.207 |
| `bg_peak_mean_ms` | 389.89 | 180.694 | 389.948 | 180.369 | −209.579 | −0.383 |

- 精度：B−A、D−C、C−A 的 append 均 2/2 `both_correct`；reuse 因冒烟只有 1 个种子且答案提前泄露，`n=0/excluded=2`，不能判分。
- 冒烟说明：**图模式本身可用，PCP 在 4 路下仍把 TTFT/峰值削掉约 210 ms；图模式把背景 TPOT 从约 79 ms 降到约 23 ms，D−C 的 TPOT 差为 −1.53 ms，图下 PCP 的额外 TPOT 小于 Eager（差中差 −1.93 ms）。**

## 2. 完整运行的 OOM / preemption 尝试

所有尝试都使用 `graph-first` 或默认 `eager-first`，其余参数相同（P8/D4-7、0.768 GiB 前缀、`[4,5]` 捕获档位）。0.97 是 runbook 推荐值。

| # | 利用率 | 部署顺序 | 结果 | 失败点 | 显存细节 |
|---:|---:|---|---|---|---|
| 1 | 0.97 | eager-first | `G536_FAIL` | eager，trial 4（16 路 B1） | `Expected a single complete new append with active decodes and no preemption`；KV 不足 |
| 2 | 0.975 | eager-first | eager **185/185 完成**；graph `G536_FAIL` | graph，trial 1（4 路 C 混步） | `NPU out of memory. Tried to allocate 66.00 MiB`；59.69 GiB allocated，32.55 MiB free，60.11 GiB reserved |
| 3 | 0.973 | graph-first | `G536_FAIL` | graph，trial 1（4 路 C 混步） | `Tried to allocate 18.00 MiB`；59.69 GiB allocated，31.36/39.17 MiB free |
| 4 | 0.972 | graph-first | `G536_FAIL` | graph，trial 1（4 路 C 混步） | `Tried to allocate 20.00 MiB`；59.69 GiB allocated，30.42 MiB free |

- 每次 graph 失败都发生在**第一个 PCP 混步**（`001-...-C`），本地 `000-...-B1` 已通过；说明 OOM 不是图捕获本身，而是“图模式 + 四卡混步”的瞬时激活峰值。
- 失败时 PyTorch 已分配量稳定在 **59.69 GiB**、reserved **60.11 GiB**，只剩 30–40 MiB；把利用率从 0.975 降到 0.972 并没有显著降低已分配量，只改变了少量余量，因此仍差 18–66 MiB。
- 0.975 的 eager 部署 185/185 全部完成（16 路也通过），说明 **Eager 在 0.975 是可行的**；失败只在 graph 部署。

## 3. 为什么没有可用窗口

G5.35 已经测得 30B 单副本权重 **57.06 GiB**、`max_model_len=16384` 需 **1.5 GiB KV**：

- **16 路背景**需要约 1.5 GiB 以上的 KV，0.97 会在 16 路出现 preemption；因此 Eager 至少要 **0.975**。0.975 下 Eager 185/185 通过。
- **图模式 4 路 PCP 混步**需要额外的瞬时激活/图缓存余量；0.975 差 66 MiB、0.973 差 18 MiB、0.972 差 20 MiB，只有冒烟的 0.97（4 路、无 16 路）能过。
- 即 `KV 需求` 要求 ≥0.975，`图混步激活余量` 要求 ≤0.97，两个条件不能同时满足。这不是单一利用率调参能解决的问题，而是 64 GiB 卡 + 57 GiB BF16 权重 + 8192 历史 + 4096 续写 + 图缓存的总量约束。

## 4. 建议的后续路径

1. **缩小单卡工作集**：降低 `max_model_len`（例如 8192/12288）或历史长度，优先保住图混步的激活余量，再测 16 路。
2. **降低图捕获档位/背景路数**：冒烟只捕获 `[4,5]`；完整 16 路需要 `[16,17]` 档位，图缓存与激活都会增加，需单独评估。
3. **量化或换更大显存**：W8A8/INT8 权重可释放约 28 GiB，是最直接的路径；或使用 128 GiB 级别的卡。
4. **分部署跑**：Eager 用 0.975 跑 185（已完成），图模式用 ≤0.97 只跑 4 路；两者不能在同一 `comparison` 里对 16 路做同口径比较，报告中必须注明口径不同。
5. **不要用减少重复次数替代显存检查**：runbook 明确要求先核对空闲显存、KV 块、图捕获日志和 16 路并发占用。

## 5. 产物与复现

- 冒烟：`/workspace/m0/pcp-results/g536-smoke1/`，`G536_SMOKE_REVIEW`，verify 逐字节一致；`pcp-live-g536_smoke-run1-summary.json.xz` 与 `.sha256` 在远端。
- 0.97 失败：`/workspace/m0/pcp-results/g536-run1/`（eager trial 4 preemption）。
- 0.975 部分成功：`/workspace/m0/pcp-results/g536-run2/`（eager 185/185；graph trial 1 OOM 66 MiB）。
- 0.973：`/workspace/m0/pcp-results/g536-run3/`（graph trial 1 OOM 18 MiB）。
- 0.972：`/workspace/m0/pcp-results/g536-run4/`（graph trial 1 OOM 20 MiB）。
- 复现命令（冒烟）：

```bash
export MODEL=/home/g00649861/qwen3-30b-a3b
export EXP=/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow
export P_DEVICE=8
export HCCL_SOCKET_IFNAME=enp196s0f0
export OUT=/workspace/m0/pcp-results/g536-smoke1
bash run_g536.sh --smoke --graph-first --gpu-memory-utilization 0.97
```

- 完整运行在 0.975 下可复现“Eager 全过、Graph 第一个 C 混步 OOM”；0.972–0.973 下可复现“Graph 第一个 C 混步 OOM 18–20 MiB”。

## 6. 限制

- 只测了 Qwen3-30B-A3B BF16、单机 5 卡、TP=1/本地专家、8192+4096 固定长度；其他模型/长度/量化不适用。
- 冒烟只有 4 路、1 个种子；图模式的完整 16 路从未成功进入计时，因此没有 370 trial 的对照结论。
- 失败点都在 graph 部署的第一个 C 混步，未做逐层显存探针；18–66 MiB 的缺口属于总量约束，不是单算子归因。
- 0.97 的 eager 失败是 preemption（KV 不足），与 graph 的 OOM 是两类不同的显存压力，不能混为同一个原因。
