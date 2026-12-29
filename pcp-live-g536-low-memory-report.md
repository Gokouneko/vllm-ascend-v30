# G5.36 低显存版 Qwen3-30B-A3B：Eager 与仅解码 ACLGraph 的四卡 PCP 完整对照

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `c7daf5bd58bb4d80d4d02edac68110727ebdc64c`，`examples/disaggregated_prefill_v1/pcp_live_g1/G536-memory.md`、`G536.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-30B-A3B BF16 MoE，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，`--low-memory --graph-first`，D 侧 `HCCL_BUFFSIZE=80`，低显存模式默认总显存参数 0.975
结果：`/workspace/m0/pcp-results/g536-low-run1`；摘要前缀 `pcp-live-g536-run1-summary.json`（原始 1,758,330 B，xz 190,820 B，3 段）

## 0. 结论

**`G536_REVIEW`（诊断实验预期状态）：作者新推的低显存版 c7daf5bd5 在这台 64 GiB 卡机器上完整跑通，370/370 trials 全部完成。** Graph 先部署 185/185、Eager 后部署 185/185，均记录 `G536_MEMORY_WARMUP_OK`（16 轮），`groups_closed=1`，全过程无 OOM、混步准入守卫失败、抢占或 SSE 500。显存方案在实际日志中得到确认：D4/D7 发起卡各显式 152 KV blocks = **19,456 tokens**，并且 Graph 部署中只有它们捕获 `[4,5,16,17]`、各耗约 **0.45 GiB**；纯助手 D5/D6 为 132 blocks = **16,896 tokens** 且保持 Eager、无图缓存。旧版在 0.972/0.973/0.975 的首个四卡校验试次 OOM、0.97 的 native/16 路准入失败，均未再出现。

**主要性能结果：**

- **打开仅解码 ACLGraph 带来非常大的背景解码加速。** 原始 `bg_tpot_mean_ms`：4 路背景 Eager 本地 **79.988** → Graph 本地 **23.858 ms/token**，C−A 均值 **−56.129 ms/token**（6/6 组更快）；16 路 Eager 本地 79.998 → Graph 本地 **28.290**，C−A **−51.708 ms/token**（6/6）。同样 PCP 路径开图：D−B **−56.753 / −53.022 ms/token**，均 6/6。发送前 `bg_pre16` 也大幅下降：C−A **−60.324 / −56.397**，说明整段解码区间（包括计时窗口之前）都在加速，不只是混步窗口。
- **低显存版的 Eager PCP 相对 Eager 本地已经略快。** B−A 原始 TPOT：4 路均值 **−1.132 ms/token**（4/6 组更快，中位 −1.531）；16 路 **−0.401**（3 组更快、3 组更慢，中位 −0.339），绝对量较小且高负载方向不稳。
- **Graph 下 PCP 相对 Graph 本地的 TPOT 更低且方向一致。** D−C：4 路均值 **−1.756 ms/token**（6/6 组更快，中位 −1.793）；16 路 **−1.715**（6/6，中位 −1.719）。按 runbook 主指标看，图模式下开 PCP 没有出现正的额外 TPOT 成本；两张发起卡、两档负载的方向一致。但这是相对 Graph 本地路径的原始 TPOT，不是 PCP 单独造成的全部增益。
- **图模式是否进一步降低 PCP 的影响，用差中差 `(D−C)−(B−A)` 看只是小幅、且口径敏感。** 原始 TPOT 差中差均值 **−0.624 / −1.315 ms/token**（4 路 3 快 3 慢、中位 −0.113；16 路 4 快 2 慢、中位 −1.356），方向为 Graph 下 PCP 的相对效果更偏负；16 路更一致，但量级只约为开图总收益的 2.5%，4 路仅一半组同向。扣发送前基线的 `full_adjusted_tpot_ms` 差中差反而是 **+0.605 / +0.136**（均 3 快 3 慢），不支持“图模式进一步显著压低 PCP 的校正 TPOT 成本”。因此可确认的是“开图大幅降低 TPOT、Graph 下 PCP 相对本地小幅更快”；对 PCP 额外成本的相对缩小只能判为原始均值上有小幅、非全组稳定的信号，不能夸大。
- **PCP 的削峰与续写时延收益在两套模式都稳定保留。** 同模式 PCP 对本地：背景峰值均值约 **394 → 180 ms**，Eager B−A **−214.09 / −214.49 ms**、Graph D−C **−214.55 / −214.78 ms**（均 6/6）；append TTFT 降约 **212 ms**（B−A −212.54/−211.79、D−C −211.95/−213.96，均 6/6）；`warm+TTFT` 降约 **160 ms**（B−A −160.00/−159.21、D−C −160.07/−161.99，均 6/6）。Graph 自身还把 append TTFT / `warm+TTFT` 相对同路径 Eager 再缩短约 **57–58 ms**（C−A、D−B 均 6/6），但 PCP 与图加速的作用在 TTFT 上近似可加：开图前后 PCP 的 TTFT 降幅只差 +0.59（4 路）与 −2.17 ms（16 路）。
- **目标精度无损、图模式没有改变目标 token。** 两套部署的计时臂 append/reuse 评分均正确，无 `lost/gained/both_wrong`。Graph 相对 Eager 的判分样本：append **24/24 both_correct、changed=0**，reuse 有效 **8/8 both_correct、changed=0**（C−A、D−B 都如此）；Graph 的 16 路六条臂全部与同路径 Eager 输出相同，4 路只在种子 39992 的少量**背景流**上出现首差下标 81，目标输出不变。PCP 对本地仍有种子 39987（两 owner、两负载、两种模式）append 下标 20 / reuse 下标 7 的数值路径差异，且每臂每种负载仍有 8/12 例 `reuse_leaked` 使 reuse 评分大多被排除，详见 §4。

## 1. 新版改动、前置检查与运行

作者提交 `c7daf5bd5` 相对 `c905ba0ae` 修改 18 个文件，核心为 `g536_config.py`、`g536_worker.py`、`g536_readback.py`、`g5_worker.py`、`g536_failure.py` 与验证器/测试：

| 项目 | 低显存实现及本轮实际证据 |
|---|---|
| D KV 预算 | 新参数 `--kv-cache-memory-bytes`。owner D4/D7 = **1,912,602,624 B** = 152 blocks × 12 MiB；helper D5/D6 = **1,660,944,384 B** = 132 blocks。日志实际 `NPU KV cache size`：D4/D7 **19,456 tokens**，D5/D6 **16,896 tokens**；block=128 token、每 token 48 层 BF16 KV=96 KiB。 |
| 图捕获 | `memory.owners=[4,7]`；仅发起卡 D4、D7 在 graph 部署使用 G536Worker 的 FULL_DECODE_ONLY，捕获 `[4,5,16,17]`，每卡拉起图约 **0.45 GiB**。D5/D6 在 graph 部署强制 Eager、captured=[]、无图重放；整个 Eager 部署四张 D 均为 Eager、无图内存。 |
| 审计副本 | 审计/关组臂 `readback.reference_storage=cpu`、`checked_tensors=96`、`retained_tensors=96`、`kv_checked=true`；计时 PCP 臂为 `no_readback`、`reference_storage=none`、retained/checked=0。真实 KV 仍驻留设备，CPU 只保存延迟比较的参考副本。 |
| HCCL | `memory.hccl_mb=80`，两套 D 进程均使用 `HCCL_BUFFSIZE=80`，为重点64 MiB广播保留缓冲余量（相对默认200 MB的理论下降不等于已测峰值降幅）。 |
| 总显存参数 | `gpu_memory_utilization=0.975`；P 卡沿用自动估算并保持 Eager。D 卡 KV 容量由显式字节预算固定，不随该比例细微变化。 |

| 检查 | 结果 |
|---|---|
| 代码/打包 | 最新分支 `c7daf5bd58bb4d80d4d02edac68110727ebdc64c`；本地 `pcp-g536-low-memory.zip` **1,327,442 B**，sha256 `c477e0c9…bfa6b0`；上传到全新 `/vllm-workspace/g536-low-memory` 解压，容器 `REVISION` 与 commit 完整 SHA 一致，未改实验代码。 |
| 模型检查 | `run_g536.sh --check-model` 通过：Qwen3-30B-A3B BF16，qwen3_moe，48 层，32 query / 4 KV heads，hidden 2048，head_dim 128，128 experts/top-8，16 分片权重，checkpoint 与 G5.35 一致。 |
| 全量单测 | **785 passed，3 warnings，994.65 s（16:34），退出码 0**，`unit.err` 为空；含作者新增低显存/失败诊断/CPU回读测试。 |
| dry-run | 退出码 0，未占卡。显示 `G536 order=graph,eager total_trials=370 decode_sizes=[4,5,16,17]`；`Low memory: owners=[4,7] owner_blocks=152 helper_blocks=132 block_bytes=12582912 D_HCCL_BUFFSIZE=80 audit_reference=cpu`；两次 `PCP4 ((4,5,6,7),)`，每套185（16预热+144计时+24审计+1 drain）。 |
| 预演命令 | 0.975；prefiller 与 D 均带该值；Graph 部署 d4/d7 非 Eager、带 `FULL_DECODE_ONLY` 与捕获档位，d5/d6 `--enforce-eager`；Eager 部署 d4–d7 全部 Eager；四 D 的 KV 字节、HCCL 配置与 runbook 一致。 |
| 正式运行 | 从 Host `HCCL_SOCKET_IFNAME=enp196s0f0`、`MODEL=/home/g00649861/qwen3-30b-a3b` 启动；约 **10:05:50–11:40:32 CST，共约94分42秒**。Graph 约30分钟试验、Eager约51分36秒，其余为两次服务加载/切换及最终校验/压缩。 |
| 状态/规模 | 顶层 `G536_REVIEW`（诊断退出码 1，预期）；`trials=370`、`deployment_order=["graph","eager"]`、`smoke=false`。每套 `trials=185`、`pcp_trials=81`、`warmup_trials=16`、`timing_trials=144`、`audit_trials=24`、`drain_trials=1`、`groups_closed=1`。 |

**重要观察：** `deployments.graph.status` 与 `deployments.eager.status` 字符串仍为 `G535_REVIEW`（复用旧 summarizer 的标签），`comparison`/顶层 verify 正确标为 G536；两套 `review_reasons` 长度 graph=64、eager=67，且 `diagnostic_only` 在列，说明这不是性能或精度 PASS，所有结论为诊断性 REVIEW。

## 2. 四臂绝对时延（配对所用均值）

汇总组由 `comparison.arms` 定义：**A=`eager_native`、B=`eager_pcp`、C=`graph_native`、D=`graph_pcp`**。在 `deployments.eager`/`graph` 内部，A/B/C 仍指各自部署的 native/warm/pcp；顶层四母组不含 warm（warm 用于部署内负对照与完整性）。下表为 `comparison.by_background[负载].timing.*.mean_ms`，TPOT 及校正值 ms/token，其余 ms。

| 背景 | 指标 | A Eager 本地 | B Eager PCP | C Graph 本地 | D Graph PCP |
|---:|---|---:|---:|---:|---:|
| 4 | `bg_tpot_mean_ms` | 79.988 | 78.855 | **23.858** | **22.102** |
| 4 | `bg_pre16_ms` | 77.511 | 78.786 | 17.187 | 17.234 |
| 4 | `full_adjusted_tpot_ms` | 2.477 | 0.069 | 6.671 | 4.868 |
| 4 | `bg_peak_mean_ms` | 394.410 | 180.323 | 394.028 | 179.482 |
| 4 | `bg_post_mean_ms` | 77.467 | 77.712 | 21.541 | 21.439 |
| 4 | `append_ttft_ms` | 472.549 | 260.010 | 414.777 | 202.825 |
| 4 | `warm_plus_ttft_ms` | 472.551 | 312.552 | 414.779 | 254.714 |
| 16 | `bg_tpot_mean_ms` | 79.998 | 79.597 | **28.290** | **26.575** |
| 16 | `bg_pre16_ms` | 77.427 | 78.870 | 21.029 | 21.021 |
| 16 | `full_adjusted_tpot_ms` | 2.571 | 0.727 | 7.261 | 5.553 |
| 16 | `bg_peak_mean_ms` | 395.803 | 181.310 | 395.318 | 180.542 |
| 16 | `bg_post_mean_ms` | 77.485 | 78.743 | 26.521 | 26.490 |
| 16 | `append_ttft_ms` | 473.456 | 261.667 | 417.510 | 203.555 |
| 16 | `warm_plus_ttft_ms` | 473.458 | 314.253 | 417.513 | 255.518 |

直接可读出的量级：Eager 下背景每 token 约80 ms，开图后约24 ms（4 路）/28 ms（16 路）；16 路高并发使 Graph 原始 TPOT 比4路高约4.4 ms，而两档 Eager 都稳定在80 ms。PCP 在两套模式下都把峰值从约394 ms压到约180 ms、把续写 TTFT 从约473 ms降到约203–262 ms；`bg_post_mean` 在 Graph 下约21–26 ms，相对同模式本地几乎持平。

## 3. 配对差、差中差与分卡

`comparison.by_background[负载].timing.*.delta_ms` 的差值为右−左，负值表示后者更低；每个种子先平均两 owner、两重复，n=6，两个负载 `matched_seeds=[39987…39992]`、`excluded_seeds={}`、所有指标 `missing_seeds=[]`。括号为该方向的 `更快/更慢` 组数；新版 G536 统计未在 delta 中发布 `faster_twice`，本报告不补造该计数。

| 背景 | 指标（ms 或 ms/token） | B−A：Eager 开 PCP | D−C：Graph 开 PCP | C−A：本地开图 | D−B：PCP 开图 | **差中差 (D−C)−(B−A)** |
|---:|---|---:|---:|---:|---:|---:|
| 4 | `bg_tpot_mean_ms` | −1.132（4/2） | **−1.756（6/0）** | **−56.129（6/0）** | **−56.753（6/0）** | **−0.624（3/3）** |
| 4 | `bg_pre16_ms` | +1.275（2/4） | +0.046（0/6） | −60.324（6/0） | −61.552（6/0） | −1.229（4/2） |
| 4 | `full_adjusted_tpot_ms` | −2.407（6/0） | −1.802（6/0） | +4.194（0/6） | +4.799（0/6） | **+0.605（3/3）** |
| 4 | `bg_peak_mean_ms` | **−214.087（6/0）** | **−214.547（6/0）** | −0.381（5/1） | −0.841（6/0） | −0.460（5/1） |
| 4 | `bg_post_mean_ms` | +0.245（3/3） | −0.102（5/1） | −55.926（6/0） | −56.273（6/0） | −0.347（3/3；中位 +0.294） |
| 4 | `append_ttft_ms` | **−212.539（6/0）** | **−211.952（6/0）** | **−57.772（6/0）** | **−57.185（6/0）** | +0.587（3/3） |
| 4 | `warm_plus_ttft_ms` | **−159.999（6/0）** | **−160.065（6/0）** | −57.772（6/0） | −57.838（6/0） | −0.066（4/2；中位 −1.441） |
| 16 | `bg_tpot_mean_ms` | −0.401（3/3） | **−1.715（6/0）** | **−51.708（6/0）** | **−53.022（6/0）** | **−1.315（4/2）** |
| 16 | `bg_pre16_ms` | +1.443（1/5） | −0.008（2/4） | −56.397（6/0） | −57.848（6/0） | −1.451（5/1） |
| 16 | `full_adjusted_tpot_ms` | −1.844（6/0） | −1.707（6/0） | +4.690（0/6） | +4.826（0/6） | **+0.136（3/3）** |
| 16 | `bg_peak_mean_ms` | **−214.492（6/0）** | **−214.776（6/0）** | −0.484（3/3） | −0.768（5/1） | −0.284（4/2） |
| 16 | `bg_post_mean_ms` | +1.259（1/5） | −0.031（3/3） | −50.964（6/0） | −52.253（6/0） | −1.290（5/1） |
| 16 | `append_ttft_ms` | **−211.789（6/0）** | **−213.955（6/0）** | **−55.946（6/0）** | **−58.112（6/0）** | −2.166（5/1） |
| 16 | `warm_plus_ttft_ms` | **−159.205（6/0）** | **−161.994（6/0）** | −55.946（6/0） | −58.735（6/0） | −2.789（5/1） |

### 3.1 读法：原始 TPOT 的图收益与 PCP 的小幅相对变化

- 原始 `bg_tpot_mean_ms` 的 Graph 主效应远大于所有 PCP 对比：C−A 与 D−B 都约 −52…−57 ms/token，全部种子同向。`bg_pre16` 与 `bg_post` 同样下降约 **51–62 ms/间隔**，因此 Graph 的收益覆盖发送前、混步以及后续普通解码，不是只影响 PCP 混步窗口。
- B−A 的 4 路中位 −1.531、16 路中位 −0.339；D−C 的 4/16 路中位 −1.793/−1.719。**Graph 下 D−C 在两档负载全部 6/6 更负、更快，方向一致性优于 Eager 的 B−A**。这说明低显存 Eager 中 PCP 的小幅相对优势在图模式下没有丢失，16 路下更明显。
- 但 4 路的原始差中差均值 −0.624 是由 3 组负、3 组正组成，中位仅 −0.113；16 路 −1.315 为4快2慢、中位−1.356，相对更一致。两者绝对量仅约 Graph 总 TPOT 降幅的1–2.5%。稳健结论是“**Graph 原生和 Graph PCP 都大幅低于 Eager；Graph 下 PCP 相对本地略快**”，而不是“PCP 额外开销被图模式消除了数十毫秒”。
- `full_adjusted_tpot_ms = bg_tpot_mean_ms − bg_pre16_ms`，只是扣各自发送前基线的诊断量。Eager B−A 校正差 −2.407/−1.844 全部6组为负，Graph D−C −1.802/−1.707 也全部6组为负；两者差中差却为 +0.605/+0.136（均3/3）。由于 Graph 的 `pre16` 已从约78 ms降到17–21 ms，Graph 的原始全程均值23.9–28.3 ms高于其自身 pre16，导致 `full_adjusted` 数值反而为正且比 Eager 大。**评价图模式对整体 TPOT 的净效果应看原始全程值（显著改善）；评价 PCP 在 Eager 的校正差负值较大、而 Graph D−C 也为负但幅度较小；用 full_adjusted 的差中差不能证明图模式额外降低了 PCP 成本。**

### 3.2 发送后间隔、削峰与 TTFT

- **PCP 的两项主收益不依赖图模式。** B−A 与 D−C 的峰值降幅都在 −214 ms 左右，TTFT 降幅约 −212 ms，`warm+TTFT` 约 −160 ms；两套模式、两档负载全部 6/6 且量级几乎一致。Graph 对峰值本身贡献很小（C−A −0.381/−0.484，方向不稳定），主要削峰来自 PCP。
- **Graph 对所有路径的首 token 也有约 56–58 ms 的加速。** C−A 与 D−B 的 TTFT、`warm+TTFT` 均 6/6 减少；16 路 D−B 比 C−A 多约1.9–2.1 ms。PCP 对图模式 TTFT 的相对作用没有明显变弱：差中差 +0.587 ms（4 路，3/3，实际上 PCP 的 TTFT 优势略小0.6 ms）与 −2.166 ms（16路，5/1，略微更大），量级都很小。
- **Graph 消除了 PCP 在续写后的轻微背景拖慢。** Eager 的 `bg_post_mean` B−A 为 +0.245 ms（4路3快3慢）与 +1.259 ms（16路1快5慢）；Graph 的 D−C 为 −0.102（4路5快1慢）与 −0.031（16路3快3慢），几乎为零或略优。差中差 −0.347/−1.290 ms，4路符号仍混合（中位+0.294），16路5/1且中位−1.081更支持 Graph 下 PCP 后段不再变慢。但这只是背景解码间隔的诊断量，不应与TTFT/PCP削峰相加。

### 3.3 分发起卡

| 背景 | owner | A/B/C/D 原始 TPOT 均值 | B−A | D−C | 差中差 (D−C)−(B−A) | C−A | D−B | B−A TTFT | D−C TTFT |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | D4 | 80.884 / 79.912 / 23.913 / 22.166 | −0.972 | −1.747 | −0.775（2/4） | −56.971 | −57.746 | −212.515 | −211.234 |
| 4 | D7 | 79.091 / 77.798 / 23.803 / 22.037 | −1.292 | −1.765 | −0.473（4/2） | −55.288 | −55.761 | −212.562 | −212.670 |
| 16 | D4 | 79.931 / 80.082 / 28.429 / 26.665 | +0.151 | −1.764 | −1.915（5/1） | −51.502 | −53.417 | −211.856 | −215.277 |
| 16 | D7 | 80.065 / 79.112 / 28.150 / 26.484 | −0.953 | −1.667 | −0.714（4/2） | −51.914 | −52.628 | −211.722 | −212.633 |

- 两个 owner 在两种负载、两种模式下，**D−C 原始 TPOT 全部为负，每组 6/6 更快**（D4 −1.747/−1.764、D7 −1.765/−1.667）；Graph 的总加速 C−A/D−B 也在两卡都约 −51…−58 ms/token 且全部6/6。
- 原始差中差在两 owner、两负载的均值全为负，但 4 路 D4 仅 2/6 组更快且中位为正，4 路 D7/16路两卡分别4/2、5/1、4/2。16 路 D4 的 Eager B−A 实际是 +0.151（3快3慢），Graph D−C −1.764（6/6），是“图下 PCP 相对更有利”最清楚的格；D7 的 Eager B−A −0.953 较大，因此差中差缩小到−0.714。
- 各 owner 的 adjusted TPOT D−C：D4 −1.826/−1.747、D7 −1.779/−1.668，均6/6为负；但 adjusted 差中差 D4 +1.113/−1.352（方向随负载反转），D7 +0.097/+1.625，不能声称图模式在扣除基线后一致优于 Eager 的 PCP 相对效果。TTFT 两卡所有 PCP/开图对比均6/6改善，后段 `bg_post` 的 Graph D−C 在D4为−0.088/−0.111、D7为−0.115/+0.049，仍以接近零/小负为主。

## 4. 输出、缓存复用与链路校验

- **全部计时臂及审计臂评分正确。** 两套部署、每档负载12个 case（两 owner各6、共享种子39987–39992）；每臂 `append` 12/12 正确、`reuse` 12/12 正确；所有配对 `both_wrong=0`、`lost=0`、`gained=0`，无 `no_correct_reference`。顶层四母组的 `comparison.by_background[*].paired_scores`：B−A、D−C 的 append n=24、both_correct=24、excluded=0；reuse n=4、excluded=20、both_correct=4、lost/gained=0。C−A、D−B 的 append n=24 both_correct24、changed=0；reuse n=8 excluded16、both_correct8、changed=0。
- **低显存缓存复用行为正确。** 所有计时/审计臂 `reuse_hit=12288`（8192历史+4096续写），两模式一致。PCP/审计使用 packed 广播 `data_calls=12`、`data_bytes=805,306,368`（768 MiB）；计时PCP参考存储none、retained0、checked0为预期，24个独立审计臂每臂CPU保存96个张量、回读并校验96个，`verified_layers=48`、`kv_checked=true`，两套各负载均一致。关组臂也 checked96、kv_checked true、四链路 reused=true/closed=true；Graph 释放约95–122 ms、Eager约89–125 ms，未遗留进程。
- **低显存复用泄漏仍是实际排除项。** 每种模式、每种负载的每个计时臂（native/warm/pcp 各两次）和 audit，都有 **8/12 例 `reuse_leaked=true`**；相同 seed 在同组各臂对称出现，是模型生成基线而非仅 PCP 引入。因此同路径同输入配对的 reuse 有效只有4/12，local对PCP的有效只有2/12；`reuse_excluded`、`reuse_leaked` 进入两套 `review_reasons`。它不等于答错，但使多数 reuse 评分失去区分力，不能称全量 reuse 验证通过。
- **原生/预热路径与 PCP 的已知目标轨迹差异复现。** 在两套模式、两档负载下，种子 **39987**、D4/D7 两个 owner 的本地或 warm 对 PCP，append 输出首差都在下标 **20**，reuse 首差在下标 **7**；各 PCP 的两次重复及 audit 对 PCP 的目标输出一致，差异可重复但 append/reuse 仍均判正确。它导致 native/warm 对 PCP 的 `trajectory_changed`、2/12例 `reuse_different_inputs` 及 reuse 排除，也解释了两套共有的 REVIEW 原因；与 G5.35 低显存前观察一致，不是新低显存模式的回归。
- **Graph 与 Eager 的目标输出逐 token 相同。** `deployments.graph.cases[].vs_eager` 逐臂比较：16 路六条计时臂（native/warm/pcp 各两重复）全部 `same_outputs=true`、无首差；4 路仅种子39992出现背景流差异，首差下标81，分别涉及 native1/warm1/warm2/pcp1/pcp2的1–2/12例，全部 `first_changes.turn='bg'`，append/reuse目标首差为0。Graph 内部 pcp1/pcp2、audit对PCP的少量 `output_mismatches` 也全部是同一背景流抖动；Eager内部4路 native/warm/pcp重复也有1–2例背景抖动。两模式的目标 correctness 与 changed=0 因而并非背景逐位确定，只是目标无分叉。

## 5. 图回放与低显存运行时证据

- **图确实捕获并实际回放。** `execution.graph` 有185条完整记录（index0–184），全部 `effective_mode=FULL_DECODE_ONLY`、`captured=[4,5,16,17]`；每次记录的 `before`/`after` 中 `steps>0` 且 `replays==steps`，没有零步、缺图、未回放或补档。所有记录的 `prime_tokens=1`、`reuse_tokens=128`；`mixed_tokens=4100`对应4路背景（4096+4）、`4112`对应16路（4096+16）。示例 trial0：before4 steps/replays32/32，after5=31/31、4=59/59；trial8 owner4同理。全部记录通过 `g536_verify.py` 的运行时与回放检查。
- **Eager 对照零回放。** `execution.eager` 185条全部 `effective_mode=NONE`、`captured=[]`，before/after所有 `replays=0`；两套 owner分布一致（D7 93、D4 92条记录，含预热/计时/审计/drain），无静默回退或伪回放。
- **显存设计实际生效。** Graph 部署 `/graph/d4.log` 与 `d7.log` 为 `enforce_eager=False`、`kv_cache_memory_bytes=1912602624`，实际KV 19456 tokens并各耗时约1–2 s捕获0.45 GiB；`d5.log`、`d6.log` `enforce_eager=True`、显式KV=1660944384、实际16896 tokens，无图捕获。Eager 部署四D全部`enforce_eager=True`，D4/D7 KV19456、D5/D6 KV16896，无图缓存。全部D日志首尾与关键错误扫描无 `NPU out of memory`、EngineCore fatal、SSE500或准入守卫；实验圆满越过旧版最早在 trial001 助手前向/前缀传输的 OOM，并在16路native、PCP、计时及独立审计持续运行185轮。
- **运行完整性。** Graph预热门禁 `G536_MEMORY_WARMUP_OK mode=graph trials=16`、Eager同名 `mode=eager` 均出现；Graph `graph/`与Eager `eager/`最终各有185个trial目录（000…184），根目录状态`G536_REVIEW`。正式进程退出码1属诊断预期；无显存不足或其他运行诊断错误项。

## 6. 离线复核、哈希与限制

- `python3 -B g536_verify.py /workspace/m0/pcp-results/g536-low-run1` 独立从370轮原始记录重算，退出码 **1**（REVIEW预期），`recheck.err`为空，输出`recheck.json`1,758,330 B。`json.loads`对象树**完全相等**（`a==b`为True），数值/列表/计数/内存字段无差异；字节比较有16处差异，全部是`deployments.(graph|eager).by_background.*.pairs.*.changed`的字典键顺序（Counter键顺序随Python哈希种子变化，`append/reuse/bg`次序不同），不影响语义。因此本轮同样不能声称`cmp`逐字节相同，但可确认逐字段重算一致；发布摘要取原始`summary.json`，没有用重算结果替换。
- 原始 `summary.json`：1,758,330 B，sha256 `d6130c7b6ed054caaf21796d09c60d9320529d11a32d41a10625328681d6619e`；`recheck.json`同长度，sha256 `fdec429b6ee87aa7a5ac205c03be19338058ca4e0f9643feb708423a3eb2fd8d`。
- 清单 `pcp-live-g536-run1-summary.json.sha256`（199 B）两行均匹配：原始摘要 `d6130c7b…d6619e`；压缩归档 `pcp-live-g536-run1-summary.json.xz` **190,820 B**，sha256 `b162e26b6419f4ca91700a298649ee678b8f15f6d592d0cd403a3c3f5b33a78c`。超过75,000 B阈值，分三段：

| 分段 | 长度 | SHA-256 |
|---|---:|---|
| `.xz.part01` | 75,000 B | `1b881a0b4f746e42e0a3819af6edddc466b1ac02050051f74441939b9295f899` |
| `.xz.part02` | 75,000 B | `d6c86d43b7dcb2ad7488181eab0976700a1aaab204dafe66f46c494c602701ea` |
| `.xz.part03` | 40,820 B | `0cf141351b9683d75e8e12085492f09310970a118be9695edf26c07d6be27f07` |

本地取回三段后拼接：总长190,820 B、sha256与清单压缩行一致；`lzma.decompress`得1,758,330 B、sha256与清单原始行及远端原始摘要一致。

- **限制。** 单一机器、Qwen3-30B-A3B BF16（每卡~56.9 GiB完整权重）、D4–7/P8、每套一次部署顺序graph→eager（独立重启）；两档背景负载、两owner、6共享种子，每负载n=6。测量为低显存配置（显式KV字节、仅owner捕获、CPU审计副本、HCCL80），不能与旧版不同通信/KV预算/诊断副本生命周期的Eager数字直接拼接；原始TPOT的Graph收益是总体现象，不等于能归因到某一层或某一MoE算子。REVIEW中reuse泄漏与PCP数值轨迹差异仍需作者判定是否满足任务级精度验收；匹配的 `reuse_hit` 与审计96张量均通过，且Graph目标输出不变的结论仅限本轮输入。

## 7. 产物

- `pcp-live-g536-low-memory-report.md`（本报告）。
- `pcp-live-g536-run1-summary.json.xz.part01`（75,000 B）、`.part02`（75,000 B）、`.part03`（40,820 B），按顺序拼接为 `pcp-live-g536-run1-summary.json.xz`（190,820 B，sha256 `b162e26b…33a78c`）。
- `pcp-live-g536-run1-summary.json.sha256`（199 B），原始与压缩哈希均匹配；原始摘要sha256 `d6130c7b…d6619e`。
- 实验机原始证据保留在 `/workspace/m0/pcp-results/g536-low-run1/`：`summary.json`、`recheck.json`、`graph/`（185 trials、图执行回执与日志）、`eager/`（185 trials与日志）、各分段、预演/单测保存在 `/vllm-workspace/g536-low-memory/`。未修改代码或原始数据；结果分支`pcp/results`。
