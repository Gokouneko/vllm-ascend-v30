# G5.14 前缀收集与广播对照：按页段合并与四层合包

日期：2026-12-24
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `f5f4c0a80`，`examples/disaggregated_prefill_v1/pcp_live_g1/G514.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g514-run1`；本地摘要 `pcp-live-g514-run1-summary.json`（980,480 B）

## 0. 结论

**`G514_REVIEW`（仅输入不可比与背景流轨迹变化）：按逻辑页表把物理相邻页合并成段（`spans`）后，四卡首轮前缀准备从 132.0 ms 降到 44.7 ms（−86.3 ms，12/12），几乎全部来自广播窗口内集合通信以外的准备时间（−92.9 ms），收集本身反而多花 4.6 ms、集合通信不变；再把每 4 层合成一个连续缓冲区（`packed`）后降到 34.7 ms（再 −10.6 ms，12/12），主要来自数据包数 28→7 后“其余包”的集合通信从 13.9 ms 降到 7.2 ms。端到端上，4096 四卡 `native→packed` 的续写停顿与 TTFT 仍分别快 20.1/21.8 ms（12/12），三轮会话差在同轮内从 `indexed` 的 +252.4 ms 收窄到 `spans` 的 +125.4、`packed` 的 +80.2 ms；2048 双卡三条 PCP 路径仍慢 9.7–11.8 ms，会话 +86.6～+197.8 ms。**

- 143 trial：20 预热 + 96 计时 + 24 独立校验 + 3 drain；115 次真实 PCP；3 个常驻组正常关闭；`prefix_match_basis=tokens`。
- 计时路径均省略历史 KV 主机摘要与新增 KV 诊断回读（`retained=56`、`checked=0`、`kv_checked=false`）；`audit` 用 packed 传输，逐层把两种新拼法与 `indexed` 按位比对（`verified_layers=28`）并回读全部 56 个新增 K/V。
- 传输：64 页按逻辑顺序合并为 **1 段或 8 段**；`indexed` 28 包 ×32 MiB、`spans` 28 包 ×32 MiB、`packed` 7 包 ×128 MiB，每张协助卡均为 896 MiB。
- 首轮前缀（右−左，ms，负数右侧更快）：
  - `indexed→spans`：warm **−86.3**（4096）/ −86.0（2048），broadcast −90.9 / −90.8，prepare −92.9 / −92.9，gather +4.6 / +4.7，collective +1.9 / +2.0。
  - `spans→packed`：warm −10.6 / −6.6，collective −7.9 / −2.9（其余包 −6.6 / −5.1，首包 −1.1 / +2.0），broadcast −8.3 / −3.0，gather −2.6 / −2.8。
  - `indexed→packed`：warm **−97.0** / −95.1。
  - 原生 `warm_ms` 约 0.002；packed 残余 +34.7 / +31.1 ms 基本是组内广播本身。
- 端到端 `native→packed`：4096 背景停顿 −20.1（12/12）、续写 TTFT −21.8（12/12）、`prime_to_last` +39.9、会话 +80.2、复用 TTFT +1.15、TPOT +0.27；2048 停顿 +11.8、TTFT +8.9、会话 +111.4、复用 +0.94、TPOT +0.51。
- 对照 `native→indexed`：4096 会话 +252.4、`prime_to_last` +143.9；2048 会话 +197.8、prime +130.4。
- 检索：所有配对 `append 12/12`、`reuse 11/11`，`lost=gained=0`。
- 离线 `g514_verify.py` 与 summary **逐字节一致**：980,480 B，sha256 `ce1fc755…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g514 --out pcp-g514.zip`，`REVISION=f5f4c0a80…` |
| 单元测试 | 524 项：**522 passed**；`test_launch_g2.py` 2 项仅在 pytest 捕获 stdout/stderr 时失败，加 `-s` 全部通过，且在 `7bfefcf1d` 同样复现，与本提交无关 |
| dry-run | `G514 seed=19886 trials=143 rules=2048:2,4096:4`，`native/indexed/spans/packed` + `audit` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 空闲 |
| 状态 | `G514_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 输入、发起卡、固定分组沿用 G5.13：D5、D6 在 D4–5 / D6–7 发起 2048，D7、D4 轮流在 D4–7 发起 4096；仅发起卡跑 8 条背景流，各 128 token。
- 四个计时路径在同一输入上各跑一次，按四路径轮换顺序，每种长度 12 组输入、每个顺位出现 3 次；每个输入另跑一次 `audit`。PCP 均使用常驻组与无补行 n6144 算子。
- 前缀路径：
  - `native`：整批，本地已有 KV，不做前缀传输。
  - `indexed`：G5.13 对照，每层用页号分别取 K、V 后拼成一层，28 包。
  - `spans`：按页表逻辑顺序合并物理相邻页，每层把各段视图直接拼接，28 包。
  - `packed`：同一页序，每 4 层拼成一个连续缓冲区，7 包。
  - `audit`：packed 传输，发起卡对两种新拼法与 `indexed` 逐层按位比对，各卡核对完整前缀摘要，复用前回读 56 个新增 K/V；不计入性能。

## 3. 首轮前缀准备的三段对比

`warm_ms` 为完整前缀准备；`broadcast` 为 28/7 次广播窗口总时长，其中 `collective` 是同步后 HCCL 广播及第二次同步的时间，`prepare=broadcast−collective` 覆盖窗口内收集调用之外的准备与同步。均为右路径中位数（ms）。

### 3.1 三路径的绝对时间

| 长度 | 路径 | warm | gather | broadcast | collective | prepare | 首包 | 其余包 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | native | 0.002 | 0 | 0 | 0 | 0 | 0 | 0 |
| 4096 | indexed | **132.0** | 2.35 | 116.1 | 20.1 | **96.0** | 6.04 | 13.93 |
| 4096 | spans | **44.7** | 6.91 | 24.6 | 21.6 | 3.09 | 8.03 | 13.83 |
| 4096 | packed | **34.7** | 4.34 | 17.2 | 14.9 | 2.41 | 7.67 | 7.20 |
| 2048 | indexed | **124.3** | 2.32 | 110.2 | 14.3 | **96.0** | 2.31 | 12.17 |
| 2048 | spans | **38.5** | 6.90 | 19.8 | 16.7 | 3.08 | 4.47 | 12.09 |
| 2048 | packed | **31.1** | 4.29 | 15.5 | 12.9 | 2.40 | 5.81 | 7.04 |

- `indexed` 的 96 ms 不在 gather（2.3 ms），而在广播窗口内每层载荷的准备/同步；把页合并成段并用连续缓冲后，这 96 ms 基本消失（`spans` 的 prepare 只有 3.1 ms）。
- 因此 `indexed→spans` 的 −86 ms 是“减少逐层拼接带来的准备开销”，不是网络更快：`collective` 反而 +1.9/+2.0 ms。

### 3.2 配对差

| 比较 | 长度 | warm | gather | broadcast | collective | prepare |
|---|---:|---:|---:|---:|---:|---:|
| indexed→spans | 4096 | **−86.3** | +4.59 | −90.9 | +1.87 | **−92.9** |
| indexed→spans | 2048 | **−86.0** | +4.66 | −90.8 | +2.04 | **−92.9** |
| spans→packed | 4096 | **−10.6** | −2.62 | −8.3 | −7.86 | −0.55 |
| spans→packed | 2048 | **−6.6** | −2.78 | −3.0 | −2.89 | −0.45 |
| indexed→packed | 4096 | **−97.0** | +1.95 | −98.6 | −5.07 | −93.6 |

- `spans→packed` 的收益主要来自“其余包”：4096 从 13.83 降到 7.20 ms（−6.6，12/12），包数从 28 减到 7；首包因为 128 MiB 更大反而慢 1.1 ms（4096）或在 2048 慢 2.0 ms。
- 合包需要更大的单块连续缓冲区（128 MiB），页表仍按逻辑顺序保留碎片页；本次 64 页在计时路径上多为 1 段（3 组输入）或 8 段（9 组），四卡 packed 有 1 组为 48 段，`audit` 另有两组为 48/59 段，说明段数取决于分配碎片程度，合包与按段拼接在这些碎片下都能工作。

## 4. 端到端时延

中位差为“右−左”，ms，负数右侧更快；`faster` 为右路径更快的输入组数（每种长度 12 组，无重复配对）。

### 4.1 4096 四卡

| 比较 | 背景停顿 | 续写 TTFT | 背景 TPOT | 复用 TTFT | prime→last | 会话 |
|---|---:|---:|---:|---:|---:|---:|
| native→indexed | −21.97 (12/12) | −21.11 (12/12) | +0.54 | +1.37 | +143.9 | +252.4 |
| native→spans | −23.71 (12/12) | −23.35 (12/12) | +0.31 | +1.33 | +56.4 | +125.4 |
| native→packed | **−20.14 (12/12)** | **−21.82 (12/12)** | +0.27 | +1.15 | **+39.9** | **+80.2** |

- 三条 PCP 路径的逐轮收益一致（约 −20～−24 ms），差别集中在首轮前缀：packed 把 `prime_to_last` 从 +143.9（indexed）压到 +39.9，会话差从 +252.4 收窄到 +80.2。
- 三轮会话仍慢 80 ms，因为一次前缀广播约 35 ms 加上复用/其他固定项，而每次续写只省约 22 ms；会话更长时才会被逐轮收益覆盖。

### 4.2 2048 双卡

| 比较 | 背景停顿 | 续写 TTFT | 背景 TPOT | 复用 TTFT | prime→last | 会话 |
|---|---:|---:|---:|---:|---:|---:|
| native→indexed | +11.00 (0/12) | +10.02 (0/12) | +0.19 | +0.90 | +130.4 | +197.8 |
| native→spans | +9.68 (0/12) | +10.78 (0/12) | +0.30 | +0.28 | +28.1 | +86.6 |
| native→packed | +11.77 (0/12) | +8.86 (0/12) | +0.51 | +0.94 | +30.7 | +111.4 |

- 双卡前向本身仍慢，三条 PCP 路径的停顿/ TTFT 都比原生高约 9–12 ms；前缀合包只影响首轮与会话，不改变这个方向。
- `spans` 与 `packed` 的会话差（+86.6 / +111.4）小于 `indexed`（+197.8），但双卡样本的会话波动较大，不宜据此区分两者。

## 5. 精度与状态

- 所有配对 `append` 12/12、`reuse` 11/11 正确，`lost=gained=0`；每长度各有 1 个输入提前泄题（D6/2048 iter1、D4/4096 iter5），复用评分排除该题。
- 输出差异：
  - 2048：`native_vs_indexed` 8/12、`native_vs_spans` 9/12、`native_vs_packed` 8/12，全部为背景流（位置多在混步 33 之后），除 D6/2048 iter1 的续写在位置 23 分叉并导致复用输入不同；PCP 之间 `indexed_vs_spans` 2/12、`indexed_vs_packed` 1/12、`spans_vs_packed` 1/12。
  - 4096：`native_vs_spans`、`native_vs_audit` 全同；`native_vs_indexed`、`native_vs_packed` 各 1/12；PCP 之间 1–2/12。
- 混步前的背景分叉出现在 2048：D6 iter2 流6@13、D5 iter5 流2@11（均早于混步），这解释了 `prefix_trajectory_changed`；4096 的 D7 iter5 流0@37 落在混步边界（ambiguous）、D4 iter5 流1@74 在混步后，构成 `audit_trajectory_changed`。
- `review_reasons=["audit_trajectory_changed","different_inputs","prefix_trajectory_changed"]` 全部来自背景流运行间非确定性或复用输入不同，不是校验失败、也没有目标丢分。
- 回读覆盖：计时路径 `retained=56`、`checked=0`、`kv_checked=false`；`audit` `checked=56`、`kv_checked=true`、`verified_layers=28`；`reuse_hit=12288`。

## 6. 判读

1. **瓶颈在逐层拼接的准备，不在集合通信**：`indexed` 的 96 ms prepare 在按页段合并后基本消失，而 collective 反而略增；这说明 G5.13 观测到的 115 ms 广播窗口里，大部分是每层载荷准备/同步，不是网络传输。
2. **页段合并是主要杠杆**：`spans` 一次减少 86 ms 首轮开销（12/12），且收集只多 4.6 ms；即使页表碎成 48/59 段（audit 中的两组），仍可正常工作。
3. **四层合包再省 10.6 ms（4096）**：收益来自把 28 包变 7 包后“其余包”的集合通信减半；首包因单块更大略慢，净收益在四卡上稳定（12/12），双卡只有 −6.6 ms。
4. **端到端仍未在短会话摊平**：同轮内 4096 会话差 `indexed` +252.4 → `spans` +125.4 → `packed` +80.2 ms，packed 的 `prime_to_last` 只多 39.9 ms；但每次续写省 22 ms，需要更长会话才能转为净收益。`indexed` 在本轮是 +252.4，而 G5.13 的同一路径是 +119.4，说明 12 组单次测量的会话差波动很大，路径排序应看同轮配对，跨轮绝对值不可直接比较。
5. **双卡方向不变**：2048 的前向本身比原生慢约 9–12 ms，前缀优化不能改变该结论；三条 PCP 路径之间差异小于会话波动，不能据此排序。
6. **限制**：单机、24 输入、每条路径每输入只测一次（无重复配对，判据只有 12 组方向）；计时路径 `same_prefix=null` 不能证明物理 KV 逐元素相同；未覆盖 8 卡、AscendC、抢占、更长会话。

## 7. 产物

- `pcp-live-g514-run1-summary.json`（980,480 B，sha256 `ce1fc755…`）
- 远端：`/workspace/m0/pcp-results/g514-run1/`（`summary.json`、`plan.json`、逐 trial 目录、各 D 服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g514/pcp-g514` 与 `f5f4c0a80…` 一致，未打本地补丁
