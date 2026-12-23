# G5.10 固定 PCP 组复用 HCCL 通信器

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `6a35af334`，`examples/disaggregated_prefill_v1/pcp_live_g1/G510.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g510-run1`；`pcp-live-g510-run1-summary.json`（198,648 B），G5.9 复核 `pcp-live-g59-run1-review.json`（110,249 B）

## 0. 结论

**`G510_REVIEW`（仅因输入不可比）：G5.9 复核把 PCP 的额外等待锁定在每轮混步结束后同步销毁 HCCL 通信器的 `teardown_ms`（约 113–122 ms）；G5.10 让物理通信器常驻后，同一算子下 `inline→resident` 的拆卸从约 85–89 ms 降到约 0.01 ms，背景最长停顿与续写 TTFT 同步下降约 81–90 ms，`mixed_ms` 与两次生成轨迹完全不变。4096 下 resident 的背景停顿与续写 TTFT 已优于旧原生（−19.7 / −21.8 ms）。剩余开销是复用首 token 的约 +101–105 ms（每轮重建逻辑 rank 与传输状态、重传前缀），以及 2048 双卡前向本身仍慢约 13 ms。**

- 87 trial：12 预热 + 72 计分 + 3 drain；59 次真实 PCP（其中计分 48）；3 个常驻组均正常关闭。
- 检索：两长度每对 `append 12/12`、`reuse 11/11`，`lost=gained=0`；`inline_vs_resident` 两条长度 `output_mismatches=0`（生成轨迹相同）。
- `review_reasons=["different_inputs"]`：D6/2048 iter1 的续写输出与原生不同导致复用输入不同（与 G5.9 同因），非性能或功能失败。
- 同算子 `inline→resident`（中位差）：2048 背景停顿 −81.5 ms、TTFT −81.1 ms、TPOT −0.80 ms；4096 背景停顿 −88.9 ms、TTFT −89.5 ms、TPOT −0.08 ms；`mixed_ms` 分别 +0.27 / +0.50 ms（基本不变）。
- 扣除 `mixed_ms` 与 `teardown_ms` 后，两条路径剩余差 −1.84 / −0.15 ms（2048）、+0.11 / −0.34 ms（4096）：inline 的全部额外等待都来自 teardown。
- `native→resident`：4096 背景停顿 **−19.7 ms**、TTFT **−21.8 ms**、TPOT −0.19 ms、`mixed_ms` −20.6 ms；2048 仍 +14.5 / +14.7 ms、TPOT +0.53 ms。
- 复用首 token（resident vs native）：2048 +101.1 ms、4096 +104.6 ms；`session_ms` +223.5 / +128.7 ms。
- 建组成本一次性：预热每个组 0.4–1.4 s；drain 释放 83–121 ms/组，均不计入计分轮。
- 离线 `g510_verify.py` 与 summary **逐字节一致**：198,648 B，sha256 `c124657e…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g510 --out pcp-g510.zip`，`REVISION=6a35af334…` |
| 单元测试 | **477 tests 全部通过（474.9 s）** |
| 环境 | `tokenizers` 就绪，`tokenizer.json` 存在 |
| dry-run | `G510 seed=19886 trials=87 rules=2048:2,4096:4`，PCP2 `((4,5),(6,7))`、PCP4 `((4,5,6,7),)` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 空闲 |
| 状态 | `G510_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 沿用 G5.9 的检索任务：D5、D6 在 D4–5 / D6–7 发起 2048 双卡；D7、D4 轮流在 D4–7 发起 4096 四卡。发起卡跑 8 条并发背景流各 128 token，协助卡唤醒后参与 PCP。
- 三臂：`native`（旧原生单卡整批，无通信器）、`inline`（n6144，每轮建组、混步返回前销毁）、`resident`（同样计算，预热建组、跨轮复用、计分结束统一释放）。两条 PCP 路径都用 Triton QKV/o_proj，gate_up 按 6144 通道两次原生线性，保留原生 down，无补行。
- 87 轮：12 预热打开三个常驻组，72 计分（每发起卡 6 组输入、覆盖三路径全部 6 种排列，每长度 12 组配对），3 drain 分别使用并关闭三组。
- 常驻组只缓存物理通信器；每轮按发起卡重建逻辑 rank 与传输状态、重传前缀并核对 KV 写回与命中；不缓存跨请求前缀，不改开启策略。

## 3. 检索与轨迹

| 长度 | `native_vs_inline` | `native_vs_resident` | `inline_vs_resident` |
|---|---|---|---|
| 2048 | append 12/12、reuse 11/11 | 12/12、11/11 | 12/12、11/11 |
| 4096 | append 12/12、reuse 11/11 | 12/12、11/11 | 12/12、11/11 |

- 所有配对 `lost=0`、`gained=0`；复用每题 `n=11`、`excluded=1`（同 G5.9，D6/2048 与 D4/4096 各 1 个提前泄题）。
- `output_mismatches`：`inline_vs_resident` 两长度均为 **0**；`native_vs_inline/resident` 2048 为 8（多为背景流），4096 为 0。
- `review_reasons=["different_inputs"]` 来自 D6/2048 iter1：续写输出与原生不同，使复用输入不同；同算子两条 PCP 之间仍逐项可比。

## 4. G5.9 复核：额外等待来自通信器拆卸

```bash
cd /vllm-workspace/g510/pcp-g510
bash run_g59-review.sh /workspace/m0/pcp-results/g59-run1 pcp-live-g59-run1-review.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| `summary_verified` | `true` |
| `status` | `G59_REVIEW` |
| 输出大小 | 110,249 B |
| sha256 | `e9c74d6fb41edeac535a369ad668b9725e4618c532fb67a77c52af91b30e58ea` |

| 长度 / 比较（原生 vs n6144） | teardown | 续写 TTFT 增量 | 减去 mixed+teardown 后 | 背景停顿增量 | 减去后 |
|---|---:|---:|---:|---:|---:|
| 2048 | +115.5 ms | +120.1 ms | **+1.32 ms** | +125.1 ms | **+1.27 ms** |
| 4096 | +117.3 ms | +89.2 ms | **+0.09 ms** | +90.7 ms | **+0.97 ms** |

- PCP 每轮混步返回前调用 `_close_link`，底层同步 NPU 并销毁 HCCL 通信器，这段在 `mixed_ms` 之外单独记为 `teardown_ms`，中位约 113–122 ms。
- 扣掉 `mixed_ms` 与 `teardown_ms` 后，G5.9 里 PCP 相对原生的额外 TTFT/停顿几乎归零（+0.09～+1.3 ms）。这与 G2.1 早先测到的立即释放 113.51 ms 一致。
- `exchange_ms` 已计入 `mixed_ms`（2048 约 18.8 ms、4096 约 41.7 ms），不再另加。

## 5. 常驻通信器的收益

中位差为"右−左"，单位 ms，负数表示右侧更快；仅配对相同前缀、相同续写输入且两侧可测的样本。

### 5.1 同算子：`inline → resident`

| 长度 | teardown | 背景停顿 | 续写 TTFT | 背景 TPOT | `mixed_ms` | 复用 TTFT | prime→last | session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | **−84.9** | **−81.5** | **−81.1** | −0.80 | +0.27 | −0.2 | −612.1 | −681.3 |
| 4096 | **−89.4** | **−88.9** | **−89.5** | −0.08 | +0.50 | +1.4 | −850.4 | −985.4 |

- 拆卸时间被消除，停顿与 TTFT 等量下降，`mixed_ms` 不变，`output_mismatches=0`：收益来自通信器生命周期，而非计算或轨迹变化。
- 扣除 `mixed_ms + teardown_ms` 后，两路径剩余差仅 −1.84/−0.15 ms（2048）、+0.11/−0.34 ms（4096），即 teardown 之外二者等价。

### 5.2 相对原生：`native → resident`

| 长度 | 背景停顿 | 续写 TTFT | 背景 TPOT | `mixed_ms` | 复用 TTFT | prime→last | session |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | +14.5 | +14.7 | +0.53 | +13.4 | +101.1 | +37.0 | +223.5 |
| 4096 | **−19.7** | **−21.8** | −0.19 | −20.6 | +104.6 | +54.2 | +128.7 |

- 4096：常驻后背景停顿与续写 TTFT 都低于旧原生，因为四卡混步前向本身快约 20.6 ms 且不再付拆卸。
- 2048：双卡前向仍慢约 13 ms，故停顿/ TTFT 仍 +14.5 ms 量级。
- 两长度复用首 token 仍 +101～105 ms：常驻只缓存物理通信器，复用每轮仍要重建逻辑 rank、传输状态并重传前缀；`session_ms` 因此仍高于原生。

### 5.3 建组与释放

| 项目 | 结果 |
|---|---|
| 预热建组 | 每组 0.4–1.4 s（D4–7 四卡 1.27–1.37 s；双卡 0.44–1.25 s），一次性 |
| 复用命中 | 后续 trial `created_trial` 指向预热组、`reused=true`、`closed=false` |
| drain 释放 | 83–121 ms/组，一次性，`groups_closed=3` |

## 6. 判读

1. **G5.9 的额外等待有确切解释**：不是分片计算或 KV 回读，而是每轮同步销毁 HCCL 通信器的约 113–122 ms teardown；扣掉后 PCP 与原生相差 <1.3 ms。
2. **常驻通信器直接回收该开销**：同算子下停顿/TTFT 随 teardown 一起下降约 85–89 ms，`mixed_ms` 与生成轨迹不变，证明因果。
3. **4096 达到用户可见收益**：resident 的背景最长停顿与续写 TTFT 已优于原生约 20 ms；2048 双卡因前向本身慢，仍略高于原生。
4. **剩余瓶颈是复用路径**：复用首 token 仍 +101～105 ms，来自每轮逻辑 rank/传输状态重建与前缀重传，值得下一轮单独定位。
5. **状态说明**：`G510_REVIEW/different_inputs` 仅因 D6/2048 iter1 续写输出不同导致复用输入不同；同算子 `inline_vs_resident` 轨迹完全一致，性能对比有效。
6. **限制**：常驻组预热与 drain 成本单列，不能据此外推线上吞吐；未覆盖 8 卡、AscendC、抢占、动态开启阈值；任务为合成取件码检索。

## 7. 产物

- `pcp-live-g510-run1-summary.json`（198,648 B，sha256 `c124657e…`）
- `pcp-live-g59-run1-review.json`（110,249 B，sha256 `e9c74d6f…`）
- 远端：`/workspace/m0/pcp-results/g510-run1/`（`summary.json`、`plan.json`、逐 trial 目录、各 D 服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g510/pcp-g510` 与 `6a35af334…` 一致，未打本地补丁
