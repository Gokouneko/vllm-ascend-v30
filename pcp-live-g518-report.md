# G5.18 固定 AllGather 下默认投影与 n6144 的对照

日期：2026-12-24
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `d71c8a3b4`，`examples/disaggregated_prefill_v1/pcp_live_g1/G518.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g518-run1`；摘要 `pcp-live-g518-run1-summary.json.xz`（91,528 B）

## 0. 结论

**`G518_REVIEW`：把 KV 交换固定为每层一次 AllGather 后，默认线性投影（stock）在四卡上比原生少 64.34 ms 背景最长停顿、64.71 ms 续写 TTFT、64.29 ms 混步（均 12/12、两次配对 12/12），比沿用 n6144 的 tuned 再快约 4 ms（stock→tuned +4.10 / +4.57 / +3.17，方向 0/12，即 tuned 每次都慢）；双卡默认投影同样比原生快 6.71 / 5.68 ms（12/12、11/12），tuned 仍慢约 3.8–4.0 ms。n6144 没有换来更好的输出一致性：四卡 D4 第 5 组两条 stock 都在续写第 28 位与 native/tuned 不同，双卡 D6 第 1 组两条 tuned 都在续写第 23 位与 native/stock 不同，各为 1/12 组的单个 token 翻转，方向相反且不可归因于某一类算子。全程 TPOT（四卡默认投影 −0.24，波动 1.0/0.7）与三轮会话（+29.2，波动 165/100）仍在重复波动内，不能判为收益或退化。**

- 215 trial：20 预热 + 144 计时（24 组输入 × 3 路径 × 2 次，6 种排列镜像）+ 48 独立校验 + 3 drain；真实 PCP 计时与校验各占总轮次主体，3 个常驻组正常关闭。
- 三条路径：`native`（发起卡本地混步、2056/4104 行）；`stock`（固定分组 PCP、1032/1024 行、全部默认投影）；`tuned`（同 stock，但 qkv/out 用批量不变 Triton、gate_up 按输出维拆 6144 列后拼接，down 默认）。两条 PCP 路径都是每层一次 `HcclAllGather`、每卡 28 次 KV 调用、56 次显式同步，共享四层前缀合包与 1 ms 轮询。
- 投影替换计数逐卡核对：native、stock 的 qkv/out/gate/down 全为 0；tuned 每卡 qkv、out、gate 各 28 次、down 0，`gate_impl=n6144`。24 轮 audit 用 `batched` 回读 56 个新增 K/V 并核对 28 层前缀与分片顺序。
- 每个输入先对同一路径两次取均值再配对，`faster_twice` 要求两对都更快；离线 `g518_verify.py` 与 summary **逐字节一致**：838,898 B，sha256 `b1e069ff…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g518 --out pcp-g518.zip`，`REVISION=d71c8a3b4…` |
| 单元测试 | **564 tests 全部通过（566.0 s）** |
| 预检 | Triton qkv/out/gate 在 M=1024/1032/2056/4104 全部通过；n6144 gate 预检通过；HCCL AllGather 符号与 BF16 解析通过，实际通信在预热轮验证 |
| dry-run | `G518 seed=19886 trials=215 rules=2048:2,4096:4`，20 warm-up / 144 timing / 48 audit / 3 drain |
| 设备 | P=NPU8，D=NPU4–7；运行时 NPU4–7 空闲（NPU0–1 有其他用户的 sglang，未触碰） |
| 状态 | `G518_REVIEW`（退出码 1，预期） |

## 2. 三路径与投影替换

| 路径 | 行数（发起卡/协助卡） | qkv | out | gate | down | gate_impl |
|---|---|---:|---:|---:|---:|---|
| native | 2056 / 4104，无协助卡 | 0 | 0 | 0 | 0 | original |
| stock | 1032 / 1024 | 0 | 0 | 0 | 0 | original |
| tuned | 1032 / 1024 | 28 | 28 | 28 | 0 | n6144 |

- 替换次数取自 `cases[].arms[slot].linear.by_device`，四卡时 D4/D5/D6 各 1024 行、D7 1032 行；双卡时 D4/D6 为发起卡 1032 行、D5/D7 为 1024 行。
- 两条 PCP 路径的 KV 交换完全相同（28 次调用、56 次同步），因此 stock→tuned 只反映整套投影的差异，不能拆分 QKV、O 或 gate_up 的单独作用。

## 3. 时延：默认投影保留并略超过上轮收益

中位差为右−左（ms，负数右更快），括号为 `faster`/`n`，`twice` 为 `faster_twice`。

### 3.1 4096 四卡

| 指标 | native→stock | stock→tuned | native→tuned |
|---|---:|---:|---:|
| 背景最长停顿 | **−64.34**（12/12，twice 12） | **+4.10**（0/12） | −60.09（12/12，twice 12） |
| 续写 TTFT | **−64.71**（12/12，twice 12） | **+4.57**（0/12） | −58.92（12/12，twice 12） |
| 混步前向 | **−64.29**（12/12，twice 12） | **+3.17**（0/12） | −61.20（12/12，twice 12） |
| 窗口 16 间隔增量 | −3.74（12/12，twice 12） | +0.31（1/12） | −3.41（12/12，twice 11） |
| 背景 TPOT | −0.24（8/12，twice 3） | +0.07（5/12） | −0.44（7/12，twice 7） |
| 三轮会话 | +29.17（5/12） | +7.97（5/11） | −39.22（7/12） |

- 绝对中位数：停顿 138.30 → 74.19（stock）→ 78.42（tuned）；TTFT 173.52 → 110.03 → 115.46；混步 123.24 → 58.84 → 62.20。
- 两张发起卡方向一致：D4 stock 停顿 −64.06 / TTFT −64.71，D7 −64.67 / −64.10；tuned 的额外成本 D4 +4.12/+3.48、D7 +4.10/+4.57。
- 重复波动：native 停顿 0.67、stock 0.63；TTFT native 2.05、stock 1.89。−64 与 +4 都远大于波动。
- `tuned` 相对原生与 G5.17 的 gather 臂同源（同 n6144、同 AllGather），本轮复现 −60.09/−58.92，与上轮 −59.44/−59.50 一致。

### 3.2 2048 双卡

| 指标 | native→stock | stock→tuned | native→tuned |
|---|---:|---:|---:|
| 背景最长停顿 | **−6.71**（12/12，twice 12） | **+3.81**（0/12） | −2.92（12/12，twice 10） |
| 续写 TTFT | **−5.68**（11/12，twice 11） | **+3.99**（3/12，twice 1） | −2.17（9/12，twice 5） |
| 混步前向 | **−6.44**（12/12，twice 12） | **+2.93**（0/12） | −3.48（12/12，twice 12） |
| 窗口 16 间隔增量 | −0.26（10/12，twice 8） | +0.18（3/12） | −0.11（9/12，twice 5） |
| 背景 TPOT | −0.16（6/12） | +0.09（6/12） | −0.14（6/12） |
| 三轮会话 | −11.46（6/12） | +102.88（5/11） | +40.62（4/11） |

- 绝对中位数：停顿 76.48 → 70.10 → 73.59；TTFT 110.84 → 104.67 → 108.89；混步 62.95 → 56.33 → 59.20。
- 分卡：D5 stock −5.77/−4.69、D6 −7.07/−6.88；tuned 额外成本 D5 +4.36/+3.46、D6 +3.45/+4.24。两张卡方向一致，不再是 G5.16 的“一卡持平一卡偏慢”。
- 双卡默认投影的收益（−6.7 ms）大于 G5.17 的 n6144 臂（−2.69 ms），说明 n6144 的固定成本在短长度上占比更高。
- 重复波动：native 停顿 0.45、stock 0.60；TTFT native 2.50、stock 2.69；tuned 的 +3.8 仍大于波动，−6.7 也是。

## 4. 首 token 与交换分解

4096 右−左中位差（ms）。

| 段/项 | native→stock | stock→tuned |
|---|---:|---:|
| 前缀准备 `warm_ms` | +22.72（0/12） | −0.02 |
| 其中广播窗口 | +10.56 | −0.00 |
| 其中集合通信 | +8.65 | −0.01 |
| 输入 ID 交换 | +1.15 | +0.76（0/12） |
| KV 交换 `kv_exchange` | +8.86 | +0.46 |
| 交换合计 `exchange` | +10.22 | +1.13 |
| 混步扣除交换 | **−74.92**（12/12） | +2.02（0/12） |
| 客户端→进混步 | +0.51 | +0.32 |
| 进混步→前向开始 | +0.18（1/12） | **+0.56（0/12）** |
| 前向结束→logits | −0.02 | **+0.19（0/12）** |
| logits→首 token | −0.21 | +0.19 |

- 默认投影的 −64 ms 全部落在混步内：扣除交换后的前向仍快 74.92 ms，交换与前缀只增加约 10–23 ms。
- tuned 的 +4 ms 中，约 2 ms 来自混步内部（`mixed_excluding_exchange` +2.02），约 0.75 ms 来自混步前后（`worker_to_mixed` +0.56、`mixed_to_logits` +0.19，均 0/12 一致），其余在交换/ID 段。
- 2048 同向：`warm_ms` +17.71、`kv_exchange` +6.79、`exchange` +8.42、`mixed_excluding_exchange` −14.94（12/12）；tuned 额外 +2.25（0/12）+ 前后约 0.6 ms。

## 5. 输出与校验

- 所有 13 组配对、两个长度：续写检索 12/12、复用有效题 11/11 正确，`lost=gained=0`；复用输入变化的 D6/2048 iter1 与 D4/4096 iter5 按计划从相应复用与会话计时中排除。
- **4096**：`stock1_vs_stock2`、`tuned1_vs_tuned2`、`native1_vs_native2` 各 1 组背景差异（D7 iter3 的 stock1 在流 5 位置 7 **混步前**分叉，同位置也出现在 audit_stock 与 native1；D4 iter5 的 native1/tuned1 在流 1 位置 74 分叉）。这些是 `repeat_trajectory_changed` 与 `operator_trajectory_changed` 的来源。
- **4096 目标输出**：D4 iter5 的两条 stock 都在 `append@28` 与 native/tuned 不同（`reuse@13` 随之不同，输入不可比），而 native1/native2 与 tuned1/tuned2 在该位置一致。这是本轮唯一可复现的“默认投影改变续写 token”。
- **2048 目标输出**：D6 iter1 的两条 tuned 都在 `append@23` 与 native/stock 不同，导致复用输入变化；这是本轮唯一可复现的“n6144 改变续写 token”。两个方向各 1/12 组、单个位置翻转，不能据此判定哪种投影更准。
- 其余 2048 差异均为混步后的背景流（流 0 位置 74/109、流 2 位置 39 等，`relation=after`）；stock1_vs_tuned1 在 D7 iter3 的 3 条背景差异全部继承自 stock1 自身的混步前分叉，stock2_vs_tuned2 同输入一致。
- `review_reasons=["audit_trajectory_changed","different_inputs","operator_trajectory_changed","repeat_trajectory_changed"]`：分别来自 D7 iter3 的 audit_stock 与 stock1/2 背景差异、上述两处复用输入变化、stock1 的混步前分叉、以及原生/stock/tuned 各自重复运行的背景差异。没有检索丢分、没有校验失败，`G518_FAIL` 未触发。
- 校验轮：48 次独立 audit（stock/tuned 各 24 次）均核对本地分片、跨卡摘要、28 层前缀与 56 个新增 K/V；计时轮 `retained=56`、`checked=0`。

## 6. 判读

1. **默认投影下 AllGather 的收益更大**：四卡 −64.3 ms、双卡 −6.7 ms，分别比上轮 n6144 臂再快约 4 ms；交换与同步完全不变，说明这 4 ms 是 n6144 投影本身的开销（gate_up 拆分 + 批量不变 Triton）。
2. **n6144 没有换来输出一致性**：两个长度各有一个输入、单个续写位置被其中一种投影翻转，方向相反（四卡默认投影翻转、双卡 n6144 翻转）。要判定哪种更准，需要把该位置的真实输入回放到位模式，本轮只能定位到“整套投影”的差异。
3. **双卡从“临界”变为明确收益**：默认投影下停顿与 TTFT 均 12/12、11/12 更快，分卡方向一致；这是 G5.15–G5.17 以来双卡第一次不依赖 n6144 也稳定为正。
4. **TPOT 与会话仍不可判**：TPOT 差 0.07–0.44 ms，均小于同路径重复波动（0.66–1.03 ms）；会话差 8–41 ms 远小于波动（100–165 ms），只能报告局部停顿收益。
5. **建议**：后续 PCP 路径保留默认投影 + 每层 AllGather，n6144 只在需要批量不变性时作为可选开关，其代价约 4 ms/次续写；前缀合包与 1 ms 轮询仍保留。
6. **限制**：单机、24 输入、每卡 6 组排列；计时轮不逐元素回读 KV；未覆盖 8 卡、AscendC、抢占、更长会话；`stock→tuned` 只能给出整套投影的合并影响。

## 7. 产物

- `pcp-live-g518-run1-summary.json.xz`（91,528 B，sha256 `4a5469ec…`）与 `pcp-live-g518-run1-summary.json.sha256`；`xz -d` 后为 838,898 B、sha256 `b1e069ff…`，与实验机 `summary.json` 逐字节一致（离线 `g518_verify.py` 输出同 sha）。
- 远端：`/workspace/m0/pcp-results/g518-run1/`（`summary.json`、`plan.json`、`recheck.json`、逐 trial 目录、各 D 服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g518/pcp-g518` 与 `d71c8a3b4…` 一致，未打本地补丁
- 顺带上轮复核提到的 XZ 校验值问题已修正：G5.17 清单中 xz 的 sha256 应为 `25ef22ca…`（原误写为 gz 文件的 `4eed6658…`），解压后 JSON 的 `c0f9f63b…` 不变；修正见 results 提交 `63eaa2c3b`。
