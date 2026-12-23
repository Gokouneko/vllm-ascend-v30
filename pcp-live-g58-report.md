# G5.8 双卡与四卡 PCP 无补行 gate 对照

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `7aa40abe8`，`examples/disaggregated_prefill_v1/pcp_live_g1/G58.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g58-run1`；本地摘要 `pcp-live-g58-run1-summary.json`（306,134 B）

## 0. 结论

**`G58_CANDIDATE`（预期）：两种新 gate 路径（Triton 默认分块与 n6144 两段切分）在真实 28 层混步前向中各自整批==PCP、重复稳定，并且彼此逐位一致（新增 KV 0 差异）；但它们仍不复现旧原生——28 层新增 K/V 有 54 个张量不同、第 0 层探针完全一致。旧算子分片则是 56 个张量并改变第 0 层。**

- 4 组输入、36 trial、20 次真实 PCP；卡组 `PCP2=((4,5),(6,7))`、`PCP4=((4,5,6,7),)`，发起卡分别为 D7、D5、D4、D6。
- 四组 `controls_exact=true`（原生重复稳定）；`candidates.triton` 与 `candidates.n6144` 的 `split_exact=true`、`repeat_exact=true`。
- 四组 `same_gate_results=true`：`triton` 与 `n6144` 在整批、PCP、重复 PCP 上新增 KV=0、输出全同、第 0 层探针全同。
- 与旧原生：两组新路径 `changed_kv_tensors=54`（差异从第 1 层到第 27 层），第 0 层各分片 `qkv_out/k/v` 全部相同；旧 `split` 为 56 且第 0 层 QKV 输出已不同。
- 输出：D7/4096 复用首 token 改变（两种新路径各 changed=1）；D4/4096、D6/2048 全部目标输出与原生相同；D5/2048 目标三轮相同但背景流 0 位置 37 的聚焦 logits 不同（并列导致）。
- 离线 `g58_verify.py` 与 summary **逐字节一致**：306,134 B，sha256 `6ab3ae39…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g58 --out pcp-g58.zip`，`REVISION=7aa40abe8…` |
| 单元测试 | **449 tests 全部通过（447.8 s）** |
| dry-run | `G58 seed=19886 trials=36 rules=2048:2,4096:4`，`PCP2 ((4,5),(6,7))`、`PCP4 ((4,5,6,7),)` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 均空闲，chip 8 无进程 |
| 算子预检 | 通过（四种行数 × 两条 gate 路径，`G5.8 preflight passed`） |
| 状态 | `G58_CANDIDATE`（退出码 1，预期） |

## 2. 实验设计

| 默认发起卡 | 新增 token | PCP 顺序 | 种子 | 用途 |
|---:|---:|---|---:|---|
| D7 | 4096 | 7→4→5→6 | 19893 | 复查 G5.5 复用首 token |
| D5 | 2048 | 5→4 | 19891 | 复查背景流 0 分叉 |
| D4 | 4096 | 4→5→6→7 | 19890 | 同四卡组换发起卡/输入 |
| D6 | 2048 | 6→7 | 19892 | 覆盖另一双卡组 |

每组九臂：`native / split / native_repeat`（旧原生）、`native_triton / triton / triton_repeat`、`native_n6144 / n6144 / n6144_repeat`。两条新路径都只在混步替换 QKV、输出投影和 gate_up（前两项 Triton，down 保留原生）；`n6144` 把 gate_up 的 12288 通道分两半各做 `F.linear` 再拼接。发起卡 1032 行、协助卡各 1024 行，均无整矩阵补行。

## 3. 四组结果

| case | 卡组 | `controls_exact` | triton split/repeat | n6144 split/repeat | `same_gate_results` | `compatible` |
|---|---|---|---|---|---|---|
| D7 / 4096 | 7,4,5,6 | true | true/true | true/true | true | **false** |
| D5 / 2048 | 5,4 | true | true/true | true/true | true | **false** |
| D4 / 4096 | 4,5,6,7 | true | true/true | true/true | true | **false** |
| D6 / 2048 | 6,7 | true | true/true | true/true | true | **false** |

新路径自身与彼此全部通过；不兼容只来自"与旧原生不同"，符合 `G58_CANDIDATE`。

## 4. 与旧原生的差异

`changed_kv_layers` 均为第 1–27 层共 27 层；`changed_kv_tensors=54` 表示 28 层里 54 个 K/V 张量与首次原生不同（满值 56）。

| case | 路径 | changed KV | 第 0 层 `qkv_out/k/v` | 目标输出 | 背景/复用 |
|---|---|---:|---|---|---|
| D7 / 4096 | triton、n6144 | **54** | 全部相同 | prime/append 同，reuse 首 token 改 | reuse 首步 logits 变 |
| D7 / 4096 | 旧 split | 56 | 已不同 | reuse 不同 | — |
| D5 / 2048 | triton、n6144 | **54** | 全部相同 | 三轮全同 | 流0@37 聚焦 logits 不同 |
| D4 / 4096 | triton、n6144 | **54** | 全部相同 | 全部相同 | — |
| D6 / 2048 | triton、n6144 | **54** | 全部相同 | 全部相同 | — |

- 第 0 层探针：新路径各分片 `qkv_in/qkv_out/k/v` 全为 true，说明新 QKV/o_proj 在真实混步中逐位保留第 0 层；差异从第 1 层起累积，与 G5.6/G5.7 的"QKV 复现、gate 不同"一致。
- D7/4096 复用首步：`different_values=147,766`，`max_abs=0.21875`，`relative_l2=0.0329`；原生两项并列第一，Triton 选中另一项（`right.other_winner_rank=2`）。
- D5/2048 流 0 位置 37：`different_values=140,606`，`max_abs=0.2227`，`relative_l2=0.0201`；原生右侧两项并列第一，Triton 取其中一个。
- 追加首步（append）差异：D7 89,586（max_abs 0.09375）、D5 71,653（0.125）、D4 80,361（0.125）、D6 63,914（0.0625），`relative_l2` 均约 0.3–0.4%，目标输出仍一致。
- D4、D6 的 54 个 KV 差异没有传导到任何目标输出，说明 KV 差异不等同于生成差异。

## 5. 离线复核

```bash
cd /vllm-workspace/g58/pcp-g58
python3 -B g58_verify.py /workspace/m0/pcp-results/g58-run1 > /tmp/g58-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（CANDIDATE/REVIEW 预期） |
| 输出大小 | 306,134 B |
| sha256 | `6ab3ae39c6a1de6f03df5b1e209081860ecca170f13612bfbdbe9bb94344f459` |
| 与 `summary.json` | **逐字节完全一致** |

## 6. 判读

1. **两条新 gate 路径在真实 PCP 中不可区分**：`triton` 与 `n6144` 的整批、PCP、重复 PCP 全部逐位相同（KV 0、输出全同），把 G5.7 的"n6144==默认 Triton 分块"从单卡回放推进到 28 层混步 + 跨卡 KV 回读。
2. **批量不变性在多卡成立**：两种新路径 `split_exact` 与 `repeat_exact` 全过；旧算子 `split` 仍是 56 个 KV 且改第 0 层，二者形成清晰对照。
3. **不兼容的根源仍是算子数值**：新路径第 0 层与原生逐位相同，差异从第 1 层起累计到 54 个 KV 张量，对应 G5.6/G5.7 定位的 `gate_up`（及 2048 的 `o_proj`）舍入路径，而不是分片、通信或 KV 回填。
4. **KV 差异 ≠ 输出差异**：D4/4096、D6/2048 有 54 个 KV 不同但目标输出全同；只有 D7 复用首 token 和 D5 流 0 因并列/舍入改变实际选中项。评估精度必须同时看 `target_tensors_equal` 与输出。
5. **对齐限制**：四组 `context.aligned=false`，各有 2–4 条背景流槽位不唯一；这些流的内部结果不能断言一致。
6. **覆盖与用途**：本轮有探针、张量落盘和首次编译开销，耗时不能用于 TPOT；四组输入只作数值一致性排查，任务质量需另测；未覆盖 8 卡、AscendC、抢占。

## 7. 产物

- `pcp-live-g58-run1-summary.json`（306,134 B，sha256 `6ab3ae39…`）
- 远端：`/workspace/m0/pcp-results/g58-run1/`（`summary.json`、`plan.json`、逐 trial 目录、各 D 服务日志、`linear_preflight.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g58/pcp-g58` 与 `7aa40abe8…` 一致，未打本地补丁
