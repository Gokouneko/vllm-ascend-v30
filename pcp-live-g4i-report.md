# G4I 给试验 195 的流 2 补原生对照

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `b8191345e`，`examples/disaggregated_prefill_v1/pcp_live_g1/G4I.md`
环境：P=NPU8、D=NPU9、H=NPU10，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g4i-run1`；本地比较文件 `pcp-live-g4i-run1-comparison.json`（24 KB）

## 0. 结论

**实机 `G4I_REVIEW`（流程完成；唯一的输出差异来自 1 次强制 PCP 执行）。试验 195 流 2 的完整轨迹可以由原生路径复现，不再支持“该分叉为 PCP 独有”。**

- 39/39 trial，`errors={}`；13 次双卡分片、783 次广播、前缀只传 1 次。
- 参照 G4H 试验 195：输入 2、4096 续写、16 路背景、流 2、混步位置 34、首差 69。
- 完整 128-token 输出复现：
  - 原生 B1 **11/12**，其中 11 次实际也在位置 34 混步；
  - 独立原生 R **12/12**，全部在位置 34；
  - 强制 PCP E **11/12**，其中 11 次在位置 34。
- 唯一不复现的是 E 的 trial 14（pair 4）：流 2 混步位置 38，首差 69。
- **严格同批未复现**：`same_slot_at_34=0`、`matches_at_34_slot_1=0`、`same_batch=0`。也就是说轨迹本身在原生执行中常见，但没有一次同时满足“流 2 占行号 1、全部背景流混步前输出/位置/顺序与 195 完全一致”。
- 所有 `target_changes` 为空，目标请求输出一致。

## 1. 前置检查与运行

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g4i`，`REVISION=b8191345e…` |
| 单元测试 | **281 tests，全部通过（374 s）** |
| dry-run | `1 cell, 39 trials` |
| 运行规模 | 1 组预热 + 12 组计时 × 3 臂（B1/R/E） = 39 |
| PCP 证据 | 13 次双卡分片、783 次广播、前缀只传 1 次 |
| G4H 原目录 | `/workspace/m0/pcp-results/g4h-run1`（`C/`、`config.json`、`summary.json` 齐全） |
| 结束状态 | `G4I_REVIEW`，`errors={}` |
| 比较 | `summaries_verified=true`，两轮原始目录与摘要均重新校验通过 |

### 1.1 本地补丁

- `g3_trace.py:88`：`t.view(...)` → `t.reshape(...)`
- `g4r_probe.py:53`：`pool.view(...)` → `pool.reshape(...)`

本轮包内 `*.sh` 已是 LF，无需转换。

## 2. 流 2 的实际混步位置

| 臂 | 位置 34 | 其他位置 | 说明 |
|---|---:|---|---|
| B1 | 11/12 | 37 ×1 | trial 31 / pair 10 在 37 混步 |
| R | 12/12 | — | 全部 34 |
| E | 11/12 | 38 ×1 | trial 14 / pair 4 在 38 混步 |

- 客户端门槛为所有流至少 33 个 token 后再发续写；实际混步位置由执行记录核对，与门槛不完全相同。
- E 的 trial 14 因为位置不同（38 而非 34）未计入位置 34 的完整匹配，其首差仍为 69。

## 3. 完整输出复现计数

分母为 12 次计时执行。

| 臂 | `full_matches` | `at_34` | `matches_at_34` | `same_focus_input` | `same_slot_at_34` | `matches_at_34_slot_1` | `same_batch` | `matches_same_batch` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 11 | 11 | 11 | 11 | 0 | 0 | 0 | 0 |
| R | **12** | 12 | 12 | 12 | 0 | 0 | 0 | 0 |
| E | 11 | 11 | 11 | 11 | 0 | 0 | 0 | 0 |

- `full_matches` 要求全部 128 个输出与试验 195 相同；`matches_at_34` 再要求流 2 在位置 34 混步。
- 行号 1 在 G4H 195 中属于 E；本轮没有任何执行让流 2 回到行号 1，因此 `matches_at_34_slot_1=0`。
- `same_batch` 还要求全部 16 条流的混步前输出、位置和执行顺序一致；本轮为 0，说明复现的是单流轨迹，而不是同一批次的完整状态。

## 4. 逐次结果

36 次计时执行中，35 次完整输出与试验 195 相同。唯一例外：

| Trial | Pair | 臂 | 位置 | 行号 | 相对 195 首差 | `same_focus_input` |
|---:|---:|---|---:|---:|---:|---|
| 14 | 4 | E | **38** | 2 | 69 | false |

- 其余 35 行的 `first_output=null`（完整输出相同），`first_vs_original_native=69`。
- 同组内 B1 与 E 在 pair 1 出现过 `same_batch=true`（本轮内部对齐；`same_batch_at_34` 列出 trial 3、12，不是与 195 对齐）。
- 12 组中，每组至少两条臂在位置 34 完整复现 195 的流 2。

## 5. 事件与输出

| 对照 | 计划对 | 位置不同流 | 输出变化流 | 双方混步前 | 双方混步后 | 同位置晚分叉 | 原生对照 |
|---|---:|---:|---:|---:|---:|---:|---|
| B1 vs R | 12 | 9 | 15 | 11 | 4 | 3 | — |
| B1 vs E | 12 | 11 | 21 | 15 | 6 | 4 | `seen=4`、`not_seen=0` |
| R vs E | 12 | 3 | 15 | 11 | 4 | 3 | `seen=3`、`not_seen=0` |

- 所有 `target_changes` 为空。
- `B1_vs_E` 的 4 条同位置晚分叉全部有原生对照可复现（`e_native_controls.seen=4`，`not_seen=0`）。
- 其他流的输出变化仍存在，但本轮只针对流 2；这些变化不改变 G4H 的总体配对结论。

## 6. 离线复核

```bash
cd /vllm-workspace/g4ib/pcp-g4i
python3 -BS g4i_compare.py /workspace/m0/pcp-results/g4i-run1 \
  --g4h /workspace/m0/pcp-results/g4h-run1 > /tmp/g4i-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| stderr | 空 |
| 输出大小 | 24,433 B |
| sha256 | `220458f857bfa59958597e888f00c55ae6e2c19f3b36bd2ad6ed38d9b9f2a0f0` |
| 与 `comparison.json` | **逐字节完全一致** |

比较脚本同时重新校验了 G4H 与 G4I 两轮原始证据及各自 `summary.json`，`summaries_verified=true`。

## 7. 判读

1. **试验 195 流 2 的轨迹不是 PCP 独有**：原生 B1 11/12、独立原生 R 12/12 都产生了完全相同的 128 个输出；强制 PCP 同样 11/12。
2. **严格同批对照仍缺失**：没有一次同时满足行号 1 和整批混步前状态一致，所以不能证明 195 的完整执行状态被逐位复现。
3. **E 的 1 次例外是位置漂移**：trial 14 在位置 38 混步，不是“同一位置上的晚分叉”；其余 11 次 E 与原生一致。
4. **G4H 的 `G4H_REVIEW` 维持不变**，但其“无法归因”的范围缩小：现有证据不再把 195 流 2 视为 PCP 引入的额外精度损失。
5. **仍不能断言 KV/logits 逐位一致**：本轮只比较 128 个输出 token 与位置，没有逐层快照。

## 8. 产物

- `pcp-live-g4i-run1-comparison.json`（24 KB，`summaries_verified=true`）
- 远端：`/workspace/m0/pcp-results/g4i-run1/`（`report.json`、`summary.json`、`comparison.json`、逐轮目录与日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g4ib/pcp-g4i/g3_trace.py:88`、`g4r_probe.py:53` 为本地 `reshape` 补丁
