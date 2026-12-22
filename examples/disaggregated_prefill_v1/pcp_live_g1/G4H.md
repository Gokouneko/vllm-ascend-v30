# G4H · 混步到达时按实际负载选择 PCP

**在 G4G 原三卡环境跑一次 [run_g4h.sh](run_g4h.sh)，带回本次的 `summary.json`。无需重跑 G4F 或 G4G。** [上轮结果](G4G-run1.md) 显示 4096 两档都缩短了峰值停顿，整段 TPOT 仍随执行顺序和时段变化。这轮用两套新输入验证一条候选规则，同时测量走原生路径的开销。

## 准备

在联网 PC 的 fork 根目录执行。已有本轮 `pcp-g4h.zip` 可跳过打包。打包读取当前提交，已有同名文件时请用 `--out` 指定新文件名。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4h
```

把包复制到实验机，使用空目录解压。保留原有 Qwen3-1.7B BF16、TP=1、Mooncake、HCCL 和代理环境。沿用上轮的设备与功耗设置，避免同时在这些卡上跑其他任务。确认模型和 `pcp_shadow` 路径指向实验机上的实际目录。

```bash
unzip pcp-g4h.zip
cd pcp-g4h
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4h-$(date +%Y%m%d-%H%M%S)
bash run_g4h.sh --dry-run
```

预演应显示 `3 cells, 204 trials`。确认路径、卡号和试验数，然后在同一个终端启动。

```bash
bash run_g4h.sh
```

## 回传结果

| 状态 | 操作 |
| --- | --- |
| `G4H_PASS` | 带回 `$OUT/summary.json`。执行与配对检查通过，性能看实测差值。 |
| `G4H_REVIEW` | 退出码 1。保留整个目录，带回同一个摘要即可。先分析位置、输出差异和计时覆盖，无需立即重跑。 |
| `G4H_FAIL` | 保留目录，带回摘要及报错末段。如果未生成摘要，检查 `report.json`、`partial.json` 和服务日志。 |

可以将摘要命名为 `pcp-live-g4h-run1-summary.json` 推到 `pcp/results`。保留实验机上的原始目录供复核，无需上传请求、完整日志或模型数据。要从原目录重新生成摘要，在解压目录执行以下 CPU 命令。原状态为 REVIEW 时退出码仍为 1。

```bash
python3 -BS g4h_verify.py "$OUT" --compact > g4h-recheck.json
```

## 哪一步开启 PCP

每次续写都在一个混步内完成。D 先核对调度器给出的完整续写和每条背景流的一个 decode token。[选择函数](g4h_runtime.py) 读取已计算前缀、本步实际续写 token 数、同批 decode 请求数及常驻连接状态。固定前缀 8192、块大小 128。实验要求计划与实测形状相符，偏离时会报错，避免将一档样本算进另一档。

| 续写 token × 背景流 | B1、R 各跑一次 | E 强制 PCP | A 动态选择 | A 决策原因 |
| --- | --- | --- | --- | --- |
| 4096 × 8 | 原生 | 双卡 | 双卡 | `candidate` |
| 4096 × 16 | 原生 | 双卡 | 原生 | `other_load` |
| 2048 × 8 | 原生 | 双卡 | 原生 | `other_length` |

- B1 和 R 是独立会话的 PR #19884 原生混步。E 与 A 都走同一套决策通信流程。分片时，辅助卡 H 独立复算并确认后，双方才为本次请求增加集合通信，执行 [G4F](G4F.md) 的 E 布局。A 走原生时没有本次分片的确认和数据交换。日志用 `C` 表示双卡、`B1` 表示原生。
- 规则在运行前固定，精确匹配 4096 × 8。运行中不学习阈值。H 常驻、前缀已预热是前提，H 失联会中断实验。本轮仅在实验 worker 生效，未修改线上默认行为，未启用跨步 Chunked Prefill。
- [试验计划](g4h_plan.py) 保留前缀，换两套续写和背景输入。每档 1 组预热加 16 组计时，每组四次，合计 12 次预热和 192 次计时。每套输入在每半程内，四种路径分别占过每个顺序位置，每种有向相邻组合出现一次。三档交错执行。
- 预期含预热 E 分片 51 次、A 分片 17 次，合计 68 次分片、3973 次广播、1 次前缀传输。每档的 `routes` 仅统计计时组。E 每档应有 16 次 `C`，A 仅 4096 × 8 有 16 次 `C`，其余两档各 16 次 `B1`。

## 判读顺序

1. 核对 `errors`、`link` 和每档 `routes`，检查分片确认等待时间。等待只是整体开销的一部分。E 和 A 分片时都需确认，不能将其与上轮 E 的时差直接解释成策略成本。
2. 先看 `auto_windows.native_mean_vs_A.all`。主指标为每组 A 减两次原生均值的整段背景 TPOT，负值更快。用 `windows.native_mean_vs_E` 和 `contrasts.E_vs_A` 分别检查强制分片的收益及 A 相对 E 的差值。4096 × 8 上 A、E 应走相同路径。其余两档要同时看跳过 PCP 的代价、原生波动和是否错失停顿收益。不同负载分开报告。
3. 对照 `matched` 保留组数、两套输入、前后半程及组内位置。字段 `by_e_slot` 在 `auto_windows` 中指 A 在四次执行里的实际位置。每档仍有原生重复 `B1_vs_R`。如果整段 TPOT 随顺序翻转，只报告局部改善。
4. 结合最长停顿、续写 TTFT、D 混步和窗口 `coverage` 判读短时收益。`all.adjusted_8gap` 按组统计 32→40 总耗时差减去 8 倍的 1→32 平均间隔差，单位 ms。遇到合并推流导致窗口缺失时保留空值，不能当作零。该值仅辅助解释整段结果。
5. `events.native_agree.A` 和 `events.native_agree.E` 分别统计同组 B1、R 输出相同的流。优先检查 `same_position_late` 和 `native_controls`，尤其是混步位置相同、首差在混步后、其他原生样本未见的轨迹。出现这类事件时先排查精度。计时轮未采集逐层 KV，即使输出完全一致也不能推出逐位相等。
