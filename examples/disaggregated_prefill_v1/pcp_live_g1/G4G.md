# G4G · 在 4096 token 续写下复测背景 TPOT

**在原 G4F 三卡环境跑一次 [run_g4g.sh](run_g4g.sh)，带回新目录的 `summary.json`。** 如果还保留 G4F 第一轮原始目录，顺手用同一包离线复核，无需重跑 G4F。

[上轮](G4F-run1.md)在 8 路和 16 路都缩短了混步，整段 TPOT 方向相反。本轮固定相同的 E 方案、输入与注入时机，只改变试验编排和离线分析。暂不启用 AUTO 或跨步 Chunked Prefill。

## 打包和启动

在联网 PC 的 fork 根目录执行。已有新版 `pcp-g4g.zip` 时可直接解压。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4g
```

把包复制到实验机，在空目录执行。沿用 G4F 的 Qwen3-1.7B BF16、TP=1、Mooncake、HCCL 和代理环境，保持设备、频率与功耗设置不变。不要同时运行其他压测。打包脚本统一了 shell 脚本的换行符。纯计时路径不执行逐层 KV 快照。

```bash
unzip pcp-g4g.zip
cd pcp-g4g
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4g-$(date +%Y%m%d-%H%M%S)
bash run_g4g.sh --dry-run
bash run_g4g.sh
```

预演应显示 `2 cells, 150 trials`。正式运行的 6 次预热和 144 次计时共用一套服务。每个负载有 1 组预热和 24 组计时，合计 50 次双卡分片、2929 次广播和 1 次前缀传输。

| 结果 | 需要带回的文件 |
| --- | --- |
| `G4G_PASS` | 发 `$OUT/summary.json`。配对检查通过，是否加速还需看数值。 |
| `G4G_REVIEW` | 退出码 1。保留原目录，发同一个摘要即可。出现分叉、位置偏移或计时不全时无需立即重跑。 |
| `G4G_FAIL` | 发摘要和最后的错误信息。若没有摘要，保留 `report.json`、`partial.json` 和服务日志。 |

## 用原始目录离线复核

复核 G4F 第一轮只用 CPU。需要原目录内的 `config.json` 和 `C/` 下的逐试验文件，单独的摘要不能恢复 token 时间。以下命令在解压目录执行，输出文件放在当前目录，原始目录保持不变。

```bash
python3 -BS g4g_verify.py --g4f /workspace/m0/pcp-results/g4f-run1 --compact > g4f-run1-windows.json
```

原轮状态为 `G4F_REVIEW`，复核保留退出码 1。检查 JSON 中的 `status` 和 `errors`，带回 `g4f-run1-windows.json`。脚本重读原 324 次请求和执行记录，保留原判定，仅追加时间分解和轨迹统计。若原目录已清理，直接做 G4G 即可。复核 G4G 本轮可用 `python3 -BS g4g_verify.py "$OUT" --compact > g4g-recheck.json`。

## 怎么看结果

1. 每组 B1 和 R 分别走独立会话的原生混步，E 用 G4F 固定的双卡 PCP 布局。每个负载的两套输入各跑 12 组，前半程和后半程分别覆盖全部 6 种顺序。三种两两比较的先后顺序和运行间隔分布相同。所有流至少收到 32 个 token 后发续写，实际混步位置由 D 卡记录确认。
2. `contrasts.B1_vs_E` 是主要比较，`R_vs_E` 检查换原生基准后的方向，`B1_vs_R` 估计原生波动。差值为右侧减左侧，负值表示右侧更快。沿用 [G4F 字段说明](G4F.md) 中的 `all`、`matched` 和等权估计。不同对照共用试验，不叠加样本量。
3. 每个负载的 `windows.native_mean_vs_E` 给出 E 减同组两次原生均值。先看 `all` 的 TPOT、胜次，再看 `by_input`、`by_half` 和 `by_e_slot` 的方向。最后一项按 E 在三者中的相对顺序分组。`matched` 只留三者都对齐的组。窗口统计为对应组的算术平均，排除样本后不保证顺序均衡。若覆盖不足，保留不确定结论。
4. `windows` 以首个 token 为 1，从第 1 到第 32、第 32 到第 40、第 40 到第 72、第 72 到第 128 个 token 分段。依次有 31、8、32、56 个间隔。`mean_gap_delta_ms` 是各段平均间隔差，`mean_contribution_ms` 按间隔数除以 127 加权，四项之和等于整段 TPOT 差，允许舍入误差。第一段完全在发请求前，第二段是否覆盖峰值看 `coverage`。收到合并块时保留整段 TPOT，受影响的窗口统计为 `null`。
5. `events` 独立统计位置变化、输出分叉，以及首差相对双方混步的位置。这里的流和输出位置沿用从 0 起算的索引。若同位置晚分叉，`e_native_controls` 检查同输入、同流、同混步位置的其他原生请求能否产生 E 的完整轨迹。计数区分已见、未见、无可用对照。此项不改变配对，不证明内部 KV 一致。
6. 只有最长停顿或 TTFT 改善时，单独报告这项收益。整段 TPOT 还要结合原生重复、输入、顺序、运行前后半段和对齐覆盖共同判断。暂不把这些观测写入生产路由。
