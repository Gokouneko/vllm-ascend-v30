# G4F · 原生混步与四种 PCP 方案的 TPOT 对照

**在原 PR #19884 的三卡环境执行一次 [run_g4f.sh](run_g4f.sh)，带回 `$OUT/summary.json`。** 包内已固定 G4E 选择的 12 组布局，不需要复制 G4C、G4D、G4E 的结果。保留新输出目录用于复核。

## 运行

在联网 PC 的 fork 根目录执行。已有 `pcp-g4f.zip` 时可跳过打包。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4f
```

在实验机上解压到空目录。沿用 G4E 的 Qwen3-1.7B BF16、TP=1、Mooncake、HCCL、代理、卡号和 `pcp_shadow`。保持原有频率与功耗配置，避免同时运行其他压测。

```bash
unzip pcp-g4f.zip
cd pcp-g4f
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4f-$(date +%Y%m%d-%H%M%S)
bash run_g4f.sh --dry-run
bash run_g4f.sh
```

预演应显示 `6 cells, 324 trials`。正式运行含 36 次预热、288 次计时，共 216 次双卡分片、一次热前缀传输和 12557 次广播。所有组复用一套 P/D/H 服务。关闭算子搜索、回放、逐层状态采集和数值张量落盘。服务退出后脚本会从磁盘复核全部执行记录并生成摘要。

| 状态 | 处理方式 |
| --- | --- |
| `G4F_PASS` | 发摘要。表示计划完整，预热与计时均通过配对检查。是否加速还需看各指标。 |
| `G4F_REVIEW` | 返回 1。出现输出差异、实际混步位置不同或计时证据不全时保留完整结果。发摘要即可，无需重跑。 |
| `G4F_FAIL` | 返回 1。发摘要及最后的报错。没有摘要时保留 `report.json`、`partial.json` 和服务日志。 |

## 本轮要判断什么

[G4E 第 1 轮](G4E-run1.md) 证明在已对齐的样本上，E 可以减少 MLP 的计算行数并保住观测到的精度。本轮主要看 E 相对原生 B1 的**背景整段 TPOT**，再看 E 相对 L 是否缩短混步或降低停顿。H0 与 U 评估进一步去掉补行的收益和输出变化。所有路径均为一次混步完成整个续写，暂不启用 AUTO 或跨步 Chunked Prefill。

| 标记 | 本轮执行方式 | 重点对照 |
| --- | --- | --- |
| B1 | D 卡原生完整混步 | 主要基准 |
| R | 用独立会话重复同一 B1 路径，输入相同 | 观察原生自身的时延与输出波动 |
| L | [G4C 固定行数](G4C.md)，每端整块 MLP 统一补行 | 已有精度基准 |
| E | 固定 L 的 QKV 与注意力输出投影，按 G4E 在两端分别执行 gate_up 和 down | 同组 E 减 L 衡量改动后的净收益 |
| H0 | D 卡与 L 相同，H 卡全部只算有效行 | 同组 H0 减 L 观察去除 H 卡补行的影响 |
| U | 两端只算有效行 | 同组 U 减 H0 观察继续去除 D 卡补行的影响 |

E 的 `down_proj` 均只算本地有效行。2048 续写时两端的 `gate_up_proj` 各按 640 + 640 物理行执行，3072 与 4096 沿用各端 L 高度与偏移。计时包含分段、裁剪、拷贝和同步通信开销。H0、U 的续写存在数值差异，U 曾造成背景输出分叉，详见 [G4D 对照](G4D-run1.md)。本轮没有任务质量评测，性能优势本身不足以批准上线。

## 如何控制输入和顺序

沿用 8192-token 热前缀、两套相同种子的输入，分别跑 2048、3072、4096 续写与 8、16 路 Decode。每条背景流生成 128 个 token，所有流达到 32 个 token 后发续写。每个负载预热一组六次，再计时八组六次。不同负载交错进行，组内连续执行上述六种方案。每套输入有四个计时组，对任意两种方案都分别有两组左侧先跑、两组右侧先跑。

每次执行都使用独立会话和缓存命名空间。R 不替代 B1，也不会根据更快的结果事后选择基准。每个对照只在同一组内配对，多项对照共享执行记录，不能把它们当成独立样本叠加。预热差异单列，不计入统计。

## 读摘要

1. 看 `totals` 和每个负载的 `contrasts`。键名 `A_vs_B` 的差值为 **B 减 A**，单位为毫秒，负值代表 B 更快。每个对照各有 48 个计划计时对。优先读 `B1_vs_E`、`L_vs_E` 和 `B1_vs_R`。另保留 `B1_vs_L`、`B1_vs_H0`、`B1_vs_U`、`L_vs_H0` 和 `H0_vs_U`。
2. `all` 包含所有正常完成的指定计时对，保留输出分叉与位置偏移的计时。它能显示实际运行结果，但生成轨迹变化也会影响耗时。`matched` 仅保留输入输出一致、各流实际混步位置对齐且核心指标完整的原始配对。没有排除项时标为 `same_as_all`。两种统计都不跨组补配。计时阶段不采集历史 KV，不能将可比计时算作内部精度通过。
3. `input_order_balanced_ms` 按 `balanced_fields` 读取。先计算每种输入、每种先后顺序下的平均差，再对四格等权平均。缺任意一格返回 `null`。`order_counts` 按输入列出左侧先跑、右侧先跑的对数。`order_balanced_ms` 只对先后顺序等权，便于对照 [G4C](G4C-run1.md)。`median_ms` 和 `lower` 按 `main_fields` 读取，分别为逐对差值中位数和右侧更快的对数。缺失窗口不按零计算。
4. 检查 TPOT 变化方向在两套输入、两种先后顺序下是否一致。用 `B1_vs_R.all.median_abs_tpot_ms` 观察原生重复的绝对差中位数。`leave_one_out_tpot_ms` 列出每次去掉一个计时对后、仍能计算顺序等权值时的最小和最大值，缺少一种顺序的删除项见 `unestimable_deletions`。这些量用于检查波动和个别样本影响，不能用作显著性检验。
5. 同时看 `bg_append_max_gap_ms`、`append_ttft_ms`、`d_mixed_ms`、续写发送前背景间隔和去峰值后的 TPOT。若最长停顿缩短但其余间隔变长，需单独说明两者。`exclusions` 记录被排除的组和首差位置，组号 0 为预热。生成内容变化仍须独立报告。
6. `cells[].samples` 按 `sample_fields` 给出每个计时试验的绝对值、输入编号和执行顺序。`arrival_during_mix` 是混步期间收到 token 的背景流数量。两端的 `exchange_ms` 含等待对端就绪的时间，不应相加。完整 `report.json` 另有逐对差值和各通信阶段的等待时间。

## 离线复核

启动包自带[验证脚本](g4f_verify.py)，可从原始目录复算，不需要 NPU。复核沿用原退出码，`G4F_REVIEW` 仍会返回 1。

```bash
python3 -S g4f_verify.py "$OUT" --compact > g4f-recheck.json
```
