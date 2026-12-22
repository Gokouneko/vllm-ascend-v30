# G4J · 4096 token 续写用一次 PCP，还是两次分块 PCP

**在 G4I 的三卡环境运行一次 [run_g4j.sh](run_g4j.sh)，带回 `$OUT/summary.json`。** 轻载用 8 路背景解码观察单步 PCP。重载用 16 路，同时比较单步与两步，看分块能否降低最长停顿、改善整段背景 TPOT，以及续写请求要多等多久才能拿到首个 token。

[G4I 第 1 轮](G4I-run1.md) 中，原生路径也能复现此前关注的流 2 输出。G4J 继续核对所有流的输出和每一步实际混步位置。无需准备 G4H、G4I 原始目录。

## 联网 PC 打包

在 fork 根目录执行。打包脚本读取当前提交，已有同名压缩包时可用 `--out` 指定新路径。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4j
```

## 实验机执行

在空目录解压，激活之前的 vLLM、vLLM-Ascend、Mooncake 和 HCCL 环境。三张空闲卡使用同一份 Qwen3-1.7B BF16 权重，TP=1。沿用已跑通 PR #19884 的代理与 `pcp_shadow`，核对模型路径和卡号。

```bash
unzip pcp-g4j.zip
cd pcp-g4j
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4j-$(date +%Y%m%d-%H%M%S)
bash run_g4j.sh --dry-run
```

预演只打印命令。应依次看到 `single, 36 trials` 和 `chunked, 18 trials`，仅第二套服务的 decoder 带 `--long-prefill-token-threshold 2048`。确认后在同一终端运行。

```bash
bash run_g4j.sh
```

默认 `--only both`。两套服务依次启停，每套内部常驻。请保持设备、功耗和外部负载一致。每次启动都要使用尚不存在的 `OUT`。

只想排查某套服务时可选以下一条。单独运行只给出该套服务内的对照，也可以通过校验。复核时把 `OUT` 改为实际使用的带后缀目录。校验器会检查 `--only`，分别运行后手工合并目录无法生成完整对照。

```bash
OUT="${OUT}-single" bash run_g4j.sh --only single
OUT="${OUT}-chunked" bash run_g4j.sh --only chunked
```

## 负载与控制变量

| 部署 | 背景解码 | 单次续写在 D 的调度 | B1 原生 | C 强制双卡 PCP | 含预热次数 |
| --- | ---: | --- | --- | --- | ---: |
| single | 8 路 | 1 × 4096 | D 处理 4096 | D、H 各 2048 | 18 |
| single | 16 路 | 1 × 4096 | D 处理 4096 | D、H 各 2048 | 18 |
| chunked | 16 路 | 2 × 2048 | D 每步处理 2048 | D、H 每步各 1024 | 18 |

- [客户端](g2_client.py)沿用 G4H 的两套输入和 `seed=19884`。每条背景请求输入 256、输出 128 个 token。等所有背景流各收到至少 32 个 token 后发出**一个**续写请求。客户端门槛只决定发送时机，实际混步下标从执行记录读取。
- 目标请求复用 8192 个已计算位置，新增 4096 个位置。分块时调度器先执行前 2048 个，下一步在同一请求的 10240 个历史位置上执行后 2048 个。只计一次首 token 延迟（TTFT）。随后用第三轮请求检查前缀复用。
- 每步各条背景流都由 D 解码一个 token。C 采用 [G4F 的 E 布局](G4F.md)，投影行数按**本步**续写长度选取。H 常驻，每套服务只传一次原始前缀。分块时 [H](g4j_helper.py) 为同一请求额外保留第一步两端的 28 层 KV，约 224 MiB，第二步结束即释放。每次 C 续写单步广播 58 次，两步共 116 次。
- [计划](g4j_plan.py)为每档负载安排 1 对预热和 8 对计时，每对各跑一次 B1 和 C。每套输入各 4 对，B1 和 C 各先执行两次。合计 6 次预热、48 次计时。试验、背景流、混步位置和首差下标从 0 计，计时组从 1 计。
- 本轮固定分块方式和 PCP 开关。只有 D 的分块部署增加单请求长预填充上限，P 保持原配置，D 的总 token 预算仍为 8192。未开启按负载自动切换，也未改变线上默认行为。

**排查分块时先看逐步记录。** PR #19884 的 `shadow.json` 仅记录续写首次调度和第三轮复用，分块首步出现 `partial_or_padded` 符合预期。[D 端实验 worker](g4j_worker.py) 从已缓存请求接续第二步。核对 `chunk-0/` 和 `chunk-1/` 的 `worker.json` 及 C 的 `helper.json`，两步应对应同一请求和同一组背景流，各条背景流的输出位置递增 1。续写首个输出以末步采样为准，第三轮应命中 12288 个位置。

## 回传与复核

[启动器](launch_g4j.py)完成实验后自动校验。在实验机保留整个输出目录，建议只将 `$OUT/summary.json` 命名为 `pcp-live-g4j-run1-summary.json` 推到 `pcp/results`。

| 状态 | 处理 |
| --- | --- |
| `G4J_PASS` | 校验通过。性能收益需看各项实测差值。 |
| `G4J_REVIEW` | 退出码 1。先回传摘要，检查输出首差、混步位置和计时覆盖，保留现场。 |
| `G4J_FAIL` | 退出码 1。回传摘要和报错末段。按 `stage` 查看相应部署下的 `failure.json`、`partial.json`、`preflight.log` 和服务日志。 |

[离线复核](g4j_verify.py)只需要 CPU。回到解压目录，将 `OUT` 指向包含 `single/` 或 `chunked/` 的本轮总目录，重算结果另存。

```bash
python3 -BS g4j_verify.py "$OUT" > g4j-recheck.json
```

## 怎么读摘要

先核对 `deployments`。完整运行时，两套服务各有 36 个实际混步，其中 18 个使用 PCP。加上预热前缀和确认，各套服务的 `calls` 均应为 1073。再看 [统计脚本](g4j_metrics.py) 的 `comparisons`。各项差值单位为 ms，负值表示后者耗时更短。

| 对照 | 差值 | 回答的问题 |
| --- | --- | --- |
| `single_8_B1_vs_C`、`single_16_B1_vs_C` | C − B1 | 两种负载下单步 PCP 各有多少收益 |
| `chunked_16_B1_vs_C` | C − B1 | 已经分块后，额外开启 PCP 的收益 |
| `B1_16_single_vs_chunked`、`C_16_single_vs_chunked` | chunked − single | 16 路下原生和双卡各自从单步变为两步的变化 |

1. 先对照整段背景平均 TPOT（`bg_tpot_mean_ms`）、与续写 TTFT 窗口相交的背景最长 token 间隔（`bg_append_max_gap_ms`）和 `append_ttft_ms`。再看 `d_mixed_max_ms` 与 `d_mixed_total_ms`，区分单步峰值和两步累计耗时。若只缩短停顿，仍需单独报告 TPOT 和 TTFT 代价。
2. `all` 统计全部 8 对计时。部署内的 `matched` 只保留目标及背景输出、目标输入和各步混步位置一致且核心计时齐全的样本。看 `pairs`、`inputs`、`orders` 和各指标 `valid`，再比较 `median_ms`、`mean_ms` 和改善对数 `lower`。SSE 合并多个 token 会导致部分间隔无法观测，`null` 不能当作 0。
3. 跨部署在不同时间运行，`first_step_matched` 只能对齐首步位置，第二步没有单步对应项。结合 `cells[].samples` 的 `positions`、`steps_ms` 和发送前间隔检查漂移。跨部署数据仅供观察，无法单独确定动态切换阈值。
4. 检查 `warmup`、`exclusions` 和 `rows`。背景首差的 `vs_steps` 给出相对双方每次混步的位置。先区分混步前、当步和混步后，再查 `shifted_by_step`。预热差异也会触发复核。输出相同仍无法证明内部 logits 或 KV 逐位相同。

## 复核批内行号

[G4I](G4I-run1.md) 中有 5 条记录在三次执行的本流历史和混步位置相同时发生输出分叉，涉及流 4 和 12。G4J 从已有的执行记录提取 D 卡每步的批内行号，不改变推理、计时或 `matched` 的判定。**已经用 `ff3e4c645` 跑完的实验只需使用新版实验包离线复核原目录**，无需重新启动服务。请将 `OUT` 设为原结果根目录，保留原摘要。

```bash
python3 -BS g4j_verify.py "$OUT" > g4j-recheck.json
```

在 `cells[].samples[].slots[步][流]` 读取实际行号，按客户端流下标索引。每对的 `shifted_slots_by_step` 列出每步行号变化的流，`background_changes[].slots` 分别记录左右两次执行的各步行号。这里的行号指模型输入中的背景行，与 KV 缓存的物理槽无关。

同一部署下的 `comparisons.*.slot_review` 只统计正式计时。每个计时对的每条背景流计一次，两步也只计一次。先单列任一步位置不同的 `shifted_position`，再单列首次混步前已有输出差异的 `changed_before_mix`。其余按每步行号都相同或至少一步不同分为 `same_slots` 和 `different_slots`，每组给出分母 `streams`、完整输出一致数 `unchanged`、首次差异在首步至末步之间（含两端）的 `at_or_between` 和末步之后的 `after_last`。跨部署缺少对应的第二步，`slot_review` 为 `null`。这项分组用于定位，不能证明行号变化导致输出差异。
