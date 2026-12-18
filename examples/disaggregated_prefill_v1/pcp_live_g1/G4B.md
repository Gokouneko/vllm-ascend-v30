# G4B · 在保持续写精度的前提下减少两端补行

**沿用 G4A 环境，正式执行一次 `bash run_g4b.sh`，只需带回 `$OUT/summary.json`。** 完整 `report.json` 和逐轮目录请保留在实验机上。每种负载都在第一轮 F 用实际输入筛选行数，后续两轮 L 用固定方案执行真实 PCP，并与同组原生 B1 对照。

## 1. 启动

联网 PC 在 fork 根目录打包。已经拿到 `pcp-g4b.zip` 可直接进入实验环境解压。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4b
```

在原 PR #19884 容器的新目录执行，沿用 Qwen3-1.7B BF16、TP=1、Mooncake、HCCL 和原有的 `pcp_shadow`。模型路径与设备号按 G4A 的设置传入。

```bash
unzip pcp-g4b.zip
cd pcp-g4b
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4b-$(date +%Y%m%d-%H%M%S)
bash run_g4b.sh --dry-run
bash run_g4b.sh
```

预演应显示 `6 cells, 36 trials`。每格首个 F 需要多次本地回放和 CPU 位比较，预计比其他轮慢。使用同一组常驻 P/D/H，预期 36 次混步、24 次真实分片、一次热前缀传输、1421 次广播。不要复用旧的 `OUT`。

| 结果 | 处理 |
| --- | --- |
| `G4B_PASS` | 发送 `summary.json`。只代表本批输入与已验证的负载。 |
| `G4B_REVIEW` | 退出码 1。可能是背景覆盖不足、出现差异、F 回放不稳定或该负载没有减少行数。直接发送 `summary.json`，无需重跑。 |
| `G4B_FAIL` | 退出码 1。发送 `summary.json` 和最后的报错。没有摘要时带回 `report.json` 或 `partial.json`。 |

## 2. 上一轮的结论

[G4A](G4A.md) 的 40 轮执行全部完成。对每个负载，两组前后顺序相反，每组中不同方案共用一个 B1。下表的续写完全一致要求 D、H 两段 28 层的 K/V、末行隐藏状态、续写和复用生成序列均匹配。

| 对照 | 续写完全一致 | 可比背景 Decode 一致数 / 计划数 | 续写发送前就有输出分叉的背景观测 |
| --- | ---: | ---: | ---: |
| R 原 G4R 组合 | 0/12 | 123/144 | 11 |
| Q 仅在 R 上补齐双端 QKV，限 2048 | 0/4 | 45/48 | 3 |
| F 双端 QKV、输出投影、MLP 全部补齐 | 12/12 | 115/144 | 11 |

三组的续写和复用生成序列均与 B1 相同。只有 F 同时恢复了所有被检查的内部状态。R 在 2048 两端均从 `qkv_out` 出现差异。Q 恢复了第 0 层 K/V，但 2048 × 8 的 H 和 2048 × 16 的两端仍从 `o_out` 出现差异。R 的 3072 和 4096 在 H 都从 `o_out` 分叉，4096 × 8 的 D 首差点为 `mlp_out`。这些是最早发现差异的观测点，尚未确认具体底层算子的实现原因。

F 的 115 条可比背景流逐层观测、混步隐藏状态、新 KV 和输出均一致。其余 29 条中 13 条混步位置不同、8 条之前的 token 不同、8 条历史 KV 不同。72 个负载与流编号组合覆盖了 71 个，2048 × 16 的流 1 没有可比样本。三组的 25 次输出分叉两边都发生在续写请求发送前，不能归因于本次 PCP。分组间共享原生样本，这些计数不能视作独立重复。

## 3. 本轮选择与验证

如果有 `n` 条 Decode、续写长度为 `U`，D 有效行数为 `n + U/2`，H 有效行数为 `U/2`。F 在两端每个主要线性计算都执行 `n + U` 行。它能提供精度对照，额外计算可能抵消 PCP 降低 TPOT 的收益。

- 每格依次执行 **F、B1、L、L、B1、F**。只有首个 F 筛选行数。末次 F 关闭候选回放，用来检查首轮额外观测是否改变结果。两次 L 各自使用新会话，共用同一套已选参数。
- 首个 F 在 D 和 H 本卡分别保留本地输入和实际输出做对照。用同一个算子和输入，回放 QKV、输出投影以及完整 MLP。D 的比较包含背景行。逐层比较裁回的全部有效输出的 BF16 位，候选出现一次差异即淘汰。回放结果不参与真实前向。
- [候选行数](g4b_plan.py) 包括本地高度、若干较小补行高度、128 行边界以及完整高度。D 从首行放置。H 另试两种靠末尾放置的高度，完整高度保留原生偏移。对每端每个算子独立选择 28 层都通过的最小候选。同高时优先偏移 0。该选择只在本次枚举范围内成立。
- 若完整高度在相同输入上重跑都不一致，该端全部沿用 F 并标记 `unstable_full_replay`。若两端均无行数减少则标记 `full_heights_only`。若 B1 与 F 的续写或投影有差异，则 L 也要复核。
- 两轮 L 都重新走实际的分片、注意力、KV 交换、写入、采样及后续复用。比较固定方案与 B1 的输出、KV 和隐藏状态。回放通过不等于真实分片已经通过。

筛选只针对本批实际输入。当前不启用动态路由或 Chunked Prefill。**本轮不测 TPOT**，各算子的每行计算量不同，省下的行数不能直接换算为端到端收益。

## 4. 读摘要与离线复核

1. 先看 `by_arm.F`、`by_arm.L` 的 `append_matched` 是否达到 12，再核对各格 `comparisons` 下的 `append.complete_match` 和 `projections.complete_match`，包括原生与分片各自的重复结果。
2. 在 `cells[].selection.D` 和 `.H` 查看 `stable`、完整高度 `baseline`、各算子的 `chosen` 和每层 `saved_rows`。高度参数均为 `[执行行数, 有效区起始行]`。完整报告中的 `search` 另外保存候选顺序和首个不一致的层号，层号从 0 开始。
3. 在各方案的 `decode` 中检查可比数、排除项、各流覆盖、`aligned_change` 和重复对照。在 `branches` 下分别查看分叉发生在请求发送前还是发送后，以及与实际混步的位置关系。覆盖不完整时保留 REVIEW。
4. 若需离线重建，在包目录运行下列命令。复核器会从首轮记录重新选行并核对后续实际执行的行数和偏移。REVIEW 时第一条命令退出码为 1，报告仍保留。

```bash
python3 -S g4b_verify.py "$OUT" > g4b-recheck.json
python3 -S g4b_summary.py g4b-recheck.json > g4b-recheck-summary.json
```
