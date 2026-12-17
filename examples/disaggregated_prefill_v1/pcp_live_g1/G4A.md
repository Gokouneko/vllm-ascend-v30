# G4A · 检查续写 Prefill 的双卡投影精度

**在 G4R 原环境运行一次 `bash run_g4a.sh`，带回 `$OUT/report.json`。** 这轮用 40 次真实混步检查一个问题。双卡分片后，如果让线性层按原生矩阵行数和原生行位置计算，D、H 两段新增 KV 和生成首个 token 用到的隐藏状态能否与原生逐位一致？

## 1. 启动

联网 PC 在 fork 根目录执行。已有 `pcp-g4a.zip` 可跳过打包。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4a
```

把包转到原 PR #19884 容器，在空目录解压。沿用 Qwen3-1.7B BF16、Mooncake、HCCL 和原有 `pcp_shadow` 代理。保留原有模型路径和卡号。

```bash
unzip pcp-g4a.zip
cd pcp-g4a
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4a-$(date +%Y%m%d-%H%M%S)
bash run_g4a.sh --dry-run
bash run_g4a.sh
```

预演应显示 `6 cells, 40 trials`。正式运行在一组常驻 P、D、H 上完成。每次使用新的输出目录，并保留旧结果目录。

- `G4A_REVIEW` 的退出码是 1。只要有一组存在差异或覆盖不完整就会得到这个状态。即使 F 全部恢复，只要现有方案 R 仍有差异，也会返回 REVIEW。**请直接发回报告，无需重跑。**
- `G4A_PASS` 表示本次全部对照都通过，包括原有方案。结论只覆盖该批输入和已检查的观测点。
- `G4A_FAIL` 表示执行或审计异常。带回 `report.json` 和最后的报错，缺少报告时带回已有的 `partial.json`。

如需离线复核本轮，运行 `python3 -S g4a_verify.py "$OUT" > g4a-recheck.json`。本轮无须重复跑 G4R。

## 2. 为什么单查 Prefill

[G4R 精度检查](G4R-accuracy.md) 的 172 轮复算和 28 轮精度实验分别有 136/176、153/176 条可比的背景流观测。这些样本的输出、混步隐藏状态、新 KV 和所采集的逐层结果全部一致。两轮合计有 63 条无法对齐，含混步位置不同 57 条、此前 token 不同 3 条、历史 KV 不同 3 条。没有可比证据的行不计作精度通过。

这两份报告均缺少 `position_review`，尚无法逐对判定此前 6 对背景输出分叉与混步的先后关系。G4A 会记录新一轮中每对请求的混步位置。

28 轮实验中，14 对续写和后续复用的生成序列全部相同，但 14 对的新增 KV 和末行隐藏状态都与原生有差异。原生内部和分片内部的重复比较各有 11/11 一致，组合复用了同一批观测。

| 续写长度 | 原生与分片对数 | D 的 K / V 首差层 | H 的 K / V 首差层 |
| --- | ---: | --- | --- |
| 2048 | 4 | 0 / 0 | 0 / 1 |
| 3072、4096 | 10 | 1 / 1 | 1 / 1 |

层号从 0 开始。2048 的差异在第 0 层就能从 KV 缓存中读到。只调整这一层后续的输出投影或 MLP 无法修复已写入的 K/V。其余负载第 0 层的 K/V 一致，须继续检查 QKV 投影、注意力输出、输出投影、MLP 和第 1 层的输入输出。仅凭哈希不同无法断定产生原因、误差大小或质量损失。

## 3. 四种执行方式

每个负载执行两组，第二组反转顺序。3072 和 4096 每组执行 R、B1、F，2048 每组执行 R、B1、Q、F。每组共用一个 B1 对照。总共 12 轮 B1、12 轮 R、4 轮 Q、12 轮 F。计 28 次真实 PCP、一次热前缀传输、1653 次广播。

| 标识 | 目的 | D 端执行 | H 端执行 |
| --- | --- | --- | --- |
| B1 | 单卡原生基线 | 背景 Decode 与完整续写混步 | 本轮不参与 |
| R | 复现上轮结果 | 保留原先按负载指定的 S、OS、M、OM | 保留本地半段计算 |
| Q | 单独检验 QKV 行数与行位置，仅测 2048 | 在 R 基础上补齐 QKV | 在 R 基础上补齐 QKV |
| F | 检验全部主要线性计算 | 补齐 QKV、输出投影和整块 MLP | 补齐 QKV、输出投影和整块 MLP |

设背景路数为 `n`、续写长度为 `U`。补齐的算子按 `n + U` 行运行。D 保留起始的 `n + U/2` 行，H 的本地 `U/2` 行从 `n + U/2` 的偏移开始放置。其余位置填零，只取回本地有效行。以 2048 × 8 为例，两端对照算子均执行 2056 行。D 有效行是 `[0,1032)`，H 有效行是 `[1032,2056)`。

两端只在算子内部补行。实际 token、绝对位置、注意力长度、因果掩码、逐层 KV 通信、写入槽位及采样流程保持不变。补行和观测会增加计算、显存及同步开销，**本轮只验证精度，不作 TPOT 结论**。不启用 AUTO 或 Chunked Prefill。

## 4. 如何判断

1. 先看 `by_arm`。R 负责复现，F 在 12 对中与 B1 对比，Q 在 4 对 2048 中与 B1 对比。`append_matched` 要求两段所有层 K/V、末行隐藏状态、生成 token 和后续复用结果一致。它不代表背景 Decode 也已通过。各方案共用本组原生数据，不能把各列分母相加当成独立实验次数。
2. 查看 `cells[].comparisons` 下各方案的 `projections.paired.D` 和 `projections.paired.H`。两段都记录第 0 层 QKV 投影、输出投影和 MLP 的输入输出，以及第 1 层 QKV 投影的输入输出。`first_stage` 统计这些观测点中最早发现差异的位置。`first_kv_layer` 分别统计 K、V 从缓存读回后首次不同的层号。`first_observed` 按计算依赖关系合并两者，不能据此确定实际写入时间或根因。逐对差异可查 `append.paired.differences`。
3. 2048 优先比较 R 与 Q。若第 0 层 QKV 输入相同、R 的输出和 KV 有差异且 Q 恢复一致，则支持行数或行位置影响了投影结果。如果 QKV 输出一致而已写入 KV 不同，继续检查 Q/K 归一化、RoPE、传输和槽位写入。若只有 F 恢复，按首差层进一步缩小范围。
4. 如果 F 的第 0 层 K/V 已对齐，`o_in` 仍不同，需要检查注意力输入及算子路径。若 `o_in` 相同、`o_out` 不同，再查输出投影。若首差移到更深层，保留首次发生差异的缓存层和两侧记录。
5. 同时核对 `trace` 中的 `aligned`、`same_all_stages`、`same_output_hidden_kv`、`diagnosis` 和 `position_review`。位置漂移单列。`review_reasons` 会提示缺失证据、重复运行波动和跨路径差异。
