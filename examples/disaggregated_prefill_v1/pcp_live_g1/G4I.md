# G4I · 给试验 195 的流 2 补原生对照

**只跑一次 4096 × 16，沿用 G4H 第 1 轮的输入 2。** [离线复核](G4H-review.md)发现双卡试验 195 的流 2 在输出下标 34 混步、下标 69 首次分叉。同档其他 31 次计时没有一次让这条流在下标 34 混步。G4I 用两次独立原生执行和一次强制 PCP，检查这条完整轨迹能否在原生执行中出现。

## 在联网 PC 打包

在 fork 根目录执行。已有 `pcp-g4i.zip` 可直接带到实验机。不要覆盖 G4H 的脚本或原始结果。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4i
```

## 在实验机运行

沿用 G4H 的 Qwen3-1.7B BF16 权重、TP=1、vLLM、vLLM-Ascend、Mooncake、HCCL 和代理环境。在空目录解压。先确认 `G4H_OUT` 指向原始输出目录，里面应有 `config.json`、`summary.json` 和完整的 `C/`。仅有上传过的摘要无法比较 128 个输出 token。

```bash
unzip pcp-g4i.zip
cd pcp-g4i
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export G4H_OUT=/workspace/m0/pcp-results/g4h-run1
export OUT=/workspace/m0/pcp-results/g4i-$(date +%Y%m%d-%H%M%S)
bash run_g4i.sh --dry-run
```

预演应显示 `1 cell, 39 trials`。确认卡号、路径和试验数后，在同一终端执行。

```bash
bash run_g4i.sh
```

[启动脚本](run_g4i.sh)在服务退出后自动运行 CPU 比较。若状态是 `G4I_REVIEW`，脚本完成比较后仍会保留退出码 1。先看文件，无需马上重跑。

| 情况 | 回传文件 |
| --- | --- |
| `comparison.json` 中 `summaries_verified=true` | 只需 `$OUT/comparison.json`，建议命名为 `pcp-live-g4i-run1-comparison.json` 推到 `pcp/results` |
| 实验完成但找不到 G4H 原目录 | 保留 `$OUT/summary.json`。若能恢复 G4H 目录，用下面的命令补比较 |
| `G4I_COMPARE_FAIL` 或 `G4I_FAIL` | 发摘要、比较文件和报错末段。保留两轮原始目录供排查 |

补比较只需要 CPU。在本轮解压目录执行，输出放到新文件。

```bash
python3 -BS g4i_compare.py "$OUT" --g4h "$G4H_OUT" > g4i-recheck.json
```

## 这轮改变了什么

- 输入保持 `seed=19884`、输入 2、8192 token 前缀、4096 token 续写和 16 条背景流。每条流输出 128 个 token。客户端等待所有流至少收到 33 个 token 后再发续写，G4H 为 32。发出时机只能增加命中机会。实际混步下标由执行记录中的行号、长度和采样结果核对，不能从客户端门槛推定。
- [计划](g4i_plan.py)包含一组预热和 12 组计时。每组各跑一次原生 B1、独立原生 R 和强制双卡 E。前后半程各覆盖三者全部六种顺序。预期共 39 次、13 次分片、783 次广播和一次前缀传输。E 沿用 G4H 的确认流程和投影布局。没有动态组、分块续写或逐层快照。
- 本轮只验证输出和位置，不参与 TPOT 阈值选择。线上逻辑不变。所有试验、背景流、输出位置与批内行号均从 0 计，计时组从 1 计。

## 怎么判读

1. [比较脚本](g4i_compare.py)重新校验两轮原始目录与各自摘要，确认参考为试验 195、流 2、位置 34、行号 1、首差 69，并比较提示及完整输出。只导出位置、计数和相等关系。预热不计入比较。每条路径分母为 12。
2. 先看 `counts.B1` 和 `counts.R`。`at_34` 是实际到达位置 34 的次数。`full_matches` 统计全部 128 个输出与试验 195 一致的次数。`matches_at_34` 再要求位置相同，`matches_at_34_slot_1` 还要求行号相同。即使只在其他位置复现，也说明该轨迹可以由原生路径产生。
3. `same_focus_input` 要求位置和流 2 的混步前输出一致。`same_batch` 进一步要求所有流的混步前输出、位置和执行顺序一致。`matches_same_batch` 记录在这些条件下流 2 也完整复现的次数。若对照数为零，保留证据不足的结论。
4. `rows` 逐次对比历史试验 195，`first_output` 是与 195 的首差，`first_vs_original_native` 是与 195 同组原生参考的首差。值为 `null` 表示完整输出相同。`cell.rows` 另列本轮同组对照。若在可比输入下 B1、R 输出一致且仅 E 反复出现晚分叉，再优先做逐层定位。
5. `G4I_PASS` 只表示本轮至少一组在位置 34 的整批输入与顺序对齐，且未触发本轮输出差异检查。是否复现试验 195 看独立的 `counts`。即使生成结果相同，也不能据此证明 logits 或 KV 逐位一致。
