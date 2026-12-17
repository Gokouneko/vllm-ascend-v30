# G4R · 按负载复核 PCP 精度与背景 TPOT

**当前优先按 [G4R 精度对照](G4R-accuracy.md) 检查 28 轮。** 已跑完完整 G4R 的用户也可按该文档离线复核原始目录。

本页说明 172 轮完整实验。重点看 4096 个续写 token、16 路背景解码这组能否通过准入，独立验证时背景 TPOT 能否降低。另 5 组用于检查投影和 MLP 行数变化对背景解码精度及耗时的影响。

## 1. 运行

从联网 PC 在 fork 根目录打包，已有 `pcp-g4r.zip` 可跳过。打包脚本读取当前 Git 提交，输出到当前目录。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4r
```

将包转到原 PR #19884 测试容器，在空目录解压。沿用 Qwen3-1.7B BF16、Mooncake、HCCL、`pcp_shadow` 代理目录和 P、D、H 三张卡。下面的默认路径和卡号可用原有环境变量覆盖。每次使用新的输出目录。

```bash
unzip pcp-g4r.zip
cd pcp-g4r
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4r-$(date +%Y%m%d-%H%M%S)
bash run_g4r.sh --dry-run
bash run_g4r.sh
```

预演应显示 `6 cells, 172 trials on one resident P/D/H deployment.`。正式运行会启动服务、压测、关闭服务并复算报告。不要在同一组卡上同时运行其他实验。

- **`G4R_REVIEW` 退出码为 1，直接带回报告即可。** 对照丢失、精度差异、AUTO 没有切换或收益不稳定都可能触发。先按负载看结果。
- `G4R_PASS` 表示本轮覆盖了两条路径，所有负载都满足完整性检查，获准分片的负载在两种顺序下都观察到收益。结论限于本轮模型和输入。
- `G4R_FAIL` 表示执行或校验异常。带回 `report.json` 和最后的报错，缺报告时带回已有的 `partial.json`。

请保留原始目录。若需要离线复算，从解压目录运行 `python3 g4r_verify.py "$OUT" > g4r-recheck.json`，无需启动模型。复算遇到 `REVIEW` 也返回 1。

## 2. 为什么复核

[G4](G4.md) 首轮完成 120 轮，36 次实际 PCP 都由精度检查和校准指定。独立验证的 24 个 AUTO 请求全部走原生 B1，其中 20 次受精度限制，4 次缺少有效计时对。验证阶段只能衡量原生对照波动。

下表给出 G4 首轮结果和 G4R 预先指定的候选计算方式。分母为混步时输入、位置和历史 KV 等条件可对齐的背景流观测数。完整一致要求输出 token、末层隐藏状态、新写 KV 和所采集中间结果都相同。有效计时对仅指 G4 校准阶段。

| 续写长度 × 背景路数 | 输出相同 | 完整一致 | 有效计时对 | G4R 候选 |
| --- | ---: | ---: | ---: | --- |
| 4096 × 16 | 26/26 | 26/26 | 1/4 | S |
| 4096 × 8 | 16/16 | 6/16 | 2/4 | OS |
| 3072 × 16 | 26/28 | 0/28 | 0/4 | M |
| 3072 × 8 | 16/16 | 0/16 | 3/4 | M |
| 2048 × 16 | 28/30 | 0/30 | 0/4 | M |
| 2048 × 8 | 16/16 | 0/16 | 4/4 | OM |

4096 × 16 有 3 对背景输出在发送续写前就已不同。唯一可用的一对由 B1 先跑，分片后最长停顿缩短 22.95 ms，整段平均 TPOT 降低 0.082 ms/token。单对数据不足以判断收益。其他负载共 100 条观测出现内部差异，最早在 `gate_up_out` 看到 74 条、`mlp_out` 14 条、`mlp_in` 8 条、`qkv_in` 4 条。首个可见差异只用于确定复核位置，尚不能据此确认根因。

## 3. 候选执行方式

设 `U` 为续写长度，`n` 为同时解码的背景路数。原生 B1 在 D 上处理 `n + U` 行。候选均沿用真实双卡连续分片，D 处理背景和前半段续写，H 处理后半段。D 的本地 QKV 行数为 `n + U/2`。仅在指定的 D 端算子内补零行，输出立即裁回本地长度，补行不参与注意力、KV 写入或采样。

| 候选 | D 端 `o_proj` 行数 | D 端 MLP 行数 |
| --- | --- | --- |
| S | `n + U/2` | 依次计算 `n + U/4` 和 `U/4` |
| OS | 补至 `n + U` | 与 S 相同 |
| M | `n + U/2` | 一次补至 `n + U` |
| OM | 补至 `n + U` | 一次补至 `n + U` |

4096 × 16 保留原来的 S，扩大配对样本。4096 × 8 在 MLP 前已出现差异，先检验输出投影。3072 两组及 2048 × 16 重点检验 MLP。2048 × 8 同时检查这两处。补行会增加计算开销，可能消耗分片节省的时间。每种负载只实测一个候选与 B1 的端到端差异，不能跨负载推断某个算子的独立收益。

## 4. 如何区分精度与性能

固定热前缀 8192，背景每路输出 128 个 token。所有负载交错运行，同一负载的相邻对交换先后顺序。固定候选只规定选中 PCP 时的计算方式，AUTO 仍根据本次校准决定是否启用。

| 轮次 | 阶段 | 4096 × 16 | 其他每组 | 用途 |
| --- | --- | ---: | ---: | --- |
| 1–28 | `trace` | 4 对 | 2 对 | B1 与候选逐层对比，同输入回放仅在 B1 执行 |
| 29–100 | `calibration` | 16 对 | 4 对 | 关闭回放及逐层采集，对比 B1 与候选的实际耗时 |
| 101–172 | `validation` | 16 对 | 4 对 | 新请求对比 B1 与 AUTO，计入准入和双端确认成本 |

第 100 轮后生成 `C/profile.json`。沿用 [G4 准入条件](G4.md)，可对齐的背景流必须保持一致，16 路时还检查第 11 号流后续隐藏状态。计时至少有 3 对有效，覆盖两种执行顺序。两种顺序下最长停顿、峰值对 TPOT 的额外影响、续写 TTFT 和 D 混步耗时的配对差中位数都要下降。若整段 TPOT 在两种顺序下都升高，则保留 B1。验证数据不参与选路。

新增同输入复核在 B1 的每一层复用该层真实输入，比较前 `n` 行输出。每个 `cells[].trace.replay.changed` 字段的分母是同一格的 `observations`，即原生精度轮次乘以 28 层再乘以 `n`。计数单位为一层中的一条背景流。

- `repeat_o` 和 `repeat_mlp` 重复原生行数。若相同输入、相同行数下输出仍变化，则 `unstable_repeat` 为真，该组禁止开启 PCP。
- `local_o` 和 `local_mlp` 使用 `n + U/2` 行，`S` 使用 `n + U/4` 行，`decode_mlp` 只用 `n` 行。变化数用于诊断行数敏感性。实际准入检查候选真实执行的逐层结果和整段输出。
- `trace.first_stage` 增加 `o_in`、`o_out`、`down_in` 和 `down_out`，用于区分投影前后和 MLP 内部的首个可见差异。离线检查同时核对执行行数，并拒绝混入计时轮的回放记录。

## 5. 如何判断 TPOT

先看 `auto_modes` 中 36 个 AUTO 请求的 `C` 次数和 `auto_switches`。`link.splits` 包含指定的 50 次双卡计算，预期总广播数为 `29 + 58 × (50 + AUTO 实际分片次数)`。每种负载分别读 `candidate`、`reason`、`calibration.valid`、`validation.valid` 和 `dropped`。

只从启用 PCP 的负载读取 `validation.metrics.bg_tpot_mean_ms`，并结合 `metric_columns` 看两种顺序下的配对差中位数。差值按 AUTO 减 B1 计算，负数表示缩短。`lower_in_both_orders` 表示两种顺序下停顿、续写及整段 TPOT 指标都下降。`native_control` 只反映原生路径的波动。`insufficient_pairs`、`mixed_step_uncertain` 和 `tpot_uncertain` 都不足以确认改善。若有输出差异或样本剔除，需同时检查该格的 `status` 和原因。

本轮仍使用专用常驻 H，在实验 worker 中对一次完整续写决策。没有改变生产调度器、跨步拆分续写或引入 H 自身的解码负载。
