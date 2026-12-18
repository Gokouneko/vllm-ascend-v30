# G4E · 固定 QKV 与注意力输出投影，分别减少 MLP 两次投影的补行

**只需在原 PR #19884 三卡环境跑一次 [run_g4e.sh](run_g4e.sh)，带回 `$OUT/summary.json`。** 无需复制 G4D 的结果。沿用相同模型和输入。保留新的完整输出目录，用于复核逐层数值。

## 运行

联网 PC 在 fork 根目录执行以下命令。已有 `pcp-g4e.zip` 可跳过打包。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4e
```

将压缩包传入原来跑通 G4D 的 Qwen3-1.7B BF16、TP=1、Mooncake、HCCL 环境，解压到空目录。继续使用原来的 `pcp_shadow`、代理、模型和卡号。完整 72 次试验的 KV 若均不同约需 23.6 GiB，建议预留 30 GiB，服务与脚本须能访问同一结果目录。

```bash
unzip pcp-g4e.zip
cd pcp-g4e
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4e-$(date +%Y%m%d-%H%M%S)
bash run_g4e.sh --dry-run
bash run_g4e.sh
```

预演显示 `6 cells, 72 trials`。正式运行包含 48 次真实双卡分片、一次热前缀传输和 2813 次广播。每个负载第一次 L 会额外执行大量本地回放。服务停止后要从磁盘计算数值差异，请等脚本写出 `summary.json`。

- `G4E_PASS` 表示本轮通过严格检查。仍需独立计时才能判断 TPOT。
- `G4E_REVIEW` 返回 1。覆盖不足、状态或输出分叉、L 回放不稳定、两端都没省下任何投影行数均可触发。直接发摘要，无需重跑。
- `G4E_FAIL` 返回 1。请保留摘要和报错末尾。没有摘要时保留 `report.json` 或 `partial.json`。中间结果中的 `PENDING_NUMERIC` 表示尚未完成服务关闭后的数值比较。

## 为什么单独测试 MLP

[G4D 第 1 轮](G4D-run1.md) 中，只让 D 卡从固定补行改成本地行数，238 条可比背景 Decode 的状态全部改变。215 条最早在 `gate_up_out` 观测到变化，23 条在 `o_out`。G4E 保留 [G4C](G4C.md) 验证过的 QKV 和注意力输出投影行数，只改变 MLP 的执行方式。

| 组别 | D 卡 | H 卡 |
| --- | --- | --- |
| B1 | 原生混步对照，完整计算背景和续写 | 不参与 |
| L | 固定行数，首轮额外筛选本卡候选 | 固定行数，首轮额外筛选本卡候选 |
| E | 本地 MLP 输入，独立执行选中的 gate_up 和 down | 本地 MLP 输入，使用 H 卡自己的选择 |

续写 2048、3072、4096 分别与 8 或 16 路背景请求混步。每种负载使用与 G4D 相同的两套输入。第一套按 L、B1、E 执行，第二套按 B1、E、L 执行，再各自反序重复。仅第一套的第一次 L 参与筛选。第二套输入检验选定行数能否适用于不同请求。每个 E 走真实的分片注意力、KV 交换、写入、采样和复用路径。

## 如何选行数

[G4B](G4B.md) 把整个 MLP 作为一个单元调节。G4E 先在 L 真实前向中，分别取出两次矩阵计算的有效输入和对应输出，用同一个投影算子在本卡回放。回放不会额外执行注意力或通信，也不将回放输出传给下一层。

- [候选表](g4e_plan.py) 包含单段和双段。以 4096 × 16 为例，L 在 D、H 上的 MLP 均为 4112 行。D 有 2064 个有效行，可以一次算 2064 行，也可按原顺序分成 1040 和 1024 行。H 的 2048 个有效行可以拆成两个 1024 行。另试有限的补行高度。两段都在同一个混步内执行，不跨调度步。
- 28 层所有有效行的 BF16 位都必须与 L 一致，包括 D 上的背景行。一个候选发现首差就淘汰。每张卡、每个投影独立选择总物理行数最少的合格候选，同样行数优先单段。这个规则不保证耗时最短。
- 按 L 原高度和偏移每层都做重复对照。若此对照不稳定，该端两次投影均保留 L 布局并标记复核。E 的激活只处理本地有效行，仍要验证组合后的真实前向。
- 本轮不启动 AUTO 或跨步 Chunked Prefill，不作性能结论。不能将省下的行数直接换算成 TPOT 改善。

## 复核

先看 `totals.L` 和 `totals.E`。每组相对 B1 各有 24 对续写、288 条计划背景观测。检查两半 KV、末行隐藏状态、完整首步 logits、续写及复用输出。背景只统计实际混步位置、先前 token 和历史 KV 等均对齐的流。各输入的 `direct_decode.L_vs_E` 复用同一批试验，单列覆盖与差异。

`cells[].selection.D` 和 `.H` 分别记录本端的选择。`selected` 中每段按有效行数、物理行数、起始偏移排列。`saved_rows` 表示每层每个投影相对 L 减少的物理行数，`survivors` 包含 L 重复对照。完整 `report.json` 还包含 `scan`，可查各候选的首差层，层号从 0 开始。逐次结果内的 `projection_probe.mlp_probe.counts` 给出筛选轮与 E 执行时各层的实际投影行数，不含额外回放。

原始目录中 `C/g4d-values/` 沿用 G4D 数值文件格式。需要时在有 NumPy 的环境执行[离线复核](g4e_verify.py)，无需再次启动模型。

```bash
python3 g4e_verify.py "$OUT" --compact > g4e-recheck.json
```
