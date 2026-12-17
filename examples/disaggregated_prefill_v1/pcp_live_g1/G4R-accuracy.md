# G4R 先核对 Decode 和续写 Prefill 精度

**已有 172 轮 G4R 的原始目录时，先离线复算一次，带回 `g4r-recheck.json`。** 不启动模型，无需重复压测。28 轮专用实验用于补测旧目录没有保存的续写 KV 和末层隐藏状态。

## 1. 获取实验包

在联网 PC 的 fork 根目录执行。打包只读取提交内容，复制到设备后无需重装 vLLM Ascend。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4r --out pcp-g4r-review.zip
```

在 PR #19884 测试容器的空目录中解压，避免覆盖旧脚本。

```bash
unzip pcp-g4r-review.zip
cd pcp-g4r
cat REVISION
```

### 已经有 172 轮的原始结果

把 `OUT` 指向原结果目录，确认里面有 `config.json` 和 `C/`。从上面解压出的新目录运行，只需要 Python 标准库。也可以直接在最新分支的 `examples/disaggregated_prefill_v1/pcp_live_g1` 目录中执行。

```bash
python3 -S g4r_verify.py "$OUT" > g4r-recheck.json
```

带回 `g4r-recheck.json` 即可。复算保留原来的路由和计时统计，原报告为 `G4R_REVIEW` 时仍会返回 1。旧版未保存两段续写 KV 的逐层指纹，报告中缺少 `append` 表示未测。仅凭旧版 `report.json` 无法补出这些证据。

#### 首轮要查的 6 对背景输出差异

首次 172 轮报告的 176 条背景流观测中，可比的 136 条在所有采集点和生成序列上都一致。另 36 条因混步位置不同、2 条因先前 token 不同、2 条因历史 KV 不同被排除。4096 × 16 的原生 B1 与分段 S 精度对照只对齐 32/64 条。该组出现了下面 6 对 `background_changed`，其中包括一次原生对原生。这个标记优先于位置检查，无法单独说明分叉发生在哪一步。

| 阶段 | 对号 | 真实路径 | 核对重点 |
| --- | --- | --- | --- |
| `trace` | 1、3 | B1 与 S | 第 11 号流混步位置不同，首个不同 token 的下标分别为 49、44 |
| `calibration` | 12、13、15 | B1 与 S | 查看发生分叉的流、两侧混步位置及首差下标 |
| `validation` | 7 | B1 与 B1 | 检查相同现象能否在原生对照中出现 |

读取各阶段的 `position_review.details`。每行的 `pair` 从 1 开始。两侧顺序固定为原生对照、另一侧实际执行路径，`trials` 保留原运行下标。`background` 中各流的 `first_output`、`mixed_positions` 和 `slots` 都从 0 开始。按 `vs_mixed` 的 `before`、`at`、`after` 分别判断首差在两侧混步前、当步或之后。`received_before_send` 只反映客户端收到了哪些 token。两侧混步位置相同仍需核对历史和输入。

16 路时，`focus.trajectories` 用局部编号表示第 11 号流相同的背景输入、续写输入和完整背景输出。编号仅在同一负载、同一阶段有效。`focus.common_tail` 只在追踪阶段提供。按共同的输出下标，从较晚混步的下一步开始，比到首个不同 token 产生的那一步为止。`first_hidden` 给出该区间内第一次末层隐藏状态不同的位置，`at_下标` 记录双方的活跃请求数、物理行号、总计算行数。`no_overlap` 表示没有可比区间，`unavailable` 表示缺少证据。若 `same_mixed_position=false`，共同区间只能用于定位，不能把差异直接归因给 PCP。

另看 `trace.diagnosis.other_pair_controls`。它用其他对的 B1 和候选交叉复核，仍然要求同一逻辑流的混步位置、历史 KV、混步前输入一致。这些组合复用了已有样本，独立列示，不计入准入或 TPOT 统计。计时阶段缺少逐层证据，无法回推内部张量是否相同。

### 还没有运行 G4R

沿用原模型、代理目录、卡号和通信环境。在新解压目录执行以下命令。

```bash
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE="${P_DEVICE:-8}" D_DEVICE="${D_DEVICE:-9}" HELPER_DEVICE="${HELPER_DEVICE:-10}"
export OUT=/workspace/m0/pcp-results/g4r-accuracy-$(date +%Y%m%d-%H%M%S)
bash run_g4r.sh --accuracy-only --dry-run
bash run_g4r.sh --accuracy-only
```

预演应显示 `6 cells, 28 trials` 和 `Accuracy only`。正式执行包含 14 对相邻的 B1 与真实 PCP，共 14 次双卡分片、一次热前缀传输、841 次广播。4096 × 16 跑 4 对，其余 5 组各跑 2 对。[候选计算方式](G4R.md) 和原实验相同。此模式不做性能校准、AUTO 决策或跨步调度。未加 `--accuracy-only` 时仍会运行完整的 172 轮。

- `G4R_REVIEW` 会退出 1。表示存在差异、对照不完整或缺少行序。直接发回 `report.json`，不用因此重跑。
- `G4R_PASS` 在 `accuracy_only=true` 时表示这批输入通过逐位一致性和覆盖检查。它只代表本轮精度观测，不能据此判断性能或其他输入。
- `G4R_FAIL` 表示数据校验或运行异常。请带回报告和最后的报错，缺少报告时带回已有的 `partial.json`。

## 2. 精度要分开看

早期无背景解码的 G1 在两段新增 KV 上都测过数值差异，贪心生成的 token 仍然相同。G4 混步中有 132 条可比较的背景 Decode 观测，其中 4 条生成序列分叉，100 条内部状态没有完全对齐。两个实验的批次不同。新入口在同一组请求上同时检查两类证据。

| 问题 | 报告位置 | 判断方法 |
| --- | --- | --- |
| 两段 Prefill 的 KV 是否与原生相同 | `cells[].append.paired` | 在 D 卡提交的完整缓存中，按逻辑位置对比前半 D、后半 H 的 K 和 V。`differences[].first_kv_layer` 分列首个不同层，0 为第 0 层，`null` 表示未发现差异 |
| 首 token 使用的隐藏状态与最终输出是否一致 | `cells[].append.paired.differences` | 查看 `last_hidden_changed`、`first_output` 和 `first_reuse_output`。续写输入不一致时排除，复用输入不同则标记 `different_input` |
| 哪些背景流真正可比 | `cells[].trace.diagnosis` | 用真实槽位对齐逻辑流，要求位置、混步前的 token、历史 KV 和续写输入一致。`missing_streams` 表示从未对齐的流 |
| 原生自身是否也变 | `native_repeat` 和 `candidate_repeat` | 分别比较不同次 B1 和不同次候选。Decode 看 `trace.diagnosis`，续写看 `append`。组合复用了同一批运行，不能当成独立样本 |
| 哪些差异会稳定复现 | `trace.diagnosis.repeatable_differences` | 同一逻辑流至少两对同输入、同历史对照，两个路径各自稳定，跨路径出现差异。结合 `first_stage_by_stream` 查层号与位置 |
| 改行数能否复现实际差异 | `trace.diagnosis.replay` | 仅在首差算子输入相同、原生重复稳定且算子最终输出不同的行上比对。`eligible` 为可比数，`same_shape_matches` 为使用候选行数回放后命中真实候选输出的次数。没有对应行数回放时为 `null` |

哈希相同用于确认 BF16 逐位一致。哈希不同只能确定存在差异，无法给出误差幅度或任务质量损失。`review_reasons` 逐项区分样本覆盖、原生或候选自身波动、背景 Decode 差异和续写状态差异。优先排查可重复、首差位置明确且同输入回放可以复现的案例。

## 3. 精度确认后的负载实验

下表记录下一步待验证的假设，本版尚未启用。用相同模型、输入、前缀和背景流，分别跑原生连续续写、原生 Chunked Prefill、单步 PCP、PCP 加 Chunked Prefill 四组。每种负载先对照输出、逐段新增 KV 及续写后复用结果，再关闭探针计时。

| 解码负载 | 优先验证的执行方式 | 关键风险 |
| --- | --- | --- |
| 轻载 | 一个调度步完成整段续写，D 和 H 在步内分片 | 单次长混步仍可能拉长少数背景请求的 token 间隔 |
| 重载 | 整段续写拆到多个调度步，每步只对当前 chunk 做 PCP，同时推进背景 Decode | 每步重新通信和重复调度可能增加总耗时，小块可能得不偿失 |

以 4096 token 为例，轻载时 D、H 各处理 2048。重载时可先试两个 2048 的 chunk，每步 D、H 各处理 1024。每步推进实际完成的 token 数，下一步两端都要能读取前一步已提交的 KV，位置和因果掩码连续。最后一个 chunk 才为续写请求采样。分块会再次改变计算形状，需逐块复验精度。

轻重载分界待测。先按活跃 Decode 路数、上下文长度、注入前单步耗时与 token 间隔、续写长度和 H 可用性分组。主要看背景整段 TPOT、P99 token 间隔和最长停顿，同时核对续写 TTFT、吞吐和每步通信成本。若只有单次峰值降低而整段 TPOT 上升，保留该负载的原生对照并继续评估。
