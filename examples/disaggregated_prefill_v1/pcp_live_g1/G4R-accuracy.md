# G4R 先核对 Decode 和续写 Prefill 精度

**当前先跑 28 轮精度对照，带回 `$OUT/report.json`。** 如果已经跑完或正在跑 172 轮 G4R，可以先用新版脚本离线复核原始目录，无需停掉任务或重复压测。

## 1. 获取实验包

在联网 PC 的 fork 根目录执行。打包只读取提交内容，复制到设备后无需重装 vLLM Ascend。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4r --out pcp-g4r-accuracy.zip
```

在 PR #19884 测试容器的空目录中解压，避免覆盖旧脚本。

```bash
unzip pcp-g4r-accuracy.zip
cd pcp-g4r
cat REVISION
```

### 已经有 172 轮的原始结果

把 `OUT` 指向原结果目录，确认里面有 `config.json` 和 `C/`。从上面解压出的新目录运行，旧目录保持原样。

```bash
python3 g4r_verify.py "$OUT" > g4r-recheck.json
```

带回 `g4r-recheck.json` 即可。脚本用原始逐层记录重建 Decode 对照，沿用当时的准入规则和实际路由。旧版没有保存两段续写 KV 的逐层指纹，报告中缺少 `append` 表示未测。仅凭旧版 `report.json` 无法补出这些证据。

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
