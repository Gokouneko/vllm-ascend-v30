# G4D · 分开检验去掉 H 卡和 D 卡补行的影响

**在原 PR #19884 三卡环境只跑一次 [run_g4d.sh](run_g4d.sh)，带回 `$OUT/summary.json`。** 无需先跑 G4C 或复制原生测试结果。保留完整输出目录供离线核查。本轮专测精度，暂不启用 AUTO、跨步分块或性能计时。

## 运行步骤

联网 PC 在 fork 根目录打包。已有 `pcp-g4d.zip` 时跳过。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g4d
```

实验机沿用 G4B 已跑通的 Qwen3-1.7B BF16、TP=1、HCCL、Mooncake、代理和 `pcp_shadow`。使用本地高速结果盘。完整 96 次试验的新增 KV 若均不同需要 31.5 GiB，建议预留 36 GiB。每次使用新目录，张量按内容去重。服务与脚本须能访问同一结果目录。

```bash
unzip pcp-g4d.zip
cd pcp-g4d
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export P_DEVICE=8 D_DEVICE=9 HELPER_DEVICE=10
export OUT=/workspace/m0/pcp-results/g4d-$(date +%Y%m%d-%H%M%S)
bash run_g4d.sh --dry-run
bash run_g4d.sh
```

预演显示 `6 cells, 96 trials`。正式运行预计 72 次双卡分片、一次热前缀传输和 4205 次广播。服务关闭后仍要从磁盘读取数据并计算差异，请等脚本输出 `summary.json`。

- `G4D_REVIEW` 返回 1。数值差异和覆盖不足都可能触发，先发摘要即可，无需重跑。
- `G4D_PASS` 表示这些观测均通过严格检查，发摘要即可。
- `G4D_FAIL` 返回 1。发摘要和报错末尾，另保留日志。运行中间的 `partial.json` 里 `PENDING_NUMERIC` 表示尚未计算数值误差。

## 为什么做四组

[原生实验第 1 轮](Native-PCP-run1.md) 表明，没有背景 Decode 时原生 PCP 也能产生稳定的投影差异。这里要检查两件事。去掉 H 卡补行如何影响续写，以及再去掉 D 卡补行是否影响同一步中其他请求。保留严格的逐位对照，原生三条样本的误差范围只供参考。

| 组别 | D 卡 | H 卡 | 4096 续写和 16 路 Decode 时的物理行数，依次为 QKV、输出投影、MLP |
| --- | --- | --- | --- |
| B1 | 完整混步 | 不参与 | D 为 4112 / 4112 / 4112 |
| L | [G4C 固定行数](G4C.md) | G4C 固定行数 | D 为 2064 / 2128 / 4112，H 为 2048 / 2112 / 4112 |
| H0 | 与 L 相同 | 只算本地有效行 | D 为 2064 / 2128 / 4112，H 为 2048 / 2048 / 2048 |
| U | 只算本地有效行 | 只算本地有效行 | D 为 2064 / 2064 / 2064，H 为 2048 / 2048 / 2048 |

- 续写长度 2048、3072、4096，背景为 8 或 16 路。沿用相同的 8192-token 热前缀，两套 G4C 输入，每套重复两轮，第二轮反转四组顺序。三种分片都由 D 处理前半段和背景请求，H 处理后半段。
- 每组四次执行共享一条 B1 对照。L、H0、U 各有 24 对续写对照和 288 条计划中的背景观测。各组比较复用相同请求，不可相加作为独立样本数。
- 分开记录背景请求的实际混步位置、历史、分层观测及输出。位置或历史不能对齐的流不得计入一致。另做 L 对 H0、H0 对 U 的直接背景比较，单列覆盖率。
- 从写入后的缓存读取两段新增 K/V，按 D 后接 H 的逻辑顺序拼回，逐层分别计算 K 和 V。另比较采样前的末行隐藏状态、完整首步 logits、贪心输出和续写后复用。两轮使用相同内容，检查每种路径自身是否稳定。

## 怎么看报告

先看 `totals` 的每组 `decode.aligned`、`changed`、`state_changed` 和 `output_changed`，再看续写的 `d_kv_changed`、`h_kv_changed`、`logits_changed` 和 `append_output_changed`。总表里后四项按发生变化的试验对计数，`append_state_and_output_matched` 包括 K/V、隐藏状态、续写及复用输出，完整 logits 另列。

各负载下按 `inputs` 分开两套输入。`direct_decode` 给出两次去补行对背景的影响。`comparisons` 按 L、H0、U 列出相对同组 B1 的结果。查看 `numbers` 中的 `logits.relative_l2`、`top1`、`margin` 和 `kv_peak`。相对 L2 乘以 100 转为百分数。此处 `d_kv_changed` 与 `h_kv_changed` 分别统计两半的不同张量数，每半最多 56 项。若两轮数值摘要相同，只展示一次并标记 `same_numeric_summary`。比较是否逐位一致仍需看单独的重复检查。

[离线复核脚本](g4d_verify.py) 需要 NumPy，使用当前实验包和原始结果目录。完整的 `report.json` 保留所有层和两轮结果。采集和落盘开销会影响时延，本轮结果不能用于判断 TPOT。

```bash
python3 g4d_verify.py "$OUT" --compact > g4d-recheck.json
```
