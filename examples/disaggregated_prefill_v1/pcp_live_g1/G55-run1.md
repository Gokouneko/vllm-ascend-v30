# G5.5 首轮结果与离线复核

**同一套 Triton 投影下，整批与 PCP 分片在两组输入的检查项上完全一致。切回旧原生作为基准时，两处输出差异仍在。** 此轮验证了有效行上的分片一致性，保留原生结果的目标仍需单独验证。

[结果摘要](https://github.com/Gokouneko/vllm-ascend-v30/blob/f1930170dfe35475a4ab78900cf18afc24f368a5/pcp-live-g55-triton-run1-summary.json) 来自 `5daef7bcd`。P8 和 D4～7，Qwen3-1.7B BF16，8 条背景流，串行共 20 次执行，14 次 PCP。默认使用 Triton，仅在混步中替换 QKV、输出投影、gate_up 和 down。后续常规解码和复用仍走旧路径。未测 AscendC、无探针时延、多组并发或任务质量。

## 两个基准给出不同结论

| 比较 | D7 / 4096 四卡 | D5 / 2048 双卡 |
| --- | --- | --- |
| 新分片与新整批 | 56 个 K/V 张量、所测 logits 和输出均一致 | 同左 |
| 新分片与其重复 | 所测项一致 | 所测项一致 |
| 旧原生重复、旧算子全补行与旧原生 | 所测项一致 | 所测项一致 |
| 新分片与旧原生 | 复用首 token 不同，其余 31 个相同 | 目标三轮输出相同，背景流 0 从位置 37 开始有 87/128 个位置不同 |
| 新整批与旧原生 | 同样的复用分叉 | 同样的背景分叉 |

旧算子分片与新算子分片都和旧原生比，logits 偏差使用相对 L2，位置与层号从 0 开始。

| 指标 | D7 旧分片 → 新分片 | D5 旧分片 → 新分片 |
| --- | ---: | ---: |
| 首个不同的新增 KV 层 | 0 → 1 | 0 → 1 |
| 发生变化的 K/V 张量数 | 56 → 54 | 56 → 54 |
| 续写首步 | 0.728% → 0.412% | 0.434% → 0.383% |
| 复用首步 | 1.068% → 3.288% | 0.613% → 0.342% |
| 背景流 0 的混步当步 | 无指定流 | 2.014% → 2.014% |

- 新算子整批已经产生了与旧原生相同位置的分叉。继续增加分片对照无法单独解释两套算子之间的差异。两组共 6 个新增分片的第 0 层 QKV 输入、输出和 K/V 都与旧原生逐位一致。首次缓存差异在第 1 层，尚未定位到单个后续投影。
- D7 复用的前两名分差由 0 变为 0.125，D5 流 0 由 0.125 变为 0。G5.5 仍需直接核对对方实际选择的 token 是否在并列集合内。后续不同输出位置受历史分叉影响，不应当作独立失败次数。
- 保留旧 `down_proj` 的 `qkv_out_gate` 与全替换相对旧原生的 KV 统计、续写和复用 logits 统计、目标及背景输出差异、D5 重点流统计均相同。统计相同尚不能证明两组张量逐位相同。只替换 QKV 的结果统计也与 G5.4 仅补 QKV 吻合。
- 所有比较均有 `context.aligned=false`。例如 D7 的新整批与新分片存在解码槽位差异。`exact` 包括全部输出序列、目标数值、首层新增分片及 D5 指定流等检查项，不能外推到全部背景流每层内部状态。

## 直接复核已有存档

在保留原始目录的机器上进入 [G5.6 实验包](G56.md)，只需带 NumPy 的 Python。运行前确认原始 `summary.json`、工作进程记录、请求和 `g53-values` 都在。已有同名输出时换一个文件名。

```bash
bash run_g55-review.sh /workspace/m0/pcp-results/g55-triton-run1 pcp-live-g55-triton-run1-review.json
```

- 看 `cases[].comparisons.qkv_out_gate_vs_candidate` 的 `k_equal`、`v_equal`、各采样点的 `logits_equal`、`same_outputs` 和 `exact`。这一步直接检查省去 down 替换的影响。
- 看 `split_vs_candidate` 的 D5 `focus.logits_equal` 和 D7 `reuse`。看 `native_vs_candidate` 的 D7 `reuse.left.other_winner_is_max` 与 D5 `focus.right.other_winner_is_max`，确认并列成员。结合 `incomparable_decode_streams` 与 `changed_comparable_decode_logits` 区分无法对齐与真正变化。
- 原报告记录 `g55_verify.py` 退出 0。按该提交代码，`G55_CANDIDATE` 会写出完整汇总并退出 1，仅 `G55_PASS` 退出 0。新复核脚本校验成功则返回 0，保留原实验状态。将复核 JSON 推到 `pcp/results` 即可。
