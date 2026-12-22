# G5.3 串行对比新增 KV、混步 logits 与复用首 token

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `6af55732d`，`examples/disaggregated_prefill_v1/pcp_live_g1/G53.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g53-run1`；本地摘要 `pcp-live-g53-run1-summary.json`（67,617 B）

## 0. 结论

**`G53_REVIEW`（预期）：串行重放把 G5.2 的差异完全复现并定位到分片投影行数。原生重复与补行臂逐位相同（新增 KV 与 logits 差异均为 0）；默认分片臂在四组用例上都从第 0 层开始改变全部 28 层 K/V，混步 logits 最大绝对差 0.0625–0.164，但 append 的首 token 全部一致；补行后 KV、logits 与复用首 token 全部逐位恢复原生。**

- 20 次执行（12 次 PCP），四组输入各跑 `native / split / padded / split_repeat / native_repeat`。
- **原生重复稳定**：四组 `native_repeat` 的 warm prefix 相同，新增 KV 差异 0，append/reuse logits 差异 0 → 串行消除了 G5.2 的并发批组成波动。
- **默认分片确定但不逐位**：四组 `split` 与 `split_repeat` 完全一致（可复现），`first_kv_layer=0`、`changed_kv_tensors=56`（28 层 K + 28 层 V），差异数值 0.89–1.70 亿个。
- **补行逐位还原**：四组 `padded` 的 KV 差异 0、logits 差异 0、输出一致。
- **D7/4096 复用首 token**：`split` 的 `reuse_logits` 有 128,249 个值不同、max_abs 0.125、rel_L2 0.01068、`top1_match=false`、`output_match=false`；`padded` 全部恢复为 0 且 `output_match=true`。
- 离线 `g53_verify.py` 与 `summary.json` **逐字节一致**（67,617 B，sha256 `85fbd71f…`）。

## 1. 运行配置

| 项目 | 值 |
|---|---|
| 打包 | `pack_g2.py --g53`，REVISION `6af55732d` |
| 规模 | 1P（NPU8）+ 4D（NPU4–7），默认映射 |
| 基础种子 | 19886；用例种子 19893/19891/19887/19893 |
| 规则 | `2048:2,4096:4`；2048 双卡、4096 四卡 |
| 试验 | `G53 seed=19886 trials=20` |
| 单元测试 | `test_g53*` 4 模块共 14 项，全部通过 |
| 输出 | `/workspace/m0/pcp-results/g53-run1`（原始张量/logits 保留在本机） |
| 状态 | `G53_REVIEW` |

用例（source 为 G5.2 原发起卡，owner 为本轮实际卡）：

| source | owner | 新增 token | 关注点 |
|---:|---:|---:|---|
| D7 | D7 | 4096 | 复用首 token、每层新增 K/V |
| D5 | D5 | 2048 | 流 0 混步当步输出 |
| D1 | D5 | 2048 | 流 1（4D/8D 均出现） |
| D7 | D7 | 2048 | 流 7 混步后 4 个位置 |

## 2. 原生重复稳定性

| 用例 | 输出一致 | warm prefix | 新增 KV 差异 | append logits 差异 |
|---|---|---|---|---|
| D7/4096 | true | 相同 | 0 | 0 |
| D5/2048 | true | 相同 | 0 | 0 |
| D1/2048 | true | 相同 | 0 | 0 |
| D7/2048 | true | 相同 | 0 | 0 |

四组原生两次执行逐位相同，说明 G5.2 的差异不是原生输入抖动，可由串行重放稳定复现。

## 3. 默认分片 vs 补行（相对首次原生）

| 用例 | 臂 | 输出一致 | first KV 层 | 变化 KV 张量 | 差异数值 | append max_abs | append rel_L2 | append top1 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| D7/4096 | split | false | 0 | 56 | 170,204,643 | 0.125 | 0.00728 | true |
| D7/4096 | split_repeat | false | 0 | 56 | 170,204,643 | 0.125 | 0.00728 | true |
| D7/4096 | **padded** | **true** | – | **0** | **0** | **0** | **0** | true |
| D5/2048 | split | false | 0 | 56 | 88,577,981 | 0.125 | 0.00434 | true |
| D5/2048 | **padded** | **true** | – | **0** | **0** | **0** | **0** | true |
| D1/2048 | split | false | 0 | 56 | 88,632,937 | 0.0625 | 0.00297 | true |
| D1/2048 | **padded** | **true** | – | **0** | **0** | **0** | **0** | true |
| D7/2048 | split | false | 0 | 56 | 88,280,405 | 0.125 | 0.00651 | true |
| D7/2048 | **padded** | **true** | – | **0** | **0** | **0** | **0** | true |

- 默认分片在**第 0 层**即出现 KV 差异，且 28 层 K/V 全部变化；这是分片投影按 768/1024 行计算导致的 GEMM M 维不同，不是 KV 交接或页映射错误。
- 混步 append 的 logits 有可测偏差，但四组 `top1_match=true`、`output_match=true`，即首个 append token 仍一致。
- 补行（把 QKV/o_proj/MLP 恢复到原生行数与偏移）使四组 KV 与 logits 全部回到逐位相同。

## 4. D7/4096 复用首 token

| 臂 | reuse logits 差异 | max_abs | rel_L2 | top1_match | output_match |
|---|---:|---:|---:|---|---|
| split | 128,249 / 151,936 | 0.125 | 0.01068 | **false** | **false** |
| split_repeat | 128,249 | 0.125 | 0.01068 | false | false |
| padded | 0 | 0 | 0 | true | true |
| native_repeat | 0 | 0 | 0 | true | true |

- 复用请求引用 12,288 个历史位置，命中页一致；首 token 的差异来自新增 128 个位置在默认分片投影下的数值偏差，经 KV 累积后在复用 logits 上放大到改变 top1。
- 补行后复用 logits 逐位恢复，首 token 与原生一致。
- 其余三组 2048 的 `reuse` 在默认分片下 `top1_match=true`（仅数值不同），未改变输出 token。

## 5. 离线复核

```bash
cd /vllm-workspace/g5b/g53/pcp-g53   # REVISION=6af55732d
python3 -B g53_verify.py /workspace/m0/pcp-results/g53-run1 > /tmp/g53_verify.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW 预期） |
| 输出大小 | 67,617 B |
| sha256 | `85fbd71fd3ddba37bec0a87598bf7c06ef3c7131810dd3fe5364886a3a4d3074` |
| 与 `summary.json` | **逐字节完全一致** |

## 6. 判读与下一步

1. **精度归因明确**：默认分片与原生、补行的差异是确定性的，起点在第 0 层，补行即消失 → 归因于分片投影行数（M 维）处理，而非 HCCL 通信、KV 回填或逻辑页映射。
2. **G5.2 差异解释**：D7/4096 复用首 token 与 2048 背景流分叉，均是默认分片投影数值偏差在 KV 中的累积表现；串行下可稳定复现，不再是并发批组成的偶发因素。
3. **输出影响**：本轮仅 D7/4096 复用首 token 改变输出；append 首 token 与其余复用 token 保持一致。
4. **仍需逐投影**：本轮只到"补行整体恢复"，未拆分 QKV/o_proj/MLP 单个算子；下一步可单独补行某一投影定位最小修复面。
5. **未覆盖**：并发组（本轮刻意串行）、8 卡规模、TPOT、算子级并行轨迹；采集开销影响时延，不能用于性能结论。

## 7. 产物

- `pcp-live-g53-run1-summary.json`（67,617 B）
- 远端：`/workspace/m0/pcp-results/g53-run1/`（`summary.json`、原始张量/logits、逐请求记录、服务日志；去重前约 5.6 GiB）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5b/g53/pcp-g53` 与 `6af55732d` 一致，未打本地补丁
