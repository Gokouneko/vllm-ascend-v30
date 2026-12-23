# G5.4 投影补行恢复范围与 G5.3 数值复核

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `f7bc44be1`，`examples/disaggregated_prefill_v1/pcp_live_g1/G54.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g54-run1`；G5.3 复核 `pcp-live-g53-run1-review.json`

## 0. 结论

**`G54_REVIEW`（预期）：两组输入的首次数值偏差都出现在第 0 层的 QKV 投影内部（输入逐位相同、输出不同）。单独补 QKV 能恢复第 0 层的 K/V，但 28 层里仍有 54 个 KV 张量不同；只有 QKV + 输出投影 + MLP 全部补行才能把新增 KV 与输出逐位恢复到原生。**

- 24/24 trial，20 次 PCP；D7/4096 与 D5/2048 两组串行执行。
- 原生重复：两组 warm prefix 相同、新增 KV 差异 0、logits 差异 0。
- 默认分片：`first_kv_layer=0`、28 层 K+V 共 56 个张量变化；`split` 与 `split_repeat` 的 KV 逐位相同。
- 第 0 层探针：`qkv_in=true`、`qkv_out=false` → 偏差发生在 QKV 投影内部，不在输入或更上游。
- 单独补 QKV（含 `qkv_zero`）：第 0 层 `qkv_out/k/v` 全部恢复，但 `changed_kv_tensors` 仍为 **54**，说明后续层的残差输入仍受其他未补模块影响。
- 单独补 `out` 或 `mlp`：第 0 层仍 `qkv_out=false`，不改变首差位置。
- 三者全补：`changed_kv_tensors=0`、D7/4096 复用首 token 恢复。
- D5/2048 的输出可以在 KV 仍未恢复时先恢复（`mlp`、`out_mlp`、`qkv_mlp` 的 `same_outputs=true`，但 KV 仍 56/54 个不同），说明 token 一致不等于 KV 一致。
- 离线 `g54_verify.py` 与 summary **逐字节一致**：133,360 B，sha256 `90cf6805…`。
- G5.3 离线复核：`summary_verified=true`，45,433 B，sha256 `fc934cf0…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g54`，`REVISION=f7bc44be1…` |
| 单元测试 | **398 tests 全部通过（427 s）** |
| dry-run | `G54 seed=19886 trials=24 rules=2048:2,4096:4` |
| 设备 | P=NPU8，D=NPU4–7；两组串行 |
| 输出 | 原始张量与 logits 留在实验机 |
| 状态 | `G54_REVIEW` |

## 2. 两组用例

| source | owner | 新增 token | 种子 | 关注点 |
|---:|---:|---:|---:|---|
| D7 | 7 | 4096 | 19893 | 复用首 token、每层新增 K/V |
| D5 | 5 | 2048 | 19891 | 流 0 混步当步输出 |

每组 12 个臂：`native / split / qkv / qkv_zero / out / mlp / qkv_out / qkv_mlp / out_mlp / padded / split_repeat / native_repeat`。

## 3. 逐臂恢复情况

`changed_kv_tensors` 统计 28 层中 K 或 V 与首次原生不同的张量数（满值 56）。

### 3.1 D7 / 4096

| 臂 | 补行范围 | 第 0 层 `qkv_in/qkv_out/k/v` | changed KV | 输出一致 |
|---|---|---|---:|---|
| split | 无 | true / **false** / false / false | 56 | false |
| split_repeat | 无 | 同上 | 56 | false |
| qkv | QKV | true / true / true / true | **54** | false |
| qkv_zero | QKV，辅助卡从第 0 行起 | true / true / true / true | **54** | false |
| out | 输出投影 | true / false / false / false | 56 | false |
| mlp | MLP | true / false / false / false | 56 | false |
| qkv_out | QKV + out | true / true / true / true | 54 | false |
| qkv_mlp | QKV + MLP | true / true / true / true | 54 | false |
| out_mlp | out + MLP | true / false / false / false | 56 | false |
| **padded** | 三者全部 | true / true / true / true | **0** | **true** |
| native_repeat | — | — | 0 | true |

- 第 0 层唯一能把 `qkv_out` 恢复的单项补行是 QKV；但 54 个 KV 张量仍不同，说明从第 1 层开始残差输入已受未补模块影响。
- `qkv_zero` 与 `qkv` 结果相同，说明在本用例中辅助卡有效行的起始偏移不是主因。

### 3.2 D5 / 2048

| 臂 | 第 0 层 `qkv_in/qkv_out/k/v` | changed KV | 输出一致 |
|---|---|---|---:|
| split | true / **false** / false / false | 56 | false |
| qkv | true / true / true / true | 54 | false |
| qkv_zero | true / true / true / true | 54 | false |
| out | true / false / false / false | 56 | false |
| **mlp** | true / false / false / false | 56 | **true** |
| qkv_out | true / true / true / true | 54 | false |
| **qkv_mlp** | true / true / true / true | 54 | **true** |
| **out_mlp** | true / false / false / false | 56 | **true** |
| **padded** | true / true / true / true | **0** | **true** |
| native_repeat | — | 0 | true |

- 与 D7 相同，首差在 QKV 内部；单独补 QKV 只把变化张量从 56 降到 54。
- 该用例的 token 输出可被 `mlp` 单独恢复，但 KV 仍有 56 个张量不同；`qkv_mlp`/`out_mlp` 同样先恢复 token、后恢复 KV。
- 因此“输出 token 相同”不能作为 KV 或全链路恢复的判据。

## 4. 重复性与数值

| 检查 | D7/4096 | D5/2048 |
|---|---|---|
| `native_repeat` KV 差异 | 0 | 0 |
| `native_repeat` logits 差异 | 0 | 0 |
| `split_kv_repeat_equal` | true | true |
| `split` 复用输出 | 不一致（首 token） | 一致 |
| `padded` 复用输出 | 一致 | 一致 |

- 串行下原生与默认分片都能稳定重复，G5.2 的并发批组成波动不再是解释因素。
- `split` 的复用 logits 差异（D7/4096）在 G5.3 已记录：128,249 个值、max_abs 0.125、rel_L2 0.01068、top1 改变；本轮 `padded` 恢复为 0。

## 5. G5.3 离线复核

```bash
bash run_g53-review.sh /workspace/m0/pcp-results/g53-run1 pcp-live-g53-run1-review.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| `summary_verified` | `true` |
| `status` | `G53_REVIEW` |
| 输出大小 | 45,433 B |
| sha256 | `fc934cf0f2d586e5727a35719446d1056a173925c1e01117eeb3e6ffe4461478` |

- 四组 case 的 `split` 均在 28 层改变 K/V，`padded` 全部恢复。
- D7/4096 复用 `output_match=false`；D5/2048 流 0 的重点 logits `output_match=false`；D1 与 D7/2048 的重点流输出未改变。

## 6. 判读

1. **首差定位到 QKV 投影内部**：第 0 层输入逐位相同，QKV 输出不同；不是输入整理、注意力或 KV 写回的问题。
2. **单项补行不足以恢复全链路**：只补 QKV 能修第 0 层 K/V，但 28 层中仍有 54 个张量不同；只有三者全补才为 0。
3. **输出与 KV 可分离**：D5/2048 的 token 可以被 `mlp` 单独恢复，而 KV 未恢复；评价精度时必须同时看 `target_tensors_equal` 和输出。
4. **行偏移不是主因**：`qkv_zero` 与 `qkv` 结果相同。
5. **仍未拆分到单个算子**：本轮只能说明 QKV 是首差位置、三者全补是恢复条件；o_proj/MLP 对后续层残差的影响仍需更细的逐层输入对比。
6. 探针增加开销，本轮数值不能用于 TPOT；也未验证并发组和 8 卡。

## 7. 产物

- `pcp-live-g54-run1-summary.json`（133 KB）
- `pcp-live-g53-run1-review.json`（45 KB）
- 远端：`/workspace/m0/pcp-results/g54-run1/`（summary、原始张量/logits、逐请求记录、日志）、`g53-run1/`
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g54a/pcp-g54` 与 `f7bc44be1` 一致，未打本地补丁
