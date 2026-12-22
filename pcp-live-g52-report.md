# G5.2 固定组并发验证（8D 与 4D）

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `6d4efaaca`，`examples/disaggregated_prefill_v1/pcp_live_g1/G52.md`
环境：P=NPU8、D=NPU0–7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g52-8d-run1`、`g52-4d-run1`

## 0. 结论

**并发执行本身通过：8D 的 6/6 轮 PCP 和 4D 的 2/2 轮 PCP 都有实际重叠，请求与 KV 没有串组。两次均为 `G52_REVIEW`，原因是个别背景流输出不同，以及 8D 下 2048 的预热前缀不一致。**

- 8D：32/32 trial，16 次 PCP，`overlapping_pcp_waves=6/6`；C 轮 `overlap_ms` 71.4–124.0。
- 4D：8/8 trial，4 次 PCP，`overlapping_pcp_waves=2/2`；C 轮 `overlap_ms` 71.8–96.5。
- 8D 的 2048：8 对中 6 对 `same_warm_prefix=false`，这些配对无法直接归因；其中 4 对背景输出不同。
- 8D 的 4096：8 对 warm prefix 全部相同，3 对背景输出不同（owner 3、5、7）。
- 4D：4 对 warm prefix 全部相同，仅 owner 1 的 2048 背景流 1 在位置 59 不同；该差异与 8D 中 owner 1 的位置完全一致。
- 两次离线复核均逐字节一致：8D `2eb590a6…`、4D `cb406512…`。
- 所有目标请求输出一致，未见请求或 KV 串组；失败均为 REVIEW，不是执行失败。

## 1. 前置检查

| 项目 | 8D | 4D |
|---|---|---|
| 打包 | `pack_g2.py --g52`，`REVISION=6d4efaaca…` | 同包 |
| 单元测试 | **371 tests 全部通过（417 s）** | 同包 |
| dry-run | `G52 seed=19886 trials=32` | `trials=8` |
| 参数 | D0–D7，P8 | `--devices 0,1,2,3`，P8 |
| 状态 | `G52_REVIEW` | `G52_REVIEW` |

## 2. 并发重叠

| 规模 | 轮次 | 模式 | owner | overlap_ms | mixed_ms 范围 |
|---|---:|---|---|---:|---:|
| 8D | 1 | C | 0,2,4,6 | 92.25 | 92.6–96.6 |
| 8D | 3 | C | 1,3,5,7 | 71.41 | 71.4–81.8 |
| 8D | 5 | C | 0,4 | 94.61 | 94.6–99.9 |
| 8D | 7 | C | 1,5 | 96.42 | 97.1–101.4 |
| 8D | 9 | C | 2,6 | 97.83 | 97.8–100.7 |
| 8D | 11 | C | 3,7 | 95.43 | 95.4–99.8 |
| 4D | 1 | C | 0,2 | 96.49 | — |
| 4D | 3 | C | 1,3 | 71.84 | — |

- 每组 PCP 的公共前向区间均为正，说明同轮多组在主机侧确实同时执行。
- 原生 B1 轮也有 57.7–123.6 ms 的重叠，但按 runbook 只作参考。

## 3. 8D 配对结果

| owner | 长度 | 同 warm prefix | 同输出 | 首次差异 |
|---:|---:|---|---|---|
| 0 | 2048 | **false** | true | — |
| 0 | 4096 | true | true | — |
| 1 | 2048 | **false** | **false** | bg[1] @ 59 |
| 1 | 4096 | true | true | — |
| 2 | 2048 | **false** | true | — |
| 2 | 4096 | true | true | — |
| 3 | 2048 | **false** | true | — |
| 3 | 4096 | true | **false** | bg[3] @ 84、bg[5] @ 19、bg[6] @ 19 |
| 4 | 2048 | **false** | **false** | bg[3] @ 83、bg[5] @ 41、bg[6] @ 58 |
| 4 | 4096 | true | true | — |
| 5 | 2048 | true | **false** | bg[0] @ 37 |
| 5 | 4096 | true | **false** | bg[0] @ 1、bg[2] @ 2 |
| 6 | 2048 | **false** | true | — |
| 6 | 4096 | true | true | — |
| 7 | 2048 | true | **false** | bg[7] @ 37 |
| 7 | 4096 | true | **false** | reuse @ 0 |

- 2048：warm prefix 不一致 6/8，输出不同 4/8。
- 4096：warm prefix 一致 8/8，输出不同 3/8。

### 3.1 2048 的 warm prefix 差异

| owner | 2048 B1 | 2048 C | 4096（B1=C） |
|---:|---|---|---|
| 0 | `75a43e71…` | `22eb375d…` | `22eb375d…` |
| 1 | `b34c6718…` | `6a1ad563…` | `b34c6718…` |
| 2 | `29ceadd4…` | `82d53a48…` | `82d53a48…` |
| 3 | `cb29bb8e…` | `5571ba06…` | `5571ba06…` |
| 4 | `c2704fe8…` | `ff274059…` | `c2704fe8…` |
| 5 | `8009c3dc…` | `8009c3dc…` | `8009c3dc…` |
| 6 | `b5235440…` | `d3fa51c4…` | `d3fa51c4…` |
| 7 | `ee30a5f4…` | `ee30a5f4…` | `ee30a5f4…` |

- 同一个 owner、同一段 8192 前缀，在 2048 B1 与 C 两次预热中给出了不同摘要；多数 owner 的 C 摘要恰好等于其 4096 摘要。
- 2048 的每次预热有 4 个 owner 同时在 P 上预填充，4096 只有 2 个；4D 的 2048 每次只有 2 个，4D 的 4 对 warm prefix 全部一致。
- 因此 8D 的 2048 warm 差异更像 P 侧并发批组成导致的 KV 数值变化，而非分组或 KV 回填错误。这一推断仍需逐层对比才能确认。

## 4. 4D 结果

| owner | 长度 | 同 warm prefix | 同输出 | 首次差异 |
|---:|---:|---|---|---|
| 0 | 2048 | true | true | — |
| 1 | 2048 | true | **false** | bg[1] @ 59 |
| 2 | 2048 | true | true | — |
| 3 | 2048 | true | true | — |

- 4D 的 warm prefix 全部一致，排除了 8D 2048 的预热批组成问题。
- 唯一差异 owner 1 / bg[1] / 位置 59 与 8D 完全相同，说明该差异在并发组数从 4 组（8D 的 2048）降到 2 组（4D）时仍复现，与组数无关。
- 4D 只跑 2048，未覆盖 4096 四卡。

## 5. 离线复核

| 目录 | 退出码 | 输出大小 | sha256 | 与 `summary.json` |
|---|---:|---:|---|---|
| `g52-8d-run1` | 1（REVIEW，预期） | 26,827 B | `2eb590a68657506e7f0a4292048e060bf1399442f7f7577faa7278e87fbea6e8` | 逐字节一致 |
| `g52-4d-run1` | 1（REVIEW，预期） | 6,835 B | `cb406512ecd0f61de273d7c22784159a6b12511b5346bdd12bc53342d73bdf57` | 逐字节一致 |

## 6. 判读

1. **并发功能成立**：8D 六轮、4D 两轮 PCP 都有正重叠，所有组完成 KV 回读和复用，没有串组或执行失败。
2. **8D 2048 的配对不可直接归因**：6/8 的 warm prefix 不一致，说明两次预热得到的 8192 KV 已不同；输出差异可能继承自前缀。
3. **4096 是更干净的对照**：warm prefix 全一致，仍有 3/8 对背景输出不同；这些差异发生在混步之后，需进一步定位。
4. **4D 复现了 owner 1 的同一差异**：同一 owner、同一背景流、同一位置 59，说明不是多组并发竞争造成的偶发问题。
5. **目标请求全部一致**：差异只在背景流，且没有请求/KV 串组迹象。
6. 本轮有刻意同步，不能用于 TPOT；也未验证 8 卡以外的并发规模或抢占。

## 7. 产物

- `pcp-live-g52-8d-run1-summary.json`（26.8 KB）
- `pcp-live-g52-4d-run1-summary.json`（6.8 KB）
- 远端：`/workspace/m0/pcp-results/g52-8d-run1/`、`g52-4d-run1/`（`summary.json`、逐 trial 目录、`d0.log`–`d7.log`、`prefiller.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g52a/pcp-g52` 与 `6d4efaaca` 一致，未打本地补丁
