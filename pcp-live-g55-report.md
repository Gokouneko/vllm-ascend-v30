# G5.5 无补行投影算子对照（Triton）

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `5daef7bcd`，`examples/disaggregated_prefill_v1/pcp_live_g1/G55.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g55-triton-run1`；本地摘要 `pcp-live-g55-triton-run1-summary.json`（127 KB）

## 0. 结论

**`G55_CANDIDATE`（Triton）：新的批量不变线性算子在整批与分片之间完全一致、重复稳定，但与旧原生基线不同。**

- 20/20 trial，14 次 PCP；D7/4096 与 D5/2048 两组串行。
- `candidate` vs `native_candidate`：**exact=true**，新增 KV 差异 0，三轮目标输出全部一致。
- `candidate` vs `candidate_repeat`：**exact=true**，差异 0。
- `candidate` vs 旧原生：**exact=false**，`changed_kv_tensors=54`，目标/背景输出不同；这是 `G55_CANDIDATE` 的判定来源。
- 对照基线正常：`native_repeat` exact=true、`padded` exact=true、两组 `controls_exact=true`。
- 探索性臂仍与旧原生不同：`split` 56、`qkv` 54、`out_mlp` 56、`qkv_out_gate` 54 个 KV 张量变化。
- 离线 `g55_verify.py` 与 summary **逐字节一致**：127,058 B，sha256 `988d5530…`。
- 未运行 AscendC 后端。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g55`，`REVISION=5daef7bcd…` |
| 单元测试 | **410 tests 全部通过（432 s）** |
| dry-run | `G55 seed=19886 trials=20 rules=2048:2,4096:4`，`backend=triton` |
| 设备 | P=NPU8，D=NPU4–7；单组串行 |
| 算子预检 | 通过（四种投影 × 1024/1032/2056/4104 行） |
| 状态 | `G55_CANDIDATE` |

## 2. 两组用例与对照

| source | owner | 新增 token | 种子 | 关注点 |
|---:|---:|---:|---:|---|
| D7 | 7 | 4096 | 19893 | 复用首步 |
| D5 | 5 | 2048 | 19891 | 背景流 0 混步当步 |

每个 case 的臂：`native / native_repeat / split / padded / qkv / out_mlp / qkv_out_gate / native_candidate / candidate / candidate_repeat`。

## 3. 一致性结果

| case | `controls_exact` | `consistent` | `compatible`（与旧原生） | candidate vs native_candidate | candidate vs repeat |
|---|---|---|---|---|---|
| D7/4096 | true | true | **false** | exact=true，KV 0 | exact=true，KV 0 |
| D5/2048 | true | true | **false** | exact=true，KV 0 | exact=true，KV 0 |

- 两组 `candidate` 与 `native_candidate` 的目标输入、预热、三轮输出、28 层新增 K/V、续写/复用 logits 全部一致。
- `candidate` 两次分片执行也完全一致。
- 说明新算子在“整批 vs 分片”和“重复执行”两个维度上都消除了默认投影的批敏感性。

## 4. 与旧原生及探索臂的差异

| 臂 | D7/4096 changed KV | D5/2048 changed KV | 与旧原生 exact |
|---|---:|---:|---|
| `split`（旧算子分片） | 56 | 56 | false |
| `padded`（旧算子全补行） | **0** | **0** | **true** |
| `qkv` | 54 | 54 | false |
| `out_mlp` | 56 | 56 | false |
| `qkv_out_gate` | 54 | 54 | false |
| `native_candidate`（新算子整批） | 54 | 54 | false |
| **`candidate`（新算子分片）** | **54** | **54** | **false** |
| `candidate_repeat` | 54 | 54 | false |
| `native_repeat` | 0 | 0 | true |

- 新算子把分片差异从 56 降到 54，但剩余 54 个 KV 张量与旧原生不同；`candidate` 与 `native_candidate` 之间为 0，说明差异来自算子数值本身，而不是分片行数。
- 只补 QKV 的旧算子也停在 54；两条路径数值上接近，但新算子的整批/分片完全自洽。
- `padded` 仍能把旧原生恢复到 0，说明 G5.4 的结论在本轮复现。

## 5. 目标输出

- 两组 `candidate` 的 `targets.prime/append/reuse` 与 `native_candidate` 全部 `changed=0`。
- 与旧原生相比，`candidate` 的目标或背景输出存在差异（`exact=false`）；具体首差位置见 `comparisons.candidate.targets`。
- 因此当前不能把新算子视为旧原生基线的直接替代；若采用，需要以 `native_candidate` 作为新的批量不变基线重新定义验收。

## 6. 离线复核

```bash
cd /vllm-workspace/g55a/pcp-g55
python3 -B g55_verify.py /workspace/m0/pcp-results/g55-triton-run1 > /tmp/g55-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| 输出大小 | 127,058 B |
| sha256 | `988d55306ffecaec78405f4719f671c491b7d42bdeaa357323bbb9078387dbb1` |
| 与 `summary.json` | **逐字节完全一致** |

## 7. 判读

1. **批量不变性成立**：新算子整批与分片的 28 层 KV、logits 和目标输出完全一致，重复两次也一致。
2. **与旧原生不兼容**：`candidate` 与旧原生仍有 54 个 KV 张量不同，输出也不同；属于 `G55_CANDIDATE` 而不是 PASS。
3. **差异不再是分片形状造成**：`candidate` 与 `native_candidate` 为 0，说明剩余差异来自算子数值路径，而非 1032/1024 行分片。
4. **旧算子结论复现**：`split` 56、`padded` 0、`qkv` 54，与 G5.4 一致。
5. **未验证**：AscendC 后端、关闭探针后的 TPOT、并发组和 8 卡；本轮只做数值。

## 8. 产物

- `pcp-live-g55-triton-run1-summary.json`（127 KB）
- 远端：`/workspace/m0/pcp-results/g55-triton-run1/`（summary、原始张量与 logits、逐请求记录、`linear_preflight.log`、服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g55a/pcp-g55` 与 `5daef7bcd` 一致，未打本地补丁
