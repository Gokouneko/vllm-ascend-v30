# G5.7 无补行回放：定位输出投影与 gate_up 差异

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `8c1ea7119`，`examples/disaggregated_prefill_v1/pcp_live_g1/G57.md`
环境：P=NPU8、D=NPU7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，NPU Triton
结果：`/workspace/m0/pcp-results/g57-run1`；本地摘要 `pcp-live-g57-run1-summary.json`（188,828 B）

## 0. 结论

**`G57_REVIEW`（预期）：原生整批回放稳定。`o_proj` 在 4096 上 Triton 可复现原生（含分段），但在 2048 上不能；`gate_up` 在两种长度上都没有任何候选实现能复现原生。FP64 参考显示原生与 Triton 在分歧位置上各对一半（`neither` 约 4–5%），不存在系统性更接近高精度的实现。**

- 2 次执行，`pcp_trials=0`（单卡回放，符合设计）；默认 P8 + D7，`split_k=True`，preflight 通过。
- `native_replay_exact=true`；原生整批重算与现场逐位一致，可作兼容性基准。
- `o_proj`：4096 的匹配集合 `['triton']`（分段也复现原生）；2048 匹配集合为空。
- `gate_up`：两种长度匹配集合均为空，`n1024/n2048/n4096/n6144/splitk2/splitk4` 各自构成独立位模式分组。
- 行移动对照：`gate_up` 原生在 4104 行（4096）随行位置变化（6734/4405 处不同），在 2056 行（2048）不变；Triton 两种长度都不随行位置变化。`o_proj` 两种长度都不随行位置变化。
- 离线 `g57_verify.py` 与 `summary.json` **逐字节一致**（188,828 B，sha256 `b8a21b91…`）。

## 1. 运行配置

| 项目 | 值 |
|---|---|
| 打包 | `pack_g2.py --g57`，REVISION `8c1ea7119` |
| 规模 | 1P（NPU8）+ 1D（NPU7），单卡回放 |
| 试验 | `G57 seed=19886 trials=2 rules=2048:1,4096:1`，`split_k=True` |
| 单元测试 | `test_g57_linear/reference/replay` 共 13 项，全部通过 |
| preflight | 通过（含 `splitk2/splitk4`，见 `linear_preflight.log`） |
| 状态 | `G57_REVIEW` |

## 2. 输出投影 `o_proj`

| 用例 | 匹配实现（整批+分段） | FP64 参考 checked | native_only | triton_only | neither |
|---|---|---:|---:|---:|---:|
| 4096 | `['triton']` | 0 | 0 | 0 | 0 |
| 2048 | `[]` | 758 | 341 | 384 | 33 |

- 4096：Triton 整批与分段都复现原生，`reference` 无需检查（无分歧）。
- 2048：原算子与 Triton 有 758 个位置不同；FP64 复算显示两者各对约一半（341 vs 384），33 个位置都不等于最近偶数 BF16 → 二者都只是近似，没有谁更"正确"。
- 位模式分组：`original==nd`；`triton`、`n1024`、`splitk2`、`splitk4` 各自一组，说明输出通道切分与 split-K 都会改变 2048 的 o_proj 结果。
- 行移动对照 `full_vs_unshifted`：4096 与 2048 的 `original`、`triton` 均为 0，o_proj 不随行位置变化。

## 3. `gate_up_proj`

| 用例/层 | 匹配实现 | checked | native_only | triton_only | neither |
|---|---|---:|---:|---:|---:|
| 4096 L0 | `[]` | 4484 | 2131 | 2131 | 222 |
| 4096 L1 | `[]` | 2919 | 1329 | 1439 | 151 |
| 2048 L0 | `[]` | 3801 | 1789 | 1828 | 184 |
| 2048 L1 | `[]` | 2691 | 1281 | 1282 | 128 |

- 四种候选配置（原算子、Triton、连续 ND、以及各输出通道切分/split-K）中，没有任何一种能在两种长度、两层上逐位复现原生。
- 位模式分组：`original==nd`；`triton==n6144`；`n1024`、`n2048`、`n4096`、`splitk2`、`splitk4` 各自独立 → 输出通道切分和显式 FP32 部分和都会改变结果，且不能消除差异。
- FP64 参考：`native_only` 与 `triton_only` 接近相等，`neither` 约 4–5%。原生的 gate_up 与 Triton 都偏离高精度参考，二者没有系统性优劣；"复现原生"和"接近真值"是两个不同目标。

## 4. 行位置敏感性（`full_vs_unshifted`）

| 用例 | o_proj original / triton | gate_up original / triton |
|---|---|---|
| 4096（4104 行） | 0 / 0 | **6734 / 0**（L0），**4405 / 0**（L1） |
| 2048（2056 行） | 0 / 0 | 0 / 0 |

- 4104 行时，把整批输入循环移动 1024 行会改变原生 `gate_up` 输出，但 Triton 输出不变 → 原生在 4104 行存在行位置相关行为，Triton tiling 对行位置不敏感。
- 2056 行时原算子与 Triton 都不随行位置变化。
- 因此 4096 的 gate_up 差异部分可归因于原生的行位置/批形状敏感性；2048 的差异不是行位置造成。

## 5. 离线复核

```bash
cd /vllm-workspace/g5b/g57/pcp-g57   # REVISION=8c1ea7119
python3 -B g57_verify.py /workspace/m0/pcp-results/g57-run1 > /tmp/g57_verify.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW 预期） |
| 输出大小 | 188,828 B |
| sha256 | `b8a21b9125ccc83398a690e1b97a76c1466d7e8b98b346d629014a23a1a8ba88` |
| 与 `summary.json` | **逐字节完全一致** |

## 6. 判读与下一步

1. **o_proj**：4096 已可由 Triton 复现；2048 需要单独处理（输出通道切分/split-K 都不能还原原生）。
2. **gate_up**：任何单一 tiling、行偏移或 split-K 都不能复现原生；FP64 显示原生本身也非高精度最优，需先明确目标是"逐位复现原生"还是"接近参考"。
3. **行位置**：4096 的原生 gate_up 对行位置敏感，4104 行是风险点；Triton 不敏感。
4. **边界**：本轮只测第 0、1 层、两组输入、单卡；28 层多卡组合、组合算子与关闭探针后的 TPOT 仍需单独验证。

## 7. 产物

- `pcp-live-g57-run1-summary.json`（188,828 B）
- 远端：`/workspace/m0/pcp-results/g57-run1/`（`summary.json`、工作进程记录、请求与服务日志、`linear_preflight.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5b/g57/pcp-g57` 与 `8c1ea7119` 一致，未打本地补丁
