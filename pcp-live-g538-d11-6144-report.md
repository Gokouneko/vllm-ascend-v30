# G5.38 补测：6144 续写在 16 路背景下的四卡 PCP（单发起卡，Qwen3-30B-A3B，ACLGraph）

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `21ecd8f19c168b1cac20faf760d92a557b251394`，`G538.md`
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，gmu 0.975，`HCCL_SOCKET_IFNAME=enp196s0f0`，D 侧 `FULL_DECODE_ONLY`，捕获 `[4,5,16,17]`
结果：`/workspace/m0/pcp-results/g538-d11-6144-run1`；`G538_REVIEW`，67 trial，逐字节复核

## 结论

**单发起卡配置成功越过此前的 6144/16 路 OOM 点：67/67 trial 完成，`G538_REVIEW`，离线复核逐字节一致。**

| 背景 | native TPOT | PCP TPOT | Δ | 降幅 | faster | append TTFT Δ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 路 | 25.778 | 22.703 | −3.075 | −11.93% | 6/6（12/12 对） | −354.2 ms |
| 16 路 | 29.962 | 27.265 | **−2.698** | **−9.00%** | 6/6（12/12 对） | −357.9 ms |

- 16 路数据是此前缺失的一格：旧的双发起卡配置在 trial 001 的 D6 助手 QKV 投影 OOM（申请 22 MiB、free 39.02 MiB、已分配 59.92 GiB）
- 单发起卡后 D6 只当助手：KV 池 132 块（而非 168 块）、不捕获解码图，释放约 432 MiB KV 与图缓存，正好越过该点
- 精度：两种负载 append 均 `12/12 both_correct`、`lost=0`；reuse 每种负载 6/6 可比且一致（合计 12/12）
- `warm_plus_ttft`：4 路 −302.9 ms、16 路 −305.4 ms

## 配置

| 项目 | 值 |
|---|---|
| 规模 | 1P（NPU14）+ 4D（NPU6/7/10/11），TP=1/本地专家 |
| 档位 | `--single-owner --lengths 6144`，仅 D11 发起；4 路与 16 路都保留 |
| 显存 | 发起卡 168 块、助手 132 块，12 MiB/块；HCCL 80 MB |
| 试验 | 67 = 6 预热 + 48 计时 + 12 独立校验 + 1 关组 |
| 模型上限 | 16384；D 预算 8192 |
| 图模式 | `FULL_DECODE_ONLY`，`captured=[4,5,16,17]` |
| 状态 | `G538_REVIEW`（退出码 1，预期）；`g538_single_owner=true` |

## 与其它 6144 数据的关系

| 运行 | 配置 | 4 路 Δ | 16 路 Δ | 结果 |
|---|---|---:|---:|---|
| `g538-short-run1` | 双发起卡、168/168 | — | 未进入计时 | D6 OOM |
| `g538-bg4-run1` | `--four-streams`、148/132 | −2.750 | 未测 | REVIEW |
| 本报告 | `--single-owner`、168/132 | −3.075 | −2.698 | REVIEW |

本报告的 4 路数值与四路正式档（−2.750）相差约 0.33 ms，来自不同部署（168 vs 148 块、双负载交替 vs 单负载），不能直接相减作为配置效应；16 路只有本报告一格。

## 精度

- append：4 路与 16 路均 12/12 判分正确，`lost=gained=0`
- reuse：4 路与 16 路各有 6 个可比比较，全部一致（12/12）；不可比的因 `reuse_leaked` 排除（预期）
- `review_reasons`：`bg16_u6144_reuse_excluded`、`bg4_u6144_reuse_excluded`、`bg4_u6144_trajectory_changed`、`diagnostic_only`、`single_owner`

## 限制

- 仅 6144 一个长度；8192 仍受 184 块与 HCCL 建链限制，另行单独尝试
- 单发起卡（D11），不能与双发起卡结果按 owner 拆分比较
- 仅 Qwen3-30B-A3B BF16、8192 历史、单次续写、6 个共享种子

## 产物

- 摘要：`pcp-live-g538-run1-summary.json`（302,703 B，sha256 `dfa31e00…`）；xz 35,596 B（sha256 `70b5c20b…`），单段
- 目录：`/workspace/m0/pcp-results/g538-d11-6144-run1/`，`G538_REVIEW`，`g538_verify.py` 逐字节一致
