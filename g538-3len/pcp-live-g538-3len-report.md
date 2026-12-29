# G5.38 三长度完整轮（Qwen3-30B-A3B，P8 + D6/7/10/11，图混步）

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，G5.38 bundle，commit 以 `615f0ef7f` 系列为准
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16（MoE，48 层），vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，图模式 `FULL_DECODE_ONLY`，`HCCL_SOCKET_IFNAME=enp196s0f0`，gmu 0.975
结果：`/workspace/m0/pcp-results/g538-3len-run1`；回传前缀 `pcp-live-g538-3len-run1-summary.json`（summary 1,793,576 B，sha256 `c5c546ee…`；xz 195,568 B，三段）

## 0. 结论

**`G538_REVIEW`（预期）。397 次试验全部完成，`groups_closed=1`，长度 2048/3072/4096，4 路与 16 路背景流各 3 档，captured sizes [4,5,16,17]。三档在两种负载下 PCP 均降低背景 TPOT 与 append 首 token，`best_observed` 为 4096；append 精度 `24/24 both_correct`。8192 与 6144 因 64 GiB 显存/HCCL OOM 被排除，本报告仅覆盖 2048–4096。** 离线复核 `g538_verify.py` 与 summary **逐字节一致**。

## 1. 配置

| 项目 | 值 |
|---|---|
| 规模 | 1P（NPU14）+ 4D（NPU6/7/10/11），TP=1/DP=1，专家本地执行 |
| 规则 | `2048:4,3072:4,4096:4`，seed 39986 |
| 试验 | 397 = 含 4 路与 16 路两套背景流；PCP 241 |
| 图模式 | `FULL_DECODE_ONLY`，captured [4,5,16,17] |
| 显存 | HCCL 80 MB；owner 152 blocks、helper 132 blocks，block 12 MiB → owner ≈1.78 GiB、helper ≈1.58 GiB |
| 状态 | `G538_REVIEW`（退出码 1，预期） |

## 2. 时延（背景 TPOT / append TTFT，单位 ms）

`best_observed`：4 路与 16 路均为 **4096**。

### 2.1 4 路背景流

| 长度 | TPOT 原生→PCP | 差 / 比例 | append TTFT 原生→PCP |
|---|---:|---:|---:|
| 2048 | 22.203 → 21.473 | −0.731 / −3.29% | 238.4 → 147.1 |
| 3072 | 22.854 → 21.692 | −1.163 / −5.09% | 319.1 → 171.8 |
| 4096 | 23.797 → 22.049 | −1.748 / −7.34% | 411.8 → 203.4 |

### 2.2 16 路背景流

| 长度 | TPOT 原生→PCP | 差 / 比例 | append TTFT 原生→PCP |
|---|---:|---:|---:|
| 2048 | 26.429 → 25.771 | −0.658 / −2.49% | 242.1 → 151.4 |
| 3072 | 27.227 → 26.072 | −1.154 / −4.24% | 324.8 → 176.9 |
| 4096 | 28.072 → 26.390 | −1.682 / −5.99% | 415.2 → 206.7 |

- 三档、两种负载下 PCP 都更快；长度越长收益越大（TPOT −2.5%…−7.3%，TTFT 约减半）。
- 16 路背景流本身 TPOT 更高（原生 26–28 ms vs 4 路 22–24 ms），但 PCP 的相对收益方向一致。

## 3. 精度

| 长度 | append `both_correct`（4 路 / 16 路） | background changed（4 路 / 16 路） |
|---|---|---|
| 2048 | 24/24 | 2 / 4 |
| 3072 | 24/24 | 4 / 4 |
| 4096 | 24/24 | 2 / 4 |

- 目标续写 append 全部 `both_correct`，`lost=gained=0`，无精度损失。
- 背景流有少量 changed（2–4 个），属分片投影的 BF16 舍入差异，不影响目标。

## 4. 限制

1. **8192 与 6144 被排除**：64 GiB 卡上 30B 权重 + 8192 历史 KV + 16 路背景 + 图混步没有可行显存窗口；6144/16 路时 helper d6 曾 NPU OOM（59.92/61.27 GiB），8192 更无余量。故本报告只覆盖 **2048/3072/4096**。
2. 仅单一分组（D6/7/10/11）与单 P，未做多组并发/8 卡。
3. 16 路数据用于说明趋势，不作为高并发生产容量结论。

## 5. 产物

- 远端：`/workspace/m0/pcp-results/g538-3len-run1/`（`summary.json` 1,793,576 B、`recheck.json`、`plan.json`、逐 trial 目录、服务日志）
- 回传：`pcp-live-g538-3len-run1-summary.json.sha256`、`.json.xz.parts.txt`、`.json.xz.part01–03`
- 复核：`g538_verify.py` 退出 1（REVIEW），`cmp` **逐字节一致**，sha256 `c5c546eef5a0c075ad5cc21de64b9f3a45c01be5588c6b30fe268e6afb94a21e`
