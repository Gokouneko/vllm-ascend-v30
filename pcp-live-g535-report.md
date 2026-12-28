# G5.35 Qwen3-30B-A3B 完整对照（P8 + D4-7，固定四卡 PCP）

日期：2026-12-28
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `dbc7dde30787408853d58f373c6b68adb0e6cdb6`，`examples/disaggregated_prefill_v1/pcp_live_g1/G535.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-30B-A3B BF16（MoE，48 层，32 query/4 KV heads），vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，`--gpu-memory-utilization 0.975`，`HCCL_SOCKET_IFNAME=enp196s0f0`
结果：`/workspace/m0/pcp-results/g535-run4`；回传前缀 `pcp-live-g535-run1-summary.json`（summary 802,265 B，sha256 `db8aac1a…`；xz 95,056 B，两部分）

## 0. 结论

**`G535_REVIEW`（预期）。185 次试验全部完成，`groups_closed=1`，`pcp_trials=81`，`by_background` 为 4 路（bg4）与 16 路（bg16）各 12 个用例，两个 owner（D4、D7）各 12 例。目标续写 append 在两种负载、所有配对中均 `12/12 both_correct`；PCP 与原生/预热的差异集中在 2 个用例的 append 与 reuse（reuse 多数因输入不同被排除），另有少量背景流差异。16 路负载的三组重复臂逐位一致；4 路负载的 warm 与 pcp 重复臂各有 1 个背景流不一致（背景抖动，非目标）。时延上 PCP 把 append 首 token 降低约 209 ms、背景峰值间隔降低约 211 ms，TPOT 基本持平。** 本轮成功依赖重启后 HCCL 选网卡修复（见第 1 节）。

## 1. 环境前置：重启后 HCCL 选网卡失败

主机重启后，多卡 HCCL 在 `HcclGetRootInfo` 报 `call network api fail`。最小探针显示 world=1 正常、world≥2 在根 rank 失败；容器内 `enp162s0f0/f1` 无 IP，仅 `enp196s0f0` 有 `61.28.30.21/24`，HCCL 自动选中了无地址网卡。导出 `HCCL_SOCKET_IFNAME=enp196s0f0` 后 2/4-rank 探针均通过，冒烟与本次完整运行正常。该变量应固化进 runbook/环境初始化。此为环境问题，与 G5.35 代码无关。

## 2. 运行配置

| 项目 | 值 |
|---|---|
| 打包 | `pcp-g535`，`REVISION=dbc7dde30…`（与分支头一致） |
| 规模 | 1P（NPU8）+ 4D（NPU4–7），TP=1/DP=1，专家本地执行 |
| 规则/种子 | `4096:4`，seed 39986（6 个共享种子） |
| 分组 | `PCP4 ((4, 5, 6, 7),)`，owner D4、D7 |
| 试验 | 185 = 16 预热 + 144 计时 + 24 独立校验 + 1 关组；PCP 81 |
| 负载 | bg4 与 bg16，各 12 用例 |
| 前缀 | 805,306,368 B（768 MiB），48 层、96 张量独立回读 |
| 状态 | `G535_REVIEW`（退出码 1，预期） |

## 3. 正确性

`append` / `reuse` 为质量计数（n / excluded / both_correct / lost / gained）；`mismatch` 为 `output_mismatches`；`changed` 为发生差异的类别。

### 3.1 bg4（4 条背景流）

| 配对 | append | reuse | mismatch | changed |
|---|---|---|---|---|
| native1 vs native2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| warm1 vs warm2 | 12/0/12/0/0 | 4/8/4/0/0 | 1 | bg 1 |
| pcp1 vs pcp2 | 12/0/12/0/0 | 4/8/4/0/0 | 1 | bg 1 |
| native1 vs warm1 | 12/0/12/0/0 | 4/8/4/0/0 | 1 | bg 1 |
| native2 vs warm2 | 12/0/12/0/0 | 4/8/4/0/0 | 2 | bg 2 |
| native1 vs pcp1 | 12/0/12/0/0 | 2/10/2/0/0 | 2 | append 2, reuse 2 |
| native2 vs pcp2 | 12/0/12/0/0 | 2/10/2/0/0 | 3 | append 2, reuse 2, bg 1 |
| warm1 vs pcp1 | 12/0/12/0/0 | 2/10/2/0/0 | 3 | append 2, reuse 2, bg 1 |
| warm2 vs pcp2 | 12/0/12/0/0 | 2/10/2/0/0 | 3 | append 2, reuse 2, bg 1 |
| audit vs pcp1 | 12/0/12/0/0 | 4/8/4/0/0 | 2 | bg 2 |
| audit vs pcp2 | 12/0/12/0/0 | 4/8/4/0/0 | 1 | bg 1 |

### 3.2 bg16（16 条背景流）

| 配对 | append | reuse | mismatch | changed |
|---|---|---|---|---|
| native1 vs native2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| warm1 vs warm2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| pcp1 vs pcp2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| native1 vs warm1 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| native2 vs warm2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| native1 vs pcp1 | 12/0/12/0/0 | 2/10/2/0/0 | 4 | append 2, reuse 2, bg 2 |
| native2 vs pcp2 | 12/0/12/0/0 | 2/10/2/0/0 | 4 | append 2, reuse 2, bg 2 |
| warm1 vs pcp1 | 12/0/12/0/0 | 2/10/2/0/0 | 4 | append 2, reuse 2, bg 2 |
| warm2 vs pcp2 | 12/0/12/0/0 | 2/10/2/0/0 | 4 | append 2, reuse 2, bg 2 |
| audit vs pcp1 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |
| audit vs pcp2 | 12/0/12/0/0 | 4/8/4/0/0 | 0 | – |

- **目标续写质量无损失**：所有配对的 append 均 `both_correct 12/12`、`lost=0`、`gained=0`，两种负载都成立。
- **16 路负载重复臂逐位一致**：native/warm/pcp 各自重复均 `mismatch=0`；audit 与 pcp 也完全一致（前缀传输与 KV 回填正确）。
- **4 路负载存在背景抖动**：warm 与 pcp 重复臂各有 1 个背景流不一致，audit 对 pcp 有 1–2 个背景流差异；目标 append 仍 12/12 正确。
- **PCP vs 原生**：append 有 2 个用例不同、reuse 有 2 个用例不同（另 10 个 reuse 因输入不同被排除）。与 G5.3–G5.7 的分片投影 BF16 舍入差异一致，未造成目标 token 质量下降。
- `review_reasons` 共 67 项，均为诊断类标记：`reuse_excluded`/`reuse_leaked`（重复臂对称出现，属该模型基线行为）、`reuse_different_inputs`、`trajectory_changed`、`diagnostic_only`；无精度丢分类原因。

## 4. 时延（单位 ms）

`A=native`，`B=warm`，`C=pcp`。取 `by_background[负载].timing.*.mean_ms` 与 `delta_ms`。

| 指标 | bg4 A / B / C | bg4 C−A | bg4 C−B | bg16 A / B / C | bg16 C−A | bg16 C−B |
|---|---|---:|---:|---|---:|---:|
| append TTFT | 471.64 / 472.54 / 263.18 | **−208.45** | **−209.36** | 472.89 / 473.13 / 263.69 | **−209.20** | **−209.44** |
| warm+TTFT | 471.64 / 526.17 / 316.39 | **−155.24** | **−209.78** | 472.90 / 526.57 / 316.67 | **−156.23** | **−209.91** |
| 背景 TPOT | 81.60 / 83.25 / 81.77 | +0.16 | −1.49 | 81.80 / 82.61 / 82.30 | +0.50 | −0.31 |
| 背景峰值间隔 | 391.66 / 390.98 / 180.73 | **−210.93** | −210.25 | 392.23 / 392.46 / 181.54 | **−210.69** | −210.92 |
| full_adjusted_tpot | 2.656 / 2.725 / 0.704 | −1.95 | −2.02 | 2.375 / 2.233 / 0.756 | −1.62 | −1.48 |

- 两种负载下 PCP 均把 append 首 token 提前约 **209 ms**，把背景流最大间隔从约 392 ms 降到约 181 ms。
- 背景 TPOT 的 C−A 仅 +0.16/+0.50 ms，未出现系统性退化；C−B 在两种负载下分别为 −1.49/−0.31 ms（同准备条件下四卡执行反而略快）。
- `full_adjusted_tpot` 同步下降，说明收益不是把成本搬到准备阶段。

## 5. 离线复核

```bash
cd /vllm-workspace/g535/pcp-g535   # REVISION=dbc7dde30…
python3 -B g535_verify.py /workspace/m0/pcp-results/g535-run4 > /tmp/g535_run4_verify.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW，预期） |
| 复核输出大小 | 802,265 B（与 summary 相同） |
| 语义字段 | 与 `summary.json` **逐字段相同**（无 VAL/KEYS/LEN 差异） |
| 字节比较 | `cmp` 在第 75,381 字符不同；仅 JSON 键顺序不同，解析后等价 |
| summary sha256 | `db8aac1a41d5ab85daebd83077d79e1ba9e822ef82d4ab10aff0442071949c0a` |
| 复核输出 sha256 | `62da9e441f4f9adac6369643b6bf0ce6bb5ae5c9bcfe838ea8a2f26d0cbe0d9c` |
| xz 大小 / 分片 | 95,056 B → part01 75,000 + part02 20,056 |
| 分片重组 | 解压 802,265 B，sha256 与 summary 一致 |

## 6. 判读与下一步

1. **30B-A3B MoE 在固定四卡 PCP 下功能完整**：185 试验、分组正确闭合、前缀 768 MiB 逐层校验、目标续写全对。
2. **确定性分层**：16 路负载三组重复臂逐位一致；4 路负载有少量背景流抖动（目标仍全对）。判断 PCP 影响时应以 append 质量与 16 路重复臂为主。
3. **性能方向明确**：append 首 token 约 −209 ms，背景尖峰约 −211 ms，TPOT 持平，调整后 TPOT 同步下降。
4. **数值差异仍是分片投影舍入**：PCP vs 原生仅在 2 个用例的 append/reuse 上不同，未改变目标质量，与 G5.3–G5.7 结论一致。
5. **环境坑**：重启后必须 `HCCL_SOCKET_IFNAME=enp196s0f0`。
6. **未覆盖**：仅单一分组（D4-7）与单 P；未做多组并发、8 卡、跨模型对比、正式压测。本结果为功能/时延对照，不作生产性能结论。

## 7. 产物

- 远端：`/workspace/m0/pcp-results/g535-run4/`（`summary.json` 802,265 B、`plan.json`、`commands.json`、`prefiller.log`、`d4–d7.log`、`proxy*.log`、185 个 trial 目录）
- 回传：`pcp-live-g535-run1-summary.json.sha256`、`.json.xz.parts.txt`、`.json.xz.part01`、`.json.xz.part02`
- 结果分支：`pcp/results`
