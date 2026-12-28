# G5.35 Qwen3-30B-A3B 冒烟验证（重启后恢复）

日期：2026-12-28
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `dbc7dde30787408853d58f373c6b68adb0e6cdb6`，`examples/disaggregated_prefill_v1/pcp_live_g1/G535.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-30B-A3B BF16（MoE，48 层，32 query/4 KV heads），vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，`--gpu-memory-utilization 0.97`
结果：`/workspace/m0/pcp-results/g535-smoke6-hcclfix`；本地摘要 `pcp-live-g535-smoke-run1-summary.json`（56,975 B，sha256 `4fc80694…`）

## 0. 结论

**`G535_SMOKE_REVIEW`（预期状态，smoke 模式）。12 次试验全部完成，`groups_closed=1`，前缀 `805306368` B（768 MiB）按 packed 方式传输并在 audit 臂逐层校验 48 层；三组重复臂（native/warm/pcp）逐位一致，audit 臂与 pcp 臂输出完全一致；PCP 与原生差异仅出现在 append 第 20 位之后与 reuse（且 reuse 输入不同、被排除），append 质量判定为 `both_correct`。PCP 将 append 首 token 时延降低约 210 ms，后台 TPOT 基本持平。** 本次成功的前提是修复了主机重启后 HCCL 自动选网卡失败的问题（见第 1 节）。

## 1. 环境前置：重启后 HCCL 选网卡失败

主机于 14:49 CST 重启；恢复后 16 个 die 均空闲（HBM 约 61 GiB/卡），满足 ≥5 张 ≥59.4 GiB。

但重启后前两次冒烟（`g535-smoke3`、`g535-smoke4`，以及并发进程的 `g535-smoke5`）均在**第一个 split 臂**失败：

```
RuntimeError: HCCL error: call network api fail
  ... PyHcclCommunicator.__init__ -> hcclGetUniqueId -> HcclGetRootInfo
```

用不加载模型的最小 4 进程探针复现：世界大小 1 时正常，世界大小 ≥2 时**根 rank** 必然在 `HcclGetRootInfo` 报 `call network api fail`，其余 rank 因根崩溃连带失败；换 8–11、12–15 组合同样只在最小 die 上失败。根因是重启后容器内存在多块宿主网卡（`enp162s0f0/f1` 无 IP，仅 `enp196s0f0` 有 `61.28.30.21/24`），HCCL 自动选中了无地址的网卡。

**修复**：运行前导出 `HCCL_SOCKET_IFNAME=enp196s0f0`。加该变量后 2-rank 与 4-rank 探针均 `PROBE_OK`，正式运行通过。建议把该变量固化进 G5.35 runbook 或环境初始化脚本。

另：并发监控进程与本次实验曾同时写入同名 `g535-smoke5` 目录并争用默认端口 19000–19008，导致一次 native prime 500；最终成功运行使用独立目录 `g535-smoke6-hcclfix`，运行期间无其他实验进程。

## 2. 运行配置

| 项目 | 值 |
|---|---|
| 打包 | `pcp-g535`，`REVISION=dbc7dde30…`（与分支头一致） |
| 模型检查 | `--check-model` 通过（16 个权重文件，61,064,245,248 B） |
| 规模 | 1P（NPU8）+ 4D（NPU4–7），TP=1/DP=1，专家本地执行 |
| 规则 | `G535_SMOKE seed=39986 trials=12 rules=4096:4` |
| 分组 | `PCP4 ((4, 5, 6, 7),)`，owner=7 |
| 试验构成 | 4 warm-up、6 timing、1 audit、1 drain；每 trial 4 条背景流 |
| 附加环境 | `HCCL_SOCKET_IFNAME=enp196s0f0` |
| 状态 | `G535_SMOKE_REVIEW`（退出码 1，预期） |

## 3. 正确性与确定性

`pairs`（background=4）中 `changed` 为空表示逐位相同；`same_outputs` 来自 `comparisons`。

| 对比对 | append 质量 | reuse 质量 | 输出不一致数 | 是否逐位 |
|---|---|---|---|---|
| native1 vs native2 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| warm1 vs warm2 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| pcp1 vs pcp2 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| native1 vs warm1 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| native2 vs warm2 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| audit vs pcp1 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| audit vs pcp2 | both_correct 1/1 | both_correct 1/1 | 0 | **是** |
| native1/2、warm1/2 vs pcp1/2 | both_correct 1/1 | excluded 1/1 | 1 | 否 |

- 三组重复臂全部逐位一致，说明单卡/多卡路径本身确定。
- audit 臂（`prefix_audit` + 96 张量回读、KV 校验）与 pcp1/pcp2 输出完全一致，前缀传输与 KV 回填正确。
- 与 pcp 的差异：append 首差在第 20 位（9 个值不同，`both_correct`），reuse 首差第 7 位（25 个值不同）但 reuse 输入被判为不同（`reuse_excluded`），不计为错误。这与 G5.3–G5.7 观察到的分片投影 BF16 舍入差异一致。
- `review_reasons` 全部为预期项：`smoke_only`，以及 native/warm 对 pcp 的 `reuse_different_inputs / reuse_excluded / reuse_no_correct_reference / trajectory_changed`。

## 4. 前缀传输与链路

| 项目 | audit 臂 | pcp1 臂 | 说明 |
|---|---|---|---|
| 传输方式 | packed | packed | 12 次数据调用 |
| `data_bytes` | 805,306,368 | 805,306,368 | 768 MiB |
| `verified_layers` | 48 | 0 | 仅 audit 逐层校验 |
| `collective_ms` | 9.77 | 9.76 | 首次约 0.96 |
| `peer_wait_ms` | 1.66 | 2.01 | |
| 链路首次建立 | 1233 ms（4 卡各一次） | 复用已有链路 | |
| drain 释放 | — | 103–135 ms（close 4 链路） | drain 臂正确关闭 |

## 5. 时延（background=4，单位 ms）

`A=native`，`B=warm`，`C=pcp`；delta 为均值。`negative_control` 为预热后对照。

| 指标 | A | B | C | C−A | C−B |
|---|---:|---:|---:|---:|---:|
| append TTFT | 474.96 | 472.10 | 264.79 | **−210.17** | **−207.30** |
| warm+TTFT | 474.96 | 515.63 | 322.27 | **−152.69** | **−193.36** |
| 后台 TPOT | 82.01 | 81.85 | 82.37 | +0.36 | +0.52 |
| 后台峰值间隔 | 393.02 | 392.08 | 182.86 | **−210.16** | −209.22 |
| full_adjusted_tpot | 2.175 | 1.592 | 2.334 | +0.16 | +0.74 |

- PCP 把 append 首 token 提前约 210 ms，并把背景流最大间隔从约 393 ms 降到约 183 ms，即分片预填充的尖峰被摊薄。
- 后台 TPOT 与负对照（C−B +0.52 ms）变化很小，未出现系统性退化。

## 6. 离线复核

```bash
cd /vllm-workspace/g535/pcp-g535   # REVISION=dbc7dde30…
python3 -B g535_verify.py /workspace/m0/pcp-results/g535-smoke6-hcclfix > /tmp/g535_recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW，预期） |
| 复核输出大小 | 56,975 B（与 summary 相同） |
| 语义字段 | 与 `summary.json` **逐字段相同**（无任何 VAL/KEYS/LEN 差异） |
| 字节比较 | `cmp` 在第 24,310 字符不同；仅 JSON 键顺序不同，解析后完全等价 |
| summary sha256 | `4fc806948a740203728749dd33d6aa05eaf735c6df007542785418de0e30f1c4` |
| 复核输出 sha256 | `77d486b0e9e923f8903d6d16222817b63ed30d2a67ca46227812341cbfb61513` |

## 7. 判读与下一步

1. **30B-A3B MoE 在固定四卡 PCP 下可跑通冒烟**：12 trial 完成、分组正确闭合、前缀 768 MiB 正确传输并逐层校验，audit 与 pcp 输出一致。
2. **确定性良好**：native/warm/pcp 各自重复逐位一致；与原生差异仅限分片投影数值路径，质量判为 `both_correct`。
3. **时延方向符合预期**：append 首 token 约 −210 ms，背景尖峰约 −210 ms，TPOT 持平。
4. **环境坑必须固化**：重启后需 `HCCL_SOCKET_IFNAME=enp196s0f0`，否则多 rank HCCL 在 `HcclGetRootInfo` 报 `call network api fail`。这不是 G5.35 代码问题，单 rank HCCL 正常。
5. **并发风险**：多个监控进程会抢占同名 OUT 与默认端口；后续应使用唯一 OUT 目录，并在启动前确认无其他实验进程。
6. **未覆盖**：仅 1 个 owner、4096 后缀、4 条背景流；未做多 owner 组合、8 卡、并发组、TPOT 正式压测。本结果为冒烟性质，不作性能结论。

## 8. 产物

- `pcp-live-g535-smoke-run1-summary.json`（56,975 B，sha256 `4fc80694…`）
- 远端：`/workspace/m0/pcp-results/g535-smoke6-hcclfix/`（`summary.json`、`plan.json`、`commands.json`、`prefiller.log`、`d4–d7.log`、`proxy*.log`、逐 trial 目录）
- 结果分支：`pcp/results`
