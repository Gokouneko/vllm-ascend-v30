# G5.40 32 路并发下 PCP4 续写收益（2048 token，助手 0 路）

- 提交：`d3812a92a`
- 运行：`/workspace/m0/pcp-results/g540-d32-20261230`，P14 / D6,7,10,11，Qwen3-30B-A3B BF16，TP=1
- 配置：owner D11 背景 32 路 + 1 条续写槽位；新增 2048 token，历史 8192；助手各 0 路
- 状态：`G540_REVIEW`，计时判定 **candidate**；34 trial（3 预热 + 24 计时 + 6 审计 + 1 关组），6 个种子
- 冒烟：`G540_SMOKE_REVIEW`，9 trial，`decode_sizes=[32,33]`、`max_num_seqs=33`、`D_budget=2176`、`owner_KV_MiB=2208`（owner 184 块）

## 计时结果（本地 B1 / PCP4）

| 指标 | B1 | PCP4 | 差值 | 变化 | 种子/pair |
|---|---:|---:|---:|---:|---:|
| Owner TPOT (ms/token) | 32.218 | 31.428 | −0.790 | −2.45% | 6/6, 12/12 |
| Owner 峰值停顿 (ms) | 222.897 | 135.262 | −87.635 | −39.3% | 6/6, 12/12 |
| 续写 TTFT (ms) | 248.322 | 160.241 | −88.081 | −35.5% | 6/6, 12/12 |
| `warm_ms` | 0.002 | 53.865 | +53.864 | — | 0/6 |
| `warm + TTFT` | 248.324 | 214.107 | −34.217 | −13.8% | 6/6, 12/12 |
| net saved (stream-ms/token) | — | — | +25.294 | 正值 | 6/6 |

- 逐种子 net：39987 +29.51、39988 +17.77、39989 +32.54、39990 +22.33、39991 +26.16、39992 +23.45。
- 相对 24 路，32 路背景更多，净节省从 +14.77 升到 +25.29 stream-ms/token；TPOT 降幅略大（−2.45% vs −2.08%）。

## 质量与候选

- append 12/12 `both_correct`，`lost=0 / gained=0`，2 个 pair 轨迹变化。
- reuse 4 个可比 pair 全部 `both_correct`（8 个因泄漏排除），因此本轮 **candidate_lengths=[2048]**，无 blocker。
- `review_reasons` 仅 `reuse_excluded`、`trajectory_changed`、`diagnostic_only`。
- 离线 `g540_verify.py` 重算通过（REVIEW 返回 1，34 trial 一致）。

## 显存

- 排空后 owner D11 `min free=623.8 MiB`，Worker 峰值 61150.0 MiB。
- 32 路余量约 0.6 GiB，已是当前矩阵上限；继续加路数需要重新评估预算。

## 产物

- `g540-d32/pcp-live-g540-run1-summary.json.xz`、`.sha256`
  - 摘要 sha256 `8049bad70b7e102e83c49e35d004df505e7640b5e441418f1217e7ca36e8e5e6`，xz sha256 `5b1ac1b1…`
- `g540-d32-smoke/pcp-live-g540_smoke-run1-summary.json.xz`、`.sha256`
  - 冒烟摘要 sha256 `d124ba6a32aab2de1aea65b0e51ccef0265262f8113ce39317866a6ce3423c1d`
