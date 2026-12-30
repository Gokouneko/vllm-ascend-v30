# G5.40 24 路并发下 PCP4 续写收益（2048 token，助手 0 路）

- 提交：`d3812a92a`
- 运行：`/workspace/m0/pcp-results/g540-d24-20261230`，P14 / D6,7,10,11，Qwen3-30B-A3B BF16，TP=1
- 配置：owner D11 背景 24 路 + 1 条续写槽位；新增 2048 token，历史 8192；助手各 0 路（仍参与四卡 PCP）
- 状态：`G540_REVIEW`，34 trial（3 预热 + 24 计时 + 6 审计 + 1 关组），6 个种子，全部 12/12 对
- 冒烟：`G540_SMOKE_REVIEW`，9 trial，参数 `decode_sizes=[24,25]`、`max_num_seqs=25`、`D_budget=2176`、`owner_KV_MiB=1920`

## 计时结果（本地 B1 / PCP4）

| 指标 | B1 | PCP4 | 差值 | 变化 | 种子/pair |
|---|---:|---:|---:|---:|---:|
| Owner TPOT (ms/token) | 29.587 | 28.971 | −0.616 | −2.08% | 6/6, 12/12 |
| Owner 峰值停顿 (ms) | 220.397 | 134.826 | −85.571 | −38.8% | 6/6, 12/12 |
| 混步时长 (ms) | 205.068 | 119.395 | −85.673 | −41.8% | 6/6, 12/12 |
| 续写 TTFT (ms) | 243.787 | 159.095 | −84.691 | −34.7% | 6/6, 12/12 |
| `warm_ms`（前缀预传） | 0.002 | 52.971 | +52.969 | — | 0/6 |
| `warm + TTFT` | 243.789 | 212.066 | −31.722 | −13.0% | 6/6, 12/12 |
| net saved (stream-ms/token) | — | — | +14.773 | 正值 | 6/6 |

- 逐种子 net：39987 +20.23、39988 +18.40、39989 +15.15、39990 +10.95、39991 +13.59、39992 +10.31。
- 收益结构与 G5.37/G5.39 一致：TPOT 降幅全部来自混步峰值停顿，稳态 `other_share` 不变；一次性 `warm_ms` +53.0 ms 仍存在，但 2048 token 下 `warm + TTFT` 净降 31.7 ms。
- 助手 0 路时无助手指标，此轮只回答“空闲助手下的发起卡收益”。

## 显存

- 背景排空后 owner D11 `min free=923.2 MiB`，Worker 累计峰值分配 60856.3 MiB。
- 32 路会把 owner KV 从 160 块提到 184 块（+288 MiB），余量将更紧，需单独验证。

## 质量与复核

- append 配对 12/12 `both_correct`，`lost=0 / gained=0`，其中 6 个 pair 轨迹有变化。
- reuse 12/12 被排除（`reuse_not_all_correct`），因此候选长度列表为空（`candidate_lengths=[]`，blocker `reuse_not_all_correct`）——与 G5.35/G5.38 的 reuse 泄漏模式一致，不是本轮新增问题。
- `review_reasons`：`bg24_h0_u2048_reuse_excluded`、`reuse_not_all_correct`、`trajectory_changed`、`diagnostic_only`。
- 离线 `g540_verify.py` 重算通过（REVIEW 返回 1，报告正常生成，34 trial 一致）。
- 摘要 sha256：`c1d9b59e92f9c7d96d948bd4f6bd160a91b2eefb73783c9a3e34ae0401bdd1d8`（163108 B），xz sha256 `52c2b729…`。

## 产物

- `g540-d24/pcp-live-g540-run1-summary.json.xz`、`.sha256`
- `g540-d24-smoke/pcp-live-g540_smoke-run1-summary.json.xz`、`.sha256`
- 冒烟摘要 sha256 `de519ac9a63d2513290c40fefd8dd619b5d54368fe94d9c1d5279a9cdf973bf5`
