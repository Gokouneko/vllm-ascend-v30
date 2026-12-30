# G5.40 27 组合矩阵冒烟（4096 token、助手 4 路、owner 2/24/32）

- 提交：`758dac4c4`（含 `de76106ee` 固定追问复用、`430495d5d` 覆盖视图）
- 运行：`/workspace/m0/pcp-results/g540-grid-smoke-20261230`，P14 / D6,7,10,11
- 参数：`--owner-loads 2,24,32 --lengths 4096 --helper-loads 4 --fixed-reuse --smoke`
- 状态：`G540_SMOKE_REVIEW`，25 trial；`decode_sizes=[2,3,24,25,32,33]`、`owner_blocks=200`、`owner_KV_MiB=2400`、`D_budget=4224`

## 计时结果（本地 B1 / PCP4，单种子冒烟）

| owner | 助手/卡 | tokens | Owner TPOT (ms) | Owner 峰值 (ms) | 助手 TPOT (ms) | 助手峰值 (ms) | 续写 TTFT (ms) | prep+TTFT (ms) | 最差 D TPOT | net |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 4096 | 20.797 / 19.146 | 395.1 / 206.8 | 78.475 / 78.745 | 80.2 / 253.4 | 419.2 / 223.4 | 419.2 / 275.9 | D6 75.0 / 76.5 | +0.058 |
| 24 | 4 | 4096 | 31.858 / 31.205 | 394.4 / 213.1 | 75.963 / 78.094 | 77.2 / 271.3 | 419.3 / 236.7 | 419.3 / 288.1 | D10 75.2 / 78.8 | −9.901 |
| 32 | 4 | 4096 | 34.346 / 32.412 | 397.2 / 218.4 | 75.611 / 77.865 | 76.5 / 261.1 | 421.2 / 244.7 | 421.3 / 297.0 | D10 75.8 / 78.6 | +34.838 |

- 发起卡 TPOT 全部下降（−1.65 / −0.65 / −1.93 ms），峰值停顿约 −180 ms，续写 TTFT 约 −180~−194 ms。
- 代价转嫁到助手：三张助手 TPOT 上升 +0.3~+2.3 ms，峰值停顿增加约 +173~+194 ms。
- 24 路时 net 为 −9.9 stream-ms/token（助手代价超过发起卡收益）；2 路仅 +0.06，基本打平；32 路 +34.8 为正。
- 助手 4 路时 `prep+TTFT` 仍比本地低约 143~175 ms。

## 复用与质量

- 固定追问复用：三格各 0/2 `both_correct`，每格 2 对均排除，原因均为“输入不同”，无泄漏。
- `review_reasons`：`bg{2,24,32}_h4_u4096_reuse_not_all_correct`、`..._trajectory_changed`、`smoke_only`。
- 冒烟不给候选、不估拐点。

## 显存

- 排空后 owner D11 `min free=164.5 MiB`，Worker 峰值分配 61343.1 MiB。
- 这是目前最紧的一次采样值；正式 892 trial 沿用同一配置，OOM 时按 runbook 分批 A（2、24）/ B（仅 32）。

## 产物

- `g540-grid-smoke/pcp-live-g540_smoke-run1-summary.json.xz`、`.sha256`
  - 摘要 sha256 `4bb67023f3601355b17d417d56abe1d37565705157cde1d9163146c1be236b38`
  - xz sha256 `a5fe3f13a845c9a1bb4de44e4df2821ef46bdc708bb4bf0231995825c609b0c5`
