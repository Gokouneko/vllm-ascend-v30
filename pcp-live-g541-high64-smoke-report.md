# G5.41 高并发补测：64 路冒烟

- 提交：`ca74fefae`（`d30f362ca` 的 64 路分档）
- 运行：`/workspace/m0/pcp-results/g541-high64-smoke-20261230`，P14 / D11，Qwen3-30B-A3B BF16，单卡纯解码
- 状态：`G541_SMOKE_REVIEW`，6 trial，全部 1/1 种子，无 `failure.json`

## 配置

- D 卡 `max-num-seqs=64`，每步 token 预算 512，KV 204 块（2448 MiB）。
- 捕获图 `[1, 4, 16, 24, 32, 40, 48, 64]`，`FULL_DECODE_ONLY`。
- 顺序 64、4、1、1、4、64；只做冒烟，不估拐点。

## 结果

| 路数 | Worker TPOT (ms) | Worker P95 (ms) | 吞吐 (token/s) | 客户端 TPOT (ms) | 客户端 P95 (ms) | vs 1 路 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.878 | 12.939 | 77.7 | 12.876 | 12.994 | — |
| 4 | 17.545 | 18.097 | 228.0 | 17.539 | 18.155 | +36.2% |
| 64 | 31.752 | 32.721 | 2015.6 | 31.745 | 36.437 | +146.6% |

- 64 路吞吐 2015.6 token/s，相对 48 路（1679.1）再增约 20.1%；TPOT 31.75 ms 相对 48 路 28.60 ms 增 +11.0%。
- 客户端 P95 在 64 路升到 36.4 ms，尾部开始拉开。

## 显存与整批

- 采样后 D 卡 `min free=733.4 MiB`，Worker 峰值分配 61410.1 MiB。
- 最大入场偏差 10/54 步，整批解码仍成立。
- 余量已不足 1 GiB；若继续扩档需另行评估。

## 产物

- `g541-high64-smoke/graph-curve.csv`、`graph-curve.svg`
- `g541-high64-smoke/pcp-live-g541_smoke-run1-summary.json.xz`、`.sha256`
  - 解压后 sha256 `b5da8b09efa1ee90adba364ce40231211a880ed0b136e37d2a295583b29a5f34`（99580 B）
