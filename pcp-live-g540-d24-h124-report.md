# G5.40 助手低负载补测：24 路发起 × 助手 1/2/4 路

- 提交：`6a69d8b22`（`G540-h4-smoke.md` 低负载补测）
- 运行：`/workspace/m0/pcp-results/g540-d24-h124-20261230`，P14 / D6,7,10,11
- 参数：owner 24、4096 token、`--fixed-reuse`、`--helper-loads 1,2,4`；owner KV 176 块（2112 MiB）
- 状态：`G540_REVIEW`，100 trial（9 预热 + 72 计时 + 18 审计 + 1 关组），6 种子
- 冒烟：`G540_SMOKE_REVIEW`，9 trial（助手 4 路）
- 复核：`g540_verify.py` 通过；摘要 sha256 `cad8c72a…`，xz sha256 `8ca25e55…`

## 结果

| 助手/卡 | 发起卡 TPOT B1→PCP4 | 发起卡峰值 (ms) | 助手每流增量 / 打平值 | net | 正种子 |
|---:|---|---:|---:|---:|---:|
| 1 | 31.487 → 29.945 | 394.8 → 217.8 | +1.869 / +12.337 | **+31.41** | 6/6 |
| 2 | 31.496 → 30.046 | 395.2 → 214.0 | +1.888 / +5.801 | **+23.48** | 6/6 |
| 4 | 32.340 → 30.752 | 394.3 → 213.8 | +2.170 / +3.176 | **+12.07** | 5/6 |

- 三档净收益均为正，且随助手负载增加单调下降（+31.4 → +23.5 → +12.1）。
- 助手每流代价从 +1.87 升到 +2.17 ms/token，但 24 路发起卡的合计节省仍高于打平值。
- 冒烟（单种子、助手 4 路）net +18.19；正式 6 种子回落到 +12.07，符合单种子波动预期。
- 续写 TTFT 约 419 → 237~244 ms；`prep+TTFT` 约 419 → 290~296 ms。

## 质量与候选

- 固定追问：每档 0/12 `both_correct`，12 对均 `both_wrong`、无泄漏、无输入不可比。
- 三档 `candidate_lengths` 均为空；`reuse_not_all_correct` 阻止入选。
- `g540_followup.py` 对 4 路冒烟的诊断：6 格全部 `no_number_before_eos`，B1/PCP4 一致，说明是模型未在 EOS 前给出数字，不是 PCP 引入的错误。

## 显存

- 排空后 owner D11 `min free=465.2 MiB`，峰值 61049.3 MiB；比 32 路配置宽松约 300 MiB。

## 产物

- `g540-d24-h124/pcp-live-g540-run1-summary.json.xz.part01..02`、`.sha256`
  - 摘要 sha256 `cad8c72a2c47aecc2c31ca4d11e6faafdf205e14c24293b1d3fec08a28a2ef8c`
- `g540-d24-h124-smoke/pcp-live-g540_smoke-run1-summary.json.xz`、`.sha256`
  - 冒烟摘要 sha256 `b7809ac007631a63b297522f2c086e730b15abfea7cd168be783c70eab067aee`
