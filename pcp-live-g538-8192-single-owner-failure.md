# G5.38 8192 单发起卡复测：16 路仍不可行

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `21ecd8f19c168b1cac20faf760d92a557b251394`
环境：P=NPU14、D=NPU6/7/10/11，Qwen3-30B-A3B BF16，gmu 0.975，`HCCL_SOCKET_IFNAME=enp196s0f0`，D 侧 `FULL_DECODE_ONLY`
结果：`/workspace/m0/pcp-results/g538-d11-8192-run1`；`G538_FAIL`

## 结论

**`--single-owner --lengths 8192` 仍在 trial 001 失败，16 路 + 8192 在 64 GiB 卡上没有可行配置。**

- 配置：仅 D11 发起（`memory.owners=[11]`），发起卡 184 块、助手 132 块，4 路与 16 路都保留
- 失败点：`stage=graph`，trial 001，`owner=11`、`background=16`、`suffix=8192`、`slot=audit`
- 报错：D11 建 HCCL 组时 `RuntimeError: HCCL error: out of memory`（`hcclAllReduce` 初始化）
- 助手已降到 132 块且不捕获图，释放的 432 MiB 足以让 6144 通过，但不足以让 8192 的 184 块建链成功
- 同长度的 **4 路**已成功：`g538-bg4-run1` 中 8192 档 TPOT −4.137 ms（−14.87%，6/6 种子）

## 与 6144 的差异

| 长度 | 发起卡块数 | 单发起卡 16 路 | 结果 |
|---:|---:|---|---|
| 6144 | 168 | 是 | `G538_REVIEW`，−2.698 ms（−9.00%） |
| 8192 | 184 | 是 | trial 001 HCCL OOM |

多出的 16 块 KV（192 MiB）叠加 8192 单步的激活/通信缓冲后超过可用显存；失败发生在建链而非某个算子，说明是总量约束。

## 限制

- 未做更细的显存探针；结论只针对本卡组、BF16、8192 历史、16 路、`--single-owner`。
- 8192 的 4 路数据有效，16 路数据不存在；不要把两者拼成同一条曲线。

## 产物

- 失败目录：`/workspace/m0/pcp-results/g538-d11-8192-run1/`（含 `failure.json`、`graph/d11.log`）
- 8192/4 路有效结果见 `g538-bg4-run1`（`pcp-live-g538-bg4-report.md`）
