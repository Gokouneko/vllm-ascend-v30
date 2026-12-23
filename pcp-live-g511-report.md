# G5.11 复用前 KV 全量回读：逐项 vs 批量

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `3029ffee8`，`examples/disaggregated_prefill_v1/pcp_live_g1/G511.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g511-run1`；`pcp-live-g511-run1-summary.json`（276,871 B），G5.10 复核 `pcp-live-g510-run1-review.json`（190,698 B）

## 0. 结论

**`G511_REVIEW`（输入不可比 + 一条背景流在混步前已分叉）：复用首 token 的约 102 ms 额外等待几乎全部落在 28 层 K/V 全量回读的 `reuse_check_ms` 里（101–103 ms），逐项 `torch.equal` 与设备端批量比较的差别只有约 4.4–5.0 ms。也就是说，把逐项比较改成批量比较只能回收约 5 ms，~97 ms 的读取/传输开销仍在。**

- 87 trial（12 预热+72 计分+3 drain）/59 PCP；3 个常驻组正常关闭；`native/serial/batched` 各 24 次计分。
- 回读覆盖：`native` 0 个张量，`serial` 与 `batched` 每轮 **56** 个（28 层 K+V），全量不抽样。
- 检索：每对 `append 12/12`、`reuse 11/11`，`lost=gained=0`；`serial_vs_batched` 输出 2048 全同、4096 有 1 条背景流不同。
- `native→serial`：2048 复用 TTFT +102.1 ms，其中 `reuse_check_ms` +101.4 ms，`reuse_ttft_minus_check` 仅 +0.63 ms；4096 为 +102.3 / +103.5 / −1.14 ms。
- `serial→batched`：`reuse_check_ms` −4.41 / −5.04 ms（12/12 更快），复用 TTFT −4.65 / −4.88 ms；校验前后两段基本不变（≤0.75 ms），节省全部发生在校验内部。
- `native→batched`：复用 TTFT 仍 +97.5 / +97.8 ms，`reuse_check_ms` 仍 +96.96 / +98.47 ms：批量比较只回收约 4–5 ms。
- 4096 常驻收益复现：`native→batched` 续写 TTFT −19.3 ms、背景 TPOT −0.23 ms，峰值贡献 −0.165 ms（12/12 更快）。
- 离线 `g511_verify.py` 与 summary **逐字节一致**：276,871 B，sha256 `b628a467…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g511 --out pcp-g511.zip`，`REVISION=3029ffee8…` |
| 单元测试 | **492 tests 全部通过（487.5 s）** |
| dry-run | `G511 seed=19886 trials=87 rules=2048:2,4096:4`，`check=native/serial/batched` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 空闲 |
| 状态 | `G511_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 输入、发起卡、固定分组同 G5.10：D5/D6 发起 2048 双卡，D7/D4 轮流发起 4096 四卡；8 条背景流各 128 token。
- 三臂：`native`（原生整批，原生缓存命中）、`serial`（常驻 PCP + n6144，28 层 K/V 逐张量 `torch.equal` 在主机判断）、`batched`（同一常驻组与算子，设备上比较并归约 56 个结果后一次传回主机）。
- 两条 PCP 每轮仍传输首轮 8192 token 历史 KV，检查全部新增行；两种校验只在背景流与续写结束后分开执行，故其差异不能归因于第三轮校验改动。

## 3. 复用首 token 的分解

中位差为"右−左"，单位 ms，负数表示右侧更快。三段：`reuse_before_check`（请求→校验开始）、`reuse_check`（校验）、`reuse_after_check`（校验结束→首 token）。

### 3.1 `native → serial`（逐项校验）

| 长度 | 复用 TTFT | `reuse_check` | TTFT − check | before | after |
|---|---:|---:|---:|---:|---:|
| 2048 | +102.1 | **+101.4** | +0.63 | +0.10 | +0.52 |
| 4096 | +102.3 | **+103.5** | −1.14 | +0.09 | −0.93 |

- 约 102 ms 的额外等待几乎全部等于全量回读时间；扣掉校验后 PCP 与原生相差在 ±1.2 ms 内。

### 3.2 `serial → batched`（只改比较方式）

| 长度 | 复用 TTFT | `reuse_check` | TTFT − check | before | after |
|---|---:|---:|---:|---:|---:|
| 2048 | **−4.65** | **−4.41** | −0.38 | −0.21 | +0.25 |
| 4096 | **−4.88** | **−5.04** | +0.14 | −0.30 | +0.29 |

- 12/12 在校验上更快，但只省约 5 ms；前后两段不变，说明收益局限在比较本身。
- 剩余 ~97–98 ms 是读取新增 K/V（56 个张量）与 D2H 传回的成本，不是逐项布尔判断的同步。

### 3.3 相对原生的最终结果

| 长度 | `native→batched` 复用 TTFT | `reuse_check` | 续写 TTFT | 背景 TPOT | 峰值贡献 |
|---|---:|---:|---:|---:|---:|
| 2048 | +97.5 | +96.96 | +8.9 | +0.04 | +0.091 |
| 4096 | +97.8 | +98.47 | **−19.3** | **−0.23** | **−0.165** |

- 批量回读让 4096 的续写侧保持 G5.10 的常驻收益（续写 TTFT 低于原生），但复用首 token 仍比原生多约 98 ms。

## 4. G5.10 复核

```bash
cd /vllm-workspace/g511/pcp-g511
bash run_g510-review.sh /workspace/m0/pcp-results/g510-run1 pcp-live-g510-run1-review.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| `summary_verified` | `true` |
| `status` | `G510_REVIEW` |
| 输出大小 | 190,698 B |
| sha256 | `f518864f9d666bb2725268d8ff9b18d59b18fc7916e38823d02c1a3fcfa4a06f` |

- 复核把背景 TPOT 拆成"峰值窗口贡献"与"其余窗口贡献"，并重建每张卡的分组与通信器生命周期，结果与 G5.10 汇总一致。
- 4096 `native→resident`：TPOT −0.19 ms，其中峰值贡献 **−0.155**（12/12 更快）、其余 −0.028；D4 与 D7 的停顿分别 −19.41 / −21.98 ms，TPOT 各 3/6 改善。说明常驻的收益确实集中在续写窗口，整段 TPOT 受其余间隔波动。
- 2048 `native→resident`：TPOT +0.53（峰值 +0.11、其余 +0.41），双卡仍略慢。

## 5. 精度与状态

- `serial_vs_batched` 的 4096 唯一差异在 D4/4096 iter2 背景流 2、位置 16，**早于混步位置 33**（`relation=before`），三条路径在该组都于此处分叉，属运行间背景流波动，与回读方式无关。
- `review_reasons=["different_inputs","readback_trajectory_changed"]`：前者仍是 D6/2048 iter1 续写不同导致复用输入不同；后者由上述混步前背景差异触发。
- 回读覆盖与 `kv_checked` 全部正确；两条 PCP 每轮 56 个张量。

## 6. 判读

1. **~100 ms 的复用等待是 KV 全量回读**，不是通信器生命周期，也不是逻辑 rank 重建：三段时间里只有 `reuse_check_ms` 增加约 101–103 ms。
2. **批量比较不是主要杠杆**：设备端比较 + 一次归约只省 4.4–5.0 ms，~97 ms 仍在读取/传输。要真正降低这部分，需要减少回读的数据量（增量/抽样/异步）或与后续步骤重叠，而不是优化逐项 `torch.equal`。
3. **常驻通信器收益独立成立**：4096 续写 TTFT/背景停顿仍低于原生，G5.10 的结论不受本轮影响。
4. **状态解释**：REVIEW 来自复用输入不可比与一条混步前背景分叉，不是校验失败；两条 PCP 的生成轨迹除该背景流外一致。
5. **限制**：单机同步时钟，样本 12 组/长度；未覆盖 8 卡、AscendC、抢占；任务为合成取件码检索。

## 7. 产物

- `pcp-live-g511-run1-summary.json`（276,871 B，sha256 `b628a467…`）
- `pcp-live-g510-run1-review.json`（190,698 B，sha256 `f518864f…`）
- 远端：`/workspace/m0/pcp-results/g511-run1/`（`summary.json`、`plan.json`、逐 trial 目录、各 D 服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g511/pcp-g511` 与 `3029ffee8…` 一致，未打本地补丁
