# G5.12 省略调试回读与固定组 PCP 前缀剖析

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `566aaef03`，`examples/disaggregated_prefill_v1/pcp_live_g1/G512.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g512-run1`；本地摘要 `pcp-live-g512-run1-summary.json`（328,556 B）

## 0. 结论

**`G512_REVIEW`（仅输入不可比）：省略调试用的新增 KV 全量回读，第三轮复用首 token 直接回到原生水平（−0.10 / −0.35 ms），4096 的三轮会话反而比原生快 66.4 ms；2048 双卡会话仍慢 59.0 ms，主要来自前缀广播与双卡前向。回读的约 97–98 ms 全部在设备侧读取与比较（`reuse_compare_ms`），释放张量引用只占约 0.01 ms。**

- 87 trial（12 预热+72 计分+3 drain）/59 PCP；3 个常驻组正常关闭；`paired_full_checks=24`、`timing_only_trials=28`。
- 回读覆盖：`batched` 每轮 `retained=56/checked=56/kv_checked=true`；`no_readback` `retained=56/checked=0/kv_checked=false`；`native` 0/0；`reuse_hit` 为 10240/12288。
- 检索：每对 `append 12/12`、`reuse 11/11`，`lost=gained=0`；`batched_vs_no_readback` 两长度 `output_mismatches=0`（省略回读不改变生成轨迹）。
- `batched→no_readback`：2048 复用 TTFT **−96.7 ms**、`reuse_check` −96.8（`reuse_compare` −96.8、`reuse_release` +0.009）、扣校验后 +0.18 ms；4096 复用 TTFT **−98.3 ms**、`reuse_check` −98.5（compare −98.5、release +0.012）、扣后 +0.21 ms。12/12 更快。
- `native→no_readback` 复用 TTFT：2048 −0.10 ms、4096 −0.35 ms，基本与原生持平。
- `native→no_readback` 三轮会话：2048 **+59.0 ms**、4096 **−66.4 ms**（PCP 更快）；`post_prime_ms` +23.9 / −125.5 ms。
- `native→no_readback` 首轮：`warm_ms` +31.0 / +58.3 ms（前缀广播 +110.9 / +116.2，摘要 −92.6 / −70.6，其他 +12 ms 量级）；`prime_to_last` +35.3 / +59.1 ms。
- `native→no_readback` 续写：2048 停顿 +9.6、TTFT +7.7、TPOT +0.31；4096 停顿 −19.7、TTFT −19.5、TPOT −1.01。
- 离线 `g512_verify.py` 与 summary **逐字节一致**：328,556 B，sha256 `e6664fe0…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g512 --out pcp-g512.zip`，`REVISION=566aaef03…` |
| 单元测试 | **501 tests 全部通过（488.9 s）** |
| dry-run | `G512 seed=19886 trials=87 rules=2048:2,4096:4`，`check=native/batched/no_readback` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 空闲 |
| 状态 | `G512_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 输入、卡组、算子、采样同 G5.11：D5/D6 发起 2048 双卡，D7/D4 轮流发起 4096 四卡；8 条背景流各 128 token。
- 三臂：`native`（原生整批 + 原生缓存命中检查）、`batched`（常驻 PCP + n6144，第三轮前回读 28 层全部新增 K/V，设备比较后一次取回 56 个结果）、`no_readback`（同 batched，仅省略新增 KV 读回与数值比较，按同一时机释放张量引用）。
- 两条 PCP 每轮独立重传并核对 8192 token 历史 KV；KV 写入、页表/槽位检查、缓存命中、采样、检索验证都保留。关闭组的三轮仍执行全量检查。

## 3. 省略回读的效果

中位差为"右−左"，单位 ms，负数表示右侧更快。

### 3.1 `batched → no_readback`

| 长度 | 复用 TTFT | `reuse_check` | `reuse_compare` | `reuse_release` | TTFT−check | 会话 | post_prime |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | **−96.7** | −96.8 | −96.8 | +0.009 | +0.18 | −95.2 | −142.2 |
| 4096 | **−98.3** | −98.5 | −98.5 | +0.012 | +0.21 | −165.4 | −124.3 |

- 12/12 组更快；节省全部来自 `reuse_compare_ms`，释放引用的成本可忽略（~0.01 ms）。
- 结合 G5.11（批量比较相对逐项只省 4.4–5.0 ms），可确认这约 98 ms 是设备侧读取全部新增 K/V 并比较的固有成本，而不是主机同步或张量释放。

### 3.2 `native → no_readback`

| 长度 | 复用 TTFT | 会话 | post_prime | prime_to_last | warm | 续写 TTFT | 背景停顿 | 背景 TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | **−0.10** | +59.0 | +23.9 | +35.3 | +31.0 | +7.7 | +9.6 | +0.31 |
| 4096 | **−0.35** | **−66.4** | **−125.5** | +59.1 | +58.3 | **−19.5** | **−19.7** | **−1.01** |

- 复用首 token 与原生持平（±0.4 ms），说明 G5.9–G5.11 中约 100 ms 的复用额外等待完全由调试回读造成。
- 4096 会话比原生快 66.4 ms：`between_turns` −127.6（四卡混步更快 + 背景 TPOT −1.01），抵消首轮前缀 +59.1 与复用 −0.4 后仍净收益。
- 2048 会话仍 +59.0 ms：`between_turns` +43.7，叠加首轮前缀 +31.0；双卡前向本身仍慢（停歇 +9.6、TTFT +7.7）。

## 4. 首轮前缀准备分解

`native → no_readback` 的 `warm_ms` 组成（中位差，ms）：

| 长度 | `warm` | `prefix_broadcast` | `prefix_hash` | `prefix_gather` | `prefix_ack` | `prefix_other` | `setup` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | +31.0 | **+110.9** | **−92.6** | +0.44 | +0.43 | +11.3 | +0.03 |
| 4096 | +58.3 | **+116.2** | **−70.6** | +0.51 | +1.29 | +12.0 | +0.03 |

- PCP 的首轮开销主要是组内前缀广播（~111–116 ms）与约 12 ms 的其他等待；`prefix_hash` 反而比原生少 70–93 ms（原生把约 896 MiB 历史 KV 拷到主机算摘要，PCP 的摘要落在分片/重叠路径上），因此净前缀差只有 +31/+58 ms。
- `batched` 与 `no_readback` 的前缀各段差异均 ≤0.5 ms，`warm` +1.0/−0.7 ms：两者只在第三轮校验不同，符合设计。

## 5. 精度与状态

- `batched_vs_no_readback` 两长度完整输出 `output_mismatches=0`：省略回读不影响目标续写、复用与背景流轨迹。
- 相对原生：2048 有 8/12 组输出不同（多为背景流；D6/2048 iter1 续写、D5 iter3 复用同前），4096 全同。
- `review_reasons=["different_inputs"]`：仍来自 D6/2048 iter1 续写输出不同导致复用输入不同；无丢分、无校验失败。
- 回读覆盖正确：完整检查仅 `batched` 为 56，`no_readback` 明确记录 `kv_checked=false`，不能用于证明新增 KV 逐元素一致。

## 6. 判读

1. **调试回读就是复用等待的全部来源**：省略后复用 TTFT 与原生持平，会话在 4096 反超原生 66 ms；该步骤只服务验证，生产可去掉或异步化。
2. **回读成本在读取/比较，不在同步或释放**：compare ≈ −98 ms、release ≈ 0.01 ms；G5.11 的批量化只省 5 ms，说明瓶颈是 224/448 MiB K/V 的设备侧读取与比较。
3. **首轮前缀是 PCP 的主要固定成本**：广播 ~111–116 ms，被摘要节省部分抵消；2048 会话仍慢主要由此与双卡前向造成。
4. **4096 四卡已具备端到端优势**：续写停顿/ TTFT 低于原生、背景 TPOT −1.0 ms、整段会话净快 66 ms（在有诊断成本的口径下）。
5. **状态**：REVIEW 仅输入不可比，不是功能或性能失败；生产判断应看配对数据而非状态。
6. **限制**：单机同步时钟、12 组/长度；`no_readback` 不验证 KV 逐元素一致；未覆盖 8 卡、AscendC、抢占；任务为合成检索。

## 7. 产物

- `pcp-live-g512-run1-summary.json`（328,556 B，sha256 `e6664fe0…`）
- 远端：`/workspace/m0/pcp-results/g512-run1/`（`summary.json`、`plan.json`、逐 trial 目录、各 D 服务日志）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g512/pcp-g512` 与 `566aaef03…` 一致，未打本地补丁
