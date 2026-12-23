# G5.9 固定 PCP 组的检索正确率与解码停顿

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `5b2e32a52`，`examples/disaggregated_prefill_v1/pcp_live_g1/G59.md`
环境：P=NPU8、D=NPU4/5/6/7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g59-run1`；`pcp-live-g59-run1-summary.json`（143,946 B），G5.8 复核 `pcp-live-g58-run1-review.json`（19,303 B）

## 0. 结论

**`G59_REVIEW`（预期，未触发正确率失败）：五条路径（原生整批、旧分片、新算子整批、Triton PCP、n6144 PCP）在两种长度上各 10 个续写题与 10 个复用题全部答对，每对比较 `lost=0`、`gained=0`。REVIEW 只来自"完整生成序列有变化"和 2 个复用题输入不可比，不是检索失败。时延上，新旧 PCP 的主要代价都是混步阻塞背景流（最大停顿 +90～135 ms、续写 TTFT +90～135 ms），而单独换算子的代价很小（+3～5 ms）；4096 下分片反而把混步前向从约 124 ms 降到约 99 ms。**

- 120 trial（20 预热 + 100 计分），72 次真实 PCP；`by_length` 各 10 case，5 臂。
- 正确率：2048/4096 两长度，`native/split/native_triton/triton/n6144` 的 append 与 reuse 各 **10/10**；8 对比较 `both_correct` 全中，`lost=gained=0`。
- `review_reasons=["candidate_trajectory_changed","reuse_not_comparable"]`：2048 有 7/10、4096 有 2/10 的 case 出现某条完整序列变化（多数是背景流）；D6/2048 iter1 与 D4/4096 iter5 的五条路径均 `reuse_leaked=true`（续写 32 token 中已提前输出第二题取件码）且复用输入不同，按规则排除该复用题（reuse n=9）。
- 相对原生（中位数）：背景 TPOT +0.9～1.7 ms；混步窗口背景最长停顿 +90～135 ms；续写 TTFT +89～135 ms；`mixed_ms` 2048 升 7～12 ms、4096 **降 24～25 ms**。
- 单独换算子（`native→native_triton`）：TPOT +0.3～0.4 ms、停顿 +3.6～4.5 ms、TTFT +3.3～4.9 ms，远小于分片本身。
- `triton` vs `n6144`：各项中位差 |Δ|≤7 ms，基本等价。
- G5.8 离线复核：`summary_verified=true`，`G58_CANDIDATE`；28 对/224 观测中可对齐 124 个全部相等、0 个不同，D4 有 2 个位置变化，100 个仍因歧义无法对齐。
- 离线 `g59_verify.py` 与 summary **逐字节一致**：143,946 B，sha256 `7ffec921…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g59 --out pcp-g59.zip`，`REVISION=5b2e32a52…` |
| 单元测试 | **463 tests 全部通过（460.8 s）** |
| 环境 | `tokenizers 0.23.3`，`tokenizer.json` 存在 |
| dry-run | `G59 seed=19886 trials=120 rules=2048:2,4096:4`，`PCP2 ((4,5),(6,7))`、`PCP4 ((4,5,6,7),)` |
| 设备 | P=NPU8，D=NPU4–7；卡4–7 空闲 |
| 预检 | 24 组检索输入与各算子形状通过（`G5.8 preflight passed`） |
| 状态 | `G59_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 预热前缀 8161 输入 token + 32 输出 token；正文追加 2047 或 4095 个 token，实际调度 2048/4096，每片 1024 行，关键记录从所在分片第 512 行起。
- 追加日志里两件包裹的六位取件码分处不同分片：续写先问第一件，复用新增 KV 后问第二件；每轮生成 32 token，按结束标记前第一个完整数字串严格评分；8 条背景流各生成 128 token。
- 每个发起卡（D7、D4 四卡；D5、D6 双卡）先预热一组，再轮换执行 5 组输入、每组 5 条路径。20 轮预热只校验运行，100 轮计分计时；每长度 10 组配对输入。
- 路径：`native`（旧原生整批）、`split`（旧算子 PCP）、`native_triton`（新算子整批）、`triton`（Triton QKV/o_proj/gate_up 的 PCP）、`n6144`（gate_up 两次 6144 通道原生线性）。均保留原生 down、无补行；发起卡采样与后续解码。
- 关闭 G5.8 的第 0 层张量探针与整批 KV/logits 落盘，以测真实时延。

## 3. 检索正确率

| 长度 | 路径 | append 答对 | reuse 答对 |
|---|---|---:|---:|
| 2048 | native / split / native_triton / triton / n6144 | 10/10 | 10/10 |
| 4096 | native / split / native_triton / triton / n6144 | 10/10 | 10/10 |

- 8 对比较（`native_vs_split`、`native_vs_native_triton`、`native_vs_triton`、`native_vs_n6144`、`native_triton_vs_triton`、`triton_vs_n6144`、`split_vs_triton`、`split_vs_n6144`）两种长度均 `both_correct` 满、`lost=0`、`gained=0`。
- 复用每对 `n=9`、`excluded=1`：D6/2048 iter1 与 D4/4096 iter5 的五条路径均 `reuse_leaked=true`，续写 32 token 中已出现第二题取件码，且部分路径复用输入不同，按规则排除该复用题。
- 序列变化（非评分）分布：2048 有 7/10 case、4096 有 2/10 case 出现变化，多数在背景流；目标续写/复用也偶有首差（如 case3 append pos23、reuse pos8；case18 append pos28、reuse pos13），但取件码仍答对。

## 4. G5.8 离线复核

```bash
cd /vllm-workspace/g59/pcp-g59
bash run_g58-review.sh /workspace/m0/pcp-results/g58-run1 pcp-live-g58-run1-review.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| `summary_verified` | `true` |
| `status` | `G58_CANDIDATE` |
| 输出大小 | 19,303 B |
| sha256 | `1fdcf9cf363141ff8f9c61800090fb31bfa5af993840c49ad251c40b1c19880e` |

| 统计 | 值 |
|---|---:|
| 比较对数 / 观测数 | 28 / 224 |
| 可对齐且相等 | **124** |
| 可对齐但不同 | **0** |
| 位置变化（D4 流1） | 2 |
| 历史变化 | 0 |
| 歧义 logits / 仍无法对齐 | 98 / 100 |
| 复核后新恢复的相等/不同 | 0 / 0 |

- 在相同历史、相同位置下，所有可行槽位指向同一份分数时才计入相等；结果没有任何一对在可对齐时出现分数不同，与 G5.8 结论一致。
- 100 个观测仍因槽位/分数歧义无法唯一对齐，不能据此断言其内部 logits 相等；但全部背景流输出序列均可检查。
- `decode_rows_equal_unordered=26/28`：忽略物理槽位顺序后整批观测相等；D4 的 2 对因流 1 混步位置改变未计入。

## 5. 时延

中位差为"右−左"，负数表示右侧更快；仅配对相同前缀、相同续写输入且两侧可测的样本，不按正误筛选。

### 5.1 2048（n=10）

| 比较 | 背景 TPOT | 背景最长停顿 | 续写 TTFT | `mixed_ms` |
|---|---:|---:|---:|---:|
| native → split | +1.38 ms | +126.5 ms | +119.0 ms | +7.1 ms |
| native → triton | +1.71 ms | +135.3 ms | +134.9 ms | +11.8 ms |
| native → n6144 | +1.66 ms | +125.1 ms | +120.1 ms | +8.2 ms |
| native → native_triton | +0.36 ms | +4.5 ms | +4.9 ms | +3.4 ms |
| triton → n6144 | −0.66 ms | −0.9 ms | +0.2 ms | −4.2 ms |

- 背景最长停顿绝对值：原生 76 ms → 分片约 200–211 ms。
- 分片代价主要是混步期间背景解码被阻塞；单独换算子只占几毫秒。

### 5.2 4096（n=10）

| 比较 | 背景 TPOT | 背景最长停顿 | 续写 TTFT | `mixed_ms` |
|---|---:|---:|---:|---:|
| native → split | +0.59 ms | +95.4 ms | +93.2 ms | **−25.3 ms** |
| native → triton | +0.88 ms | +90.4 ms | +92.5 ms | **−23.7 ms** |
| native → n6144 | +0.60 ms | +90.7 ms | +89.2 ms | **−25.2 ms** |
| native → native_triton | +0.27 ms | +3.6 ms | +3.3 ms | +3.4 ms |
| triton → n6144 | −0.31 ms | −6.0 ms | −7.2 ms | −0.6 ms |

- 背景最长停顿绝对值：原生 140 ms → 分片约 230–235 ms。
- 四卡分片把混步前向从约 124 ms 降到约 99 ms（`mixed_ms −24～−25 ms`），但仍给背景流带来约 90 ms 的停顿与续写 TTFT。
- `triton` 与 `n6144` 在两种长度上差异均在 ±7 ms 内，可视为等价。

## 6. 判读

1. **检索正确率不受分片或换算子影响**：五条路径 200 个计分题全对，8 对比较 `lost=gained=0`；这是 G5.9 相对 G5.8 随机输入的关键增量——已知答案下，新 PCP 与旧原生同样能把不同分片里的记录取回。
2. **状态 REVIEW 来自轨迹而非正确率**：`candidate_trajectory_changed` 是完整序列有变化（多为背景流）；`reuse_not_comparable` 来自 2 个复用题，五条路径均提前输出了第二题取件码（`reuse_leaked=true`）且输入不同；两者都未造成计分答错。
3. **性能代价结构**：新旧 PCP 都有约 +90～135 ms 的背景最长停顿与续写 TTFT，这是混步分片阻塞解码的结构性开销；单独把投影换成 Triton 仅 +3～5 ms、TPOT +0.3～0.4 ms，说明算子本身不是主因。
4. **4096 的 `mixed_ms` 反而下降**：四卡分片缩短混步前向约 24 ms，但用户可见的续写 TTFT 仍增加约 90 ms，二者不矛盾——前向变快，背景流在同一窗口被整段阻塞。
5. **两套 gate 选择几乎等价**：`triton` 与 `n6144` 正确率相同、时延差在 ±7 ms 内，可任选其一；本轮未扫描动态开启阈值。
6. **限制**：常驻服务带唤醒/建组/校验/清理开销，服务级时延不等同线上稳态吞吐；未覆盖 8 卡、AscendC、抢占；任务质量为小样本取件码检索，非通用精度。

## 7. 产物

- `pcp-live-g59-run1-summary.json`（143,946 B，sha256 `7ffec921…`）
- `pcp-live-g58-run1-review.json`（19,303 B，sha256 `1fdcf9cf…`）
- 远端：`/workspace/m0/pcp-results/g59-run1/`（`summary.json`、逐 trial 目录、各 D 服务日志、`linear_preflight.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g59/pcp-g59` 与 `5b2e32a52…` 一致，未打本地补丁
