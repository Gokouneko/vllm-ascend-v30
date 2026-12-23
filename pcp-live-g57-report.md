# G5.7 输出投影与 gate_up 差异定位

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `8c1ea7119`，`examples/disaggregated_prefill_v1/pcp_live_g1/G57.md`
环境：P=NPU8、D=NPU7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g57-run1`；本地摘要 `pcp-live-g57-run1-summary.json`（188,828 B）

## 0. 结论

**`G57_REVIEW`（预期）：原生整批回放稳定。`o_proj` 在 4096 输入下 Triton 逐位复现原生（含分段），但 2048 输入下不行；`gate_up_proj` 两种长度都不行。输出通道切分（1024/2048/4096/6144）与显式 split-K 都不能复现原生，显式 FP32 部分和反而离原生更远。用 FP64 高精度参考复算后，原生与 Triton 在分歧位置各对一半、`both=0`——这是 BF16 舍入并列级别的差异，不存在谁系统性更接近参考。**

- 2 trial（source 7/4096、source 5/2048），`pcp_trials=0`（单卡回放，无跨卡通信）；默认 P8+D7，`split_k=True`。
- `native_replay_exact=true`；原算子整批重放 `native_vs_full=0` 全部通过；`original` 与连续 ND 权重＋`F.linear` 的 `nd` 在所有格子逐位相同。
- `matching_operators`：D7/4096 `out=[triton]`、`gate=[]`；D5/2048 `out=[]`、`gate=[]`；顶层交集 `out=[]`、`gate=[]`。
- Triton 全部 `full_vs_split=0`、`split_vs_repeat=0`：批量不变性再次成立；原算子 `out/gate` 分片敏感（`native_vs_split` 716–6983 个 BF16 位差异）。
- `out`：D7 两层 Triton 与原生逐位相同（nf=0）；D5 两层不同（758/746，max_abs ≤ 0.0039063）。
- `gate`：两输入两层 Triton 均不同（4484/2919、3801/2691，max_abs ≤ 0.03125）。
- 输出通道切分：`n6144` 与默认 `triton` 逐位相同；`n1024/2048/4096` 的 `full_vs_split>0`（自身都不批量不变），不能作为修复。splitk2/4 虽 `full_vs_split=0`，但与原生更远（gate D7 L0 7327/7348 vs triton 4484）。
- 行位移 1024：D7 的 `gate` 原算子改变 6734（L0）/4405（L1），Triton 为 0；`out` 与原算子 D5 gate 为 0。旧 `gate` 对行位置敏感，Triton 不敏感。
- FP64 参考（分歧位置全量）：`gate` native_only≈triton_only（如 2131/2131），`both=0`，`neither` 少量；`out` D5 同样对半（341/384 等）。没有一方系统性更接近高精度结果。
- 离线 `g57_verify.py` 与 summary **逐字节一致**：188,828 B，sha256 `5080acd6…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g57 --out pcp-g57.zip`，`REVISION=8c1ea7119…` |
| 单元测试 | **434 tests 全部通过（436.8 s）** |
| dry-run | `G57 seed=19886 trials=2 rules=2048:1,4096:1`，`single-decoder replay out,gate split_k=True` |
| 设备 | P=NPU8，D=NPU7；卡7、卡4（chip 8）均空闲 |
| 算子预检 | 通过（out/gate × 各形状 × original/triton/nd/n*/splitk*，`G5.7 preflight passed`） |
| 状态 | `G57_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 同一张 D 分别执行 source 7 的 4096 续写（seed 19893，width 4）与 source 5 的 2048 续写（seed 19891，width 2），各带 8 条背景解码。
- 原生前向结束后，只把第 0、1 层的 `o_proj` 与 `gate_up_proj` 的真实输入按以下候选重算，结果仅供比较，不进入模型、不改 KV/采样：
  - `original`、`triton`：原投影与 G5.5 的 Triton 线性算子；
  - `nd`：连续 ND 权重 + `F.linear`，作为输出通道切分基准；
  - `n1024/2048/4096/6144`：按输出通道分块（gate 全测，out 只测 n1024）；
  - `splitk2/splitk4`：2048 维点积分 2/4 段，保留 FP32 部分和，按序相加后转 BF16。
- 4104 行按 1032+1024+1024+1024、2056 行按 1032+1024 分段，无整矩阵补行。
- 额外控制：`full_vs_unshifted`（整批行循环位移 1024 后还原）、`reference`（对分歧位置在 CPU 用 FP64 点积并 RNE 到 BF16）、`native_vs_triton_bins`（256×512 空间分布）。

## 3. 结果

`different` 为 BF16 位模式差异个数；`nf/ns/fs/sr` 分别为 `native_vs_full / native_vs_split / full_vs_split / split_vs_repeat`。

### 3.1 o_proj

| case / 层 | `triton` nf | `original` ns | `nd` ns | `n1024` nf/fs | `splitk2` nf/fs | `splitk4` nf/fs | max_abs（triton） | 参考 native_only / triton_only / neither |
|---|---:|---:|---:|---|---|---|---:|---|
| D7 L0 | **0** | 965 | 965 | 1557/1614 | 1273/0 | 1513/0 | 0 | 0 / 0 / 0 |
| D7 L1 | **0** | 932 | 932 | 1529/1548 | 1169/0 | 1449/0 | 0 | 0 / 0 / 0 |
| D5 L0 | **758** | 769 | 769 | 756/798 | 807/0 | 775/0 | 0.0039063 | 341 / 384 / 33 |
| D5 L1 | **746** | 716 | 716 | 751/760 | 752/0 | 730/0 | 0.0019531 | 353 / 357 / 36 |

- 原算子与 `nd` 恒等（nf=0，两组输入全部一致），分片后改变 716–965 个。
- Triton 在 D7 逐位复现原生，D5 不行；行位移对 out 的 original/triton 都是 0。
- D5 分歧位置里 native_only≈triton_only、`both=0`、`neither` 33/36，双方各对一半。

### 3.2 gate_up_proj

| case / 层 | `triton` nf | `original` ns | 参考 checked | native_only / triton_only / both / neither | max_abs（triton） |
|---|---:|---:|---:|---|---:|
| D7 L0 | 4484 | 6983 | 4484 | 2131 / 2131 / 0 / 222 | 0.0078125 |
| D7 L1 | 2919 | 4910 | 2919 | 1329 / 1439 / 0 / 151 | 0.03125 |
| D5 L0 | 3801 | 3602 | 3801 | 1789 / 1828 / 0 / 184 | 0.015625 |
| D5 L1 | 2691 | 2636 | 2691 | 1281 / 1282 / 0 / 128 | 0.03125 |

- Triton 两层两输入都与原生不同，`full_vs_split=0`（批量不变），说明差异来自整批数值路径而非分片。
- 参考 `both=0`：没有任何分歧位置两边都对；native_only 与 triton_only 几乎相等，且都远大于 `neither`。即两边各对一半，不存在"Triton 更准"或"原生更准"。

### 3.3 行位移与通道切分

| 项目 | D7 4096 | D5 2048 |
|---|---|---|
| `gate` 行位移 1024：original / triton（不同数，L0/L1） | **6734、4405 / 0、0** | 0、0 / 0、0 |
| `out` 行位移：original / triton | 0 / 0 | 0 / 0 |
| `gate` 相等分组 | `original==nd`，`triton==n6144`，其余各不同 | 同左 |
| `out` 相等分组 | `original==nd`，`triton/n1024/splitk2/splitk4` 各不同 | 同左 |

- 旧 `gate` 在 4096 输入下对整批行位置敏感（移位 1024 即改变约 4–7 千个元素），在 2048 输入下为 0；Triton 两种输入都恒为 0。这是"旧算子批/位置敏感、新算子不敏感"的直接证据。
- 输出通道切分：`gate` 的 `n6144` 与默认 `triton` 逐位相同（默认 N 分块即 6144）；`n1024/2048/4096` 的 `full_vs_split>0`，自身都不批量不变。`out` 的 `n1024` 同样 `fs>0`。
- splitk2/4 保持 `full_vs_split=0`，但 `gate` 与原生差异大于默认 Triton（如 D7 L0 7327/7348 vs 4484）：显式 FP32 部分和并未更接近原生。`out` D7 的 splitk 也引入 1169–1513 个差异，而默认 Triton 为 0。

## 4. 离线复核

```bash
cd /vllm-workspace/g57/pcp-g57
python3 -B g57_verify.py /workspace/m0/pcp-results/g57-run1 > /tmp/g57-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW，预期） |
| 输出大小 | 188,828 B |
| sha256 | `5080acd6afcea0e1fe1af4a58280b076002968a5783ea89c58863432133dfc35` |
| 与 `summary.json` | **逐字节完全一致** |

## 5. 判读

1. **差异不是权重格式或行序造成的**：`original==nd` 恒等，排除 ND/连续权重转换；行位移 1024 只影响旧 `gate`，不影响 Triton，排除"Triton 对行位置敏感"。
2. **也不是 K 分块或输出通道切分**：split-K 显式保留 FP32 部分和仍不复现原生，且离原生更远；通道切分（除 n6144 等于默认）会破坏自身批量不变性。默认 Triton 的 N 分块即 6144。
3. **是 BF16 舍入并列级别的差异**：FP64 参考下 native 与 Triton 各对一半、`both=0` 且 `neither` 很少，最大绝对差 ≤ 0.0625。新旧两条路径都合理，只是在分歧位置舍入了不同的 BF16 邻居。
4. **可用的局部结论**：`o_proj` 的 Triton 在 4096 输入下可逐位替代原生，2048 不行；`gate_up_proj` 目前没有可复现原生的实现，包括所有已测 N 切分与 split-K。若以"逐位兼容旧原生"为验收，需要单独校正 gate_up（及 2048 下的 o_proj）的舍入路径，而不是继续切分。
5. **若改用高精度参考作为验收**：双方对参考的命中率相当，Triton 不劣于原生；这支持"换基线"的方向，但需要定义可重复的高精度验收标准。
6. **覆盖有限**：仅第 0、1 层、两组输入、单 D；未覆盖 28 层组合、多卡、AscendC、关闭探针后的 TPOT。本轮只作数值定位。

## 6. 产物

- `pcp-live-g57-run1-summary.json`（188,828 B，sha256 `5080acd6…`）
- 远端：`/workspace/m0/pcp-results/g57-run1/`（`summary.json`、`plan.json`、`d7.log`、`linear_preflight.log`、逐 trial 目录）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g57/pcp-g57` 与 `8c1ea7119…` 一致，未打本地补丁
