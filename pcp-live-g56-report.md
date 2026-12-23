# G5.6 无补行投影回放与 G5.5 复核

日期：2026-12-23
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `fc64d7a26`，`examples/disaggregated_prefill_v1/pcp_live_g1/G56.md`
环境：P=NPU8、D=NPU7，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，NPU Triton
结果：`/workspace/m0/pcp-results/g56-run1`；本地摘要 `pcp-live-g56-run1-summary.json`（183,154 B），G5.5 复核 `pcp-live-g55-triton-run1-review.json`（59,439 B）

## 0. 结论

**`G56_REVIEW`（预期）：原生整批回放稳定（`native_replay_exact=true`）。四种投影里，`qkv` 与 `down` 都能找到逐位复现旧原生的实现，`out` 和 `gate` 没有。新 Triton 算子本身完全批量不变，但 `gate` 在整批下就与旧原生不同，`out` 在 D5 输入下不同——这就是 G5.5 剩余 54 个 KV 张量差异的最直接来源。**

- 2 trial（source 7/4096、source 5/2048），`pcp_trials=0`（单 D 内分段回放，无跨卡通信）。
- `native_replay_exact=true`：旧原生的整批回放与现场输出逐位一致，快照输入可信。
- `matching_operators`：`qkv=[triton,k64,k128,k256]`、`down=[original,triton,k64,k128,k256]`、`out=[]`、`gate=[]`。
- 新算子（`triton/k64/k128/k256`）四项、两层、两输入的 `full_vs_split` 与 `split_vs_repeat` 全部为 0：批量不变性成立，且与 K 方向分块（64/128/256）无关。
- 旧算子的 `qkv/out/gate` 在分片重算下改变（如 D7 L0 qkv 1491 个、out 965 个、gate 6983 个 BF16 位差异）；`down` 在旧算子下也不随分片改变。
- `gate`：新算子在整批下即与原生不同（D7 L0 4484、L1 2919；D5 L0 3801、L1 2691），最大绝对差 ≤ 0.03125。
- `out`：D7 两种输入与原生逐位相同；D5 在整批下已有 758（L0）/746（L1）个位差异，最大绝对差 ≤ 0.0039063。
- `qkv`：新算子在整批与分片下都与原生逐位相同（nf=ns=0），只旧算子随分片改变。
- 离线 `g56_verify.py` 与 summary **逐字节一致**：183,154 B，sha256 `c5cefba7…`。
- G5.5 离线复核：`summary_verified=true`，`status=G55_CANDIDATE`；`qkv_out_gate_vs_candidate` 两组 input 均 `exact=true`、`changed_kv_tensors=0`——省去 `down` 替换对结果**逐位无影响**。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g56 --out pcp-g56.zip`，`REVISION=fc64d7a263…` |
| 单元测试 | **421 tests 全部通过（436.5 s）** |
| dry-run | `G56 seed=19886 trials=2 rules=2048:1,4096:1`，`PCP1 ((7,),)`，`single-decoder replay K=[64,128,256]` |
| 设备 | P=NPU8，D=NPU7；`npu-smi` 卡7、卡4（chip 8）均空闲 |
| 算子预检 | 通过：qkv/out/gate/down × 1024/1032/2056/4104 行 ×（Triton + k64/k128/k256） |
| 状态 | `G56_REVIEW`（退出码 1，预期） |

## 2. 实验设计

- 同一张 D 分别执行 source 7 的 4096 续写（seed 19893，replay_width 4）和 source 5 的 2048 续写（seed 19891，replay_width 2），各带 8 条背景解码。
- 原生前向结束后移除探针，把第 0、1 层的真实投影输入分别按 `original / triton / k64 / k128 / k256` 回放，使用对应层原权重；回放不进入模型，不改 KV 与采样。
- 4104 行按 1032+1024+1024+1024、2056 行按 1032+1024 分段重算，每段从第 0 行开始，无整矩阵补行。
- 每组比较给出四种差值：`native_vs_full`（原生现场 vs 整批回放）、`native_vs_split`（原生 vs 分段回放）、`full_vs_split`、`split_vs_repeat`。

## 3. 回放结果

`different` 为 BF16 位模式差异个数（每层每投影）。`triton/k64/k128/k256` 四者在所有格子数值相同，下表只列 `triton`。

### 3.1 source 7 / 4096（replay_width 4）

| 层 | 投影 | `original` native_vs_split | `triton` native_vs_full | `triton` native_vs_split | `triton` full_vs_split | max_abs（native vs triton） |
|---|---|---:|---:|---:|---:|---:|
| 0 | qkv | 1491 | **0** | **0** | 0 | 0 |
| 0 | out | 965 | **0** | **0** | 0 | 0 |
| 0 | gate | 6983 | **4484** | 4484 | 0 | 0.0078125 |
| 0 | down | 0 | 0 | 0 | 0 | 0 |
| 1 | qkv | 1296 | **0** | **0** | 0 | 0 |
| 1 | out | 932 | **0** | **0** | 0 | 0 |
| 1 | gate | 4910 | **2919** | 2919 | 0 | 0.03125 |
| 1 | down | 0 | 0 | 0 | 0 | 0 |

### 3.2 source 5 / 2048（replay_width 2，focus slot0 @37）

| 层 | 投影 | `original` native_vs_split | `triton` native_vs_full | `triton` native_vs_split | `triton` full_vs_split | max_abs（native vs triton） |
|---|---|---:|---:|---:|---:|---:|
| 0 | qkv | 710 | **0** | **0** | 0 | 0 |
| 0 | out | 769 | **758** | 758 | 0 | 0.0039063 |
| 0 | gate | 3602 | **3801** | 3801 | 0 | 0.015625 |
| 0 | down | 0 | 0 | 0 | 0 | 0 |
| 1 | qkv | 682 | **0** | **0** | 0 | 0 |
| 1 | out | 716 | **746** | 746 | 0 | 0.0019531 |
| 1 | gate | 2636 | **2691** | 2691 | 0 | 0.03125 |
| 1 | down | 0 | 0 | 0 | 0 | 0 |

- `split_vs_repeat` 在所有格子均为 0：同实现两次分段回放逐位稳定。
- 新算子 `full_vs_split=0` 覆盖四项、两层、两输入：整批与分段结果完全一致，K 分块 64/128/256 之间也一致。
- 旧算子 `native_vs_split>0` 出现在 qkv/out/gate，`down` 恒为 0：旧路径的批敏感性只在 QKV、输出投影和 gate_up，`down` 不敏感。
- 新算子相对原生：`qkv` 恒 0（逐位复现），`down` 恒 0，`gate` 两输入两层均不同，`out` 仅 D5 不同。

## 4. G5.5 离线复核

```bash
bash run_g55-review.sh /workspace/m0/pcp-results/g55-triton-run1 pcp-live-g55-triton-run1-review.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| `summary_verified` | `true` |
| `status` | `G55_CANDIDATE` |
| `linear_backend` | `triton` |
| 输出大小 | 59,439 B |
| sha256 | `8eb30b7b7bdf5edde43e99676addb77027591e22e414b8a78c26e3065159e80c` |

两组 case 的关键比较：

| 比较（D7/4096，D5/2048） | `changed_kv_tensors` | K/V 逐位 | `same_outputs` | `exact` |
|---|---|---:|---|---|
| `qkv_out_gate_vs_candidate` | **0 / 0** | true / true | true / true | **true / true** |
| `native_vs_candidate` | 54 / 54 | false / false | false / false | false / false |
| `split_vs_candidate` | 56 / 56 | false / false | true / true | false / false |

- `qkv_out_gate`（替换 QKV、输出投影、gate_up，保留旧 `down`）与 `candidate`（四项全替换）在两组输入上 **K/V、logits、输出全部逐位相同**。`down` 的替换对数值没有任何影响，此前 G5.5 报告中"统计相同尚不能证明逐位相同"的疑问到此为**逐位相同**。
- 因此 candidate 相对旧原生的 54 个 KV 差异，完全由 QKV + 输出投影 + gate_up 三项替换造成，与 `down` 无关；再结合 G5.6，QKV 逐位复现原生、`down` 无影响，剩余差异只能落在 `out` 和 `gate`，其中 `gate` 是主因。
- `split_vs_candidate` 仍为 56 个 KV：旧算子分片相对新算子分片改变量比 candidate 相对原生（54）更多，但两者输出一致，符合 G5.5 的判定。

## 5. 离线复核 G5.6

```bash
cd /vllm-workspace/g56a/pcp-g56
python3 -B g56_verify.py /workspace/m0/pcp-results/g56-run1 > /tmp/g56-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 1（REVIEW，预期） |
| 输出大小 | 183,154 B |
| sha256 | `c5cefba7aad4dde6fbc7cc04f38036185590e063157084b42c7ec69c4cb1b0b7` |
| 与 `summary.json` | **逐字节完全一致** |

## 6. 判读

1. **批量不变性已被单卡回放直接证明**：新算子在四项、两层、两输入上的 `full_vs_split` 与 `split_vs_repeat` 全部为 0，与 K 分块 64/128/256 无关。旧算子的批敏感性集中在 qkv/out/gate，`down` 本来就不敏感。
2. **差异源收敛到 `gate_up`，其次是 `out`**：新 `qkv` 与原生逐位相同；新 `down` 无影响（G5.5 复核亦证明）；`gate` 在整批下就不同，`out` 只在 D5 输入下不同。固定 K 分块不能消除 `gate` 的差异，说明不是归约顺序或 K 分块问题，更像 `gate`（N=12288）的 N 方向分块或 epilogue 数值路径。
3. **G5.5 的 54 个 KV 差异不再神秘**：`down` 替换无影响，`qkv` 复现原生，剩余由 `gate`（恒不同）和 `out`（D5 不同）产生；这与 G5.5 中 `qkv`/`out_mlp`/`qkv_out_gate` 各臂的 54/56 计数格局吻合。
4. **原生快照可信**：`native_replay_exact=true`，旧算子整批回放 `native_vs_full=0`，排除输入快照或环境漂移。
5. **`G56_REVIEW` 的原因明确**：`out` 与 `gate` 没有任何实现能复现旧原生（`matching_operators` 为空）。要让新算子与旧原生逐位兼容，需要单独修正 `gate_up`（及 D5 下的 `out`）的数值路径，而不是继续调 K 分块。
6. **覆盖有限**：只测第 0、1 层，2 个输入，单 D；未覆盖全部 28 层、多卡组合、AscendC 后端、关闭探针后的 TPOT。本轮只作数值定位，不能外推性能或全链路结论。

## 7. 产物

- `pcp-live-g56-run1-summary.json`（183,154 B，sha256 `c5cefba7…`）
- `pcp-live-g55-triton-run1-review.json`（59,439 B，sha256 `8eb30b7b…`）
- 远端：`/workspace/m0/pcp-results/g56-run1/`（`summary.json`、`plan.json`、`d7.log`、`linear_preflight.log`、逐 trial 目录）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g56a/pcp-g56` 与 `fc64d7a263…` 一致，未打本地补丁
