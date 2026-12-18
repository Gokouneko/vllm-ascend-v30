# 原生 Prefiller 的 PCP 精度对照

先跑 [run_native.sh](run_native.sh)，把 `$OUT/summary.json` 发回来。该实验使用离线 vLLM 的原生 Prefill 路径。一次运行依次加载两个引擎，先单卡 PCP=1，再双卡 PCP=2。每个请求只采样第一个 token，不执行后续 Decode。无需启动 P/D 服务、代理、Mooncake 或 G4C。

## 运行

联网 PC 在 fork 根目录打包。已有 `pcp-native.zip` 可以跳过。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --native
```

实验机沿用之前的 vLLM、vLLM Ascend、torch-npu 和 HCCL 环境。安装版本需支持 Qwen3 GQA 原生 PCP、worker 扩展及当前分支的分片元数据。准备同机两张能互通的空闲 NPU，结果盘预留至少 6 GiB。模型使用原来的未量化 BF16 Qwen3-1.7B。离线包只提供实验脚本，推理引擎使用实验机的安装版本。

```bash
unzip pcp-native.zip
cd pcp-native
cat REVISION
export MODEL="${MODEL:-/models/Qwen3-1.7B}"
export P_DEVICE=8 D_DEVICE=9
export OUT=/workspace/m0/pcp-results/native-$(date +%Y%m%d-%H%M%S)
bash run_native.sh --dry-run
bash run_native.sh
```

`P_DEVICE` 和 `D_DEVICE` 沿用前面实验的卡号变量，仅用于指定两张卡，按编号递增填写。双卡时两张卡都做 Prefill。预演会打印两组参数，不加载模型。正式运行应使用新目录，默认每个引擎限时 1800 秒，可用 `--timeout 3600` 调整。启动过程可看 `$OUT/pcp1.log` 和 `$OUT/pcp2.log`。

## 对照设计

- [native_plan.py](native_plan.py) 固定 TP、DCP、DP、PP 都为 1，BF16、eager、同步调度、禁用前缀缓存。两组都允许 Chunked Prefill，预算 8192 大于所有输入，逐个请求执行。每条输入必须一次完整 Prefill，出现额外前向或跨步会停止。
- 长度分别为 2048、3072、4096。每种长度固定一条合成 token 序列，每组按相同顺序执行两轮，共 12 个请求。各自重复用来检查相同配置的波动。跨组只对比相同长度、相同输入和相同轮次。
- [native_worker.py](native_worker.py) 通过 worker 扩展观测实际 PCP 组、每层 QKV 行数、原生 Attention 分片标记、位置、输入 token 和写入槽位。以 4096 为例，PCP=2 时 rank 0 处理首尾各 1024 个位置，rank 1 处理中间 2048 个位置。校验不通过时不会退回单卡模拟。
- 采集第 0 层 QKV、输出投影和 MLP 的输入输出，按实际全局位置重排。28 层 K/V 从写入后的缓存按全局页表读取。DCP=1 时两卡都保留完整 K/V，核对副本哈希，只保存一份完整缓存。另比较采样前最后一行隐藏状态、完整首步 logits 和贪心首 token。
- 保留原生 PCP 对 Embedding、LM Head 和 Attention 的默认执行策略。记录各组的 LM Head 模式与 Attention 状态。原生路径还可能改变计算方式，不能仅凭端到端差异断定由矩阵行数造成。该实验只衡量这些输入上的数值表现，无法给出模型质量或 TPOT 结论。

## 结果

| 状态 | 含义 | 处理 |
| --- | --- | --- |
| `NATIVE_MATCH` | 两次重复稳定，各观测点逐位一致，首 token 一致 | 发摘要 |
| `NATIVE_DIFF` | 两组各自稳定，跨组有差异 | 发摘要，重点看首个差异、logits 与首 token |
| `NATIVE_REVIEW` | 同配置重复变化、双卡副本有差异、采样与最大值不符等 | 退出码 1，先发摘要，无需重跑 |
| `NATIVE_FAIL` | 引擎异常、缺少证据、出现非有限数或分片校验失败 | 发摘要和出错日志末尾。启动前报错时发终端信息 |

先看 `cases[].issues`，再看 `comparisons` 中的 `pcp1_repeat`、`pcp2_repeat` 和 `pcp1_vs_2_a`、`pcp1_vs_2_b`。最后两项分别是两轮的 PCP=1 对 PCP=2。每项给出首个有差异的观测点、两边实际 token、不同的 K/V 张量个数及相对 L2 差异最大的 K/V 张量。首个观测点只代表捕获范围内的先后。

`different_values` 统计逐位不同的元素，`different_numeric` 排除正负零差异。`relative_l2` 为差值 L2 范数除以对照张量 L2 范数，乘 100 后为百分数。对照全零而差值非零时返回 `null`。logits 另列两边的 top-1 和第一、第二名之间的差距。

保留完整输出目录。需要逐层数据时可用 NumPy 在实验机复核，无需使用 NPU。

```bash
python3 native_verify.py "$OUT" --full > "$OUT/full.json"
```

[混步 G4C](G4C.md) 另有热前缀和背景 Decode。两项实验的输入上下文、分片策略和执行路径不同，原生偏差可作为参考，不能直接当作混步精度的验收阈值。
