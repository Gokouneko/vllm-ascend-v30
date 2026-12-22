# G5 四卡固定分组，四张 D 全部轮流发起（1P + 4D）

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `912634201`，`examples/disaggregated_prefill_v1/pcp_live_g1/G5.md`
环境：P=NPU8、D=NPU0/1/2/3，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g5-four-all-run1`；本地摘要 `pcp-live-g5-four-all-run1-summary.json`（12,024 B）

## 0. 结论

**`G5_PASS`：D0/D1/D2/D3 四张卡都能作为发起卡，2048 双卡与 4096 四卡续写均能回填完整 KV；20 次试验（8 次 PCP）的 8 个原生/分片配对全部输入、输出和预热前缀一致。**

- 20 trials / 8 PCP，`wake_match=prompt_then_engine_id`，4 个常驻解码进程。
- 2048 宽 2：`[0,1]` 与 `[2,3]` 固定组，owner 1032 行、helper `[1024]`、`hot_calls=58`、`kv_checked=true`、`reuse_hit=10240`。
- 4096 宽 4：`[0,1,2,3]`，顺序按发起卡轮转，owner 1032 行、helper `[1024,1024,1024]`、`hot_calls=114`、`kv_checked=true`、`reuse_hit=12288`。
- 3072 不在规则表内，四张卡都留在本机：`owner_rows=3080`、`reuse_hit=11264`、无组内通信。
- 8 个配对全部 `mismatches=[]`、`same_warm_prefix=true`。
- 离线 `g5_verify.py` 与 `summary.json` **逐字节一致**（12,024 B，sha256 `3a10f94e…`）。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 远端分支 | `git ls-remote` = `20dacdb15…`，与当前 HEAD 相同（无新提交） |
| 打包 | 复用 `/vllm-workspace/g5b/pcp-g5`，`REVISION=912634201…` |
| 单元测试 | 该包对应提交此前已通过 339 tests（本轮未重复跑） |
| 空闲检查 | NPU0–3、NPU8 均无运行进程，`ps` 无 `launch_g5`/`vllm serve` |
| dry-run | 20 trials，PCP2 `((0,1),(2,3))`、PCP4 `((0,1,2,3),)` |
| 参数 | `--devices 0,1,2,3 --rules 2048:2,4096:4 --lengths 2048,3072,4096`，`owners=all`，`P_DEVICE=8` |
| 状态 | `G5_PASS` |

> 与既有结果的关系：此前 G5 四卡只跑了发起卡 `--owners 3,0`（results commit `672b2ed8d`）；本轮补齐四张 owner 全部发起。G5.1（commit `20dacdb15`）已覆盖四 owner 的三种分片行数，本轮的 2048/4096 是其子集，3072 仍按 G5 原规则留在本地。

## 2. 执行结果

| idx | owner | suffix | mode | members | shard | owner_rows | helper_rows | hot_calls | kv_checked | reuse_hit |
|---:|---:|---:|---|---|---:|---:|---|---:|---|---:|
| 0 | 0 | 2048 | B1 | [0] | 2048 | 2056 | [] | 0 | false | 10240 |
| 1 | 0 | 2048 | C | [0, 1] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 2 | 0 | 3072 | B1 | [0] | 3072 | 3080 | [] | 0 | false | 11264 |
| 3 | 0 | 4096 | B1 | [0] | 4096 | 4104 | [] | 0 | false | 12288 |
| 4 | 0 | 4096 | C | [0, 1, 2, 3] | 1024 | 1032 | [1024, 1024, 1024] | 114 | true | 12288 |
| 5 | 1 | 2048 | B1 | [1] | 2048 | 2056 | [] | 0 | false | 10240 |
| 6 | 1 | 2048 | C | [0, 1] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 7 | 1 | 3072 | B1 | [1] | 3072 | 3080 | [] | 0 | false | 11264 |
| 8 | 1 | 4096 | B1 | [1] | 4096 | 4104 | [] | 0 | false | 12288 |
| 9 | 1 | 4096 | C | [0, 1, 2, 3] | 1024 | 1032 | [1024, 1024, 1024] | 114 | true | 12288 |
| 10 | 2 | 2048 | B1 | [2] | 2048 | 2056 | [] | 0 | false | 10240 |
| 11 | 2 | 2048 | C | [2, 3] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 12 | 2 | 3072 | B1 | [2] | 3072 | 3080 | [] | 0 | false | 11264 |
| 13 | 2 | 4096 | B1 | [2] | 4096 | 4104 | [] | 0 | false | 12288 |
| 14 | 2 | 4096 | C | [0, 1, 2, 3] | 1024 | 1032 | [1024, 1024, 1024] | 114 | true | 12288 |
| 15 | 3 | 2048 | B1 | [3] | 2048 | 2056 | [] | 0 | false | 10240 |
| 16 | 3 | 2048 | C | [2, 3] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 17 | 3 | 3072 | B1 | [3] | 3072 | 3080 | [] | 0 | false | 11264 |
| 18 | 3 | 4096 | B1 | [3] | 4096 | 4104 | [] | 0 | false | 12288 |
| 19 | 3 | 4096 | C | [0, 1, 2, 3] | 1024 | 1032 | [1024, 1024, 1024] | 114 | true | 12288 |

- 2048 的组固定为 `[0,1]`、`[2,3]`：D0/D1 → `[0,1]`，D2/D3 → `[2,3]`。
- 4096 命中四卡组，逻辑顺序按发起卡轮转：D0→0,1,2,3；D1→1,2,3,0；D2→2,3,0,1；D3→3,0,1,2。
- `hot_calls = 1 + 28×width + 1`：宽 2 为 58，宽 4 为 114；`reuse_hit = 8192 + suffix`。

## 3. 配对结果

| owner | suffix | width | mismatches | same_warm_prefix |
|---:|---:|---:|---|---|
| 0 | 2048 | 2 | [] | true |
| 0 | 4096 | 4 | [] | true |
| 1 | 2048 | 2 | [] | true |
| 1 | 4096 | 4 | [] | true |
| 2 | 2048 | 2 | [] | true |
| 2 | 4096 | 4 | [] | true |
| 3 | 2048 | 2 | [] | true |
| 3 | 4096 | 4 | [] | true |

- 四张发起卡的原生与分片请求输入、预热前缀和全部输出 token 一致。
- 3072 四次均为单卡本地续写（3080 行），无 KV 回填与组内通信。

## 4. 离线复核

```bash
cd /vllm-workspace/g5b/pcp-g5
python3 -BS g5_verify.py /workspace/m0/pcp-results/g5-four-all-run1 > /tmp/g5all_verify.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| 输出大小 | 12,024 B |
| sha256 | `3a10f94eb6709d25400df243ef316fbc2b113a53ac25b9d8094fa252bdc74356` |
| 与 `summary.json` | **逐字节完全一致** |

## 5. 判读

1. **四张 owner 均可发起**：D0–D3 依次发起 2048 双卡与 4096 四卡续写，成员固定、顺序轮转正确。
2. **分片执行与 KV 回读通过**：owner 1032 行、helper 1024 行（宽 4 为三个）、58/114 次热路径调用，`kv_checked=true`。
3. **输出与原生一致**：8 个配对全部 `mismatches=[]`、前缀一致。
4. **未命中长度保持本地**：3072 四张卡都是单卡 3080 行，无组内通信。
5. **仍未覆盖**：8 卡组、并发/抢占、在线动态选卡、`--pad-projections` 与 TPOT；四卡结果不能外推到全量部署或性能结论。

## 6. 产物

- `pcp-live-g5-four-all-run1-summary.json`（12.0 KB）
- 远端：`/workspace/m0/pcp-results/g5-four-all-run1/`（`summary.json`、逐 trial 目录、`d0.log`–`d3.log`、`prefiller.log`、`proxy*.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5b/pcp-g5` 与 `912634201` 一致，未打本地补丁
