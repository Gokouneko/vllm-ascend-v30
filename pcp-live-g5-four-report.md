# G5 四卡固定分组（1P + 4D）

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `912634201`，`examples/disaggregated_prefill_v1/pcp_live_g1/G5-pair.md`
环境：P=NPU8、D=NPU0/1/2/3，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g5-four-run1`；本地摘要 `pcp-live-g5-four-run1-summary.json`（6.2 KB）

## 0. 结论

**四卡 `G5_PASS`：D3 与 D0 都能发起 2048 双卡和 4096 四卡续写，固定成员、轮转顺序、KV 回读和输出一致性全部通过。**

- 10/10 trial，4 次 PCP（2 × 2048 宽 2，2 × 4096 宽 4），`wake_match=prompt_then_engine_id`。
- 2048 C：owner 1032 行、helper `[1024]`、`hot_calls=58`、`kv_checked=true`、`reuse_hit=10240`。
- 4096 C：owner 1032 行、helper `[1024, 1024, 1024]`、`hot_calls=114`、`kv_checked=true`、`reuse_hit=12288`。
- 四个配对全部 `same_prompts=true`、`same_outputs=true`、`mismatches=[]`、`same_warm_prefix=true`。
- 3072 未命中规则，两次都留在原 D：`owner_rows=3080`、`reuse_hit=11264`、无组内通信。
- 离线 `g5_verify.py` 逐字节一致：6,162 B，sha256 `eefabbe1…`。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | 复用 `pcp-g5-fix.zip`，`REVISION=912634201…` |
| 单元测试 | 339 tests 全部通过（同包，前一轮已跑） |
| 空闲检查 | NPU0–3、NPU8 均 `No running processes`，HBM 4%、利用率 0% |
| dry-run | `10 trials`，PCP2 `((0,1),(2,3))`、PCP4 `((0,1,2,3),)` |
| 参数 | `--devices 0,1,2,3 --owners 3,0 --rules 2048:2,4096:4 --lengths 2048,3072,4096` |
| 状态 | `G5_PASS` |

## 2. 执行结果

| index | owner | suffix | mode | members | order | shard | owner_rows | helper_rows | hot_calls | kv_checked | reuse_hit |
|---:|---:|---:|---|---|---|---:|---:|---|---:|---|---:|
| 0 | 3 | 2048 | B1 | [3] | [3] | 2048 | 2056 | — | 0 | false | 10240 |
| 1 | 3 | 2048 | C | [2,3] | [3,2] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 2 | 3 | 3072 | B1 | [3] | [3] | 3072 | 3080 | — | 0 | false | 11264 |
| 3 | 3 | 4096 | B1 | [3] | [3] | 4096 | 4104 | — | 0 | false | 12288 |
| 4 | 3 | 4096 | C | [0,1,2,3] | [3,0,1,2] | 1024 | 1032 | [1024,1024,1024] | 114 | true | 12288 |
| 5 | 0 | 2048 | B1 | [0] | [0] | 2048 | 2056 | — | 0 | false | 10240 |
| 6 | 0 | 2048 | C | [0,1] | [0,1] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 7 | 0 | 3072 | B1 | [0] | [0] | 3072 | 3080 | — | 0 | false | 11264 |
| 8 | 0 | 4096 | B1 | [0] | [0] | 4096 | 4104 | — | 0 | false | 12288 |
| 9 | 0 | 4096 | C | [0,1,2,3] | [0,1,2,3] | 1024 | 1032 | [1024,1024,1024] | 114 | true | 12288 |

- 2048 的组按 `2048:2` 固定拆分：`[0,1]`、`[2,3]`，D3 命中 `[2,3]`，D0 命中 `[0,1]`。
- 4096 命中四卡组 `[0,1,2,3]`，逻辑顺序按发起卡轮转：D3 → 3,0,1,2；D0 → 0,1,2,3。
- `hot_calls` 等于 1 次输入 + 28 层 × 宽度 + 1 次末行回传：宽度 2 为 58，宽度 4 为 114。
- 3072 不在表内，只跑原 D，无通信、无 KV 回读。

## 3. 配对结果

| owner | suffix | width | same_prompts | same_outputs | mismatches | same_warm_prefix |
|---:|---:|---:|---|---|---|---|
| 3 | 2048 | 2 | true | true | [] | true |
| 3 | 4096 | 4 | true | true | [] | true |
| 0 | 2048 | 2 | true | true | [] | true |
| 0 | 4096 | 4 | true | true | [] | true |

- 原生与分片的请求输入、预热前缀和全部输出 token 一致。
- 第三轮复用命中等于 8192 + 新增长度：2048 为 10240，4096 为 12288。

## 4. 离线复核

```bash
cd /vllm-workspace/g5b/pcp-g5
python3 -BS g5_verify.py /workspace/m0/pcp-results/g5-four-run1 > /tmp/g5-four-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| 输出大小 | 6,162 B |
| sha256 | `eefabbe13caf36a4e5ec8635c326ebd7d18d39f5619cbcec161333d5ddcc0216` |
| 与 `summary.json` | **逐字节完全一致** |

## 5. 判读

1. **四卡分组与轮转正确**：2048 固定双卡组、4096 固定四卡组，顺序按发起卡轮转，成员不随发起卡改变。
2. **分片执行与 KV 回读通过**：4096 的 owner 1032 行、三个 helper 各 1024 行、114 次热路径调用，回读比较通过。
3. **输出与原生一致**：四个配对的输入、输出和预热前缀全部相同。
4. **未命中长度保持本地**：3072 两次都是单卡 3080 行，无组内通信。
5. **仍未覆盖**：8 卡组、并发组、抢占、在线动态选卡、`--pad-projections` 和 TPOT。四卡结果不能外推到全量部署。

## 6. 产物

- `pcp-live-g5-four-run1-summary.json`（6.2 KB）
- 远端：`/workspace/m0/pcp-results/g5-four-run1/`（`summary.json`、逐 trial 目录、`d0.log`–`d3.log`、`prefiller.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5b/pcp-g5` 与 `912634201` 一致，未打本地补丁
