# G5 唤醒修复复核（双卡）

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `912634201`，`examples/disaggregated_prefill_v1/pcp_live_g1/G5-pair.md`
环境：P=NPU8、D=NPU9/10，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g5-pair-fix-run1`；本地摘要 `pcp-live-g5-pair-fix-run1-summary.json`（4.6 KB）

## 0. 结论

**上游唤醒修复有效：不修改任何实验代码，双卡 `G5_PASS`，`wake_match=prompt_then_engine_id`。**

- 8/8 trial，2 次 PCP；D9、D10 各发起一次 2048。
- `owner_rows=1032`、`helper_rows=[1024]`、`hot_calls=58`、`kv_checked=true`、`reuse_hit=10240`。
- 两对 2048 均 `same_prompts=true`、`same_outputs=true`、`mismatches=[]`、`same_warm_prefix=true`。
- 3072、4096 未命中 `2048:2`，按表留在原 D：复用命中 11264、12288，`width=1`。
- 与上一轮本地门控补丁的 run5 相比，除 `wake_match` 字段和试验序号外，分组、行数、广播、回读和复用字段完全一致。
- 离线 `g5_verify.py` 逐字节一致：4,606 B，sha256 `a26d4494…`。
- 未运行 4 卡/9 卡全量，只验证了双卡宽度 2。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g5 --out pcp-g5-fix.zip`，`REVISION=912634201…` |
| 单元测试 | **339 tests，全部通过（386 s）** |
| dry-run | `8 trials`：D9/D10 × [2048 B1, 2048 C, 3072 B1, 4096 B1] |
| 设备 | P=NPU8，D=NPU9,10；`--devices 9,10 --rules 2048:2 --lengths 2048,3072,4096` |
| 代码改动 | **无本地补丁**，使用上游 `912634201` 原样 |
| 唤醒匹配 | `prompt_then_engine_id` |
| 状态 | `G5_PASS` |

## 2. 执行结果

| index | owner | suffix | mode | members | order | shard | owner_rows | helper_rows | hot_calls | kv_checked | reuse_hit |
|---:|---:|---:|---|---|---|---:|---:|---|---:|---|---:|
| 0 | 9 | 2048 | B1 | [9] | [9] | 2048 | 2056 | — | 0 | false | 10240 |
| 1 | 9 | 2048 | C | [9,10] | [9,10] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 2 | 9 | 3072 | B1 | [9] | [9] | 3072 | 3080 | — | 0 | false | 11264 |
| 3 | 9 | 4096 | B1 | [9] | [9] | 4096 | 4104 | — | 0 | false | 12288 |
| 4 | 10 | 2048 | B1 | [10] | [10] | 2048 | 2056 | — | 0 | false | 10240 |
| 5 | 10 | 2048 | C | [9,10] | [10,9] | 1024 | 1032 | [1024] | 58 | true | 10240 |
| 6 | 10 | 3072 | B1 | [10] | [10] | 3072 | 3080 | — | 0 | false | 11264 |
| 7 | 10 | 4096 | B1 | [10] | [10] | 4096 | 4104 | — | 0 | false | 12288 |

- 分片顺序仍随发起卡轮转：9→10、10→9。
- 两个 C 的原 D 每层 1032 行（1024 片 + 8 条背景解码），helper 1024 行。
- 3072、4096 未命中规则，只跑原生；复用命中等于 8192 + 新增长度。

## 3. 与上一轮的差异

上一轮 `84823f0e8`（run5）在实验机上删除了 `g5_worker.py` 的 `ticket in next(iter(sizes))` 才通过。本轮上游改为：

- 客户端和辅助卡按试验编号、设备、运行随机标识生成同一条 256 token 唤醒输入；
- 辅助卡在新请求阶段逐 token 匹配该输入，记录引擎实际分配的 `cmpl-<uuid>`；
- 只有同一 ID 进入单 token 缓存解码步时才协作，换轮或请求结束时清空绑定。

结果：`wake_match=prompt_then_engine_id`，无需改代码即可入组。上一轮报告的 `RuntimeError: D<d> completed the wake request without joining PCP` 未再出现。

## 4. 离线复核

```bash
cd /vllm-workspace/g5b/pcp-g5
python3 -BS g5_verify.py /workspace/m0/pcp-results/g5-pair-fix-run1 > /tmp/g5-fix-recheck.json
```

| 项目 | 结果 |
|---|---|
| 退出码 | 0 |
| 输出大小 | 4,606 B |
| sha256 | `a26d44947553b7a56445fbe0c80dd8a8d4f67b30d6e47ef4a2156d4dede4a252` |
| 与 `summary.json` | **逐字节完全一致** |

## 5. 判读

1. **唤醒修复通过**：上游按 prompt 匹配再绑定引擎 ID 的方案在本环境可用，不再依赖 `X-Request-Id`。
2. **双卡执行与上一轮一致**：行数、广播、KV 回读和复用命中相同，输出与原生一致。
3. **规则路由正确**：2048 命中宽度 2；3072/4096 未命中留在原 D。
4. **覆盖仍有限**：未验证 4 卡组、宽度 4/8、并发组、抢占、`--pad-projections` 和 TPOT；不能外推到全量部署。

## 6. 产物

- `pcp-live-g5-pair-fix-run1-summary.json`（4.6 KB）
- 远端：`/workspace/m0/pcp-results/g5-pair-fix-run1/`（`summary.json`、逐 trial 目录、`d9.log`、`d10.log`、`prefiller.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5b/pcp-g5` 与 `912634201` 一致，未打本地补丁
