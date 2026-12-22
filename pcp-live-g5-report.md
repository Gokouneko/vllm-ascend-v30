# G5 固定分组的多卡续写 PCP（双卡小规模）

日期：2026-12-22
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，commit `aac90628a`，`examples/disaggregated_prefill_v1/pcp_live_g1/G5.md`
环境：P=NPU8、D=NPU9/10，Qwen3-1.7B BF16，vLLM 0.34.0，vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1
结果：`/workspace/m0/pcp-results/g5-pair-run4`、`g5-pair-run5`；本地摘要 `pcp-live-g5-pair-run4-summary.json`、`pcp-live-g5-pair-run5-summary.json`

## 0. 结论

**双卡分组验证 `G5_PASS`：两个 D 都能发起，2048 命中 `2048:2` 后由 [owner, helper] 各 1024 行完成，KV 回读校验通过，输出与原生一致。上游当前提交的 helper 唤醒门控在本环境会失败，本轮使用一处本地门控补丁完成验证。**

- `g5-pair-run4`：4 trial，2 次 PCP；D9、D10 各发起一次 2048。
  - `owner_rows=1032`、`helper_rows=[1024]`、`hot_calls=58`、`kv_checked=true`；
  - `reuse_hit=10240`，`prefix_sha256=b1e66f2f…`；
  - 两对均 `same_prompts=true`、`same_outputs=true`、`mismatches=[]`、`same_warm_prefix=true`。
- `g5-pair-run5`：8 trial，2 次 PCP；额外验证 3072、4096 未命中规则时留在原 D。
  - 3072 的 `reuse_hit=11264`、4096 的 `reuse_hit=12288`，两者均 `width=1`；
  - 2048 的两个 owner 仍 `same_outputs=true`。
- 离线复核两次均逐字节一致：run4 `54c340fa…`、run5 `c213233d…`。
- 未运行：9 卡全量（P8 + D0–D7）、宽度 4/8、`--pad-projections` 精度对照。

## 1. 前置检查

| 项目 | 结果 |
|---|---|
| 打包 | `pack_g2.py --g5`，`REVISION=aac90628a…` |
| 单元测试 | **335 tests，全部通过（387 s）** |
| dry-run | run4：`4 trials`（D9/D10 × B1/C）；run5：`8 trials`（另加 3072/4096 B1） |
| 设备 | P=NPU8，D=NPU9,10；`--devices 9,10 --rules 2048:2` |
| 通信 | 每次 C `hot_calls=58`，KV 回读 `kv_checked=true` |
| 状态 | 两次均 `G5_PASS` |

包内 `*.sh` 已是 LF，无需转换。

## 2. 分组与执行

### 2.1 run4：2048 双卡

| index | owner | mode | members | order | shard | owner_rows | helper_rows | kv_checked | reuse_hit |
|---:|---:|---|---|---|---:|---:|---|---|---:|
| 0 | 9 | B1 | [9] | [9] | 2048 | 2056 | — | false | 10240 |
| 1 | 9 | C | [9,10] | [9,10] | 1024 | 1032 | [1024] | true | 10240 |
| 2 | 10 | B1 | [10] | [10] | 2048 | 2056 | — | false | 10240 |
| 3 | 10 | C | [9,10] | [10,9] | 1024 | 1032 | [1024] | true | 10240 |

- 两个 C 的成员相同、顺序按发起卡轮转：D9 发起为 9→10，D10 发起为 10→9。
- 原 D 每层 1032 个查询（1024 片 + 8 条背景解码行），helper 1024 个。
- 两对 `same_prompts`、`same_outputs`、`same_warm_prefix` 均为 true，`mismatches` 为空。

### 2.2 run5：未命中长度留在原卡

| index | owner | suffix | mode | members | width | reuse_hit |
|---:|---:|---:|---|---|---:|---:|
| 0 | 9 | 2048 | B1 | [9] | 1 | 10240 |
| 1 | 9 | 2048 | C | [9,10] | 2 | 10240 |
| 2 | 9 | 3072 | B1 | [9] | 1 | 11264 |
| 3 | 9 | 4096 | B1 | [9] | 1 | 12288 |
| 4 | 10 | 2048 | B1 | [10] | 1 | 10240 |
| 5 | 10 | 2048 | C | [9,10] | 2 | 10240 |
| 6 | 10 | 3072 | B1 | [10] | 1 | 11264 |
| 7 | 10 | 4096 | B1 | [10] | 1 | 12288 |

- 3072、4096 不在 `2048:2` 表中，按设计只跑原卡，没有生成 C 对照。
- 复用命中分别等于 8192+2048、8192+3072、8192+4096，说明第三轮请求命中了完整历史。

## 3. 本地门控补丁（重要）

上游 `g5_worker.py` 用客户端 `X-Request-Id` 生成的 `wake_id` 匹配调度器里的请求：

```python
ticket = wake_id(self._spec, self._trials[self._index], self._device)
...
and ticket in next(iter(sizes))
```

本环境实测：代理把 `X-Request-Id` 写入请求体 `request_id`，但 vLLM 引擎生成的调度 id 仍是 `cmpl-<uuid>`，`wake_id`（`g5-…-d10`）不会出现在 `sizes` 的键中。结果 helper 的 `_help` 从未触发，唤醒请求正常跑完 8 个 token，启动器报：

```
RuntimeError: D10 completed the wake request without joining PCP
```

`g5-pair-run1`（原始代码）和 `g5-pair-run2/3`（加调试）都复现该失败。调试记录显示 D10 的 `_index=1`、`_g2_done=false`、`_rank=1`，`sizes` 键为 `cmpl-…`，条件中的 `new` 在首个 decode 步为 1、随后为 0。

为完成本轮验证，在本地包内删除 `ticket in next(iter(sizes))` 这一项，保留其余条件（单请求、单 token、无新请求）。依据是实验前提：helper D 只运行这条 8-token 唤醒请求，不存在第二个请求可被误触发。**这是本地实验补丁，不改变推理、分片布局或 KV 校验，也不应视为上游修复。** 上游需要把唤醒匹配改为引擎可见的标识（例如请求体 `request_id` 真正传到调度器，或用确定性 prompt 匹配），否则 G5 在当前代理链路上无法启动 helper。

## 4. 离线复核

```bash
cd /vllm-workspace/g5a/pcp-g5
python3 -BS g5_verify.py /workspace/m0/pcp-results/g5-pair-run4 > /tmp/g5-recheck.json
python3 -BS g5_verify.py /workspace/m0/pcp-results/g5-pair-run5 > /tmp/g5-recheck5.json
```

| 目录 | 退出码 | 输出大小 | sha256 | 与 `summary.json` |
|---|---:|---:|---|---|
| run4 | 0 | 2,619 B | `54c340faeb54f2e9f60c15d7f769b1a324eecdd77cb5b7da67fba65d07edb868` | 逐字节一致 |
| run5 | 0 | 4,565 B | `c213233dc258ae94ae7e1dab11dbf8108a49cfc27b3abb07efe7669c7e08b6f3` | 逐字节一致 |

## 5. 判读

1. **固定分组路由正确**：2048 按 `2048:2` 命中，成员固定为 [9,10]，顺序随发起卡轮转；3072/4096 未命中时留在原 D。
2. **分片执行与 KV 回读通过**：owner 1032 行、helper 1024 行、58 次 hot 调用，`kv_checked=true`，复用命中符合 8192+新增长度。
3. **输出与原生一致**：两对 2048 的全部输出和预热前缀都相同，没有 mismatch。
4. **上游唤醒门控需要修复**：本环境的调度 id 与客户端 `X-Request-Id` 不一致，原样运行会 `G5_FAIL`；本轮结论依赖上述一行本地补丁。
5. **覆盖有限**：只验证了宽度 2 和 2048 命中，未覆盖宽度 4/8、9 卡全量、并发组、抢占和 `--pad-projections`；不能据此给出 TPOT 结论。

## 6. 产物

- `pcp-live-g5-pair-run4-summary.json`（2.6 KB）
- `pcp-live-g5-pair-run5-summary.json`（4.6 KB）
- 远端：`/workspace/m0/pcp-results/g5-pair-run4/`、`g5-pair-run5/`（含 `summary.json`、逐 trial 目录、`d9.log`、`d10.log`、`prefiller.log`）
- 结果分支：`pcp/results`
- 容器内 `/vllm-workspace/g5a/pcp-g5/g5_worker.py` 为上述本地门控补丁；其余脚本与 `aac90628a` 一致
