# G5 双卡结果复核与下一轮验证

**D9 和 D10 在同一固定组内均能发起 2048 token 续写。** 两轮共 4 次双卡执行，均通过 KV 回读，输出 token 与各自的原生对照一致。实验机改过辅助卡的唤醒条件，原提交在该环境连续 3 次未进入 PCP。下一轮要验证修复后的唤醒流程和 4096 四卡执行。

## 复核范围

结果来自 [pcp/results 的 84823f0e8](https://github.com/Gokouneko/vllm-ascend-v30/commit/84823f0e8e39635c0ecc2bbfa65c5576fd27ff2b)。本次校对 [run4](https://github.com/Gokouneko/vllm-ascend-v30/blob/84823f0e8e39635c0ecc2bbfa65c5576fd27ff2b/pcp-live-g5-pair-run4-summary.json)、[run5](https://github.com/Gokouneko/vllm-ascend-v30/blob/84823f0e8e39635c0ecc2bbfa65c5576fd27ff2b/pcp-live-g5-pair-run5-summary.json) 与[实验记录](https://github.com/Gokouneko/vllm-ascend-v30/blob/84823f0e8e39635c0ecc2bbfa65c5576fd27ff2b/pcp-live-g5-report.md)。两个 JSON 的 SHA-256 与实验机记录一致，逐条核对了 12 次执行的分组、行数、通信、回读标志、复用长度和 4 组原生对照。分支没有逐次目录和服务日志，完整的离线重算仅有实验机记录。

两轮使用 P8、D9 和 D10，8 条背景解码流，规则只配了 `2048:2`，没有补行。run4 仅测 2048，run5 额外测了 3072 和 4096。相同发起卡、长度和模式下，两轮的 2048 汇总字段除试验序号外完全一致。

| 新增 token | 模式 | 两轮次数 | 每层原 D 行数 | 辅助 D 行数 | 每次热路径广播 | 复用命中 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 单卡对照 | 4 | 2056 | 0 | 0 | 10240 |
| 2048 | 双卡 PCP | 4 | 1032 | 1024 | 58 | 10240 |
| 3072 | 单卡 | 2 | 3080 | 0 | 0 | 11264 |
| 4096 | 单卡 | 2 | 4104 | 0 | 0 | 12288 |

- 每轮各有一次 D9 → D10 和 D10 → D9。两张卡分摊新增的 2048 行，原 D 另外保留 8 行解码。广播次数等于 1 次输入、28 层各 2 次 KV 和 1 次末行隐藏状态回传。
- 4 次 PCP 都在原 D 写回完整续写 KV，第三轮命中 8192 + 2048。回读比较的是分片执行写入值和实际缓存值。原生与 PCP 的逐层 KV、logits 仍可能存在数值差异。
- 原生和分片的预热前缀摘要、各轮输入和输出 token 均相同。两轮沿用同组数据，说明在这些样本上可复现，无法外推至其他输入或四卡。
- run5 的 3072 和 4096 在计划中都只有原生 B1。它们证明了计划按表执行、没有组内通信。四卡、并发组、在线动态选卡和 TPOT 收益尚未验证。

## 唤醒失败原因

旧代码假设调度器请求 ID 中包含客户端 `X-Request-Id`。现场调度器给出了独立的 `cmpl-<uuid>`，辅助卡把唤醒请求的 8 个 token 跑完后仍未入组，原卡也就没有启动目标请求。run4、run5 在隔离环境临时移除了这项 ID 判断，双卡执行随后通过。

修复后，客户端和辅助卡按试验编号、设备和本次运行的随机标识生成同一个 256 token 输入。辅助卡在新请求阶段精确匹配全部 token，记录引擎实际分配的 ID。只有同一个 ID 进入独立的单 token 缓存解码步时才协作。换轮或请求结束时清空绑定。离线复核会校对客户端与辅助卡记录的输入摘要，并核对实际响应 ID。旧结果仍可用原格式复核。

## 下一轮

按 [G5 部署说明](G5.md) 重新打包并解压到新目录，沿用原环境的 `MODEL`、`EXP` 和 `P_DEVICE=8`。保留新包的唤醒判断。下面任选符合空闲卡数的命令，两组都用全新的 `OUT`。

**优先使用 1P + 4D**。D3、D0 依次发起，验证两个固定双卡组和同一个四卡组。预计 10 次执行，4 次 PCP。2048、4096 各分成每卡 1024 行。四卡应看到 `hot_calls=114`、`kv_checked=true`、`reuse_hit=12288`。

```bash
OUT="/workspace/m0/pcp-results/g5-four-$(date +%Y%m%d-%H%M%S)" \
  bash run_g5.sh --devices 0,1,2,3 --owners 3,0 --rules 2048:2,4096:4 --lengths 2048,3072,4096
```

**只有 P8、D9、D10 时**，使用 run5 的配置验证唤醒修复，预计 8 次执行，2 次 PCP。

```bash
OUT="/workspace/m0/pcp-results/g5-pair-$(date +%Y%m%d-%H%M%S)" \
  bash run_g5.sh --devices 9,10 --rules 2048:2 --lengths 2048,3072,4096
```

带回新目录的 `summary.json`。完整跑完时，检查 `wake_match` 为 `prompt_then_engine_id`，再看 `status`、`pcp_trials` 和 `pairs`。若出现 `G5_REVIEW`，保留当前目录，在同一命令中换新 `OUT` 并加 `--pad-projections` 复测。若出现 `G5_FAIL`，保留本机的 `failure.json`、`d*.log` 和失败试验目录。
