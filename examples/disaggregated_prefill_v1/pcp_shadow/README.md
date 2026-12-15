# PR #19884 单机 1P1D 实验手册

这套实验回答两个问题。第一，开启 [Decoder Append-Prefill](https://github.com/vllm-project/vllm-ascend/pull/19884) 后，背景解码和全体请求的 TPOT p95 各增加多少？第二，多少次在 D 上执行的续写满足分片条件，并与正在生成的请求出现在同一个调度批次？

**只需两张空闲卡。** 分支 `pcp/pr19884-shadow` 基于原始 PR 提交 `9780fae58`，观测代码从 `eda7fa5a6` 开始。D 仍完成全部计算。`would_helper` 是计划长度，当前没有 helper 前向、跨卡 KV 回传或 PCP 加速数据。

跑通本手册后，若有第三张空闲卡，可以按 [G0 通信检查手册](../pcp_live_g0/README.md)验证 D 和辅助卡之间的独立通信。该检查复用这里的启动器和压测脚本。

## 1. 准备已有的昇腾实验容器

沿用单机 Qwen3-1.7B、P 卡 8、D 卡 9、MooncakeConnectorV1 的环境。需要已经配好的 CANN、torch-npu、匹配该 PR 的 vLLM V1、Ascend 版 Mooncake 和本地模型。以下命令在同一容器、同一 Python 环境执行。请先确认卡空闲，原服务和代理不占用实验端口。

```bash
git clone --single-branch -b pcp/pr19884-shadow \
  https://github.com/Gokouneko/vllm-ascend-v30.git
cd vllm-ascend-v30
git rev-parse HEAD
git merge-base --is-ancestor 9780fae586f7d36a26b41f8f749c2cc502a35332 HEAD
npu-smi info

# 改成当前容器的实际模型目录和两张空闲卡号。
MODEL=/models/Qwen3-1.7B
P=8
D=9
EXP=examples/disaggregated_prefill_v1/pcp_shadow
OUT="$PWD/pcp-results/$(date +%Y%m%d-%H%M%S)"
```

已经有这个分支的完整仓库时，先用 `git switch pcp/pr19884-shadow` 和 `git pull --ff-only` 更新。若设备与容器之间只能传文件，可以在联网机把检出的仓库打包，保留原生构建所需的 Git 元数据和依赖，在容器内解包后从设置 `MODEL` 开始。模型和运行时依赖需在容器中就绪。

**让服务加载本分支。** 在已经装好兼容运行时和构建依赖的专用测试环境中，第一次切换到本仓时可从仓库根目录执行以下命令。已有正确的可编辑安装可以跳过安装。安装会更新当前环境里的 Ascend 插件，可能编译原生算子。构建依赖见[源码安装说明](../../../docs/source/getting_started/installation.md)。缺少代理依赖时，在同一环境补齐 `httpx fastapi anyio uvicorn`。

```bash
python3 -m pip install -e . --no-build-isolation --no-deps
ASCEND_RT_VISIBLE_DEVICES="$D" python3 "$EXP/check_env.py"
```

预检会打印实际导入位置、版本，并核对本仓的配置、平台和调度器文件，以及 vLLM 的调度接口。旧镜像的版本号相同也可能缺少所需接口。单纯在仓库根目录运行 `python3 -c 'import vllm_ascend'` 无法保证子进程加载同一份代码。启动脚本会从结果目录再做一次预检。

沿用原 1P1D 可用的 `HCCL_IF_IP`、`GLOO_SOCKET_IFNAME`、`TP_SOCKET_IFNAME` 和 Mooncake 动态库路径。多网卡机器先确认这些设置对应同一条可用链路。HTTP 仅绑定本机，Mooncake 继续使用原有设备网络配置。若环境只支持 V2，所有命令都加 `--connector v2`。不要在同一组中混用不同 connector。

## 2. 先做一次冒烟

以下公共参数使用 Bash 数组。`--dry-run` 只打印命令，不启动服务，不占卡。第二条自动启动 P、D 和该 PR 的原版代理，等待健康检查，压测后关闭本次启动的进程组。

```bash
common=(--model "$MODEL" --p-device "$P" --d-device "$D" --connector v1)
python3 "$EXP/run.py" "${common[@]}" --mode smoke --dry-run
python3 "$EXP/run.py" "${common[@]}" --mode smoke --out "$OUT/smoke"
grep 'append_pcp_shadow ' "$OUT/smoke/01-S/decoder.log"
```

默认跑 1 轮预热、1 轮正式请求。每轮有 1 条首轮请求、8 条背景解码、1 条续写。全部背景流至少返回 32 个 token 且仍在生成时，客户端才发送续写。终端出现下列**示例**且生成 `smoke/SUCCESS` 即通过。

```text
S round=1 append final routes {'decoder_local': 1}
Shadow matched=1 unmatched=0 candidates=1 with_peers=1 reasons={'candidate': 1}
```

在 `smoke/summary.json` 中检查 `shadow.observations[0]`。目标是 `local_hit=8192`、`scheduled=2048`、`block=128`、`would_owner=1024`、`would_helper=1024`。`generating_peers>0` 表示调度批次中还有已经产生输出的其他请求，设备实际重叠需结合 worker trace 判断。日志包含预热，汇总只保留正式轮。即便冒烟通过，也应按实际命中长度解释分片，不能强行按 8192 归组。

## 3. 跑正式实验

建议先固定 C=8192、U=2048、D 预算 8192。下面一条命令跑完观测和两组正反顺序对照。

```bash
python3 "$EXP/run.py" "${common[@]}" --mode all \
  --prefix 8192 --suffix 2048 --budget 8192 \
  --background 8 --sessions 4 --rounds 5 --pairs 2 \
  --out "$OUT/main"
```

| 组 | Proxy 续写路由 | D 的调度器开关 | 用途 |
| --- | --- | --- | --- |
| S | 开 | `decoder_append_prefill_enable=true`，`decoder_append_pcp_shadow=true` | 统计真实本地命中、chunk 大小、同批解码与预计分片 |
| A | 关 | 两个开关都关闭 | 同一份代码上的普通 P/D 基线，续写仍经 P |
| B | 开 | 只开 `decoder_append_prefill_enable` | 测原 PR 路径的影响，保留未命中回退 |

- 上述命令按 `01-S → 02-A → 03-B → 04-B → 05-A` 启动。每次启动都重建 P、D 和代理，跑 1 轮预热，再跑 5 轮正式请求。S 只跑一次，参与诊断。A 和 B 各跑 10 轮，每组应有 80 条背景请求、40 条首轮和 40 条续写。每次只用同样的两张卡。
- 每组固定 TP=DP=1，BF16、eager、同步调度、prefix caching、chunked prefill、block 128、最大长度 24576、最大序列数 64。P 预算固定 8192。`--budget` 只改 D。验证异步路径时，把 `--async-scheduling` 加到整次运行，使用新目录。
- `--mode ab` 仅做计时对照。`--mode shadow` 仅做多会话诊断。`--mode a`、`--mode b` 单独排障。`--mode all` 默认 1 对、每组 5 轮，`--pairs 2` 追加反序。目录必须是新路径，防止误合并旧数据。退出时保留结果，按 Ctrl+C 会触发清理。
- 需要复查长续写时，另开目录执行下方命令。只有 8 个背景 token 就可能令两条 4096 的续写无法在 8192 预算下完整入批。遇到 `partial_or_padded` 时应查看实际 `scheduled`。

```bash
python3 "$EXP/run.py" "${common[@]}" --mode all \
  --prefix 8192 --suffix 4096 --budget 8192 \
  --background 8 --sessions 4 --rounds 5 --pairs 2 \
  --out "$OUT/u4096"
```

### 一轮流量如何生成

1. `bench.py` 用可复现的随机 token ID 访问 `/v1/completions`，采用贪心输出、`ignore_eos=true` 和 `return_token_ids=true`。每个会话有独立的 `X-Session-ID`，首轮走 P/D，全部完成后启动无会话 ID 的背景流，背景输入 256、输出 512。
2. 续写沿用会话 ID，并携带完整首轮输入和模型返回的真实 ID。最后一个新采样的 token 可能尚无 KV，因此先输入 `C + 1 − 32` 个 token，生成 32 个，再追加 `U − 1` 个。默认就是 `8161 + 32 + 2047 = 10240`。首轮和续写的输出长度可用 `--turn-output` 同时调整。实际可复用前缀由 D 的缓存决定。
3. 同一对 A/B 的轮号、随机种子、背景提示和会话提示相同。每轮更换输入及会话 ID。请求级日志保留提示和回复的 SHA-256，用于核验完整续写输入。`round=0` 是整轮预热，正式轮中的 `warm` 是建立会话的首轮请求，计入全体请求。
4. 每个非空返回块都记录单调时钟和实际 token 数。流中最后一份 `proxy_metrics` 决定最终路由。`initial_route=decoder_local`、`final_route=pd`、`admission_fallback=true` 代表未命中后回退，仍纳入服务指标。HTTP 头只能识别初始路由。

## 4. 看结果和保留证据

```bash
python3 "$EXP/report.py" "$OUT/main"
cat "$OUT/main/summary.json"
grep 'append_pcp_shadow ' "$OUT/main/01-S/decoder.log" | head
```

| 先看哪些字段 | 判断方法 |
| --- | --- |
| `comparison.valid`、`comparison.pairs[].errors` | 配对是否完整。失败、缺轮、seed 或提示哈希不同、输出长度不同、背景提前结束等会使总差值为 `null`。输出哈希差异另见 `output_hash_mismatches`，应复核正确性。 |
| `arms.B.append.local_rate`、`fallbacks` | 看最终本地比例与回退数。若大量回退，B 测到的是混合路径。整次 B 或 S 没有一次本地完成时，脚本报错。 |
| `comparison.bg_tpot_p95_delta_ms` | B 背景请求 TPOT p95 减 A。正值表示背景退化。结合每轮差值和正反顺序的波动，判断是否可复现。 |
| `comparison.all_tpot_p95_delta_ms` | 全体请求同口径差值，含首轮、背景、续写。对照 `arms.A/B.append.ttft_p95_ms` 和 `arms.A/B.all.output_tokens_per_s`，检查首 token 与吞吐变化。 |
| `shadow.matched`、`unmatched`、`reasons`、`candidates`、`with_peers` | 成功本地续写与 D 日志按请求 ID 关联。重点看有并发生成的候选数及其 `local_hit`、`scheduled`。`with_peers / arms.S.append.n` 是本轮全部续写中的覆盖比例，分母需同时注明失败数。 |

**指标口径。** 每条请求的 TTFT 为从发出到首个非空 token 块的时间。TPOT 为从首个非空块到 SSE `[DONE]` 的时间除以实际输出 token 数减一。先按请求计算，再跨正式请求取 p50 和最近秩 p95。每轮只有 8 条背景流，单轮 p95 等于最大值，主结果看合并后的 p95。`max_chunk_gap_ms` 是相邻非空流式块的最大间隔，合块时不能当作逐 token ITL。输出吞吐为各正式轮输出 token 总和除以各轮首发至最后完成的时长之和，排除服务启动和预热。

`--mode all` 的 S 结果单独展示，正式差值只使用 A 和 B。当前实验衡量该分支在 1P1D 合成负载上的退化及候选覆盖面。它与上游多卡 30B 场景、旧 E1 的无注入对照负载不同。只有后续真实执行 PCP 后，才能增加 C 组测量能收回多少 TPOT。

保存单次实验目录中的 `config.json`、`preflight.log`、`summary.json`、`SUCCESS`，以及每个子目录中的 `commands.json`、`requests.jsonl`、`prefiller.log`、`decoder.log`、`proxy.log`。`SUCCESS` 只表示脚本的检查通过。中途失败也会尽可能写汇总，先定位错误再补跑。分享日志前检查其中的内网地址、模型路径和其他环境信息。

### 离线复核逐请求停顿

[pcp_shadow_trace_audit.py](./pcp_shadow_trace_audit.py) 只使用 Python 标准库。可以在另一台电脑读取已有实验结果，无需重新启动 P/D。每个输入目录需包含有效的 A/B 配对 `summary.json`，并保留各组子目录下的 `requests.jsonl`。以下示例在仓库根目录执行，路径可替换为实际结果目录，也可以只传一个目录。

```bash
python3 examples/disaggregated_prefill_v1/pcp_shadow/pcp_shadow_trace_audit.py \
  "$OUT/main" "$OUT/u4096" --gap-ms 100 > pcp-shadow-trace-review.json
```

输出按输入路径分组。先看 `trace.B_slowest_roles` 和 `trace.B_slowest`，核对最慢请求的角色和首个流式间隔。再看 `trace.S_by_first_admission_wave_and_reason`，比较不同准入步的续写在首个 token 后出现超过 100 ms 停顿的次数。首块只含一个 token 时才纳入该项统计。客户端间隔重合只能提示可能的干扰。

也可以直接传入汇总 JSON 文件。此时或目录中没有逐请求日志时，只复核汇总指标，输出中的 `trace` 为 `null`。

## 5. 分开启动与压测

需要手动调整流量时，在终端一执行下方命令。`--serve-only` 保持服务运行，等看到 `Ready for bench.py` 再操作。

```bash
python3 "$EXP/run.py" "${common[@]}" --mode shadow --serve-only --out "$OUT/server"
```

终端二进入仓库根目录，设置与终端一相同的 `OUT` 绝对路径。将服务日志链接到该次客户端结果目录后，可以独立重算汇总。运行完在终端一按 Ctrl+C。

```bash
EXP=examples/disaggregated_prefill_v1/pcp_shadow
python3 "$EXP/bench.py" --url http://127.0.0.1:19000 --arm S \
  --background 8 --sessions 4 --rounds 3 --out "$OUT/client/01-S"
ln -s "$OUT/server/01-S/decoder.log" "$OUT/client/01-S/decoder.log"
python3 "$EXP/report.py" "$OUT/client"
```

同一套服务上再次手动压测要换 `--seed` 和输出目录，避免命中前一次的完整内容。正式 A/B 优先使用自动模式隔离缓存。

## 6. 排障

| 现象 | 优先检查 |
| --- | --- |
| 预检提示版本或文件不一致 | 对照 `preflight.log` 和 `git rev-parse HEAD`，确认当前 Python 环境已安装本分支及匹配的 vLLM。保留错误中的具体缺失方法名。 |
| 引擎启动超时或服务端口冲突 | 查看对应服务日志。默认 HTTP 19000、19001、19002，KV 36000、36100 并预留各自下一端口。可用 `--port 19100 --kv-port 37000` 整体平移。单服务启动超时默认 900 秒。 |
| P、D 已就绪，代理请求失败 | 排查 Mooncake 的网卡、传输库、端口、卡号映射及 P/D connector 是否一致。检查请求的 HTTP 状态和流内错误。 |
| `No measured follow-up finished locally` | 检查 D 的 prefix caching、会话绑定、KV 容量、抢占和最终路由。将 `--sessions` 降为 1 重新确认。 |
| S 有本地命中却无日志 | 核对 `decoder.log` 中的请求 ID、INFO 日志、绑定的插件路径、`decoder_append_pcp_shadow` 与调度器类。Recompute 组合调度器没有观测钩子。 |
| `short`、`partial_or_padded`、`unaligned` 或 `unsupported` | 检查实际后缀是否至少 2048、能否完整入批、起点与长度是否按块对齐，是否启用了推测解码、LoRA 或多模态。只有初次准入时的首个 chunk 会被观测。 |
| 背景已结束、请求超时或输出 ID 缺失 | 加长 `--bg-output`，按需增大 `--timeout`。核对流式响应是否真的返回 `choices[].token_ids`、`proxy_metrics` 和 `[DONE]`，避免用文本分词估算。 |
