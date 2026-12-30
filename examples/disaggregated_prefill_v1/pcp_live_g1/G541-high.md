# G5.41 高并发补测 · 先看 48 路图模式

**[48 路和 64 路补测已完成](G541-high-review.md)。** 下一轮使用 [G5.40](G540.md) 验证并发解码与续写混步。下方保留纯解码复现命令。

[首轮结果](G541-run1.md)中，16 路到 24 路的图模式吞吐从 783.1 升至 1051.0 token/s。24 路是首轮的调度上限。接下来先测 32、40、48 路，检查吞吐增幅是否持续变小。继续使用 P14 和 D11、Qwen3-30B-A3B BF16。单卡纯解码，不开 PCP，不改 EngineCore。

## 1. 更新后先跑 6 次冒烟

从 fork 根目录更新。离线机可把 `python3 -B pack_g2.py --g541 --out pcp-g541-high.zip` 生成的包解压至空目录，进入 `pcp-g541` 后从环境配置开始。保留实验机原有的模型路径、网卡和 `pcp_shadow` 路径。先确认旧服务已退出，测试期间不要并行跑其他压测。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
cd examples/disaggregated_prefill_v1/pcp_live_g1

export MODEL="${MODEL:-/models/Qwen3-30B-A3B}"
export EXP="${EXP:-/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-enp196s0f0}"
site=(--p-device 14 --d-device 11 --port 19100 --kv-port 37000)
cap=48
export OUT="/workspace/m0/pcp-results/g541-high${cap}-smoke-$(date +%Y%m%d-%H%M%S)"
bash run_g541.sh "${site[@]}" --mode graph --high-load "$cap" --smoke --dry-run
bash run_g541.sh "${site[@]}" --mode graph --high-load "$cap" --smoke
```

核对 `D_max_seqs=48 D_budget=512 D_KV_MiB=1872`。冒烟与正式使用相同的 7 个图形和同一 KV 预算，第一批就是 48 路。实际顺序为 48、4、1、1、4、48。先确认终端有 `G541_SMOKE_REVIEW`、顶层有 `summary.json` 和校验清单。成功的 REVIEW 仍返回 1，异常也可能返回 1，分开执行两轮。

## 2. 冒烟通过后再跑正式档

```bash
export OUT="/workspace/m0/pcp-results/g541-high${cap}-graph-$(date +%Y%m%d-%H%M%S)"
bash run_g541.sh "${site[@]}" --mode graph --high-load "$cap"
```

48 路正式档共 49 次，测 1、4、16、24、32、40、48 路。每档预热 1 次、正式 6 个种子。同一部署内判断拐点，原来的 1、4、16、24 路用于检查基线变化。因为 D 端预算和捕图配置已改变，不把两次运行的数据直接拼成一条曲线。

出现 `G541_REVIEW` 后，将末尾列出的 `.sha256` 和所有 `.json.xz.partNN` 或未分卷的 `.json.xz` 推至 `pcp/results` 新目录，如 `g541-high48-graph/`。文件名前缀沿用 G5.41，勿覆盖首轮。若冒烟失败，保留本机服务日志，回传顶层 `summary.json` 和 `failure.json`。离线复核见 [G541.md](G541.md#回传及离线复核)。

## 3. 显存预算与回退

每条流输入 256 token、生成 128 token，三个 128-token KV 块足够覆盖整条流，另留 12 块。每块 12 MiB。下表只计算 D 卡 KV，权重、图缓存、运行时和临时张量另占显存。

| 最大并发 | D 卡 KV 块 | D 卡 KV (MiB) | 相对首轮新增 (MiB) | 图模式正式次数 |
|---:|---:|---:|---:|---:|
| 24（首轮） | 84 | 1008 | 0 | 63 |
| 32 | 108 | 1296 | 288 | 35 |
| 40 | 132 | 1584 | 576 | 42 |
| 48 | 156 | 1872 | 864 | 49 |
| 64 | 204 | 2448 | 1440 | 56 |

- 扩档时仅增加 D 卡可同时解码的请求数。D 卡每步 token 预算从 8192 调至 512，减少为大批输入保留的空间，保留 8192 上下文上限。每步每条流只生成一个 token。P 卡维持最多 24 条序列和 8192 token 预算，允许分批进场。D 卡只在全部流到齐且连续 73 步均为整批解码时取样。请求提前结束、被抢占或捕图不匹配会报错。
- 计时结束后才采集 `worker.npu_memory`。终端的 `min free` 为各次采样时设备空闲显存的最小值，瞬间余量可能更低。`worker peak allocated` 为该 Worker 分配器记录的峰值。两项口径不同，不能相加推算卡容量。若入场偏差接近 54 步，要先查 P 端排队及传输耗时。
- **48 路 OOM** 时先看顶层 `workers` 里是哪张卡。D 卡不足可将第一节的 `cap=48` 改为 `cap=40`，仍不足改为 `cap=32`，从新目录重新冒烟。P 卡不足应先查 P 卡上是否有残留进程。减少种子数无法降低捕图峰值。
- **64 路单独验证。** 若 48 路仍未确认重载且显存允许，再用 `cap=64` 重做冒烟。KV 还会多占 576 MiB，另有一张图和额外临时开销。64 路无自动启动。若仅最后一档吞吐增幅变小，仍需更高档位确认。
- 只在准备测助手时将两轮的 `--mode graph` 换成 `--mode eager`，并更换输出目录。高并发纯解码的结果不能直接用作 G5.40 的四卡 PCP 触发阈值。
