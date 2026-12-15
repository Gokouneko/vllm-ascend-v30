# PR #19884 的 PCP 通信检查（G0）和真实分片计划

**当前脚本只验证 G0 通信。** 运行一次真实本地续写时，D 仍计算全部 4096 个新 token，辅助卡 H 只收发合成数据。后文的 G1 和 G2 分别是单请求分片和混合批次性能实验的开发计划。

## 获取脚本

在联网 PC 上进入已有的 `Gokouneko/vllm-ascend-v30` 仓库，更新之前的实验分支。

```bash
git switch pcp/pr19884-shadow
git pull --ff-only origin pcp/pr19884-shadow
cd examples/disaggregated_prefill_v1/pcp_live_g0
python3 test_g0.py -v
```

如果测试容器不能访问 GitHub，只需把整个 `pcp_live_g0` 目录复制到容器，保留四个 Python 文件的文件名，在该目录执行下方命令。若只想打包这个目录，可在联网 PC 的仓库根目录执行以下命令。

```bash
git archive --format=zip --output=pcp_live_g0.zip --prefix=pcp_live_g0/ HEAD:examples/disaggregated_prefill_v1/pcp_live_g0
```

## 1. 在现有容器跑一次通信检查（G0）

维持已跑通的 PR #19884、MooncakeConnectorV1、前缀缓存和代理。保留现场的 `pcp_shadow/run.py`、`bench.py`、`check_env.py`、`report.py` 及其上级目录的代理程序。无须重装 vLLM 或整仓替换容器源码。这里会单独启动一套测试服务，勿接生产流量。

- 准备三张互不相同的空闲卡，P 做首轮预填充，D 做解码与本地续写，H 作为辅助卡。示例沿用 P=8、D=9，H=10 仅作示例。若没有第三张空闲卡，先做参数检查，不要把 H 设到正在运行的 P 或 D 上。
- 模型使用此前的本地 Qwen3-1.7B，BF16、eager、同步调度，原生 TP、DP 和 PCP 均保持 1。两侧各需额外约 224 MiB 测试缓冲区，另留出 HCCL 和校验临时内存。
- 进入原实验的 Python 环境，保留原网络配置。以下命令在 `pcp_live_g0` 目录执行，先把 `MODEL` 设为实际目录。`EXP` 应指向容器里已跑通的 [Shadow 实验](../pcp_shadow/README.md)脚本目录。沿用 0.34.0rc1 移植时保留其预检和代理版本。

```bash
export MODEL=/path/to/Qwen3-1.7B
export EXP=/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow
export H=10
OUT=/workspace/m0/pcp-results/live-g0-$(date +%Y%m%d-%H%M%S)
python3 launch_g0.py --exp-dir "$EXP" --model "$MODEL" \
  --p-device 8 --d-device 9 --helper-device "$H" --out "$OUT" --dry-run

timeout -k 60s 2400s python3 launch_g0.py --exp-dir "$EXP" --model "$MODEL" \
  --p-device 8 --d-device 9 --helper-device "$H" --out "$OUT"
```

`--dry-run` 只拼装命令。正式运行要求输出目录尚不存在。若端口冲突，可用 `--port`、`--kv-port` 和 `--link-port` 分别调整 HTTP 起始端口 19000、KV 起始端口 36000 和独立通信端口 29587。外层 timeout 用于兜底，超时后按本次输出目录的 `01-S/pids.json` 和设备状态核对进程退出情况。

### 这次实际验证什么

1. 启动器仅对 D 指定 `--worker-cls live_worker.LiveWorker`。预热一轮，正式轮跑 8 条背景解码和 1 条续写，D 预算为 8192。脚本用进程内包装复用现场测试逻辑，不改安装目录和原有脚本。
2. 仅在正式轮第一个完整调度 4096 个 token 的批次尝试建组。D 与 H 通过 StatelessProcessGroup 和 PyHcclCommunicator 建立单独的两卡通信组。D 向 H 逐层发送 28 份 8 MiB 的已知 BF16 数据。原 D 的 execute_model 保持完整执行一次。H 一次回传 224 MiB，双方逐层检查值，销毁通信组。H 不加载模型，不访问用户 KV。
3. D 记录实际 worker、runner、关键方法所在文件和签名，以及能枚举到的 attention 实现和缓存形状。对比建组前、建组后、关闭后 D 的默认组身份和并行度。最后用请求 ID 核对客户端、调度记录、worker 是否指向同一条完整续写，并核验实际前缀命中 8192、无回退、正常生成 32 个 token。

**只有 `$OUT/G0_PASS.json` 存在且状态为 `G0_LINK_ONLY_PASS` 才表示检查通过。** `SUCCESS` 只代表原启动器的冒烟测试成功。查看 `worker.runner_info` 决定现场要改的 runner。若 attention 列表为空，需查模型封装和缓存绑定点。这里未测并发重叠、逐层通信耗时或真实分片收益，整轮包含强制同步和通信初始化，不能拿 TPOT 与原 B 组比较。

失败时先看 `preflight.log`、`01-S/decoder.log`、`g0/helper.log`、`g0/worker-entry.json`、`g0/open.json` 和 `summary.json` 中已生成的文件。若连 worker-entry 都没有，先检查现场对 --worker-cls 的支持、模块导入及调度长度。若有 open 没有 worker 或 helper 结果，检查 HCCL API、端口、卡号和显存。重试用新输出目录。

## 2. 实现一次真正的分片（G1，待开发）

先固定单条本地续写、无背景、无抢占、无推测解码，保留 8192 个缓存 token 和完整 4096 个新 token。G0 的原压测器要求有背景，此处需要另加单请求正确性用例。建议开关默认关闭，按以下顺序接入。

| 位置 | 首版改动 | 如何验证 |
| --- | --- | --- |
| PR 调度器 | 在已确定命中且分配完 slot 后生成计划，记录请求、调度步、缓存版本、分界位置及目标块。逻辑预算和 KV 分配仍覆盖 4096。 | 只有未切过的完整对齐后缀入选。H 未就绪或资源不足时，写入前沿用原路径。 |
| D 的实际 runner | 将计划传至输入准备和注意力元数据构造。D 的实际 query、位置、slot mapping 只含前半段。单独保留后半段的目标 slot 和采样归属。 | 记录设备前向的真实 token 数。D 只处理绝对位置 [8192,10240)，H 只处理 [10240,12288)。 |
| 常驻 H 进程 | 加载同版本权重。冷启动先同步已提交的 8192 前缀，热命中须核验前缀身份及版本。各自维护本地块映射。 | 同一模型、绝对位置和 RoPE 约定。H 不参与 D 的默认 TP/DP 组或独立采样。 |
| 每层 attention | D 向 H 传递本层前半段 K/V，按后端实际缓存格式与旋转位置处理。H 的每个 query 可见完整前缀、D 的前半段及自身因果范围。 | 对照单卡逐层 K/V，重点核对分界两侧和后缀末位，禁止看到未来 token。 |
| 回写与采样 | H 回传后半段各层 K/V 与末位最终归一化后的 hidden state。D 按预留 slot 写回，用末位结果算 logits 并独占采样。 | 写回完成前禁止后续解码读取和前缀发布。部分写入后失败须隔离失效块，恢复到已提交状态后才可重算。 |

基线先做两次相同配置的本地执行（B/B），再与分片执行（B/C）比对。保留每层 KV 的最大误差及首个差异位置、首个 logits 误差和 top-1、32 个贪心 token 和第三轮前缀复用结果。数值容差结合 B/B 波动和参考结果确定。发生差异先定位，不能仅凭返回成功或平均一致率放行。还要覆盖 H 不可用、部分 chunk、超时、取消和旧请求回包。

通信量按 28 层、8 个 KV 头、head_dim 128、BF16 估算。每半段 K/V 为 224 MiB，冷启动 8192 前缀另需 896 MiB。G0 只覆盖两个方向各 224 MiB 的合成数据。真实版本可从逐层传输加最后集中回写起步，分开统计前缀同步、通信、等待和写回时间。

## 3. 评估能否缩短 TPOT 长尾（G2，待开发）

恢复 8 背景、4 续写和 8192 预算。此前 U=4096 的 B 组有 10/40 条续写首间隔超过 100 ms，受影响请求的中位数为 247.33 ms。诊断组 5 轮均指向第一步完成整个后缀的那条请求。第二个大混合步造成等待仍是待验证的假设。

- 第一个混合步先保持原样。出现刚出首 token、正在等待下一 token 的请求时，取同批另一条完整的 4096 后缀切分。4088、4079 等分块继续原路径。不要按客户端编号、固定步号或固定同伴数量触发。
- 预算填满时目标为 D 实算 6144、H 实算 2048，逻辑预算 8192 不变。移走 25% 的 token 不代表快 25%。结合 worker 前向、回传完成和采样时间核实因果。
- 同资源下交替 B/C、C/B，B 让 H 闲置。复用同一批随机种子，先各做 10 轮。分别记录 H 的冷启动、热命中和回退情况，保留普通 P/D 的 A 组参照。
- 主看续写和全体 TPOT p95、首间隔超过 100 ms 的比例、背景长间隔次数与最大值。同时看 TTFT、请求发出至第二个非空输出的累计时间、吞吐和失败率。首间隔缩短但第二个输出没有提前时，检查是否把等待移到了首 token 前。

## 本地自测

`python3 test_g0.py -v` 只用标准库，检查模拟通信顺序、传输错误、请求匹配、跳过预热与部分调度以及结果判定。现场 Ascend 版本和真实设备链路需要独立验证。
