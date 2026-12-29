# G5.36 在 64 GiB 卡上复测四卡 PCP

**原机已跑通 4 路冒烟。下一次直接运行 `--low-memory --graph-first` 完整矩阵。** 保留 Qwen3-30B-A3B BF16、P8、D4～7、8192 token 历史、4096 token 单步续写和每条背景流的 256 token 输入、128 token 输出。原卡继续负责采样和解码。无需修改 vLLM EngineCore 或 PR #19884 调度逻辑。

## 怎么启动

联网机在 fork 仓库根目录更新分支并打包。已有新包可跳过此步。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g536 --out pcp-g536-low-memory.zip
```

实验机在新目录解压。如果直接从仓库运行，在 `examples/disaggregated_prefill_v1/pcp_live_g1` 下从环境变量开始。沿用之前能正常加载权重的环境，按本机路径及有地址的网卡修改。确保上次实验进程已退出。

```bash
unzip pcp-g536-low-memory.zip
cd pcp-g536
cat REVISION
export MODEL=/models/Qwen3-30B-A3B
export EXP=/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow
export P_DEVICE=8
export HCCL_SOCKET_IFNAME=enp196s0f0
export OUT="/workspace/m0/pcp-results/g536-low-$(date +%Y%m%d-%H%M%S)"

bash run_g536.sh --check-model
bash run_g536.sh --low-memory --graph-first --dry-run
bash run_g536.sh --low-memory --graph-first
```

- 预演不占卡。完整计划应显示 `total_trials=370 decode_sizes=[4, 5, 16, 17]`，默认 `owners=[4, 7] owner_blocks=152 helper_blocks=132`。这轮不加 `--smoke`，冒烟只捕获 4、5，无法验证 16 路。
- Graph 部署在前。开始的 16 个预热试次覆盖两个发起卡、两档并发、原生、PCP 校验、提前准备后原卡执行及 PCP 计时路径。看到 `G536_MEMORY_WARMUP_OK mode=graph trials=16` 表示这些试次完成并通过运行时检查，后续自动采集计时数据，再启动同配置 Eager。预热通过仍需观察后续显存。
- 完成后应显示 `G536_REVIEW`，诊断退出码为 1。按[主实验指导](G536.md)将 `pcp-live-g536-run1-summary.json.sha256` 和对应压缩包或完整分段推到 `pcp/results`。用新一轮的 Eager、Graph 成对比较。旧 Eager 使用不同的通信、KV 预算和诊断副本生命周期，勿与新 Graph 合并。

## 为什么改这几项

[原机 OOM 记录](https://github.com/Gokouneko/vllm-ascend-v30/blob/f89a9ece2/pcp-live-g536-oom-report.md)显示，0.97 的 4 路冒烟确实命中解码图。完整实验中 0.97 的 Eager 在 16 路触发混步准入检查，需结合实际 KV 块数与抢占日志判因。0.975 的 Eager 已完成 185 次。图模式在 0.972、0.973、0.975 都卡在第一个四卡校验试次。失败分配的 18～66 MiB 只说明当时单次申请的大小。现有报告没有标明 OOM 发生在哪张卡，也未提供逐层峰值。

| 项目 | 低显存模式 | 原因 |
|---|---|---|
| D 卡 KV 池 | 完整实验发起卡 152 块，共 1824 MiB。纯助手 132 块，共 1584 MiB | 128 token 一块，48 层 BF16 合计 12 MiB。续写和输出约需 97 块，16 条背景流共 48 块，另留 7 块。模型长度上限保留 16384 |
| 图捕获 | 完整实验 D4、D7 捕获 4、5、16、17，纯助手保持 Eager | 按实际计划识别发起卡。D4 和 D7 轮流做助手时仍保留图。纯助手的唤醒与 PCP 分片原本就没有图回放 |
| 诊断副本 | 计时试次每层写完释放预期 K/V。独立校验和关组试次逐层存 CPU | 发起卡不再同时持有约 384 MiB 的追加 K/V 副本。真实 KV 仍驻留在设备，复用前按原物理页逐元素比较 48 层共 96 个张量。CPU 拷贝只在校验路径发生 |
| D 侧 HCCL | 两套部署的 D 进程统一使用 `HCCL_BUFFSIZE=80`，若外部已设置更小的正整数则沿用 | 打包广播每次 64 MiB。按[华为 HCCL 缓冲区说明](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/hcclug/hcclenvref_07_0005.html)，若原值为 200 MB、通信域按该变量分配，每卡该域理论少用 240 MB。实际余量以设备日志为准 |

低显存模式默认显存利用率参数为 0.975，P 卡沿用自动估算。D 卡使用 [vLLM 的显式 KV 字节预算](https://docs.vllm.ai/en/v0.34.0/cli/serve/#--kv-cache-memory-bytes)，调整比例不会同步改变 D 的 KV 块数。该参数仍可能影响启动时的可用显存检查。对齐、图缓存、通信、助手收到的 768 MiB 历史 K/V 和临时激活另占空间。不要将理论节省量直接相加当作已测得的峰值降幅。

## 若仍失败

回传新目录顶层的 `summary.json`。其中 `memory` 给出计划配置，`diagnostics.current` 给出当次试验，`diagnostics.workers` 按物理卡号记录可提取的 OOM、申请量、剩余量和 KV 块数。日志中明确记录抢占时显示 `logged`，只有混步检查报错时显示 `mixed_step_guard`。原始服务日志与请求留在实验机。

旧失败目录也可以用新包离线提取，不占卡。输入应为含 `plan.json` 和服务日志的单次部署目录。

```bash
python3 -B g536_failure.py /workspace/m0/pcp-results/g536-run2/graph > g536-run2-memory.json
python3 -B g536_failure.py /workspace/m0/pcp-results/g536-run1/eager > g536-run1-memory.json
```

工具只扫描每份日志首尾各 1 MiB。未找到 OOM 标记时仍需结合实验机原始日志确认。
