# G5.38 完整矩阵 `g538-run1` 失败总结：首次四卡 PCP 预热在 HCCL 通信域初始化时内存不足

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，容器暂存 `REVISION=56c1f927418c6f469cd7d662e2bed2d34c00104b`，runbook `examples/disaggregated_prefill_v1/pcp_live_g1/G538.md`
环境：Qwen3-30B-A3B BF16，vLLM 0.34.0 / vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，低显存 + Graph 模式；实际使用 **D=6,7,10,11，P=14**，端口19100 / 37000 / 31587 系列
失败结果目录：`/workspace/m0/pcp-results/g538-run1`；原始顶层摘要 `pcp-live-g538-run1-failure-summary.json`（1,177 B，sha256 `5ec8e0c7…3215d`）

## 0. 结论

**完整 G5.38 在 `G538_FAIL`、`stage=graph` 处提前终止。最早的直接异常是 D11 的 `RuntimeError: HCCL error: out of memory`：它在 trial 001 的第一次四卡 PCP 预热审计中，为 D=6,7,10,11 创建常驻 HCCL 通信域时，`PyHcclCommunicator.__init__` 的初始化 `all_reduce` 返回 OOM；此时还没有开始前缀数据传输，也没有进入四卡混步或图回放。**

这与前几轮常见的 `torch.OutOfMemoryError` / `NPU out of memory` 分配器栈不同：D11 已完成模型加载、显式 KV 池分配和 `[4,5,16,17]` 图捕获，且 trial 000 的 D11 本地 16 路 warmup 已成功；到 trial 001 由 native 切到四卡 PCP、首次打开新的 HCCL communicator 时才失败。最符合证据的解释是：**完整矩阵把发起卡显式 KV 池提高到 184 blocks（约 2.16 GiB）并保留约 0.45 GiB 图缓存后，设备剩余余量不足以让 HCCL 在通信域创建时完成内部缓冲/工作区分配。** HCCL 内部具体是哪一块分配失败、以及 collective 中是否由同组另一 rank 先不足后由 D11 收到错误，单靠当前 Python 栈不能进一步细分；但“与完整档位显存余量过窄有关”有下面多组实测对照支持，而不是图捕获、网络接口选择或模型加载失败。

当前没有完整矩阵性能结果。顶层 `summary.json` 的 `completed=[]` 表示**没有任何完整部署完成**；实际原始目录已有 trial 000 成功记录，trial 001 失败。后续应先降低峰值显存或修正通信域初始化内存开销，不应原样重跑同一配置。

## 1. 实际配置与计划

| 项目 | `g538-run1` 实际值 |
|---|---|
| 设备/端口 | `--devices 6,7,10,11 --p-device 14 --port 19100 --kv-port 37000 --link-port 31587`；`G538 order=graph total_trials=661 decode_sizes=[4,5,16,17]` |
| 规则/规模 | `rules=2048:4,3072:4,4096:4,6144:4,8192:4`，`max_model_len=16640`，D调度预算8320；计划60预热+480计时+120审计+1关组 |
| 显存计划 | `memory.owners=[6,11]`，`owner_blocks=184`，`helper_blocks=132`，`block_bytes=12,582,912`（12 MiB/128-token block），`hccl_mb=80`，`audit_reference=cpu` |
| 发起卡 D6/D11 | `enforce_eager=False`，G536Worker，捕获 `[4,5,16,17]`；显式 `--kv-cache-memory-bytes 2315255808` = **2,208 MiB（2.15625 GiB）** = **23,552 tokens**；两卡日志均显示 graph capture took **0.45 GiB** |
| 纯助手 D7/D10 | `enforce_eager=True`，显式 KV `1660944384` B = **1,584 MiB（1.546875 GiB）** = **16,896 tokens**，不捕获图 |
| 启动余量 | D11 `Initial free memory 61.13 GiB, reserved 2.16 GiB for KV Cache … skipping memory profiling`；D6 `Initial free memory 60.87 GiB, reserved 2.16 GiB`。D6 是184-block发起卡，同时也是本组可用HBM较低的卡。 |
| 显存参数的边界 | 日志明确说明给定 `kv_cache_memory_bytes` 后跳过 memory profiling、**不受 `gpu_memory_utilization` 调节**；0.975只是记录值，不能靠微调该比例缩小D卡这块KV池。 |
| 终止时状态 | `status=G538_FAIL`、`stage=graph`、`completed=[]`、`error_type=RuntimeError`。`graph/` 下有 `000-d11-u8192-B1` 与运行中的 `001-d11-u8192-C` 两个目录；`current.index=1, owner=11, background=16, suffix=8192, warmup=true, arm=split, mode=C, slot=audit, prefix_method=packed, prefix_audit=true`。 |

## 2. 失败时间线与最早根因证据

1. **服务全部健康就绪。** 顶层日志依次记录 prefiller、D6、D7、D10、D11及其proxy ready；D11的图捕获完成，trial 000/trial 001目录均正常创建。没有HCCL选网失败或模型启动退出。
2. **trial 000：D11 本地 16 路 warmup 成功。** `000-d11-u8192-B1` 已有完整 `worker.json`、`checked.json`、`g536.json`、`requests.jsonl`。`g536.json` 记录 `effective_mode=FULL_DECODE_ONLY, captured=[4,5,16,17]`；prime阶段16路 `steps=33,replays=33`，续写加入后17路 `steps=31,replays=31`、16路 `steps=57,replays=57`；`prime_tokens=1,mixed_tokens=8208,reuse_tokens=128`。`checked.json` 记录 `width=1,owner_rows=8208,reuse_hit=16384`。因此模型、本地解码、ACLGraph捕获与真实回放均工作。
3. **trial 001：首次四卡 PCP 审计预热。** `open.json` 记录请求路由 `owner=11, members=[6,7,10,11], order=[11,6,7,10], width=4, suffix=8192, shard=2048, prefix_audit=true, prefix_method=packed`；D6、D7、D10的 `join-*.json` 已形成，说明助手已加入。客户端发送该请求的单个 prime（`token=1`）时收到服务端 SSE500；`skipped.json` 直接记下 `error: HCCL error: out of memory`，`scheduled={请求ID: 1}`。
4. **D11 的最早致命异常在 08:38:34 UTC（16:38:34 CST）。** 时间线：08:38:32 `Found hccl from library libhccl.so`、`vLLM is using pyhccl`；08:38:34 EngineCore fatal。关键调用栈（由外到内）：
   `g5_worker.execute_model → g5_worker._warm → _transfer_prefix → self._trial_link() → g510_link.ResidentGroups.link → g5_link.open_comm → PyHcclCommunicator(group, device=local) → pyhccl.PyHcclCommunicator.__init__ 的 self.all_reduce(data) → hcclAllReduce → HCCL_CHECK → RuntimeError: HCCL error: out of memory`。
   这是为四卡常驻组创建通信域时的初始化 collective 失败，**不是后续packed广播64 MiB前缀时的数据分配失败**；此时前缀尚未真正开始传。
5. **其他卡只有连带/关闭日志。** D6、D7无直接分配器或HCCL致命错误；D10的 `AsyncLLM output_handler`/EngineDeadError来自owner死亡后的连带。顶层 `g2-C-…-prime … SSE error: InternalServerError code 500` 是D11 EngineCore退出的结果，不是独立根因。
6. **`diagnostics.workers[*].oom=false` 不代表这里没有内存不足。** 该字段来自失败诊断工具对日志的扫描，捕获的是PyTorch/NPU分配器 `NPU out of memory` 类标记；D11的错误文本是 `HCCL error: out of memory`，因此全为false。必须以D11原始栈为准。`workers`中的role是失败trial当时的角色，D6当时作为助手，而其`kv_blocks=184`说明它仍是高预算发起卡、也保留图。

## 3. 为什么判断与完整档的显存余量有关

| 运行 | 配置/工作量 | KV预算（发起卡） | 结果 |
|---|---|---:|---|
| `g538-smoke2`（同一替代卡组 D6,7,10,11/P14） | **41 trials 全过**，`G538_SMOKE_REVIEW`，已交付 | `owner_blocks=148` = **1,776 MiB**；helper132 | 四卡PCP、8192档、图回放、CPU审计均跑通 |
| `g538-run1`（本失败） | 完整661矩阵，首个四卡PCP预热即失败 | `owner_blocks=184` = **2,208 MiB**；helper132 | D11首次创建常驻HCCL域时 `HCCL error: out of memory` |

完整档比已成功的同卡组冒烟，每个owner多 **36 blocks = 432 MiB** KV，且D6/D11各自还保留约0.45 GiB图缓存；两卡是模型权重之外最高内存预算的进程。D11启动时HBM总可用约61.13 GiB，已在57 GiB级权重、2.16 GiB KV、0.45 GiB图和运行时之间很紧；同组D6初始可用更低（60.87 GiB）也为184-block owner。G5.36低显存成功用的是152-block owner（约1.78 GiB）并能完成完整图/通信；本轮冒烟148-block能成功，而完整184-block在第一次新增通信域资源申请时越界，量级上吻合。HCCL通信域可能有设备buffer、同步工作区或host锁定内存等多类内部申请；当前日志只给出`out of memory`返回码，未记录确切字节数，因此本报告把它定为**最可能且与对照一致的显存压力根因**，不虚构HCCL内部哪一次malloc的大小。

## 4. 建议处理顺序

1. **保留失败现场，不原样重跑。** 保留 `/workspace/m0/pcp-results/g538-run1` 的原始日志、trial000/001与顶层/子目录失败摘要。换任何重试都用新OUT，复用卡和端口前确认上轮进程已完全退出。
2. **先跑作者在 runbook 中预留的较短档子集，验证降预算是否足够。**
   ```bash
   export OUT="/workspace/m0/pcp-results/g538-short-$(date +%Y%m%d-%H%M%S)"
   bash run_g538.sh --lengths 2048,3072,4096,6144 --dry-run
   bash run_g538.sh --lengths 2048,3072,4096,6144
   ```
   此时最长档6144，`main_blocks=(8192+6144)//128+1=113`，`owner_blocks=113+3×16+7=168`，较184少16 blocks=**192 MiB**；这是runbook明确给出的OOM降档路径。它能检验“稍减KV即够”还是仍需更多余量，但192 MiB是否足够HCCL初始化需实测，不能保证。
3. **若四短档仍HCCL OOM，再缩到 `--lengths 2048,3072,4096`。** 最长4096时owner预算约152 blocks（较184少384 MiB），与已跑通的低显存owner档位相同；先取得该子集的完整有效结果，再单独处理6144/8192。不要用删减重复次数代替显存检查。
4. **若一定要覆盖8192和完整661轮：**
   - 优先使用四张初始可用HBM更高、完全空闲的die；让两张184-block owner卡都处于高余量位置，避免与外部业务或低余量卡混组。HCCL collective中的可用余量由参与rank共同约束，不能只看报错卡D11的启动可用量。
   - `HCCL_BUFFSIZE`已通过低显存计划从默认200降到80；可尝试在外部显式设更小正整数让launcher沿用（如64），但它已经是64 MiB packed广播的下限附近，只能作为次要、小幅度调参，效果不保证，需观察buffer不足风险。
   - 调整`--gpu-memory-utilization`不是有效杠杆：D侧显式`kv_cache_memory_bytes`固定了KV池且日志明确跳过按该比例分配。真正需作者侧考虑的是：在确保16路背景和最长档正确的前提下，略减owner KV保留块数/留出更多HCCL初始化余量；或在KV与图缓存占满前预先创建并复用常驻HCCL通信域，降低首次`all_reduce`时需要的一次性内存。
5. **重试判读。** 若仍失败，先看两张owner（D6、D11）原始日志在 `open_comm` 前后的HCCL报错；不要只看顶层SSE500或`diagnostics.oom=false`。若改成其他卡组，应在报告中标明硬件/端口偏差，不能与旧档直接混合；8192单独成功也只能说明该子集/部署条件，不自动替换本失败目录。

## 5. 产物与校验

- `pcp-live-g538-run1-failure-summary.json`（1,177 B，sha256 `5ec8e0c76854835b2ea127dd7ad57ac2094afc60f083a80f9c249a848fd3215d`），为实验机 `/workspace/m0/pcp-results/g538-run1/summary.json` 原文回传；含顶层状态、stage、memory plan、diagnostics.current/workers，不含凭据或原始请求内容。
- 原始顶层 `failure.json` 1,389 B，sha256 `d257ccee35f322dedc75dc05a434cca225c12f268f349e7a655ce9e857afed6b`；`graph/failure.json` 1,012 B，sha256 `a1455ca81e6bdac21eca188a8aaadc6f6dfe8f29a799cd605728989c5d9a1c56`；均保留实验机。
- 原始服务日志、trial000完整回执、trial001的`open.json`/`join-*.json`/`skipped.json`保留在实验机 `/workspace/m0/pcp-results/g538-run1/graph/`；前序冒烟证据与报告在本报告之前已独立提交到`pcp/results`。
- 结果分支：`pcp/results`；本失败报告与顶层失败摘要另行提交，不混入任何性能结论或旧冒烟摘要。
