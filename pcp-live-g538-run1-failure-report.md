# G5.38 重跑内存失败总结：五档 `g538-run1` 的 HCCL OOM 与四档 `g538-short-run1` 的 NPU OOM

日期：2026-12-29
方案：`Gokouneko/vllm-ascend-v30` 分支 `pcp/pr19884-g1`，容器暂存 `REVISION=56c1f927418c6f469cd7d662e2bed2d34c00104b`，runbook `examples/disaggregated_prefill_v1/pcp_live_g1/G538.md`
环境：Qwen3-30B-A3B BF16，vLLM 0.34.0 / vLLM-Ascend 0.34.0rc1，MooncakeConnectorV1，低显存 + Graph 模式；实际使用 **D=6,7,10,11，P=14**，端口19100 / 37000 / 31587 系列
失败结果目录：`/workspace/m0/pcp-results/g538-run1`；原始顶层摘要 `pcp-live-g538-run1-failure-summary.json`（1,177 B，sha256 `5ec8e0c7…3215d`）
四档短集失败目录：`/workspace/m0/pcp-results/g538-short-run1`；原始顶层摘要 `pcp-live-g538-short-run1-failure-summary.json`（1,234 B，sha256 `56b7f75d…96008`）

## 0. 结论

**完整 G5.38 在 `G538_FAIL`、`stage=graph` 处提前终止。最早的直接异常是 D11 的 `RuntimeError: HCCL error: out of memory`：它在 trial 001 的第一次四卡 PCP 预热审计中，为 D=6,7,10,11 创建常驻 HCCL 通信域时，`PyHcclCommunicator.__init__` 的初始化 `all_reduce` 返回 OOM；此时还没有开始前缀数据传输，也没有进入四卡混步或图回放。**

这与前几轮常见的 `torch.OutOfMemoryError` / `NPU out of memory` 分配器栈不同：D11 已完成模型加载、显式 KV 池分配和 `[4,5,16,17]` 图捕获，且 trial 000 的 D11 本地 16 路 warmup 已成功；到 trial 001 由 native 切到四卡 PCP、首次打开新的 HCCL communicator 时才失败。最符合证据的解释是：**完整矩阵把发起卡显式 KV 池提高到 184 blocks（约 2.16 GiB）并保留约 0.45 GiB 图缓存后，设备剩余余量不足以让 HCCL 在通信域创建时完成内部缓冲/工作区分配。** HCCL 内部具体是哪一块分配失败、以及 collective 中是否由同组另一 rank 先不足后由 D11 收到错误，单靠当前 Python 栈不能进一步细分；但“与完整档位显存余量过窄有关”有下面多组实测对照支持，而不是图捕获、网络接口选择或模型加载失败。

当前没有完整矩阵性能结果。顶层 `summary.json` 的 `completed=[]` 表示**没有任何完整部署完成**；实际原始目录已有 trial 000 成功记录，trial 001 失败。后续应先降低峰值显存或修正通信域初始化内存开销，不应原样重跑同一配置。

**补充（四档短集也失败，但故障形态已变化）：** 后续按 runbook 降低到 `--lengths 2048,3072,4096,6144` 的 `g538-short-run1` 已不再在D11报HCCL OOM，却在同一位置的trial 001、D6助手执行`helper_forward`时触发普通 **`torch.OutOfMemoryError: NPU out of memory. Tried to allocate 22.00 MiB`**。这次是PyTorch/NPU分配器OOM，`diagnostics.workers`把D6标为`oom=true, requested_mib=22.0, free_mib=39.02`。它证明把owner KV从184降到168 blocks（释放192 MiB）只是把故障从HCCL通信域初始化推到了助手前向激活分配，未解决完整16路的显存余量问题；详见§5。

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
| `g538-short-run1`（四档短集，详见§5） | 2048/3072/4096/6144，计划529 trials；已越过HCCL初始化，trial001助手前向失败 | `owner_blocks=168` = **2,016 MiB**；helper132 | D6 `torch.OutOfMemoryError`，请求22 MiB时仅39.02 MiB空闲/59.92 GiB已分配；D11无直接错误 |

完整档比已成功的同卡组冒烟，每个owner多 **36 blocks = 432 MiB** KV，且D6/D11各自还保留约0.45 GiB图缓存；两卡是模型权重之外最高内存预算的进程。D11启动时HBM总可用约61.13 GiB，已在57 GiB级权重、2.16 GiB KV、0.45 GiB图和运行时之间很紧；同组D6初始可用更低（60.87 GiB）也为184-block owner。G5.36低显存成功用的是152-block owner（约1.78 GiB）并能完成完整图/通信；本轮冒烟148-block能成功，而完整184-block在第一次新增通信域资源申请时越界，量级上吻合。HCCL通信域可能有设备buffer、同步工作区或host锁定内存等多类内部申请；当前日志只给出`out of memory`返回码，未记录确切字节数，因此本报告把它定为**最可能且与对照一致的显存压力根因**，不虚构HCCL内部哪一次malloc的大小。

四档短集把owner预算降到168 blocks（2,016 MiB、较184少192 MiB）后，D11不再报HCCL错误，D6也成功完成模型加载、21,504-token KV池和图捕获；但运行到助手前向激活时仍然NPU OOM。这与上表形成连续的显存压力证据：**184 blocks时卡在HCCL通信域初始化，168 blocks时通信域可建但助手前向余量不足；问题不是单一HCCL配置错误，而是完整16路/长序列下的总显存峰值超过该卡组可用量。** 普通PyTorch OOM与HCCL OOM是由不同分配层暴露出的同一类余量不足，不能只修其中一处。

## 4. 建议处理顺序

1. **保留失败现场，不原样重跑。** 保留 `/workspace/m0/pcp-results/g538-run1` 与 `/workspace/m0/pcp-results/g538-short-run1` 的原始日志、trial000/001与顶层/子目录失败摘要。换任何重试都用新OUT，复用卡和端口前确认上轮进程已完全退出。
2. **先跑作者在 runbook 中预留的较短档子集，验证降预算是否足够。**
   ```bash
   export OUT="/workspace/m0/pcp-results/g538-short-$(date +%Y%m%d-%H%M%S)"
   bash run_g538.sh --lengths 2048,3072,4096,6144 --dry-run
   bash run_g538.sh --lengths 2048,3072,4096,6144
   ```
   此时最长档6144，`main_blocks=(8192+6144)//128+1=113`，`owner_blocks=113+3×16+7=168`，较184少16 blocks=**192 MiB**；这是runbook明确给出的OOM降档路径。**实测结果：HCCL初始化通过了，但D6助手前向仍发生普通NPU OOM（§5），因此该档位不足。**
3. **进一步缩到 `--lengths 2048,3072,4096`。** 最长4096时owner预算152 blocks（较184少384 MiB），与已验证的低显存owner档位相同。该三档重试已由后续执行者以新目录`g538-3len-run1`启动，须等其结果确认是否足够；即使三档跑通，也只交付该三个长度，不自动替代6144/8192。
4. **若一定要覆盖8192和完整661轮：**
   - 优先使用四张初始可用HBM更高、完全空闲的die；让两张184-block owner卡都处于高余量位置，避免与外部业务或低余量卡混组。HCCL collective中的可用余量由参与rank共同约束，不能只看报错卡D11的启动可用量。
   - `HCCL_BUFFSIZE`已通过低显存计划从默认200降到80；可尝试在外部显式设更小正整数让launcher沿用（如64），但它已经是64 MiB packed广播的下限附近，只能作为次要、小幅度调参，效果不保证，需观察buffer不足风险。
   - 调整`--gpu-memory-utilization`不是有效杠杆：D侧显式`kv_cache_memory_bytes`固定了KV池且日志明确跳过按该比例分配。真正需作者侧考虑的是：在确保16路背景和最长档正确的前提下，略减owner KV保留块数/留出更多HCCL初始化余量；或在KV与图缓存占满前预先创建并复用常驻HCCL通信域，降低首次`all_reduce`时需要的一次性内存。
5. **重试判读。** 若仍失败，先看两张owner（D6、D11）原始日志在 `open_comm` 前后的HCCL报错；不要只看顶层SSE500或`diagnostics.oom=false`。若改成其他卡组，应在报告中标明硬件/端口偏差，不能与旧档直接混合；8192单独成功也只能说明该子集/部署条件，不自动替换本失败目录。

## 5. 四档短集 `g538-short-run1`：降KV后HCCL通过，但D6助手前向发生普通NPU OOM

### 5.1 配置与实际进展

- 重跑命令与原五档共用卡组/端口，只把档位改为 **`--lengths 2048,3072,4096,6144`**：`--devices 6,7,10,11 --p-device 14 --port 19100 --kv-port 37000 --link-port 31587 --low-memory --g538-sweep --g536-graph`；日志 `G538 order=graph total_trials=529 rules=2048:4,3072:4,4096:4,6144:4`，计划 **48预热+384计时+96独立校验+1关组=529**（按G538计划公式核算，预热按每档/负载/发起卡/3条路径覆盖）。
- 顶层 `memory`：`owners=[6,11]`、**`owner_blocks=168`**、`helper_blocks=132`、`block_bytes=12582912`、`hccl_mb=80`、`audit_reference=cpu`。D6/D11各显式 `--kv-cache-memory-bytes 2113929216` = **2,016 MiB（1.96875 GiB）** = **21,504 tokens**，比184-block版本每个owner少192 MiB；D7/D10仍132 blocks。D6日志：`max_model_len=16384`、初始可用HBM **60.88 GiB**、KV reserved **1.97 GiB**、graph capture took **0.45 GiB**；D6/D11仍为owner图模式，纯助手保持Eager。
- 服务全部就绪。trial000 `000-d11-u6144-B1`（D11本地、16路背景、6144档warmup）已生成完整worker/entry/g536/checked/requests记录；trial001进入 `001-d11-u6144-C`，`armed/entry/warm/join-10/join-7/join-6/open` 等文件已形成，说明本次四卡常驻HCCL通信域创建已通过并进入实际助手处理，与五档版在open_comm即失败不同。

### 5.2 最早根因：D11无直接错误，D6在助手前向QKV投影OOM

- **D6的最早OOM时间08:51:27.421 UTC（16:51:27 CST）**：`../torch_npu/csrc/core/npu/NPUCachingAllocator.cpp:1380] NPU out of memory. Tried to allocate 22.00 MiB`；报数：总容量61.27 GiB、**59.92 GiB already allocated/current active**、**39.02 MiB free**、**60.35 GiB reserved by PyTorch**。随后 `torch.OutOfMemoryError` 为直接根因，EngineCore在08:51:27 fatal，顶层失败文件mtime08:51:29。
- D6原始栈（关键帧）：
  `g5_worker.execute_model → g5_worker._execute_selected → g536_worker.run/_execute_selected → g5_worker._help → append_pcp.group_execution.helper_forward → qwen3_moe.forward → self.qkv_proj(hidden_states) → torch.ops.vllm.unquantized_gemm → vllm_ascend.ops.linear.unquantized_gemm → torch.nn.functional.linear → torch.OutOfMemoryError`。
  即 **D6作为助手执行PCP shard的Eager前向，在Qwen3 MoE注意力QKV线性投影申请22 MiB激活/输出工作区时失败**；这是普通PyTorch NPU缓存分配器OOM，不是HCCL、图回放或采样错误。
- `graph/001-d11-u6144-C/failed-6.json` 原文保存该 `NPU out of memory…Tried to allocate 22.00 MiB`；顶层 `diagnostics.current={index:1,owner:11,background:16,suffix:6144,slot:audit}`；`workers`字段准确报告D6：`role=helper, oom=true, requested_mib=22.0, free_mib=39.02, kv_blocks=168`；D7/D10 helper `oom=false,kv_blocks132`；D11 owner `oom=false,kv_blocks168`无直接HCCL/NPU异常；prefiller D14 `oom=false,kv_blocks161`。本次`oom=true`与旧五档版的全部false形成鲜明对照。
- 顶层 `summary.json`：`status=G538_FAIL, stage=graph, completed=[], error_type=RuntimeError`，error为SSE500 `InternalServerError`；`graph/failure.json`同一stage=matrix/current记录。SSE500仍是D6 EngineCore死亡后的客户端表现，不是根因。D6随后也只能记录EngineDead连带；没有证据指向D11、HCCL网络或模型算子数值错误。

### 5.3 含义与后续

1. **降192 MiB确实改变了最先暴露的瓶颈，但没有使完整16路稳定。** D11不再报 `HCCL error: out of memory`，四卡通信域建立且助手开始计算；可D6在需要临时激活时仍只有39.02 MiB可用块（其请求22 MiB，分配器因可用块/碎片无法满足）。因此“只减少到168 blocks”是一个部分缓解，不可把上次HCCL结论当作已经修复。
2. **两次失败应作为同一显存压力问题的两个层次记录。** 五档184 blocks：D11在HCCL域初始化 `HcclAllReduce` OOM；四档168 blocks：D11/HCCL过关，D6在助手Eager `helper_forward→qkv_proj→unquantized_gemm` OOM；共同背景是D6/D11都保留owner级大KV与约0.45 GiB图内存，D6初始HBM更低（60.88 GiB），而PyTorch已用到59.92 GiB allocated/60.35 GiB reserved，runtime激活峰值没有足够连续余量。HCCL初始化与helper激活谁先撞线取决于当前KV/图预算，不能仅靠一次降档确认安全。
3. **下一步应按§4处理：** 三档 `--lengths 2048,3072,4096` 把owner降到152 blocks（1,824 MiB，比168再少192 MiB、比184少384 MiB），这是后续执行者已启动的`g538-3len-run1`方向；其结果出来前，仅能确认五档/四档均失败。若三档也OOM，就不能再靠小幅KV调参，需要更换到可用HBM更高的空闲卡、进一步减小助手前向峰值或由作者侧调整通信域/图/KV生命周期。若只跑通较短子集，报告必须限定覆盖档位，不能称完整G5.38通过。

## 6. 产物与校验

- `pcp-live-g538-run1-failure-summary.json`（1,177 B，sha256 `5ec8e0c76854835b2ea127dd7ad57ac2094afc60f083a80f9c249a848fd3215d`），为实验机 `/workspace/m0/pcp-results/g538-run1/summary.json` 原文回传；含顶层状态、stage、memory plan、diagnostics.current/workers，不含凭据或原始请求内容。
- 原始顶层 `failure.json` 1,389 B，sha256 `d257ccee35f322dedc75dc05a434cca225c12f268f349e7a655ce9e857afed6b`；`graph/failure.json` 1,012 B，sha256 `a1455ca81e6bdac21eca188a8aaadc6f6dfe8f29a799cd605728989c5d9a1c56`；均保留实验机。
- 原始服务日志、trial000完整回执、trial001的`open.json`/`join-*.json`/`skipped.json`保留在实验机 `/workspace/m0/pcp-results/g538-run1/graph/`；前序冒烟证据与报告在本报告之前已独立提交到`pcp/results`。
- `pcp-live-g538-short-run1-failure-summary.json`（1,234 B，sha256 `56b7f75d399dd4d2a4165ed4f6061f7665a024d33d9fb80c7b573cc2e7c96008`），为实验机 `/workspace/m0/pcp-results/g538-short-run1/summary.json` 原文回传；含四档memory plan、diagnostics.current与D6 `oom=true/requested_mib/free_mib`。原始顶层`failure.json`1,388 B，sha256 `0b7a86053955fc6ccfc8c8869b1233de7b3f0d83b15f7710a37b19b11817b2b2`；`graph/failure.json`954 B，sha256 `5351688d97007a8e03fd0a468ce34440e4adcf46e5763bc363c007abdad70b64`。D6原日志、`failed-6.json`、trial000完整回执与trial001部分回执保留在实验机`/workspace/m0/pcp-results/g538-short-run1/graph/`。
- 结果分支：`pcp/results`；本报告同时记录五档`g538-run1`的HCCL OOM与四档`g538-short-run1`的NPU OOM，不混入任何性能结论或旧冒烟摘要；后续三档重试的成败另行记录，不预写为本报告结论。
