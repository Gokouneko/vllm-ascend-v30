# PR #19884 · Decoder 本地续写的真实 PCP 实验

**[当前实验 G5.25](G525.md)** 在 8192 token 的前缀后，交替追加 4096 和 8192 token。沿用 Qwen3-1.7B、固定四卡和发起卡上 16 路解码。用 `pack_g2.py --g525` 打包，执行 [run_g525.sh](run_g525.sh)。同一批进程比较本地、提前传前缀和收到续写后再传前缀的 TPOT 与最长停顿。

**[G5.24 三档前缀传输时点对照](G524.md)** 覆盖 2048、3072 和 4096，保留 [run_g524.sh](run_g524.sh) 独立运行和复核。两轮都提前唤醒协助卡。

[G5.23 首轮复核](G523-run1.md)显示，3072 四卡的两阶段合计比本地省 8.56 ms，双卡多花 9.70 ms。四卡的原始 TPOT 仅 4/12 组两次均改善。[输出复核](G523-accuracy.md)列出 6 组目标文本差异。保留 [G5.23 三档长度对照](G523.md) 供复现。

**[后续测试指导](PCP_VALIDATION.md)** 显存释放并确认后再适配 GLM-5.3。PCP 开发禁止修改 EngineCore，包括运行时替换。

**[G5.22 目标模型与输入预检，暂缓](G522.md)** 用 `pack_g2.py --g522` 打包，在目标模型所在环境运行 [run_g522.sh](run_g522.sh)。只在 CPU 读取配置和分词器，检查 2048、3072、4096 三种长度的双卡与四卡分片记录覆盖。

[G5.21 首轮复核](G521-run1.md)显示，四卡比双卡在 48 次配对中都缩短了最长停顿。计入前缀准备后，2048 四卡相对本地多花 8.12 ms，4096 四卡省下 37.27 ms。原始 TPOT 未稳定改善。[输出复核](G521-accuracy.md)记录了混步当次的可复现分叉。

**[G5.21 同输入比较双卡与四卡](G521.md)** 用 `pack_g2.py --g521` 打包，在实验机运行 [run_g521.sh](run_g521.sh)。固定发起卡上 16 路背景解码，每种续写长度都测本地、双卡和四卡，自动复核并按大小分段。

[G5.20 首轮复核](G520-run1.md)中，96 次配对的最长停顿均缩短。四卡 16 路的原始全程 TPOT 仅降低 0.104 ms，校正后降低 0.695 ms。检索题没有丢分，目标和背景仍有输出差异。

**[G5.20 固定组负载对照](G520.md)** 用 `pack_g2.py --g520` 打包，运行 [run_g520.sh](run_g520.sh)。同一次服务中交错执行 4 路和 16 路背景解码，比较本地混步与默认投影 PCP，自动复核并打包汇总。

[G5.19 离线结果](G519-run1.md)显示，三处目标分叉均在答对六位数字之后，输出仍有可见差异。8 路背景下四卡混步间隔缩短 64.58 ms，双卡缩短 6.37 ms。

**[G5.19 离线复核](G519.md)** 通过 `pack_g2.py --g519` 打包，在原实验机运行 [run_g519.sh](run_g519.sh)。使用已有日志核对分叉是否影响答案，并按混步采样位置拆解全程 TPOT，无需占卡。

[G5.18 首轮复核](G518-run1.md)显示，默认投影 PCP 相对本地混步的最长停顿在双卡和四卡分别缩短 6.71 和 64.34 ms。两种长度各 24 次配对全部改善，全程 TPOT 仍有波动。

**[G5.18 固定 AllGather 的线性投影对照](G518.md)** 用 `pack_g2.py --g518` 打包。[run_g518.sh](run_g518.sh) 在相同输入上分别重复本地混步、保留默认线性投影的 PCP 和使用 n6144 方案的 PCP，两条 PCP 路径各有独立校验。

[G5.17 首轮复核](G517-run1.md) 显示换用 AllGather 后，4096 四卡相对本地混步的最长停顿缩短 59.44 ms，2048 双卡缩短 2.69 ms。全程 TPOT 仍有波动。

**[G5.17 逐层广播与 AllGather 对照](G517.md)** 用 `pack_g2.py --g517` 打包。[run_g517.sh](run_g517.sh) 在相同输入上各测两次原生混步、逐层广播 PCP 和逐层 AllGather PCP。独立校验轮核对各卡分片顺序和内容。

[G5.16 首轮分析](G516-run1.md) 显示 4096 四卡的 24 次配对均缩短停顿，12 组输入中仅 3 组两次都改善全程 TPOT。2048 双卡的 KV 交换仍占 10.73 ms，混步接近原生。

**[G5.16 原生与逐层同步重复对照](G516.md)** 用 `pack_g2.py --g516` 打包。[run_g516.sh](run_g516.sh) 对同一输入各测两次原生和 PCP，拆开续写首 token 的等待时间，比较续写前后的背景解码。

[G5.15 首轮分析](G515-run1.md) 显示四卡 12/12 组的最长停顿和续写 TTFT 都缩短，背景平均 TPOT 仅 4/12 组改善。双卡混步接近原生，停顿仍多 1.36 ms。

**[G5.15 文件轮询与逐层广播对照](G515.md)** 用 `pack_g2.py --g515` 打包。[run_g515.sh](run_g515.sh) 在固定组与四层前缀合包上，分别测量缩短实验脚本轮询间隔和每层集中同步的效果。

[G5.14 首轮分析](G514-run1.md) 显示 4096 四卡前缀准备从 132.04 ms 降至 34.74 ms。相对原生，最长停顿缩短 20.14 ms，三轮会话只有 5/12 组更快。

**[G5.14 前缀收集与广播对照](G514.md)** 用 `pack_g2.py --g514` 打包。[run_g514.sh](run_g514.sh) 比较原生、逐页索引、连续页拼接和四层合包，独立检查前缀顺序与新增 KV。

[G5.13 首轮分析](G513-run1.md) 显示四卡续写的最长停顿在 24 对中全部缩短，前缀准备多花 131.22 ms，三轮会话多花 119.37 ms。

**[G5.13 去掉前缀调试摘要后的重复对照](G513.md)** 用 `pack_g2.py --g513` 打包。用 [run_g513.sh](run_g513.sh) 对同一输入交替重复原生和常驻 PCP，另跑完整校验。

[G5.12 首轮分析](G512-run1.md) 显示双卡和四卡的复用首 token 均回到原生水平。4096 的最长停顿在 12 组中全部缩短，三轮会话仅 7 组更快。

**[G5.12 固定组 PCP 性能对照](G512.md)** 用 `pack_g2.py --g512` 打包。[run_g512.sh](run_g512.sh) 在同输入下比较全量校验与仅省略调试回读两条 PCP 路径，另测首轮前缀准备。

[G5.11 首轮分析](G511-run1.md) 显示 4096 四卡批量校验路径的最长停顿缩短 21.03 ms，第三轮额外等待集中在约 98 ms 的全量 KV 校验区间。

**[G5.11 全量 KV 回读与复用时延](G511.md)** 用 `pack_g2.py --g511` 打包。[run_g511.sh](run_g511.sh) 在相同常驻组上比较逐项和批量校验，另附 [G5.10 离线 TPOT 分解](run_g510-review.sh)。

[G5.10 首轮分析](G510-run1.md) 显示 4096 四卡相对原生的最长停顿缩短 19.72 ms，12 组全部改善，背景 TPOT 仅 6 组改善。第三轮复用首 token 多等 104.60 ms。

**[G5.10 固定组复用 HCCL 通信器](G510.md)** 用 `pack_g2.py --g510` 打包。[run_g510.sh](run_g510.sh) 对照原生、每轮建销和固定组常驻，检查续写、复用和三轮总耗时。另附 [G5.9 离线复核](run_g59-review.sh)。

[G5.9 首轮分析](G59-run1.md) 显示四卡 n6144 混步前向缩短 25.21 ms，背景最长停顿却增加 90.69 ms。每条路径的有效检索得分均为续写 20/20、复用 18/18。

**[G5.9 跨分片检索与背景 TPOT](G59.md)** 用 `pack_g2.py --g59` 打包，[run_g59.sh](run_g59.sh) 在 1P + 4D 上对照五条路径。另附 [G5.8 离线复核](run_g58-review.sh)。

[G5.8 首轮分析](G58-run1.md) 显示两种 gate 的整批与分片对照在所测新增 KV 和输出上一致。旧原生与新整批仍有复用和背景流分叉。

**[G5.8 双卡与四卡 PCP 无补行对照](G58.md)** 用 `pack_g2.py --g58` 打包，[run_g58.sh](run_g58.sh) 在 1P + 4D 上比较两种 gate 实现、各自的整批结果和旧原生，检查 28 层新增 KV 与生成轨迹。

[G5.7 首跑与重跑复核](G57-run1.md) 发现 4096 场景的原生 gate_up 对行位置敏感。按 6144 个输出通道拆成两次原生计算，在两层回放中与 Triton 逐位一致。

**[G5.7 输出投影及 gate_up 回放](G57.md)** 用 `pack_g2.py --g57` 打包，[run_g57.sh](run_g57.sh) 在 1P + 1D 环境验证行位置、输出通道切分和显式 FP32 部分和，并复算高精度参考。

[G5.6 首轮与 G5.5 复核](G56-run1.md) 支持优先使用 Triton QKV、保留原 down_proj，剩余不匹配集中在 gate_up 与 2048 的输出投影。

**[G5.6 无补行投影回放](G56.md)** 用 `pack_g2.py --g56` 打包。先用 [run_g55-review.sh](run_g55-review.sh) 离线复核，再用 [run_g56.sh](run_g56.sh) 在 1P + 1D 上检查第 0、1 层的真实投影。

[G5.5 首轮结果](G55-run1.md) 显示两组输入使用相同 Triton 投影时，整批与分片的所测指标一致。与旧原生相比，第 1 层起仍有 KV 差异。

**[G5.5 无补行算子对照](G55.md)** 用 `pack_g2.py --g55` 打包，[run_g55.sh](run_g55.sh) 对比旧原生、新算子整批和 PCP 分片。默认 Triton，另支持 AscendC。

[G5.4 首轮分析与 G5.3 复核](G54-run1.md) 确认新增分片的首差在第 0 层 QKV 投影。D5 背景流在该层一致，只补 MLP 即可恢复该流输出，仍有新增 KV 差异。

**[G5.3 首轮结果与离线复核](G53-run1.md)** 串行重现四组差异，全部投影补行后所测新增 K/V 和 logits 与原生一致。用 [run_g53-review.sh](run_g53-review.sh) 检查最高分并列和重复性，无需 NPU。

**[G5.4 分投影对照](G54.md)** 分别验证 QKV、输出投影、MLP 的补行效果，比较第 0 层 QKV 输入、输出和送入注意力的 K/V。`pack_g2.py --g54` 同时打包离线复核与 [run_g54.sh](run_g54.sh)。

**[G5.3 精度定位](G53.md)** 复现 D7 的复用差异和三组背景流差异，比较原生重复、默认 PCP 重复、投影补行。用 `pack_g2.py --g53` 打包，运行 [run_g53.sh](run_g53.sh)。

[G5.2 首轮与离线复核](G52-run1.md) 的 8 个 PCP 并发轮次都有前向时间重叠。目标首次续写 20/20 一致，D7 的 4096 四卡组在复用时只有第一个 token 不同。D5 的 2048 双卡组有一条背景流在混步当步首次分叉。

[G5.2 固定分组并发](G52.md) 共用一个 Prefiller。8 张 D 分别验证 4 个双卡组和 2 个四卡组并发，4 张 D 可先验证 2 个双卡组并发。用 `pack_g2.py --g52` 打包，运行 [run_g52.sh](run_g52.sh)。

[G5.1 首轮及离线复核](G51-run1.md) 验证四张 D 都能发起，32 次 PCP 的 KV 回读全部通过。3072 四卡有一条背景流在混步后第 25 个位置分叉，后续共 70 个位置不同。补行后与两轮原生输出完全一致。

[G5 四卡首轮](G5-four-run1.md)通过后，[G5.1](G51.md) 使用同一套 1P + 4D 环境，核对四张 D 轮流发起与 768、1024、1536 行分片。复现实验用 `pack_g2.py --g51` 打包，运行 [run_g51.sh](run_g51.sh)。

[G5 固定分组多卡 PCP](G5.md)保留可配置长度表。 按新增长度配卡，默认 2048 用 2 卡、4096 用 4 卡。组内任意 D 可发起，原卡采样和后续解码。用 `pack_g2.py --g5` 打包，先运行 [run_g5.sh](run_g5.sh) 验证分片和 KV 回填，带回 `summary.json`。

[G4J 单步 PCP 与两步分块 PCP 对照](G4J.md)。 用 `pack_g2.py --g4j` 打包，运行 [run_g4j.sh](run_g4j.sh)，带回 `summary.json`。重点看 16 路背景下分两步能否缩短最长停顿，以及整段 TPOT 和续写首 token 延迟的变化。

[G4I 第 1 轮](G4I-run1.md) 的[原生对照](G4I.md)在混步位置 34 的 23 次原生执行中全部复现了试验 195 流 2 的完整输出。G4J 继续逐步核对混步位置和输出。

[G4H 离线复核](G4H-review.md)核对了 9 条变化流。仅试验 195 的流 2 同时满足双卡执行、混步后分叉、其他记录未复现。[G4H 第 1 轮](G4H-run1.md)记录了性能结果和离线命令。

[G4H 按混步实际负载选择 PCP](G4H.md) 使用两套新输入比较动态选择、强制双卡和两次原生混步。4096 两档双卡都能缩短停顿，整段 TPOT 仍有波动。

[G4F 离线复核与 G4G 第 1 轮](G4G-run1.md) 表明 4096 两档的最长停顿都缩短了约 11 ms，整段 TPOT 仍随顺序和时段波动。[G4G 实验方法](G4G.md) 包含 G4F 离线复核命令。

[G4F 第 1 轮](G4F-run1.md) 复核了[四种 PCP 路径和原生重复](G4F.md)。4096 两档都降低了混步耗时和最长停顿，背景 TPOT 方向相反。

[G4E 第 1 轮](G4E-run1.md) 已验证两端独立调节 MLP 投影的行数。[G4E 实验方法](G4E.md) 介绍如何回放真实输入和复核精度。

[G4D 去掉两端补行](G4D.md) 的[第 1 轮结果](G4D-run1.md)与[原生 PCP 对照](Native-PCP-run1.md)解释了为什么还要检查背景 Decode 和续写 KV。

**[原生 Prefiller PCP 精度对照](Native-PCP.md)** 通过 `pack_g2.py --native` 打包，运行 [run_native.sh](run_native.sh) 比较 PCP=1 和 PCP=2。独立使用两张卡，带回 `summary.json`。

[G4C 固定补行方案并测量 TPOT](G4C.md) 的[完整复核](G4C-run1.md)记录了执行顺序和输入对计时的影响。

[G4B 减少两端补行并复核精度](G4B.md) 用 `pack_g2.py --g4b` 打包，运行 [run_g4b.sh](run_g4b.sh) 在两端独立筛选行数。

[G4A 双卡续写精度对照](G4A.md) 用 `pack_g2.py --g4a` 打包，沿用 G4R 环境，运行 [run_g4a.sh](run_g4a.sh) 检查投影行数与两段新增 KV 的关系。

[G4R 精度复核](G4R-accuracy.md) 用 `python3 -S g4r_verify.py "$OUT" > g4r-recheck.json` 检查各阶段实际混步位置和背景输出分叉。可用 `bash run_g4r.sh --accuracy-only` 跑 28 轮专用对照。

[G4R 按负载复核 PCP 精度与背景 TPOT](G4R.md) 通过 `pack_g2.py --g4r` 和 [run_g4r.sh](run_g4r.sh) 运行完整的精度、性能校准与路由验证。

[G4 根据校准结果逐请求选择 PCP](G4.md) 通过 `pack_g2.py --g4` 和 [run_g4.sh](run_g4.sh) 对 6 种负载统一测试分段 MLP，再用独立请求验证开关效果。

[G3.4 复核背景解码精度并单独测量 TPOT](G3.4.md) 通过 `pack_g2.py --g34` 和 [run_g34.sh](run_g34.sh) 比较原生、补行、分段和解码独立计算。

[G3.3 定位 MLP 差异并验证分段计算](G3.3.md) 通过 `pack_g2.py --g33` 和 [run_g33.sh](run_g33.sh) 回放不同计算行数的第 0 层 MLP。

[G3.2 复核 16 路混步的精度差异](G3.2.md) 通过 `pack_g2.py --g32` 和 [run_g32.sh](run_g32.sh) 检查 D 端输出投影行数与背景解码的关系。

[G3.1 双卡首尾分片对照及 G3 输出复核](G3.1.md) 通过 `pack_g2.py --g31`、[review_g3.py](review_g3.py) 和 [run_g31.sh](run_g31.sh) 复核 16 路数据并比较 1 路和 8 路下的两种真实分片。

[G3 续写长度与解码并发实验](G3.md) 通过 `pack_g2.py --g3` 和 [run_g3.sh](run_g3.sh) 比较原生续写与双卡连续分片。下方单目录打包命令适用于 G1 系列。

[G2.2 常驻服务配对实验](G2.2.md) 通过 `pack_g2.py --g22` 和 [run_g22.sh](run_g22.sh) 复测 4096 个续写 token、8 路背景请求下的四对数据。

[G2.1 通信释放与背景 TPOT 对照](G2.1.md) 通过 `pack_g2.py --g21` 和 [run_g21.sh](run_g21.sh) 复测五组独立启动的服务。

[G2 混批与背景 TPOT 对照](G2.md) 在 `vllm_ascend/worker/append_pcp` 中实现混批前向。用 [pack_g2.py](pack_g2.py) 默认参数打包，运行 [run_g2.sh](run_g2.sh) 可重测原始两组对照。

[G1.2 输出投影回放](G1.2.md) 通过 [run_g12.sh](run_g12.sh) 对照真实分片的 `o_proj` 输入、逻辑权重和输出。

**要定位第 1 层 KV 差异，请直接看 [G1.1 第 0 层回放实验](G1.1.md)。** 用 [run_g11.sh](run_g11.sh) 在 D 上做单卡回放，设置 `HELPER_DEVICE=10` 后追加 B2 和真实双卡 C 对照。下面的 `launch_g1.py` 仍运行原始 G1 实验。

**先验证正确性。** 同一条 4096-token 续写先在 D 上完整执行两次，再由 D 和 H 各执行 2048 个位置。三个独立服务组都走 PR #19884 的代理、Mooncake 和本地续写。H 加载同一份 Qwen3-1.7B 权重。D 保留完整 KV、采样权和后续解码。验收包含第三轮前缀复用。

分支 `pcp/pr19884-g1` 从 `ec4665dfa` 分出，包含 PR #19884 和之前的单机实验工具。G0 的通信探针留在 `pcp/pr19884-shadow`。G1 不导入 G0。这里仅在专用测试进程中安装一次性 worker，未改变默认服务行为。

## 1. 联网 PC 下载

在已克隆的 fork 根目录执行。用显式 refspec 可兼容之前只克隆了一个分支的 PC。

```bash
git fetch origin refs/heads/pcp/pr19884-g1:refs/remotes/origin/pcp/pr19884-g1
git switch --no-track -c pcp/pr19884-g1 origin/pcp/pr19884-g1
git rev-parse HEAD
```

如果本地已经有 G1 分支，第二行改用 `git switch pcp/pr19884-g1`，再执行 `git merge --ff-only origin/pcp/pr19884-g1`。如果只需带文件去另一台设备，可以直接在 fetch 后打包，不必切换分支。

```bash
git archive --format=zip --output=pcp_live_g1.zip --prefix=pcp_live_g1/ \
  origin/pcp/pr19884-g1:examples/disaggregated_prefill_v1/pcp_live_g1
```

在实验容器解压到新的目录。**保留容器里已经跑通的 0.34.0rc1 移植、代理和 `pcp_shadow` 脚本**，包括现场使用的 `check_env.py`。无需替换平台文件或重新安装整仓。

## 2. 现场执行

在 `pcp_live_g1` 目录执行。激活之前的 vLLM / torch-npu / Mooncake 环境，保留原 HCCL 网络配置。使用单机三张空闲卡，例子沿用 P=8、D=9、H=10。模型必须是三端共享的未量化 BF16 Qwen3-1.7B 本地目录。测试期间不要接入其他流量。

三个服务组依次启动和关闭。D 需要额外的临时计算空间，包括约 448 MiB 的待提交 KV。H 单独加载模型并使用独立单卡 vLLM 引擎。每组保存约 448 MiB 的 KV，结果盘建议至少空出 3 GiB。不要把结果目录放进 Git。

```bash
npu-smi info
MODEL=/models/Qwen3-1.7B
EXP=/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/pcp_shadow
OUT=/workspace/m0/pcp-results/g1-$(date +%Y%m%d-%H%M%S)
ARGS=(--exp-dir "$EXP" --model "$MODEL" --p-device 8 --d-device 9 --helper-device 10 --out "$OUT")

python3 launch_g1.py "${ARGS[@]}" --dry-run
timeout -k 60s 7200s python3 launch_g1.py "${ARGS[@]}"
```

把 MODEL 改为实际路径，使用 Bash。每次正式运行指定新的 OUT。预演只打印命令。默认 HTTP 端口为 19000 至 19002，KV 基准端口为 36000，独立通信端口为 29587。若冲突，用 `--port`、`--kv-port`、`--link-port` 分别调整。H 的会合地址是本机回环地址。服务默认启动超时为 900 秒，每轮请求超时为 600 秒。

## 3. 判断结果

**先看 `$OUT/report.json`。** 文件汇总三个服务组的请求 ID、前缀命中、D/H 各层计算量、通信量、输入输出哈希、数值误差和首个差异。可直接把这个文件带回分析。原始 `.bin` 文件留在实验机，包含模型中间数据。需要离线重算时，在有 NumPy 的环境运行 `python3 g1_verify.py "$OUT"`。

| 状态 | 含义和处理 |
| --- | --- |
| `G1_PASS` | 两组对照都通过严格校验，退出码 0，产生 `SUCCESS`。再考虑混合批次性能实验。 |
| `G1_REVIEW` | 生成结果一致，但前缀 KV 摘要、新增 KV 或 logits 有数值差异。退出码 1。先看 B1_vs_B2 自身波动，再定位 B1_vs_C 首个分歧。 |
| `G1_FAIL` | 运行、证据、路由、首 token 或后续生成不符合要求。退出码非零。检查失败阶段和日志。 |

数值检查按位比较 BF16 新增 K/V 和转成 FP32 的首个 logits。报告逐层最大绝对误差、相对 L2 和首处差异。`first_difference` 的 KV 下标依次为 K/V（0/1）、后缀内位置、KV 头、通道。位置加 8192 得到绝对位置。前缀只比较按逻辑顺序计算的哈希。任何缺失的实算证据都不能算通过。

### 离线分析 G1 的数值差异

将 [g1_diagnose.py](g1_diagnose.py) 单独复制到保留原始结果的机器。只需 Python 3 和 NumPy，无须启动模型或占用 NPU。传入一到两个不同的 G1 结果根目录，下面用两个示例路径。

```bash
python3 g1_diagnose.py \
  /workspace/m0/pcp-results/g1-01 \
  /workspace/m0/pcp-results/g1-02 \
  --out g1-detail.json
```

每个目录需保留状态为 `G1_PASS` 或 `G1_REVIEW` 的 `report.json`、B1/B2/C 各自的 `worker.json` 和 `requests.jsonl`，以及 B1 和 C 各自的 `layer-00.bin` 至 `layer-27.bin` 与 `logits.bin`。仅有汇总 JSON 时无法还原每半段的误差。请选择尚不存在的输出文件。

- `runs[].per_half` 和 `runs[].layers` 把 B1 对 C 的误差分为 D_K、D_V、H_K、H_V。重点比较 D 最后 128 个位置、H 最前 128 个位置与各自内部区域。
- `runs[].logits` 记录首步前两名及其分差，`runs[].outputs` 统计每轮不同的 token 数量。
- 传入两次实验且续写输入和前缀 KV 哈希都相同时，`repeat` 会逐字节核对两次 C 组的新增 KV 和首步 logits。

脚本只生成诊断文件，保留原验收结论。带回 `g1-detail.json` 即可分析，无需传输原始张量。

两次实机运行的结论见 [G1 数值复核与 G1.1 单卡回放方案](g1-detail-review.md)。[逐层误差 CSV](g1-detail-layers.csv) 列出了 D、H 各自的 K/V 误差和分界附近的统计。两次运行都得到 `G1_REVIEW`。

### 失败定位

- 首先检查 `preflight.log` 和所在组的 `prefiller.log`、`decoder.log`、`proxy.log`。预检失败、外部中断或启动前报错时可能尚无 report。
- `skipped.json` 表示未满足准入条件，原路径仍可能完成请求。若没有 `entry.json`，核对自定义 worker 是否生效、是否实际命中 8192，以及 D 是否在该组目录启动。
- C 组额外看 `helper.log`。有 `ready.json` 表示 H 已加载模型，有 `open.json` 表示 D 已校验本步位置并请求建链。若未生成 `helper.json`，先看两端日志中的第一个异常。
- H 失联、通信或缓存写回失败后，终止本次隔离实验，禁止继续复用这组 KV。启动器会尝试关闭本次实验的进程组。外部超时后按各组 `pids.json` 和 `npu-smi info` 核实清理，再使用新目录重试。

## 4. 计算路径与验收细节

三组都使用同步调度、eager、block 128、TP=DP=原生 PCP=1、预算 8192、单会话、无背景流、无推测解码。每次从头启动，种子固定为 19884，每轮贪心生成 32 个 token。原始脚本的 `S` 标识仅用于保留调度诊断，G1 的 B1/B2/C 区分实际执行方式。

| 轮次 | 输入长度 | 预期路由 | 核验目标 |
| --- | ---: | --- | --- |
| prime | 8161 | 普通 P/D | 首轮加上 31 个已有 KV 的生成位置，形成 8192 前缀 |
| append | 12288 | decoder_local | 8192 命中，剩余 4096 完整调度。只有 C 在这一步分片 |
| reuse | 12416 | decoder_local | 包含前轮完整生成，实际复用 12288 个位置，走 D 原路径补算 128 |

1. [启动器](launch_g1.py)和[检查器](g1_verify.py)关联客户端 ID、响应 ID 和 worker 请求，逐轮校验路由、无回退、输入哈希、32 个输出 ID 和下一轮历史。三个服务组分别记录实际输入，若前轮已分歧，后轮输入也会被标出。
2. [D worker](g1_worker.py)只接受与客户端完整提示哈希匹配、无同批请求的本地续写。调度器维护全部 4096 个位置和 D 的完整槽位。B1/B2 用原模型直接前向。C 在模型入口切分，D 仅计算位置 `[8192,10240)`，H 仅计算 `[10240,12288)`。每层记录 D 的 QKV 投影行数和 H 的实际 query 行数。
3. [分片代码](g1_split.py)在两侧保留原模型的投影、归一化、绝对位置 RoPE、MLP 和输出层归一化。在选中步骤里临时接管 attention，按 D 真实块表取历史 K/V，使用右对齐的因果 FIA。H 的 query 可见完整历史、低半段和高半段截至自身的位置。两侧不共享物理块号。
4. [H worker](g1_helper.py)和[独立 HCCL 链路](g1_link.py)执行 58 次有序广播。先发后半段输入 ID，每层 D 发前缀和低半段 KV，H 发高半段 KV。最后 H 发回归一化后的末位隐藏状态。D 发出 1120 MiB 加 16 KiB，接收 224 MiB 加 4 KiB。包含 896 MiB 冷前缀，无热缓存假设。
5. D 收齐所有层后才按原槽位提交完整新增 KV，逐层从真实缓存读回并核对。逻辑输出保留 4096 行，H 只回传末位，其他无人消费的高半段行置零。D 检查原采样器只取该末位，由原模型计算 logits 并采样。此实现不适用于 prompt logprobs、池化、并发请求或需要完整隐藏序列的任务。

该实验采用同步通信、完整前缀拷贝、逐层读回和磁盘快照。**不要用本轮耗时估算 TPOT 改善。** 下一阶段才测试背景解码、混合调度步和热前缀。

## 5. 开发自测

在含 PyTorch 和 NumPy 的环境执行，测试会复用相邻或现场默认路径下的 `pcp_shadow`。无需 NPU。小模型数值测试用两路 CPU 计算和非连续物理页，对照按行计算的完整因果注意力。NPU 算子、HCCL 和 vLLM 服务兼容性需要现场验证。

```bash
python3 -m unittest discover -s . -p 'test*.py' -v
```
