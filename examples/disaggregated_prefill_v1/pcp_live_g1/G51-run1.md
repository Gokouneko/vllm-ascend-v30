# G5.1 首轮结果与离线复核

**D0 到 D3 都能发起固定分组 PCP。** 两轮共 64 次执行，32 次 PCP 的目标请求均与各自的单卡原生 B1 一致，新增 KV 回读 32/32 通过，后续复用命中均为 8192 加新增长度。默认配置有 4 组背景解码输出不同，集中在 3072 四卡的同一条流。全补行复测在该轮内全部一致。

依据为 [默认汇总](https://github.com/Gokouneko/vllm-ascend-v30/blob/83343597b88cb7aec52b6c26c66110eb06e90076/pcp-live-g51-run1-summary.json) 和 [补行汇总](https://github.com/Gokouneko/vllm-ascend-v30/blob/83343597b88cb7aec52b6c26c66110eb06e90076/pcp-live-g51-run1-pad-summary.json)。实验使用开发提交 `20dacdb15`，Qwen3-1.7B BF16，P8 与 D0～D3，8 路背景解码，种子 19885。每个长度由每张 D 各发起一次 B1 和一次分片 C。

| 新增 token | 卡数 | 每卡分片 | 发起卡有效行数，B1 → C | 默认输出一致 | 补行输出一致 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 2 | 1024 | 2056 → 1032 | 4/4 | 4/4 |
| 3072 | 4 | 768 | 3080 → 776 | **0/4** | **4/4** |
| 4096 | 4 | 1024 | 4104 → 1032 | 4/4 | 4/4 |
| 6144 | 4 | 1536 | 6152 → 1544 | 4/4 | 4/4 |
| 合计 | | | | **12/16** | **16/16** |

表中每对均要求目标各轮及全部背景输出一致。原报告开头把默认组通过的三个长度合计写成了 16 对，逐项核对应为 12 对。每轮另有 24 组与 D0 的同模式跨卡比较，全部一致。补交的 [G5 四卡全轮换结果](https://github.com/Gokouneko/vllm-ascend-v30/blob/4a956a19e88a71306d7629cce5fb7b0d0240388e/pcp-live-g5-four-all-run1-summary.json) 在 2048 和 4096 也通过 8/8 对，旧表的 3072 只走单卡。

## 差异出在哪里

四次首差异都落在 `bg[6].output_ids[58]`，即第 7 条背景流的第 59 个输出 token。默认组 16 × 8 对背景序列中有 4 对出现差异。四张卡复用了相同输入，不能按四个独立样本估算出错率。汇总每条流只保留首差异，后续相差多少个 token 仍需查原始记录。

3072 四卡时，发起卡保留全部 8 行背景 Decode，加本地 768 行续写，共 776 行。三张辅助卡各处理 768 行续写。开启 [投影补行](g5_worker.py) 后，每张卡按原位置把 QKV、输出投影和 MLP 的输入补到 3080 行，注意力和 KV 仍按分片处理。这个结果支持优先查投影行数及行位置。多处投影一起改动，尚不能锁定单个算子，也没有证明两轮原生输出完全相同。

目前可继续用 2048 双卡、4096 四卡作为固定分组基线。6144 四卡通过了本批样本。3072 四卡保留为定位用例，暂不改默认长度表。回读通过说明写入的数据可以正确读回，仍缺少逐层对齐原生 KV 和 logits 的证据。本轮串行执行，未验证并发组、八卡部署或 TPOT 收益。

## 下一步只做离线复核

联网 PC 在仓库根目录打包，已拿到复核包可跳过。

```bash
git switch pcp/pr19884-g1
git pull --ff-only origin pcp/pr19884-g1
python3 examples/disaggregated_prefill_v1/pcp_live_g1/pack_g2.py --g51-review
```

把包传到保留原始结果的实验机，解压到空目录。脚本默认读取 `/workspace/m0/pcp-results/g51-run1` 和同级的 `g51-run1-pad`。只用 Python 标准库，不占卡、不启动服务。

```bash
unzip pcp-g51-review*.zip
cd pcp-g51-review
bash run_g51-review.sh
```

也可在源码目录运行同一脚本。自定义路径时依次传入两个目录和一个新文件名，例如 `bash run_g51-review.sh /data/plain /data/pad review.json`。目录需包含原始 `plan.json`、`summary.json` 和各试验子目录。脚本会从原始记录重建两份汇总并核对，拒绝覆盖已有文件。将默认输出 **`pcp-live-g51-run1-review.json`** 放到 `pcp/results` 即可，保留原始目录。输出不含提示词、token ID 和模型路径。

## 如何判读复核结果

- 看 `changed_stream_pairs`。默认轮内的 `default` 应为 4，补行轮内的 `padded` 应为 0。再看 `native_repeat`（两轮 B1）和 `default_vs_padded`（首轮 B1 与补行 C），判断补行输出是否回到首轮原生序列。目标和预热前缀分别看 `target_changes`、`prefix_changes`。
- 看 `cases` 里的 `first`、`last` 和 `changed`。位置从 0 算起，`changed` 按实际不同的位置计数。`first_vs_mixed` 分别标出首差异相对各自混步发生在之前、当步还是之后。若已在混步前分叉，不应归因于本次 PCP。
- 看 `context.default`。脚本用混步序列长度、输入 token、采样结果和收包顺序匹配 8 条流，保留所有满足一一对应的候选。只有预热前缀、输入、所有流的混步位置、行槽及此前输出均可确认一致，才记 `aligned=true`。位置或槽位有歧义时保留候选，避免按请求顺序猜测。
- 看 `native_controls.same_suffix`。针对默认 C 的整条背景输出，优先比较两轮同长度的 8 次原生执行，分开看同位置、同位置且同槽，以及整批对齐后的复现次数。其余 24 次原生执行列在 `other_suffix`，只作辅助观察。[G4I](G4I-run1.md) 曾出现原生同位置也能复现的分叉。如果没有对齐样本，不能据此排除原生波动。若两轮原生一致、混步对齐且仅默认 C 分叉，再优先做发起卡单独补行和逐投影对照。
