# 第 4 期：PCP 与 DCP 详解

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（四）：PCP与DCP详解** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 29 分 48 秒**（5388 秒） |
| 上传日期 | **2026 年 6 月 17 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1W1L96KEf5 |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1rB8y5eBGRJDa3SXaHo_U1FjKaeUjEeMw)。封面：**vLLM DCP & PCP 技术分享**，日期 **2026.05.30**，左上角 vLLM × Ascend |
| 主讲 | **邱纯硕**：vLLM PCP 特性核心贡献者，**华为昇腾**。课件署名与 RFC `vllm#25749`（GitHub `@pisceskkk`）一致 |
| 相关 PR / RFC | DCP：`vllm#23734`，最初由 **@youzhedian（ChaoHong / 月之暗面，转写为「朝红老师」）** 贡献，邱纯硕后续做了其他后端适配与维护。PCP：RFC `vllm#25749`。后文优化还有 TPA `vllm#34444`、动态 CP `vllm#29295` |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方 29 页课件核对术语、公式、适配表和数字。转写常把 Prefill / Decode / KV Cache / AllGather / GQA / MLA / interleave / virtual block 听错，下文已按课件改正；无法确定处会标明。
- 时间戳为 `[时:分:秒]`。关键图解已把官方课件页复制到 `slides/04_ppt_XX.jpg`（与课堂投影一致）。课件里有多页可交互示意（调节 interleave / PCP size），笔记只保留能说明规律的代表页。

## 这一讲先要认识的术语

- **CP（Context / Sequence Parallel，上下文或序列并行）**：在序列维上切分计算或存储，而不是只在模型宽度（TP）或副本（DP）上切。
- **PCP（Prefill Context Parallel）**：对 **prefill 的输入序列**做切分，目标是降低 **TTFT**（Time To First Token，首 token 时延）。
- **DCP（Decode Context Parallel）**：对 **KV Cache 按序列维切分**，去掉多卡之间的冗余存储，提高最大上下文和吞吐。
- **TTFT / TPOT**：首 token 时延；每个输出 token 的时延（Time Per Output Token）。
- **virtual block（虚拟块）**：把同一个 DCP / CP 组里各卡上对应的物理 block 合成一个逻辑块，方便按序列长度分配，以及做 **prefix caching** 命中。
- **interleave size（交错粒度）**：连续多少个 token 才换到下一张卡。为 1 就是逐 token 轮询；等于 `block_size` 时，同一 block 里的 token 更集中，有利于 PD 分离整块传输。
- **slot mapping**：token 落到本卡 KV Cache 的哪一个槽；不属于本卡则填 **-1**。
- **GQA / MLA**：分组查询注意力；DeepSeek 一类的多头潜在注意力（KV 被压缩，各卡上 KV 更冗余）。
- **TPA（tensor-parallel-size-attention）**：把 `q_proj` 的切分从 TP 改成 TP/DCP，少做一次 AllGather。
- **动态 CP**：按请求长度选择 CP=1 的普通 DP 通路，或更大的 CP size，并在超长时从 CP=1 迁到 CP>1。

---

## 开场与 CP 总览 `[0:00:00]` – `[0:01:35]`

![封面：邱纯硕，华为昇腾](../slides/04_ppt_01.webp)

*官方课件第 1 页。标题 vLLM DCP & PCP 技术分享，分享人邱纯硕，vLLM PCP 特性核心贡献者 @华为昇腾，2026.05.30。*

目录五部分：① CP 特性总览；② vLLM DCP 特性；③ vLLM PCP 特性；④ 部署场景；⑤ CP 特性优化与拓展。

![一句话总览：PCP 切 prefill 输入，DCP 切 KV Cache](../slides/04_ppt_03.webp)

*官方课件第 3 页。**tl;dr——PCP 对 prefill 的输入序列进行切分，降低 TTFT；DCP 对 KVCache 进行序列切分，消除冗余存储，提升最大长度与吞吐。** 图左侧把输入 QKV 切成 QKV0–QKV3，分给不同 PCP rank；每个 PCP rank 内部再按 DCP 把 KV 存到不同卡（如 PCP rank0 上的 DCP rank0 / rank4）。右侧把各段局部输出 OO'、OO''… 汇总成完整 O0。*

他开口就用这张总图：PCP 主要是 **prefill 阶段的序列并行**，把输入 QKV 切成多个 chunk，交给不同 PCP rank；DCP 虽然名字带 decode，但核心是 **把 KV Cache 按 DCP rank 切到各卡上**，消除冗余存储，提高 KV 利用率，从而支撑更长序列、提高整体吞吐。`[0:00:01]`–`[0:01:35]`

---

## 第 1 章 DCP：怎么存 KV，以及为什么要改 Block Table `[0:01:35]` – `[0:09:28]`

DCP 最初由月之暗面的 ChaoHong 老师通过 `vllm#23734` 贡献进来。因为 DCP 主要切 KV，**在不考虑 chunked prefill 的纯 prefill 里，它并不改变 prefill 的计算过程**，只改变「拿到 slot mapping 去存 KV」这一步。DCP 会改 **slot mapping 和 block table**。`[0:01:35]`–`[0:02:08]`

![DCP Prefill：计算仍用完整 QKV，存储按序列交错切开](../slides/04_ppt_05.webp)

*官方课件第 5 页。序列经 Embedding 得到 Q(seq, h)、K/V(seq, h_c)，送进 Attention，得到 O(seq, h/tp) 以及 query_LSE。真正改变的是红色的 **slot mapping**：KV Cache 以 interleave 方式存成 `KV (seq/dcp, h_c)`，图注为 save KV Cache with interleave style `(seq/dcp, h)`。*

图中横向是 embedding / head 维，竖向是序列维。一个 3×3 的示意请求会按 DCP 维从序列上切开，存到不同卡的 KV Cache。`[0:02:08]`–`[0:02:42]`

### Virtual block：把一组卡上的 block 合成逻辑块

他当场用草稿动画说明：在 vLLM 原本的 block table 里，**每个 rank 都维护一份镜像的、按 token 粒度映射的 block table**。没有 DCP（也不考虑后来那些稀疏 KV）时，各卡上的 block table 就是镜像关系。引入 DCP 后，不同卡存的是不同 token，为了方便管理，引入 **virtual block**：把同一个 DCP / CP 组里的 block 合成一个虚拟块，**对应的 block size 也按组扩大**。这样按上下文长度分配 block 时，能准确分配「本张卡真正会用到的物理 block」；做 prefix 命中时，也能更精确地命中整个 virtual block 里的前缀。`[0:02:42]`–`[0:04:13]`

![virtual block 与 slot mapping 示例（interleave=4）](../slides/04_ppt_06.webp)

*官方课件第 6 页。标题：引入 virtual block 概念处理跨设备 block 管理，主要影响 **block 分配、prefix caching 命中**。左侧各 rank 的 Block Table 通过 virtual block 对齐到右侧按 `cp_kv_cache_interleave_size` 交错后的存储。公式写在图上：`floor(token_id / interleave_size) % CP_size == rank`。下方 Slot Mapping 示例里，本卡有值、非本卡为 **-1**。本页交互控件把 interleave 设为 4。*

### 从「逐 token 轮询」到按 interleave 集中存放

最早的方案是 **按 token 轮询**：token 0 在 0 卡第一个位置，token 1、2、3 依次往后，再从 4、5、6 继续。实现简单，下标取模就能算出来。但在 **PD 分离**里，传输是按 **整个 block** 走的。举例：16 个 token、`block_size` 也是 16，理论上可以都放在同一张卡的同一个 block 里；若按 token 轮询，就会散落到 4 个 block 上，**增加 PD 通信，还造成浪费**。所以后来引入 **CP KV interleave size**，主要给 PD 分离用：打开 PD 时，倾向于把 interleave size 设成 **block_size**，尽量把前面的 token 填满同一个 block，空的 block 就不必传。`[0:04:13]`–`[0:06:49]`

改了 token 在 block 上的分布之后，必须同步改 slot mapping：先算出原来的位置，再按 interleave size 取模；若在本卡，写入它在本卡 block 里的位置，否则写 **-1**。后续后端存 KV 用的就是这份映射。`[0:06:49]`–`[0:07:56]`

![interleave=1：粒度最细的逐 token 轮转](../slides/04_ppt_07.webp)

*官方课件第 7 页。interleave size=1 时，每个 token 轮转到下一个 rank，粒度最细。对比默认的 4，可看到 virtual block 里的归属被打散。*

![interleave=16：同一 block 内更集中](../slides/04_ppt_08.webp)

*官方课件第 8 页。interleave size=16 时，每 16 个 token 才换 rank，粒度最粗，同一 block 内 token 更集中。这正对应他建议在 PD 分离里把 interleave 设成 block size 的动机。*

课件后面还有交互页，可调 token 长度、DCP size、interleave，观察每卡 token 数和 slot 表（例如 DCP=4、interleave=4 时每卡 16 token；DCP=2 时每卡翻倍到 32；interleave=1 时变成严格 round-robin）。规律就是上面那条取模公式。

纯 prefill 的计算流程基本不受影响：当前完整的 QKV 仍在本卡算，跟「KV 存成什么样」关系不大。Chunked prefill 的方案他放到 decode 之后讲。`[0:08:27]`–`[0:09:28]`

---

## 第 2 章 DCP Decode：GQA 走 AllGather Q，MLA 更倾向聚合 KV `[0:09:28]` – `[0:23:32]`

对 KV 做了切分之后，decode 时 **当前卡的 Q 看不到全部 KV Cache**，所以 decode 流程有两处比较大的修改。先从 GQA 后端讲起。

### 一个硬约束，也是 DCP 的立足点

**DCP size × KV head 数要小于 TP size**（他口头是「DCP 的 size 乘以 KV size 要小于 TP size」）。立足点是：GQA 里 KV head 常常是 2/4/8，一旦 **TP 大于 KV head 数**，就会有多张卡存一份相同的 KV，造成冗余。MLA 更严重——KV 被压缩后，**几乎在所有卡上都是冗余的**。MLA 在 KV Cache 里可以理解为 KV head 等于 1，所以不单独再画一套。`[0:09:29]`–`[0:10:31]`

### GQA 路径：先让 Q head 的切分跟 KV head 对齐

现场例子：TP=6、DCP=3、模型 KV head=2。存 KV 时，前三张卡共享同一组 KV head、在序列维切开，后三张卡是另一个 DCP 组。Q 的 head 通常更多，会按完整 TP=6 切开，于是「当前这张卡的 Q 虽然和本卡 KV head 能对上，但只能读到一部分序列上的 KV」。要想用到其他部分的 KV，就得让其他卡也拿到对应的 Q head。因此第一步是在 DCP 组里做 **DCP AllGather（Q head）**，让 Q 的切分逻辑和 KV head 一致。`[0:10:31]`–`[0:12:40]`

随后做一次正常的 Attention，返回 **LSE**（online softmax 的中间状态），得到「某个 Q head 对部分 KV 序列」的结果。再在 DCP 组里做 All2All / 按 head reduce-scatter 一类通信，把各卡的部分结果和 LSE 聚起来，经过 **correct_attn** 修正，得到完整的 O。

![DCP Decode 方案（TP=6，DCP=3，kv_head=2）](../slides/04_ppt_12.webp)

*官方课件第 12 页。流程：各 TP 上的 Q(1, h/tp) —DCP.AllGather(Q head)→ Q(1, h*dcp/tp) → 与 `KV(seq/dcp, ceil(h_kv/tp))` 做 Attention（图注：k_up for MLA or tensor broadcast for GQA）→ O' 与 LSE → DCP Group All2All（seq allgather、head reduce-scatter）→ correct_attn → O(1, h/tp)。KV Cache 仍按 slot mapping 以 (1/d, h/tp) 的形态存放。*

### Chunked Prefill：MLA 与 GQA 是两套实现

纯 prefill 几乎不用动计算；一旦是 **chunked prefill**（长预填分块），当前 chunk 的 Q 还要和已经缓存的历史 KV 做注意力，就必须把「不在本卡的那部分历史」补回来。MLA 和 GQA 走了不同路径。

![DCP ChunkedPrefill：MLA 路径](../slides/04_ppt_13.webp)

*官方课件第 13 页。当前 chunk 自己做 Attention，得到 query_O 与 query_LSE；同时对 KV Cache 做 **DCP.AG KV（沿序列维）**，再 `reorg_kvcache`，与 AllGather 过的 Q(head) 做 Attention，得到 ctx_O / ctx_LSE，最后 **merge_attn_states** 合成 O。右下角画出 workspace 里 local_gather、跨 DCP0/DCP1 的 allgather 与 reorg_kvcache。存储仍是 interleave 风格的 `(seq/dcp, h)`。*

他补充：不同卡上缓存的 KV 长度可能不一样，算子又不太支持在某种格式里直接插空洞，所以会做一次 **unpad / ipad 一类操作**，把中间的 pad 去掉，变成紧密连续的格式，再和本卡 Q 算 Attention。然后 **一轮轮迭代**，得到所有上下文部分的 out 和 LSE，再与当前 Q 的结果合并，得到 MLA 的完整结果。思路是：**存储上分块，计算上仍保持对全量 KV 的计算。** `[0:20:28]`–`[0:22:00]`

![DCP ChunkedPrefill：GQA 路径](../slides/04_ppt_14.webp)

*官方课件第 14 页。GQA 更接近 decode：存储和计算都在 KV 上做了切分。当前 chunk 先本地 Attention 得到 query_O / query_LSE；再 DCP.AllGather(Q head)，并用 **tensor broadcast** 拿到 `KV(ctx_seq/dcp, h*dcp/tp)`，算出 ctx_local_O / LSE，经 `cp_lse_ag_out_rs` 得到 ctx_O / ctx_LSE，再 `merge_attn_states`。*

这就是当时 vLLM 里 DCP 的厂商实现全貌：prefill 怎么存、decode 怎么分块算再聚合，chunked prefill 在 MLA / GQA 上分两套。`[0:22:00]`–`[0:22:32]`

支持情况（口头，与后面的适配表一致）：已经支持相对「普通」、没有特殊结构的模型，例如 **Qwen3、DeepSeek V3.1**；**DeepSeek V3.2、V4，以及 Qwen3.5 这类混合线性模型**当时还没有完全支持，有相关 PR 但还没合入主线，欢迎一起贡献。`[0:22:32]`–`[0:23:32]`

### 这一段的问答

- DCP 是不是主要为了省显存、降低不同卡上的占用？两方面都对：固定每条请求的上下文和请求数量时，可以让 GPU 占用更低；**显存固定时，则可以推进更长的序列**。但会带来额外通信。`[0:23:50]`–`[0:24:52]`
- decode 的 TPOT 实测：**短序列会劣化**；一般来说 **序列长度超过 128K 才会在 TPOT 上有收益**。更短的序列要谨慎开。`[0:24:52]`–`[0:25:25]`

---

## 第 3 章 PCP：对 prefill 输入做「首尾拼接」切分 `[约 0:36:00]` – `[约 1:12:00]`

![PCP 特性扉页，RFC #25749](../slides/04_ppt_15.webp)

*官方课件第 15 页。vLLM PCP 特性，RFC – vllm#25749，@pisceskkk（邱纯硕 @华为昇腾）。*

因果注意力下，越靠后的 token 计算量越大（要看的历史更长）。如果只按前半 / 后半切开，各 PCP rank 的负载会严重不均。因此采用 **首尾拼接**：每个 rank 拿一段「前面的 head」再加一段「后面的 tail」，让计算量尽量齐。

![PCP 序列切分与 head / tail 掩码](../slides/04_ppt_17.webp)

*官方课件第 17 页。切分逻辑在 `cp_utils.py:PCPManager` 中处理，涵盖 `query_lens`、`kv_lens`、`positions` 等序列属性，以及 `q_head_idx` / `q_tail_idx` 偏移。左侧用 chunk0–chunk5 画出不均衡的 Computational load；右侧把 query 拆成 q_head 与 q_tail，配上 `k_head_mask` / `k_tail_mask`。*

![PCP size=2 时的首尾拼接示例](../slides/04_ppt_18.webp)

*官方课件第 18 页。两条长度为 8 的请求，PCP size=2。P0 被切成：rank0 拿 P0:0,1 与 P0:6,7；rank1 拿 P0:2,3 与 P0:4,5。拼起来后，rank0 上是 `P0:0 P0:1 | P0:6 P0:7`，rank1 上是 `P0:2 P0:3 | P0:4 P0:5`。P1 同样处理。这就是「首尾拼接」的最小例子。*

PCP size=4 时，长度为 8 的序列会被切成 4 份，每 rank 只各拿 2 个 token（例如 rank0 拿 P0:0 与 P0:7）。请求长度不等时，短请求会在尾部 **PAD**（例如长度 8 与 3、PCP=2 时，短请求先 pad 到 4 再切）。这些在课件第 19、20 页的交互示意里可以调参数观察。

### 通信组怎么排

![PCP / TP / DCP 通信组](../slides/04_ppt_16.webp)

*官方课件第 16 页。示例 PCP size=2、TP size=4、DCP size=1，共 8 卡。公式：`rank = pcp_rank * TP + tp_rank`，`flat_idx = tp_rank * PCP + pcp_rank`，`dcp_group = floor(flat_idx / DCP)`，`dcp_local = flat_idx % DCP`，`total_ranks = PCP * TP`。蓝色虚线框是 TP 通信组，红色实线框是 DCP 通信组；还有按 tp 划分的 PCP 组（如 PCP group (tp0) = r0,r4）。PCP 组由相同 TP rank、跨 PCP 切片的卡组成。*

### Prefill / Decode / Chunked Prefill 数据流

![PCP Prefill（含 MLA 与另一侧路径）](../slides/04_ppt_21.webp)

*官方课件第 21 页。示例 PCP(tp=6, pcp=2, dcp=12, world_size=tp*pcp=12)，MLA Prefill 且不做 chunked prefill。本地只有 `K,V(seq/pcp, h_c)`，经 **PCP Group AllGather** 得到完整序列维的 KV，再 `K_up`，Q 走 `Q_up`（head-tail style）后做 Attention，输出 `O(seq/pcp, h/tp)`；KV 仍按 interleave 风格写入 Cache。右侧是另一条更「直接 AllGather KV」的示意路径。*

![PCP Decode](../slides/04_ppt_22.webp)

*官方课件第 22 页。PCP(tp=6, pcp=2, dcp=3) 的 decode：先 **Partial TP Group AllGather（q head）**，与切分后的 KVCache 做 Attention，得到 O' 与 LSE，再 **DCP Group AllGather**，并结合 **PCP AG + PartialTP A2A**，最后 `correct_attn` + PartialTP ReduceScatter，还原 `O(1, h/tp)`。图注：k_up for MLA，dcp.ag for MHA。*

![PCP + chunked prefill：AllGather Q 与 AllGather KV 两条路](../slides/04_ppt_23.webp)

*官方课件第 23 页。左边是 **AllGather Q**：把部分 Q 补成 full Q，再分别与当前 KV、历史 KV 做 Attention，用 `correct_attn` 合并。右边是 **AllGather KV**：把历史 KV 补全（可按 chunk **迭代计算** context KV，图中黑框 “iteratively compute context KV”）。他强调两条路的通信量会随序列长度翻转，需要同时保留，以便在不同长度下选更划算的一条。具体翻转点以他课上的推导 / 当时实现为准，笔记不另估一个未在课件上写出的数字。*

---

## 第 4 章 部署场景、适配进度与收益区间 `[约 1:12:00]` – `[约 1:20:00]`

![DCP / PCP 适配进度表](../slides/04_ppt_25.webp)

*官方课件第 25 页。绿点=已支持，红点=未支持，黄闪=PR 适配中。请注意这是 **2026-05-30 课件口径**，合入情况后来可能已变，跟课请再对当时主线。*

**DCP：**

|  | Chunked Prefill | APC | MTP / EAGLE | Piecewise Graph | Full Graph | PD 分离 | Qwen3 (GQA) | DeepSeek (MLA) | Qwen3.5（混合线性） | DSV3.2 | DSV4 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| vLLM DCP | 绿 | 绿 | 红 | 绿 | 黄 | 黄 | 绿 | 绿 | 黄 | 绿 | 红 |
| vLLM Ascend DCP | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 红 |

**PCP：**

|  | Chunked Prefill | APC | MTP / EAGLE | Piecewise Graph | Full Graph | PD 分离 | Qwen3 (GQA) | DeepSeek (MLA) | Qwen3.5（混合线性） | DSV3.2 | DSV4 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| vLLM PCP | 黄 | 黄 | 红 | 黄 | 红 | 黄 | 黄 | 黄 | 红 | 黄 | 红 |
| vLLM Ascend PCP | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 | 绿 |

口头与表一致：通用 GQA / 部分 DeepSeek 已经可用；混合线性、V4 等当时还在路上。昇腾侧的 PCP 在这张表上更「绿」。

![部署收益怎么理解](../slides/04_ppt_26.webp)

*官方课件第 26 页。*

**DCP 部署**

- **时延**：短序列下额外通信会带来一定劣化；**长序列（通常 128K 以上）** 因 KVCache 切分、计算更独立，可有效降低 TPOT。这与前面问答里的实测一致。
- **吞吐**：资源紧张时通过 DCP 提升 KVCache 容量，可承载更多并发，吞吐显著提升。
- **超长序列**：开启 DCP 后 KVCache 可用量大幅增长，**常见模型可在单机 A3 上推理超过 1M token 的超长序列。**

**PCP 部署**

- **性能**：中长序列（**32K～256K**）场景下，**时延优于 DP、略逊于 TP**；**吞吐优于 TP、略逊于 DP**，在 DP/TP 之间取得平衡。
- **适用场景**：当请求并发量接近系统最优吞吐时，通过 PCP 进一步降低时延，兼顾吞吐与响应速度。

---

## 第 5 章 优化：TPA 与动态 CP `[约 1:20:00]` – `[约 1:26:00]`

![TPA 少一次 AllGather；动态 CP 按长度选路](../slides/04_ppt_28.webp)

*官方课件第 28 页。*

**TPA（tensor-parallel-size-attention）**，RFC `vllm#34444`，@SungsooHa（NVIDIA）。

- 标准 TP+DCP：`hidden_states` → `q_proj`（按 TP 切）→ Q(1, h/tp) → **DCP.all_gather (dim=1)** → attn → `cp_lse_ag_out_rs` → output(1, h/tp) → `o_proj`（按 TP 切）。
- TPA 优化：`q_proj` 改为按 **TPA=tp/dcp** 切，直接得到 Q(1, h*dcp/tp)，**少一次 all_gather**，降低 KV 计算前的同步开销，再走同样的 attn 与 `o_proj`。

**动态 CP**，RFC `vllm#29295`，@Kurumi5210（**陈濛** @ICT&UCAS）。请求到达后，`CrossDPScheduler` 按序列长度判断：短序列走 **CP=1 的标准 DP 通路**；长序列在预建立的通信组里选择最优 CP size；超长请求可从 CP=1 **迁移到 CP>1**。再经 Domain 把多个 DP replica 聚成统一调度实体，`list SchedulerOutput` 做跨 DP domain 的异构调度决策，ModelRunner 把 CP 请求重排到 batch 最前（2D CUDA Graph），`CrossDPKVCacheManager` 统一管理 DP Block Pool，Attention Backend 再执行 Prefill CP + Decode CP。页脚实测：**中短序列（4K–128K）与变长场景下，吞吐和 TTFT 均优于 DP，TPOT 无明显劣化。**

---

## 第 6 章 收尾问答 `[约 1:26:00]` – `[1:29:48]`

- 社区看护用例、合入特性时，多数还是只关注大约 **7–8K** 这种能较快看出有没有效果的长度（转写为 738K / GS8K，按上下文应是较短的评测集或 7/8K 档，**具体名字以他屏幕上的用例为准**）。开发 DCP/PCP 并适配 chunked prefill 时，方案本身就很复杂；只跑一轮较短集合，能触发长 prefill 的请求很少。他们会加 **额外开关**，让尽量每个请求都触发对应特性，例如把长 prefill 的阈值参数调到每个请求都会被切开，做针对性测试。`[1:26:59]`–`[1:28:19]`
- 有人问是不是主要针对自回归模型、多模态能不能直接用。他承认对多模态了解不多，感觉 **CP 不能单纯直接套上去**，序列 / 空间维可能还需要别的方案。`[1:28:19]`–`[1:29:12]`
- 主持人说后面会有回放，并准备建学习群、把二维码发出来。`[1:29:20]`–`[1:29:43]`

课件最后一页是「谢谢 / Q & A」，再次列出 `vllm#23734` 与 `vllm#25749`。

---

## 本期工程经验

- 先分清两件事：**PCP 切的是 prefill 输入（降 TTFT）**，**DCP 切的是 KV Cache（去冗余、拉长上下文、拉吞吐）**。不要只从名字里的 Prefill / Decode 望文生义。
- 纯 prefill 的计算可以几乎不动，但 **block table、virtual block、slot mapping** 必须一起改，否则分配和 prefix 命中都会错。
- PD 分离按整块传输：不要用 interleave=1 把一个本可装满的 block 打散到多卡；**把 interleave size 设成 block_size**。
- 开 DCP 前先检查 **DCP size × KV head < TP size** 这类约束。GQA 与 MLA 的冗余形态不同，decode / chunked prefill 不要共用一套「只 AllGather Q」或「只 AllGather KV」的路径。
- 短序列开 DCP，TPOT 往往会劣化；**通常要到 128K 以上才谈 TPOT 收益**。PCP 更像在 DP 与 TP 之间找平衡，适合 **32K–256K、并发已接近最优吞吐、还想再压时延** 的情况。
- 单机 A3 + DCP，课件口径可做到 **超过 1M token** 的超长序列（常见模型）。
- 评测不要只用 7–8K 用例给长上下文特性「开光」；加开关强制触发 chunked prefill / CP，才能暴露适配问题。
- 多模态不要想当然地直接套这套 CP。TPA 用切分宽度换掉一次 AllGather；动态 CP 则按长度选路，避免短请求也吃通信税。

## 本期重点回顾

1. CP 要同时解决两个瓶颈：prefill 太长导致 TTFT 高，以及 GQA/MLA 在大 TP 下 KV 冗余导致缓存不够、上下文不够长。
2. DCP 用 **virtual block + interleave slot mapping** 管理跨卡 KV；decode 先对齐 Q/KV 的 head 切分，再 All2All / correct_attn 合成完整输出。
3. PCP 用 **首尾拼接** 平衡因果注意力的负载，通信组按 `rank = pcp_rank * TP + tp_rank` 组织；chunked prefill 保留 AllGather Q 与 AllGather KV 两条路。
4. 部署上，DCP 偏向「省显存、拉长上下文、长序列降 TPOT」；PCP 偏向「中长序列下在 DP 与 TP 之间折中时延和吞吐」。
5. 后续优化两条线：TPA 减少同步，动态 CP 按长度自适应；适配进度要以当时的主线（以及昇腾后端）为准，V4 / 混合线性等当时仍不完整。
