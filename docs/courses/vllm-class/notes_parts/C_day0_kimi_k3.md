# 附篇 C：vLLM day-0 Kimi K3 支持

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM day-0 Kimi K3支持：探索智能新前沿的推理边界** |
| 课件标题 | Kimi K3 in vLLM：How we build it to achieve **460 tok/s** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 32 分 31 秒**（5552 秒） |
| 上传日期 | **2026 年 8 月 1 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV11z3m63ECo |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1O2dtFnObXInFubpI-DT3klImRF5syoxU)。23 页，已复制为 `slides/C_ppt_01.jpg`–`23.jpg`。若干页以图为主，正文按可提取文字整理。 |
| 主讲 | **朱江云（Jiangyun Zhu）**、**朱泳晔（Yongye Zhu）**，均署名 @Inferact。口播里互相称「江云 / 永业」，结尾主持称「姜云老师、永叶老师」。 |
| 主持 | **汪志鹏** |
| 相关链接 | [vllm.ai/blog/2026-07-27-k3](https://vllm.ai/blog/2026-07-27-k3)；[recipes.vllm.ai/moonshotai/Kimi-K3](https://recipes.vllm.ai/moonshotai/Kimi-K3)；PR [vllm#50000](https://github.com/vllm-project/vllm/pull/50000)；RFC [#45702](https://github.com/vllm-project/vllm/issues/45702)；DSpark 权重 [huggingface.co/Inferact/Kimi-K3-DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark)。完整参考见第 23 页。 |

## 字幕与课堂情况

- 本笔记对照 **官方 23 页课件** 与 **SenseVoice 转写**（`raw/transcripts/C_BV11z3m63ECo.json` / `.srt` / `.txt`，2282 段，约 2026-12-02 21:39 CST 落盘，RTF 0.041）整理。章节时间按视频目录划分。后半场社区答疑已按口播写入，不从性能曲线像素里估读没念出的数字。
- 开场朱江云说：他和朱泳晔当时都在 Inferact，一起维护 vLLM；这次 K3 的 day-0 支持主要由他们两位承担，公司里还有其他同学一起做。朱江云先讲架构、混合缓存和前缀命中，约 `[0:40:16]` 交给朱泳晔讲小并发下的 kernel 优化。
- 转写把 MLA / KDA / LatentMoE / prefix cache / DSpark / PDL 等听得很碎，正文按课件、blog、PR 编号纠正。仍听不清的专名会标明，不编造。
- 时间戳为 `[时:分:秒]`。

## 这一讲先要认识的术语

- **KDA（Kimi Delta Attention）**：线性 / 类 SSM 的注意力。建模上更省，但 **状态不能按 token 回滚**，新前缀会覆盖旧状态，打破 vLLM「KV 只追加、连续增长」的假设。
- **LatentMoE**：用潜在空间减小专家通信。入口先降维、出口再升维；**共享专家不做这组升降维**，routed experts 才做。
- **Hybrid Memory Allocator**：按各类分配大小的最小公倍数（LCM）切页，再在一页里无碎片地切出 Full Attention、滑动窗口、Mamba 等小页。
- **Block-aligned scheduling**：prefill chunk 对齐到 `block_size` 的整数倍，让线性注意力的状态落在 block 边界上，才能做前缀缓存。
- **Partial cache hit / `hash_block_size`**：Moonshot 提出的 RFC #45702，把命中粒度从整个大 block 里解耦出来。口播说当时要 **手动打开**。
- **PDL（Programmatic Dependent Launch）**：让两个 kernel 部分重叠，而不是严格串行启动。
- **DSpark**：Inferact 训的投机 / 解码侧权重。开源 K3 **没有原生 MTP**，所以才需要另训一份。

![标题](../slides/C_ppt_01.webp)

*官方课件第 1 页。目标句是把 K3 做到 **460 tok/s**。*

---

## 第 1 章 架构与性能概览 `[0:00:00]` – `[0:12:00]`

![Architecture Overview 章节页](../slides/C_ppt_02.webp)

*官方课件第 2 页。*

![架构图](../slides/C_ppt_03.webp)

*官方课件第 3 页。图来自 K3 官方博客。口播对比前代：相对 K2（以及更早的预览），注意力由原来的 MLA 变成 **MLA + KDA**，MLA 上也有一些小修改；MoE 侧引入 **LatentMoE**。层数由原来的 **61 层变为 93 层**，总参数量和激活参数量都明显增加，上下文也更长，这得益于 KDA 与 MLA 的混合注意力，并且 K3 **原生支持多模态输入**。层栈细节以图为准，不从像素补未念出的宽度。*

![Performance](../slides/C_ppt_04.webp)

*官方课件第 4 页。他们重点优化大家更看重的 **单并发** 场景。口播读出的数字是：某一档并行（ASR 作「TPR」，结合后面「更大 scale 用 TP16」，很可能是 **TP8**，但不把音节写死）在投机 / DSpark 一侧为 1 时，大约 **110 多 tok/s**；训了 DSpark 之后可以到约 **410**；更大 scale 例如 **TP16 可以到 464**。这与标题里的 **460 tok/s** 对应。具体命令、硬件和是否开投机，以 recipe 和这篇性能页为准，口播声明这些曲线都可以用 recipe 里的命令复现。*

![LatentMoE：减少通信](../slides/C_ppt_05.webp)

*官方课件第 5 页。普通 MoE 是 hidden 经 router 分发给不同 expert 再合起来，通信量一直偏大。LatentMoE 的做法是：在入口先对 hidden 做一次降维（口播举例从 512 降到 256，这是讲解用的数量级，不以它代替论文里的真实宽度），数据量变小，计算和通信都下降，出口再升维，恢复原来的宽度。*

现场有人问降维和不降维有没有对比收益。回答是：这是模型本身的设计，要看 **K3 技术报告**，以及更早那篇相关论文（口播提到是 NVIDIA 此前的工作）。共享专家这边没有做降维，只有普通 / routed 专家做了；加上这些线性层之后，在 TP 时会多出一些开销，需要和别的计算掩盖或做融合，后面由朱泳晔展开。

![Kimi Delta Attention](../slides/C_ppt_06.webp)

*官方课件第 6 页。数学说明指向 https://zhiyuan1i.github.io/posts/kda-mathematics 。口播只把 level idea 讲清楚：维护一个状态 \(S_t\)，新 token 进来时先对上一步状态做衰减（衰减还和当前 token 的 K 有关），再加上当前的贡献，注意力输出类似 \(S_t\) 乘 Q。细节请看课件上的公式和那篇博客，主讲说自己不打算把数学讲到同一深度。本场重点是：线性 / KDA 给 Infra 带来了哪些挑战、他们如何解决。*

### 这一段里已经插进来的现场问题（约 `[0:03:25]`–`[0:05:51]`）

- **DSpark 权重在哪？** Hugging Face 上 Inferact 账号下就能看到，day-0 支持的 blog 里也有链接，后面还会专门讲。
- **为什么还要训 DSpark，不是有原生 MTP 吗？** 开源模型里其实 **没有 MTP**。
- **是不是把 KDA 整个重构了？** 不能叫重构。他们只是把 KDA 相关定义和文件放到 **K3 特定的目录** 里，以便做比较激进的优化，同时不影响其他模型。

---

## 第 2 章 线性状态为什么难做前缀缓存 `[0:12:00]` – `[0:36:00]`

KDA 维护的是一个状态，而不是全注意力里那种随序列增长的 KV。口播用「vLLM is a popular inference engine」这类前缀举例：走到后面的 token 时，前面的状态已经被 **原地覆盖**。好处是不用再维护随长度增长的 KV，HBM 压力和计算复杂度都更小；坏处是打破了 vLLM 原来的假设——缓存总是随序列连续增长，并且已经写下的内容不会被后面的 token 改掉。于是内存管理和前缀缓存都要重做。

![状态无法回滚](../slides/C_ppt_07.webp)

*官方课件第 7 页。页码印的是 8。核心挑战：states can’t be rolled back to represent a prefix。*

图上的例子是前缀从 “vLLM” 扩成 “vLLM is” 再扩成 “vLLM is a”：先前写好的 KDA 状态会被覆盖。课件引用一句：**SSM's modeling win complicates their systems win.**

![这打破了 vLLM 的假设](../slides/C_ppt_08.webp)

*官方课件第 8 页。vLLM 默认 KV cache 连续增长、只追加。线性状态则不然，因此要重新做两件事：memory management 和 prefix caching。*

![Hybrid Memory Allocator 的两种视图](../slides/C_ppt_09.webp)

*官方课件第 9 页。同一块 `KVCacheTensor`（Shared）上，Attention View 看到的是 Key/Value 页，Mamba View 看到的是 Conv/SSM 页，page size 对齐。口播的说法是：底层永远申请同一类 tensor，上层再把它解释成 QKV，或解释成 Mamba / KDA 状态。*

![按 LCM 切页，避免碎片](../slides/C_ppt_10.webp)

*官方课件第 10 页。*

把内存切成大小为所有分配尺寸最小公倍数的页，例如 LCM(X, Y, Z) = 6 KB。然后再无碎片地切开：Full Attention 若是 1 KB，则一页里放 6 个；滑动窗口 2 KB，放 3 个；Mamba 3 KB，放 2 个。

![对齐 Attention 与 Mamba 的 page 大小](../slides/C_ppt_11.webp)

*官方课件第 11 页。四步：先算两类原始大小（通常不相等）→ 把 attention 的 `block_size` 调到能装下 Mamba → 若仍不等就 pad Mamba 页 → 保证每组 KV cache 的 `page_size_bytes` 相同。目标是 attention >= mamba，最终 Size Aligned。口播补充：KDA / Mamba 一类往往比 attention 大很多，所以是把 attention 的页不断向上扩，直到刚好不小于对方；多出来的用一点 padding。可能会浪费例如约 **12%** 的内存，但管理会方便很多，于是可以只用一个统一的 allocator。*

![Hybrid KV Cache Manager](../slides/C_ppt_12.webp)

*官方课件第 12 页。`KVCacheManager` 下面有 Unitary 与 Hybrid 两套 `KVCacheCoordinator`（以及 NoPrefixCache）。Hybrid 再分出 FullAttention Manager、MambaManager、SlidingWindow 等单类型管理器。K3 用的是 Hybrid coordinator；以后若有新的缓存种类，主要是加一个 manager，再在 coordinator 里补对应逻辑。*

现场有人问：Mamba 这类状态更新模型，能不能和自回归模型一样复用 KV 前缀？回答是 **可以**，只要把状态按照下面的 block 对齐规则存下来。

![Block-aligned Scheduling](../slides/C_ppt_13.webp)

*官方课件第 13 页。这是 Mamba / 线性注意力在 vLLM 里做前缀缓存的办法。*

两个前提：状态必须绑到 Block Hash 上，命中时才能复用；线性注意力只在末尾发出最终状态，不能按 token 回滚。做法是：**每个 prefill chunk 对齐到 `block_size` 的整数倍**，让状态落在 block 边界，只有最后一段可以不对齐。好处是由调度器驱动，**模型层一行都不用改**，并在显存占用和命中率之间做权衡。不对齐时状态边界不稳定，无法缓存有效状态。

口播还把两类 block 的含义对了一下：他们希望线性状态存放的位置和全注意力的 **block 边界对齐**——线性 / Mamba 的一个 block 对应的是某个 token 时刻的状态，全注意力的一个 block 对应的是一段序列。

---

## 第 3 章 大状态、部分命中，以及投机与低时延 `[0:36:00]` 起

![现有对齐的弱点](../slides/C_ppt_14.webp)

*官方课件第 14 页。*

要对齐不同 KV cache group 的 page 大小。如果一种 cache 比另一种大很多，较小的那种可能被迫用很大的 `block_size` 去对齐。K3 上，**KDA 状态大约比 MLA cache 大 600 倍**，DP 情况下 block size 会到 **6k+ token**，前缀缓存变得很低效：典型模型几乎每个 block 边界都能命中，而 K3 若共享前缀大约 5k，一个 6k+ 的 block 就 **命中不了**，只能频繁重算。

![最值得缓存的是什么](../slides/C_ppt_15.webp)

*官方课件第 15 页。最有价值的是 **System Prompt**，以及 **每一轮的边界**。多轮对话会把历史回传给服务，真正值得留下来的往往就是这两处。把它们存住，就能在真实用量里明显提高命中、减轻缓存压力。*

![Partial Cache Hit](../slides/C_ppt_16.webp)

*官方课件第 16 页。vLLM RFC **#45702**（Moonshot 提出，他们集成进框架；K3 相关公众号 / 文章里也提到过这个设计）：引入 `hash_block_size`，让命中粒度从 `block_size` 里解耦。例子：`block_size = 6`，`hash_block_size = 2`。*

Request A 写入时既注册整块 hash `H0 = hash([a b c d e f])`，也注册末尾的 partial-tail key `P0 = hash(parent=H0, [g h])`（一个请求最多一个尾部 key）。Request B 若只做整块匹配，第二块还没被完整缓存时，只能复用前 6 个 token，后面 4 个都要重算。有了部分命中，可以在块内继续探 partial-tail，命中长度 8，对新 block 做 **Copy-on-Write** 复制 `[g h]`，只重算 `x y`；等这块填满后，`H1` 再替换 `P1`。

口播补充了几条实现细节：

- 原来没法缓存一个 **还没填满的 block**，整段多出来的 token 都要重算；现在可以把黄区（例如 GH）先存住。
- 怎么知道「正好 GH 这个边界被算过」？哈希是链式的，前面各段的 hash 都和父 block 相关，整个前块可以被最后几个 token 的 hash 唯一确定。新请求按 block 切开再算这些 hash，就能发现 GH 已经算过。不是把每个偏移都去和全库逐个对比。
- `hash_block_size` 要按负载调：更小的粒度能带来更多复用，也会增加内存压力；负载变一点，参数往往就要重试。他们曾在 **Qwen3.5** 上做过评测，命中时 TTFT 大约有 **一点几倍** 的改善，具体数以 RFC / PR 里的表为准。
- 已端到端支持，欢迎试用和反馈；在 K3 上命中提升应该会非常明显。当时这个能力要 **手动打开**。
- 开投机解码时，每个投机出来的 token 都要存一份状态，因为线性状态不能像全注意力那样轻松 rollback。

![Marconi-style 选择性保留](../slides/C_ppt_17.webp)

*官方课件第 17 页。标题是 Marconi-style selective retention。口播把「小巧思」讲成：用来解决 **system prompt 如何命中**。检测方式很简单——当下一个请求到来时，如果发现 **MLA 命中了、KDA 没有命中**，就说明灰色这段有缓存价值。原来按对齐模式可能一次 forward 切成 8 份，而 system prompt 的边界落在第 6 份，当时没能力单独存下来；第二次命中时，就把切分改成只切到第 6 份，把这个状态存住。动画以原页为准。还有一些边角问题当场没有展开。*

![另外两个坑](../slides/C_ppt_18.webp)

*官方课件第 18 页。全注意力和线性状态共用同一块物理 tensor，再加上 padding，复用时可能出现 NaN，**复用前要把 block 清零**。在 PD 分离里，清零这种 GPU 操作和 RDMA write 会有并发 / data race，需要更精细的时序设计。*

![DSpark](../slides/C_ppt_19.webp)

*官方课件第 19 页。标题指出权重 / 方案为 **Inferact/Kimi-K3-DSpark**。口播：他们给 decoder 引入了线性依赖，以提升接受率；blog 和 recipe 里有使用教程。汪志鹏插话：上一期直播专门介绍过 DSpark，是「Helen」同学讲的（ASR，拼写以那一期字幕 / 课件为准）。他们联调时也训了这份权重，**batch = 1 时加速将近 4 倍**，非常欢迎使用。训练用的框架口播作「pect」，训练和推理放在不同机器上，hidden 经「mon」传输——名称对不齐，请看 blog / 教程，不要把 ASR 写成框架名。*

![低时延优化](../slides/C_ppt_20.webp)

*官方课件第 20 页。前面这些性能并不全来自算法，很大一块是朱泳晔和其他同学做的 kernel。优化主要针对 **小并发 / agent「越快越好」** 的场景。三条：非常激进地使用 **PDL**；小并发下把矩阵乘换成他们自己写的、更「激进」的实现，而不是直接用 NVIDIA 库里的算法；以及针对 Latent MoE 结尾的特殊优化。*

![PDL](../slides/C_ppt_21.webp)

*官方课件第 21 页。没有 PDL 时两个 kernel 串行启动；并发小时，启动阶段会浪费不少资源。有了 PDL，可以在第一个 kernel 结束前就启动第二个，先做那些 **不依赖上一个 kernel 输出** 的事，例如算「该读第几个 token」这类 index，等数据写进 global memory 再做一次同步。等于把 GPU 能打满的都打满。现场汇总：PDL 大约贡献 **3%–4%**。插入位置要放在读取有依赖的数据之前，正确性可以保证；若重叠段把前一个 kernel 拖慢，两端加起来也可能变慢，性能要按 kernel 实测。*

![Latent MoE Tail](../slides/C_ppt_22.webp)

*官方课件第 22 页。融合 routed experts 和 shared experts 的 reduction；并把 latent up projection **按列切分**，避免把计算复制一份。*

口播把数据流讲得更细。token 进来后，shared expert 和 routed expert 一起算；routed 先做 latent down project，走完和普通 MoE 类似的路径，加权相加后再做 **RMSNorm**，然后才升维。共享专家 **不做** 这组升降维。低并发下若走 TP，若对两边都做一次 reduce，既要两次 kernel launch，每个 token 又很小，**NVLink 带宽打不满**，对性能很不友好。

单并发更常走 TP，好让每张卡计算量低一些。优化后的要点是：

- routed expert 这边的 reduce **避不开**，因为后面还有非线性的 RMSNorm，没法拆开再靠加减乘拼回来；所以先把 routed 部分 all-reduce（或同类 reduce）后再做 RMSNorm。
- 共享专家升维之后本质上是相加，不必再用同一套 reduce，改走 **reduce-scatter**：每个 rank 拿到的是「不同位置上的完整数据」，再把升维矩阵 **按列切分**，算出的那一截和共享专家同一截相加，最后再做一次集合通信，让每张卡都有完整结果。

这一块本身大约有 **20%–30%** 的提升，在小 batch 端到端里也很明显。现场汇总时，MoE 相关大约 **9%–10%**，他们为小并发专门写的矩阵乘大约 **7%–8%**。这些是口播里的量级，换负载要重测。

![参考](../slides/C_ppt_23.webp)

*官方课件第 23 页。除了前面已列出的 blog、recipe、PR #50000、RFC #45702 和 DSpark 仓库，还有 MLSys 2025 poster、Kimi 官方博客、arXiv:2601.18089、KDA 数学说明、MoonshotAI/Kimi-Linear 与 Kimi-K3 仓库。主讲特别说 PR **#50000** 是个「靓号」，用 AI 扫这个 PR 的分支，大致能覆盖本场大多数内容，下面也还有一些 server issue / test 可以跟。直播没讲完的还有 KDA kernel、profiling 时看到的 CPU overhead、以及针对 DSpark 推理的更细优化，请看 blog。*

约 `[0:54:06]` 两位表示准备时间有限，没有把所有工作放进片子，然后进入社区答疑。先答「青稞 / 青歌」社区（聊天框右侧，社区名 ASR 不完全一致），再答「红猫」社区，最后翻直播间里积下来的问题。

---

## 现场问答（穿插于讲解中，约 `[0:21:37]` 起集中翻问答，`[0:54:06]` 后进入答疑环节）

### B300 单并发只有几十 tok/s？（约 `[0:21:37]`）

先对 recipe。图上的性能他们验证过可以用 recipe 命令复现，该开的开关要开。未开投机时大约是 100 多；那张主图是在 **GB300** 上测的。GB300 跨机有特殊的 NVLink 类硬件，单机 B300 一般也有 NVLink。他们自己在 B300 上测会 **稍微慢一点点**，因为 GPU 频率和 GB 不完全一样，属于硬件差异，通信带宽则差不多。若完全复现不了，多半是环境和参数没有严格按 recipe 来。

### 不满一个 block 的 token 会丢、不进 KV 吗？Mamba 粒度是不是绑在 chunk size 上？（约 `[0:23:32]`）

是的。不满一个 block 时还会继续算，填满再存。会保证 chunk 粒度永远是 block 的整数倍，**最后一个 chunk 除外**。

### 超长序列（例如 128K）是不是 block size 越大越好？（约 `[0:24:09]`）

不是，如果还在乎命中的话。block 存在的原因就是为了前缀命中；越大意味着存得越少。如果完全不考虑命中，甚至不需要 block size，用完丢掉就行。收益主要出现在多轮 / agent 这类前缀经常命中的场景，一旦不命中，从零重算代价很高。

### 快照数量等于 block 数量吗？（约 `[0:56:02]`）

不是。以图为例，若以 4 个 block 为一次粒度，实际缓存的是 **最后一个 block** 上的状态，前面三个是空的——因为要在对应位置切开才能存那一份状态，若切成 4 次 forward 会很不划算。做法是一次 forward 跑完 4 个 block size，只在最后一个位置存。

### 入门 inference / 在哪里租硬件？（约 `[0:57:28]`）

汪志鹏建议先订阅 vllm_project 的 B 站频道，每周都有技术分享，最好来直播提问。租硬件可以找网上的云平台；国内他提到可以看 **魔塔社区** 相关平台（说「不涉及打广告」）。另外可以搜「月球大叔」最近一期直播，他曾作为嘉宾讲过自己是怎么入门 AI Infra、怎么给项目做贡献的。

### cache hit 是什么意思？降维会不会伤质量？

算完的 token 把 KV / 状态存下来，避免下次重算。推理框架很大程度上就是围绕缓存和复用转的。降维对质量的影响要看 **K3 技术报告** 和 LatentMoE 论文。缓存类型当然跟模型走。

### 低并发时 kernel 开销会不会被 Python / 调度盖住？（约 `[1:00:22]`）

各推理框架都在引入把下一步调度掩盖在上一步 model forward 里的做法（口播「think scheduling」），调度开销会有，但没有刻板印象里那么大。这次 recipe 还用了新的 frontend，把 HTTP / server 侧重写了，性能应该更好。朱泳晔补充：相关路径里 CPU 开销可以很小，不必让 CPU 去追 GPU；低并发时更显著的瓶颈往往还是 **MoE 的矩阵乘和显存**——大约 1.5T 的模型，一半到 60% 的权重都在 MoE 上，每一步也要走很大的参数量。汪志鹏还提到，vLLM 相关重构另有一期直播，由「子席」（ASR）主讲，可以去看回放。

### 能部署在 H20 上吗？和直接减小 block size 有何不同？（约 `[1:05:12]`）

他们跑过 **16 卡 H200**，认为可以跑；很多优化并不是专门给 H 系列开发的。不能指望靠「把 block size 直接改小」来绕开问题——在当前设计里，必须让 attention 的 page size **向上对齐** 到线性 / KDA 的配置大小。前缀命中本身仍是按前缀 token 做哈希，这一点对模型是共通的。

### `hash_block_size` 避免重算的部分是动态的吗？物理上怎么存？（约 `[1:07:13]`）

总是在一段 prefill 的结尾处做这次缓存。例如最小粒度是 2，多出来 5 个 token 就在第 4 个处切开；若只有 3 个，就在第 2 个处。物理存储和「这块有没有填满」是两件事：还是按原来的方式管理同一片连续内存，只是给未填满的 block 打上标签；下次要命中时先 **copy-on-write**，再写，因为线性状态是原地更新。哈希仍然按前缀 token 计算，和下面存的是 MLA 还是 Mamba 无关；以前哈希粒度和 `block_size` 耦合，现在解开了。输入很长时哈希会不会很慢？vLLM 里已经换过更快的哈希，overhead 应该比较小。目前 **没有** 自适应机制去自动调这个粒度。短输出场景收益会很大，但终归看负载。

### PDL 插在哪？index 是不是在 kernel 内算？（约 `[1:11:46]`）

只要上一 kernel 的输出是下一 kernel 的输入，就在读取这份依赖数据 **之前** 插入，正确性可以保证。性能则要测：重叠段可能拖慢前一个 kernel。index 确实在 kernel 内算，但它不依赖要读的那份数据，只依赖自己是哪个 thread block / thread、该去哪些位置，所以可以提前算完再读上一个 kernel 的结果。先做无依赖工作，同步一次，再做有依赖的部分。

### K3 做图像 / 视频等多模态，和 K2.5 在适配上有何核心差异？

这次视觉侧和以前应该没有本质差别，代码流没有很大变化，细节可用 AI 扫相关改动。开源 K3 是否带视频，主讲当场说「开源端没有视频」，随后又说有点记不清，也可能是把视频抽成连续图像再送进去；**不要把这句当成对官方能力矩阵的最终声明**，以模型卡和 recipe 为准。即便做视频理解，主要也发生在 **prefill**，而 DSpark 的收益在 **decode**，对 prefill 帮不上忙。

### LatentMoE 的 down / up 和原来 MoE 里的有何不同？（约 `[1:15:08]`）

原来 MoE 内部 expert 里也有 up / down，那是中间状态的维度。Latent 的升降维包在 **外面**，降的是 **hidden state 维度**，两边不是同一组宽。好处是先把大维度的数据降下来再传、再算，通信和矩阵乘都会小。

### 多并发时 reduce-scatter 是不是就没用了？维度不能整除怎么办？（约 `[1:17:04]`）

想法仍然成立：目的是让每个 rank 不再重复算同一份 latent up projection。reduce-scatter 本身有对付小数据量和大数据量的不同算法。维度若不能整除会有 padding；他们面对的大多数维度至少按 8 可以整除。

### H 系列能用到上面这些算子优化吗？recipe 怎么选？

可以。这些优化没有用到 B 系列特有的能力。blog 在 vllm.ai/blog，K3 相关大致是当时最上面的两条。recipe 网站可以按硬件（GB / B300 等，绿色表示已验证）、TP 或 DP+EP、以及是否用他们训的投机权重来勾选，会给出相应参数。

### 现在是不是只能用打好的 Docker？能否从源码编？（约 `[1:21:30]`）

当时主要是有依赖问题，例如还在等一些 **FlashInfer** 的修改完全 ready；他们把 PR 合进去之后，这两天应可以提供新的镜像或 nightly wheel。从源码编也可以，但依赖比较复杂，可能装起来不顺，所以先提供 Docker。要看改动就搜 PR **#50000**。

### 推理时 MoE 都走 TP、不走 EP 吗？PP / EP 怎么选才对单用户体验最好？

看目标：要小并发、低时延就走 TP；中并发或大并发再走 EP。K3 很大，每张 GPU 若跑两三个 request，KV 可能很快写满；例如 8 张 B300 时压力往往还在 KV，这时尽量不要为了权重再重复占用，用 TP 可能更合适。卡更多、吞吐再往上走时，集合通信会变大，TP 就不那么有吸引力，要用 EP 这类办法减小通信量。他们还在做 **DCP** 支持：MLA 走 TP 时每个 rank 本来会重复存 KV，有了 DCP 可以不再重复存，增加可变空间。

### B300 多并发解码总吞吐最高多少？这么贵的卡能回本吗？（约 `[1:23:29]`）

当场说 **还没有好好测过**。朱泳晔口头估了一个量级：至少每张 GPU 1000、总吞吐也许到 8000 左右，并说之后可能把结果贴出来。这只是口头估计，**不是已经发布的 commited 数字**。至于能不能回本：他们做这些主要是探索能跑多快，而且不少优化并不只针对这一个模型，别的类似结构也可以复用或借鉴。回本是月之暗面等业务方更该精细考虑的事；vLLM 很多时候是给大家打个样，若公司真要靠部署回本，往往还需要 Infra 工程师针对自己的场景再优化。

### DSpark 什么时候启用？batch 变大后加速会掉得很明显吗？

原理上肯定会掉，具体阈值要按机器和负载自己测，接受率也随数据集变。上一期讲过：batch 变大时，Drafter 的 token 数也要相应减少；Helen 老师给过一个大致经验公式，可以看上期回放。

### 小 batch 的矩阵乘算子合进 vLLM 了吗？「小并发」指的是什么？

已和 PR #50000 一起合入。算子名口播作「skyny / skiym GEMM」一类，准确标识请到该 PR 里核对。小并发指的是 **batch 比较小**，不是 batch 乘以 sequence length 比较小。

### 单并发约 110 tok/s，到很长的序列（口播出现过 1 万 / 100 万，提问本身不严谨）会衰减到多少？

他们 **还没有测这么长**。主讲觉得可能不会掉太多：变慢主要发生在跑 MLA 的时候，而这个模型大约 **四分之三** 是 KDA，解码时 KDA 很快，速率不太跟序列长度走。

### 按 recipe 开了 DSpark，单并发却不如 MTP？

要看用的是哪一版训出来的权重，也要看测试集。理论上投机解码往往会比 MTP 快一些，但代码类输出更好预测，作文类就不一样，和可预测性关系很大。另有同学问 Qwen3 / Omni 上某套量化或队列能否和 MTP 一起开（口播「千问 3 欧米……第八克和 MTP……5.2」，对不齐），回答是可能要改代码，他们没试过，欢迎有人去尝试。

PPT 会跟回放一起上传。约 `[1:31:18]` 结束。汪志鹏称 K3 是划时代的模型，感觉可以算「第二个 DeepSeek 时刻」，感谢月之暗面开源，也感谢 vLLM 社区做的 day-0 支持。当天那个周六没有下一场，再下一周的周六同一时间 **11:00** 还有新的技术分享。

---

## 本期工程经验

- 线性注意力 / KDA 的建模收益，会直接改写服务系统的假设：状态不能按 token 回滚，KV 不再是只追加。前缀缓存必须把状态绑在 block 边界上，否则「看起来像同一前缀」也不能复用。
- 混合模型不要为每一类 cache 各搞一套互不兼容的页。用 LCM 大页再往下切，并对齐 `page_size_bytes`。对齐可能浪费约 12% 内存，却换来统一分配。但如果一类状态比另一类大两个数量级（K3 里 KDA 约是 MLA 的 600 倍），硬对齐会把 `block_size` 顶到 6k+，5k 的共享前缀都命中不了。这时更该做 **部分命中**（`hash_block_size` + 尾部 hash + CoW），而不是继续加大 block，更不要幻想「直接把 block size 改小」——当前设计里 attention 页必须向上对齐。
- 最值钱的缓存往往是 System Prompt 和轮次边界。可以用「MLA 命中、KDA 未命中」来发现 prompt 边界，再在下一次切分时把它单独存住。
- Block-aligned scheduling 的好处是调度器改、模型层不用改。只有最后一段 chunk 可以不对齐；一次多 block 的 forward 通常只在最后一个位置留快照。
- 复用 block 前要清零，否则可能 NaN；和 RDMA 写在 PD 分离里叠在一起时，清零会和写路径抢数据，必须把时序说清楚。投机解码时，每个投机 token 都要存状态，因为线性状态无法轻松回滚。
- 开源 K3 没有原生 MTP，才需要 DSpark 这类另训的解码侧权重。batch=1 时他们看到将近 4 倍；batch 变大后加速会掉，阈值要自己测。DSpark 帮的是 decode，对视频理解这类主要发生在 prefill 的工作没有收益。
- 低时延不只靠更大的 EP。小并发三条杠杆的口播量级大约是：PDL 3%–4%，自写 GEMM 7%–8%，Latent MoE tail 9%–10%（该块本身还可看到 20%–30%）。单并发、低时延更常走 TP；吞吐上去再考虑 EP，并注意 MLA+TP 时 KV 是否被重复保存（他们在做 DCP）。
- 标题里的 460 tok/s、以及约 110 / 410 / TP16 的 464，都要以 recipe 可复现的配置为准。B300 可能比 GB300 略慢，是频率差异；复现失败先对环境和开关。多并发总吞吐当场没有正式数字。
- 当时依赖 FlashInfer 的部分 PR 尚未完全 ready，短期更推荐他们提供的镜像 / nightly，而不是假定源码能丝滑编过。PR #50000 是这条支持线的总入口。

## 本期重点回顾

1. day-0 把 Kimi K3 接到 vLLM。架构是 MLA + KDA 的混合注意力，再加上 LatentMoE；层数 61→93，并原生支持多模态。标题给出 **460 tok/s**，口播对应的是单并发路径上、开 DSpark 后在更大规模（如 TP16）看到的约 464。
2. KDA 状态不可按 token 回滚，打破了 KV 只追加的假设；用 Hybrid Memory Allocator、页大小对齐和 Hybrid KV Cache Manager 来同时管理 Attention 与 Mamba 视图。
3. 前缀缓存在调度层做 block 对齐；面对 600× 的状态体积差，再用 RFC #45702 的部分命中把粒度从大 block 里解开，并单独处理 system prompt 与轮次边界。
4. 另外要处理 block 复用清零、PD 下的 RDMA 竞态，以及 DSpark（Inferact/Kimi-K3-DSpark）。
5. 低时延靠 PDL 重叠 kernel、小并发自写矩阵乘，以及 Tail MoE 的融合与列切分。参考入口包括 2026-07-27 的官方博客、recipe 和 PR #50000。后半场社区答疑已按口播写入正文。
