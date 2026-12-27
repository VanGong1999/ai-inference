# 第 2 期：大家一起来学 DeepSeek-v4

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（二）：大家一起来学DeepSeek-v4** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 32 分 31 秒**（元数据 duration 为 5551 秒量级，页面显示 1:32:31） |
| 上传日期 | **2026 年 6 月 14 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV17iJF67EaY |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1Sb8Bqrz9rXU3GJOSerXBj5IDbftyFZMt) ／ 文件标题为 **DeepSeek V4 in vLLM**，副标题 “The model, the performance, and the next steps”，标注 **MAY 2026**，右下角是 **inferact** 与 vllm.ai |
| 主讲 | **乔一凡**：vLLM DeepSeek-v4 核心贡献者，**Inferact**（转写常把公司名读成 inf）工程师 |
| 主持 | **汪志鹏** |
| 交互说明页 | 课堂上打开的 CSA 可视化：https://vllm.ai/blog-assets/interactive_pages/c4a.html |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面（Google Slides 课件、C4A 交互网页、直播间弹幕问答）整理，并用上述英文课件核对屏幕上的数字与图解。转写对术语、数字不够稳（例如 C128 被听成 C188、C10，Flash MLA 被听成 flashA，Mooncake 被听成 mo cake），下文已按课件改正；**无法确定的地方会明确标出**。
- 时间戳为 `[时:分:秒]`。
- 开场约 `[0:00:30]`–`[0:07:00]` 再次出现 **声音 / 延迟问题**：主持人先介绍乔一凡，直播间反馈没声音，双方多次说 “hello”，确认有较大延迟后才正式开始。嘉宾自我介绍时说：自己是 Inferact 工程师，和团队同学一起做了 DeepSeek V4 在 vLLM 里的支持；除他以外还有 **永业**（转写，应为团队同事）等很多人，因为这个模型很复杂，是团队合作。今天他代表团队讲：背后做了哪些工作、接入时有哪些思考、已经做了哪些优化、往后还可以加什么。
- 他道歉说 PPT 做得比较仓促，希望定期停下来，把直播做得更交互；欢迎随时提问。对象默认是 vLLM 开发者，对 vLLM 和模型已有一定了解。计划是：先用几分钟回顾模型结构与必须支持的点，再讲内存管理、执行调度与融合优化，剩下时间看代码和问答。`[0:07:56]`–`[0:09:00]`
- 画面是讲者共享的 Google Slides（文件名可见 **vLLM DSV4 Internals**），右侧有几路摄像头小窗，左侧有 B 站直播公告（「每周六 11:00 北京时间」等）。有的截图带桌面任务栏和会议控件，不影响阅读课件正文。本集视频有的线路是 720p，截图清晰度略低于 1080p 课件。

## 这一讲先要认识的术语

- **DeepSeek V4 / DSV4**：这一讲的目标模型。结构仍是 Transformer 大框架，但注意力和专家层与 V3 / V3.2 有明显不同。
- **mHC**：课件写作 mHC。嘉宾的解释是对 **残差流（residual stream）** 的增强：把过去「单一维度」的残差变成 **多维残差**；Attention 和 MoE 计算前，会再通过 mixing 转回模块所需的单流，所以对后面模块几乎没有接口影响。转写有时听成 MAC，一律按课件 **mHC**。
- **CSA / C4A**：**Compressed Sparse Attention**（压缩稀疏注意力）。课件也写作 C4A。在 V3.2 稀疏注意力基础上加了 **token 级压缩器**，再用 indexer 选出真正有用的压缩条目。
- **HCA / C128A**：**Highly Compressed Attention**（高度压缩注意力）。没有稀疏选择，只是把更长一段连续 token 压得更狠，仍然在全部（压缩后的）历史上做计算。
- **Lightning Indexer**：CSA 里给压缩条目打分、做 **Top-k** 选择的那条路径（课堂上说最多选出 **512** 个相关压缩条目）。
- **SWA**：**Sliding Window Attention**（滑动窗口注意力），近期 token 的 KV 不压缩、按窗口保留。
- **MoE / MegaMoE / Hash routing**：混合专家。前几层用 **固定表做哈希路由**，不走学习到的 gate；基础设施上开源了把计算与通信以及前后零碎 kernel 融在一起的 **MegaMoE**。
- **MTP**：**Multi-Token Prediction**（多 token 预测）模块，图里单独有 MTP Loss，和主 LM Head 的 LM Loss 分开。
- **Hybrid KV Cache Manager**：把「随序列变长的全注意力块」和「每条请求近似固定的滑动窗口块」放进 **同一块 block 池** 里共享、调度。
- **逻辑 block_size 与 storage_block_size**：调度仍按 **256 个原生 token** 分逻辑块；物理上 C4 一块存 **64** 条压缩条目，C128 一块只存 **2** 条。
- **PD 分离**：Prefill 与 Decode 拆开部署。把压缩器状态按滑动窗口来管，是为了少用那种很难做分离的环形缓冲区。
- **Flash MLA**：解码时真正做注意力计算的 kernel；算完后还有 **Inverse RoPE**（反向旋转位置编码），用来消掉「K、V 都加了 RoPE」带来的影响。

---

## 开场、招聘与这一讲怎么安排 `[0:00:00]` – `[0:10:56]`

![标题页：DeepSeek V4 in vLLM](../slides/02_00-08-00.webp)

*课堂画面截图，时间戳 `[0:08:00]`。全屏标题 **DeepSeek V4 in vLLM**，副标题 The model, the performance, and the next steps，日期 **MAY 2026**，右下角 inferact 与 vllm.ai。右上角是直播摄像头。开场调音结束后，嘉宾从这一页开始正式讲。*

正式开讲前，直播间有人问 Inferact 国内有没有团队、招不招人。乔一凡说 **国内也招人**，官方网站上有投递入口，**每份简历都会看**。主持人补充：如果有很多外部贡献，加入会更容易。嘉宾说欢迎各种贡献，但也欢迎「未必已经在提 PR、只是对推理技术有热情」的同学；贡献会更加分，也鼓励大家通过每周六小课堂学习后来做贡献。`[0:09:00]`–`[0:10:56]`

---

## 第 1 章 模型架构回顾：mHC、CSA、HCA、MoE `[0:10:56]` – `[0:16:00]`

![架构总图：mHC、CSA/HCA、DeepSeekMoE、MTP](../slides/02_00-15-10.webp)

*课堂课件截图，时间戳 `[0:15:10]`。标题 **Recap on Model Architecture**。左侧四点：1. **mHC**；2. **Compressed sparse attention**；3. **Highly compressed attention**；4. **MoE**（其下是 **Hash routing** 与 **MegaMoE**）。右侧是从技术报告里摘出的结构图：底部 Embedding 进入 Transformer Block×L；框 1 是 **mHC**（残差流上的 Residual Mixing、Pre-Block Mixing、Post-Block Mixing）；框 2 是 **CSA / HCA**；框 3 是 **DeepSeekMoE**；顶部还有 Prediction Head（LM Loss）和 **MTP Modules**（MTP Loss）。*

这张图是从 DeepSeek 的技术文档里摘的。看起来复杂，但拆开后，和普通 Transformer、以及 DeepSeek V3 / V3.2 在「大结构」上大同小异。嘉宾归纳了 **三到四个设计亮点**：

### 1. mHC：残差流变成多维 `[0:11:22]`

过去残差是「单路」。mHC 把残差流做成 **多维增强**。Attention、MoE 仍然通过 mixing **转回单流** 再算，所以对后面模块 **没有接口层面的影响**。

### 2. 两种交错的压缩注意力 `[0:11:49]`

在继承 V3 / V3.2 稀疏注意力的基础上，这一代又加强了压缩：

- **CSA（C4A）**：大致对应 V3.2 的稀疏注意力，但加了额外的 **compress module**。后面会细讲。
- **HCA（C128A）**：**没有稀疏性**。它不是从完整历史里只挑一部分，而是把更长、更连续的 token 压在一起，仍然在全部输入（压缩之后）上做处理。因为压缩比很高，即便把很长、到 **一百万 token** 量级的上下文都压下来，占用的 KV 也「不是很大」。

两种压缩合在一起，是 DeepSeek 能外推到约 **1M 上下文**、同时又尽量把 KV 做小的能力来源。课件右侧的层排列里，CSA 与 HCA 是交错出现的。

### 3. MoE：前三层哈希路由 + MegaMoE `[0:13:28]`

嘉宾觉得 MoE 相对是较小的改动，但有意思：

- **算法上**：引入哈希一类技术——**模型前三层不用学习到的 gate 选专家**，而是用一张 **固定表**，给每个 token 指定专家，计算时按这张表路由。报告里说这样前三层可能相对 **更容易训练**。
- **基础设施上**：开源了新的 **MegaMoE**，把原来分散的 **计算和通信**，以及前后一些零碎小 kernel，融成一个更大的 kernel。好处是整个 MoE **可能一个 kernel 就能拉起来**，减少 CPU 开销；接口也更「自我包容」、更简洁，从框架侧更容易调用。

讲完总图后，他说架构里最亮眼、大家最感兴趣的，就是新的压缩注意力结构。`[0:15:26]`–`[0:16:00]`

---

## 第 2 章 CSA：压缩、Indexer、重叠窗口 `[0:16:00]` – `[0:22:24]`

![CSA 结构图与交互页链接](../slides/02_00-16-05.webp)

*课堂课件截图，时间戳 `[0:16:05]`。标题 **Recap on Model Architecture: CSA**，下方链接 https://vllm.ai/blog-assets/interactive_pages/c4a.html。图的底部是 KV token 的 hidden states，经 **Token-Level Compressor** 得到 Compressed KV Entries，再经 **Top-k Selector** 得到 Selected Compressed KV Entries，与 **Sliding Window KV Entries** 拼接后，进入 **Shared Key-Value Multi-Query Attention**。右侧虚线框是 **Lightning Indexer**：另一套 Token-Level Compressor 产生 Compressed Indexer Keys，与 Indexer Queries 做 Multi-Query Attention，得到 Index Scores，再去驱动 Top-k。右侧 Queries 还会直接进入共享的 MQA。*

他强调不要死背这张图，博客里有交互页，等下会对着网页走一遍。简单来说：

1. 输入时仍然拿到一串 KV token 的 hidden state。
2. **Token-level compressor** 把连续若干 token 压成一个 compressed entry。课堂上的例子是 **4 个原始 token 对应 1 个压缩条目**，压缩后长度约为原来的 1/4。真正送进 attention kernel 计算的是这些压缩条目。
3. 因为还基于 V3.2 的稀疏注意力，所以仍有 **indexer**：用 indexer 的 query 和 indexer 的 key 去查哪些压缩条目更相关，选出最多 **512** 个再喂回来。
4. 主注意力已经压缩过，长度和原始序列不一样，所以 **indexer 路径也要做压缩**，用的是 **另一套权重**，才能在「压缩条目对压缩条目」的粒度上算相关、再筛出对应的条目。

### 交互页：压缩块之间有重叠 `[0:18:55]`

![C4A Attention Pattern 交互可视化](../slides/02_00-18-45.webp)

*课堂画面截图，时间戳 `[0:18:45]`。浏览器打开 **C4A Attention Pattern** 交互页（页面提示 Hover over query tokens or compressed entries）。图例包括 Query、Key-Value、Ca & Za、Cb & Zb、C'compress、Sink Token 等。页面说明大意：每个 token 会产生若干状态；C'compress 由 Ca、Za、Cb、Zb 生成；C'compress 是在范围内对压缩条目做 **Top-512** 选择。讲者在桌面和 Google Slides、可视化页之间切换。*

对着网页，他举的例子是：

- 第 0 个压缩条目，从原始 token **0 到 3** 压过来，这很直观。
- 需要注意的是下一块：第 1 个压缩条目虽然「主要内容」是 token **4 到 7**，但为了让相邻压缩块之间有重叠、更好地抓住跨块上下文，它会 **额外保留 0 到 3 的一份状态**，一起放进这一次压缩。后面 C2 则对应 8 附近的 token，同时会拿到前面 4 到 7 的压缩状态。

如果抛开中间的压缩计算，只看「每次压缩只依赖前面对应的 4 个或 8 个 token」，这个过程 **很像滑动窗口**。报告和常见实现里，有人会为它开一个固定大小的 buffer，像环形缓冲区那样管理状态。但管理环形缓冲本身很复杂，而且每次更新压缩头都会刷新缓冲，**想做 prefix 或 PD 分离会引入额外困难**。如果把它当成 sliding window 来处理，这些困难可能就不存在了。这是他们当时「一气呵成」想出来、觉得值得分享的观察。`[0:20:00]`–`[0:22:24]`

他也提到自己以前做过线性注意力，用「少存一些快照」的方式；若 token / 布局太复杂，块会对不齐，load 会特别大。`[0:22:24]`

---

## 第 3 章 问答：和 SSM、和 Qwen 3.5 有什么不同 `[0:22:24]` – `[0:26:00]`

直播间有人问：这和 **SSM**（状态空间模型，一类用递推状态概括历史的结构）有什么关系、有什么区别？

他分两层说：

- **压缩后的 token 本身**：每 4 个 token 对应一个压缩条目，这些还是要每次重新存进去，这点和 SSM 不一样。
- **compressor state 的管理**：和 SSM 也可以说类似——计算过程中每个序列往往只存一份、并且可以被更新。但区别是：SSM 每次必须把「当前整段序列的状态」更新掉，状态并不严格对应到各个 token；而这里每个 token 还可以留下自己的状态，**等到 token 7 时，再把 4、5、6、7 的状态一起压出来放进去**。`[0:23:00]`–`[0:24:17]`

又有人问：和 **Qwen 3.5**（转写为「千问 3.5 / 闻 3.5」）那种设计有什么区别？他先说自己没有接过那个模型，理解可能不够深。按他的理解：Qwen 3.5 更像 SSM，是把东西合在一起，**不像这里的稀疏注意力那样从完整历史里找出相关的 attention KV**。对 Qwen 来说，他觉得是通过注意力把与序列成正比的 KV，在很多层上压成一个 **固定大小的状态**。而对 CSA 来说，**KV 的总大小仍随 sequence 变长**，只是每次计算只从里面选出固定数量——相当于省了计算时要碰的量，但 **真正节约 KV 容量是靠压缩实现的**。他还提到，未压缩时一条很长的 KV 可能大到「两三千个 token 就很大，或者更大」。`[0:24:17]`–`[0:26:00]`

![问答时仍停在 C4A 交互页](../slides/02_00-24-45.webp)

*课堂画面截图，时间戳 `[0:24:45]`。仍是 C4A Attention Pattern 页，可见压缩条目与底层状态之间的连线。讲者上方字幕/聊天里提到有观众在问和「3.5」的区别，他表示自己没有直接接过那个模型。*

---

## 第 4 章 HCA 与混合 KV 的显存账 `[0:26:00]` – `[0:42:00]`

HCA 的课件页标题是 **Recap on Model Architecture: HCA**。和图上 CSA 相比，它 **没有 Lightning Indexer / Top-k** 那条虚线路径：hidden states 一边进入 Sliding Window KV，一边经 Token-Level Compressor 得到 **Heavily Compressed KV Entries**，再与窗口 KV 拼接后进入 Shared Key-Value Multi-Query Attention。Queries 直接进入这条共享 MQA。也就是前面说的：不靠稀疏选择，只靠更高的压缩比把历史变短。

### 数字背后的「简单算术」 `[约 0:32:00]`

![混合 KV Cache 的分类与逐块容量](../slides/02_00-32-05.webp)

*课堂课件截图，时间戳 `[0:32:05]`。标题 **KV Cache Management: Overview**。左侧定义：C4A (CSA) 是 compressed sparse attention，C128A (HCA) 是 highly compressed attention。假设 **block_size=256**：C4 每块 64 条，C128 每块 2 条，代码里称为 **storage_block_size**。接着给出 C4 indexer（head_dim=128）、C4 attention（head_dim=512）、C128 attention（head_dim=512）在 **FP16 / FP8 / FP4** 下的块大小和每 token 字节数。右侧把缓存分成 Full-Attention Caches（随 token 增长，图上有 L0/L1 C128A、L2 C4A、…… L60 C4A，并注明 30×C4A ≈ 320 MiB/层，31×C128A ≈ 8 MiB/层）和 Sliding-Window Caches（每条请求大小近似常数，与 seq_len 无关：SWA KV 128-tok 窗口 61 层，C4 Indexer / C4 Main compressor state 为 8-tok 窗口 30 层，C128 Main compressor state 为 128-tok 窗口 31 层）。底部 **Hybrid KV Cache Manager** 把 (a) Token-Proportional 的全注意力块和 (b) Fixed per Request 的窗口块放进同一 block 池。绿色结论：**30 × 320 MiB + 31 × 8 MiB ≈ 9.62 GiB / Seq**，大约是 **DSV3.2 在 1M 上下文下的 1/8.7**。右上角弹幕里讲者说明：这里写 C128A，是为了方便对着代码讲；「C128A 也是 HCA」。*

把屏幕上的公式对齐如下（以课件为准）：

| 类别 | 每块条目 | FP16 块容量 | FP16 / 原生 token | FP8 页面口径 |
| --- | ---: | ---: | ---: | ---: |
| C4 indexer（dim=128） | 64 | \(64\times128\times2=16384\) B | **64 B** | \(64\times132=8448\) B/块，即 **33 B/token** |
| C4 attention（dim=512） | 64 | \(64\times512\times2=65536\) B | **256 B** | \(64\times584=37376\) B/块，即 **146 B/token** |
| C128 attention（dim=512） | 2 | \(2\times512\times2=2048\) B | **8 B** | \(2\times584=1168\) B/块，即约 **4.6 B/token** |

因此，一个 C4A 层随 token 增长的开销是 indexer + 主注意力：**64 + 256 = 320 B/原生 token**（页面上写成 320 MiB/层，是按 1M 上下文把 B 换成 MiB 后的口径：320 B × 1,048,576 ≈ 320 MiB）。C128A 则是 **8 B/token**，约 8 MiB/层。30 层 C4A 加 31 层 C128A，得到 **9.62 GiB / 序列**。页面同时列出 FP4 的示意（如 indexer 的 \(64\times68\) B）。

**FP8 不能按「维度减半」来算。** 嘉宾解释：FP8 打包后，C4 indexer 用的是 **132 B** 而不是 128×1，C4/C128 主注意力用的是 **584 B** 而不是 512×1——会多出大约 64 字节量级的打包/对齐开销（他口头说「省出来大概 64 百……可能就是 64 多一点点」，请以屏幕上的 132 / 584 为准）。代码里也能看到这种区别。`[0:39:30]`–`[0:40:25]`

### 为什么 C4 的窗口是 8 个 token，C128 是 128 `[0:40:26]`

有观众问：为什么 C4 是 8-token 窗口，C128 是 128？他说最准确的仍以 DeepSeek 原报告为准。按他的理解：C4 压缩比低，一个 block 只压 4 个 token 时，一个短语或小句子很可能横跨「前 4 个、后 4 个」。若只按 4 个压，跨块交互就丢了，所以训练时做了 **每 4 个 token 一次 overlap**：0–8 与 4–12 会在中间 4–8 这段共同参与压缩。因此 C4 需要 8-token 的窗口状态。C128 一段已经够长，能覆盖 128 token 之间的关系，就没有再做这种 4+4 的重叠。这是他的理解，细节仍建议看训练侧的解读。`[0:40:26]`–`[0:42:00]`

---

## 第 5 章 灵活的内存共享：把不同 KV 装进同一池 `[0:42:00]` – `[0:59:53]`

![Flexible Memory Sharing：分组装箱与浪费格](../slides/02_00-42-30.webp)

*课堂课件截图，时间戳 `[0:42:30]`。标题 **KV Cache Management: Flexible Memory Sharing**。左侧：统一的逻辑块大小，按原生 token 定义，固定为 **256**，是调度和 cache hit 的基本单位；compressor state 按 SWA 来管，C4 的 window_size=8，C128 的 window_size=128。右侧分 Group 1 Full Attention、Group 2&3 SWA、Group 4 C128 state（as SWA）、Group 5 C4 state（as SWA），并画了 Tensor 1/2/3 的装箱：例如 Tensor 1 的 Full Attention 是 C128 A（2 tok，584B）约 3P，其余组在 Tensor 1 上标了 Wasted 3P；Tensor 2、3 分别装 C4 Indexer、C4 A、SWA、以及 C128A/C4A 的 kv_score 等，也标了若干 Wasted。底部写 ×31，以及 Mostly constant per request。讲者说这是整份材料里最复杂的一页，在描述 vLLM V1 的 KV manager 之后，如何把越来越异构的 KV 块拼好、共享显存。*

要点如下：

- 博客里写过：把不同种类、**大小相近的 KV 分成一组**，组内共享同一块 GPU 内存 / allocator。每种 KV 申请 block 时只拿走其中一块；只要块大小固定，种类之间就可以灵活共享。
- 「决定性因素」是那些 **与 sequence 成正比** 的缓存：从小到大包括压缩后的 C128 注意力、C4 的 indexer、C4 的主注意力。图上按 FP8 画了每种块里有多少头、多少压缩条目，从而要分配 **三种不同大小的 allocator**，再按 GPU 剩余显存按比例切开。
- 剩下的 SWA、以及 compressor state（也当成 SWA），尽可能拼进这三个 allocator。例如普通 SWA 若把 block 选成 **64**、里面存 64 个原始 token，块大小就能对上某一档，比较容易放进去。
- 因为 C4 与 C128 在模型里是 **交替排列**，三种随 token 增长的块常常是一起分配的；某一层若没有对应的另外两块，图上就会出现 **Wasted**（浪费的格子）。这是为了共享池而付出的碎片，不是算错。
- 逻辑块 256 仍然是 **调度和前缀缓存命中** 的粒度，不要和物理 `storage_block_size` 混为一谈。

中间还有观众打断，他停下来对过公式后继续。`[0:59:23]`

---

## 第 6 章 Kernel 优化：融合与双流 `[0:59:52]` – `[1:12:00]` 左右

![C4A Decode Path：默认流与 Indexer 流](../slides/02_01-12-05.webp)

*课堂课件截图，时间戳 `[1:12:05]`。标题 **Kernel Optimizations**，两条是 **1. Kernel fusion**、**2. Multi-stream**。大图标题 **DeepSeek V4 - C4A Decode Path**。顶部 RMS Norm 之后分成多路：左侧 Compressor（APE、State Cache、KV Compression、RMSNorm、RoPE、FP8+Cache）；中间是主路径的 KV / Q 规范化、RoPE、W_O_B 等，标为 **Default stream**（浅紫）；右侧黄色是 **Indexer stream**（Indexer W、Indexer Compressor、Indexer MQA、Top-K Logits / Page Indices / Lengths）。两路在 **Flash MLA** 汇合，之后是 Inverse RoPE、FP8 Quant、FP8 Batched MM、W_O_B。右下角图例区分加权/算力核、小的带宽核，以及若干 Fusion（例如 Fusion 1：Compressor + RMSNorm + RoPE + Cache；Fusion 2：Inverse RoPE + FP8 Quant；Fusion 3：Q Norm + KV RoPE + K 水平插入等）。Default stream 上 CSA 的主 KV 压缩与 SWA 插入是串行的；Indexer stream 则与之并行跑完整的 indexer 管线。*

他承认这张图很复杂，但可以拆开看，也有助于对照代码。粗看起来：

- 左边是 C4 主路径，右边是 indexer 计算。两边相对并行，**只有 Top-k 处才有数据依赖**；在此之前先后顺序不重要。这对应第二个优化：**两个 CUDA stream**，让两边同时占 GPU，把 SM 利用率打上去。
- Prefill 相对更简单，因为不用读之前的 KV。
- 以主路径为例：从 state 进来先算 compressor 的 KV 和刚才说的那些 state；**压缩之后再加 RoPE**（具体原因和训练有关，他没有展开）。结果会量化并写入 cache，后面交给 Flash MLA 直接读。
- QKV 计算和 V3.2 比较像：先 fused 算出 Q/K/V，Q 再经过一层变成多 query 的形态，再和 compressor 的结果一起送进 Flash MLA。
- Indexer 一侧算出 Top-k index，再把对应的压缩 KV 筛出来。两边汇合后，Flash MLA 做真正的注意力。
- 值得注意：这里 Q 和 K 相关的 RoPE 只存了一份，计算前对 K 加了、对 V 也加了，输出也会带上这份影响，所以 Flash MLA 后加了 **Inverse RoPE**，把公式反过来再应用一次，在数学上消掉「唯一多出来的那份影响」，效果相当于只在 K 上用了 RoPE。推导细节请看代码。最后再做输出投影，和以前有细微差别。`[1:02:00]`–`[1:05:28]`

右下角一堆彩色框就是长期做的 **kernel fusion**：把小的、占带宽的操作并进大 kernel，减少启动开销和显存往返。他希望大家看懂「默认流 / indexer 流在 Flash MLA 前汇合」这条主线，不必一次记住每一个小框。

---

## 第 7 章 代码入口、卸载与算子库问答 `[1:12:00]` – `[1:26:56]`

课件最后一页技术内容是 **Key Source Code Files**（他后来说时间不够，可以不自己过代码，但这些指引方便大家自己读或让 AI 辅助）：

- 入口与模型定义：`models/deepseek_v4.py`
- 高层注意力（含 indexer 与主注意力）：`layers/deepseek_v4_attention.py`
- 压缩器（CSA 与 HCA 共用，含 compressor state cache 与 metadata builder）：`layers/deepseek_compressor.py`
- SWA KV cache（含 cache 与 metadata builder）：`mla/sparse_mla.py`
- MegaMoE：内联在 `models/deepseek_v4.py`
- KV cache 布局：`core/kv_cache_utils.py` 里的 `_get_kv_cache_config_deepseek_v4()`

### 现场问答（按课堂上出现的顺序整理）

- **vLLM 相关 PR 应该找谁 review？** 可以直接找他（乔一凡），他再帮忙转给对应同学。`[1:19:30]`
- **现在直接在仓库里写 CUDA 算子太重，未来会不会独立一套算子库？** 要分情况。库里已经有很多算子，实现方式也多样：CUDA、接入的第三方、自己用 Triton 写的，以及最近 DeepSeek 用 Triton 开的一套库（转写为 t kernels / t long，具体项目名请以当时社区名称及课件为准）。是否拆成单独的包，更多是 **Python 包管理** 问题：拆开两边更独立，但版本对齐会痛苦；合在一起则仓库更臃肿。他觉得当前第一优先仍是 **把需要的 kernel 写进去、把性能做上去**；若已经庞大到难管理，再考虑别的组织。另一种可行办法是 **按模型分类放到不同目录**——趋势是：要想把最好的 GPU 性能吃满，优化往往非常模型相关，V4 这些融合未必能直接用到别的模型上。即便单独做算子库，也不能完全解决「模型专用」这个问题。`[1:20:01]`–`[1:22:00]`
- 主持人提到现在 CUDA 里有各种判断和优先级，开发时常常以为会走到某个算子，实际又被排到后面。嘉宾承认这是痛点：不仅算子多、不知道会选哪一个，还受 **隐性条件** 限制，比如某种 KV cache layout 会强制选到某一种。他们想重构，让不同模型尽量不要互相影响，让每个模型的 kernel 选择更清楚。`[1:22:30]`–`[1:23:57]`
- **内部 offloading 目前只支持 CPU，未来会不会支持多级存储？** 他们打算先把 **Mooncake** 接进来，用它的分布式 CPU 内存存储，以及它已有的一定磁盘支持。后续也可能把现有的简单 offloading 做成单机上更好跑的示例。更长期则考虑：现在的 connector 接口是不是最理想，能不能抽出更多共用逻辑，让外部库更容易在不同存储后端（例如某些文件系统或专用存储）之间选择。`[1:23:58]`–`[1:25:00]`
- **V4 相关实现是作为外部库引入还是在 vLLM 里实现？** 他回答现在是 **外部库引入**；MLA 也是外部的。不排除后面再引入或自己实现一部分。`[1:25:00]`–`[1:25:30]`
- **后面会不会跟进 DeepSeek 的技术？** 很难说，主要看模型架构。他们跟着架构走，给模型提供最好的支持。DeepSeek 自己的报告里也觉得这一代很多地方还非常复杂，甚至在考虑下一代能不能简化。`[1:25:30]`–`[1:26:28]`

时间已经约一个半小时，他决定不逐行念代码，让大家按图索骥。`[1:26:28]`–`[1:26:56]`

---

## 第 8 章 怎么 scale：更大的模型、更大的集群、KV 必须能共享 `[1:26:56]` – `[1:32:31]`

有观众问 “how to scale your model”。他先说要分清是 **把模型做大** 还是 **大模型怎么部署**，这是一个模型和系统共同设计的问题，至少有几层：训练上参数量越来越大；推理上集群越来越大；负载也越来越大、越来越多样。

从推理切入：

- 像 **V4 Pro** 这样的模型，已经大到 **一台机器放不下**，再只从单机考虑可能不够，需要更分布式的视角。
- 部署一个模型就要多台机器，更实际的服务还可能要更大尺度的 **EP**（专家并行）或更多机器的 **DP**（数据并行），前面往往还要有共同的调度或分流。
- 输入输出变长后，KV 压力变大，**KV cache offloading 从可选项变成必选项**。
- 如果每台机器只有自己的 KV 空间，尤其在分布式里换一台机器就全部 miss，这肯定不行，所以要重新考虑前缀缓存 / KV 池：它很可能是一个 **分布式的池**，里面可能还有多层。他用 “more is different” 来概括：规模上来之后，很多地方会和平时不一样，也希望听大家的想法。`[1:27:30]`–`[1:30:49]`

主持人补充：他们的 recipe / 部署指引需要好好改——部署策略和 workload 关系很大，小负载和大负载完全不同，H 卡和 B 卡也不一样。很多用户没有精力去试各种策略，做部署的同学也未必了解模型运行的基本原理，可能写出「PP=16」这类并不合适的配置。他们希望按负载、模型、环境、甚至驱动版本，给用户一个 **开箱比较好的部署策略**——不一定是绝对最优，但是比较好的。嘉宾同意，但也说不能全怪用户：这件事确实很复杂，他自己去跑，很多时候也很难确定某一负载下怎样部署最好。直播在这句话附近结束。`[1:30:49]`–`[1:32:31]`

课件最后一页是黑底 **THANK YOU**，底部是 docs.vllm.ai、github.com/vllm-project/vllm、Twitter @vllm_project。

---

## 本期工程经验

- 把 **compressor state 当成滑动窗口** 来管，而不是环形缓冲区，会让 prefix / PD 分离好做得多。
- CSA 相邻压缩块有 **重叠状态**（C4 用 8-token 窗口），不要按「每 4 个 token 完全切开」去实现。
- **逻辑块 256** 管调度和命中，**storage_block_size**（C4=64，C128=2）管物理存放，两套尺度不要混。
- **FP8 不是维度直接减半**，对齐/打包会多出字节（屏幕上是 132、584 这种口径）。
- 异构 KV 要按大小分组共享 allocator，同时接受交替层带来的 **Wasted** 碎片。
- C4A decode 用 **双流** 把 indexer 和主路径并行起来，只在 Top-k 汇合；Flash MLA 后用 **Inverse RoPE** 修正「K、V 都加了 RoPE」。
- 算子先保证性能和齐备，再谈拆库；专用模型优化越来越难通用，选择逻辑要避免隐性 layout 条件让人踩坑。
- 大规模部署下，**KV 的分布式池化 / offloading 会变成必选项**；单机配方不够用。先接 Mooncake 这类已有分层存储，再抽象更干净的 connector。
- 给用户的不应是「自己猜 PP/TP」，而是按负载、机型给出一个 **开箱较好的 recipe**。

## 本期重点回顾

1. DeepSeek V4 在 vLLM 里要支持的不是「又一个稠密 Transformer」，而是 **mHC + 交错的 CSA/HCA + 哈希路由 / MegaMoE + MTP** 一整条链路。
2. CSA 用压缩降低计算与部分容量，再用 indexer 做 Top-k；HCA 不做稀疏，只靠更高压缩比。两者一起支撑约 **1M 上下文**。
3. 按课件口径，30 层 C4A + 31 层 C128A 在 1M 下大约 **9.62 GiB / 序列**，约为 DSV3.2 的 **1/8.7**；数字成立条件是逻辑块 256、给定的层数和 FP16 主账，窗口状态还要另计。
4. 系统侧的关键不是单点 kernel，而是 **Hybrid KV 共享池 + 双流融合 decode + 面向多机的 KV/卸载/部署配方**。
