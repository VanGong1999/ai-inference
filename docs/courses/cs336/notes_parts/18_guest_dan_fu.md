# 第 18 讲：Guest Lecture: Dan Fu（推理服务与 Megakernels）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键幻灯片、公式、对照表和曲线已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/18/` 下，正文用相对路径 `../slides/18/文件名.jpg`。本讲是嘉宾课，幻灯片在投影和全屏讲义之间切换；正文只嵌入干净的全幅幻灯片，不嵌入讲台说话镜头或带残留投影的画面。不要把 536 张 unique 抽帧全部塞进正文。本讲没有配套 `lecture_18.py`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Guest Lecture: Dan Fu** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Dan Fu**（屏幕自我介绍：UCSD、Together AI；https://www.danfu.org/） |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 11 分 40 秒**（成片 `ffprobe` 时长 4300.474921 秒，视频流 4300.433333 秒；Invidious `lengthSeconds=4300`。课站 / 目录常写成 **1:11:41**） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 6 月 5 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=9EEm4iMAF5s |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中没有 `lecture_18.py`。笔记以课堂口播和屏幕为准。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 口播与屏幕的几处对照：口播把 Groq 说成 “LPU Grok chips”，把 KV cache 偶尔说成 “KB Cache” / “KC Caches”；幻灯片 *KV Cache — Offload, Prefetch, Share* 把 hierarchy 拼成 **hierss**；融合核的标题是 **ThunderGQA**，后面的库名是 **ThunderKittens**。开场那组「100M 到 500B、四年」的缩放图，来自讲者两年前的求职报告；口播补充今天的 frontier 大概是 **5 到 10 万亿参数**，以口播的更新为准，图仍按屏幕 2018–2022 的 500B 来读。
- 问答阶段镜头几乎一直停在讲者身上（量化 / NVFP4、DeepSeek MLA、融合 NCCL、DeepSeek 4 的 MoE megakernel），没有对应的干净全幅幻灯片，这些内容按口播写出，不编造屏幕上没有的格子。

## 1. 把电变成 token，再变成智力

标题就是这堂课的主题：**Inference: Turning Electricity into Intelligence**。前面 17 讲主要在讲怎样从零把模型训出来；Dan 从另一头来——真正把模型**服务**出去时，系统长什么样。他同时代表自己的研究，以及 **Together** 这家 AI 云（GPU、Inference、Fine-Tuning）。推理引擎、GPU kernel，才是把「沙子做的 GPU」变成有用智力的发动机：油本身不能让车跑，得有引擎。

这组「新工业革命」的幻灯片，是他两年前求职时做的。屏幕上的参数曲线写的是：**Scaling in Model Size: 100M to 500B in Four Years**（2018 年的 1 亿，到 2022 年的 5000 亿）。图上能读到 ELMo 94M、BERT-Large 340M、GPT-2 1.5B、T5 11B、GPT-3 175B、Megatron-Turing NLG 530B。右侧的新能力三条是：像人的对话、写代码（包括「这套幻灯片里的 kernel」）、分析复杂文本。口播立刻把时间线拉到今天：frontier 大概已经是 **5 到 10 万亿参数**。

![两年前的求职幻灯片：四年从 1 亿做到 5000 亿参数](../slides/18/18-00-02-40.webp)

**图：`18-00-02-40.jpg`（00:02:40）。** *100M to 500B in Four Years* 以及 2022 的 **500 billion**，以屏幕为准。这是旧图；口播补充的 5–10 万亿不要画进这条曲线。

类比来自 1902 年的曼哈顿：屏幕写 **130,000** 匹工作用马，每天产 **22 磅** 粪。当时的结论是「对马粪毫无办法」。口播接着说：十年后的 **1912** 年，汽车数量已经超过马——问题不是被「解决」的，而是被替换掉的。干净的全幅页只留下了 1902 这一半（1912 的汽车图出现时镜头在讲者身上），1912 这一句以口播为准。

![1902 年曼哈顿的 13 万匹工作用马](../slides/18/18-00-03-48.webp)

**图：`18-00-03-48.jpg`（00:03:48）。** *1902: 130,000 horses working in Manhattan… (producing 22 pounds of manure a day!)* 以屏幕为准。

对语言模型来说，规模很大程度上是 GPU 堆出来的，所以 **GPUs are the new oil**。屏幕两侧是 2025 年的两则新闻：左是 **January 21, 2025** 的 Stargate，标题写成 *OpenAI $500B Investment in GPU Data Centers*；右是 **May 13, 2025**，HUMAIN 与 NVIDIA 在沙特建 AI 工厂。红色注释是 *(History Rhymes…)*。

![GPU 是新的石油：Stargate 的 5000 亿美元和沙特的 AI 工厂](../slides/18/18-00-04-50.webp)

**图：`18-00-04-50.jpg`（00:04:50）。** $500B、两则新闻的日期，以屏幕为准。

但油必须进引擎才有用。推理引擎和 kernel，就是把电变成智力的那一层。模型本身是操作的 DAG（注意力、前馈、残差）。课上希望留下的一句话是：如果你懂推理、懂推理引擎、懂 GPU kernel，你就能在算法这一层做全栈创新。

![推理是把电变成智力的引擎；模型是操作的 DAG](../slides/18/18-00-05-35.webp)

**图：`18-00-05-35.jpg`（00:05:35）。** 标题 *And Inference is the Engine Turning Electricity into Intelligence*，以及 *ML Models are DAGs of Operations*，以屏幕为准。

今天三条线：token 的一生；用 megakernel 做更快的解码；以及一个新的环状模型 **Parcae**。中间那张柱状图已经提前剧透了后文的结果：Llama-1B、BF16、batch size 1 的解码吞吐，把 vLLM、SGLang 和 Megakernel 放在 H100 与 B200 上比。

![本讲三条线：token 的一生、Megakernels、Parcae](../slides/18/18-00-06-28.webp)

**图：`18-00-06-28.jpg`（00:06:28）。** 三个栏目以屏幕为准。柱状图的精确高度见后文 41:30 的放大页。

## 2. Token 的一生：从请求进来，到 token 出去

这部分幻灯片由他的学生 **Austin Silveria** 根据在 Together 的经验整理。屏幕上甚至专门有一页警告：*The following slides are all AI-generated… but they're pretty good! *don't look too closely at the text*。Dan 口头也重复了这句——图很漂亮，但不要对每一处装饰性小字过于认真；本笔记里的数字，仍然只采用能稳定读清的屏幕正文。

一条推理引擎的流水线，从左到右是：

- **Request In**
- **Scheduling**：continuous batching、chunked prefill
- **KV Cache**：radix tree、prefix sharing、offload + prefetch
- **Execution**：prefill、decode loop、CUDA graphs
- 分叉出 **Disaggregation**：prefill/decode 拆开，异步 RDMA 传输
- **Parallelism**：TP、wide EP、attention DP
- **What's Next**：NVL72 上的容错、1M+ 的 context parallelism
- **Tokens Out**

角落还有 **Bug Stories**：NaNs、KV 损坏、可观测性。

![一条推理引擎里都有哪些积木](../slides/18/18-00-08-48.webp)

**图：`18-00-08-48.jpg`（00:08:48）。** 流水线各站的标签以屏幕为准。

### 2.1 先问清楚：我们在优化什么？

不同产品看到的输入 / 输出长度分布完全不一样。有的请求有上万 token 的上下文，有的是多轮 agent，轮与轮之间还有空隙。屏幕把「工作负载形状」和 SLA 放在一起：

SLA 目标以屏幕为准：

- **TTFT < 500 ms**（time to first token——prefill 速度；口播说「希望第一批 token 在一秒内回来」，屏幕写的是 500 ms）
- **TBT < 30 ms**（time between tokens——decode 速度）
- **target QPS per GPU**（吞吐效率）

左侧的示例分位数（屏幕注明 *example values*）包括：输入/输出长度与 cache 命中率，p50 是 **512 / 256、60%**，p99 是 **4096 / 1024、98%**；每段会话的轮数 p50=**7**、p99=**50**；轮间隔 p50=**10s**、p99=**300s**。底下一句说得很干脆：同样的延迟目标，会因为 ISL、OSL、命中率、轮数和轮间隔，变得很容易，或根本做不到。轮间隔还决定 KV 要在 GPU 上挂多久。

![TTFT 小于 500 毫秒，TBT 小于 30 毫秒](../slides/18/18-00-13-32.webp)

**图：`18-00-13-32.jpg`（00:13:32）。** 三个 SLA 框和示例分位数以屏幕为准。

### 2.2 从请求到 token：prefill 算力密集，decode 吃带宽

一条请求进来以后：先分词，再调度，再 **prefill**，然后进入 **decode loop**，最后 detokenize，流式吐出 token。屏幕标明：prefill 是 **compute-bound**；decode 是 **memory-bandwidth-bound**，每步一个 token（有投机解码时可以一次几个）。引擎真正在跑的是：schedule → execute → sample → 再转一圈。

例子：10,000 个 token 的提示进模型，只要先算出 1 个下一个 token——这就是 prefill，和训练时一次吃进整段序列很像，也是 FlashAttention 这类 kernel 能吃饱 GPU 的地方。之后每生成一个 token 都要把整份权重再扫一遍，于是变成内存带宽瓶颈。口播还提到 280 GB 显存的 GPU：模型太大时要在多卡上切，专家也可以按 token 路由到不同 GPU。

![从请求到 token：prefill 算力密集，decode 受内存带宽限制](../slides/18/18-00-13-45.webp)

**图：`18-00-13-45.jpg`（00:13:45）。** *compute-bound* / *memory-bandwidth-bound* / *one token per step*，以及底部的循环，以屏幕为准。

### 2.3 Continuous batching：飞行中接纳新请求

调度不是「等所有人做完再开下一批」。屏幕上的六步示意：长请求 A 还在跑，短请求 B 先结束并把槽位让出来；新请求 C 在中途加入；再让出槽位给 D。右侧两个检查是：KV 块还够不够；microbatch 有没有超过最大 token 数。底部写：**chunked prefill**——长提示切成块，和 decode 交错，避免一次 prefill 把整条流水线堵住。

![连续批处理：中途加入新请求，长提示切块](../slides/18/18-00-17-45.webp)

**图：`18-00-17-45.jpg`（00:17:45）。** Step 1–6 的示意和底部 *chunked prefill* 以屏幕为准。

### 2.4 KV cache：radix tree 做前缀共享

同一套系统提示会被很多会话共用。屏幕上的 radix tree：先走共享的 `s_p1…s_p3`（system prompt），命中后再只为新 token 补计算。图例写：一个方块是 **32** 个 token，形状是 `[layers, 32, hidden_dim]`，块哈希是 `f(content, parent)`。前缀对得上，就不用把 10,000 个 token 再 prefill 一遍。

![用 radix tree 共享系统提示的 KV](../slides/18/18-00-18-22.webp)

**图：`18-00-18-22.jpg`（00:18:22）。** *system prompt (shared)*、cache hit / cache miss，以及 32 token 的图例，以屏幕为准。

### 2.5 并行：张量并行切权重，专家并行切路由

一张卡放不下时，常见两种切法。**张量并行**：权重矩阵切到 GPU 0–3，每张卡都有所有层的一份，用 allreduce 同步激活。**专家并行**：learned router 把 token 送到拥有对应专家的卡上，每张卡拿的是完整的专家，而不是一层的一片。

![张量并行切权重，专家并行按路由分专家](../slides/18/18-00-19-00.webp)

**图：`18-00-19-00.jpg`（00:19:00）。** *every GPU has a shard of all layers* 与 *each GPU owns full experts*，以屏幕为准。

### 2.6 把 prefill 和 decode 拆到不同的工人上

prefill 像训练，要吃满算力；decode 很吃带宽，而且每生成一个 token 就要跑一次。所以 Together 这类系统往往把它们拆开。屏幕上的 Prefill Worker 用 **TP4** 打满 FLOPS，异步跑 prefill loop，KV 准备好了放进 holding buffer；router 把请求和 KV 的位置交给 Decode Worker，decode 侧先问「KV 收到了没有」，再进入异步 decode loop。decode 侧还可以用 **wide EP**（专家切到很多卡）和 **attention DP**（注意力沿 batch 维切）。底部的结论：拆开以后，两边可以选不同的并行策略——prefill 冲算力，decode 冲吞吐。

NVIDIA 买推理芯片、以及 OpenAI 和 Cerebras 的合作，课上也被放在这个差异上：decode 和 prefill 太不一样，有人会用 Groq 的 LPU 或 Cerebras 的晶圆专门做 decode（口播说 “LPU Grok chips”，指的是 Groq）。

![Prefill 工人冲算力，Decode 工人冲吞吐](../slides/18/18-00-19-58.webp)

**图：`18-00-19-58.jpg`（00:19:58）。** TP4、KV holding buffer、RDMA fetch，以及 wide EP / attention DP，以屏幕为准。

### 2.7 生产里的 bug：单元测试抓不到的那 0.001%

规模到「数万亿 token」以后，会遇到概率大约 **0.001%** 的事件。屏幕上的三则生产故事：

- **NaN bug**：早期 kernel 启动带来的静默损坏，有效输出掉到接近 0 再跳回来；
- **tool call merge bug**：完成长度突然被抬高（completion length shift）；
- **KV length bug**：token 值分布里冒出一丛异常，模型开始吐随机中文字符。

底部写：**production observability catches what unit tests miss**。口播补充：有一次被怪到量化头上，真正原因却是 kernel 读了未初始化的显存，再送进注意力。循环要跑上万步时，这种错误会一直被放大。

![生产可观测性抓住单元测试漏掉的 bug](../slides/18/18-00-22-12.webp)

**图：`18-00-22-12.jpg`（00:22:12）。** 三个红框标题和底部那句话以屏幕为准。

### 2.8 把 KV 做大：GPU → 钉住的 CPU 内存 → NVMe，再预取回来

KV 越大，重复前缀就越能命中。GPU 显存先被用满，于是层层往下放。屏幕上的单工人层次（标题拼成 *Memory hierss*）是：

- **GPU HBM**：hot blocks，LRU 淘汰到下一层，并向上预取；
- **pinned CPU memory**：warm blocks；
- **NVMe disk**：cold blocks。

调度队列在请求真正排上之前，就可以提前把 KV 块预取上来。预填工人之间还可以用 RDMA 共享 cache，避免热门前缀被重复 prefill。目标写在底部：**KV cache is already in GPU memory by the time the request runs**。如果你能预知未来，就把下一轮要用的块先搬回来。

![KV 从 HBM 下放到钉住的 CPU 内存和 NVMe，并提前预取](../slides/18/18-00-27-38.webp)

**图：`18-00-27-38.jpg`（00:27:38）。** 三层存储和 prefetch / RDMA sharing 以屏幕为准。标题里的 *hierss* 是屏幕拼写。

### 2.9 NVL72 上的 Wide EP：32 张卡以上，故障是常态

上一代 Blackwell 把 **72** 张 GPU 连在一起（NVL72）。Wide EP 的前向：E0–E35 分到很多组卡上，learned router 做 all-to-all，把 token 送到拥有该专家的 GPU，再 all-to-all 把结果收回来。屏幕写：wide EP = 高 batch + decode 上的高算术强度。

但节点会挂。一张卡掉了，它上面的专家和正在飞的 KV 都没了。屏幕给出三步：取消受影响的请求，从 cache 或从头再 prefill；把孤儿专家迁到还活着的 GPU 和热备上；把故障节点上还在飞的请求排空。底部：**at 32+ GPUs per worker, failures are routine**——必须自动检测、迁移专家、重放请求。口播的问题是：模型已经切到 64 张卡、要服务上万亿 token 时，一张 GPU 挂了怎么办？

![NVL72 上的 Wide EP，以及节点故障时怎么收场](../slides/18/18-00-27-40.webp)

**图：`18-00-27-40.jpg`（00:27:40）。** E0–E35 的 all-to-all，以及节点故障的三条动作，以屏幕为准。

### 2.10 百万级上下文：按序列切开，而不是再拉一条流水线

**1M+ Context — Context Parallelism**：把 **1,000,000+** token 的上下文切到 GPU 0–5，每张卡只存本地 KV，分区间做 cross-partition attention。底部写：按序列切，是为了避免 pipeline bubble；这是一种「纯粹靠工程才能用起来」的能力。

![百万 token 上下文按序列切到多卡](../slides/18/18-00-31-12.webp)

**图：`18-00-31-12.jpg`（00:31:12）。** *1,000,000+ tokens* 和每张卡的 local KV cache，以屏幕为准。

### 2.11 Cache-aware Prefill-decode Disaggregation（CPD）

Together 和斯坦福前几个月的工作：**CPD**。不是所有请求都该进同一组 prefill 卡。屏幕上的路由器把请求分成三类：

- **Cold requests（低 cache 命中）** → Pre-prefill nodes；
- **Warm requests（高 cache 命中）** → Prefill nodes，并和分布式 KV cache 做异步读写；
- Decode 仍走 Decode nodes，经高速 RDMA 取 KV。

口播给出的经验是：大约 **10%** 的请求非常新、会带来成千上万的新 token，不要把它们和热请求挤在同一组 prefill GPU 上。结果页的标题是 **CPD: Up to 40% faster long-context LLM serving**。柱状图以屏幕为准：左边 **2P1D vs. CPD 1D** 标了 **40% faster**，右边 **2P2D vs. CPD 2D** 标了 **35% faster**（图例：2P=2 个 prefill 节点，1D/2D 是 decode 节点数）。口播说的「到 40%」对应左边这根柱。

![按冷热请求把 prefill 拆开](../slides/18/18-00-33-22.webp)

**图：`18-00-33-22.jpg`（00:33:22）。** Cold / Warm / Decode 三条路径和分布式 KV，以屏幕为准。

![CPD 最高加快 40%，另一组对照是 35%](../slides/18/18-00-34-02.webp)

**图：`18-00-34-02.jpg`（00:34:02）。** 40% 与 35% 两处标注以屏幕为准，不要合成一个数。

## 3. Megakernels：让 decode 逼近 GPU 的光速

decode 的根本困难是：每吐一个 token，都要把整个模型再跑一遍。GPU 在这种负载下，常常像一个「荣耀的内存搬运工」。传统写法是：一个操作写一个 kernel——matmul 一个，attention 一个。H100 上有 **132** 个 SM（这个数字来自口播）。即使单个 kernel 写得很好，kernel 启动、同步、拆除，以及不同 SM 收尾时间不一致（straggler），都会在时间轴上留出空白。

屏幕上的两张图把浪费画了出来：先是「有的处理器先做完、别人还在收尾」；再把一次 attention 拆成 Kernel Launch、Load from Memory、中间的计算、Write to Memory、**Tail Effects (stragglers)**、Kernel Teardown，然后下一轮再 Launch。空档会在 kernel 之间累积。

![Kernel 启动、收尾和 straggler 留出的空档](../slides/18/18-00-36-45.webp)

**图：`18-00-36-45.jpg`（00:36:45）。** 红色框里的 Launch / Load / Write / Tail Effects / Teardown 以屏幕为准。

解法是 **把整段 decode 写成一个 megakernel**，而不是一串小 kernel。这和 FlashAttention 的融合是同一类想法，但对象是「整段推理」，GPU 被当成很多可以精细调度的 SM。屏幕标题是 **Solution: Fused Megakernels (ThunderGQA)**：上面是 *Unfused, Unscheduled, and Unloved*（BAD），下面是 *Fused, Scheduled, and Loved*（GOOD）。右侧四条：用一个 megakernel 从头调度到尾；SM 之间用 HBM 当 backing semaphore，做细粒度交叠；消掉 kernel launch 开销；**Attention inference kernel: 1.3–1.7x faster**（口播说的 30% 到 70%，与这行一致）。

一个关键手法：在 QKV + RoPE 还没算完时，就开始把 KV cache 往 attention 里搬；attention 还没结束，就开始加载后面 O 投影的权重。控制粒度细了，才能把「下一步要用的数据」和「这一步还在算的东西」叠起来。

![融合成一个 megakernel，注意力核加快 1.3 到 1.7 倍](../slides/18/18-00-38-28.webp)

**图：`18-00-38-28.jpg`（00:38:28）。** ThunderGQA、BAD / GOOD，以及 1.3–1.7x，以屏幕为准。

实现上他们写了比较复杂的 CUDA：每个子核一个文件，再加一块虚拟化的共享内存。配套库是 **ThunderKittens**（可以想成偏底层的 Triton）。屏幕上的金字塔把存储层次写全：寄存器 tile **64 KB、130 TB/s**（`rt<M, N>`）；swizzled shared tile **227 KB、33 TB/s**（`st<M, N>`）；L2 **50 MB、12 TB/s**；HBM **80 GB、3 TB/s**。右边是 load/store worker 和 compute worker 的示意代码。问句是：什么样的抽象，才能抓住这些硬件模式？

![ThunderKittens：按寄存器、共享内存、L2、HBM 分层的抽象](../slides/18/18-00-40-40.webp)

**图：`18-00-40-40.jpg`（00:40:40）。** 金字塔上的容量和带宽以屏幕为准。

回报写在结果页上：**Payoff: Near Speed-of-Light Decoding Inference**。同一张 Llama-1B、BF16、batch size 1 的解码吞吐图被放大：紫色 vLLM、橙色 SGLang、青色 Megakernel，左右是 H100 和 B200。红色结论：**Megakernel achieves 72% bandwidth utilization on H100 — near GPU speed of light!** 柱的精确高度以原图为准；课上强调的是「已经相当接近这块 GPU 物理上能搬动的速度」。

![H100 上达到 72% 的带宽利用率](../slides/18/18-00-41-30.webp)

**图：`18-00-41-30.jpg`（00:41:30）。** 72% 这行以屏幕为准。图例是 VLLM / SGLang / Megakernel。

## 4. Parcae：把环状 Transformer 做得可训练、可缩放

第二部分是和斯坦福、Together 合作的 **Parcae**：不是把 token 一次过完 Transformer，而是把激活传回去，让同一组块多跑几圈。讲者把它叫做 *principled looped transformers*。动机是：是不是只能把参数和数据一起放大？能不能把「循环次数」也当成一个缩放轴？

结构画成：一个前处理 \(\mathcal{P}\) 给出 \(h_0\)，然后同一块 \(\overline{\mathcal{R}}\) 反复作用，得到 \(h_1,h_2,\ldots,h_T\)，最后再进一个 \(\mathcal{C}\) 得到输出。好处（口播）包括：同样参数可以多做几次计算、表达能力更强。但早期的 looped Transformer 超参极不稳定，会出很大的 loss spike。

![把激活传回同一组 Transformer 块](../slides/18/18-00-43-35.webp)

**图：`18-00-43-35.jpg`（00:43:35）。** \(\mathcal{P}\) / \(\overline{\mathcal{R}}\) / \(\mathcal{C}\) 的接法以屏幕为准。

关键洞察是：把它看成残差上的一个离散动力系统（SSM）。屏幕上的更新是

\[
h_{t+1}=\overline{A}h_t+\overline{B}e+\overline{\mathcal{R}}(h_t,e)
\]

以前的做法：Addition 取 \(\overline{A}=\overline{B}=I\)；Concatenation 让 \(\overline{A},\overline{B}\) 成为可学习矩阵。线性化以后（*Residual Dominates Magnitude*），闭式解是

\[
h_{t+1}=\overline{A}^{t}h_1+\Bigl(\sum_{n=0}^{t-1}\overline{A}^{n}\Bigr)\overline{B}e
\]

（指数 \(t\) 和 \(n\) 在屏幕上被红框标出。）关键量是 \(\overline{A}\) 的 **谱半径** \(\rho(\overline{A})\)。Addition 的 \(\rho=1\)，只是边际稳定；Concatenation 的谱半径可以是任意实数，因而是不稳定的。

![线性化之后，稳定性由谱半径决定](../slides/18/18-00-50-15.webp)

**图：`18-00-50-15.jpg`（00:50:15）。** 闭式解和 *Key Quantity: Spectral Radius* 以屏幕为准。Addition / Concatenation 两行也在表里。

**Parcae** 的修法是给 \(A\) 加 **负对角**，给 \(B\) 加 **范数**：\(\overline{A}=\mathrm{ZOH}(\mathrm{Diag}(-\exp(\mathbb{R}^{d_h})))\)，\(\overline{B}=\mathrm{Euler}(\mathbb{R}^{d_h\times d_e})\)，从而 \(\rho(\overline{A})<1\)，LTI 意义下是 **stable**。屏幕把三行对照写全。

![用负对角和范数把谱半径压到小于 1](../slides/18/18-00-51-52.webp)

**图：`18-00-51-52.jpg`（00:51:52）。** PARCAE 一行的 \(\mathrm{ZOH}\) / \(\mathrm{Euler}\) / \(\rho(\overline{A})<1\) / *stable*，以屏幕为准。

稳定之后，loss 曲线不再乱跳，课上还对照了先前的 looped Transformer：同样的基本结构，Parcae 的质量也更高（这一页的具体格子以原表为准，这里不把看不清的分数抄进来）。然后就可以问：训练 FLOP 应该怎样在参数 \(N\)、数据 \(D\) 和循环次数之间分配？传统缩放律仍写成

\[
\hat{\mathcal{L}}(N,D)=E+X\cdot N^{-x}+Y\cdot D^{-y}
\]

屏幕把「只缩放参数和数据」的等损失线画出来，并多问了一句：**Recurrence?** 口播里有一句「训一个 1 万亿参数的模型、用 35 万亿 token」，对应的是传统「参数和数据一起放大」的想象；具体刻度以这页图为准，不要把口播的「1T / 35T」写进图上没有标出的格子。

![传统缩放律只调节参数和数据，循环次数是新的轴](../slides/18/18-00-55-48.webp)

**图：`18-00-55-48.jpg`（00:55:48）。** \(\hat{\mathcal{L}}(N,D)\) 以及 *What to Scale* 三条，以屏幕为准。

最后一张对照表的标题是 **Scaling Recurrences > No Recurrence, More Data**。左边是 Parcae Small **140M** 和 Medium **370M** 的验证损失曲线：蓝线是预测的最优循环 \(\mu^*_{\mathrm{rec}}\)，橙线是固定深度 \(\mu_{\mathrm{rec}}=1\)；点是实验值，线是 Pareto 前沿。右边的 Downstream Core Scores 以屏幕为准：

| 规模 | FLOPs (\(\times 10^{18}\)) | Optimal Looping | Fixed-Depth |
| --- | ---: | ---: | ---: |
| 140M | 1 | 7.6 | 7.9 |
| 140M | 4 | 11.2 | 10.7 |
| 140M | 16 | 14.6 | 13.0 |
| 140M | 64 | 16.2 | 15.0 |
| 370M | 32 | 15.2 | 16.8 |
| 370M | 64 | 18.1 | 18.1 |
| 370M | 128 | 20.1 | 18.1 |

课上的读法是：把循环次数和参数、数据一起按幂律放大，往往比「同样 FLOP、不加循环、只堆数据」更好。口播的总结是：三个量应该一起缩放。

![同样 FLOP 下，最优循环次数往往优于固定深度](../slides/18/18-00-58-35.webp)

**图：`18-00-58-35.jpg`（00:58:35）。** 140M / 370M 两张表的格子以屏幕为准。

## 5. 收束与问答

幻灯片上的 takeaway 只有一句：**Understanding inference and GPU kernels enables full-stack innovation in ML algorithms.**

![收束：懂推理和 kernel，才能做全栈的算法创新](../slides/18/18-00-59-48.webp)

**图：`18-00-59-48.jpg`（00:59:48）。** 这一句以屏幕为准。后面大约十分钟是问答，镜头停在讲者身上，下面按口播整理。

关于 Parcae 的训练：是从头训带循环的模型，不是把已经训好的 Transformer 再绕几圈。循环块如果足够小，甚至可以单独写成一个很快的 megakernel 圈；有的推理芯片（口播举 Cerebras）只有大约 **250 MB** 的片上内存，块小到能常驻，就不必反复从外面搬权重。

Megakernel 非常吃人力。一个熟练的 kernel 工程师，在一种硬件上，大概能为 **两到三个模型**、**batch size 1 到 16** 写出 megakernel；batch 改成 **17**，往往得从头来。所以 Together 也在想办法把这条路变得不那么手工。不必把整个模型都做成一个大核：DeepSeek 4 公布时，给 MoE 的推理层做了一个能把通信算进去的 megakernel——常常是「一段计算一个小核」，而不是「整个模型一个核」。多卡时，也可以把 **NCCL** 调用融进 megakernel；这时往往就受 NCCL 本身的延迟限制。

服务端几乎总是先被 **显存** 卡住。能塞进更多 KV，就少切几张卡、多保住上下文。若你打算在 NVIDIA 上线，今天往往会在 **NVFP4** 上训，而不是训完再转。循环或新结构如果能减小常驻足迹，既可能提高质量，也可能纯粹是为了把推理成本打下来。

工作负载会反过来压结构。Agent 多轮、要尽量让 KV **保持热**；纯批处理对 KV 热度不那么敏感。DeepSeek 的 **MLA** 一类注意力，就是在打 KV 的体积；若 KV 还能用更低精度来存，体积会再降一截。另一个更大的分叉是：因果注意力还是双向注意力——纯批处理可以先做一次双向，再在需要生成的地方才进入 decode。

针对特定芯片（Cerebras、Groq）时，先看这块芯片有多少内存，再把模型（和足够的 KV）裁到能放进去。如果你面向的是 NVIDIA，今天的常见选择是在 **NVFP4** 上直接训，而不是训完再量化；这既是质量问题，也是「上线时显存和吞吐能不能打平」的问题。Agent 编码和大批量离线任务，会把你推向不同的结构：前者要 KV 热、前缀共享和 MLA 这类省 cache 的注意力；后者可以先做一次双向，再在需要生成的地方才进入 decode。

## 工程经验

- **推理引擎才是把电变成智力的那一层。** 模型是操作的 DAG；没有调度、KV、prefill/decode 和 kernel，GPU 只是沙子。懂这层，才能反过来改算法。
- **先写清 SLA，再谈优化。** 屏幕上的默认目标是 TTFT < 500 ms、TBT < 30 ms，再加上每张 GPU 的目标 QPS。同样的延迟，在「短提示、高命中」和「上万 token、轮间隔 5 分钟」里难度完全不同。轮间隔还决定 KV 要在 GPU 上挂多久。
- **Prefill 冲算力，decode 冲带宽，拆开它们。** 10,000 个 token 的提示只 prefill 一次，之后每个输出 token 都要再扫一遍权重。拆到不同工人后，prefill 可以用 TP 打满 FLOPS，decode 可以用 wide EP 和 attention DP。chunked prefill 把长提示切块，与 decode 交错，避免一次算力高峰堵住整条流水线。
- **KV 要又大又热，而且要能预取。** Radix tree 按 32 token 一块做前缀共享；共享系统提示就不必每次再 prefill。显存用满以后，按热/温/冷放到 HBM、钉住的 CPU 内存和 NVMe 上，在请求入队前就把块预取回 GPU。工人之间再用 RDMA 共享热前缀。
- **请求要按冷热分流。** 大约 10% 的请求是全新的、会写下成千上万的新 token，不要和热请求挤在同一组 prefill 卡上。CPD 这套路由器，在 2P1D 对照里加快 **40%**，在 2P2D 对照里加快 **35%**。
- **卡多了，故障是常态，不是例外。** NVL72 把 72 张 GPU 连在一起；wide EP 要做两次 all-to-all。32 张卡以上的工人里，掉节点会丢掉专家和正在飞的 KV，必须自动取消、迁移、从 cache 或从头再 prefill。百万上下文则按序列切开，避免再引入 pipeline bubble。
- **Decode 的浪费往往不在数学，而在 kernel 之间的缝。** 启动、拆除、straggler，会在 132 个 SM 上留下空白。把一段 decode 融成 megakernel（屏幕上的 ThunderGQA），注意力核可以快 1.3–1.7 倍；在 H100 上他们报到 **72%** 的带宽利用率。QKV 还没算完就开始搬 KV，attention 还没结束就预取 O 投影，这种交叠只有在一个核里才好做。
- **Megakernel 很强，但极吃手工。** 一个熟练工程师，一种硬件、两三个模型、batch 1–16，常常就到顶了；batch 17 可能要重写。不必强求「整个模型一个核」——给 MoE 通信层单独做一个能融合 NCCL 的核，往往更现实。
- **生产里 0.001% 的事件，单元测试抓不住。** 未初始化显存、KV 长度算错、tool-call 合并错误，都会在上万步的循环里被放大，看起来像「突然开始重复同一个 token」或吐出随机中文。要把可观测性当成推理栈的一部分，不要先怪量化。
- **算法也可以从推理约束里长出来。** Parcae 把循环次数当成第三条缩放轴，但必须先把残差上的谱半径压到小于 1（负对角 + 对 \(B\) 做范数），训练才稳。140M / 370M 的表上，同样 FLOP 下最优循环次数往往优于固定深度。结构如果能缩小常驻足迹，既可以多塞 KV，也可以对准 Cerebras / Groq 这类片上内存只有几百 MB 的设备。Agent 工作流要尽量让 KV 保持热；批处理对热度不那么敏感。计划在 NVIDIA 上线时，今天往往会直接在 NVFP4 上训。
- **服务侧的新 kernel，会改变你愿意训什么模型。** 口播把推理引擎比作内燃机：有了更省 KV 的注意力（例如 MLA）、能融合通信的 MoE 核、或能把循环块常驻在片上内存里的小 megakernel，你才会敢把上下文做长、把专家切宽、或者把循环次数当成缩放轴。先看这块芯片能放下多少权重和 KV，再决定模型长什么样。

## 数字核对与口播勘误

- 时长以成片为准：**4300.474921 秒 ≈ 1:11:40**（目录常写成 1:11:41）。
- 旧缩放图：2018 年 100M 到 2022 年 **500B**。口播更新：frontier 约 5–10 万亿参数。
- 1902 年曼哈顿 **130,000** 匹工作用马，每天 **22** 磅粪。1912 年汽车超过马，来自口播。
- Stargate 新闻页写 OpenAI **$500B** GPU 数据中心（January 21, 2025）；HUMAIN × NVIDIA 是 May 13, 2025。
- SLA：**TTFT < 500 ms**，**TBT < 30 ms**。示例分位数里 p50 为 512/256、命中 60%，p99 为 4096/1024、命中 98%。
- KV 块：**32** token；NVL72 为 **72** 张 GPU；Wide EP 图上是 E0–E35；32+ GPU 的工人要把故障当常态。上下文并行： **1,000,000+** token。
- CPD：最高 **40%**（2P1D），另一组 **35%**（2P2D）。约 10% 的请求非常新，来自口播。
- H100 有 **132** 个 SM（口播）。ThunderGQA 注意力核 **1.3–1.7x**。H100 上 megakernel **72%** 带宽利用率。ThunderKittens 金字塔：寄存器 64 KB / 130 TB/s，shared 227 KB / 33 TB/s，L2 50 MB / 12 TB/s，HBM 80 GB / 3 TB/s。
- Parcae：140M / 370M 的 Downstream Core Scores 以 58:35 的表为准。谱半径：Addition \(\rho=1\) 边际稳定，Concatenation 不稳定，Parcae \(\rho<1\) 稳定。
- 屏幕拼写：*Memory hierss*。口播 “Grok chips” 指 Groq；“KB/KC cache” 指 KV cache。

## 本讲未展开、相邻各讲的位置

- FlashAttention、Triton 和 kernel 的基本写法，在第 6 讲。张量并行、流水线并行和专家并行的训练侧，在第 7、8 讲。
- 推理侧的 KV cache、投机解码和批处理，在第 10 讲已经从语言模型作业的角度讲过；本讲把它们放到生产服务和拆分式 prefill/decode 里，又往前走了一步。
- 缩放律的经典形式 \(N\) 与 \(D\)，在第 9、11 讲；本讲的 Parcae 是把循环次数加进同一套思想，而不是改写那两讲的公式。
