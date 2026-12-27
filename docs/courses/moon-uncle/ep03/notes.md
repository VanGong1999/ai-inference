# [EP03][精剪版] 大模型推理，从 vLLM 看 PD 分离：完整学习笔记

> 目标：不看视频、只看这份笔记，也能学会这期里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件便利贴、源码演示和架构讲解截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在同级目录 `slides/` 下，按「时-分-秒.jpg」命名；正文用相对路径 `slides/文件名.jpg`。请把 `notes.md` 和 `slides/` 放在同一文件夹里打开。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **[EP03][精剪版] 大模型推理，从vllm看PD分离** |
| 频道 | [月球大叔](https://www.youtube.com/@uncle_moon_x)（@uncle_moon_x，UCojneWQvPkZuAHxB99oubzQ） |
| 时长 | **1 小时 25 分 06 秒**（元数据 duration 为 5106000 ms；封装后的视频长度为 01:25:05.67） |
| 发布日期 | **2025 年 4 月 9 日** |
| 链接 | https://www.youtube.com/watch?v=hB4x-Trg-hQ |
| 现场对着看的代码 | 一华本机仓库路径为 `~/YihuaFS-texas/vllm`（屏幕顶部能看到），主要打开了 `model_runner.py`、`linear.py`、`llama.py`、`kv_transfer/` 下的 connector 实现。共享屏幕的 macOS 菜单栏显示直播当时是 **Fri Mar 28**（美西周五晚上，和频道简介「美西周五 19 点 = 国内周六 10 点」一致），发布日期是之后的 4 月 9 日。 |

## 讲者和本期是怎么组织的

这期是一场 **两人连线直播的精剪版**。画面右侧（或左右分屏时）始终能看到 Zoom 里的两位：

- **月球大叔**（右侧，戴头巾/发带）：开场主讲硅谷 AI / 大模型推理面试怎么面，中间不断插问、转述弹幕，并补充求职和工程判断。
- **Yihua Cheng**（口播里称 **一华**，左侧，白卫衣；Zoom 名牌是 Yihua Cheng）：迟到两三分钟后接入，之后主讲 PD 分离的历史、原理，并打开 vLLM 源码和一张不断往下追加要点的黄色便利贴，对着代码把 KV 传输、extract / inject、请求调度讲完。

上期出现过的 **坤泰（Kuntai Du）** 这期没有出镜，但被多次提到：他是 **vLLM 成员**，上期讲过 Tensor Parallel 里的通信，这期的「上期回顾」就是补那块没讲完的代码；后面讨论 v1 的 PD 实现、production-stack 和内部 scheduler 时也会提到他。

频道正式名是 **月球大叔**。本笔记只整理这一集，不扩展成整个系列。

精剪版画面底部有一条固定的章节栏，和标题一致，整场大致按这条轴走：

开场 → 上期回顾 → Prefill / Decode 的历史与动机 → 两个 resolutions（PD 分离 与 chunked prefill）→ chunked prefill 的讨论 → 问答（QKV projection、XP/XD、生产环境难点）→ 代码 → KV transfer → extract / inject → 问答 → when to send → 问答 + 结语。

![片头：PD 分离（disaggregation）](slides/00-00-00.webp)

*`[0:00:00]` 片头。左侧是稍后主讲的一华，右侧名牌为「月球大叔」。大标题就是本期主题：**PD 分离（disaggregation）**。*

## 字幕与笔记说明

- YouTube 与 Invidious 上这期都 **没有现成字幕轨**（TubeAlfred 返回 `no_captions`）。笔记主要依据 **本地语音转写**（Sherpa-ONNX SenseVoice int8 中文模型，覆盖至视频结尾约 `[1:25:05]`）对照课堂画面整理。精剪版画面底部还有 **烧录的中文字幕**（黄字），整理时已用来核对关键句。
- 转写会有识别错误，尤其是中英文术语、数字和专有名词。下文对能明确判断的术语已改正，例如：vLLM 被听成 VM / VOM，Prefill / Decode 被听成 preview、prefuse、抵扣，chunked prefill 被听成「窗 / 创 / tro pro」，All-gather 被听成 organer，InfiniBand 被听成 fin，LMCache、Mooncake、NIXL、UCX、RoPE、QKV projection、Tensor Parallel、paged memory 等。**无法确定的地方会明确标出「以屏幕为准」或「口播未说清」**，不编造。
- 笔记只写视频里真正讲到或屏幕上出现的内容。便利贴上的英文提纲是一华边讲边打的，后面的截图里能看到它逐渐变长。
- 时间戳格式为 `[时:分:秒]`，便于回到原视频核对。
- 画面多数是共享的 VS Code / 终端（深色主题，打开 vLLM 源码）、右侧两人的 Zoom 小窗，以及一华用的黄色便利贴。有些帧带有 macOS 菜单栏、iTerm2 标签或播放器边框，不影响阅读正文。

## 如何使用这份笔记

- 如果你完全没有接触过推理框架，建议按顺序看：先搞清 **Prefill** 和 **Decode** 分别在算什么，再理解「优先做 Prefill」为什么会卡住正在生成的请求，然后看两个解法（**PD 分离** 和 **chunked prefill**），最后才进入 vLLM 里怎么传 KV、怎么调度。
- 文中的公式、代码路径、数字以课堂上实际讲过、屏幕上出现过的为准。重点、坑和取舍已加粗；文末有单独的「工程经验」节。

## 目录

- [1. 开场：硅谷 AI 面试怎么面](#1-开场硅谷-ai-面试怎么面)
- [2. 国内和美国大模型推理面试的差别](#2-国内和美国大模型推理面试的差别)
- [3. 上期回顾：Tensor Parallel 里的通信](#3-上期回顾tensor-parallel-里的通信)
- [4. Prefill 和 Decode 是什么](#4-prefill-和-decode-是什么)
- [5. 为什么要做 PD 分离：优先 Prefill 埋下的炸弹](#5-为什么要做-pd-分离优先-prefill-埋下的炸弹)
- [6. 两个解决方案：PD 分离 与 Chunked Prefill](#6-两个解决方案pd-分离-与-chunked-prefill)
- [7. Chunked Prefill 不是银弹：chunk size 与是不是 strictly better](#7-chunked-prefill-不是银弹chunk-size-与是不是-strictly-better)
- [8. Prefill 计算全过程与面试高频考点](#8-prefill-计算全过程与面试高频考点)
- [9. 问答：vLLM 里的 PD 进展、XP/XD 和 XP/YD、团队分工](#9-问答vllm-里的-pd-进展xpxd-和-xpyd团队分工)
- [10. PD 对通信的挑战，以及数据中心互联](#10-pd-对通信的挑战以及数据中心互联)
- [11. 实现 PD 的三个核心问题](#11-实现-pd-的三个核心问题)
- [12. How to transfer KV cache：Pooling 与 P2P，以及 LMCache / Mooncake / NIXL](#12-how-to-transfer-kv-cachepooling-与-p2p以及-lmcache--mooncake--nixl)
- [13. How to extract / inject：Connector API 与代码走读](#13-how-to-extract--injectconnector-api-与代码走读)
- [14. When to send：先 P 后 D，还是先 D 后 P](#14-when-to-send先-p-后-d还是先-d-后-p)
- [15. 现场问答：并行与卸载、投机解码、工业界兴趣、量化、调度课](#15-现场问答并行与卸载投机解码工业界兴趣量化调度课)
- [16. 工程经验](#16-工程经验)
- [17. 重点回顾](#17-重点回顾)

---

## 1. 开场：硅谷 AI 面试怎么面

精剪版一开始，一华还没有完全接入，**月球大叔**先在聊面试。他说，**ML coding** 的题其实比后面要讲的 PD 分离更好准备，因为硅谷这边的流程非常固定。`[0:00:01]`

![底部章节栏和「完形填空」](slides/00-00-27.webp)

*`[0:00:27]` 开场画面。底部章节栏从左到右是本期提纲：开场、上期回顾、Prefill Decode history motivation、两个 resolutions、chunked prefill、Q & A（QKV proj，XPXD，生产环境中难点）、代码、KV transfer、extract / inject、Q & A、when to send、Q & A + 结语。烧录字幕正在说「他会让你写完形填空」。*

他给出的典型流程是：

1. **两轮 coding。** 有的面试官比较随意，两道 **LeetCode** 就结束。但碰到「特别 AI」的面试官，会让你做 **完形填空**：出一道算法题，例如让你写一个 **Transformer 的 class**，里面某几个步骤先留空，面试过程中考你怎么把这个 class 补完。口播里还提到可能会打开 **Jupyter Lab** 一类环境来写（「主笔的 lab」一语略含混，结合「写 Transformer class」的语境理解，以口播为准）。`[0:00:17]`–`[0:01:07]`
2. **两轮 AI system design。** 题型同样很套路。他建议去看那些 **AI systems design** 的书。方向大致分成若干块：**搜广推**（搜索、推荐、广告），再加上 **CV**，再加上现在的 **大模型** 等等。面试你的人通常就是其中某一个方向的人，会在你选的方向上出一道非常实际的题。`[0:01:07]`–`[0:01:55]`

他举了一个公开流传很广的例子：在 **Facebook**（Meta）一类公司，可能会出 **safety content classification**——如果有人 po 出不安全的信息，你怎么做分类识别。题干其实很模糊。月球大叔说，可以把它拆成 **七步** 来走；他甚至提到可以单独出一期视频讲「七步完成一个 AI system design 面试」。按这七步走，不出太大意外通常能过。具体这七步在这期视频里 **没有展开**。`[0:01:40]`–`[0:02:30]`

3. 再加 **一轮 behavior question**（行为面）。他特别提醒：**behavior question 要很注意**。`[0:02:30]`–`[0:02:43]`

他接着对比了「套路化」的程度：**ML / 机器学习方向的口试或系统设计已经比较套路**；而现在的 **AI inference coding** 还处在发展阶段，**没有那么套路化**。`[0:02:13]`–`[0:02:43]`

他也听过更「组面」的考法：有人遇到过要 **优化一个算法的 CPU cycle**，面试官来自 **AMD、Intel** 或某个偏压缩、偏 **model / compute 加速** 的组，会给你一个算法，让你想尽办法做推理优化。这种题 **统招很难考到**，但 **组面** 很可能会根据那个组的具体工作来考。他的感觉是，能出这种 CPU cycle 题的，多半是 **NVIDIA、AMD、Intel** 这类地方。`[0:02:46]`–`[0:03:51]`

---

## 2. 国内和美国大模型推理面试的差别

有观众问：「大叔，现在美国大模型推理一般问什么呢？我面国内就是聊做过的项目、聊 idea 就结束了。」`[0:03:57]`

![一华接入，名牌 Yihua Cheng](slides/00-04-00.webp)

*`[0:04:00]` 一华开始接入，左侧名牌是 **Yihua Cheng**。烧录字幕是观众的问题：「现在美国大模型推理一般问什么呢」。*

月球大叔明确说：**美国基本上不是这样面。** 国内有的公司（他提到阿里，也说「字节可能也是这样面的」，此处是随口举例）中间可能会有一轮：面试官让你讲一个自己最自豪的大模型项目，然后针对那一个项目狂问。美国他最近和身边朋友聊下来的情况是：人家 **已经想好题了**，从小组题库或公司题库里抽，再问你。一般来说会根据你的背景抽——如果你做大模型推理，就会从 **compiler、inference platform** 等相关题里抽。`[0:04:15]`–`[0:05:19]`

考察的重点往往不是「这道题你是不是正好做过」，而是：**你能不能在面试里把问题拆开，并且现场把它框架化（framework）**，让人感觉即使你没做过，也能当场想出一套很强的方案。`[0:05:20]`–`[0:05:48]`

他随口说，过两天可以请国内（阿里等）的老师来给大家上课，把两边的差别再讲透。然后把话筒交给刚到的一华：今天接着坤泰上次的话题，继续聊 **PD 分离**。`[0:05:51]`

![两人确认今天主题是 PD 分离](slides/00-05-57.webp)

*`[0:05:57]` 左右分屏。烧录字幕：「咱们聊这个 PD 分离」。底部章节栏里，「开场」已经走过，下一截是「上期回顾」。*

---

## 3. 上期回顾：Tensor Parallel 里的通信

一华先补上期的遗留问题。上次讲 Tensor Parallel（**TP**，张量并行）时，**具体怎么做通信的那块代码没讲清楚**。如果有上次的观众，他先快速提一下。`[0:06:02]`–`[0:06:49]`

他打开 vLLM 源码，一边找一边解释。

**TP 在干什么？** 在 Tensor Parallel 下，会把一个模型不同的 **attention head** 拆成几块，放到不同的 **进程（process）** 上。这样每个进程在算 attention 的时候，只用自己的那一部分 head，**算 attention 的时候它们并不需要互相通信**。需要通信的地方，是 **过了 attention 之后**。`[0:07:27]`–`[0:08:18]`

便利贴上他把这记成：**TP, All_gather**。口播里他用矩阵乘法把「为什么最后要通信」讲了一遍，过程如下。`[0:08:00]`

![linear.py 里的 QKVParallelLinear，便利贴开始写 TP、All_gather](slides/00-08-00.webp)

*`[0:08:00]` 一华打开 `linear.py`，屏幕上是 `class QKVParallelLinear(ColumnParallelLinear)`，注释写着这是 attention 的 QKV 线性变换，并且说明当 KV head 数小于 query head 数时（例如 GQA / MQA），KV head 会被复制。右侧便利贴刚写下 Recap：TP, All_gather。烧录字幕：「但是他们最后过了 attention 之后」。*

假设本来要做的是一个 **M × N × K** 的矩阵乘，结果是 **M × K**。在 TP 里，他们是 **按 N 这个维度把矩阵切成多份**。于是每个进程手里是：

- 一个 **M × N′** 的小矩阵，和
- 一个 **N′ × K** 的小矩阵，

其中 **N′ = N / 进程数**。例如 4 个进程，就是 N 除以 4。每个进程本地乘完，都得到一个 **M × K** 的结果。`[0:08:18]`–`[0:09:09]`

这个本地的 M × K **并不是最终结果**，只是一个 **partial result（部分结果）**。大的、完整的 M × K，等于 **所有进程上那些小的 M × K 加在一起**。所以接下来要做的事情，就是把各进程手里的 M × K **求和**，得到完整结果。`[0:09:10]`–`[0:09:42]`

![便利贴补上线性层切分公式](slides/00-10-00.webp)

*`[0:10:00]` 便利贴已写成：Linear MxNxK → M*K；以及切分后的 M*N′, N'*K → M*K。一华正在 layers 相关实现里找通信代码。烧录字幕：「那这个实现里面其实就有」。*

他指出：在 vLLM 里，跟 layer 相关的实现可以在相应文件夹下找到，里面有 **QKVParallelLinear**、**RowParallelLinear** 等。按他的说法，**linear layer 的 forward 里就有这次通信的实现**。`[0:09:50]`–`[0:10:21]`

这里有一个需要并存记录的细节：便利贴写的通信原语是 **All_gather**；但口播描述的操作是「把各进程的 partial M × K **加在一起**」，这在并行计算里通常更接近 **All-Reduce（求和后再每人一份完整结果）**。现场没有把调用点的那一行代码（到底是 `all_gather` 还是 `all_reduce`）单独特写到屏幕正中。**笔记同时保留便利贴用词和口播含义，不擅自改课件。**

弹幕里有人补充：在 attention 过程中，**softmax 好像也要做 communication**。一华想了想，承认 **that's actually right**，softmax 时应该要 share 一些中间结果，但这块代码他没有那么仔细研究过，可以回去再找。他觉得这是个 **very good point**。`[0:10:21]`–`[0:10:55]`

然后话题正式回到今天的主题：**PD disaggregation**。内容很多，他打算 **由浅入深**，从「为什么会有 PD」，讲到怎么一步一步演变成现在这个状态。`[0:10:55]`–`[0:11:42]`

---

## 4. Prefill 和 Decode 是什么

一华说，在讲为什么要 PD 之前，先要回到 **最基础的概念**。他把时间 **倒回大约一年前**：当时处理一个推理请求，一般分成两个阶段。`[0:11:46]`–`[0:12:19]`

**Prefill（预填充）：** 大模型看到一段输入文本（prompt）以后，要通过 attention 运算，先把这段文本对应的 **KV cache** 算出来，并且生成 **第一个 token**。也就是：**process input prompt，生成 KV cache**（便利贴原句）。`[0:12:19]`–`[0:12:41]`

**Decode（解码）：** 有了 prompt 的 KV 之后，基于这份 KV cache，**每一轮生成一个新 token**，不断 generate 下去。也就是：**generate tokens based on the KV cache**。`[0:12:44]`–`[0:13:39]`

他用一个很短的例子帮大家建立直觉。假设输入是「**我爱中国**」这四个字：Prefill 先处理「我爱中」这些已经输入的字，算出它们的 KV cache；之后再一步一步 Decode，可能接着生成「国」或者后面一整句话。`[0:13:40]`–`[0:14:30]`

![便利贴写上 Prefill / Decode 的定义](slides/00-13-48.webp)

*`[0:13:48]` 便利贴「What's Prefill and Decode」已经写下：prefill — process input prompt, generate KV cache；decode — generate tokens based on the KV cache。下面开始写 Why PD disaggregation。烧录字幕：「它有什么弊端对吧」。左侧仍然是 `model_runner.py` 里接收 / 发送 KV 的那段代码，绿色高亮在 `set_forward_context` 附近。*

---

## 5. 为什么要做 PD 分离：优先 Prefill 埋下的炸弹

如果没有 PD 分离，会有什么问题？一华再次把时间倒回 **2024 年年初、vLLM 刚出来不久** 的时候。那时候大家觉得 Prefill 和 Decode **是非常不一样的两种东西**。`[0:14:30]`–`[0:14:46]`

区别可以从计算上讲清楚：

- **Prefill 的 attention 是对 N 个 token 做 Q、K、V。** Transformer attention 的时间复杂度是 **O(N²)**。当 N（prompt 长度）很长时，**一次 Prefill 可能要花很长时间**。
- **Decode 的 attention 是 N 个 token 的 KV，乘上 1 个 token 的 Q**，用来 generate 一个新 token，而且 **很快**。`[0:14:46]`–`[0:16:04]`

最早的 vLLM 把 Prefill 和 Decode 当成 **两种不同的任务来 schedule**。系统里同时会有一些 Prefill 任务、一些 Decode 任务。当时一个很直观的逻辑是：用户发来一个请求以后，最关心的是 **要等多久才能看到模型开始回复**，所以 **一来请求，就用很高的优先级先做 Prefill**；做完之后再慢慢 Decode 生成。这样用户能很快看到模型开始给 response；至于开始生成之后稍快稍慢，他们当时觉得用户没有那么 care。便利贴把这记成：**initial logic: prioritize prefill**。`[0:16:06]`–`[0:16:51]`

![便利贴写上 prioritize prefill](slides/00-17-12.webp)

*`[0:17:12]` 便利贴已经写到：Prefill 要对 N 个 token 的 QKV、生成 KV cache，takes a long time；Decode 是 N 个 KV、1 个 Q，generate a new token, very fast；initial logic: prioritize prefill。*

但这个逻辑 **是有问题的**。vLLM 做的是 **online serving**：跑的过程中，一会儿来 Decode 请求，一会儿来 Prefill 请求，都在服务真实用户。Prefill 一旦要跑很久，而 **跑 Prefill 的时候又不能同时跑 Decode**，就会出现这种场面：好几个用户正在好好生成，突然来了一个新的 Prefill 请求，**所有正在 Decode 的生成立刻全部停住**，被这次 Prefill 拦住。`[0:16:55]`–`[0:18:01]`

一华把这称作给 online serving **埋了一个很大的炸弹**：你不知道什么时候会突然来一个 **特别长的 Prefill 请求**，然后把所有正在 Decode 的请求都停掉。便利贴上的原句是：**problem: prefill will stop other request's decode**。`[0:18:02]`–`[0:18:31]`

![便利贴写上问题：Prefill 会打断别人的 Decode](slides/00-19-00.webp)

*`[0:19:00]` 便利贴补上 problem: prefill will stop other request's decode。烧录字幕是月球大叔插的一句：「这是一种思维方式」——没有绝对的好，也没有绝对的坏，全是 trade-off。*

月球大叔在这里插了一句对面试很有用的话：如果你在面 **system design**，一定要意识到 **没有绝对的好，也没有绝对的坏，全都是 balance trade-off**。一个设计一开始可能是为了某一个目标；真正用起来之后，会冒出各种各样别的问题。`[0:18:41]`–`[0:19:13]`

---

## 6. 两个解决方案：PD 分离 与 Chunked Prefill

后来学术界提出了 **两种不同的 resolution**。其中一个是 **PD disaggregation（PD 分离）**，另一个就是这期章节栏里的 **chunked prefill**（口播和转写里常被听成「窗 / 创 / t 自询」，以章节栏和便利贴上的 **chunked prefill** 为准）。`[0:19:13]`–`[0:19:46]`

问题的核心是：Prefill 任务会把 Decode 任务停住。一个很直接的想法是：**让它做 Prefill 的时候，Decode 不要停**。但这在当时是一件 **non-trivial** 的事。一年多以前，大家觉得 Prefill 和 Decode 算的东西完全不一样：input shape 不一样，output shape 也不一样。而且：

- Prefill 是 **compute-bound（计算密集）**，因为它在做很大的矩阵乘法；
- Decode 是 **memory-bound（内存带宽密集）**，每次几乎是矩阵乘一个向量：只有 1 个 token，却要访问模型大量的 weight。`[0:19:47]`–`[0:20:42]`

既然在同一个 GPU 上同时跑两者很麻烦，第一种解法就是：**干脆放到两个 GPU 上跑**——一个 GPU 专门做 Prefill，把 Prefill 的结果（主要是 KV cache）传到另一个 GPU，另一个 GPU 接着做 Decode。这就是 **Prefill and Decode disaggregate**，也就是大家熟知的 **PD 分离**。`[0:20:44]`–`[0:21:17]`

![便利贴写下两种解法，一华正在讲把 Prefill 结果传到另一块 GPU](slides/00-21-06.webp)

*`[0:21:06]` 便利贴补上 solution: PD disaggregation, chunked prefill。烧录字幕：「然后另一个 GPU 接着这个 prefill 结果」。注意字幕里 prefill 有时会写成 proill / profil，以英文便利贴为准。*

第二种解法同样有意思。尽管以前人们觉得 Prefill 和 Decode 太不一样、没法并在一起，但归根到底，它们 **本质上都是 attention**：都是你有一堆 token 要算 KV，有一堆已有的 KV cache，再来一堆新 token，然后 generate 一些 token。计算本质上一样，只是 shape 可能有点不同。只要 **改一改底层算子（kernel）**，让它们能接受这种不同 shape 的任务，就可以把 Prefill 和 Decode **放在一起算**。这就是 **chunked prefill**：从底层算子一层，让「两者同时算」成为可能。`[0:21:17]`–`[0:22:18]`

这期主要 **focus 在 PD 分离**，不会讲太多 chunked prefill 的实现细节，但现场还是把 chunked prefill 的故事和坑讲了一遍。

---

## 7. Chunked Prefill 不是银弹：chunk size 与是不是 strictly better

月球大叔插了一句：现在大家谈 PD 分离比较多，但也听一些老师说 **chunked prefill 在某些地方用得也不错**。一华说这里其实有两个故事。`[0:22:20]`–`[0:22:52]`

**第一个故事：调度器很喜欢它。** 这个 idea 已经在 **vLLM 的 v1 版本里作为默认（default）**。很多人喜欢它，是因为它把 Prefill 和 Decode **并成了一类操作**。以前 scheduler 既要管一批 Prefill 任务，又要管一批 Decode 任务，非常难受；现在两者之间的界限被模糊掉，甚至变成同一类 task，scheduler **只要管每个 job 跑多少个 token**，根本不必 care 它到底是 Prefill 还是 Decode。利用 chunked prefill 的特性，调度里很多逻辑都变简单了。`[0:22:53]`–`[0:23:43]`

**第二个故事：生产里还是会碰到问题。** 一华半年多前和国内某家做大模型的公司聊过（具体公司名现场没有说清）。他们在 production 里发现 chunked prefill 虽然好，但当时还有一些问题；他强调这已经是半年多以前，技术可能已经又迭代了。当时的关键参数叫 **chunk size**（便利贴和口播里的 size）：比如说要把 256 个 Prefill token 和 Decode 的 token 放进同一个 batch，chunk size 就是 256。`[0:23:43]`–`[0:24:34]`

**chunk size 到底该怎么设，是一个很大的问题：**

- **设太大**，例如 32768 或 65536。Prefill 和 Decode 在同一个 batch 里，你要 Prefill 这么多 token 会花很久，**同一个 batch 里所有 Decode 请求都要等这个 batch 跑完**，才能把新 token 还给用户。于是 **token generation 会变慢**：每生成一个 token，都要等一个巨大的 batch。`[0:24:34]`–`[0:25:29]`
- **设太小**，例如 16、32 或 64。这时 generation speed 上去了，但 **GPU hardware utilization 会下降**。因为 Decode 本身是 memory-bound 的，要访问模型和 KV；chunk 很小时，整个运算又回到 memory-bound 状态，GPU 利用率不够高。`[0:25:29]`–`[0:26:14]`

这里还隐含第二个问题。假如一个 prompt 有 **1600 个 token**，chunk size 设成 16，那就意味着大概要跑 **100 轮**，才能把这 1600 个 token 的 Prefill 做完。但如果你不限制 chunk size，Prefill 这 1600 个 token 的时间，可能只相当于 generate **三四个 token** 的时间。也就是说，为了迁就小 chunk，**Prefill 会被拖慢，Decode 也会被拖累**。`[0:26:15]`–`[0:27:03]`

这再次验证了刚才那句话：**所有设计没有绝对的好，也没有绝对的坏**，生产环境里会有各种各样要踩的坑。`[0:27:03]`–`[0:27:19]`

弹幕里有人提到一篇跟 **提高 HBM 利用率** 有关的工作（一华说自己没看过这篇 paper，但 in general 说得通，因为 Prefill 比较 compute intensive）。一华接着解释生产里另一个常见困境：很多部署会把 **P 和 D 的数量提前定死**，例如 8 个 P、8 个 D，但真实 workload 对 P 和 D 的需求常常是 **imbalance** 的——prompt 比较长时 P 压力大，generation 比较长时 D 压力大。这时可以通过动态方法去调整 P 和 D 的数量，去匹配当前负载。这里出现了后面会反复出现的两个词：

- **XP/XD**：P 节点和 D 节点数量一致，或存在一一对应关系；
- **XP/YD**：P 和 D 的数量可以不一样，并且可以动态配置。`[0:27:20]`–`[0:28:39]`

他还提到另一种相关优化：把 Decode 过程中生成的 KV 也存下来。如果是多轮 **conversation**，上一轮 generate 出来的 token 会变成下一轮的输入，这时就不必重新 Prefill，可以直接复用已有的 KV。这就是后面说的 **KV offload / cache** 一类优化的动机。`[0:28:40]`–`[0:29:13]`

中途有人问「只有中国的信用卡怎么租卡」「国内云是不是比国外便宜」。月球大叔说自己不是特别清楚，但理论上国内电费更便宜，卡的价格可能也更低；还随口猜某些大厂上的卡利用率可能并不高。这不是本期技术主线，一笔带过。`[0:29:16]`–`[0:29:47]`

随后弹幕问：**chunked prefill 是不是 strictly better？** 提问的人，月球大叔介绍是弹幕里的 **Alex席**，并说他们是 **FlowGPT** 方面的人（口播里还有 “founder” 的说法；烧录字幕能清楚看到「这是 Alex 席」「那个 flow GPT 其实挺火的」）。一华的回答是：

**它并不是 strictly better。** 但在下面这些需求里，它会更好：`[0:34:50]`–`[0:36:13]`

- 你有一个 **specific SLO**，例如要求 **P99 inter-token latency**（相邻 token 延迟的 P99）落在某个值以内，或者你很在意 **generation smoothness**（生成是否平稳）；
- **context length 特别长**，到几十 K 甚至几百 K token。

长 context 这一条背后的原因，他讲得很具体：模型在做 attention、做 forward 时，会开辟一些 **临时的 GPU memory（temporary buffer）** 来算 Q、K、V 等中间结果，这部分 memory **正比于这次 forward 的 context / token 数**。如果不开 chunked prefill，又遇到很长的 context，临时 buffer 就会开得很大，**很容易 memory overflow（显存爆掉）**。开了 chunked prefill 之后，每次进入 model forward 的 token 数是有上限的，临时 buffer 的大小也被限制住，**在 GPU 显存不是那么够的时候更友好**。所以答案是：不是 strictly better，但在有 SLO 约束或超长 context 时，是重要的优化。`[0:36:13]`–`[0:37:37]`

也正因为 PD / chunked prefill 这类问题里还有很大的性能提升空间，一华听到 **AWS**、字节以及国内一些公司都在探索相关优化。`[0:37:37]`–`[0:38:10]`

---

## 8. Prefill 计算全过程与面试高频考点

有观众问：Prefill 是不是就是把所有对话历史乘以 WK 和 WQ 参数矩阵？一华说 **partly 是对的**，但要把整条计算链说完整。他决定直接对着代码细讲。`[0:29:47]`–`[0:30:38]`

月球大叔在这里插了一句非常重的提醒：**这段代码很多公司面试是要背过、至少要非常熟的。** 以他和身边朋友的经验，这块几乎是必考。`[0:30:22]`–`[0:30:38]`

一华把 Prefill 过程拆成下面几步。`[0:29:48]`–`[0:32:51]`

1. **输入是 N 个 token，类型是整数列表（list of int）。**
2. **Embedding：** 把这 N 个 int 变成一个 **N × hidden dimension** 的矩阵。他举的例子是 hidden size 为 **4096**，也就是 N × 4096。
3. **QKV projection（也叫 QKV split）：** hidden states / embedding 进来以后，第一步过的就是这个。它本质上是一个 **fully connected / linear layer（全连接层）**。出来以后变成三个矩阵：**Q、K、V**。
4. **RoPE（rotary embedding，旋转位置编码）：** 对 Q 和 K 做位置编码。
5. **Attention：** 先做 Q 乘 K。若两边都是 N 个 token，这一步是 **N × hidden × hidden × N** 的矩阵乘；把 hidden 看成常数，时间复杂度就是 **O(N²)**。得到 N × N 的分数矩阵后，再乘上 V（V 也是 N × hidden），总体复杂度同样是 **N²** 这一档。
6. **Output / final projection：** attention 完了以后还要再过一次线性层（代码里是 `o_proj`），得到这一层的输出。

所以「对话历史乘以 WQ、WK、WV」只覆盖了 **QKV projection** 这一步；后面还要做 attention 和 final projection，才是完整的一层。

![llama.py 里 Llama 注意力的 forward](slides/00-34-51.webp)

*`[0:34:51]` 一华打开 `vllm/model_executor/models/llama.py`。屏幕上 `forward` 几乎就是刚才讲的那条链：`qkv, _ = self.qkv_proj(hidden_states)`，再 `qkv.split` 得到 q, k, v，然后 `self.rotary_emb(positions, q, k)`，`self.attn(q, k, v)`，最后 `self.o_proj(attn_output)`。下面是 `LlamaDecoderLayer` 的 `__init__`，能看到 `rope_theta`、`rope_scaling` 等。烧录字幕：「看看看看看看看弹幕」。这是本期最值得对着看的一张代码图。*

月球大叔把这块的面试权重说到了几乎「高考题」的程度。他给的（来自身边样本、没有报具体人数的）观察是：`[0:32:51]`–`[0:34:47]`

- 面 **AI 工程师**，考到这块的概率 **几乎是百分之百**，例如会问 Llama 是怎么工作的。
- 面 **inference 工程师**，超过 **60%** 会考。

常见考法有三种：

1. 把某一行，或把整个 `forward` 函数 **挖空**，让你写出来并讨论为什么这样写；前面的 initialization 会提供给你。
2. 让你把 **QKV projection** 自己写出来。
3. 特别难的一种：让你写 **RoPE**。他听说这种更偏 **算法工程师**；infra 工程师一般不考写 RoPE，但会要求你把整条链搞透。

搞透之后，面试官通常会接着问：**怎么做 KV cache，怎么合理地加速。** 如果一开始不太理解，他的建议是：**打断点，一行一行跑、一行一行看。** 算法工程师要理解每一步 **为什么是这样**；infra 工程师要看每一步 **对应怎样的推理加速方式**。月球大叔说这块重要性怎么强调都不为过，感觉就像高考里的二次方程、等比数列那样基础且必考。

---

## 9. 问答：vLLM 里的 PD 进展、XP/XD 和 XP/YD、团队分工

有人问：vLLM 里的 PD 分离进展到哪一步了，XP/XD 可以支持了吗？后台也有同学问过，因为其他一些框架已经支持了。`[0:37:54]`–`[0:38:26]`

一华的回答是：

- vLLM 现在还有一个 **v0 版本**（不是 v1，但仍然是 legacy code；你跑 vLLM 的时候这部分代码默认也会跑）。**v0 里已经有 XP/XD 支持**。它基本上是通过一个叫做 **KV connector 的 interface** 实现的：在 model 被 execute / model forward 的过程中，动态地把 KV 传出去、传进来。**LMCache** 那边也有一些 disaggregation 的实现，可以在下面的代码里找到。`[0:38:26]`–`[0:39:03]`
- 他们当时（这期录制前后，大约 2025 年 4 月初）正在和坤泰、组里同学写 **v1 的 PD 分离**。v1 里会有比 v0 **更好的设计**，包括性能优化，以及从 **XP/XD 走到 XP/YD**：P 和 D 的数量可以动态配置，不必一一对应。`[0:39:04]`–`[0:39:56]`
- 时间线上，他估计 **4 月初就会有 PR**；根据 **vLLM core team** 的说法，大家希望可能 **4 月中，或者 4 月底之前** 这个 PR 就能 merge，v1 的 disaggregation 就会展示出来。这期视频发布于 2025 年 4 月 9 日，现场也说「现在应该还没有开 PR，但他们应该在写，很快就会有」。笔记只记录当时的说法，不外推后来是否按时合入。`[0:39:57]`–`[0:40:27]`、`[1:12:30]`–`[1:13:02]`

有人问他们怎么平衡 **LMCache、vLLM 核心代码、production-stack** 这三块时间。一华说这是个很好的问题。他们 lab 有不少同学在做这些事，可以看成 **三个小团队**，都在做大模型推理，而且 PD 分离是这三块都需要很好支持的东西：`[0:40:27]`–`[0:42:11]`

- **production-stack**：组里另一位同学 **玉涵** 在主管，一华提到下次可以请她来直播。
- **LMCache**：组里另有同学在做（口播里有「加一 / 嘉义」一类称呼，现场没有把名字写在屏幕上，以口播为准）。
- **vLLM**：坤泰作为 vLLM 成员管得更多一些。

月球大叔顺着说：PD 其实是一个 **全栈问题**，光听 XP/YD 就能感觉到它也是调度问题。如果只写 vLLM 的 kernel / model 代码、不管 production-stack 那一层，你甚至不知道该怎么把 XP/YD 调度出来。从下到上要同时考虑：`[0:42:11]`–`[0:43:17]`

- 最底层：KV 怎么传，通信怎么用；
- 中间：vLLM 里怎么支持把 KV 从内部导到外部的 interface；
- 上层：来了一个 request 以后，什么时候发给哪个 P、哪个 D。

他鼓励大家：如果能把这里面的问题想清楚，或者想通一个 solution，到线下去找人聊，说不定很快就会被看中。领域一直在疯狂进化，未来就在眼前。`[0:43:17]`–`[0:43:51]`

![一华提到有同学专门管 production-stack](slides/00-40-39.webp)

*`[0:40:39]` 烧录字幕：「有一些同学是专门管这个 production stack」。右侧便利贴此时已经写完整条 Prefill / Decode / 为什么要 PD / 两种解法的提纲，代码窗口仍停在 `llama.py` 的 forward。*

---

## 10. PD 对通信的挑战，以及数据中心互联

有人问：PD 分离对通信的挑战是不是更大？一华说 **确实更大**。传统并行（比如刚才的 TP）也需要通信，但 PD 分离是真的要把一份 **巨大的 KV cache** 从一个节点传到另一个节点。`[0:43:52]`–`[0:44:26]`

他举了一个用来建立数量级直觉的例子：

- 一篇大概 **12 页正文** 的文档，一般会有 **一万多 token**；
- 用 **Llama 8B** 做完 Prefill，这份 KV cache 的量级大约在 **3 GB**。

也就是说，Prefill 完了以后，你要在很短的时间内把 **3 GB 数据** 从一个节点传到另一个节点。再结合算力来看：用单卡 **A100** 去 Prefill 8B，大约每秒也能处理一万多 token 这个量级，也就是 **每秒钟都可能「生产」出大约 3 GB 的 KV**，你得足够快地把它传出去。`[0:44:27]`–`[0:45:18]`

实际生产里还更夸张：你可能不是单卡 A100，而是 **8 卡 A100 一台机器**，那 3 GB 还要再乘 8；如果你换成 **H100、H200，甚至 Blackwell**，计算更快，单位时间产生的 KV 还会继续往上涨。所以这里对通信带宽的要求非常高。`[0:45:18]`–`[0:45:52]`

硬件侧，现在也有很高带宽的互联，例如 **InfiniBand**、面向 GPU 的通信（口播里还提到很高的、上百 G 甚至更高的带宽量级，「1100G」等具体数字口播较快，以「数百 Gbps / 很高的互联带宽」这个意思为准）。但 **软件层面必须能把这些带宽真正吃满**，PD 里的 KV 通信才能做对，这里还有很多工作要做。`[0:45:52]`–`[0:46:28]`

月球大叔给了一个「不负责任的求职推荐」：**可以多关注数据中心网络设备的供应商**。很多数据中心会提供 **NVLink、NVSwitch** 这类东西；NVIDIA 自己就提供，全世界也有一些做类似替代硬件的公司。`[0:46:28]`–`[0:47:00]`

他们还提到 **Lambda** 这类云。Lambda 会提供带 **InfiniBand** 的集群，而且这个小集群可以 **按天甚至按小时** 租。一华听投资人说过，Lambda 是从很多客户交流里听到这种需求的。这对某些公司是巨大的时间和成本优势：可能只需要偶尔打开这批卡、用上一个星期就够了。而在 **AWS** 上，想打开 **256 或 1024** 块卡，过程和流程会非常繁琐。Lambda 在这种「更细的 control」里，还可能提供更好的硬件。他们还回忆 2018、2019 年做参数服务器那阵，**RDMA** 的概念也非常火。`[0:47:01]`–`[0:48:44]`

Alex 又问了一个很贴近生产的问题：并发比较高时，**带宽被打满的概率是不是很高**？一华的感觉是：要先看节点之间的 interconnect 是什么。如果只有 **25 Gbps** 这种，带宽可能确实不够；如果有 **100 Gbps 甚至更高**，他觉得应该还好。但这需要 **具体问题具体分析**：看线上每秒钟有多少请求、会生成多少 KV，再看这些 KV 能不能打满这条带宽。这是可以做 **基于 trace 的计算** 的。`[0:48:44]`–`[0:49:51]`

---

## 11. 实现 PD 的三个核心问题

讲完历史和动机之后，一华把 PD 实现收成他脑子里的 **三个核心问题**，并且 **从下往上** 说。整条结构是：P 节点接收 request、做 inference，把 KV cache 传给 D 节点；D 节点接收 request，基于传过来的 KV 再做 inference。`[0:49:51]`–`[0:50:22]`

1. **How to transfer KV cache**：最底层，怎么把 KV 传过去。需要一个能做 KV 传输的 library。
2. **How to extract and inject KV cache**：再往上一层。vLLM 内部的 KV 是它自己的数据结构（后面会看到是 **paged memory**），怎么把它 **抽出来（extract）** 交给传输库，以及怎么把外面来的 KV **注回去（inject）**。
3. **When to send the request to P and D node**：数据链路打通以后，更上层的问题。用户来了一个 request，应该以什么顺序、在什么时间点发给 P，再在什么时间点发给 D，才能把 P 和 D **coordinate** 起来、合理一起工作。`[0:50:38]`–`[0:52:19]`

后面三节就是按这三条，对着代码和便利贴往下走。

---

## 12. How to transfer KV cache：Pooling 与 P2P，以及 LMCache / Mooncake / NIXL

一华说，现在传 KV cache 的实践大致有 **两种模式**。`[0:52:19]`–`[0:54:32]`

**Pooling mode（池化模式）：** 有一个 KV「池子」。发送方（writer / sender）并不把 KV 直接传给接收方，而是先写到这个池子里；接收方再从池子里取。这要求对池子有很好的一致性和一个对外的聚合接口。优点是 **实现更简单**：每个节点只要和这一个池子通信，不必管理和许多不同对端的连接。缺点是性能通常更差，因为要 **写一次再读一次，共两次传输** 才能到接收方。

**P2P mode（点对点模式）：** 发送方要知道接收方是谁（或反过来），双方直接建立连接，**一次传输** 就把 KV 送到。性能更好，但代码和连接管理更难：每个 endpoint 都可能要和许多不同的 peer 通信。

他的概括是：性能上 **P2P 更好**；工程复杂度上 **Pooling 更简单、更「干净」**。

具体实现上，有几个 library 在做这件事。便利贴后来写下的名字是：**LMCache、MoonCake、NIXL**。`[0:54:32]`–`[0:57:00]`

- **LMCache**：一华自己就是成员之一，所以先说它。它既是一个 **KV transfer library**，也做 **KV extraction**；两种传输模式都会支持，并且他们还在做优化。除了节点之间传 KV，它还可以把 KV **offload** 到 CPU、硬盘，甚至 remote storage（例如对象存储）。GPU 上的 KV 空间有限，存出去之后，下次再需要这份 KV 就可以很快 load 回来，而不用再花 GPU 重新算。一华说这有点偏题，相当于给 LMCache 打广告；他还提了一句最新 slogan 是他自己想的，口播听起来像 **「Redis for LM」**（这句烧录字幕切得很快，笔记按口播理解，以屏幕为准）。
- **Mooncake**（便利贴写作 MoonCake）：基本上是一个 **KV cache storage**。他们内部也有一些传输相关特性。一华提到它和 LMCache 之间目前可能通过某种 interface 调用，他们也在考虑用后面要讲的 **connector** 方式直接连上。（口播有一段「他们现在是不是通过调用 LMCache 来做」的确认，细节没有在屏幕上展开。）
- **NIXL**：一华提到大家可能听说过 **NVIDIA Dynamo** 底下有一个 library 叫 NIXL。它 **并不直接提供完整的「我帮你把 KV 传完」这种语义**，而是提供更底层的 **data transfer primitive（数据传输原语）**。它的 backend 是另一个库 **UCX**（一个更偏 framework 的通信库）。一华觉得它和走 NCCL 那条路「可能有一点像」，但定位更底层。

这块传输本身已经是第三方 library 的事，和 vLLM 核心的耦合并不大。vLLM 这边是通过 **interface / connector** 去调它们。这正好接到下一个问题：extract / inject。`[0:57:00]`–`[0:57:50]`

![便利贴列出三个关键问题，以及 LMCache](slides/00-55-24.webp)

*`[0:55:24]` 便利贴「Key problems in PD disaggregation」已经写下：How to transfer KV cache；2 modes: pooling mode, p2p mode；LMCache（后面还会补上 MoonCake、NIXL）；How to extract (and inject) KV cache from (to) vLLM；When to send the request to P and D node。烧录字幕里一华正在说「但这个就有点」偏题——马上要给 LMCache 打那个广告。*

---

## 13. How to extract / inject：Connector API 与代码走读

一华说，上次坤泰已经分享过 **model_runner**。`model_runner` 是 vLLM 里用来 **wrap model forward pass** 的 class：准备 model forward 需要的 input，并 post-process 它的 output。在这个过程中，有一个核心步骤就是 **receive KV 和 send KV**。`[0:57:51]`–`[0:58:41]`

屏幕上能直接看到两个调用（名称以屏幕为准）：

- `get_kv_transfer_group().recv_kv_caches_and_hidden_states(...)`：接收 KV cache，以及在某些设置下还有 hidden states；
- 后面还有对应的 `send_kv_caches_and_hidden_states(...)`：发送 KV cache。

被调用的逻辑，便利贴后来写成了非常清楚的三步：`[0:58:57]`–`[1:00:32]`

1. **Before model forward**：try receive KV cache，并把外界来的 KV **inject 进 vLLM 的 paged memory（分页显存）**；
2. **model forward**；
3. **After model forward**：从 vLLM 的 paged memory 里 **extract** 出 KV，send 到外面。

他对着代码强调：整个 KV connector API 对 vLLM 本体的改动 **非常小**，主要就是 **两个 if block**——上面一个 receive，下面一个 send，中间夹着 model forward。这是一个 **very minimal API**：一个负责把数据拿出来，一个负责把数据注进去。`[1:00:16]`–`[1:00:49]`

屏幕上的注释还补充了两个重要细节（以代码注释为准，不是口播新编的）：

- 在 **disagg prefill** 设置下，receive 时也可能会收 **hidden states**，并 **bypass model forwarding**（跳过本次模型前向）；
- 在 **KV cache database** 设置下，会改写 model input，使得那些已经成功收到 KV 的 token **可以跳过 Prefill**；
- 注释写明：**receive 是 blocking（阻塞）的**；**send 是 non-blocking（非阻塞）的**。

![model_runner.py 里 recv / send 两段，以及 LMCache / MoonCake / NIXL](slides/00-58-00.webp)

*`[0:58:00]` 这张图信息量很大。代码上方是 `if self.need_recv_kv(...)` 然后 `get_kv_transfer_group().recv_kv_caches_and_hidden_states`，注释写着 receive 是 blocking；下方已经翻到 `# Sending KV cache in distributed KV cache transfer setting`，注释写着 send 是 non-blocking，调用 `send_kv_caches_and_hidden_states`。便利贴已写上 LMCache, MoonCake, NIXL，以及 connector API。*

![高亮的 model forward，便利贴写完 extract / inject 流程](slides/00-59-51.webp)

*`[0:59:51]` 绿色高亮停在真正执行模型的那一行：`hidden_or_intermediate_states = model_executable(...)`。它正好夹在上面的 receive 和下面的 send 之间。便利贴已写：called in model_runner；before model forward: try receive KV cache (inject KV cache into vLLM's paged memory)；model forward。烧录字幕是中英夹杂：「just execute model 然后做完 model forward 之后」。*

至于 inject / extract 具体怎么做，要实现落在 `vllm/distributed/kv_transfer/` 这个子目录里。里面有 **multiple different KV connector**：例如 LMCache connector、default connector、simple connector 等，但它们干的是同一类事。从 interface 可以看到，receive 时会把 **model 本身的一些数据、model_input，以及 paged 的那块大 KV 内存** 传给底下的 KV transfer 实现。`[1:01:04]`–`[1:01:53]`

这个 receive 函数本质上做了两件关键的事：`[1:01:53]`–`[1:04:17]`

1. **按当前 model_input 里最核心的 tokens，去外面搜索有没有对应的 KV cache。** 如果有，就根据 model_input 计算这块 KV 应该塞进 paged memory 的什么位置（要算 **block table**），再以正确的方式把外面的 KV 放进 vLLM 的 KV 里。simple connector 里可以看到 **copy KV data、把 KV put / recv 进 memory** 的逻辑。
2. **返回一个新的 model_input。** 这非常关键。Scheduler 原来可能认为这个 request 还没有 KV，要做完整 Prefill；但 connector 在这里「截持」了 scheduler 的 input：它告诉后面的逻辑，其实已经有 KV 了，所以要把 model_input **改写成「已有 KV」那种状态能用的 input**。一华说自己印象里还有一个 **rebuild model input** 的过程。具体实现可以去看 `simple_connector`。

send 是对称的：大模型做完 Prefill、生成了新的 KV cache 之后，要通过之前的 model_input 或 attention metadata，看到新生成的 KV 存在 paged memory 的哪个地方，再把它抽出来送走。`[1:04:17]`–`[1:04:49]`

如果要自己看代码，一华给了两个入口：一是 `model_runner` 里调用这两个函数的地方；二是 `distributed/kv_transfer` 里各个 connector 的实现。

![kv_transfer_agent.py 里的 send / recv 接口](slides/01-02-42.webp)

*`[1:02:42]` 打开的是 `kv_transfer_agent.py`。上面是 `send_kv_caches_and_hidden_states`，下面是 `recv_kv_caches_and_hidden_states`，返回值里包括新的 `model_input`（类型是 `ModelInputForGPUWithSamplingMetadata`）和一个 bool。左侧能看到 `kv_transfer` 目录，下面有 `kv_connector`、`simple_connector.py`、`disagg_prefill_workflow`、`kv_transfer_agent.py` 等。烧录字幕：「然后同时他还会做另外一件事情是」——就是改写 model_input 那件事。*

![LMCacheConnector 的源码文件头](slides/01-04-54.webp)

*`[1:04:54]` `lmcache_connector.py`。文件头注释写得很清楚：LMCache KV Cache Connector for Distributed Machine Learning Inference；它可以 (1) 在 prefill vLLM worker（KV cache producer）和 decode vLLM worker（KV cache consumer）之间传 KV；(2) offload and share KV caches。类是 `LMCacheConnector(KVConnectorBase)`，会去初始化 `LMCEngineBuilder`、`lmcache_retrieve_kv` / `lmcache_store_kv` 等。烧录字幕：「就是在这个 distributed KV transfer 里面」。*

现场有人问：**production-stack 在云平台能跑吗？学校服务器提供的是容器化实例，安装不了 Kubernetes。** 一华的回答非常实用：`[1:05:05]`–`[1:06:47]`

- **取决于你想跑什么。** production-stack 并不是离开 Kubernetes 就完全不能跑，你可以手动把各个 module launch 起来；Kubernetes 主要是提供一个更简单的方式去拉起这些模块、并在上面做运维。
- 目前最核心的东西之一是 **router**。vLLM router 本身是一个 **Python package**，可以在本地装好，直接用 Python 跑这个 router。
- 容器化实例里通常有 terminal：你可以在里面跑若干个 vLLM，再跑一个 router。如果你是想做路由或其他 research，完全可以只在 Python 层面改，不必先上那套 Kubernetes。
- 不过他和月球大叔都认为：**Kubernetes 加上这套东西，对找工作是加分的**。学校里大多没有 Kubernetes 环境，绝大多数人是进了工业界才一点点学。如果能想办法把 production-stack 跑起来，等于同时练两个东西，也能感受工业界是怎么 run 的；实在没有环境，就先按「纯 Python 跑 router + vLLM」的方式练。

又有人问：今年 vLLM roadmap 里的东西是 vLLM 团队在做吗？可以了解实现过程吗？一华说 **取决于你怎么定义「团队」**。如果指 Berkeley 那几位核心大佬，他们人数有限、能做的事情也有限。但整个 community 很大，例如 **Neural Magic**、口播里提到的「B」（结合语境很可能是字节，现场没有把全称写在屏幕上）以及国内外其他大厂，还有各个高校，都非常活跃地在贡献。他们组也在做 disaggregation 相关贡献。高校这边，除了 **Berkeley**，月球大叔觉得他们这个团队已经是比较主要的贡献者之一。`[1:06:47]`–`[1:07:57]`

一华还把开源里做一个 roadmap feature 的流程讲了一遍：`[1:07:57]`–`[1:08:55]`

1. 先做 **design**：要改哪些函数、interface 长什么样、预期行为是什么，写成 design / design doc，在社区里叫 **RFC**；
2. 会有很多人来问问题、留 comment，你改一改，iterate 一段时间，直到 design finalized；
3. 再基于 design 写代码、提 **PR**，又会有人来 review；
4. 等 PR 合入，这次贡献才算完成。

---

## 14. When to send：先 P 后 D，还是先 D 后 P

这已经是最后一块技术主线。一华说，这里最核心的思维转变在于：以前没有 PD 分离时，用户请求发给一个 inference 实例，这个实例直接把结果传回来，是 **一个 request 对应一个 instance**。到了 PD，一个 user request 进来以后，要被拆到 **两个不同的实例** 上，这两个都需要看到那个 request，才能把请求执行完。于是就出现了：请求怎么拆、按什么顺序发。整个 community 也还在 debate 什么样的 design 更好。`[1:08:58]`–`[1:10:21]`

他举了两种设计。`[1:10:06]`–`[1:12:12]`

**第一种：first P then D（先 P 后 D）。** 先把 request 发给 Prefill 节点；P 做完之后，上层收到「Prefill 已经做完」的提醒，再把 **同样的 request** 发到 Decode 节点。Decode 节点就能基于 Prefill 算出来的 KV 继续做 Decode。

**第二种：first D then P（先 D 后 P）。** 想法是：真正管 **给用户 generate response** 的是 Decode 节点，Prefill 并不负责吐回复。那就不妨直接把 request 先发给 D。D 发现自己 generate 不了——没有 KV——再自己把 request 转给 P；P 把 KV 算好送回来，D 再生成。

这两种 design 各有优劣，一华这期没有再往下深入那些 very detailed 的取舍，只要求大家 high level 理解有这两种。他提到 **production-stack 可能会很快去 support 其中一种**，他们应该会先做 **先 P 后 D** 这一套。

月球大叔感叹：这和以前太不一样了，以前哪有这么大的流量要传，还是不断的几个 GB、几个 GB 这样传。`[1:12:13]`–`[1:12:46]`

![先 P 后 D / 先 D 后 P 写上便利贴](slides/01-09-24.webp)

*`[1:09:24]` 开始讲 when to send。便利贴这一段标题是 When to send the request to P and D node，当时下面的两种顺序还没写完。烧录字幕：「发给这个 instance 直接就结束了」——对比的是 PD 出现之前「一个请求打到一个实例就结束」的旧模型。左侧仍是 `LMCacheConnector` 的代码。*

![两种发送顺序已经写在便利贴上](slides/01-11-15.webp)

*`[1:11:15]` 便利贴补全：first P then D；first D then P。烧录字幕正在讲第二种：「然后完了以后 decode node 自己发现」——发现没有 KV，再把请求转给 Prefill。*

---

## 15. 现场问答：并行与卸载、投机解码、工业界兴趣、量化、调度课

主线讲完后，他们开始集中回答弹幕，直到收尾。下面按问题记录。

### 15.1 哪些并行能通过分片减少 KV 通信？

有人问：哪些并行（口播里的「同框 / 沙定」按语境是 **并行 + sharding**）能减少 KV cache 的通信？一华觉得问得很专业。一个典型 case 就是前面说的 **KV offload**：把 GPU memory 里的 KV 拿出来存到某个地方（不一定像 PD 那样发到 Decode，而只是存下来以便以后用）。如果是把 GPU 上的 KV 存到 **CPU memory**，存取带宽完全取决于 GPU 和 CPU 之间的互联。`[1:13:02]`–`[1:13:50]`

这时如果做了 **Tensor Parallel**，比如 8 个 GPU、TP size 为 8，那么 **每个 GPU 上的 KV 都变成原来的 1/N**。做 offload 时，对当前这条 GPU–CPU 链路的带宽需求也变成原来的 1/N，会 **显著降低通信延迟**。一华说这其实是一个 **by default 就有的 feature**，不能算「正在做」，而是本来就有。`[1:13:50]`–`[1:14:53]`

### 15.2 改 vLLM 哪些模块能提高生成效率？

可以改的东西很多。一大方向是 **speculative decoding（投机解码 / 推测解码）**：用一个小模型（或小的 head / draft）先猜接下来会生成什么，大模型更像是在做 **verification（验证）**。如果猜得八九不离十，生成效率可能提升 **4 倍甚至更高**——例如一次猜 4 个 token 并一起验证，就可能把生成效率提升约 4 倍。`[1:14:53]`–`[1:15:26]`

另外还可以看框架和模型相关的优化，例如 **DeepSeek** 模型有 **FlashMLA** 等；以及直接使用 **最新版的 vLLM**，这些都可以提升效率。`[1:15:26]`–`[1:15:45]`

### 15.3 工业界比较感兴趣的研究和改进？

很多。首先就是这期一直在讲的 **PD 分离**，有很多工业界的人在和 vLLM team 一起讨论该怎么实现。此外还有：`[1:15:45]`–`[1:17:43]`

- **模型支持**，尤其是 **DeepSeek**：大家都想 deploy DeepSeek，vLLM 最近几个大版本做了很多相关优化，一华印象里性能已经变得非常好。
- **硬件支持**：工业界不只用 NVIDIA 的 GPU，还有 **AMD**、有人想用纯 **CPU**，甚至 **Google TPU**。有人问：如果专注贡献 TPU 代码，Google Cloud / Google 团队会不会直接来找？一华说 TPU 这边已经有代码，可以看。至于「是不是已经做完了」，他觉得 **还有空间**。他上次在 Google 的 East Coast meetup 上，看到很多 Google 的人展示 TPU 相关进展，也说了一些可能的优化方向。屏幕上 TPU 相关文件里有不少 **FIXME**，月球大叔开玩笑：大家写 FIXME 是因为你借鉴代码时如果把它改掉，就「名垂千古、与代码同在」了。

### 15.4 LMCache 和其他 KV connector 的性能比较？

一华作为 LMCache contributor 之一，说自己不太想自夸，但他们目前看到的、包括自己做的 benchmark，性能都算比较好，几乎是最好的一档。原因是他们做了很多 **disaggregated KV** 的工作，还写了一些 **kernel**，专门优化 KV 的 offloading / extract：相比其他 connector 实现，能 **更快地把 KV 从 vLLM 里拿出来或放回去**，同时对 vLLM 本身 decode 和 prefill 的性能影响更小。这是他们做了很久的优化，对性能还比较有信心。月球大叔补了一句「举贤不避亲」。`[1:17:58]`–`[1:19:15]`

### 15.5 强化学习和推理优化的关系

有人把话题转到强化学习 / 后训练。一华和月球大叔的意思是：要在 reasoning 这类工作上拿到不错的效果，你肯定需要一个很好的 **inference engine**——因为这类训练优化本身就包含推理优化，相当于一边 rollout 一边 inference，先 inference 再拿 feedback。月球大叔提醒：选这个方向的话要 **balance 好**，而且要有一点「破釜沉舟」的勇气：找不到大厂的话，中小厂其实很难做这个方向；就算大厂里边，做 reasoning 的组也不多，很多仍然以其他主线为主。`[1:19:16]`–`[1:20:05]`

### 15.6 求调度课、continuous batching

有人求调度的课，还有 continuous 相关调度。他们说 **肯定会有**：production-stack 很大一部分就是在做调度，vLLM 内部的 scheduler 也应该会讲，到时候可以再请坤泰来讲。`[1:20:05]`–`[1:20:31]`

### 15.7 KV 压缩、量化真的能提高性能吗？

一华觉得这是一个会了解很多 research 的问题。AI 方向在三大会上这类论文非常多，发表相对容易，但大家要稍微注意甄别。他先叠甲：这是个人判断。`[1:20:34]`–`[1:22:48]`

- 凡是做 **token dropping**（丢掉一些 token）的工作，很多都是 **very workload dependent**：你不知道它在什么样的 workload 上会突然坏掉。毕竟丢掉了一些东西，万一这个业务恰好需要被丢掉的那些信息，就出问题了。过去十年类似工作一直有这种问题：在某些数据集上，用某种 pruning 或 quantization 能达到不错效果，但真正生产环境里，面对公司既定业务，质量掉 **0.05 个点**，公司都可能觉得没有必要上。
- **Quantization（量化）** 则更接近生产。他提到 **Neural Magic** 这家公司，本来做模型相关，最近也做过 **weight 以及 weight + activation** 的量化，这其实已经和 **KV quantization** 比较近了。量化因为已经被大众接受，很多模型已经在 production 里广泛应用，他的感受是它比 token dropping **离 production 更近一些**。至于在真实生产里是否「有效」，这期没有给出更新的实测结论。

### 15.8 能不能请某位 RLHF 框架作者来讲？

有人问能不能请一位主导开发了某个 **RLHF 框架**、最近在硅谷活动也比较多、社区上比较活跃的人来讲（口播像「Word」，以弹幕为准）。月球大叔说可以去问，但他更偏向请 **一华、坤泰** 这类创业公司或学校背景的人；如果完全由大公司主导来讲，会显得商业味太重，而且大公司可能有保密协议，讲多讲少都为难。让一华拉着代码讲 LMCache、讲 vLLM，问题不大。坤泰之前的推荐是：大家如果想弄 RLHF，可以看 **OpenRLHF** / Hugging Face 这一路，没有什么其他必须绑定的 contributor。`[1:22:50]`–`[1:24:01]`

### 15.9 求 offloading 相关讲解

有人求 offloading 相关内容。他们记下来了，后面会好好讲，也可以先看 LMCache。一华讲到这里已经比较累、水也喝完了。`[1:24:05]`–`[1:24:31]`

### 15.10 收尾

月球大叔说他们是在做 **公益讲解**，希望获得大家的注意力、支持和鼓励，这些对他们来说是无价的，大家是互相成就。只要大家想听——大模型推理、LMCache、训练、RLHF——希望在后台或直播过程中积极提出建议。他们希望能够坚持 **每周五一期** 大模型课程。最后是「好吧，谢谢大家」。`[1:24:16]`–`[1:25:05]`

---

## 16. 工程经验

把这期里散落的实践建议、坑和职业 / 开源建议集中记在这里。

- **System design 的思维方式：没有绝对的好，也没有绝对的坏，全是 trade-off。** 「优先 Prefill」是为了让用户尽快看到第一段回复，却会在 online serving 里埋下「长 Prefill 打断所有 Decode」的炸弹。Chunked prefill 简化了调度，却把难题变成 chunk size：太大拖慢 token 生成，太小打不满 GPU，还会把长 prompt 的 Prefill 切成很多轮。PD 分离解开了 P/D 互相卡住的问题，却把几个 GB 的 KV 通信、以及「请求先发给谁」变成新问题。面试里把这种取舍讲清楚，往往比给出一个「唯一正确答案」更重要。
- **先把 Prefill / Decode 和一条 Transformer 层的计算链搞透。** 这是本期反复强调的基本功：Embedding → QKV projection → RoPE → Attention（O(N²)）→ output projection。AI 工程师几乎必考，inference 工程师也大面积会考。考法包括挖空 `forward`、手写 QKV，极难的才会让写 RoPE。搞不懂就对着 `llama.py` 这类实现 **打断点、一行一行看**。算法岗要问为什么，infra 岗要问每一步对应什么加速。
- **美国大模型推理面试，通常不是「聊一个你最自豪的项目」就结束。** 更常见的是从题库抽题（compiler、inference platform 等，会结合你的背景），看你能不能现场把问题拆开并框架化。Coding 可能是 LeetCode，也可能是补全一个 Transformer class。System design 有相对固定的方向（搜广推、CV、大模型）。Behavior 一轮不能轻视。组面还可能出现 CPU cycle、推理优化这类更贴近该组日常的题。
- **Chunked prefill 不是 strictly better，但在两类场景很有价值：** 有明确的时延 SLO（例如 P99 inter-token latency、生成平稳性），以及几十 K、几百 K 的超长 context。后者不仅是算得慢，还因为临时 buffer 跟这次 forward 的 token 数成正比，不切块就容易把显存打爆。
- **P 和 D 的实例数不要想当然地 1:1 写死。** 真实 workload 会在「prompt 很长」和「生成很长」之间摇摆。v0 里的 XP/XD 是数量一致或对应；他们在 v1 里追求的 XP/YD，就是让 P、D 数量可以动态配置。这已经不只是 kernel 问题，而是 production-stack / 路由要解决的调度问题。
- **PD 对网络的要求，要用「每秒产生多少 GB 的 KV」来估算，而不是只看模型有多大。** 课堂上的数量级：约 12 页、一万多 token 的输入，Llama 8B Prefill 后 KV 大约 3 GB；单卡 A100 如果也能按这个速率处理，就意味着每秒都可能要送走数 GB，8 卡还要再乘 8，H100 / H200 / Blackwell 会更快。25 Gbps 可能不够，100 Gbps 或 InfiniBand / NVLink 这类高带宽互联才比较从容，但软件还得把带宽吃满。可以用线上 trace 做计算：QPS、KV 体积、互联带宽能不能打满。
- **传 KV 只有两种主流模式，选哪个就是性能换复杂度。** P2P 一次直达、更快，但要管理多对多连接；Pooling 只跟池子说话、更好写，但要写一次再读一次。LMCache、Mooncake、NIXL 处在不同层次：LMCache 覆盖 transfer + extract，还做 offload；Mooncake 偏 KV storage；NIXL 是更底层的传输原语（backend 是 UCX），并不等于开箱即用的完整 KV 方案。
- **vLLM 侧真正要改的地方很薄，难的是 connector 里怎么对接 paged memory。** 对本体几乎就是 model_runner 里 recv（阻塞、在 forward 前 inject）和 send（非阻塞、在 forward 后 extract）两个 if。难的是：按 token 去外面找 KV、算 block table、拷进 paged memory，并且 **改写 model_input**，纠正 scheduler「以为还没有 KV、要完整 Prefill」的判断。看代码可以从 `model_runner.py` 的两个调用点进到 `vllm/distributed/kv_transfer/`。
- **「先 P 后 D」和「先 D 后 P」还在社区讨论。** 先 P 后 D 更直观：P 做完再通知，再把同一请求发给 D。先 D 后 P 则让真正对用户吐 token 的 Decode 节点当入口，发现没有 KV 再回找 P。这期没有把优劣表格化；他们计划在 production-stack 里先支持先 P 后 D。
- **学校没有 Kubernetes，仍然可以练 production-stack 的核心。** Router 是 Python 包，容器里可以手动拉起多个 vLLM 再跑一个 router，不必先装 K8s。K8s 主要是让 launch 和运维更简单。但能把带 K8s 的整套跑起来，对找工作很加分，因为这套环境学校里几乎没有，多数人要进工业界才开始学。
- **给 vLLM 做贡献，先写 RFC / design，再写 PR。** Roadmap 上的功能不是只有 Berkeley 核心成员在做：Neural Magic、字节和其他大厂、高校（包括一华他们组）都在贡献。流程是 design → 社区评论迭代 → 写代码提 PR → review 合入。想跟实现过程，就去看这些 RFC 和 PR，而不是只看「官方团队」四个字。
- **想提高生成效率，工业界现在真正热的是 PD、新模型支持（尤其 DeepSeek）和多硬件（AMD、CPU、TPU）。** 投机解码如果 draft 准，可能拿到约 4 倍的生成效率。TPU 上还有空间，代码里也能看到不少 FIXME。量化比 token dropping 更接近生产；token dropping 非常依赖 workload，生产里掉一点点质量都可能上不了。Neural Magic 做的 weight / weight+activation 量化已经靠近 KV quantization。
- **Offload 时，Tensor Parallel 会顺便把每张卡要搬的 KV 变成 1/N**，从而降低 GPU–CPU 这条链路的压力。这是已有特性，不必当成全新工作。LMCache 还可以把 KV 放到 CPU、盘或远程存储，下次直接 load 而不用重算。
- **求职上，这期给了几条很具体的方向：** 把 PD 的三个问题（传 KV、extract/inject、何时发给 P/D）想清楚；关注数据中心互联和 InfiniBand / NVLink 生态；如果对云上的 IB 小集群有需求，可以看 Lambda 这类按小时/按天出租、比 AWS 开大规模集群更轻量的选项；K8s + production-stack、可观测性和调度，都是工业界会用到的技能。做 RL / reasoning 方向要有心理准备：中小厂很难做，大厂里也不是所有组都在做。
- **看论文和看生产要分开。** 三大会上压缩、dropping、量化的论文很多，课堂上的态度是：先甄别它依赖什么 workload；再问公司业务能不能接受那一点质量波动。

---

## 17. 重点回顾

- **Prefill**：处理输入 prompt，算出 KV cache，并生成第一个 token；attention 对着 N 个 token 的 QKV，复杂度 O(N²)，偏计算密集，可能很慢。
- **Decode**：基于已有 KV，每次用 N 个 KV 和 1 个 Q 生成一个新 token，很快，偏内存带宽密集。
- **早期调度优先做 Prefill**，是为了让用户尽快看到回复；代价是一次长 Prefill 会打断所有正在进行的 Decode，给 online serving 埋雷。
- **两个解法**：PD 分离（P、D 放到不同 GPU / 节点，传输 KV）；chunked prefill（在算子层把两者当成同一类 attention，按 chunk 混在一个 batch 里）。Chunked prefill 已是 vLLM v1 的默认思路，调度更简单，但 chunk size 太大和太小都有坑，也不是 strictly better。
- **PD 的三个实现问题**：怎么传 KV（pooling vs P2P；LMCache / Mooncake / NIXL）；怎么从 vLLM 的 paged memory extract / inject（极薄的 connector API，关键在改 model_input）；什么时候把请求发给 P 和 D（先 P 后 D，或先 D 后 P）。
- **通信是硬约束**：约 1 万 token、Llama 8B 的 KV 大约 3 GB，还要乘上卡数和更新的 GPU。需要高带宽互联，并用 trace 估算会不会打满。
- **XP/XD 与 XP/YD**：前者 P/D 数量一致或对应，v0 已有支持；后者允许不对称、动态配置，是他们当时在写的 v1 方向，也是 production-stack 要调度的事情。
- **一条面试几乎必考的计算链**：在 `llama.py` 的 `forward` 里能完整看到：`qkv_proj` → split → `rotary_emb` → `attn` → `o_proj`。
- **本期反复出现的入口**：[`vllm-project/vllm`](https://github.com/vllm-project/vllm) 里的 `model_runner.py`、`linear.py`、`llama.py`、`vllm/distributed/kv_transfer/`；以及 [`vllm-project/production-stack`](https://github.com/vllm-project/production-stack) 的路由与调度。LMCache 是他们自己深度参与的 KV transfer / offload 库。

