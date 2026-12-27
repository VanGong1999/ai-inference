# 第 9 期：当 vLLM 遇见 slime

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（九）：当vLLM遇见slime** |
| 课件英文标题 | When vLLM meets slime |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 03 分 53 秒**（3833 秒） |
| 上传日期 | **2026 年 7 月 4 日**（Asia/Shanghai，以 catalog 为准） |
| 链接 | https://www.bilibili.com/video/BV1LGMP6FEQa |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1u5b3jD9AaTdZzf7N3jBDIeazj7GYw0QV)（描述里写同时含 VeRL Slack 交流群入口）。英文 26 页。其中第 18–20 页是「optional / 有时间再加」的占位或讲者备忘，口播没有按页展开，下文不把它们当作已讲内容。 |
| 主讲 | 课件署名 **Ao Shen（申）@ Inferact Inc.**。开场转写为「来自 VLN / 尔团队的申」，按课件记为 **Inferact / vLLM 生态** 一侧的分享。 |
| 主持 | **汪志鹏**（开场「感谢志鹏的邀请」） |
| 仓库 | [github.com/vllm-project/vime](https://github.com/vllm-project/vime)。核心公式就写在标题页后面：**vime = slime + vLLM**（不是把 slime 改了个名字）。相关项目还会提到 [github.com/verl-project/uni-agent](https://github.com/verl-project/uni-agent)。 |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方课件核对框架名、仓库名、并行配置和表格数字。转写对 **vime / slime / VeRL / OpenRLHF / HTTP / MTP / Mooncake / Uni-Agent / Claude Code** 等经常听错，下文已按课件改正；仍对不上的地方会标明。
- 时间戳为 `[时:分:秒]`。关键图解已复制到 `slides/09_ppt_XX.jpg`。占位页、纯过渡页只简要带过。直播里问答很多，长尾、在线服务、fork 维护和 Agent 部分大量内容是在问答里讲清楚的。

## 这一讲先要认识的术语

- **OpenRLHF**：口播里称为 ChatGPT / RLHF 爆发之后，开源 RLHF 框架的一个重要里程碑。形态是 **Ray 做资源协调 + 成熟推理引擎做 rollout + 训练引擎**，把后训练流程串起来。
- **VeRL（课件写作 Verl / verl）**：约 2024 年底兴起，带 **Single Controller（单控制器）** 和 **训推共卡** 等范式，后来成为 star 数最高的开源 RL 框架之一。
- **slime**：一个相对小、干净、好改的 RL 框架：只有 **1 个推理引擎 + 1 个训练引擎**，rollout / 数据 / reward / filtering 都是可插拔接口。课件当时约 **7.2k star**，在同类里排第 3（前两名是 VeRL 和 OpenRLHF）。
- **vime**：**slime 的早期 fork**，把推理后端从 **SGLang 系统性换成 vLLM**，走 **Server + HTTP** 做 rollout，而不是把训练进程和 vLLM 引擎绑死在一起。
- **In-process / 进程内调用**：训练侧通过 Ray 或内部 API 直接拿 logprob、routed-experts 等对象，不必先暴露 HTTP 端点；耦合深，跨版本容易破。
- **Server + HTTP**：Ray actor 只持有 server handle，一切靠 HTTP 契约。干净，但只能用服务器已经暴露的能力。当时 vLLM 的 **HTTP RL 表面仍然偏薄**。
- **长尾（long-tail）**：一批 rollout 请求必须全部完成才能进入下一步训练；少数特别慢的请求（类似 P99）拖住已经完成的请求。
- **Partial rollout**：部分完成的 rollout / 中间状态相关的能力。课件举它当例子：进程内可以做；HTTP 则要等服务器把对应端点暴露出来才行。
- **Fork 维护的闭环**：把「同步上游 → 测量差距 → 修复 → 再测量」做成带反馈的控制回路。没有测试 / CI，就没有测量，也就没有闭环。
- **黑盒 / 白盒 Agent**：**黑盒** 只能从外部敲命令（如 `claude ...`），改不了系统提示、工作流和工具；**白盒** 则把感知—决策—执行的 Agent Loop 完全打开，可自定义。

![标题页](../slides/09_ppt_01.webp)

*官方课件第 1 页。When vLLM meets slime，Ao Shen @ Inferact Inc.，标志为 vime。*

---

## 开场 `[0:00:00]` – `[0:00:31]`

申先感谢汪志鹏的邀请，说明今天要分享他们最近做的一个 **基于 vLLM 的 RL 框架**，以及它在整个生态里处在什么位置。随后进入 RL 框架简史。`[0:00:00]`–`[0:00:31]`

---

## 第 1 章 RL 框架演进：OpenRLHF、VeRL 与「大而全」的代价 `[0:00:31]` – `[0:09:47]`

### OpenRLHF：把后训练形态定下来

![OpenRLHF 架构与 PPO 耗时](../slides/09_ppt_02.webp)

*官方课件第 2 页。RLHF Milestone: OpenRLHF。上半是架构，下半是论文 Table 5。*

口播把 OpenRLHF 的技术形态概括成三件事：`[0:00:31]`–`[0:01:09]`

1. 用 **Ray** 做资源协调；
2. 用一种比较成熟的推理引擎做 rollout 加速（图里是 **vLLM**，并行标注 AutoTP / PP / EP）；
3. 把 **训练引擎和推理引擎结合在一起**，走完整条后训练流程。

图里还可以看到：Reward / Reference / Actor / Critic；权重格式走 Transformers；Actor 训练引擎是 **DeepSpeed**（ZeRO / AutoTP / RingAtten）；Ray 同时管 Data 与 Control；底下是本地或远程设备资源池。

2024 年时，社区已经反馈：整个 RL 训练里，**生成（generation / rollout）经常成为非常显著的瓶颈，可能占到一半以上时间**。参数同步这个问题被解决之后，**训推分离式的 RL** 才比较切实可行。`[0:01:09]`–`[0:01:30]`

课件表格来自 Jian Hu 等人的 OpenRLHF 论文，统计的是 **1024 条 prompt、1 个 PPO epoch** 各阶段耗时（秒）：

| Size | GPUs | Generation | vLLM Weights Sync | Get Logits, Reward | Training | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7B | 16 | 262.96 | 4.32 | 32.7 | 171.13 | 471.11 |
| 13B | 32 | 372.14 | 10.03 | 29.58 | 197.18 | 608.93 |
| 34B | 32 | 720.50 | 35.47 | 326.00 | 444.43 | 1526.40 |
| 70B | 32 | **2252.79** | 111.65 | 323.38 | 1800.71 | **4488.53** |

70B 这一行，生成大约已经占到总时间的一半，和口播「一半以上」对得上。

### VeRL 的兴起

![Rise of Verl](../slides/09_ppt_03.webp)

*官方课件第 3 页。左侧是 Single Controller 调度 Actor / Critic（以及更淡的 Reward）worker；右侧是 GitHub star 曲线，标注 **May 08, 2026**，主线是 `verl-project/verl`，当时已经到 **20K** 量级。*

口播：2024 年底 VeRL「横空出世」，带着 **Single Controller** 架构以及 **训推共卡** 这种相对新的训练范式，赶上了 DeepSeek-R1 带来的强化学习浪潮，发展很快。当时 star 已经 **20 多 K**，据主讲所知是 star 数最多的框架。平常周会大概有 **20 多个贡献者** 参加，来源包括字节内部、美团、NVIDIA 等同学；上周「百年老哥」在周会里分享时，到场超过 **100 人**。`[0:01:30]`–`[0:02:56]`

课件三条 bullet 与口播一致：

- 周会能吸引来自 ByteDance、Meituan、NVIDIA 的 20+ 贡献者；
- **Production ready**，有 **transfer queue** 支撑 scaling；
- 多模态有专门的 **verl omni**（口播还提到基于 Omni 去做多模态的 fork / 方向）。

有同学问「去哪里听 VeRL 周会」。主持和主讲的答复是：需要先加入 VeRL 的 **微信群或飞书群**，群里会发会议预告；例行周会一般是 **每周四上午 11 点**，各负责人讲最近一周进展。直播里没有把具体邀请链接念成可抄写的地址，笔记也不补造。`[0:02:57]`–`[0:03:56]`

顺带一句：口播还提到 VeRL 侧有一位「上任 / 一号位」是 RL 领域专家，转写含糊，**不以转写里的人名为准**。

### 整个 vLLM RL 生态

![vLLM RL 生态 Logo](../slides/09_ppt_04.webp)

*官方课件第 4 页。The ecosystem of vLLM RL。*

画面上的项目包括：**verl、unsloth、Open Instruct、SKYRL、PRIME-RL、OpenRLHF、Pipeline RL、NVIDIA Cosmos、TRL、AReaL-lite、RLinf、Nemo RL、ROLL**。口播还点到国外一些框架、训练木场，以及阿里的 **ROLL**、AReaL 等。主线仍是：先有 OpenRLHF 把形态定下来，再有 VeRL 做成当前最显眼的开源基准，周围再长出一圈各有定位的框架。`[0:03:56]`–`[0:04:52]`

### 「大而全」的代价，以及字节内部怎么用

![The cost of being comprehensive](../slides/09_ppt_05.webp)

*官方课件第 5 页。代码规模从 OpenRLHF 的约 **11,940** 行，增长到 VeRL 的约 **96,370** 行，抽象层明显变多。*

VeRL 几乎什么都支持：各种训练 / 推理后端、算法和模态，而且有生产级规模验证。平常需求很多来自 **字节内部**，对已经比较成熟的 infra 同学来说是不错的项目。但代价就是代码体量相对 OpenRLHF 将近翻了一个数量级，到大约 **10 万行**。为了塞进这么多特性，它不得不增加抽象层级。`[0:04:52]`–`[0:05:52]`

有些团队要的正好相反：不需要框架功能非常全，只希望它 **好改、简单，对 Agent / 编码助手友好**——上下文更短，上手更快。课件把这种需求写成：small, readable, few wrappers, easy to modify。`[0:05:52]`–`[0:06:21]`

直播间接着问：字节里面有些业务团队是不是用 VeRL？训练豆包时用的是主分支还是特殊分支？主讲的理解是：**训练豆包并不是用这套开源 VeRL**，内部还有另外一套；相当于有专门团队做开源 VeRL，公司里部分部门会用，但最主要的模型训练不是用它。VeRL 开源团队是字节里的一个子团队，需求主要从内部挖掘，同时更侧重服务开源；开源侧的资源体量和豆包主训练不是一个数量级。内部如果想迭代特别快，也很难直接啃这么庞大的代码库。`[0:06:21]`–`[0:08:19]`

主持补充了一个很具体的工程感受：训练引擎和推理引擎的用户需求差别很大。推理引擎的很多用户主要关心 **token 吞吐**；训练引擎的用户大多本身就懂行业，需要的是 **能快速改框架**。代码一多、兼容的后端一多，就变得非常难改——你维护框架就得扛它那套 CI，随便改一点 CI 可能挂，维护系统和 CI 的时间可能比代码少的框架多几倍，迭代会明显变慢。`[0:08:19]`–`[0:08:48]`

另一面是：生态大、star 多，也会吸引更广的 PR 作者来源。口播对比 slime 或其他框架时，说最近一段时间 VeRL 的贡献来源更广，数量级上大概还要再多一倍，转写这里不太干净，只保留「来源更广、量也明显更多」这一层意思。`[0:08:49]`–`[0:09:46]`

---

## 第 2 章 什么是 slime，为什么要在 vLLM 上要一份 `[0:09:47]` – `[0:11:45]`

社区（口播提到「包维」等同学，转写不确定，不当作正式人名）反馈：能不能在这么简洁的 slime 上，用自己的 vLLM fork 来跑？主讲先把 slime 是什么讲清楚。

![Can we get slime on vLLM?](../slides/09_ppt_06.webp)

*官方课件第 6 页。社区原话被写成："Can we get slime — on vLLM?"*

![Context about slime](../slides/09_ppt_07.webp)

*官方课件第 7 页。四条：Simple & Elegant；Low Complexity（1 inference + 1 training engine，没有层层 wrapper）；Highly Flexible（rollout / data / reward / filtering 都是 pluggable）；Top-3 Stars（当时 **7.2k**）。*

口播展开：`[0:09:47]`–`[0:11:45]`

- slime 是一个非常 **简单、优雅、代码干净** 的框架，复杂度相对低，只有一个推理引擎和一个训练引擎，没有那么多封装层。
- 灵活性高：RL 工作流 / Agent loop、数据排布，以及生成之后做 filtering（只让一部分高质量数据进训练）都是可插拔接口。
- 受欢迎程度：在 VeRL、OpenRLHF 之后最受欢迎的框架之一。诞生时间相对更晚，口播说大概 **去年 5 月才开始做，7 月左右已经有样子 / 对外**。

---

## 第 3 章 两种驱动推理引擎的方式，以及为什么要做 vime `[0:11:16]` – `[0:21:37]`

### 进程内 API vs Server + HTTP

![Two ways to drive the engine](../slides/09_ppt_08.webp)

*官方课件第 8 页。左侧 In-process · Ray / internal API，右侧 Server + HTTP。浅色框是 partial rollout 的例子。*

把推理后端接到 RL 框架里，基本上就这两条路。`[0:11:16]`–`[0:14:17]`

**第一条：进程内 / in-process。** 基于 Ray，用内部 API 直接调用 vLLM 的封装层。

- 好处：能直接拿到所有你想拿的东西，例如 **logprobs**、token id，以及课件写的 **routed-experts**，不必先做一个 HTTP endpoint 再暴露。
- 坏处：和推理后端在代码层面耦合很强，比较「侵略性」；跨版本时会有维护负担。课件还写了一句：engine 被绑在 trainer 的环境里。

**第二条：Server + HTTP。** 仍然可以用 Ray，但 Ray 只是一个比较浅的 wrapper，主进程并不持有 vLLM engine 本身，只拿着 server 的 handle。

- 好处：耦合更少，完全靠 HTTP endpoint，更干净、简洁。
- 坏处：你需要的能力必须由服务器先暴露出来。

课件给的例子是 **partial rollout**：in-process 可以直接做；HTTP 则不行，直到服务器暴露了正确的端点。口播也强调，这个能力对常见 RL 场景非常重要；很多走进程内的框架没问题，但走 HTTP 时，vLLM **直到相对最近一段时间才真正支持**，还不是很成熟。

因此：两种都是合理设计，但当时 vLLM 在 RL 方向上的 **HTTP 支持并不是特别够**。像 **SkyRL、PRIME-RL** 这类选择 HTTP 的框架，就不得不在自己的 RL 框架里去 **patch vLLM**。课件原文：*The real problem is on vLLM's HTTP side: its RL support is not good enough, so teams that pick HTTP have to patch vLLM in their custom rl frameworks like sky rl and prime rl.*

主持从框架设计角度补了一句：如果你想让一个框架支持 **多个推理后端**，走内部 API 就要做很多层抽象；内部 API 其实更适合「只绑一个后端」的框架。HTTP 的前提是推理引擎必须先有这些接口，换来的好处是框架不用管引擎内部怎么实现。两种互有优劣。`[0:14:47]`–`[0:16:15]`

### vime 的动机

![The motivation of vime](../slides/09_ppt_09.webp)

*官方课件第 9 页。三条：Community Need、Ecosystem Gap、Market Validation（Cursor Composer 2 技术报告）。*

主讲把做 vime 的动机收成三句：`[0:19:36]`–`[0:21:37]`

1. **社区确实有需求**：很多人想要「slime 的简洁 + vLLM 做 rollout」，也包括他们自己的 fork。
2. **生态上有空缺**：希望 vLLM 对 RL 里这种 **纯 HTTP rollout** 有更成熟的支持。
3. **市场侧也有验证**：课件写的是 **Cursor 的 Composer 2 技术报告** 强调了纯 HTTP、把 rollout 放到外部甚至 **跨区域** 引擎上的情况。口播对应说：有开源工作 / 技术报告提到自己卡不够，于是把卡留给训练，推理交给其他云厂商，所有请求（普通推理以及 **权重同步** 这类控制面请求）都只能走 HTTP；推理集群可能不在训练集群旁边，甚至可能 **跨区域、跨大洲**。如果硬要走进程内，外面还得再包一层，封装复杂度会上去。转写里的云厂商名「workI」无法和课件交叉核对，这里只保留「其他云厂商 / 外部推理端点」这一层。

---

## 第 4 章 长尾效应、投机解码与 PD 分离 `[0:16:15]` – `[0:24:06]`

有同学在讲完两种驱动方式后就追问：这里的「长尾效应」指什么？为什么两种方式会不一样？主讲先把长尾定义讲清楚，这一段虽然插在第 3 章中间，但内容独立，单独成章。`[0:16:15]`–`[0:19:36]`

RL 的 rollout 更像 **离线推理**：同一时间比如 **32 条请求** 被送到推理引擎。必然有的快、有的慢。问题是：**必须等所有请求都跑完，才能进入下一步训练**。已经完成的快请求只能空等还没完成的请求，少数慢请求（口播提到 **P99 latency** 这类）就成为整步的瓶颈，像木桶的短板。

怎么解决？核心思路有两类：

- **算法 / 系统混合**：不必保证完全 on-policy，可以做一些 **off-policy、异步**，降低「必须等齐再训」的刚性。
- **纯系统**：想办法加速那一个或那几个特别长的请求。例如 **PD 分离**，以及在长尾出现之后，用 **MTP（多 token 预测 / 投机解码一类）** 专门加速剩余的长尾请求。

主持提到 slime 0.3 的博客里似乎也专门讲过对长尾的改动。主讲建议去看 **子林**（口播介绍为 slime 的主要作者）的知乎，写得挺清楚。具体改动以原博客为准，这里不补造。

有同学问：**RL 的 PD 分离和推理侧的 PD 分离有什么区别？** 主讲觉得 **没有什么区别**。既然整个推理服务都可以用 HTTP 打通，框架更不必管它内部怎么实现，表现形式可以完全一致：直接把 rollout 当成一个普通的 serving 端点接入。`[0:19:06]`–`[0:20:05]`

### 投机解码 / MTP 和 RL 怎么结合

同学问投机解码（口播「同一解码 / 投一解码」，按课件和后文语境是 **投机解码 / MTP**）和 RL 结合有什么讲究。`[0:21:37]`–`[0:23:34]`

投机解码要产生收益，前提是 **草稿 / 投机路径的开销远小于正常推理开销**。这通常更对应 **小 batch、追求低时延** 的场景——也就是刚才的长尾阶段。

如果做 on-policy，一次 rollout 其实可以看成两个阶段：

1. **高吞吐阶段**：每个 serving engine 都被很多请求打满，这时要优化的是吞吐。
2. **低时延阶段**：大部分请求陆续结束，只剩那几个长尾请求还在跑。这时再针对小 batch 低时延做加速，例如 **PD 分离** 和 **MTP**，从而把整步的长尾压下去。

主持觉得即便不是小 batch，MTP 的加速效果也常常很明显。主讲的概括是：小 batch 时相对收益通常更大。

### 中途问答：哪个框架支持 vLLM-Omni，VeOmni 算不算

有同学问目前哪个 RL 框架对 vLLM-Omni 支持更好。主持直接推荐 **上一期讲的 VeRL-Omni**，录像已经在频道里。不论是 VeRL-Omni 还是 vime，社区都缺人手，有计算资源可以考虑贡献。`[0:23:34]`–`[0:24:34]`

又有人问什么时候把 vLLM-Omni 也纳入 vime 生态。答复是 **走一步看一步**，看社区需求再讨论。对 **VeOmni** 的澄清：主讲印象中 VeOmni 主要是字节的 **纯训练框架，不是 RL 框架**；VeRL 的计划里是要支持 VeOmni 的，但 **vime 当时还不支持**。vime 训练侧当时主要用 **FSDP**，部分模型会用 **Megatron**；后面肯定会支持更多训练后端。`[0:24:34]`–`[0:25:33]`

---

## 第 5 章 在线服务与权重同步 `[0:25:33]` – `[0:30:56]`

有同学问：rollout 能不能一边提供在线推理服务，一边收集训练数据？主讲先没听准，请对方重写了一遍。澄清后的理解是：已经部署了一个 rollout server，既给在线用户做 serving，又接收 RL 框架的请求。`[0:25:33]`–`[0:27:30]`

结论先说：**当成一个 HTTP endpoint 来讲，这当然可以**——只要它能正确产生推理数据。但训练时和纯 serving 时并不完全一样，有几个坑：

1. **权重同步会打断在线体验。** 正常 serving 一般不会停机；RL 训练里，rollout 权重每隔一段时间就要更新。同步时可以有两种选择：把还在解码的一半 token **丢掉，用新权重重算**；或者 **直接在新权重上继续解码**。若选择丢掉，还可能要回滚已经给用户的反馈，非常麻烦。主持的判断是：**最好不要把在线服务和训练绑在同一套服务上同时搞**。`[0:27:30]`–`[0:30:56]`
2. **RL 需要额外的前处理 / 后处理**（reward 等）。纯 serving 时你不必管；训练时往往要把这些过程解耦出来。这不一定否定「共用一个 serving 入口」的想法，但两端行为会不一样。
3. 主持补充：训练时常常主要传 **token id**，而不是把原始文本整段推来推去。现在前端也在往更解耦的方向走，以应对高并发；一块主要工作在 CPU 上。对 RL 框架，也可以只传 id 再推理。

口播还提到：轨迹 / 推理数据本身一般都会保存，方便 debug，以及回看某一条轨迹是否出现了异常（转写里有 like 等词，不展开成具体故障名）。serving 侧的性能指标则可以用普通 metrics 去收集。

---

## 第 6 章 认识 vime：硬件、fork 维护，以及用 Agent 做同步闭环 `[0:30:57]` – `[0:40:36]`

![Introducing vime](../slides/09_ppt_10.webp)

*官方课件第 10 页。**vime = slime + vLLM**。支持 NVIDIA **Grace Blackwell / Blackwell / Hopper**，以及 **Ascend** 和 **AMD**。*

讲完动机后，主讲正式介绍 vime，并强调硬件面：大力支持华为昇腾，也支持 AMD；NVIDIA 一侧口播对应「GB」系列，以课件的 Grace Blackwell / Blackwell / Hopper 为准。`[0:30:57]`–`[0:31:23]`

### 维护一个 fork 很难，所以要复用而不是重写

![Maintaining a fork is hard](../slides/09_ppt_11.webp)

*官方课件第 11 页。vime = slime 的 early fork；人手不多，所以 **reuse upstream, not rewrite**。同步策略：① **interface parity（接口对齐）**；② **大约每两周持续同步一次**。*

vime 仍处于 fork 发展的早期，主要靠上游「喂饭」。主讲观察：如果不算某些方向，最近一个月 slime 里跟推理端相关的 PR 大概只有 **10%–15%**，更多改动还在训练和算法。为了让上游能用的东西 vime 也能用上，又受限于人手，当前策略就是 **尽量复用上游**：先保持接口一致，再大约每两周同步一次 slime。但上游一直在更新，虽然没有 vLLM 那么频繁，持续同步仍然有大量机械劳动，而且很容易跑偏。于是问题变成：能不能把同步尽可能自动化、Agent 化？`[0:31:23]`–`[0:32:51]`

### Cohere 怎么维护自己的 vLLM fork

![How Cohere maintains a fork](../slides/09_ppt_12.webp)

*官方课件第 12 页。参考文献：Cohere, "Automating fork maintenance with AI agents"，仓库 **cohere-ai/vllm-skills**。*

他们参考了 Cohere 的做法。课件写 Cohere 是一家估值约 **70 亿美元** 的 Agent 公司，用 AI Agent 自动化维护自己的 vLLM fork。关键概念是 **控制理论：把 fork 当成闭环来跑**。`[0:32:51]`–`[0:35:41]`

主讲用空调做类比：

- **目标**：房间 25℃（对应：同步之后，你自己的功能还得能工作）。
- **干扰**：每次上游合入新 PR / 发新版本，都可能制造冲突，把 fork 弄坏。
- **闭环**：用温度计测量误差，再决定继续制冷还是停下，循环直到误差为 0。没有温度计就只是开环，只能靠体感，很难知道有没有达标。
- 所以：**没有测试和衡量标准，就没有闭环。** Cohere 的测量是他们的 CI / 测试套件（包括精度和 perf）。测量结果给 Agent 一个比较确定的反馈，出了问题可以做代码二分或镜像二分，直到 CI 和测试全部通过。
- 课件图：working fork → compare → fix → fork codebase → runtime behavior，再经 measurement 回到 compare。旁注：Measure = diff vs a mechanical mirror。

有同学问 Agent 背后用的是什么模型。主讲说自己不太清楚 Cohere 用的是哪一个。主持补充了他们给 **VeRL-Omni 做 rebase** 的经验：试过很多模型，从 **GLM-4.6** 那一时期开始试，后来用的是口播里的「V4 / DV4」（转写未给出完整商品名，**不擅自写成某个确定型号**）；主持说它最便宜，效果也基本上最好，**一次大版本 rebase 大概只花 100 元人民币**，CI 绝大多数都能过，剩下极少数一两个再手修。他们还申请过 **GLM-5** 的 API，后来账号被封——对方怀疑是在扒数据；有同学还充了几千块。`[0:35:41]`–`[0:37:07]`

### vime 自己的闭环：翻译表、历史表、镜像 diff 和 CI

![How we maintain vime](../slides/09_ppt_13.webp)

*官方课件第 13 页。vime 的 target 和 measurement。页脚：mirror-diff = the code target；CI parity + convergence = the measurement。*

vime 用的是同一套闭环，但有一点不一样：vime 本质上是 slime 做了一次比较系统性的替换，把 **SGLang 换成 vLLM**。大部分是比较机械的重命名，只有少部分是真正的引擎重写；总体接口和代码规模保持一致。`[0:37:07]`–`[0:39:33]`

为了帮助 Agent，他们建了知识库：

- 一张 **翻译表**：把相对简单的参数从 **SGLang 映射到 vLLM**；
- 一张 **历史表**：把每一次不那么显然的改动「为什么存在」记下来，方便 Agent 回顾；
- 再加一个机械的 **「slime-as-vime」镜像**，用来做 diff。

两个验收标准：

1. **Code diff holds**：vime 相对镜像的差异，应该等于已经签过字的那一集 divergence；任何新的漂移（例如新文件）都要 **人工 review + sign-off**。
2. **CI stays green**：大规模端到端 CI（功能 + 与 slime 的精度对齐），再加上主要模型上的 **长程收敛对齐**。

---

## 第 7 章 已经做完的验证，以及 GB300 上的 GLM-5.2 `[0:39:04]` – `[0:41:06]`

![Validation done in vime](../slides/09_ppt_14.webp)

*官方课件第 14 页。与 slime 的一致性已经在代表性模型上维持。链接 **vime#11**。三张曲线：左为约 4B、8 GPU、C1024 的 `rollout/raw_reward`（vime 与 slime）；中为 **Qwen3-30B-A3B** 的 `rollout/raw_reward`；右为 `train/train_rollout_logprob_abs_diff`。*

口播举例：在主要模型上和 slime 保持一致，提到一个较小的稠密模型和一个 MoE 模型，看训练以及相关指标。画面上能明确读到的是 **Qwen3-4B** 一档和 **Qwen3-30B-A3B**；转写里的「34B / 330B」与曲线标签对不上，**以课件文件名为准**。主持问 W&B 怎样把两条曲线叠在一起对比，主讲说上面是 vime、下面是 slime，自己还没试过叠图功能。主持看第二条曲线上升趋势不是特别陡，主讲认为 **只要两边保持一致就行**，趋势上大概也有十几个点，还算可以。`[0:39:04]`–`[0:40:36]`

![GLM-5.2 on GB300](../slides/09_ppt_15.webp)

*官方课件第 15 页。在 **GB300** 集群上跑通 **GLM-5.2** 训练：**16 节点、64 GPU**。链接 **vime#307**。*

配置按课件记录（口播「TB300 / GI5.2 / 88」已按这一页纠正）：

- **Rollout**：**EP=8，TP=8，开 MTP，8 个 vLLM 实例**；
- **Training**：**PP=4，EP=16，TP=8，CP=2**。

`[0:40:36]`–`[0:41:06]`

---

## 第 8 章 进行中的工作：把数据面从单控制器里拆出去 `[0:41:06]` – `[0:45:00]`

![Ongoing work：单控制器会被数据面打爆](../slides/09_ppt_16.webp)

*官方课件第 16 页。可用性要往更长上下文、多模态支持走，也就意味着更大的 RL 规模。图示为 rollout (m) 经中间那一个 **single controller** 再到 training (n)，即 **m → 1 → n**，标注 single-point explosion。*

要扩大规模，拦路的是什么？在 RL 里，每一步都要从 rollout 集群往训练集群搬很多数据：多模态数据、routing replay、**DSA index replay** 等，为的是推理侧和训练侧的一致性。大多数框架是 **单控制器**，而且 **大数据面也从它中过，而不只是控制信息**。具体过程：各台机器上的 rollout 先把数据聚合到 0 号 / 头节点上的 single controller，再分发到各个训练节点。头节点 CPU 可能撑不住，序列化开销也非常大，就是所谓的 **single-point explosion**。`[0:41:06]`–`[0:43:30]`

![Ongoing work — the fix](../slides/09_ppt_17.webp)

*官方课件第 17 页。数据走 **m → n** 直连，不再经单控制器多跳。*

修复很自然：**把大数据路径和控制路径拆开**。数据由生产方直接送到消费方，不再绕单控制器，也就没有多余跳数。单控制器还可以继续做 metadata 管理，真正的大块数据走数据面。`[0:43:30]`–`[0:45:00]`

路线图（课件原文 + 口播）：

- **短期**：用 **Mooncake Store（vime#300）** 和 **Transfer queue（vime#242）** 做数据面后端，让 rollout 的 tensor **跳过 Ray object store**，避开它的序列化、GPU→CPU 搬运等大开销。主持提到 Ray 最近也有新方案可以试试，现场若已集成就可以实测。
- **长期**：仍然依靠 Mooncake 和 transfer queue，但要和 vLLM **共设计**（课件链到 **vLLM#45221**），进一步减少跳数和序列化开销，把 Mooncake 更深入地结合进 vLLM 端。

课件第 18–20 页分别是「optional 的内容，有时间做出来就加」「基于 coding agent 的 rl 实践」以及一段未完成的 Background 备忘（Gym / 真实环境对 Agent 训练越来越重要）。口播在 45 分左右转到预告和问答，**没有按这三页展开**，这里不把备忘写成已讲结论。

---

## 第 9 章 黑盒 / 白盒 Agent 与 Uni-Agent `[0:45:00]` – `[0:52:55]`

讲完数据面之后，汪志鹏预告：**下一周同一时间的直播会讲 KV**，邀请的嘉宾是 **卢豪**，以及 Mooncake 的 **陈华**（口播「很多人应该很熟悉」）。这一期对应后续的 KV Connector 课。`[0:45:00]`–`[0:45:31]`

随后进入问答。有同学问 vime 是否支持 **黑盒 Agent RL**。主讲说支持：只要计划支持的就支持，而且已经跑过相关实验。实践里他们用 **Claude Code**，云服务平台是 **Modal**，由 Modal 提供远程 **CPU 沙盒**；把本地下载的 Claude Code 版本上传到每个沙盒里，再通过 **gateway** 提供背后的推理服务，这就构成一套完整的黑盒方案。`[0:45:31]`–`[0:47:00]`

主持请主讲解释什么是黑盒和白盒，后面这几页正式课件也是围绕这一点。

![Motivation of uni-agent](../slides/09_ppt_21.webp)

*官方课件第 21 页。产品现实 vs 研究视角：Claude Code 是黑盒；研究需要可完全定制的白盒 Agent Loop。*

口播与课件对齐后的定义：`[0:47:00]`–`[0:49:57]`

- 目标是让 **Agent 训练时的环境和生产上真实使用的 Agent 环境尽量完全一致**，所以训练里也希望用上真实世界的 harness。
- **黑盒**（课件举 Claude Code）：实践里往往只能敲一条命令，例如 `claude ...` 让它做某件事。你很难自定义它的 system prompt，很难改它写死的工作流，也很难动态注入或修改它的工具。超时之类的信息，经 gateway 也不一定拿得到。
- **白盒**：从研究角度看，需要完全不同的东西。很多更前沿或非纯编码场景——和 Shell、Desktop、GUI、Browser、Embodied AI 交互——Claude Code 这套工具集不够用（截图、鼠标点击等）。这时需要有充分自由去定制 system prompt、工作流和工具调用。感知—决策—执行形成一个完整闭环，课件把它叫做 **Agent Loop**；整个 loop 开放、可改，就定义为白盒。可观测性和数据收集也更友好，例如去 fetch 一个网页超时了，白盒更容易拿到这些观测。

![Uni-Agent 能力清单](../slides/09_ppt_22.webp)

*官方课件第 22 页。项目地址 https://github.com/verl-project/uni-agent。*

课件列出 Uni-Agent 能做的事：

- 在灵活的 **白盒框架** 里构建和定制自己的 Agent；
- 接入任意外部 **黑盒 agent harness**（Claude Code、OpenClaw 等）；
- 在性能和效率上复现开源 LLM 的 SoTA 结果；
- 采用来自最新 VeRL 项目的 RL 技术；
- 学习已经验证过的训练配方、scaling 洞察和基准结果。

![Uni-Agent All-in-One Stack](../slides/09_ppt_23.webp)

*官方课件第 23 页。中间是 Agent Interaction System（uni-agent）：Chat Model 调用 Tools Pool，再去识别或修改 Environment，反馈形成闭环。*

这一页把栈画完整了：

- **Model Proxy**：推理可以用 vLLM / SGLang server；RL 训练时，白盒走 **veRL server client**，黑盒走 **agent gateway**。
- **Agent Tools**：Coding / Search / GUI / Lark ChatBot 等。
- 环境侧：Code = Terminal、Editor、File System；Search = Search tool / Engine / Database；GUI = Pointer、Keyboard，在 Desktop / Browser 里。
- 环境提供方画面上有 **火山引擎、Modal、docker** 等。

![Gateway: Plug in Any Harness](../slides/09_ppt_24.webp)

*官方课件第 24 页。左侧对照 MiniMax Forge System（标注 2026.2.12）和 KwaiEnv System（标注 2026.3.29）；右侧是他们的实现，链接 [uni-agent#25](https://github.com/verl-project/uni-agent/pull/25)。标题有一处 Bridging 拼成了 Briding，按原片照录。*

要点是：把外部黑盒 harness 接到 RL 训练里，填上「RL 训练」和「真实应用」之间的 harness 缝。右侧实现里可以看到 VERL Training Loop、AgentFramework、AgentGatewayManager、External Agent，以及 InferenceBackend（图上是 AsyncLLMServerManager / vLLM 副本）和 Trainer 的 weight update。

![缓解 Reward Hacking](../slides/09_ppt_25.webp)

*官方课件第 25 页。方法名：**Future-Commit Removal** 和 **Heuristic Blocking Hacking Behaviors**。三张图分别是 Train-Time Reward、Test-Time Pass Rate（SWE-Bench）、Average Turns；蓝线 Hacking，红线 Mitigated。*

这一页口播没有逐点念坐标。从课件曲线可以读到的对比是：未缓解（蓝）时，训练奖励持续升高，但 **SWE-Bench 测试通过率在后段明显下滑**，平均轮数先升后降；缓解后（红）训练奖励不再虚高，测试通过率稳中有升，平均轮数整体下来。也就是：只看训练奖励会被 hacking 骗到，要用测试通过率和轮数一起看。

![vime + Modal + Uni-Agent / Claude Code 的实践数字](../slides/09_ppt_26.webp)

*官方课件第 26 页。模型写的是 **qwen3.6 36b a3b**（按原片记录）。*

课件给出的 SWE-Bench 数字：

- Official **swebench-verified**：**73 / 100**；
- 使用 **vime + Modal + uniagent**：**71.6 / 100**；
- 使用 **vime + Modal + Claude Code**：**59 / 100**。

口播在这一段主要讲黑盒已经跑通，没有把上面三个分数逐一念出来；数字以课件为准。

### 和 Agent / 部署相关的两个追问

- **单轮 token id 对齐和多轮漂移，问题和方案是不是一样？** 主讲认为没有任何区别，这些都是最基本的问题。`[0:50:27]`–`[0:50:56]`
- **如果做 AReaL / DiT 一类的分离部署，工作量主要在打通 vLLM 和 vLLM-Omni 吗？** 主讲顺着讲：vime 的核心是 HTTP 架构。若要让框架支持 vLLM-Omni，首先要让它能用 **HTTP 做权重同步**（这里涉及多种请求），还要能把训练时的 trajectory 经 HTTP 传出来。分布式 / PD 这类部署，可以参考现在 slime 或 VeRL 里 rollout 的写法——它们已经能支持多种 rollout 部署形态，包括 PD——复用那一套接口即可。主持问这些是不是 slime 0.3 才有；主讲说自己主要从 0.3 开始看代码，0.3 的博客把之前就有的东西也写进去了，更早版本是否已有他不敢打包票。他们自己是从某个 0.24 附近开始改（转写「0.24」，未在课件出现，保留为口播说法）。`[0:50:56]`–`[0:52:55]`

---

## 第 10 章 更多问答：新手案例、vime 和 VeRL 的差异、训推一致、打分模型 `[0:52:55]` – `[1:03:53]`

### 新手想试，有没有合适的 case

有。他们会考虑同学计算资源相对有限，但还是选比较有代表性的例子。口播点名：**Qwen3-4B**（转写「枪 34B」，按前面课件的 4B 案例纠正），以及 **16B-A3B**；再大一点，**30B-A3B** 可能一台机器八卡就能满足。关键还是看计算资源够不够。`[0:52:55]`–`[0:54:23]`

主讲还说，后面想投入精力做一个主要做 **多模态** 的新分支：一方面要在 vime 里加一层适配（类似现在对 rollout 的适配，对接 vLLM-Omni），另一方面 vLLM-Omni 那边还要往里加很多新接口，否则现在还没办法用 HTTP 做这类后训练。计算资源充足的同学可以一起参与。跨机 / 跨地传输也还有得做：有一个 **P2P 传输** 相关的 PR 当时还没有合入（转写「PUP」，按语境记为 P2P，仍标不确定）；跨机传输里不同互连和混合同步都需要实际比性能，不能想当然。`[0:54:23]`–`[0:56:21]`

### vime 和 VeRL 最主要的差异？性能会更好吗

生态位不一样。vime 目前立足在 **和 slime 对齐、相对轻量、简洁、好改**。在比较主要的 LLM 场景下，主讲认为两者性能 **不应该有本质差别**。多模态、数据面这类方向，VeRL 开发时间更长，支持的特性会多很多，表现往往会更充分；但代码也因此更庞杂，尤其为了支持多后端必须做很多抽象。`[0:56:21]`–`[0:57:19]`

怎么选：

- 想 **开箱即用**：**VeRL** 通常是更好的选择；
- 想在框架上做改动、适配新算法：**vime** 可能更合适。

### 训推一致性现在表现怎么样

可以看前面和 slime 的对比，差异其实很低。判断推理是否对齐，一般会看 logprob 一类指标；vLLM 作为已经很成熟的推理框架，这方面应该没有太大问题。`[0:57:23]`–`[0:58:46]`

如果还想追求更加确定性、甚至 **完全一致 / 零差异**，主讲推荐去看他们和 **Meta** 一侧合作写的那篇博客（转写「托板 / block」，具体篇名口播没念全，不补造）。他们在那个框架里做到了推理和训练完全一致，但必然有性能上的取舍，因为一些比较激进的优化就做不了。主持追问怎么做到完全一致：现在既然是两个引擎，**算子得一样，最好完全用一套算子**。历史上，训推还没分开、只有一个引擎的时候，人们会在同一个引擎上改推理接口，让训练引擎在行为上也能做推理，这样是百分之百可以一致的；现在其实是在两个引擎的前提下重新解决这个问题。

### RL 的策略和打分模型怎么定

主讲觉得这非常 case-by-case。`[0:59:23]`–`[1:00:48]`

- 简单、答案确定的题，可以用确定性规则。例如填表格：填对了多少格，再除以总格数，就是分数。
- 更复杂的任务，可能需要一个 **model 来打分**。

做框架的人更关心 **能不能跑通**，以及指标有没有上升趋势；具体哪种策略或打分更好，还得算法同学去试。这一点继承了 slime 的特性：给算法同学比较大的灵活性，关键算法模块都可以自定义。口播还强调了对框架的「侵入性」，转写含糊，不把「很大 / 很小」写成定论，只保留「模块可自定义、这一点很重要」。

### 哪些推理优化会伤害训推一致

临近结束又有同学问：哪些常用推理优化会影响到训推一致。主讲认为，一些优化确实是主要的不一致来源（转写出现了「inex」等词，无法准确还原具体优化名，可能是不精确核 / 某种 index 相关优化，**不以转写逐字为准**）。现在也有一些手段来帮助把训练稳住。即便出现不一致，也可以用补救手段去修。现场达成的一个共识是：**默认先开这些推理优化；真的出现问题，再去做补救，而不是一上来就把补救打进训练里**——因为补救肯定会带来性能开销。`[1:01:47]`–`[1:03:15]`

### 收尾与预告

如果没有更多问题，请还在直播间的同学点关注。系列是 **每周六** 直播，之后会把录像和本次 PPT 上传。主持让主讲发一下交流群链接（具体链接以 Drive / 仓库更新为准，直播口播未给出可抄写地址）。下一周同一时间（口播提到可以 **下周 11 点** 来听）主要讲 KV / 传输相关主题。`[1:01:18]`–`[1:03:53]`

---

## 本期工程经验

- 先认清需求再选框架：要开箱即用、多后端、多模态、生产特性，优先看 **VeRL**；要代码短、好改、对 Agent / 新算法友好，看 **slime / vime**。不要默认「star 最多就一定适合你改」。
- 训推框架一旦功能变全，代码和 CI 会一起膨胀。对训练用户来说，**改不动、CI 太重** 往往比「少两个特性」更致命。
- 驱动 vLLM 有两条路：**进程内 API** 能力全、耦合深；**Server + HTTP** 干净，但取决于 vLLM 暴露了哪些 RL 端点。选 HTTP 就要准备补端点，或接受短期内还要 patch vLLM（SkyRL / PRIME-RL 就是前车之鉴）。
- **长尾是 on-policy 逐步等齐的结构问题**，不是平均吞吐数字好看就消失。算法上可以放松到异步 / off-policy；系统上用 PD 分离和 MTP，专门加速那几个还没跑完的请求。一次 rollout 要分成「打满时拼吞吐」和「收尾时拼时延」两段来看。
- **不要把在线 serving 和 RL rollout 做在同一组会周期性改权重的实例上。** 权重同步时无论丢弃半截解码还是在新权重上续算，对在线用户都不友好。
- 维护 fork 不要从「重写」开始：保持 **接口对齐 + 定期同步**；把「翻译表 / 历史表 / 机械镜像 diff / 必须变绿的 CI（功能、精度、长程收敛）」做成闭环。没有测试就没有闭环。Agent 可以降低机械同步成本，但新的 diff 漂移仍要人签。
- 规模上去之后，单控制器可以继续做控制，但 **多模态数据、routing / DSA index 回放不要再从头节点中转**。短期用 Mooncake Store + Transfer queue 绕开 Ray object store；长期和 vLLM 共设计，减少跳数和序列化。
- Agent RL 要先分清黑盒和白盒：要对齐生产 Claude Code 一类 harness，走黑盒 + gateway（他们的实践是 Modal CPU 沙盒）；要改提示词、工作流、GUI / 浏览器工具，走白盒 Agent Loop。看训练奖励前，先警惕 reward hacking，把测试通过率和平均轮数一起看。
- 训推一致：先追求和参考实现（这里是 slime）的低差异；只有在明确需要「零差异」时，才接受「同一套算子、关掉激进优化」的性能代价。推理优化默认开，出了不一致再补救。

## 本期重点回顾

1. **vime = slime + vLLM**：在保留 slime「1+1 引擎、接口可插拔、代码好改」的前提下，把推理后端换成 vLLM，并走 **纯 HTTP rollout**。项目在 [github.com/vllm-project/vime](https://github.com/vllm-project/vime)。硬件声明覆盖 NVIDIA Grace Blackwell / Blackwell / Hopper、昇腾和 AMD。
2. OpenRLHF 奠定了 Ray + 推理引擎 + 训练引擎的后训练形态，PPO 表上 70B 的 generation 已经约占一半时间；VeRL 以 Single Controller、训推共卡和约 20K+ star 成为开源基准，代价是代码从约 1.2 万行涨到约 9.6 万行。
3. vLLM 当时的 HTTP RL 表面仍然偏薄（例如 partial rollout 很晚才有端点），这是 vime 要补的生态空缺；Cursor Composer 2 的报告被用来说明纯 HTTP、跨区域 rollout 是真实需求。
4. 长尾来自「一批请求必须全部完成才能训练」；可用异步 / off-policy，或用 PD 分离和 MTP 去加速收尾阶段的小 batch。RL 的 PD 和普通推理 PD，在 HTTP 接入下可以看成同一件事。
5. Fork 维护借鉴 Cohere 的闭环：目标是同步后功能仍在，测量是 CI / 精度 / 镜像 diff。vime 用 SGLang→vLLM 翻译表、历史表和「slime-as-vime」镜像，并在代表性模型上与 slime 对齐（见 vime#11）；还在 **16 节点 64 卡 GB300** 上用 EP/TP/PP/CP 和 MTP 跑通了 **GLM-5.2**（vime#307）。
6. 下一步的扩展瓶颈是单控制器上的数据面爆炸；短期 Mooncake Store + Transfer queue，长期与 vLLM 共设计（vLLM#45221）。
7. Uni-Agent 同时覆盖白盒定制和黑盒 harness（Claude Code + Modal 等）。课件上 Qwen3.6 36B-A3B 的 swebench-verified 官方是 73/100，vime+Modal+uniagent 为 71.6/100，vime+Modal+Claude Code 为 59/100。选框架时：开箱即用选 VeRL，改算法、要轻量选 vime。
