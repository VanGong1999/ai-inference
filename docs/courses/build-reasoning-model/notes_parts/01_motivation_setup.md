# 第 1 集：Motivation & Code Setup（动机与代码环境）

> 目标：不看视频、只看这份笔记，也能学会这一集里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、书封、架构图、GitHub 页面、终端和 Jupyter / VS Code 演示截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在上级目录 `slides/` 下，文件名带集次前缀，例如 `01-00-05-12.jpg`。正文用相对路径 `../slides/文件名.jpg`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Build A Reasoning Model From Scratch 1: Motivation & Code Setup** |
| 系列 | [Build A Reasoning Model (From Scratch)](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs)（共 8 集） |
| 讲者 / 频道 | [Sebastian Raschka](https://www.youtube.com/@SebastianRaschka)（@SebastianRaschka，UC_CzsS7UTjcxJ-xXp1ftxtA） |
| 时长 | **43 分 26 秒**（Invidious `lengthSeconds=2606`；播放列表显示 43:27） |
| 发布日期 | **2026 年 8 月 30 日**（Invidious 的 `published` 时间戳对应 Asia/Shanghai 当天 08:00，即 UTC 零点，按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=Kh9mqTzjuEQ |
| 配套代码 | https://github.com/rasbt/reasoning-from-scratch |
| 配套书 | *Build a Reasoning Model (From Scratch)*（Manning；购买链接在播放列表简介：https://amzn.to/4aAKiFY）。笔记只写视频里真正讲到或屏幕上出现的内容，不从书里补未讲章节。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是带 “auto-generated” 标记的自动转写。完整 VTT 已保存。从时间轴和断句看，这是句子级字幕（不是逐词 ASR），覆盖到视频结尾 `[0:43:24]`。
- 笔记据此对照画面译写成中文学习文档。能判断的术语、仓库名、命令和数字已按口播与屏幕校正；口播含糊或字幕与屏幕不一致时，会标明 **「以屏幕为准」** 或 **「口播未说清」**，不编造。
- 时间戳格式为 `[时:分:秒]`，便于回到原视频核对。
- 画面布局：左侧（或中间）是深色课件 / 浏览器 / 终端，右下角是讲者本人的小窗。个别片段会叠一层「翻实体书」的小视频。

## 如何使用这份笔记

- 本集前半是概念铺垫（常规 LLM、推理模型、Agent Harness、从零实现的好处、课程结构），后半是 **可跟着做的本地 / 远程环境搭建**。
- 讲者假定你已经有一定 **Python 和 PyTorch** 基础；他不会把这门课变成「从零教 Python / 手写 CUDA kernel」的课。
- 文末有单独的「工程经验」节，把环境、排错和工具建议集中放在一起。

## 目录

- [1. 开场：这门系列要做什么](#1-开场这门系列要做什么)
- [2. 从常规 LLM 到推理模型，再到 Agent Harness](#2-从常规-llm-到推理模型再到-agent-harness)
- [3. 为什么还要从零写代码](#3-为什么还要从零写代码)
- [4. 配套书、视频系列与学习顺序](#4-配套书视频系列与学习顺序)
- [5. 这门课的主线：评估、推理期技巧、强化学习与蒸馏](#5-这门课的主线评估推理期技巧强化学习与蒸馏)
- [6. 推理力度开关：一个模型两种行为](#6-推理力度开关一个模型两种行为)
- [7. 从 GitHub 获取代码](#7-从-github-获取代码)
- [8. 环境准备：前提条件，pip 与 uv](#8-环境准备前提条件pip-与-uv)
- [9. 用 uv sync 建虚拟环境，并在 JupyterLab 里验证](#9-用-uv-sync-建虚拟环境并在-jupyterlab-里验证)
- [10. 排查：是不是用错了 Python / Jupyter](#10-排查是不是用错了-python--jupyter)
- [11. CUDA、MPS 与「到底要不要 GPU」](#11-cudamps-与到底要不要-gpu)
- [12. 远程 GPU / DGX Spark：用 VS Code Remote-SSH](#12-远程-gpu--dgx-spark用-vs-code-remote-ssh)
- [13. 如果 PyTorch 没有 CUDA：升级与变通](#13-如果-pytorch-没有-cuda升级与变通)
- [14. 提问渠道与下集预告](#14-提问渠道与下集预告)
- [15. 工程经验](#15-工程经验)
- [16. 重点回顾](#16-重点回顾)

---

## 1. 开场：这门系列要做什么

`[0:00:01]` 讲者先打招呼：大家来这里，多半是想学 **推理模型（reasoning models）**。他接下来会带你走完整条路：从 **常规 LLM（conventional LLM）**，到用 **强化学习（reinforcement learning）** 从头训练推理模型。

他特别强调 **从零实现（from-scratch implementation）** 的教育价值：只有把细节摊开，才能真正看清方法是怎么工作的，而不只是看图和「大而化之」的解释。`[0:00:15]`–`[0:00:35]`

本集是整个系列的第一集，主要做两件事：

1. 说明 **这门视频系列会怎么组织**；
2. 给出 **环境搭建建议**，方便你在后面几集里跟着写代码、实现一个推理模型。`[0:00:35]`–`[0:00:52]`

他先用几张图做背景铺垫。后半集（以及后面各集）会非常 **应用向、以写代码为主**；第一集先把大概念讲清楚，再进入具体编码。`[0:00:52]`–`[0:01:16]`

---

## 2. 从常规 LLM 到推理模型，再到 Agent Harness

课件标题是 **From Conventional LLMs**。左边是一台「发动机」图标，下面写着 **Conventional LLM**。右下角是讲者本人。

![开场课件：从常规 LLM 讲起，图标是一台发动机](../slides/01-00-00-00.webp)

*`[0:00:00]` 第一页。标题 “From Conventional LLMs”，左侧只有「常规 LLM」这一个图标。讲者后几分钟会在同一套图上逐步加上推理模型和 Agent Harness。*

一切都从 **已经预训练好的常规 LLM** 开始。他举例：第一代 **ChatGPT** 刚出来时，那些模型本质上就是聊天机器人，也就是普通的 LLM。`[0:01:16]`–`[0:01:32]`

然后到了 **2025 年**，有一家他口中「现在也还在」的创业公司 **DeepSeek**，把推理模型背后的方法做了一次大规模普及。于是大家从常规 LLM 走到了推理模型。`[0:01:32]`–`[0:01:50]`

他强调：推理模型也可以叫 **reasoning LLMs**，它们其实就是 **常规 LLM 的改装版**。后面几集会具体看到：一个推理模型是怎样从常规 LLM「长」出来的。`[0:01:50]`–`[0:02:06]`

就他录制时的现状而言，大家常用的模型 **大多已经是推理模型**。他举的例子包括：

- **Claude Opus**
- 最新的 ChatGPT，他点名 **GPT-5.6**
- 最新的 **Grok** 模型
- 开源一侧：最新的 **Kimi** 模型、**GLM-5.3** 等

我们口头上往往还是叫它们 LLM，因为推理模型 **本质上仍是 LLM：架构相同**，只是具备了旧式 / 常规 LLM 没有的某些能力。细节放到后面再讲。`[0:02:06]`–`[0:02:54]`

接着他引入第三个概念：**Agent Harness（智能体套件 / 外壳）**。现在很多人日常用的已经是某种 agent，他随口举了 **OpenClaw**、编程智能体 **Pi**、以及 **Codex**、**Claude Code** 等。它们都是所谓的 agent harness：围绕模型本身的 **软件框架或应用程序**。但套件里面真正在跑的，如今主要就是推理模型。`[0:02:54]`–`[0:03:27]`

所以，即便你日常都在用 harness，**推理模型仍然是整套系统的引擎**。把引擎搞清楚，仍然非常有价值。`[0:03:27]`–`[0:03:33]`

课件随后把三个图标并排画出，标题变成 **From Conventional LLMs to Reasoning Models to Agents**：

- **Conventional LLM**：一台普通发动机
- **Reasoning LLM (more expensive to run)**：带闪电的更大发动机（屏幕上明确写了「跑起来更贵」）
- **LLM in agent harness**：人坐在卡丁车里，车里装着那台带闪电的发动机

![三步演进：常规 LLM → 推理 LLM（更贵）→ 套在 Agent Harness 里](../slides/01-00-02-55.webp)

*`[0:02:55]` 完整的三连图。注意中间图标的标注是 “more expensive to run”：推理模型通常更费计算。右边卡丁车的比喻是「人 + 引擎 + 车架」，车架就是 harness。*

不是每个人都必须把底层搞懂。但如果你对 AI / LLM 有热情，他觉得把基本功吃透是值得的：先懂 LLM 怎么工作，再懂推理模型怎么工作，将来再去理解 harness 怎么工作。从零写代码这条路，好处很多。`[0:03:37]`–`[0:04:00]`

他也承认：现在多数人写代码都会用 LLM，因为确实高效。但有些场景你需要更多控制力——这时 **读得懂代码** 仍然重要：你能看出「写得潦草」的地方，并指挥 agent 去改；你也更能知道「用代码到底能做成什么」，从而更有效地使用 LLM。他把这称为当下的 **engineering 101**。`[0:04:00]`–`[0:04:38]`

不过，在本系列里，从零实现的更核心理由还是 **教育**。`[0:04:38]`–`[0:04:46]`

---

## 3. 为什么还要从零写代码

常言道：**一张图胜过千言万语**——图像往往比纯文字更能把想法讲清楚。他接着给出一个对称的说法：在某些情况下，**看代码又胜过一千张图**。因为代码可以非常 **不含糊、精确**。`[0:04:46]`–`[0:05:13]`

这不是说图没用。他自己就大量用图：书里通常每章大约 **20 张图**，博客里也是。但有时真正把「它到底怎么工作」钉死的，是代码；而且代码还带有一种 **可运行的证明**：光看漂亮的图，你怎么知道它真的在做讲者说的那件事？图往往是某种抽象或描述；当你把代码跑起来、得到结果，才证明图里讲的那件事是成立的。图通常是摘要，细节在代码里。`[0:05:13]`–`[0:05:59]`

他预告后面会遇到 **temperature sampling（温度采样）**：可以先用图建立直觉，再用短短几行代码非常具体地展示它做了什么，然后跑起来看效果。他认为这样学习会扎实得多。`[0:05:59]`–`[0:06:19]`

所以，即使你日常已经很少从零手写一切，对某些问题采用从零视角，仍然有巨大的教育价值。这就是本系列的方法。`[0:06:19]`–`[0:06:37]`

课件翻到下一页，标题是 **Benefits of “from scratch”**（“from scratch” 用蓝色强调）。

![标题页：从零实现的好处](../slides/01-00-06-38.webp)

*`[0:06:38]` “Benefits of «from scratch»”。这一段他几乎没有在片子上再列 bullet，而是用一个最近的例子把「好处」讲具体。*

他刚做过一个例子：对某件事有扎实的从零理解，会让你之后更容易学新题目。最近的热点是 **Claude 的文本水印（text watermarking）**。人们会问：它会不会把文本质量变差？它怎么工作？能不能去掉？怎么检测？只用文字或图片，这些概念很难讲透。`[0:06:37]`–`[0:07:14]`

但如果你已经从零理解了 LLM 的 **采样（sampling）**，就可以一步一步接到：随机种子采样、打分、一次生成一个词，再把这些接到「Claude 文本水印到底怎么工作」。这几乎是在给未来的自己投资——以后出现新的、比较复杂的 LLM 话题，基础越厚，上手越快。`[0:07:14]`–`[0:07:58]`

他因此能在 **一两天** 里拼出大约 **50 分钟** 的讲解：因为图和理解本来就有，只是把它们组织起来回答大家的问题。`[0:07:58]`–`[0:08:22]`

屏幕上此时出现一张拼图：标题是 **How Claude's Text Watermarking Works**，周围是几页讲义（无水印时的采样柱状图、在 key 里检测水印、通过编辑词去掉水印、scoring function 怎么工作等）。本集只把它当作「从零基础能让你更快讲清新话题」的例子，**并不展开水印算法本身**。

![他用来举例的「Claude 文本水印」讲义封面拼图](../slides/01-00-08-22.webp)

*`[0:08:22]` 拼图中央写着 How Claude's Text Watermarking Works，作者行是 Sebastian Raschka, PhD（@rasbt）和网站。周围几页图只是示意，本集没有逐页讲解。*

---

## 4. 配套书、视频系列与学习顺序

讲回那条管道：常规 LLM → 推理模型 → Agent Harness。

如果你想更细致地理解 **常规 LLM**，他有一套视频系列，也有一本书：**Build a Large Language Model (From Scratch)**。那本书覆盖从编写 LLM 架构，到预训练、微调的要点。`[0:08:22]`–`[0:08:54]`

他现在又有一本新书：**Build a Reasoning Model (From Scratch)**。口播说「几周前刚出版」。这本书接在上一本停下的地方：上一本是架构和预训练；这一本是把常规 LLM **转换成** 推理 LLM。`[0:08:59]`–`[0:09:19]`

重要澄清：

- **推理这本书可以单独读**，不一定非先读完上一本。
- 两本可以按任意顺序读，稍后他会再谈推荐顺序。
- 如果你对 harness 感兴趣，他还有一篇长文，从零讲解 **coding an agent harness** 的组件（屏幕上的文章标题是 **Components of A Coding Agent**，发布在 **Ahead of AI**）。`[0:09:19]`–`[0:09:43]`

对应关系可以记成：

- 常规 LLM：上一本书 + 那套视频
- 推理模型：**本系列视频**（从本集开始）以及新书
- 编程智能体 / harness：目前是文章；将来「可能会、也可能不会」再出视频或书，他当时还没定

课件把三份材料贴在三个图标下面：左边是 *Build a Large Language Model* 的书封（深色裙装人物，Manning “FROM SCRATCH” 红角标），中间是 *Build a Reasoning Model* 的书封（另一套彩色服饰），右边是 Ahead of AI 上那篇文章的截图，副标题大意是 how coding agents use tools、memory，以及改善 LLM 实际表现的方法。

![三条学习材料分别对应三个阶段：两本书 + 一篇 Agent 文章](../slides/01-00-10-02.webp)

*`[0:10:02]` 上排仍是三个图标，下排是对应材料。右侧文章标题为 Components of A Coding Agent，来源 Ahead of AI。口播里他说「coding an agent harness from scratch」，与屏幕标题略有措辞差异，以屏幕为准。*

他随后打开上一本书的 GitHub 仓库，说明代码示例都在上面，仓库里也链到书和视频。他自言自语说有个链接「或许该更新一下」，但整体材料是他这些年整理出来的。`[0:10:54]`–`[0:11:26]`

他再次强调：这只是题外话，本系列的主题是推理模型。你可以从常规 LLM 那本书 / 视频开始、以后再回来；也可以直接从推理模型进入。`[0:11:26]`–`[0:11:42]`

屏幕上还有一张上一本书的内容总图，分三个 Stage：

- **STAGE 1 Building an LLM**：1) Data preparation & sampling；2) Attention mechanism；3) LLM architecture；然后 4) Pretraining 进入下一阶段
- **STAGE 2 Foundation model**：5) Training loop；6) Model evaluation；7) Load pretrained weights
- **STAGE 3**：8) Finetuning → **Classifier**（配 Dataset with class labels）；9) Finetuning → **Personal assistant**（配 Instruction dataset）

![上一本书《Build a Large Language Model (From Scratch)》的三阶段总图](../slides/01-00-10-15.webp)

*`[0:10:15]` 这是常规 LLM 那本书的路线图，不是本系列要逐章重讲的内容。讲者的意思是：本系列会直接加载一个已经预训练好的常规 LLM，架构细节可以以后再用这本书或附录补上。*

---

## 5. 这门课的主线：评估、推理期技巧、强化学习与蒸馏

本系列（以及配套的推理书）从 **常规 LLM** 出发。下一集就会讲：如何 **加载这个常规 LLM 的预训练权重**。本系列 **不会深入讲架构细节**；如果感兴趣，推理书末尾有一章 **附录**。否则他仍推荐上一本 *Build a Large Language Model (From Scratch)*，那里对各方面更细。`[0:11:42]`–`[0:12:15]`

接下来为什么必须先谈 **模型评估（model evaluation）**？因为如果你要实现各种推理技巧，必须有办法知道它们 **是不是真的把模型变好了**。所以在常规 LLM 之后，课程下一块就是评估。`[0:12:15]`–`[0:12:30]`

然后会摆弄一些 **推理期技巧（inference techniques）**——这些技巧 **不需要训练模型**。`[0:12:30]`–`[0:12:36]`

再往后，也是他觉得多数人最兴奋的部分：**训练推理模型**。也就是在常规 LLM 上加上 **强化学习**，教模型「按 LLM 意义上的推理」去思考。这个「推理」到底怎么定义，后面再讲。训练部分会包括强化学习，也包含 **蒸馏（distillation）**，因为蒸馏同样是热点。`[0:12:36]`–`[0:13:00]`

蒸馏至少有两层重要性（此处只点到，细节留到蒸馏那一集）：

1. 它如今也是 **预训练** 的重要组成部分，能让预训练更高效——因为你已经可以从另一个 LLM 得到相对高质量、较有结构的数据。
2. 若你想训练一个 **小模型**，常常只做蒸馏，就足以得到一个很好、很小、很高效的模型。`[0:13:00]`–`[0:13:37]`

课件把这条主线画成四个彩色块，旁边是推理书的封面：

1. **Conventional LLM**（灰）：Loading pre-trained weights；Text generation
2. **Evaluation**（绿）：Benchmark-based evaluation；Judgment-based evaluation
3. **Inference techniques**（紫）：Advanced text generation and voting；Self-refinement
4. **Training techniques**（橙）：Reinforcement learning；Distillation

![本系列 / 推理书的四段主线](../slides/01-00-11-42.webp)

*`[0:11:42]` 这张图几乎就是后面 7 集的地图：第 2 集对应第 1 块，第 3 集对应评估，第 4–5 集对应推理期技巧，第 6–7 集对应强化学习，第 8 集对应蒸馏。注意第 3 块写的是 “Advanced text generation and voting” 以及 “Self-refinement”，后面会落到温度、top-p、self-consistency、logprob、自我 refinement 等具体方法。*

关于实体书，他显得特别高兴：这一次书是 **彩色印刷** 的。他和出版社讨论了很久，对方同意找人把这本书全部彩印。他仍然喜欢离开电脑、坐在喜欢的椅子里看书；彩色插图会让这种专注时间更愉快。`[0:13:37]`–`[0:14:23]`

他拿出实体书给镜头看，并翻到内页。内页能清楚看到彩图和代码，其中一页的章名是 **Chapter 6 Training reasoning models with reinforcement learning**，右页有一节 **Calculating rewards**，以及图 6.14 一类的彩色流程图（出现了 Advantage、reward 等字样）。本集只是展示「书是彩色的、读起来更舒服」，**并不讲解这一页的公式**。

![讲者展示彩色实体书内页（第 6 章强化学习）](../slides/01-00-13-58.webp)

*`[0:13:58]` 这是叠在画面上的一段「翻书」小视频，底下能看到播放条。左页有代码和一段关于 temperature scaling 的说明，右页是 Calculating rewards 和彩色流程图。不要把这一页当成本集已经讲完的 GRPO 内容——那是后面第 6、7 集的主题。*

---

## 6. 推理力度开关：一个模型两种行为

有人问他：像 **Claude Opus** 或 **GPT-5.6 Sol** 这类模型，算不算推理模型？大家不还是叫它们 LLM 吗？`[0:14:23]`–`[0:14:47]`

（关于 “GPT-5.6 Sol”：口播和稍后的图是对得上的。屏幕上的基准图里，**GPT-5.6 Sol**、**GPT-5.6 Luna**、**GPT-5.6 Terra** 是同一系列上的不同点，不是字幕听错成 “so”。）

他的回答：它们现在本质上就是推理模型。区别在于：

- **第一代推理模型** 往往有一个开/关，或者直接就是「推理模型」——基础模型和推理模型是两个相对分开的实体。
- **现在更常见的是同一个模型身兼两职**：既可以表现得像常规 LLM，也可以表现得更像推理模型。通常会有一个可调开关，从 **none（不推理）** 调到 **maximum / high reasoning**。你会看到这对性能的影响，也就是所谓的 **effort level（推理力度）**。`[0:14:47]`–`[0:15:31]`

在他举的这个例子里，并不清楚这种开关究竟只是 **推理期缩放（inference scaling）**，还是改了 **system prompt** 来引出更像推理的行为。两者的区别，本系列后面会讲。`[0:15:31]`–`[0:15:48]`

他另外写过一篇独立文章，讨论如何在 LLM 里 **控制推理力度**，并比较了各种开源 LLM 的实现；再由此推测 **GPT-5.6** 大概怎么做——因为 OpenAI 有一个开源模型 **gpt-oss**，用 system prompt 来调节推理程度，由此可以猜想他们在主模型产品线上可能也用了类似手段。细节在那篇文章里。`[0:15:48]`–`[0:16:26]`

他建议：**现在先不要跳去读那篇**，先收藏，等本系列跟完再看。因为本系列会先训练一个「常规的」推理模型；那篇文章更像进阶后续——等你已经扎实理解了能工作的推理模型，再去改你在本系列里做出的模型，会是一个很酷的项目。他提前说这些，只是为了减少后面的困惑：现在的 GPT、Claude 类模型，和「推理模型」是什么关系，以及存在可控制的推理力度。`[0:16:26]`–`[0:17:18]`

屏幕上给出一张 **Artificial Analysis Coding Agent Index v1.1** 图，横轴是 API 费用（美元），纵轴是 Index score（基于 DeepSWE、Terminal-Bench v2、SWE-Atlas-QvA 等的综合平均 pass@1，越高越好；来源写着 artificialanalysis.ai/agents/coding-agents/）。同一条曲线上标了 **Low / Medium / High / Max** 等力度点。图例里能看到例如：

- GPT-5.6 与 5.5 + **Codex**
- Claude Opus 4.8、Claude Fable 5 + **Claude Code**
- Gemini 3.1 Pro Preview + Gemini CLI
- Grok 4.5 + Grok Build
- Muse Spark 1.1 + OpenCode

以及单独标出的 Claude Fable 5 等。本集用这张图说明「力度会改变表现和成本」，**没有逐个读点的数值**。

![Coding Agent 指数图：推理力度、成本和成绩一起变化](../slides/01-00-15-48.webp)

*`[0:15:48]` 同一模型在 Low → High / Max 时，分数和费用都沿曲线移动。讲者说：还不能从这张图单独断定，这到底是推理期缩放，还是改了 system prompt。*

关于阅读 / 学习顺序，他又说了一遍：两条路都可以。

- 若你现在就对推理模型特别兴奋，就跟着本系列走，以后再回去看 *Build a Large Language Model (From Scratch)* 的视频。
- 若你想按时间线、先打 LLM 基础，也可以先做那一套。

他并不认为哪一条「客观上更好」。他甚至说：听起来有点怪，但如果你做自己 **当前真正感兴趣** 的东西，学习效率往往更高。`[0:17:18]`–`[0:18:17]`

课件上出现过一行字：**Best order to read/work through the materials?** 随后进入 **Getting started: Set up and running code**。他笑称：这集原本计划几乎整集都在讲环境；结果概念部分已经讲了大约 20 分钟，现在该真正动手搭环境了。`[0:18:17]`–`[0:18:39]`

---

## 7. 从 GitHub 获取代码

对本系列而言，**最好从 GitHub 取代码**，因为他会保持仓库更新。他不打算改核心章节，但如果未来某个 PyTorch 版本把东西弄坏了，他会在仓库里加注释或说明。所以这些细节以 **官方仓库** 为准。`[0:18:39]`–`[0:19:10]`

仓库地址他是字母拼出来的：**github.com/rasbt/reasoning-from-scratch**（口播：「R-A-S-B-T，然后 Reasoning from Scratch」）。这就是他的账号和本课程主仓库。`[0:19:10]`–`[0:19:25]`

![GitHub 仓库 rasbt/reasoning-from-scratch 的首页](../slides/01-00-18-40.webp)

*`[0:18:40]` 仓库首页。About 写着 “Implement a reasoning LLM in PyTorch from scratch, step by step”。当时能看到 Star、Fork 数字，以及 distillation、grpo、inference-time-scaling、reinforcement-learning 等标签。这一帧的文件树里能清楚看到 `ch01`、`ch02`，以及 `ch04` 到 `ch08` 等目录；更完整的目录（包含 `ch03` 和附录目录 `chC`–`chG` 等）在收尾提问时的画面里更清楚，见 `[0:42:15]`。顶部还有 Issues、Discussions 入口。*



他会先演示 **在自己电脑上** 怎么装，再给 **远程机器** 的提示。「要不要 GPU」稍后再答，先一件一件来。`[0:19:25]`–`[0:19:44]`

获取代码有两种方式：

- 下载仓库的 **zip**；
- 他本人的习惯：复制 URL，在电脑上 **git clone**。

他现场新建文件夹，名字叫 **Reasoning Videos**（打的时候还改过一次拼写），然后 clone。因为仓库里 **不放大型 checkpoint 文件**，所以很快，大约只要几秒。他会在后面的视频里教怎么下载权重，其实很简单。现在这个仓库 **只有代码，没有大的训练 checkpoint**，大约只有 **5 MB**。`[0:19:44]`–`[0:20:39]`

---

## 8. 环境准备：前提条件，pip 与 uv

安装方式不止一种。仓库里有 **requirements.txt**，可以用 **pip** 安装。`[0:20:39]`–`[0:20:54]`

**先决条件**：他建议你已经具备 **PyTorch 和 Python** 知识。示例会尽量从零实现，但仍然建立在 PyTorch 上——这样就不必把一切写得极其冗长，也不必自己实现 CUDA kernel（那会是完全另一门课）。PyTorch 已经提供了反向传播等基础设施，你们可以把精力放在「LLM 本身从零实现」的那些部分。`[0:20:54]`–`[0:21:37]`

典型的 pip 命令是进入仓库目录后：

```bash
pip install -r requirements.txt
```

但讲者本人已经不用 pip 作为日常工具了。几年前他开始用 **uv**，并且很喜欢：它把「管理虚拟环境」和「安装包」合在一起，又快，开箱即用。他觉得现在不少 Python 重度用户都在转向 uv。依赖则通过 **pyproject.toml** 管理。`[0:21:47]`–`[0:22:33]`

他建议：即使你是过了一段时间才看这集，也请 **clone 仓库，按仓库里的文件安装**，不要凭记忆手敲一份依赖。他会根据读者反馈、操作系统上的版本冲突等做更新。`[0:22:33]`–`[0:23:01]`

版本事实（以他录制时为准）：

- 原书基于 **PyTorch 2.10**；
- 他前不久在 **2.13** 上全部测试过：**不需要改代码，输出也没有变化**。所以你现在用这两个里的哪个都可以。`[0:23:01]`–`[0:23:21]`

### 8.1 安装 uv

他自己已经装好了 uv。若要安装，去 uv 的网站（搜索 “uv” 就能找到），看 Installation。方式有多种：可以用 `curl` 脚本，也可以用 pip、Homebrew 等。`[0:23:21]`–`[0:24:14]`

关于 `curl | sh`，他专门说了一句：有人不喜欢这种做法，因为它会执行一段你未必审过的 shell 脚本。他个人信任这家公司，但更稳妥的做法是：**先把脚本下载下来，看过再交给 `sh`**。macOS、Linux、Windows 上选你觉得舒服的安装方式即可。他认为官方文档里那种方式仍然最省事。`[0:23:42]`–`[0:24:25]`

屏幕上的步骤清单后来被写成一页 **Classic local setup**：

1. `git clone https://github.com/rasbt/reasoning-from-scratch.git`
2. `cd reasoning-from-scratch`
3. 安装 uv：https://docs.astral.sh/uv/getting-started/installation/
4. `uv sync`
5. `uv run jupyter lab`

![本地环境的五步清单：clone、安装 uv、uv sync、启动 JupyterLab](../slides/01-00-20-40.webp)

*`[0:20:40]` 这页清单会在后半集反复出现。背后是 GitHub 仓库页面（当时能看到 Star 数字、目录 ch02、reasoning_from_scratch、tests 等）。第 3 步的文档地址以屏幕为准：docs.astral.sh/uv/getting-started/installation/。*

---

## 9. 用 uv sync 建虚拟环境，并在 JupyterLab 里验证

uv 里和 `pip install -r requirements.txt` 对应的常用做法是：**`uv sync`**。它会让当前环境与 **pyproject.toml** 对齐。更准确地说，不完全只看 pyproject.toml——他还生成了一个 **lock 文件**。lock 文件已经为不同操作系统解析好了各包的具体版本以及它们如何互相配合。默认情况下，`uv sync` 会使用这份「很大的」lock 文件。它是根据 pyproject.toml 生成的，但更精确：记录的是他用过并且验证能工作的版本号。`[0:24:25]`–`[0:25:24]`

![仓库里的 uv.lock：很长的一份锁定文件](../slides/01-00-25-10.webp)

*`[0:25:10]` 浏览器打开的是 `uv.lock`（地址栏能看到 reasoning-from-scratch/uv.lock）。文件非常长，里面是各平台 wheel 的 URL 和哈希。这就是他所说的 “gigantic file”：`uv sync` 默认会按这份锁定结果来装，而不是只按 pyproject.toml 里较宽松的范围。*



为什么需要 lock？举例：某些 **PyTorch 版本只和某些 tokenizers 版本** 一起工作。lock 文件会把这种关系提前解析好。`[0:25:24]`–`[0:25:40]`

他现场跑了一次，只要几秒钟。完成后，目录里会出现 **`.venv` 虚拟环境**，里面是刚装好的包和一份 Python 可执行文件。之后无论是 `uv sync` 还是再往这个环境里装东西，都 **不会改动系统自带的 Python**。这一点很重要：你不会把整台电脑的其它环境搞乱。这个 venv 只属于这个项目、只属于这个文件夹。项目用完，把整个文件夹删掉即可，电脑和以前一样，不需要额外清理。`[0:25:40]`–`[0:27:08]`

对比：你也可以自己用 Python 的 `venv` / `virtualenv`，但要更手动地管理。他认为 uv 把这些都代劳了，更简单。`[0:27:08]`–`[0:27:18]`

第五步：运行 JupyterLab。也可以用 **Visual Studio Code**（稍后演示）。执行后，Jupyter 一般会在你的默认浏览器里打开。`[0:27:18]`–`[0:27:41]`

他打开笔记本演示（他提到前一天刚做过相关工作，浏览器对页面有缓存；刷新后版本显示和之前略有不同）。环境已经可用。他在单元里执行：

```python
import torch
torch.__version__
```

第一次 import torch 会有点慢，因为现在的 PyTorch 包很大；但这已经是一个可用的 Jupyter 环境，而整个 `uv sync` 只花了几秒。`[0:27:41]`–`[0:28:33]`

![JupyterLab 打开 ch02_main.ipynb，并打印已安装包的版本](../slides/01-00-28-12.webp)

*`[0:28:12]` 笔记本标题是 Chapter 2: Generating Text with a Pre-trained LLM。他先跑了一段用 `importlib.metadata` 打印版本的代码，屏幕上的结果是：`reasoning_from_scratch` **0.2.0**、`torch` **2.10.0**、`tokenizers` **0.22.2**。注意：这是他在 Mac 上刚 `uv sync` 完的环境，版本与「原书基于 PyTorch 2.10」一致；稍后在 GPU 机器上他会演示升级到 2.13。笔记本下方还有一张四阶段总图（LLM Basics → 评估 → 推理期技巧 → 第 6–8 章训练），本集只是让你看到环境能跑，并不讲 Chapter 2 的正文。左侧目录在 `ch02 / 01_main-chapter-code/` 下，能看到 `ch02_main.ipynb` 和 `ch02_exercise-solutions.ipynb`。*



他打开的笔记本标题在屏幕上是 **Chapter 2: Generating Text with a Pre-trained LLM**——这是后面几集才会真正讲的内容，本集只是用它来证明环境能跑。

---

## 10. 排查：是不是用错了 Python / Jupyter

历史上常见的坑：如果你的 shell 环境里还有别的东西，或者你 **没用 `uv` 命令** 去跑，就可能出问题。`uv run` 会自动使用那个 venv。但如果你用的是 pip 路径，有时会遇到冲突。`[0:28:33]`–`[0:29:02]`

根据他带很多学员做教程的经验，常见原因是：电脑上 **另外还装着一份 JupyterLab**，它抓到了 **另一个 Python**。结果你在命令行里安装的包，和笔记本里实际用的环境对不上。`[0:29:02]`–`[0:29:24]`

他建议用下面两个检查来确认「此刻到底在用哪套环境」（在笔记本里 `import sys` 之后）：

1. 打印 **`sys.prefix`**：它会告诉你当前虚拟环境的位置。对照一下，是不是仓库里那个 `.venv`。如果不是，就要去查为什么——具体修法因人而异，但这个输出能给你一个排查方向。`[0:29:40]`–`[0:30:15]`
2. 更精确：打印 **`sys.executable`**：它告诉你正在使用哪一个 Python 可执行文件。他演示时，路径正好落在项目虚拟环境里面。`[0:30:15]`–`[0:30:30]`

![在笔记本里打印 sys.prefix 和 sys.executable，确认用的是项目 .venv](../slides/01-00-30-32.webp)

*`[0:30:32]` 输出分别是 `/Users/sebastian/Developer/reasoning-videos/reasoning-from-scratch/.venv` 和同目录下的 `.venv/bin/python`。可见他本机文件夹名叫 `reasoning-videos`（口播里说 Reasoning Videos）。左侧还叠了一段检查脚本，里面会打印 Environment、Python、PyTorch、CUDA available，以及若有 CUDA 就打印 `torch.cuda.get_device_name()`。页面上方也能看到 `torch version: 2.10.0`、`tokenizers version: 0.22.2`。*



他也再次看了 PyTorch 版本。`[0:30:30]`–`[0:30:33]`

---

## 11. CUDA、MPS 与「到底要不要 GPU」

如果你的电脑有 **CUDA GPU**，还可以检查：

先看他在 Mac 上实际跑出来的结果：`torch.__version__` 为 **2.10.0**，`torch.cuda.is_available()` 为 **False**，而 `torch.mps.is_available()` 为 **True**。也就是说，这台机器没有 CUDA，但 MPS 是可用的。

![Mac 上 CUDA 为 False，MPS 为 True](../slides/01-00-31-40.webp)

*`[0:31:40]` 三个单元格：PyTorch 2.10.0、`torch.cuda.is_available()` → False、`torch.mps.is_available()` → True。左侧仍是那份环境检查脚本。*

如果你的电脑有 **CUDA GPU**，还可以检查：



```python
torch.cuda.is_available()
```

若有 CUDA GPU，这里应返回 **True**。他当时用的是 **Mac**，没有 CUDA 设备，所以是 **False**。`[0:30:33]`–`[0:30:54]`

即便你「知道这台机器平时 GPU 是能用的」，这里仍可能是 False。通常是 **PyTorch 版本不对**，或 **显卡驱动与 PyTorch 自带的 CUDA 不兼容**。所以：只要你期望有 CUDA，在跑任何正课代码之前，先确认它真的可用。`[0:30:54]`–`[0:31:34]`

在 Mac 上，对应的是 **MPS**。他记得它代表 **Metal Performance Shaders**，是 Apple 在 Apple Silicon 的 GPU 上跑这类矩阵运算 / 机器学习负载的框架，作用有点像 CUDA 那一侧的加速库。下一集真正跑第 1 章代码时会再展开。`[0:31:34]`–`[0:32:10]`

一段很重要的历史对比：

- 他写 *Build a Large Language Model (From Scratch)* 的时候，**并不推荐 MPS**：训练有时会不稳定——在 CPU 或 CUDA 上能收敛的训练，在 MPS 上可能不收敛。
- 就 **这本推理书 / 本系列** 而言，他认为用 MPS **相当安全**；但下一集真正跑第一段代码时，还会再确认。`[0:32:10]`–`[0:32:42]`

本地电脑上的基本搭建到这里就告一段落。接下来的问题是：**我到底需不需要 GPU？** 课件上出现过标题 **Do I need GPUs?**。`[0:32:42]`–`[0:32:51]`

他大部分代码是在一台 **Mac mini** 上跑的，目的就是让尽量多的人能跟着做。本系列的目标是训练一个 **小的推理模型**，用来 **讲清楚推理是怎么回事**，而不是去造一个又大又强的 **DeepSeek V3 或 V4**——那种既贵，而且即便你有 GPU，训练也要 **数百万美元** 量级，他和观众大概都没有这个预算。复制那样的工程需要一个团队、好多个月，而且模型已经存在了：如果你想用 DeepSeek V4，可以去下载，它是开源的。那不是本课目标。本课要说明的是 **背后的技术**，在小模型上同样能演示。`[0:32:51]`–`[0:33:57]`

硬件建议：

- 他尽量保证 **大多数代码能在消费级硬件上运行**；
- 但在第 **6、7、8 章**（对应后面训练 / 蒸馏那几集），**有 GPU 会好很多**，否则会非常慢。等走到那几章，他会在 GPU 上跑，也可以再给一些平台建议。`[0:33:57]`–`[0:34:19]`

若你本地电脑已经有 GPU，并且 `torch.cuda.is_available()` 为 True，那就已经够用。`[0:34:19]`–`[0:34:41]`

若你是向云厂商租 GPU：他 **故意不点名任何一家**，因为不想为某家做广告，也没有和它们的隶属关系；而且这类选项变化很快，即便现在推荐，过几周、几个月也可能过时。通常你租到的是一台带 VS Code 支持、或可以 **SSH** 上去的计算实例。`[0:34:41]`–`[0:35:14]`

---

## 12. 远程 GPU / DGX Spark：用 VS Code Remote-SSH

他自己桌上有一台不大的 **DGX Spark**，用来做这类实验。它不是最强的 GPU，但胜在本地、玩起来有乐趣。无论 GPU 在本地局域网，还是在互联网上的某台服务器，连接方式是类似的：用 **Visual Studio Code** 连过去。`[0:35:14]`–`[0:35:44]`

操作上，他在 Mac 上按 **Shift+Command+P** 打开命令面板，使用 **Remote - SSH**（若没有，可能要在插件市场里安装；有的环境可能已内置），然后 **Connect to Host**。他自己这边还有一个针对 DGX Spark 的菜单项，可以直接 “Go to VS Code” 进到那台机器。`[0:35:44]`–`[0:36:28]`

![课件标题 Remote machine with VS Code，并打开命令面板](../slides/01-00-35-48.webp)

*`[0:35:48]` 左侧清单标题写成 “Remote machine with VSCode”（屏幕上 VSCode 中间没有空格）。中央弹出了命令面板，能看到 Show All Commands 等项。口播是在 Mac 上按 Shift+Command+P，再找 Remote-SSH / Connect to Host；具体菜单文案以你屏幕为准。*



连上之后，流程和本地完全一样：也可以用 JupyterLab，但他认为直接用 VS Code 可能更顺手，因为 VS Code 也能打开 Jupyter 笔记本。`[0:36:28]`–`[0:36:48]`

他现场又走了一遍：

1. 进入一个 Developer 之类的目录，新建 `ReasoningVideos`，再 `cd` 进去（他提醒：`cd` 进仓库这一步很容易忘掉）；
2. 再次 `git clone` 同一个仓库；
3. 若尚未安装 uv 就先装（他这台已经装过）；
4. `uv sync`，同样很快。`[0:36:48]`–`[0:37:52]`

在打开笔记本之前，他建议先在终端确认 Python 路径：

```bash
uv run python -c "import sys; print(sys.executable)"
```

这和笔记本里打印 `sys.executable` 是同一件事。`[0:37:52]`–`[0:38:23]`

然后用 `code .` 打开 VS Code 窗口（他这边弹出了一个新窗口），打开笔记本，选择 kernel：到 **Python environments**，必要时 **Enter interpreter path**，把刚才命令行打印的路径粘贴进去。这样笔记本就会使用刚刚用 uv 装好的环境。`[0:38:23]`–`[0:39:18]`

连上 GPU 机器后，他看到版本字符串里有 **cu130**，意思是这个 PyTorch 带 **CUDA 13**（口播补充为 13.0）支持。`[0:39:18]`–`[0:39:32]`

![远程 VS Code 里打开同一本 Chapter 2 笔记本，内核已是带 CUDA 的环境](../slides/01-00-39-08.webp)

*`[0:39:08]` 远程机器上同样打开 Chapter 2 笔记本。口播指出版本字符串里的 cu130 代表 CUDA 13.0。若你复现时字符串略有不同，以你屏幕上的 wheel 标记为准。*



---

## 13. 如果 PyTorch 没有 CUDA：升级与变通

仍然要再检查 `import torch` 以及 CUDA 是否可用。他这台是有的。如果没有，可能需要卸载 / 删除 torch，或更新 torch。他也不总能复现为什么有人会遇到这种情况，感觉有时是 **驱动不兼容**。`[0:39:32]`–`[0:40:03]`

变通办法：

1. 去 **pytorch.org**，用他们的安装命令生成器，选一套适合你环境的命令。若你用 uv，可以把那边给出的安装命令改成 **`uv pip install ...`** 来装特定版本。在笔记本里，命令前加 **`!`** 表示当作 shell 命令执行。他自己其实不太喜欢走这条「旁路」，只是作为 workaround。`[0:40:03]`–`[0:40:43]`

![打开 pytorch.org 的安装命令生成器](../slides/01-00-40-10.webp)

*`[0:40:10]` 这是 PyTorch 官网的 Get Started / 安装矩阵页面，可以根据操作系统、包管理器和 CUDA 版本生成安装命令。他把它当作「当前环境没有 CUDA 时」的变通，不是首选路径。*


2. 另一条路，也是他更推荐展示的：

```bash
uv sync --upgrade-package torch
```

他在终端里跑了这条命令。更新后仍是 **PyTorch 2.13**，并且仍然是 **CUDA 13**。重启笔记本后再检查，确认已经用上了更新后的版本。`[0:40:43]`–`[0:41:42]`

结论：他认为 **uv 应该作为推荐方式**，通常更简单，大多数时候开箱即用。`[0:41:42]`–`[0:41:49]`

---

## 14. 提问渠道与下集预告

他希望这集有用，也希望你回来看下一集。上传本集时，下一集可能还要过一段时间才会放出。`[0:41:49]`–`[0:42:01]`

若有问题，他推荐的地点是：

1. **最推荐：GitHub**。他可以在这里追踪问题。一般性提问，最好开 **Discussions（讨论区）**——可能有多人一起回答，即使他本人一时顾不上。若是 bug，就开 **Issue**。这两个地方的好处是可以直接指到代码。`[0:42:03]`–`[0:42:40]`
2. **Manning 论坛** 也不错：每次有新帖子他会收到邮件，通常能更快看到。如果你有书、能进 Manning 论坛，他甚至更希望你去那里，因为他会看得更快。`[0:42:40]`–`[0:42:54]`

课件上出现过 **Questions?** 的标题，同时打开 GitHub 的 Issues / Discussions 页面。

![Questions？叠在 GitHub 仓库页面上，可看到 Issues 与 Discussions](../slides/01-00-42-15.webp)

*`[0:42:15]` 标题 Questions? 下面是同一仓库的更完整文件树：这里能清楚看到 `ch03`，以及 `chC`、`chD`、`chE`、`chF`、`chG` 等附录目录。标签栏里有 Issues、Pull requests、Discussions。左下角状态栏写着 SSH: DGXSpark，说明此时仍连在远程机器上。他推荐：一般问题用 Discussions，bug 用 Issues；有书的读者也可以走 Manning 论坛，因为那里会发邮件，他通常看得更快。*



下一集预告：将先 **加载一个常规 LLM**；可能还会多讲一点 PyTorch、如何把代码加快；以及 **LLM 文本生成的基本原理**——他认为这也是重要基础。之后再进入模型评估、推理期缩放和训练。`[0:42:54]`–`[0:43:24]`

---

## 15. 工程经验

下面把本集里所有实践建议、坑和取舍集中放在一起。

1. **跟代码请跟官方仓库，不要只跟某一时刻的书页或视频口播。** 核心章节他不打算改，但 PyTorch 升级导致的问题，会以 GitHub 注释为准。仓库是 https://github.com/rasbt/reasoning-from-scratch，大约 5 MB，不含大 checkpoint；权重下载方法放在后面几集。
2. **先决条件是 Python + PyTorch，不是「从零手写 CUDA」。** 从零指的是推理方法、评估和训练循环等被摊开实现；反向传播等基础设施仍交给 PyTorch。
3. **依赖安装优先用仓库里的 pyproject.toml / lock 文件 + `uv sync`。** 也可以 `pip install -r requirements.txt`。不要过了几个月还凭记忆手装一套版本。lock 文件就是为了解决「某个 PyTorch 只和某个 tokenizers 兼容」这类问题。
4. **原书基线是 PyTorch 2.10；他测过 2.13，代码和输出都不必改。** 录制时在 GPU 机器上看到的是 2.13 + CUDA 13（`cu130`）。
5. **安装 uv 时，`curl | sh` 不是唯一选择。** 更稳妥：先下载安装脚本、读完再执行；或用 pip / Homebrew 等官方文档列出的方式。文档地址以屏幕为准：https://docs.astral.sh/uv/getting-started/installation/
6. **本地五步：** `git clone` → `cd reasoning-from-scratch` → 安装 uv → `uv sync` → `uv run jupyter lab`。`uv run` 会自动用项目 venv，避免用错解释器。
7. **venv 的好处：** 不碰系统 Python；项目用完删文件夹即可，不必额外清理。
8. **最常见的环境坑：命令行装的包，和 Jupyter / VS Code 实际用的不是同一个 Python。** 开机（开笔记本）先打印 `sys.prefix` 和 `sys.executable`，确认路径落在本项目 `.venv` 里。
9. **期望有 NVIDIA GPU 时，先跑 `torch.cuda.is_available()`。** False 常见原因是 PyTorch 版本或驱动与 CUDA 不匹配，而不是「没有卡」。在笔记本里可以用 `!` 跑 shell 命令作为临时 workaround。
10. **Mac 用 MPS（Metal Performance Shaders）。** 上一本 LLM 书的训练在 MPS 上曾不稳定（该收敛却不收敛）；就本推理系列而言，他认为 MPS 已经相当安全，但下一集跑第一段代码时还要再验证。
11. **本课目标是「小模型讲清方法」，不是复现 DeepSeek V3/V4。** 后者是数百万美元量级的工程。大多数代码按消费级硬件设计；**第 6、7、8 章强烈建议有 GPU**，否则会极慢。他大部分演示在 Mac mini 上完成。
12. **租云 GPU 时他不绑定某一家。** 典型用法是 SSH 或 VS Code Remote。他自己用桌面上的 DGX Spark 做实验。Mac 上用 **Shift+Command+P** → **Remote - SSH** → Connect to Host；在远程机器上先 `uv run python -c "import sys; print(sys.executable)"`，再在 VS Code 里把这个路径选为笔记本内核。
13. **远程环境没有 CUDA 时：** 可到 pytorch.org 用官方命令（改成 `uv pip install ...`），或更推荐 `uv sync --upgrade-package torch`，然后 **重启笔记本内核** 再检查。
14. **提问：** 一般问题用 GitHub Discussions，bug 用 Issues（方便指向代码）；若你有书，Manning 论坛他通常看得更快（会发邮件通知）。
15. **关于「现在的闭源大模型算不算推理模型」：** 多数已经是。早期常常是「基础模型 / 推理模型」两套；现在常见 **同一个模型 + 推理力度开关**（none 到 high/max）。力度变化可能来自推理期缩放，也可能来自 system prompt；不要急着去读他那篇「控制推理力度」的进阶文章，建议先学完本系列再回头改你自己训练的模型。
16. **学习顺序没有唯一正确答案。** 对推理更兴奋就先跟本系列；想按时间线打基础就先看上一本 LLM 书 / 视频。他对「先做自己当前最感兴趣的事」这一点说得很明确。

---

## 16. 重点回顾

- 推理模型是 **改装过的常规 LLM**，架构还是 LLM；如今多数常用模型（他举例包括 GPT-5.6、Claude Opus、Grok、Kimi、GLM-5.3）已经是推理模型。它们是整套 Agent Harness 里的 **引擎**。
- 从零写代码的核心价值是 **教育**：代码比图更精确，而且可运行，能证明「图里说的那件事」真的成立。
- 本系列地图：加载常规 LLM 与文本生成 → 评估 → 不训练的推理期技巧 → 用强化学习（以及蒸馏）训练。配套书可以单独读，不必先读完上一本 LLM 书。
- 环境上，官方路径是 clone **rasbt/reasoning-from-scratch**，用 **uv sync**（或 pip + requirements.txt）建立隔离环境，再用 `sys.executable` / `torch.cuda.is_available()` 做体检。
- 下一集：加载常规 LLM、文本生成基础，以及一些 PyTorch 加速相关内容。

