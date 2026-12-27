# 第 1 讲：Overview, Tokenization（总览与分词）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、可执行讲义、代码演示和数字截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/01/` 下，正文用相对路径 `../slides/01/文件名.jpg`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 1: Overview, Tokenization** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang**（本讲主讲）；开场还有 **Tatsunori Hashimoto**（Tatsu）以及助教 Marcel Rød、Herman Brunborg、Steven Cao 的自我介绍 |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 19 分 22 秒**（Invidious `lengthSeconds=4762`；播放列表显示 1:19:22） |
| 上课日期 | 课站日程为 **2026 年 3 月 30 日（周一）**；YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 14 日 08:00**（按日期理解即可，不是开课时刻） |
| 链接 | https://www.youtube.com/watch?v=JuoVZkPBiKk |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 可执行讲义 `lecture_01.py`（课站 / [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures)）。笔记只写视频里真正讲到或屏幕上出现的内容，不把讲义里未讲的材料补进来。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是带 “auto-generated” 标记的自动转写。完整 VTT 已保存。从时间轴和断句看，这是句子级字幕（不是逐词 ASR），覆盖到视频结尾 `[1:19:15]` 附近。
- 笔记据此对照画面译写成中文学习文档。能判断的术语、模型名、命令和数字已按口播与屏幕校正；口播含糊或字幕与屏幕不一致时，会标明 **「以屏幕为准」** 或 **「口播未说清」**，不编造。
- 已校正的字幕听写问题包括：口播/字幕里的 “in paperback in 2003” 应为 **paper back in 2003**（Bengio 2003 年的论文）；“the atom optimizer attention mechanism” 按语境是 **Adam optimizer** 与 **attention**；“Cloud Code” 按语境应是 **Claude Code**；“GPD token vocabulary” 应是 **GPT** 词表；助教姓名课站写作 **Steven Cao**，字幕写成 Stephen。
- 时间戳格式为 `[时:分:秒]`，便于回到原视频核对。
- 画面是 **可执行讲义（executable lecture）**：看起来像被渲染过的 Python 程序，Percy 逐步执行、展开函数、检查变量。右下角或画面一侧通常有讲者本人。

## 如何使用这份笔记

- 本讲前半是动机、简史和课程组织（大约到 `[1:05:06]`），后半进入第一单元：**分词（tokenization）**，从字符 / 字节 / 词分词器对比，讲到 **BPE** 的训练与编码，以及作业 1 里要加速的地方。
- 文末有单独的「工程经验」节，把课程学习方法、作业策略、分词实现要点集中放在一起。

## 目录

- [1. 开场：教学团队与第三年开课](#1-开场教学团队与第三年开课)
- [2. 为什么要开这门课](#2-为什么要开这门课)
- [3. 产业化之后，小规模实验的局限](#3-产业化之后小规模实验的局限)
- [4. 什么知识能够迁移到前沿模型](#4-什么知识能够迁移到前沿模型)
- [5. 苦涩的教训：准确率 = 效率 × 资源](#5-苦涩的教训准确率--效率--资源)
- [6. 语言模型简史与开放生态](#6-语言模型简史与开放生态)
- [7. 可执行讲义是什么](#7-可执行讲义是什么)
- [8. 课程组织、作业、AI 政策与算力](#8-课程组织作业ai-政策与算力)
- [9. 大纲一：Basics（作业 1）](#9-大纲一basics作业-1)
- [10. 大纲二：Systems（作业 2）](#10-大纲二systems作业-2)
- [11. 大纲三：Scaling laws（作业 3）](#11-大纲三scaling-laws作业-3)
- [12. 大纲四：Data（作业 4）](#12-大纲四data作业-4)
- [13. 大纲五：Alignment（作业 5）](#13-大纲五alignment作业-5)
- [14. 贯穿全课的效率主线](#14-贯穿全课的效率主线)
- [15. 分词单元：字符串与 token 之间的桥梁](#15-分词单元字符串与-token-之间的桥梁)
- [16. 用 GPT-5 分词器看现象和压缩比](#16-用-gpt-5-分词器看现象和压缩比)
- [17. 字符级与字节级分词器为什么不够好](#17-字符级与字节级分词器为什么不够好)
- [18. 词级分词器与 UNK](#18-词级分词器与-unk)
- [19. Byte Pair Encoding：训练与编码](#19-byte-pair-encoding训练与编码)
- [20. 作业 1 里要把 BPE 做快的地方](#20-作业-1-里要把-bpe-做快的地方)
- [21. 总结：即使将来取消分词，仍要满足的性质](#21-总结即使将来取消分词仍要满足的性质)
- [22. 工程经验](#22-工程经验)
- [23. 重点回顾](#23-重点回顾)

---


## 1. 开场：教学团队与第三年开课

`[0:00:04]` Percy 欢迎大家来到 **CS 336: Language Models from Scratch**。屏幕上是课程教学团队合照/名单。他依次介绍：

课堂上的机位是教室实拍：Percy 站在讲台前，身后白板，右侧投影正在打开可执行讲义的 `welcome()`，标题为 **CS336: Language Models From Scratch (Spring 2026)**。教学团队的照片会出现在讲义里；本讲前一两分钟以教室画面为主，之后多数时间是讲义的全屏录屏。

![开场：Percy 在讲台前，右侧投影显示 CS336 标题](../slides/01/01-00-00-10.webp)

*`[0:00:10]` 教室机位。投影上可见 `def welcome():` 和标题 “CS336: Language…”。白板左上角有手写的不等式，与本讲内容无关。*



- **Percy Liang**：自称做语言模型已经 20 年，但「大部分时间做的是小模型」；即便现在课里训的模型，放在整个行业尺度里也仍然算小。
- **Tatsunori Hashimoto（Tatsu）**：另一位主讲。他会在后面讲 **架构、缩放** 等部分。他觉得这是自己在 Stanford 教过最有意思的课；并笑称 Percy 每年都会调侃他——因为负责架构的人「每年都得把讲义重做一遍」，但这对他来说其实很有趣。
- **Marcel Rød**：去年上过这门课，因为觉得好玩又回来当助教。研究上做架构、高阶梯度、训练。
- **Herman Brunborg**：一年前还不太清楚 LLM 怎么工作，甚至会把 token 理解成游戏里收集的代币、把 attention 理解成「注意力经济」；上完这门课后开始做 LLM 研究，今年回来当助教。
- **Steven Cao**（字幕写成 Stephen，课站名单是 Steven）：第一次当这门课的 CA，研究兴趣包括语言模型、理论和数据效率。

`[0:02:18]` 进入正题。这是这门课的 **第三次开设**。去年他们把讲义放到了 YouTube 上，有些同学可能已经看过。那今年有什么新的？

**没变的是 from scratch 的哲学**：他们仍然坚信，从底层把东西建起来，才能真正理解它怎么工作。`[0:02:33]`–`[0:02:44]`

当然，他们也承认 **并不是一切都从零开始**——否则一个学期装不下。过去两年他们一直在打磨配方：哪些东西从零实现，**单位时间的学习价值最高**。`[0:02:44]`–`[0:03:00]`

即便只过了一年，领域也变了很多。Percy 说今年会花稍多一些时间在 **mixture of experts（MoE）** 上；此外 **agents** 很热，因此 **长上下文（long-context）** 以及支撑它的技术也会更重要。`[0:03:00]`–`[0:03:19]`

---

## 2. 为什么要开这门课

`[0:03:23]` 标题大约是 **Why did we make this course?** 核心问题是：研究者正在和底层技术 **脱节**。

他给了一条时间线（口播用「大约 10 年前 / 8 年前 / 今天」，屏幕上更精确的年份以屏幕为准）：

- 大约 **2016** 年前后：AI 研究者会自己实现并训练模型。
- 大约 **2018** 年前后：人们下载预训练模型（例如 **BERT**）再微调。
- **今天**：很多人只靠 **prompt 一个 API 模型**（GPT / Claude / Gemini 这类）就能开展工作。

![讲义：为什么开这门课，以及 2016 / 2018 / 今天三条时间线](../slides/01/01-00-04-52.webp)

*`[0:04:52]` 函数 `why_this_course_exists()`。屏幕精确年份是 **2016**（自己实现并训练）、**2018**（下载 BERT 等模型再微调）、**Today**（prompt GPT / Claude / Gemini 这类 API 模型）。高亮行是课程哲学：**understanding via building**。上面两条要点写明：这些抽象是 leaky 的（和编程语言或操作系统不同）；仍然有需要把整栈拆开的基础研究。*



Prompting 本身没有错，而且可以做出很厉害的事情。抽象层级上升通常会提高生产力。但这些抽象是 **漏的（leaky abstractions）**——和编程语言或操作系统那种相对稳固的抽象不同。你一定会碰到「想让模型做某件事，它就是做不到，而且你没有任何追索手段」的情况。`[0:03:58]`–`[0:04:21]`

如果目标是 **基础研究（fundamental research）**，只做 prompting 会极大压缩你能探索的设计空间；你需要有能力 **把整栈拆开**。因此，完整理解语言模型的工作方式是必要的。这门课的哲学是：**通过建造来理解（understanding via building）**。`[0:04:21]`–`[0:04:51]`

---

## 3. 产业化之后，小规模实验的局限

`[0:04:51]` 但有一个问题：语言模型已经 **产业化** 了，前沿模型非常贵。

屏幕上的两个例子（讲义源码与口播一致，仍以屏幕为准）：

- **2023**：GPT-4 据称训练成本约 **1 亿美元（$100M）**。Percy 补充，现在的成本「可能到 10 亿美元量级」，但他明确说这是 **推测**。
- **2025**：xAI 为训练 Grok 建了约 **23 万块 GPU** 的集群。

![产业化：工厂配图，以及 GPT-4 约 1 亿美元、xAI 23 万 GPU 两条](../slides/01/01-00-05-12.webp)

*`[0:05:12]` 小节标题 “The industrialization of language models”（屏幕上方是工厂夜景）。屏幕原文：2023 年 GPT-4 supposedly cost **$100M** to train；2025 年 xAI builds cluster with **230K GPUs** for training Grok。口播补充「现在可能到 10 亿美元量级」是推测，屏幕只写了 $100M 和 230K GPUs。*



更麻烦的是：**没有公开细节** 说明这些模型是怎么建出来的。他引用 2023 年 GPT-4 论文的说法：出于竞争环境和安全考虑，他们不会分享模型如何构建。所以这些前沿模型在某种意义上 **超出了课堂能直接触及的范围**。`[0:05:18]`–`[0:05:38]`

![GPT-4 技术报告中关于不公开架构与训练细节的段落](../slides/01/01-00-05-30.webp)

*`[0:05:30]` 屏幕引用 OpenAI+ 2023 的 GPT-4 technical report 第 2 节 “Scope and Limitations of this Technical Report”。高亮句写明：考虑到竞争环境和像 GPT-4 这样大规模模型的安全含义，**本报告不再提供关于架构（包括模型规模）、硬件、训练算力、数据构建、训练方法等的进一步细节**。讲义随后变灰的两行是：Frontier models are out of reach for us；我们可以建小于 **1B** 参数的小模型，但它们未必有代表性。*



课里当然会建（相对）小的语言模型，但必须记住：小模型 **不一定能代表** 前沿模型。他举了两个例子。`[0:05:38]`–`[0:05:54]`

**例子 1：计算花在哪里会随规模变化。** `[0:05:54]`–`[0:06:33]` 后面几讲会系统做 FLOP 核算。屏幕展示的是 Stephen Roller（@stephenroller）2022 年 10 月 11 日的一条帖子，表格头是 OPT setups，按模型规模列出一次 update 的 FLOPs 以及 MHA / FFN / attn / logit 的占比。

![随规模变化：FFN 与 attention 所占 FLOPs 的对照表](../slides/01/01-00-06-10.webp)

*`[0:06:10]` 标题：“Example 1: fraction of FLOPs spent in attention versus MLP changes with scale.” 表中 **760M** 这一行：FFN **44%**，attn **14.8%**，MHA **35%**，logit **5.8%**，FLOPs/update **4.3E+15**。**175B** 这一行：FFN **80%**，attn **3.3%**，MHA **17%**，logit **0.3%**，FLOPs/update **2.4E+18**。中间若干档（1.3B、2.7B、6.7B、13B、30B、66B）FFN 占比从 51% 一路升到 77%。口播说的「小尺度约 44%、175B 约 80%」与表格一致，笔记以屏幕为准。*

你在小尺度上针对 attention 做的优化，到大尺度上未必有同样收益——因为大模型里绝大部分 FLOPs 已经在 **FFN / MLP** 里。

**例子 2：能力随规模涌现。** `[0:06:33]`–`[0:07:09]` 很早以前就观察到：在许多任务上，零样本 / 少样本在小模型上几乎看不出效果，到达某个临界规模后才突然变好。屏幕引用的是 **Wei+ 2022** 的图。

![Wei+ 2022：多种任务上准确率随训练 FLOPs 突然上升](../slides/01/01-00-06-48.webp)

*`[0:06:48]` 八张子图，横轴是 Model scale（training FLOPs），大约从 \(10^{18}\) 到 \(10^{24}\)。图例：LaMDA、GPT-3、Gopher、Chinchilla、PaLM，以及红色虚线 Random。任务包括 (A) Mod. arithmetic、(B) IPA transliterate、(C) Word unscramble、(D) Persian QA、(E) TruthfulQA、(F) Grounded mappings、(G) Multi-task NLU、(H) Word in context。多数任务在较小 FLOPs 上贴近随机基线，到更大尺度才陡升；也有个别任务（如 Word in context）在很大范围内接近一条平线。*

如果你只在小尺度上工作，可能根本看不到这类现象。

---

## 4. 什么知识能够迁移到前沿模型

`[0:07:09]` 这听起来有点让人泄气，但课里仍然有能迁移的东西。他建议把知识分成三类：

1. **Mechanics（机制）**：东西是怎么工作的。例如 Transformer 是什么、模型并行怎么做。
2. **Mindset（心态 / 方法论）**：你怎么着手去建一个语言模型。这门课会强调把硬件榨干净、认真对待缩放。
3. **Intuitions（直觉）**：哪些数据或建模决策会带来好的性能。

![三类可迁移知识：Mechanics、Mindset、Intuitions](../slides/01/01-00-07-45.webp)

*`[0:07:45]` 标题：“What can we learn in this class that transfers to frontier models”。三条定义与口播一致。屏幕接着写（此时还是浅色）：We can teach mechanics and mindset (these do transfer)；We can only **partially** teach intuitions (do not necessarily transfer across scales)。上方露出 Wei+ 2022 图的下半截。*



课里可以把 **机制** 和 **心态** 教得比较好，并且会反复强调：**对一切做 profile 和 benchmark，优化效率**。这些可以迁移到更大尺度。关于「哪种建模 / 数据决策有效」的直觉，则 **不一定跨尺度迁移**；那部分你得到真正能做大规模实验的地方才能获得。`[0:07:49]`–`[0:08:21]`

在直觉这一侧，有些设计决策 **无法从原理上证成**，只能来自实验。机制类的东西（并行、kernel 为什么更快）可以「由构造看出」；建模改动是否有效，往往必须跑实验。`[0:08:21]`–`[0:08:49]`

著名例子：**Noam Shazeer** 引入 **SwiGLU** 激活函数的那篇论文。Percy 读了结论里非常坦诚的最后一句：他们 **不提供解释**，把这些架构的成功归因于 **divine benevolence（神圣的仁慈）**。屏幕上会给出这句话的截图。这就是必须靠经验积累的那一类知识。`[0:08:49]`–`[0:09:15]`

![Shazeer 2020 结论中被划出的 “divine benevolence” 一句](../slides/01/01-00-09-15.webp)

*`[0:09:15]` 屏幕原文（Shazeer 2020，第 4 节 Conclusions）被划出的句子是：**“We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.”** 上面写着：有些设计决策目前还无法证成，只是来自实验。再往下已经露出下一节标题 The bitter lesson。*



---

## 5. 苦涩的教训：准确率 = 效率 × 资源

`[0:09:15]` 关于 **The Bitter Lesson（苦涩的教训）**，他觉得流传中有一个常见误解。

- **错误理解**：规模是唯一重要的，算法不重要。
- **正确理解**：**能够随规模扩展的算法** 才重要。

一个简单的分解（屏幕标题约为 `accuracy = efficiency × resources`）：

- **效率（efficiency）** 是产出 / 投入；
- **资源（resources）** 是投入；
- 模型准确率基本上是二者的乘积。

效率在更大规模上 **反而更重要**。小实验跑慢一倍，你也许再等一倍时间就行；做到大规模，那可能是几亿美元，即使 **5% 的效率改进** 也事关重大。他希望「把效率烙进心态」成为这门课的后果之一。`[0:09:39]`–`[0:10:28]`

经验证据：OpenAI 2020 年的一篇论文显示，在 **ImageNet** 上，2012 到 2019 年间有约 **44 倍** 的算法效率提升（讲义里链接 arXiv:2005.04305，以屏幕为准）。`[0:10:28]`–`[0:10:36]`

屏幕上的论文条目是 **Hernandez 2020**：Danny Hernandez、Tom B. Brown，*Measuring the Algorithmic Efficiency of Neural Networks*（2020-05-08，arXiv:2005.04305）。口播说「OpenAI 2020 年的一篇论文」，作者之一确是 Tom B. Brown；笔记以屏幕上的 **Hernandez 2020 / 44x** 为准。

![苦涩的教训：accuracy = efficiency × resources，以及 Hernandez 2020 的 44 倍](../slides/01/01-00-10-32.webp)

*`[0:10:32]` 屏幕写明错误理解与正确理解，以及公式 **accuracy = efficiency x resources**。高亮行：[Hernandez 2020] showed **44x** algorithmic efficiency on ImageNet between 2012 and 2019。浏览器状态栏可见 https://arxiv.org/abs/2005.04305。上一行强调：效率在更大规模上反而重要得多（can't afford to be wasteful）。*



整门课的一个总问题是：**在给定的数据和计算预算下，你能建出的最好模型是什么？** 对预训练而言，多数时候他们会谈 **计算预算**，并假定数据比计算更充裕；但如果你数据受限，或者手里囤了大量 **B200**，你也可能变成数据瓶颈。换句话说：要 **最大化效率**。这条主线会反复出现。`[0:11:02]`–`[0:11:36]`

---

## 6. 语言模型简史与开放生态

`[0:11:38]` 进入技术细节之前，先做一段历史和语境。

**前神经网络时期（大约 2010 年代之前）。** Shannon 在 1950 年代就用语言模型测量英语的熵。很长一段时间里，**N-gram** 用在机器翻译和语音识别里——它不是整套系统，但负责保证生成的文本流畅。`[0:11:49]`–`[0:12:13]`

**现代语言模型的谱系来自神经网络。** 2010 年代有一批关键成分（屏幕上会逐条列出，口播点到的包括）：

- 1990 年代的 **LSTM**；
- **Yoshua Bengio** 在 **2003** 年的论文里写了早期的神经语言模型（字幕写成 “in paperback”，应为 **paper back in 2003**）。那并不是 LSTM，而是看一小段上下文的 **前馈网络**；
- **Seq2Seq**：大胆地主张可以把整句压缩进一个向量；
- **Adam** 优化器、为机器翻译发展出来的 **attention**；
- 同样源于机器翻译、建立在 attention 之上的 **Transformer**；
- 以及把模型做大时的 **mixture of experts**、**模型并行** 等系统和优化器想法。`[0:12:13]`–`[0:13:18]`

![前神经网络时期与 2010 年代的神经元件清单](../slides/01/01-00-12-48.webp)

*`[0:12:48]` 函数 `current_lm_landscape()`。屏幕上的条目与引用（当时高亮到 Seq2Seq，后面几条随后逐步点亮）是：Shannon 1950；N-gram（机器翻译和语音识别）；LSTM（Hochreiter+ 1997）；第一个神经语言模型（Bengio+ 2003）；Sequence-to-sequence（Sutskever+ 2014）；Adam（Kingma+ 2014）；Attention（Bahdanau+ **2014**，不是字幕里有时听到的 2015）；Transformer（Vaswani+ 2017）；Mixture of experts（Shazeer+ 2017）；Model parallelism（Huang+ 2018，Rajbhandari+ 2019，Shoeybi+ 2019）。*



**2010 年代末的早期基础模型，以及随后对缩放的拥抱。** 屏幕把这一段写得很清楚：

![早期基础模型与 Embracing scaling：T5、GPT-2/3、PaLM、Chinchilla](../slides/01/01-00-13-55.webp)

*`[0:13:55]` Early foundation models (late 2010s)：**ELMo**（用 LSTM 预训练，微调提升下游任务，Peters+ 2018）；**BERT**（用 Transformer 预训练，Devlin+ 2018）；Google 的 **T5（11B）**：把一切都做成 text-to-text（Raffel+ 2019）。这就是口播里「已经在预示 prompt 进、回复出」的那篇 Google 工作。Embracing scaling：**GPT-2（1.5B）**，流畅文本、零样本的早期迹象（Radford+ 2019）；**Scaling laws**（Kaplan+ 2020）；**GPT-3（175B）**，in-context learning（Brown+ 2020）；Google 的 **PaLM（540B）**：规模很大，但 **undertrained**（Chowdhery+ 2022）；DeepMind 的 **Chinchilla（70B）**：compute-optimal scaling laws（Hoffmann+ 2022）。*

口播补充：GPT-3 几乎比当时最大的模型还大 **10 倍以上**。屏幕上「Google 训了很大但欠训练的模型」对应的是 **PaLM 540B**；「DeepMind 摸清 compute-optimal」对应的是 **Chinchilla 70B**。笔记以屏幕的型号和参数量为准。`[0:13:18]`–`[0:14:49]`

GPT-3 对很多人是一记醒钟，于是出现一批早期复制尝试：

- 草根组织 **Eleuther**：做了一些开放数据集和模型，但因为算力不够，规模不大；
- Meta 的第一个 LLM（口播指向后来的 **OPT** 这条线）：一看就是复制，因为也是 **1750 亿** 参数，但效果并不好，还碰到很多硬件问题；
- Hugging Face 的 **BigScience** 项目（**BLOOM** 那条线）。

他的评价是：这些早期开放模型还不够强。`[0:14:52]`–`[0:15:35]`

屏幕上的早期复制尝试写得更具体：EleutherAI 的开放数据集 **The Pile** 和模型 **GPT-J**；Meta 的 **OPT（175B）**，并注明 lots of hardware issues；Hugging Face / BigScience 的 **BLOOM（176B）**，侧重点是 data sourcing。



**最近三年开放模型生态大变。** Meta 以 **Llama / Llama 2 / Llama 3** 带路；**Mistral** 加入；然后是一整批中国模型。他点名大家耳熟能详的 **DeepSeek** 和 **Qwen**，并说 ByteDance、Tencent 等也有产品，完整名单很难跟得上，以屏幕上的列表为准。现在已经有 **开放权重模型接近闭源模型**——具体谁领先取决于你问谁、用什么基准，但它们已经非常能打，并在工业界被广泛使用。`[0:15:35]`–`[0:16:25]`

![开放权重模型清单，以及弹出的 DeepSeek-V3.2 论文卡片](../slides/01/01-00-16-00.webp)

*`[0:16:00]` “Credible open-weight models (weights + paper)” 下列出 Meta 的 Llama、Mistral、DeepSeek 等（屏幕上还有多条引用链接）。当时弹出的论文卡片是 *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*，日期 **2025-12-02**。再往后的屏幕还列出了 Alibaba 的 **Qwen**、Moonshot 的 **Kimi**、Z.ai 的 **GLM**、MiniMax、Xiaomi 的 **MIMO**，并写 These models are approaching closed models。完整名单以屏幕为准，口播说「很难跟得上」。*



还有另一条线：不只发权重，还发 **论文、代码和数据**，好让人更彻底地理解模型是怎么建成的。他点名 **AI2**、**NVIDIA**，以及自己参与的 **Marin** 项目。`[0:16:25]`–`[0:16:51]`

屏幕把这一条写成 “Open-source models (weights + paper + code …)”：**AI2 的 Olmo**、**NVIDIA 的 Nemotron**、**Marin**（open development）。并强调 Openness is important for trust and innovation；开放模型里的想法使这门课能够讲授前沿做法。



为什么如此强调开放生态？因为 **没有这些，这门课几乎无法成立**。仍有不少论文在写大型 MoE 和 RL 系统如何工作，让我们至少能窥见前沿模型的拼图。即便像 Qwen 的论文也仍缺很多细节（尤其是 **数据配比**），无法完全复现，但已经比什么都没有好得多。`[0:16:51]`–`[0:17:32]`

**「语言模型」这个词在过去十年里换了好几层意思：**

- 曾经是你拿来 **微调** 的东西；
- 后来是你拿来 **prompt** 的东西；
- **ChatGPT** 时代变成你可以与之 **对话** 的东西；
- 现在进入 **agents** 时代。Percy 点了一个智能体轨迹的链接，当时教室网络不太好（他笑着说 “I guess I don't have internet”），但大意是：你给它一页文字，它就能完成很复杂的智能体编程任务。今天对语言模型的要求，大概超出了十年前任何人的想象。`[0:17:32]`–`[0:18:25]`

尽管如此，**基本盘没有变那么多**：仍然主要跑在 GPU 和 kernel 上，仍然用（随机）梯度类方法优化，仍然是 Transformer 和 attention。变的是规格：我们要求更长的上下文，因此 **推理效率** 更重要。好消息是这门课不用推倒重来——「只需要 Tatsu 把最新的中国架构那一节更新一下」（全场笑）。基础至少暂时还站得住。`[0:18:25]`–`[0:19:10]`

中间他停下来问有没有问题，然后继续。

---

## 7. 可执行讲义是什么

`[0:19:26]` 一个简短的插曲：你现在看着的东西叫 **executable lecture（可执行讲义）**。它看起来像 Python 程序，是因为 **它就是 Python 程序**，只是被渲染成了适合课堂演示的界面。Percy 逐步执行讲义，就可以一边跑代码一边讲；后半节分词部分会真正用到这一点。你还能看到讲义的 **层次结构**（函数一层层展开）。`[0:19:28]`–`[0:20:03]`

同一屏上还收束了「语言模型是什么」的演变：2020（GPT-3）是 you prompt；2022（ChatGPT）是 you talk to；**2026（agents）** 是 something that acts autonomously。并写明：基本盘仍是 attention、kernels、optimization；变的是规格（更长上下文，推理效率更重要）。

![可执行讲义的定义，以及可见的一段演示循环](../slides/01/01-00-19-50.webp)

*`[0:19:50]` 函数 `what_is_this_program()`。屏幕定义：This is an *executable lecture*，a program whose execution delivers the content of a lecture。它可以查看并运行代码（everything is code），示例是 `total = 0` 再对 `[1, 2, 3]` 累加；也可以看到讲义的层次结构。下一函数 `course_logistics()` 已经露出课程网站地址 **https://stanford-cs336.github.io/spring2026/**。口播说的是 cs336.stanford.edu，两个入口都指向这门课，笔记把屏幕上的 URL 一并记下。*



---

## 8. 课程组织、作业、AI 政策与算力

`[0:20:03]` 进入 logistics。所有信息在网站 **cs336.stanford.edu**。这是一门 **5 个学分（5-unit）** 的课，有 **五次作业**，强度很大。他引用一条学生评价：有人觉得 **第一次作业大约相当于 CS 224n 的全部五次作业外加期末项目**。Percy 说也有人觉得这是夸张，但宁可把工作量估计得保守一些。`[0:20:14]`–`[0:20:54]`

![课站地址、5 学分，以及 2024 春季评教中关于作业 1 工作量的原话](../slides/01/01-00-20-38.webp)

*`[0:20:38]` 屏幕写：This is a 5-unit class。评教摘录来自 **Spring 2024 course evaluation**，原文是：*The entire assignment was approximately the same amount of work as all 5 assignments from CS 224n plus the final project. And that's just the first homework assignment.* 页面顶部的课程信息地址是 https://stanford-cs336.github.io/spring2026/。*



**为什么应该选这门课：**

- 首要动机应是一种 **「必须搞懂它怎么工作」的强迫性好奇**，而不只是追热点。
- 做完之后，你会有更强的研究 / 工程肌肉，换到新场景也更有信心。
- 类比：Percy 刚到 Stanford 时开过 **Statistical Learning Theory**，帮助学生读论文时能看懂数学；如今领域更偏系统和经验，这门课是对应的那一层深度课——学完以后，别的事情会显得相对容易。`[0:20:54]`–`[0:21:52]`

**为什么不应该选这门课：**

- 这个学期你其实想好好推进自己的研究：先跟导师说清楚，否则可能会「惊喜」。
- 你想学最新最热的技术（例如多模态、RAG、agents 的深度内容）：去上研讨课 / topics 课更合适。他在这里明确说，这门课 **不会深入讲 multimodality，也不会深入讲 agents**（第 17 讲标题里有 Alignment / Multimodality，但第 1 讲口播把「想系统学这些」列为不选课的理由；以本讲口播为准，不要自行调和）。
- 你带着一个应用场景，只想立刻把那个任务做成：他建议的顺序是 **先 prompt，再微调，实在不行再自己预训练**。自己预训练又痛又贵，虽然也很有趣。`[0:21:52]`–`[0:22:56]`

![为什么应该 / 不应该选这门课](../slides/01/01-00-22-08.webp)

*`[0:22:08]` “Why you should take this course”：强迫性的理解欲；练研究 / 工程肌肉。“Why you should not”：这个学期其实想推进研究（先跟导师说）；想学最新热点（屏幕举例 multimodality、RAG 等，应去上研讨课）；只想在自己的应用上刷出好结果（应先 prompt 或微调已有模型）。*



**在家自学。** 即使不选课，也可以跟着学：讲义会挂在网站上，课堂由 **CGOE** 录像，之后会发到 YouTube。但真正学会要靠做作业，自学的人得自己找动力。`[0:22:56]`–`[0:23:29]`

**五次作业的哲学：** 从零做，但不是「交一个训好的语言模型就结束」。他们 **不提供脚手架代码**，但提供大量 **单元测试**，避免「交上去只有对或错」这种稀疏反馈。作业的大部分可以在 **笔记本本地** 实现并检查正确性；学校再提供集群，用来真正跑一次训练看准确率，或拿多块 GPU 去测某个 kernel 的性能。多数作业还有 **排行榜（leaderboard）**，形式类似于：在给定预算下尽量压低困惑度。Marcel 和 Herman 当年是排行榜高手，可以去向他们讨教（Percy 笑说不知道他们会不会透露秘诀）。`[0:23:29]`–`[0:24:57]`

**AI 政策。** 去年还在讨论「AI 能做什么、大家可以用但靠自己」。现在编码智能体已经强到「理论上能把作业都做完」。但把作业 1 的 PDF 直接喂给 **Claude Code**（字幕写成 Cloud Code，按语境校正，以屏幕为准）显然学不到东西。AI 作为问答和辅导又很有用。于是他们提供一份 **`AGENTS.md`**（或等价的系统提示），要求模型保持 **教学导向（pedagogically minded）**：可以回答代码问题、澄清概念，但不会在作业要求你实现 Transformer 时直接把 Transformer 写出来。要求是：**如果用 AI，必须带上这份提示**。这是第一年试这个办法，欢迎反馈。细节见课程的 AI policy 指南。`[0:25:00]`–`[0:26:23]`

![作业组织与 AI 政策；下方已露出 Modal 算力一行](../slides/01/01-00-25-42.webp)

*`[0:25:42]` Assignments：五次作业对应 basics / systems / scaling laws / data / alignment；**没有脚手架代码**，但提供单元测试和 **adapter interfaces** 来检查正确性；先在本地实现并测正确性，再到集群上做基准（准确率和性能）；部分作业有排行榜（在给定训练预算下压低困惑度）。AI policy：编码智能体已经能把作业都做完，但那样学不到东西；AI 对问答和辅导非常有用；**必须使用课程提供的 `AGENTS.md`**，让模型保持教学导向；并阅读 AI policy guide。再往下是 Compute：感谢 **Modal** 提供算力。*



**算力。** 今年感谢 **Modal** 提供平台上的 compute credits。和去年「SSH 进一台集群」不同，今年更像通过 API 使用。Percy 起初有点怀疑，实际看过之后觉得相当好用。他们写了访问和使用指南，也请同学试用并反馈。`[0:26:23]`–`[0:27:04]`

中间留了提问时间，然后进入大纲。

---


## 9. 大纲一：Basics（作业 1）

`[0:27:17]` 课程五段正好对应五次作业：**Basics、Systems、Scaling laws、Data、Alignment**。

Basics 大约是前两周：把数据 **分词**，定义 **架构**，再 **训练**。`[0:27:42]`–`[0:28:06]`

**Tokenization。** 核心问题是：模型操作的「原子」是什么？也就是在原始输入（本质上是字节）和模型看到的离散符号之间建一座桥。本讲后半会讲 **Byte-Pair Encoding（BPE）**。从效率角度看，分词很有价值：如果直接在原始字节流上做，序列会很长；更微妙也更重要的是，有些内容（例如一个常见词）应当被压成 **一个 token**，而不是拆得很碎。Percy 甚至说，他希望有朝一日不必再教分词，因为模型可以直接在字节上操作——但今年还做不到。`[0:28:06]`–`[0:29:50]`

**Model architecture。** 分词之后，要把这些 token 映射到输出。默认起点是 **Transformer**。假定多数同学已经见过它，课里会更强调后续很重要的 **改进 / 变体**：

- Attention 是 **序列长度的平方**，因此有很多办法减少 attention 计算；
- 近几年更流行的 **state-space models**，或等价的 **linear attention**，以及它们与 attention 的 **混合（hybrid）**；
- Transformer 的 MLP：原版是稠密 MLP，后面会讲如何把它做成更 **计算高效** 的形态（包括 MoE 这条线）。`[0:29:50]`–`[0:31:34]`

定义架构还不够，还要决定 **怎么训**：Transformer 的形状（多少层等）、默认的 **next-token prediction**、优化器——以前常用 **AdamW**，越来越多最新的开放模型开始用 **Muon**——以及正则、稳定性。这些选择往往决定着一次训练是跑崩还是能跑完。`[0:31:34]`–`[0:33:45]`

**作业 1** 要你实现：**BPE 分词器、Transformer、损失函数、优化器、完整的 training step**，并且要能说清 FLOPs 花在哪里。数据集会用到 **TinyStories** 和 **OpenWebText** 这类。熟悉 **NanoGPT speedrun** 的同学会觉得味道相近。作业 1 的排行榜在讲义里写的是：在一块 **B200** 上用 **45 分钟** 尽量压低 **OpenWebText 困惑度**（以屏幕为准）。`[0:33:45]`–`[0:34:24]`

训练相关的屏幕清单比口播更全，包括：损失函数（例如 **multi-token prediction**）、优化器（**AdamW、SOAP、Muon**）、初始化（Xavier、**muP**）、学习率（cosine、**WSD**）、正则（dropout、weight decay）、batch size（critical batch size）、以及 MoE 特有的 load balancing（例如 aux-free）。

![作业 1 任务列表与 B200 上 45 分钟的 OpenWebText 排行榜](../slides/01/01-00-34-20.webp)

*`[0:34:20]` Assignment 1 (basics)：实现 BPE 分词器；实现 Transformer、**cross-entropy loss**、**AdamW** 优化器和 training loop；做 resource accounting；在 **TinyStories** 和 **OpenWebText** 上训练；排行榜是 **minimize OpenWebText perplexity given 45 minutes on a B200**（屏幕还链到 last year's leaderboard）。*



他总结 Basics 里有几组张力：分词、建模、训练看起来是三块，但你既要模型有表达力（才能刻画数据的复杂性），又要训练稳定；大量语言模型训练工作其实是在和稳定性搏斗；再加上效率。改架构时，很多改动最终是在这些目标之间做权衡。`[0:34:24]`–`[0:35:53]`

---

## 10. 大纲二：Systems（作业 2）

`[0:35:53]` 作业 2 会更深入系统：**kernels、跨 GPU 并行、推理**。下一讲就会开始其中的「基础」部分——**resource accounting（资源核算）**。

资源核算就是把所有 **FLOPs** 和所有 **内存** 的去向记账。例如：在某个模型、某份数据上训练要多少 FLOPs。一个关键观察是：**计算和存储不在同一个地方**，你必须把参数或激活从内存搬到计算单元，算完再搬回去。`[0:36:12]`–`[0:37:12]`

他举了一块当时课堂上用的 GPU（讲义写的是 **B200**）的峰值数字，口播是：

- **bf16 下约 2.25 PFLOP/s**（2.25 petaFLOP per second）；
- 内存带宽约 **8 TB/s**。

这些数字以屏幕为准。下一讲会把这张图（讲义里是 DGX B200 拓扑）展开。运算最终不是被计算限制，就是被内存限制；**一般是被内存限制**。还会讲如何用 **benchmarking / profiling**（例如 Nsight）看实际上发生了什么。`[0:37:23]`–`[0:38:02]`

![资源核算：70B × 1T tokens 的 FLOPs 公式，以及 B200 的 2.25 PFLOP/s 与 8 TB/s](../slides/01/01-00-37-22.webp)

*`[0:37:22]` 屏幕上的示例公式是 `total_flops = 6 * 70e9 * 1e12`，注释为 Training **70B** parameters on **1T** tokens = **4.2e23** FLOPs。图示把 Compute 和 Memory 分成两块，中间有一条连接。要点：模型参数必须从内存（**HBM**）搬到计算单元（**SMs**）。高亮行：**B200 can perform 2.25 PFLOP/sec (bf16) with 8TB/sec memory bandwidth**。下一行（当时未高亮）是 roofline analysis：判断自己是 compute-bound 还是 memory-bound。口播「一般是被内存限制」与此一致。*



**Kernel。** Kernel 就是跑在 GPU 上的一个函数。你在 PyTorch 里写的很多操作，对应的就是启动某些 kernel——你已经在用它们，只是不一定意识到。核心原则是：**组织计算，以尽量减少数据搬运**。把数据从内存（尤其是 **HBM**）读出来、算一下、写回去，再读出来算下一步，来回搬运非常贵。于是有 **operator fusion**（例如 matmul + activation 融在一起）、以及更精致的同类想法 **tiling**（FlashAttention 是典型例子）。作业里会用 **Triton** 写一些 kernel。`[0:38:28]`–`[0:40:20]`

![Kernels：原则是减少数据搬运；下方已露出并行一节](../slides/01/01-00-39-22.webp)

*`[0:39:22]` 屏幕定义：Kernel 是跑在 GPU 上的函数；用 PyTorch 时每个 primitive 都会启动一个标准 kernel；也可以写自定义 kernel（原文是 make GPUs go brrr）。原则：**organize computation to minimize data movement**。Naive：read HBM → compute A → write HBM → read HBM → compute B → write HBM。Fused：read HBM → compute A and B → write HBM。策略包括 operator fusion（matmul + activation）和 tiling（FlashAttention）。工具行提到在 **CUDA / Triton / CUTLASS / ThunderKittens** 里写 kernel。并行一节先问：What if we have **1024** GPUs？切分方式写成 `{data, tensor, pipeline, sequence, expert}` parallelism。*



**并行。** 最小化数据搬运的原则不变，只是现在搬运发生在不同 GPU 之间。思考分布式训练的方式是：我们有这些模型参数，必须把对的数据送到对的节点上做计算，再写回去。可以按数据切分，也可以按其他方式切分参数——后面会系统讲多种 sharding。`[0:40:20]`–`[0:41:39]`

**推理。** 目标是真正把模型用起来。推理不仅是产品上线，也包括 **test-time compute、生成合成数据、做评估**，所以非常关键。推理可以看成两个阶段：

- **Prefill**：很像训练，可以并行处理已有 token；
- **Decode**：会很快变成 **memory-bound**，这正是推理难的原因。

加速手段很多，口播提到可以用某种草稿/推测的方式先生成，再用完整模型并行校验这些 token 是否可接受（即 **speculative decoding** 这类想法，具体名称以屏幕为准），以及一批专为推理设计的 kernel。推理和训练的一个有趣差别是：训练大致是一个相对固定的流程，推理则有更多「系统形态」上的选择。`[0:41:39]`–`[0:44:02]`

![推理的两个阶段：prefill 与 decode，以及 KV-Cache 示意图](../slides/01/01-00-42-35.webp)

*`[0:42:35]` Inference 的目标是：给定 prompt 生成 token。屏幕还写明推理也用于强化学习、test-time compute 和评估。高亮行：Two phases: **prefill** and **decode**。图分成 Prefill Phase 与 Decoding Phase，中间贯穿 **KV-Cache**。底部变灰的说明是：Prefill（类似训练）在 token 已给定时可以一次处理（compute-bound）。口播强调 decode 会很快变成 memory-bound，以口播和后续点亮的屏幕为准。*



作业 2 会包括用 **Triton 实现 kernel**，以及做一部分并行训练。作业可能看起来有点难，他推荐一篇 Google 的人写的 **How to Scale Your Model**，以及所谓 transformer math、从概念上理解 LLM 的材料（完整标题以屏幕为准）。`[0:44:02]`–`[0:45:12]`

推荐阅读屏幕上写得很明确：Google 的 **How to Scale Your Model**。它从概念上讲清楚怎么做 LLM 系统；因为来自 Google，叙述会偏 TPU，但高层概念仍然适用。

![作业 2 推荐阅读 How to Scale Your Model，以及 scaling recipe 的定义](../slides/01/01-00-46-22.webp)

*`[0:46:22]` `scaling_laws()` 的设定：假如你有 **1e25 FLOPs**，会用怎样的超参数去训一个好模型？在全尺度上做超参搜索太贵。关键概念转换：不要只想一个尺度，而要想一套 **scaling recipe**（FLOPs → hyperparameters）。做法是在更小尺度（例如到 **1e24 FLOPs**）上跑实验拟合，再预测目标尺度（例如 **1e25 FLOPs**）上的损失。*



---

## 11. 大纲三：Scaling laws（作业 3）

`[0:45:12]` 你可以靠优化 kernel 和并行让训练跑得很快，但一个更根本的问题是：**假如你有 \(10^{25}\) FLOPs**（口播说这是数千万美元量级的计算），你应该训一个什么样的模型？

不要只想「我们在训某一个模型」，而要想一套 **scaling recipe（缩放配方）**：它是从 **FLOP 预算** 到超参数（本质上是一份 config）的映射。基本原语是：跑一批实验，得到不同规模下的损失，再用来做预测。把这件事做对，甚至可以拿去融资（他以一种半开玩笑的口气说）。缩放配方还要小心处理大模型训练中会碰到的各种问题——哪些选择在更大规模上仍然成立，本身就是 scaling 要研究的事。`[0:45:19]`–`[0:48:56]`

经典问题是：**给定 FLOPs 预算，应该把资源更多分给更大的模型，还是分给更多的数据？** 这就是 **compute-optimal scaling laws**。基本做法是：对一串 FLOP 预算（口播举例从约 **\(6 \times 10^{18}\)** 到 **\(3 \times 10^{21}\)**）做实验，拟合出「给定 FLOPs 应该用多少参数、多少数据点」。如果你不够幸运，外推会不准。还要注意：这套经典分析 **没有把推理成本算进去**。实践中人们常常训得比 compute-optimal **更小的模型、更多的数据**，因为推理时想要更小的模型。`[0:48:56]`–`[0:51:09]`

![给定 FLOPs 预算 C = 6ND，更大模型还是更多 token？](../slides/01/01-00-49-35.webp)

*`[0:49:35]` 屏幕还强调：缩放定律不会自动出现，需要仔细构造 scaling recipe；用能做 **hyperparameter transfer** 的方式参数化模型（Yang+ 2022）；**可预测性至少和最优性一样重要**。核心问题：给定 FLOPs 预算（**C = 6 N D**），应该用更大的模型（N）还是在更多 token（D）上训练？经典 compute-optimal 文献是 Kaplan+ 2020 与 Hoffmann+ 2022，方法是画 ISOFLOP 曲线再外推。*

![Marin 的现场例子，以及 D ≈ 20N 的经验法则](../slides/01/01-00-51-12.webp)

*`[0:51:12]` 屏幕 TL;DR：**D = 20 N is roughly optimal**（例如 **70B** 参数的模型大约应在 **~1.4T tokens** 上训练）。Caveat：这没有把推理成本算进去（若考虑推理，会想要更小的模型）。下方是 Marin 的 live example（Delphi Scaling Suite / Paloma macro loss）。口播提到预登记并外推到 1e22 FLOPs，图中可见更大 FLOPs 轴；具体曲线标注以屏幕为准。*



一个有趣的做法是他们在 **Marin** 项目里做的：**预先登记（pre-register）** 不同计算预算下的结果，并外推到 **\(10^{22}\)** FLOPs。其中有一次训练当时正在跑，可以到 Marin 网站跟踪。Percy 说也许周三会汇报结果如何。`[0:51:09]`–`[0:51:37]`

作业 3 被他称为「有趣的作业」：他们会提供一个 **training API**，模拟你能跑很多训练；当然没有真的那么多算力，所以看起来像在训练。你要提交训练任务、拿到结果，再决定下一步怎么花预算。`[0:52:00]`–`[0:53:42]`

---

## 12. 大纲四：Data（作业 4）

`[0:53:42]` 数据部分 arguably 是最重要的之一，因为 **数据质量基本上决定了模型能有多好**。数据反映的是你希望模型成为什么：你是否想让它跑很长的智能体编程任务，都会回到数据上。

先讲 **评估**。评估有对内和对外两套：

- **内部指标**：用于模型研发，例如某份 held-out 数据上困惑度是 1.2，这到底意味着什么？
- **外部指标**：更面向能力和发布。

他强调：如果有 **不在互联网上的数据**，对避免污染（contamination）很有价值；并且应该准备 **非常多样的评估**，不要只看一两个分数。`[0:54:13]`–`[0:56:45]`

![数据单元的开场问题，以及评估的对内 / 对外划分](../slides/01/01-00-54-30.webp)

*`[0:54:30]` 问题是：我们希望模型具备什么能力？Multilingual？会对话？具备智能体编程能力？评估的目的分两类（当时逐条点亮）：**Internal** 用于指导模型研发（跨尺度的平滑性、相对表现更重要）；**External** 衡量真实用例的绝对质量（ecological validity 更重要）。例子：困惑度最好跑在 **不在互联网上的私有文档** 上以避免污染；更靠前的用例包括 **GPQA、HLE、SWE-Bench、Terminal-Bench**。语言模型是通用的，需要多样化评估。*



**数据从哪里来？** 数据不会从天上掉下来。课上常常是「给你一份数据集，然后在上面做事」；真要收集大规模预训练数据，来源包括网页，也包括书籍（他加了一句「这个点到现在已经有争议了」）等等。语言建模数据集还涉及一个尖锐问题：能不能、应不应该用受版权保护的数据？有时需要去授权。这里有法律问题。`[0:56:45]`–`[0:57:44]`

数据甚至往往还不是纯文本，而是 **HTML、PDF**，代码则是 **目录结构**，必须处理后才能用于训练。这就是 **data processing**：过滤你不想训练的内容，以及越来越重要的 **合成数据**——例如把真实数据改写成更像 Wikipedia 的风格。数据还分阶段使用：

- **预训练** 数据；
- **mid-training**：通常是预训练末尾加入的高质量数据，包括 **长上下文** 数据；
- **后训练（post-training）** 数据。`[0:58:01]`–`[0:59:40]`

作业 4 会让你把原始数据做成干净、能用的预训练数据。Percy 说他不确定该不该叫「不好玩」，但确实是很「脏」的苦活。`[0:59:40]`–`[1:00:20]`

![数据处理步骤，以及 pretraining / mid-training / post-training 三类数据](../slides/01/01-00-59-18.webp)

*`[0:59:18]` 屏幕还写了版权与授权：能否用 fair use 训练版权数据（Henderson+ 2023）；有时必须去授权（例如 Google 与 Reddit 的数据）。原始数据是 HTML、PDF、目录而不是纯文本。Data processing：把 HTML/PDF 转成文本并抽出正文；用分类器过滤高质量、去掉有害内容；用 **Bloom filters 或 MinHash** 去重（既省计算，也减少死记）；做 data mixing（各来源上权/下权）；以及用语言模型改写 / 合成数据，使其更接近下游任务。数据类型：预训练数据要大而多样；mid-training 是高质量数据，包括长上下文；后训练数据是监督微调（对话、带工具调用的智能体轨迹）。*

作业 4 的屏幕清单是：把 **Common Crawl** 的 HTML 转成文本；训练分类器做质量和有害内容过滤；用 MinHash 去重；排行榜是在给定 **token budget** 下压低困惑度。



---

## 13. 大纲五：Alignment（作业 5）

`[1:00:20]` 预训练之后，模型已经会预测下一个（或接下来几个）token，并且应当已经相当能用。这时可以用 **弱监督（weak supervision）** 继续改进——因为你没法总是拥有「标准答案」那样的数据。

基本模板是：让模型生成回复，再用某种算法更新，例如 **PPO、GRPO**，或者在偏好数据上用更简单的方法（后面会讲到 DPO 等，具体以当时屏幕为准）。这类算法 **不稳定、难调**。系统上也更复杂：你要同时最大化吞吐，通常需要 **推理服务器** 和 **训练服务器**；推理服务器负责生成 rollout。一旦推理和训练不同步，就会碰到 **off-policy** 问题，于是你得在「尽量 on-policy」和「尽量把硬件用满」之间不断权衡。`[1:00:30]`–`[1:02:33]`

作业 5 当时还在最终定稿，方向是把它跑起来，并在某个 **数学基准** 上工作。效率在这里既可以是 **数据效率**，也可以是 **计算效率**。`[1:02:33]`–`[1:03:06]`

![弱监督的基本模板，以及 PPO / DPO / GRPO](../slides/01/01-01-01-35.webp)

*`[1:01:35]` 为什么用弱监督：因为 **criticize 往往比 generate 更容易**。基本模板：1. 从模型生成回复；2. 用 {human, verifier, LM judge} 打分；3. 更新模型使其更偏好更好的回复。算法：**PPO**（Schulman+ 2017 等）；偏好数据上更简单的 **DPO**（Rafailov+ 2023）；去掉 value function 的 **GRPO**（Shao+ 2024）。挑战：RL 算法不稳定、难调；大规模还需要新的基础设施（带异步 rollout 的推理）；并不断权衡系统效率与 on-policyness。*



---

## 14. 贯穿全课的效率主线

`[1:03:06]` 把全课收束成一个问题：你有数据，有硬件（计算核心、内存、通信），**如何按某种评估标准做出最好的模型？**

几乎每一段都可以从效率来看：

- **Systems** 显然是计算效率；
- **Tokenization**：今天的架构下直接在原始字节上工作会非常不划算，分词很大程度上是在提高计算效率；
- **Model architecture**：后面会看到的很多改动，动机就是减少内存或 FLOPs，或让推理更快；
- **Data filtering** 也可以这么看：在固定计算预算下，把时间花在冗余的坏数据上，就意味着在好数据上花得更少。

他补了一句：也许明天我们会变成 **数据受限**；但总的心态，是在给定约束下把效率吃满。随后他问有没有关于这些作业或主题的问题，然后正式进入第一单元。`[1:03:13]`–`[1:05:06]`

![五个作业单元，以及 “it’s all about efficiency”](../slides/01/01-01-03-12.webp)

*`[1:03:12]` 屏幕用五个函数概括大纲：basics（作业 1：tokenization, model architecture, training）；systems（作业 2：kernels, parallelism, inference）；scaling_laws（作业 3）；data（作业 4：evaluation, curation, transformation, filtering, deduplication）；alignment（作业 5：RLHF, RL algorithms, RL systems）。高亮行：Resources = **data + hardware（compute, memory, communication bandwidth）**。并写 Today we are compute-constrained。*



---


## 15. 分词单元：字符串与 token 之间的桥梁

`[1:05:06]` 正式进入第一单元。Percy 说这一单元的灵感来自 **Andrej Karpathy** 的分词视频，建议去看（讲义里给出链接：https://www.youtube.com/watch?v=zduSFxRajkE）。

原始文本通常是 **Unicode 字符串**。语言模型则在 **token 序列** 上放一个概率分布，而这些 token 通常表示成 **整数下标（indices）**。因此需要两套手续：

- **encode**：字符串 → token（下标）；
- **decode**：token → 字符串。

一个 `Tokenizer` 就是实现了 encode / decode 的类。`[1:05:10]`–`[1:05:54]`

他建议先到交互式网站上玩一玩（讲义链接 [tiktokenizer.vercel.app](https://tiktokenizer.vercel.app/?encoder=gpt2)），才能体会分词器为什么让人烦、以及为什么人们想摆脱它们。屏幕上的观察包括：`[1:05:54]`–`[1:07:00]`

- 一个词和它前面的空格常常属于 **同一个 token**（例如 `" world"`）；
- 同样一个词出现在开头和出现在中间，表示可能不同（例如 `"hello hello"`）；
- 数字往往被切成每隔几位一个 token。

![分词器的 encode / decode，以及用交互式网站看到的三条现象](../slides/01/01-01-06-22.webp)

*`[1:06:22]` 屏幕定义：Tokenizer 是实现 encode 与 decode 的类。建议到 interactive site 上动手试试。Observations 三条与口播一致，第一条的例子就是 `" world"`（词和它前面的空格同属一个 token）。下方已经露出演示字符串：`string = "Hello, 🌍! 你好!"`，以及 “Here's the GPT-5 tokenizer from OpenAI (tiktoken) in action.”*



---

## 16. 用 GPT-5 分词器看现象和压缩比

`[1:07:00]` 他现场调用 **GPT-5 分词器**。屏幕写明这是 OpenAI 的 **tiktoken**（讲义函数是 `get_gpt5_tokenizer()`，实现里用的是 `o200k_base`；编码名如未完整出现在屏幕上，以讲义/口播对照，不把没出现的细节说成屏幕原文）。演示字符串就是上一屏已经露出的：

`string = "Hello, 🌍! 你好!"`

encode 后再 decode，检查能否 **round-trip**。检查器里可以看到 8 个 token 下标，以及压缩比。

然后定义 **压缩比（compression ratio）**：**每个 token 对应多少个 UTF-8 字节**，也就是

\[
\text{compression ratio} = \frac{\text{UTF-8 字节数}}{\text{token 数}}.
\]

口播把这段算成 **20 个字节 / 8 个 token = 2.5**。屏幕上的 `compression_ratio = 2.5`，与口播一致。

![GPT-5 分词器对 “Hello, 🌍! 你好!” 的 8 个 token 与压缩比 2.5](../slides/01/01-01-07-42.webp)

*`[1:07:42]` 检查器显示：`string = "Hello, 🌍! 你好!"`；`indices = 13225, 11, 130321, 235, 0, 220, 177519, 0`（共 8 个）；`reconstructed_string` 与原文相同；**compression_ratio = 2.5**。正文把压缩比定义为 number of bytes per token。下面还写：压缩比越大，序列越短（对二次 attention 有利）；靠增大 **vocabulary size** 可以提高压缩比，但会带来稀疏性。讲义随后会把词表写到 `var/gpt5_tokenizer_vocab.txt`。字幕把词表说成 “GPD”，按语境是 **GPT** 词表。*

`[1:07:25]`–`[1:08:28]`

---

## 17. 字符级与字节级分词器为什么不够好

`[1:08:28]` 怎么自己做一个分词器？最朴素的起点：Unicode 字符串就是一串 Unicode 字符，每个字符对应一个整数（Python 里是 `ord`），也可以用 `chr` 变回去。屏幕上的断言包括 `chr(97) == "a"`，以及 `chr(127757) == "🌍"`。于是可以做一个 **字符级分词器**：一个字符一个 token，并能 decode 回去。

问题在于：

1. Unicode 大约有 **15 万** 个字符，词表可以大到 **150k**。这个数字不算离谱，但已经很大。
2. 更严重的是，很多字符其实很稀有（屏幕明确用 🌍 举例），这是对词表的低效使用。
3. 压缩比也反映了这一点：字符级分词往往是 **大词表 + 低压缩比** 的最差组合。所以这不是一个好分词器。

![字符级分词器：约 15 万 Unicode 字符，以及同一句的 code point 序列](../slides/01/01-01-09-05.webp)

*`[1:09:05]` 高亮行：There are approximately **150K** Unicode characters。同一句 `Hello, 🌍! 你好!` 被编成 code point 序列（检查器里可见 72, 101, 108, 108, 111, 44, 32, 127757, …）。屏幕还写：`vocabulary_size = max(indices) + 1` 只是下界；This tokenizer is the worst of both worlds (large vocabulary, low compression ratio)。*

下一步：把字符串变成 **字节**。Unicode 最常见的编码是 **UTF-8**：有的字符（例如 `"a"`）只占 1 个字节，有的（emoji、中文）占多个字节。字节分词器把字符串编码成 0–255 的整数序列。词表很漂亮，只有 **256**。但压缩比是 **1**（一个字节一个 token），「一点都不好」。字节序列会很长，词表虽小，对受二次 attention 限制的 Transformer 上下文长度来说很不划算。

![字节分词器：词表大小为 256，同一句被拆成更长的字节序列](../slides/01/01-01-10-25.webp)

*`[1:10:25]` `tokenizer = ByteTokenizer()`，同一句做 round-trip。高亮行：`vocabulary_size = 256`。检查器里可以看见 emoji 和中文对应的多字节（例如 240, 159, 140, 141 等）。下面变灰的断言是 `assert compression_ratio == 1`。*

这两种都不够好，需要继续改进。`[1:08:28]`–`[1:10:45]`

---

## 18. 词级分词器与 UNK

`[1:10:48]` 这其实是传统 NLP 常用的做法：用空格或正则，把字符串切成一块一块，每一块叫一个 token。讲义里会用一个保留字母数字连续片段的正则。

好处是：每个 token 往往是有意义的——因为人类发明了词，词通常有比较稳定的语义。压缩比也相当不错。屏幕上这个例子的 **compression_ratio = 5.5**，明显高于前面的 2.5 和 1。但词表大小等于训练数据里不同块的数目，可能非常大；更糟的是，词表甚至可能 **没有上界**：测试时可能切出训练时从没见过的块。过去的做法是分配一个 **UNK** token，但这很丑，而且会把 **困惑度计算搞乱**。所以词级分词也不理想。

![词级切分的压缩比为 5.5，但会碰到 UNK](../slides/01/01-01-11-45.webp)

*`[1:11:45]` 检查器里的 chunks 包括 `"I"`、`"'"`、`"ll"`、`"say"`、`"supercalifragilisticexpialidocious"`、`"!"` 等，**compression_ratio = 5.5**。屏幕同时还列出：许多词很罕见，模型学不到什么；这并不能显然给出固定词表大小；训练时没见过的新词会变成特殊的 **UNK** token，既丑陋，也会把困惑度计算搞乱。下方已经露出下一节标题 Byte Pair Encoding (BPE)。*

---

## 19. Byte Pair Encoding：训练与编码

`[1:11:58]` 真正要用的是 **Byte Pair Encoding（BPE）**。

- 它很早就被用在 **数据压缩** 里，远在语言模型成为主流之前。屏幕写明由 **Philip Gage 在 1994 年** 提出。
- 后来被引入 NLP，用于 **神经机器翻译**。屏幕上的引用是 **Sennrich+ 2015**（不是口播/常见引用里有时出现的 2016，以屏幕为准）。并注明：在那之前，论文用的是词级分词。
- 第一个把它用到 LLM 上的是 **GPT-2**（Radford+ 2019）。

![BPE 的来历：Gage 1994，Sennrich+ 2015，然后是 GPT-2](../slides/01/01-01-12-18.webp)

*`[1:12:18]` 高亮行是 “Previously, papers had been using word-based tokenization.” 上一行是 It was adapted to NLP for neural machine translation [Sennrich+ 2015]。再下一行（当时未高亮）是 BPE was then used by GPT-2 [Radford+ 2019]。*

基本想法：在原始文本上 **训练** 分词器，构造一份 **为数据量身定制的词表**。它还有一个关键性质：任何内容都分得出 token。罕见序列不会变成 UNK，而是被拆成更小的单元。也就是：常见序列 → 一个 token；罕见序列 → 多个 token。

算法在概念上很简单。假设语料是一个很长的序列：

1. 得到字节序列，**每个字节一开始就是一个 token**（0–255）；
2. 反复找到 **出现次数最多的相邻 token 对**，把它们合并成一个新 token，加入词表；
3. 用新 token 替换序列里所有该相邻对，再继续。

Percy 用示例字符串 **`"the cat in the hat"`**，在可执行讲义里跑 `train_bpe(string, num_merges=3)`。

![用 “the cat in the hat” 训练 BPE，合并次数 num_merges=3](../slides/01/01-01-13-20.webp)

*`[1:13:20]` 小节标题 Training the tokenizer。高亮行：`string = "the cat in the hat"`。下一行（当时未高亮）是 `params = train_bpe(string, num_merges=3)`。检查器同步显示这个字符串。*

逐步过程以屏幕上的检查变量为准：

- 先把字符串变成字节序列。屏幕上最初的 `indices` 是：`116 104 101 32 99 97 116 32 105 110 32 116 104 101 32 104 97 116`（也就是 `"the cat in the hat"` 的 UTF-8 字节）。
- 统计相邻对：**(116, 104): 2**、**(104, 101): 2**、**(101, 32): 2** 等。116, 104 就是 `'t'` 和 `'h'`。有并列时，演示代码用 `max(counts, key=counts.get)` 取其中一个（口播说取第一个）。
- 新 token 编号是 `new_index = 256 + i`。第一次合并得到 **256**，表示 `"th"`。凡是看到 116, 104，就写成 256。
- 下一轮把 256 和 101（`'e'`）合并成 **257**，也就是 `"the"`。
- 再下一轮得到 **258**。屏幕上的词表检查器显示：`256: 'th'`，`257: 'the'`，`258: 'the '`（注意 258 带了一个空格）。

![第一次合并前的字节序列与相邻对计数](../slides/01/01-01-14-10.webp)

*`[1:14:10]` 检查器里 `num_merges = 3`，并列出上述 indices 与 counts。代码中可见 `new_index = 256 + i`、`merges[pair] = new_index`。*

![三次合并后的词表：256='th'，257='the'，258='the '，压缩比为 1.5](../slides/01/01-01-15-20.webp)

*`[1:15:20]` 检查器底部明确写着 **compression_ratio = 1.5**，与口播一致。词表末尾三项就是 256 / 257 / 258 的字符串值。*

于是随着迭代，**序列在变短，词表在变大**。`[1:13:16]`–`[1:15:21]`

**如何给新文本分词？** 拿一个新字符串做 encode：概念上就是按训练时得到的 merges 顺序，把这些合并规则应用到新字符串上。演示用的新句子是 **`"the quick brown fox"`**。因为 258 已经表示 `"the "`，编码结果以 **258** 开头，后面是尚未被合并的字节。decode 回去得到原来的句子。

![用训好的 BPE 编码 “the quick brown fox”，以 token 258 开头](../slides/01/01-01-15-50.webp)

*`[1:15:50]` `tokenizer = BPETokenizer(params)`，`string = "the quick brown fox"`，`indices = tokenizer.encode(string)`。检查器显示 indices 以 **258** 开头，随后是 113, 117, 105, 99, 107, 32, 98, 114, 111, 119, 110, 32, 102, 111, 120。下方已经露出作业 1 的加速要求。*

Percy 说这部分为了赶时间讲得比较快，但这已经是一个 **完整可用的 BPE 实现**——只是 **极慢**。`[1:15:21]`–`[1:16:15]`

---

## 20. 作业 1 里要把 BPE 做快的地方

`[1:16:15]` 作业 1 会要求你把这个实现变快。当前 `encode()` **循环所有 merges**，非常慢：merges 的数量本质上是 **词表大小减 256**。你真正应该做的是：只循环 **用得上的那些 merges**，并为此建立一些索引。

此外还有一些「概念上不深、但做现代分词器时很重要」的细节：

- 检测并保留 **特殊 token**（例如 `<|endoftext|>`）；
- 真正的流程不是把整段字符串一次性拿去分词，而是先做 **pre-tokenization**：用正则把文本切成块（例如 GPT-2 分词器的正则），再对每块分别分词，这样会快得多；
- 尽量把它做快。到某个时候你会发现 **Python 不够快**，如果想用 Rust 或 C 实现，完全可以。

![作业 1 对 BPE 的四点加速与工程要求，以及 round-trip 成功](../slides/01/01-01-16-22.webp)

*`[1:16:22]` 检查器显示 `reconstructed_string = "the quick brown fox"`，与输入一致。高亮的作业要求第一条是：`encode()` currently loops over all merges. Only loop over merges that matter。其余三条（当时逐步点亮）是：Detect and preserve special tokens（例如 `<|endoftext|>`）；Use pre-tokenization（例如 GPT-2 tokenizer regex）；Try to make the implementation as fast as possible。*

---

## 21. 总结：即使将来取消分词，仍要满足的性质

`[1:17:29]` 快速总结，并回到这一单元开头的结构。屏幕还再次标明：本单元的灵感来自 **Andrej Karpathy** 的分词视频。

![分词单元的函数大纲与 Summary 四条](../slides/01/01-01-17-30.webp)

*`[1:17:30]` `tokenization()` 下列出 intro / examples / character / byte / word / bpe 六个子函数。第一条就是对 Karpathy 视频的推荐。Summary 四条（此时开始点亮）见下图。*

- 分词器在 **字符串** 和 **token / 下标** 之间转换；
- 前面的字符级、字节级、词级分词，各自都很不理想；
- **BPE 是一种有效的、数据驱动的启发式**，实践中相当好用。
- 分词目前仍是一个单独步骤；也许有一天可以从字节做端到端。

Percy 再次说：也许明年他就不用再教这个了，但今年还是得和分词打交道。即便将来取消了作为独立步骤的分词，替代方案也应当满足两条：

1. 模型（例如 Transformer）应当在序列的某种 **块 / 抽象（chunks / abstractions）** 上操作。这一点在文本以外更明显：视频或 DNA 的单个字节/基本单元信噪比很低，必须先提升到一个适合建模的抽象层。
2. 这些块应当是 **可变的**：把更多模型容量分配给更有信息量的块。不是所有字节都该被同等对待；否则会次优。任何端到端方案也应当具备这些性质。

![即使取消分词也要满足的两条：在块上操作，并且块的大小可变](../slides/01/01-01-18-12.webp)

*`[1:18:12]` Summary 四条已经全部点亮。高亮行是第 1 条：Model (e.g., Transformer) should operate on chunks (abstractions) of the sequence (text, video, DNA, etc.)。第 2 条：Chunks should be variable (allocate more model capacity to interesting chunks)。*

`[1:18:59]` 本讲结束。下一次（周三）开始 **resource accounting** 单元——他称之为「baby system」。再往后会回到架构。

---

## 22. 工程经验

1. **先本地验证正确性，再上集群看性能。** 作业被刻意设计成：大部分可以在笔记本上实现并用单元测试检查；真正的训练 run、kernel 基准，再拿到学校提供的算力（今年是 **Modal** 上的 credits，不再是去年那种 SSH 集群）上去做。不要一上来就把未经验证的代码丢到贵的 GPU 上。
2. **如果用 AI 辅助，必须带着课程的 `AGENTS.md` / 教学向提示。** 编码智能体已经强到可以「把作业都做完」，但把 PDF 直接喂给 Claude Code 学不到东西。官方提示允许问概念和代码问题，避免直接代写 Transformer。这是 2026 春季学期第一次试这个政策，有问题要给课程组反馈。
3. **小尺度上的输赢不能直接外推。** MLP 在小模型里可能只占大约 44% 的 FLOPs，到 175B 能到大约 80%；许多能力也会在临界规模才涌现。优化对象（例如死磕 attention）在另一尺度上可能不是瓶颈。
4. **能迁移的是机制和心态，不一定是建模直觉。** 对一切做 profile 和 benchmark、把硬件效率吃满、认真对待缩放——这些到大尺度仍然成立。像 SwiGLU 这类「论文自己都说解释不了」的选择，必须靠大规模实验，不要假装在笔记本上已经得到了最终答案。
5. **把效率写成准确率的一部分。** 正确理解 bitter lesson：重要的不是「算法无用」，而是 **能随规模扩展的算法**。`accuracy = efficiency × resources`。规模越大，几个百分点的效率越值钱。
6. **资源核算先于拍脑袋改架构。** 计算和参数/激活往往不在同一处，搬运（尤其是从 HBM 读出再写回）常常比算术本身更贵。屏幕上的核算例子是 `6 * 70e9 * 1e12 = 4.2e23` FLOPs（70B 参数、1T tokens）。B200 峰值是 **2.25 PFLOP/s（bf16）**、**8 TB/s** 带宽。还给出经验法则 **D ≈ 20N**（70B 大约配 ~1.4T tokens），但未计入推理成本。写 kernel 的第一原则是减少数据搬运：融合算子、tiling。
7. **推理要分开想 prefill 和 decode。** Prefill 更像训练；decode 很快变成 memory-bound。系统作业和真正做 serving 时，不要只用训练时的直觉去套推理。
8. **缩放想的是配方，不是单次 run。** 给定 FLOP 预算，先想 config：模型多大、数据多少。经典 compute-optimal 曲线很有用，但没计入推理成本；实践中常常训得比 compute-optimal 更小，以便部署。外推前最好像 Marin 那样预先登记预测，再对照真实 run。
9. **评估要多样，并提防污染。** 内部困惑度和外部能力指标不是一回事；「held-out 上 1.2 的困惑度」需要被解释，而不是被当作成绩单。尽量准备多套评估；不在公开互联网上的数据有助于避免 contamination。
10. **数据是流程，不是一个文件。** 原始数据往往是 HTML / PDF / 代码目录，要经过采集、过滤、去重、可能的合成改写，再按 pretraining / mid-training / post-training 分段使用。固定计算预算下，在坏数据上多花的时间就是从好数据上偷来的。
11. **后训练是弱监督加不稳定的 RL 系统。** PPO / GRPO 等算法难调；实现上通常要同时跑推理服务器和训练服务器，并处理 off-policy。把吞吐打满和保持 on-policy 是一对矛盾，作业 5 会让你在数学基准上把这条链路跑通。
12. **分词实现上的具体教训。**
    - 用 **字节数 / token 数** 定义压缩比，不要和「token 数 / 字节数」弄反。
    - 字符级：词表太大、罕见字符浪费槽位；字节级：词表小但压缩比为 1、序列太长；词级：语义好但词表无界，UNK 会搞乱困惑度。
    - BPE 从字节出发、合并最频繁相邻对，罕见内容自动拆细，不再需要 UNK。
    - 作业里的朴素 `encode()` 若循环全部 merges（次数约等于 `vocab_size - 256`），会极慢；只处理相关 merges，并建索引。
    - 先做 pre-tokenization 再分块编码；正确处理特殊 token；必要时用 Rust / C 重写热点。
    - 即使将来模型直接吃字节，仍然需要「可变大小的块 / 抽象」——对视频、DNA 这类低信噪比序列尤其如此。
13. **开放权重不等于可复现。** 这门课依赖 Llama、DeepSeek、Qwen、OLMo、Marin 这类开放工作才能讲下去；但即便是开放论文也常常缺数据配比等关键细节。能做的是用开放材料「三角定位」前沿做法，而不是假设可以一字不差地复制。

---

## 23. 重点回顾

- 这是 CS336 的第三次开设，哲学仍是 **from scratch**；今年会更多覆盖 **MoE、长上下文和 agents 所需的基础**。
- 只做 prompting 无法支撑基础研究；要用建造来理解，同时清醒地看到：课堂尺度不一定能代表前沿。
- 可迁移的是 **mechanics + mindset**（机制与效率心态）；建模直觉不一定跨尺度成立。
- 苦涩教训的正确读法：重要的是 **能缩放的算法**。准确率可以看成 **效率 × 资源**。
- 课程五段 = 五次作业：Basics（分词 / 架构 / 训练）→ Systems（核算 / kernel / 并行 / 推理）→ Scaling laws → Data → Alignment（弱监督与 RL）。
- 作业本地用单元测试保证正确，再上 Modal 跑训练或基准；用 AI 必须带教学向 `AGENTS.md`。
- 分词把 Unicode 字符串和整数 token 互转。字符 / 字节 / 词三种朴素方案都有硬伤；**BPE** 按数据合并高频字节对，是目前有效的启发式。
- 压缩比 = 字节数 / token 数；课堂 GPT-5（tiktoken）示例字符串是 `"Hello, 🌍! 你好!"`，**20 字节 / 8 个 token = 2.5**；词级例子压缩比为 **5.5**；玩具 BPE 用 `"the cat in the hat"` 做 **3** 次合并后，词表项 256=`'th'`、257=`'the'`、258=`'the '`，压缩比 **1.5**。屏幕上 BPE 引入 NLP 的引用是 **Sennrich+ 2015**。
- 作业 1 要你把这个能跑但极慢的 BPE 做快：相关 merges、索引、特殊 token、pre-tokenization，必要时换语言。
- 下一讲：**resource accounting**。

