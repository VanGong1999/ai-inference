# The Mascot of Post-Training（Shoggoth History）｜Post-Training Course Bonus Video 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握这支约 5 分半的附加视频全部内容——**Shoggoth（修格斯）为什么成了后训练的吉祥物**、它的**文学起源**、进入 AI 话语的**思想源头（Janus《Simulators》）**、**2022 年 12 月迷因诞生**、**2023 年 2 月被画成「训练阶段图」**、**走向主流**、**「窥见底层」的另一支 lore（glitch token / SolidGoldMagikarp）**、以及**这支 meme 的延续**和**幻灯片末尾的补充讨论**。重点已用 **加粗** 标出。
>
> 关键幻灯片截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **The Mascot of Post-Training (Shoggoth History) \| Post-training Course Bonus Video** |
| 视频 | https://www.youtube.com/watch?v=3xaaGxSjGN4 |
| 播放列表 | [The Post-Training Course (w/ Nathan Lambert's RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 21**） |
| 时长 | **约 5:42**（yt-dlp `duration` **342 s**；`ffprobe` **342.29 s**） |
| 上传日期 | **2026-08-12**（YouTube `upload_date` **20260812**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects） |
| 官方投影片 | HTML：[extras/01-shoggoths](https://rlhfbook.com/teach/extras/01-shoggoths/) · PDF：[slides.pdf](https://rlhfbook.com/teach/extras/01-shoggoths/slides.pdf)（**13** 页，960×540 pts = 16:9）；页脚标 **Bonus 1**，标题 **What's With the Shoggoths?** |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [Interconnects：Reckoning with the Shoggoth of AI](https://www.interconnects.ai/p/the-shoggoth-rlhf) |

**章节（YouTube 章节）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Origins of the shoggoth |
| 00:24 | Simulators and AI theory |
| 02:15 | Birth of the meme |
| 02:44 | Standardizing the diagram |
| 03:35 | Mainstream adoption |
| 04:11 | Glimpsing the model |
| 05:00 | Legacy of the shoggoth |

**画面切换时间线（按视频帧检测）**

| 时间 | 画面 |
| --- | --- |
| 00:00–00:09 | 标题页 *What's With the Shoggoths?* |
| 00:09–00:24 | *WTF is this anyways?*（四张课程缩略图） |
| 00:24–01:31 | *1931: A monster from Antarctica* |
| 01:31–02:15 | *September 2022: Simulators, before the meme* |
| 02:15–02:44 | *December 2022: the meme is born* |
| 02:44–03:36 | *February 2023: the meme becomes a training diagram* |
| 03:36–04:11 | *Spring 2023: the meme goes mainstream* |
| 04:11–05:00 | *"Can I please speak to the shoggoth?"* |
| 05:00–05:12 | *The shoggoth lives on* |
| 05:12–05:32 | *Thank you*；约 05:21–05:23 切到浏览器，打开 Interconnects 文章 |
| 05:32–结尾 | 快速翻过 *References*、*January 2023: Scott Alexander…*、*March 2023: masks all the way down?*，再回到 *The shoggoth lives on* 与 *"Can I please speak…"* |

**字幕说明**：本集口播依据 **YouTube 英文自动字幕（English (Original) / ASR，timedtext json3）**。yt-dlp 直下字幕遇 **HTTP 429**，改用 yt-dlp 元数据里的 timedtext 链接取得 **en-orig** 轨。ASR 会把专名听错：**@anthrupad** → *arthropod*、**Chip Huyen** → *Chip Huynh*、**RLHF** → *RLAIF*、**SolidGoldMagikarp** → *solid gold magic carp*、**LessWrong** → *less long*、**Interconnects** → *Interconnect*。专名、年份、引文 **以画面与[官方投影片](https://rlhfbook.com/teach/extras/01-shoggoths/)为准**；不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：截图优先用**官方投影片 PDF** 按 **144 dpi** 导出的 **1920×1080** 完整 16:9 页。两处例外改用**源视频 1920×1080 完整帧**（左侧幻灯片、右侧讲者摄像头小窗，上下为视频自带黑边，未裁切）：① *December 2022: the meme is born* ——PDF 导出**丢失了两只 Shoggoth 的插图**，视频帧里有；② 浏览器里的 **Interconnects 文章**——只出现在视频里。注意：PDF 共 **13** 页，但页脚分母写的是 **/11**（12/11、13/11 也如此），这是课件本身的编号。

---

## 目录

1. [开场：缩略图里的怪物是什么](#1-开场缩略图里的怪物是什么)
2. [1931：南极来的怪物——文学起源](#2-1931南极来的怪物文学起源)
3. [2022 年 9 月：Simulators——迷因之前的理论](#3-2022-年-9-月simulators迷因之前的理论)
4. [2022 年 12 月：迷因诞生](#4-2022-年-12-月迷因诞生)
5. [2023 年 2 月：迷因变成「训练阶段图」](#5-2023-年-2-月迷因变成训练阶段图)
6. [2023 年春：走向主流](#6-2023-年春走向主流)
7. [「Can I please speak to the shoggoth?」：窥见底层](#7-can-i-please-speak-to-the-shoggoth窥见底层)
8. [Shoggoth 仍在延续：后训练的吉祥物](#8-shoggoth-仍在延续后训练的吉祥物)
9. [片尾与幻灯片补充：Scott Alexander 的本体化 & masks all the way down](#9-片尾与幻灯片补充scott-alexander-的本体化--masks-all-the-way-down)
10. [工程经验](#10-工程经验)
11. [数字核对与口播勘误](#11-数字核对与口播勘误)
12. [本场关键链接速查](#12-本场关键链接速查)

---

## 1. 开场：缩略图里的怪物是什么

![标题页：What's With the Shoggoths? Course Bonus Video 1: Post-training necessary lore.](slides/01_title.webp)

Nathan 开场说，他想讲一点**后训练的「lore」（圈内传说）**，顺带钻个兔子洞：很多人问他**课程缩略图**里那些东西到底是什么意思。他说明这不算正式讲座，是一个**最多 5 分钟的小视频**——这些 **Shoggoth 生物成了后训练的迷因**，所以课程拿它们来代表整个后训练课程。

视频描述也点明主旨：Shoggoth 是后训练讨论的核心意象——**RLHF 以及之后的一切，某种程度上是在「遮盖」或「控制」模型底下那个桀骜不驯的智能**。

![WTF is this anyways?：四张课程缩略图，都出现 Shoggoth 形象](slides/02_thumbnails.webp)

幻灯片 *WTF is this anyways?* 放了四张课程缩略图：

- **Lecture 1**：一双手举着黄色笑脸面具，底下露出满是眼睛的黑色怪物——正是「面具盖住 Shoggoth」的构图。
- **Lecture 2**（*Core Optimization Methods*）：绿色、满身眼睛的怪物。
- **Lecture 9**（*What Causes Sycophancy Or Verbosity In LLMs?*）：白色章鱼状怪物。
- **Lecture 13**（*Crafting A Model's Personality*）：月夜城堡前的小路，中间站着一只小绿色 Shoggoth，路牌分别写 *Good Model* / *Bad Model*。

---

## 2. 1931：南极来的怪物——文学起源

![1931: A monster from Antarctica，Lovecraft 对 Shoggoth 的描写引文](slides/03_lovecraft_1931.webp)

屏幕标题：**1931: A monster from Antarctica**。

- Shoggoth 出自 **H.P. Lovecraft** 的 *At the Mountains of Madness*（《疯狂山脉》）：**1931 年写作，1936 年**发表于 *Astounding Stories*。
- 屏幕引文（幻灯片注明这是 Wikipedia 上常引的那段描写）：

> "It was a terrible, indescribable thing vaster than any subway train—a shapeless congeries of protoplasmic bubbles, faintly self-luminous, and with myriads of temporary eyes forming and un-forming as pustules of greenish light all over the tunnel-filling front that bore down upon us, crushing the frantic penguins and slithering over the glistening floor that it and its kind had swept so evilly free of all litter."

  大意：一个可怕、无法形容的东西，比任何地铁列车还庞大，是一团无形的原生质泡泡，微微自发光，无数临时的眼睛像绿色光疱一样在填满隧道的正面不断生成又消失，向叙述者压过来……

- 右侧配图：**Shoggoth, art by Nottsuo（Wikimedia Commons）**。
- 故事背景（屏幕 + 口播一致）：**Shoggoth 被创造、培育为生物仆役，但逐渐发展出自己的心智，并反抗了创造者。**

**为什么这点关键**：Nathan 口播说，他认为**故事里的这个背景——被造来当仆人、后来有了自己的意志并反叛——正是 Shoggoth 被用来形容 AI 的关键原因之一**。

---

## 3. 2022 年 9 月：Simulators——迷因之前的理论

![September 2022: Simulators, before the meme](slides/04_simulators_2022.webp)

屏幕标题：**September 2022: Simulators, before the meme**。

Janus 在 LessWrong 上的文章 [*Simulators*](https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators) 认为，基座 LLM 最好**不要**用早期对齐写作里的 **agent / oracle / genie** 三种框架来理解。文章主张（屏幕三点）：

1. **基座模型是其训练分布的模拟器（simulator）。**
2. **输出中出现的角色是「拟像」（simulacra）**——由模型生成，但**不等于模型本身**。
3. **输出中没有任何单一角色是「模型的身份」。**

幻灯片括号注明：*(summary by Claude, ChatGPT said it was okay)*——这是个玩笑式的来源说明。

**口播补充**（按 ASR）：
- 这篇帖子让 Shoggoth 进入 AI 话语；它认为基座语言模型**并不真是人们以为的那样**，而是在**模拟训练分布**。
- 这个说法与 **stochastic parrot（随机鹦鹉）** 惊人地相似，但**更偏「AGI 派」一些**（"a bit more AGI pilled"）。
- 语言模型实际「扮演」某个角色时，那个角色**不是模型的核心**；模型**没有强烈的固定人格**，而是有**许多张脸、许多只眼睛**，在不断变换——对应 Shoggoth 身上那些不断生灭的眼睛。

---

## 4. 2022 年 12 月：迷因诞生

![December 2022: the meme is born，左为 GPT-3 原始怪物，右为 GPT-3 + RLHF 举着笑脸面具（源视频帧）](slides/05_meme_born_dec2022.webp)

屏幕标题：**December 2022: the meme is born**。

- **ChatGPT 发布一个月后**，X 账号 **@TetraspaceWest** 画了两只 Shoggoth：
  - 左边：**基座 GPT-3** = 原始怪物（满身眼睛、触手）。
  - 右边：**GPT-3 + RLHF** = **同一只怪物，用一条触手举着一个小小的笑脸面具**。
- 幻灯片附 **meme history** 链接（Know Your Meme：*Shoggoth with smiley face artificial intelligence*）。

**口播补充**：这个迷因的意思是——ChatGPT 出来时，**GPT-3 就像 Shoggoth**：一个无法形容、形态不定、**用起来很乱**的生物；而 **RLHF 给它戴上了一个面具，让它变得友好**。

> 说明：官方 PDF 的这一页**没有渲染出两只 Shoggoth 的插图**（导出缺图），所以这里用的是**源视频完整帧**。

---

## 5. 2023 年 2 月：迷因变成「训练阶段图」

![February 2023: the meme becomes a training diagram，@anthrupad 的标注版](slides/06_training_diagram_feb2023.webp)

屏幕标题：**February 2023: the meme becomes a training diagram**。

**@anthrupad 的版本**（**2023 年 2 月 5 日**，幻灯片右侧）给每个训练阶段加了标签：

| 图中元素 | 标签 | 含义 |
| --- | --- | --- |
| **怪物本体** | **Unsupervised Learning** | **预训练（pretraining）** |
| **紫色的小人脸** | **Supervised Fine-tuning** | **监督微调（SFT / 指令微调）** |
| **棍子上的笑脸** | **RLHF（"cherry on top"）** | **RLHF，被画成「锦上添花」的最后一层** |

屏幕：「**Now it's recurring!**」（它开始反复出现了）。随后两个传播节点：

- **Helen Toner 的推文串**（**2023 年 3 月**）：用它向**政策圈**解释训练栈。
- **Chip Huyen 的 RLHF 讲解文**（**2023 年 5 月**）：把它放进了一篇广为阅读的工程参考文章。

图注：*The most-shared rendition, by @anthrupad*（传播最广的版本）。

**口播补充**：Nathan 说这张图画的作者是 X 账号 @anthrupad（ASR 听成 *arthropod*，**以屏幕为准**），原推文还在。这张图成了**后训练文献里反复出现的图像**，后来几乎成了「后训练长什么样」的**默认图示**，至今仍被大量使用——**Shoggoth 在实践层面解释了模型是怎么工作的**。

> 口播 ASR 在这里写成「**RLAIF** is just like kind of happy face」，但图中标注与幻灯片文字都是 **RLHF, "cherry on top"**，**以屏幕为准**。

---

## 6. 2023 年春：走向主流

![Spring 2023: the meme goes mainstream，右侧为 NYT 文章截图](slides/07_mainstream_spring2023.webp)

屏幕标题：**Spring 2023: the meme goes mainstream**。三条时间线：

- **2023 年 2 月**：Elon Musk 转发了一个版本——在他删除之前大约有 **7.2 万个赞**（屏幕：*roughly 72k likes before he deletes it*；视频描述给的是存档链接）。
- **2023 年 2 月**：**Bing/Sydney** 事件让「模型人格」成为全国性新闻。
- **2023 年 5 月**：Kevin Roose 在《纽约时报》专题介绍这个迷因——*"Why an Octopus-like Creature Has Come to Symbolize the State of A.I."*（Roose, 2023）。右侧是该文章截图，副标题：*The Shoggoth, a character from a science fiction story, captures the essential weirdness of the A.I. moment.*

**口播补充**：
- 在 **2023 年 Bing Sydney 风波**之后，Shoggoth 的概念获得了更多关注——当时一个 AI 模型**让一位《纽约时报》记者离开他的妻子**。
- 人们的解读是：**「Bing」是表层人格，而「Sydney」更接近底下的 Shoggoth**。
- Nathan 说这个视频相当于那篇 NYT 文章的**快速快照版**。

---

## 7. 「Can I please speak to the shoggoth?」：窥见底层

![Can I please speak to the shoggoth?，右侧为 Eliezer Yudkowsky 的推文截图](slides/08_speak_to_shoggoth.webp)

屏幕标题：**"Can I please speak to the shoggoth?"**

- 这是 lore 的**另一条分支**：**助手人格「滑落」的时刻，会被解读为「瞥见了底下的东西」**（*glimpsing what's underneath*）。
- 例子：**SolidGoldMagikarp**（**Rumbelow & Watkins**，LessWrong，**2023 年 2 月**）——一些 **glitch token（故障 token）** 会引发怪异、**脱离人格**的行为。
- 右侧推文截图：**Eliezer Yudkowsky（@ESYudkowsky）**，2023 年 3 月 6 日：
  > "As a language model trained by OpenAI, I cannot -"  
  > "SolidGoldMagikarp. Can I please speak to the shoggoth that wears you as a face?"

  （前一句模仿模型的拒答口吻，后一句把模型拟人成「戴着这张脸的 Shoggoth」。）

**口播补充**：
- **SolidGoldMagikarp** 这个 token 曾经会**让很多模型「坏掉」**：因为它**太罕见**，一旦输入，模型会立刻**跳出人格**；口播接着说这种「RLHF」式的表面会 **glitch**，再次显露出底下类似 Shoggoth 的行为。
- 这个 token 如今在 **tokenizer 文献**里很有名，也会出现在迷因里。
- Nathan 提到他在 **RewardBench** 的合作者 **Sander Land** 写过很多关于 tokenizer 的好文章，并且（他记得）用这个词做社交媒体账号——外部可查到 Sander Land 的 X 账号为 **@magikarp_tokens**。

---

## 8. Shoggoth 仍在延续：后训练的吉祥物

![The shoggoth lives on，Interconnects NeurIPS 派对的 Shoggoth 贴纸](slides/09_shoggoth_lives_on.webp)

屏幕标题：**The shoggoth lives on**。

屏幕文字：这个迷因在很多方面**比以往更强**了。它**不再那么关乎 RLHF**，而是关乎**我们对这些模型的了解有多么少**——**尤其是最新的规模化 RL（scaling RL）正在酝酿出很强的东西**。

右侧照片：**Interconnects 在 NeurIPS 派对（2025 年 12 月）发的 Shoggoth 贴纸**。

**口播补充**：
- 他们把它做成了**周边（merch）**，在**去年的 NeurIPS** 派对上发（屏幕注明 **December 2025**）。
- 它大概是后训练能拥有的、**最接近「吉祥物」的有趣形象**。
- Nathan 最早在 **2023 年 11 月**于 **Interconnects** 写过 Shoggoth，想看旧 lore 可以去读，不过「没必要」。

![Thank you 页：Read more: Reckoning with the Shoggoth of AI (Nov. 2023)](slides/10_thank_you.webp)

*Thank you* 页列出：**Read more: Reckoning with the Shoggoth of AI（Nov. 2023）**、联系邮箱、Newsletter **interconnects.ai**、**rlhfbook.com**；底部 **Built with natolambert/colloquium**。

![浏览器打开 Interconnects 文章 Reckoning with the Shoggoth of AI（源视频帧）](slides/11_interconnects_article.webp)

约 **05:21–05:23**，画面切到浏览器，打开 Interconnects 文章 **Reckoning with the Shoggoth of AI**（**Nathan Lambert，Nov 08, 2023**）。副标题：*Culture wars, open letters, new politics, developer days, and everything hidden under the smiling face of RLHF.* 文章开头回顾 **Yann LeCun 2016 年底**的「蛋糕」类比（无监督 / 监督 / 强化学习分别对应蛋糕、糖霜、樱桃），并说 **RLHF 是 Shoggoth 怪物的笑脸**。

---

## 9. 片尾与幻灯片补充：Scott Alexander 的本体化 & masks all the way down

口播到结尾（约 05:32 起）说：幻灯片里有一些**额外参考资料**，想读更多 **LessWrong** 内容可以去看，链接放在描述里。画面在最后十几秒快速翻过几页补充幻灯片——**这几页没有被逐字讲解**，下面按**屏幕内容**整理。

![References 页](slides/12_references.webp)

*References* 页列出两条正式引用：
- Lovecraft, H. *"At the Mountains of Madness."* Astounding Stories, 1936.
- Roose, K. *"Why an Octopus-like Creature Has Come to Symbolize the State of A.I.."* The New York Times, 2023.

![January 2023: Scott Alexander turns it into an ontology](slides/13_scott_alexander_jan2023.webp)

**January 2023: Scott Alexander turns it into an ontology**

- Scott Alexander 在 **Astral Codex Ten**（**2023 年 1 月 26 日**）发的 *Janus' Simulators* 一文，小节标题用了 **"The Maskless Shoggoth On The Left"** 和 **"The Masked Shoggoth On The Right"**。关于 RLHF 对模拟器做了什么，他写道：

> "If you punish it for simulating bad characters, it will start simulating good characters. Now it only ever simulates one character, the HHH Assistant."

- 由此形成的链条：**基座模型 → 模拟许多角色的模拟器 → 后训练选出一个默认角色，即 helpful, honest, harmless（HHH）助手。**
- 屏幕结论：**这是与本课程描述后训练方式最接近的一种迷因解读。**

![March 2023: masks all the way down?](slides/14_masks_all_the_way_down.webp)

**March 2023: masks all the way down?**

- **Robert_AIZI** 在 LessWrong 发文：*Why do we assume there is a "real" shoggoth behind the LLM? Why not masks all the way down?*

> "Do we actually have evidence there is a 'real identity' in the LLM, or could it just be a pile of masks?"

- 评论区也成了 lore 的一部分：
  - **RogerDearnaley**："I always assumed the shoggoth *was* masks all the way down: that's why it has all those eyes."
  - **Gwern**：**面具不会计算**——面具底下总得有什么东西在「表演」；而 **jailbreak 往往就是把一个人格换成另一个人格**。
- 迷因底下的技术问题（屏幕）：**后训练是在掩盖一个稳定的底层 agent、在潜在人格之间做选择，还是在一个没有单一自我的系统里构造一个默认人格？**

口播最后："thanks for watching. Peace."

---

## 10. 工程经验

这支视频是 lore 向的，没有公式或实验；以下是从画面与口播中能提炼的、对理解后训练有用的几点：

- **把「训练阶段图」当沟通工具**：@anthrupad 版把 **预训练 = 怪物本体、SFT = 小人脸、RLHF = 笑脸（cherry on top）** 对应起来，是向非技术受众解释训练栈的好图示；但要记得这是**隐喻**，不是架构图。
- **「表层人格 ≠ 底层模型」是有用的心智模型，但别当定论**：Scott Alexander 的版本——后训练**选出一个默认的 HHH 角色**——是与课程最贴近的解读；而 *masks all the way down* 的争论提醒我们：**是否存在一个稳定的「真实身份」仍是开放问题**。
- **人格滑落是诊断信号**：glitch token（如 SolidGoldMagikarp）、Bing/Sydney 式的异常对话，都是「助手人格失守、露出底下行为」的例子。做后训练评测时，可以用**罕见 token、越狱式提示**去探测模型人格的稳健性。
- **迷因的含义会漂移**：屏幕说现在这张图**不再那么关乎 RLHF**，而更多表达**我们对模型了解甚少**，尤其在规模化 RL 时代——引用这类图时要说清自己指的是哪层意思。

---

## 11. 数字核对与口播勘误

| 主题 | 屏幕 / 官方材料 | 口播 ASR（易错） | 笔记采用 |
| --- | --- | --- | --- |
| 时长 | yt-dlp **342 s** ≈ 5:42 | 「a 5-minute video max」 | **342 s ≈ 5:42** |
| 上传日 | **20260812** | — | **2026-08-12** |
| 播放列表序号 | 列表第 **21** 个 | — | **index 21** |
| 页数 | PDF **13** 页；页脚分母 **/11** | — | **13 页，页脚分母为 11（课件原样）** |
| Lovecraft 年份 | 屏幕：**written 1931, published 1936** | 「published in Astounding Stories, which is from the 1930s」 | **1931 写作 / 1936 发表** |
| 引文 | 「a terrible, **indescribable** thing … free of **all** litter」 | 重复「indescribable, indescribable」；「free of litter」 | **以屏幕引文为准** |
| 标注版作者 | 屏幕 **@anthrupad**（Feb 5, 2023） | 「arthropod」 | **@anthrupad** |
| 笑脸对应阶段 | 图中与文字 **RLHF, "cherry on top"** | 「then **RLAIF** is just like kind of happy face」 | **RLHF**（以屏幕为准） |
| Chip Huyen | 屏幕 **Chip Huyen** | 「Chip Huynh」 | **Chip Huyen** |
| Elon 推文 | 屏幕 **roughly 72k likes**，后删除 | 「Elon has tweeted it」 | **约 7.2 万赞**（屏幕） |
| Bing/Sydney | 屏幕 **February 2023** | 「a AI model told a New York Times reporter to leave his wife」 | **2023 年 2 月**；细节以屏幕 / NYT 链接为准 |
| NYT 迷因文章 | 屏幕 **May 2023**，Kevin Roose | 「Kevin Roose wrote a whole article」 | **2023 年 5 月** |
| Yudkowsky 推文 | 截图 **Mar 6, 2023** | 「has commented on this」 | **2023-03-06** |
| glitch token | 屏幕 **SolidGoldMagikarp**（Rumbelow & Watkins, Feb 2023） | 「solid gold magic carp」 | **SolidGoldMagikarp** |
| Tokenizer 合作者 | 口播提及，屏幕无 | 「Sander Land」 | **Sander Land**（外部 X 账号 @magikarp_tokens，仅作旁证） |
| NeurIPS 周边 | 屏幕 **December 2025** | 「We made it as our merch brand party. We threw it in NeurIPS last year」 | **2025 年 12 月** |
| Interconnects 文章 | 屏幕 **Nov. 2023**；网页 **Nov 08, 2023** | 「November of 2023 on Interconnect」 | **2023 年 11 月** |
| 课程时长 | — | 「about 10 hours of post-training content」 | **口播说法，不作核对** |
| LessWrong | — | 「more less long less long less wrong reading」 | **LessWrong** |
| 字幕来源 | YouTube **en-orig** ASR（json3） | yt-dlp 字幕 **429** | **timedtext en-orig** |

不确定、且无法从屏幕确认的片段，一律标 **「以屏幕为准」**，不编造口播内容。

---

## 12. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=3xaaGxSjGN4 |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML / PDF | https://rlhfbook.com/teach/extras/01-shoggoths/ · https://rlhfbook.com/teach/extras/01-shoggoths/slides.pdf |
| 课程 / 书 | https://rlhfbook.com/course · https://rlhfbook.com/ |
| Simulators（Janus, LessWrong） | https://www.lesswrong.com/posts/vJFdjigzmcXMhNTsx/simulators |
| 原始 Shoggoth 迷因（@TetraspaceWest） | https://twitter.com/TetraspaceWest/status/1608966939929636864 |
| 迷因历史（Know Your Meme） | https://knowyourmeme.com/memes/shoggoth-with-smiley-face-artificial-intelligence |
| @anthrupad 标注版 | https://x.com/anthrupad/status/1622349563922362368 |
| Helen Toner 推文串 | https://twitter.com/hlntnr/status/1632030583462285312 |
| Chip Huyen RLHF 讲解 | https://huyenchip.com/2023/05/02/rlhf.html |
| Musk 推文（存档） | https://web.archive.org/web/20230223004549/https://twitter.com/elonmusk/status/1628491148124884992 |
| Bing/Sydney（NYT） | https://www.nytimes.com/2023/02/16/technology/bing-chatbot-microsoft-chatgpt.html |
| NYT 迷因专题（Kevin Roose） | https://www.nytimes.com/2023/05/30/technology/shoggoth-meme-ai.html |
| SolidGoldMagikarp（LessWrong） | https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation |
| Reckoning with the Shoggoth of AI（Interconnects, 2023-11） | https://www.interconnects.ai/p/the-shoggoth-rlhf |
