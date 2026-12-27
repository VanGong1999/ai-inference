# Preference Data: The Most Opaque Part of Post-Training｜Post-Training Course, Lecture 8 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（「偏好」从何而来、为何是不完美的问题表述、偏好数据收集界面与 Likert 量表、结构化/合成偏好、 sourcing 与标注说明书、以及偏见与未审计的 Spec→数据→行为缺口）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Preference Data: The Most Opaque Part of Post-Training \| Post-Training Course, Lecture 8** |
| 视频 | https://www.youtube.com/watch?v=Y2tv5vuaxFs |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 13**） |
| 时长 | **约 35:53**（yt-dlp `duration` **2153 s**；视频流 `ffprobe` ≈ **2152.83 s**） |
| 上传日期 | **2026-07-20**（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/49*） |
| 对应书章 | **Chapters 10 & 11**（偏好的本质 / 偏好数据实践） |
| 官方投影片 | HTML：[lec8-chap10-11-preferences](https://rlhfbook.com/teach/course/lec8-chap10-11-preferences/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec8-chap10-11-preferences/slides.pdf)（**49** 页） · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec8-chap10-11-preferences.md) |
| 相关资源 | [RLHF Book](https://rlhfbook.com/) · [课程页](https://rlhfbook.com/course) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium · InstructGPT 标注说明书镜像：[PDF](https://rlhfbook.com/assets/instructgpt-instructions.pdf) |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro & context |
| 07:34 | A short history of preferences |
| 20:17 | A brief overview of preference data |
| 31:11 | Open questions in RLHF data |

说明：yt-dlp 解析的 `chapters` JSON 起止秒数与描述时间戳一致（0 / 454 / 1217 / 1871）；口播过渡略有前后几秒漂移，**以视频描述时间为准**。

**字幕说明**：YouTube **英文自动字幕 / ASR**。本回合 `yt-dlp --write-auto-sub` 遇 **HTTP 429**，TubeAlfred 额度 **0** 未用；改从 info JSON 的 `automatic_captions.en-orig` **timedtext json3** 拉取并整理。ASR 常把 **post-training**、**Nemotron**、**sycophancy**、**Kahneman–Tversky / KTO**、**Bradley-Terry**、**Von Neumann–Morgenstern**、**HelpSteer**、**InstructGPT** 等专名听糊或听错。术语、公式、页码与数字 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 8（Chapters 10–11）。不含 Lecture 7 合成数据全文，也不含 Lecture 9 过优化全文；但口播会指向它们。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/49**。PDF 元数据创建时间约 **2026-11-30**（Asia/Shanghai），晚于 2026-07 录制，可能已含后续修订。

---

## 目录

1. [开场：难以打分的能力，如何爬山？](#1-开场难以打分的能力如何爬山)
2. [本集计划与两篇「客观失配」论文](#2-本集计划与两篇客观失配论文)
3. [Part 1：偏好与效用的简史](#3-part-1偏好与效用的简史)
4. [VNM 效用定理与它在 RLHF 中为何站不住](#4-vnm-效用定理与它在-rlhf-中为何站不住)
5. [Bradley-Terry：比较如何变成标量](#5-bradley-terry比较如何变成标量)
6. [一个标量，无数特征；效用理论的崩坏](#6-一个标量无数特征效用理论的崩坏)
7. [社会选择、偏好不稳定、最优控制另一条根](#7-社会选择偏好不稳定最优控制另一条根)
8. [成本 ≠ 奖励 ≠ 偏好](#8-成本--奖励--偏好)
9. [Part 2：为何收集偏好数据——最不透明的一环](#9-part-2为何收集偏好数据最不透明的一环)
10. [五种收集界面](#10-五种收集界面)
11. [Rankings vs ratings；Likert 量表](#11-rankings-vs-ratingslikert-量表)
12. [结构化（合成）偏好与成对以外的反馈](#12-结构化合成偏好与成对以外的反馈)
13. [Sourcing、合同、标注说明书与 No Robots](#13-sourcing合同标注说明书与-no-robots)
14. [偏好评测已成独立生意](#14-偏好评测已成独立生意)
15. [Part 3：开放问题——偏见、语境与未审计缺口](#15-part-3开放问题偏见语境与未审计缺口)
16. [结论与课程位置](#16-结论与课程位置)
17. [工程经验](#17-工程经验)
18. [数字核对与口播勘误](#18-数字核对与口播勘误)
19. [本场关键链接速查](#19-本场关键链接速查)

---

## 1. 开场：难以打分的能力，如何爬山？

![Lecture 8 标题页](slides/01_title.webp)

Nathan 开场：本集深入 **人类反馈与数据侧**——**偏好（preferences）的本质** 与 **偏好数据（preference data）**。他强调：这些材料一度是 AI safety 讨论的中心（「不可解」问题、模型如何与用户交互、人类数据如何接入），今天仍然有趣且大体未解，但 **几乎没人再谈**。他鼓励把本集当指针，去挖更多一手文献。

![How do we hillclimb on capabilities we do not know how to score](slides/02_hillclimb.webp)

核心框定：**我们如何在「其实不知道怎么打分」的能力上爬山？**  
这正是现代后训练管线里 **成对比较偏好数据** 的入口——通向 **DPO**、**奖励建模** 等；大约 **2018** 前后人们试图回答的问题，催生了现代 RLHF 文献。

![Is it easier to write a good demonstration or decide between good and bad](slides/03_judge_vs_write.webp)

配套直觉：**写一条好 demonstration，还是在好/坏例子之间做选择，哪个更容易？**  
口播例子：请人写「火车在风暴中挣扎」的好诗很难；但给你一首好诗和一首坏诗，**判断哪首更好往往容易得多**。大量管线与数据设计，是为了 **把这种「评判容易、生成难」的不对称用起来**，并管理由此带来的不精确工具的代价。

![Which poem is better which model](slides/04_poem_ab.webp)

书中例子：同一 prompt「写一首关于乐观金鱼的短诗」，两首回复分别来自 **Claude 3.7 Sonnet** 与 **ChatGPT（GPT-4o）**（投影片标注 **2025 年 2 月**）。口播说他自己 **已经分不清哪首来自哪个模型**；若观众能自信指出并说明理由，欢迎在评论区讨论。要点不是「谁赢」，而是：你会得到 **一堆人的意见分布**——**如何用这种信号让模型变好？**

![When preference replaces correctness](slides/05_pref_replaces.webp)

此前各课大量讲 **指令微调、RL、RLVR、推理**：它们往往有「正确」概念（数学答案、测试通过、可验证奖励）。**偏好**是我们在 **没有唯一正确答案** 时仍能继续爬山的工具——哪首诗更好、哪段解释更清楚、哪种语气更善意……  
Alignment 社区曾想用偏好去优化「人类价值」这类复杂目标；口播补充：**无论 DPO 还是 RLHF，偏好调优对提升能力一直很有效**——看似微妙的偏好信号，仍能在社区关心的评测与能力上把模型「明显变聪明」。

---

## 2. 本集计划与两篇「客观失配」论文

![This lecture outline](slides/06_this_lecture.webp)

本集合并书中两章：

1. **偏好简史**——以及为何这是一种 **不完美的问题表述**（Chapter 10）；
2. **偏好数据**——实践中的权衡（Chapter 11）；
3. **开放问题**（部分与合成数据课共享）。

口播：Chapter 10 偏哲学与历史；Chapter 11 更落地——界面、合同、说明书、偏见。

![The History and Risks of RLHF paper](slides/07_paper_history_risks.webp)

前半程的骨干论文：***The History and Risks of Reinforcement Learning and Human Feedback***（Lambert et al., **2023**；口播亦称 *Entangled Preferences* 一脉）。它追溯 RLHF 从各领域「借」来了什么，以及 **借用时哪里断了**：

- **History**：哲学、经济学、最优控制、RL 在「偏好」一词上各说各话；
- **Risk**：悄悄把 **成本、奖励、偏好** 当成可互换物——它们其实不是；
- **Idea**：我们继承了 RL 的优化器/设定，却 **没有** 继承其收敛保证。

论文细节化了一系列 RLHF / 后训练文献里被默认的假设与臆断。

![Objective mismatch lens](slides/08_objective_mismatch.webp)

旁注：**objective mismatch（目标失配）** 视角——我们优化的是 **代理目标**，不是真正关心的目标。

- **Model-based RL**（Lambert et al., **2020**）：动力学模型按 **预测精度** 训练，不是按控制表现——更准的模型可能给出 **更差** 的策略（Nathan 称这是其 PhD 论文中心）。
- **RLHF**（Lambert & Calandra, **2023**，*Alignment Ceiling*）：奖励模型按 **偏好分类准确率** 训练，不是按下游策略质量——**同一失配，上移一层**。

口播金句：**RewardBench 式的奖励模型准确率，是代理的代理！** 要不停问：你 **真正** 在优化什么？后续几课（过优化等）会反复回到「每个代理都不完美」。

口播补 PhD 类比（model-based RL）：环境里智能体行动、经历状态转移；model-based RL 学习动力学 \(f\) 供策略做控制。常见做法是把动力学模型练得尽量准，指望策略更好——但论文核心论点是：**对下游控制最好的动力学模型，未必是预测最准的那个。** 映射到 RLHF：**对下游策略最好的奖励模型，未必是在偏好分类训练集上最准的那个。**

---

## 3. Part 1：偏好与效用的简史

![Part 1 section break](slides/09_part1.webp)

![Many fields converged into RLHF](slides/10_fields_converged.webp)

口播把谱系粗分为三支（与论文图一致）：**控制论 / 电气工程数学**、**核心 CS / AI / 深度学习**、**经济学与决策论**；哲学支最古老，也解释了语言模型讨论为何常带哲学腔。细节引用见 *History and Risks* 论文各时间窗文献。

![Utility from logic to a number](slides/11_utility_logic.webp)

要把 RLHF 做成「可优化的一个数」，思想史上有一条「**人类欲求能否压成单一度量**」的线：

- **Port-Royal Logic（1662，Arnauld 等）**：决策质量 = 按概率加权的结果——听起来像期望值，却是较早把它接到 **决策质量** 上；
- **Bentham 的快乐演算（19 世纪初）**：人生一切都放在 **同一把复杂但共通的秤** 上称；
- **Ramsey, *Truth and Probability*（1931）**：开始把 **偏好与信念** 一起量化，作为个体做概率决策的方式。

投影片引用 Port-Royal 名句大意：要判断该做什么以获益避害，不但要看善恶本身，还要看它发生或不发生的 **概率**。

---

## 4. VNM 效用定理与它在 RLHF 中为何站不住

![Von Neumann-Morgenstern utility theorem](slides/12_vnm.webp)

**Von Neumann–Morgenstern（1947）效用定理**：若偏好满足若干公理（**完备、传递、连续、独立** 等），则可表示为单一 **效用函数**，理性选择 = 最大化 **期望效用**。  
这是 RLHF **用标量奖励去拟合偏好** 时最常倚赖的正当性来源；入门 AI 课里「智能体最大化期望效用」的说法，背后往往就是这套哲学 / 行为经济学文献。

但投影片与口播一致强调：在 RLHF 里，这些 **if 几乎都不成立**：

- 标注期间与之后，偏好会 **漂移**；
- 依赖 **语境与框架（framing）**；
- 高复杂度下可能 **不传递**；
- 本来是 **多维** 的，却被压成一个数。

**可处理性来自这种压缩；大量 RLHF / 后训练权衡，也来自这种压缩。**

口播：在极窄场景里公理或许近似成立，但真实标注室里偏好随看到的数据变、随任务语境变，而且高度多维——**VNM 式还原让优化变得可行，却也是无数权衡的源头**；只要你还想建模「人类如何取舍」，这个张力就不会消失。

---

## 5. Bradley-Terry：比较如何变成标量

![Bradley-Terry comparisons to scores](slides/13_bradley_terry.webp)

紧随其后的统计工具：**Bradley-Terry（1952）**——把 **比较** 变成 **分数**，成为奖励建模的骨干（见 Chapter 5 / Lecture 2）：

\[
P(y_w \succ y_l \mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big)=\frac{e^{r(x,y_w)}}{e^{r(x,y_w)}+e^{r(x,y_l)}}
\]

输入成对人类比较，输出标量奖励——**这就是 RLHF 需要偏好数据的原因，也是不完美性渗入的地方。**

---

## 6. 一个标量，无数特征；效用理论的崩坏

![One scalar preference many features](slides/14_one_scalar.webp)

奖励模型把下列一切压进 **一个数**：

- helpfulness / honesty / harmlessness、语气、格式、长度、品味……
- 标注者的心理、文化、以及他们用的 **界面**；
- 比较题的 **措辞框架** 把人往哪边推。

然后我们 **对着这个数猛优化**——不可能完美，永远有权衡。口播：开放式回复里，「触动标注者选 A 不选 B」的路径几乎是 **无穷的**。

![Where utility theory breaks down](slides/15_utility_breaks.webp)

效用一经形式化，社会选择与经济学就找到极限：

- **Arrow 不可能定理（1950）**：没有投票规则能在满足若干基本公平准则的同时，把个体偏好聚合成集体偏好；
- **Sen（1973）**：选择 ≠ 偏好；显示偏好理论过薄；
- **Hirschman（1984）**：人有 **对偏好的偏好**——偏好可能根本不可测。

这些不是「边角料」，而是 **把偏好当标量优化** 时埋下的结构性裂缝。

---

## 7. 社会选择、偏好不稳定、最优控制另一条根

![Social choice for AI alignment](slides/16_social_choice.webp)

若聚合偏好才是难点，**社会选择理论** 正是研究它的领域，也是 alignment 的自然透镜。Nathan 参与的 2024 立场论文：*Social Choice Should Guide AI Alignment in Dealing with Diverse Human Feedback*（Conitzer et al.）。谁的偏好算数？如何合并互相冲突的标注者？……  
口播：若不是 **RLVR** 等路线后来抢了风头，这类问题本可能更靠近「偏好如何进入模型」的前沿；现在仍有人做，但相对安静。

![Preferences are not stable](slides/17_prefs_unstable.webp)

心理学与行为经济学：

- 偏好会 **漂移**——随时间、情绪、经验变（Pettigrew 等）；
- 选择被情境与框架塑造，不只是内心固定排序（Gilbert 等）。

这对「**收集一个标签，之后反复拿来训**」的工业习惯是结构性麻烦。投影片配 **前景理论** 价值函数示意：同一结果因参照点不同而被估值不同。

![Optimal control and RL root](slides/18_optimal_control.webp)

并行的另一条根：**最优控制与 RL** 把「优化一个奖励」的机器做成熟：

- **Bellman（1957）**：MDP 与动态规划 → 最优控制起源；
- **Sutton（1988）**：时序差分，做信用分配；
- **Watkins（1992）**：Q-learning；
- **DQN（2013）**、**AlphaGo / AlphaZero（2017）**：「RL 管用」。

关键提醒：这些保证假设的是 **单一、闭式奖励**！围棋比分不是「学出来的人类品味代理」。

---

## 8. 成本 ≠ 奖励 ≠ 偏好

![Costs rewards preferences ontology](slides/19_costs_rewards_1.webp)

三者 **本体论上不同**，现代后训练却常把它们当可互换（*History and Risks*）：

- **Costs（成本）**：来自控制——物理、可测、给定，常有清晰最优/边界；
- **Rewards（奖励）**：来自心理学与 RL 便利——要最大化的标量信号；
- **Preferences（偏好）**：人际的、关系性的、不稳定的——**根本不像显然是一个标量**。

把偏好 **降维成奖励**，让优化格式变得可处理，却也是 RLHF / 偏好数据里许多「无解偏见」的根因。

![Costs rewards preferences and inherited optimizers](slides/20_costs_rewards_2.webp)

Deep RL 理论住在 **固定闭式奖励** 的 MDP 里（游戏、控制）。学出来的奖励模型是 **移动、嘈杂的代理**，不是 ground-truth。**Inverse RL**（从行为学奖励）概念上很近，却在 RLHF 实践里出奇地缺席（Ng & Russell 等）。结果：**继承了 RL 的优化器，却没继承保证。**

![On what reward is Singh quote](slides/21_on_reward.webp)

投影片长引 **Singh et al., 2009**（*Where do rewards come from*）：RL 中的奖励对应生物里与生殖成功相关的 **初级奖励**；价值函数又创造 **条件/次级奖励**——价值函数的局部梯度给出「激励动机」方向。口播：这些系统在哲学上极丰富，我们却经常用很窄的经验主义方式对待它们——混乱本身说明问题还没被想清楚。

---

## 9. Part 2：为何收集偏好数据——最不透明的一环

![Part 2 section break](slides/22_part2.webp)

口播（约 **20:17**）：换挡到偏好数据实践速览——大量视觉材料：界面长什么样、数据在产业里如何被收集，以及对「买数据 / 写说明书」的反思。

![Why collect preference data](slides/23_why_collect.webp)

出发点：**评判远比生成容易**——人类（与模型）往往在还写不出更好答案之前，就能可靠地说两答哪个更好；有时模型根本生成不出好答案，却仍能抓住「哪边更好」的线索。

但把这类数据 **收集并处理好**，是现代后训练管线里 **最不透明** 的部分。很少有开源模型连同 **完整收集方法论** 一起公开人类偏好数据——Nathan 点名较好的例子是 NVIDIA **HelpSteer** 系列（支撑开源 **Nemotron** 模型；Wang et al. 2024/2024/2025）。口播：这么核心的技术在 2023–2024 只留下少量「真公开」实例，说明文献的一部分被甩在后面——这也是他写书的动机之一。当 RLHF 还是「最后一步」时，大规模评判尤其关键；今天人类偏好数据仍被用来理解与改进模型，但 **透明收集、公开说明书、公开数据、并展示它如何改进模型** 的完整故事仍然稀缺。

---

## 10. 五种收集界面

每一种界面都会 **塑造** 它所捕获的偏好。

![Interface 1 Anthropic research](slides/25_iface_anthropic.webp)

**Interface 1：研究向收集（Anthropic 早期 Claude）**  
Bai et al., 2022：审阅完整对话再打分；底部是 **Likert** 式在 A/B 间选强度；还可提交元数据供后续过滤（用不用另说）。

![Interface 2 ChatGPT AB test](slides/26_iface_chatgpt.webp)

**Interface 2：生产里的 A/B（ChatGPT 用户数据）**  
两个很接近的 completion 并排——提醒偏好数据 **噪声大、很难「恰好正确」**。口播：用户侧 A/B 常作 **评测**；但也提到 OpenAI 关于 **sycophancy（谄媚）** 的博文——他们用用户选择训奖励模型，过优化后出现谄媚行为（细节以屏幕/公开博文为准）。

![Interface 3 Chatbot Arena](slides/27_iface_arena.webp)

**Interface 3：允许平局的成对比较（早期 Chatbot Arena）**  
Chiang et al., 2024：成对比较 + tie / both bad 等选项。口播：几乎每种排列组合都有人试过。

![Interface 4 single bit upvote](slides/28_iface_upvote.webp)

**Interface 4：单个比特（Ai2 demo；许多产品同款）**  
上/下投票——最小方向信号；如今几乎每个聊天产品都有，常同时进评测与训练。

![Interface 5 pick from many images](slides/29_iface_images.webp)

**Interface 5：多选一（图像模型默认）**  
网格里点选喜欢的图——文本外的偏好数据。口播：图像对用户极直觉，选完可立刻回流训练（奖励模型 / 某种梯度或 steering 对齐；图像后训练细节与文本不完全一样）。

---

## 11. Rankings vs ratings；Likert 量表

![Rankings vs ratings](slides/30_rankings_ratings.webp)

- **Ratings（评分）**：对 **单条** completion 孤立打分（如 1–5）。适合当 **元数据**。
- **Rankings（排序/比较）**：相对比较，常挂在 Likert 上——早期 Claude 用 **8 点**（Bai et al., 2022）；UltraFeedback 等把高分 vs 低分 completion 配对（Cui et al., 2023）。

实践里几乎所有人最终都在 **成对 ranking** 上训练，并 **二值化成 chosen/rejected** 喂给 **Bradley-Terry 损失**（Lecture 2 / Ch.5），评分留在旁边。

![What is a Likert scale](slides/31_likert.webp)

**Likert 量表**：把偏好记成 **有序、分等级** 的判断——不只谁赢，还有 **赢多少**；对称刻度，可选中性中间档。得名自心理学家 **Rensis Likert（1932）**——「非常同意…非常不同意」调查工具，被挪用到成对偏好。

- **5 点带平局**（LMArena 风格）：可说「差不多」；
- **8 点无平局**（早期 Claude）：**强迫选边**。

点数多少、允不允许平局，都是会 **改变数据分布** 的设计选择。口播：历史上很常见；有时直接进训练，但「强度档」并未普遍成为训练主格式——你在文献里看到的许多分数，常是这类收集流程的下游产物。

---

## 12. 结构化（合成）偏好与成对以外的反馈

![Structured synthetic preference data](slides/32_structured_synth.webp)

在有结构的领域，可以 **自动** 构造偏好对：

- **数学**：正确解 ≻ 错误解；
- **指令遵循（IFEval 风格）**：同一 prompt 采样两次——带约束 vs 不带约束——用代码检查谁遵守约束，标签几乎免费。

窄域里，结构化对有时能打赢「纯质量评判」的偏好（Nathan 引用 Tülu 等经验，以屏幕/论文为准）。这是简单的 **合成偏好数据**（Chapter 12 / Lecture 7）。例：*"Describe the ocean. **Respond in all lowercase.**"* ——全小写的 ≻ 大小写正常的。口播提醒：约束太狠时，内容质量可能被扭曲，但「用简单程序检查构造比较」仍是极有用的启发式。

![Beyond pairwise preferences](slides/33_beyond_pairwise.webp)

成对比较是 **惯例不是定律**。替代信号：

- **方向 / 单比特**（赞/踩）→ **KTO（Kahneman–Tversky Optimization）**（Ethayarajh et al., 2024）；口播称工业界反馈曾相当正面，但公开讨论偏安静；
- **词级 / 细粒度**反馈（Wu et al.）：标具体 token 或片段好坏；
- **自然语言**反馈：写 critique 而非只标谁赢（Chen et al.）。

更丰富，也更难收集；口播类比 **过程奖励模型（PRM）**——动机很好，却常因难扩展、规模化收益不清而淡出主流实践。

---

## 13. Sourcing、合同、标注说明书与 No Robots

![Sourcing and contracts timeline](slides/34_sourcing.webp)

投影片示意一份约 **\$500K** 量级的多人批人类数据合同：前期目标与方法在收窄，**前几批大量作废**；更大合同差异极大。口播经验：

- 供应商供给有限，偏爱大预算与知名品牌；
- 关系驱动；合同常 **限制公开释放**；
- 你需要 **已经很成熟的后训练配方** 才能接得住人类偏好数据——否则「买了数据什么都没发生」很常见；
- **警告：内部方法学与组织能力没建立前，别贸然杀进买数据。** 预算随 environments / agent 变大后只会更复杂。

口播时间线直觉：合同早期只拿到少量数据，随你与供应商对「什么叫好标签」对齐，再逐步放量；理想情况是第 2–3 周就能用新数据看到模型改进，形成闭环。Nathan 说自己大量工作其实靠合成数据——正因人类数据这条线 **组织成本极高**；有一阵社区觉得数据很贵，许多人浅试一次失败就再也不碰。

![Labeler instructions InstructGPT](slides/35_labeler_instructions.webp)

合同签完，甲乙双方要对齐 **极详细的任务说明书**——实验室外几乎看不到。早期少有的公开例子：OpenAI 发布的完整 **InstructGPT** 标注说明书（2022），后被删；Nathan **找回并镜像**在 rlhfbook.com（口播半开玩笑：若 OpenAI 来找他，那也挺好）。内容围绕 **helpful / truthful / harmless** 等如何排序——**真正塑造标签的是这份 spec**，不是口头「对齐人类」。

![No Robots dataset](slides/36_no_robots.webp)

Hugging Face **H4** 团队也曾像实验室一样向供应商采购：

- **No Robots**：约 **10K** 专家人类写的 demonstrations，分布对齐 InstructGPT，**付钱后公开释放**（委托数据里很少见）——[HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots)；
- 同属 **Zephyr** 与 **Open LLM Leaderboard** 那一时期/团队。

口播补充：他们也曾想买偏好数据，但 **on-policy** 约束（偏好最好来自自家模型族）让小团队很难做；SFT 数据没有这层约束，所以 No Robots 这类示范数据更容易落地公开。

---

## 14. 偏好评测已成独立生意

![Arena preference evals business](slides/37_arena_business.webp)

投影片（引用 Arena 2026 材料）：原 Chatbot Arena / LMArena 一脉的 **Arena**，在推出企业 A/B 测试产品后约 **8 个月内** 达到约 **\$100M 年化经常性收入 run-rate**。口播：偏好比较工具对产业仍极重要——尽管有人批评用户身份不清等，它仍在提供强信号。

---

## 15. Part 3：开放问题——偏见、语境与未审计缺口

![Part 3 section break](slides/38_part3.webp)

口播（约 **31:11**）：列出他认为有趣、也说明「RLHF 为何像不可解问题」的开放题——若能讲好故事，这是很好的学术 PhD 土壤。

![Bias what to watch for](slides/39_bias.webp)

细微、系统性偏见会从数据直通模型：

- **Prefix bias**：开头过度驱动标签（Kumar et al., 2025）；口播现场想找图未果，仍解释为 completion **开头** 对标签影响过大；
- **Sycophancy**：迎合用户胜过正确（Sharma et al., 2023）；
- **Verbosity**：更长常被评更高（Singhal et al., 2023）；
- **Formatting**：列表、加粗看起来「更好」（Zhang et al., 2025/ACL）；
- **Flattery / fluff**：装饰性语言抬分（Bharadwaj et al.）。

检测与控制这些偏见，是高质量偏好数据的核心——也正是 Lecture 9 **过优化** 会放大进模型行为的东西。

口播串讲：冗长偏见尤其「出名」——不知为何，RLHF 与相关流程里人们常常更偏向更长回复；格式与吹捧则让模型学会「看起来好」而不是「真的好」。这些不是边角清洁问题，而是优化回路会主动放大的方向。

![Higher-level complexities](slides/40_higher_complexities.webp)

更高一层：

- **收集语境**：职场标注能否迁移到终端用户？有偿 vs 志愿？标注者跟说明书走，还是跟自己的价值观走？
- **反馈类型**：二元对是否真捕获我们想要的偏好？何种结构更贴近人真实比较方式？
- **人群与人口统计**：谁在标？分歧是 **噪声还是信号**？
- **这些偏好是否真的表达进模型了？**

![The unaudited gap Spec to data to behavior](slides/41_unaudited_gap.webp)

**未审计缺口：Spec → 数据 → 行为。**  
RLHF 的 **动机**（对齐人类偏好）已与 **实践**（让模型有效）漂移。工业 RLHF 封闭，我们难以核查训练出的模型是否真反映给标注者的 spec。OpenAI **Model Spec** 等文档写了意图行为，但 **数据→行为** 链条大体未审计。口播联系自己对 **公开写 model spec、跟踪是否拟合/退化、数据—意图—产物全透明** 的长期兴趣（character training 方向）。许多问题已在合成数据课（Ch.12 / Lec.7）出现过：人机反馈配比、on-policy 偏好数据等。

![The nature of preferences lasting problem](slides/42_lasting_problem.webp)

收束：**偏好的本质是 RLHF  lasting 的问题**——最少尘埃落定、最「人」的一块。多读、追一手文献；也是很好的学术问题。口播：收集偏好、训奖励模型、嵌进复杂管线——基础问题仍堆成山，文献却相对不拥挤、动机清楚。

---

## 16. 结论与课程位置

![The course so far](slides/43_course_so_far.webp)

课程至此：Lec.0–7 已过；**今天 = Lec.8（Ch.10–11）**；**下一课 = Lec.9 过优化与 RLHF 的坏名声（Ch.14, App.B）**，再往后是正则、工具使用、评测、人设等。口播：过优化来自数据/模型不完美；正则是理解与修复的工具——他已在准备相关讲稿。

![Thank you](slides/44_thank_you.webp)

欢迎提问；联系方式见投影片（nathan@natolambert.com、Interconnects、**rlhfbook.com**）。问题可进后续 Q&A 视频。

---

## 17. 工程经验

1. **先问「有没有正确答案」**：有 → 优先可验证奖励 / 结构化偏好；没有 → 才认真上人类/AI 偏好，并接受噪声与多目标冲突。
2. **把 objective mismatch 写进设计评审**：RewardBench 分数 ↑ 不等于策略 ↑；最终要以 **下游行为/评测** 验收奖励模型。
3. **记住 VNM 公理在标注室里会碎**：漂移、框架、多维口味——合同与说明书要显式处理，而不是假设「理性标量偏好」。
4. **界面即数据生成器**：允许平局 vs 强迫选边、5 点 vs 8 点、赞踩 vs 成对——会系统性改变分布；换界面等于换数据集。
5. **训练主路径仍是 binarized pairwise + BT/DPO 族**；评分、Likert 强度多半当过滤/分析元数据，别默认「档位可直接当回归标签」。
6. **能结构化就结构化**：数学对错、指令约束用代码检查——便宜、可复现；注意约束过狠扭曲内容质量。
7. **KTO / 词级 / NL 反馈**：动机强，扩展与收益要自己用规模说话；别只因论文酷就替换主链路。
8. **没成熟后训练配方就别大规模买人类偏好**：前期批次会废、需要周级反馈回路；买了「什么都没发生」很常见。
9. **说明书（labeler instructions）是一等公民产物**：比口头「HHH」重要；尽量版本化、抽检、与 Model Spec 对齐。
10. **On-policy 偏好难**：偏好最好来自你要改进的模型族；小团队可先公开/采购 SFT 示范（如 No Robots），偏好用合成或自生成补。
11. **主动监控五大偏见**：prefix、谄媚、冗长、格式、吹捧——它们就是过优化的燃料（接 Lecture 9）。
12. **审计 Spec→数据→行为**：哪怕做不到全开源，也要内部能抽样核对「标注者看到的规则」vs「模型实际行为」。

---

## 18. 数字核对与口播勘误

| 主题 | 口播 / ASR | 以屏幕 / 官方材料为准 |
| --- | --- | --- |
| 课程主题 | ASR 偶发糊词 | **preferences / preference data / post-training** |
| 章节时间 | 口播过渡 ±数秒 | 视频描述：**07:34** 历史；**20:17** 偏好数据；**31:11** 开放问题 |
| 诗例模型 | “ChatGPT 4 with GPT-4o” | 投影片：**Claude 3.7 Sonnet** 与 **ChatGPT with GPT-4o**（**Feb 2025**） |
| Nemotron / HelpSteer | ASR “Nematron” | **Nemotron**；**HelpSteer** 数据集系列 |
| KTO | ASR “Condorcet Tversky” 等 | **Kahneman–Tversky Optimization（KTO）** |
| Sycophancy | ASR “second fancy” | **sycophancy（谄媚）** |
| VNM / Bradley-Terry | 专名易糊 | **Von Neumann–Morgenstern**；**Bradley-Terry（1952）** |
| InstructGPT 说明书 | 口播不确定偏偏好还是 completion | 镜像 PDF 标题为 InstructGPT **Final labeling instructions**；以 PDF 正文为准 |
| No Robots 规模 | — | 投影片 / 口播：**10K** expert demonstrations |
| 合同示意金额 | — | 投影片：**~$500K** 量级示例（非普适报价） |
| Arena 营收 | — | 投影片：**~$100M** ARR run-rate，企业 A/B 上线后约 **8 个月**（Arena 2026 材料） |
| 页数 | — | 官方 PDF **49** 页（*Lambert n/49*） |
| 时长 | — | **2153 s ≈ 35:53** |
| 上传日 | — | **2026-07-20** |
| PDF 修订日 | — | 元数据约 **2026-11-30**（Asia/Shanghai） |

不确定、且无法从画面核对的数字或从句，一律标 **「以屏幕为准」**，不臆造口播内容。

---

## 19. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=Y2tv5vuaxFs |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML | https://rlhfbook.com/teach/course/lec8-chap10-11-preferences/ |
| 本集投影片 PDF | https://rlhfbook.com/teach/course/lec8-chap10-11-preferences/slides.pdf |
| Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec8-chap10-11-preferences.md |
| 课程总页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 代码 | https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| History & Risks of RLHF | https://arxiv.org/abs/2310.13595 |
| Objective Mismatch (MBRL) | https://arxiv.org/abs/2002.04523 |
| Alignment Ceiling | https://arxiv.org/abs/2311.00168 |
| InstructGPT 标注说明书镜像 | https://rlhfbook.com/assets/instructgpt-instructions.pdf |
| No Robots | https://huggingface.co/datasets/HuggingFaceH4/no_robots |
| Colloquium | https://github.com/natolambert/colloquium |

---

*本笔记仅覆盖 Lecture 8 这一集。字幕为 YouTube 英文 ASR（timedtext）；公式与专名以官方投影片为准。*
