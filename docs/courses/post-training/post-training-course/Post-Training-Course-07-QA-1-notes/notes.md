# Q&A 1：Teacher Models、PPO 实现问题等（Post-Training Course Q&A 1）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Q&A 的全部内容——**课程前置要求**、**合成 SFT 数据的 teacher model 选择与领域配比**、**reward model 评测与 token 级 / 序列级粒度**、**PPO 中的 GAE、概率比 ρ 的张量形状、`torch.max` 与裁剪**、**数据标注公司的转向**。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Q&A 1: Teacher Models, PPO Implementation Questions & More \| Post-Training Course** |
| 视频 | https://www.youtube.com/watch?v=x-MqKBzoxkI |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集约 index 7） |
| 时长 | **约 15:22**（本地 `ffprobe` **921.481 s**） |
| 上传/发布 | YouTube 元数据 `upload_date` **2026-06-15**；口播称录制时是 **2026 年 5 月** |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；课程站点 [rlhfbook.com/course](https://rlhfbook.com/course)） |
| 覆盖范围 | 前 **四** 讲（Lecture 1–4）读者问题的集中答疑 |
| 官方投影片 | [rlhfbook.com/teach/course/qa-01](https://rlhfbook.com/teach/course/qa-01/) · PDF：[qa-01/slides.pdf](https://rlhfbook.com/teach/course/qa-01/slides.pdf)（**28** 页） |
| 课程/书 | [rlhfbook.com](https://rlhfbook.com) · [Course](https://rlhfbook.com/course) · [Code](https://rlhfbook.com/code) |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro. |
| 00:34 | Course orientation. |
| 02:02 | Data & instruction tuning. |
| 05:03 | Reward models & reward design. |
| 07:56 | RL math & notation. |
| 12:38 | PPO implementation & debugging. |

（YouTube 章节里**没有**单列「Human feedback operations」，但官方课件有这张粉色分隔页（23/28），对应 13:11 前后的最后一个问题。）

**字幕说明**：使用 `yt-dlp` 下载的 YouTube **英文原始自动字幕**（`en-orig`，ASR）。同一视频的 `en` 轨其实是从俄语 ASR 回译成英文的机翻，误译很多，**未采用**。ASR 会把专名听错，如 QwQ、Olmo、Mercor、DAPO、GSPO。术语、公式、页脚页码 **以课堂画面与官方投影片为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：录屏是「左侧幻灯片 + 右侧讲者摄像头」的布局，幻灯片区域约占画面左侧 73%，四周有黑边。这些黑边是录屏原本的样子，截图保留完整 **1920×1080** 帧，没有裁切。少数在录屏里一闪而过、没截到干净画面的分隔页和问题页（Course orientation、Data & instruction tuning、RL math & notation、「What is the shape of ρ?」问题页、PPO implementation & debugging、Human feedback operations、Thanks）改用**官方 Colloquium PDF 的对应页**，等比缩放到 **1920×1080**，没有裁边。录屏里的标题页写的是 **「Q&A 1: RLHF course student questions」**，而官方 PDF 标题页写的是 **「Post-training course: Q&A 1」**。

---

## 目录

1. [开场：第一场 Q&A 的定位](#1-开场第一场-qa-的定位)
2. [课程定位：学这门课需要什么前置知识](#2-课程定位学这门课需要什么前置知识)
3. [数据与指令微调：合成 SFT 数据用一个 teacher 还是多个](#3-数据与指令微调合成-sft-数据用一个-teacher-还是多个)
4. [Teacher 分布要不要匹配 base model](#4-teacher-分布要不要匹配-base-model)
5. [SFT 混合数据里领域平衡有多重要](#5-sft-混合数据里领域平衡有多重要)
6. [Reward models：有没有跨类型的统一 benchmark](#6-reward-models有没有跨类型的统一-benchmark)
7. [为什么选 token 级奖励而不是序列级奖励](#7-为什么选-token-级奖励而不是序列级奖励)
8. [RL 数学：GAE 是 PPO 计算 advantage 的唯一方法吗](#8-rl-数学gae-是-ppo-计算-advantage-的唯一方法吗)
9. [RL 数学：ρ 的形状是什么](#9-rl-数学ρ-的形状是什么)
10. [PPO 实现：为什么 policy 和 value loss 都用 torch.max](#10-ppo-实现为什么-policy-和-value-loss-都用-torchmax)
11. [Human feedback operations：合成数据变简单后，标注公司如何保持价值](#11-human-feedback-operations合成数据变简单后标注公司如何保持价值)
12. [收尾与后续课程](#12-收尾与后续课程)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)
15. [本场关键链接速查](#15-本场关键链接速查)

---

## 1. 开场：第一场 Q&A 的定位

![标题页（录屏）：Q&A 1: RLHF course student questions，Lambert 1/28](slides/01_title.webp)

Nathan 开场说这是一个**更短、更随意**的视频，不像正课那样完整。他一直鼓励大家**提问**：要么补上他讲漏的重要话题，要么让课程在分批发布期间**更有互动感**。

- 录制时间：**2026 年 5 月**；视频预计 **6 月初**发布；整门课预计再过 **一两个月**完成。
- 感谢在前四个视频下留言提问的人，并说「小众的技术内容能找到它应得的受众」是件好事。
- 课件副标题：*Question-first templates from the issue tracker, Discord, and YouTube comments*。也就是说，每个问题都以**原话或接近原话**的形式放在幻灯片上，**右下角**标注来源（YouTube 用户名 + 出自哪一讲，或 GitHub issue 编号）。

---

## 2. 课程定位：学这门课需要什么前置知识

![分隔页：Course orientation（Lambert 2/28，官方 PDF）](slides/02_course_orientation.webp)

![问题页：What prerequisites should a learner cover before this course?（Lambert 3/28）](slides/03_prereq_q.webp)

![答案页：面向早期 AI 博士 / 硕士生，及推荐的相关课程（Lambert 4/28）](slides/04_prereq_a.webp)

**问题**（来源：YouTube 用户 @subhu2005，出自 Lecture 1）：*What prerequisites should a learner cover before this course?*（学这门课之前应该先掌握哪些前置知识？）

**口播要点**：

- Nathan 说这个问题在 RLHF Book 的语境里**一直比较难回答**。他现在更愿意叫它「**RLHF 与 post-training 之书**」，因为内容已经扩展成一本讲 post-training 的书，只是书名还以 RLHF 命名。
- 他的看法是：**有了 AI agents，这些内容都学得会**，但如果**数学成熟度**不够，会比较吃力。这里的数学成熟度大致是**线性代数**，再加上**上过基础深度学习课程、亲手实现过一些模型**。
- 他推荐 **Sebastian Raschka** 的《*Build a Reasoning Model (From Scratch)*》作为补充：这本书偏动手实现，正好补足本书**偏概念**的一面。
- 写作动机：这本书就是他**从 RL 背景转入 NLP** 时希望能读到的书，所以面向**研究生阶段或刚入行**、做机器学习与模型训练的人。

**幻灯片要点（以屏幕为准）**：

- 课程大致面向 **early AI PhD/MS students**（早期 AI 博士 / 硕士生）。
- 传统课程路径：
  - **Basics of language modeling / NLP**（语言建模 / NLP 基础）
  - **Basic ML**（基础机器学习，例如 AI 导论、ML 导论）
- **With AI agents, all the material is very accessible.** 他鼓励大家**顺着兴趣深挖、跳过视频、打乱顺序、追自己觉得兴奋的内容**。
- 相关课程：**David Silver’s RL Course (2015)**、**UC Berkeley Deep RL (2023)**、**Sutton & Barto RL Book**。口播补充：这些都是他自己看过的资料；如果觉得本课的 RL 部分讲得太快，可以到 RLHF Book 网站点进去看。原因是**这不是一门基础课**，否则篇幅会失控，因为覆盖的主题太多。

---

## 3. 数据与指令微调：合成 SFT 数据用一个 teacher 还是多个

![分隔页：Data & instruction tuning（Lambert 5/28，官方 PDF）](slides/05_data_section.webp)

![问题页：For synthetic SFT data, is one teacher model better than many?（Lambert 6/28）](slides/06_teacher_q.webp)

![答案页：OpenThoughts3 用 QwQ-32B teacher、1.2M 样本等（Lambert 7/28）](slides/07_teacher_a.webp)

**问题**（来源：YouTube 用户 @mufeezamjad790，出自 Lecture 2）：*For synthetic SFT data, is one teacher model better than many?*（做合成 SFT 数据时，用一个 teacher model 比用多个更好吗？）

Nathan 说这是**最有意思的问题之一**，出自 instruction tuning 那一讲，而且很微妙：直觉上，**最新的现成模型**（最新的 Claude、最新的 GPT）应该是做 post-training 最好的 teacher，但**研究一再发现并非如此**。

**原因分两层**：

1. 闭源模型**不公开 reasoning traces**（推理轨迹），拿不到它们的思考过程。
2. 还有一些**说不清的原因**：多项研究发现，**32B 级的 Qwen 模型是非常强的 teacher**。

**幻灯片证据（以屏幕为准）**：

- **OpenThoughts3**：**QwQ-32B** teacher，**1.2M** examples（Guha et al., 2025）；另附 release notes 链接。
- **Olmo 3** 的 reasoning SFT 中出现了**类似的经验规律**（Olmo et al., 2025）。
- Working note：**Qwen3-32B / QwQ-32B 时代**的 teacher 至今看起来**异常强**。
- Open question：**为什么更大、更新、更聪明的模型反而迁移得不好？**

**口播补充**：他和团队在做 Olmo 3、尝试扩大规模时**多次**看到这个结果；最近在 **AI2** 又专门花时间，用新模型生成数据，口播提到 **GLM 5、更大的 Qwen coder 模型、新的 DeepSeek**（ASR 原文 “deep new DeepSeek”，**以屏幕为准**；屏幕没有列出这些名字）。结果是**很难超过 OpenThoughts3 的基线**。所以**当前最好的模型不一定是最好的 teacher**。

他把这列为自己最感兴趣的**开放研究问题**之一，也在建议别人去做：为什么每当出现新的 open-weight 模型，开放 post-training 的前沿却**不能顺势往前推**？理想情况应该是一个简单的「即插即用」配方：新的 SOTA 模型 → 数据集变好 → 最终的开放模型变好，但现实并非如此。

---

## 4. Teacher 分布要不要匹配 base model

![追问：Should the teacher model's distribution match the base model? In practice, yes but also not clear.（Lambert 8/28）](slides/08_teacher_match.webp)

**追问**（仍来自 @mufeezamjad790）：*Should the teacher model’s distribution match the base model?*（teacher model 的分布应该和 base model 匹配吗？）

**幻灯片答案**：**In practice, yes but also not clear.**（实践中是的，但也不清楚。）

**口播解释**：Qwen 之所以是最好的 teacher，部分原因可能是很多 open-weight 模型和配方都与这些很强的 Qwen 模型**共同演化**。teacher 的分布和 base model 之间**应该存在某种关系**，但这一点**还没有被研究证实**。他在鼓励大家研究的问题是：**什么样的 base model 容易微调**，尤其是能被**多种不同 teacher** 教好的 base model。这就是开放 post-training 研究目前所处的位置，也是他想继续做的方向。

---

## 5. SFT 混合数据里领域平衡有多重要

![追问：How important is balancing domains in an SFT mix? Harder tasks get more tokens.（Lambert 8/28 续）](slides/09_domain_balance.webp)

**问题**（来源：YouTube 用户 @jeromeeusebius，出自 Lecture 2）：*How important is balancing domains in an SFT mix?*（SFT 混合数据中，领域平衡有多重要？）

**幻灯片答案**：*To making a general model, very, but the solutions aren’t too surprising. Harder tasks get more tokens.*（对做通用模型来说非常重要，但解决办法并不出人意料：**更难的任务分到更多 token**。）

**口播要点**：

- 这确实**重要**，但**比人们想象的容易**。通常做法是拿一批不同领域的好数据集**混在一起**，很多时候就能跑通。
- 跑不通的时候，往往是因为子领域里的**语言风格互相冲突**，需要**稍微调整数据的形态**才能让它跑通。
- 结果是：**最难的任务**（数学、代码一类）最终会分到更多 token。于是你会开始**按 FLOPs 而不是按 prompts（题目数量）来平衡 post-training 混合数据**。如果题目本身包含大量 token 和学习信号，**用更少的题目也能走得更远**。

---

## 6. Reward models：有没有跨类型的统一 benchmark

![分隔页：Reward models & reward design（Lambert 10/28）](slides/10_rm_section.webp)

![问题页：Is there a unified benchmark across pairwise RMs, ORMs, PRMs, and generative RMs?（Lambert 11/28）](slides/11_benchmark_q.webp)

![答案页：Answer: No. Fragmentation of the community ...（Lambert 12/28）](slides/12_benchmark_a.webp)

**问题**（来源：YouTube 用户 @jeromeeusebius，出自 Lecture 2）：*Is there a unified benchmark across pairwise RMs, ORMs, PRMs, and generative RMs?*（在成对 reward model、结果 reward model（ORM）、过程 reward model（PRM）和生成式 reward model 之间，有没有统一的 benchmark？）

**幻灯片**：

- **Context**：提问者想知道，能否用**一个带标签的数据集**同时支持比较数据、逐 token 标签和结果标签，从而对各类 RM 做 **apples-to-apples**（同类可比）的评测。
- **Answer: No.** 社区的碎片化让进展更分散。**This is okay, and a normal evolution.**（这没问题，是正常的演化。）

**口播要点**：

- 口播先说「Reward models was also in this first lecture」，接着自我修正为「This was lecture two」，即 post-training overview 之后的核心方法讲。
- reward modeling 文献难读，部分原因是 **ORM 和 PRM 可以使用不同类型的数据、以不同方式使用**。各类 RM 用途不同，如今它们更多是在 post-training 配方里的**细分场景**中解决特定问题，而不是处在舞台中央。
- 现在的热点是面向 **agentic 任务**的 **RLVR（reinforcement learning with verifiable rewards）**，甚至还有 **rubrics（评分细则）**，所以「并不全是可验证的」。RM 可以用来辅助引导这个过程，但**该用哪一种并不清楚**。
- 他认为**生成式 RM 是最通用的一种，正在「吃掉」其他类型**：给模型一套非常具体评分标准的 **rubrics**，就是生成式 RM 的演化形态，而**最通用的答案往往胜出**。

---

## 7. 为什么选 token 级奖励而不是序列级奖励

![问题页：Why choose token-level rewards over sequence-level rewards?（Lambert 13/28）](slides/13_token_q.webp)

![答案页：两种粒度、loss 归一化代码、token 级的好处与反例（Lambert 14/28）](slides/14_token_a.webp)

**问题**（来源：YouTube 用户 @dejavukun，出自 Lecture 3）：*Why choose token-level rewards over sequence-level rewards?*（为什么选择 token 级奖励而不是序列级奖励？）

Nathan 说这个问题**问得有些模糊**，因为这里有**两种不同的「粒度」**：

**左栏：Careful: two different meanings.（注意：有两种不同含义。）**

- **Reward granularity（奖励粒度）**：**最终答案奖励** vs **步骤 / token 奖励**（PRM、KL、格式奖励）（Lightman et al., 2024）。
- **Loss granularity（损失粒度）**：**按序列平均** vs **按有效 token 平均**；**DAPO** 使用 **token 级 policy-gradient loss**（Yu & others, 2025）。

幻灯片上的代码对比：

```python
# Sequence-normalized: each completion has equal weight
loss = ((pg_loss * mask).sum(dim=1) / mask.sum(dim=1)).mean()
# Token-normalized: each generated token has equal weight
loss = (pg_loss * mask).sum() / mask.sum()
```

- **序列归一化**：先对每条 completion 内部的 token 求平均，再对 batch 求平均，所以**每条 completion 权重相同**，与长度无关。
- **token 归一化**：把所有有效 token 的 loss 加起来，再除以有效 token 总数，所以**每个生成 token 权重相同**，长回答贡献更多。

**右栏：Why token-level can help（token 级为什么有帮助）**：

- **局部信号**：KL、格式奖励、PRM、部分得分（partial credit）。
- **长 CoT RL**：在**实际被采样的 token** 上有更多梯度。
- **batching**：按**有效 token** 归一化，而不是按样本数。
- **DAPO**：token 级 loss + **Clip-Higher** + **dynamic sampling**，用于推理 RL（Yu & others, 2025）。

**反例（Counterpoint）**：如果奖励**只是最终答案的对错**，**序列级 advantage 仍然是自然的**；**GSPO** 把概率比推回到**序列级**（Zheng et al., 2025）。

**口播要点**：

- 从 **RLHF / 传统 RL** 背景来的人会觉得**序列级奖励**很自然；而新算法在 RL 实现上正走向**token 级归因**。
- 关键区分：我们得到的**奖励本身**并没有变得更细粒度（仍多是结果级奖励），而是用这些**基于结果的奖励**，在**实现层面**构造出 **token 级 loss**。
- 两种归一化会让模型在训练过程中产生**不同的偏置**；**token 级归一化最终胜出**，因为它能支持**更好的推理训练**，而且更符合其他训练阶段的直觉：**每个 token 更均等地贡献 loss**，是更可预测的训练基础。

---

## 8. RL 数学：GAE 是 PPO 计算 advantage 的唯一方法吗

![分隔页：RL math & notation（Lambert 15/28，官方 PDF）](slides/15_rl_math.webp)

![问题页：Is GAE the only way to compute the advantage in PPO?（Lambert 16/28）](slides/16_gae_q.webp)

![答案页：PPO clipped objective 与 No! ... GAE works.（Lambert 17/28）](slides/17_gae_a.webp)

**问题**（来源：**GitHub issue #382**）：*Is GAE the only way to compute the advantage in PPO?*（GAE，即 generalized advantage estimation，是 PPO 中计算 advantage 的唯一方法吗？）

**幻灯片公式**（cheatsheet 上的 PPO clipped objective）：

$$
J(\theta) = \mathbb{E}_t\!\left[\min\!\left(\rho_t(\theta)\hat{A}_t,\; \text{clip}(\rho_t(\theta),\, 1-\varepsilon,\, 1+\varepsilon)\hat{A}_t\right)\right]
$$

**幻灯片答案**：**No! But I don’t know of anyone using something else, or a raw value model. GAE works.**（不是！但我不知道有谁在用别的方法，或者直接用原始 value model。GAE 好用。）

**口播要点**：

- 答案显然**不是**，因为 **GRPO 就是 PPO 算法的一种演化**。这暴露了 RL 算法**命名很糟糕**的问题：算法里**一个小改动**，就足以让人给它起一个新名字。前面提到的 **DAPO** 也只是几处小的实现细节。
- **PPO、GRPO 都属于 PPO 家族**。
- 公式中的 advantage 是 \(\hat{A}_t\)，**通常用 GAE 计算**。无论在 RLHF 中，还是在仍用 PPO 做可验证奖励、数学和代码任务的场景，**GAE 的实现通常效果很好**。
- 他觉得**令人惊讶**的是：在 **value model 这一侧创新不多**，但 GAE 至今仍是获取 value 估计的好办法。他预期这**最终会改变**，但目前它是默认选项，因为**它有效**。

---

## 9. RL 数学：ρ 的形状是什么

![问题页：What is the shape of ρ? 概率比定义（Lambert 18/28，官方 PDF）](slides/18_rho_q.webp)

![答案页：张量形状 B、T、V 与 gather 代码（Lambert 19/28）](slides/19_rho_code.webp)

**问题**（来源：YouTube 用户 @JGLambourne，出自 Lecture 3）：*What is the shape of ρ?*（ρ 的形状是什么？）

**定义**：

$$
\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
$$

**形状（以屏幕为准）**：

- \(\pi(\cdot \mid s_t)\) 是**词表形状**：**`[B, T, V]`**
- \(\pi(a_t \mid s_t)\) 是在**被采样 token 处 gather 出来的**：**`[B, T]`**
- \(\rho_t\) 是**每个 token 一个标量**；rollout 张量是 **`[B, T]`**

（B = batch 中的序列数，T = 序列长度 / completion 的 token 数，V = 词表大小。）

**代码（屏幕原文）**：

```python
# logits/logprobs over vocab: [B, T, V]
old_logps_all = old_policy.log_softmax(logits_old, dim=-1)
new_logps_all = policy.log_softmax(logits_new, dim=-1)

# sampled token ids: [B, T]
actions = input_ids[:, 1:]

# gather only the probabilities of the sampled tokens: [B, T]
old_logps = old_logps_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
new_logps = new_logps_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

# importance ratio per sampled token: [B, T]
rho = torch.exp(new_logps - old_logps)
```

**口播要点**：

- 回看 PPO 目标，外面是一个**一般的期望**，并不特指逐 token。ρ 是**当前（新）策略 π_θ** 与 **RL batch 开始时的旧策略 π_θ_old** 之间的**概率比**。
- 它的作用是**给 advantage 加权**，从而**给更新加权**，并触发 PPO 的**裁剪**行为：在同一个 RL batch 里可以做**多次梯度步**，参数变化足够大后，裁剪就会生效。
- 实现时，策略对一个 prompt 在每个位置输出**对整个词表 V 的概率分布**，形状是 `[B, T, V]`；采样出一条 completion 后，每个位置只取**实际采样到的那个 token** 的概率，于是降到 `[B, T]`。所以 ρ 是**逐 token 的比值**：对 batch 中每个 prompt 的每个 token，比较当前策略与该 RL batch 开始时策略的概率。
- 为什么要这样：实现 loss 时要做**逐 token 裁剪**，而**序列末尾的奖励会被 broadcast 到每个 token**。Nathan 翻回前面 loss 归一化那页说明这一点。
- 有些新算法改变了 ρ 的计算方式。口播说「either GSPO or CISPO」（ASR 作 “SISPO”），这类新算法在裁剪时更偏向**序列级**；但核心元素的形状与策略本身非常相似。

---

## 10. PPO 实现：为什么 policy 和 value loss 都用 torch.max

![分隔页：PPO implementation & debugging（Lambert 20/28，官方 PDF）](slides/20_ppo_section.webp)

![答案页：policy loss 与 value loss 的 unclipped / clipped 对比，均取 torch.max（Lambert 22/28）](slides/21_torchmax.webp)

**问题**（来源：YouTube 用户 @jacoboromerodiaz6967，出自 Lecture 4）：*Why does PPO use `torch.max` for both policy and value losses?*（为什么 PPO 在 policy loss 和 value loss 中都用 `torch.max`？）

Nathan 说这**可能是理解 RL 实现最重要的一个问题**。

**左栏：policy loss**

```python
# PPO minimizes a negative policy loss
pg_loss_unclipped = -advantages * ratio
pg_loss_clipped = -advantages * torch.clamp(
    ratio, 1.0 - eps, 1.0 + eps
)
# choose the more conservative / worse loss
pg_loss = torch.max(pg_loss_unclipped, pg_loss_clipped)
```

- **`torch.max` matters because PPO is written as a loss to minimize.**（`torch.max` 之所以重要，是因为 PPO 被写成了**要最小化的 loss**。）
- **It selects the update that gives less improvement after clipping.**（它选择裁剪后**改进更小**的那个更新。）

**右栏：value clipping**

```python
# value clipping: do not let critic jump too far
v_clip = old_values + torch.clamp(
    v_pred - old_values, -vf_eps, vf_eps
)
vf_unclipped = 0.5 * (v_pred - targets) ** 2
vf_clipped = 0.5 * (v_clip - targets) ** 2
# optimize the worse value error
vf_loss = torch.max(vf_unclipped, vf_clipped)
```

**底部总结**：

- **Policy clipping limits policy drift.**（policy 裁剪限制策略漂移。）
- **Value clipping limits critic drift.**（value 裁剪限制 critic 漂移。）
- **Same pattern: compare unclipped vs clipped, train on the worse one.**（同样的模式：比较未裁剪与裁剪版本，**在更差的那个上训练**。）

**口播要点**：

- PPO 目标是对两项取 **min**：标准的 advantage policy gradient（ratio × advantage）和**裁剪后的 ratio × advantage**。优化的是**最大化 J**，其中的 min 代表**最保守的一步**。
- 写进代码时，目标被改成 **loss**，也就是改成**最小化**，前面加了负号。**取 min 再整体取负，等价于对两个 loss 取 max**，所以代码里出现 `torch.max`。这就是从目标函数过渡到代码、并保留 PPO 著名的 **trust region（信任域）保守更新**的方式。
- **value function 也用了同样的写法**，只是因为实践中好用：value 更新沿用了这一形式，本身是**均方误差回归 loss**，同时保留裁剪因子。Nathan 认为 value function loss **可以有多种形式**，并不绑定 PPO 的具体结构；**之所以看到两次 `torch.max`，是因为这样在 value function 上恰好管用**。

---

## 11. Human feedback operations：合成数据变简单后，标注公司如何保持价值

![分隔页：Human feedback operations（Lambert 23/28，官方 PDF）](slides/22_hf_section.webp)

![问题页：How should data-annotation companies stay valuable as synthetic data gets simpler?（Lambert 24/28）](slides/23_annot_q.webp)

![答案页：从低技能「苦力」工作转向法律、金融、医疗、咨询等专家领域（Lambert 25/28）](slides/24_annot_a.webp)

**问题**（来源：YouTube 用户 @lorenzogaletto4442，出自 Lecture 4）：*How should data-annotation companies stay valuable as synthetic data gets simpler?*（随着合成数据变得越来越简单，数据标注公司该如何保持价值？）

Nathan 说这是一个**行业层面的泛问题**，他乐意放几个这样的问题进来，让 Q&A 更有意思。

**幻灯片**：

- **A big shift underway from “grunt” low-skill work to expert domains like law, finance, healthcare, consulting, which solves a lot of the data company problems.**（正在发生一场大转变：从「苦力」式的低技能工作，转向**法律、金融、医疗、咨询**等专家领域，这解决了数据公司的很多问题。）
- **Context from the reader**：这个问题针对的是**第 11 章**中关于「审核数据标注员的公司」的一段旁述。

**口播要点**：

- post-training 经历过几个阶段，当时 **Scale AI** 是最突出的公司，主要做**偏好数据**和数据汇总，劳动力主要在**海外、技能较低**。
- 随着合成数据变得如此有价值，数据标注公司的整体用工形态正在改变，以**贴合 AI 发展的前沿**。
- 如今的头部公司，口播提到 **Mercor、Turing、Surge**（ASR 作 “Merkle, Turing, Surge”，**以屏幕/通行拼写为准**），都在争取**金融专业人士、咨询顾问、医生**等，为最新模型制作**高价值训练数据**。
- 他的说法是：这些公司的商业模式被 AI 前沿「**修正**」了（口播 “business models vibes fixed”），现在需要**高技能劳动力**，这对很多想在这些公司工作的高科技人才来说**更容易接受**。
- 他会在后面关于数据的几讲（**第 10–12 章**）里更详细地讲，这些讲次很快会推出。
- 他认为这更接近 AI 的**稳态**：这些**高知识工作领域**才能带来**更多收入**，并持续推动训练前沿；相比之下，像 **ChatGPT** 这样的产品至少在短期内**更难变现**，直到想出广告模式。

---

## 12. 收尾与后续课程

![What comes next? Catch up 与 Upcoming lectures（Lambert 26/28）](slides/25_next.webp)

![Thanks for watching：提问渠道（Lambert 27/28，官方 PDF）](slides/26_thanks.webp)

**幻灯片 What comes next?**

| Catch up（回顾） | Upcoming lectures（即将推出） |
| --- | --- |
| Course page | **Lecture 5**: Reasoning training & inference-time scaling |
| Welcome video | **Lecture 6**: Direct alignment algorithms |
| Lecture 1: Overview | **Later**: Preferences, preference data, synthetic data, tools, evaluation, product, and style |
| Lecture 2: IFT, RMs, rejection sampling | |
| Lecture 3: RL motivation & math | |
| Lecture 4: RL implementation & practice | |

**口播**：本场 Q&A 覆盖前四讲。发布这支视频时，他也会**同时发布后面几讲**：Lecture 5 会多讲一些 **RLVR 的历史和早期推理模型**，Lecture 6 会讲 **DPO 的推导**，并且会**成批发布**。感谢提问和跟课；书的发布日期**应该很快会公布**，到时会告诉大家。

**Thanks for watching** 页列出的提问渠道：Course（rlhfbook.com/course）、Discord、GitHub（github.com/natolambert/rlhf-book）、Newsletter（interconnects.ai）、Contact（nathan@natolambert.com）；幻灯片用 **Colloquium** 制作。

---

## 13. 工程经验

1. **先确认「粒度」说的是哪一种**：讨论 token 级 vs 序列级时，先分清是**奖励粒度**（最终答案 vs 步骤 / token）还是 **loss 归一化粒度**（按序列平均 vs 按有效 token 平均）。RLVR 里常见的是**结果级奖励 + token 级 loss**。
2. **token 级归一化 vs 序列归一化会改变长度偏置**：序列归一化让每条 completion 等权；token 归一化让每个 token 等权，长 CoT 贡献更多梯度。DAPO 采用 token 级 loss。
3. **ρ 是逐 token 的 `[B, T]`**：从 `[B, T, V]` 的 log-prob 里按采样 token id **gather**，再用 `exp(new_logps - old_logps)` 得到比值；序列末尾的奖励 broadcast 到每个 token。
4. **目标取 min、loss 取 max 是同一个保守选择**：PPO 目标是最大化 `min(unclipped, clipped)`；写成最小化的 loss 后就变成 `torch.max`。value loss 也沿用这一模式，但不是理论必需。
5. **GAE 不是唯一选择，但目前是默认**：GRPO 等属于 PPO 家族，用组内相对奖励替代 critic；value 侧的创新仍少。
6. **teacher 选择要做实验，别默认「最新最强」**：OpenThoughts3、Olmo 3 的经验是 **QwQ-32B / Qwen3-32B 时代**的 teacher 异常强；闭源最强模型不公开推理轨迹，也不一定迁移更好。
7. **SFT 混合数据按 token / FLOPs 配比**：难题（数学、代码）往往需要更多 token；题目少但每题 token 多、学习信号强，也能走得更远。子领域语言风格冲突时，调整数据形态。
8. **RM 评测碎片化是常态**：不同 RM 类型用不同数据和用法，缺少统一 benchmark；生成式 RM / rubrics 是更通用的方向。

---

## 14. 数字核对与口播勘误

| 主题 | 屏幕 / 课件 | 口播或他处 | 处理 |
| --- | --- | --- | --- |
| 标题页文字 | 录屏：**Q&A 1: RLHF course student questions** | 官方 PDF：**Post-training course: Q&A 1**；YouTube 标题：**Q&A 1: Teacher Models, PPO Implementation Questions & More** | 三者不同；笔记嵌入**录屏版**标题页 |
| 幻灯片页数 | 页脚 **Lambert n/28** | 官方 PDF 共 **28** 页 | 一致 |
| 录制 / 发布日期 | 标题页 **May 2026** | 口播「It is now May 2026… posted in early June」；YouTube `upload_date` **2026-06-15** | 一致（5 月录制，6 月发布） |
| OpenThoughts3 规模 | **QwQ-32B teacher, 1.2M examples** | 口播「Open Thoughts Three… 32B Qwen models」 | 以屏幕 **1.2M** 为准 |
| 新 teacher 候选 | 屏幕未列 | 口播「GLM 5, the bigger Qwen coder models, deep new DeepSeek」 | ASR 含糊，**以屏幕为准**；仅作口播转述 |
| reward model 出自哪一讲 | 来源标注 **Lecture 2** | 口播先说 “this first lecture”，随即改为 “lecture two” | 以 **Lecture 2** 为准 |
| ρ 的序列级新算法 | 屏幕反例提到 **GSPO** | 口播「either GSPO or SISPO」 | ASR 的 “SISPO” 应为 **CISPO**，**以屏幕为准** |
| 标注公司名单 | 屏幕未列 | 口播「Merkle, Turing, Surge」 | “Merkle” 应为 **Mercor**，**以屏幕/通行拼写为准** |
| 数据相关后续章节 | 屏幕：读者 context 指 **Chapter 11** 的旁述 | 口播：后面数据讲座在 **chapters 10 to 12** | 两者不矛盾，分别指旁述位置与后续讲座范围 |
| 字幕轨 | — | `en` 轨为俄语 ASR 回译英文，误译多；`en-orig` 为英文原始 ASR | 采用 **en-orig** |
| 翻页 | — | 8:23–12:37 之间录屏多次**往回翻**到前面的页面（如 token 级奖励页、GAE 页） | 内容顺序按口播与官方 PDF 页序整理 |

---

## 15. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=x-MqKBzoxkI |
| 课程页 | https://rlhfbook.com/course |
| 本场投影片 | https://rlhfbook.com/teach/course/qa-01/ |
| 本场 PDF | https://rlhfbook.com/teach/course/qa-01/slides.pdf |
| 书与站点 | https://rlhfbook.com |
| 代码 | https://rlhfbook.com/code |
| RL cheatsheet | https://rlhfbook.com/rl-cheatsheet/ |
| GitHub issue #382（GAE 问题来源） | https://github.com/natolambert/rlhf-book/issues/382 |
| OpenThoughts3 release notes | https://www.openthoughts.ai/blog/ot3 |
| QwQ-32B | https://qwenlm.github.io/blog/qwq-32b/ |
| Qwen3-32B | https://huggingface.co/Qwen/Qwen3-32B |
| David Silver RL Course (2015) | https://www.youtube.com/watch?v=2pWv7GOvuf0 |
| UC Berkeley Deep RL (2023) 播放列表 | https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps |
| Sutton & Barto RL Book (PDF) | https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf |
| Discord | https://discord.gg/yz5AwK4gBR |
| Colloquium | https://github.com/natolambert/colloquium |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |

**参考文献（官方 PDF 第 28 页）**

- Guha, E., Marten, R., Keh, S., and others. “OpenThoughts: Data Recipes for Reasoning Models.” arXiv:2506.04178, 2025.
- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., et al. “Let’s verify step by step.” ICLR, 2024.
- Olmo, T., et al. “Olmo 3.” 2025.
- Yu, Q., and others. “DAPO: An Open-Source LLM Reinforcement Learning System.” arXiv:2503.14476, 2025.
- Zheng, Z., Guo, D., and others. “Group Sequence Policy Optimization.” arXiv preprint, 2025.

---

*笔记整理自 Nathan Lambert《The Post-Training Course》Q&A 1；问题、公式与代码已对照录屏画面与官方投影片。仅覆盖本集。*
