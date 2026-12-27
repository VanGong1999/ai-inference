# Q&A 3: Post-Training Recipe Evolution and Advice｜Post-Training Course 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Q&A 的全部 6 个读者问题与 Nathan 的回答：**能力该不该分阶段单独训练再合并**（工业界的多阶段 / 分叉合并、MOPD、Cascade RL）、**RLVR 为何常去掉 KL 惩罚**、**~1M SFT prompt 预算如何随模型大小变化**、**「RL 只是带正则项的 SFT」可信吗**、**内部 traces 该训进权重还是用 ICL**、**只用蒸馏数据做继续预训练会不会让模型变差**。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Post-Training Recipe Questions Answered \| Q&A 3, Post-Training Course (w/ The RLHF Book)** |
| 视频 | https://www.youtube.com/watch?v=6StK9ttLNbQ |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 18**） |
| 时长 | **约 13:53**（yt-dlp `duration` **833 s**；`ffprobe` ≈ **832.9 s**） |
| 上传日期 | **2026-08-04**（YouTube `upload_date` **20260804**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；投影片页脚 *Lambert n/16*） |
| 官方投影片 | HTML：[qa-03](https://rlhfbook.com/teach/course/qa-03/) · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/qa-03.md)（**16** 页，含参考文献 2 页；Thanks 页页脚为 **Lambert 14/16**） |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 00:13 | Q1: Should capabilities be trained separately, then merged? |
| 04:14 | Q2: Why does RLVR often omit the KL penalty? |
| 05:58 | Q3: How does the ~1M SFT prompt budget scale with model size? |
| 08:11 | Q4: Is RL just SFT with a regularization term? |
| 11:01 | Q5: In-house traces: train into the weights, or handle with ICL? |
| 12:44 | Q6: Can distillation-only continued pretraining make a model worse? |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 加 deno 拉取 `en-orig` **json3**；同轮 `en` 轨遇 **HTTP 429**；TubeAlfred 额度为 0，未使用）。ASR 常把专名糊掉：**Tülu 3** 被听成 “Tool Use 3”、**Kimi K3** 被听成 “Kimmy's K K3”、**Finbarr** 被听成 “Finbar”、**Cascade RL** 被听成 “cascader RL”。术语、数字与模型名 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/qa-03/)为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Q&A 3**，覆盖到 **Lecture 11** 为止来自 GitHub、Discord、YouTube 评论的读者问题（标题页副标题 *Corrections and questions from the GitHub, Discord, and YouTube comments through Lecture 11.*）。本场主要是**配方与取舍层面的讨论**，不含推导。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。PDF 元数据创建时间约 **2026-12-08 09:35（Asia/Shanghai）**。视频画面本身是「投影片 + 右侧讲者小窗」，上下带黑边；录制中 Nathan 还短暂切到浏览器打开 **OLMo 3 论文**（约 01:50–02:20）、**Nemotron-Cascade 的 arXiv 页**（约 03:40）和 **Lecture 10 投影片 / 视频页**（约 08:20–08:47）。这些浏览器演示帧含黑边与讲者小窗，未入包，内容在正文中转述。

---

## 目录

1. [开场：Q&A 3 讲什么](#1-开场qa-3-讲什么)
2. [Q1：能力该不该分开训练再合并？](#2-q1能力该不该分开训练再合并)
3. [Q2：RLVR 为何常去掉 KL 惩罚？](#3-q2rlvr-为何常去掉-kl-惩罚)
4. [Q3：~1M SFT prompt 预算如何随模型大小变化？](#4-q31m-sft-prompt-预算如何随模型大小变化)
5. [Q4：「RL 基本上就是带正则项的 SFT」？](#5-q4rl-基本上就是带正则项的-sft)
6. [Q5：内部 traces 训进权重，还是用 ICL？](#6-q5内部-traces-训进权重还是用-icl)
7. [Q6：只用蒸馏数据做继续预训练会让模型变差吗？](#7-q6只用蒸馏数据做继续预训练会让模型变差吗)
8. [结尾](#8-结尾)
9. [工程经验](#9-工程经验)
10. [数字核对与口播勘误](#10-数字核对与口播勘误)
11. [本场关键链接速查](#11-本场关键链接速查)

---

## 1. 开场：Q&A 3 讲什么

![Q&A 3 标题页](slides/01_title.webp)

Nathan 开场：「来聊聊 **后训练配方（post-training recipes）**。这是我课程的 **Q&A 3**，但其实任何想学这些内容的人都能看。」他预告「这些问题都很好」。

标题页副标题写明素材来源：**截至 Lecture 11** 的 GitHub、Discord 与 YouTube 评论里的勘误与问题。视频描述概括本场：「回答 6 个关于后训练配方、如何思考取舍、以及不同损失函数如何工作的问题。内容很满，也有点杂，但很有趣。」

---

## 2. Q1：能力该不该分开训练再合并？

### 2.1 读者原问题

![Q1 读者问题](slides/02_q1_question.webp)

YouTube 观众 **@mcmc6052**（Lecture 10 评论）问（投影片原文）：

> Hi Nathan, thanks for another great video on post-training! At @24:21, this got me thinking (and I might be misunderstanding): if each capability is sort of its own "mode," would it make sense to post-train stage by stage — coding → math → agentic tool use → etc. — learning one mode at a time? My guess is this intuition is wrong somewhere, since it seems like people don't really do this and still put a lot of care into the data mixture. Would love to understand what I'm missing here.

中文大意：如果每种能力都像各自的一个「模式」（mode），那后训练是不是可以**一阶段接一阶段**地做——先 coding，再 math，再 agentic tool use……一次只学一个模式？这位观众自己也猜这个直觉哪里不对，因为大家似乎并不这么做，反而在**数据混合（data mixture）**上花很多心思。

Nathan 说，这是读这类书或任何后训练在线资料时**必须知道的核心事实之一**：**工业界的后训练有多复杂**。他会引用开放文献里的很多资料，也会讲自己在 **OLMo** 上的经验；但如果看的是 Claude / Anthropic、OpenAI 这样的实验室，复杂度会高得多。

### 2.2 回答：工业界阶段多、会分叉也会合并

![Q1 回答](slides/03_q1_answer.webp)

投影片把问题概括为：**后训练应该是顺序式的，还是一个强混合？**（*should post-training be sequential rather than a strong mix*）

投影片三条要点：

- **工业界的后训练有惊人数量的阶段和先后顺序。** 通常不是「按能力排成一条线」，而是**有分叉、有合并，同时也有一定顺序**（*forking & merging, with some sequence too*）。
- **正在兴起的版本**：**并行训练专家教师（specialist teachers）**，再用 **多教师在线策略蒸馏（multi-teacher on-policy distillation, MOPD）** 把它们合并进一个学生模型。详见 [Conversation 1（与 Finbarr Timbers）](https://www.youtube.com/watch?v=sbXEPxIazqY)。

口播展开：

- 今天标准的后训练配方大致是：**SFT** 打好推理行为的底子，然后 **RL** 让模型更有 agentic 能力、更强。可以抽象成**两步配方：SFT → RL**。
- 但实践中为了让模型更好，会有**大量不同的模型**——有的是专家模型，有的是中间模型——以及**不同的阶段**，分别训练再组合起来。
- 所以 Nathan 认为，后训练研究仍大量聚焦在「拿到**一个强混合**」上，而工业界实际上阶段和顺序都非常多。

### 2.3 口播演示：OLMo 3 的「模型流」图（不在投影片里）

约 01:50，Nathan 说「我差点应该把这张放进投影片」：他在浏览器里打开 **OLMo 3 论文**，展示其中的 **Figure 2 “Model Flow for Olmo 3”**。他的说法是：**这是做出一个模型所需的最少阶段**。

按画面上的图（左半为 base model training，右半为 post-training）：

| 大段 | 阶段（按图中箭头） |
| --- | --- |
| Base model training | **Pretraining** → **Midtraining** → **Long context** → *Olmo 3 Base* |
| Post-training（从 base 分叉出三条） | **Think SFT** → **Think DPO** → **Think RLVR** → *Olmo 3 Think* |
| | **Instruct SFT** → **Instruct DPO** → **Instruct RLVR** → *Olmo 3 Instruct* |
| | **RL-Zero RLVR**（直接从 base 出发）→ *Olmo 3 RL-Zero* |

口播：先做预训练，再做 mid-training 和长上下文（ASR 此处为 “which is like three score things in the first half”，听不清，**以屏幕为准**；图上前半是 Pretraining / Midtraining / Long context 三块）；长上下文和 mid-training 有可能合在一起。然后是 **SFT 阶段和 RL 阶段，中间可能夹一段偏好调优（preference tuning）**。

**结论**：**OLMo 3 并不是一个复杂的配方，这已经是做好配方能有的最简单形态。** 所以面对「该不该分开训练再合并」，**默认工业界的复杂度非常高**。另外，图中从同一个 base 分出 Think / Instruct / RL-Zero 三条后训练分支，本身就体现了「**分叉**」。

### 2.4 MOPD 示例：MiMo-V2-Flash

![MOPD 示例 MiMo-V2-Flash](slides/04_mopd_mimo_v2_flash.webp)

投影片标题：**MOPD example (covered more in Conversation 1 / Lecture 7)**。图注：**MiMo-V2-Flash 先训练领域专家，再用 MOPD 把它们合并进一个学生模型。**

图中三个阶段（图底部标注）：

1. **Stage 1: SFT**：SFT Data → **SFT Model**。
2. **Stage 2: Domain-Specialized Training**：从 SFT Model 分出多个领域专家——**Search Agent、Code Agent、Math、Reasoning、Safety、…** → **Domain Teachers**。
3. **Stage 3: MOPD**：学生做 **Student Rollout**（Token 1, Token 2, …, Final Output）；一侧由 **ORM** 给 **Seq-level Reward**（序列级奖励），另一侧 **Domain Teachers** 通过 **Reverse KL** 给每个 token **Token-level Reward**（token 级奖励），图中还有 **Prefill** 路径；Domain Teachers 与 ORM 处标有 **Replace**。

口播：这就是课程里好几讲都提到的 **multi-teacher on-policy distillation**，它真正把「**分开训练再合并**」这件事落地了——**重点不是顺序**。比较流行的做法是：先往很多方向训练出**很多专家**，然后在**一个合并阶段**之后合起来。这个话题在**合成数据那一讲（Lecture 7）**以及他和 **Finbarr** 的对话里都讲过。

### 2.5 反例：确实存在顺序式配方——Cascade RL

![Cascade RL 顺序配方](slides/05_cascade_rl.webp)

Nathan：但这并不意味着顺序式不存在——**确实有顺序式 RL 配方的文献**。最知名的就是 NVIDIA 的 **Nemotron-Cascade**：**一次一种能力**地做 RL。

图中训练管线（Training Pipeline）：

> **Base Model** → **Multi-Stage SFT** → **RLHF** → **Instruction-Following RL** → **Math RL** → **Code RL** → **SWE RL** → **Nemotron-Cascade**

口播举例的顺序是「human feedback, instruction following, math, code, agent」。投影片评价：**A fun paper!** 它被**部分整合进了 Nemotron，但并没有被公认为 SOTA**。

![Cascade RL 2 顺序配方加在线策略蒸馏](slides/06_cascade_rl_2.webp)

第二篇是 **Nemotron-Cascade 2**（投影片标题：*A sequential recipe + on-pol distillation*）。图中管线：

> **Base Model** → **SFT** → **Instruction-Following RL** → **Multi-domain RL** → **Multi-domain On-policy Distillation** → **RLHF** → **Long-context RL** → **Code RL** → **SWE RL** → **Nemotron-Cascade 2**

图注：**Nemotron-Cascade 2 把多领域在线策略蒸馏折进了 cascade。** 投影片：Read: [Nemotron-Cascade 2 on arXiv](https://arxiv.org/abs/2603.19220)。约 03:40 录制画面切到了 Nemotron-Cascade 的 arXiv 摘要页。

### 2.6 Q1 小结

口播总结：

- 推荐 NVIDIA 的这两篇 Cascade 论文，「都很好」。
- **可以这样做**，但他**不会说按能力一路顺序做是常态**（*not the norm*）。
- 现在看到的趋势是：**按优化器 / 训练方式顺序推进**（如 SFT → RL → 蒸馏），同时**按领域分叉、并行**——这正是在线策略蒸馏这边发生的事。

---

## 3. Q2：RLVR 为何常去掉 KL 惩罚？

### 3.1 读者追问与回答

![Q2 RLVR 为何去掉 KL 惩罚](slides/07_q2_kl_penalty.webp)

同样来自 **@mcmc6052** 在 Lecture 10 评论区的追问：

> And on a related note, it seems like for RLVR the default is to drop the KL term entirely. My understanding is that this is because in RLVR the reward is verifiable ground truth, so we don't run into the over-optimization problem you get in RLHF, where a learned reward model is only a proxy (and arguably a proxy of a proxy, since the preference data itself approximates what we actually care about). Is that the right way to think about it?

中文大意：RLVR 的默认做法似乎是**整个去掉 KL 项**。我的理解是：RLVR 的奖励是**可验证的真值（verifiable ground truth）**，所以不会遇到 RLHF 里的**过度优化（over-optimization）**问题——RLHF 里学出来的奖励模型只是代理（而且可以说是「代理的代理」，因为偏好数据本身也只是在近似我们真正在乎的东西）。这样想对吗？

投影片回答：**Overall yes.** 我们甚至在 **Tülu 3** 期间发现，RLVR 中模型**非常擅长有选择地更新行为**——例如**学会数学而不出现 OOD（分布外）退化**。

口播：这个问题出自**正则化那一讲（Lecture 10）**，和过度优化那一部分呼应。他认为**这是正确的思考方式**，总体上答案是「是」。Tülu 3 在数学上做 RLVR 时，模型很擅长把不同领域分开成模型内部非常具体的模式，所以**可以只训练数学**。

### 3.2 口播补充：agentic 场景里正则化在回来

口播补充（投影片上没有）：

- 但随着 RL 变得更复杂，**尤其是工具使用（tool use）**，过度优化会以**很多不同形式**出现，**正则化开始回来**，有些人用它来管理这种复杂度。
- 不过对**基础的数学和代码 RLVR**，看起来**确实不需要 KL 惩罚**。
- KL 惩罚这件事随着进入 **agentic 模型**变得**越来越混乱**，正则化也**越来越难**。

### 3.3 各家报告里的 β 选择

![各家模型的 beta 选择](slides/08_beta_choices.webp)

为了回答这个问题，Nathan 整理了一张各家模型 / 报告**用或不用 KL 惩罚**的对照表：

| **Dropped it（去掉了）** | **Kept (a version of) it（保留了某种形式）** |
| --- | --- |
| **Open-Reasoner-Zero**（Hu et al., 2025）、**Magistral**（Mistral AI, 2025）、**Skywork OR-1**（He et al., 2025）在 **β = 0** 下跑 RLVR（Lecture 5 的列表） | **DeepSeek-R1** 的 **GRPO** 目标里带有到参考模型的 **β·D_KL** 项（Guo et al., 2025） |
| **DAPO** **明确移除**了它，好让长推理链能够探索（Yu & others, 2025） | **Kimi K3** 的报告在其 RL 目标中**从未提到 KL**——前沿的默认做法是**悄悄省略**（*the frontier default is quiet omission*） |
| **GLM-5（2026）**：“we remove the KL regularization term to accelerate RL improvement”（[报告 §3.2](https://arxiv.org/abs/2602.15763)） | |

口播：较早期的推理模型——Open-Reasoner-Zero、Magistral、Skywork、DAPO——都谈到了不用 KL 惩罚。最近的两个则**出现了分歧**：GLM-5 去掉 KL 惩罚以加速 RL 改进；Kimi K3 报告其实没怎么谈这件事，「也许 K2 报告里提到了」。

> 注意：口播在 05:36 附近 ASR 写作 “but Deep Seek R1 didn't actually talk about it”，与投影片把 DeepSeek-R1 列在「保留」一栏不一致，**以屏幕为准**，见第 10 节。

---

## 4. Q3：~1M SFT prompt 预算如何随模型大小变化？

![Q3 SFT prompt 预算与模型大小](slides/09_q3_sft_budget.webp)

来自 **@secmt** 在 Lecture 2 的评论：

> You mention some pocket rules for prompt budgets, e.g. ~1M prompts for SFT. In your experience, how does this number scale with the size of the model being post-trained?

中文大意：你提到过一些 prompt 预算的经验法则，比如 **SFT 大约 100 万条 prompt**。以你的经验，这个数字如何随被后训练模型的大小变化？

投影片回答：

- **大体上，更大的模型需要更少的数据**（例如 [Tülu 3 405B](https://allenai.org/blog/tulu-3-405B)）。它们在 RL 上**样本效率更高**（按**步数**算，不是按总 GPU 小时），需要的 **SFT 数据也更少**（或者很多 SFT 数据对它们没有帮助）。可以理解为：**更大的模型每个能力需要的 token 更少**，这符合**缩放定律（scaling laws）**。
- **今天有混杂因素**：**midtraining 和 SFT 在某些方面几乎无法区分**，两者都在为模型**播种推理行为**。

口播展开：

- **这个经验法则还可以**；更大的模型往往需要更少的数据。部分原因是大模型从 **midtraining** 中获得了更多性能。
- 在 RL 里也能看到：大模型**样本效率高得多**，从指令微调数据、从 RL 数据里都学得更快。
- 如果你在小模型上做配方实验，有很多数据到了大模型上**根本没用**。所以要确保**所有数据都真的带来性能提升，否则只是在浪费算力**。大家会花力气找出哪些数据什么都没做。
- 他很想拿到更**新**的 prompt / 数据量数字，比如：不管在 midtraining 还是 SFT 里，**以 prompt–completion 格式训进模型的 token 有多少**。他猜这会**远多于 100 万条 prompt**，而且随着 agentic 行为越来越重要，**token 数在随时间增加**。
- 他认为「**100 万条 SFT prompt、每个阶段 100 万条 prompt**」这个经验法则有点**过时**，它来自较早的后训练时期（ASR 作 “two to three era”，疑指 **Tülu 2/3** 时期，**以屏幕为准**）。但那时关于「需要多少训练」的很多直觉**并没有变**。
- 推理模型的一个可能变化：训练数据里**每条 completion 的 token 多得多**，所以 prompt 数可能反而下降——**这是我们不知道的事**，他希望很快能回答。他一直在找那些在后训练报告里分享**非常具体的数据资源**的人。

---

## 5. Q4：「RL 基本上就是带正则项的 SFT」？

### 5.1 读者问题

![Q4 RL 与 SFT 的关系](slides/10_q4_rl_vs_sft.webp)

来自 **@entropic4439** 在 Lecture 3 的评论（投影片称之为 “A great question”）：

> Hi Nathan. i have a question about some recent papers about RL vs. SFT for LLMs. So the conventional belief is that RL is good for hardcore reasoning tasks whereas SFT is good for getting the structure and formatting, which is basically why we had 2-3 phases in post-training for so long so we believe they do different things. But there are always new papers popping up saying RL is basically just SFT with some regularized term, and if you do their regularized version of SFT, you can get the same result and then they give you a bunch of plots and graphs in their paper demonstrating that to you. How believable/generalizable is this? I can't imagine it generalizes to big models; otherwise, DeepSeek and GLM would already be doing it…

中文大意：传统看法是 RL 擅长硬核推理，SFT 擅长结构和格式，所以后训练长期有 2–3 个阶段。但总有新论文说「RL 基本上就是带某种正则项的 SFT」，用它们正则化版本的 SFT 能得到同样结果，并给出一堆图表。这有多可信、多可推广？读者想象不出它能推广到大模型，否则 DeepSeek 和 GLM 早就这么做了。

### 5.2 口播：先切到 Lecture 10

约 08:20–08:47，Nathan 在浏览器里打开课程页面和他在 YouTube 上的 **Lecture 10: Regularization in RL, Why RL Generalizes, and Why SFT Forgets** 的标题页，说这个问题来自 Lecture 3，但和 Lecture 10 关系很大；**想看数学就去看 Lecture 10**。

### 5.3 回答：对前提的修正

投影片回答（**On the premise**）：

- 与其说「**SFT 管格式，RL 管推理**」，不如说 **SFT 是基础**（而且如今非常省算力），然后 **RL 是模型在此基础上学到更多东西的方式**——在更难的问题上，以及**适配部署时会用到的 harness**。
- **两者目前都绕不开。** 不过，随着领域变化这么快，**以 SFT 为主也能做出很好的模型**。**任何好的数据工作都能让你走很远。**

口播展开：

- 很多论文表明两者的数学**实质上一样**，只差某个偏移、某个细微差别。那如果 RL 基本上是带正则项的 SFT，**为什么不直接 SFT？**
- 工业界的人会做**最简单可行的事**，因为竞争太激烈。但**单靠 SFT 拿不到全部**。
- **RL 本质上是一种为模型生成好数据、好经验，然后再更新模型的方式。** 没错，这些更新的损失函数和 SFT 相似，但你**没法事先（a priori）生成那批数据**，从而只做 SFT。所以虽然所有损失函数紧密交织，实践中并不是那样运作的。
- 实践中：**SFT 是推理的基础**，然后 RL（在损失施加方式上有很多相似性质）帮助模型在**难得多的问题上学习与适应**。
- 他认为今天**很多模型、尤其是小模型，只靠 SFT 就能比人们以为的走得更远**；但话说回来，**RL 在 2026 年是非常大的事**。

### 5.4 损失函数的相似性是真实的，但有一个巨大差别

![所有损失函数的相似性非常真实](slides/11_loss_similarities.webp)

投影片要点：

- **是的**——两种更新共享核心项；在精选（curated）目标上，**SFT 是「全正（all-positive）」的特例**（**DPO** 也能证明同样的事）。正是这种共享的代数结构推动了 **iw-SFT**（Qin & Springenberg, 2025）、**DFT**（Wu et al., 2025）以及**统一视角（unified-view）**论文（Lv et al., 2025）。
- **一个巨大差别：负梯度（negative gradients）。** RL 会把**低于基线的样本往下压**——它**从自己的错误中学习**，这是 **SFT 在结构上做不到的**。再加上**在线策略（on-policy）学习**在正则化和微调模型上的力量。
- 数学见 [Lecture 10](https://www.youtube.com/watch?v=IwpYxANrpUs)。

口播：进入后训练领域后会发现，**所有损失函数的形式都非常相似**：都作用于 **log 概率**，再加上某个**重加权因子**。可以证明 SFT 是很多东西的特例，也可以证明 DPO 在某些方面和 SFT 非常接近，RL 也一样。特别要点出：**RL 有负梯度**——SFT 只是通过告诉模型正确 token 来展示「该做什么」，**RL 还会告诉模型「不该做什么」**，这一点 SFT 很难做到；再加上前面说的 on-policy 数据。

---

## 6. Q5：内部 traces 训进权重，还是用 ICL？

![Q5 内部 traces 与 ICL](slides/12_q5_traces_icl.webp)

来自 **@Decocoa** 在 Lecture 7 的评论：

> When should in-house traces be learned into the weights rather than handled with in-context learning?

中文大意：什么时候应该把内部（in-house）的 traces 学进权重，而不是用上下文学习（ICL）来处理？

投影片回答：**主要取决于成本、你做多少推理，以及这些改进在金钱上值多少。建立评测来看你现在处在什么位置，但要假设任何有意义的训练工作至少要几百万到几千万（美元）。**

口播：这是个很实际的问题——什么时候决定通过训练把内部专业能力加进模型，什么时候只是用 ICL 给模型提供业务场景的上下文。这是一个**长期存在的取舍**。基本判断：

1. **归结为成本**：性能对你有多重要，以及**用 ICL 能走多远**。
2. 每个人都需要做的：为你的任务**搭一个评测**，看你在这个评测上处于什么位置，再想一想**在这个评测上往上走对你的业务值多少钱**。
3. 只要你的评测处在前沿水平，**任何有意义的训练任务都会花几百万美元**。如果评测上的提升**不值这个钱**，就先别花，**继续用 ICL**。
4. 随着时间推移，**训练价格会下降**，尤其是在**小模型**上；如果你的任务足够简单，那时就该开始考虑训练。
5. 第二个角度：如果任务不太难，把内部数据放进一个**小模型**，这个小模型**可能打败前沿模型**，这可能**非常有价值**——它可能更多是**巨大的成本节省**，而不是性能上的价值提升。

（约 11:46 口播提到屏幕上闪过又消失的某个东西，ASR 作 “code up codex”，听不清，略过。）

口播收尾：这是一个**超级复杂的问题**，可以配案例讲一个小时。听人们实际如何使用、训练这些模型总是很有意思，但他们通常不能说，因为那是业务数据。

---

## 7. Q6：只用蒸馏数据做继续预训练会让模型变差吗？

![Q6 蒸馏数据做继续预训练](slides/13_q6_distillation_cpt.webp)

来自 **@sankalpsingh7150** 在 Lecture 7（合成数据那一讲）的评论。投影片只写了 “From the Lecture 7 comments.”，没有引用评论原文；口播也只复述了标题。

投影片回答：**蒸馏数据作为一个类别，本身并不决定好坏。它取决于教师模型、学生模型、过滤、生成流程等等。我确信人们用合成数据做继续预训练，既做出过失败的模型，也做出过 SOTA 模型。**

口播：这是合成数据里的一个经典问题。

- 如果模型在只用蒸馏数据的数据集上**性能下降**，可能意味着你**没有为正在训练的学生选对教师模型**，也可能意味着**数据管线有问题**，还有很多其他原因。
- 合成数据总是**有好苹果也有坏苹果**。肯定有人把这件事做对了并从中获益，也肯定有人**草率地**做了一套合成数据管线，结果模型变差了。
- **这里没有免费午餐（no free lunch）。**

---

## 8. 结尾

![Thanks for watching](slides/14_thanks.webp)

Nathan：这算是对各种后训练问题的一次**旋风式巡览**。他为快速翻投影片道歉：「我知道大家不喜欢这样，但我做报告时就是这样。」

「感谢观看。**继续提问。**最后几讲很快就会上线，感谢所有正面反馈。」

投影片列出提问渠道：

- Course: [rlhfbook.com/course](https://rlhfbook.com/course)
- Discord: [discord.gg/yz5AwK4gBR](https://discord.gg/yz5AwK4gBR)
- GitHub: [github.com/natolambert/rlhf-book](https://github.com/natolambert/rlhf-book)
- Newsletter: [interconnects.ai](https://www.interconnects.ai/)
- Contact: nathan@natolambert.com

---

## 9. 工程经验

1. **别把后训练想成一条直线**：工业界是**多阶段 + 分叉 + 合并**。即便 OLMo 3 这种「最简单」的开放配方，也有 pretraining → midtraining → long context，再到按变体分叉的 SFT → DPO → RLVR。设计配方时先画出「哪些阶段串行、哪些按领域并行」。
2. **想要「分开训练再合并」，优先看 MOPD**：并行训练领域专家教师（Search / Code / Math / Reasoning / Safety…），再用多教师在线策略蒸馏合并到一个学生。顺序式 Cascade RL（Nemotron-Cascade）**可行但不是常态**。
3. **RLVR 的 KL 惩罚按场景判断**：基础的**数学 / 代码 RLVR** 通常可以去掉（Tülu 3 观察到只学数学、OOD 不退化）；**agentic / 工具使用**场景过度优化形式更多，**正则化在回来**。各家报告并不统一（见 β 对照表），报告「没提 KL」不等于明确去掉。
4. **数据预算不要照搬小模型实验**：大模型样本效率更高，小模型上有用的数据到大模型上可能没用。**每份数据都要验证有性能提升，否则是浪费算力。** 「每阶段 ~1M prompts」是较早时期的经验法则，推理 / agentic 数据每条 completion 更长，token 口径更可靠。
5. **SFT 与 RL 不是二选一**：损失函数形式相似，SFT 是「全正」特例；但 RL 有**负梯度**（压低低于基线的样本）和 **on-policy 数据生成**，无法事先造出那批数据来只做 SFT。小模型可以更多依赖 SFT。
6. **内部 traces 训进权重 vs ICL 是成本决策**：先建任务评测 → 估算提升的业务价值 → 对比训练成本（前沿水平的有意义训练至少**几百万到几千万美元**）。不划算就继续 ICL；关注**小模型**训练降价和「小模型 + 内部数据打败前沿模型」带来的**成本节省**。
7. **合成 / 蒸馏数据没有类别保证**：教师是否匹配学生、过滤、生成流程决定成败。继续预训练后性能下降，先查**教师–学生匹配**和**数据管线**。

---

## 10. 数字核对与口播勘误

| 项目 | 笔记采用 | 说明 |
| --- | --- | --- |
| 时长 | **833 s ≈ 13:53** | yt-dlp `duration` 833；`ffprobe` ≈ 832.9 s |
| 上传日期 | **2026-08-04** | yt-dlp `upload_date` 20260804 |
| 投影片页数 | **16** 页 | Thanks 页页脚 **Lambert 14/16**，其后为 References 15/16、16/16 |
| 章节时间戳 | 00:00 / 00:13 / 04:14 / 05:58 / 08:11 / 11:01 / 12:44 | 以 YouTube 描述为准 |
| Q1 问题出处 | **@mcmc6052**，Lecture 10 评论 | 投影片脚注 |
| Q1 问题中的 “@24:21” | 指 Lecture 10 视频的 24:21 | 读者原话，本笔记未核对该时间点画面 |
| OLMo 3 图 | 论文 Figure 2 “Model Flow for Olmo 3” | 约 01:50–02:20 浏览器演示，**不在 Q&A 3 投影片中** |
| “three score things in the first half” | 听不清 | ASR 原文；图上前半为 Pretraining / Midtraining / Long context，**以屏幕为准** |
| Tülu 3 | 投影片写 **Tülu 3** | ASR 作 “Tool Use 3”（04:51） |
| DeepSeek-R1 与 KL | **投影片「Kept」栏**：GRPO 目标带 β·D_KL 到参考模型 | ASR 作 “but Deep Seek R1 didn't actually talk about it”（05:36），与投影片不一致，**以屏幕为准** |
| Kimi K3 与 KL | 投影片：报告在 RL 目标中从未提到 KL | 口播：“Kimmy's K K3 report” 没怎么谈，「也许 K2 报告里提到了」 |
| GLM-5 | 2026；报告 §3.2 原文 “we remove the KL regularization term to accelerate RL improvement” | 投影片 |
| Q3 「two to three era」 | 疑指 **Tülu 2/3** 时期 | ASR 听写，**以屏幕为准**；投影片 Q3 只写 “This has confounders today…” |
| Q4 提到的 “lecture 11” | 口播 08:18 附近提到 lecture 11，随后说这是 Lecture 10 正则化那一讲 | 可能口播口误或 ASR 误差；**投影片写 “For the math see Lecture 10”**，以屏幕为准 |
| Q5 金额 | **millions or tens of millions** | 投影片与口播一致（口播：“millions of dollars”） |
| Q5 “code up codex” 闪屏 | 略过 | ASR 听不清，非投影片内容 |

**ASR / 口播常见糊词（对照屏幕，勿照抄字幕）**：**Tülu 3**（“Tool Use 3”）、**Kimi K3**（“Kimmy's K K3”）、**Finbarr**（“Finbar”）、**Cascade RL**（“cascader RL”）、**OLMo 3**、**MiMo-V2-Flash**、**Nemotron-Cascade**、**DAPO**、**Skywork OR-1**、**Magistral**、**Open-Reasoner-Zero**、**iw-SFT**、**DFT**、**MOPD**。

---

## 11. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=6StK9ttLNbQ |
| 本集投影片 | https://rlhfbook.com/teach/course/qa-03/ |
| Conversation 1（与 Finbarr Timbers，MOPD） | https://www.youtube.com/watch?v=sbXEPxIazqY |
| Lecture 10：Regularization in RL, Why RL Generalizes, and Why SFT Forgets | https://www.youtube.com/watch?v=IwpYxANrpUs |
| Tülu 3 405B 博文 | https://allenai.org/blog/tulu-3-405B |
| MiMo-V2-Flash | https://arxiv.org/abs/2601.02780 |
| MOPD | https://arxiv.org/abs/2606.30406 |
| Nemotron-Cascade | https://arxiv.org/abs/2512.13607 |
| Nemotron-Cascade 2 | https://arxiv.org/abs/2603.19220 |
| GLM-5 报告 | https://arxiv.org/abs/2602.15763 |
| Kimi K3 技术报告 | https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf |
| 课程 / 书 / Discord | https://rlhfbook.com/course · https://rlhfbook.com/ · https://discord.gg/yz5AwK4gBR |
| Interconnects | https://www.interconnects.ai/ |
