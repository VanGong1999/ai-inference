# Q&A 2: Mastering the Derivations, Running Algorithms at Home & Notation Gotcha's｜Post-Training Course 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Q&A 全部要点（Lecture 7 **KD-as-RL-advantage** 等式勘误、KL 不是 metric、「在家跑算法」资源、Chapter 6 三处记号陷阱、为何 REINFORCE 写梯度而 PPO 写目标）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Q&A 2: Mastering the Derivations, Running Algorithms at Home & Notation Gotcha's \| Post-Train Course** |
| 视频 | https://www.youtube.com/watch?v=gB-bYUECpzE |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 12**） |
| 时长 | **约 14:56**（yt-dlp `duration` **895 s**；本地 `ffprobe` ≈ **895.01 s**） |
| 上传日期 | **2026-07-01**（YouTube `upload_date` **20260701**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/27*） |
| 官方投影片 | HTML：[qa-02](https://rlhfbook.com/teach/course/qa-02/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/qa-02/slides.pdf)（**27** 页；录制画面页脚曾见 **/26**） · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/qa-02.md) |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [library 对比库](https://rlhfbook.com/library) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Schulman [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Derivation fixes |
| 06:10 | Code examples & additional resources |
| 08:08 | Extra RL notation and notes |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 拉取 `en-orig` **json3**；同轮 `en` VTT 曾遇 **HTTP 429**）。ASR 常把专名糊掉（**chrisnota**、**zafstoiano**/zafstojano、**DGX Spark**、**UMass Amherst**、**Rich Sutton / Andy Barto** 等），偶把 **post-training** 听成相近词。术语、公式、页码与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/qa-02/) / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Q&A 2**（约覆盖 Lectures 5–7 一带的勘误与读者问题）。不含 Lecture 7 / Chapter 6 全文推导；但本场对 Lecture 7「KD as RL advantage」、Lecture 0「KL distance」说法、Lecture 2 / Ch 5 Bradley-Terry 推导、Ch 6 记号有纠偏。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/27**。PDF 元数据创建时间约 **2026-11-30**（Asia/Shanghai），晚于 2026-07 录制，可能已含后续修订（如参考文献页）。口播中 Nathan 会切到 GitHub / Schulman 博文 / `rlhfbook.com/library` 浏览器；那些演示帧未单独入包，内容以投影片链接为准。

---

## 目录

1. [开场：为何要做这场勘误向 Q&A](#1-开场为何要做这场勘误向-qa)
2. [勘误一：Lecture 7「KD as RL advantage」等式](#2-勘误一lecture-7kd-as-rl-advantage等式)
3. [勘误二：KL 不是「距离」（Lecture 0）](#3-勘误二kl-不是距离lecture-0)
4. [必读：实践中如何估计 KL](#4-必读实践中如何估计-kl)
5. [勘误三：Bradley-Terry 损失推导（Lecture 2 / Ch 5）](#5-勘误三bradley-terry-损失推导lecture-2--ch-5)
6. [在家动手：Suggested Experiments 与 library](#6-在家动手suggested-experiments-与-library)
7. [Chapter 6 记号三连坑](#7-chapter-6-记号三连坑)
8. [为何 REINFORCE 写梯度、PPO 写目标](#8-为何-reinforce-写梯度ppo-写目标)
9. [接下来讲什么](#9-接下来讲什么)
10. [工程经验](#10-工程经验)
11. [数字核对与口播勘误](#11-数字核对与口播勘误)
12. [本场关键链接速查](#12-本场关键链接速查)

---

## 1. 开场：为何要做这场勘误向 Q&A

![Q&A 2 标题页](slides/01_title.webp)

Nathan 开场：这是又一场 **miscellaneous roundup**——把 GitHub issue、Discord、YouTube 评论里「很容易卡死」的推导细节和他自己发现的投影片错误集中讲清楚。目标读者是想 **真正吃透后训练数学**、愿意往深处挖的人；素材大约对应 **Lectures 5–7 一带**（标题页脚注 *Lectures 5-7-ish*）。

![Math corrections 分节](slides/02_math_corrections_break.webp)

本场先进入粉色分节页 **Math corrections!**，再谈资源与 Chapter 6 记号。

---

## 2. 勘误一：Lecture 7「KD as RL advantage」等式

### 2.1 读者指出的问题

![KD-as-RL-advantage 旧式写法](slides/04_kd_advantage_old_slide.webp)

一位细心观众指出 Lecture 7 的 **「KD as an RL advantage」** 页有两处易混：

1. 对单 token 的 \(A_t^{\mathrm{OPD}}\)，若把它写成完整 \(D_{\mathrm{KL}}\)，形式上像缺了 \(\pi_\theta(a_t\mid s_t)\) 乘子（否则应是对整分布的期望）。
2. 第一行的 **负反向 KL** 化简后，第二行 \(\log\pi_T-\log\pi_\theta\) **看起来像前向 KL**，容易读反方向。

旧投影片写的是（屏幕用红框标出那根硬等式）：

\[
A_t^{\mathrm{OPD}}
=
-D_{\mathrm{KL}}\!\bigl(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_T(\cdot\mid s_t)\bigr)
\;{\color{red}=}\;
-\bigl(\log\pi_\theta(a_t\mid s_t)-\log\pi_T(a_t\mid s_t)\bigr)
\]

\[
A_t^{\mathrm{OPD}}
=
\log\pi_T(a_t\mid s_t)-\log\pi_\theta(a_t\mid s_t)
\]

口播强调：问题不在「优势要等于负 KL」这个 **意图**，而在于 **完整 \(D_{\mathrm{KL}}\) 并不等于单 token 的那一项**——KL 的定义是期望，不是「随便拿一个 token 的 log 比」。

### 2.2 正确写法：单样本无偏估计

![KD-as-RL-advantage 修正](slides/05_kd_advantage_fix.webp)

状态 \(s_t\) 上的 **反向 KL** 是对学生策略采样的期望：

\[
D_{\mathrm{KL}}\!\bigl(\pi_\theta(\cdot\mid s_t)\,\|\,\pi_T(\cdot\mid s_t)\bigr)
=
\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}
\bigl[\log\pi_\theta(a_t\mid s_t)-\log\pi_T(a_t\mid s_t)\bigr]
\]

实践中（含 Thinking Machines 的 on-policy distillation 写法）**不会对词表求和**：只取 **一个学生采样 token**，得到无偏估计 \(\hat{D}_{\mathrm{KL}}\)，再取负号当优势：

\[
A_t^{\mathrm{OPD}}
=
-\hat{D}_{\mathrm{KL}}
=
-\bigl(\log\pi_\theta(a_t\mid s_t)-\log\pi_T(a_t\mid s_t)\bigr)
=
\log\pi_T(a_t\mid s_t)-\log\pi_\theta(a_t\mid s_t)
\]

要点（投影片三条）：

- 旧页把完整 \(D_{\mathrm{KL}}\) 与单样本项用硬 **「=」** 连起来；正确说法是 **估计**，只在期望意义下相等。
- 最终 \(\log\pi_T-\log\pi_\theta\) **外形像前向 KL**，但仍是 **反向 KL**：因为采样分布是 **学生** \(a_t\sim\pi_\theta\)。
- 修正后的 Lecture 7 投影片与细节见 [Lecture 7 deck](https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/) · [PR #459](https://github.com/natolambert/rlhf-book/pull/459)。脚注文献：[@lu2025onpolicy]、[@schulman2020klapprox]。

**口播补充**：这正是后训练数学「差一个符号 / 差一个期望」就会悄悄错掉的典型例子；想看讨论细节可去对应 PR。

---

## 3. 勘误二：KL 不是「距离」（Lecture 0）

![KL 不是距离](slides/07_kl_not_distance.webp)

Nathan 在 Lecture 0（以及书里其它地方）多次把 KL 叫成 **「distance」**。读者正确反驳：

> KL **不对称**（\(D_{\mathrm{KL}}(P\|Q)\neq D_{\mathrm{KL}}(Q\|P)\)），且 **不满足三角不等式** —— 因此 **不是 metric**。

他承认：和编辑也争过这个词。在后训练团队里，**「KL distance」** 常被口语化成「模型相对起点变了多少」的 shorthand；技术上它仍是 **divergence**。

信息论提醒：

\[
D_{\mathrm{KL}}(P\|Q)=H(P,Q)-H(P)\ge 0
\]

- \(H(P)\)：按真分布 \(P\) 编码的最短期望码长；\(H(P,Q)\)：却用为 \(Q\) 设计的码去编码 \(P\) 数据的代价。
- 没有码能打败匹配真 \(P\) 的码，故 \(H(P,Q)\ge H(P)\)，KL \(\ge 0\)。它量的是 **额外编码代价**，不是对称距离。

口播还点出文化张力：后训练实践很「野」，而经典 RL 理论极讲究；两边合并时，「distance」这类口语就会反复冒出来。他说自己 **预期这还会一直被吐槽**。

---

## 4. 必读：实践中如何估计 KL

![Schulman KL 近似博文](slides/08_schulman_kl_approx.webp)

RL 里几乎从不算精确 KL，而是从采样 token 估计。Nathan 把 John Schulman 的 **\(k_1/k_2/k_3\)** 笔记标成 **essential lore**：

→ [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html)

口播：代码里常看到 **KL1 / KL2 / KL3**，会按哪个估计更稳来切换；文末有可抄的代码片段。录制中他还短暂打开了该博文页面（约 04:10 一带）。

---

## 5. 勘误三：Bradley-Terry 损失推导（Lecture 2 / Ch 5）

### 5.1 旧推导：逐条样本上的 \(\arg\max\)

![Bradley-Terry 旧推导全表](slides/10_bt_full_derivation.webp)

旧投影片对单个样本 \((x,y_c,y_r)\) 写出：

\[
\begin{aligned}
\theta^*
&= \arg\max_\theta \; P(y_c > y_r \mid x)
&& \text{（有问题的设定：最大化单例概率）} \\
&= \arg\max_\theta \; \frac{\exp(r_\theta(y_c\mid x))}{\exp(r_\theta(y_c\mid x))+\exp(r_\theta(y_r\mid x))}
&& \text{Bradley-Terry} \\
&= \arg\max_\theta \; \sigma\!\bigl(r_\theta(y_c\mid x)-r_\theta(y_r\mid x)\bigr)
&& \text{认出 sigmoid} \\
&= \arg\max_\theta \; \log\sigma(\Delta)
&& \Delta=r_\theta(y_c\mid x)-r_\theta(y_r\mid x) \\
\Rightarrow\quad
\mathcal{L}(\theta)&=-\log\sigma(\Delta)
&& \text{取负号变成损失}
\end{aligned}
\]

页脚问：**单例看起来干净——但训练是在数据集上做的，平均去哪了？**

### 5.2 修正：先取 log，再对数据集求期望（MLE）

![Bradley-Terry 修正](slides/11_bt_correction.webp)

读者指出：最后一步只在 **逐点（pointwise）** 成立。训练是对数据集，且 \(\mathbb{E}[P]\neq\mathbb{E}[\log P]\) —— 必须先对 \(\log\sigma\) 再平均。诚实写法是 **最大似然**：

\[
\theta^*
=
\arg\max_\theta
\mathbb{E}_{(x,y_c,y_r)\sim D}\!\bigl[\log\sigma(\Delta)\bigr]
=
\arg\min_\theta
\mathbb{E}\!\bigl[-\log\sigma(\Delta)\bigr]
\]

- 书与投影片已修：[PR #465](https://github.com/natolambert/rlhf-book/pull/465)
- 来源：[issue #461](https://github.com/natolambert/rlhf-book/issues/461)（**chrisnota**）

口播：这是典型的 **理论→实践** 缝；Nathan 自嘲「对我来说也不容易」。他特别感谢 **Chris**（UMass Amherst 背景；口播称其已获博士）：UMass 是 RL 重镇，**Rich Sutton 与 Andy Barto** 曾在此奠定领域基础——这类反馈质量很高。

---

## 6. 在家动手：Suggested Experiments 与 library

![More learning resources 分节](slides/12_resources_break.webp)

进入粉色分节 **More learning resources**。

### 6.1 「能有编程 / 数学作业吗？」

![Suggested Experiments](slides/14_suggested_experiments.webp)

Nathan：**有**——至少 **五个章节** 在网页版末尾有 *Suggested Experiments*：配套 [`code/`](https://github.com/natolambert/rlhf-book/tree/main/code) 可跑代码，带可拧旋钮和要回答的问题。

| 章 | 实验要点（以屏幕为准） |
| --- | --- |
| [Ch 4 · Instruction tuning](https://rlhfbook.com/c/04-instruction-tuning.html#suggested-experiments) | 对 **OLMo-2-1B** base 做 SFT，观察 base→assistant |
| [Ch 5 · Reward models](https://rlhfbook.com/c/05-reward-models.html#suggested-experiments) | 在 **UltraFeedback** 上训 Bradley-Terry RM，看 reward margin |
| [Ch 6 · Policy gradients](https://rlhfbook.com/c/06-policy-gradients.html#suggested-experiments) | 用 **Qwen3-1.7B** 在 `reasoning-gym` 任务上跑 **GRPO** |
| [Ch 8 · Direct alignment](https://rlhfbook.com/c/08-direct-alignment.html#suggested-experiments) | **DPO / IPO**（离线，**最容易上手**） |
| [Ch 9 · Rejection sampling](https://rlhfbook.com/c/09-rejection-sampling.html#suggested-experiments) | GSM8K：**generate → score → finetune → eval** 全管线 |

**起步建议**：**Ch 8（DPO）** 或 **Ch 4（SFT）**——都离线，不需要 reward-model 服务或 rollout 循环。想核对数学：Lecture 6 的 DPO 推导、Lectures 3–4 的 policy gradient 推导就是「手工作业」。

口播补充：

- 现在人人有 agent，反而更难「把手弄脏」；他没有单独的数学作业集，但这些实验就是默认入口。
- 可用 **spot GPU** 租用，或他自己有一台 **DGX Spark**；重点是熟悉日志、改旋钮、看什么会坏。
- **欢迎 GitHub PR** 讨论如何加数学作业——在「能被 LLM 一键秒杀」的时代仍保持教学意义很难，但值得做。

### 6.2 Interactive library

![rlhfbook.com/library](slides/15_library.webp)

另一个资源：[rlhfbook.com/library](https://rlhfbook.com/library)——同一 prompt 下并排看指令微调 / RLHF 等各阶段 completion。口播：这是 **reasoning 模型之前** 的一批生成；欢迎有人 PR 扩展。适合 **不跑任何东西** 就直观感受 base→assistant→aligned，尤其是已经不好本地跑的历史模型。

---

## 7. Chapter 6 记号三连坑

![RL algorithms & notation 分节](slides/16_rl_notation_break.webp)

进入 **RL algorithms & notation**。Nathan 称 Chapter 6（RL 章）是全书 **最重要的一章**；读者 **chrisnota** 在 [issue #464](https://github.com/natolambert/rlhf-book/issues/464) 指出 **三处** 记号不一致，有的甚至造成轻微事实错误。口播：部分错误可能已进 **纸书**；网页版已修，重印时会改。

![Notation gotchas 总览](slides/17_notation_gotchas.webp)

三连坑：

1. **Reward indexing**
2. **Scalar placement**——advantage 写在梯度里面还是外面？
3. **Trajectory expectation**——loss 的期望到底对什么采样？

### 7.1 Gotcha 1：奖励下标中途漂移

![Reward indexing](slides/18_gotcha1_reward_indexing.webp)

章开头用 **Sutton & Barto** 习惯：\((S_t,A_t)\) 之后的奖励是 \(R_{t+1}\)；后面却悄悄改成 **从 0 起算的** \(r_t\)：

\[
\underbrace{R(\tau)=\sum_{t=0}^{T}\gamma^t R_{t+1}}_{\text{Eq. 24–25：}R_{t+1}\text{，大写}}
\quad\longrightarrow\quad
\underbrace{\sum_{t=0}^{\infty} r_t\;,\quad r_t+\gamma V(s_{t+1})-V(s_t)}_{\text{Eq. 31, 41：}r_t\text{，零下标}}
\]

**修复**：整章统一。该节更贴近 **Schulman** 记号（奖励从零起），全文用小写 \(r_t\)、零下标；Eq. 24–25 应对齐。

口播补充：还有 **小写 \(r\)**（单步转移奖励）vs **大写 \(R(\tau)\)**（整条轨迹、可能带折扣的回报）——别混；讲轨迹回报时写 \(R(\tau)\) 更清楚。

### 7.2 Gotcha 2：advantage 加权 policy gradient 的书写顺序

![Advantage 放到梯度前面](slides/19_gotcha2_advantage_order.webp)

旧写法容易让人以为 \(A\) 也进了求导：

\[
{\color{red}\boxed{\color{red}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\,A^{\pi_\theta}(s_t,a_t)}}
\]

**修复**：把标量 advantage **挪到前面**：

\[
A^{\pi_\theta}(s_t,a_t)\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\]

Advantage 是 **detached 标量**——只缩放 score-function 梯度，**不对它求导**。对 LLM：取 log-prob，对标量 loss 做 `.backward()` 即可。来源：[issue #464 评论](https://github.com/natolambert/rlhf-book/issues/464#issuecomment-4810765949)。

口播自嘲：后面讲「为何有的算法写梯度、有的写目标」时，投影片一度又把 **错误顺序抄回去了**（「copying the same mistake」）——以最新网页 / 书为准。

### 7.3 Gotcha 3：轨迹从哪里来？

![轨迹分布 p_θ](slides/20_gotcha3_trajectory_expect.webp)

两种下标都不严谨：

\[
\underbrace{\mathbb{E}_{\tau}[\cdots]}_{\text{欠定：}\tau\text{ 从哪来？}}
\qquad
\underbrace{\mathbb{E}_{\tau\sim\pi_\theta}[\cdots]}_{\text{不准：}\pi_\theta\text{ 不是轨迹分布}}
\]

**修复**：轨迹分布是 \(p_\theta(\tau)\)——由初始状态、策略 **以及环境动力学** 共同诱导（章内 Eq. 33 已定义）：

\[
\mathbb{E}_{\tau\sim p_\theta(\cdot)}[\cdots],
\qquad
p_\theta(\tau)=d_0(s_0)\prod_t \pi_\theta(a_t\mid s_t)\,P(s_{t+1}\mid s_t,a_t)
\]

\(\pi_\theta\) 只是逐步动作分布；只有 \(p_\theta\) 才是整条轨迹上的分布。

---

## 8. 为何 REINFORCE 写梯度、PPO 写目标

![REINFORCE 梯度 vs PPO 目标](slides/22_grad_vs_obj.webp)

Discord 读者（投影片：**@awais**）问：Chapter 6 里 REINFORCE 写成 **梯度**，PPO 写成 **目标**（Eq. 71 vs 72），为什么？

\[
\begin{aligned}
\nabla_\theta J(\theta)
&=
\mathbb{E}\!\bigl[\nabla_\theta\log\pi_\theta(a\mid s)\,A\bigr]
&& \text{REINFORCE —— \textbf{梯度}} \\[6pt]
J(\theta)
&=
\mathbb{E}_t\!\Bigl[\min\bigl(\rho_t A_t,\;\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\bigr)\Bigr]
&& \text{PPO —— \textbf{目标}}
\end{aligned}
\]

### 8.1 为何不直接写 PPO 的梯度？

![PPO 分段梯度](slides/23_ppo_gradient_piecewise.webp)

Clipped surrogate：

\[
J^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}_t\!\Bigl[\min\bigl(\rho_t A_t,\;\mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\bigr)\Bigr]
\]

梯度 **存在**，但 \(\min\) / \(\mathrm{clip}\) 使它 **分段**：活跃分支上等于 \(\rho_t A_t\,\nabla_\theta\log\pi_\theta\)；一旦 \(\rho_t\) 走出 trust region 的受罚一侧，梯度变为 **零**：

\[
\nabla_\theta J^{\mathrm{CLIP}}
=
\mathbb{E}_t\!\bigl[\mathbb{1}[\text{active branch}]\;\rho_t A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\bigr]
\]

投影片要点：

- 不是「没有闭式」——而是 **分段闭式**，在切换点有不可微折点。
- 写成单一表达式要给每个分支塞 indicator；直接陈述 **目标** 更干净，让 autodiff 选分支。
- **在代码里两者都是一个标量 loss**，再 `.backward()`——区分主要是教学用。

![PPO clip 可视化](slides/24_ppo_clip_viz.webp)

Chapter 6 新增 clip 可视化图（正/负 advantage 两幅；[PR #462](https://github.com/natolambert/rlhf-book/pull/462)，贡献者 **zafstojano**）。口播：维护者把这张图写进书里，比旧版清楚很多。

---

## 9. 接下来讲什么

![课程路线图](slides/25_what_comes_next.webp)

路线图回顾 + 下一步（屏幕加粗第 8 项）：

1. Introduction & training overview — Ch 1–3  
2. IFT, reward models, rejection sampling — Ch 4, 5, 9  
3. RL theory — Ch 6 (Part 1)  
4. RL implementation & practice — Ch 6 (Part 2)  
5. Reasoning — Ch 7  
6. Direct alignment algorithms — Ch 8  
7. Synthetic data — Ch 12  
8. **Preferences & preference data — Chapters 10/11**（口播：正在做 Lecture 8）  
9. … 更短的高级主题讲座  

![Thanks](slides/26_thanks.webp)

结尾：继续用 GitHub / Discord / YouTube 提问；「probably not this week」，但会继续出片。联系方式见投影片：课程站、Discord、GitHub、Interconnects、邮箱。

---

## 10. 工程经验

1. **单 token KL 项 ≠ 完整 \(D_{\mathrm{KL}}\)**：写 OPD / token-level KL penalty 时，明确你用的是 \(\hat{D}_{\mathrm{KL}}\)（对学生采样的无偏估计），不要用硬等号绑到期望定义上。  
2. **方向靠采样分布判定，不靠 \(\log\pi_T-\log\pi_\theta\) 的长相**：同形表达式，若 \(a\sim\pi_\theta\) 仍是 **反向 KL**。  
3. **口语「KL distance」可以，论文/投影片尽量写 divergence**；需要可复现的惩罚项时，读 Schulman 的 \(k_1/k_2/k_3\) 并在代码里可切换。  
4. **偏好模型损失从 MLE 出发**：先 \(\log\sigma\)，再对数据集期望；不要从「最大化单例 \(P\)」直接跳到平均损失。  
5. **在家练手优先离线实验（Ch 8 DPO / Ch 4 SFT）**；再上需要 rollout 的 Ch 6 GRPO / Ch 9 rejection sampling。  
6. **Chapter 6 统一三套记号**：奖励用零下标小写 \(r_t\)；advantage 写在 \(\nabla_\theta\log\pi\) **前面**；轨迹期望写 \(\tau\sim p_\theta\)，不要写 \(\tau\sim\pi_\theta\)。  
7. **教学上 PPO 写 \(J^{\mathrm{CLIP}}\)，实现上仍是 scalar + autodiff**；理解 clip 的「活跃分支 / 梯度变零」比硬背分段梯度公式更重要。  
8. **纸书可能滞后于网页**：以 [rlhfbook.com](https://rlhfbook.com/) 与 GitHub PR 为准；发现推导缝就开 issue——本场几乎全是读者纠出来的。

---

## 11. 数字核对与口播勘误

| 项目 | 笔记采用 | 说明 |
| --- | --- | --- |
| 时长 | **895 s ≈ 14:56** | 与任务说明一致；`ffprobe` ≈ 895.01 s |
| 投影片页数 | PDF **27** 页 | 录制画面页脚曾见 **Lambert n/26**；当前 PDF/HTML 为 **27**（含参考文献等后续页） |
| 章节时间戳 | 00:00 / 06:10 / 08:08 | 以 YouTube 描述为准 |
| OPD 优势修正 | 估计 \(\hat{D}_{\mathrm{KL}}\) + 采样 \(a_t\sim\pi_\theta\) | 以屏幕与 [PR #459](https://github.com/natolambert/rlhf-book/pull/459) 为准；勿把旧硬等号带回 Lecture 7 笔记 |
| BT 推导 | \(\mathbb{E}[\log\sigma]\) MLE | [issue #461](https://github.com/natolambert/rlhf-book/issues/461) / [PR #465](https://github.com/natolambert/rlhf-book/pull/465)；符号 \((y_c,y_r)\) 以屏幕为准（亦常见 \(y_w,y_l\)） |
| Ch 6 三坑 | indexing / scalar 顺序 / \(p_\theta(\tau)\) | [issue #464](https://github.com/natolambert/rlhf-book/issues/464) |
| PPO 图 | PR **#462**，**zafstojano** | 口播称维护者加入；ASR 可能糊成人名，以 GitHub 为准 |
| Schulman 文 | [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html) | 口播约 03:53 起推荐；约 04:10 打开页面 |
| Suggested Experiments 起步 | **Ch 8 或 Ch 4** | 以屏幕为准 |
| Ch 6 实验模型 | **Qwen3-1.7B** + `reasoning-gym` + **GRPO** | 以屏幕为准；ASR 易糊 |
| 「KL distance」出现位置 | 投影片写 **Lecture 0** | 口播也提书中其它处；以屏幕标题为准 |
| 下一讲 | **Preferences / Ch 10–11**（口播称 Lecture 8） | 以本场路线图为准 |

**ASR / 口播常见糊词（对照屏幕，勿照抄字幕）**：**chrisnota**、**zafstojano**、**DGX Spark**、**UMass Amherst**、**Sutton / Barto**、**GRPO**、**Qwen3**、**OLMo-2**、**UltraFeedback**、**reasoning-gym**、**IPO**、**GSM8K**。不确定处标 **「以屏幕为准」**。

---

## 12. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=gB-bYUECpzE |
| 本集投影片 | https://rlhfbook.com/teach/course/qa-02/ |
| Lecture 7（OPD / 合成数据） | https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/ |
| Thinking Machines OPD 博文 | https://thinkingmachines.ai/blog/on-policy-distillation |
| Schulman KL 近似 | http://joschu.net/blog/kl-approx.html |
| Suggested Experiments（Ch 4/5/6/8/9） | 见上文各章锚点 |
| 对比 completion library | https://rlhfbook.com/library |
| 代码仓库 | https://github.com/natolambert/rlhf-book/tree/main/code |
| 相关 PR / issue | [#459](https://github.com/natolambert/rlhf-book/pull/459) · [#461](https://github.com/natolambert/rlhf-book/issues/461) · [#462](https://github.com/natolambert/rlhf-book/pull/462) · [#464](https://github.com/natolambert/rlhf-book/issues/464) · [#465](https://github.com/natolambert/rlhf-book/pull/465) |
| 课程 / 书 / Discord | https://rlhfbook.com/course · https://rlhfbook.com/ · https://discord.gg/yz5AwK4gBR |
| Interconnects | https://www.interconnects.ai/ |

