# Direct Preference Optimization (DPO) and Friends｜Post-Training Course, Lecture 6 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（为何 DPO 重要、从 RLHF 目标闭式求解最优策略、隐式奖励、接上 Bradley-Terry、DPO 损失与梯度、likelihood displacement、IPO/cDPO/ODPO/ORPO/SimPO、实现细节与今日定位）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Direct Preference Optimization (DPO) and Friends \| Post-Training Course, Lecture 6** |
| 视频 | https://www.youtube.com/watch?v=6g6b4gvO-y0 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 9**） |
| 时长 | **约 42:45**（yt-dlp `duration` **2564 s**） |
| 上传日期 | **2026-06-15**（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/53*） |
| 对应书章 | **Chapter 8**（Direct Alignment Algorithms / DPO） |
| 官方投影片 | HTML：[lec6-chap8-dpo](https://rlhfbook.com/teach/course/lec6-chap8-dpo/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec6-chap8-dpo/slides.pdf)（**53** 页） · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec6-chap8-dpo.md) |
| 相关资源 | [RLHF Book](https://rlhfbook.com/) · [课程页](https://rlhfbook.com/course) · [代码 `code/direct_alignment/`](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro: Why DPO is a big deal |
| 08:01 | Derivation P1/4: Deriving the optimal policy |
| 19:19 | Derivation P2/4: Recovering the reward from the policy |
| 21:11 | Derivation P3/4: Connecting to Bradley-Terry preference |
| 24:23 | Derivation P4/4: The loss function and gradient |
| 30:16 | DPO weaknesses and likelihood displacement |
| 33:30 | A zoo of direct alignment algorithms (IPO, ORPO, SimPO) |
| 36:11 | DPO Implementation details |
| 40:33 | Where does DPO stand today? |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp + deno 拉取 `video.en.srt`；TubeAlfred 本回合额度不足未用）。ASR 常把 **RLHF** 听成 “RHF”、**Zephyr** 听成 “Zephr”、**Mistral** 听成 “Visceral”、**Tülu** 听成 “Tulu”、**Vicuna** 听成 “Vikuna”、**CarperAI / TRLX** 听成 “Karper / TRLX”、**DPO** 偶发成 “DBO / GPO”、**SFT** 听成 “ST” 等。术语、公式、页码与数字 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 6（Chapter 8）。不含 Lecture 2 的奖励建模全文，也不含 Lecture 7 的合成数据 / Constitutional AI 正文。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。推导动画页取每段 **最终完整公式** 的那一帧；页脚常见 **Lambert *n*/53**。讲者口播曾说梯度页可能有笔误、会改源投影片——**成片后的官方 PDF/HTML 已是修订后的形式**（见勘误）。

---

## 目录

1. [开场：为什么还要学 DPO](#1-开场为什么还要学-dpo)
2. [DPO 为什么是大事](#2-dpo-为什么是大事)
3. [本集承诺与四步计划](#3-本集承诺与四步计划)
4. [DPO 在管线里的位置](#4-dpo-在管线里的位置)
5. [一眼看终点：最优策略与损失](#5-一眼看终点最优策略与损失)
6. [P1：从 RLHF 目标推出最优策略](#6-p1从-rlhf-目标推出最优策略)
7. [P2：从策略反解隐式奖励](#7-p2从策略反解隐式奖励)
8. [P3：接到 Bradley-Terry](#8-p3接到-bradley-terry)
9. [P4：DPO 损失与梯度](#9-p4dpo-损失与梯度)
10. [推导小结](#10-推导小结)
11. [弱点：likelihood displacement 与 β](#11-弱点likelihood-displacement-与-β)
12. [DAA 动物园：IPO / cDPO / ODPO / ORPO / SimPO](#12-daa-动物园ipo--cdpo--odpo--orpo--simpo)
13. [实现其实很简单](#13-实现其实很简单)
14. [合成偏好与离线 vs 在线](#14-合成偏好与离线-vs-在线)
15. [今天 DPO 站在哪里](#15-今天-dpo-站在哪里)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：为什么还要学 DPO

![Lecture 6 标题页](slides/01_title.webp)

Nathan 开场：这是配套 RLHF Book 的 **Lecture 6**，主题是 **Direct Preference Optimization（DPO）及其同类算法**。本集 **偏数学**，但他认为：很多人急着冲进 **RL / agentic RL**，若跳过 DPO，会漏掉后训练故事与实践的一大块——DPO 仍是理解「有哪些工具能改模型」的关键一课。

页脚与课程页标明：对应书 **Chapter 8 · Direct Alignment Algorithms**。

---

## 2. DPO 为什么是大事

![Why DPO was and is such a big deal](slides/02_why_dpo_big_deal.webp)

**时间线与影响（口播 + 投影片）**：

- **2023 年 5 月**：Rafailov 等人放出 DPO 论文。当时开源侧大量「对齐」其实只是在早期 Llama 上做 **SFT**（Alpaca、Vicuna 等）；完整 **RLHF** 管线（开源工具 + 规模化模型）多数 **翻车**，相对成功的例子口播提到 **CarperAI 的 TRLX**，但整体仍很难做严肃后训练。
- DPO 成为让后训练 **可及性大幅提升** 的催化剂——相对今天人人谈 **RLVR**，2023–2024 那一波 DPO 迭代奠定了领域的问题设定与「玩具问题」。
- 重要细节：论文 5 月出，但开源社区真正在真实模型上跑通，大约还有 **约五个月** 的空窗——即便方法很简单，仍要找到合适数据与超参。
- Nathan 当时从 Hugging Face 转向 AI2，参与了两路示范：
  - **Zephyr-β**（Hugging Face，约 7B，基于 **Mistral**）：开源对齐里明显更强的一档，带动大量应用；
  - **Tülu 2**：开源侧较早放出用 DPO 训的 **70B** 级模型。
- 两边合在一起证明：**相对纯 SFT，DPO 是真增益**；随后 2024 年社区疯狂改 DPO 变体， intellectually 很兴奋。他个人判断：长期看 **各类 DPO 变体的历史影响可能不如 RL 方法**，但当时它让研究社区 **对齐到同一类问题** 上继续推 SOTA。
- **术语**：他把「在静态成对偏好数据上、像 DPO 那样直接训」的一族算法叫 **Direct Alignment Algorithms（DAAs）**。名字没怎么流行开，但书里仍沿用。

![The DPO debate meme](slides/03_dpo_debate_meme.webp)

放出时引发激烈的 **「DPO vs RL」** 辩论（梗图致谢 Tom Goldstein）。本集后半会回到：离线 DAA 更简单，在线 RL 往往天花板更高。

---

## 3. 本集承诺与四步计划

![This lecture outline](slides/04_this_lecture.webp)

**DPO 的承诺**：

- **没有**单独的奖励模型；
- **没有**强化学习外环；
- 只有一个在偏好对上 **直接可微** 的损失。

**推导四步**（整集骨架）：

1. 解 RLHF 目标，得到 **最优策略** 的闭式；
2. **反解**：用策略写出奖励；
3. 代入 **Bradley-Terry** 偏好模型；
4. 读出 **DPO 损失** 与其 **梯度**。

论文副标题印象：**“Your Language Model is Secretly a Reward Model”**（Rafailov et al., 2023）。

---

## 4. DPO 在管线里的位置

![Where DPO sits in the pipeline](slides/05_pipeline.webp)

经典 RLHF 三块：

1. 收集人类偏好对；
2. 训奖励模型 \(r_\phi(x,y)\)；
3. 在 KL 惩罚下用 RL（如 PPO）相对 \(r_\phi\) 优化策略。

**DPO 把第 2、3 步压成一个「类监督」损失。**

本集要证明的核心直觉：

> **最优 RLHF 策略与奖励模型是同一对象的两种视角**——知道一个，就能闭式写出另一个。

因此可以直接在偏好上训策略。现代后训练会多轮反馈与优化；DPO 只是循环里 **可互换的优化器之一**（投影片下半有复杂管线图）。

---

## 5. 一眼看终点：最优策略与损失

![DPO at a glance](slides/06_at_a_glance.webp)

整条推导最终落在两个对象上。

**最优策略**（RLHF 闭式解）：

\[
\pi^{*}(y\mid x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\exp\!\Big(\frac{1}{\beta} r(x,y)\Big).
\]

**DPO 损失**（真正拿去训的）：

\[
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_c\mid x)}{\pi_{\mathrm{ref}}(y_c\mid x)}-\beta\log\frac{\pi_\theta(y_r\mid x)}{\pi_{\mathrm{ref}}(y_r\mid x)}\Big)\Big].
\]

实践里往往就几行：

```python
pi_logratios  = policy_chosen_logps  - policy_rejected_logps
ref_logratios = reference_chosen_logps - reference_rejected_logps
logits = pi_logratios - ref_logratios
losses = -F.logsigmoid(beta * logits)
```

中间推导回答的是：**为什么这就是对的损失。**

---

## 6. P1：从 RLHF 目标推出最优策略

![Section break: Deriving the optimal policy](slides/07_section_p1.webp)

### 6.1 从熟悉的 RLHF 目标出发

![Start with the RLHF optimization problem](slides/08_rlhf_objective.webp)

\[
\max_{\pi}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi}\big[r(x,y)\big]-\beta\,\mathcal{D}_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}}).
\]

目标：找到解这个式子的 \(\pi\)——**但不用跑 RL**。\(\beta\) 控制相对参考策略能偏多远。

### 6.2 把 KL 折进期望

![Fold the KL into the expectation](slides/09_fold_kl.webp)

用定义 \(\mathcal{D}_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})=\mathbb{E}_{y\sim\pi}[\log\frac{\pi}{\pi_{\mathrm{ref}}}]\)，写成：

\[
\max_{\pi}\ \mathbb{E}\Big[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\Big]
=\max_{\pi}\Big(\mathbb{E}[r]-\beta\,\mathbb{E}\big[\log\tfrac{\pi}{\pi_{\mathrm{ref}}}\big]\Big).
\]

### 6.3 改成最小化并整理

![Flip to a minimization](slides/10_flip_minimization.webp)

乘 \(-1\)（max→min），再除以 \(\beta\) 合并：

\[
\min_{\pi}\ \mathbb{E}\Big[\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}-\frac{1}{\beta} r(x,y)\Big].
\]

### 6.4 收成单个对数比

![Fold into one log-ratio](slides/11_fold_log_ratio.webp)

用 \(\tfrac{1}{\beta}r=\log e^{r/\beta}\)：

\[
\min_{\pi}\ \mathbb{E}\Big[\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\,e^{r(x,y)/\beta}}\Big].
\]

白话：现在是在拿 \(\pi\) 去对齐 **「参考策略按奖励重加权」** 的目标 \(\pi_{\mathrm{ref}} e^{r/\beta}\)。若分母已是合法分布 \(q\)，这个 min 就是 \(\mathcal{D}_{\mathrm{KL}}(\pi\|q)\)，由 **Gibbs 不等式** 在 \(\pi=q\) 时精确取 0。

### 6.5 配分函数 \(Z(x)\)

![Introduce the partition function Z(x)](slides/12_partition_z.webp)

问题：\(\pi_{\mathrm{ref}} e^{r/\beta}\) **对 \(y\) 求和未必为 1**，不是分布。用配分函数归一化：

\[
Z(x)=\sum_{y}\pi_{\mathrm{ref}}(y\mid x)\exp\!\big(\tfrac{1}{\beta} r(x,y)\big)
\quad\text{（依赖 }x\text{ 与 }r\text{，不依赖 }\pi\text{）}.
\]

于是 \(q(y\mid x)=\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)e^{r/\beta}\) 合法，目标成为真正的 KL。

### 6.6 把 \(Z(x)\) 写进目标，再认成 KL

![Revisiting the objective with Z(x)](slides/13_objective_with_z.webp)

![Turn the objective into a KL](slides/14_objective_as_kl.webp)

整理后目标等价于 \(\mathcal{D}_{\mathrm{KL}}(\pi\|q)\) 再加一项 **与 \(\pi\) 无关** 的 \(\log Z(x)\)（最小化时可丢掉）。

### 6.7 Gibbs → 闭式最优策略

![Apply Gibbs inequality to read off pi star](slides/15_gibbs_optimal_policy.webp)

**Gibbs 不等式**：\(\mathcal{D}_{\mathrm{KL}}(\pi\|q)\ge 0\)，等号 **当且仅当** \(\pi=q\)。因此最优策略就是：

\[
\boxed{\ \pi^{*}(y\mid x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\exp\!\Big(\frac{1}{\beta} r(x,y)\Big)\ }.
\]

口播强调：配分函数看着吓人，但后面接到成对偏好时会 **成对相消**——先忍一下。

---

## 7. P2：从策略反解隐式奖励

![Section break: Recovering the reward](slides/16_section_p2.webp)

![Invert pi for the implicit reward](slides/17_invert_reward.webp)

从 \(\pi^{*}\) 两边取 \(\log\)、拆积、整理 \(r^{*}\)：

\[
r^{*}(x,y)=\beta\log\frac{\pi^{*}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
\]

这就是副标题的含义：**语言模型（相对参考模型的 log-ratio）偷偷就是一个奖励模型**。口播：对齐后的策略相对对齐前（常为 SFT）参考模型，就能算出隐式奖励；后面接到偏好数据后 \(Z(x)\) 会消掉。

---

## 8. P3：接到 Bradley-Terry

![Section break: Bradley-Terry](slides/18_section_p3.webp)

![Recall the Bradley-Terry model](slides/19_bradley_terry.webp)

成对偏好是奖励上的 softmax（见 Lecture 2 / 书 Chapter 5）：

\[
p^{*}(y_1\succ y_2\mid x)=\frac{\exp(r^{*}(x,y_1))}{\exp(r^{*}(x,y_1))+\exp(r^{*}(x,y_2))}.
\]

口播：原则上可用其他偏好模型实现「DPO 风格」算法；**Bradley-Terry 是最常用的那一个**。

### 代入并消去 \(Z(x)\)

![Substitute then cancel Z(x)](slides/20_substitute_cancel_z.webp)

把 \(r^{*}=\beta\log\frac{\pi^{*}}{\pi_{\mathrm{ref}}}+\beta\log Z\) 代入后，每一项都带同一因子 \(Z(x)^{\beta}\)，**成对相消**。棘手的配分函数消失。

### 化成 sigmoid

![Divide through to a sigmoid](slides/21_divide_sigmoid.webp)

令 \(\Delta_i=\beta\log\frac{\pi^{*}(y_i\mid x)}{\pi_{\mathrm{ref}}(y_i\mid x)}\)，再乘 \(e^{-\Delta_1}\)：

\[
\boxed{\ p^{*}(y_1\succ y_2\mid x)=\sigma\Big(\beta\log\frac{\pi^{*}(y_1\mid x)}{\pi_{\mathrm{ref}}(y_1\mid x)}-\beta\log\frac{\pi^{*}(y_2\mid x)}{\pi_{\mathrm{ref}}(y_2\mid x)}\Big)\ }.
\]

**两个 log-ratio 之差再过 sigmoid**——Bradley-Terry 里奖励的位置，现在由策略占据。\(y_1\)≈chosen，\(y_2\)≈rejected。

---

## 9. P4：DPO 损失与梯度

![Section break: loss and gradient](slides/22_section_p4.webp)

### 9.1 损失：观测偏好的负对数似然

![The DPO loss](slides/23_dpo_loss.webp)

数据里观测到 \(y_c\succ y_r\)。要让模型认为该偏好 **更可能** → 最大化 \(\log p\)，等价于最小化 NLL：

\[
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\mathbb{E}_{(x,y_c,y_r)\sim\mathcal{D}}\big[\log p(y_c\succ y_r\mid x)\big].
\]

代入上面的 sigmoid（并把 \(\pi^{*}\) 换成可训的 \(\pi_\theta\)）：

\[
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_c\mid x)}{\pi_{\mathrm{ref}}(y_c\mid x)}-\beta\log\frac{\pi_\theta(y_r\mid x)}{\pi_{\mathrm{ref}}(y_r\mid x)}\Big)\Big].
\]

**可直接反传——无奖励模型、无采样、无 RL 环。**

口播提醒：后训练里你实现的是 **损失**；PyTorch 等在 `backward` 时自动给出梯度。但仍应理解梯度在干什么。

### 9.2 梯度在做什么

![The DPO gradient](slides/24_dpo_gradient.webp)

令 \(u=\beta\log\frac{\pi_\theta(y_c)}{\pi_{\mathrm{ref}}(y_c)}-\beta\log\frac{\pi_\theta(y_r)}{\pi_{\mathrm{ref}}(y_r)}\)（sigmoid 内项）。链式法则与 \(\sigma'(u)=\sigma(u)(1-\sigma(u))\)、以及 \(1-\sigma(u)=\sigma(-u)\) 后，得到紧凑形式。最终可写成（官方投影片终稿）：

\[
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}=-\beta\,\mathbb{E}\Big[w\cdot\big(\nabla_\theta\log\pi_\theta(y_c\mid x)-\nabla_\theta\log\pi_\theta(y_r\mid x)\big)\Big],
\]

其中权重 \(w=\sigma\big(r_\theta(x,y_r)-r_\theta(x,y_c)\big)\)（用隐式奖励记号）。

**读梯度的三块**：

1. **权重 \(w\in(0,1)\)**：模型越「排错序」（rejected 的隐式奖励高于 chosen），\(w\) 越大 → 更新步越大；
2. **括号里的梯度差**：抬高 \(y_c\) 的 token 似然、压低 \(y_r\)；
3. **\(\beta\)**：缩放步长，在「排对序」与「别离 \(\pi_{\mathrm{ref}}\) 太远」之间权衡（承接 RLHF 目标里的 KL）。

口播还强调：对 \(\theta\) 求导时 **\(\pi_{\mathrm{ref}}\) 冻结**，其 log 项在 \(\nabla u\) 里消失；推导时盯紧 chosen/rejected 的正负号位置。

---

## 10. 推导小结

![Recap: The DPO derivation](slides/25_recap_derivation.webp)

一条链：

| 步骤 | 结果 |
| --- | --- |
| 目标 | \(\max\mathbb{E}[r]-\beta\,\mathrm{KL}(\pi\|\pi_{\mathrm{ref}})\) |
| ⇒ 最优策略 | \(\pi^{*}\propto\pi_{\mathrm{ref}}\exp(r/\beta)\) |
| ⇒ 隐式奖励 | \(r^{*}=\beta\log\frac{\pi^{*}}{\pi_{\mathrm{ref}}}+\beta\log Z\) |
| ⇒ Bradley-Terry | \(p^{*}=\sigma(r^{*}(y_1)-r^{*}(y_2))\)（\(Z\) 消去） |
| ⇒ DPO 损失 | \(-\log\sigma(\beta\log\frac{\pi_\theta(y_c)}{\pi_{\mathrm{ref}}(y_c)}-\beta\log\frac{\pi_\theta(y_r)}{\pi_{\mathrm{ref}}(y_r)})\) |

**奖励模型从未单独建出来——它一直藏在策略里。**

---

## 11. 弱点：likelihood displacement 与 β

![Section: weaknesses and practice](slides/26_section_practice.webp)

### 11.1 Chosen 概率也可能下降

![Likelihood displacement](slides/27_likelihood_displacement.webp)

DPO 损失只关心 chosen 与 rejected **log-ratio 的间隔（margin）**，不关心绝对值。因此模型可以靠 **把 rejected 压得更快** 来降 loss，同时 **chosen 的绝对概率也在掉**。

- 名称：**likelihood displacement**（Razin et al.；Ren & Sutherland 等）；可能把概率质量推向未覆盖、分布外行为。机制与推导里的 \(Z(x)\) 相关。
- 缓解：在 chosen 上加 **SFT 项**；或用 **Cal-DPO / AlphaPO** 等变体。
- 实跑例子：投影片链到 **Olmo 1B DPO** 的 W&B——margin 变宽，但 chosen log-prob 仍可下漂。

左图：margin 上升；右图：chosen（浅蓝）与 rejected（红）的 log-prob **都在下降**，但 rejected 更陡，间隔仍变大。

### 11.2 \(\beta\) 与「静态 KL」

![The beta parameter and the static KL](slides/28_beta_static_kl.webp)

- **大 \(\beta\)**：紧贴 \(\pi_{\mathrm{ref}}\)，几乎不动；
- **小 \(\beta\)**：敢偏离，容易 **过优化**。

关键对比：DPO 的最终 KL 距离是 **静态的**——给定数据集与选定 \(\beta\)，一步迈向该设定下的「最优解」。在线 RL 则按新鲜采样 batch、样本级 KL 惩罚（有时还有动态 KL 控制器）逐步走。这是 DPO「简单」也「天花板不同」的根源之一。

---

## 12. DAA 动物园：IPO / cDPO / ODPO / ORPO / SimPO

![Zoo of DAAs part 1](slides/29_zoo_daa_1.webp)

每个变体多半是 **改损失一行** 去修某个局限。Nathan 统称 **DAAs**。

**仍带参考模型的几例**：

- **IPO（Identity Preference Optimization）**：弱化对 Bradley-Terry 概率的硬拟合，缓解理论/过拟合担忧；损失是把 log-ratio 与 \(1/(2\beta)\) 的差做平方。
- **cDPO（Conservative DPO）**：原 DPO 论文已讨论——假设标签以概率 \(\varepsilon\) 翻转，软化目标。
- **ODPO（Offset DPO）**：要求 chosen 相对 rejected 超过一个 **与偏好强度相关的偏移 margin**。

![Zoo of DAAs part 2](slides/30_zoo_daa_2.webp)

**干脆丢掉参考模型**：

- **ORPO**：把 odds-ratio 拉向 chosen，直接折进 **SFT 损失**；odds 只依赖 \(\pi_\theta\)，故可无 \(\pi_{\mathrm{ref}}\)。
- **SimPO**：用 **长度归一化** 平均 log-prob 当奖励，再减目标间隔 \(\gamma\)；无参考模型。

口播与投影片共识：**算法差异往往远小于基座模型与数据**；论文仍大量做算法微调，实际变体远多于这两页。

---

## 13. 实现其实很简单

![Implementation is genuinely simple](slides/31_implementation.webp)

训练时 **不生成**、**不另训奖励模型**。核心仍是前面的几行 logsigmoid。

**实用技巧（投影片）**：\(\pi_{\mathrm{ref}}\) 冻结 → **预计算并缓存其 log-prob**，峰值显存可降约 **50%**。参考实现：课程代码目录 `code/direct_alignment/`。

口播呼应：正因实现短，2023–2024 开源社区才得以快速实验；但「简单」不等于「随便套数据就能到 frontier」。

---

## 14. 合成偏好与离线 vs 在线

![DAAs work with synthetic preference data](slides/32_synthetic_prefs.webp)

DAA 需要的是 **反馈数据**，不一定是人类反馈——**AI 反馈同样好用**。

- 现代 DPO 大多用强模型打的偏好。开源合成偏好里，**UltraFeedback** 是早期重要公开集，推动 DPO 浪潮；其后 **Tülu 3、SmolLM 2** 等有更大合成反馈配方。
- **On-policy 数据**（部分 completion 来自正在调的模型）有助于对比损失对准正确 token 空间（Tülu 3 专门研究过）。
- **Delta Learning**（口播/投影片：Geng 等）：chosen 与 rejected 之间的 **差距** 往往比「谁生成的」更重要（例：Qwen3-32B chosen vs Qwen3-0.6B rejected）；**Olmo 3** 用过这类想法。

![DPO vs RL: Offline vs online](slides/33_offline_vs_online.webp)

| | DPO / 其他 DAA | PPO 等在线策略梯度 |
| --- | --- | --- |
| 数据 | 事先固定的离线集 | 训练中现采 completion，再用 RM 打分 |
| 工程 | 更简单、更稳、改数据迭代快 | 算力与工程更重（内存里常要多模型） |
| 上限 | 受数据集 **覆盖** 限制，峰值常略低 | 可探索新区域，文献里峰值往往更高 |

2024 年一批 **DPO vs PPO/RL** 研究（投影片引用 Ivison、Xu、Tajwar 等）多数结论：**RL 略好**——Nathan 认为这是真结论。

---

## 15. 今天 DPO 站在哪里

![Where does this leave us today](slides/34_where_today.webp)

问题：很多模型用过 DPO、它又这么简单，为何在 **frontier** 叙事里出现得少？

![Hypotheses for DPO's role today](slides/35_hypotheses_today.webp)

**仍在用 DPO（或近亲）的近例（投影片日期）**：

- **Olmo 3**（2025-11）/ **SmolLM 3**（2025-07）：SFT 后在推理轨迹上做 DPO，简单管线提点；
- **NVIDIA Nemotron 3**（2025-12）：*Mixed Preference Optimization*——离线阶段把 DPO 与 Binary Classifier Optimization 混在一起，数据由生成式奖励模型打分；
- **Liquid AI LFM2**（2025-11）：在半在线数据上做长度归一化 DPO，再接最终 **RLVR**。

**Nathan 的判断（口播 + 投影片）**：

- DPO 很适合 **配方「怪」、蒸馏很重** 的设定（如 Olmo：分布更尖、多教师数据）；
- 其他设定也能用，但多数有资源的实验室会投向峰值更高的路径；
- **TLDR：DPO 是通向「好/扎实模型」的路，但通常不是「最好模型」的路**；数据与配方越干净、工程投入越大，越可能改走更集成的 RL。对理解后训练而言，DPO **仍然必学**。

收尾：后续讲座继续；欢迎在视频下提问，他会在下一轮 Q&A 回答；课程按夏季分几批发。

![References 1](slides/36_references_1.webp)

![References 2](slides/37_references_2.webp)

---

## 16. 工程经验

1. **先搞清闭式最优策略再写代码**：实现只有几行，但 \(\pi^{*}\propto\pi_{\mathrm{ref}}e^{r/\beta}\) 与「隐式奖励 = \(\beta\) log-ratio」决定了你在优化什么。
2. **缓存参考模型 log-prob**：\(\pi_{\mathrm{ref}}\) 冻结，预计算可明显降显存；别每个 step 白跑一遍参考前向。
3. **盯住 chosen 绝对 log-prob，不只盯 margin**：margin 变好但 chosen 概率崩塌 → 警惕 likelihood displacement；考虑加 SFT 项或换 Cal-DPO / AlphaPO 等。
4. **\(\beta\) 当作「静态 KL 预算」来调**：过大不动，过小过优化；与在线 RL 的动态 KL 控制器不是同一物种。
5. **数据与覆盖往往压过算法花活**：UltraFeedback 类合成偏好、on-policy 混合、Delta Learning（拉大 chosen/rejected 差距）通常比再发明一个 DAA 更值钱。
6. **离线 DAA vs 在线 RL 按天花板与工程预算选**：快速迭代、资源有限、配方嘈杂 → DPO/DAA；要冲峰值且工程到位 → 偏好进 RL 环。
7. **推导时锁定 chosen/rejected 符号**：梯度权重与 \(\nabla\log\pi(y_c)-\nabla\log\pi(y_r)\) 的顺序弄反，训练会「反着对齐」。
8. **口播笔误以官方幻灯为准**：录制时 Nathan 曾怀疑梯度页 β 重复；以修订后的 PDF/HTML 公式实现。

---

## 17. 数字核对与口播勘误

| 主题 | 口播 / ASR | 以屏幕 / 官方材料为准 |
| --- | --- | --- |
| 课程名 | “RHF and becoming post training” | **RLHF / Post-Training Course** |
| 论文时间 | May 2023 | 与投影片一致：**2023-05** 前后放出 |
| 开源跑通空窗 | “about a five-month gap” | **约五个月**（口播）；落到开源标杆约 2023 秋 |
| Zephyr | “Zephr … Visceral” | **Zephyr-β**，基座 **Mistral** |
| Tülu 2 规模 | “70dB” | **70B** |
| TRLX | “Karper AI” | **CarperAI** 的 **TRLX** |
| Vicuna / Alpaca | “Vikuna”“ST” | **Vicuna**；**SFT** |
| DAA 统称 | 口播强调名字没完全流行 | 书与幻灯仍用 **Direct Alignment Algorithms** |
| 梯度页 β | ~28:05 口播怀疑式子里 **两个 β** 可能笔误，说会改源幻灯 | **官方 lec6 PDF/HTML 终稿**为整理后的单 \(\beta\) 权重形式；实现跟终稿 |
| 括号笔误 | 口播抱怨某条 dash/括号难看 | 以屏幕公式为准 |
| “GPO methods” | ASR | 语境指 **DPO 族 / DAA 变体** |
| “DBO” | 收尾 ASR | **DPO** |
| UltraFeedback / Tülu 3 / SmolLM / Olmo 3 等专名 | ASR 易糊 | 以投影片参考文献页为准 |
| 页数 | — | 官方 PDF **53** 页（页脚 *Lambert n/53*） |
| 时长 | — | **2564 s ≈ 42:44–42:45** |

不确定、且无法从画面核对的数字或从句，一律标 **「以屏幕为准」**，不臆造口播内容。

---

## 18. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=6g6b4gvO-y0 |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML | https://rlhfbook.com/teach/course/lec6-chap8-dpo/ |
| 本集投影片 PDF | https://rlhfbook.com/teach/course/lec6-chap8-dpo/slides.pdf |
| Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec6-chap8-dpo.md |
| 课程总页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 代码 | https://rlhfbook.com/code （`direct_alignment/`） |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| DPO 论文 | Rafailov et al., NeurIPS 2023（“Your language model is secretly a reward model”） |
| Colloquium | https://github.com/natolambert/colloquium |

---

*本笔记仅覆盖 Lecture 6 这一集。字幕为 YouTube 英文 ASR；公式与专名以官方投影片为准。*
