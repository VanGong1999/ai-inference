# Understanding Policy Gradient Algorithms for RL on LLMs｜Post-Training Course, Lecture 3 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（为何要做 RL、策略梯度直觉与推导、把 RLHF 接到语言模型、REINFORCE / RLOO、PPO 与 GAE、GRPO / GSPO / CISPO）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Understanding Policy Gradient Algorithms for RL on LLMs \| Post-Training Course Lecture 3** |
| 视频 | https://www.youtube.com/watch?v=K_Sj_-1BUMM |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 5**；课程页上对应 Lecture 3） |
| 时长 | **约 57:35**（本地 `ffprobe` **3455.27 s**） |
| 上传日期 | **2026-04-14**（YouTube / TubeAlfred） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；幻灯片页脚 *Lambert n/95*） |
| 官方投影片 | https://rlhfbook.com/teach/course/lec3-chap6-p1/ （[PDF](https://rlhfbook.com/teach/course/lec3-chap6-p1/slides.pdf) · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec3-chap6-p1.md)） |
| 对应书章节 | **Chapter 6, Part 1**（RL Motivation & Math；下一集 Lecture 4 讲实现） |
| 课程页 | https://rlhfbook.com/course · 书站 https://rlhfbook.com/ · 代码 https://rlhfbook.com/code · 速查表 https://rlhfbook.com/rl-cheatsheet |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro & Why RL Matters |
| 06:04 | Policy Gradients: Core Intuitions & Math |
| 25:38 | Wiring RLHF for Language Models |
| 28:38 | REINFORCE & RLOO |
| 34:18 | Proximal Policy Optimization (PPO) |
| 50:04 | GRPO & Modern Variants |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（经 TubeAlfred 拉取；yt-dlp 直下字幕遇 HTTP **429**）。ASR 常把 **Ψ（Psi）** 听成 “side”、**CISPO** 听成 “SISPO / Sis Bot”、**RLOO** 听成 “ARLU”、**GRPO** 听成 “GPO”、**vLLM** 听成 “VL RM”、**Tülu 3** 听成 “2D3”、**rlhfbook.com/code** 听成 “rlhf.com/code” 等。术语与公式 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集（Chapter 6 Part 1：策略梯度数学与算法族谱）。不含 Lecture 4 实现细节、后续 Reasoning / DPO 专讲正文。

**画面说明**：截图均为源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）。左侧为完整幻灯片，右侧为讲者摄像头小窗；上下有源片自带的黑色 letterbox，与既有课程笔记一致保留。页脚常见 **Lambert *n*/95**。

---

## 目录

1. [开场：本集在课程中的位置](#1-开场本集在课程中的位置)
2. [为何 RL 特别有用（常被低估的好处）](#2-为何-rl-特别有用常被低估的好处)
3. [Scaling RL 时代与 RLVR](#3-scaling-rl-时代与-rlvr)
4. [Classical RL vs RLHF](#4-classical-rl-vs-rlhf)
5. [记号与把 LM 看成 episodic MDP](#5-记号与把-lm-看成-episodic-mdp)
6. [策略梯度在优化什么](#6-策略梯度在优化什么)
7. [策略梯度如何“工作”：Ψ 与 log-policy](#7-策略梯度如何工作ψ-与-log-policy)
8. [V / Q / Advantage 与 Ψ 的菜单](#8-v--q--advantage-与-ψ-的菜单)
9. [推导：从期望到可采样的梯度](#9-推导从期望到可采样的梯度)
10. [Return-to-go、baseline 与策略梯度定理](#10-return-to-gobaseline-与策略梯度定理)
11. [把 RLHF 接到语言模型上](#11-把-rlhf-接到语言模型上)
12. [两种“旧策略”：π_old vs π_ref](#12-两种旧策略π_old-vs-π_ref)
13. [REINFORCE](#13-reinforce)
14. [RLOO：leave-one-out baseline](#14-rlooleave-one-out-baseline)
15. [为何还要 PPO](#15-为何还要-ppo)
16. [PPO：约束更新、重要性采样与 clipping](#16-ppo约束更新重要性采样与-clipping)
17. [Value function、GAE 与 PPO-RLHF 全目标](#17-value-functiongae-与-ppo-rlhf-全目标)
18. [GRPO：推理时代的默认算法](#18-grpo推理时代的默认算法)
19. [GSPO 与 CISPO](#19-gspo-与-cispo)
20. [本集总结与下一集预告](#20-本集总结与下一集预告)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)

---

## 1. 开场：本集在课程中的位置

![标题页：Lecture 3 Reinforcement Learning Motivation and Math](slides/01_title.webp)

Nathan 把 RL / reasoning 相关若干讲称为整门课里 **“大头”之一**：书里大约 **20%+** 篇幅是 RL，所以拆成多集。本集对应 **Chapter 6 Part 1**——**动机 + 数学 + 算法直觉**；下一集再讲实现与代码。

![课程地图：Chapter 6 Reinforcement Learning 高亮](slides/02_course_map.webp)

课程是 **前半偏硬核、后半偏讨论** 的结构。此前已讲过优化工具、奖励模型、指令微调；本集开始把它们 **拼进最终训练 recipe 里常见的 RL 步**。

![InstructGPT 风格三阶段管线示意](slides/03_pipeline_system.webp)

![RLHF 优化视角：policy / reference / reward 同框](slides/04_pipeline_rlhf_zoom.webp)

口播把 RLHF 的 RL 步简化成：**至少三个模型在内存里**——正在训的 **policy**、冻结的 **reference**（正则化用）、**reward model**。对 prompt 生成 token → 与 reference 的 log-prob 比出 **KL penalty** → RM 打分 → 合成信号做一次 RL 更新。本集重点是蓝色框里的 **那些 RL 更新到底是什么**。

![本集大纲：Motivation 到 GRPO 变体](slides/05_what_lecture_covers.webp)

大纲七块：

1. **Motivation** — 为什么要做 RL  
2. **RL foundations** — MDP、return、value、目标  
3. **Policy gradient derivation** — log-derivative trick  
4. **REINFORCE & RLOO**  
5. **PPO** — trust region、clipping、GAE、value  
6. **GRPO & modern variants** — GSPO、CISPO、简化趋势  
7. **Comparison**

---

## 2. 为何 RL 特别有用（常被低估的好处）

![An under-documented benefit of RL](slides/06_underdocumented_benefit.webp)

Lecture 2 讲过 rejection sampling，后面还会讲 DPO 等 **更简单** 的直接对齐；但 Nathan 强调：实现 RL 的基建更重，而它给出的梯度更新 **“总体上非常帮模型”**——难量化，但经验上：

- RL 能 **打磨毛刺**：输出更稳健、格式更好、更兼容 **vLLM** 一类 serving（口播；ASR 听成 “VL RM”，**以屏幕 / 语境为准**）。  
- RL 通常落在 **较窄的 prompt 分布** 上，不太会像某些监督微调那样 **压扁通用能力**——可对特定行为做外科式改进。  

口播补充：当年做 **RLVR**（reinforcement learning with **verifiable** rewards）相关工作时，发现哪怕只在数学等可验证任务上跑 RL，模型在其它域也往往 **不那么灾难性遗忘**；这些为“从零学 agent”设计的 policy-gradient loss，套到已预训练的 LM 上 **意外地稳健**——这是近年能大规模做 LLM-RL 的底层事实之一。

---

## 3. Scaling RL 时代与 RLVR

![The scaling RL era：o1 训练算力缩放示意](slides/07_scaling_rl_era.webp)

我们已经处在 **scaling RL era**：o1 / R1 等 reasoning 模型用的就是本集算法族。屏幕要点：

- **Train-time** compute 通过 RL 放大  
- **Test-time** compute 通过更长推理放大  
- RL 从“锦上添花”变成 **核心能力驱动器**

![RLVR：同一套算法，可验证奖励](slides/08_rlvr_same_algorithms.webp)

**关键澄清**：本集数学对 **RLHF** 与 **RLVR** 几乎同一套；差别主要在奖励来源与超参（例如 KL 用多少）：

| | RLHF | RLVR |
| --- | --- | --- |
| 奖励 | 学出来的 RM（主观质量） | 验证函数（数学/代码正确性等） |
| 算法 | 同一族 policy gradient | 同一族 |
| 实务 | KL / reference 更常见 | 常减弱甚至去掉 KL（如部分 DeepSeek R1 设定） |

口播：早期也有人用 PPO 做 RLVR；现在大家更常默认 **GRPO**，但用 GRPO 做 RLHF 也可以——只是在某些信号下效率未必最优。

---

## 4. Classical RL vs RLHF

![章节分隔：Policy gradients Core intuitions](slides/09_section_policy_gradients.webp)

![Recall: Classical RL vs RLHF](slides/10_classical_vs_rlhf.webp)

**Classical RL**：agent 在 MDP \((\mathcal{S},\mathcal{A},P,r,\gamma)\) 里；奖励是环境逐步给出的已知函数；优化累计回报  
\(J(\pi)=\mathbb{E}_{\tau\sim p_\pi}[\sum_t \gamma^t r(s_t,a_t)]\)。

**RLHF**：prompt 来自数据集，**没有“未知环境转移”的戏剧感**——你几乎完全控制问题分布与奖励；奖励是 **从人类偏好学来的**；常是 **response-level**，并加 **KL 到 reference**：  
\(J(\pi)=\mathbb{E}[r_\theta(x,y)]-\beta\,D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\)。

口播直觉：LM-RL **更处方化、更可控**，所以能较快工业化；核心差异是我们在 **设计环境**，而不只是在环境里摸爬。

---

## 5. 记号与把 LM 看成 episodic MDP

![Notation in this lecture](slides/11_notation.webp)

本集多用经典 RL 的 \((s,a)\)；LM 论文常见 \((x,y)\)（prompt / completion）。\((s,a)\) 更一般——算法本为逐步决策而写；许多 RLHF 实现又把 **整段 completion 当一个 action**，于是 \((x,y)\) 同样合法。

约定：\(r_t\) 逐步奖励，\(R(\tau)\) 轨迹回报，\(\rho_t\) **重要性采样比**（刻意不用 \(r\) 表示 ratio，以免和 reward 混）。

![Language models as episodic MDPs](slides/12_lm_as_mdp.webp)

| MDP 概念 | 语言模型 |
| --- | --- |
| 状态 \(s_t\) | prompt + 已生成 token：\((x,y_{<t})\) |
| 动作 \(a_t\) | 下一 token \(y_t\) |
| 转移 | **确定性**：把 token 接到序列上 |
| 策略 \(\pi_\theta(a_t\mid s_t)\) | LM 的 next-token 分布 |
| Episode | 通常 **一个 prompt → 一个 completion**（前沿 agentic RL 可更长，本集范围外） |
| 终端奖励 | RM 分数或 verifier 输出 |
| \(\gamma\) | LM 上通常 **1.0**（不做折扣） |

两种视角：**token-level**（每 token 一动作，PPO+GAE 常用）vs **sequence-level**（整段 completion 一动作，REINFORCE / GRPO 常用）。

---

## 6. 策略梯度在优化什么

![What are we optimizing](slides/13_what_optimizing.webp)

选参数 \(\theta\)，使当前策略诱导的轨迹分布下 **平均回报** 最大：

\[
J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)]
\]

实践用有限 rollout 估计：\(J(\theta)\approx\frac{1}{N}\sum_i R(\tau_i)\)。真正要的是一个能让优化器走的 **\(\nabla_\theta J\)**——后面整节推导都是为了把它变成 **可采样的期望**。

---

## 7. 策略梯度如何“工作”：Ψ 与 log-policy

![How a policy gradient works](slides/14_how_pg_works.webp)

核心形状（口播反复强调）：

\[
\Delta\theta \propto \Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\]

同时回答两个问题：

- \(\nabla_\theta\log\pi_\theta(a_t\mid s_t)\)：**哪个动作 / 哪些参数** 负责这次选择？  
- \(\Psi_t\)：**有多好？** 正→加强，负→压制，幅度≈力度。

屏幕上的 batch-size-1 直觉：梯度向量每个分量表示“增大该参数会否让该动作更可能”；真正更新是很多样本的 **净投票**。

![The policy gradient equation 预览](slides/15_pg_equation.webp)

预览终点：

\[
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim p_\theta}\Big[\sum_{t=0}^{T}\Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]
\]

核心操作是：**在环境（这里是 LM 采样）里采样试验，直接估计梯度**。\(\Psi_t\) 的选择决定方差、偏差与算力。

---

## 8. V / Q / Advantage 与 Ψ 的菜单

![Key RL quantities](slides/16_key_rl_quantities.webp)

三个贯穿全讲的量：

- **Value** \(V(s)=\mathbb{E}[G_t\mid S_t=s]\)，\(G_t=\sum_{k\ge0}\gamma^k r_{t+k}\)  
- **Action-value** \(Q(s,a)=\mathbb{E}[G_t\mid S_t=s,A_t=a]\)  
- **Advantage** \(A(s,a)=Q(s,a)-V(s)\)：相对“平均有多好”——正强化、负压制、零不动  

LM 上 \(\gamma\) 常取 1。

![What Psi_t can be 表](slides/17_what_psi_can_be.webp)

屏幕给出一份（源自 Schulman 2015 系谱、口播称 **有点简化**）的 \(\Psi_t\) 菜单，例如：

| \(\Psi_t\) | 含义 | 方差 / 偏差（示意） |
| --- | --- | --- |
| \(R(\tau)=\sum_t r_t\) | 整条轨迹总回报 | 最高 / 无偏 |
| \(\sum_{t'=t}^{T} r_{t'}\) | 从 \(t\) 起的 return \(G_t\) | 高 / 无偏 |
| \(G_t-b(s_t)\) | 减 baseline | 更低 / 无偏 |
| \(Q^\pi(s_t,a_t)\) / \(A^\pi\) | 动作价值 / 优势 | 更低 / 依赖估计 |
| TD residual \(r_t+\gamma V(s_{t+1})-V(s_t)\) | 一步 TD | 更低 / 有偏 |

**整节后半**就是换不同 \(\Psi_t\) 的算法史：老算法套到新 LM 上。

---

## 9. 推导：从期望到可采样的梯度

![Deriving the policy gradient 章节页](slides/18_section_deriving.webp)

![Setup: Differentiating an expectation](slides/19_setup_expectation.webp)

理想要 \(\nabla_\theta J(\theta)\)，但采样分布本身依赖 \(\theta\)。写成积分：

\[
J(\theta)=\int_\tau p_\theta(\tau)\,R(\tau)\,d\tau
\]

难点：不能直接对“采样分布”求导却仍用同分布采样——需要 **log-derivative / score-function** 技巧，把 \(\nabla p\) 变成 \(p\cdot\nabla\log p\)，从而变成 **对 \(\tau\sim p_\theta\) 的期望**。

![Expanding log probability of a trajectory](slides/20_log_derivative_expand.webp)

轨迹概率在 MDP 里可因子分解；对 \(\log p_\theta(\tau)\) 求导后，与 \(\theta\) 无关的转移项掉落，剩下 **策略 log-prob 之和** \(\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\)。于是梯度可用 rollout 上的加权 log-prob 和来估计——这正是实现里 `log_prob * advantage` 的来源。

（逐步代数以屏幕与官方 Markdown 为准；口播也承认做幻灯片时反复核对这些技巧。）

---

## 10. Return-to-go、baseline 与策略梯度定理

![From full return to future rewards](slides/21_return_to_go.webp)

用 **整段 \(R(\tau)\)** 给每一步加权会把 **过去奖励** 也算进当前动作的信用——增加噪声。换成 **return-to-go** \(G_t=\sum_{t'\ge t}r_{t'}\)（只看未来）更合理。

![Baselines keep the estimator unbiased](slides/22_baselines_unbiased.webp)

再减去任意只依赖状态的 baseline \(b(s_t)\)：

\[
\mathbb{E}_{a\sim\pi(\cdot\mid s)}[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]=0
\]

**期望不变、方差大降**。这是后面 REINFORCE / RLOO / advantage 的共同根基。

![The policy gradient estimator](slides/23_pg_estimator.webp)

![Policy gradient derivation recap](slides/24_derivation_recap.webp)

汇总成 **策略梯度定理 / 估计器**：

\[
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim p_\theta}\Big[\sum_{t}\Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big]
\]

本集每个算法 = **选一个 \(\Psi_t\)** +（可选）**正则 / clipping / 多模型**。对 LM：求和跑在 completion 的 token 上，\(\Psi_t\) 决定每个 token 的权重。

口播收束：本集核心就是 **为什么有这道式子、不同算法如何填 \(\Psi_t\)、以及如何用 PPO/GRPO/… 把它用稳**。

---

## 11. 把 RLHF 接到语言模型上

![Wiring RLHF for language models 章节页](slides/25_section_wiring.webp)

![The RLHF training loop](slides/26_rlhf_training_loop.webp)

算法再炫，也要插回：采样 → 打分 →（KL）整形奖励 → 估计优势 → 更新。

![The reference model](slides/27_reference_model.webp)

**Reference** \(\pi_{\mathrm{ref}}\)：RL 开始时（常为 SFT ckpt）的 **冻结拷贝**。作用：**锚定**，防止策略为刷 RM 而漂到胡言 / 重复（reward hacking）。部分 reasoning / RLVR 跑法会弱化甚至丢掉它以省显存——但对经典 RLHF 更标准的是 **留着**。

![KL divergence as regularization](slides/28_kl_regularization.webp)

逐步 KL 示意：

\[
\mathrm{KL}_t=\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{ref}}(a_t\mid s_t)
\]

实务：用 \(\pi_\theta\) 生成 → 对同一 token 串算 \(\pi_\theta\) 与 \(\pi_{\mathrm{ref}}\) 的 log-prob → 相减。整形奖励常把 \(-\beta\,\mathrm{KL}\) 加进中间步，终端再叠 \(R(\tau)\)（**以屏幕公式为准**）。

口播：RLVR 里 KL **用得少得多**；超长 RL run 时是否又要加回来，仍可能随实践演变。

---

## 12. 两种“旧策略”：π_old vs π_ref

![Two old policies — don't confuse them](slides/29_two_old_policies.webp)

| | \(\pi_{\theta_{\mathrm{old}}}\) | \(\pi_{\mathrm{ref}}\) |
| --- | --- | --- |
| 是什么 | **上一轮 rollout / batch 起点** 的策略 | **整次 RL 开跑** 时的 SFT 拷贝 |
| 更新 | 每 batch（或每 \(K\) 步）同步 | **永不**（冻结） |
| 用途 | 重要性采样比 \(\rho_t\) | KL 惩罚 |
| 丢掉会怎样 | 只能严格 on-policy（每批一步） | 易 reward hacking |

口播强调：很多人看到两个 “old” 以为是同一个——**一个是 batch 级，一个是 run 级**。有的实现里 “old logprobs” 其实是生成当时缓存的 log-prob，不一定另存一整份权重。

---

## 13. REINFORCE

![REINFORCE 章节页](slides/30_section_reinforce.webp)

![REINFORCE 核心说明](slides/31_reinforce_core.webp)

**REINFORCE** = 策略梯度的 **Monte Carlo 形态**：采样轨迹 → 算回报 → 用样本回报加权 log-prob 梯度。

名字是狂野的 backronym（1992）：**RE**ward **I**ncrement = **N**onnegative **F**actor × **O**ffset **R**einforcement × **C**haracteristic **E**ligibility——分别对应学习率、（可带 baseline 的）回报、以及 \(\nabla\log\pi\) 归因项。口播：大多数人不知道全称，他很爱提。

更新形状：

\[
\Delta\theta=\alpha\,(G_t-b(s_t))\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\]

![The baseline problem](slides/32_baseline_problem.webp)

没有 baseline 时，只用 raw return：分不清 “难状态下的好动作” 与 “易状态下的坏动作”。Baseline（batch 均值、滑动均值、或学出来的 \(V_\phi\)）把信号变成 **相对期望好不好**。REINFORCE **可以没有 critic**；加上学到的 \(V\) 就开始走向 actor-critic / PPO。

---

## 14. RLOO：leave-one-out baseline

![RLOO: Leave-one-out baseline](slides/33_rloo.webp)

**REINFORCE Leave-One-Out**：每个 prompt 采样 **\(K\)** 条 completion；第 \(k\) 条的 baseline 是 **其余 \(K-1\) 条奖励均值**：

\[
b(s,a_k)=\frac{1}{K-1}\sum_{i\neq k}R(s,a_i),\quad
\hat A(s,a_k)=R(s,a_k)-b(s,a_k)
\]

这是 **按 prompt** 的 baseline，天然反映题目难度。序列级优势通常 **广播到每个 token**（与无 critic 的 REINFORCE 一样）。

![RLOO worked example](slides/34_rloo_example.webp)

例：\(K=4\)，奖励 \([0.8,0.3,0.6,0.5]\) → 优势约 \([+0.333,-0.333,+0.067,-0.067]\)：最好的加强、最差的压制、中间弱更新。

口播：若你已熟悉 GRPO，“每 prompt 多样本、用同伴当参照”不会陌生——差别在 **有没有 PPO 式 clipping / 标准化方式**（见后文对比表）。

---

## 15. 为何还要 PPO

![PPO 章节页](slides/35_section_ppo.webp)

![If REINFORCE is so simple, why PPO](slides/36_why_ppo.webp)

本集算法都是 **on-policy**：每批从当前策略 **新鲜采样** 再更新；对比 DQN 等 **off-policy** 回放旧经验。

口播动机链：

1. REINFORCE 类方法 **方差大** → 对步长极敏感：太小学不动，太大容易 **突然崩**。  
2. 先有 **TRPO**（复杂约束），再简化成 **PPO**（好实现）。  
3. 目标：在稳定前提下 **每批多学一点**（同批多步梯度），提高样本效率。

PPO（Schulman et al.，约 **2017**，**以屏幕引用为准**）长期是工业界默认 RL 算法之一。

---

## 16. PPO：约束更新、重要性采样与 clipping

![PPO core idea 1: Constrained updates](slides/37_constrained_updates.webp)

**思想 1**：限制单次更新走多远（trust region 直觉）。有了更稳的梯度估计，才敢对同一批数据多走几步。

![PPO core idea 2: Importance sampling](slides/38_importance_sampling.webp)

**思想 2**：用比率

\[
\rho_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
\]

度量 **本 batch 内** 策略相对采样时漂移了多少：\(\rho=1\) 几乎没变；\(>1\) 该 token 更可能；\(<1\) 更不可能。这就是前面强调的 \(\pi_{\theta_{\mathrm{old}}}\)，**不是** \(\pi_{\mathrm{ref}}\)。

![The PPO clipped objective](slides/39_clipped_objective.webp)

把 surrogate 与 clipping 合成（论文记 \(L^{\mathrm{CLIP}}\)；本课用 \(J\) 表示要 **最大化** 的目标）：

\[
J(\theta)=\mathbb{E}_t\Big[\min\big(\rho_t(\theta)\hat A_t,\;\mathrm{clip}(\rho_t(\theta),1-\varepsilon,1+\varepsilon)\hat A_t\big)\Big]
\]

\(\varepsilon\) 典型 **0.1–0.2**。`min` 取更保守的一支，抑制过大更新。

![Positive advantage 情形拆解](slides/40_positive_advantage.webp)

当 \(\hat A_t>0\)（想提高该动作概率）大致三类：

- \(\rho<1-\varepsilon\)：仍走正常梯度，往上推  
- \(\rho\) 在信任区内：正常往上推  
- \(\rho>1+\varepsilon\)：**clip 住**，梯度变 0——已经加得够猛  

口播提醒：batch **第一步** 时常有 \(\rho\approx1\)，极端 clip 情况多出现在 **同批后续 epoch**。负优势时对称：过低的 \(\rho\) 被 clip，防止惩罚过头。零优势则整项为 0。

![PPO clipping visualized](slides/41_clipping_visualized.webp)

图示：正优势曲线在 \(1+\varepsilon\) 右侧变平；负优势在 \(1-\varepsilon\) 左侧变平——信任区 \([1-\varepsilon,1+\varepsilon]\) 外停止加码。

---

## 17. Value function、GAE 与 PPO-RLHF 全目标

![The value function critic](slides/42_value_function.webp)

PPO 是 **actor-critic**：策略（actor）+ 学出来的 \(V_\phi\)（critic）。Critic 估计状态价值，供优势估计；这是相对 REINFORCE **多出来的一块显存与训练负担**。

![GAE](slides/43_gae.webp)

**GAE（Generalized Advantage Estimation）** 用 TD residual

\[
\delta_t^V=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
\]

再做指数加权：

\[
\hat A_t^{\mathrm{GAE}}=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}^V
\]

\(\lambda\in[0,1]\)：0≈纯 TD（低方差高偏），1≈Monte Carlo（高方差无偏），LLM 实务常见 **\(\lambda\approx0.95\)**；\(\gamma\) 仍常取 **1**。口播：这些排名 **假设 critic 靠谱**——critic 烂时低 \(\lambda\) 也不安全。

PPO-RLHF 借此得到 **token 级** 信用分配（相对 GRPO 的序列级优势）。

![PPO-RLHF full policy objective](slides/44_ppo_full_objective.webp)

示意全目标：

\[
J(\theta)\approx L^{\mathrm{CLIP}}(\theta)-\beta\,D_{\mathrm{KL}}[\pi_\theta\|\pi_{\mathrm{ref}}]
\]

两层正则 **不重复**：

1. **Clipping** — 限制 **每个 batch 内** 走多远  
2. **KL** — 限制相对 **开跑 reference** 的总漂移  

![PPO: Four models in memory](slides/45_ppo_four_models.webp)

| 模型 | 作用 | 是否更新 |
| --- | --- | --- |
| Policy \(\pi_\theta\) | 生成 | 是 |
| Value \(V_\phi\) | 逐步期望回报 | 是 |
| Reference \(\pi_{\mathrm{ref}}\) | KL 锚 | 冻结 |
| Reward model \(r_\psi\) | 打分 | 冻结 |

**四模型同驻** 是显存痛点——也是 GRPO 等简化法流行的重要原因。概念循环：生成 → RM+KL 打分 → GAE → 同批 \(K\)（常 2–4）步 clipped 更新 → 同步 \(\pi_{\theta_{\mathrm{old}}}\) → 重复。

---

## 18. GRPO：推理时代的默认算法

![GRPO 章节页](slides/46_section_grpo.webp)

![GRPO: PPO for the reasoning era](slides/47_grpo_intro.webp)

**Group Relative Policy Optimization**（DeepSeekMath，Shao et al., **2024**）：保留 PPO 的 **clipped 目标**，但 **扔掉 value model**。每个 prompt 生成 **\(G\)** 条 completion，用 **组内奖励统计** 当 baseline。

卖点：更好实现/调试、少一份模型拷贝、天然贴合 **RLVR**（0/1 正确性等方差大的信号）；随 DeepSeek R1 等爆火。口播：作者也调侃自己参与过 **RLVR** 一词的早期命名。

![GRPO advantage](slides/48_grpo_advantage.webp)

\[
\hat A_i=\frac{R_i-\mathrm{mean}(R_1,\ldots,R_G)}{\mathrm{std}(R_1,\ldots,R_G)}
\]

组内 z-score；**同一 completion 内所有 token 共享同一 \(\hat A_i\)**（序列级优势 + 逐步 ratio）。口播短板：若某 prompt 上 **所有样本奖励相同**，std/均值导致优势 **全零 → 无梯度**；有多样性时很好用。

默认 GRPO 常把 **KL 放进 loss**（逐步），而不像经典 PPO-RLHF 那样先灌进 reward（实现细节 Lecture 4 再展开）。

![GRPO vs PPO](slides/49_grpo_vs_ppo.webp)

| | PPO | GRPO |
| --- | --- | --- |
| Value | 有 \(V_\phi\) | **无** |
| Advantage | GAE，token 级 | 组 z-score，序列级 |
| KL 默认位置 | 常在 reward | 常在 loss（可选） |
| 内存 | 4 模型 | 3（或无 KL 时 2） |
| 流行域 | 通用 RLHF | Reasoning / RLVR |

一句话：**GRPO ≈ 去掉 critic 的 PPO + 统计 baseline**。与 RLOO：同是 “同伴参照”，但 RLOO 是 leave-one-out + 无 clipping；GRPO 是组均值/方差 + PPO clip。不做 std 归一时，二者优势估计在缩放意义下可很接近（书中有更细推导）。

---

## 19. GSPO 与 CISPO

![GSPO: Sequence-level ratios](slides/50_gspo.webp)

**GSPO**（屏幕引用 Zheng et al., **2025**；口播提到 **Qwen** 侧引入）：针对长序列上 **逐步 importance ratio 数值不稳**——单个 token 比率爆炸会主导更新；MoE 路由抖动时更明显。

改用 **几何平均** 的序列级比率：

\[
\rho_i(\theta)=\exp\Big(\frac{1}{|a_i|}\sum_t\log\frac{\pi_\theta(a_{i,t}\mid s)}{\pi_{\theta_{\mathrm{old}}}(a_{i,t}\mid s)}\Big)
\]

目标形态对齐 GRPO，但 clip 作用在 **长度归一后的序列比** 上，给 clip 更多缓冲，减少 “一个 token 刚一飘就整段梯度被掐死”。

![CISPO: Clipped importance sampling](slides/51_cispo.webp)

**CISPO**（屏幕：MiniMax Team, **2025**；口播：MiniMax M1；ASR 常听成 **SISPO**）：不 clip 目标里的 \(\rho\hat A\)，而是 **clip 重要性权重本身**，并用 **stop-gradient**：

\[
J_{\mathrm{CISPO}}(\theta)=\sum_{i,t}\mathrm{sg}(\hat\rho_{i,t})\,A_{i,t}\,\log\pi_\theta(a_{i,t}\mid s_t)
\]

每个 token **仍有梯度**（更像带权重的 REINFORCE），只是放大倍数被挡住。非对称 \(\varepsilon^+>\varepsilon^-\) 可允许更积极的“涨奖励”更新以利探索。

口播对照：**GSPO = 改 GRPO 的 IS 粒度；CISPO = 更偏改 IS + 保留逐步优势 log-prob 项**。

---

## 20. 本集总结与下一集预告

![Lecture summary](slides/52_lecture_summary.webp)

屏幕金句：在多数 RLHF 设定里，**数据质量与奖励信号质量主导效果**；算法选择更多决定 **稳定性、效率与工程负担**。所有方法优化的是 **同一条** 策略梯度目标，差别在于：

1. **\(\Psi_t\) 是什么**：总回报 / 优势 / 组归一化优势  
2. **更新如何被限制**：不 clip（REINFORCE）、目标 clip（PPO/GRPO）、权重 clip（CISPO）  
3. **内存与算力**：2–4 个模型、训不训 value  

![RL cheatsheet 入口](slides/53_rl_cheatsheet.webp)

一页公式速查：**https://rlhfbook.com/rl-cheatsheet**（口播现场打开浏览器演示）。

![Next lecture: RL implementation](slides/54_next_lecture.webp)

**Lecture 4** 预告：把算法落成代码——loss 实现、per-sequence vs per-token **聚合**、该缓存哪些 log-prob/value、监控与 reward hacking、常见翻车。代码仓库：**https://rlhfbook.com/code**（口播偶发说成 `rlhf.com/code`，**以屏幕 / 课程站为准**）。

![Thank you](slides/55_thank_you.webp)

欢迎评论区提问（课程中有 Q&A 集）；联系 nathan@natolambert.com；Newsletter [interconnects.ai](https://www.interconnects.ai/)；幻灯片工具 **Colloquium**。

---

## 21. 工程经验

1. **先钉死统一目标再记算法名**：所有方法都是 \(\mathbb{E}[\sum_t\Psi_t\nabla\log\pi]\)；换算法 = 换 \(\Psi_t\) + 换约束，而不是换宇宙。  
2. **分清 token-level vs sequence-level**：PPO+GAE 把信用拆到 token；REINFORCE/RLOO/GRPO 常把序列优势广播到全 completion——实现与调试语义不同。  
3. **两个 “old” 永远分开记账**：\(\pi_{\theta_{\mathrm{old}}}\) 管 **batch 内 IS ratio**；\(\pi_{\mathrm{ref}}\) 管 **整次 run 的 KL**。混用会训飞或正则错位。  
4. **Baseline / 组统计是方差武器**：raw return 噪声大；batch baseline、RLOO、GRPO z-score 都在回答 “相对同伴 / 相对期望好不好”。全组奖励相同 → GRPO 优势归零，要有数据多样性。  
5. **PPO 的两层安全带别当重复**：clip 防 **本批** 走太远；KL 防相对 **SFT 起点** 漂太远。  
6. **显存现实会倒逼算法**：PPO 四模型 vs GRPO 去 critic——推理时代默认 GRPO，不完全是因为“数学更高级”。  
7. **长序列 / MoE 先怀疑 ratio 数值**：GSPO（序列几何比）、CISPO（clip 权重 + stop-grad）都是稳定性补丁；先确认是不是单个 token ratio 炸了。  
8. **RLHF 与 RLVR 共用数学、不共用超参习惯**：可验证奖励时常敢减 KL；RM 信号脏时 KL 更关键。  
9. **效果优先看数据与奖励**：幻灯片结论写得很直——算法决定稳不稳、好不好工程；别指望换 loss 名救垃圾奖励。  
10. **下一集才是实现深水区**：loss 聚合、async、缓存字段——本集公式能背，不代表能跑稳。

---

## 22. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / ASR | 笔记采用 |
| --- | --- | --- | --- |
| 视频时长 | `ffprobe` **3455.27 s** ≈ 57:35 | 描述约 57:36 | **3455.27 s** |
| 幻灯片页数 | 页脚 **Lambert n/95**；PDF **95** 页 | — | **95**（以屏幕页脚为准） |
| Markdown 分隔页 | 源约 **93** 个内容块 | — | 与 PDF/页脚差在 section break 等；**以屏幕 n/95 为准** |
| Ψ 符号 | \(\Psi_t\) | ASR：**side** | **Ψ / Psi** |
| CISPO | 屏幕 **CISPO**；MiniMax 2025 | ASR：**SISPO / Sis Bot** | **CISPO** |
| RLOO | REINFORCE Leave-One-Out | ASR：**ARLU** | **RLOO** |
| GRPO | Group Relative Policy Optimization | ASR 偶发 **GPO** | **GRPO** |
| vLLM | 口播 serving 兼容 | ASR：**VL RM** | **vLLM**（语境推断；**以口播意图 / 工程常识为准**） |
| Tülu / RLVR 命名 | 口播提早期 RLVR 工作 | ASR：**2D3 paper** | **不臆造论文号**；RLVR 术语以课程其余材料为准 |
| 代码链接 | 屏幕 / 课程站 **rlhfbook.com/code** | 口播：**rlhf.com/code** | **rlhfbook.com/code** |
| PPO 年份 | Schulman et al. 2017（屏幕引用） | 口播：“2017-ish” | **2017** |
| \(\varepsilon\) | 屏幕 **0.1–0.2** | 同左 | **0.1–0.2** |
| GAE \(\lambda\) | 屏幕典型 **0.95** | — | **0.95（常见默认）** |
| GSPO 出处 | 屏幕 Zheng et al., 2025 | 口播 Qwen 侧 | **以屏幕引用为准** |
| 播放列表 index | 任务说明 index **5**；课程 HTML 曾写 index=4 | YouTube 列表位置可能因 Welcome/Lecture0 插入而变 | **以当前播放列表为准**；视频 ID 固定 `K_Sj_-1BUMM` |

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=K_Sj_-1BUMM |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集幻灯片 | https://rlhfbook.com/teach/course/lec3-chap6-p1/ |
| 本集 PDF | https://rlhfbook.com/teach/course/lec3-chap6-p1/slides.pdf |
| 本集 Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec3-chap6-p1.md |
| 书 Chapter 6 | https://rlhfbook.com/c/06-policy-gradients |
| RL Cheatsheet | https://rlhfbook.com/rl-cheatsheet |
| 课程代码 | https://rlhfbook.com/code |
| 课程主页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| Discord | https://discord.gg/yz5AwK4gBR |
| Colloquium | https://github.com/natolambert/colloquium |
| Interconnects | https://www.interconnects.ai/ |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
