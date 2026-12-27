# Implementing RL Algorithms for LLMs｜Post-Training Course, Lecture 4 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（把 Lecture 3 的策略梯度数学落成代码：log-prob / REINFORCE / RLOO、PPO+GAE+clipped loss、GRPO/GSPO/CISPO、loss aggregation、同步 vs 异步训练基础设施、数值稳定性与监控）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Implementing RL Algorithms for LLMs \| Post-Training Course, Lecture 4** |
| 视频 | https://www.youtube.com/watch?v=i-AIMpZHgeg |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 6**） |
| 时长 | **约 53:37**（本地 `ffprobe` **3216.10 s**） |
| 上传日期 | **2026-04-14**（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/74*） |
| 对应书章 | **Chapter 6, Part 2**（RL implementation & practice） |
| 官方投影片 | HTML：[lec4-chap6-p2](https://rlhfbook.com/teach/course/lec4-chap6-p2/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec4-chap6-p2/slides.pdf)（**74** 页） · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec4-chap6-p2.md) |
| 相关资源 | [RLHF Book](https://rlhfbook.com/) · [课程页](https://rlhfbook.com/course) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction |
| 02:24 | Translating the policy gradient into code |
| 10:57 | Proximal Policy Optimization (PPO) |
| 33:30 | Group Relative Policy Optimization (GRPO) & Friends |
| 38:51 | Training infrastructure |
| 42:34 | Practical engineering |
| 45:04 | Loss aggregation strategies |
| 52:08 | Conclusions |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 拉取 `video.en.srt`；TubeAlfred 本回合额度不足未用）。ASR 常把 **RLHF** 听成 “RLH / RHF”、**RLOO** 听成 “Arlue / R L O O”、**GAE** 听成含糊缩写、**veRL** 听成 “Veral”、**Olmo** 听成 “Umbo”、**CISPO** 听成 “Sispo”、**GSPO** 听成 “GSPO / GSPO”、**DeepSeek** 听成 “Deep Seek” 等。术语、公式、页码与数字 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 4（Chapter 6 Part 2）。不含 Lecture 3 的策略梯度数学推导正文，也不含后续 Reasoning / DPO 各集。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。与视频中幻灯片内容一致；讲者口播提到部分页会事后编辑，**成片后的官方 PDF/HTML 已含其说明的修订**（视频描述：“the slides are updated with the edits I mentioned”）。页脚常见 **Lambert *n*/74**。

---

## 目录

1. [开场：从数学到能跑的代码](#1-开场从数学到能跑的代码)
2. [本集覆盖范围](#2-本集覆盖范围)
3. [回顾：策略梯度与各算法损失族](#3-回顾策略梯度与各算法损失族)
4. [计算 log-probabilities](#4-计算-log-probabilities)
5. [REINFORCE 与 RLOO 的代码形态](#5-reinforce-与-rloo-的代码形态)
6. [为什么还要上 PPO](#6-为什么还要上-ppo)
7. [PPO 训练循环与奖励塑形](#7-ppo-训练循环与奖励塑形)
8. [Rollout 缓存 vs 逐步重算](#8-rollout-缓存-vs-逐步重算)
9. [GAE、clipped policy loss、多 epoch](#9-gaeclipped-policy-loss多-epoch)
10. [Value loss、联合目标与 whitening](#10-value-loss联合目标与-whitening)
11. [PPO 超参、batch size 与调试清单](#11-ppo-超参batch-size-与调试清单)
12. [内存里的四个模型](#12-内存里的四个模型)
13. [GRPO：去掉 value 的简化路线](#13-grpo去掉-value-的简化路线)
14. [KL 放哪、RLOO vs GRPO、GSPO & CISPO](#14-kl-放哪rloo-vs-grpogspo--cispo)
15. [训练基础设施：on/off-policy 与异步](#15-训练基础设施onoff-policy-与异步)
16. [开源代码库与延伸资源](#16-开源代码库与延伸资源)
17. [数值工程要点](#17-数值工程要点)
18. [Loss aggregation：三种归一化](#18-loss-aggregation三种归一化)
19. [训练时监控什么](#19-训练时监控什么)
20. [收尾与课程地图](#20-收尾与课程地图)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)

---

## 1. 开场：从数学到能跑的代码

![Lecture 4 标题页](slides/01_title.webp)

Nathan 把本集定位为 **Chapter 6 的 Part 2**：早上刚录完更偏数学与直觉的 Lecture 3，本集转向 **实现、调试、真正跑起来的 RL for LLMs**。口播：按「每分钟投入」计，这两讲 RL 会是整门课他花时间最多的部分；书里 RL 章也是他最骄傲、最长的一章（“crown jewel”）。

他坦言：**没法在一集里讲完 frontier lab 规模化 RL 的全部答案**，但可以分享大量实战经验。最难的 bug 往往 **不是公式写错**，而是 **静默实现错误**——错误 mask、过期 cache、张量 shape 对不齐。数据与 scaling 的边角高度依赖具体代码库，本集无法穷尽，但仍有大量可迁移要点。

![课程地图：高亮 Reinforcement learning](slides/02_course_map.webp)

![From math to code：记号提醒](slides/03_from_math_to_code.webp)

**记号提醒**（与书 Chapter 6 一致）：

- \((s,a)\)：强化学习文献写法，对应 **token 级梯度**；
- \((x,y)\)：prompt–completion 写法，对应 **序列级奖励**。

两套视角会贯穿整讲。

---

## 2. 本集覆盖范围

![What this lecture covers](slides/04_outline.webp)

大纲六块：

1. **Policy gradient code** — log-probs、REINFORCE loss、RLOO baseline  
2. **PPO implementation** — GAE、clipped loss、value function、minibatches、debugging  
3. **GRPO & friends** — 简化代码、与 PPO 对比、GSPO & CISPO  
4. **Loss aggregation** — per-sequence / per-token / fixed-length 归一化权衡  
5. **Training infrastructure** — on/off-policy、同步 vs 异步  
6. **Practical considerations** — 数值稳定性、监控指标、开源代码库  

![分隔页：Translating the policy gradient into code](slides/05_section_pg_code.webp)

---

## 3. 回顾：策略梯度与各算法损失族

![Recall: The policy gradient](slides/06_recall_policy_gradient.webp)

目标与梯度：

\[
J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)],\qquad
\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim p_\theta}\!\left[\sum_{t=0}^{T}\Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\]

白话：**每个 token 上，先算「让它更可能」的方向 \(\nabla\log\pi\)，再乘「它有多好」的标量 \(\Psi_t\)**。

![Recall: 各算法损失族](slides/07_recall_pg_algorithms.webp)

同一族 **带负号的损失**（因为优化器做 minimize），差别在 \(\Psi_t\) 与更新如何被约束：

| 算法 | 核心想法 |
| --- | --- |
| **REINFORCE** | \(\log\pi\) ×（回报 − baseline） |
| **RLOO** | 同一 prompt 采 \(K\) 条，用 leave-one-out 基线 |
| **PPO** | 重要性采样比 \(\rho_t\) + **clip** + **逐 token advantage \(A_t\)（GAE）** |
| **GRPO** | 仍用 clip，但 advantage 是 **序列级 z-score** \(\hat A_i=(R_i-\mu)/\sigma\) |

其中 \(\rho_t=\pi_\theta(a_t\mid s_t)/\pi_{\theta_\mathrm{old}}(a_t\mid s_t)\)。

口播自纠：屏幕上「有的像梯度、有的像目标」混排，他记下要改幻灯片——**以更新后的官方 PDF 为准**。

![Why losses are sums of log-probs](slides/08_why_sums_of_logprobs.webp)

Lecture 3 已证明 \(\nabla\log p_\theta(\tau)=\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\)。代码里只要算出 **log-probs**，让 autodiff 搞定梯度：

```python
seq_log_probs = (token_log_probs * completion_mask).sum(dim=-1)
loss = -(seq_log_probs * advantages).mean()
loss.backward()  # → ∑ Ψ_t ∇ log π
```

**本讲之后所有损失都是这一模式的变体。**

---

## 4. 计算 log-probabilities

![Computing log-probabilities expanded](slides/09_logprobs_expanded.webp)

**基石步骤**（全程 log-space，避免大量小概率相乘下溢）：

1. `logits = model(input_ids).logits` → 形状 `(B, L, vocab)`  
2. **自回归对齐**：位置 \(t\) 的 logit 预测 \(t+1\) 的 token  
   - 丢掉最后一格 logit；  
   - labels / completion_mask 丢掉首 token（与 Lecture 0 的解剖一致）。  
3. `log_softmax` → `gather` 取出真实 token 的 log-prob  
4. 用 **completion_mask** 只对回复段求和 → `seq_log_probs`

> Alt / 口播注意：切片请读作「logits 去掉末位」「labels = input_ids 去掉首位」——笔记图片 alt 避免未转义方括号。

![Computing log-probabilities compact helper](slides/10_logprobs_compact.webp)

实践中压成 helper `compute_log_probs(...)`：返回 **整段**（prompt+completion）的 per-token log-probs，**mask 稍后做**。

调用节奏很重要：

- **Rollout 时**：对 **old policy** 与 **reference** 各算一次并 **缓存**；  
- **训练每一步**：对 **当前 policy** **重算**。

口播：多数人日常不再盯这段，但对新手「每一步在干什么」值得看透；细节可用 LLM 辅导，但形状与 shift **必须自己过一遍**。

---

## 5. REINFORCE 与 RLOO 的代码形态

![The REINFORCE loss in code](slides/11_reinforce_loss.webp)

最简策略梯度：

```python
baseline = rewards.mean()
advantages = rewards - baseline
loss = -(advantages * seq_log_probs).mean()
```

- 正 advantage → 抬高该序列概率；负 → 压低。  
- 这里的 `.mean()` **怎么把 per-token 收成标量**，后面 **loss aggregation** 会证明它远比看起来重要。

![RLOO in code](slides/12_rloo_code.webp)

**RLOO（REINFORCE Leave-One-Out）**：

1. 每个 prompt 生成 **\(K\)** 条 completion，并在 batch 里 **按 prompt 成组排放**；  
2. 对每条，用同组其余 \(K-1\) 条奖励的均值做 baseline；  
3. `advantages = reward - baseline`，再乘 log-probs。

相对「整 batch 一个均值 baseline」的朴素 REINFORCE，**per-prompt leave-one-out 更能降方差**。口播称这是一个「clever little trick」。

![分隔页：Proximal policy optimization](slides/13_section_ppo.webp)

---

## 6. 为什么还要上 PPO

![Recall: PPO clipped surrogate + GAE](slides/14_recall_ppo.webp)

要最小化的 clipped surrogate：

\[
L^{\mathrm{CLIP}}(\theta)=-\mathbb{E}_t\Big[\min\big(\rho_t A_t,\;\mathrm{clip}(\rho_t,1-\varepsilon,1+\varepsilon)\,A_t\big)\Big].
\]

**GAE**：

\[
\hat A_t^{\mathrm{GAE}}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l},\quad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
\]

- \(\lambda=0\)：纯 TD（低方差、高偏）  
- \(\lambda=1\)：Monte Carlo（高方差、低偏）  

口播：录制时指出本页曾 **把 objective 与 loss 的负号混在一起**，会事后改——**以官方更新 PDF 为准**。

![Why pay the cost of PPO](slides/15_why_pay_ppo.webp)

相对 REINFORCE/RLOO，PPO 买到的是：

- **更低方差**：GAE + 可学习 value → **逐 token 信用分配**  
- **样本复用**：重要性采样允许多次梯度步  
- **稳定性**：clip 限制单次更新幅度  

代价：**内存里最多四个模型**（policy / value / reference / RM）、value 初始化脆弱、超参更多。2010 年代末–2020 年代初 PPO 是跨域默认 RL 算法；在非 LM 任务上长期明显强于朴素 REINFORCE——这也是它进入 LM post-training 的历史原因。

---

## 7. PPO 训练循环与奖励塑形

![PPO training loop in code](slides/16_ppo_training_loop.webp)

每个 batch 的伪代码骨架：

1. 采 prompts  
2. 用当前 \(\pi_\theta\) **生成** completions（on-policy 数据）  
3. RM → **序列级**奖励  
4. Ref model → **逐 token** KL  
5. **塑形** \(r_t\)：把序列奖励与 \(-\beta\,\mathrm{KL}_t\) 合成逐 token 奖励  
6–7. GAE / MC → returns → advantages  
8. 对该 batch 做 \(K\) 个 epoch：ratio → clipped policy loss + value MSE → 反传  
9. 同步 \(\pi_{\mathrm{old}}\leftarrow\pi_\theta\)

关键细节：RM 给的是 **序列标量**，KL 是 **逐 token**——必须在塑形阶段对齐。

![From scalar reward to per-token returns](slides/17_scalar_to_per_token.webp)

\[
r_t=\begin{cases}
R(x,y)-\beta\,\mathrm{KL}_t & t=T\\
-\beta\,\mathrm{KL}_t & \text{否则}
\end{cases}
,\quad
\mathrm{KL}_t=\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{ref}}(a_t\mid s_t).
\]

口播补充常见实现直觉：先把 **终端奖励**「撒」到 completion 各 token 作为起点，再叠 KL；随后 GAE 把信用 **反向传播** 成逐 token advantage。**绝对不要用 `[:, -1]` 这种「张量末位」当「最后生成 token」**——padding 会让索引错位（见调试清单）。

---

## 8. Rollout 缓存 vs 逐步重算

![What a PPO step uses](slides/18_what_ppo_step_uses.webp)

Rollout 阶段必须存好：

| Tensor | 形状 | 用途 |
| --- | --- | --- |
| Token IDs | `(B, L)` | 全体 |
| Completion mask | `(B, L)` | 全体 |
| Old log-probs | `(B, L)` | IS ratio |
| Old values | `(B, L)` | critic clipping |
| Ref log-probs | `(B, L)` | KL |
| Rewards | `(B,)` 或 `(B, L)` | advantage |

![Cached vs recomputed](slides/19_cached_vs_recomputed.webp)

- **缓存（冻结）**：token、mask、old log-probs、old values、ref log-probs、RM 奖励  
- **每步重算**：当前 \(\log\pi_\theta\)、当前 \(V_\phi\)  

比值 \(\rho=\pi_\theta/\pi_{\mathrm{old}}\) = **新鲜量 / 缓存量** → 才能对同一 rollout 跑多 epoch。

---

## 9. GAE、clipped policy loss、多 epoch

![Computing advantages with GAE](slides/20_gae_code.webp)

代码从后向前扫时间步：TD 残差 \(\delta\) → 指数衰减累加 GAE；`targets = advantages + values_old`；**advantages / targets 都要 detach**。幻灯片注明：示例为「仅终端奖励」简化版；若有 KL 塑形，应在循环前把 \(-\beta\cdot\mathrm{KL}_t\) 加进每步奖励。

![PPO policy loss in code](slides/21_ppo_policy_loss.webp)

```python
ratio = torch.exp(new_per_token_logps - per_token_logps)  # 缓存的 old
eps = 0.2
pg_losses1 = -advantages * ratio
pg_losses2 = -advantages * torch.clamp(ratio, 1-eps, 1+eps)
pg_loss = torch.max(pg_losses1, pg_losses2)
```

因为最小化的是 **带负号的损失**，`torch.max` 选出更悲观的一支——对应文献里 surrogate 的 `min`。这防止一次更新冲太猛。

![Multiple epochs and minibatches](slides/22_multiple_epochs.webp)

Clip 何时触发：只要 \(\pi_\theta\) 已相对 \(\pi_{\mathrm{old}}\) 漂移。两条机制：

1. **Minibatching**：为塞进 GPU 把大 rollout 切小；**同一 epoch 内**后几个 minibatch 已见 \(\rho\neq 1\)，即使 \(K=1\) 也可能 clip。  
2. **Multiple epochs**：对整批再扫 \(K\) 次（常 **2–4**；\(\gtrsim 6\) 往往过 off-policy）。  

若 **\(K=1\) 且不做 minibatch**：\(\rho\equiv 1\)，clip 永不触发 → PPO 退化为「带 GAE 的 vanilla PG」。**GRPO 也复用同一套样本复用结构。**

---

## 10. Value loss、联合目标与 whitening

![Value function targets](slides/23_value_targets.webp)

Critic 拟合 GAE 得到的 returns / targets（屏幕公式与实现细节以投影片为准）。

![PPO critic loss in code](slides/24_ppo_critic_loss.webp)

常见写法：对 value 预测与 target 做 MSE；许多实现还会对 value 做 **clip**（相对 old value），进一步限制 critic 步长。

![PPO-RLHF combined objective](slides/25_ppo_combined_objective.webp)

```python
per_token_loss = pg_loss + vf_coef * vf_loss
loss = ((per_token_loss * completion_mask).sum(dim=1) /
        completion_mask.sum(dim=1)).mean()
```

要点：在经典 PPO-RLHF 设定里，**KL 进奖励塑形，而不是单独一项 loss**；`vf_coef` 常约 **0.5–1.0**。

![Advantage whitening](slides/26_advantage_whitening.webp)

在 completion mask 内把 advantage **零均值、单位方差** 归一化。没有 whitening 时，整批奖励偏高/偏低会让梯度尺度乱飘。

![Value function initialization](slides/27_value_init.webp)

- **从 RM backbone 初始化**（InstructGPT / Tülu 3 传统）：起步就接近真实奖励尺度  
- **从 SFT + 随机 value head**：便宜，但早期不稳  
- 常见还有 **value warmup**：先用已测奖励训练几步 critic，再开政策更新  

冷启动 value 差 → GAE advantage 噪声大 → 早期训练「一团乱」。

---

## 11. PPO 超参、batch size 与调试清单

![PPO hyperparameters](slides/28_ppo_hyperparams.webp)

幻灯片给出的 **示意范围**（非普适默认）：

| 超参 | 典型范围 | 备注 |
| --- | --- | --- |
| Clip \(\varepsilon\) | 0.1–0.2 | trust region 宽度 |
| GAE \(\lambda\) | 0.95 | advantage 偏方差 |
| Value coef | 0.5–1.0 | critic 权重 |
| KL \(\beta\) | 0.01–0.1 | 相对 ref 的约束 |
| Epochs \(K\) | 2–6 | off-policy 预算 |
| LR | \(1\times10^{-6}\)–\(5\times10^{-6}\) | **远低于 SFT** |
| Batch | 256–1024 prompts | 越大方差越低 |

![Why batch size matters more in RL](slides/29_batch_size_rl.webp)

监督学习梯度噪声「还好」；**RL 的 MC rollout 噪声高几个数量级**。口播/幻灯片引用：

- OpenAI Dota 2：临界 batch 可到 **数百万** transitions（McCandlish et al.）  
- **PPO 对 batch 不「尺度不变」**：clip 把有效步长与 batch 耦合，不能单靠调 LR 补偿  
- 许多「PPO 平台期」其实是噪声损失估计——**加样本往往比拧超参更管用**

![PPO debugging checklist](slides/30_ppo_debug_checklist.webp)

健康信号：clip fraction（约 5–30% 量级，**以屏幕监控表为准**）、advantage≈0（若 whitened）、value loss 下降、KL 缓升。

**静默 bug 清单**（训练「在跑」但学错东西）：

- policy loss 吃进了 **prompt tokens**  
- 奖励索引错位（张量末位 ≠ 最后生成 token）  
- 把 **过期 log-probs** 当成 current → ratio≈1、永不 clip  
- GRPO 组内奖励全相同 → std=0 → **NaN advantages**  
- 在 completion mask 外算 loss（训到 padding）

---

## 12. 内存里的四个模型

![The four models in memory](slides/31_four_models.webp)

对 **7B / fp16** 的经验数量级（幻灯片）：每个模型权重约 **~14 GB**，四件套约 **~56 GB**——还不算 optimizer / activation / grad。这是 PPO 常要并行或 offload 的原因；有的实现让 value head 挂在 policy backbone 上省一份拷贝。

口播：这也是 **GRPO 火起来的工程原因之一**——少养一个大 value 模型。

他提到 Lecture 3 已讲过的 **双重正则**（clip + KL）会删掉本集重复页——**以更新后的 deck 为准**；并自我调侃：这些是「live 一次过」的录像，欢迎提问。

![分隔页：GRPO & friends](slides/32_section_grpo.webp)

---

## 13. GRPO：去掉 value 的简化路线

![Recall: GRPO](slides/33_recall_grpo.webp)

DeepSeekMath 提出的 **Group Relative Policy Optimization**：保留 PPO 式 clipping，但用 **同 prompt 多样本的组内 z-score** 当 advantage，从而 **去掉 value / GAE / critic loss**。

![GRPO in code](slides/34_grpo_code.webp)

核心代码骨架：

```python
mean_r = rewards.view(-1, G).mean(dim=1)
std_r  = rewards.view(-1, G).std(dim=1)
# broadcast 回每条 completion
advantages = ((rewards - mean_r) / (std_r + 1e-4)).unsqueeze(1)
ratio = torch.exp(new_logps - old_logps)
# 与 PPO 同形的 clipped surrogate …
per_token_loss = pg_loss + beta * per_token_kl   # KL 进 loss
loss = ((per_token_loss * mask).sum(1) / mask.sum(1)).mean()
```

口播：相对 PPO，「删掉一大坨 GAE 代码」换成几行组统计——**可读性与可改装性**都好很多。他当场记下：**\(\beta\cdot\mathrm{KL}\) 符号正负**值得读者对照实现自行核对（「exercise for the reader」）。

---

## 14. KL 放哪、RLOO vs GRPO、GSPO & CISPO

![KL penalty placement](slides/35_kl_placement.webp)

同一目标（别离 ref 太远），两种默认挂法：

| | **PPO（KL 进奖励）** | **GRPO（KL 进 loss）** |
| --- | --- | --- |
| 做法 | `rewards = rewards - beta * kl` 再 GAE | 先对 raw reward 做 z-score，再 `loss = pg + beta*kl` |
| 动机 | RLHF 经典管线 | 避免 KL 与 advantage 估计纠缠；与「广播序列 advantage」更合拍 |

两者都能改；重要的是知道 **库的默认**。

![GRPO vs PPO implementation comparison](slides/36_grpo_vs_ppo.webp)

GRPO 相对 PPO **直接砍掉**：value 网络、GAE、critic loss、value 初始化；advantage 从 per-token GAE 变成 per-sequence z-score。少约一份大模型拷贝。

![RLOO vs GRPO in code](slides/37_rloo_vs_grpo.webp)

结构极像：都是「同 prompt 一组样本 → 组内 baseline」。差别：

- **RLOO**：leave-one-out **均值**  
- **GRPO**：组内 **均值 + 标准差**（z-score）；损失侧还常带 clip  

口播：简单 baseline 思想在 RL 文献里反复出现。

![Recent advancements: GSPO and CISPO](slides/38_gspo_cispo.webp)

- **GSPO**（Qwen 系工作）：把逐 token ratio **收成序列几何平均** \(\bar\rho_i=\exp(\frac1{|a_i|}\sum_t\log\rho_{i,t})\)，**整段 clip 一次**。  
- **CISPO**（MiniMax-M1）：对 clipped ratio **stop-gradient**，梯度只走 \(\log\pi_\theta\)——像「带 PPO 式 clip 权重的 REINFORCE」。

口播：两者都为 **大规模数值稳定**；有 scaling RL 工作发现 CISPO 很有用。

![GSPO and CISPO in code](slides/39_gspo_cispo_code.webp)

实现上：GSPO 对 mask 内 log-ratio **先平均再 exp**；CISPO 对 `clamp(rho).detach()` 后与 `new_logps` 相乘。细节以屏幕代码为准。

![分隔页：Training infrastructure](slides/40_section_infra.webp)

---

## 15. 训练基础设施：on/off-policy 与异步

![On-policy vs off-policy](slides/41_on_vs_off_policy.webp)

- **理想 on-policy**：generate → update → generate → update；数据用完即弃。数学干净，但 GPU 常闲着。  
- **现实 async**：生成与训练在不同 GPU 组重叠；生成用的权重可能落后训练模型 **1–N** 步。轻微陈旧通常可接受，换吞吐。

![Synchronous vs asynchronous training](slides/42_sync_vs_async.webp)

幻灯片图示：同步交替会 idle；把 generation / training 拆开仍可能互相等待；真正要的是 **两边同时打满**。

![Asynchronous RL training](slides/43_async_rl.webp)

现代 LLM RL 常见拆分：

- **Actors**（推理 GPU）：vLLM 等做生成——往往是瓶颈，可以很多  
- **Learners**（训练 GPU）：策略梯度更新  
- **编排**（如 Ray）：prompt queue → actors → result queue → learner；权重 **周期性 learner→actor 同步**

口播：Olmo 3 等处有大量 infra 技巧；整堂「RL infra」讲不完，会把外部 talk / 博文链进幻灯片。

---

## 16. 开源代码库与延伸资源

![More resources on RL implementations](slides/44_more_resources.webp)

视频描述与幻灯片补充链接（整理时核对）：

- 讲者对比 GRPO / DAPO / Dr. GRPO 等实现的视频：https://www.youtube.com/watch?v=amrJDwMUFNs  
- Olmo 3 scaling RL 相关 talk（约 24 分钟处）：https://youtu.be/uaZ3yRdYg8A?t=1487  
- Finbarr Timbers《Making RL Fast》：https://finbarr.ca/making-rl-fast/

![Open-source RL codebases](slides/45_open_codebases.webp)

| 库 | 定位（讲者口径） |
| --- | --- |
| **TRL** | HF 生态；PPO/GRPO/DPO；**上手起点**（2020 旁项目 → ChatGPT 后一等公民） |
| **Open Instruct** | AI2；多算法；**研究 / 复现 / 前沿模型**取向 |
| **veRL** | RLVR 时代非常流行（ASR 常听成 “Veral”） |
| **OpenRLHF** | 从 RLHF 起家，RLVR 也很常用 |

![分隔页：Practical engineering](slides/46_section_practical.webp)

---

## 17. 数值工程要点

![Key numerical considerations](slides/47_numerical_considerations.webp)

务必记住：

1. **Log-space**：永远 `log_softmax` + `gather`，不要 `softmax` 再 `log`。  
2. **Completion mask**：只对回复 token 为 1；prompt、EOS 后 padding、以及 EOS 本身是否计入必须 **全库一致**。  
3. **Stop-token / EOS**：含不含进 loss 二选一，但别混用——常见静默错误。  
4. **变长序列**：归一化方式见下一节。  
5. **`advantages.detach()`**：别把梯度回传到 baseline / GAE 图。  
6. **除法保护**：`mask.sum()` / 长度处用 `clamp_min(1)` 或 `+eps`，防立刻 EOS 的空序列变 NaN。

![Beyond the loss formula](slides/48_beyond_loss.webp)

所有算法核心都是 \(\nabla\log\pi\cdot A\)；但 **如何把 per-token 收成标量** 会显著改变训练动态——尤其是 RLVR 时代人们盯着的 **生成长度**。

![分隔页：Loss aggregation strategies](slides/49_section_loss_agg.webp)

---

## 18. Loss aggregation：三种归一化

![Bandit-style vs MDP-style RLHF](slides/50_bandit_vs_mdp.webp)

- **Bandit-style**：一条 completion 一个奖励；序列级 \(\Psi\) 广播到各 token（REINFORCE / RLOO / GRPO 默认气质）  
- **MDP-style**：每 token 当一步；逐 token value/advantage（PPO+GAE）  

实践多为混合：**序列级奖励** + **token 级 log-prob 梯度**；PPO-RLHF 常靠 KL 塑形 + GAE 得到 token 信用。

![Why aggregation matters](slides/51_why_agg_matters.webp)

同一算法换 aggregation → **不同动力学**；RLVR 里常体现为训练过程中 **序列长度怎么变**。

### 策略 1：Per-sequence normalization

![Per-sequence normalization](slides/52_per_sequence_norm.webp)

\[
L=\frac1B\sum_i\frac1{|a_i|}\sum_t\ell_{i,t}
\]

每条序列对 batch loss **贡献相等**。GRPO 与部分 PPO 实现的默认。

![Per-sequence effect](slides/53_per_sequence_effect.webp)

短序列每个 token 分到的梯度更大（例：5-token → 0.20；10-token → 0.10）→ **可能抑制长回答**。

### 策略 2：Per-token normalization

![Per-token normalization](slides/54_per_token_norm.webp)

\[
L=\frac{\sum_i\sum_t\ell_{i,t}}{\sum_i|a_i|}
\]

全 batch 每个 token 平等；长序列总梯度更大。**DAPO** 使用。可能偏向 **啰嗦**。

![Per-token effect](slides/55_per_token_effect.webp)

### 策略 3：Fixed-length normalization

![Fixed-length normalization](slides/56_fixed_length_norm.webp)

用常数 \(L_{\max}\)（最大生成长度）去除：

\[
L=\frac1B\sum_i\frac1{L_{\max}}\sum_t\ell_{i,t}
\]

来自 **Dr. GRPO**：统一 per-token 尺度，同时让更长序列因「活跃 token 更多」贡献更大总梯度。

![Comparing aggregation strategies](slides/57_comparing_aggregation.webp)

用两条玩具序列对比 batch loss 与每 token 梯度（屏幕表格）：**Per-sequence 给短序列更大 per-token 梯度；Per-token 与 Fixed-length 更均化**。口播强调：早期推理模型浪潮里，大家观察到不同聚合带来 **质的不同** 行为——别把它当成无关紧要的 `.mean()`。

---

## 19. 训练时监控什么

![What to monitor during training](slides/58_what_to_monitor.webp)

示意面板（阈值随模型/任务/算法变）：

| 面板 | 健康 | 不健康 |
| --- | --- | --- |
| `reward/mean` | 稳中有升 | 尖峰、震荡、平台 |
| `kl/mean` | 缓升（例 0→2–5） | 爆炸（>10）或死贴 0 |
| `loss/policy` | 下降 | 发散 / NaN |
| `metrics/clip_frac` | 约 5–30% | 0% 或 >50% |
| `generation/length` | 稳定或略增 | 单调暴涨（length hack） |
| Policy entropy | 缓降 | 砸到 0（mode collapse） |

另外：**留出集评测** + **肉眼读样本**。

![Forward pointer: Regularization and over-optimization](slides/59_forward_regularization.webp)

本集点到 KL / clip；更系统的正则与过优化会在后续章节（书 Ch.14–15 / 对应后讲）展开。

![分隔页：Conclusions](slides/60_section_conclusions.webp)

---

## 20. 收尾与课程地图

![Lecture summary](slides/61_lecture_summary.webp)

六条收束：

1. 核心代码模式：log-probs、mask、REINFORCE/RLOO/PPO/GRPO  
2. Advantage：per-prompt baseline（RLOO / GRPO z-score）vs per-token GAE  
3. Loss aggregation 改变动力学  
4. PPO 的复杂度预算：value target、critic clip、双重正则  
5. Async：actor/learner、陈旧预算、分布式  
6. 工程：batch、监控、调试、配方  

![Resources](slides/62_resources.webp)

口播恳求：去看 [rlhfbook.com/code](https://rlhfbook.com/code) 与 GitHub，欢迎社区一起改进。下一站计划先 **Chapter 7 Reasoning**，再 **Chapter 8 Direct alignment（DPO 等）**。

![Course outline](slides/63_course_outline.webp)

![Thank you](slides/64_thank_you.webp)

联系：nathan@natolambert.com · [interconnects.ai](https://www.interconnects.ai/) · **rlhfbook.com**。口播：这集对着代码讲清楚很难，他在尽力；欢迎 Discord / 评论提问。

---

## 21. 工程经验

1. **先实现对 log-prob 管道，再谈算法名**：shift → `log_softmax` → `gather` → mask → 聚合；PPO/GRPO/RLOO 都挂在这上面。  
2. **分清「缓存的 old」与「当前的 new」**：ratio 一旦用错源，clip 永不触发或乱触发，整次 run 看似正常实则白跑。  
3. **奖励索引用「最后生成 token」而不是张量末位**：padding 会制造经典 off-by-one。  
4. **PPO 的价值不在公式炫技，而在样本复用与稳定**：代价是四模型与脆弱 critic——做 RLHF 前先算显存账。  
5. **GRPO 流行首先是工程胜利**：去掉 GAE/value 后，研究迭代与排错成本断崖下降；再谈与 RLOO 的 baseline 亲戚关系。  
6. **KL 挂奖励还是挂 loss 是默认约定，不是宗教**：改之前先对齐你用的代码库默认，并理解它如何与 advantage 交互。  
7. **Async 是规模化的必经之路**：理论 on-policy 漂亮，但闲置 GPU 更贵；接受有界陈旧，换吞吐。  
8. **`.mean()` 不是无害语法**：per-sequence / per-token / fixed-length 会改变长度偏见与 RLVR 动态——把它当成一等超参。  
9. **监控 clip_frac、KL、entropy、生成长度**：比死盯单一 reward 曲线更能早发现 length hack 与 mode collapse。  
10. **batch 往往是最便宜的稳定器**：RL 梯度噪声远大于 SFT；加样本优先于无脑拧 LR。

---

## 22. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / ASR | 笔记采用 |
| --- | --- | --- | --- |
| 幻灯片页数 | 页脚 **Lambert n/74**；Markdown 约 70+ 内容页 | — | **74** |
| 视频时长 | `ffprobe` **3216.10 s** ≈ 53:36 | 描述约 53:37 | **3216.10 s** |
| 上传日 | YouTube **20260414** | — | **2026-04-14** |
| PPO 页负号 | 口播承认 objective/loss 负号曾混；**更新后 PDF 已修订** | “extra minus / will edit” | **以更新后官方 PDF/HTML 为准** |
| 双重正则重复页 | 口播称将删除（与 Lecture 3 重复） | “remove this slide” | **以更新 deck 为准**；概念见 Lecture 3 |
| GRPO 中 \(\beta\mathrm{KL}\) 符号 | 屏幕代码为 `pg_loss + beta * kl` | “exercise: plus or minus?” | **以屏幕代码 + 所用库实现为准**；自行核对 |
| 7B 四模型显存 | 屏幕：各 ~14 GB，合计 ~56 GB（仅权重） | “~2 GB per” 口误级 ASR/口误风险 | **以屏幕表格 ~14 GB/模型为准** |
| veRL | 屏幕 **veRL** | ASR：**Veral** | **veRL** |
| Olmo | 屏幕 / 链接 Olmo 3 | ASR：**Umbo** | **Olmo** |
| CISPO | 屏幕 **CISPO** | ASR：**Sispo** | **CISPO** |
| RLOO | 屏幕 **RLOO** | ASR：**Arlue** 等 | **RLOO** |
| Finbarr 姓氏 | 描述 **Finbarr Timbers**；幻灯片 Timbers | 偶见 Timber | **Timbers**（以描述/博文为准） |
| 书名 / 课程 | RLHF Book | ASR：RLH / RHF book | **RLHF** |
| 字幕来源 | yt-dlp 英文自动字幕成功 | TubeAlfred 本回合 **不足额度** | **YouTube ASR via yt-dlp** |

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=i-AIMpZHgeg |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集幻灯片 HTML | https://rlhfbook.com/teach/course/lec4-chap6-p2/ |
| 本集 PDF | https://rlhfbook.com/teach/course/lec4-chap6-p2/slides.pdf |
| 本集 Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec4-chap6-p2.md |
| 课程主页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 书中 Chapter 6 | https://rlhfbook.com/c/06-policy-gradients |
| 代码入口 | https://rlhfbook.com/code |
| TRL | https://github.com/huggingface/trl |
| Open Instruct | https://github.com/allenai/open-instruct |
| veRL | https://github.com/volcengine/verl |
| OpenRLHF | https://github.com/OpenRLHF/OpenRLHF |
| GRPO 等实现对比视频 | https://www.youtube.com/watch?v=amrJDwMUFNs |
| Olmo 3 scaling RL talk | https://youtu.be/uaZ3yRdYg8A?t=1487 |
| Making RL Fast | https://finbarr.ca/making-rl-fast/ |
| Discord | https://discord.gg/yz5AwK4gBR |
| Colloquium | https://github.com/natolambert/colloquium |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
