# Regularization in RL, Why RL Generalizes, and Why SFT Forgets｜Post-Training Course, Lecture 10 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（**显式 KL 惩罚**、实践中如何估 KL、静态/自适应 \(\beta\)、**RL = 反向 KL 最小化** vs **SFT = 前向 KL**、mode-seeking / mass-covering、三篇「RL 更泛化 / 少遗忘」论文、InstructGPT / DPO+NLL / Llama 2 margin 等脚手架正则、以及 2026 年 agentic tool-use 下从「相对参考模型的 KL」转向「相对采样分布的 trust region」如 **DPPO / IcePop**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Regularization in RL, Why RL Generalizes, and Why SFT Forgets \| Post-Training Course, Lecture 10** |
| 视频 | https://www.youtube.com/watch?v=IwpYxANrpUs |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 15**） |
| 时长 | **约 31:33**（YouTube `lengthSeconds` **1893 s**；任务说明 ≈ **31:34 / 1894 s**） |
| 上传日期 | **2026-07-28**（`publishDate` **2026-07-28T12:31:32-07:00**，约 **Asia/Shanghai 2026-07-29 03:31**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/33*） |
| 对应书章 | **Chapter 15**（Regularization） |
| 官方投影片 | HTML：[lec10-chap15-regularization](https://rlhfbook.com/teach/course/lec10-chap15-regularization/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec10-chap15-regularization/slides.pdf)（**33** 页） · 书章：[c/15-regularization](https://rlhfbook.com/c/15-regularization) |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Schulman [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) · 上一讲 Lecture 9（over-optimization；本集正则是其「解」） |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro & the role of regularization |
| 02:50 | The KL penalty in RL |
| 10:53 | RL as a reverse KL loss |
| 21:09 | Why RL generalizes better than SFT |
| 25:15 | Other regularization tools |

**字幕说明**：本集优先依据 **YouTube 英文自动字幕 / ASR**（由公开页面转写抽取的纯文本；同轮 **yt-dlp / timedtext 遇机器人校验或 HTTP 429**，TubeAlfred 额度 **0**，故无带时间戳的 `json3/vtt`）。ASR 常把专名糊掉：**Natasha Jaques** → *Natasha Jax*、**Ziegler** → *Ziggler*、**OLMo-2** → *OMO mode 2 / old mode*、**KL** → *kale*、**PPO** → *PO*、**Kimi** → *Kimmy*、**TMax** → *T-max*、**SFT** → *S oft*、**RLHF** → *RHF*、**mass-covering** ↔ *mass seeking* 等。术语、公式、页码与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/lec10-chap15-regularization/) / 书章为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Lecture 10**（Chapter 15）。不含 Lecture 9 过优化全文、不含 Lecture 3/4/6 的完整 RL/DPO 推导；但本场大量回指这些讲座与 Lecture 7 的前后向 KL。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/33**。PDF 元数据创建时间约 **2026-11-30 04:15 CST（Asia/Shanghai）**，晚于 2026-07 录制，描述也写 *cleaned up a bit since the lecture*——可能已含后续修订。口播中 Nathan 会切浏览器 / W&B / 其它讲座投影片；那些演示帧未单独入包，内容以本集投影片与链接为准。

---

## 目录

1. [开场：额外的一堂 RL 数学课](#1-开场额外的一堂-rl-数学课)
2. [本集计划与「先看 Lecture 9」](#2-本集计划与先看-lecture-9)
3. [Part 1：显式 KL 惩罚](#3-part-1显式-kl-惩罚)
4. [实践中如何测量 KL](#4-实践中如何测量-kl)
5. [静态 \(\beta\) vs 自适应控制器](#5-静态-beta-vs-自适应控制器)
6. [Part 2：惩罚项 vs 优化形状——两件不同的事](#6-part-2惩罚项-vs-优化形状两件不同的事)
7. [RL 是反向 KL（到 reward-tilted reference）](#7-rl-是反向-kl到-reward-tilted-reference)
8. [SFT 是前向 KL](#8-sft-是前向-kl)
9. [两方向对照，以及 Lecture 7 的回声](#9-两方向对照以及-lecture-7-的回声)
10. [Part 3：为何 RL 更泛化、SFT 更容易忘](#10-part-3为何-rl-更泛化sft-更容易忘)
11. [朴素直觉为何反了，以及 RL's Razor](#11-朴素直觉为何反了以及-rls-razor)
12. [Part 4：其它正则脚手架与 2026 的 trust region](#12-part-4其它正则脚手架与-2026-的-trust-region)
13. [Takeaways 与课程进度](#13-takeaways-与课程进度)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [本场关键链接速查](#16-本场关键链接速查)

---

## 1. 开场：额外的一堂 RL 数学课

![Lecture 10 标题页](slides/01_title.webp)

Nathan 开场：这是一堂 **「额外的」RL 数学课**——本来也可以塞进 Lecture 3/4，但他需要一个地方，把书里几条数学线索拧在一起，解释为什么常听到 **「RL 更泛化、SFT 更容易遗忘」**。目标是给后训练一套可携带的直觉：**优化器如何改变模型分布，以及如何控制这种改变**。

![引导问题](slides/02_guiding_question.webp)

投影片问题：**这些优化器如何改变模型的分布？我们如何控制它？**

![回顾 RLHF 流程](slides/03_rlhf_process.webp)

回看 RLHF 管线：prompt → 当前策略采样 completion → **奖励模型**打分，底部还有一项 **相对参考策略的 KL 惩罚**。本讲聚焦这根惩罚，以及「有它 / 没它」时会发生什么。口播强调：从 ChatGPT 初期 → 推理模型时代 → **agentic / tool-use** 时代，正则的 **口味**一直在变，但要解决的问题同类——**别让单次 RL run 把模型拽飞**。

![RLVR 也有正则，但最佳实践不同](slides/04_rlvr_regularization.webp)

**RLVR** 仍是同一套 RL 循环，只是奖励源换成 **verification function**。推理模型（大规模 tool-use 之前）常 **关掉 KL 惩罚** 以加大学习幅度；大规模 tool-use 兴起后，正则又回潮——但目标往往变成 **相对采样分布的漂移**，而不是相对参考模型的 KL（本集末尾再展开）。

---

## 2. 本集计划与「先看 Lecture 9」

![本集计划](slides/05_lecture_plan.webp)

两条主线：

1. **如何显式控制**加在模型上的优化压力；
2. **优化器数学本身**如何塑形模型分布。

四段计划：

- **控制 RL 的 KL 惩罚**
- **KL 的两个方向**
- **为何 RL 比 SFT 更泛化**
- **其它相关工作**

口播补充：正则化工具是 **Lecture 9（过优化）的解**——建议先看 Lecture 9。投影片里还嵌了 Lecture 9 的 Colloquium 子投影片（「slide decks in slide decks」）。

---

## 3. Part 1：显式 KL 惩罚

![Part 1 分节](slides/07_part1_explicit_kl.webp)

「**显式**」一词后面会对照 Part 2 的「**隐式**」正则：这里是 **写进奖励函数、带可调系数** 的那一项。

![规范 LLM 奖励：RM 减去 KL](slides/08_kl_penalty_equation.webp)

规范写法：

\[
r = r_\theta - \lambda_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\bigl(\pi_{\mathrm{RL}}(y\mid x)\,\|\,\pi_{\mathrm{ref}}(y\mid x)\bigr)
\]

要点（屏幕 + 口播）：

- \(r_\theta\)：学到的 **奖励模型**；\(\pi_{\mathrm{RL}}\)：正在训的策略；\(\pi_{\mathrm{ref}}\)：**RL 开始前、尚未更新** 的参考策略。
- 这项是 **反向 KL**：从 **策略自己的样本** 估计，再相对参考打分——惩罚策略在参考不会放质量的地方放质量。
- 口语常说「**KL distance**」= 训练里「花掉」的优化距离；但 **KL 不是真正的度量**（不对称）。
- 实践中 \(\lambda\) 常写成 \(\beta\)。口播欢迎听众去文献里追查 **何时从 \(\lambda\) 换成 \(\beta\)**。
- 思想早于 LLM：**Natasha Jaques** 等在对话 agent（2017）与预训练模型微调（2020）就用过 KL 控制；后并入现代 RLHF 文献。

---

## 4. 实践中如何测量 KL

![实践中测量 KL](slides/09_measuring_kl.webp)

定义：从 \(P\) 采样后，KL 变成期望

\[
D_{\mathrm{KL}}(P\|Q)=\mathbb{E}_{x\sim P}\bigl[\log P(x)-\log Q(x)\bigr]
\]

训练时 **盯着 KL 曲线**：突然飙到很大，多半是 bug 或模型坏了。更低方差的估计器 \(k_1,k_2,k_3\) 见 **Q&A 2** 与 Schulman (2020)。

投影片伪代码逻辑（口播吐槽「Claude 写的代码不够优雅」，但思想标准）：

1. `tokens = model.generate(...)` —— **从当前策略采样**；
2. 对同一序列分别算策略与参考的 token log-prob；
3. 序列级求和：`kl_approx ≈ Σ log π − Σ log π_ref`。

这与 policy gradient 管线很合拍——采样元数据本来就要用。

![真实 run 的 KL 曲线](slides/10_kl_curves.webp)

例：**OLMo-2-7B** 的 **GRPO**，**R1-Zero 风格直接在 base 上 RL**（无 SFT），来自 open-instruct 公开 W&B。约 **100 万** episodes：可验证奖励上升，相对参考的 logged KL 先升后游荡。该 run **\(\beta=0\)**（没有显式惩罚，但仍可 **监控** KL）。Nathan：形状健康即可——数字别离谱。

---

## 5. 静态 \(\beta\) vs 自适应控制器

![自适应 \(\beta\) 控制器](slides/11_adaptive_beta.webp)

最早一批「RLHF on LMs」论文（**Ziegler et al., 2019**）**不固定 \(\beta\)**：设一个 **目标 KL**，用反馈控制器去追：

\[
e_t=\mathrm{clip}\!\left(\frac{\mathrm{KL}(\pi_t,\pi_{\mathrm{ref}})-\mathrm{KL}_{\mathrm{target}}}{\mathrm{KL}_{\mathrm{target}}},\,-0.2,\,0.2\right),
\qquad
\beta_{t+1}=\beta_t\bigl(1+K_\beta e_t\bigr)
\]

他们称之为 **log-space proportional controller**，\(K_\beta=0.1\)：KL 太高 → \(\beta\) 变大往回拉；太低 → \(\beta\) 变小放开。不同种子更容易落在 **同一 KL 预算**，实验可比较。

思想更早：原版 **PPO** 就有 adaptive KL penalty（\(\beta\) 在目标附近加倍/减半；Schulman et al., 2017）；constrained RL 后来用完整 **PID** 控惩罚乘子（Stooke et al., 2020）。

**现代实践**又摆回：**小的静态 \(\beta\)**，或许多 **RLVR 推理配方直接不要 KL 项**。

![控制器代码指针](slides/12_adaptive_beta_code.webp)

可对照源码：

- 2019 **lm-human-preferences** 原始控制器；
- **TRL** 的 `AdaptiveKLController`（口播/屏幕：**v0.11.4**——现代重写里已删）；
- 今天的 **open-instruct**：静态 **`beta = 0.05`**，**直接加在 loss 里**。

---

## 6. Part 2：惩罚项 vs 优化形状——两件不同的事

![Part 2 分节](slides/13_part2_reverse_kl.webp)

![惩罚与优化形状](slides/14_penalty_vs_shape.webp)

关键区分（口播反复强调）：

| | **显式惩罚** | **优化形状（隐式正则）** |
| --- | --- | --- |
| 是什么 | 加在奖励上的一项，系数可调/可控 | 用 KL **描述**更新规则的几何形状 |
| 从哪采样决定方向 | — | **样本来自哪里** |
| SFT | — | 样本来自 **数据 / 教师** → 损失 ≡ **前向 KL** |
| RL（带惩罚） | \(\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\) | 最大化目标 ≡ 对 **reward-tilted reference** 的 **反向 KL 最小化** |

注意屏幕脚注：**「RL ≡ 反向 KL」严格成立需要优化里带着 KL 惩罚**——**不覆盖所有 \(\beta=0\) 的 RLVR**；但即便如此，**on-policy 采样仍偏向 KL 更小的解**（Part 3）。

书中 Nathan 把后一类叫 **implicit regularization**（他起的章节名）：不是「把 KL 当 loss 去实现 RL」，而是「RL 的更新 **长得像** 某种 KL」。

---

## 7. RL 是反向 KL（到 reward-tilted reference）

![从 KL 正则目标到 \(\pi_\star\)](slides/15_rl_reverse_kl_pistar.webp)

从常见训练目标出发：

\[
\max_\pi\;\mathcal{J}_{\mathrm{RL}}(\theta)
=
\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi(\cdot\mid x)}\bigl[r(x,y)\bigr]
-
\beta\, D_{\mathrm{KL}}\!\bigl(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\bigr)
\]

除以 \(-\beta\) 并归一化后，目标变成 **单个 KL**，在 \(\pi=\pi_\star\) 时最小。**Lecture 6（DPO）走的是同一条最优策略推导**：

\[
\pi_\star(y\mid x)
=
\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\,\exp\!\Bigl(\tfrac{1}{\beta}r(x,y)\Bigr)
\]

把 \(\pi_\star\) 读作 **reward-tilted reference**（口播：这是模型爱用的名字，他自己没想出更好的）：在参考支持内，用 \(\exp(r/\beta)\) 给高奖励 completion 加权再归一化。

- **\(\beta\) 大**：几乎不倾斜，贴近参考；
- **\(\beta\) 小**：强烈追逐最高奖励。

![展开后：最大化 \(\mathcal{J}_{\mathrm{RL}}\) ⟺ 最小化反向 KL](slides/16_rl_equals_reverse_kl.webp)

展开 \(D_{\mathrm{KL}}(\pi_\theta\|\pi_\star)\)，代入 \(\log\pi_\star=\log\pi_{\mathrm{ref}}-\log Z+\frac{1}{\beta}r\)，整理得：

\[
D_{\mathrm{KL}}(\pi_\theta\|\pi_\star)
=
-\tfrac{1}{\beta}\mathbb{E}[r]
+
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
+
\log Z(x)
\]

丢掉与 \(\theta\) 无关的常数后：

\[
\boxed{\ \max_\theta\,\mathcal{J}_{\mathrm{RL}}(\theta)\ \iff\ \min_\theta\, D_{\mathrm{KL}}(\pi_\theta\|\pi_\star)\ }
\]

**带惩罚时，RL 不只是「用到」反向 KL——整个目标就是指向 reward-tilted reference 的反向 KL。**

---

## 8. SFT 是前向 KL

![SFT ≡ 前向 KL](slides/17_sft_forward_kl.webp)

SFT 在 **固定数据集** 上训练，样本来自数据分布 \(\pi_{\mathcal{D}}\)（也可想成教师）：

\[
\begin{aligned}
D_{\mathrm{KL}}(\pi_{\mathcal{D}}\|\pi_\theta)
&=
\mathbb{E}_{(x,y)\sim\mathcal{D}}\bigl[\log\pi_{\mathcal{D}}-\log\pi_\theta\bigr]\\
&=
\underbrace{\mathbb{E}[\log\pi_{\mathcal{D}}]}_{-H(\pi_{\mathcal{D}}),\ \text{与 }\theta\text{ 无关}}
-
\mathbb{E}[\log\pi_\theta]
\propto
\mathcal{L}_{\mathrm{SFT}}(\theta)
\end{aligned}
\]

同一梯度、同一最小点：**最小化 SFT 损失就是最小化相对数据分布的前向 KL**（差一个常数；求导时常数消失）。

---

## 9. 两方向对照，以及 Lecture 7 的回声

![SFT 与 RL：KL 的两个方向](slides/18_two_directions.webp)

| | **前向 KL（SFT）** | **反向 KL（RL）** |
| --- | --- | --- |
| 公式 | \(D_{\mathrm{KL}}(\pi_{\mathcal{D}}\|\pi_\theta)=\mathbb{E}_{y\sim\pi_{\mathcal{D}}}[\log\frac{\pi_{\mathcal{D}}}{\pi_\theta}]\) | \(D_{\mathrm{KL}}(\pi_\theta\|\pi_\star)=\mathbb{E}_{y\sim\pi_\theta}[\log\frac{\pi_\theta}{\pi_\star}]\) |
| 样本从哪来 | **目标 / 固定数据** | **策略自己** |
| 几何绰号 | **Mass-covering（铺质量）** | **Mode-seeking（追峰）** |
| 危险形状 | 目标有质量而 \(\pi_\theta\to 0\) → 损失爆炸 → 模型被迫铺开，不愿把概率压到 0 | 只在自己放质量的地方受罚 → 集中到高奖励峰 |

口播补充前向 KL 的数值故事：只要数据里某个 next-token 在当前策略上接近 **零概率**，就会出现 **巨大的 loss / 不稳定梯度**，于是模型倾向于 **到处留一点概率**——这和「死记硬背式覆盖训练集」的脆弱性连在一起。

![Lecture 7 蒸馏里的同一对方向](slides/19_lecture7_recall.webp)

与 **Lecture 7** 几乎同构：把教师 \(\pi_T\) 换成目标即可。

- **Offline KD / SFT**：\(z\sim\pi_T\) → **前向 KL**，mass-covering；
- **On-policy distillation**：\(z\sim\pi_\theta\) → **反向 KL**，mode-seeking。

Lecture 7 曾把「为何反向 KL 更好」推到本讲——这里正式接上。

---

## 10. Part 3：为何 RL 更泛化、SFT 更容易忘

![Part 3 分节](slides/20_part3_generalizes.webp)

![SFT memorizes, RL generalizes](slides/21_sft_memorizes_rl_generalizes.webp)

三篇实证/理论论文撑起这句口号。第一篇 **Chu et al., 2025**（[arxiv.org/abs/2501.17161](https://arxiv.org/abs/2501.17161)）：在 **同一任务上后训练**，再在 **规则轻微改动** 的 OOD 设定上评测。

- **GeneralPoints**：四张牌用 \(+,-,\times,\div\) 凑 24；训练时 J/Q/K=10，测试改成 11/12/13。
- **V-IRL**：视觉导航；训练用绝对方向（北/东），测试改相对方向（左/右）。

屏幕数字（**V-IRL**）：

- **RL**：OOD 准确率 **80.8% → 91.8%**（提升）；
- **SFT**：同起点 **80.8% → 1.3%**——把基座已有的空间推理 **毁掉**，像变成「指令短语 → 绝对方向」的查找表。

结论口吻：RL 后训练仅凭 **on-policy 结构**就带 **隐式正则**；SFT 更脆。

---

## 11. 朴素直觉为何反了，以及 RL's Razor

![朴素读法](slides/22_naive_read.webp)

朴素读法：**前向 KL 是 mass-covering，SFT 应保住所有峰；反向 KL 是 mode-seeking，RL 应塌到一个峰并忘掉其余。这对吗？**

![多峰策略下直觉翻车](slides/23_multimodal_intuition.webp)

那套直觉默认 **单峰策略**；**LLM 是多峰的**。**Chen et al., 2025**（[arxiv.org/abs/2510.18874](https://arxiv.org/abs/2510.18874)，*Retaining by Doing*）用图说明：前向 KL / SFT 为避免「目标有质量而自己接近 0」的数值灾难，会把次峰 **摊平、拉宽**，甚至从别的峰 **抽走质量**；反向 KL / RL 更像 **把质量挪到目标峰**，并能更干净地把无关处压低。口播：*mass-covering ≈ blanketing；mode-seeking ≈ moving over*——词本身有时误导人。

![RL's Razor](slides/24_rls_razor.webp)

第三篇 **Shenfeld et al., 2026**（[arxiv.org/abs/2509.04259](https://arxiv.org/abs/2509.04259)）给出 **RL's Razor**：

> 在众多能解决新任务的高奖励解里，**on-policy 方法（如 RL）天生偏向在 KL 意义下更贴近原策略的那些解。**

- 遗忘与 KL 漂移高度相关：\(\mathrm{Forgetting}\approx f(\mathbb{E}_{x\sim\tau}[D_{\mathrm{KL}}(\pi_0\|\pi)])\)，\(R^2=0.96\)——在 **新任务数据** 上量，是个便宜的遗忘预测器。
- 消融：**on-policy 数据几乎完全解释差异**；负梯度本身没有可辨效应。

在新任务表现匹配时，RL 收敛到 **相对基座 KL 更近** 的解 → **旧任务保留更好**。

---

## 12. Part 4：其它正则脚手架与 2026 的 trust region

![Part 4 分节](slides/25_part4_other_tools.webp)

![野外其它正则](slides/26_other_regularization.webp)

多数是 **脚手架**：某一代配方为了稳而加上，下一代模型又简化掉。

1. **InstructGPT**：目标里加预训练 next-token 项 \(\gamma\,\mathbb{E}_{x\sim\mathcal{D}_{\mathrm{pretrain}}}[\log\pi_{\mathrm{RL}}(x)]\)，修公开 NLP 集上的回退（Ouyang et al., 2022）。口播：近来少见。
2. **DPO + NLL**：\(\mathcal{L}_{\mathrm{DPO+NLL}}=\mathcal{L}_{\mathrm{DPO}}+\alpha\mathcal{L}_{\mathrm{NLL}}\)，让 **chosen** 在 **绝对似然** 上也高，而不只是相对更好（Pang et al., 2024）。
3. **Llama 2 奖励模型 margin loss**：\(-\log\sigma(r_\theta(y_c)-r_\theta(y_r)-m(y_c,y_r))\)，margin 来自标注 Likert 分差（Lecture 8；Touvron et al., 2023）。

共性：当时有用 → 下一代删掉 → **更简单的想法通常更好扩**（哪怕只是因为数据更好扩）。

![2026：KL-to-reference 在退场](slides/27_trust_region_2026.webp)

**Tool-use / agentic** 改变了正则该管什么。屏幕例子：

- **GLM-5** 直接去掉 KL，「加速 RL 改进」；
- **Kimi** K2→K3：**无 KL 惩罚、无参考策略**；
- 他们自己的 **TMax** 终端 agent 配方：小 KL 能减轻 collapse 但压低奖励 → 最终 **\(\beta=0\)**（Ivison et al., 2026）。

TMax 总结的新数值战场：**20+ turn** 轨迹、异步/部分 rollout、**train vs inference engine 不一致**——绑定失败的是相对 **sampler** 的漂移，不是相对 init 的漂移。TMax 里不稳定性在 **>10 assistant turns** 加重，**<5** 时几乎没有。

口播金句：早期 RLHF 是 **train ↔ reference**；agentic RLVR 更像 **sampler ↔ trainer**。

![DPPO：对着采样分布的 trust region](slides/28_dppo_sampling.webp)

**DPPO**（Divergence Proximal Policy Optimization；Qi et al., 2026）：用 rollout 与训练策略之间 **直接估计的散度**（二元 **Total Variation**）做 **token mask**，替代 PPO 的 **per-token ratio clip**。

- per-token ratio 只是该散度的 **嘈杂单样本估计**；低概率处 ratio **爆炸**，而直接估的 TV **更稳**（屏幕右图）。
- **GLM IcePop**、**Kimi log-ratio interval** 做同类事：**mask 梯度，而不是 clip 到边界**。

口播：这还很新；他自己几乎要在截稿前把这算法塞进书里。请用过 DPPO 的人留言。今天的正则「风眼」是 **算法更新**，而不只是 KL 惩罚系数。

---

## 13. Takeaways 与课程进度

![Takeaways](slides/29_takeaways.webp)

四条收束：

1. **KL 惩罚是显式控制**：一项 **反向 KL**，用策略 **自己的样本** 估计。
2. **带 KL 正则的 RL 目标本身是反向 KL 最小化**——对 reward-tilted reference **mode-seeking**；SFT 是前向、**mass-covering**。
3. **即使没有惩罚，on-policy RL 仍有隐式正则**——口号：**SFT memorizes, RL generalizes**。
4. **可验证奖励远不像奖励模型那么容易过优化** → 正则在变，**KL 惩罚角色变小**；新问题转向采样/训练不一致。

![课程进度](slides/30_course_so_far.webp)

路线图勾到 Lecture 10 / Ch 15；口播：大约还剩 **3–5** 讲（看有没有 surprise）。欢迎提问、转发——长期靠传播。

---

## 14. 工程经验

1. **分开两件事**：奖励上的 **显式 \(\beta\) KL 项** ≠ **「RL 的几何是反向 KL」**；后者在 \(\beta=0\) 时不严格成立，但 on-policy 采样仍有偏置。
2. **方向看采样分布**：从策略采样 → 反向；从数据/教师采样 → 前向。不要只靠公式里 \(\log\pi_a-\log\pi_b\) 的「长相」判断。
3. **监控 KL 曲线**，即使 \(\beta=0\)：健康形状 + 数值不大；尖刺先查 bug。需要低方差时切 Schulman \(k_1/k_2/k_3\)。
4. **\(\beta\) 历史是控制器，今天多是小常数或零**：复现老论文时别忘了 adaptive / target-KL；复现 2025–2026 推理/agent 配方时别惊讶 **没有参考模型**。
5. **SFT 的 mass-covering 会带来「不能把概率压到 0」的数值压力** → 多峰设定下可能 **摊平次峰、抽走旧能力**；别被「covering 听起来更安全」骗到。
6. **比拼遗忘时对齐新任务表现**：Shenfeld 的要点是 **同绩效下谁 KL 漂移更小**；乱比绝对准确率会混杂。
7. **脚手架正则（预训练 NLL、DPO+NLL、RM margin）能救某一代，但下一代应尝试删掉**——复杂度往往是止血，不是最终形态。
8. **Agentic 长轨迹：盯 sampler↔trainer，而不是只盯 init reference**；考虑 **mask 异常 token**（IcePop / DPPO 一类）而不是死守 ratio clip。
9. **可验证奖励场景**：过优化压力小，盲目加 KL 可能 **牺牲奖励**；用实验量 \(\beta\) 的收益，而不是默认「RLHF 一定要有 KL」。

---

## 15. 数字核对与口播勘误

| 项目 | 笔记采用 | 说明 |
| --- | --- | --- |
| 时长 | **1893 s ≈ 31:33** | 播放器 `lengthSeconds`；任务说明写 ~31:34 / 1894 s，差 1 s 可忽略 |
| 投影片页数 | PDF / HTML **33** 页 | 页脚 *Lambert n/33*；含参考文献 |
| 章节时间戳 | 00:00 / 02:50 / 10:53 / 21:09 / 25:15 | **以 YouTube 描述为准** |
| 上传 | **2026-07-28**（美西） | 转 Asia/Shanghai 约为次日凌晨 |
| V-IRL OOD | RL **80.8%→91.8%**；SFT **80.8%→1.3%** | 以屏幕为准 |
| Forgetting–KL \(R^2\) | **0.96** | Shenfeld et al.；以屏幕为准 |
| open-instruct 例 | **OLMo-2-7B GRPO**，**\(\beta=0\)**，~**1M** episodes | ASR 糊成 *OMO / old mode*；以屏幕为准 |
| 自适应控制器 | \(K_\beta=0.1\)，error clip **±0.2** | Ziegler et al., 2019；以屏幕为准 |
| TRL AdaptiveKLController | **v0.11.4**，现已删除 | 以屏幕为准 |
| open-instruct 静态 \(\beta\) | **0.05**，进 loss | 以屏幕为准 |
| Jaques 文献 | **2017** 对话 agent；**2020** EMNLP 预训练微调 | ASR *Natasha Jax / Udub*；以屏幕与参考文献为准 |
| 「reward-tilted reference」 | 最优 \(\pi_\star\) 的昵称 | 口播称 AI 起的名字；以屏幕为准 |
| \(\beta=0\) 时「RL=反向 KL」 | **不严格成立** | 屏幕脚注 + 口播；隐式 on-policy 偏置另说 |
| 三篇泛化/遗忘论文 | Chu 2025；Chen 2025；Shenfeld 2026 | 口播 *three research papers*；链接见投影片 |
| TMax 不稳定阈值 | **>10** assistant turns 加重；**<5** 几乎无 | 以屏幕为准 |
| 下一讲数量 | 口播约 **3–5** 讲 | 视 surprise；以口播为准 |

**ASR / 口播常见糊词（对照屏幕，勿照抄字幕）**：**Natasha Jaques**、**Ziegler**、**OLMo-2**、**GRPO**、**KL / kale**、**PPO**、**Kimi / Kimmy**、**GLM-5**、**IcePop**、**DPPO**、**TMax**、**RLHF / RHF**、**SFT / S oft**、**mass-covering**、**mode-seeking**、**InstructGPT**、**open-instruct**、**W&B**。不确定处标 **「以屏幕为准」**。

---

## 16. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=IwpYxANrpUs |
| 本集投影片 | https://rlhfbook.com/teach/course/lec10-chap15-regularization/ |
| 本集 PDF | https://rlhfbook.com/teach/course/lec10-chap15-regularization/slides.pdf |
| 书章 Ch 15 Regularization | https://rlhfbook.com/c/15-regularization |
| Lecture 9（过优化；本集的「问题」） | 见课程页 / 播放列表相邻集 |
| Lecture 6（DPO / \(\pi_\star\) 推导） | https://rlhfbook.com/teach/course/lec6-chap8-dpo/ |
| Lecture 7（蒸馏两方向 KL） | https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/ |
| Q&A 2（KL 估计 \(k_1/k_2/k_3\)） | https://rlhfbook.com/teach/course/qa-02/ |
| Schulman KL 近似 | http://joschu.net/blog/kl-approx.html |
| Chu et al. 2025 | https://arxiv.org/abs/2501.17161 |
| Chen et al. 2025 | https://arxiv.org/abs/2510.18874 |
| Shenfeld et al. 2026 | https://arxiv.org/abs/2509.04259 |
| 课程 / 书 / 代码 / Discord | https://rlhfbook.com/course · https://rlhfbook.com/ · https://rlhfbook.com/code · https://discord.gg/yz5AwK4gBR |
| Interconnects | https://www.interconnects.ai/ |

