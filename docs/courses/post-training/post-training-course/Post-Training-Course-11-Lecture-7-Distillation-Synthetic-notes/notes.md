# On-Policy Distillation & Using Synthetic Data in Post-Training｜Post-Training Course, Lecture 7 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（合成数据为何接管后训练、两种「蒸馏」、词级/序列级 KD、曝光偏差与 DAgger、**on-policy distillation（OPD）** 目标与正/反向 KL、把 KD 当 RL advantage、MOPD / OPSD、RLAIF 与 Constitutional AI、rubrics）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **On-Policy Distillation & Using Synthetic Data in Post-Training \| Post-Training Course, Lecture 7** |
| 视频 | https://www.youtube.com/watch?v=6nyJ8y8ghsE |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 11**） |
| 时长 | **约 49:41**（yt-dlp `duration` **2980 s**；`ffprobe` ≈ **2980.23 s**） |
| 上传日期 | **2026-06-23**（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/59*） |
| 对应书章 | **Chapter 12**（Synthetic Data & Constitutional AI / modern synthetic methods） |
| 官方投影片 | HTML：[lec7-chap12-synthetic-data](https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/slides.pdf)（**59** 页） · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec7-chap12-synthetic-data.md) |
| 相关资源 | [RLHF Book](https://rlhfbook.com/) · [课程页](https://rlhfbook.com/course) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium · Thinking Machines [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation) 博文（口播称 2025 年 canonical 实践参考） |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | The emergence of synthetic data |
| 10:50 | Background on teacher-student knowledge-distillation |
| 24:47 | On-policy distillation (OPD, MOPD, and OPSD) |
| 37:11 | Constitutional AI & AI Feedback |
| 45:50 | Rubrics as rewards & conclusions |

说明：yt-dlp 自动解析的 `chapters` JSON 曾把 OPD 段与后续段合并错位；**以视频描述里的时间戳为准**。

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 拉取 `video.en.srt`；本回合 TubeAlfred 额度不足未用）。ASR 常把 **post-training** 听成 “post trading”、**Constitutional AI** 听成 “for bricks / constitutional AI for bricks”、**rubrics** 偶发糊成相近词、**DAgger** / **MiniLLM** / **RLAIF** / **OPD** / **MOPD** / **OPSD** / **Tülu** / **UltraFeedback** 等专名易错。术语、公式、页码与数字 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 7（Chapter 12）。不含 Lecture 6 的 DPO 全文推导，也不含 Q&A 2 整场；但 Q&A 2 对 Lecture 7「KD as RL advantage」页有勘误提示，见文末。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/59**。PDF 元数据创建时间约 **2026-11-30**（Asia/Shanghai），晚于 2026-06 录制，可能已含后续修订。

---

## 目录

1. [开场：合成数据如何走进现代后训练](#1-开场合成数据如何走进现代后训练)
2. [本集计划与定义](#2-本集计划与定义)
3. [在书中的位置与管线角色](#3-在书中的位置与管线角色)
4. [Part 1：合成数据的用途与人机平衡](#4-part-1合成数据的用途与人机平衡)
5. [Model collapse：过时的恐慌](#5-model-collapse过时的恐慌)
6. [标志性数据集与规模跃迁](#6-标志性数据集与规模跃迁)
7. [「蒸馏」的两种含义](#7-蒸馏的两种含义)
8. [Part 2 铺垫：经典 KD 与合成数据管线](#8-part-2-铺垫经典-kd-与合成数据管线)
9. [记号、词级 KD、序列级 KD](#9-记号词级-kd序列级-kd)
10. [SEQ-KD ≡ 在教师生成文本上做 SFT（前向 KL）](#10-seq-kd--在教师生成文本上做-sft前向-kl)
11. [曝光偏差与 DAgger 类比](#11-曝光偏差与-dagger-类比)
12. [从 off-policy 到 on-policy](#12-从-off-policy-到-on-policy)
13. [OPD 目标：学生采样 + 反向 KL](#13-opd-目标学生采样--反向-kl)
14. [前向 KL vs 反向 KL](#14-前向-kl-vs-反向-kl)
15. [把 KD 当成 RL advantage](#15-把-kd-当成-rl-advantage)
16. [MOPD 与 OPSD](#16-mopd-与-opsd)
17. [从离线 KD 到自蒸馏：三张方向图](#17-从离线-kd-到自蒸馏三张方向图)
18. [Part 3：RLAIF 与 Constitutional AI](#18-part-3rlaif-与-constitutional-ai)
19. [Part 4：Rubrics——按 prompt 的 AI 反馈](#19-part-4rubrics按-prompt-的-ai-反馈)
20. [结论](#20-结论)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)

---

## 1. 开场：合成数据如何走进现代后训练

![Lecture 7 标题页](slides/01_title.webp)

Nathan 开场：这是配套 RLHF Book 的 **Lecture 7**，相对独立——讲 **合成数据如何进入现代后训练**，以及由此催生的核心方法 **on-policy distillation（OPD）**；也覆盖 **Constitutional AI / RLAIF** 与 **rubrics**。录制语境约 **2026**；他强调 OPD 是近年工具箱里 **最新进入「核心方法」档** 的一员，也是本书较晚补进的章节之一。

![Why synthetic data took over](slides/02_why_synthetic.webp)

**早期 RLHF**：高质量回复与可靠反馈几乎只能靠 **人类数据**。模型变强后，这个假设迅速瓦解。投影片三点：

1. **更便宜、更快迭代**：合成数据把后训练实验的价格打下来，让买不起人类数据管线的人也进得来；收集时间大幅缩短，支撑今天常听到的 **RSI（recursive self-improvement）** 叙事。
2. **能力门槛**：真正好用的合成后训练，大致要等到 **GPT-4 级** 模型。口播补充：从 GPT-3.5 时代到 GPT-4 / 开权近似能力模型扩散后，合成数据才真正「普惠」；**Llama 2、GPT-3.5-Turbo** 一代还不够稳，既难当可靠生成器，也难当可靠监督者。**LLM-as-a-judge** 能力也是在 **GPT-3.5 → GPT-4** 跃迁中冒出来的。
3. **后训练的重心**：今天要冲前沿，**几乎必须**用合成数据。**Distillation（蒸馏）** 成了把更强模型能力迁到学生模型上的统称。

口播补充：当年写书时社区还在争论「合成数据能不能扛一切」；录制时现实已是 **「合成数据几乎做一切」**——人类仍在绝对前沿提供焦点信号，但大规模训练循环里喂给模型的，主要是 **别的语言模型的输出**。

---

## 2. 本集计划与定义

![This lecture outline](slides/03_this_lecture.webp)

**定义（投影片加粗）**：**合成数据** = 用于训练某个 AI 模型、且 **至少有一部分由另一个 AI 模型生成** 的训练数据。定义非常宽。

**大致计划**：

1. 合成数据的 **角色**；
2. 用合成数据做的 **一般蒸馏**；
3. 通向 **on-policy distillation** 的路径（本集 **技术核心**）；
4. **AI feedback** 与 **Constitutional AI**；
5. **Rubrics**——按 prompt 的 AI 反馈。

口播自我吐槽：本集开头像「轻松科普」，后半其实 **很密**——先用「在强模型输出上训练」把人哄进来，再把 OPD 的数学讲透。

---

## 3. 在书中的位置与管线角色

![Lecture 7 where it sits](slides/04_where_sits.webp)

对应书结构里 **「Data & preferences」** 一块的第 **12** 章：**Synthetic data & CAI**。前面已讲完指令微调、奖励模型、RL、推理、直接对齐、拒绝采样等核心训练块；后面还有偏好本质、过优化、正则、评测、人设等。

![Where synthetic data sits in a pipeline](slides/05_pipeline.webp)

后训练管线的移动部件：

1. 收集 / 生成 **prompts**；
2. 为 SFT 生成 **completions**；
3. 为 RLHF 收集 **preferences**；
4. 为 RLVR 打 **rewards**；
5. 过滤、清洗……贯穿以上。

**今天**：别的语言模型产生的合成数据几乎 **灌满每一格**——从种子扩写 prompt、生成 completion、标偏好、到为 RL 做答案核验。本集也会覆盖围绕这些想法长出来的训练方法。现代后训练往往是多轮反馈与优化；合成数据喂养了环路的大部分。

---

## 4. Part 1：合成数据的用途与人机平衡

![Part 1 section](slides/06_part1_roles.webp)

![What synthetic data is used for](slides/07_what_used_for.webp)

同一「教师」模型可被复用到多种角色：

- 从种子例子 **生成新 prompt**（如 Self-Instruct / Wang et al., 2023）；
- **改写 / 扩写** 已有 prompt；
- 为 prompt **生成 completion**（如 Numina 等数学数据管线）；
- 提供 **AI feedback** 以构造偏好数据（如 UltraFeedback / Cui et al., 2023）；
- **过滤** completion 质量（如 Superfiltering）；
- 把答案 **核验** 成 RL 奖励。

![The balance between human and synthetic data](slides/08_balance_human.webp)

**并非均匀取代人类数据**：

| 环节 | 大致格局 |
| --- | --- |
| **指令数据（SFT）** | 合成侧大体 **赢了**——规模上蒸馏往往压过多数人类写手 |
| **偏好数据（RLHF）** | **混合**——学术上 AI 偏好常表现可比；前沿实验室仍把 **人类偏好数据** 当竞争护城河 |
| **评测** | LLM-as-a-judge 便宜地扩大量化打分；但基准与真值标签仍需人类锚定 / 相关 |

口播要点：**人类策展** 往往决定前沿方向并播种初始进展，再用合成数据 **规模化**；ChatGPT 前后人类数据仍是进步的核心驱动之一。

---

## 5. Model collapse：过时的恐慌

![Model collapse figure](slides/09_model_collapse_1.webp)

常见批评（Shumailov et al., 2024）：模型反复吃自己的生成，会把有效训练分布 **收窄**——尾部先丢，稀有事实与风格被低估，小错误跨代放大。

![Model collapse is avoidable](slides/10_model_collapse_2.webp)

Nathan 的立场：**真正灾难式的 collapse** 多半是 **未过滤、单模型、纯自训练** 闭环的失败模式。实践中可通过：

- 混入真实 / 人类数据；
- 使用 **多样教师**；
- 去重；
- 强质量过滤。

证据表明合成数据 **可以且应当** 大规模使用，而不必落入最强 collapse 故事那种灾难回归（Gerstgrasser et al., 2024；Feng et al., 2024 等）。口播：早期恐慌很响，但今天认真做后训练的人 **不会** 再把「绝不能用合成」当真。

---

## 6. 标志性数据集与规模跃迁

![Canonical early synthetic datasets](slides/11_canonical_datasets.webp)

几个定义时代的数据集（投影片表）：

| 数据集 | Prompts | Tokens（约） | 角色印象 |
| --- | --- | --- | --- |
| **Stanford Alpaca**（2023） | 52K | ~10M | 早期 chat SFT |
| **UltraFeedback**（Cui et al., 2023） | —（本页表未列） | — | 推动 DPO 浪潮的合成偏好 |
| **Tülu 3**（2024） | ~1M | ~500M | RLVR 前的代表性 SFT 集 |
| **OpenThoughts 3**（2025） | 1.2M | ~10B | 通用推理向 |

口播强调：规模从 Alpaca 量级跳到 **百万 prompt / 数十亿 token**，是后训练「合成化」的直观证据。

---

## 7. 「蒸馏」的两种含义

![Two meanings of distillation](slides/12_two_meanings.webp)

1. **技术义（Knowledge Distillation）**：训练较小 **学生** 去匹配更强 **教师** 的 **完整输出分布**——**软标签**，不是 one-hot（Hinton et al., 2015）。本集后半会认真推。
2. **口语义（今天社区用法）**：「用更弱模型去训练在更强模型的 **输出** 上。」人们说「中国开源模型在蒸馏 GPT/Claude」时，多半指这个。

投影片另有 Interconnects 延伸阅读（How much does distillation really matter…；The distillation panic）——口播鼓励对「蒸馏恐慌」与开源生态保持清醒，不必被前沿实验室的修辞牵着走。

---

## 8. Part 2 铺垫：经典 KD 与合成数据管线

![Classic knowledge distillation](slides/13_classic_kd.webp)

**Distillation 1**：经典 KD——学生对齐教师的 **软概率分布**，用 **KL**；师生看同一输入；温度 \(\tau>1\) 软化分布，暴露类间关系（Hinton et al., 2015）。

![Synthetic-data generation pipeline](slides/14_synth_pipeline.webp)

**Distillation 2**：合成数据生成管线——prompt → 强模型生成 completion → 配对成数据集 → 用标准监督学习微调更小模型。更复杂的管线会编辑 completion、造偏好对、做质量过滤。图故意画得很简单。

**推理模型改变了什么（投影片侧栏）**：

- 早期简单：在强模型 **API 输出** 上训练即可；
- 推理模型后，你想要 **推理轨迹（traces）**，而封闭 API 常 **不再返回**；蒸馏于是转向：
  - 更激进的 jailbreak 去捞隐藏轨迹（有争议）；
  - 更常依赖 **开权模型**——有权重就能拿到完整轨迹。

---

## 9. 记号、词级 KD、序列级 KD

![Part 2 section](slides/15_part2_opd.webp)

![Setup and notation](slides/16_setup_notation.webp)

Hinton / Vinyals / Dean 的 KD 用 **软标签**（下一 token 的完整分布），而不是下一词预测的 one-hot。迁到自回归 LM 时，把损失 **按 token 分解**。

**记号纪律（本集核心）**：

| 符号 | 含义 |
| --- | --- |
| \(s\) | 源 prompt |
| \(u=(u_1,\ldots,u_J)\) | **教师** 的完整输出序列 |
| \(\mathcal{V}\) | 词表（tokenizer） |
| \(q\) | 教师下一 token 分布；\(p\) 为学生 |
| \(a\) | 稍后留给 **学生采样** 的 completion（on-policy / RL 记号） |

**\(u\) vs \(a\) 的分裂，就是「on-policy」要表达的全部要点。**

![Word-level KD](slides/17_word_kd.webp)

**词级（per-token）KD**（Kim & Rush, 2016 把 Hinton 软标签接到每个位置）：

\[
\mathcal{L}_{\mathrm{WORD\text{-}KD}}
= -\sum_{j=1}^{J}\sum_{k=1}^{|\mathcal{V}|}
q(u_j = k \mid s, u_{<j})\,\log p(u_j = k \mid s, u_{<j}).
\]

在每个位置匹配教师对 **整个词表** 的下一 token 分布——软标签。听起来贵，其实仍是每个位置 \(|\mathcal{V}|\) 个概率，与普通交叉熵同阶 \(O(J\,|\mathcal{V}|)\)。**难的是整段序列上的匹配**（下一页）。脚注：把 “word-level” 读成 tokenizer 上的 per-token。

![Sequence-level KD](slides/18_seq_kd.webp)

**序列级 KD**：教师在整段序列空间 \(\mathcal{U}\) 上的分布求和不可行（指数级序列），于是用 **mode 近似**：教师用 beam search 等生成一条高概率 \(\hat{u}=\mathrm{BeamSearch}_q(s)\)，学生对其做普通 NLL：

\[
\begin{aligned}
\mathcal{L}_{\mathrm{SEQ\text{-}KD}}(s)
&= -\sum_{u \in \mathcal{U}} q(u \mid s)\log p(u \mid s) && \text{不可行}\\[4pt]
&\approx -\log p(\hat{u} \mid s) && \text{教师 ≈ 落在 }\hat{u}\text{ 的点质量}\\[4pt]
&= -\sum_{j=1}^{|\hat{u}|}\log p(\hat{u}_j \mid s, \hat{u}_{<j}).
\end{aligned}
\]

旁注：早期一波离线 KD（DistilBERT、TinyBERT）是分类器 / 表征模型上的离线蒸馏，**不是**这里的序列蒸馏，但共享同一波研究动量。WORD-KD 是 Kim & Rush 文中的 baseline；SEQ-KD 的目标是在 **教师生成的新数据** 上给监督信号并提分。

---

## 10. SEQ-KD ≡ 在教师生成文本上做 SFT（前向 KL）

![SEQ-KD connects to SFT final](slides/19_seq_kd_equals_sft.webp)

推导骨架（两页动画收束到本页）：

1. 交叉熵 \(H(q,p)=-\sum_z q(z)\log p(z)\)；
2. 加减教师自身熵项 \(\sum_z q(z)\log q(z)\)；
3. 得到 \(H(q,p)=H(q)+D_{\mathrm{KL}}(q\|p)\)；
4. \(H(q)\) 与学生无关 → **最小化交叉熵 ≡ 最小化前向 KL**：

\[
\boxed{\ \min_p H(q,p)\ \equiv\ \min_p D_{\mathrm{KL}}(q\|p)\quad\text{（前向 KL：离线 KD 与 SFT 的方向）}\ }
\]

因此：**序列级 KD 就是在教师生成文本上做 SFT**——所谓 **offline KD**：生成往往提前由教师跑好。口播：你会发现后训练里「期望奖励 / 管 KL」的数学反复出现；这里又一次落到 **管 KL**。

---

## 11. 曝光偏差与 DAgger 类比

![Exposure bias](slides/20_exposure_bias.webp)

**Offline KD** 在 **教师轨迹** \(u\sim\pi_T\) 上按 token 匹配（\(q=\pi_T,\,p=\pi_\theta\)）：

\[
\mathcal{L}_{\mathrm{KD}}(\theta)
= \mathbb{E}_{s \sim \mathcal{D},\, u \sim \pi_T(\cdot \mid s)}
\sum_t D_{\mathrm{KL}}\!\left(\pi_T(\cdot \mid s, u_{<t}) \,\|\, \pi_\theta(\cdot \mid s, u_{<t})\right).
\]

测试时学生在 **自己的策略** 下 rollout：

\[
\mathcal{L}_{\mathrm{eval}}(\theta)
= \mathbb{E}_{s \sim \mathcal{D}_{\mathrm{test}},\, a \sim \pi_\theta(\cdot \mid s)}\ \ell_{\mathrm{task}}(s, a).
\]

因为 \(\pi_T\neq\pi_\theta\)，训练与测试前缀来自不同状态分布——**exposure bias（曝光偏差）**：学生更容易 **错误累积**（Arora et al., 2022；Song & Zheng, 2026 survey）。

![DAgger analogy](slides/21_dagger.webp)

接到模仿学习：**DAgger**（Ross et al., 2011）在 **智能体自己的 rollout** 上训练，由 oracle（教师）标注「本该采取的动作」。

若学生在教师诱导状态上逐步误差 ≤ \(\varepsilon\)，监督式模仿分析表明：沿学生采样的长度 \(L\) 轨迹，累积损失可到 **\(O(\varepsilon L^2)\)**。对 LLM 这主要是 **类比**——token 损失是分布型（KL），不是 0-1 动作不一致。

---

## 12. 从 off-policy 到 on-policy

![From off-policy to on-policy](slides/22_off_to_on.webp)

- Offline KD 里，一个次优 token 就能把学生生成轻轻推到 **分布外**；训练时从没见过这类前缀，下一步更容易再错。
- **On-policy distillation**：**迭代地由学生采样**，在学生 **自己访问过的状态** 上用教师监督。
- 在 DAgger 的交互分析下，复合误差从 \(O(\varepsilon L^2)\) 降到 \(O(\varepsilon L)\)。
- **MiniLLM**（Gu et al., 2024）把 **反向 KL** 放进策略梯度框架；同期工作把 on-policy KD 接到模仿学习（Agarwal et al., 2024）——后者更接近今天常用的蒸馏形态。

---

## 13. OPD 目标：学生采样 + 反向 KL

![The on-policy distillation objective](slides/23_opd_objective.webp)

令 \(a=(a_1,\ldots,a_L)\) 为从 **学生** \(\pi_\theta(\cdot\mid s)\) 采样的 completion，token 级状态 \(s_t=(s,a_{<t})\)；教师 \(\pi_T\) **固定**：

\[
\boxed{\
\mathcal{L}_{\mathrm{OPD}}(\theta)
= \mathbb{E}_{s,\, a \sim \pi_\theta(\cdot \mid s)}
\sum_t D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_T(\cdot \mid s_t)\right)
\ }
\]

这已进入第 6 章的 **采样 / 期望 / 策略梯度** 语言——自然接到现代 RL 训练基建（交替 generate-and-update）。

**关键翻转**：从学生采样，也把要最小化的 KL 方向从 **前向** \(D_{\mathrm{KL}}(\pi_T\|\pi_\theta)\) 翻成 **反向** \(D_{\mathrm{KL}}(\pi_\theta\|\pi_T)\)。

口播（约 24:47 起）：这里不再出现教师轨迹 \(u\)；动作来自 \(\pi_\theta\)；状态是「到当前位置为止的前缀」；教师只负责在这些状态上给监督。

---

## 14. 前向 KL vs 反向 KL

![Forward vs reverse KL](slides/24_fwd_rev_kl.webp)

**谁被采样，谁就站在 KL 的左边**——方向由采样分布决定：

| | Offline KD / SFT（**前向 KL**） | On-policy distillation（**反向 KL**） |
| --- | --- | --- |
| 期望 | \(z\sim\pi_T\)（固定教师数据，**off-policy**） | \(z\sim\pi_\theta\)（你正在训的模型，**on-policy**） |
| 公式 | \(D_{\mathrm{KL}}(\pi_T\|\pi_\theta)=\mathbb{E}_{z\sim\pi_T}[\log\frac{\pi_T}{\pi_\theta}]\) | \(D_{\mathrm{KL}}(\pi_\theta\|\pi_T)=\mathbb{E}_{z\sim\pi_\theta}[\log\frac{\pi_\theta}{\pi_T}]\) |
| 行为 | **Mass-covering**：教师有质量而学生→0 时 log-ratio 爆炸 → 学生必须覆盖教师可能说的一切 | **Mode-seeking**：只惩罚学生自己放了质量、教师不喜欢的地方 → 塌向教师的众数 |
| 备注 | — | 为何反向 KL 常更好：见书 **Chapter 15** |

口播：若你记不清谁是 forward / reverse，就盯 **期望写在谁头上**——那一侧在 KL 左边。

---

## 15. 把 KD 当成 RL advantage

![KD as an RL advantage derivation](slides/25_kd_advantage_1.webp)

近期实现（口播点名 Thinking Machines 2025 博文为实践 canonical；投影片引 Lu et al. 等）直接把 KD 距离当奖励：把 **负的** 每 token 反向 KL 贡献当作 advantage。

在状态 \(s_t\)，反向 KL 是对学生采样 token 的期望：

\[
D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_T(\cdot \mid s_t)\right)
= \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\!\left[\log \pi_\theta(a_t \mid s_t) - \log \pi_T(a_t \mid s_t)\right].
\]

实践中 **不必对词表求和**：单个采样 token 是该 KL 的无偏估计 \(\hat{D}_{\mathrm{KL}}\)（Schulman 关于 KL 近似的讨论），per-token advantage 为其相反数：

\[
A_t^{\mathrm{OPD}}
= -\hat{D}_{\mathrm{KL}}
= \log \pi_T(a_t \mid s_t) - \log \pi_\theta(a_t \mid s_t).
\]

![KD as an RL advantage takeaways](slides/26_kd_advantage_2.webp)

要点：

- 教师更可能的 token → **正** advantage；更不可能 → **负**；
- 形式 \(\log\pi_T-\log\pi_\theta\) **看起来像** 前向 KL 项——使它成为 **反向** KL 的，是 **\(a_t\sim\pi_\theta\)（学生采样）**，不是符号本身；
- 教师 log-prob 差距是 **稠密、token 级** 反馈——可能比稀疏可验证奖励或单一标量奖励模型分更丰富；
- 可叠进现代 RL 器械，例如与 **GRPO** 的 group 归一化等一起做更复杂的 reward shaping。

**重要勘误提示**：课程 **Q&A 2** 开场有一条 *Correction: the KD-as-RL-advantage slide (Lecture 7)*。本笔记截图来自 **2026-11-30** 官方 PDF，已强调「采样决定方向」；若你对照更早录屏帧发现符号/叙述不一致，**以最新官方 HTML/PDF 与 Q&A 2 勘误为准**。

---

## 16. MOPD 与 OPSD

![Multi-teacher OPD](slides/27_mopd.webp)

**MOPD（Multi-teacher On-Policy Distillation）**：多个教师——领域专家（数学、代码）或更早 checkpoint——对每个 prompt 有混合权重 \(w_k(s)\)（\(\sum_k w_k(s)=1\)）：

\[
\mathcal{L}_{\mathrm{MOPD}}(\theta)
= \mathbb{E}_{s,\, a \sim \pi_\theta(\cdot \mid s)}
\sum_t \sum_k w_k(s)\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid s_t) \,\|\, \pi_{T_k}(\cdot \mid s_t)\right).
\]

规模化组织可分工：多组训专家教师，再蒸馏进最终学生（投影片举例 DeepSeek-V4-Pro、MiMo-V2-Flash）。更多映射见 Nathan 与 Finbarr Timbers 的课程对话视频。

![Self-distillation OPSD](slides/28_opsd.webp)

**OPSD（On-Policy Self-Distillation）**：绝对前沿没有「更强教师」可蒸馏。教师变成 **同一模型，但条件在特权信息上**——推理时学生看不到的 hint（Zhao et al., 2026 Self-Distilled Reasoner 等）。自蒸馏梯度告诉模型：hint 之后的那些 token 路径是错的，用 OPD 风格损失把课吸收进去。

**Cursor Composer 2.5**（基于 Kimi K2.5）实践印象（投影片）：

1. judge 对照常见 bug 列表审 RL 轨迹；
2. 发现 bug 时插入 hint（测试时不会出现的特权信息）；
3. 模型对自己「带 hint 的续写」做 KD 损失，学会 **不靠 hint 也到达**；
4. token 空间里的 hint 足以自纠正——如何构造该信号（privileged information）仍是活跃课题。

口播补充：这类方法通常需要 **领域内已经很强的底座** 与良好的分布控制；弱模型上的学术复现可能吃力，但前沿上自蒸馏可以非常有杀伤力。

![OPD becoming popular](slides/29_opd_popular.webp)

伴随推理 / agentic 模型，师生 KD 回潮。投影片点名用新形态知识蒸馏训练的领先模型包括：**Qwen3**、**MiMo-V2-Flash**（引入 MOPD）、**DeepSeek-V4-Pro** 等。

**硬约束**：per-token KD 通常要求师生 **共享 tokenizer**——在后训练方法里少见，也解释了它为何特别适合 **同一实验室 / 同一模型族** 内部。

---

## 17. 从离线 KD 到自蒸馏：三张方向图

![Sequence KD directionality](slides/30_directionality_seqkd.webp)

**Sequence KD**：教师 **离线** 生成 rollout；学生用交叉熵去匹配这些 **固定目标**。

![OPD directionality](slides/31_directionality_opd.webp)

**On-policy distillation**：谁生成翻转——rollout 来自 **学生**（例如在 RL 环内）；独立教师对学生访问过的每个 token 打 **per-token KL**。

![OPSD directionality](slides/32_directionality_opsd.webp)

**On-policy self-distillation**：一个模型分饰两角——把特权信息（hint）写入上下文，造出教师轨迹，**没有**独立教师模型。

这三张图是本集「技术核心」的视觉收束：从「吃教师产出的静态数据」→「在自己状态上被教师纠正」→「用 hint 自己当教师」。

---

## 18. Part 3：RLAIF 与 Constitutional AI

![Part 3 section](slides/33_part3_rlaif.webp)

口播（约 37:11）：蒸馏数学告一段落，进入更偏综述的 AI 反馈与宪法式方法——但密度依旧不低。

![RLAIF](slides/34_rlaif.webp)

**RLAIF（Reinforcement Learning from AI Feedback）**：用 AI 近似人类数据步骤，最早从成对偏好做起。初期有「到底行不行」的争论，后来逐渐变成默认选项。成本印象（投影片估计）：

- 一条 **人类** 偏好：约 **\$1–\$10+** / prompt；
- **AI** 反馈（如 GPT-4o）：约 **\< \$0.01** / prompt。

人类劳动成本大致平坦，模型性价比持续下降 → 让更多人能做 RLHF 实验。

![Bias-variance tradeoff](slides/35_bias_variance.webp)

Nathan 听过的口语经验法则：

- **人类数据**：高噪声、**低偏差**——难收集过滤，但收拾好后信号很可靠；
- **合成偏好**：低噪声、**高偏差**——上手快，但可能把系统性的二阶效应烤进数据。

![Balancing human and AI feedback](slides/36_balancing_feedback.webp)

- 早期 RLAIF 文献常宣称 AI 可完全替代人类（尤其聊天任务）；
- 后续更细：在更广评测（含推理）上，最好的混合往往是 **难例给人、多数给 AI**；
- 尚无研究在 **所有领域** 画清人机配比——也反映开放学术难啃高质量人类数据；
- **工业现实**：人类偏好数据仍被视为重大护城河（也可能来自 prompt 分布、隐式反馈等）；人类数据仍在用。

![Building specialized judge models](slides/37_judge_models.webp)

若大量用 AI 反馈或 LLM-as-a-judge：要不要专用 judge？

- LLM 作评委不一致、有 **self-preference bias**（偏爱自己的生成）；
- 专用 critic（Prometheus / Prometheus 2 等）存在，但在公开后训练配方里 **并不普遍**；
- 均衡点：前沿模型本身已被狠狠训过「会评判」→ 除非任务有 **公网没有的私有数据**，否则很少需要自建。

![CAI intro](slides/38_cai_intro.webp)

**Constitutional AI（CAI）**：Anthropic 为早期 Claude 记录下来的、最早大规模把合成数据用于 RLHF 的方法之一（Bai et al., 2022）。「CAI」既指那套具体技术，也常被口语化；Anthropic 现在仍用 constitution，但流程已大变——确实容易混淆。

该论文也创造了 **RLAIF** 一词，加剧与 CAI 的关系混乱。投影片金句：

> **CAI 是点燃更广 RLAIF 领域的范例。CAI ⊂ RLAIF。**

CAI 用两种方式造合成数据：指令侧 + 偏好侧；**更有名、影响更大的是偏好侧**。

![CAI original diagram](slides/39_cai_diagram.webp)

两阶段（原论文图）：

1. **监督阶段（上）**：模型按 constitution 对 red-team 回复做 critique & revise，微调得到 **SL-CAI**；
2. **RL 阶段（下，RLAIF）**：在 AI 比较上训偏好模型，再 RL 得到最终 **RL-CAI**。

![CAI stage 1](slides/40_cai_stage1.webp)

**Stage 1**：constitution \(\mathcal{C}\) 是人类写的原则集（「是否鼓励暴力？」「是否真实？」等）。模型反复采样原则 \(c_i\)，把对 prompt \(x\) 的最新输出 \(y^i\) 改到更符合 \(c_i\)：

\[
\{c_0,\ldots,c_{n-1}\}\longrightarrow\{y^0,\ldots,y^n\}
\quad\Longrightarrow\quad
\text{SFT 点 }(x,y^n).
\]

再在精炼数据集上微调。这类 critique 手法也广泛用于过滤与合成数据生成。

![CAI stage 2](slides/41_cai_stage2.webp)

**Stage 2**：给反馈模型：prompt \(x\)、原则子集、两条 completion \(y_0,y_1\)（标 A/B）。模型选更优质、更符合原则的一边 → 之后按常规 RLHF 走，故称 **RLAIF**。

旁注：与生成式奖励模型 / LLM-as-a-judge 演进相连（见第 5 章 / Lecture 2）。早期可读 `The answer is:` 后 A/B 的 token 概率；现代生成式奖励模型会先解释再选择。

---

## 19. Part 4：Rubrics——按 prompt 的 AI 反馈

![Part 4 section](slides/42_part4_rubrics.webp)

![Why rubrics became popular](slides/43_rubrics_why.webp)

口播（约 45:50）：rubrics 在 **RLVR** 之后变热——人们想把 RL 扔到更多领域，但很多任务 **没有** 清晰可验证答案。

投影片要点：

- 把 RLVR 的思想扩到 **无清晰可验证答案** 的任务；
- 为 prompt 写「近可验证」标准，生成多个答案，RL 更新朝向更好的；
- 约 **2024 末–2025**，随 LLM judge 与合成数据实践成熟而涌现；也受益于 RL 在前沿后训练中更可及；
- 已在科学推理、事实性等方向见增益（Gunjal / Viswanathan / Rezaei / Liu 等）。

![A rubric example](slides/44_rubric_example.webp)

对无唯一正确答案的 prompt，按带标签标准打分。例（缩写）：博物馆策展人荐 5 件冷门展品……

- `[Hard Rule]`：原子、必须通过的检查项（恰好五件、不同文化时代、简述意义……）；
- `[Principle]`：更软的质量原则（清晰组织、激发好奇……）。

标签编码优先级（数字也可以）；各子项贡献总分。

![Per-prompt generation via a meta-prompt](slides/45_meta_prompt.webp)

**按 prompt 生成 rubric**，以提高质量并抗过优化。例如：领域级基础 rubric + 监督 LM 按题细化（Gunjal et al., 2025）。Meta-prompt 会要求 7–20 条、标题、描述、权重（Essential / Important / Optional / Pitfall）并输出 JSON——真实 meta-prompt 很长且要贴合训练设置。

![Where rubrics are going](slides/46_rubrics_going.webp)

前沿扩展：高级指令遵循、deep research agent、研究 agent 评测、长文结构化 checklist 等——**非常通用的工具**。

---

## 20. 结论

![Synthetic data is the most common tool](slides/47_most_common_tool.webp)

收束金句：**除了搭基建以外，合成数据是研究者做出强模型时最常用的单一工具。**

这些技术会继续变复杂；Nathan 写书起步时，搭合成数据工作流还挺费劲，现在已是熟路。细节上仍有大量开放问题，但往往是 **问题域本身的技术反射**，而不是「该不该用合成」的二选一。

![Thank you](slides/48_thank_you.webp)

欢迎提问；联系邮箱与 Interconnects / rlhfbook.com 见投影片。下一课进入偏好与偏好数据等主题。

---

## 21. 工程经验

1. **先分清你在做哪一种「蒸馏」**：口语「吃强模型输出做 SFT」≠ 技术义「匹配教师全分布」。SEQ-KD 在数学上就是 **教师数据上的 SFT / 前向 KL**。
2. **记号锁死 \(u\)（教师轨迹）vs \(a\)（学生采样）**：写错采样分布，KL 方向与「是否 on-policy」会一起错。
3. **Offline KD 要警惕曝光偏差**：教师前缀上拟合再好，学生自回归一偏就可能复合出错；长生成尤其危险。
4. **OPD 的默认实现心智模型**：学生 rollout → 在访问状态上取教师/学生 logprob → \(A_t=\log\pi_T-\log\pi_\theta\) → 丢进现有 PG/GRPO 等器械。稠密 token 信号是卖点。
5. **记住：看起来像前向的 log 差，因为从学生采样，才是反向 KL**。调符号前先问「谁在采样」。
6. **MOPD 适合组织分工**：多专家教师 + per-prompt 权重；注意 tokenizer 对齐与权重调度。
7. **OPSD / 特权信息** 更像前沿招式：需要强底座与可靠 judge/hint 设计；弱模型上别指望「开箱即神」。
8. **人机数据按环节配比，不要一刀切**：SFT 可大胆合成；偏好与评测保留人类锚；工业上人类偏好仍可能是护城河。
9. **防 model collapse 靠工程卫生**：混真实数据、多教师、去重、强过滤——而不是禁用合成。
10. **Rubrics**：把「不可验证」任务拆成近可验证检查表；**按 prompt 生成** 并区分 Hard Rule / Principle，减轻过优化。
11. **CAI ⊂ RLAIF**：别把「Constitutional AI」四个字当成今天 Anthropic 全管线的同义词；学的是 **critique-revise + AI 偏好** 范式。
12. **对照 Q&A 2 勘误与最新幻灯**：Lecture 7 的 KD-advantage 页在学员答疑里被点名修正过。

---

## 22. 数字核对与口播勘误

| 主题 | 口播 / ASR | 以屏幕 / 官方材料为准 |
| --- | --- | --- |
| 课程 / 主题 | “post trading” | **post-training** |
| Constitutional AI | “constitutional AI for bricks” | **Constitutional AI**；后接 **rubrics** 等 |
| 章节时间 | yt-dlp `chapters` JSON 缺/错 OPD 段 | 视频描述：**24:47** OPD；**37:11** CAI；**45:50** rubrics |
| 数据集规模 | ASR 数字易糊 | 表：**Alpaca 52K / ~10M**；**Tülu 3 ~1M / ~500M**；**OpenThoughts 3 1.2M / ~10B** |
| 人类 vs AI 偏好成本 | 口播数量级 | 投影片：**\$1–\$10+** vs **\<\$0.01** |
| DAgger / MiniLLM / UltraFeedback / Tülu / Qwen3 / MiMo / DeepSeek | ASR 专名不稳 | 以投影片与参考文献页为准 |
| OPD advantage 符号 | 口播强调「KL 要最小化故 advantage 取负」 | 终稿：\(A_t^{\mathrm{OPD}}=\log\pi_T-\log\pi_\theta\)；**采样自学生 ⇒ 反向 KL** |
| KD-advantage 页 | Q&A 2 明确有 correction | **以最新官方 PDF/HTML + Q&A 2 为准**（本笔记 PDF 日期约 2026-11-30） |
| 「KL 是距离」 | 口播偶用 distance 口语 | Q&A 2 另有勘误：KL **不是**对称距离；本集仍写 \(D_{\mathrm{KL}}\) |
| 页数 | — | 官方 PDF **59** 页（*Lambert n/59*） |
| 时长 | — | **2980 s ≈ 49:40–49:41** |
| 上传日 | — | **2026-06-23** |

不确定、且无法从画面核对的数字或从句，一律标 **「以屏幕为准」**，不臆造口播内容。

---

## 23. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=6nyJ8y8ghsE |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML | https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/ |
| 本集投影片 PDF | https://rlhfbook.com/teach/course/lec7-chap12-synthetic-data/slides.pdf |
| Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec7-chap12-synthetic-data.md |
| 课程总页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 代码 | https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| Thinking Machines OPD 博文 | https://thinkingmachines.ai/blog/on-policy-distillation |
| Hinton et al. 2015 KD | Distilling the Knowledge in a Neural Network |
| Kim & Rush 2016 | Sequence-Level Knowledge Distillation |
| Ross et al. 2011 DAgger | A Reduction of Imitation Learning… |
| Bai et al. 2022 CAI | Constitutional AI |
| Colloquium | https://github.com/natolambert/colloquium |

---

*本笔记仅覆盖 Lecture 7 这一集。字幕为 YouTube 英文 ASR；公式与专名以官方投影片为准。*
