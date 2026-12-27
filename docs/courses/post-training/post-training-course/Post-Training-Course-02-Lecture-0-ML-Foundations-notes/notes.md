# ML Foundations (prerequisites) for Post-Training｜Post-Training Course, Lecture 0 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（自回归 LM、LM head / softmax / log-prob、一张训练样本的张量解剖、三种 mask、解码、交叉熵、梯度下降、pre→mid→SFT、KL / 熵、sigmoid 偏好似然、LM 作为 MDP、以及这些工具如何拼成 post-training）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **ML Foundations (prerequisites) for Post-Training \| Post-Training Course, Lecture 0** |
| 视频 | https://www.youtube.com/watch?v=MMDNaeIFVy8 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 2**） |
| 时长 | **约 23:52**（本地 `ffprobe` **1432.23 s**） |
| 上传日期 | **2026-06-24**（YouTube / TubeAlfred） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；幻灯片页脚 *Lambert n/31*） |
| 官方投影片 | https://rlhfbook.com/teach/course/lec0-prereq-review/ （[PDF](https://rlhfbook.com/teach/course/lec0-prereq-review/slides.pdf) · [Markdown 源](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec0-prereq-review.md)） |
| 课程页 | https://rlhfbook.com/course · 额外资源 https://rlhfbook.com/course#extra-resources |
| 相关 | [RLHF Book](https://rlhfbook.com/) · [Interconnects：GLM-5.2](https://www.interconnects.ai/p/glm-52-is-the-step-change-for-open) · Colloquium 幻灯片工具 |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction & Course Prerequisites |
| 01:37 | Language Models Overview |
| 02:47 | The LM Head |
| 04:29 | Softmax & Log-Probabilities |
| 06:13 | Anatomy of an LM Training Example |
| 06:37 | Computing LLM Probabilities（+ Phoebe the Dog） |
| 09:52 | Three Common Masks in Post-Training |
| 11:03 | A Small Decoding Review |
| 12:14 | Training an LM: Cross-Entropy |
| 13:23 | Optimization & Fine-Tuning |
| 13:55 | Pretraining to Midtraining to SFT Pipeline |
| 15:25 | Probability Essentials: KL Divergence & Entropy |
| 19:36 | Sigmoid & Pairwise Likelihood |
| 20:29 | Reinforcement Learning Framing (MDP) |
| 22:28 | Transitioning Tools into Post-Training |
| 23:12 | Recommended Resources & Wrap-Up |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（经 TubeAlfred 拉取；yt-dlp 直下字幕遇 HTTP **429**，视频本体用 yt-dlp 成功）。ASR 常把 **RLHF** 听成 “RHF / RHF book”、**PyTorch** 听成 “pietorch”、**Kullback–Leibler** 听成 “Kovac / Colbec libler”、**KL** 听成 “kale”、**Raschka** 听成 “Rasca”、**Sutton & Barto** 听成 “Sutton Narto”、**mid-training / post-training** 听成 “mid-raining / post-raining” 等。术语与公式 **以课堂画面与官方投影片 / Markdown 源为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集（课程进行中后补拍的 **Lecture 0** 先修回顾）。不含 Welcome、Lecture 1 及之后各集正文。

**画面说明**：截图均为源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）。左侧为完整幻灯片，右侧为讲者摄像头小窗；页脚常见 **Lambert *n*/31**。本集幻灯片用 **GLM 5.2** 起草后再人工编辑（标题页脚注与口播一致；**以屏幕为准**）。

---

## 目录

1. [开场：先修是什么、给谁看](#1-开场先修是什么给谁看)
2. [本集覆盖范围](#2-本集覆盖范围)
3. [什么是语言模型](#3-什么是语言模型)
4. [LM head](#4-lm-head)
5. [Softmax 与 log-probabilities](#5-softmax-与-log-probabilities)
6. [一张 LM 训练样本的解剖（张量形状）](#6-一张-lm-训练样本的解剖张量形状)
7. [同一路径的 PyTorch 逐步展开](#7-同一路径的-pytorch-逐步展开)
8. [Post-training 里常见的三种 mask](#8-post-training-里常见的三种-mask)
9. [解码速览](#9-解码速览)
10. [用交叉熵训练 LM](#10-用交叉熵训练-lm)
11. [梯度下降与训练循环](#11-梯度下降与训练循环)
12. [Pretraining → mid-training → SFT](#12-pretraining--mid-training--sft)
13. [KL 散度与熵](#13-kl-散度与熵)
14. [熵 / 交叉熵 / KL 的统一图景与 Monte Carlo](#14-熵--交叉熵--kl-的统一图景与-monte-carlo)
15. [Sigmoid 与成对偏好似然](#15-sigmoid-与成对偏好似然)
16. [把语言模型看成 MDP](#16-把语言模型看成-mdp)
17. [RL 的目标，以及为何需要 RLHF](#17-rl-的目标以及为何需要-rlhf)
18. [这些工具如何变成 post-training](#18-这些工具如何变成-post-training)
19. [觉得生疏时的延伸阅读](#19-觉得生疏时的延伸阅读)
20. [工程经验](#20-工程经验)
21. [数字核对与口播勘误](#21-数字核对与口播勘误)
22. [本场关键链接速查](#22-本场关键链接速查)

---

## 1. 开场：先修是什么、给谁看

![标题页：Course Prereqs — The ML Foundations of LLM Post-Training](slides/01_title.webp)

观众问得最多的是：**读 RLHF Book / 听这门课之前需要会什么？** 本集被定位为 **LLM post-training 的 ML 基础**：书中会反复出现的那一类数学与直觉。目标读者是 **硕士 / 博士**（“当年自己学训模型时希望有人写的那本书”），但 Nathan 强调：在如今 AI 工具帮助下，只要愿意投入时间，材料其实相当可及。

**有趣元信息**：这套幻灯片在他写 GLM 评测文时，用 **GLM 5.2** 对着书内容起草，再人工改；相对他平时常用的 Opus / 短暂试过的其他模型，**GLM 5.2 在这套 deck 上表现得出奇地好**（屏幕脚注与口播均为 **GLM 5.2**，**以屏幕为准**）。

**硬先修**：一定的 **ML 知识** + **PyTorch** 熟悉度。若对 **loss、backward、梯度** 等毫无概念，这本书会很难——这些正是机器学习最底层的直觉。本 deck **不要求** 事先学过强化学习。

---

## 2. 本集覆盖范围

![What this review covers](slides/02_what_review_covers.webp)

幻灯片写明假设：会一点入门 ML（loss / 梯度 / 概率）和基本 PyTorch 张量操作；本集是 **自回归语言模型** 与课程反复用到的少数概念的复习：

- **Language models** — 自回归分解与 log-prob、**LM head**、softmax、交叉熵、张量形状解剖
- **Optimization** — 梯度下降、训练循环、**pretraining → SFT**
- **Probability** — **KL 散度**（连带熵）、sigmoid 与成对似然
- **Reinforcement learning framing** — MDP 设定与 RL 的目标

口播补充：相对正课各讲，这是 **较短、较简单** 的一集，给人一个入口。

![分隔页：Language models](slides/03_section_language_models.webp)

---

## 3. 什么是语言模型

![What a language model is](slides/04_what_lm_is.webp)

**定义**：语言模型学习一串 **tokens**（词 / 子词）的 **联合概率**，方式是 **自回归**——每一步预测只依赖前面的 token。

给定 \(x=(x_1,\ldots,x_T)\)，模型把序列概率分解为：

\[
P_\theta(x)=\prod_{t=1}^{T} P_\theta(x_t \mid x_1,\ldots,x_{t-1}).
\]

**现代主流**（ChatGPT / Claude / Gemini 等）是 **decoder-only Transformer**，建立在 **self-attention** 上：每个位置只 attend 自己和之前的位置。

右侧图示（**Vaswani et al., 2017**）：训练句 “I saw a **cat** on a mat (eos)”——前缀 “I saw a” 条件下，要把 **cat** 的概率 **抬高**、其它 token **压低**；目标是 one-hot，loss 为 \(-\log p(\mathrm{cat})\)。口播强调：你会在 LM 数学里 **反复看到这种把中间步展开成乘积 / 求和** 的写法。架构史（self-attention 为何在 2017 是突破）本课 / 本先修 **不展开**，但建议自行了解 Transformer。

---

## 4. LM head

![The LM head](slides/05_lm_head.webp)

Transformer **backbone** 在每个 token 上输出一个 **hidden state** 向量；**LM head** 是最后一层 **线性投影**，把 hidden 维投回 **词表（tokenizer 空间）**：

1. Hidden state \(\xrightarrow{\text{LM head}}\) **logits**（每个词表 token 一个分数）
2. 对 logits 做 **softmax** → 下一 token 的概率分布
3. 从该分布 **采样 / argmax** → 生成的 token

口播量级直觉：hidden 维可能是 **1024 / 2048** 一类；logits 则是整本词表，可能 **5 万～10 万** 个分数（**以屏幕与口播量级为准**）。

**为何 post-training 要反复提 head**：同一 backbone 可以挂 **不同 head、不同目标**。本课稍后第一个例子是 **reward-model head**（书 **Chapter 5**）——同样是 Transformer，换头、换目标。也可能是只输出 **一个标量质量分** 的线性头，或其它头。

---

## 5. Softmax 与 log-probabilities

![Softmax & log-probabilities](slides/06_softmax_logprobs.webp)

**Softmax** 把第 \(t\) 步的 logits \(z^{(t)}\) 变成下一 token 分布：

\[
P_\theta(x_t \mid x_{<t})=\mathrm{softmax}(z^{(t)})_{x_t}=\frac{e^{z^{(t)}_{x_t}}}{\sum_j e^{z^{(t)}_j}}.
\]

整段序列是这些项的 **乘积**（链式法则）；进 **log 空间** 后乘积变求和：

\[
\log P_\theta(x)=\sum_{t=1}^{T}\log P_\theta(x_t \mid x_{<t}).
\]

求和里每一项，就是在真实 token 位置读出的 **`log_softmax`**——也正是该位置 **（负）交叉熵**。

**为什么用 log-prob？**

- **数值稳定**：大量小于 1 的概率连乘会 **下溢**
- **求和比乘积更好求导**；代码里常见 `log_softmax`

---

## 6. 一张 LM 训练样本的解剖（张量形状）

![Anatomy：tensor-shape path](slides/07_anatomy_shapes.webp)

后面各讲会谈 **shift logits、gather 目标 log-prob、masking**。这里先用张量形状把整条路径走通：

```text
input_ids  ∈ ℕ^{B × L}          # 输入：token ID，batch B，长度 L
   → model(input_ids).logits ∈ ℝ^{B × L × V}     # 每个位置一个向量，V = 词表
   → log_softmax + gather    ∈ ℝ^{B × (L-1)}     # 每个观测 token 的 log-prob
   → (× completion_mask).sum ∈ ℝ^{B}             # 每条序列一个 completion log-prob
```

下一节用 PyTorch **一行一行** 展开同一路径。口播强调：几乎所有 post-training 代码里都能看到这类操作；熟悉它们，读代码才不会被淹没。

（口播插曲：狗 **Phoebe** 突然叫，他把狗抱到镜头前——章节标题里的 “+Phoebe the Dog”。与公式无关，当作录制花絮即可。）

---

## 7. 同一路径的 PyTorch 逐步展开

幻灯片把同一段代码 **逐行点亮**（多页 cascade）。笔记合并成完整版；嵌入关键 cascade 截图便于对照屏幕。

![Anatomy：logits = model(...).logits](slides/08_anatomy_logits.webp)

![Anatomy：drop last position](slides/09_anatomy_shift.webp)

![Anatomy：labels = input_ids 后移一格（去掉首 token）](slides/10_anatomy_labels.webp)

![Anatomy：shift completion_mask](slides/11_anatomy_mask.webp)

![Anatomy：log_softmax](slides/12_anatomy_log_softmax.webp)

![Anatomy：gather true-token log-probs](slides/13_anatomy_gather.webp)

![Anatomy：完整路径 + 说明](slides/14_anatomy_seq_sum.webp)

**完整代码路径（官方 Markdown / 屏幕一致）**：

```python
logits = model(input_ids).logits            # (B, L, V): 每个位置、每个词表 token 一个分数
logits = logits[:, :-1, :]                  # 丢掉最后位置——它的预测没有“下一 token”可对
labels = input_ids[:, 1:]                   # 每个位置的目标就是真实的下一 token（shift）
completion_mask = completion_mask[:, 1:]    # mask 同样 shift，与 labels 对齐（1 = completion）
log_probs = logits.log_softmax(dim=-1)      # logits → 词表上的 log-prob → (B, L-1, V)
token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)  # 取出真实下一 token 的 log-prob → (B, L-1)
seq_log_probs = (token_log_probs * completion_mask).sum(dim=-1)           # 去掉 prompt/pad 再按序列求和 → (B,)
```

**要点**：

- **`input_ids`**：进模型的 canonical 名字；核心是 **B×L** 的 token ID（还可带 padding 等信息）。
- **一格 shift**：位置 \(t\) 的 logits 预测 token \(t+1\)——自回归在代码里的字面化。
- **completion mask**：post-training 时通常只想在 **模型回复（completion）** 上算损失，而不是让模型去“预测用户 prompt”。Prompt 仍提供条件，但 **不进 loss**。
- 对 `seq_log_probs` 一类标量求和后再 `loss.backward()`，autodiff 会把梯度摊回每个 token。

若只是推理 / 取序列 log-prob，做到 `seq_log_probs` 即可；若做监督训练，再接到交叉熵 / NLL。

---

## 8. Post-training 里常见的三种 mask

![Three masks commonly come up in post-training code](slides/15_three_masks.webp)

**Masking 是 LLM 代码里 silent bugs 的高发区。** 三种 mask 干三件不同的事：

| Mask | 作用 |
| --- | --- |
| **Causal mask**（decoder attention 内建） | 位置 \(t\) **不能** attend 到 \(>t\) 的位置 → 保证自回归；训练代码里通常 **不用手碰** |
| **Attention / padding mask** | 告诉 attention **忽略 padding**（变长序列拼进同一 batch）。形状 \((B,L)\) |
| **Completion / loss mask** | 仅在 completion token 上为 1；loss 乘它再求和。**Prompt 只作条件，不贡献 loss** |

> 把 completion mask 搞错：要么在 **prompt** 上训练（浪费梯度在你改不动的 token 上），要么在 **padding** 上训练（学噪声）。

口播补充：为塞满 GPU，常把多条序列拼进 batch，序列之间会出现 padding——这时就需要 attention/padding mask。

---

## 9. 解码速览

![A small decoding review](slides/16_decoding_review.webp)

生成是在 \(\pi_\theta\) 上 **采样 / 搜索**——**权重相同，取 token 的方式可以很多**：

- **Greedy**：每步 \(\arg\max_v P_\theta(v\mid x_{<t})\)。确定性强，但短视：局部最优可能毁掉整句。
- **Beam search**：按累积 log-prob 保留 top-\(b\) 前缀再扩展剪枝。低熵任务（翻译）好用，开放文本往往偏 bland。
- **Temperature sampling**：\(y_t\sim\mathrm{softmax}(z_t/T)\)。**T 高更随机，T 低更接近 greedy**。
- **Truncated sampling**：只从 top-\(k\)，或累积质量 \(\ge p\) 的最小集合（**top-\(p\) / nucleus**）里采样。
- **Lookahead（MCTS 等）**：先模拟未来续写再决定——decode-time 上的 “推理时计算” 近亲。

**关键二分**：**分布** \(\pi_\theta\) vs **从其上取样的程序**。口播：本课不会深讲 beam / truncated；至少要舒服地掌握 **greedy** 与 **temperature**。RL 训练里 **采样** 正变得更重要。

---

## 10. 用交叉熵训练 LM

![Training an LM: Cross-entropy](slides/17_cross_entropy.webp)

每一步用交叉熵比较模型预测分布与 **真实下一 token 标签** \(q_t\)。标签是 one-hot，于是对词表求和塌缩成一项：

\[
H(q_t,\,P_\theta)=-\sum_{v\in\mathcal{V}} q_t(v)\,\log P_\theta(v\mid x_{<t})=-\log P_\theta(x_t\mid x_{<t}).
\]

对位置求和、对数据取期望，得到 LM loss，即 **负对数似然（NLL）**：

\[
\mathcal{L}_{\mathrm{LM}}(\theta)=-\,\mathbb{E}_{x\sim\mathcal{D}}\Big[\sum_{t=1}^{T}\log P_\theta(x_t\mid x_{<t})\Big].
\]

**“预测下一 token”本身就是监督学习**——标签就是序列里的下一个 token。实践上最小化该 loss ≈ 抬高正确 token 的概率。口播自嘲这页公式他“本该再核对一下”，故 **以屏幕与官方投影片为准**。

![分隔页：Optimization & fine-tuning](slides/18_section_optimization.webp)

---

## 11. 梯度下降与训练循环

![Gradient descent & the training loop](slides/19_gradient_descent.webp)

训练反复做一步：

\[
\theta\leftarrow\theta-\eta\,\nabla_\theta\mathcal{L}(\theta).
\]

- \(\theta\)：参数；\(\eta\)：学习率；\(\nabla_\theta\mathcal{L}\)：loss 梯度
- LM 训练上标准是 **AdamW** 及同类自适应动量优化器，而非朴素 SGD
- 计量单位常是 optimizer **steps / tokens**；有限微调数据上 **epoch** 仍有用；**学习率 schedule 与 rate 本身一样重要**

口播：post-training 里 Adam 系仍最常见；有人谈 **Muon** 等，但他本人几乎没在优化器上花心思，故 **课里基本不讲优化器细节**。

**共享循环**：pretraining、mid-training、fine-tuning 的 backprop 骨架相同——差别在 **masking、采样、batching、数据构造与系统**，不在优化器本身。

---

## 12. Pretraining → mid-training → SFT

![Pretraining → mid-training → SFT](slides/20_pre_mid_sft.webp)

**Pretraining 末端的边界很模糊，却对 post-training 极重要**：

| 阶段 | 要点 |
| --- | --- |
| **Pretraining** | 在海量原始 web/code 上做 next-token 交叉熵；**每个** token 都进 loss |
| **Mid-training** | pretraining **最末**的退火 / **高质量数据**阶段，**尚无**指令数据；质量在此拉高。可被视为 post-training 的一部分，但文献里常 **不讨论** |
| **SFT** | 仍是交叉熵，但数据是 **instruction–response** 对，并带 **completion mask**：只有回复 token 进 loss，prompt 只作条件。模型学的是 **如何回应**，而不只是续写文本 |

**现代 post-training 流水线通常从 mid-trained checkpoint 起步**——课程故事实质上从这里开始。

口播加码：今天 mid-training 还承担把智能的 next-token 模型 **预热到推理 / agentic 行为**；它是 pretraining 与书里讲的 post-training 之间的 **杂交带**。书中少写 mid-training，更多因为 **文档化极差**——又是那句潜台词：**数据越好模型越好**，以及 **recipe 整体大于零件之和**（强依赖前序阶段）。至少要认识这个词。

![分隔页：Probability essentials](slides/21_section_probability.webp)

---

## 13. KL 散度与熵

![KL divergence (and entropy)](slides/22_kl_definition.webp)

**Kullback–Leibler divergence** 度量一个分布相对另一个分布有多不同：

\[
\mathcal{D}_{\mathrm{KL}}(p\,\|\,q)=\sum_i p_i\log\frac{p_i}{q_i}.
\]

务必记住三点：

1. **不对称**：\(\mathcal{D}_{\mathrm{KL}}(p\|q)\neq\mathcal{D}_{\mathrm{KL}}(q\|p)\)，**方向重要**
2. **非负**；仅当 \(p=q\) 时为 0
3. **Alignment 的中心对象**：RLHF 的 **KL penalty**（约 **Lecture 3–4**）把策略拴在 SFT 起点附近；**DPO**（约 **Lecture 6**）从 **带 KL 正则的 reward 最大化** 目标推出

相关：**熵** \(H(p)=-\sum_i p_i\log p_i\) 是分布的不确定度（均匀高、尖峰低）。你会在 **几乎每一堂 alignment 课** 再见到 KL。口播自嘲录别的讲时甚至忘了念全名 “Kullback–Leibler”。

---

## 14. 熵 / 交叉熵 / KL 的统一图景与 Monte Carlo

![Three quantities, one identity](slides/23_entropy_identity.webp)

信息论三件套（\(\ln\) → nats，\(\log_2\) → bits）：

| 量 | 含义 |
| --- | --- |
| **Entropy** \(H(p)=-\sum_i p_i\log p_i\) | 从 \(p\) 抽样的平均“惊讶”；编码它们的不可约代价 |
| **Cross-entropy** \(H(p,q)=-\sum_i p_i\log q_i\) | 用为 **错误** 分布 \(q\) 设计的码，去编来自 \(p\) 的样本的代价 |
| **KL** \(\mathcal{D}_{\mathrm{KL}}(p\|q)\) | 用 \(q\) 代替 \(p\) 的 **额外** 代价 |

恒等式：

\[
H(p,q)=H(p)+\mathcal{D}_{\mathrm{KL}}(p\,\|\,q).
\]

因此最小化交叉熵 **就是** 最小化到真分布的 KL——\(H(p)\) 由数据固定。LM 训练里标签 \(p\) 是 one-hot，故 \(H(p)=0\)，**交叉熵 = KL = NLL**。在 RLHF 里则是 **故意加上** KL 项，让策略靠近 reference。

![Monte Carlo estimate of KL](slides/24_kl_monte_carlo.webp)

对整段序列直接求和不可行，但 KL 是 **期望**，可用 **Monte Carlo**：从策略抽样，对 log-ratio 取平均：

\[
\mathcal{D}_{\mathrm{KL}}(\pi_\theta\,\|\,\pi_{\mathrm{ref}})=\mathbb{E}_{x\sim\pi_\theta}\!\left[\log\frac{\pi_\theta(x)}{\pi_{\mathrm{ref}}(x)}\right]\approx\frac{1}{N}\sum_{i=1}^{N}\log\frac{\pi_\theta(x_i)}{\pi_{\mathrm{ref}}(x_i)}.
\]

- 被积函数就是你已经在生成的 rollout 上的 **log-概率比**
- 朴素平均 \(\hat k_1=\log(\pi_\theta/\pi_{\mathrm{ref}})\) 无偏但方差大，有限样本还可能为负
- RLHF 常用低方差、恒 \(\ge 0\) 的 **\(k_3\) 估计**：\(\hat k_3=r-1-\log r\)，其中 \(r=\pi_{\mathrm{ref}}/\pi_\theta\)（Schulman, *Approximating KL Divergence*, 2020）

口播称这里采样自策略、相对 reference 的方向为 **reverse KL** 语境；并提醒：若还不熟 **期望**（积分 / 求和两种形式），建议自行补一眼——后面会反复用到。

---

## 15. Sigmoid 与成对偏好似然

![Sigmoid & pairwise likelihood](slides/25_sigmoid_pairwise.webp)

偏好（“回复 \(y_w\) 优于 \(y_l\)”）是 **二元** 结果，故把分数差挤过 **sigmoid** 变成概率：

\[
\sigma(z)=\frac{1}{1+e^{-z}},\qquad P(y_w\succ y_l\mid x)=\sigma\!\big(r(x,y_w)-r(x,y_l)\big).
\]

三点：

1. sigmoid 把 **分数差** 变成二元概率  
2. 只关心 **相对** reward——两边同加常数不变  
3. \(-\log\sigma(\cdot)\) 就是 **二元 NLL**

**Lecture 2** 会完整推导 **Bradley–Terry** 来训 reward model；**Lecture 6** 的 DPO 会 **复用同一个** \(\sigma(\Delta r)\) 形状。口播提醒：sigmoid 与 softmax 公式字母很像，别混。

![分隔页：Reinforcement learning framing](slides/26_section_rl.webp)

---

## 16. 把语言模型看成 MDP

![Language models as an MDP](slides/27_mdp_framing.webp)

强化学习在 **马尔可夫决策过程** \((\mathcal{S},\mathcal{A},P,r,\gamma)\) 里研究试错智能体。映射到语言模型：

| MDP 概念 | 语言模型 |
| --- | --- |
| 状态 \(s_t\) | Prompt + 已生成 token：\((x,y_{<t})\) |
| 动作 \(a_t\) | 下一 token \(y_t\) |
| 转移 \(P\) | **确定性**：把 token append 上去 |
| 策略 \(\pi_\theta(a_t\mid s_t)\) | LM 的下一 token 分布 |
| 奖励 \(r\) | 通常 **终端**：RM 分数或 verifier 输出 |
| 折扣 \(\gamma\) | 通常 **1.0**（不折扣） |

策略对回复的分解：

\[
\pi_\theta(y\mid x)=\prod_t\pi_\theta(y_t\mid x,y_{<t}).
\]

口播：本书偏“如何把模型建出来”的基础，LM↔MDP 映射会有些 **拧巴**；但越往 **长程 agentic RL**（类 Claude Code 等工具使用）走，就越像传统 MDP 问题。

---

## 17. RL 的目标，以及为何需要 RLHF

![The goal of RL, and why for language models](slides/28_goal_of_rl.webp)

RL 的目标是选择 \(\theta\) 以最大化策略自身下的 **期望奖励**：

\[
J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[R(x,y)].
\]

人类偏好（或 verifier）是在 **整段回复末尾** 的一个标量：

- **稀疏（sparse）** — 整段回复一个标签，不是逐 token  
- **延迟（delayed）** — 某 token 的好坏取决于整段 completion  
- **没有 token 级监督目标** — 且普通梯度 **无法穿过离散采样的 token** 回传  

因此不存在“preferred”的交叉熵标签。**策略梯度**仍优化期望评估分数——先把信号 **学成** reward model，再 **优化** 它。这就是 RLHF 的全部动机。口播还提到 sparse / delayed reward 等经典 RL 话语；并自嘲这页他“本来可能想删掉”。

---

## 18. 这些工具如何变成 post-training

![These tools become post-training](slides/29_tools_become_posttraining.webp)

本 deck 全是基础机械——**概率、loss、梯度、采样**。Post-training = 把这些机械对准一个 **已预训练** 的模型，并喂入比 raw next-token **更丰富的反馈**：

| 反馈形态 | 变成的工具 |
| --- | --- |
| **Demonstrations**（“生成这个回复”） | **Supervised fine-tuning（SFT）** |
| **Preferences**（“让这个比那个更可能”） | **Reward modeling** 或 **偏好优化（DPO）** |
| **Rewards**（“采样高分回复”） | **RL**（PPO、GRPO、**RLVR** 等） |
| **Constraints**（“别漂太远”） | **正则**，尤其是 **KL penalty** |

数据与目标不同，底层目标相同：

> **改变模型在回复上的分布，使其朝我们想要的行为靠拢。**

这正是本课程其余部分要讲的内容。

---

## 19. 觉得生疏时的延伸阅读

![If any felt rusty](slides/30_rusty_resources.webp)

- **RL** — Sutton & Barto, *Reinforcement Learning: An Introduction*；David Silver 的 UCL 课程；UC Berkeley **CS285**
- **从零做 LM** — Sebastian **Raschka**, *Build a Large Language Model (From Scratch)*
- **书内附录** — **Appendix A (Definitions)**：语言模型概览、KL、RL 词汇

课程网站有 **extra materials**：上述书、更多网课、以及 Nathan **10+** 场相关讲座链接。口播收尾：本集没讲清的可在后续 **Q&A 视频** 里问。

---

## 20. 工程经验

1. **先认张量路径，再认算法名**：post-training 代码里真正反复出现的是 `logits → log_softmax → gather → mask → sum`；PPO / DPO / GRPO 都建立在这条解剖之上。
2. **三种 mask 分清职责**：causal（模型内建）、padding/attention（batch 工程）、completion/loss（“只训回复”）。completion mask 错一次，梯度就训到 prompt 或 pad 上。
3. **分布 vs 解码程序**：训练改的是 \(\pi_\theta\)；greedy / temperature / top-\(p\) 只是取样方式。评测时解码设定会大幅改变观感。
4. **Mid-training 不是可忽略的过渡词**：现代 pipeline 常从 mid-trained ckpt 起步；高质量数据退火 + 为推理 / agent 预热，文档却很差——读论文时要有意识找这一层。
5. **KL 要连着方向与估计器一起记**：公式不对称；实践上多为对 rollout 的 log-ratio 做 MC；RLHF 常用 Schulman 的 \(k_3\) 以保非负、降方差。
6. **偏好损失本质是二元分类**：Bradley–Terry + sigmoid 把 \(r_w-r_l\) 变成概率；DPO 复用同一形状——后面听 Lecture 2 / 6 时会省很多劲。
7. **稀疏终端奖励解释了“为何上 RL”**：没有 token 级“preferred”标签，CE 走不通，才需要 RM + 策略梯度这条绕路。
8. **优化器细节可后置**：本课默认 AdamW 系足够；把时间花在数据、mask、采样与 KL 约束上通常更划算。

---

## 21. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / ASR | 笔记采用 |
| --- | --- | --- | --- |
| 幻灯片页数 | 页脚 **Lambert n/31**；Markdown 源约 30 个 `---` 分隔内容页 | — | **31**（以屏幕页脚为准） |
| 视频时长 | `ffprobe` **1432.23 s** ≈ 23:52 | 描述约 23:52–23:53 | **1432.23 s** |
| 幻灯片起草模型 | 标题页：**GLM 5.2**；描述与 Interconnects 文亦为 5.2 | “GLM 5.2” | **GLM 5.2** |
| 书名 | RLHF Book | ASR：**RHF book** | **RLHF** |
| 框架 | PyTorch | ASR：**pietorch** | **PyTorch** |
| KL 全名 | Kullback–Leibler | ASR：Kovac / Colbec libler 等 | **Kullback–Leibler** |
| Raschka 书 | Sebastian Raschka | ASR：Rasca | **Raschka** |
| Sutton & Barto | 屏幕推荐列表 | ASR：Sutton Narto | **Sutton & Barto** |
| Hidden / vocab 量级 | 口播举例 1024/2048；词表 5万–10万 | 同左 | **举例量级**，非本集固定超参 |
| 交叉熵公式页 | 屏幕与 Markdown 给出 \(H(q_t,P_\theta)=-\log P_\theta(x_t\mid\ldots)\) | 口播承认“本该再核对” | **以屏幕 / 官方 Markdown 为准** |
| “Goal of RL” 页 | 屏幕保留 | 口播：“本来可能想删掉这页” | **保留讲解**（仍在成片中） |
| 官方 PDF 下载 | `slides.pdf` 文件元数据偶见较少页数 | HTML/Colloquium 为完整 **31** 页 deck | **以 HTML 幻灯片 + 视频画面为准**；PDF 作辅 |

---

## 22. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=MMDNaeIFVy8 |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集幻灯片 | https://rlhfbook.com/teach/course/lec0-prereq-review/ |
| 本集 PDF | https://rlhfbook.com/teach/course/lec0-prereq-review/slides.pdf |
| 本集 Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec0-prereq-review.md |
| 课程主页 / 额外资源 | https://rlhfbook.com/course · https://rlhfbook.com/course#extra-resources |
| RLHF Book | https://rlhfbook.com/ |
| Schulman KL 近似短文 | 幻灯片 References：Schulman, J. “Approximating KL Divergence.” 2020 |
| Attention Is All You Need | Vaswani et al., NeurIPS 2017 |
| GLM-5.2 相关文 | https://www.interconnects.ai/p/glm-52-is-the-step-change-for-open |
| Discord | https://discord.gg/yz5AwK4gBR |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
