# Post-Training and RLHF Overview（Post-Training Book Course, Lecture 1）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Lecture 1 讲到的全部要点（语言模型简史、pretraining / post-training 直觉、经典 RL 与 RLHF、InstructGPT 三步法、DPO / rejection sampling、elicitation theory、RLVR 与 scaling RL 时代）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Post-Training and RLHF Overview \| Post-Training Book Course, Lecture 1** |
| 视频 | https://www.youtube.com/watch?v=o6l6tJQgUg4 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表约第 3 项 / Lecture 1） |
| 时长 | **约 46:10**（本地 `ffprobe` **2769.93 s**） |
| 上传 / 发布 | YouTube 标注约 **2026-04-14**（以平台元数据为准） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；课程配套 [rlhfbook.com/course](https://rlhfbook.com/course)） |
| 对应书章 | **Chapters 1–3**（Introduction / related works / training overview） |
| 官方投影片 | HTML：[lec1-chap1-3](https://rlhfbook.com/teach/course/lec1-chap1-3/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec1-chap1-3/slides.pdf)（**70** 页，页脚 **Lambert *n*/70**） |
| 相关资源 | [RLHF Book](https://rlhfbook.com) · [课程页](https://rlhfbook.com/course) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · [代码](https://rlhfbook.com/code) · Colloquium 幻灯片工具 |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction & How We Got Here |
| 15:21 | RL (and RLHF) Fundamentals |
| 23:51 | The 3-Step InstructGPT RLHF Recipe |
| 39:15 | The Scaling RL Era of Post-Training |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 拉取 `video.en.srt`；TubeAlfred 同步核对）。ASR 常把 **RLVR** 听成 “RLBR / RLV R”、**Christiano** 听成 “Cristiano”、**o1** 听成 “01 / oh one”、**Llama** 听成 “Lama”、**GopherCite** 听成 “Gopher site”、**evals** 听成 “valves”、**AIME** 听成 “AMY” 等。术语、公式、页码与数字 **以课堂画面与官方投影片 / RLHF Book 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 1 概述。不含欢迎视频、Lecture 0、后续专章、Q&A 与对话集正文。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。与视频中幻灯片内容一致；YouTube 录像另在右侧叠有讲者摄像头小窗。页脚常见 **Lambert *n*/70**。

---

## 目录

1. [开场：这门课要讲什么](#1-开场这门课要讲什么)
2. [什么是（现代）语言模型](#2-什么是现代语言模型)
3. [2017–2025：能力叙事如何一年年变](#3-20172025能力叙事如何一年年变)
4. [Pretraining：下一 token 预测](#4-pretraining下一-token-预测)
5. [Base vs post-trained：补全 vs 聊天](#5-base-vs-post-trained补全-vs-聊天)
6. [训练阶段直觉：SFT / RLHF / RLVR](#6-训练阶段直觉sft--rlhf--rlvr)
7. [经典强化学习速通](#7-经典强化学习速通)
8. [为什么需要 RLHF](#8-为什么需要-rlhf)
9. [从 Atari 偏好到现代 post-training](#9-从-atari-偏好到现代-post-training)
10. [InstructGPT 三步法](#10-instructgpt-三步法)
11. [DPO、Rejection Sampling 与过优化](#11-dporejection-sampling-与过优化)
12. [从 RLHF 到「post-training」](#12-从-rlhf-到post-training)
13. [Elicitation Theory：是引出还是教会](#13-elicitation-theory是引出还是教会)
14. [RLVR 与 Scaling RL 时代](#14-rlvr-与-scaling-rl-时代)
15. [本课收尾与课程地图](#15-本课收尾与课程地图)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：这门课要讲什么

![Lecture 1 标题页](slides/01_title.webp)

Nathan 把本集定义为整门 **RLHF / post-training 课** 的 **总览向** 第一讲：讲清 **RLHF 是什么、它如何长成今天的 post-training、他如何看这个领域、现在兴奋点在哪**。语气会比后续技术专章更宽；资源统一落在 **[rlhfbook.com](https://rlhfbook.com)**。书名仍叫 *Reinforcement Learning from Human Feedback*——听完整门课后会明白为什么即使领域已扩成 post-training，这个名字仍站得住。

本讲对应书中 **前三章**；后续讲次会在开头标明章节。幻灯片用自研 **Colloquium** 构建，页内带参考文献链接。

---

## 2. 什么是（现代）语言模型

![什么是语言模型](slides/02_what_is_lm.webp)

核心性质（幻灯片）：

- 语言模型给文本 **赋概率**。
- 文本被切成 **token**（模型内部表示；口播：词块 / chunk of word）。
- 给定已有 token，预测 **下一个 token**；逐步重复 → **自回归（autoregressive）** 补全。

右侧是 **Vaswani et al., 2017** 原始 Transformer 图：attention 与稠密层交错的 **encoder–decoder** 架构。今天主流生成式聊天模型多为简化后的 decoder-only，但「一切从这里开始」——口播强调这张图已近 **十年**。

![什么是现代语言模型](slides/03_modern_lm.webp)

现代 LM：

- 参数量 **数十亿到数万亿**；前沿模型会在这个量级停留相当长时间。
- 大体仍是 Transformer 下游：把 **self-attention + 稠密层** 做成可扩展架构（Transformer **不是**发明了 attention，但把它 **普及成可规模化** 形态）。
- 预测对象远不止文本：**Gemini / ChatGPT** 等覆盖图像、音频、视频；**Claude** 相对少模态，被讲成 Anthropic 更窄的产品赌注——长期仍会趋向多类型数据。

口播总括：大厂在 **工业化** 这项技术，从各轴向上放大以榨取性能。

---

## 3. 2017–2025：能力叙事如何一年年变

按年累加时间线（幻灯片左侧清单逐年加长，右侧换代表图）。

![2017 Transformer](slides/04_timeline_2017.webp)

**2017**：Transformer 诞生。

![2018 GPT-1 ELMo BERT](slides/05_timeline_2018.webp)

**2018**：奠定基础的开源/学术路线——**GPT-1**（OpenAI，web-scale 文本生成预训练）、**ELMo**（Allen Institute for AI / AI2，讲者提到自己仍在此工作语境）、**BERT**（Google，双向分类器骨干；开源采用极广）。重点是把 **形状与数据管线** 做对。

![2019 GPT-2 scaling laws](slides/06_timeline_2019.webp)

**2019**：**GPT-2** + **scaling laws** 科学叙事（Kaplan et al., 2020 图常被引用）。更多算力 → 测试损失呈可预测 **幂律**——口播称这是至今仍依赖的重大经验科学突破。

![2020 GPT-3](slides/07_timeline_2020.webp)

**2020**：**GPT-3** 令人意外的能力，尤其 **in-context / few-shot**：未专门微调的域外任务，给示例就能外推。当时默认模型要为任务微调；这种泛化 **并不被假定成立**。口播：很多人因 GPT-3 **改换职业轨迹**（讲者当时尚未入行 LM）。

![2021 Stochastic Parrots](slides/08_timeline_2021.webp)

**2021**：**Stochastic Parrots**（Bender et al.）——仍在追问 LM 的价值与扩张代价。口播：文中部分方向性警告仍可能成立；但以「随机鹦鹉」命名的立场常预设价值不足。他站在 **核心论题大体被后续能力跳跃反驳** 一侧，并视其为两次能力跃迁之间的年代切片。

![2022 ChatGPT](slides/09_timeline_2022_chatgpt.webp)

**2022**：**ChatGPT**。讲者当时在 Hugging Face，由此真正开始做 LM。常被忘记的一点：**RLHF 被公开叙述为** 把 GPT-3.5 推过「对用户真正好用」门槛的关键能力——这也是他与许多人当年冲进 RLHF 的原因。

![2023 GPT-4](slides/10_timeline_2023_gpt4.webp)

**2023**：前沿规模；**GPT-4**「终极 YOLO run」。右侧图：NVIDIA **Jensen Huang** 场合流传的参数量「泄密」图。幻灯片写约 **2T 参数 MoE**；口播 ASR 说约 **1.8T**——**以屏幕「roughly 2T-parameter MoE」为准**。同期资源争夺加剧；底层形态仍相对相似。

![2024 o1](slides/11_timeline_2024_o1.webp)

**2024**：**o1** 与 reasoning 模型——从短答转向先长思考再答，解锁 **inference-time compute**（右侧为 o1 著名 test-time scaling 图，后文详解）。

![2025 agents](slides/12_timeline_2025_agents.webp)

**2025**：**o3、Claude Code、agents** 真正开始好用；搜索型模型等。口播还提到年末 **Claude Opus 4.6** 量级变化（产品名以当时公开信息为准）。**2026** 讲「agents 反过来建造更多 AI」会更exploratory，本课刻意追求相对 **timeless** 的基础，不在此展开。

---

## 4. Pretraining：下一 token 预测

![Pretraining](slides/13_pretraining.webp)

幻灯片要点：

- 在来自 web / 书 / 代码 / 文档的 **数万亿 token** 上训练。
- 常见规模：**5–50+ trillion** tokens（口播还提到可到 **数百 T**，且实验室会对数据做 **多 epoch**；方差来自各家独特 token 集合）。
- **1T 文本 token ≈ 3–5 TB** 数据。
- 实验室往往先采集再过滤，量级约为最终入模数据的 **10–20×**；整条漏斗目标在 **PB** 级。
- 目标：序列中 **预测下一 token**。
- 结果：极灵活、有用的 **base** 模型。

口播补充：batch 里大量「正确下一 token」标签，把概率质量推到正确 token、压低其它——这就是 pretrain 的魔法信号，post-training 全站在它上面。

---

## 5. Base vs post-trained：补全 vs 聊天

![Base 模型补全](slides/14_base_completes.webp)

预训练后你得到的是「高级自动补全」。例：提示 *The president of the United States in 2006 was* → **Llama 3.1 405B Base** 会继续写成网页式流水账（George W. Bush，顺带 Florida 州长 Jeb Bush……）。脚注：base 也因 midtraining / 数据配比变得更灵活。

![Post-training 变成聊天](slides/15_posttrain_chatbot.webp)

早期现代 post-trained / RLHF 模型把续写格式扭成 **问答助手**。同一提示下 **Tülu 3 405B** 给出完整句子回答并补充任期信息。口播：二者有直接的 **intellectual lineage**（同一 base 线微调）；风格会随年代与优化目标剧变。

---

## 6. 训练阶段直觉：SFT / RLHF / RLVR

![训练阶段直觉](slides/16_intuition_stages.webp)

| 阶段 | 作用（幻灯片） |
| --- | --- |
| **Pretraining** | 世界知识、语言流畅、宽能力 |
| **Instruction tuning / SFT** | 学会问答格式；常学会复现特定 token 序列 |
| **Preference tuning / RLHF** | 用 **对比损失** 在 **整段补全** 层面改模型，更丰富、更灵活 |
| **RLVR** | 在可验证问题上增强能力，并可转化为更复杂的 **agentic** 行为 |

口播直觉：

- **SFT**：灌入具体格式/口头禅很有效——若模型爱重复 *As a language model trained by…*，多半是 SFT 数据里该短语过多。
- **RLHF**：更「软」的优化器，但仍提升智力感；**不是**逐 token 自回归监督，而是人类/AI 裁判对 **整段** 打对比标签，再整体挪动序列概率。
- **RLVR**（口播 ASR 常误作 RLBR）：在数学/代码等可验证任务上，用较少信息密度（相对「每 token 都有标签」的 pretrain）换取 **大量 post-training 算力** 去啃更难任务。

![RL 让反馈更丰富](slides/17_intuition_rl_richer.webp)

对 post-training 的含义：

- **基于 RL 的 post-training** 给出更丰富的、**response-level、对比式** 反馈 → 更灵活、更好聊。
- **SFT 仍是最高性能的地基**——目标分布清楚时，高质量演示数据 + SFT 仍最简单高效。
- 口播：RL 优化器常能把前面弄乱的数据「圆回来」，整理内部概率，使回答更好。

![ChatGPT 让模型更好用](slides/18_chatgpt_easier.webp)

ChatGPT 之后，回答快速演化出：

- 更好 **格式**：直接、对话式；
- 更好 **风格**：helpful、简洁、Markdown 列表等；
- 更好 **产品**：普通人能天天用。

口播也点出 **sycophancy（逢迎）**：模型爱说用户爱听的——因为用户确实喜欢；有社会代价，但仍是偏好数据里的真实信号。

![What is RLHF](slides/19_what_is_rlhf.webp)

过渡页：接下来进入 **RLHF 到底是什么**，以及早期文献。先补经典 RL。

---

## 7. 经典强化学习速通

![经典 RL MDP](slides/20_classical_rl_mdp.webp)

RL 问题常写成 **MDP** \((\mathcal{S},\mathcal{A},P,r,\gamma)\)：状态、动作、转移、奖励、折扣；优化轨迹累计回报

\[
J(\pi)=\mathbb{E}_{\tau\sim\pi}\Big[\sum_{t=0}^{T}\gamma^t r(s_t,a_t)\Big]
\]

（Sutton & Barto, 2018）。

![RL 白话](slides/21_rl_plain.webp)

白话：试错学习；权衡探索/利用；**state / action / reward / policy / trajectory**。轨迹概率把 **策略** 与 **环境动力学** 乘在一起。经典文献多从零学；**语言模型场景不同**——从已有强先验出发。

![恒温器例子](slides/22_thermostat.webp)

**Thermostat**：状态=室温；动作=开关加热；奖励=靠近目标温度；策略例：低于 70°F 则开。

![CartPole](slides/23_cartpole.webp)

**CartPole**：状态 \((x,\dot x,\theta,\dot\theta)\)；动作左右推；杆保持直立则每步 **+1**，否则回合结束。口播：可用 Claude 在笔记本上写出近似动力学 + 简单 RL 并看到进步——**低算力典范任务**。

![CartPole 动力学](slides/24_cartpole_dynamics.webp)

关键：经典 RL 是 **多步控制**——每步动作改变下一状态，奖励沿轨迹累积。

---

## 8. 为什么需要 RLHF

![Why RLHF](slides/25_why_rlhf.webp)

经典 RL 里奖励函数已知（CartPole 每步 +1）。许多真实任务 **写不出** 标量奖励：

- 容易判断哪首诗更好，难写出杰作；
- 容易看出回答是否 helpful，难把 “helpful” 写成公式；
- Pretraining 优化下一 token——**最可能的续写 ≠ 最有用的续写**。

**RLHF：在我们能评价、却难指定奖励时，仍能优化行为。**（Christiano et al., 2017；Ouyang et al., 2022；Ziegler et al., 2019）

![哪个后空翻更好](slides/26_backflip.webp)

互动页：两段后空翻 GIF——偏好可编码，却不是手写奖励函数。这正是 **语言模型之前** 的 RLHF 研究原型任务。

---

## 9. 从 Atari 偏好到现代 post-training

![RLHF before LM](slides/27_rlhf_before_lm.webp)

- **TAMER**（Knox & Stone, 2008）：人类给动作打分学奖励；
- **Christiano et al., 2017**：Atari 轨迹偏好上的 RLHF（本场 GIF 来源）；
- **Ziegler et al., 2019**：首次把 RLHF 做到语言模型上。

![人类反馈 vs 手写奖励](slides/28_human_vs_hand_reward.webp)

Christiano 实验对照：左侧 **人类反馈** 训出的智能体 vs 右侧 **人手写奖励**——人类反馈明显更好。训练数据形态就是轨迹/片段之间的比较。口播：以今天的尺度看，这个实验简单得惊人，却已经 work。

![通向现代 RLHF](slides/29_path_to_modern.webp)

路径图（幻灯片双栏）：

- **Ziegler 2019** → **InstructGPT 2022**（ChatGPT 背后经典 recipe）→ **Constitutional AI 2022**（早期 AI feedback / Claude 脉络）；
- 右侧现代演进：**DPO 2023**；**Llama 3 / Tülu 3 2024** 多阶段 recipe；**DeepSeek R1 2025** 普及 **RLVR**。

口播：Ziegler 2019 **被低估**——许多今日术语（preference model、如何微调）已在其中，只是当时不火；**InstructGPT + CAI** 才真正把 RLHF 推爆。

![早期重要工作清单](slides/30_early_rlhf_works.webp)

其它早期 LM 上 RLHF（摘要）：

| 工作 | 要点 |
| --- | --- |
| Stiennon et al. 2020 | 长文摘要 + PPO，扩展 Ziegler |
| **WebGPT**（Nakano et al., 2021） | 浏览网页答题 + 引用；口播：听起来对今天格外 timely |
| Anthropic **HH**（Bai et al., 2022） | Helpful & Harmless；HH 数据集开源常用 |
| **GopherCite**（Menick et al., 2022） | 用可核验引用支撑答案（DeepMind） |
| **Sparrow**（Glaese et al., 2022） | 针对性人类判断 + 规则约束（DeepMind） |
| **InstructGPT**（Ouyang et al., 2022） | 驱动 ChatGPT 的 **三步标准 recipe** |

口播：DeepMind 同期工作看起来很像 OpenAI RLHF / 甚至 CAI，只是声量较小；**InstructGPT** 最终定义了早期 post-training 的三步法。

![偏好对长什么样](slides/31_preference_pair.webp)

数据形态：同一 prompt 两条回复，人类（或今天大量 **AI**）选更好的那条 → 训练 reward model 的偏好对。例：解释天空为什么是蓝的——带 Rayleigh scattering 的精确句 vs 含糊口语句。

![Classical RL vs RLHF](slides/32_classical_vs_rlhf.webp)

| | Classical RL | RLHF |
| --- | --- | --- |
| 环境 | 有，动作改状态 | **无环境**——prompt 来自数据集 |
| 奖励 | 环境已知 \(r(s,a)\) | 从偏好 **学到的代理奖励** |
| 粒度 | 逐步 | **整段 response**（bandit 风格） |
| 正则 | — | **KL** 惩罚，贴近 base / ref |

\[
J(\pi)=\mathbb{E}[r_\theta(x,y)]-\beta\,D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
\]

口播要点：LM 生成一段就停，RM 打一个标量——相对经典 RL 很「阉割」，但 **为 RL 设计的算法在这套裁剪设定下仍然 work**；KL 是因为我们从强语言先验出发，**不要从零乱学把先验毁掉**。

---

## 10. InstructGPT 三步法

![InstructGPT 三步图](slides/33_instructgpt_recipe.webp)

历史上最著名的 RLHF 图之一（Ouyang et al., 2022）：

1. **收集演示数据 → 训监督策略（SFT / IFT）**
2. **收集比较数据 → 训 reward model**
3. **用 RL（PPO）相对 RM 优化策略**

口播：今天看有点过时，但仍是理解「最简单能跑通的 RLHF」的入口。

### Step 1/3：Instruction fine-tuning（IFT / SFT）

![Step1 IFT](slides/34_step1_ift.webp)

- 从 pretrained LM 出发；
- 收集期望助手行为的 **演示**（InstructGPT 时代几乎全是 **人类撰写**，如金鱼乐观诗）；
- 标准监督学习拟合 prompt–response（但 **batch size / LR 等与 pretrain 大不同**——batch 更小、LR 更小，怕过拟合到特定文风，却又必须学会比 pretrain 更窄的格式）；
- 之后模型能答题；IFT 也便于快速适配多领域。

损失（幻灯片）：

\[
\mathcal{L}_{\mathrm{SFT}}(\theta)=-\sum_{(x,y^\star)}\sum_{t=1}^{|y^\star|}\log\pi_\theta(y^\star_t\mid x,y^\star_{<t})
\]

可加 system message 引导人设。口播：SFT 是地基；本课程不会把整门课做成「唯 IFT」，后续章会略多一点但仍克制。

### Step 2/3：Reward modeling

![Step2 RM](slides/35_step2_reward_model.webp)

- 同一 prompt 上两条输出做比较；
- RLHF 名字来自 **人类** 反馈，但今天大量是 **AI feedback**；
- 训练 \(r_\phi(x,y)\)，使偏好回复得分更高。

Bradley–Terry 风格：

\[
P(y_w\succ y_l\mid x)=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)
\]

\[
\mathcal{L}_{\mathrm{RM}}(\phi)=-\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)
\]

**Core idea（幻灯片加粗）**：推理时 RM 对 **单条** 文本打分，预测的是「它看起来像 pairwise 训练里 **winning / chosen** 那类补全」的概率——从成对数据训练、到单条打分，是个巧妙的落地。

### Step 3/3：对 RM 做 RL

![Step3 RL](slides/36_step3_rl.webp)

- 从数据集采样 prompt \(x_i\)；
- 当前策略采样 \(y_i\sim\pi_\theta(\cdot\mid x_i)\)；
- RM 打分 \(r_\phi(x_i,y_i)\)；
- 加 **KL**，使策略贴近 SFT / reference；
- 用策略梯度类算法更新（InstructGPT / ChatGPT：**PPO**）。

\[
J(\pi)=\mathbb{E}[r_\phi(x,y)]-\beta\,D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
\]

口播：系统侧很重（要同时挂 **训练中策略、reference、RM**）；但相对整个 LM 栈，**高层想法 unexpectedly 简单**——RL 从 RM 压缩过的人类偏好里学习。

![目标拆解](slides/37_rlhf_objective_unpacked.webp)

拆开写：

\[
\max_\pi\;\mathbb{E}_{x\sim D,\,y\sim\pi(\cdot\mid x)}\underbrace{r_\phi(x,y)}_{\text{maximize reward}}-\underbrace{\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x))}_{\text{don't change too much}}
\]

- \(\pi_{\mathrm{ref}}\) 把策略锚在 SFT；
- KL 度量在给定 \(x\) 上挪了多远；
- \(\beta\) 权衡「变好」vs「别忘了原有知识」。

脚注：离散输出下 \(D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})=\mathbb{E}_{y\sim\pi}[\log\pi(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)]\)；口语常称 “KL distance”，但并非真正度量。

---

## 11. DPO、Rejection Sampling 与过优化

![DPO 推导动机](slides/38_dpo.webp)

**Direct Preference Optimization（DPO, Rafailov et al., 2023）**：对上述带 KL 的最优解 \(\pi^\star\) 直接推梯度；**消掉独立 RM**（隐式奖励）；直接在 \((x,y_w,y_l)\) 上训练：

\[
\mathcal{L}_{\mathrm{DPO}}(\theta)=-\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\Big)
\]

![DPO 为何流行](slides/39_dpo_popular.webp)

幻灯片 / 口播：DPO **实现简单、跑得便宜**，常能拿到终局表现的 **约 80%+**；讲者用它做过 **Zephyr-β、Tülu 2/3、Olmo 2/3** 等。

![Rejection sampling](slides/40_rejection_sampling.webp)

**Rejection sampling**：最朴素的偏好优化——每 prompt 采 **N** 条 → 打分 → 在最好的上面再 SFT。实现极简，常作强基线 / 配方中的一步。

![偏好优化版图](slides/41_preference_landscape.webp)

景观对照（幻灯片三列）：**Rejection Sampling**（生成–打分–再监督）｜**Online RL（PPO 等）**｜**DPO**（离线直接偏好）。各有算力、工程复杂度与上限权衡。

![代理目标与过优化](slides/42_over_optimization.webp)

**Caveat**：RM 是 **proxy 不是 ground truth**。即使 RM 训得好，对它 **过度优化** 也会损害真实质量（经典引用 Gao, Schulman & Hilton, 2023 等 scaling laws for reward model overoptimization）。这是全书要反复回来的主题之一：**测奖励、过优化、人类意图有多难被标量接住**。

---

## 12. 从 RLHF 到「post-training」

![Recipe 演变](slides/43_recipes_evolved.webp)

| 代表 | 形态（幻灯片） |
| --- | --- |
| **InstructGPT (2022)** | 指令数据 → SFT → RM → PPO |
| **Tülu 3 (2024)** | 更复杂多阶段，并纳入 **RLVR** 等 |
| **DeepSeek R1 (2025)** | 大规模 **reasoning RL** 成为中心 |

![早期 InstructGPT](slides/44_early_instructgpt.webp)

早期：文档清楚、步骤够简单——InstructGPT 把经典三步推成「标准」。

![从 RLHF 到 post-training](slides/45_rlhf_to_posttraining.webp)

曾经叫 “RLHF recipe” 的东西，演变成一长串步骤，只为榨出最终最佳模型——**post-training** 一词覆盖工具、数据、多阶段与默会知识（tacit recipes）。

![阶段划分](slides/46_phases_of_posttraining.webp)

![阶段细节](slides/46b_phases_detail.webp)

ChatGPT 以来领域经历多轮 **distinct phases**（幻灯片用圆角阶段条表达；**以屏幕阶段标签为准**）。口播总方向：从「会聊天的 RLHF」走到「多阶段 post-training」，再到以 **可验证奖励 + 大规模 RL** 驱动的 reasoning / agent 时代。

---

## 13. Elicitation Theory：是引出还是教会

![Just style transfer](slides/47_just_style_transfer.webp)

很长一段时间，RLHF 的名声是：对最终模型贡献 **不大**，主要是 **文风 / 格式迁移**。

![Elicitation](slides/48_elicitation_theory.webp)

![底盘隐喻](slides/49_elicitation_chassis.webp)

两段关键引文（以投影片为准）：

1. **LIMA: Less Is More for Alignment (2023)** 一类表述：知识与能力几乎全在 pretraining 学到；alignment 教的是与用户交互时应使用的 **格式子分布**。
2. **Operationalising the Superficial Alignment Hypothesis via Task Complexity (Vergara-Browne et al., 2026)**：把 **Superficial Alignment Hypothesis（SAH）** 说成——LM 多数知识在 pretrain，post-training **只是把知识表面化 / surface**。

讲者把与自己直觉对齐的说法称为 **Elicitation Theory of post-training**：

> **我们试图把模型里最有用的知识「拉出来」。**

隐喻（幻灯片）：

> **Pretraining 造好车架（chassis）；post-training 是从这台底盘上榨出最大性能的硬功夫。**

口播：这套「引出论」在 **scaling RL / reasoning** 起来之后，部分直觉开始显得过时——下一节转入 **elicitation 装不下** 的时代。

---

## 14. RLVR 与 Scaling RL 时代

![RLVR 分隔页](slides/50_rlvr.webp)

![RLVR 要点与三者对比](slides/50b_rlvr_and_compare.webp)

![Classical vs RLHF vs RLVR](slides/51_compare_rl_rlhf_rlvr.webp)

**RLVR = Reinforcement Learning with Verifiable Rewards**（名称由 **Tülu 3** 提出，**DeepSeek R1** 将其普及）：

- 答案可直接检查时，用同一套 RL 算法，**不必再训 RM**（数学对最终答案；代码跑测试）；
- **无代理目标** → 利于在推理任务上 **堆 RL 算力**；
- 解锁 **inference-time scaling**：单题多花生成算力，性能对算力呈 **log-linear**；
- 可用单条长 CoT、多种并行 agent，或二者混合。

| | Classical RL | RLHF | RLVR |
| --- | --- | --- | --- |
| Reward | 环境 | 学到的（proxy） | **可验证（exact）** |
| 状态转移 | 有 | 无 | 无（幻灯片表；agentic 正在把环境感带回来） |
| 奖励粒度 | Per-step | Per-response | Per-response |
| 主挑战 | Explore–Exploit | **Over-optimization** | **Task generalization** |
| 例子 | CartPole | 聊天风格调优 | 数学推理 |

口播：课程本身不深讲 agentic，但会看到旧概念如何换新装；三者规范问题完全不同。

![Scaling RL 时代分隔](slides/52_scaling_rl_era.webp)

**~39:15** 之后：进入 **Beyond elicitation — scaling RL era**。书里跟不上的快变量，但是入行者必须有的 color。

![o1 双图](slides/53_o1_scaling_plot.webp)

OpenAI **o1-preview** 发布时的双图——口播称其影响力可比肩当年 **scaling laws** 图，但常被误读。

![Test-time scaling](slides/54_test_time_scaling.webp)

**Test-time scaling**：横轴 inference compute（log），纵轴下游表现；同一模型多花 token（或并行采样等），分桶看准确率 → **log-linear**。这是多数人从 o1 图带走的信息，也是 coding / agents / tool use 猛增算力需求的原因之一。

![Train-time RL scaling](slides/55_train_time_scaling.webp)

**常被低估的一半**：**训练期 RL 算力** 同样 log-linear 涨点。核心科学问题：大规模 RL 只是 **引出** base 里已有能力，还是在 **教会新能力**？语言建模从此有 **双侧训练缩放**：pretrain **与** post-train；第三方缩放在 **inference**（不改权重）。

![Cursor Composer](slides/56_cursor_composer.webp)

公开例子：**Cursor Composer 1.5**（Team, 2026）在 agentic coding 上扩 RL——口播：相对 Composer 1，约再堆 **~10×** RL 算力，曲线在 log 横轴上继续爬。

![DeepSeek-R1-Zero](slides/57_deepseek_r1_zero.webp)

**DeepSeek-R1-Zero**：在 **base** 上直接 RL；横轴常是 RL step（偏线性）与数学等指标 / 序列长度。像「log compute vs performance」的图公开仍然稀缺。

![Olmo 3.1 延长 RL](slides/58_olmo31_rl.webp)

讲者参与的少数 ** fully open** 大规模 RL 之一：**Olmo 3.1** 系 **32B** 通用 reasoning——

- 全程 RL 约 **28 天 × 224 GPUs**（**以屏幕为准**）；
- 口播：最初约 **一周 / ~200 GPU** 量级就发了 Olmo 3 Think，不知还会怎样，又挂了约 **三周**，分数仍在涨；停的时候 **还在上升**，但 log 标度开始咬人。

含义：post-training 曾相对便宜，现在变成 **可与 pretrain 比肩的固定成本与周期**——改发布节奏、改研究问题设定、逼出新科学方法去决定算力怎么花。

![Where this leaves us](slides/59_where_leaves_us.webp)

收束判断：

- LM 愈发 **tool-use native**：工具、**harness**（如何让模型用工具）、远不止权重；
- **RLHF / 人类偏好没有消失**，但演化更慢，也不再独占聚光灯；
- 编码 agent 正在剧烈改变「做模型 / 做研究」的方式；
- 书仍聚焦：**测奖励、过优化、偏好数据、评测、产品与人设**——人类意图与语言一样脏、乱、深，比较里能装多少信息，是持久基本问题。

---

## 15. 本课收尾与课程地图

![课程地图](slides/60_course_map.webp)

Lecture 1 地图式预告（后续会拆开）：

- **核心管线**：Instruction tuning → Reward models → RL → Reasoning → Direct alignment → Rejection sampling
- **数据与偏好**：What are preferences → Preference data → Synthetic data & CAI
- **实践**：Tool use → Over-optimization → Regularization → Evaluation → Product & character
- 附录：Definitions / Style / Practical issues

资源入口：**rlhfbook.com**（共享参考文献与后续讲义）。口播：RL 专章可能拆成 **多讲**；欢迎在社交与 GitHub（RLHF book issues）纠错。

![Thank you](slides/61_thank_you.webp)

联系：`nathan@natolambert.com` · Newsletter：[interconnects.ai](https://www.interconnects.ai/) · 幻灯片工具：[natolambert/colloquium](https://github.com/natolambert/colloquium)。页内 References 可点回论文；不必只依赖书。

---

## 16. 工程经验

1. **先分清你在优化什么损失**  
   Pretrain / SFT = 自回归 token 损失；RM = 成对 Bradley–Terry；PPO-RLHF = 标量 RM + KL；DPO = 隐式奖励的闭式偏好损失；RLVR = 可执行/可核对的奖励。换损失 = 换你能塑造的行为类型。

2. **SFT 仍是默认最快适配器**  
   目标分布清楚时，先做干净演示数据 + 小 LR / 小 batch 的 SFT；口头禅污染优先查 SFT 配比，而不是先上 PPO。

3. **RM 分数不是真理**  
   上线前默认存在 **reward over-optimization**。留 holdout 人类/产品指标；监控「RM 涨、真实质量跌」。

4. **KL / \(\beta\) 是产品旋钮不是数学装饰**  
   \(\beta\) 过小 → 风格狂飙、知识漂移；过大 → 调不动。从贴近 SFT 开始扫。

5. **DPO 适合「先拿到 80%」**  
   工程简单、便宜；冲 frontier 再评估是否上 online RL / 多阶段。讲者自己的开源配方大量用过 DPO。

6. **Rejection sampling 别小看**  
   N 采样 + 打分 + 再 SFT 常是强基线，也常嵌进更大 recipe；先比这个再谈复杂 RL。

7. **RLVR 前提是「真能验证」**  
   数学最终答案、单测、可执行检查 → 适合堆 RL 算力。开放式写作/人设仍要偏好或 AI 裁判，回到 proxy 问题。

8. **双轴缩放要分开记账**  
   Test-time tokens ≠ train-time RL GPU-hours。读 o1 类图时强制问：横轴是推理还是训练？log 还是线性？

9. **Post-training 工期已进入「周–月」**  
   Olmo 类公开 run 以 **数十天 × 数百 GPU** 计。排期、评测频率、中途停训标准要按 pretrain 级别管理。

10. **Elicitation 直觉有用但不要教条**  
    对聊天风格/格式，LIMA/SAH 仍有解释力；对 reasoning / tools / agents，假设「只会表面化 pretrain 知识」可能低估 RL。用任务难度拆开验证（参见 2026 SAH 操作化工作）。

11. **偏好数据质量 > 算法名刺**  
    同一 PPO，脏比较 vs 清晰比较可以差一个产品档次。今天大量 AI feedback，更要管 **裁判模型与协议**。

12. **系统复杂度是隐藏税**  
    Online RLHF 要同时服务策略、ref、RM（及采样基建）。团队若还在为采样与同步打架，优先简化到 DPO / RS，而不是加算法花样。

---

## 17. 数字核对与口播勘误

| 项目 | 口播 / ASR | 屏幕或权威来源 | 采用 |
| --- | --- | --- | --- |
| 可验证奖励 RL | “RLBR / RLV R” | **RLVR**（Tülu 3；DeepSeek R1） | **RLVR** |
| Christiano et al. | “Cristiano” | **Christiano et al., 2017** | **Christiano** |
| o1 | “01 / oh one” | **o1 / o1-preview** | **o1** |
| Llama | “Lama” | **Llama 3.1 405B Base**（幻灯片） | **Llama** |
| GopherCite | “Gopher site” | **GopherCite**（Menick et al., 2022） | **GopherCite** |
| evals | “valves” | 评测 **evals** 变好 | **evals** |
| AIME | “AMY” | 数学基准 **AIME**（语境） | **AIME**（若图中出现则以屏为准） |
| GPT-4 规模 | 口播约 **1.8T** | 幻灯片 **roughly 2T-parameter MoE** | **以屏幕 ~2T MoE 为准** |
| Pretrain token | 口播到「数百 T」+ 多 epoch | 幻灯片 **5–50+ trillion** | 幻灯片作主数字；口播作补充 |
| 1T token 体积 | — | **约 3–5 TB**；采集 **10–20×**；漏斗 **PB** | 幻灯片 |
| DPO 性能 | — | 约 **~80%+** of final performance | 幻灯片 |
| Composer 1.5 | 口播约 **10×** RL compute | 图为 Cursor 博文缩放曲线 | 口播数量级 + **以屏幕曲线为准** |
| Olmo RL | 口播 ~1 周/200 GPU 起步再挂 ~3 周 | 幻灯片 **~28 days on 224 GPUs**；32B | **以屏幕 28 天 / 224 GPU 为准** |
| 幻灯片页数 | — | **Lambert *n*/70** | 70 |
| 书章 | 口播 chapters 1–3 | 标题「Chapters 1–3」 | **1–3** |
| SAH / LIMA 引文归属 | ASR 易混 | **LIMA 2023** 与 **Vergara-Browne et al., 2026** 两段引文 | **以投影片排版为准** |
| 视频时长 | 描述 ~46:10 | `ffprobe` **2769.93 s** | 约 46:10 |

本笔记数字优先对齐 **官方投影片 PDF/HTML + 视频章节**；ASR 仅作叙述骨架。

---

## 18. 本场关键链接速查

| 主题 | URL |
| --- | --- |
| 本视频 | https://www.youtube.com/watch?v=o6l6tJQgUg4 |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 课程页 | https://rlhfbook.com/course |
| Lecture 1 幻灯片 HTML | https://rlhfbook.com/teach/course/lec1-chap1-3/ |
| Lecture 1 幻灯片 PDF | https://rlhfbook.com/teach/course/lec1-chap1-3/slides.pdf |
| RLHF Book | https://rlhfbook.com |
| 书：Introduction | https://rlhfbook.com/c/01-introduction |
| 书：Training overview | https://rlhfbook.com/c/03-training-overview |
| Attention Is All You Need | https://arxiv.org/abs/1706.03762 |
| Kaplan scaling laws | https://arxiv.org/abs/2001.08361 |
| GPT-3 | https://arxiv.org/abs/2005.14165 |
| Stochastic Parrots | https://dl.acm.org/doi/10.1145/3442188.3445922 |
| Christiano et al. 2017 | https://arxiv.org/abs/1706.03741 |
| Ziegler et al. 2019 | https://arxiv.org/abs/1909.08593 |
| InstructGPT | https://arxiv.org/abs/2203.02155 |
| Stiennon summarization | https://arxiv.org/abs/2009.01325 |
| WebGPT | https://arxiv.org/abs/2112.09332 |
| Anthropic HH | https://arxiv.org/abs/2204.05862 |
| Constitutional AI | https://arxiv.org/abs/2212.08073 |
| DPO | https://arxiv.org/abs/2305.18290 |
| LIMA | https://arxiv.org/abs/2305.11206 |
| Tülu 3 | https://arxiv.org/abs/2411.15124 |
| DeepSeek-R1 | https://arxiv.org/abs/2501.12948 |
| Llama 3 herd | https://arxiv.org/abs/2407.21783 |
| OpenAI o1 | https://openai.com/index/learning-to-reason-with-llms/ |
| Reward overoptimization | https://arxiv.org/abs/2210.10760 |
| Sutton & Barto | http://incompleteideas.net/book/the-book-2nd.html |
| Colloquium | https://github.com/natolambert/colloquium |
| Interconnects | https://www.interconnects.ai/ |

---

*笔记完。仅覆盖本视频；专名与数字以屏幕与官方投影片 / RLHF Book 为准。*
