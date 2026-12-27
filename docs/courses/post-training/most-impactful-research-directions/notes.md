# Today's Most Impactful Post-Training Research Directions（Nathan Lambert）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场讲座讲到的全部要点（post-training 史、开放问题清单、NGU / ScaleRL / multi-agent、RSI 与学术研究角色、Trillium Labs）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Today's Most Impactful Post-Training Research Directions** |
| 视频 | https://www.youtube.com/watch?v=Ud4sQz-5TOk |
| 现场原题 | **Pushing Frontiers in Open Language Model Post-Training**（Cornell University，**2026-11-20**） |
| 时长 | **约 40:21**（本地 `ffprobe` **2421.125 s**） |
| 上传日期 | 2026-11-28（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（Executive Director，**Trillium Labs**；Interconnects / RLHF Book） |
| 官方投影片 | https://natolambert.com/slides/2026/cornell-post-training/talk.html （亦见 https://natolambert.com/cornell-2026 ） |
| 相关资源 | [Trillium Labs](https://trilliumlabs.org) · [RLHF Book](https://rlhfbook.com) · [Post-training course](https://rlhfbook.com/course) · [Interconnects](https://www.interconnects.ai/) |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction |
| 03:12 | Part 1: Post-training recap & history |
| 14:55 | Part 2: Concrete problems in post-training |
| 31:43 | Part 3: RSI & the nature of academic research |
| 38:56 | Trillium Labs & conclusions |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（经 TubeAlfred 拉取；yt-dlp 直下字幕遇 HTTP 429）。ASR 常把 **Trillium Labs** 听成 “Trillion Labs”、**Tülu 3** 听成 “two loop three / to the 3”、**AI2** 听成 “AI two”、**RLVR** 听成 “RLV R / Verified”、**Olmo / OLMo** 听成 “Olmo / almost” 等。术语、表格数字、模型名 **以课堂画面与官方投影片为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集。含开场、三大部分与收尾招聘/资源。不含讲者其他讲座正文。

**画面说明**：截图均为源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）。右侧常有讲者摄像头小窗，左侧为完整幻灯片；页脚常见 **Lambert *n*/51**（官方 HTML 导出偶见 /52，**以屏幕为准**）。

---

## 目录

1. [开场：Trillium Labs 与两个长期判断](#1-开场trillium-labs-与两个长期判断)
2. [Part 1：什么是 post-training](#2-part-1什么是-post-training)
3. [经典 recipe 如何演变](#3-经典-recipe-如何演变)
4. [算力重心：RL 已占 frontier 大半](#4-算力重心rl-已占-frontier-大半)
5. [从 post-training 到 post-post-training](#5-从-post-training-到-post-post-training)
6. [Part 2：六大开放问题总览](#6-part-2六大开放问题总览)
7. [Harness specialization and design](#7-harness-specialization-and-design)
8. [Character training](#8-character-training)
9. [Open-source RL environments](#9-open-source-rl-environments)
10. [Reasoning efficiency in RL 与 Never Give Up](#10-reasoning-efficiency-in-rl-与-never-give-up)
11. [Scaling laws for RL](#11-scaling-laws-for-rl)
12. [Multi-agent scaling laws](#12-multi-agent-scaling-laws)
13. [Part 3：RSI 与学术研究还剩什么](#13-part-3rsi-与学术研究还剩什么)
14. [哪些工作会被加速、哪些不会](#14-哪些工作会被加速哪些不会)
15. [Trillium Labs 与收尾](#15-trillium-labs-与收尾)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：Trillium Labs 与两个长期判断

![标题页：Pushing Frontiers in Open Language Model Post-Training](slides/01_title.webp)

这是 Nathan 以 **Trillium Labs**（非营利，做开源 post-training recipes / 研究、 bridging academia ↔ industry；**正在招聘**）名义录制的一版；现场原题致敬他在 **AI2** 时期的 **Tülu 3** 论文标题气质——“Pushing Frontiers…”。口播也提到 Interconnects 周边（帽子等，链接在描述）。

本场目标：给出 **今天 post-training 的全景**，并点出他认为研究者最该盯住的问题。

![两个长期判断：Scale 与 Lack of coverage](slides/02_two_thoughts.webp)

他反复权衡、有时看似冲突的两点：

1. **Scale（规模门槛）**：**Frontier、完整的 post-training 因资源需求，正迅速变得更难进入**——类似 **2023 年初 pretraining** 的处境。可解，但需要大量资金与长期投入。
2. **Lack of coverage（文献空窗）**：**开放 post-training 文献在关键想法上仍有大量空白**，而这些空白在 **5 年以上** 仍会相关。多年来如此 → **机会**。

右侧图：OpenAI **o1** 的 AIME accuracy 随 **train-time / test-time compute** 上升（OpenAI, Sep. 2024）。口播类比：ChatGPT 之后大家争相搞懂 pretrain；花了数年开放社区才真正可复现；**今天 pretraining 研究已经健康**，但开放侧把 post-training 知识建出来仍要机构硬干。与 2023 pretrain 不同的是：那时“该做什么”相对清楚但很难；**今天流程文档化很差**，他在 AI2 做 Olmo 时有一长串“绝对该研究但没时间做”的清单，而有一定微调算力的人面前，文献却 **oddly empty**。

![本场目标](slides/03_goal.webp)

**Goal**：反思 post-training 的科学——历史、何谓科学影响、如何选题、AI 走向，以及这意味着什么。

---

## 2. Part 1：什么是 post-training

![Part 1 分隔页](slides/04_part1_divider.webp)

![What is post-training](slides/05_what_is_post_training.webp)

定义（幻灯片）：

> **Post-training** 是一套更完整的技术与最佳实践，用来让 **base、next-token** 语言模型在下游任务上更有用。

**三类优化方法（optimization methods）**：

- **Supervised Finetuning（SFT）**
- **Preference finetuning / human feedback / RLHF**
- **Reinforcement Learning with Verifiable Rewards（RLVR）**

口播强调：post-training = **优化工具** + **tacit knowledge / recipes**（如何把工具、数据、多阶段彼此拼成最终产品）。工业级流程在 reasoning 模型出现前就已经很复杂——多轮合成补全、reward model / LLM judge 打分、再用 DPO / PPO / rejection sampling 等优化（见 RLHF Book ch.3 多轮图）。

![GPT-4 公开表述中的 post-training](slides/05b_gpt4_quote.webp)

术语源自 **OpenAI**，并在 **GPT-4（2023）** 发布时被显著公开使用。幻灯片引用大意：GPT-4 是预测下一 token 的 Transformer；**post-training alignment** 提升事实性与对期望行为的遵循。

![多轮 post-training 示意](slides/06_post_training_rounds.webp)

---

## 3. 经典 recipe 如何演变

![Canonical recipes over time](slides/07_canonical_recipes.webp)

幻灯片判断：**过去一年 recipe 形状的变化，大于此前三年之和。**

| 时期 | 代表 | 形态 |
| --- | --- | --- |
| **2022–2023** | InstructGPT | **3 阶段**：SFT → reward model → RL |
| **2024** | Llama 3、Tülu 3 等 | InstructGPT 成熟化，**更多阶段**，加入 **RLVR** |
| **2025** | DeepSeek R1 | **reasoning** 让大规模 RL 成为中心 |
| **2026** | MiMo-V2-Flash | recipe **碎成多专家模型**，再 **merge / distill** 回一个模型 |

### 3.1 InstructGPT（2022-03）——经典三步

![InstructGPT 三步](slides/08_instructgpt.webp)

1. **SFT**：人类演示  
2. **Reward model**：人类比较  
3. **PPO**：对 RM 做 RL  

（Ouyang et al., 2022）

### 3.2 DeepSeek R1（2025-01）——RL 时代

![DeepSeek R1 recipe](slides/09_deepseek_r1.webp)

- **R1-Zero**：在 base 上 **纯 RL（GRPO）**、无 SFT，用来播种推理行为  
- **R1**：reasoning SFT/mid-training → reasoning RL → rejection-sampling SFT → final RL  

（Guo et al., 2025）

### 3.3 MOPD（2026）——专业化与 on-policy distillation

![MOPD / MiMo-V2-Flash](slides/10_mopd.webp)

**Multi-teacher On-Policy Distillation（MOPD）** 大致阶段：

1. Stage 1：SFT / reasoning foundation  
2. Stage 2：用较“旧式” post-training 配方训练 **领域专家教师**  
3. Stage 3：**MOPD** 蒸馏进单一 student（最终模型）

谱系：幻灯片称 **MiMo-V2-Flash** 引入 MOPD → DeepSeek V4、Nemotron 3 Ultra 等也采用（口播亦提到最新 GPT 系列相关用法，**细节以各自技术报告为准**）。

### 3.4 讲者三年项目时间线

![个人 post-training 项目时间线](slides/11_personal_projects.webp)

从复现 RLHF 到 reasoning 基础，口播串起例如：

- 2023–2024：**Zephyr β**、**Tülu 2**、**OLMo**、**RewardBench**、**OLMoE**、**Tülu 3**、**OLMo 2**  
- 2025：**RewardBench 2**、**Olmo 3**  
- 2026：**Olmo Hybrid**、**TMax**、**Never Give Up（NGU）**、**Context LMs（CLM）**  

口播强调：他在 **Tülu 3** 论文里 **命名了 RLVR**（Reinforcement Learning with Verifiable Rewards）——“不太爱自夸，但这是有趣贡献”。

技术浪潮节奏（幻灯片 / 口播）：

- **2022–2023**：核心 RLHF、**DPO**  
- **2024–2025**：**可验证奖励上的 RL**、tool-use…  
- **2026–2027**：**On-policy distillation**（MOPD、self-distillation 等）  
- **2028**：…？  

---

## 4. 算力重心：RL 已占 frontier 大半

![SemiAnalysis：post-training / RL 算力占比](slides/12_compute_share.webp)

核心信息：**Post-training（尤其 RL）现在吃掉 frontier 实验室大部分算力**（SemiAnalysis 相关分享图；链接见描述）。

![Microsoft AI：按问题类型的 rollout 时长](slides/13_rollout_duration.webp)

Microsoft AI（约 2026-11，X 帖）展示 **1 天生产 run、约 1M rollouts** 的观测时长分布（中位数等，**以屏幕为准**），例如：

- Instruction following / Visual Q&A：约 **2 min**（1 turn）  
- Math & science：约 **7 min**  
- Tool use：约 **12 min**（约 13 turns）  
- Competitive coding：约 **34 min**  
- Web research：约 **51 min**（约 89 turns）  
- Web development：约 **58 min**（约 104 turns）  
- Software engineering：约 **93 min**（约 249 turns）  

口播含义：RL 算力不只“多采样”，而是 **长 horizon、多工具、多轮 agentic rollouts** 极其贵。

![RL GPU-hours 相对 pretraining 的表格](slides/14_rl_vs_pretrain_table.webp)

幻灯片表格（GPU-hours；忽略利用率；RL 大量时间在 sampling，故 **FLOPs 占比会小于 GPU-hours 占比**）：

| 模型 | Pretraining | RL | RL / pretraining |
| --- | --- | --- | --- |
| **DeepSeek R1**（2025-01） | 671B total / 37B active；约 **2.66M** H800 GPU-hours | 约 **0.14M** H800 | **~5%** |
| **Beam**（2026-10） | 501B total / 23B active；&lt; 4.1M（6144 GB300，&lt;4 周） | ~7.1M（10.5K GB300，4 周） | **&gt; 1.7×** |
| **Inkling 2 Small**（2026-11） | 594B total / 17B active；~0.11M* | ~0.44M | **~4×*** |

\*Inkling 预训练时长有报、GPU 数估算——**以屏幕脚注为准**。

对比点：**R1 时 RL 还只是 pretrain 的几个百分点；一年多后多家报告 RL GPU-hours 已超过同模型 pretrain。**

---

## 5. 从 post-training 到 post-post-training

![Post-training vs post-post-training](slides/15_post_post_training.webp)

- **Post-training**：塑造模型的核心 reasoning 行为。现在 **很贵**（幻灯片：**O($50M+/yr)** 量级才能做好——数量级表述，**以屏幕为准**）。  
- **Post-post-training**：从 **已经 post-trained 的推理模型** 出发，适配领域、效率、能力、harness 等。

许多公司/研究者 **不再从 base 起步**，而是直接拿最终 reasoning 模型再专精。

![Base model 发布变少](slides/16_base_model_matrix.webp)

矩阵覆盖多家开源权重实验室、2023→2026-11 多时段是否发 base——整体趋势：**base 发布显著变少**（数据截止约 2026-11-19；官方页有 CSV）。

![Harvey Tenet 与 Mercor 397B 案例](slides/17_harvey_mercor.webp)

新兴 **post-post-training 产业** 例子：

- **Harvey Tenet**（2026-08）：在 **Kimi K3** base 上与 Fireworks 做法律领域 post-train，让律所可拥有自己的模型  
- **Mercor × SkyRL**（2026-09）：**Qwen3.5-397B-A17B** 用专家数据 post-train，脚本与权重开源  

![Harvey quality–cost Pareto](slides/18_harvey_pareto.webp)

Harvey 图：Legal Agent Bench hold-out 上 Tenet 相对 Kimi K3 base **几乎翻倍 all-pass rate**，成本仍稳定（**以屏幕曲线为准**）。

### 5.1 讲者侧例子：TMax 与 CLM

![TMax 与 Context Language Models](slides/19_tmax_clm.webp)

- **TMax**（Ivison et al., 2026）：开源 RL recipe，把开放权重 **Qwen 2B–27B** 打成 **terminal agents**；数据管线按多轴采样任务（domain、skills、verifier、fixture、persona…），再 generator / auditor / repairer 写测例与修测例。口播：**Open RL Recipes for Terminal Agents**——Terminal Bench 上靠高质量训练数据能爬多高。  
- **Context Language Models（CLM）**（Shao et al., 2026）：让模型 **直接管理自己的 context**（零样本或对 Qwen3.5-9B 做 online RL），而不是只靠 harness 的 compaction / 结构化命令。口播：普通 harness 有 compaction、文件管理等人类先验；CLM 问“若让 LM 任意编辑管理 context 会怎样”，并显示多任务效率收益。Nathan 自述为较晚加入的 senior author，**贡献偏小**，但方向很强。

口播收束 Part 1：每过几年会出现新 optimization 家族；**on-policy distillation（2026）** 学术上仍需把经验设置做对；post-training 是动态空间，偶尔会有真正 **cost-effective 且 stick** 的新招。

---

## 6. Part 2：六大开放问题总览

![Part 2 分隔页](slides/20_part2_divider.webp)

![Major open problems 列表](slides/21_open_problems_list.webp)

按 **算力需求从低到高** 排列：

1. **Harness specialization and design**  
2. **Character training**  
3. **Open-source RL environments**  
4. **Reasoning efficiency in RL**  
5. **Scaling laws for RL**  
6. **Multi-agent scaling laws**  

口播动机：若 5–10 年后回看，我们需要共同语言去理解这些技术的长期极限。后三项偏 **fundamental scaling**；前几项还打开“实验室因收入前景会忽略的交叉领域应用”。

---

## 7. Harness specialization and design

![Harness 问题陈述](slides/22_harness.webp)

问题：如何设计 **context / memory** 环境，使 LLM 使用范式真正更新？主抽象与方法是什么？尤其 specialization & memory 的设计空间 **严重欠探索**。额外收益：解锁新领域、跨学科 post-training、以及 **低营收前景**（大厂会忽略）的应用。

![以 CLM 为例的 harness 方向](slides/23_harness_clm.webp)

例子：**CLM 允许模型直接编辑 context**（而非只依赖 compaction / harness 命令）→ 打开 RL 专精选项与 **KV cache 管理** 等研究面。口播还吐槽：很多 harness 只在模型已经训练过的同一批评测上测；需要更好的评测思维。多 agent 并用的方式目前仍 **很弱**。

---

## 8. Character training

![Character 输出示例](slides/24_character_examples.webp)

![Character training 方法与偏好变化](slides/25_character_training.webp)

问题：模型的 **价值观与人格** 如何形成？如何传导到 **agentic actions**？**Constitutional AI vs Model Specs** 等方法的权衡？

哲学争论（口播）：

- 是否存在 **真正 robust、跨域持久** 的 character？  
- 还是 alignment 更像 messy engineering，character **永远可被打破**？  

产业侧已重建很多实践（如 OpenAI 面向 agents 的新 **Model Spec**），**开放文献没跟上**——Trillium Labs 会优先碰的领域之一。

**Open Character Training**（Maiya et al., 2025）：

- 管线：teacher + 原模型产生 chosen/rejected → **DPO**，再 introspective self-reflection / self-interaction 数据做 **SFT**  
- 测量极难；图示 Llama 3.1 8B 在 Flourishing / Loving 等 constitution 后，trait Elo 变化最大的维度（合作↑、谄媚↓ 等，**以屏幕条形图为准**）

![Character preference Elo 变化](slides/25b_character_prefs.webp)

---

## 9. Open-source RL environments

![开放 RL 环境缺口](slides/26_open_rl_envs.webp)

核心论点：**Post-training 研究没有像 pretraining 那样的 data commons。**  
需要重大个人与机构投入。Nemotron、Olmo、OpenThoughts 等是起点，但相对重要性仍远远不够。

瓶颈不只是“有数据”，而是 **obsessively 理解模型如何与你的数据交互**。口播：好数据/评测项目收尾时，一作把 **每一条数据再读一遍** 并不罕见；学界仍常做出在 SF 数据市场上“能值钱”的数据集。

![TMax 数据管线](slides/27_tmax_pipeline.webp)

**TMax** 再次作为“如何系统造 Terminal-Bench 级环境 + 把小 Qwen 推到 SOTA 附近”的开放样板（Ivison et al., 2026）。

---

## 10. Reasoning efficiency in RL 与 Never Give Up

![Reasoning efficiency 与 Opus 4.7 effort](slides/28_reasoning_efficiency.webp)

![Claude Opus 4.7：effort vs tokens](slides/28b_opus_effort.webp)

问题：为何开放文献里很少有清晰处方，能复现 frontier 实验室那种 **巨大 token 效率** 提升？可以在更小规模、更简单问题上先把科学做清楚。

附图：Anthropic **Claude Opus 4.7**（约 2026-04）在内部 agentic coding 评测上，score vs total tokens（effort levels）——更高 effort → 更高分、更多 token（约 51%@low ~33K tokens → ~74%@max ~210K，**以屏幕为准**）。

![把更多 RL 算力投向难题](slides/29_ngu_motivation.webp)

简单相关想法：**把更多 RL 算力花在最难的问题上。**  
回忆 **GRPO**：对同一 prompt 采多个 completion，试图在 batch 里同时有对/错答案才有梯度。能否动态组 batch 来更好分配算力？

![按难度看 RL 增益](slides/30_ngu_idea.webp)

动机图（Noukhovitch et al., 2026）：常见 RL 实践在 **简单题** 上增益大，在 **最难题** 上几乎不涨。

![NGU 算法示意 vs GRPO](slides/31_ngu_gains_difficulty.webp)

![NGU 扩 batch 示意](slides/31b_ngu_diagram.webp)

![NGU vs GRPO 示意图](slides/32_ngu_vs_grpo.webp)

**Never Give Up（NGU）**：若一组 completion **全错**，则以概率 \(p\) **扩大该题的 inference batch 继续采**，而不是像 vanilla GRPO 那样“全错就放弃、全对也无梯度”。

示意对比（幻灯片）：

- Vanilla GRPO：每题固定如 16 个样本——易题全对无梯度；中等题有用；难题全错放弃  
- NGU：先采较少（如 4），易题早停；全错则再采… → 中等题可能在 8 个上更新，难题可扩到 20 个等  

![NGU 实验结果](slides/33_ngu_results.webp)

结果面板（coding / Manufactoria 等，**以屏幕为准**）：训练步数轴上 NGU 持续爬升（综合测试约到 **~94%**，GRPO 平台约 **~80%**）；难题子集上差距更大（口播/图约 **~88% vs ~19%** 量级）。

Nathan 自评：这是他 **对方向最有信心、但最难把 RL 实验做公平** 的论文之一——“shockingly hard”。

---

## 11. Scaling laws for RL

![ScaleRL 问题页](slides/34_scalerl.webp)

![ScaleRL sigmoidal fit 细节](slides/34b_scalerl_fit.webp)

问题：如何设计类似 **pretraining ladder** 的方法，去 **预测大规模 post-training / RL run 的表现**？数据选择怎么做？

附图：**ScaleRL**（Khatri et al., 2025）用 sigmoidal fit：期望 reward vs log compute，含渐近 reward \(A\)、指数 \(B\)、中点 compute 等（**以屏幕公式/曲线为准**）。

口播：需要 principled experimentation methodology，否则大规模 RL 只能靠土豪试错。

---

## 12. Multi-agent scaling laws

![Multi-agent 动机](slides/35_multiagent.webp)

Multi-agent 是另一类 **加钱换能力** 的轴：

- **墙钟更快**  
- **难题上峰值更高**  

开放问题（幻灯片）：

- 哪些任务吃 wall-clock 加速？  
- 单个模型如何影响整体 alignment？  
- 如何用 **模型多样性** 拉高表现？  
- 训练要改什么？RL 中 **sub-agent** 的科学是什么？  

口播补充：现代 RL 里把 **subagent 当 skill/tool**（训练中可控地学会调用、并继续找 reward）——他提到开放模型侧需要可控实验设置；并点到 Hugging Face / OpenAI 等实践中的 subagent 用法（**具体产品细节以各方文档为准**）。

![OpenAI multi-agent SEC-Bench](slides/36_openai_multiagent.webp)

OpenAI（GPT-5.6，约 2026-07）：SEC-Bench Pro score vs 模拟 latency，**1 / 4 / 16 agents**——更多 agent 更早达到给定分数，16-agent 曲线整体更高。

![Anthropic agent teams on Lean](slides/37_anthropic_teams_a.webp)

Anthropic Claude Opus 5.5 system card（约 2026-09）：Lean 定理证明，团队规模 **1 / 10 / 30 / 100**，在 2/6/24 小时内最佳分——更大团队更早达标；24h 分数在约 10 agents 以上约 **0.66–0.68** 平台（**以屏幕为准**）。

![开放问题复述页](slides/39_open_problems_summary.webp)

Part 2 收束：六大问题可各自写成研究议程；需要排序、攒够算力，才能做出 **lasting** 工作。欢迎邮件/评论合作。

---

## 13. Part 3：RSI 与学术研究还剩什么

![Part 3 分隔页](slides/40_part3_divider.webp)

![RSI 与常见焦虑](slides/41_rsi_worry.webp)

**RSI（Recursive Self-Improvement）**：用 AI **越来越多地自动化、加速 AI 研究 / 造下一模型**。

他常听到的变体：

- 还要不要读 Ph.D.？  
- 研究的角色是什么？  
- 做研究还有什么意义？  

口播：这会漏掉科学的瓶颈——大量工作是 **标准制定、沟通、 mentorship、生态建设**；很多人只盯“我实验跑得好不好、能不能实现竞品论文里的 idea”。

![Anthropic R&D Automation Index](slides/42_anthropic_automation.webp)

例图：Anthropic R&D Automation Index（约 2025-08→2026-08）。**Claude leads（AL4）** 占比从 2026-02 的 &lt;1% 升到 2026-08 约 **26%**；**尚无完全自动化（AL5）**（**以屏幕为准**）。OpenAI 等也有类似“模型承担多少实验室工作”的更新。

![LLM “主导” R&D 到底指什么](slides/43_llm_lead_rd.webp)

反诘：

- 按 **时间** 量？按 **代码/实验比例** 量？  
- 用 Claude 式说法：**load-bearing** 的那一小块洞察，可能只占流程的极小比例。  
- 类比：学生“主导”论文执行，但 PI 的范式级 insight 才是多年 hill-climb 的支点。  

研究者最被奖励、对社会影响最大的那部分，往往是 **极少小时数/极少实验数** 的判断——而那一块 **远未被自动化**。他提到自己写过相关博客（描述链接：*I wrote an AI textbook: how long until…*）。

---

## 14. 哪些工作会被加速、哪些不会

![加速产出 vs 几乎不加速理解](slides/44_accelerates_output.webp)

论点：**LLM 大幅加速产出，但几乎不加速理解。**

- 科学更多转向：问题表述、判断 impact、沟通、标准、共识、指导…  
- **资深**：自己几乎不写代码，但作为科学家更忙；LLM 很赋能  
- **新手**：低效的手工劳动常常是建立理解的唯一路径；训练可能更长，更多工作像 “homework” 而非可展示产出  

ML 研究大量是基线对比与“这篇够不够好”的判断——与可验证答案的数学不同，**这类开放经验领域自动化会很慢**。

### 14.1 会被大幅加速的例子（2023 风格）

![Zephyr β 与 Tülu 2](slides/45_zephyr_tulu2.webp)

当时目标：用最少微调在 chat eval 上追闭源。

- **DPO** 论文 2023-05（Rafailov et al.）  
- **Zephyr β**（2023-10）、**Tülu 2**（2023-11）才落地——尽管人人都在试  
- Fun fact：Chris Manning 感谢这两模型 “saving DPO”  
- 都依赖 **UltraFeedback**（Cui et al., 2023-10）这类研究数据集  

口播：清晰、几乎显然的想法，当年仍要很久才能进到强模型；**今天这类“套用已知解法”的活，模型已经能干得不错**。

![RewardBench 与早期 Olmo post-training](slides/46_rewardbench_olmo.webp)

- **RewardBench**：第一个面向 RLHF reward model 的评测。2023 夏就知重要 → 10 月全职开做 → 2024-03 发表；估计现在可能只要当时 **1/2～1/4** 时间。  
- **第一代 Olmo** post-training 极简，几乎是 Tülu 2 recipe 事后补上；2024 初造 LM 仍更像 “先 pretrain，align 以后再说”。

### 14.2 没那么容易被加速的例子

![Tülu 3 / Olmo 2 & 3：组织复杂度](slides/47_tulu3_olmo23.webp)

![Olmo 3 model flow](slides/47b_olmo3_flow.webp)

- Olmo / 顶尖学术在 **训练与数据** 上的“硬核 nuggets”与 frontier 实验室 **没有本质不同**  
- 快速造并发布 frontier LLM 的 **组织复杂度** 极高；他们在 Olmo 已碰到复杂度上限；阶段更多，post-training 跨领域/基础设施复杂度还在涨  

附图：**Olmo 3** model flow——pretrain / midtrain / long context → Base；再 Think / Instruct / RL-Zero 分支各自跑 SFT、DPO、RLVR 等（Olmo et al., 2025）。

口播收束：真正难自动化的是 **选问题、定标准、做别人没做过的长期研究基础设施**；若你在做模型做不到的事，仍有 impact 路径。

---

## 15. Trillium Labs 与收尾

![Trillium Labs 目标](slides/48_trillium_goals.webp)

机构目标（建设研究基础设施与 recipes）：

1. **Establish an area of study**（如 empirical character training in RL）  
2. **Establish the language**（如用 Tülu 3 讲清 RLVR）  
3. **Build reusable datasets/models**（如赋能 AI safety 非营利）  
4. **Change how people think about a problem**（通常最难）  

口播：公开 character 数据、RL checkpoints 等，让社会能用科学方法理解与驾驭 AI。

![Thanks / 招聘 / 资源](slides/49_thanks_hiring.webp)

- Slides：https://natolambert.com/cornell-2026  
- Newsletter：https://interconnects.ai  
- Book：https://rlhfbook.com（纸质版被他调侃为 post-training **status item**——读过在线版很好，买实体说明你愿意透过 RLHF 书名看进去）  
- Trillium：https://trilliumlabs.org  
- 招聘：full-time MTS、student researchers、interns、fellows  
- Email：nathan@natolambert.com  

预告：还有一场在 Cornell 讲、也将在 MIT 讲的 **post-training RL** 讲座在定稿。Happy holidays。

---

## 16. 工程经验

1. **先分清你在做 post-training 还是 post-post-training**  
   从 base 塑造 reasoning，与从已对齐推理模型做领域/ harness 专精，算力与数据形态完全不同；2026 产业大量落在后者。

2. **Recipe 比单点算法更重要**  
   SFT / preference / RLVR 是工具；真正产品来自多阶段、多轮、数据与拒绝采样的拼装。R1、MOPD 说明 **中心舞台会换**（RM+PPO → 大规模 RL → 多教师 on-policy distillation）。

3. **按 GPU-hours 看，RL 已可能反超 pretrain**  
   读报告时区分 GPU-hours 与 FLOPs；长 horizon agentic rollout（工具、网页、软件工程）是成本主因。

4. **开放侧缺的是 RL data commons + 偏执的数据审计**  
   不要只扔合成数据；一作级逐条阅读、环境清洗、verifier 设计，仍是质量上限。

5. **GRPO 类算法会系统性低估难题**  
   全对无梯度、全错放弃 → 算力沉在中等题。NGU 类 **动态扩 batch** 是可研究的效率杠杆，但公平实验极难，报告时要写清采样预算。

6. **Harness / context 是一等公民研究问题**  
   Compaction 等是人类先验；让模型直接编辑 context（CLM）或把 subagent 当 RL skill，可能比再堆一个 chat SFT 更有五年后的剩余价值。

7. **Character 不可当成“写一段 system prompt”**  
   需要可测的 preference / trait 协议；产业 Model Spec 已走在开放文献前面。

8. **用 LLM 加速产出时，刻意保护“理解回路”**  
   资深可外包样板代码与画图；新手仍需手跑端到端。选题、标准、 mentorship 才是 RSI 叙事下更稀缺的产能。

9. **学术 impact 的四种可操作目标**  
   立领域、立术语、造可复用资产、改变问题提法——Trillium 的清单可直接当开题过滤器。

10. **追踪“算力占比 / automation index”时先问度量定义**  
    “模型主导 26% R&D”不等于洞察被自动化；先问 AL 等级定义与 load-bearing 工作落在哪。

---

## 17. 数字核对与口播勘误

| 项目 | 口播 / ASR | 屏幕或权威来源 | 采用 |
| --- | --- | --- | --- |
| 机构名 | “Trillion Labs” | **Trillium Labs**（幻灯片 / 官网） | **Trillium** |
| 致敬论文 | “two loop three” | **Tülu 3** | **Tülu 3** |
| 机构 | “AI two” | **AI2**（Allen Institute for AI） | **AI2** |
| RLVR | “RLV R / Verified Rewards” | **Reinforcement Learning with Verifiable Rewards**（Tülu 3） | **Verifiable** |
| 幻灯片页脚 | — | 多帧为 **Lambert *n*/51**；官方 HTML 文本偶见 /52 | **以屏幕为准**（约 51–52 页） |
| DeepSeek R1 RL/pretrain | — | 表中约 **~5%**（H800 GPU-hours） | 表 |
| Beam / Inkling RL 倍数 | — | **&gt;1.7×** / **~4×***（含估算脚注） | 表+脚注 |
| Anthropic AL4 | “lead 26%” | 图注 2026-08 约 **26%**；无 AL5 | 图 |
| NGU 难题子集 | — | 约 **~88% vs ~19%** 量级 | **以屏幕面板为准** |
| Opus 4.7 effort | — | ~51%@~33K tokens → ~74%@~210K | **以屏幕为准** |
| Post-training 年成本 | — | 幻灯片 **O($50M+/yr)** | 数量级，**以屏幕为准** |
| Harvey | — | Tenet 相对 base **近翻倍** all-pass | **以屏幕为准** |
| 现场日期 | — | Cornell **2026-11-20**；YouTube 上传 2026-11-28 | 元信息 |

本笔记数字优先对齐 **视频画面 + 官方投影片 HTML**；ASR 仅作叙述骨架。

---

## 18. 本场关键链接速查

| 主题 | URL |
| --- | --- |
| 本视频 | https://www.youtube.com/watch?v=Ud4sQz-5TOk |
| 投影片 | https://natolambert.com/slides/2026/cornell-post-training/talk.html |
| Trillium Labs | https://trilliumlabs.org |
| RLHF Book | https://rlhfbook.com |
| InstructGPT | https://arxiv.org/abs/2203.02155 |
| DeepSeek-R1 | https://arxiv.org/abs/2501.12948 |
| MiMo-V2-Flash（MOPD） | https://arxiv.org/abs/2601.02780 |
| Tülu 3 | https://arxiv.org/abs/2411.15124 |
| Olmo 3 | https://arxiv.org/abs/2512.13961 |
| TMax | https://arxiv.org/abs/2606.23321 |
| Context Language Models | https://arxiv.org/abs/2609.37725 |
| Open Character Training | https://arxiv.org/abs/2511.01689 |
| Never Give Up（NGU） | https://arxiv.org/abs/2609.13443 |
| ScaleRL | https://arxiv.org/abs/2510.13786 |
| DPO | https://arxiv.org/abs/2305.18290 |
| Zephyr β | https://arxiv.org/abs/2310.16944 |
| Tülu 2 | https://arxiv.org/abs/2311.10702 |
| RewardBench | https://arxiv.org/abs/2403.13787 |
| Harvey Tenet | https://www.harvey.ai/blog/post-training-update-harvey-tenet |
| Mercor × SkyRL 397B | https://www.mercor.com/blog/training-frontier-knowledge-work-agents-a-397b-rl-training-guide-with-skyrl/ |
| Anthropic R&D Automation Index | https://www.anthropic.com/institute/measuring-pace-of-ai-development |
| OpenAI o1 reasoning | https://openai.com/index/learning-to-reason-with-llms/ |

---

*笔记完。仅覆盖本视频；专名与数字以屏幕与官方投影片为准。*
