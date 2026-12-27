# RL for Agents Workshop｜用 RL 与开源训练 Agents 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握整场约两小时 Hugging Face 工作坊的全部要点（**为何要训练 agents 而不只是 models**、**agent RL 相对 RLVR 的结构差异**、开源 **环境 / 异步训练框架 / eval / scaffold**、Ofir 的 **五阶段基准进化与 CritPt / AlgoTune / CodeClash**、Alex 的 **Recursive Language Models（RLM）**、Will 的 **「Evals are Environments」** 与 **verifiers** 产品化，以及收尾 panel）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **RL for Agents Workshop - Deep Dive on Training Agents with RL and Open Source** |
| 视频 | https://www.youtube.com/watch?v=cixmqTsi2A4 |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 2**） |
| 时长 | **约 1:54:09**（本地 `ffprobe` **6848.03 s**） |
| 上传日期 | **2026-04-22**（YouTube `upload_date` **20260422**；口播语境为 **2026** 年现场直播回放） |
| 主办 / 主持 | **Hugging Face**；主持 **Ben Burtenshaw**（画面名牌 **Ben**） |
| 讲者 | **Lewis Tunstall**（Hugging Face）· **Ofir Press**（Princeton / SWE-bench 团队）· **Alex L. Zhang**（MIT CSAIL；RLM）· **Will Brown**（Prime Intellect，Head of Applied Research） |
| 视频章节（YouTube chapters） | 见下表 |

**章节（YouTube）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | The case for agents（Lewis） |
| 12:09 | Agent-based RL challenges（Lewis） |
| 16:10 | Building blocks for agents（Lewis） |
| 23:22 | Evaluation and scaffolds（Lewis） |
| 32:21 | Benchmarking for AI progress（Ofir） |
| 54:51 | Recursive language models（Alex） |
| 1:12:46 | Environment-centric development（Will）+ 后续 panel |

**字幕说明**：本笔记口播依据 **yt-dlp** 下载的 YouTube **英文自动字幕**（`.srt` → 去重叠清洗）。TubeAlfred 当时 **额度不足（0 credits）** 未使用。自动字幕常见听写误差（**Ofir**→Ofer/Afear、**SWE-bench**→SweetBench/SWEE bench、**CritPt**→Point/Crit Point、**METR**→meter、**Magistral**→Magisterial、**OpenEnv / OpenM**→Open M、**τ²-Bench / TAO 2**→Tao 2、**Kimi**→Kimmy、**Nemotron**→Image Tron/Neematron、**Olmo**→All Mo、**AIME**→Amy、**Prime Intellect**→Primary Instinct 等）。专名、数字、框架名与阶段划分 **以课堂画面为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本场 **RL for Agents Workshop** 一整场（四段短讲 + panel）。不含同播放列表其它集。

**画面说明**：源视频最高可用流为 **1280×720**（AV1）；笔记截图为 **完整未裁切** 帧再 **lanczos 放大到 1920×1080**（保持 **16:9**，**未左右裁切、未裁白边**）。直播界面常见左侧摄像头小窗 + 右侧/中央投影片；个别帧含 macOS / PowerPoint 边框（讲者屏幕分享）。本场 **未找到统一官方 PDF 课件包**；截图全部来自视频画面。

---

## 目录

1. [开场结构与核心主张](#1-开场结构与核心主张)
2. [Lewis：为何 agents 重要（任务视界）](#2-lewis为何-agents-重要任务视界)
3. [Lewis：为何还要自己训 agent](#3-lewis为何还要自己训-agent)
4. [Lewis：Agents vs vanilla RLVR](#4-lewisagents-vs-vanilla-rlvr)
5. [Lewis：训练 agents 需要什么](#5-lewis训练-agents-需要什么)
6. [Lewis：评估、scaffold 与开源缺口](#6-lewis评估scaffold-与开源缺口)
7. [Ofir：基准推动 AI 前沿](#7-ofir基准推动-ai-前沿)
8. [Ofir：三个新基准 CritPt / AlgoTune / CodeClash](#8-ofir三个新基准-critpt--algotune--codeclash)
9. [Alex：Recursive Language Models](#9-alexrecursive-language-models)
10. [Will：Evals are Environments](#10-willevals-are-environments)
11. [Panel：开放生态、奖励模型与环境产业](#11-panel开放生态奖励模型与环境产业)
12. [工程经验](#12-工程经验)
13. [数字核对与口播勘误](#13-数字核对与口播勘误)
14. [本场关键链接速查](#14-本场关键链接速查)

---

## 1. 开场结构与核心主张

![Lewis 标题页：Training agents, not just models](slides/01_lewis_title.webp)

主持 **Ben** 串联四段短讲；**Lewis Tunstall** 先做总览，标题口号：

> **Training agents, not just models.**

整场主线不是再讲一遍「对 LLM 做 RLVR」，而是：**把模型放进可交互环境、多步 rollout、可验证任务与 harness** 里训练与评估——并从开源工具、基准设计、上下文/递归推理、环境产品化四个角度拆开。

口播顺序（与 LinkedIn 预告略有出入，**以实际上场为准**）：**Lewis → Ofir → Alex → Will → panel**。

---

## 2. Lewis：为何 agents 重要（任务视界）

### 2.1 交互范式迁移

Lewis 用两条「范式冲击」定位 agents：

1. **ChatGPT**：多域问答能力 + **chat UI** 成为主流交互。  
2. **Cursor 类 tab 补全** → 再跃迁到 **Claude Code** 一类 **半自主实现** 的多 agent / coding agent 系统：不再只给答案让你手写落地，而是 **直接改代码、跑流程**。

口播：在 Hugging Face，过去约 **6 个月** 很多人从「大量手写开源库代码」切到「大量用 agents 生成代码」——agents **会留下**，且能力会继续变强。

### 2.2 任务视界（task horizon）指数增长

![METR：任务视界大致每 4–7 个月翻倍](slides/02_meter_task_horizon.webp)

关键图来自 **METR**（口播听成 meter；**以屏幕 METR 为准**）：纵轴是「人类完成同类软件任务所需时长」，在模型 **50% 成功率** 的拟合意义下；横轴是模型发布时间。

要点：

- 前沿模型（口播点到 **Opus / GPT-5.x** 一类；具体点位 **以屏幕曲线标签为准**）已能完成 **熟练人类约半天到一天** 量级的任务。  
- 增长大致 **每 4–7 个月翻倍**。  
- 基准覆盖不全、可被「刷」——但窄任务集上趋势仍清晰；现场 coding agents 体验也在兑现这一趋势。

其它「视界变长」轶事（口播）：Cursor 侧自治 agent 造浏览器；Anthropic 侧多实例协作写 **C compiler**；批评永远可以换球门，但能力确实在追球门。

### 2.3 开源侧也能「长跑」

Lewis 强调：不只闭源 API。

- HF 内部用大量 **context engineering + 专用工具** 包一层 Claude，在 **微调开源模型** 这一窄域上，能显著优于「裸 Claude Code」；训练可跑 **数天**，agent 可持续托管。  
- 开源权重侧：口播提到 **Kimi K2.6** 等中国实验室全力做 agentic 模型；例子包括在 **Mac** 上优化量化模型推理，且用训练数据里很少的 **Zig**，跑约 **12 小时** 相对 **LM Studio** 基线找加速。  
- 结论：**长程任务** 不再是少数闭源模型专利；开源权重在追赶，但常 **很大、难本地伺服**。

![开源 agent 框架增长（Hermes / OpenClaw / 等）](slides/03_open_agent_growth.webp)

本地 agent 框架口播点名：**Hermes Agent、OpenClaw、Pie** 等——GitHub stars 短期冲到 **约 10万–30万** 量级（**以屏幕柱状图为准**），增速远快于当年 Transformers 叙事。

---

## 3. Lewis：为何还要自己训 agent

即便能调 API / 下开源大权重，Lewis 给三条训自己的理由：

1. **本地与隐私**：敏感对话、个性化人格不想全交给 OpenAI / Anthropic；本地 agent + 可适配自己任务。  
2. **成本**：前沿 token「还算便宜」但不稳定；口播举例 Anthropic **Opus** 代际涨价（具体倍数 **以口播/屏幕为准**）。**Cursor Composer** 一类针对 IDE 后训练，可对标更贵前沿模型但更便宜；**H 公司** 电脑用小模型、**Chroma** 搜索 agent 等同理。有人开始「晒每日烧 token」，更要 **更便宜或信息密度更高** 的 token。  
3. **领域特化 / jagged intelligence**：模型在某些域很强、另一些域突然很弱；OOD 或缺数据能力需要定制。

![Dr. Tulu：用 rubric 做深度研究特化](slides/04_dr_tulu.webp)

**Allen AI / Dr. Tulu** 例子：开源权重「浅」深度研究远弱于 OpenAI / Anthropic；把标准 **二元可验证奖励** 扩展到 **rubrics**，可在深度研究窄域训出很强的约 **7–8B** 模型。科学应用同理——**不太可能一个通用模型吃下全部科学**，特化会成为常态。

---

## 4. Lewis：Agents vs vanilla RLVR

![Part Two：Agents vs vanilla RL](slides/05_agents_vs_vanilla_rl.webp)

### 4.1 回顾 RLVR

过去一年开源主叙事仍是 **RLVR（reinforcement learning from verifiable rewards）**，口播以 **DeepSeek R1** 路线为大众化节点：对 base 用二元奖励，引出长 chain-of-thought。

经典回路：

**prompt → LM（可含 CoT）→ 答案 → 无状态 verifier（对/错 → 0/1）**

特征：**verifier 无状态**；rollout 常 **分钟级**；**回合结束给奖励**。

### 4.2 Agent 内环改变了什么

![Agent 多步环境交互](slides/06_agent_inner_loop.webp)

Agent 训练变成：

**任务 → 多步 \(T\) 与环境交互（观测 / 工具 / API / bash / 浏览器…）→ episode 结束 → 对整条轨迹做验证**

差异：

- **多步甚至多轮**，视界极长；rollout 可从分钟到 **小时**（例如起 Docker、软件工程基建慢则端到端更慢）。  
- 若部署目标是 **数小时–数天** 任务，训练侧也必须部分体现。  
- **信用分配**：单回合「prompt–推理–答案」反馈清晰；现在可能 **成百工具调用、十万级 token**，很难说哪一步是关键洞察或关键错误。历史上的 **process reward** 逐步标注 **尚未证明可规模化**；部分中国实验室 tech report 描述了处理方式，但对「自己训 agent」的人仍很难。

---

## 5. Lewis：训练 agents 需要什么

![Building blocks 总览](slides/07_building_blocks.webp)

Lewis 列 **三到四块积木**：**environments、training frameworks、evals**，以及带问号的 **scaffolds**（Noam Brown 等认为 scaffold 会被 scale 冲掉；Lewis 认为当前范式下仍重要，并预告 Alex 会展开）。

### 5.1 Environment 的通用零件

![Environment 组件](slides/08_environment_components.webp)

大致四件套（口播）：

- **Tasks**：希望 agent 会做什么  
- **Execution backend**：代码沙箱、浏览器、bash…  
- **State**：DB、文件、编辑会话（如 coding agent 在 open code 里改文件）  
- **Rewards**：二元；更常见是 **启发式 + rubrics / 其它 LLM 稠密反馈**

### 5.2 框架与「环境中心」

![环境框架与 hub](slides/09_env_frameworks_hubs.webp)

开源里两股力量：

1. **搭环境 / 接入训练的框架**：口播点名 **NVIDIA NeMo Gym**、**Prime Intellect verifiers**、**Meta OpenEnv/OpenM（听写 OpenM；以屏幕为准）** 等——一长串。  
2. **环境 hub**：Prime Intellect Environment Hub、较新的 **Open Rewards（General Reasoning）**、HF 上相对中立的 **Spaces 当环境** 等。

尚无「绝对最优」；有设计权衡，细节交给 Will / Prime 视角。

### 5.3 训练框架：异步或闲置

![异步生成与训练（Magistral 图）](slides/10_async_training.webp)

旧 RLVR 心智：prompt → rollout → reward → 反传。Agent 时代关键是 **异步**：

- **解耦 generation 与 training**：推理引擎持续出 rollout，trainer 持续更新。  
- 同步训练的灾难：一条超长 rollout **拖死整批**，GPU 大片空转。  
- 现代做法：生成器不停跑；达到一定 **staleness** 就更新权重；生成中途可换 KV——引入 **off-policy**，但通常可接受。

屏幕图源口播：**Mistral Magistral** tech report（转写 Magisterial）。开源训练栈举例（屏幕列表，**以屏幕为准**）：**AReaL、veRL、prime-rl、TRL（已 async-capable）、Slime、TorchForge**……小规模本地 vs 大规模 **Megatron** 等选型不同；生态多样性被 Lewis 视为优点。

---

## 6. Lewis：评估、scaffold 与开源缺口

### 6.1 评测有多难

![公共基准快速饱和（Epoch AI）](slides/11_eval_saturation.webp)

痛点：

1. **公共基准饱和极快**（Epoch AI 类图）：参考模型已饱和则涨点无信号 → 需要更难 eval（**SWE-bench**；更新的 **Post-training Bench** 等让模型去微调开源模型并对照人类基线——目前仍远弱于人类）。  
2. **开源权重易过拟合公开榜**：口播以 **Kimi** 为例——旧榜 SOTA，新榜相对闭源掉队；闭源拥有多年 **内部 eval / 环境**。Lewis 对开源社区成熟后改善偏乐观。  
3. **实践建议：为自己关心的任务建内部 eval**，别只看对外 bar plot。  
4. Agent eval 更复杂（终端、沙箱）→ 更易 **reward hacking**；社区过去偏「能力分数」，较少按「agent 会攻击环境」做对抗稳健设计。

### 6.2 Scaffolds / test-time compute

![Test-time scaffolds](slides/12_scaffolds.webp)

已知：放大测试时计算可涨点。

- **并行**：best-of-n  
- **串行**：生成–修订–再生成  
- 更有趣：**recursive self-aggregation** 一类并行+串行混合；口播称在 **ARC-AGI** 类设定上对 Gemini 等有显著增益（**以屏幕数字为准**）。  
- 不只玩具：OpenAI 用内部 scaffold 做出理论物理方面结果（细节未公开）。  
- 关键结论：scaffold 不只套在静态模型上；**把 scaffold 当环境一起做 RL**，可再大幅涨点——社区配方仍早期。

### 6.3 给开源社区的三件事

![Three things the community should build](slides/13_lewis_end_cta.webp)

屏幕总结（**以屏幕文案为准**）：

1. **Open environments**：多样、快、真实世界——**不只是代码 / 玩具游戏**；要对齐「Excel / 企业工具全副本」级闭源现实。  
2. **Shared recipes**：已有 **Olmo / SmolLM / Intellect / Nemotron** 一类预训练与后训练开放配方；**agents 的等价物**仍缺——不能只靠中国 tech report 的蒸馏信息。  
3. **Long-horizon capabilities**：单轮二元 RL 不够；第 1 步乖、第 50 步漂是真问题。

收束句：开源模型已经很多——要让它们 **agentic**，且 **不只刷公开榜，而要碰到真实世界**。

---

## 7. Ofir：基准推动 AI 前沿

![Ofir 标题：Benchmarking To Advance The AI Frontier](slides/14_ofir_title.webp)

### 7.1 三句「事实」开场

口播金句：

> If you want to make honey, you need bees.  
> If you want to make a wall, you need bricks.  
> **If you want to make AI, you need benchmarks.**

### 7.2 基准循环

![基准驱动能力循环](slides/15_benchmark_cycle.webp)

逻辑链：

**好基准 → 照出子域能力缺口 → 明确缺什么预训练/后训练数据或 RL 环境 → 改 scaffold /（慎）改架构 → 新能力 → 再做新基准**

因此需要 **源源不断的好基准**。基准是 **易腐资产**：再难也常在 **数月至一两年** 内饱和。Ofir 劝：**无论你主业是 pre/mid/post-training、RL 还是架构，都应常想一个你真正想推进的基准**。

### 7.3 五年五阶段

![五阶段阶梯（完整）](slides/16_five_stages.webp)

| 阶段 | 形态 | 口播/屏幕例子 |
| --- | --- | --- |
| 1 | 学校考试 | **GSM8K** 应用题 |
| 2 | 大学考试 | **MMLU**；早期 HumanEval 级编程课作业 |
| 3 | 人类几天能做完的真实任务 | **SWE-bench**（发布时顶尖约 **1.5%**；口播称 Anthropic **Methuselah** 在 **SWE-bench Verified** 上到约 **93.9%**——**以屏幕/官方榜为准**） |

![SWE-bench 接近饱和的叙事](slides/17_swebench.webp)
| 4 | 人类团队数年级工作 | **Commit0**（Cornell Tech）：保留签名清空函数体，重建整库并用单测检验 |
| 5 | **可验证但从未被做过** 的任务 | 例：Nicholas **Carlini** 用 Claude 写 **Rust 版 C 编译器**；「把 Linux kernel 重写成 Go」等——难但可验 |

![阶段 4–5 标注](slides/18_stages_4_5.webp)

Ofir：**SWE-bench 范式接近饱和**（仍有 multilingual / multimodal 等未饱和变体，口播称约一个月内发布计划——时效性声明以当时为准）；前沿正挤向 **4–5**。

设计哲学补充（后文还会强调）：基准应尽量与 **真实有用性相关**；发布时分数最好从 **~0–1%** 起，当 **北星地图**，而不是一上来 30–40%（说明大厂早已在爬）。

---

## 8. Ofir：三个新基准 CritPt / AlgoTune / CodeClash

![三个例子列表](slides/18b_stage_names.webp)

屏幕三例：**AlgoTune、CodeClash、CritPt**（口播顺序常为 CritPt → AlgoTune → CodeClash；ASR 把 CritPt 听成 Point）。

### 8.1 CritPt

![CritPt 题例：量子纠错保真度](slides/19_critpt.webp)

设定（口播）：请 **物理学助理教授** 基于自己近期论文，出一道会给 **一年级 PhD** 的题，并改写成 **从未上网** 的变体（防训练污染 / 检索）；答案须可验证（数或方程），用数学等价判定。

- PhD 学生出的题对现模型 **太容易** → 改找教授。  
- 发布约 **四个月**（口播）后已被 **Artificial Analysis** 跟踪，实验室爬分很快。  
- 屏幕题例展示极高难度的量子信息 / 纠错保真度解析式——用来直觉「这有多难」。

### 8.2 AlgoTune

![AlgoTune：从真实库程序榨加速](slides/20_algotune.webp)

约 **150+** 真实程序（口播/屏幕例：**numpy.qr、python.gzip、networkx.pagerank**，还有 AES 等）：

- 给模型 **「1 美元」预算** 去把程序跑得更快；  
- 迭代写代码，环境反馈更快/更慢/崩；  
- 提交后用 **held-out 输入** 查正确性（输出对齐参考实现），并按加速比打分。

极难：很多实现已被人类优化 **十年以上**；但仍 **可验证**。轨迹本身值得研究。

### 8.3 CodeClash

![CodeClash](slides/21_code_clash.webp)

更「怪」、偏竞技：模型在类游戏 / arena 设定里多轮改代码库对打（细节 **以屏幕与 Ofir 站点为准**）。

洞察：

- 能拆开 **SWE-bench 分差不多** 的模型（口播：当时 **Code 类开源 coder vs Sonnet 4.5** 在 SWE 接近，但 CodeClash 上 Sonnet 明显更强）。  
- 暴露弱点：输轮后难翻盘、策略 Stubborn、仓库变脏（`main1.py` / `main2.py` 爆炸）等。  
- **未必直接等于经济产出**，但作为中间任务能挖出可分析的失败模式——**看似人造的任务仍可很有用**。  
- 喜欢找 **人类与 agent 差距大** 的任务；口播提到当时最强 agent（约 **Claude 4.6**）在某 arena 仍大幅落后人类顶尖（具体数字 **以屏幕为准**）。

### 8.4 做基准的忠告

![从接近 0 分开始](slides/22_start_near_zero.webp)

- 要相关真实有用，或至少反射真实能力缺口。  
- **从 ~0% 起**：40% 开局说明能力已被盯上。  
- **太难也不行**：连续五年 0 分会被社区放弃；难度要卡在中间。  
- 未来：如何系统发现更多 **stage 4–5 可验证未解任务**？Stage 6 会是什么？Ofir 自称还很难想象。  
- 追踪：**Twitter @Ofir Press** 与个人网站。

---

## 9. Alex：Recursive Language Models

![RLM 标题页](slides/23_alex_rlm_title.webp)

作者屏显：**Alex L. Zhang, Tim Kraska, Omar Khattab**（MIT EECS）。本场重点：RLM **为何特别适合训练叙事**，以及如何面向 Ofir 式更难基准思考未来训练。

### 9.1 问题：长程与上下文管理

2026 语境下，**上下文管理**与 **更长 horizon 任务** 被高度关注。短程 chat 好用；真正复杂的长部署仍脆。Coding 是少有的长程成功域（大量评测与 hill-climb）。问题：如何把 coding scaffold 直觉推广到更通用系统？

### 9.2 RLM 是什么——也澄清「不是什么」

![RLM 定义与递归调用示意](slides/24_rlm_definition.webp)

屏幕要点：

- RLM 是通用 **推理时范式**：大幅扩展有效 **输入/输出长度**，并扩展 **推理链模式**。  
- **关键洞见**：超长 prompt **不应直接塞进神经网络**，而应作为环境一部分，让 LLM **符号化交互**，并在环境里 **再发起 LLM 调用**。

Alex 强调 **不是**：

- 不是「提出 sub-agents」（sub-agent 更早存在）；  
- 也不是简单「把上下文卸到文件里」（Claude Code / Codex 等早已有相关技巧）。

### 9.3 最小设计：REPL + 程序化子调用

![REPL 中的程序化工具 / 子调用](slides/25_rlm_repl.webp)

中心设计（口播）：

- 模型之上极薄一层，接入 **REPL**（Python / Bash / IPython…）；  
- REPL 内把 **子 LM / 子 RLM 调用做成函数**；  
- 上下文可卸载并存放在 REPL 侧。

为何重要：逼迫包括 sub-agent 在内的工具成为编码环境里的 **一等公民**，而不是 JSON tool-call 格式体操。更狠的极简主张：

> **模型只应直接拥有「编码工具」；其它工具都嵌在编码环境里。**

### 9.4 Harness vs Scale；上下文「腐烂」

回应 Lewis / Noam Brown：模型与 scaffold 的边界本就模糊——若把两者都看成函数，**RLM 看起来就像语言模型本身**。

![长上下文视角与 context rot](slides/26_long_context_rlm.webp)

批评「傻放大上下文」：4K→16K→128K→约 **1–2M**。除系统代价外，还有 **数据很少自然长到那种长度** → **context rot**（上下文一长就做蠢事）。RLM 论文论点：**长度泛化更自然**——因为单次 LM 调用不必看见超长窗口。

博客引用口播：**Raymond Wieczorek / Whitecamp**（转写 Whitecamp；**以屏幕拼写为准**）——RLM 把工具调用与 RL 训出来的推理范式合成可扩展物。

### 9.5 对 RL 训练的含义

![QED Nano / 长推理与压缩](slides/27_qed_longcot.webp)

原论文偏长上下文；对 RL 听众更有趣的是：

- **QED Nano**（Lewis 参与）：小模型解很难数学时，可 **迭代总结/压缩自身推理痕迹** 再接着想，从而超越单次上下文窗口限制。  
- **Long CoT** 一类基准：推理图上逐节点求解再汇合——**训好的 RLM** 应很吃香。  
- 目标：best-of-n、迭代修订等 **不应永远靠人手写一次性 scaffold**；希望模型 **自己用代码写出执行流 /「agent」**。  
- 与「人类工程师设计固定 agent」分道：想要的是 **模型设计自己的执行流**。  
- 展望：未来「超高 thinking」产品形态，可能是 **薄 RLM scaffold + 仍按百万上下文基座训练、却能推理到远更长 token 预算**；Prime 等处已有相关探索。

---

## 10. Will：Evals are Environments

![Will 标题：Evals are Environments](slides/28_will_title.webp)

![同一主张页](slides/29_evals_are_environments.webp)

### 10.1 争议声明

Will（Prime Intellect）：术语混乱——harness / environment / eval / benchmark / train / test 边界人人不同。他的主张：

> **Evals and environments are the same thing**——不是「相近」，而是 **同一类对象**。

好处：别等「要做 RL 了」才想环境；在 **调 harness、改 prompt、换模型、做 eval** 的早期循环里就用同一抽象，系统多处可一起迭代。

### 10.2 环境 = Tasks + Harness + Metrics

![Tasks / Harness / Metrics](slides/30_tasks_harness_metrics.webp)

- **Metrics**：打分函数、规则、pass-fail、rubrics——可互换称呼。  
- **Tasks ≈ 数据集角色**。  
- **Harness ≈ agent / 系统 / 工具接口**。  

同一对象服务：**RL、eval、合成数据、prompt 优化、模型消融**（Opus vs Sonnet vs Haiku vs GPT-5.x mini/nano vs Gemini…）。

公共榜（Terminal-Bench、τ²-Bench / 口播 **Tao 2** 等）应用法：

> **不要直接在这些榜上训练当目标**；把它们当灵感，去刻画 **你真正关心的任务与指标**。

Will 视角下的 eval 更偏 **可抛弃的规格说明书**：表达「我的系统在这些例子上按这些指标该怎样」——不是永恒神器。

### 10.3 为什么人们不做 eval——以及如何降低摩擦

很多系统 **完全没有 eval**，只靠 vibe；只换 prompt/模型不够推动人去建 eval。Prime 策略：

- **增加做 eval 的理由**（解锁优化：RL / SFT 等）；  
- **降低摩擦**：库 **verifiers**——把 tasks、harness、数据封装成环境（可进 hub 或本地）。

![verifiers 与环境工作流](slides/31_verifiers.webp)

简单环境甚至可以是单轮 chat completion；复杂则接真实工具面。

### 10.4 看轨迹，不只看分数

![Rollout viewer](slides/32_rollout_viewer.webp)

同一套 viewer 看 **eval 与 RL rollout**：检查工具调用与 prompt，发现 bug 或 **reward hacking 后门**。建 eval ↔ 训模型是 **迭代**，不是一次性。

例：与 **Zapier** 合作的 **Automation Bench** 类设定——大量模拟工具，精神类似 τ²-Bench 但更贴近真实集成面；既可当基准也可当自建环境起点；早期训练跑出 hacking 后再修基准。

### 10.5 Sim-to-real 与数据飞轮

- 部署 harness（Claude Code / open code / Pie / OpenClaw / Hermes…）应与 **可训练、可评估** 的 harness 对齐，缩小 **sim-to-real gap**。  
- 个人/公司 agent：从 **日志飞轮** 起步——记录 prompt、状态快照、对错判据；RL 要的是 **情境 + 评判标准**，不是盲目模仿思维链 token。  
- Coding 个人场景：追踪初始 commit、最终合并 diff，作接受标准。  
- 产品化方向：让「你在乎什么」的接口越来越高层，把 RL 基建复杂度沉下去。

---

## 11. Panel：开放生态、奖励模型与环境产业

![Panel 讨论](slides/33_panel.webp)

Ben 主持开放讨论（四位讲者；问题来自聊天与主持）。以下按主题压缩，细节以口播为准。

### 11.1 开源 vs 实验室差在哪？

- Alex：不完全是「无法想象的 secret sauce」，更像 **数据、算力、infra 等许多小优势的组合**；闭源在 **未专门训过的 RLM 式 scaffold** 上往往仍更贴合。  
- 编程/数学类榜上开闭源有时接近，但 **scaffold 泛化** 闭源常更好。  
- Will：开放 **infra / 基准 / 配方 / 架构** 已明显进步；实验室更大差距可能在 **精修环境与数据集的 QA**，以及更强的 **reward modeling**（可验证信号与 RLHF 式信号结合）。

### 11.2 开放「环境产业」会像什么？

类比当年 **数据集 / 标注** 产业：中等规模公司有领域专家与资源、需要自有数据与模型。

- Ofir：即便预算紧，**数据创造** 仍杠杆很大；早期 SWE-bench 工作后用免费 **Modal** 额度训约 **32B** 并展示提升，带动一批数据方法论文。  
- Will：单份 benchmark/model/dataset 会变得 **不那么「珍贵」**，但 **增量前进一步** 更容易；实验室仍向数据公司买供给；token 需求上升时，**小而特化模型** 也是「创造更多可用 token」的路径。  
- 关键形态：给 **会计等领域专家**（非 ML 专家）好的界面，把专长 **编译进数据集/环境**，再训练——比纯 ML 团队闭门造车更可行。

### 11.3 其它反复出现的共识

- **环境与 eval 同一循环**：发现 hacking → 修环境 → 再训。  
- **长程 RL / 信用分配 / 真实环境不足** 仍是开源相对实验室的缺口（呼应 Lewis 结尾三件事）。  
- RLM / harness 训练：希望模型 **自写策略**，而不是人类为每个基准焊死 scaffold。

Ben 致谢收束。

---

## 12. 工程经验

1. **先问「任务视界」再问刷分**：METR 曲线与现场 coding agent 体验说明，产品形态已从 chat 滑向 **小时级自主**；训练与 eval 必须按多步环境设计。  
2. **RLVR ≠ agent RL**：无状态 verifier + 分钟级 rollout 的配方，搬到 Docker/工具/小时级 episode 会在 **吞吐、异步、信用分配** 上集体翻车。  
3. **异步是标配**：生成与训练解耦；同步等待最长轨迹 = 系统性 GPU 空转。  
4. **环境要当一等公民**：tasks + backend + state + reward；优先接 hub/框架，但要会判断「玩具环境 vs Excel/企业工具级」差距。  
5. **自己的 eval > 公开 bar plot**：公开榜易饱和、易过拟合、易被 hack；内部任务集才是进度条。  
6. **Scaffold 可训**：test-time 技巧之外，把 harness 当环境做 RL，往往比「冻住模型只堆采样」更猛。  
7. **基准策略**：可验证、相关有用、开局近 0、难度卡中间；主动爬 stage 4–5（团队数年工程 / 从未做过但可验）。  
8. **CritPt 启示**：找真正的领域专家出题，并强制「未上网变体」，才能抗污染。  
9. **AlgoTune 启示**：正确性 + 性能双约束、held-out 输入，是硬核可验证奖励模板。  
10. **CodeClash 启示**：人造竞技仍可暴露 SWE 榜看不出的顽固策略与仓库卫生问题。  
11. **RLM 极简主义**：编码 REPL 为唯一前门，子调用程序化——利于长度泛化与「模型自写 agent」。  
12. **Evals = Environments**：同一对象贯穿选模型、改 prompt、SFT/RL；先做 eval 再谈优化。  
13. **看轨迹**：rollout viewer 比单一 scalar 更能抓 reward hacking。  
14. **对齐部署 harness**：Claude Code / OpenClaw 等真实入口要能 eval/train，否则 sim-to-real 必裂。  
15. **数据飞轮**：日志化 prompt、状态、接受标准；RL 吃的是情境与判据。  
16. **开源追赶路径**：开放环境 + 共享 agent 配方 + 长程方法；reward model 与内部环境 QA 仍是实验室护城河，值得专门补。

---

## 13. 数字核对与口播勘误

| 项目 | 屏幕 / 元数据 | 口播 / ASR | 笔记采用 |
| --- | --- | --- | --- |
| 时长 | `ffprobe` **6848.03 s** | 约 1:54:09 | **6848.03 s** |
| 上传日 | YouTube **20260422** | 直播 Apr 22 | **2026-04-22** |
| 源分辨率 | 最高流 **1280×720** | — | 截图放大至 **1920×1080**，未裁切 |
| 讲者顺序 | 实际 Lewis→Ofir→Alex→Will | 部分预告 Will 更靠前 | **以出场为准** |
| METR | 屏幕 **METR** | ASR **meter** | **METR** |
| 视界倍增 | 屏幕/口播 **4–7 months** | 一致 | **4–7 个月** |
| Dr. Tulu 规模 | 口播 seven or eight B | — | **约 7–8B（口播）** |
| SWE-bench 发布分 | 口播 ~**1.5%** | — | **口播 1.5%** |
| SWE-bench Verified | 口播 Anthropic Methuselah ~**93.9%** | 专名听写不稳 | **口播数字；以官方榜为准** |
| CritPt | 屏幕 **CritPt** | ASR Point / Crit Point | **CritPt** |
| AlgoTune 任务数 | 屏幕 **154 tasks** 量级；口播 ~150 | — | **以屏幕 154 为准** |
| CodeClash 拼写 | 屏幕 **CodeClash** | ASR Code Clash | **CodeClash** |
| Magistral | 屏幕/语境 Mistral **Magistral** | ASR Magisterial | **Magistral** |
| OpenEnv | 屏幕框架名 | ASR OpenM / Open M | **以屏幕为准（OpenEnv/同类）** |
| τ²-Bench | 屏幕/社区 τ² | ASR Tao 2 | **τ²-Bench（口播 Tao 2）** |
| Prime Intellect | 画面 Will @ Prime Intellect | ASR Primary Instinct | **Prime Intellect** |
| RLM 作者 | 屏幕 Zhang / Kraska / Khattab | 主持一度口误 Alex Wang | **Alex L. Zhang** |
| Kimi 版本 | 口播 K2.6 | ASR Kimmy | **Kimi（版本以口播/当时发布为准）** |
| 标题页年份脚注 | 部分幻灯片脚注 OCR 可能显 2024 | 视频 **2026-04-22**、曲线至 2026 | **活动日 2026-04-22；脚注以屏幕为准** |
| Olmo / Nemotron / AIME | 屏幕社区配方名 | ASR All Mo / Image Tron / Amy | **Olmo / Nemotron / AIME** |

---

## 14. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=cixmqTsi2A4 |
| 播放列表 Post-training Agents | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| METR 任务视界 | 搜索 METR task-completion time horizon（以屏幕引用为准） |
| SWE-bench | 以 Ofir / Princeton 发布页为准 |
| CritPt / AlgoTune / CodeClash | Ofir 个人网站 / 论文页（口播：about 页列表） |
| RLM | Alex L. Zhang 等 Recursive Language Models（MIT） |
| Prime Intellect verifiers / Environments Hub | Prime Intellect 文档与 hub |
| Hugging Face TRL / Spaces-as-env | HF 文档与 Spaces |

---

*笔记结束。建议与投影片截图对照阅读；涉及具体分数与框架拼写，一律以屏幕为准。*
