# Agentic Evaluations Workshop｜Post-training Agents 第 1 集 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握这场约 **1 小时 49 分钟** workshop 的全部要点（**评测报告与 Every Eval Ever**、**能力–可靠性鸿沟**、**GAIA 2 / ARE 动态仿真环境**、**可验证性分级与环境/量规**、**Hub 上的 Community Eval / 活排行榜**，以及收尾圆桌）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Agentic Evaluations Workshop - Deep Dive on the Future on Evals for Agents.** |
| 视频 | https://www.youtube.com/watch?v=UxMZfbWI3LY |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 1**） |
| 时长 | **约 1:48:46**（yt-dlp `duration` **6526 s**；本地 `ffprobe` **6525.73 s**） |
| 上传日期 | **2026-03-20**（YouTube `upload_date` **20260320**） |
| 主办 / 频道 | **Hugging Face** YouTube；主持 **Ben Burtenshaw**（Community Education） |
| 讲者（口播实际出场） | **Avijit Ghosh**（HF / EvalEval；ASR 常误作 *Balaji*）· **Arvind Narayanan**（Princeton）· **Pierre Andrews**（Meta）· **Mahesh Sathiamoorthy**（Bespoke Labs）· **Nathan Habib**（HF / LightEval · Open LLM Leaderboard · Community Eval） |
| 描述中另列 | **J.J. Allaire**（UK AI Security Institute）——描述点名，**本场无独立演讲**；Nathan 演示里用到 **Inspect AI**（与 Allaire 相关生态），作工具提及即可 |
| 相关资源 | [EvalEval / Every Eval Ever](https://huggingface.co/) · [GAIA 2 / ARE 文档](https://facebookresearch.github.io/meta-agents-research-environments/) · Avijit 个人页谈本场：[evijit.io/news](https://evijit.io/news/) · Harbor / OpenEnv · LightEval / Community Eval |

**章节（yt-dlp `chapters`；口播过渡可能差几秒，以章节表为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introductions |
| 00:18 | Evaluating agentic systems |
| 02:50 | Evaluation reporting issues（**Avijit** 主讲起） |
| 11:33 | Agentic evaluation challenges（仍属 Avijit） |
| 22:00 | AI agent reliability metrics（**Arvind**） |
| 37:15 | Dynamic evaluation environments（**Pierre** / GAIA 2；章节名略滞后） |
| 47:47 | Agent verification methods（仍属 Pierre：噪声 / 验证） |
| 54:48 | Practical agent evaluation（**Mahesh**） |
| 1:04:48 | Agent metrics and analysis（仍属 Mahesh） |
| 1:14:13 | Community evals and hub（**Nathan**；章节起点略早于口播交接） |
| 1:33:26 | Workshop panel discussion |

说明：自动章节边界与讲者切换不完全对齐（例如 Pierre 约 **39:09** 开讲，章节仍写「Dynamic…」从 **37:15** 起）。**以讲者切换口播为准**；上表时间为 yt-dlp 元数据。

**字幕说明**：本集优先依据 **YouTube 英文自动字幕（ASR）**（`yt-dlp --write-auto-sub` 成功写入 `video.en.vtt`）。timedtext `json3` 直连遇 **HTTP 429**；TubeAlfred 额度 **0**，未用。ASR 专名错误极多，笔记已按画面与公开资料校正，常见映射：

| ASR 常见误听 | 校正 |
| --- | --- |
| Balaji / Balaji Koch / Averil / Abishek / Evgeny | **Avijit Ghosh** |
| e-val e-val / Valley lab | **EvalEval**（联盟 / 实验室） |
| Manes | **Manus** |
| Meter | **METR** |
| Piero / Pierre Andre / Neta / Arvin | **Pierre Andrews** / **Meta** / **Arvind** |
| Open QA / Venice；open clock / claws / open flow / open code | 消费级 / 社区 agent 工具链（**Operator**、自动提 PR 的 coding agent 等）；**专名以屏幕为准** |
| Swiss We Bench / SwissAI | **SWE-bench** 及相关长时程后续；**以屏幕为准** |
| wipe code | **vibe-code** |
| Tau Square | **τ-bench / Tau-bench**（口播「Tau Square」或指变体；以屏幕为准） |

术语、数字与幻灯片文字 **以课堂画面为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 workshop（约 108 分钟）。不含播放列表第 2–7 集。描述列出的 J.J. Allaire **无独立讲段**。

**画面说明**：源视频最高约 **1280×720（AV1）**。入包截图均为完整 **16:9** 帧经 Lanczos **放大到 1920×1080**（**未左右裁切、未裁白边**）。左侧常有讲者摄像头小窗与「Agentic Workshop」衬字，右侧为主投影片——这是直播画面布局，不是裁切错误。

---

## 目录

1. [开场：为什么 agentic evals 值得单独开一场 workshop](#1-开场为什么-agentic-evals-值得单独开一场-workshop)
2. [Avijit：评测报告的「小字」与图表危机](#2-avijit评测报告的小字与图表危机)
3. [社会影响评测：第一方变少、第三方变多](#3-社会影响评测第一方变少第三方变多)
4. [Every Eval Ever：统一 schema 与 Eval Cards](#4-every-eval-ever统一-schema-与-eval-cards)
5. [为何 agent 不能只看 raw score](#5-为何-agent-不能只看-raw-score)
6. [Agentic evals 仍缺什么；政策含义](#6-agentic-evals-仍缺什么政策含义)
7. [Arvind：能力–可靠性鸿沟](#7-arvind能力可靠性鸿沟)
8. [可靠性四维与关键发现](#8-可靠性四维与关键发现)
9. [一致性细节、校准与建议](#9-一致性细节校准与建议)
10. [Pierre：静态评测幻觉与酒会任务](#10-pierre静态评测幻觉与酒会任务)
11. [ARE：Apps / Universes / Scenarios](#11-areapps--universes--scenarios)
12. [GAIA 2：五种能力、噪声与验证](#12-gaia-2五种能力噪声与验证)
13. [Mahesh：先评再训；如何不要评测](#13-mahesh先评再训如何不要评测)
14. [可验证性 Level 0 / Level 1 与环境格式](#14-可验证性-level-0--level-1-与环境格式)
15. [评什么、量什么；sim-to-real](#15-评什么量什么sim-to-real)
16. [Nathan：2026 年的 eval 痛点](#16-nathan2026-年的-eval-痛点)
17. [Community Eval：把基准做成「活的」](#17-community-eval把基准做成活的)
18. [圆桌：未知未知、开放与防刷榜、多智能体](#18-圆桌未知未知开放与防刷榜多智能体)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)

---

## 1. 开场：为什么 agentic evals 值得单独开一场 workshop

![开场：Hugging Face Agentic Evaluations Workshop](slides/01_welcome.webp)

主持 **Ben Burtenshaw**（Hugging Face Community Education）开场：这是 HF **第一次**以 workshop 形式做「课程装不下、社区也尚未完全想清楚」的硬话题。今天焦点是 **agentic evaluations**——文本任务上的 LLM 评测已有一套相对成熟的做法（仍有局限），但当 agents 开始做 **长时程、多步、会动手** 的任务时，**随时间评测**变得格外难。

嘉宾阵容覆盖工业、研究、政策与开源：先请 Avijit 引入问题，再 Arvind 谈可靠性科学，Pierre 讲 **GAIA 2**，Mahesh 讲环境与实务，Nathan 讲 Hub 上的社区评测，最后圆桌。

---

## 2. Avijit：评测报告的「小字」与图表危机

![Avijit 标题页：Evaluation Reporting in the Age of Agentic AI](slides/02_avijit_title.webp)

**Dr. Avijit Ghosh**（Technical AI Policy Researcher @ Hugging Face；画面署名清晰；ASR 误作 Balaji）开场：**Evaluation Reporting in the Age of Agentic AI**。他共同领导 **EvalEval** 联盟（口播「400+ researchers」）——大量工作围绕 **评测文档化 / documentation**。

![Agent 景观拼贴：Computer use / Manus / Gemini Agent Mode](slides/03_agent_landscape.webp)

背景：模型已从「生成文本」走到会 **plan / decide / act** 的 agentic 系统——OpenAI / Claude 的 **computer use**、Gemini **Agent Mode**、**Manus**（「The general AI agent」）等。但在深挖 agentic evals 之前，他先讲 **一般 eval 报告**里诚实与透明仍缺什么。

![It’s in the small print：GPT-5.2 system card 脚注](slides/04_small_print.webp)

**「答案藏在小字里」** 的例子（屏幕：OpenAI **GPT-5.2** system card 一类表格）：对外亮出很高的 **SWE-bench** 分数，但脚注写明 **省略了 40/237 道题**（基础设施跑不起来）。若只扫表就走，会得到错误印象。类似问题：

- **Llama 4** 发布后被指对不同基准用了 **不同版本** 的模型——**benchmark mixing**。
- 社区 **chart crisis**：柱状图视觉高度与数字不成比例（口播举例 **69.1** 与 **30.8** 画得几乎一样高）；常不报 **error bars**。

![Chart crisis / 误导性可视化示例](slides/05_chart_crisis.webp)

这些还只是 **capability evals**。一到 **社会影响（social impact）evals**，情况更糟。

---

## 3. 社会影响评测：第一方变少、第三方变多

![What we (don’t) measure：第一方社会影响报告热力图](slides/06_social_impact_heatmap.webp)

EvalEval 论文 ***Who Evaluates AI's Social Impacts: Mapping Coverage and Gaps in First- and Third-Party Evaluations***：梳理 **171** 份模型发布文档里的社会影响报告（偏见与伤害、敏感内容、性能差距、环境成本、隐私与数据、财务成本、审核劳动等）。

关键观察（口播 + 热力图趋势）：

- **模型开发方随时间变得更不透明**。口播：**不到 15%** 仍提及劳动与环境影响；**2022** 前后许多机构还会报「几乎所有事」。
- **Google、Meta** 等在 2022–2023 报得更多，之后社会影响类第一方报告明显收缩。
- 访谈原因：文档 / 社会影响团队被拆散或改派；政治与法律环境变化使公司更偏 **能力报告**、少做 **风险测量**。

![第三方评测上升](slides/07_third_party_rise.webp)

**好消息**：**第三方**（口播点到 **METR**、**Apollo Research** 等）评测在 **质量与数量** 上都在上升——更凸显 **独立第三方评测** 对整体 AI 安全的重要性。

问题随之变成：这些结果散落在 **排行榜、报告、博客** 等不同格式里——如何在一个地方看清？

---

## 4. Every Eval Ever：统一 schema 与 Eval Cards

![Every Eval Ever schema 示意](slides/08_every_eval_schema.webp)

为此推出 **Every Eval Ever**（口播：上个月与多家组织共同上线）：

1. **统一开放数据格式 / schema**  
2. **公开数据集**：尽量收录 Hugging Face 上可见的第一方与第三方评测结果  

Schema 要求报告：来源溯源、模型规格（含 **量化、版本**）、所用 **evaluation library** 等；既支持 **聚合分数**，也支持 **逐条（instance-level）** 结果。愿景是做成 **Eval Cards**：选一个模型（口播举例「Qwen 72B」一类），按类别浏览所有第一方/第三方 eval，并尽量 **固定混淆变量** 再比分——降低「刷榜式」误读。

基础设施与文档化，是后面各场讲「agent 更复杂」时的底座。

---

## 5. 为何 agent 不能只看 raw score

![Agent A vs Agent B：同分完全不同故事](slides/09_beyond_raw_scores.webp)

进入 **agentic evals**：同一「PASS」可以是完全不同故事。屏幕对比：

| | **Agent A** | **Agent B** |
| --- | --- | --- |
| 结果 | ✓ PASS | ✓ PASS |
| 步数 | **3**（干净完成） | **18**（多次重试） |
| 成本 | **$0.04** / task | **$0.41** / task（约 **10×**） |
| 墙钟 | **12 s** | **4 min** |
| 错误 | **0** | **2** 次环境崩溃 |

页脚金句：**The score just says "pass." Nothing else.**

![基准互不兼容：τ-bench / WebArena / Terminal Bench](slides/10_incompatible_benchmarks.webp)

现状：**agentic benchmarks 彼此不兼容**——τ-bench 偏用户对话、WebArena 偏网页、Terminal Bench 偏终端，很难做跨环境泛化结论。Agentic evals 还应捕获 **动作序列**：思维链、工具调用、上下文、用户输入、环境噪声等。**人机交互**整体被低估——人类可在工作流不同层介入，其噪声影响很少被系统测量。

Avijit 提及自己参与的立场：**agentic systems should be general**——应建设支持 **可适应 / 通用 agents** 的协议、评测框架与开发实践（通用 agents 是方向，评测框架也应同构）。IBM 团队后续工作（ASR「exgenic」；**专名以屏幕/论文为准**）讨论 **harness-agnostic** 的评测设计。

---

## 6. Agentic evals 仍缺什么；政策含义

![What's Still Missing Across All Evals](slides/11_whats_still_missing.webp)

屏幕归纳的缺口（与口播一致）：

1. **无 session-level 报告**：同分两次 run 可以故事完全不同；需要 stop reason、错误归因、墙钟等。  
2. **Agent 身份是黑洞**：结果常只标 **模型名**；模型 ≠ agent。还应有 sub-agent 列表、**MCP** servers、memory 配置等。  
3. **Benchmark-specific protocols** 阻碍 generalist agents（Claude Code / 通用编排很难「原生」跑进过窄协议）。  
4. **鲁棒性测量未标准化**：seed、prompt 扰动、pass@k 等。  
5. **成本报告不一致或缺失**（口播：少数如 HAL 等会报；多数不报；token / 分侧成本更少）。  
6. **尚无真正的「Level 5」跨模型×跨环境×跨 agent×跨协议且 agent-agnostic 的评测**（口号式目标；细节以屏幕为准）。

Every Eval Ever 方向上的 **agentic 扩展字段**：系统组成（模型角色、sub-agents、MCP）、session 语义、interaction accounting、可复现的 eval conditions。

![Avijit 收尾：开放评测与政策含义](slides/12_avijit_takeaways.webp)

**政策含义**：治理需要 **session 数据** 才能审计；需要 **白盒系统记录** 才能问责（数据收集者 / 训练者 / 系统设计者 / 准入方 / 终端用户——agent 把责任链再放大几个数量级）。共享 schema 利于独立复现；**刷榜**会削弱安全监管。

**行动呼吁**：开放建设 evals；兼容的开放报告框架；停止只追单项分数；可扩展的 oversight（不能放任海量无人监控的 agents）；政策应越过纯能力，纳入人与社会影响。

**Q&A（Ben）**：安全问题有多少来自底层 LLM、多少来自 harness？Avijit：把 agent 当 **白盒系统**——既看 LLM 失败模式，也看工具是否被正确调用、CoT 是否自洽等；倾向 **报告尽量全** 以便复现。关于 harness 无关评测：指向前述 IBM 后续工作与「agents should be general」一文。

---

## 7. Arvind：能力–可靠性鸿沟

![Arvind 开场 / 标题相关画面](slides/13_arvind_title.webp)

**Arvind Narayanan**（Princeton）：**Towards a science of AI agent reliability**。感谢 Avijit 铺垫；本队工作把 **reliability** 当作与 **capability** **正交** 的维度——此前几乎没人严肃定义、分解并纵向测量可靠性是否在改善。致谢一作 **Stefan Rabanser**（及部分幻灯片）。

![能力–可靠性悖论：Rabbit R1 等失败案例](slides/14_capability_reliability_gap.webp)

**悖论**：agents 在能力基准上「横扫」，若信炒作，企业应大规模用 agent 换人——但 **GDP 等宏观指标尚无明显冲击**。一种解释是「还要时间」；他们押另一种：**能力基准只量了有用性的一部分**，agents 还远不够可靠，无法成为几乎任何人类工种的即插即用替代——即 **capability–reliability gap**。

消费级反例：**Rabbit R1**（口播约两年前）能语音下单，却送错地址、乱选小费——能力炫技，可靠性不足则产品死亡。Alexa/Siri 放错歌 10% 只是烦；agent **刷信用卡下错单 10%** 则直接不可上线。企业侧亦有 **Operator** 错购、coding agent **删生产库** 等故事；政府机构也不能免疫。

对比航空 / 核电：**会飞**从上世纪就演示过；到「万亿英里级」可靠性花了近百年。AI agents 用于高风险场景，路还很长。

![安全关键行业的可靠性实践对照](slides/15_reliability_dimensions.webp)

从航空、汽车、核电、工业等域抽象出可靠性关切，再适配到 AI agents。

---

## 8. 可靠性四维与关键发现

口播给出的 **四个维度**（后续可再细分为更多子维；wiki/论文侧有更细的 **12** 子维说法，本场口播主打四维）：

1. **Consistency（一致性）**：70% 准确率，究竟是「70% 任务稳定会、30% 稳定不会」，还是「任意任务上随机 70% 成功」？  
2. **Robustness（鲁棒性）**：轻微改 prompt / 环境会怎样？  
3. **Predictability（可预测性）**：能否从 trace 回看并判断任务是否做对？  
4. **Severity（失败严重度）**：一旦失败，代价高还是低？

![Consistency：同一任务跑 K 次](slides/16_consistency.webp)

一致性操作化：同一任务跑 **K** 次——每次是否同样过/不过？成本与时间是否稳定？动作类型与顺序是否相似？

![关键发现：能力陡升、可靠性缓升](slides/17_composite_finding.webp)

**关键发现**：看了约 **14** 个前沿模型与若干 agentic scaffolds（细节见论文）。过去约 **18** 个月，各基准 **accuracy** 上升很快，但按四维合成的 **reliability** 只 **缓慢** 上升。基准主要是 **GAIA** 与 **τ-bench airline**（并在扩展）。若有人以为能力指数增长会自动带来可靠性，这是一盆冷水：**能力 ≠ 有用性**。

补充洞见（口播）：

- **增强（augmentation）vs 自动化（automation）** 是可靠性决策：编码助手有人在环，错了还可接受；客服全自动则错误代价完全不同。  
- **不要假设「模型更聪明可靠性就会好」**——或许会，但也应准备「必须专门优化可靠性」。计划推出公开的 **reliability index** 追踪指标。  
- 在 GAIA traces 上还观察到：许多题其实 **含糊**，模型有时「蒙对」——与后文 Pierre 的 ambiguity 设定呼应。

---

## 9. 一致性细节、校准与建议

![给部署方与研究者的建议](slides/18_recommendations.webp)

**建议（屏幕）**：

- **部署方**：区分 automation / augmentation；用可靠性做 **发布决策**，不要只看能力分。  
- **研究者 / 开发者**：让可靠性测量成为常态；**显式**优化可靠性，而不是指望 scaling 顺带解决。

**Q&A**：开源任务、多路径到达终点时如何量一致性？Arvind：代码可复现；但提醒——**并非所有任务都该追求「每次一样」**（写诗若每篇相同反而是失败）。指标是否「好」，取决于任务。

---

## 10. Pierre：静态评测幻觉与酒会任务

![The Static Eval Illusion：Frozen vs Living World](slides/19_pierre_title.webp)

**Pierre Andrews**（Meta research engineer）：介绍与原 GAIA 团队等共同开发的 **GAIA 2**。核心痛点：真实消费级 agent 活在 **不断变化的世界**（新邮件、新闻、互联网）。旧 LLM eval：输入→输出对错；许多 coding sandbox：**无外部世界输入**。需要能表达「世界在动」的评测。

![酒会组织任务示意](slides/20_wine_tasting_task.webp)

例子：组织与同事的 **wine tasting**——发邮件、等回复、预订、并根据环境事件调整。相关动态评测还有：Arvind 提到的 **τ-bench** 用户模拟、**Vending Bench** 改价格/需求等；他们聚焦 **multi-app simulation**（像手机上多 App：邮件、即时通讯、本地文件系统等相互影响）。

---

## 11. ARE：Apps / Universes / Scenarios

![ARE 概念层](slides/21_are_concepts.webp)

**GAIA 2** 建在 Meta **Agents Research Environments（ARE）** 之上——通用仿真平台，不绑死 GAIA 2，可贡献新任务。

四大概念：

1. **Apps**：保有世界状态，暴露工具 / API；agent、环境、用户都可通过 **API / Python / MCP / CLI** 交互。  
2. **Universes**：一组 App 的 **初始状态**（历史邮件、日历、与其他 persona 的对话等）。  
3. **Scenarios（任务）**：不是单行 prompt，而是 **任务 + 事件序列**（用户 / agent / 环境均可注入事件）。  
4. **仿真动机**：可复现、可观测、可测鲁棒性；可安全做破坏性动作（删光邮件等）；不依赖外网带宽与付费 API——**便宜、可扩展**。

![GAIA2: Built on ARE — 1K / 10 / 11](slides/22_gaia2_on_are.webp)

发布规模（口播 + 屏幕）：约 **1000** scenarios、**10** universes、约 **11** apps。Universe 从 persona 库分层用 LLM（屏幕写 **Llama 3.1 70B**）生成一周生活数据；人类标注员再在其上写任务与事件。时间连续流逝：事件可因 agent 动作发生，也可 **与 agent 无关** 地发生。

---

## 12. GAIA 2：五种能力、噪声与验证

![Adaptability 能力示例流程图](slides/23_five_capabilities.webp)

五种能力（口播）：

1. **Execution**：单轮内多工具写操作（取消会议、回邮件等）。  
2. **Search**：在 universe 内跨 App 语义检索（非开放网页）；例：忘了 Netflix 密码但记得分享给父母——要先搞清父母是谁再在通讯记录里找。  
3. **Adaptability**：多轮；环境在 agent 行动后「搅局」（对方取消会议等），agent 必须级联修正（屏幕示例：约 **160** scenarios；14 个环境事件导致冲突重排）。  
4. **Time**：事件按时间触发（等机票降价）；评测可 **快进仿真时间**，避免真等三周。  
5. **Ambiguity**：必须向用户追问才能安全完成，否则易做错。

**压力测试 / 噪声**：工具失败、**改 API 签名**（防过拟合特定工具名）、与任务无关的环境噪声。另有 **agent-to-agent**：主 agent 不能直接调工具，只能自然语言指挥精通工具的 sub-agent。

![GAIA v1 vs GAIA2 对照表](slides/24_gaia_vs_gaia2.webp)

相对 GAIA v1：不止网页浏览；世界 **动态**；需要 **写操作**；验证到 **action 级**。规模从「&lt;500 题」量级到约 **1000 scenarios**（表中数字以屏幕为准）。

**验证**：少依赖昂贵、不稳的纯 rubric LLM judge；对期望写操作建 **oracle DAG**，用 **hard checks**（ID、时间戳等可用代码相等）+ **soft checks**（邮件正文等用 LLM）。动作级奖励也便于 **RL**。

关键发现（口播：表已略旧）：Search / Execution 已较好；**Time 极差（顶模也接近 0%）**；Adaptability / Ambiguity 也不强。新模型很快改变数字，需用 ARE 加难；judge 也要适配新模型输出风格。开源：ARE 可写新 scenario / 新 app；GAIA 2 人工标注可直接用；**ICLR** 论文在路上。

**Q&A（Ben，偏 RL 环境视角）**：如何防 agent **hack** GAIA？Pierre：可提高失败率、改工具签名而 **任务不变**，观察是否过拟合。

---

## 13. Mahesh：先评再训；如何不要评测

![Mahesh 大纲](slides/25_mahesh_outline.webp)

**Mahesh Sathiamoorthy**（Bespoke Labs 联合创始人兼 CEO；做过社区 **OpenThoughts** 推理数据）：实务向——很多企业没有 **eval-first** 心态。隐喻：驯龙要先 **观察理解** 再训练；对 agents 亦然——先定义评测与指标，再改 harness / 模型。

大纲：1) How not to evaluate 2) Why agent evals are hard 3) Setting up（environments）4) How and what to evaluate。

![How not to evaluate](slides/26_how_not_to_evaluate.webp)

**不要这样评**：

- 只盯最终输出，改动后不知道坏在哪（缺回归 / 单元测试思维）。  
- 一上来就抠 planner / 某次 function call 是否「正确」——最终要做，但不是起点。  
- **上线生产再评测**——经典反模式。

**为何难**：随机性（两次 run 故事不同）；多步；与真实世界/工具交互导致难复现；真实交互贵且危险（删数据、给用户发错消息）。

---

## 14. 可验证性 Level 0 / Level 1 与环境格式

![Level 0: Verifiable](slides/27_level0_verifiable.webp)

**Level 0 — 可验证**：单测是否过？数学最终值是否对？Gotchas：单测是否等权？agent 是否 **改测试而不是修 bug**（**reward hacking**）？

![Level 1: Rubrics / LLM-as-judge](slides/28_level1_rubrics.webp)

**Level 1 — 输出难自动验证**（深度搜索写成长文）：用 **多条二元量规** + **LLM-as-judge**，加权汇总成分数——形成「改 harness / 换模型 → 看分数是否上升」的闭环。

![Environment formats：Harbor vs OpenEnv](slides/29_environment_formats.webp)

**环境 = 沙箱**（依赖、世界状态、工具、数据）。常见格式：**Harbor**（`instruction.md`、`task.toml`、Dockerfile、tests…）与 **OpenEnv**（`models.py`、`client.py`、`openenv.yaml`、FastAPI server…）。环境 + 任务定义 + grader 构成可重复评测单元。

设计选择：单环境或多环境（例如法律域多 sandbox）；任务分布；grader 类型；是否与训练共用同一环境定义等（细节以口播/屏幕为准）。

---

## 15. 评什么、量什么；sim-to-real

![Metrics：效率与成本](slides/30_metrics.webp)

除对错外，还应看 **效率**：步数、token、延迟、**美元成本**等——与 Avijit 的 Agent A/B 对照同一精神。

![Mahesh takeaways](slides/31_takeaways_mahesh.webp)

收束：先 **observe / evaluate**，再 train / build。Bespoke 日常既做研究也 **ship RL environments**。

**Q&A**：如何把真实 Slack/GitHub 工作流变成 Hub 上的训练/评测环境？Mahesh：核心是 **sim-to-real gap**——要隔离 sandbox，又尽量像真。实务上常对 Slack 等 **vibe-code** 出够用的仿真，再塞进相关状态；真实感与可复现之间持续拉锯。

---

## 16. Nathan：2026 年的 eval 痛点

![Evals in 2026](slides/32_nathan_evals2026.webp)

**Nathan Habib**（HF 工程师；**LightEval**、**Open LLM Leaderboard**、新近 **Community Eval** 维护者）：主题是用 Community Eval **定义活的（living）benchmarks**——从维护 Open LLM Leaderboard 的经验，到如何让社区参与、让基准随时间可维护。

![Score fragmentation](slides/33_score_fragmentation.webp)

**2026 痛点**（与 Avijit 开场呼应）：

1. **分数碎片化**：不同来源对「同一」模型报不同分；新发布页的表往往对不上旧结果。  
2. **维护负担**：手改排行榜痛苦；为单个基准维护定制评测框架也痛苦。  
3. **缺乏单一真相源**：少数实验室想当「无偏评测中心」仍不够——需要更多 **社区参与**（「truth in numbers」）。  
4. **基准分散**在各处，难发现、难复用。

脚手架 / prompt / harness 一变，分数就变——这是 **scar / score fragmentation** 的根源之一。

---

## 17. Community Eval：把基准做成「活的」

![Evaluation Framework：标准格式降维护](slides/34_eval_framework.webp)

思路：用标准 **evaluation framework**（演示侧重点名 **Inspect AI**，也可换其他）把基准与评测逻辑解耦——降维护、便于工具链、让基准更易被别人跑。

![Community Eval 流程示意](slides/35_community_eval_flow.webp)

流程直觉：数据集在 Hub 上声明为 benchmark → 有人在 **模型 repo** 上开 PR 提交结果（温度、错误、配置等日志）→ 自动聚合。

![Leaderboard 住在数据集页](slides/36_leaderboard.webp)

**Leaderboard 住在数据集页**：从模型仓库自动聚合结果，无需手改；接近实时展示最新结果。社区可补测你没跑到的模型，暴露盲区。

**Q&A**：我想发自己领域/语言的结果？把数据集标成 benchmark，模型侧 PR 结果，分享数据集页即可；他人可续跑。

---

## 18. 圆桌：未知未知、开放与防刷榜、多智能体

![圆桌多人画面](slides/37_panel.webp)

![圆桌另一机位](slides/38_panel_wide.webp)

Ben 请每人一句 takeaway，再追问聊天区问题。

**Avijit**：我们仍 **不知道自己不知道什么**。一年前以为 agent≈工具调用、无需更多脚手架；如今人机行为与「谁愿意把整机/聊天记录交给 agent」本身就在改错误版图。安全 eval（提示注入、权限）与 **多 actor**（不止一用户一 agent；Telegram 里丢进的 coding agent 等）会显著改变评测。

**Pierre**：同意要评更高层行为与安全；当前多是单用户单 agent，而真实是多 actor——对齐对象是谁？GAIA 2 有环境事件，但仍不够。

**Mahesh**：ARE/GAIA 2 展示了复杂环境的前沿；如何 **民主化** 到企业场景、让各行各业安全自评？表面刚刮开。

**Nathan**：**Long-horizon** 是下一挑战；近周已有更多相关基准冒头（口播「SwissAI / SWE-bench 后续」——长时维护代码库一类；**专名以屏幕为准**）。

**开放评测 vs 防刷榜（问 Avijit）**：披露是关键。民间直觉「公开就会更快饱和」**并未被充分验证**；EvalEval 有一篇 **benchmark saturation** 论文（口播：在投 **ICML**）——初步发现公开/私有与饱和速度 **无强相关**；但不公开会阻止他人验证。即使有人刷分，可复现披露也能被检查。**Mahesh 补刀**：封闭模型即使跑在开放 eval 上，外界也难确认「是不是同一个模型」。

**开放 vs 商业环境产业（问 Mahesh）**：类似模型的开闭张力；开源社区仍能做出 **OpenThoughts / OpenThoughts-Agent** 等。对许多企业，关键是 **方法论与工具** 能否让他们为内部用例自建环境；环境通常按模型能力校准——强模配复杂环境，开源弱模可用稍简环境做研究。

**多智能体（问 Pierre）**：GAIA 2 已有 agent-to-agent（每 App 一个专家 sub-agent）。但真实「多个完整 agent + 多人同聊」（口播 open flow / claws 一类）要仿真 **完整独立记忆与工具权限**——ARE 理论上能做，尚未深试；参数空间（编排、judge、各 agent 模型）会爆炸，文档化压力巨大。

**Community Eval 一年后愿景（问 Nathan）**：不是独裁标准，而是打开数据层——像今天人人微调并上传模型一样，人人跑基准、改数据、在别人结果上叠加；让评测在 Hub 上 **活着生长**。

Ben 致谢结束。

---

## 19. 工程经验

1. **分数只是摘要，不是故事**：Agent 评测至少要同时看 **步数、成本、墙钟、错误/重试、session trace**；否则 PASS 会掩盖 10× 成本与崩溃。  
2. **报告模型名 ≠ 报告 agent**：提交结果时应带上 **scaffold / harness、MCP、memory、sub-agents、种子与解码配置**——否则跨论文不可比。  
3. **能力榜涨了 ≠ 可无人值守部署**：单独建 **可靠性** 指标（一致性、鲁棒性、可预测性、失败严重度）；发布决策区分 **增强 vs 自动化**。  
4. **动态世界用仿真，不要用生产当测试床**：多 App、可注入事件、可快进时间、可安全做破坏动作；硬验证（DAG / 相等性）优先，LLM judge 只补软字段。  
5. **Eval-first**：先定义任务、环境、grader（单测或量规），再改模型或 harness；警惕「改测试骗过」的 reward hacking。  
6. **标准格式降低排行榜维护**：基准与 runner 解耦；结果以 PR 形式回到模型卡，排行榜自动聚合——社区补测比中心实验室单打更可持续。  
7. **开放与防刷靠披露，不靠神秘**：公开数据 + 可复现配置，让刷榜可被审计；封闭权重仍是验证死角。  
8. **人机与多 actor 是下一缺口**：提示注入、权限、多人多 agent 同场，会让错误分布与今日单用户基准显著不同。

---

## 20. 数字核对与口播勘误

| 主题 | 口播 / ASR | 以何为准 |
| --- | --- | --- |
| 讲者姓名 | Balaji Koch / Averil / Abishek / Evgeny | 画面与描述：**Avijit Ghosh** |
| EvalEval | e-val e-val / Valley lab | **EvalEval** |
| 省略题数 | SWE 相关 **40/237** | 与 GPT-5.2 脚注画面一致 |
| 社会影响研究 | **171** 份发布文档；**&lt;15%** 提劳动/环境 | 口播数字；热力图细节以屏幕表为准 |
| 可靠性实验 | **~14** 模型；**~18** 个月；GAIA + τ-bench airline | 口播；图表斜率以屏幕为准 |
| GAIA 2 规模 | **~1000** scenarios / **10** universes / **~11** apps | 口播与 ARE 幻灯片 |
| Adaptability 示例 | **160** scenarios；**14** events | 屏幕徽章 |
| Time 能力分数 | 「顶模也约 **0%**」 | 口播；表「略旧」 |
| Agent A/B 成本 | **$0.04** vs **$0.41**；12s vs 4min；3 vs 18 steps | 屏幕 |
| Manus | Manes | 屏幕 **manus** |
| METR | Meter | **METR** |
| vibe-code | wipe code | 语境校正 |
| J.J. Allaire | 描述列出 | **本场无独立演讲** |
| OpenClaw / claws / open flow | 多种 ASR | 社区自动 agent / 提 PR 工具链；**专名以屏幕为准** |
| IBM 后续论文名 | exgenic | **以屏幕/论文为准** |
| 长时程代码基准 | SwissAI / Swiss We Bench | **SWE-bench** 谱系；**以屏幕为准** |
| 视频分辨率 | 源 **1280×720** | 笔记图为放大后的 **1920×1080** 完整帧 |

---

## 21. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=UxMZfbWI3LY |
| 播放列表 Post-training Agents | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| Avijit 谈本场 | https://evijit.io/news/ |
| Meta ARE / GAIA 2 用户指南 | https://facebookresearch.github.io/meta-agents-research-environments/ |
| Hugging Face（Every Eval Ever / Community Eval / LightEval 入口以站内搜索为准） | https://huggingface.co/ |
| Bespoke Labs / OpenThoughts | 以讲者机构与 Hub 数据集页为准 |
| Inspect AI | 以 UK AISI / Inspect 文档为准（Nathan 演示用） |

---

*整理说明：口播依据 YouTube 英文自动字幕；幻灯片文字与专名以 16:9 完整帧截图为准。*
