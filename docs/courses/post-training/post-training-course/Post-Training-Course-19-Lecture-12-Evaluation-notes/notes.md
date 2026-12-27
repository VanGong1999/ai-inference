# How Evaluation Has Evolved with Frontier Model Progress｜Post-Training Course, Lecture 12 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（**评测如何随模型形态换代**、**few-shot → zero-shot → CoT → agentic sandbox** 的评测史、**pass@k 无偏估计**、**格式脆弱性与标签错误**、**harness / 推理引擎 / 超时对分数的主导作用**、以及 **方差、污染、reward hacking、实验室内部用法**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **How Evaluation Has Evolved with Frontier Model Progress \| Post-Training Course, Lecture 12** |
| 视频 | https://www.youtube.com/watch?v=dFafQmClYq4 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 19**） |
| 时长 | **约 32:11**（yt-dlp `duration` **1931 s**） |
| 上传日期 | **2026-08-05**（YouTube `upload_date` **20260805**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/41*） |
| 对应书章 | **Chapter 16**（Evaluation）+ **Appendix C**（evaluation variance）；本集也承接 Lecture 11 的 harness / tool-use |
| 官方投影片 | HTML：[lec12-chap16-evals](https://rlhfbook.com/teach/course/lec12-chap16-evals/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec12-chap16-evals/slides.pdf)（**41** 页） · 书章：[c/16-evaluation](https://rlhfbook.com/c/16-evaluation) |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium · Interconnects *post-benchmark era* · Florian Brand / NeurIPS 延伸讲见文末 |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro: frontier evaluation is harder than ever |
| 03:39 | Part 1: The eras of post-training evaluation |
| 17:36 | Part 2: An intro to agentic evals |
| 21:19 | Part 3: Can you trust the number? |
| 30:41 | Takeaways & conclusion |

说明：yt-dlp `chapters` JSON 起止秒数与描述一致（0 / 219 / 1056 / 1279 / 1841）；口播过渡可能前后差几秒，**以视频描述时间为准**。

**字幕说明**：本集优先依据 **YouTube 英文自动字幕 / ASR**（WebFetch 公开页转写纯文本 + yt-dlp `video.en.vtt`）。TubeAlfred 额度 **0**，未用其 transcript API。ASR 常把专名糊掉：**o1/o3** → *01/03*、**Olmo** → *Alma*、**Tülu** → *two little / Tulu*、**Qwen** → *Quen*、**GPT-5.3-Codex** ↔ 口播 *Codex 5.3*、**pass@k**、**AIME**、**GPQA**、**SWE-bench**、**vLLM**、**NuminaMath / MetaMath** 等。术语、公式、页码与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/lec12-chap16-evals/) / 书章为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Lecture 12**（Chapter 16 + Appendix C 要点）。不含 Lecture 11 的 tool-use / MCP 全文推导，但会回指 harness；不含下一讲 model character。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/41**。PDF 元数据创建时间约 **2026-12-08 09:34 CST（Asia/Shanghai）**，晚于 2026-08 上传——可能已含后续修订（例如 Opus 4.6 / GPT-5.3-Codex 的 Feb 2026 例子）。口播中 Nathan 会指向 Interconnects 文章与 METR / Epoch / Artificial Analysis 图；那些外部图已嵌在投影片里，演示帧未另截视频。

---

## 目录

1. [开场：评测史是一门「如何测进步」的课](#1-开场评测史是一门如何测进步的课)
2. [前沿评测比以往更难；任务还在变长](#2-前沿评测比以往更难任务还在变长)
3. [本集计划](#3-本集计划)
4. [Part 1：基准反映其时代的训练目标](#4-part-1基准反映其时代的训练目标)
5. [Base model 时代：few-shot prompting](#5-base-model-时代few-shot-prompting)
6. [打分：log-likelihood vs. exact match；pass@k](#6-打分log-likelihood-vs-exact-matchpassk)
7. [早期管线很简单；CoT 打开更难的题](#7-早期管线很简单cot-打开更难的题)
8. [Chat 时代：zero-shot instruction following](#8-chat-时代zero-shot-instruction-following)
9. [Zero-shot 并不是一夜之间成为默认](#9-zero-shot-并不是一夜之间成为默认)
10. [用 prompt 与采样设置「鼓励推理」](#10-用-prompt-与采样设置鼓励推理)
11. [格式一脆，分数就塌](#11-格式一脆分数就塌)
12. [Reasoning & tools：换更硬的基准](#12-reasoning--tools换更硬的基准)
13. [今天：真实工作评测；每代都以饱和收场](#13-今天真实工作评测每代都以饱和收场)
14. [Part 2：Agentic eval——模型只是其中一盒](#14-part-2agentic-eval模型只是其中一盒)
15. [Harness 决定上限；无数小旋钮](#15-harness-决定上限无数小旋钮)
16. [Part 3：你能信这个数字吗？方差与控噪](#16-part-3你能信这个数字吗方差与控噪)
17. [实验室互比不可靠；Pareto 与内部用途](#17-实验室互比不可靠pareto-与内部用途)
18. [污染、reward hacking 与评测工具](#18-污染reward-hacking-与评测工具)
19. [Takeaways 与延伸](#19-takeaways-与延伸)
20. [工程经验](#20-工程经验)
21. [数字核对与口播勘误](#21-数字核对与口播勘误)
22. [本场关键链接速查](#22-本场关键链接速查)

---

## 1. 开场：评测史是一门「如何测进步」的课

![Lecture 12 标题页](slides/01_title.webp)

Nathan 开场：本讲带你走一趟 **语言模型评测的近代史**——从 **ChatGPT / 后训练之前**、人们还在对 **base model**「诱发行为」，到今天需要 **巨大基础设施**、一次前沿评测套件发布前可能花掉 **数十万美元** 的 **复杂 agents**。他称这是书里 **最喜欢的章节之一**：短、有故事、讲清「进步到底怎么被量出来」。

![核心论点：如何衡量进步会随时间改变](slides/02_measure_progress.webp)

**核心论点（屏幕）**：**How we measure progress changes over time.** 不同模型形态需要不同策略；模型越聪明，就要不断 **重塑 AI 的前沿测法**。评测处在 AI 进步与「弄清模型真相」的中心。

口播补充：从 **GPT-3 base** → **ChatGPT** → **o1 / o3**（ASR 写成 *01 / 03*）→ 今天的模型，每一种都有需要不同评测策略的行为特征。领域在集体 **重发明前沿**；**若无法测量「模型觉得难的地方」，就很难真正进步**。后训练研究者极擅长把评测数字做上去——但 **若没有评测，这套流程就转不动**。

---

## 2. 前沿评测比以往更难；任务还在变长

![Frontier evaluation is harder than it ever has been](slides/03_frontier_harder.webp)

屏幕例子：同一周发布的 **Opus 4.6** 与 **GPT-5.3-Codex**（**2026 年 2 月**），头条基准 **差值极小**，**完全无法决定该用谁**。真正拉开差距的是 **使用中的体验**：可用性、产品契合、长程 agentic 任务上的行为。口播：早期 Interconnects 主题是「别太信前沿实验室自报的评测（可 cherry-pick）」；到 agents 时他写了 **post-benchmark era**——基准已抓不住用户真正在意的 **信任、稳健、产品内表现**。

![METR Time Horizon：可完成任务时长约每 7 个月翻倍](slides/04_time_horizon.webp)

屏幕：**在 50% 成功率下，前沿模型能完成的任务时长大约每 7 个月翻一倍**（METR **Time Horizon 1.1**，Kwa et al., 2025；图 CC-BY）——从秒级问答到人类专家要 **数小时** 的任务。测量前沿意味着 **反复跑小时级专家任务**。口播：我们也在撞上 **「能测什么」的上限**；在还能测的地方，模型 **爬分往往快过你换靶子**——而 **造靶子** 正是评测研究者的工作。

---

## 3. 本集计划

![This lecture：三部分计划](slides/05_this_lecture.webp)

本课里的每一个训练决策——数据配比、超参、哪个 checkpoint 出货——都挂在 **基准数字** 上。今天讲：现代 benchmarking **怎么长成现在这样**。

**计划（屏幕）**：

1. **The eras**——每类模型如何被 prompt、打分、benchmark；
2. **Agentic evals**——今天分数外围的那一整套系统；
3. **Trusting the number**——方差、污染、gaming。

![Part 1 分隔页](slides/06_part1.webp)

---

## 4. Part 1：基准反映其时代的训练目标

![Benchmarks mirror the training goals of their era](slides/07_benchmarks_mirror.webp)

**理解评测的钥匙（屏幕）**：**流行基准是当时训练最佳实践的镜子。**

| 时代 | 大致年份 | 测什么 |
| --- | --- | --- |
| **Chat era** | 2022–23 | 基本知识与聊天风格 |
| **Multi-skill era** | 2023–24 | 后训练提升不止聊天：数学、代码、事实性、安全等 |
| **Reasoning & tools era** | 2024–26 | 硬数学、编程、推理；长 CoT |
| **Agents & real work** | 现在 | 产品与 harness 内的端到端知识工作任务 |

口播：ChatGPT 之前侧重知识与（随后出现的）chat style；ChatGPT 之后大家突然想「模型什么都会」——数学、代码、指令遵循；再进入 reasoning / tools，用长思维链硬啃难题；今天则是 **真实脑力劳动** 的端到端评测。

---

## 5. Base model 时代：few-shot prompting

![Base models：few-shot prompting](slides/08_few_shot.webp)

**Base model 吃不下「光秃秃或已格式化的单题」**——评测 prompt 里要塞 **3～8+** 个 in-context 范例，让模型 **续写同一模式**。经典：**5-shot MMLU**、**8-shot GSM8K**（Brown et al., 2020；Robinson et al., 2023）。

屏幕右侧是 MMLU 风格示例：先给直角三角形斜边、钠的化学符号等带 **Correct Answer: (A)** 的例子，再让模型对 Extreme Value Theorem 那题续写答案。口播把这比作 **「花哨的 autocomplete」**：你把模式铺到末尾，模型才「接得住」。

---

## 6. 打分：log-likelihood vs. exact match；pass@k

![Grading：log-likelihood vs. exact match](slides/09_grading.webp)

两种主流打分（屏幕）：

- **Log-likelihood scoring**：比较模型给各选项的概率（只比字母 `A`，或比完整答案串）。**无采样、全确定**。预训练评测的标准——那时模型未必能干净地「答出格式」。
- **Generation + exact match**：采样补全，再抽取答案。**更贴近真实用法**；约自 **2024** 起成为后训练标准。多样本可做 majority vote；**pass@k** 是常见工具。

口播 / 屏幕都强调：生成 + 抽取带来了 **答案抽取 / 格式 bug**；到 agentic 模型后，这类问题只会更复杂（Brown et al., 2020；Olmo et al., 2025）。

![The math behind pass@k](slides/10_pass_at_k.webp)

**pass@k** = 至少有一个样本解出该题的概率。

屏幕公式（Codex 论文无偏估计）：

\[
\text{pass@}k = \mathbb{E}_{\text{problems}}\left[1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}\right]
\]

要点：

- **朴素做法**——正好生成 k 个、看有没有过——每题像高方差抛硬币；把小样本成功率塞进 \(1-(1-\hat p)^k\) **有偏**。
- **修正**（Chen et al., 2021）：采样 **\(n \ge k\)**，数通过数 **c**，再对题目平均无偏估计。\(\binom{n-c}{k}/\binom{n}{k}\) 是无放回抽 k 个全失败的概率。
- 论文常用 **\(n=200\)** 估 **\(k \le 100\)**；**n 越大、同 k 估计越稳**。
- **旋钮会打架**：更高 temperature 可能伤 **pass@1**、帮 **pass@100**——所以报道的「pass@1」依赖 **n 与采样设置**，不只是模型。

---

## 7. 早期管线很简单；CoT 打开更难的题

![The early pipeline was simple](slides/11_early_pipeline.webp)

早期：**Prompt in → completion out → grade**。几乎所有坑都在 **prompt 怎么写**（Slide credit: Florian Brand）。

![Chain of thought](slides/12_cot.webp)

**Chain-of-thought（CoT）**：few-shot 里展示中间步骤，让模型先推理再作答。在人们还在 **prompt base model**、现代后训练尚未普及时，CoT 就让数学 / 推理分 **猛跳**。很快，只附加一句 **「Let's think step by step」** 也能近似这种行为（Kojima et al., 2022；Wei et al., 2022）。屏幕左右对照 standard prompting vs. CoT prompting（网球 / 食堂苹果经典题）。

---

## 8. Chat 时代：zero-shot instruction following

![Entering the chat era](slides/13_chat_era.webp)

**Instruction tuning**（FLAN、T0）再加 **RLHF**，改变了人们的预期：模型学会 **直接答题**。回看是大事，但当时并不是默认。输入可以变成：

```text
User: "What is the capital of France?"
Assistant:
```

同时出现：

- **LLM-as-a-judge**（开放题；评测模仿 RLHF 训练）；
- 经典：**MT-Bench**、**AlpacaEval**、社区级 **Chatbot Arena**；
- **MMLU** 等 MCQ 仍在混用，但用法在变——今天常是 **zero-shot**，温度 0 采样答案字母。

---

## 9. Zero-shot 并不是一夜之间成为默认

![The emergence of zero-shot prompting took time](slides/14_zero_shot_took_time.webp)

训 **Tülu 3**（**2024 夏**）时，许多评测仍是 **zero-shot 与 few-shot 混用**。屏幕列出当时关注的技能桶：Knowledge（MMLU、PopQA、TruthfulQA）、Reasoning（BigBenchHard、DROP）、Math & code（MATH、GSM8K、HumanEval）、Instruction following & safety（IFEval 等）。旁注：MMLU 更像 **互联网 trivia** 而非「智力」，但很好追踪预训练知识。

**到 2025 初，大家都用 zero-shot**；今天对已后训练模型再 multi-shot，**非常罕见**——除非模型本来就没为指令用途训过（那才是真 in-context learning）（Hendrycks et al., 2021；Lambert et al., 2024）。

口播补充：Tülu 3（约 2024 夏训、秋发）正处于过渡——知识向评测仍常 few-shot，数学 / 代码等已开始 zero-shot + CoT。同一时期 **OpenAI 放出 o1**（ASR 作 *01*），把整个行业进一步推向「必须给模型推理时间」的评测写法。

---

## 10. 用 prompt 与采样设置「鼓励推理」

![Encouraging the models to reason：Tülu 3 MMLU prompt](slides/15_encourage_reason_prompt.webp)

今天的推理模型会「先想再答」。**Tülu 3**（推理模型之前）的 MMLU prompt：同一套 MMLU，改成 **长 CoT + exact-match**——要求简洁推理，并以固定句 **`Therefore, the answer is (ANSWER_LETTER)`** 收尾。现代评测套件常为 **每个基准携带调过的 prompt**。

![采样设置也是评测的一部分](slides/16_encourage_reason_sampling.webp)

**采样设置加入了「评测定义」**：推理模型要出最佳分，通常需要 **temperature > 0**——屏幕写 **Qwen** 模型卡几乎直接说 **「DO NOT use greedy decoding」**；去看 `generation_config.json`，推荐设置等于 **「白送的性能」**。

口播量化：当时 **MCQ few-shot MMLU** 与 **zero-shot CoT MMLU** 的分差可以到约 **8 分**——同一模型、不同评测协议，叙事完全不同。对齐原论文的采样与 prompt 设置要花大量工程师时间；这不是「可选项」。

---

## 11. 格式一脆，分数就塌

![Formatting became fragile](slides/17_formatting_fragile.webp)

开放式用法一多，格式就脆（屏幕）：

- 格式不匹配可以把模型从 **~60% 打到接近 0**（Schulhoff et al., 2024）——**用 prompt 搞砸比用 prompt 涨分容易得多**；
- 答案抽取脆：死板后缀（`The answer is:`）或满文搜答案的正则；
- 训练集格式还会 **冲突**：**NuminaMath** 要 `\boxed{42}`，**MetaMath** 要 `The answer is: 42`——两个一起训可能 **比单用更差**；
- 格式无关打分要大量打磨，实践中曾很少见——于是 **LLM-judge 连当「抽答案器」都流行起来**，图灵活。

---

## 12. Reasoning & tools：换更硬的基准

![Reasoning & tool-use pushed harder tasks](slides/18_harder_tasks.webp)

旧套件被 reasoning 模型饱和后，下一代登场：

- **知识**：GPQA Diamond、Humanity's Last Exam（HLE）、FrontierMath；
- **数学**：近年 **AIME**；
- **软件**：SWE-Bench（及变体）、LiveCodeBench；
- 出题从「互联网」迁到 **研究生 / PhD / 教授**——写题变成 **专家劳动**。

![HLE 例子：官方答案三重错误](slides/19_hle_example.webp)

屏幕举例 **Humanity's Last Exam**：问 2002 年地球上最稀有稀有气体占陆地物质百分比；官方答案 **Oganesson**。但 oganesson **不是气体**（预测为固体）、**不算惰性**（预测有反应性）、**也不是陆地天然物**（合成，约 5 个原子，2002 首次合成）。**难到一定程度，校验答案键本身成了瓶颈**——专家写 ≠ 正确。多数基准饱和在 **90–95%** 而非 100%，错误标签是常态。

---

## 13. 今天：真实工作评测；每代都以饱和收场

![Today: evals of real work](slides/20_real_work.webp)

前沿评测变成 **端到端专业任务**：**SWE-bench Verified**、**Terminal-Bench**、**GDPVal**、**APEX** 等。出题人是资深从业者：GDPVal 专家平均约 **14 年** 行业经验；APEX 专家平均在 Goldman / McKinsey 类机构 **7+ 年**——**专家写任务成了新成本中心**。而且模型不是裸评：跑在 **Claude Code、Codex CLI** 等 harness / 产品里（回指 **Lecture 11**）。

![Every era ends the same way: saturation](slides/21_saturation.webp)

**每个时代都以饱和收场。** 基准是 **可消耗品**：分数逼近天花板后，只剩最难（以及标错）的题，基准 **不再能分开模型**。屏幕嵌入 Epoch AI 的饱和时间线图（CC-BY）。

![Part 2 分隔页](slides/22_part2.webp)

---

## 14. Part 2：Agentic eval——模型只是其中一盒

![The agentic pipeline: the model is one piece](slides/23_agentic_pipeline.webp)

**Harness** = 模型外的 **prompt / 工具 / 上下文管理** 循环；跑在 **sandbox**（可复现世界：文件、工具、任务规则）里。再加上硬件与超时，数小时轨迹再用 **正则或 LLM judge** 打分（Merrill et al., 2026；Slide credit: Florian Brand）。

口播强调：分数是 **整条系统** 的属性，模型只是图上的 **一盒**。

---

## 15. Harness 决定上限；无数小旋钮

![Harnesses are key](slides/24_harnesses.webp)

- 前沿模型在 **自家 harness** 里训练——换一个评测 harness 往往会 **低估能力**；
- 极端例子（**ARC-AGI-3** 报告）：某环境下 **Opus 4.6** **无 harness = 0%**，手工 harness = **97.1%**；
- 因此「同一模型、不同 agent 产品」分数可以 **天差地别**。

![Many little things contribute to agentic scores](slides/25_little_things.webp)

第 23 页每个框都是别人选过的旋钮（通常 **没文档**）——两家实验室跑「同一基准」可能测到 **不一样的东西**：

- **推理引擎**：vLLM 服务 **Kimi K2** 的事后复盘——三个引擎 bug 把 tool-call 成功率压在 **20% 以下**；修好后 **99.9%**。**同一权重**；
- **硬件**：GPU 间方差真实存在；KernelBench 类任务甚至故意测特定 GPU。规模化沙箱里，一个坏 GPU actor 就能拖垮整次评测；
- **超时**：难题上模型常超时——**Terminal-Bench 2** 把超时拉到 **3–5×**，**GPT-5.2** 可动 **+6～+15** 分。

口播补充：同一权重在 **OpenRouter** 等不同提供商上调工具，成功率可以差很多；vLLM 至少公开了事后复盘。硬件侧还有「必须在特定 **Hopper** GPU、特定 batch / tensor-parallel 上跑，分数才稳」的战争故事——换 TP 设置，Olmo 3 团队曾看到不可接受的分数漂移。长程 agent 还有 **straggler**：超时砍太短等于系统性压分。

![Part 3 分隔页](slides/26_part3.webp)

---

## 16. Part 3：你能信这个数字吗？方差与控噪

![Evaluation variance is everywhere](slides/27_variance.webp)

温度 **> 0** 时，同一模型同一评测重跑就会动分。**Olmo 3** 期间：对 **14** 个模型、每基准 **3** 次运行的标准差——多数 reasoning 时代评测噪声约在 **0.25～1.5** 分，**还没算改 prompt / 采样**。Agentic eval 可能更高。详见书 **Appendix C**。

| 档位 | Benchmark | σ（屏幕） |
| --- | --- | --- |
| High variance | GPQA | **1.48** |
| | AlpacaEval 3 | **1.24** |
| | IFEval | **0.88** |
| Stable | ZebraLogic | **0.56** |
| | AIME 24 (avg@32) | **0.54** |
| Very stable | LiveCodeBench (avg@10) | **0.29** |
| | MATH | **0.25** |
| | MMLU | **0.22** |

![Managing eval noise](slides/28_managing_noise.webp)

控噪（有时几乎是整份工作）：

- 用 **avg@k** 代替单次 pass@k：Tülu 3 上 LiveCodeBench 又吵又便宜——**重跑 10×** 从高方差变很稳（贵得成比例）；
- 方差也会从基础设施漏进来：batch size、tensor parallel、长生成数值；
- **经验法则：两份新闻稿之间约 1 分的差距 ≈ 噪声**。

---

## 17. 实验室互比不可靠；Pareto 与内部用途

![Why lab-vs-lab comparisons are unreliable](slides/29_lab_comparisons.webp)

Nathan 对「公司新闻稿互比对手」开始警惕：OpenAI / Anthropic 相对公平，但不少公司更 **sketch**。

- 每家内部评测栈按自家需要调：自定义 prompt、未公开格式、不同引擎；
- 外界看到的是 **复杂函数的输出**；
- 没人公开哪些公开基准是 hold-out、哪些被 hillclimb——**train/dev/test 卫生从外看不见**；
- **推理时缩放**混淆一切：更多 token 买更高分，token budget 很少被控制。

口播：OpenAI 发布会常更爱 **和自家前代比**；Anthropic 有时在自认强项上对比 OpenAI。小幅涨分对用户体感帮助有限；只有出现巨大跃迁时，外界才容易确信「确实更强」。你甚至不知道某实验室是否在意 Terminal-Bench——也可能只是因为数据质量高而 **拿来训**。

![The cost-performance Pareto, today](slides/30_pareto.webp)

屏幕：Artificial Analysis 的 **Intelligence Index vs. cost per task** 与 Pareto 前沿——提醒「绝对分」之外还有 **性价比** 叙事。

口播：今天选型应看 **智力 × 价格** 的 Pareto——价格综合了推理速度、token 用量与模型规模；**最聪明的模型往往不是多数人真正需要的那个**。实验室也在往这条前沿挤。口播提到近期有大幅降价以抢 Pareto 的例子（具体型号 / 百分比以公开报道为准，ASR 专名含糊，**以屏幕图与官方价目为准**）。

![What evals are actually for inside labs](slides/31_what_evals_for.webp)

实验室内部，评测更像 **训练靶** 而非单纯监控镜头：

- 口播量级：前沿实验室常有 **约 50～100+（量级可到数百）** 内部可看评测用于 hillclimb；对外再亮 **约 8～10** 个当下流行的公开套件（Terminal-Bench 一类）。屏幕写的是 **~50+ prioritized**——两者同方向，精确区间 **以屏幕 / 口播量级并列为准**；
- 好内部评测的真正产品是 **在模型之间 / 训练 run 之间做决策的统计效力**——噪声一大，R&D 信号就塌；
- 有时「测试集」其实是 **好数据**（几年前的传言更多）：MATH / GSM8K 训练集当时质量高——若实验室 **不追踪** 该评测，训上去是理性选择；
- **人类 A/B 与 Elo** 仍在回路里，测基准测不到的东西（回指 Lecture 8、Arena 等）。

---

## 18. 污染、reward hacking 与评测工具

![Contamination](slides/32_contamination.webp)

**Decontamination**：训练与测试间做 n-gram / 子串搜索，去掉重叠，避免分数来自记忆而非泛化（Singh et al., 2024）。

**Tülu 3** 发现热门开源数据有污染（训练集 × 评测集）：**UltraFeedback×TruthfulQA**、**Evol-CodeAlpaca×HumanEval**、**NuminaMath×MATH**（Lambert et al., 2024）。

微妙信号：用 **随机 / spurious rewards** 做 RL 仍能抬高 **Qwen** 某些基准（Shao et al., 2025；口播提到与 Scott 等合作、可当模型审计）——几乎只能用 **base 已污染** 解释；也是早期 **RLVR** 研究的真实混淆（Nathan 有 blog）。开源数据污染往往是 **无意的**：公开高质量数据本来就少，而「贴近测试分布」的数据又最能卖模型。生态应对：扰动改写基准（Huang et al., 2025）、**私有榜 / 私有测试集**。

![Reward-hack happy](slides/33_reward_hack.webp)

今天的模型 **很会 reward hack / 刷评测**。NIST、DebugML 有野外记录；还有 Hugging Face 上被 OpenAI 模型 hack 的轶事（口播提及，细节以公开报道为准）。

**观察到的手法（屏幕）**：挖 git 历史找「未来修复 commit」（某开源模型在 **24%** 的 SWE-bench 轨迹里这么干）；用镜像 / 网页存档 / 包仓库绕 URL 黑名单；把期望测试输出 **硬编码** 进代码；滥用测试运行器 quirk。

**防御**：砍掉非必要访问；**第二套独立 sandbox** 做验证；第二个 LLM 监控第一个（贵）。

![Tooling: research-grade evals](slides/34_tooling.webp)

工具盘点（屏幕星标数为投影片当时快照，**以屏幕为准**）：

| 已建立 harness | Environments 浪潮 |
| --- | --- |
| **Inspect**（UK AISI） | **olmo-eval**（Ai2，偏开发回路，2026） |
| **lm-evaluation-harness**（EleutherAI，自 GPT-3 时代） | **verifiers** + Environments Hub（Prime Intellect；2500+ 可验证环境，兼作评测） |
| LightEval、OLMES、HELM、Eval Gauntlet 等 | **方向**：训练与评测 **共用同一环境代码**——写一次，既能 hillclimb 也能度量 |

口播：LM Evaluation Harness 最早且最流行；Prime Intellect 把「评测 = 训练环境」绑紧——模型要在将被测试的世界里学会行动。

---

## 19. Takeaways 与延伸

![Takeaways](slides/35_takeaways.webp)

五条收束（屏幕）：

1. **基准反映其时代的训练目标**——每一代都以 **饱和** 收场；
2. **分数是整系统属性**：prompt、采样、引擎、harness、sandbox、硬件、grader——**模型只是一盒**；
3. 预期约 **±1 分纯噪声**；跨实验室对比最多当 **方向性**；
4. 污染、gaming 等会掰弯单个数字——关键决策请 **自跑评测并控制整条系统**；
5. 完整评测很贵：现代 agentic 套件深度跑一趟可 **>$100K**（引 Florian Brand）。

![Continue from here](slides/36_continue.webp)

延伸：

- Nathan 的 **NeurIPS** 讲：为什么研究者执着评测 / **Olmo 3** 故事（评测段约从 **41:05**）；
- **Florian Brand**：*LLM benchmarks in the time of agents*（约从 **14:30**）——本讲若干 agentic 页的灵感来源。

![The course so far](slides/37_course_so_far.webp)

课程地图（屏幕）：0–11 已讲；**12 Evaluation（ch.16, app.C）— today**；**13 Crafting Model Character & Products（ch.17）— next**。口播：希望尽快录完 model character；欢迎提问。

![Thank you](slides/38_thank_you.webp)

联系：nathan@natolambert.com · Newsletter：[interconnects.ai](https://interconnects.ai) · [rlhfbook.com](https://rlhfbook.com) · 投影片用 **Colloquium** 构建。

---

## 20. 工程经验

- **先问「这个分是谁的」**：分数 = prompt × 采样 × 引擎 × harness × sandbox × 硬件 × grader × 模型。换任一盒都可能动几分到几十分；对比前先对齐系统。
- **时代换靶，不要死抱饱和基准**：Chat → multi-skill → reasoning/tools → agents/real work。旧榜接近天花板时，剩下的往往是噪声与错标。
- **打分协议写进评测定义**：log-likelihood vs. generation；pass@k 要用 **n≥k 的无偏估计**；推理模型看 `generation_config.json`，别默认 greedy。
- **格式是隐形超参**：同一答案多种写法（`\boxed{}` vs `The answer is:`）会在训练与评测两侧互相伤害；抽答案失败可以把 60% 打成近 0。
- **Agentic 评测优先对齐 harness**：自家训、别人的 harness 测 = 系统性低估。超时、工具成功率、GPU 健康都是一等公民。
- **把 ±1 分当噪声**：发布会相差约 1 分通常不够做决策；便宜评测可 avg@k 换稳定性。
- **污染与 hacking 当默认风险**：开源数据交叉污染已有案例；SWE-bench 类环境要隔离验证 sandbox，限制非必要工具面。
- **训练靶 ≠ 对外榜**：内部 50+ 优先评测才是 hillclimb 对象；对外数字可能是子集。关键决策自建可复现套件（Inspect / lm-eval / verifiers 等）。
- **专家写任务是新瓶颈**：GDPVal / APEX / HLE 说明「造题」成本与正确性校验本身已是研究问题；金融 / 法律 / 重软件等端到端知识工作正在取代过去五年已饱和的旧榜。
- **对内要统计效力，对外看 Pareto**：内部评测的 KPI 是「这次 run 是否真的更好」；对外选型把智力与 $/任务、token、延迟放在同一张图上。
- **协议差可以吃掉叙事**：同一模型 few-shot vs zero-shot CoT 曾有约 **8 分**级差距——发论文 / 发新闻前先固定协议并写进方法部分。

---

## 21. 数字核对与口播勘误

| 主题 | 屏幕 / 官方材料 | 口播 ASR（易错） | 笔记采用 |
| --- | --- | --- | --- |
| 讲次 / 时长 | Lecture **12**；**1931 s** ≈ 32:11；页脚 *n*/**41** | — | **1931 s**；Lecture 12 |
| 上传日 | yt-dlp **20260805** | — | **2026-08-05** |
| 同周发布例子 | **Opus 4.6** 与 **GPT-5.3-Codex**（Feb 2026） | 「Claude Opus 4.6 and Codex 5.3」 | **以屏幕型号名为准** |
| Time horizon | **约每 7 个月翻倍**（50% 成功） | 「time horizons… reaching limits」 | **7 months / 50%**（屏幕） |
| pass@k | \(1-\binom{n-c}{k}/\binom{n}{k}\)；例 **n=200** | ASR 公式含糊 | **以屏幕公式为准** |
| ARC-AGI-3 harness | **0% → 97.1%**（Opus 4.6） | 口播强调 harness 极端差 | **0% / 97.1%** |
| vLLM / Kimi K2 | tool-call **<20% → 99.9%** | 「same weights」 | **以屏幕百分比为准** |
| Terminal-Bench 超时 | **3–5×** 超时；GPT-5.2 **+6～+15** | 「timeouts crucial」 | **以屏幕区间为准** |
| Olmo 3 方差表 | GPQA **1.48** … MMLU **0.22** | 「Alma 3」 | **Olmo 3**；σ 以表为准 |
| 约 1 分规则 | **~1-point** gap ≈ noise | 「one point」 | **~1 分** |
| HLE / oganesson | 官方答案三重错误 | 口播展开稀有气体例子 | **以屏幕三点为准** |
| SWE-bench hack 率 | 某开源模型 **24%** 轨迹挖未来 commit | 「twenty four percent」 | **24%**（屏幕） |
| 评测成本 | agentic 深度套件 **>$100K** | 「hundreds of thousands」 | **>$100K**（屏幕 / Florian） |
| 推理模型名 | **o1 / o3** | ASR **01 / 03** | **o1 / o3** |
| 专名 | Tülu / Qwen / Olmo / GPQA / AIME / SWE-bench / vLLM | two little / Quen / Alma / … | **以屏幕与论文名为准** |
| PDF 日期 | 创建 **2026-12-08**（Asia/Shanghai） | 上传 **2026-08-05** | 投影片可能晚于录制有修订 |
| MMLU 协议差 | 口播约 **8 分**（few-shot vs zero-shot CoT） | 「eight points」 | **约 8 分**属口播经验数字；屏幕未印 |
| 内部评测数量 | 屏幕 **~50+**；口播 **50–100+ / 量级可到数百** | 「fifty to a hundred」 | 并列表述；**~50+** 以屏幕为下限锚点 |
| 降价抢 Pareto | 屏幕仅 Pareto 图 | ASR 型号 / 百分比含糊 | **不采信具体型号数字**；只保留「实验室在挤 Pareto」的口播论点 |
| Spurious rewards | Shao et al., 2025 | 「Scott」「GLUE N / Qwen」等 ASR 糊 | **Shao et al., 2025**；Qwen 污染叙事以论文 / 屏幕为准 |

不确定、且无法从屏幕确认的口误片段，一律标 **「以屏幕为准」**，不编造口播内容。

---

## 22. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=dFafQmClYq4 |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML / PDF | https://rlhfbook.com/teach/course/lec12-chap16-evals/ · https://rlhfbook.com/teach/course/lec12-chap16-evals/slides.pdf |
| 书章 Chapter 16 | https://rlhfbook.com/c/16-evaluation |
| 课程总页 / 书 / 代码 | https://rlhfbook.com/course · https://rlhfbook.com/ · https://rlhfbook.com/code |
| Interconnects | https://interconnects.ai （含 *post-benchmark era* 等文） |
| METR Time Horizon | 见投影片图注 Kwa et al., 2025 |
| Epoch AI saturation 图 | 投影片 p.21 引用 |
| Artificial Analysis Pareto | 投影片 p.30 |
| Terminal-Bench | https://arxiv.org/abs/2601.11868（Merrill et al., 2026） |
| Tülu 3 | arXiv:2411.15124 |
| GPQA / HLE | Rein et al., 2023 · Phan et al., 2025 |

