# The Rise of Reasoning Models｜Post-Training Course, Lecture 5 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（RLHF vs **RLVR**、推理时缩放、2025「推理模型寒武纪大爆发」关键模型、配方级实现套路、开放问题）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **The Rise of Reasoning Models \| Post-Training Course Lecture 5** |
| 视频 | https://www.youtube.com/watch?v=o4AB5xHIDdM |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 8**） |
| 时长 | **约 45:20**（yt-dlp `duration` **2720 s**） |
| 上传日期 | **2026-06-15**（YouTube `upload_date` **20260615**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/42*） |
| 对应书章 | **Chapter 7**（Reasoning & Inference-time Scaling） |
| 官方投影片 | HTML：[lec5-chap7](https://rlhfbook.com/teach/course/lec5-chap7/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec5-chap7/slides.pdf)（**42** 页） |
| 相关资源 | [RLHF Book](https://rlhfbook.com/) · [课程页](https://rlhfbook.com/course) · [Chapter 7 正文](https://rlhfbook.com/c/07-reasoning) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction & Core Concepts |
| 10:41 | The 2025 Cambrian Explosion of Reasoning Models |
| 34:54 | Common Implementation Patterns |
| 42:42 | Open Questions & Conclusion |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（`yt-dlp` + `deno` 拉取 `video.en.srt`；TubeAlfred 本回合 **额度不足** 未用）。ASR 常把 **RLHF** 听成 “RHF / RLH”、**Yann LeCun** 听成 “Yan Lun”、**NeurIPS** 听成 “Nurup’s”、**DeepSeek** 听成 “DeepC / Deep Sea”、**Kimi** 听成 “Kimmy”、**Qwen** 听成 “Quen”、**Xiaomi / MiMo** 听成 “Xiai / MIMO”、**Olmo** 听成 “Elmo / OMO / Umbo”、**veRL** 听成 “veril”、**SkyRL** 听成 “skyl”、**slime** 听成 “slime”、**CISPO** 听成 “sysbow / Sispo”、**DAPO** 听成 “Dopp”、**vLLM** 听成 “VLM”、**OpenAI o1** 听成 “01 / OAIO1” 等。术语、日期、页码与数字 **以课堂画面与官方投影片为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 5（Chapter 7）。不含 Lecture 3–4 的策略梯度推导/实现正文，也不含后续 DPO / 合成数据各集。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。与视频中幻灯片内容一致；口播提到个别图注会事后改写（例如 MiniMax FP32 LM head 说明），**以课程站更新后的 HTML/PDF 为准**。页脚常见 **Lambert *n*/42**。

---

## 目录

1. [开场：为何要讲「推理模型的崛起」](#1-开场为何要讲推理模型的崛起)
2. [LeCun 蛋糕：预训练 / SFT / RL 的层次](#2-lecun-蛋糕预训练--sft--rl-的层次)
3. [RLHF vs RLVR：奖励如何改变一切](#3-rlhf-vs-rlvr奖励如何改变一切)
4. [RLVR 反馈环与可验证打分](#4-rlvr-反馈环与可验证打分)
5. [训练时缩放 vs 推理时缩放](#5-训练时缩放-vs-推理时缩放)
6. [Thinking tokens 长什么样](#6-thinking-tokens-长什么样)
7. [本讲关键术语：pass@k、DAPO、CISPO](#7-本讲关键术语passkdapocispo)
8. [寒武纪大爆发：时间线鸟瞰](#8-寒武纪大爆发时间线鸟瞰)
9. [先驱工作：STaR / TRICE / VinePPO / Tülu 3](#9-先驱工作star--trice--vineppo--tülu-3)
10. [为什么现在 RL「突然好用」](#10-为什么现在-rl突然好用)
11. [DeepSeek R1：催化剂](#11-deepseek-r1催化剂)
12. [Kimi 1.5：课程与长度日程](#12-kimi-15课程与长度日程)
13. [Open-Reasoner-Zero：最小公开复现](#13-open-reasoner-zero最小公开复现)
14. [Qwen 3：可开关思考与蒸馏](#14-qwen-3可开关思考与蒸馏)
15. [MiMo：端到端推理管线与中间检查点](#15-mimo端到端推理管线与中间检查点)
16. [OpenThoughts 3：开放推理数据仍关键](#16-openthoughts-3开放推理数据仍关键)
17. [MiniMax-M1：CISPO 与 FP32 LM head](#17-minimax-m1cispo-与-fp32-lm-head)
18. [GLM-4.5：推理走向 agentic](#18-glm-45推理走向-agentic)
19. [Olmo 3 Think：最完整的开放文档](#19-olmo-3-think最完整的开放文档)
20. [DeepSeek V3.2 与 Nemotron 3 Nano](#20-deepseek-v32-与-nemotron-3-nano)
21. [MiMo-V2-Flash：多教师 on-policy 蒸馏](#21-mimo-v2-flash多教师-on-policy-蒸馏)
22. [2026 续篇：美中开源模型与 agent 底盘](#22-2026-续篇美中开源模型与-agent-底盘)
23. [从全景学到什么](#23-从全景学到什么)
24. [配方决策（1）：难度过滤、KL、非对称 clip](#24-配方决策1难度过滤kl非对称-clip)
25. [配方决策（2）：CISPO、归一化、格式/语言/长度](#25-配方决策2cispo归一化格式语言长度)
26. [配方决策（3）：推理瓶颈、异步、test-time](#26-配方决策3推理瓶颈异步test-time)
27. [配方决策（4）：文本 RL 助多模态；midtraining 定天花板](#27-配方决策4文本-rl-助多模态midtraining-定天花板)
28. [开放问题与代码库](#28-开放问题与代码库)
29. [收尾与课程地图](#29-收尾与课程地图)
30. [工程经验](#30-工程经验)
31. [数字核对与口播勘误](#31-数字核对与口播勘误)
32. [本场关键链接速查](#32-本场关键链接速查)

---

## 1. 开场：为何要讲「推理模型的崛起」

![Lecture 5 标题页](slides/01_title.webp)

Nathan 把本集定位为 **Chapter 7**：不是再推一遍策略梯度公式，而是给 **RLVR + 推理时缩放** 这段历史「钉钉子」——到 **2024 末–2025** 语言模型世界如何突然依赖、并放大 **reasoning**。口播：十年后回看，他很高兴把这段「好玩的时期」记下来；可以先看本集再回头补 Lecture 3–4 的 RL 数学/实现（「无限兔子洞」）。

![课程地图：高亮 Reasoning](slides/02_course_map.webp)

![From RL to reasoning](slides/03_from_rl_to_reasoning.webp)

衔接：Lecture 3–4 已覆盖 **PPO / GRPO、loss aggregation、async** 等；本集转向 **推理模型崛起、早期特有技巧、2025 核心模型复盘**。

---

## 2. LeCun 蛋糕：预训练 / SFT / RL 的层次

![The LeCun cake](slides/04_lecun_cake.webp)

自 **NeurIPS 2016**，**Yann LeCun** 用蛋糕隐喻分层机器学习：**预测/无监督 = 蛋糕本体，监督 = 糖霜，RL = 樱桃**。对现代语言模型，隐喻「终于圆满」：

| 层次 | 对应 |
| --- | --- |
| 蛋糕本体 | **自监督**大规模互联网预训练 |
| 糖霜 | **SFT / mid-training** 等带标签指令微调 |
| 樱桃 | **RL**（先 **RLHF**，再 **RLVR**） |

口播补充：他甚至为 Interconnects 做过「樱桃 RL」周边；即便未来持续学习让 **RL 算力超过预训练**，「樱桃」仍准确描述 **技术路径上的层次依赖**——没有底座就没有上层。

---

## 3. RLHF vs RLVR：奖励如何改变一切

![RLHF vs RLVR](slides/05_rlhf_vs_rlvr.webp)

**同一套后训练算法家族**，换奖励直觉后，模型构建方式大变：

- **RLHF（主观打分）**：如「用经济学解释机会成本」——要评清晰度、准确性、完整性，答案无唯一定解，依赖 **学出来的偏好模型**，易过优化。
- **RLVR（可验证打分）**：
  - 数学：素数和 `< 20` → `extracted_answer == 77` → **Reward = 1**
  - 代码：`fib(10) == 55` 等测试全过 → **Reward = 1**

**RLVR 打开了推理模型之门。** 今日实战更多是 **混合奖励、rubrics、工具**；「RLHF vs RLVR」干净二分是 **教学用**，实践中很少纯净对立。

---

## 4. RLVR 反馈环与可验证打分

![The RLVR feedback loop](slides/06_rlvr_feedback_loop.webp)

图示：**用验证函数（verification function）给 completion 打分**，替代（或大幅降低对）学得 reward model 的依赖。引用页脚：**Lambert et al., 2024**（与 Tülu 3 等脉络一致）。

口播要点：RLVR **更「硬」**、可把模型 **推得更远**；主观 RM 环境更容易被过优化。

---

## 5. 训练时缩放 vs 推理时缩放

![RL training vs inference-time scaling](slides/07_train_vs_test_time_scaling.webp)

两轴（OpenAI o1 时代经典图）：

- **Train-time compute scaling**：多做 RL 训练，提升策略本身。
- **Test-time / inference-time compute scaling**：同一策略，**推理时多烧算力**（更长思考、多数票、选择器等）提升表现。

推理模型的核心产品直觉：**答案前先「想」**，用更多生成 token 换更高正确率。

---

## 6. Thinking tokens 长什么样

![What thinking tokens look like](slides/08_thinking_tokens.webp)

对比同一题「小于 20 的素数之和」：

- **普通模型**：直接列素数并给出 **77**。
- **推理模型**：先产出 `<think>…</think>`（逐步筛素数、累加），再 `\boxed{77}`；验证器抽答案比对 → Reward=1。

难问题的 thinking 可达 **数千 token**。引用：**Guo et al., 2025**（DeepSeek R1 线）。

---

## 7. 本讲关键术语：pass@k、DAPO、CISPO

![Key terms for this lecture](slides/09_key_terms.webp)

**评测**

- **pass@1**：每题采 1 个样本的准确率。
- **pass@K**：采 K 个，**任一正确即算过**——量 **覆盖率 / 潜力**。
- 无偏估计（屏幕公式）：若 \(n\) 次尝试中有 \(c\) 次正确，

\[
\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
\]

**算法名**

- **DAPO**（Dynamic Advantage Policy Optimization，Yu & others, 2025）：**放宽/非对称 clip** 的 GRPO 变体；早期 RLVR 高影响工作之一。
- **CISPO**（Clipped Importance Sampling PO，MiniMax-M1, 2025）：**裁剪重要性采样权重**，而非只裁 per-token ratio；后文还会强调其「耐用」。

---

## 8. 寒武纪大爆发：时间线鸟瞰

![分隔：Cambrian explosion](slides/10_cambrian_explosion_timeline_a.webp)

![推理模型时间线](slides/11_cambrian_explosion_timeline_b.webp)

口播把 2025 称为 **reasoning model Cambrian explosion**：o1（**2024-09-12**）之后几个月沉默，再被 **模型墙** 砸中。屏幕时间线（节选，**以屏幕为准**）：

| 时间 | 模型 / 事件 |
| --- | --- |
| 2024-09-12 | OpenAI **o1** |
| 2025-01-20 | **DeepSeek R1** 与 **Kimi 1.5**（同日双报告！） |
| 2025-02 / 03-31 | **Open-Reasoner-Zero**（首发与扩展；时间线卡点见勘误） |
| 2025-04-29 | **Qwen 3** |
| 2025-04-30 | **Phi-4 Reasoning**、**MiMo** |
| 2025-05 | Skywork OR-1、INTELLECT-2 等 |
| 2025-06 | OpenThoughts 3、Magistral、**MiniMax-M1** |
| 2025-07 | Kimi K2、**GLM-4.5** |
| 2025-11-20 | **Olmo 3 Think** |
| 2025-12 | DeepSeek V3.2、Nemotron 3 Nano、**MiMo-V2-Flash** |
| — | 角标：**25+ models in 2025** |

本集后半会挑「轨迹上真正关键」的节点细讲，而非穷尽每个名字。

---

## 9. 先驱工作：STaR / TRICE / VinePPO / Tülu 3

![The research that came before](slides/12_research_before.webp)

**RLVR 思想并不新**——在 o1/R1 之前就有，只是尚未「爆成默认」：

| 工作 | 要点 |
| --- | --- |
| **STaR**（Zelikman et al., 2022）及 **Quiet-STaR**（2024） | 用 ground-truth 奖励做自教推理：采样不同 CoT，**保留答对的**再训；口播称 Quiet-STaR 曾与 OpenAI 侧传闻挂钩（「Q\*」类讨论时期）。 |
| **TRICE**（Hoffman et al., 2023） | MCMC 风格优化推理轨迹；算法更重 → 口播直觉：**复杂采样往往更难规模化**。 |
| **VinePPO**（Kazemnejad et al., 2024） | 对 GSM8K/MATH 做大量 rollout + Monte Carlo，用正确性给梯度——已很接近 RLVR。 |
| **Tülu 3**（Lambert et al., 2024） | 用 **PPO + 数学正确性**，同时维持广泛能力。 |

后来模型把方法 **放大、简化**，并把后训练重心扳过来。

---

## 10. 为什么现在 RL「突然好用」

![Why does RL work now?](slides/13_why_rl_works_now.webp)

屏幕三条：

1. **稳定性更可控**：熵坍塌、长程 credit 仍是一等研究问题，但工具链与配方已够社区大规模上手。
2. **基座够好**：多方线索表明，推理向 RL 大约到 **~2024** 模型才跨过能力门槛。
3. **可验证域给干净信号**：数学/代码奖励 unambiguous，躲开大量 RLHF 式 reward hacking。

口播加料：

- 开源 **异步 RL 基础设施** 磨了好几年，社区才能一窝蜂冲进来。
- **mid-training** 往末段塞高质量数学/代码，让 CoT 起步更容易；2025 年初研究常用 **Qwen 2.5** 一类底座。
- 评测从 Arena Hard / MT-Bench 等「可被风格游戏」的主观榜，切到与训练对齐的 **准确率评测**，结果可信度上升。

![This lecture outline](slides/14_this_lecture_outline.webp)

本集结构：**关键模型 → 从中学到什么 → 近期历史教给我们的配方**。

---

## 11. DeepSeek R1：催化剂

![DeepSeek R1](slides/15_deepseek_r1.webp)

**2025-01-20**：**出人意料地快**的 o1 复现，且技术报告「扛得住时间」。

- **R1-Zero**：**纯 RL 打基座、无 SFT 热身** → 证明大规模 RL ** alone** 可诱发 CoT。
- **完整 R1 配方**：**Cold-start SFT → 大规模 RL → 蒸馏小模型**。
- 训练曲线：奖励上升伴随 **更长、更像样的推理行为**（屏幕图）。

口播：该配方在很长一段时间里几乎是默认；直到约 **2025-12** 前后 **multi-teacher on-policy distillation** 才开始改写 SOTA 配方叙事——对后训练来说，这种「默认稳定一年」已经很少见。

---

## 12. Kimi 1.5：课程与长度日程

![Kimi 1.5](slides/16_kimi_15.webp)

**同日（2025-01-20）** Moonshot 也放了 RL 缩放报告——口播叹「两份巨型 tech report 同一天」，但因 **无开源权重**，热度被 R1 盖过。

要点：

- 中英推理数据上的 **PPO/GRPO 风格 RL**
- **难度调度 + 在线过滤**，保持梯度有用
- **渐进加长**（progressive length extension）：抑制 overthinking，同时允许长 CoT
- 报告详细，**无 open-weight k1.5**

屏幕图：准确率与响应长度随训练共同增长。

---

## 13. Open-Reasoner-Zero：最小公开复现

![Open-Reasoner-Zero](slides/17_open_reasoner_zero.webp)

**2025-02-18**：首个公开的 r1 风格 **基座 RL** 数据集+代码路线；**03-31** 扩展：更易跑的脚本 + **129k** 策展题。

- **完全开放**：训练代码、策展 RL 数据、权重
- **Vanilla PPO + GAE（\(\lambda=1,\gamma=1\)）** + 简单规则奖励
- **无 KL 惩罚**

口播强调：当时他们仍用 **PPO**、尚未切到后来默认的 **GRPO**——说明 **别低估非 GRPO 路线**；他尊敬的研究者仍看好 **value model** 在复杂多轮工具场景回归（需要 per-token 归因）。「**Don't sleep on PPO.**」

数据一公开，下游算法论文井喷。

---

## 14. Qwen 3：可开关思考与蒸馏

![Qwen 3](slides/18_qwen3.webp)

**2025-04-29**：**新的开源权重标杆**（口播对照：约一周前的 **Llama 4「翻车」**）。

- **可开关思考**：`/think` 与 `/no_think`（屏幕写多数实验室觉得这是 **训练噩梦**）
- **thinking budget** 长度控制
- 大模型配方贴近 R1 多阶段；小模型用 **强→弱蒸馏**（off-policy 输出 + on-policy teacher-logit matching）
- 另提 **Llama-Nemotron** 等可开关开源推理器（配方不同）

口播复盘产品形态：2025 许多人试「一个模型开关思考」，痛苦后改发 **instruct / thinking 双模型**；到 **2026** 更常见只发 **reasoning 模型**，但必须有 **低思考预算 / 快速回复** 的动态范围。小模型发布让社区看到 **on-policy distillation** 细节（Gemma / Gemini Flash 等也在用）。

---

## 15. MiMo：端到端推理管线与中间检查点

![MiMo](slides/19_mimo.webp)

**2025-04-30（Xiaomi）**：报告 **预训练→后训练整条管线**。

- 预训练三阶段数据混合（屏幕：**25T tokens**）
- 预训练 **MTP（Multi-Token Prediction）**
- **多域 RL**，防单任务过优化
- **少见地公开后训练中间检查点**（base / SFT / RL）

口播（开源研究视角）：在 Olmo 3 放出前，这是少数能让人把自家检查点与 **MiMo-7B-RL** 各阶段对齐比较的模型；研究圈早就欣赏，大模型爆红后大众才「惊讶」。屏幕结论：**面向推理的预训练设定了 RL 天花板**——MiMo-7B-RL 在 LiveCodeBench / AIME 上可超 o1-mini 与更大 RL 基线。

---

## 16. OpenThoughts 3：开放推理数据仍关键

![OpenThoughts 3](slides/20_openthoughts3.webp)

**2025-06-05**：**基础型开放推理数据**（口播：一年后仍难有从零全面替代者）。

- **120 万**公开样本：数学 / 代码 / 科学
- **QwQ-32B** traces；**1000+** 受控数据管线实验
- **OpenThinker3-7B** 仅靠 **SFT** 也能到很强推理表现

口播：Olmo 3 推理线大量建立在 OpenThoughts 3 之上；他离开 AI2 后仍想做这类「人人可起步」的基础数据集。社区需要更多 **强开放 reasoning traces**，并弄清 **什么叫好老师**。

---

## 17. MiniMax-M1：CISPO 与 FP32 LM head

![MiniMax-M1](slides/21_minimax_m1.webp)

**2025-06-16**：口播称「回头看 **引用寿命很长**」的 RL 论文。

1. **CISPO**：裁 **重要性采样权重**，而不是直接丢掉高更新 token；后续 ScaleRL 等缩放研究仍爱用。
2. 著名图：**训练引擎 vs 推理引擎的 per-token 概率失配**——异步 RL 里 actor 常用 **vLLM** 类推理，learner 用 Hugging Face / Megatron；**LM head 低精度**会让两边 logprob 分叉 → RL 不稳；**把 LM head 升到 FP32** 可重新对齐。

口播：他会改课件图注，让课程站上的说明更清楚——**以更新后的 HTML/PDF 为准**。

---

## 18. GLM-4.5：推理走向 agentic

![GLM-4.5](slides/22_glm45.webp)

**2025-07-28（Zhipu / Z.ai 线）**：夏季又一波强开源中国模型；报告较早强调 **agentic**。

- **355B** 总参，**32B** 激活
- Thinking / 直接回答双模式
- Expert 迭代 + RL，覆盖 agent / reasoning / 通用对话

口播叙事：**o1 之后先卷竞赛数学代码，很快真正前沿变成工具使用与 agents**；OpenAI **o3** 是他个人观感的「变盘」；Z.ai 很早用 agentic 叙事营销。对比之下，偏数学代码 IF 的发布节奏若太慢，到 2025 秋–2026 会显得落后于 agent 弧线。

---

## 19. Olmo 3 Think：最完整的开放文档

![Olmo 3 Think](slides/23_olmo3_think.webp)

**2025-11-20**：**推理模型生命周期文档最全的开源之一**——阶段、检查点、数据、基建、超参；另有有趣的 **DPO** 发现等（幻灯片链到另一场 talk）。

口播（第一人称）：他们想更早发布，但完整开放配方 + 规模化 RL 很难；**Olmo 3.1 Think** 最终多域 RL 大约 **200 GPU 跑约一个月**——他称就 GPU 小时与「检查点+数据全开」组合而言，当时仍是极少见的最长开放 RL 跑之一。短板是相对 agent/tool 弧线偏晚，但对社区研究 **RL 动力学** 极有价值。

---

## 20. DeepSeek V3.2 与 Nemotron 3 Nano

![DeepSeek V3.2](slides/24_deepseek_v32.webp)

**2025-12-01**：**把 R1 配方推进工具使用与 agent 环境**。

- 开源 MoE，接续 V3.2-Exp
- **思考直接接入 tool use**，不再是完全割裂的「另一类模型」
- **Speciale** 变体冲刺极限推理分

![Nemotron 3 Nano](slides/25_nemotron3_nano.webp)

**2025-12-15（NVIDIA）**：美国侧「很开源」的一波，并为 2026 更强美国开源权重铺路。

- **31.6B** 总参 / 约 **3.2B** 激活
- **Hybrid Mamba-Transformer MoE**（长上下文更省）
- 后训练：**SFT + 多环境 RLVR + RLHF**；开放数据/环境/多检查点

口播：他称之为 NVIDIA 开源模型 **2.0 弧线**的起点；后续 **Super（~100B 级）/ Ultra（~500B 级）** 在 2026 春夏继续放出（具体月份以官方为准）。

---

## 21. MiMo-V2-Flash：多教师 on-policy 蒸馏

![MiMo-V2-Flash](slides/26_mimo_v2_flash.webp)

**2025-12-16**：口播——又一个让圈内「惊讶又理应不惊讶」的中国大模型；因 **OpenRouter 免费托管** 用量暴涨。

后训练叙事主角：**Multi-Teacher On-Policy Distillation（MOPD）**

1. 为数学 / 代码 / 搜索 / 推理等训练 **专科教师**
2. 蒸馏进 **单一学生**；学生吃的是 **稠密 token 级奖励**，不只是序列级 outcome
3. 更样本高效，且各域可追平最强教师；底座是为了快 rollout 的 **309B/15B MoE**，但 **配方才是故事**

口播：这标志着 **MOPD 成为新默认**（DeepSeek V4、Nemotron 3 Ultra 等也走类似组织方式）——组织上可让多团队并行专科，再由一组做「合炉」。他会在后续 **合成数据** 讲座再展开。

---

## 22. 2026 续篇：美中开源模型与 agent 底盘

![Recent American open models](slides/27_recent_american.webp)

书中 Chapter 7 叙事大体画到 **2025 末**；口播补 2026：

- **Nemotron 3 Super**（2026-03-10）：120B/12B MoE；LatentMoE、MTP、原生 NVFP4 预训练；检查点/数据/配方全开
- **Arcee Trinity-Large-Thinking**（2026-04-01）：长程多轮工具；Apache 2.0 权重；SFT+RL（口播还提到许可可能微调，以及美国造模型需求）

![Recent Chinese open models](slides/28_recent_chinese.webp)

- **Kimi K2.5 → K2.6**：原生多模态与 agent swarm，再强化长程 coding
- **GLM-5 → GLM-5.1**：agentic engineering，再更长更稳的自主跑
- **DeepSeek V4 Preview**：Pro/Flash、双推理模式、架构效率、**1M** 上下文等

屏幕收束：前沿从「推理模型」迁到 **长程、会用工具的 agent 底盘**。口播：半年后他可能再做 **tool-use 时代勘误/补讲**；后训练焦点已是 agents，其余「nice to have」。

---

## 23. 从全景学到什么

![What the landscape tells us](slides/29_landscape_lessons.webp)

1. **RL 基础很快在开源代码与数据里被复现**——与预训练高度集中在巨头不同。
2. **从数学/代码推理到 agentic 的切换非常快**；偏慢的组织在 2025 秋–2026 更显眼（口播拿 Olmo 3「略晚」自嘲）。
3. **模型层大量创新服务长上下文高效推理**（中国实验室尤其明显；算力压力是动机之一）。
4. **FP32 LM head、CISPO 风格损失**等「耐用基础」冒出来很快，但需要大量 tinkering 才收敛——当时未必看得出两年后仍关键。

口播方法论：很少有招数 **每家都用**；「几家在用」通常是强信号，但造模高度 **路径依赖**——永远要自己试，不能假设某算法补丁对你也 magically 有效。

---

## 24. 配方决策（1）：难度过滤、KL、非对称 clip

![分隔：Common implementation patterns](slides/30_section_implementation.webp)

![Recipe decisions 1/4](slides/31_recipe_1.webp)

| 套路 | 做法 | 代表 |
| --- | --- | --- |
| **离线难度过滤** | 对池中 prompt 预采样 \(N\) 条，保留约 **20–80%** 通过率（梯度「活着」的区间） | Seed-Thinking 1.5、OR-Zero、Phi-4 Reasoning、INTELLECT-2、MiMo、Skywork OR-1、Olmo 3… |
| **在线过滤 / 课程** | 跳过当前太易/太难；难题留后 | Kimi 1.5、Magistral、Llama-Nemotron、INTELLECT-2、MiMo |
| **零梯度过滤 + 主动补采样** | 一组 \(G\) 条全对或全错 → advantage≈0 → 丢掉再补 batch | Olmo 3（口播：loss 漂亮且稳） |
| **KL：曾常关掉，又在爬回来** | 单轮数学 RLVR 常 **\(\beta=0\)**（可验证奖励不易过优化）；但长程、偏 off-policy 的 agent 训练为求稳又加回 KL/参考项（例：Cursor **Composer 2**） | Magistral、OR-Zero、Skywork OR-1 等曾关 KL |
| **放松 / 非对称 clip** | 抬高上界 clip，保留探索性更新（**DAPO**） | Magistral、INTELLECT-2 |

口播：离线难度过滤几乎是「最接近全员共识」的技巧之一——RL 很贵，先把注定零信号的 prompt 扔掉。

---

## 25. 配方决策（2）：CISPO、归一化、格式/语言/长度

![Recipe decisions 2/4](slides/32_recipe_2.webp)

- **CISPO**：裁 IS 权重而非 mask 掉高更新 token；ScaleRL 缩放研究选它为最佳损失之一。重要性采样与 clip 细节回顾 **Lecture 3**。
- **归一化**：
  - Advantage 在 **整个 batch** 上归一，而不是 per-prompt group（避免少数易/难题主导）——Magistral、MiMo
  - Loss 对 **总 token** 平均，而非 per-sequence（去长度偏置）——**Dr. GRPO**；深挖见 **Lecture 4**
- **格式奖励**：合法 `<think>`、可抽取答案——管 **可用性**，不是正确性本身（R1、OR-Zero、Magistral、Skywork OR-1）
- **语言一致性奖励**：惩罚思考中途换语种（曾出现中文/法语乱入）——R1、Magistral
- **长度控制**：渐进加长训练上限（Kimi 1.5）；小长度惩罚（INTELLECT-2）；过长过滤保吞吐

口播：最终仍希望模型 **用尽可能短的思考把题做对**，同时又要在训练末段摸到 **最长上下文能力**——故先短后长的 progressive extension 很常见；长度控制仍是研究富矿。

---

## 26. 配方决策（3）：推理瓶颈、异步、test-time

![Recipe decisions 3/4](slides/33_recipe_3.webp)

- **推理是瓶颈**：完成长度长且可变；Olmo 3 上 learner GPU **空闲 ~75%**，推理算力约为训练的 **5–14×**。
- **Off-policy / async**：actor 持续生成，learner 消费；rollout 略陈旧，吞吐暴涨（Seed-Thinking 1.5、INTELLECT-2；Olmo 3 另有 slides/recording 深潜）。
- **Test-time scaling**：多数票（R1、Phi-4）；selector / GRM（DeepSeek-GRM）；**pass@K 与 pass@1 的缺口**暴露仍有 headroom。

屏幕配图：分布式 RL 训练基建示意（Olmo et al., 2025）。

---

## 27. 配方决策（4）：文本 RL 助多模态；midtraining 定天花板

![Recipe decisions 4/4](slides/34_recipe_4.webp)

两项「报告里常被当成有趣发现」：

1. **纯文本 RL 可抬多模态**：多模态训练之后再做文本推理 RL，视觉任务也涨（MiMo-VL、Magistral）。口播类比：窄域后训练（如英安）常泛化到其他语言。
2. **Midtraining 设定 RL 天花板**：预训练/中期数学代码占比限制 RL 能爬多高（MiMo）。口播：不令人惊讶，但希望看到更多 **定量文档**。

（口播曾误翻页，随即拉回——以屏幕四页配方为准。）

---

## 28. 开放问题与代码库

![Open questions](slides/35_open_questions.webp)

屏幕问题（口播称自己不会逐条讲很久，但这就是他的工作前沿）：

1. RL 是在 **发现** 新能力，还是在 **引出** 预训练已学会的东西？
2. 没有更好的预训练数据，推理训练能走多远？**预训练似乎并未死亡。**
3. Agentic RL（工具 + 推理）是否需要 **根本不同** 的配方？
4. 能否系统研究推理 RL 的 **缩放定律**？（Khatri et al., 2025 / ScaleRL 脉络）
5. 在 **1 / 2 / 5 / 10 年**，预训练与 RL 的算力配比会变成什么样？

口播立场倾向：有证据表明 RL **在教新东西**；也有人用「奖励过窄」批评某些评测叙事——仍待更严谨科学。

![RL training libraries](slides/36_rl_libraries.webp)

| 库 | 一句话（屏幕） |
| --- | --- |
| **slime** | SGLang 原生、面向 RL 缩放；GLM 线用过 |
| **SkyRL** | 模块化全栈；async 与多轮 agent |
| **veRL** | HybridFlow 一脉，偏生产灵活 |
| **OpenRLHF** | 基于 Ray 的 RLHF/RLVR |
| **TRL** | Hugging Face，易上手 trainer API |
| **Open Instruct** | Ai2 开放后训练配方与研究代码 |

口播（录制时点）：**slime** 与 **SkyRL** 可能是当下最火；RLVR 刚爆发时则是 **veRL** 与 **TRL** 更出圈。工具用 + 异步训练催生新库——希望更多整合，但多样性利于探索。

---

## 29. 收尾与课程地图

![Course outline](slides/37_course_outline.webp)

下一站：**Lecture 6 / Chapter 8 — Direct alignment（DPO 等）**。口播：本集幻灯片已在做下一章。

![Thank you](slides/38_thank_you.webp)

欢迎在 YouTube / Discord / GitHub 提问；每几讲会做 **Q&A**。联系与社区见课程页与书站。

---

## 30. 工程经验

1. **先分清 RLHF 与 RLVR 的奖励哲学**：算法壳可以一样，但可验证奖励让你敢推、敢关 KL、敢拉长 CoT。
2. **推理模型 = 训练时 RL + 推理时算力** 的产品化；`<think>` 不是装饰，是把 test-time compute 写进生成过程。
3. **看 pass@K 与 pass@1 的缺口**：有覆盖无采样，就还有 test-time / 选择器的空间。
4. **难度过滤是「几乎共识」的省钱器**：离线 20–80% pass 带、在线课程、全对/全错组丢弃——对准 GRPO 类零方差陷阱。
5. **异步 RL 必碰训练/推理 logprob 对齐**：先怀疑 **LM head 精度**（FP32）与内核实现差，再怀疑算法。
6. **CISPO / 非对称 clip / batch 级归一化** 是 2025 留下的「耐用旋钮」；但造模路径依赖强，**别盲抄**。
7. **格式奖励 ≠ 正确性奖励**：`<think>` 合法性、可抽取 `\boxed{}`、语言一致性，先保证管线可验。
8. **长度要管**：渐进加长 + 适度惩罚，目标是「尽量短却答对」，同时保留长上下文能力。
9. **中间检查点与开放 traces 比再发一个排行榜分数更值钱**（MiMo、OpenThoughts 3、Olmo 3）。
10. **组织配方在变**：从单一长 RL，到 **多教师 on-policy 蒸馏合炉**；agent/tool 环境正在改写「什么叫默认后训练」。
11. **预训练/midtraining 仍定天花板**：别幻想纯 RL 拯救数学代码营养不良的基座。
12. **库会换**：veRL/TRL → slime/SkyRL 只是快照；选能支撑 **长 rollout + async + 工具环境** 的栈。

---

## 31. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / ASR | 笔记采用 |
| --- | --- | --- | --- |
| 幻灯片页数 | 页脚 **Lambert n/42**；PDF **42** 页 | — | **42** |
| 视频时长 | yt-dlp **2720 s** = 45:20 | 描述章节至 42:42+ | **2720 s** |
| 上传日 | YouTube **20260615** | — | **2026-06-15** |
| 播放列表序号 | 任务指定 **index 8** | — | **8** |
| Open-Reasoner-Zero 日期 | 内容页 **Feb. 18, 2025** 首发；**Mar. 31** 扩展；时间线卡点或标 Mar 31 | ASR 混「一个月后」 | **以内容页 Feb 18 + Mar 31 扩展为准**；时间线图 **以屏幕为准** |
| MiMo 预训练 tokens | 屏幕 **25T** | — | **25T** |
| Olmo 3 RL 规模 | 口播 ~**200 GPU × ~1 month** | ASR「200 GPUs」 | **口播数字**；细节以 Olmo 报告/另场 talk 为准 |
| Learner 空闲 / 推理倍数 | 屏幕 **~75%** 空闲，推理 **5–14×** 训练算力 | — | **以屏幕为准** |
| Nemotron 3 Nano 规模 | 屏幕 **31.6B / ~3.2B active** | ASR「30B / 3B」 | **以屏幕为准** |
| MiMo-V2-Flash MoE | 屏幕 **309B/15B** | — | **以屏幕为准** |
| GLM-4.5 | 屏幕 **355B / 32B active** | — | **以屏幕为准** |
| Yann LeCun / NeurIPS | 屏幕正确 | ASR：Yan Lun / Nurup’s | **Yann LeCun / NeurIPS 2016** |
| DeepSeek / Kimi / Qwen / Xiaomi | 屏幕正确 | ASR：DeepC、Kimmy、Quen、Xiai | **以屏幕为准** |
| Olmo | 屏幕 **Olmo** | ASR：Elmo / OMO / Umbo | **Olmo** |
| CISPO / DAPO | 屏幕 | ASR：sysbow / Dopp | **CISPO / DAPO** |
| veRL / SkyRL / vLLM | 屏幕 | ASR：veril / skyl / VLM | **veRL / SkyRL / vLLM** |
| RLHF / RLVR | 屏幕 | ASR：RHF 等 | **RLHF / RLVR** |
| MiniMax 图注 | 口播称将改课件 caption | “improve this caption” | **以课程站更新后 PDF/HTML 为准** |
| 字幕来源 | yt-dlp 英文自动字幕成功（需 deno） | TubeAlfred **0 credits** | **YouTube ASR via yt-dlp** |

---

## 32. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=o4AB5xHIDdM |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集幻灯片 HTML | https://rlhfbook.com/teach/course/lec5-chap7/ |
| 本集 PDF | https://rlhfbook.com/teach/course/lec5-chap7/slides.pdf |
| 课程主页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 书中 Chapter 7 | https://rlhfbook.com/c/07-reasoning |
| 代码入口 | https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| Discord | https://discord.gg/yz5AwK4gBR |
| Colloquium | https://github.com/natolambert/colloquium |
| 讲者站 | https://natolambert.com/ |
| Interconnects | https://www.interconnects.ai/ |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
