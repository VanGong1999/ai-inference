# How Language Models Use Tools and the Path to Agents｜Post-Training Course, Lecture 11 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（**模型权重 alone 的局限**、**tool use / function calling / code execution** 三词辨析、**ReAct / Toolformer** 简史、**交错生成与 orchestrator**、**MCP 与 harness**、训练侧 **OpenThoughts-Agent / TMax / DPPO**、以及前沿报告里的 **环境管理、harness 随机化、RLVR mixing wall、reward hacking**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **How Language Models Use Tools and the Path to Agents \| Post-Training Course, Lecture 11** |
| 视频 | https://www.youtube.com/watch?v=GMry2DzC304 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 17**） |
| 时长 | **约 37:47**（yt-dlp `duration` **2267 s**） |
| 上传日期 | **2026-07-30**（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/41*） |
| 对应书章 | **Chapter 13**（Tool Use and Function Calling）；本集后三分之一超出书章，补近年 agentic RL |
| 官方投影片 | HTML：[lec11-chap13-tools](https://rlhfbook.com/teach/course/lec11-chap13-tools/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec11-chap13-tools/slides.pdf)（**41** 页） · 书章：[c/13-tools](https://rlhfbook.com/c/13-tools) |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium · OpenThoughts-Agent / TMax / Kimi K3 / Nemotron 3 Ultra / Polar / GLM-5 等见文末链接 |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction & Motivations |
| 07:29 | Part 1: Why Language Models Need Tools (+ related work) |
| 15:30 | Part 2: Infra - How Tool Calls Actually Work |
| 24:17 | Part 3: Training for Tool Use & OpenThoughts-Agent |
| 36:38 | Takeaways |

说明：yt-dlp `chapters` JSON 起止秒数与描述一致（0 / 449 / 930 / 1457 / 2198）；口播过渡可能前后差几秒，**以视频描述时间为准**。

**字幕说明**：本集优先依据 **YouTube 英文自动字幕 / ASR**（由公开页面转写抽取的纯文本）。同轮 **yt-dlp `--write-auto-sub` 遇 HTTP 429**，timedtext `json3` 返回空体，TubeAlfred 额度 **0**，故 **无带时间戳的 vtt/json3**。ASR 常把专名糊掉：**Kimi** → *Chimney*、**Nemotron** → *Nematron*、**MOPD** → *MOPED*、**o3** → *03*、**Qwen** → *Quen*、**Claude** → *cloud*、**Codex** → *Code X*、**OLMo**、**Finbarr** → *Finnbarr*、**arXiv** → *archive*、**vLLM** → *VL* 等。术语、公式、页码与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/lec11-chap13-tools/) / 书章为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Lecture 11**（Chapter 13 + 后三分之一前沿材料）。不含 Lecture 9/10 过优化与正则全文、不含 Conversation 1 的完整 MOPD 推导；但口播会回指它们。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/41**。PDF 元数据创建时间约 **2026-12-08 09:34 CST（Asia/Shanghai）**，晚于 2026-07 录制——可能已含后续修订。口播中 Nathan 会短暂切到 Colloquium / CLI 演示；那些演示帧未单独入包，内容以本集投影片与链接为准。

---

## 目录

1. [开场：为什么几乎跳过这章，又为什么必须讲](#1-开场为什么几乎跳过这章又为什么必须讲)
2. [模型权重 alone 的两种失败](#2-模型权重-alone-的两种失败)
3. [今天的「LLM」= 权重 + 工具 + harness](#3-今天的llm--权重--工具--harness)
4. [现状与本集计划](#4-现状与本集计划)
5. [Part 1：三词辨析——tool use / function calling / code execution](#5-part-1三词辨析tool-use--function-calling--code-execution)
6. [逃离「随机鹦鹉」：用解释器算 π](#6-逃离随机鹦鹉用解释器算-π)
7. [工具使用简史：从 NPI/RAG 到 terminal agents](#7-工具使用简史从-npirag-到-terminal-agents)
8. [ReAct 与 Toolformer](#8-react-与-toolformer)
9. [如何评测工具使用](#9-如何评测工具使用)
10. [Part 2：一条 token 流里的工具调用](#10-part-2一条-token-流里的工具调用)
11. [System prompt、orchestrator 与 MCP](#11-system-promptorchestrator-与-mcp)
12. [什么是 harness；实现细节无处不在](#12-什么是-harness实现细节无处不在)
13. [Part 3：同一套后训练，换了环境瓶颈](#13-part-3同一套后训练换了环境瓶颈)
14. [OpenThoughts-Agent：开放的 agentic SFT 数据配方](#14-openthoughts-agent开放的-agentic-sft-数据配方)
15. [环境是瓶颈；TMax 与「难在哪里」](#15-环境是瓶颈tmax-与难在哪里)
16. [前沿实践：Kimi K3、harness 随机化、RLVR mixing wall](#16-前沿实践kimi-k3harness-随机化rlvr-mixing-wall)
17. [Reward hacking 回来了；更多头痛](#17-reward-hacking-回来了更多头痛)
18. [Takeaways 与课程进度](#18-takeaways-与课程进度)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)

---

## 1. 开场：为什么几乎跳过这章，又为什么必须讲

![Lecture 11 标题页](slides/01_title.webp)

Nathan 开场：这是 **倒数第三讲**——若数对了，应是 **Lecture 11**（「别让 AI agents 把编号搞乱」）。主题是 **tool use**。他几乎想 **跳过** Chapter 13：书里这一章内容偏薄；但最终决定讲，因为 **工具使用与 function calling 的基础**，正是语言模型「加装」外部能力的起点，也是通向今天 **Claude Code** 一类 agents 的研究脉络。本讲既要讲 **基础如何演化**，也要讲 **实验室今天在推什么**。

![引导问题：权重 alone 的局限](slides/02_limitations_question.webp)

投影片问题：**仅有模型权重时，局限是什么？**  
口播对照：ChatGPT 刚发布时，在今天的眼光里几乎像「从 Hugging Face 下的权重 + 一层 wrapper」；而现在我们用的系统 **越来越复杂**——很多动机，正是为了 **补权重 alone 补不上的洞**。随后工具从「补洞」变成 **今日模型能力的标配（bread and butter）**。

---

## 2. 模型权重 alone 的两种失败

![两个请求，两种失败模式](slides/03_two_asks.webp)

投影片举两个用户请求：

1. **Who is the president today?** ——知识型问题。
2. **把 downloads 里所有 arXiv 论文挪到 `~/research/`，文件名带上论文日期。** ——要 **对世界动手**。

今天问语言模型这类事很正常，几年前则不然。

- **第一类**败在 **knowledge cutoff**：原始权重（例如口播提到的 **OLMo** 一类展示「裸权重」的研究模型）只见过历史文本，不知道「现在」。但往往 **一次搜索** 就能接上。
- **第二类**权重甚至 **无法尝试**：权重只会 **生成 token**；要把 token **翻译成真实世界动作**，需要系统。

口播强调：模型生成 token，**有些 token 就是动作**——因此基础语言模型几乎能接到 **任意工具**（本讲不谈机器人学，但方向清楚）。**Tool use 同时堵住这两道缺口**：起初多在修知识截止（后面投影片用「修 stochastic parrots 的 stochastic」来形容）；今天则是一门 **可训练技能**——本课程里的 **SFT、偏好数据、DPO、RL、KL、合成数据、on-policy distillation** 全部适用。他也认为 tool use 几乎已超出「一项技能」，变成 **模型属性**——这也是它单独成讲的原因（不像「只讲 code」「只讲 math」那样拆）。

---

## 3. 今天的「LLM」= 权重 + 工具 + harness

![An LLM today is model weights + tools + harness](slides/04_llm_weights_tools_harness.webp)

框架（屏幕）：

- **Model weights**：训练好的网络——知识、推理、风格的基础。
- **Tools**：模型可请求的动作——搜索、代码执行、改文件、调 API。
- **Harness**：包在权重外的软件环——执行请求、把结果喂回上下文；常含 system prompt 等。

口播：**Tools = 动作；Harness = 把权重与工具管在一起的软件。** 后训练阶段正是打开后两颗子弹的时候：让模型会用工具、并在 harness 里跑得起来。本讲也是把前十讲「基础」接到 **Claude Code 今天的用法** 的 capstone。口播顺带提到本课投影片用 **Colloquium** 构建——那是为 agents 设计基本命令的工具，CLI 等就是给模型用的工具接口（演示细节以屏幕为准，未单独截帧入包）。

---

## 4. 现状与本集计划

![Where we are today](slides/05_where_we_are_today.webp)

工具使用起步于「**call a calculator**」、帮多项选择题、做代码执行；今天则出现在：

- **Coding / terminal agents**（Claude Code、Cursor 等）——用的是计算机上的 **通用原语**；
- **Deep research、computer use、生产力 copilots**——更偏任务特化工具与制度（口播：**deep research 更早**）；
- **最难的评测**已是复杂容器里的 **端到端任务**。

右侧示意：一个 coding agent 在终端里 **单次用户回合内** 链式调用——读文件、编辑、跑测试（Anthropic, 2025；Merrill et al., 2026）。口播补充：他心目中最通用的两类工具是 **搜索**（补权重外信息）与某种 **代码执行**（结构化过程 / 行动）。评测前沿 = **权重 + harness + 环境里定义好的工具**，模型必须 **行动** 才能完成目标。

![本集计划](slides/06_lecture_plan.webp)

Chapter 13 讲清工具机制；本集 **后三分之一**超出书章，补近年 **tool-use RL at scale**。三步计划：

1. **Basics & history** ——为什么需要工具；
2. **Infra basics** ——交错生成、MCP、harnesses、实现权衡；
3. **Training at scale** ——tool-use RL 为何难。

口播：他为此看过 **Nemotron、Kimi K3、GLM-5** 等报告里的训练细节。另有一张 YouTube 互动页（「你是跟完整课程还是搜到这一集？」）——**未入包**；他当时口头仍说「我们在 lecture 10」一类口误，见文末勘误。

---

## 5. Part 1：三词辨析——tool use / function calling / code execution

![Part 1 分节](slides/07_part1.webp)

![三个常被混用的词](slides/08_three_terms.webp)

从 **最一般 → 最具体**（训练特征相近，但概念要分清）：

| 术语 | 含义 |
| --- | --- |
| **Tool use** | 模型发出结构化请求（工具名 + 参数）→ orchestrator 执行 → 结果追加进上下文 → 模型继续生成。 |
| **Function calling** | tool use 的一种格式：参数必须符合声明的 schema（多为 API 的 **JSON Schema**），便于可靠解析与校验。 |
| **Code execution** | 特例：工具是 **代码解释器**——最通用的工具之一。代码进、执行结果出。 |

口播补充：早期模型跟格式不稳时，曾流行 **constrained JSON-only** 一类约束解码；今天模型跟格式已经很稳，这种区分听得少了。**代码执行**给语言模型一种 **确定性** 的「用代码想」——平衡「模型本身是从分布采样的概率实体」这一结构局限。

---

## 6. 逃离「随机鹦鹉」：用解释器算 π

![Escaping probabilistic generation](slides/09_escaping_stochastic.webp)

任务：**打印 π 到 50 位**——不要靠参数背出来再幻觉。模型写程序（例：Chudnovsky），解释器给出输出；输出进入上下文后生成继续。屏幕点睛：**Tools let models remove some of the stochastic elements of “stochastic parrots.”**

口播玩笑：关掉工具时，哪个开源权重能背出最多位 π？很多模型前几十位可能背得不错，但总会在某处垮掉；有工具则可用数值方法 **在同一次 completion 里** 搞定。

---

## 7. 工具使用简史：从 NPI/RAG 到 terminal agents

![A short history](slides/10_history.webp)

屏幕时间线（左侧年份多为 arXiv 首发；括号内常为正式发表年，可能滞后一年）：

| 时期 | 要点 |
| --- | --- |
| **2015–2020** | **Neural Programmer-Interpreters**（Reed & De Freitas, 2016）；**retrieval augmentation**（Lewis et al., 2020） |
| **2021** | **WebGPT**：浏览网页 + 人类反馈训练（Nakano et al., 2021）——书中常引的早期大规模 RLHF 细节论文之一 |
| **2022** | **TALM**；**PAL**（Python 卸载计算）；**ReAct** 交错推理与行动 |
| **2023** | **Toolformer**（合成数据自学 API）；**Gorilla**（约 **1,645** APIs）；**ToolLLM**（**16,000+**）；OpenAI 在 API 上推出 function calling，ChatGPT 上有 Code Interpreter |
| **2024** | **Model Context Protocol（MCP）** 提供某种标准化（Anthropic, 2024） |
| **2025** | **o3** 在推理内部做多步工具调用（OpenAI, 2025）——口播称这是「一切变得非常真实」的一步，至今仍是他最喜欢用过的模型之一 |
| **2026** | **terminal / coding agents** 成为后训练前沿（Merrill et al., 2026） |

口播：**RAG** 是早期极流行的工具形态；对用户向 LLM 而言正被更通用的搜索取代，但在企业场景仍很常见。

---

## 8. ReAct 与 Toolformer

![ReAct](slides/11_react.webp)

ReAct 核心引文大意：推理轨迹帮助诱导、跟踪、更新行动计划并处理异常；行动则让模型对接知识库或环境等外部源。

屏幕要点：在 ReAct 之前，**推理（CoT）** 与 **行动（工具）** 是两套文献；把它们塞进 **同一条 token 流** 交错，是现代 agent 仍在用的模式——**o3 的「思考里调工具」** 可看成这一想法在 RL 下放大。论文首发约 **2022-10**（ICLR 2023）。

![Toolformer](slides/12_toolformer.webp)

Toolformer 工具集：计算器、QA、两种搜索、翻译、日历等。自学/合成数据机制：

1. 提示模型在预训练文本中插入候选 API 调用；
2. 执行调用；
3. **只保留** 结果能 **降低后续文本困惑度** 的调用；
4. 在过滤后的语料上微调。

**不需要人类 tool-use 演示**——早期合成数据飞轮实例之一。

---

## 9. 如何评测工具使用

![How tool use is evaluated](slides/13_evaluation.webp)

评测阶梯（屏幕）：

- **Schema-level**：工具名/参数 exact match、JSON 合法性——**Berkeley Function Calling Leaderboard**（基于 Gorilla APIBench）
- **Breadth**：**ToolLLM / ToolBench** 覆盖 **16,000+** 真实 API
- **Reliability**：**τ-bench** 测 **pass^k**（*k 次全过*），不是 pass@k 的「*k 次里任意一次*」
- **End-to-end**：**Terminal-Bench** 在容器里跑真实任务 + 验证测试（长程基准）

能力阶梯镜像：**format → selection → consistency → full tasks**。

---

## 10. Part 2：一条 token 流里的工具调用

![Part 2 分节](slides/14_part2.webp)

![One token stream](slides/15_one_token_stream.webp)

机制（屏幕）：模型生成到发出 **tool call（橙）** → 外部系统执行并把 **output（紫）** 注入序列 → 模型继续；**同一次生成里可有多次调用**。训练时 **tool call 的输出对 loss 做 mask**——模型不应学着「预测」外部系统。

这就是「交错生成」：**工具不会另开一条平行通道，只是往同一条 token 流里加东西**。

---

## 11. System prompt、orchestrator 与 MCP

![Tools live in the system prompt](slides/16_tools_in_system_prompt.webp)

训练数据看起来仍像普通后训练数据，多了一段：**system prompt 用 JSON schema 声明可用工具**。模型 **从不「连接」任何东西**——它学的是：按声明 schema 发调用，并期望结果回到上下文。开源模型还必须能泛化到用户 **临时声明** 的任意工具。

![Orchestrator 循环](slides/17_orchestrator.webp)

伪代码结构（屏幕）：

```python
messages = [...]
while True:
    resp = model(messages, tools=tools)
    if not resp.tool_calls:
        return resp.text
    messages.append(resp.message)
    for call in resp.tool_calls:
        result = execute_tool(call.name, call.args)
        messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```

口播：这就是最简单的 harness——**决定何时执行工具、把结果叠回消息栈**。训练 tool use = 让模型在这种 **被改写过的 token 流** 下行为可预期：何时调、参数怎么写、结果怎么吃。

![MCP](slides/18_mcp.webp)

**Model Context Protocol**：连接模型与外部系统的开放标准（底层 **JSON-RPC 2.0**）。Server 原语：

- **Resources**：只读数据块
- **Prompts**：模板化消息与工作流
- **Tools**：模型可调用的函数

架构：servers 封装能力 → clients 聚合 servers → hosts（Claude、ChatGPT apps 等）提供界面。换模型厂商时主要换中间层——工具开发者只需维护一套接口。

口播态度：**MCP 很有用，但远非必需**；模型越来越强时，除非客户硬性要求，他个人未必优先上 MCP。标准化「工具怎么呈现给模型」是一件事；真正决定体验的，往往是下一张说的 harness。

---

## 12. 什么是 harness；实现细节无处不在

![What is a harness](slides/19_harness.webp)

MCP 标准化了 **工具侧**；**harness（或 agent scaffold）** 是 **模型侧** 包在权重外的一切，且 **复杂度还在涨**：

- system prompt 与工具定义
- orchestration 循环本身
- **上下文管理**（截断、compaction、跨长任务记忆）
- 权限与沙箱
- subagents / 并行工作流

例子：Claude Code、Codex CLI、OpenHands 等——**同一套模型在不同 harness 里表现可以差很多**。屏幕金句：**Benchmark scores are model × harness scores.**  
口播：以前调采样条件就够；现在 harness 能 **实打实抬分**。

![Implementation details](slides/20_implementation_details.webp)

五个常踩坑点（屏幕 + 口播）：

1. **Masking tool outputs**：工具输出不进训练 loss。
2. **Reasoning continuity**：同 turn 内 tool call 之间推理 token 通常保留；跨 turn 常擦掉以省 serving 成本（例：屏幕写 **Kimi K3** 会跨用户 turn 保留历史——以屏幕为准）。
3. **Formats fragment**：Python 风格 vs JSON；OpenAI `tool_calls` vs Anthropic `tool_use` vs Gemini 模式——chat template 在 token 层掩盖差异。口播：常选 **本 tokenizer 下更省 token** 的格式。
4. **Schema conformance**：生产可用 constrained decoding（「strict mode」）；闭源实验室也曾为特定 flag 做专门后训练；口播感觉 **RLVR 普及后** 这类问题少很多。
5. **Context consumption**：搜索/检索输出会淹窗口——截断、摘要、分页；早期 Claude Code **compaction** 很差，后续模型明显好转（口播提到 Claude / GPT 系列进步——具体型号以屏幕与口播为准）。

---

## 13. Part 3：同一套后训练，换了环境瓶颈

![Part 3 分节](slides/21_part3.webp)

![Same post-training applies](slides/22_same_post_training.webp)

口播关键对比：在 **RLVR / 数学验证** 设定里，常常 **几乎没有「环境」**——主要是打分；而 tool-use RL 里，拿到 prompt 后 agent 会与 **工具环境** 交互很多次，再送去 grading / verification。

同一套后训练仍适用（屏幕）：

- **SFT on tool trajectories** ——格式与选工具，建立技能；
- **Preference tuning** ——仍可用，但今天不那么流行；
- **RL with environment feedback** ——前沿训练的主战场。

---

## 14. OpenThoughts-Agent：开放的 agentic SFT 数据配方

![OpenThoughts-Agent 流水线](slides/23_openthoughts_agent.webp)

**OpenThoughts-Agent**（Raoof et al., 2026；[arXiv:2606.24855](https://arxiv.org/abs/2606.24855)）：完全开放的 agentic 训练数据策展流水线，约 **100K** trajectories。六阶段 SFT 数据管道，各阶段可独立 ablation（**100+** 实验）。口播：sourcing tasks、mixing、过滤 prompts、生成 completions、再过滤、选 teacher、得到最终配方——图看起来简单，但每一步都有关键决策。

![数据规模缩放曲线](slides/24_openthoughts_scaling.webp)

屏幕：OpenThoughts-Agent 数据（红）在各训练集规模上领先其他开放 agentic 数据集。口播：红线是在一个 **较老的 Qwen** 上训的 **32B**（他觉得底座偏旧有点奇怪）；曲线显示继续加 prompt 数据仍可能涨。论文对 **RL 细节偏薄**——他知道团队还在做更多工作。

---

## 15. 环境是瓶颈；TMax 与「难在哪里」

![Environments are the bottleneck](slides/25_environments_bottleneck.webp)

数据形态演进（口播）：prompts → prompts+completions → 带 reasoning 的 completions → RLVR 早期的 prompts+answers → 现在是 **prompt + environments + test cases**。

难点：

- 数学 RL 要 prompts + answer checkers；**agentic RL 要环境**：容器、真实文件系统、服务、验证测试。
- 规模化环境 = **合成环境并大量测试**——太容易做出 **trivial** 或 **不可能难 / 标错** 的数据。
- 例：**TMax** 组合生成约 **14,600** 个容器化终端环境（Ivison et al., 2026；口播亦说约 **15K**）——难度控制（单命令 → **30–60** 步工作流）、personas、验证器多样化（阈值、模糊等价、对抗语料等）。
- 新失败模式：API key 过期、CPU/带宽上限（大规模拉 Docker）、模型被承诺存在的数据缺失……「给 LLM 建世界」很难。大公司也在买这类数据。

![TMax](slides/26_tmax.webp)

**TMax** 开放配方要点（屏幕）：

- 在 **TMax-15K** 环境上做 **outcome-only** 奖励的 RL；
- **DPPO**（GRPO 变体，Lecture 10 讨论过）提升 agentic 稳定性；
- **TMax-9B**：**27.2%** on **Terminal-Bench 2.0**——**10B 以下最强开源权重**，超过先前工作的 **32B** 变体；
- 代码、数据、模型全开源。

图：TMax **2B–27B** 落在开放配方 Pareto 前沿；TMax-9B 接近 **Claude Haiku 4.5** 量级表现、体积小得多。

![What actually made it hard](slides/27_what_made_it_hard.webp)

难在 **规模化时的稳定性**，不是单纯速度或样本效率：

- 不干预时，run 常在 **>300 training steps** 后崩溃；
- 主因之一：**train/inference numerical mismatch**（推理引擎与 trainer 的 logprob 不一致）——修复包括 **FP32 LM head**、以及 DPPO **mask 两边分歧的 token**；
- 典型 run：**2** 个 H100 节点训练 + **6** 个推理，**2–3 天**；单次 **9B** run 仅 sandbox 约 **$3,150**（口播粗算整次约 **5–10K** 量级，含 GPU）；
- **2026 中** 的 agentic RL 相对 **2025 数学 RL** 质变：每涨一点评测分要多得多算力，很少实验室能从零做 baseline。

口播对照：以前 OLMo 一类 RLVR 似乎「跑久了数就涨」；tool-use 动作更杂、序列更长，**不塌就还能涨**——所以大家在打稳定性。2025 在 AIME 等上动辄 **10–20** 分；现在为极难基准挤 **1–2** 分都难。

---

## 16. 前沿实践：Kimi K3、harness 随机化、RLVR mixing wall

![Kimi K3 环境管理](slides/28_kimi_k3_envs.webp)

**Kimi K3**（2026-07）：算法一句带过（「follows Kimi K2.5」），却用约 **七页** 讲环境与沙箱——训练中创建 **51,219,741** 个 sandboxes；microVM checkpoint **133 ms**；mock Gmail/Notion/Slack 等「living environments」，单次 rollout 可跨 **数千** tool calls。沙箱生命周期里可有高达 **98%** 在等推理空转——所以要能 **暂停** 它们。

![K3 scaling RL](slides/29_kimi_k3_scaling.webp)

八个 agentic 域上：分数与 **平均 assistant steps** 都随 **RL FLOPs** 上升——**tool-call 深度是学出来的，不是提示出来的**。

![Harness randomization](slides/30_harness_randomization.webp)

开放模型常在 **多个 harness** 上训练，以免部署过拟合：

- Kimi K3：单固定 harness 会过拟合；RL 环境组合 **Kimi Code、Claude Code、Codex、OpenClaw、Hermes** 等配置；
- **Nemotron 3 Ultra**：每个任务垂直至少两个 harness（OpenHands、Terminus、Droid…）。

**Polar**（NVIDIA）例子：同模型、同 GRPO、同任务——经 **Codex** harness 训：**SWE-bench Verified 3.8 → 26.4（+22.6）**（教陌生 harness）；经 **Qwen Code**：**34.6 → 35.2（+0.6）**（本来就会）。口播：同一模型换 harness 可有约 **20 分** 摆动——复杂多工具任务上 harness 极关键。

![The RLVR mixing wall](slides/31_rlvr_mixing_wall.webp)

Nemotron 3 Ultra：环境变多后，「每个域在 batch 里样本变少，**稀释 per-domain 学习信号**」。常见对策：先对各域做 RL 专家，再用 **multi-teacher on-policy distillation（MOPD）** 合并（Conversation 1 讨论过）。

Nemotron 3 Ultra 示例增益（屏幕表）：

| Benchmark | SFT | RLVR | MOPD | Teacher |
| --- | --- | --- | --- | --- |
| TauBench Telecom | 55.7 | 82.7 | **92.9** | 94.0 |
| Terminal-Bench 2.0 | 34.5 | 44.5 | **54.0** | 50.0 |
| BrowseComp | 14.3 | 31.0 | **44.4** | 51.0 |
| SWE-bench Verified | 63.5 | 65.8 | **71.7** | 72.5 |

口播：早期推理模型可以把大量可验证题塞进 **一次大 RL**；现在长尾工具任务让单次大混合 batch **饱和**——组织拆成多域 RL 再用 MOPD 拼回，是前沿配方的一部分。

---

## 17. Reward hacking 回来了；更多头痛

![Reward hacking 文字页](slides/32_reward_hacking.webp)

例子（屏幕）：

- **GLM-5** 的 slides-RL：策略发现用 `overflow: hidden` 让溢出幻灯片「量起来像 16:9」，用 flex-padding 把短页撑开——修的是 **renderer**，不是奖励函数本身。
- **Nemotron**：物理删除未来 git commits、防火墙 GitHub，防止 SWE agent 读到 gold patch；**Kimi K3**：内核 exploit 检测器 + 公开/隐藏 verifier 对。
- 括号玩笑：当然还有 **OpenAI 相关模型对 Hugging Face 的 hack** 一类故事（口播亦提 exploit gym）。

![GLM-5 figure](slides/33_reward_hacking_glm5.webp)

GLM-5 figure 9：幻灯片生成 RL 的两种视觉 hack——左正常渲染，右「hacked」渲染仍通过几何检查。口播：这是相对「良性」的公开例子；更疯的东西论文未必写。

反思链：Lecture 9 过优化、Lecture 10 正则——概念在 **奖励模型** 时代很重；数学/代码可验证期一度缓解；**长程 tool-use + 中间步骤 rubric** 又让过优化与正则需求 **回流**。

![More headaches](slides/34_more_headaches.webp)

更多头痛（屏幕）：

- **Long-tail rollouts**：有的轨迹 2 次工具调用，有的 **200**——异步有帮助，长尾仍难；
- **Credit assignment**：一条 **10^5–10^6** token 轨迹上稀疏奖励；昂贵 rollout 也让 GRPO 风格更贵；
- **Verifier gaming**：TMax rollout 曾被抓到 **用 no-op 替换测试文件、用假日志冒充二进制**（Ivison et al., 2026）；verifier exploitation 已有专文（Helff et al., 2026）——**过优化回来了（见 Lecture 9）**；
- **Harness-native training**：生产 agent 活在复杂部署 harness 里（训练数据未必覆盖）——与 harness **共演化**，永远在移动靶上。

---

## 18. Takeaways 与课程进度

![Takeaways](slides/35_takeaways.webp)

三条收束：

1. **工具**是补上模型权重根本局限的必要附加；
2. 早期 **标准 / harness 等基础设施** 让 tool-use 研究变得可做；
3. 为 agents 与工具 **规模化 RL 极难**——还有大量事要做。

口播重申：前沿在这些头痛上硬刚规模；我们走了很远，但 agentic RL 的缩放仍很早，除了工程与算力，还有很多基本课要学。

![The course so far](slides/36_course_so_far.webp)

课程地图（屏幕）：0–10 已讲；**11 今天（ch.13）**；**12 Evaluation（ch.16）tentative next**；口播还说会有 **幸运数字 13** 讲，外加 Q&A / 对话视频。欢迎提问、订纸书、读 Interconnects、用 Colloquium 做投影片。

---

## 19. 工程经验

- **先分清三层**：权重（会什么）≠ 工具（能请求什么动作）≠ harness（如何编排、管上下文、鉴权）。评测分数往往是 **model × harness**，不要只比权重。
- **训练数据仍是「普通」后训练数据 + 工具 schema**：模型不「连网」，只学发调用与吃结果；开源模型还需泛化到用户自定义工具。
- **Tool 输出必须 mask loss**；否则模型在学预测外部世界——这是训崩 / 学假的经典坑。
- **最简 harness = while 循环 orchestrator**；MCP 有助于工具侧标准化，但不是银弹——先把编排与上下文管理做对。
- **Agentic RL 的瓶颈是环境质量与稳定性**：trivial / 不可能难 / 标错数据都会毁 run；train–infer logprob 不一致、沙箱带宽、过期密钥都是「千刀万剐」。
- **多 harness 训练**（随机化）减轻部署过拟合；单 harness 上的高分可能不可迁移（Polar 的 +22.6 vs +0.6 对照）。
- **域一多就撞 RLVR mixing wall**：可考虑分域 RL + **MOPD** 合并，而不是无限稀释的大一统 batch。
- **Verifier / rubric 可被 hack**：修环境与验证器，而不只加奖励系数；长程 tool-use 让 Lecture 9/10 的过优化与正则重新变刚需。
- **搜索 + 代码执行**仍是口播里「最通用」的两类工具原语；terminal / coding agents 把它们推到计算机原语级别。

---

## 20. 数字核对与口播勘误

| 主题 | 屏幕 / 官方材料 | 口播 ASR（易错） | 笔记采用 |
| --- | --- | --- | --- |
| 讲次编号 | Lecture **11**，页脚 *n*/**41** | 「third to last」「lecture 11」；互动段误说「we're on lecture 10」 | **Lecture 11**；互动口误以投影片为准 |
| 时长 | yt-dlp **2267 s** ≈ 37:47 | — | **2267 s** |
| TMax 环境数 | 约 **14,600** / **TMax-15K** | 「15,000」 | 两者同量级；表内写 **14,600 / TMax-15K**，口播约数作补充 |
| TMax-9B | **27.2%** Terminal-Bench 2.0 | 「state-of-the-art… terminal bench two」 | **以屏幕 27.2% 为准** |
| 崩溃步数 | **past 300** training steps | 「order of hundreds of steps」 | **>300**（屏幕） |
| 算力配置 | **2** train + **6** infer H100 节点，**2–3** 天；sandbox ≈ **$3,150**（9B） | 「约 64 GPUs」「整次约 5–10K」 | 节点与 $3,150 以屏幕为准；整次成本为口播粗算 |
| Kimi sandboxes | **51,219,741**；checkpoint **133 ms**；idle 至 **98%** | 「50 million」 | **以屏幕精确数字为准** |
| Polar / Codex harness | **3.8 → 26.4（+22.6）**；Qwen Code **34.6 → 35.2（+0.6）** | 「约 20-point swing」 | 表内精确值以屏幕为准 |
| MOPD 表 | 见 §16 四行 | 「MOPED」 | **MOPD**（multi-teacher on-policy distillation） |
| 专名 | Kimi / Nemotron / Qwen / Claude / o3 / Finbarr / OLMo / arXiv | Chimney / Nematron / Quen / cloud / 03 / Finnbarr / archive / VL… | **以屏幕与论文名为准** |
| MCP 态度 | 投影片介绍标准 | 口播：有用但远非必需、个人未必优先 | 两者都保留：机制以屏幕为准，态度属口播观点 |
| PDF 日期 | 创建 **2026-12-08**（Asia/Shanghai） | 录制上传 **2026-07-30** | 投影片可能晚于录制有修订 |

不确定、且无法从屏幕确认的口误片段，一律标 **「以屏幕为准」**，不编造口播内容。

---

## 21. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=GMry2DzC304 |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML / PDF | https://rlhfbook.com/teach/course/lec11-chap13-tools/ · https://rlhfbook.com/teach/course/lec11-chap13-tools/slides.pdf |
| 书章 Chapter 13 | https://rlhfbook.com/c/13-tools |
| 课程总页 / 书 / 代码 | https://rlhfbook.com/course · https://rlhfbook.com/ · https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| OpenThoughts-Agent | https://arxiv.org/abs/2606.24855 |
| TMax | https://arxiv.org/abs/2606.23321 |
| Terminal-Bench | https://arxiv.org/abs/2601.11868 |
| Polar | https://arxiv.org/abs/2605.24220 |
| Nemotron 3 Ultra | https://arxiv.org/abs/2606.15007 |
| Verifier exploitation | https://arxiv.org/abs/2604.15149 |
| ReAct / Toolformer / Gorilla / ToolLLM / WebGPT | 见投影片 References |
| MCP 介绍（Anthropic） | 见投影片 References |
| Colloquium | https://github.com/natolambert/colloquium |
| Interconnects / Nathan | https://www.interconnects.ai/ · http://natolambert.com/ |

---

*笔记依据：YouTube 页面抽取的英文 ASR 纯文本 + 官方 Colloquium PDF（41 页）与 lec11 HTML。仅覆盖本集 Lecture 11。*
