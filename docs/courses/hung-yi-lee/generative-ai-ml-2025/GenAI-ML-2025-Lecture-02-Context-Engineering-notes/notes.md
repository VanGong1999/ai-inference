# 【生成式人工智能与机器学习导论 2025】第 2 讲：上下文工程 (Context Engineering) — AI Agent 背后的关键技术

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `lVdajtNpaGI`](https://www.youtube.com/watch?v=lVdajtNpaGI)（约 1:50:08；媒体时长 ≈6607 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)  
> **官方投影片**：[Agent.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Agent.pdf)  
> **相关延伸**：[一堂课搞懂 AI Agent 的原理](https://youtu.be/M2Yg1kwPpts)（可先或后看，角度不同）  
> **前序**：第 1 讲建立「语言模型=接龙」；**本文只整理本支第 2 讲**。

**字幕说明**：YouTube 提供 **`zh-TW`** 字幕轨（yt-dlp 标注为 `zh-TW`，非仅列在 automatic captions 时那种含糊轨）。按**人工／课程侧字幕**质量处理，但仍可能有个别错字；专有名词、数字、论文链接以**课堂画面／官方 Agent.pdf**为准。若口播与屏幕冲突，标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体可保留引号或统一转写。英文术语、公式、代码、URL、官方名保留原文。

---

## 目录

1. [开场：什么是 Context Engineering](#1-开场什么是-context-engineering)
2. [改 f 还是改 x：本讲只改输入](#2-改-f-还是改-x本讲只改输入)
3. [Context Engineering vs Prompt Engineering](#3-context-engineering-vs-prompt-engineering)
4. [大纲三部分](#4-大纲三部分)
5. [Context 里要有什么：User Prompt](#5-context-里要有什么user-prompt)
6. [In-context Learning 与 Gemini 1.5 神迹](#6-in-context-learning-与-gemini-15-神迹)
7. [System Prompt：以 Claude 公开版为例](#7-system-prompt以-claude-公开版为例)
8. [Dialogue History 与 Long-term Memory](#8-dialogue-history-与-long-term-memory)
9. [外部资料与 RAG](#9-外部资料与-rag)
10. [Tool Use：原理、文字幻觉与 Colab](#10-tool-use原理文字幻觉与-colab)
11. [Computer Use：键鼠也是工具](#11-computer-use键鼠也是工具)
12. [模型自己产生的 Reasoning](#12-模型自己产生的-reasoning)
13. [小结：Context 很长，核心是别塞爆](#13-小结context-很长核心是别塞爆)
14. [为何 Agent 时代特别需要 CE](#14-为何-agent-时代特别需要-ce)
15. [从 LLM 看 Agent：仍是接龙；挑战是输入过长](#15-从-llm-看-agent仍是接龙挑战是输入过长)
16. [长上下文的坑：看不下去、Lost in the Middle、Context Rot](#16-长上下文的坑看不下去lost-in-the-middlecontext-rot)
17. [CE 基本方法：放进去／清出来](#17-ce-基本方法放进去清出来)
18. [招数一：Select（挑选）](#18-招数一select挑选)
19. [招数二：Compress（压缩）](#19-招数二compress压缩)
20. [招数三：Multi-Agent](#20-招数三multi-agent)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)

---

## 1. 开场：什么是 Context Engineering

![标题：一堂课搞懂 Context Engineering](slides/01_title.webp)

![让 AI Agent 成功运行的关键技术](slides/02_agent_key_tech.webp)

第二讲主题是近期很热的 buzzword：**Context Engineering（上下文工程）**。本讲会：

- 介绍 CE 概念，以及它与你熟悉的 **Prompt Engineering** 的异同；  
- 说明在 **AI Agent** 时代，CE 为何是让 Agent **成功运作的关键技术**。

若对 AI Agent 尚无概念，可参考年初机器学习课的导读影片「一堂课搞懂 AI Agent 的原理」（投影片亦链到 https://youtu.be/M2Yg1kwPpts ）。可先看再听本讲，或听完本讲再看——**两堂课角度不同，可互补**。

---

## 2. 改 f 还是改 x：本讲只改输入

![Context Engineering 与语言模型函数 f](slides/03_context_engineering_fx.webp)

![改参数叫训练；本讲改输入](slides/04_change_f_or_x.webp)

第 1 讲强调：语言模型本质是**文字接龙**——给输入 **Prompt \(x\)**，预测下一个 token，整体可看成函数 \(f\)，输出 \(f(x)\)。

若输出不如预期，只能动两边之一：

| 改什么 | 名称 | 说明 |
| --- | --- | --- |
| 改 \(f\) 内部参数 | **Training / Learning（训练／学习）** | 进入模型训练领域；**第五讲之后**才细讲 |
| 改输入 \(x\) | 准备合适输入 | **人人可做**；多数封闭模型你也改不了 \(f\) |

本讲**假设 \(f\) 大体可用**（虽有极限），专注：**如何给合适输入，让 \(f(x)\) 符合预期**。

投影片金句：

> **请注意在这堂课中没有任何模型被训练；这堂课只训练人类。**

---

## 3. Context Engineering vs Prompt Engineering

![Context Engineering vs Prompt Engineering](slides/05_ce_vs_pe.webp)

![Prompt Engineering 关注格式与神奇咒语](slides/06_prompt_eng_focus.webp)

讲者观点：**CE 与 PE 无本质不同**——都是把语言模型输入弄好；有点像早期 Neural Network「臭了」以后改称 Deep Learning——**新瓶装旧酒，听起来更潮**。

但仍有**关注重点**差异：

### 3.1 Prompt Engineering 常让人联想到的

1. **输入格式**：JSON、段落用 `#` 分隔等。模型变强后，**格式重要性下降**——人看得懂的，模型也往往看得懂。  
2. **神奇咒语（magic spells）**：早年输入输出关系莫名其妙时，靠奇怪触发词「榨」出能力。

### 3.2 神奇咒语举例

![GPT-3 上 ways ways 加长回应](slides/07_magic_spell_ways.webp)

![ways 咒语效果柱状图](slides/08_ways_ways_chart.webp)

**GPT-3**（ChatGPT 前更早一代；口播称多数人没用过、很难用）上的实验（台达电产学合作；讲者实验室论文，arXiv: [2206.03931](https://arxiv.org/abs/2206.03931)）：

- 想让回答**尽量长**；  
- 什么都不做：平均约 **18.6** 字；  
- 直接说「回答越长越好」：约 **23.76** 字；  
- **神奇咒语**：在 prompt 里加一连串 **「位置／ways」** 一类触发 → 可到约 **34.3** 字，**比直接要求更有效**（屏幕有 “ways ways ways …” 暴走示意）。

**arXiv 小科普**：AI 领域变化快，常不先等半年审稿，而把成果挂到 arXiv；链接中 **`2206`** ≈ **2022 年 6 月**公开——「还没有 ChatGPT 的上古时代」。

其他知名咒语／技巧（多篇论文，投影片罗列如 2205.11916、2211.01910、2309.03409、2307.11760、2312.16171 等）：

- **Let’s think step by step**（一步一步思考）；  
- 强调「请确保答案正确」；  
- 「深呼吸再回答」；  
- 情感绑架：「这题对我非常重要」；  
- 「答对给你小费」等。

![ChatGPT 最在意世界和平实验](slides/09_world_peace_tip.webp)

有人测「激励」：写满约 200 字故事；纵轴靠近目标长度越好。结果：**「达成世界和平」激励最好**；**「母亲因你骄傲」几乎无效**——口播玩笑：它没有母亲。来源示例：[minimaxir.com 分析](https://minimaxir.com/2024/02/chatgpt-tips-analysis/)。

### 3.3 咒语越来越不神奇

![神奇咒语效果下降表](slides/10_spells_less_magic.webp)

《生成式人工智能导论 2024》旧投影片对比 **GPT-3.5 解数学应用题**：

| 条件 | 2023-06 旧版 | 2024-02 较新 |
| --- | --- | --- |
| 无咒语 | **72%** | **85%** |
| “Let’s think step by step” | **88%** | **89%** |

→ 咒语增益变小。合理方向：**模型应随时全力以赴**，不该「叫你思考才思考／给小费才好好做」。

### 3.4 CE 新关注点

![CE：自动化管理输入](slides/11_ce_automation.webp)

咒语不神奇后，新重点命名为 **Context Engineering**：**自动化地管理语言模型输入**——甚至用**语言模型自己管理自己的输入**。

课堂为讲解方便：**暂时把 Context 与 Prompt 画上等号**（都指模型输入）；有人会细拆两词差异，本讲不纠缠。

---

## 4. 大纲三部分

1. **Context 里面需要有什么？**  
2. **为什么 AI Agent 时代需要 Context Engineering？**  
3. **Context Engineering 的基本方法**

---

## 5. Context 里要有什么：User Prompt

![User Prompt 结构示例](slides/12_user_prompt_structure.webp)

最基本是 **User Prompt**。除任务本身外，常应补：

| 要素 | 例（给老师请假信） |
| --- | --- |
| 任务说明 | 「写一封信跟老师说 meeting 要请假」 |
| 详细指引（optional） | 开头道歉 → 说明身体不适 → 再说之后更新进度 |
| 额外条件 | 「100 字以内」（口播也曾说 50 字——**以你实际需求为准**） |
| 输出风格 | 「非常严肃」 |

**关键点**：**语言模型不会读心术**——希望它做到的条件，必须由你讲清楚。

### 5.1 提供前提（消歧义）

![User Prompt 提供前提：载具](slides/13_user_prompt_premise.webp)

例：「有人告诉我要用载具吗」——模型可能解成「交通工具」或「电子载具」。若补前提「**超商结账时店员问**」，则正确指向**电子发票载具**。

影像同理：

![曼谷运河动物照片](slides/14_monitor_lizard_photo.webp)

口播故事：曼谷运河近照看似鳄鱼；直接问 ChatGPT →「鳄鱼」。补上「**在泰国曼谷**」→ 改为**水巨蜥（吉祥象征）**，也解释当地人为何高兴。**前提改变答案。**

### 5.2 给范例

![火星文改写需要范例](slides/15_mars_text_example.webp)

叫模型用「火星文」改写：无范例时，它可能自创「每字换成另一字」的规律；给出真例（部分字改注音，如「要去冒险的人」→「要ㄑ冒险ㄉ人…」）后，输出才符合预期。

---

## 6. In-context Learning 与 Gemini 1.5 神迹

![GPT-3 In-context Learning 翻译例](slides/16_gpt3_incontext.webp)

GPT-3 论文（[2005.14165](https://arxiv.org/abs/2005.14165)）已指出：弱模型时，只说「Translate English to French」可能失败；给若干 **英文→法文** 范例后再问 cheese，成功率上升。

此现象称 **In-context “Learning”**——**Learning 必须加引号**：

![ICL 不改变参数](slides/19_icl_no_param_change.webp)

**关键点**：**参数完全不变**；\(f\) 相同，只因输入变了输出才变。拿掉范例／教科书，能力立刻退回。

### Gemini 1.5 × Kalamang（卡拉蒙语）

![Gemini 1.5 长上下文翻译设定](slides/17_gemini15_kalamang.webp)

![人类评分：有无教科书差距](slides/18_kalamang_scores.webp)

技术报告神迹：翻译极稀有语言 **Kalamang**（据说世上仅数千使用者、网上几乎无语料）。无参考材料时各模型人类评分常 **&lt;1／满分 6**；把**半本／整本文法书+字典**塞进 context 后，Gemini 1.5（炫耀超长 context）可达约 **4～5.5**，接近人类学习者。

后续分析（课堂引 [2409.19151](https://arxiv.org/abs/2409.19151)）：真正有用的多半是书中的**平行例句**，而非文法解说——「Almost all improvements stem from the book’s parallel examples…」。

---

## 7. System Prompt：以 Claude 公开版为例

![Claude System Prompt 内容类别](slides/20_claude_system_prompt.webp)

上讲已介绍 System Prompt：平台方认为**每次互动都该有的信息**。Claude 官方公开版本（链接以屏幕为准，如 Anthropic system prompts 发布说明；课堂提 Claude Opus 相关、约 **2516 words**）。

常见块（屏幕条列）：

- 基本身份与产品信息（The assistant is Claude, created by Anthropic）  
- 使用说明与限制（API 文档链接等）  
- 互动态度与用户反馈（不高兴可建议按倒赞）  
- 安全与禁止事项（不提供化学／核武器信息等）  
- 回应风格与格式（**never starts with ‘good question’**——因接龙太容易接出这句）  
- 知识与事实性（knowledge cutoff，课堂例 **Jan 2025**）  
- 自我定位（不声称是人类或有意识）  
- 错误处理（被纠正时先仔细想再承认——避免无脑附和）

**关键点**：你看到的「人格／日期／禁区」，很多是 **System Prompt 写进去的接龙约束**，不是权重里「天生知道」。

---

## 8. Dialogue History 与 Long-term Memory

![Dialogue History 短期记忆](slides/21_dialogue_history.webp)

多轮历史 = **短期记忆**：问「隔壁老王是谁」→ 泛泛虚构角色；教它「隔壁老王姓法、叫法老王」→ 同对话内再问会接上「法老王…」（甚至自行加戏「天下无敌王」）。**以上对话并没有训练模型**——只是历史被拼进 prompt 继续接龙。

开新对话则遗忘——**约到 2024 年 9 月之前**的典型行为。

![Long-term Memory UI](slides/22_long_term_memory_ui.webp)

![问「我是什么样的人」](slides/23_memory_who_am_i.webp)

**2024-09 后** ChatGPT 等有**长期记忆**：在「自定义 ChatGPT／个人化」里开启记忆（口播：有两种记忆相关选项，细节以产品 UI 为准）。之后提问前会植入你看不见的记忆摘要。营销玩法：问「我是什么样的人」——多半说好话，并可能提到你聊过的课名等。

长期记忆**如何实现**留给后文／后课；结尾会给可对照的技术套路供猜测。

---

## 9. 外部资料与 RAG

![RAG：搜索后生成](slides/24_rag_diagram.webp)

模型知识有限且可能过时 → 先对网络／自有库**检索**，把额外信息并入 prompt 再接龙。专有名词：**Retrieval-Augmented Generation (RAG)**。作业二将实作；ChatGPT UI 勾选搜索即可体验。

![胶水粘披萨：AI Overview 翻车](slides/25_glue_pizza_overview.webp)

**有搜索 ≠ 无敌**。经典：Google AI Overview 测试期，「起司黏不住披萨」→ 建议加 **1/8 无毒胶水**——因检索到 Reddit 玩笑帖照单全收。

![开启搜索仍可能错](slides/26_chatgpt_search_example.webp)

ChatGPT-4o 开搜索介绍「台大专业学程联盟」课程：网址可比关搜索时合理，但仍可能把课程**一律说成进阶**等细节错误。**仍是对检索文本做接龙。**

---

## 10. Tool Use：原理、文字幻觉与 Colab

搜索也是工具；Gmail／Calendar 等同理（Gemini 甚至可写入日历）。

![Tool Use 说明写入 Context](slides/27_tool_use_instructions.webp)

![工具调用与 output 回填回路](slides/28_tool_use_loop.webp)

**通用写法（投影片示例，非唯一标准）**：

1. System／说明里写：知识不够就用工具；调用放在 `<tool>…</tool>`；工具结果会在 `<output>…</output>`。  
2. 列出具体工具，如 `Temperature(location, time)` 及范例。  
3. User 问「2025-03-10 14:00 高雄气温」→ 模型接龙出  
   `<tool>Temperature('高雄','2025.03.10 14:00')</tool>`  
4. **这只是文字**，不会自己跑函数 → 外层程序解析后真正调用，得到如「摄氏 32 度」，再写回 `<output>…</output>`（可对用户隐藏）。  
5. 模型根据 output **继续接龙**成自然语言答案。

工具说明也可用自然语言；现代模型不一定非要死板 JSON（视框架而定）。

### Colab 示范

概念 Colab：https://colab.research.google.com/drive/1t347cQEyMikpHUHV_ap83A-mq9PMSl3O?usp=sharing  

![Colab 工具使用笔记本](slides/29_colab_tool_use.webp)

流程要点（口播）：

- 登录 HF；用上讲的 **`pipeline`**（实战最常用；上讲长篇是为讲清原理）。  
- 示范模型：**Gemma 2 9B**（以屏幕为准）。  
- 手写玩具工具：`multiply(a,b)`、`divide(a,b)`。  
- 模型只会输出像 `multiply(3,4)` 的**字符串**；在 Python 里用 **`eval(...)`** 才会真执行得 12。

![仅文字接龙假装用工具](slides/30_colab_fake_tool_call.webp)

**第一次坑**：只把工具说明 +「111×222÷777」丢给模型 → 它会**接龙出**一整段「调用 multiply → 24642 → divide → 32.258…」。口播：**「它只调用了一个寂寞」**——**从未真正跑工具**；24642 是心算对的，除法 32.258 则是接龙错（真值约 31.71）。差 1 已惊人，但**不是工具结果**。

![真正用 eval 执行工具](slides/31_colab_real_tool_eval.webp)

**正确套路**：

1. 跑模型，若输出含工具请求，**截取** `<tool>` 内指令；  
2. **丢掉**它自己幻想的后续 output；  
3. `eval` 真执行，把真实结果塞回 context（Gemma 对 tool 角色支持弱：口播称**没有真正 System Prompt**，system 常被贴到首个 user 前；也无专用 tool 角色，只好把 output 当 user，并强调 `<output>` 标记以免误判）；  
4. 再生成；可能链式再调下一个工具。

![工具真实结果回填后再答](slides/32_colab_tool_result.webp)

→ 最终数字应与 `eval` 一致。用户界面可隐藏中间 tool/output。

---

## 11. Computer Use：键鼠也是工具

![Computer Use 订票等演示](slides/33_computer_use_booking.webp)

![键鼠坐标与点击也是工具](slides/34_computer_use_mouse_kb.webp)

**Computer Use**：模型用鼠标／键盘操控电脑（Anthropic、OpenAI Agent 等）。人类能用电脑做的事，模型原则上也能做——但仍不稳定（课堂订票卡在验证码等）。

原理同 Tool Use：给**屏幕截图** + 工具说明（移到坐标、单击、键盘输入）→ 模型输出下一步动作。课堂用 ChatGPT：**要订阅李宏毅 YouTube** → 输出移到约 **(604, 304)**（搜索栏），再左键、键入、Enter。**需较强／Agent 模式**；更旧 GPT-4 可能做不到。

---

## 12. 模型自己产生的 Reasoning

![可深度思考的模型系列](slides/35_reasoning_models.webp)

![脑内小剧场再给最终答案](slides/36_inner_monologue.webp)

Context 还可含**模型自己生成的思考过程**（ChatGPT o 系列、DeepSeek R、Gemini Deep Think 等）：先「脑内小剧场」——规划、尝试 A/B/C、验证——再给最终答案。用户可选择不看，或平台只给摘要（ChatGPT 常不给完整链）。

这是**模型自己写入的 context**，再据此接龙出终答。训练原理参见他课（投影片链到相关影片）。

---

## 13. 小结：Context 很长，核心是别塞爆

![Context 内容清单与 CE 目标](slides/37_what_in_context_summary.webp)

Context 可能包括：

- User prompt（含范例等）  
- System prompt  
- Dialogue history  
- Memory  
- 外部检索信息  
- Tool use 轨迹  
- Reasoning  

→ **Very long!!!**  
**Context Engineering 核心目标：避免塞爆 Context。**

---

## 14. 为何 Agent 时代特别需要 CE

![一问一答 / Agentic Workflow / AI Agent](slides/38_qa_vs_agentic_vs_agent.webp)

| 层级 | 含义 |
| --- | --- |
| 一般使用 | **一问一答** |
| Agentic Workflow | 固定 **SOP** 多步（如批改作业：查相关性 → 给分 → 分数检查；防 Prompt Injection） |
| **AI Agent** | **自己决定步骤**，并依环境反馈**灵活改计划**（调研→假设→实验／写代码→循环） |

口播：「Agent」常译「人工智能代理人」。

![Goal / Observation / Action 循环](slides/39_agent_loop.webp)

循环：**Goal** → 根据 **Observation** 选 **Action**（工具／代码／对人说话…）→ 环境（工具+用户）反馈新 Observation → 再行动。相对传统 Agent（如 AlphaGo 动作集固定）：LLM **输出近乎无限可能**，且可用**人类语言**给反馈。

### Gemini CLI 现场感

![Gemini CLI](slides/42_gemini_cli_link.webp)

![CLI 启动提示](slides/40_gemini_cli_start.webp)

免费可玩：[google-gemini/gemini-cli](https://github.com/google-gemini/gemini-cli)（口播：可能用到 Gemini 1.5 Pro 等）。**危险**：真碰本地电脑（关投影片、删文件都可能；关直播／关机则另说）。ChatGPT Agent Mode 多用云端机，较不影响本机。

![写贪食蛇并改速度](slides/41_gemini_cli_snake.webp)

演示：做贪食蛇 → 建文件夹、写 html/css/js、允许操作；嫌太快 → 它把延时 100 改 150。Context 用量一开始可能仅约 **1%**。关投影片后再让 CLI 打开，它可能不知道关了哪个，需人指定路径（如 ML 下 Agent v6）。

---

## 15. 从 LLM 看 Agent：仍是接龙；挑战是输入过长

![sys / obs / action 序列仍是 LLM 接龙](slides/43_agent_as_autocomplete.webp)

从 LLM 视角：始终是  
`sys, obs1 → act1`；`sys, obs1, act1, obs2 → act2` …  
**不是新技术，是榨干接龙能力做长程任务。**

挑战：步骤一多（写博士论文级），**输入爆炸** → 模型「发疯」、接龙崩坏。

![Context Window 演化图](slides/44_context_window_evolution.webp)

各厂宣传 **Context Window Size**（训练时见过的最大输入量级；再长行为未定义）。口播量级印象：GPT-4 约三万+ → Claude 十万 → Gemini 百万 → Llama 4 号称千万等（**点状演化图以屏幕为准**）。

![哈利波特+魔戒塞进窗口的比喻](slides/45_harry_potter_context.webp)

Gemini 1.5 约 **200 万** token ≈ 读完哈利波特系列 + 几乎三本魔戒——但：

> **能读上百万 token，并不代表能读「懂」上百万 token。**

---

## 16. 长上下文的坑：看不下去、Lost in the Middle、Context Rot

![RAG 资料越多未必越好](slides/46_rag_more_docs_worse.webp)

Databricks 等实验：检索 token 增多，正确率常**先升后降**；有的大模型「塞最多」甚至**差过只塞最少**。

![Lost in the Middle](slides/47_lost_in_the_middle.webp)

[Lost in the Middle](https://arxiv.org/abs/2307.03172)：约 20 篇文档、~4k token 时，答案在**开头／结尾**较好，在**中间**显著变差；中间时甚至不如**不给 context、只靠参数知识**。人类记忆也偏开头结尾。

![Lost in the Conversation](slides/48_lost_in_conversation.webp)

长对话把需求「挤牙膏」拆多轮，往往**不如一次讲清**（能力下降、更不稳定）。指标名 Capability / Unreliability 为论文自定。

![Context Rot 复制实验](slides/49_context_rot.webp)

[Context Rot](https://research.trychroma.com/context-rot)：最简实验——复制一长串 “Apple…”，中间插入 “Apples”。输入变长（远未到百万上限，约 \(10^4\) token 量级就已垮）时，多模型复制准确率骤降。

→ **窗口大 ≠ 真能用满**；必须主动管理 context。

---

## 17. CE 基本方法：放进去／清出来

![把需要的放进、不需要的清出](slides/50_ce_put_in_take_out.webp)

两句话：

1. **把需要的放进去**；  
2. **把不需要的清出来**。  

两者往往也**由（小）语言模型辅助**完成。常用三大招：**Select / Compress / Multi-Agent**。细节日新月异，本讲抓大概念。

---

## 18. 招数一：Select（挑选）

### 18.1 RAG 本身就是 Select

不要把整网塞进 context；只检索相关片段。

### 18.2 加强 RAG 管线

![关键词抽取与 Reranking](slides/51_select_rag_keywords.webp)

- 用 LLM 从 User Prompt **抽搜索关键词**；  
- 检索后用 **Small LLM 做 Reranking**，只留最相关文档进主模型 context。

![Provence：挑到句子级](slides/52_provence_sentences.webp)

[Provence](https://arxiv.org/abs/2501.16214)：小到 **&lt;300M** 参数的模型按句判断是否与 prompt 相关，进一步压缩。

### 18.3 Tool RAG

![不要把全部工具说明塞进 Context](slides/53_tool_rag.webp)

工具说明也占 context。上千工具时做 **Tool RAG**：把说明书当「文档」检索，只注入相关工具。研究与经验：**工具太多模型会疯**；less is more。早期 ChatGPT **Plugin 最多选 3 个**——现已淡出，但限制动机可理解。

### 18.4 Memory RAG

不能把 Agent「一生经历」每次全塞进 context。记忆外置，需要时再检索。

![Stanford 小镇](slides/54_stanford_town.webp)

![Memory Stream 示例](slides/55_memory_stream.webp)

经典：**Stanford Town / Generative Agents**（[2304.03442](https://arxiv.org/abs/2304.03442)）：角色记忆在 **Memory Stream**，不进主 context；相关时再取。课堂链到旧讲解影片。

![StreamBench](slides/56_streambench.webp)

![白熊：MemPrompt 反效果](slides/57_white_bear_memprompt.webp)

[StreamBench](https://arxiv.org/abs/2406.08747)（Appier 等）：序列任务上测记忆策略。口播：**叫你不要想「白熊」反而更常想白熊**——某些「把错误示范放进记忆／prompt」的做法可能有害；以论文消融图为准。

---

## 19. 招数二：Compress（压缩）

![把旧 obs/act 摘要成 history](slides/58_compress_summary.webp)

![递归压缩：遥远记忆随风而逝](slides/59_recursive_compress.webp)

长轨迹：对旧 `obs/act` 做**摘要**，只留 `history + 最近几步`。可**递归压缩**——越远越糊（「随风而逝」）。口播猜测 ChatGPT 短期／滑动记忆类似；问「你记得什么」会变；叫它忘记某课「有时有用有时没用」。

![Computer Use 琐碎轨迹应摘要](slides/60_compress_computer_use.webp)

Computer Use 尤其碎：移鼠标、点右键、关广告…订位成功后 context 只需：  
「**A 餐厅订位成功，9/19 18:00，十人**」——无需广告弹窗细节。

![摘要外再留硬盘路径供日后读取](slides/61_compress_to_disk_rag.webp)

怕摘要丢信息：原文丢**硬盘**（近乎无限），日后再 RAG；或在摘要里留指针：「详情见 `那年夏天的美好回忆.txt`」，若 Agent 能开文件可精确回读，降低纯向量检索找错的风险。

---

## 20. 招数三：Multi-Agent

![ChatDev 多角色](slides/62_multi_agent_chatdev.webp)

[ChatDev](https://github.com/OpenBMB/ChatDev) 等：CEO／CTO／programmer／reviewer／tester 分工。好处不只「专长不同」，从 CE 看更是**拆 context**。

![单 Agent 出游：context 易爆](slides/63_single_agent_travel.webp)

![Lead + 订餐 Agent + 订旅馆 Agent](slides/64_multi_agent_travel.webp)

![各 Agent context 只含自己事务](slides/65_multi_agent_context_split.webp)

单 Agent 规划出游 + Computer Use 订餐厅 + 订旅馆 → **窗口迅速塞满**。  
Multi-Agent：Lead 只记「订好了」；订餐 Agent context **没有**订旅馆细节，反之亦然——**即使专长相同，拆开也能减负**。

![分论文摘要再写 overview](slides/66_overview_paper_agents.webp)

写 overview paper：不必把上千篇塞同一 context；每篇（或每批）一个 Agent 出摘要，再汇总给写作 Agent——类似人类社会分工。

![LangChain：难任务上 multi-agent 优势大](slides/67_langchain_multiagent_bench.webp)

[LangChain 评测博客](https://blog.langchain.com/benchmarking-multi-agent-architectures/)：简单任务 single-agent 可能更好（信息集中、无沟通损耗）；**任务很难时 multi-agent 优势巨大**。代价：A 不知 B（订的餐厅离旅馆很远）——组织成本与人类公司类似。

---

## 21. 工程经验

1. **先改 x 再幻想改 f**：封闭模型下，输入工程是你真正可控的杠杆。  
2. **CE ≈ 自动化的 PE**：少迷信咒语，多做检索、截断、摘要、分工。  
3. **前提与范例 > 空喊风格**：消歧义、In-context 示例往往立竿见影。  
4. **ICL 不是训练**：参数不变；别以为聊天能「教会」跨会话能力（除非产品做了记忆）。  
5. **System Prompt 决定人格与红线**：读公开 system prompt 能解释大量产品行为。  
6. **RAG／搜索会放大网页噪声**：胶水披萨、玩笑帖都可能进答案。  
7. **Tool call 是文本协议**：必须有外层执行器；谨防「只调用了寂寞」。  
8. **`eval` 仅限教学沙箱**：生产环境应对白名单工具，勿对模型输出盲目 eval。  
9. **Computer Use = 视觉 + 键鼠工具**：脆、慢、验证码敌对；摘要掉轨迹。  
10. **窗口规格是广告；可用长度看任务曲线**：Lost in the Middle / Context Rot。  
11. **一次把需求说清**，优于冗长多轮挤牙膏。  
12. **Select**：文档 RAG、句子级过滤、Tool RAG、Memory RAG。  
13. **Compress**：递归摘要 + 冷存储指针。  
14. **Multi-Agent**：为 context 隔离而拆，不只为角色扮演。  
15. **简单任务别强行上多 Agent**；复杂长程再上。  
16. **Gemini CLI 等本地 Agent 权限恐怖**：删除／关进程前要人工门禁。  
17. **作业二对齐本讲 RAG 主线**；工具课以 Colab 协议为准。

---

## 22. 数字核对与口播勘误

| 项目 | 口播／字幕 | 屏幕或材料 | 笔记采纳 |
| --- | --- | --- | --- |
| 时长 | 约 1:50:08 | ≈6607 s | 媒体 |
| 字幕 | zh-TW | yt-dlp `lecture.zh-TW.srt` | 作课程字幕处理 |
| ways 回应长度 | 18.6 / 23.76 / 34.3 | 投影片图 | 口播+图 |
| GPT-3.5 数学 | 72→88；85→89 | 旧投影片表 | 表 |
| Claude system | &gt;2500 字／2516 words | 屏幕 | 屏幕 |
| 知识截止 | Jan 2025 | Claude 条列 | 屏幕 |
| Temperature 例 | 高雄 32°C | 投影片 | 示意 |
| 111×222 | 24642 | 口播 | 一致 |
| 24642÷777 | 模型 32.258；真≈31.71 | 口播验算 | 口播 |
| 鼠标坐标 | (604, 304) | 口播实测 | 口播 |
| Context 演化数字 | 3万／10万／100万／1000万等 | 演化图 | **以屏幕点位为准** |
| Gemini 1.5 | ~200 万 token | 投影片比喻 | 屏幕 |
| Provence | &lt;300M | 口播 | 口播 |
| Plugin 上限 | 3 个工具 | 口播回忆 | 口播 |
| 请假字数 | 100 字／口播 50 字 | 投影片 100 | 表内注明 |
| DeepSeek／o 系列 | 口播「DeepMind R」等口误风险 | 屏幕 “DeepSeek R” | **以屏幕为准** |
| 胶水披萨 | 1/8 胶水 | 公开梗图 | 一致 |

---

## 本讲收束

读完应能：

1. 说明 CE 与 PE 同概念、不同关注点，以及咒语式 PE 为何过时；  
2. 列出 Context 常见组成，并举例前提、范例、System、记忆、RAG、Tool、Reasoning；  
3. 讲清 Tool Use「文本协议 + 外置执行」，避免幻觉式假调用；  
4. 解释 Agent／Agentic Workflow 与「仍是接龙」视角；  
5. 列举长上下文失效模式，并掌握 Select／Compress／Multi-Agent 三大套路。

*课堂截图取自 YouTube 影片画面（裁切投影区）；术语与论文编号与官方 Agent.pdf 核对。本 zip 不含原始影片、完整字幕与官方 PDF。*
