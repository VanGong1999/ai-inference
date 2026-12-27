# The State of Frontier Post-Training Recipes｜Conversation with Finbarr Timbers 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场对话全部要点（Olmo / Ai2 组织上限与配方简化、后训练配方从 InstructGPT 到 **MOPD** 的演进、2026 各家 frontier 配方对比、开放讨论与职业建议）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **The State of Frontier Post-Training Recipes \| Conversation with Finbarr Timbers** |
| 视频 | https://www.youtube.com/watch?v=sbXEPxIazqY |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 10**；课程 Conversation 1） |
| 时长 | **约 56:36**（本地 `ffprobe` **3395.73 s**） |
| 上传日期 | **2026-06-16**（YouTube `upload_date` **20260616**） |
| 对谈 | **Nathan Lambert**（主持 / RLHF Book · Interconnects）× **Finbarr Timbers**（嘉宾；口播：当日为 Ai2 最后一天；Nathan 此前亦离开 Ai2） |
| 官方投影片 | https://rlhfbook.com/teach/course/conversation-01/ （[PDF](https://rlhfbook.com/teach/course/conversation-01/slides.pdf) · 页脚 *Lambert × Timbers n/19*） |
| 详注 / 带时间戳文稿 | [Interconnects: Frontier post-training recipe review](https://www.interconnects.ai/p/frontier-post-training-recipe-review) |
| 相关 | 课程 https://rlhfbook.com/course · 书 https://rlhfbook.com/ · 此前访谈 [“We are So Back” era of RL](https://www.interconnects.ai/p/finbarr-timbers)（2024-12） |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction & reflections on building Olmo |
| 06:28 | Post-train recipes review (history) |
| 23:00 | 2026's model recipes |
| 39:05 | Open-ended post-training discussions |
| 48:22 | Career advice in the LLM race |

**字幕说明**：YouTube 自动字幕经 **yt-dlp 遇 HTTP 429**、TubeAlfred **额度不足** 未能直下。本笔记主体依据 Interconnects 发布的 **带时间戳口播文稿**（非 YouTube ASR 原始轨）；其中 **约 39:12–45:51** 一段在 Interconnects 文稿中缺失，已用本地 **faster-whisper（small.en）** 对视频音轨补记，并在文中标明。口播中常见听写/转写误差（**Tülu**→Tulou、**MiMo Flash**→NeMo Flash、**Kimi**→Qemi/KBK/QEM、**Olmo**→Oldo、**rejection sampling**→projection sampling、**V3-0324**→O3-24、**vLLM**→VOM 等）。术语、配方阶段与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/conversation-01/)为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Conversation 1（配方史 + 2026 frontier 快照 + 开放讨论）。不含其它 Lecture 的公式推导正文。

**画面说明**：截图优先取源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）：左侧多为投影片，右侧为双人摄像头小窗。个别章节分隔页（如 *The path to today*、结尾 *So, where are we going from here?*）视频停留极短或转场不清，改用官方 PDF 导出的同尺寸 **16:9** 页，内容与课件一致。页脚常见 **Lambert × Timbers *n*/19**。

---

## 目录

1. [开场：课程交叉与嘉宾](#1-开场课程交叉与嘉宾)
2. [Olmo 反思：组织能力决定配方天花板](#2-olmo-反思组织能力决定配方天花板)
3. [从 Tülu 3 到 Olmo：同一套三阶段思路](#3-从-tülu-3-到-olmo同一套三阶段思路)
4. [鸟瞰：后训练「范式」四年内换了几轮](#4-鸟瞰后训练范式四年内换了几轮)
5. [新主角：MOPD 是什么、为何出现](#5-新主角mopd-是什么为何出现)
6. [InstructGPT：经典三步](#6-instructgpt经典三步)
7. [Llama 2 / Llama 3：迭代与去在线 RL](#7-llama-2--llama-3迭代与去在线-rl)
8. [Tülu 3 与 Olmo 3：开放侧的「简单但强」](#8-tülu-3-与-olmo-3开放侧的简单但强)
9. [DeepSeek R1：把大规模 RL 推到中心](#9-deepseek-r1把大规模-rl-推到中心)
10. [DeepSeek 线：从 V3 到 V4 的配方微缩史](#10-deepseek-线从-v3-到-v4-的配方微缩史)
11. [DPO 为何在前沿配方里「退潮」](#11-dpo-为何在前沿配方里退潮)
12. [2026 风格：多教师合炉](#12-2026-风格多教师合炉)
13. [MiMo Flash v2：命名并落地 MOPD](#13-mimo-flash-v2命名并落地-mopd)
14. [Nemotron 3 Ultra：两轮 MOPD 与教师对齐难题](#14-nemotron-3-ultra两轮-mopd-与教师对齐难题)
15. [MAI-Thinking-1：更「保守」的 R1 系配方](#15-mai-thinking-1更保守的-r1-系配方)
16. [Kimi K2.5 与 GLM-5：没有 MOPD 也能冲](#16-kimi-k25-与-glm-5没有-mopd-也能冲)
17. [开放讨论：environments、Tinker 与商业模式](#17-开放讨论environmentstinker-与商业模式)
18. [职业建议：探索 vs 收割](#18-职业建议探索-vs-收割)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)

---

## 1. 开场：课程交叉与嘉宾

![开场：双人连线画面](slides/01_intro_speakers.webp)

Nathan 把本场定位为 **Interconnects 对话** 与 **Post-Training Course** 的交叉内容，偏课程的 **进阶端**：不是单讲公式，而是把「前沿实验室现在真正怎么做后训练」摊开。

他强调自己不太自称「采访」——常被吐槽会 **打断嘉宾**——但目标是 **讲清楚、带观众跟得上**。嘉宾 **Finbarr Timbers** 是 **返场嘉宾**（口播称可能是第一位 return guest）；两人曾在 **Ai2** 共事后训练配方；录音时 Finbarr 口播为 **Ai2 最后一天**（公开消息，非剧透），Nathan 也已离开 Ai2。

本场结构口播预告：

1. **反思 Olmo 后训练**（组织能力 / 配方简化）  
2. **投影片速览**：frontier 后训练配方如何演进  
3. **开放讨论** + 收尾话题  

核心收敛点先抛出：**multi-teacher on-policy distillation（MOPD）**——名字很长，但正是当下领域在 **收敛到的新范式**。

![Olmo / 组织与配方的分叉](slides/02_olmo_reflections.webp)

---

## 2. Olmo 反思：组织能力决定配方天花板

Nathan 对 **Olmo 3** 后训练的直球评价（口播，措辞谨慎）：

- 把 Olmo 3 **做成 reasoning 模型**，对许多个人来说是 **重大成就**。  
- 但当时所做的复杂度，已经在 **顶撞 Ai2 的组织容量上限**。  
- 现代后训练很大一块不是「再发明一个 loss」，而是：**把算力与数据拧进可运转的工作流**；要做复杂版本，本质上是在 **拧组织架构（org chart）**。

因此 Olmo 3 作为 reasoning 模型 **偏晚**、形态也 **偏刚性**——部分反映在配方仍然 **相对简单**。对照当下带 **tool use、多教师蒸馏** 的新配方，出现清晰 **分叉**：

- **简单三阶段** 仍能做出 **强开放配方**；  
- 但它 **不再代表** frontier labs 的真实做法。

口播：这种「还能说我们跟实验室差不多」的阶段，大约停在 **Tülu 3** 前后——Tülu 3 的 **SFT → DPO → RL** 虽简单，结果上仍较接近当时实验室；但把同一套三阶段硬套到 **reasoning + agent/tool** 时代，**已经不够用**。本场目的正是：**对照开放/学术配方 vs 真正 frontier 配方**。

---

## 3. 从 Tülu 3 到 Olmo：同一套三阶段思路

Finbarr 只参与了 **Olmo 3**，问 **Tülu 3（约 2024-11）→ Olmo 2（约 2024-12）** 怎么走。Nathan 一句话：

> **We just applied the recipe.（直接套用配方。）**

时间线口播核对：

| 事件 | 口播时间点 |
| --- | --- |
| Tülu 3 | 2024-11 |
| Olmo 2 | 2024-12 |
| DeepSeek R1 | 2025-01 末 |
| Olmo 3 | **2025-11**（感恩节前后「do or die」；Finbarr 提到加拿大感恩节已过） |

Finbarr：从 R1 到 Olmo 3 大约 **九个月** 回合，以他过往模型周期经验 **不算差**（更理想或许六个月）。Nathan 补刀：若他们 **重建 R1 式配方**，九个月可能算快；实际是把 reasoning **塞进既有（Tülu 式）配方**——任务更简单，但 **天花板更低**。对 **7B–30B** 量级的 Olmo，Nathan **不确定**「DeepSeek 那种 RL-first」一定更有用；但 DeepSeek / 更新配方在 **可继续爬山的空间** 与 **对 frontier 的教学性** 上更高。

两人转入投影片：**别空喊配方名，先把史对齐。**

---

## 4. 鸟瞰：后训练「范式」四年内换了几轮

![标题页：Frontier Post-Training Recipe Survey](slides/03_title_survey.webp)

![Canonical recipes over time](slides/04_canonical_over_time.webp)

屏幕总括（**以屏幕为准**）：后训练配方的「形状」，**过去一年的变化大于此前三年**。

| 时期 | 代表 | 形状 |
| --- | --- | --- |
| **2022–2023** | InstructGPT | 一条管线：**SFT → reward model → RL** |
| **2024** | Llama 3、Tülu 3 等 | 开放侧常形式化为 **SFT → DPO → 可验证奖励上的 RL**；封闭侧多阶段 RLHF |
| **2025** | DeepSeek R1 | **reasoning RL** 成为中心件 |
| **2026** | MiMo Flash V2 等 | 配方 **碎成许多 specialist**，再合回一个通用学生 |

Nathan 口播把「两到四种 canonical recipes」大致收成：

1. **InstructGPT**（奠基三阶段 RLHF）  
2. **Llama 3 / Tülu 3 一类**（实用实现 + 更多花活；可与 InstructGPT 并成「ChatGPT 前后」）  
3. **DeepSeek R1**（reasoning + 更大 RL）  
4. **MiMo Flash 等 2026 模型**（加入 **蒸馏 / 多教师** 这一环）

Finbarr：多教师 / specialist RL **不是某一篇独有**——DeepSeek、**Kimi K2.5**、**GLM-5** 等都在谈；并强调要分清两种「蒸馏」：

- 蒸馏 **领先闭源模型**；  
- 蒸馏 **自家域专家（数学 / 代码 / 逻辑等）再合回**——中国实验室往往 **两者都做**，本场更聚焦后者。

Nathan：**distillation 一词严重过载**；MOPD 细节可稍后用支撑页回看，先顺着模型史走。

---

## 5. 新主角：MOPD 是什么、为何出现

![The new thing: MOPD](slides/05_mopd_definition.webp)

屏幕定义 **Multi-teacher On-Policy Distillation（MOPD）**：

1. 训练 **N 个域专家教师**（各自：相关域上 **SFT，再 RL**）。  
2. 训练 **一个通才学生**：对学生 **自己采样的轨迹** 做学习（该学生即最终后训练模型）。  
3. 每条 rollout 上，按路由到的相关教师，对学生输出分布做 **逐 token 的 reverse-KL** 最小化。

页脚 lineage（**以屏幕为准**）：**MiMo Flash v2 提出 → DeepSeek V4 & Nemotron 3 Ultra 扩到 >10 教师**。

![Why did MOPD emerge?](slides/06_why_mopd.webp)

为何出现（屏幕三点）：

- **RL 又贵又易冲突**：数学、代码、agentic RL 混在同一 run，最终会 **能力互抢**。  
- **专家便宜、组织可横向扩**：单域 SFT→RL 好理解、可并行；后训练变复杂时，**按 org 扩规模**是大胜。  
- **On-policy distillation 成熟**：随 RLVR 复兴，文献与 know-how 跟上来。

口播补充（后文展开）：MOPD **嵌在已有 RL 框架里**——学生 rollout → 路由教师 → **蒸馏 KL**；可与 **可验证奖励** 等 RL loss 并存；实现上往往是对 **learner 的一组 tweaks**，并非推倒重来。

![The path to today 章节页](slides/06b_path_to_today.webp)

---

## 6. InstructGPT：经典三步

![InstructGPT canonical 3 steps](slides/07_instructgpt.webp)

**InstructGPT（2022-03）**：ChatGPT 出世前后人们默认的「后训练」：

1. **SFT**：人类演示  
2. **Reward model**：人类比较排序  
3. **PPO**：对 RM 做 RL  

Nathan 的历史观察：**四年间，这三块「经典零件」几乎都被换掉或降权**（就公开信息而言）——

- SFT **很少再依赖大量人类演示**；  
- 仍可能有人类偏好数据，但 **合成数据角色大增**；  
- RM 还在，但 **往往不再是 RL 的核心靶标**。

Finbarr：InstructGPT 时尚可 **小团队甚至单团队** 做完；到 Llama 3，复杂度和 **可倾倒的金钱/专业数据** 完全不是一档。

---

## 7. Llama 2 / Llama 3：迭代与去在线 RL

![Llama 2 multi-stage RLHF](slides/08_llama2.webp)

**Llama 2（2023-07）**（屏幕）：

- SFT 后 **多轮 iterative RLHF**  
- 每轮：**rejection sampling → PPO**（口播 ASR 常把 rejection 听成 “projection”，**以屏幕为准**）  
- **两个 RM**：helpfulness / safety 分开  

![Llama 3 multi-stage with simpler optimizers](slides/09_llama3.webp)

**Llama 3（2024-07）**（屏幕）：

- 每轮：RM → 每 prompt 采 **K** → **rejection sampling** → **SFT** → **DPO**  
- **没有 online RL**：RM 主要用于 **过滤**；约 **6 轮**，最优模型喂下一轮  

Nathan：轮次变多，多半因为 **更有动力把模型榨干**，把流程拆得更碎；InstructGPT 当年更像开放式研究，允许「干净三步」停住。

---

## 8. Tülu 3 与 Olmo 3：开放侧的「简单但强」

![Tülu 3 three-stage](slides/10_tulu3.webp)

**Tülu 3（2024-11）**：策展 prompts → **SFT → DPO → RLVR**（**RL with verifiable rewards** 这一缩写在该文提出）。

Nathan：Ai2 做 Tülu 3 / 后续，很大动机是要在 **组织扩不动** 的前提下追 **Llama 3 级后训练结果**——所以工作流更干净：三阶段、目标略不同、互相叠加。论文很少明说，但他认为 **org chart 对配方形状的影响极强**，这是 **全开放工作** 与 **工业半开放技术报告** 之间的重要差值。

![Olmo 3 reasoning update to Tülu recipe](slides/11_olmo3.webp)

**Olmo 3（2025-12，屏幕；口播发布约 2025-11）**：在 Tülu 3 骨架上做 reasoning 更新——Pretrain → Midtrain → Long context，再分 **Think / Instruct / RL-Zero** 等分支，各走 **SFT → DPO → RLVR**。口播：组织扩容能力没本质变化，只能在旧骨架上做到最好；Think/Instruct 有一点拆分，但没有大改组。

Finbarr：域专家 / 多教师路线则 **天然适合横向加编制**——组织一扩，配方就能跟着变复杂。

---

## 9. DeepSeek R1：把大规模 RL 推到中心

![DeepSeek R1 recipe](slides/12_deepseek_r1.webp)

**DeepSeek R1（2025-01）** 是配方史上的 **大拐点**（屏幕）：

- **R1-Zero**：在 base 上 **纯 RL（GRPO）、无 SFT**——用来 **播种 reasoning 行为**，并非单独产品  
- **R1**：cold-start SFT → reasoning RL → rejection-sampling SFT → 最终 RL → 再蒸馏到 dense  
- **大变**：大规模 **RLVR** 成主驱动；SFT 更多用于 **蒸馏/澄清 RL 行为**

Nathan 口播细化（可能来自 Nature 版图）：base → **RL-Zero** → 从 RL-Zero **采样过滤 prompts** → 作为下一步 SFT → 内部多版 RL → **反复采样、澄清 reasoning** → 再进最终「推理/非推理 SFT + 大 RL」管线。

Finbarr 两点：

1. 合成数据变成主输入，但目标是 **诱发特定行为**——更像 **工业流程**，不是一页纸优雅研究配方。  
2. **SFT 角色变成 RL 的 cold start**；同时 **DPO 从多数领先配方消失**（Olmo 3 仍做）——偏好更多并进 RM / RL 奖励侧；**监督阶段整体降权**。

---

## 10. DeepSeek 线：从 V3 到 V4 的配方微缩史

![DeepSeek evolution after V3](slides/13_deepseek_evolution.webp)

屏幕时间线（**以屏幕为准**）：

| 模型 | 时间 | 要点 |
| --- | --- | --- |
| **V3** | 2024-12 | SFT + GRPO RL |
| **R1** | 2025-01 | 多阶段 RL；reasoning *emerges* |
| **V3.1** | 2025-08 | 单模型 hybrid think / non-think |
| **V3.2** | 2025-12 | 约 **6** 个 specialist RL → SFT 蒸馏 → 混合 GRPO |
| **V4** | 2026-04 | **10+** 域专家 → **MOPD** |

口播补充：

- **V3** 与 Tülu 3 / Olmo 2 **几乎同期、配方神似**，只是资源更完整。  
- **V3.1** 合并 think/non-think：人人喊难训，但从 **serving** 看几乎刚需；Nathan 认为长期「都是 reasoning 模型」，只是效率不同。  
- Finbarr：**V3-0324** 更新原 V3 文时已埋下「可训域专家再合并」的伏笔，到 **V3.2** 才变成优先事项。  
- **V4（口播 April 2026）**：更多专家 + **MOPD loss**——整条线是产业缩影：先认清 **RL 核心** → 围着 **scaled RL** 改配方 → 再解决 **多域扩展却不把运营复杂度卡死**。

---

## 11. DPO 为何在前沿配方里「退潮」

Nathan 假设（口播）：

- 流程越 **工业、越 on-policy、越干净**，DPO 的「擦边修补」收益越小。  
- Olmo 仍大量吃 **强开源（口播：Qwen、DeepSeek）** 的 SFT 输出，base 与 SFT 分布差仍大，**DPO 还能继续打磨毛刺**。  
- NVIDIA 早期较小 Nemotron 也曾走 DPO；他猜更靠前的 **Nemotron Ultra** 可能不再依赖——因更 on-policy 的数据生产让分布更稳。（**猜测，非报告逐字。**）  
- 结论：**别瞧不起 DPO**——在 **从零bootstrap、算力紧** 时仍常是高性价比增益；但前沿叙事里它会显得「不时髦」。

Finbarr：

- **Nemotron 3 Super** 仍在 RL 里做传统 **RLHF 段** 并报出 **很大增益**——说明一些「退潮」可能是 **潮流** 多于 **充分消融**。  
- 偏好类对比损失仍惊人：数学/代码/推理策略都能被塑造。  
- Olmo 3 用 **同族大小模型构造合成偏好**（口播称类似 diffusion 里 CFG / 训练进度差分一类思想）可能更稳健，但大实验室未必公开。

---

## 12. 2026 风格：多教师合炉

![2026-style recipes 章节页](slides/14_section_2026.webp)

进入 Nathan 所称的 **2026-style recipes**：多教师灌知识；有的用 **on-policy distillation**，有的不用。开放问题：**没有 on-policy 蒸馏，还能不能在 frontier 跟住？**

![MOPD 定义页再出示](slides/15_mopd_recap.webp)

口播再讲一遍机制（与屏幕一致）：

- 通才学生 **自己采样轨迹**；  
- 轨迹 **路由** 到各专家；  
- 用对专家的 **蒸馏 KL（reverse-KL）** 做 token 级监督；  
- 可与 verifiable reward 等组合（口播推荐 Sasha Rush 谈 Composer 的相关视频）；  
- Finbarr：在现有 RL 栈上改 learner **相当直接**。

---

## 13. MiMo Flash v2：命名并落地 MOPD

![MiMo Flash v2](slides/16_mimo_flash_v2.webp)

**MiMo Flash v2（2026-01；口播模型或更早至 2025-12，论文 1 月）**——屏幕：

- Stage 1 **SFT**  
- Stage 2 训约 **6** 个域专家（仍用「旧式」后训练配方）  
- Stage 3 **MOPD** 合成单一学生  

这是首次把 **multi-teacher on-policy distillation** 清楚写成 **合并步骤**，用「从专家蒸馏」替代 **单一巨型 RL 阶段**。图中专家域口播举例：**search / code / math / reasoning / safety** 等；专家既产 **SFT 数据**，也做最终监督；专家自己的配方可像 **缩小版 DeepSeek 式 reasoning 配方**。

Finbarr：对研究者日常而言，仍是「base + RL 设定，两边迭代」——最难常是 **谱系追溯与记账**，而不是单步数学。Nathan：配方一旦稳定，会进入 **长年局部打磨**；形状能维持的量级大概是 **数年**。

---

## 14. Nemotron 3 Ultra：两轮 MOPD 与教师对齐难题

![Nemotron 3 Ultra](slides/17_nemotron3.webp)

**Nemotron 3 Ultra（2026-06）**（屏幕）：

- **SFT → multi-teacher on-policy distillation**  
- **两轮**迭代；**>10** 教师覆盖 reasoning / code / math / agentic 等  
- 新颖处：**多轮 MOPD**——蒸馏后再用刷新的教师重蒸  

Finbarr 对比 **Nemotron 3 Super**：那边是 **多轮 RLVR → SWE RL → RLHF**，阶段串联极复杂；Ultra 仍复杂，但概念上回到 **MOPD 合炉**，反而更干净。

Nathan 读报告时强调的关键发现（口播引用，细节 **以 NVIDIA 报告为准**）：

> 用 **训练管线差异很大** 的教师，做「简单粗暴」的 on-policy distillation 合并会 **次优**；需要某种 **cross-teacher alignment**。  
> 假设：师生若 SFT 数据不同，会学到不同 reasoning 行为与输出分布；学生轨迹对教师 **OOD**，监督信号变差。  
> 报告写他们因 **师生并行开发** 在实践中撞上该问题。

Finbarr：另有工作主张不要只用 **收敛后的专家**，而要用 **训练中途 checkpoint** 分阶段拉学生，否则 KL 过大难学（论文名口播未给全，**以后续分享为准**）。

Nathan：这正是开放研究该做的——若 NVIDIA 能开放教师与中间学生 checkpoint，社区可专攻 **MOPD 训练动力学**；也是他们想把 Olmo 配方扩到这一档时会碰到的墙。

---

## 15. MAI-Thinking-1：更「保守」的 R1 系配方

![MAI-Thinking-1](slides/18_mai_thinking1.webp)

**MAI-Thinking-1（2026-06）**（屏幕）：

- mid-trained base → **3 个 specialist RL “climbs”**（如 STEM）  
- **trace-distillation SFT** 合并 climbs  
- 再 **最终 RL climb** → 成品  

**更接近 DeepSeek R1，而非 V4/MOPD**。屏幕注明：并非唯一不做 MOPD 的实验室。

口播：Nathan 曾在群聊称其为 **conservative recipe**——Finbarr 认同：新团队想一次改太多，配方容易 **被自身复杂度压垮**；先执行稳的 R1 变体是好选择。开放问题：**trace-distillation SFT** vs **on-policy MOPD** 的最终增益差多大？Nemotron Ultra 表里有「相对教师走了多远」的线索（两人曾切到 PDF 表格细看；笔记不臆造表内数字，**以报告为准**）。

---

## 16. Kimi K2.5 与 GLM-5：没有 MOPD 也能冲

![Kimi K2.5](slides/21_kimi_k25.webp)

**Kimi K2.5（2026-01）**（屏幕）：**text-only SFT → 联合 text–vision RL**（coding / vision / reasoning / agentic）；**未提 MOPD**。口播还提到 agent swarm / 编排向能力（图示 **以屏幕为准**）。

![GLM-5 staged RL](slides/20_glm5.webp)

**GLM-5（2026-02）**（屏幕）：Base → SFT → **Reasoning RL → Agentic RL → General RL**；跨阶段蒸馏。屏幕结语：**MOPD 尚未一统江湖，但势头猛。**

口播对比：

- Kimi / GLM 配方叙述上更接近 **SFT +（可分阶段的）RL**，少谈专家数量与 MOPD——**呈现方式本身会扭曲比较**，实际内部可能更接近。  
- Finbarr：Kimi 与 GLM 都谈 **temperature schedule**，但方向 **互相矛盾**（一个主张高→低，一个低→高）——其它报告未必讨论这种「脏细节」。  
- Nathan：中国实验室更愿意公开 **抠细节**；NVIDIA 文则常是长篇「如何造教师」清单，有用但读感不同。  
- 架构分叉口播：中方多收敛 **sparse attention**（DeepSeek DSA、MiMo sparse attention 等）；美方例（NVIDIA / Ai2）更多 **hybrid / Mamba 类**——**有趣分叉，两人未深挖结论**。

![So, where are we going from here?](slides/22_where_next.webp)

收束投影片后进入开放讨论。

---

## 17. 开放讨论：environments、Tinker 与商业模式

![开放讨论画面](slides/23_open_discussion.webp)

> **说明**：Interconnects 发布文稿在约 **39:12–45:51** 有缺口；以下该段要点主要来自本地 whisper 补记（英文 ASR，专名可能不准），并与缺口前后 Interconnects 文稿衔接。

### 17.1 Agent environments：贵、可并行、激励难

Nathan 问：开放模型 / 后训练在当下「环境狂热」里怎么看？两件事——**(1) environments 是不是一阵风；(2) 理想配方如何面对它。**

Finbarr：年初发推说想买 environments 后，邮箱与私人电话被淹没（口播：有人凌晨两点打电话）。报价印象约 **\$100k / environment** 量级（更像复制复杂 Web app，例如 DoorDash 类 clone），另约 **\$50k/年** 维持；**未必含 prompts / 训练数据**。

讨论要点：

- 若只卖「可交互软件世界」而不绑定 **已验证能抬指标的 prompts**，实验室付溢价意愿更弱。  
- Nathan **对开放侧 environments 没那么悲观**：它可并行；若激励设计对，小团队可做 **域内好环境 + 好 eval**，开放后训练实验室再组合——比「整支学术队硬扛完整 frontier 配方」更可行。  
- Finbarr 乐观面：一旦某环境被证明有价值，**原厂**（DoorDash / Harvey 类）可能为营销/生态主动放出官方环境或难评测。  
- 悲观面：RL 公司想把同一环境卖给多方；若买家要求 **排他**，价格可能跳到更高量级（口播举例到约 **\$500k** 量级），把开放实验室甩开。  
- Nathan：存在「付更多钱以换 **可公开发布权**」的价位档——很酷，但极少机构做得到。

### 17.2 Tinker 类 API：科研友好，商业夹心

Nathan 对 **Tinker 风格 API**（托管 RL/微调接口；亦有可自建 GPU 的开源仿品）心态 **矛盾**：

- **利**：中小团队与学术会用它做出可分享研究；隐藏 **vLLM / 管线** 复杂度，让研究员专注有趣部分。  
- **忧（开放科学）**：过多收敛到少数托管 API；Thinking Machines 等能以规模价拿算力，学术有限配额难做超大 MoE run。  
- 预期：一年后这类 API 上的产学论文都会更多——他态度偏 **淡然**。

Finbarr 接商业问题：历史上 **RL-as-a-service / fine-tuning-as-a-service** 大多没做起来；口播称 OpenAI 已关或在关部分 RL/微调产品（**以当时事实为准，可能变化**）。

Nathan（Interconnects 文稿接续）：

- **Cursor** 用 **Fireworks** 做训练；Fireworks 一类能力含 **fast weight transfer** 等，利于放大 **RL 推理算力**。  
- 商业层级直觉：**卖裸算力** 一般；**卖推理 tokens** 很好；**Tinker 类** 若不能导向卖 tokens，则夹在中间——靠批发算力差价吃一点 margin。  
- **生存关键**：让微调 API **喂进自家推理业务**——你在我的栈上训、权重可自有，但 **训练动态与推理引擎对齐**，形成锁定。  
- Finbarr：还有 **利用率**——多租户共享；对学术或新后训练小团队，先用 Tinker 类比一上来租 **成千上万联网高端 GPU** 更可持续。

Nathan：还有别的后训练热评吗？→ 转入职业话题。

---

## 18. 职业建议：探索 vs 收割

![职业讨论画面](slides/24_career_advice.webp)

Finbarr 好奇（自认非资本/算力分配者）：实验室如何在 **预训练 vs 后训练** 间分配算力与编制？公开极少——Nathan：这是最难套话的决策，直接暴露「他们认为下一美元进步从哪来 / 自己哪弱」。

Nathan 转问：面对「趁梯子收走前冲进实验室搞钱」的狂热，该优化什么？

Finbarr 框架：

- 用 RL 的 **explore vs exploit** 看自己的时间：在做 **长期可迁移的能力**，还是 **短视收割**？  
- 往往 **高薪处也有最多资源与可学之事**（OpenAI / Anthropic 等）——要判断机会属于哪类。  
- 反例：2021–22 若为了 crypto/NFT 离开 DeepMind 类工作，他会视为错误。  
- 避免纯「找数据商买数据 → 训一下 → 报好坏」而学不到科学结论的活；更看重能做 **科学判断** 的岗位。  
- **Ai2、Marin** 等学术向实验室预算买不起海量数据，被迫靠科学创新——口播称赞某篇 **Almix** 论文（转写名，**以原文名为准**）既科学又推进 SOTA。

Nathan（不住湾区）：每次去湾区都觉得 junior 对机会成本 **过度惊恐**。已建立声誉的人说话容易，但仍鼓励：**有信念就去做**，别只挤进大实验室 / neo-lab 漏斗——他很少听到 junior 在那些地方拥有 **最高杠杆、最有趣** 的责任（贡献有意义、人很酷 ≠ 你在做最有杠杆的事）。

Finbarr 自嘲履历偏机会主义，但两段故事同主题——**高信念深耕**：

1. DeepMind **Alberta**（收购收购 University of Alberta 扑克/博弈论组）：他们对计算博弈论的信念使其成为领域双雄之一，再被 acquihire。  
2. Ai2：如 Kyle、Dirk 等在 LM 爆发前就长期做 NLP，长任期后迎来强机会。  

主题：**若坚信某方向重要，把自身练到极强，并不亏。**

Nathan：世界需要更多样的路径；对「deal labs / neo labs」能否真正做出差异化存疑——体量太大后，多数仍会做 **彼此相似** 的事；要用 **百亿级估值** 去赌不被 OpenAI/Anthropic 副业碾碎的创新，很难。Finbarr：超大种子轮（口播举例 **\$200M / \$1B**）又逼你 **很快交出结果** 才能继续长——张力巨大。

收尾：约定话题 **to-be-continued**；Finbarr 感谢有机会把近期读报告的思考公开；Nathan 欢迎返场。

---

## 19. 工程经验

1. **先问组织能不能扛**：配方复杂度上限常常是 **org chart + 工作流**，不是 loss 公式；开放实验室套用「简单三阶段」可以很强，但别假装那就是 2026 frontier。  
2. **记住四次范式切换**：InstructGPT 三步 → Llama/Tülu 实用迭代 → **R1 式大规模 RLVR** → **多教师再合炉（常 MOPD）**。  
3. **MOPD 三件套**：**N 域专家**（SFT+RL）→ **学生 on-policy rollout** → 对相关教师 **reverse-KL**；可嵌进现有 RL 栈。  
4. **专家合并不是免费的**：师生管线不一致会导致 **OOD 监督**；可能需要对齐、分阶段用中间 checkpoint，而不是只蒸「最终专家」。  
5. **蒸馏一词先消歧**：蒸闭源 ≠ 蒸域专家再合回；本场焦点是后者。  
6. **DPO / 经典 RLHF 段未死**：潮流前沿可「退场」，但 bootstrap、算力紧或特定报告（如 Nemotron Super）仍可能显示大增益——**用消融说话**。  
7. **SFT 在 R1 叙事里常是 cold start**；偏好更多并进 RL 奖励侧——设计阶段时想清楚监督数据的 **使命**。  
8. **没有 MOPD 也能出强模型**（MAI / Kimi / GLM 叙事）；比较实验室时要折现 **写作选择**，不要只比框图。  
9. **Environments 生意**：软件世界贵、可排他、可并行；开放侧更需要 **好激励 + 可训练 eval**，而非只买玩具沙盒。  
10. **微调 API 要通向推理**：Tinker 类降低研究门槛，但商业上需把客户绑进 **token 推理**；学术上警惕过度收敛托管栈。  
11. **职业优化长期可迁移的科学能力**；高信念深耕 > 纯追最高 headline 薪酬的短视收割。  
12. **读报告时同时读「组织」**：多教师、多轮 RL、并行师生开发——每个框背后都是编制与排期。

---

## 20. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / 转写 | 笔记采用 |
| --- | --- | --- | --- |
| 视频时长 | `ffprobe` **3395.73 s** ≈ 56:36 | 描述 ~56:36 | **3395.73 s** |
| 上传日 | YouTube **20260616** | Interconnects Jun 16, 2026 | **2026-06-16** |
| 播放列表序号 | 任务指定 **index 10** | — | **10** |
| 幻灯片页数 | 页脚 **n/19**；PDF **19** 页 | — | **19** |
| Olmo 3 发布 | 口播 **2025-11**（感恩节） | 屏幕 Olmo 3 **Dec. 2025**（论文/卡点） | **口播发布 11 月；屏幕 Dec 2025 以课件为准** |
| Tülu 3 | 屏幕 **Tülu 3 (Nov. 2024)** | 转写 Tulou / Tilu | **Tülu 3** |
| MiMo Flash | 屏幕 **MiMo Flash v2** | 转写 NeMo Flash / MimoFlash | **MiMo Flash v2** |
| Kimi K2.5 | 屏幕 **Kimi K2.5** | 转写 Qemi / KBK / QEM / Kimi K2.6（描述章节） | **以屏幕 Kimi K2.5 为准**；描述里 “K2.6” 视为笔误 |
| DeepSeek R1 | 屏幕 **R1** | 转写 DeepSeeker-one | **DeepSeek R1** |
| rejection sampling | 屏幕 | 转写 projection sampling | **rejection sampling** |
| V3-0324 | 社区/报告常用名 | 转写 O3-24 | **V3-0324（以 DeepSeek 更新叙事为准）** |
| V4 时间 | 屏幕 **Apr '26** | 口播 April 26th / April 2026 | **2026-04（以屏幕为准）** |
| MOPD 教师数 | 屏幕 **>10**（V4 / Nemotron） | — | **以屏幕为准** |
| MiMo 专家数 | 屏幕 **~6** | — | **~6** |
| Environment 报价 | — | whisper：**~\$100k** + **~\$50k/年**；排他或至 **~\$500k** | **口播量级，非报价单** |
| Almix 论文 | — | 口播 “Almix” | **转写不确定，以 Finbarr 所指原文名为准** |
| 39:12–45:51 文稿 | Interconnects **缺失** | 本地 whisper 补 | **已补；专名以语境校正** |
| 字幕获取 | yt-dlp 自动字幕 **429**；TubeAlfred **0 credits** | — | **Interconnects 文稿 + whisper 缺口补** |

---

## 21. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=sbXEPxIazqY |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集幻灯片 HTML | https://rlhfbook.com/teach/course/conversation-01/ |
| 本集 PDF | https://rlhfbook.com/teach/course/conversation-01/slides.pdf |
| Interconnects 详注/文稿 | https://www.interconnects.ai/p/frontier-post-training-recipe-review |
| 课程主页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| 代码入口 | https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| 此前 Finbarr 访谈 | https://www.interconnects.ai/p/finbarr-timbers |
| Discord | https://discord.gg/yz5AwK4gBR |
| Colloquium | https://github.com/natolambert/colloquium |
| 讲者站 | https://natolambert.com/ |
| Interconnects | https://www.interconnects.ai/ |

**报告/模型入口（课件脚注，便于深挖）**

| 主题 | 入口 |
| --- | --- |
| InstructGPT | https://arxiv.org/abs/2203.02155 |
| Llama 2 | https://arxiv.org/abs/2307.09288 |
| Llama 3 | https://arxiv.org/abs/2407.21783 |
| Tülu 3 | https://arxiv.org/abs/2411.15124 |
| Olmo 3 | https://arxiv.org/abs/2512.13961 |
| DeepSeek R1 | https://arxiv.org/abs/2501.12948 |
| MiMo-V2-Flash | https://arxiv.org/abs/2601.02780 |
| GLM-5 | https://arxiv.org/abs/2602.15763 |
| DeepSeek V4 PDF（课件链） | https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf |
| Nemotron 3 Ultra 报告（课件链） | https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf |
| MAI-Thinking-1 | https://microsoft.ai/news/introducing-mai-thinking-1/ |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
