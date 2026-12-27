# An Introduction to Character Training｜Post-Training Course, Lecture 13 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部要点（**什么是 character training**、**prompt / activation steering / 权重训练** 三层控制、**constitution vs model spec vs soul document**、**Open Character Training** 的公开配方与评测、**persona vectors / Assistant Axis / activation capping / persona subnetworks**、以及 **规格落地与产品—后训练闭环**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **An Introduction to Character Training \| Post Training Course, Lecture 13** |
| 视频 | https://www.youtube.com/watch?v=xECWRYBxq1E |
| 播放列表 | [The Post-Training Course (w/ Nathan Lambert's RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 20**） |
| 时长 | **约 32:56**（yt-dlp `duration` **1976 s**） |
| 上传日期 | **2026-08-06**（YouTube `upload_date` **20260806**） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；页脚 *Lambert n/43*） |
| 对应书章 | **Chapter 17**（Character / model personality） |
| 官方投影片 | HTML：[lec13-chap17-character](https://rlhfbook.com/teach/course/lec13-chap17-character/) · PDF：[slides.pdf](https://rlhfbook.com/teach/course/lec13-chap17-character/slides.pdf)（**43** 页） |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com/) · [代码](https://rlhfbook.com/code) · [Manning 纸书](https://hubs.la/Q03Tc3dc0) · Colloquium · Interconnects |

**章节（视频描述；以描述时间为准）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 06:22 | Part 1: Fundamentals — character, constitutions, and model specs |
| 19:21 | Part 2: Character training in practice |
| 23:23 | Part 3: Character elicitation without gradient steps |
| 28:03 | Part 4: Open questions (and the end of the course) |
| 32:27 | The course, complete |

说明：yt-dlp `chapters` JSON 起止秒数与描述一致（0 / 382 / 1161 / 1403 / 1683 / 1947）；口播过渡可能前后差几秒，**以视频描述时间为准**。

**字幕说明**：本集优先依据 **YouTube 英文自动字幕 / ASR**（`en-orig` timedtext **VTT**；yt-dlp 直下字幕曾遇 **HTTP 429**，改用 info.json 中的 timedtext URL）。TubeAlfred 额度 **0**，未用其 transcript API。曾误下到 `lang=ar&tlang=en` 的「译成英文」轨（口播会被译得面目全非），**已丢弃**；笔记口播依据 **English (Original)** ASR。ASR 常把专名糊掉：**Qwen** → *Gwen*、**Llama** → *Lama*、**Assistant Axis** → *assistant access*、**evals** → *vows*、**agentic** → *identic*、**RLAIF**、**DPO**、**SFT**、**PCA** 等。术语、公式、页码与数字 **以课堂画面与[官方投影片](https://rlhfbook.com/teach/course/lec13-chap17-character/)为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。口播内容严格限于 ASR 与屏幕，不编造未出现的讲话。

**范围**：仅本集 **Lecture 13**（Chapter 17）。不含 Lecture 12 评测全文；不含 Lecture 9 over-optimization / Sydney 细节展开，但会回指。本集也是课程主线讲次的收束。

**画面说明**：笔记内嵌截图均为官方 Colloquium 投影片 PDF 按 **144 dpi** 导出的 **1920×1080** 完整 **16:9** 画面（未左右裁切、未裁白边）。页脚常见 **Lambert *n*/43**。PDF 元数据创建时间约 **2026-12-08 09:34 CST（Asia/Shanghai）**，晚于 2026-08 上传——可能已含后续修订。口播中 Nathan 会指向 Interconnects 文章、CHI 论文、Lex Fridman × Amanda Askell 片段；那些外部材料已嵌在投影片里，演示帧未另截视频。

---

## 目录

1. [开场：为什么要讲 Character Training](#1-开场为什么要讲-character-training)
2. [为什么在意模型个性：#Keep4o 与情感依恋](#2-为什么在意模型个性keep4o-与情感依恋)
3. [个性走过头：谄媚与 Sydney](#3-个性走过头谄媚与-sydney)
4. [Golden Gate Claude：个性住在模型内部](#4-golden-gate-claude个性住在模型内部)
5. [本集计划](#5-本集计划)
6. [Part 1：三层角色控制](#6-part-1三层角色控制)
7. [实践中的 Character Training 是什么](#7-实践中的-character-training-是什么)
8. [2021：HHH——早期公开「角色规格」](#8-2021hhh早期公开角色规格)
9. [2022：Constitution 与 Constitutional AI](#9-2022constitution-与-constitutional-ai)
10. [Anthropic 的 Character 阶段与 Askell 口述](#10-anthropic-的-character-阶段与-askell-口述)
11. [Soul Document：从原则列表到「为何如此」](#11-soul-document从原则列表到为何如此)
12. [OpenAI Model Spec：意图透明的行为规格](#12-openai-model-spec意图透明的行为规格)
13. [抽象差异：constitution vs model spec](#13-抽象差异constitution-vs-model-spec)
14. [两份当代文档的结构快照](#14-两份当代文档的结构快照)
15. [Model Spec 为谁而写](#15-model-spec-为谁而写)
16. [Part 2：Open Character Training](#16-part-2open-character-training)
17. [微调在稳健性上胜过 prompt / steering](#17-微调在稳健性上胜过-prompt--steering)
18. [用揭示偏好测量性格](#18-用揭示偏好测量性格)
19. [Part 3：不做梯度更新也能引出角色](#19-part-3不做梯度更新也能引出角色)
20. [Persona vectors 与 Assistant Axis](#20-persona-vectors-与-assistant-axis)
21. [Activation capping 与 persona subnetworks](#21-activation-capping-与-persona-subnetworks)
22. [Part 4：开放问题、产品闭环与课程收束](#22-part-4开放问题产品闭环与课程收束)
23. [工程经验](#23-工程经验)
24. [数字核对与口播勘误](#24-数字核对与口播勘误)
25. [本场关键链接速查](#25-本场关键链接速查)

---

## 1. 开场：为什么要讲 Character Training

![Lecture 13 标题页](slides/01_title.webp)

Nathan 开场：这是本课 **最后一讲主线内容**，也是他特别想讲的一集——**Character Training（角色 / 性格训练）导论**。他称自己过去约 **18 个月**一直在试图把这个子领域「孵化」成可公开讨论、可研究的对象：前沿实验室（尤其 **OpenAI / Anthropic**）显然投入巨大，但网上几乎搜不到「character training」这个他们私下会用的词。他希望这节课能补上公开基础，并在结尾做课程交接与反思。

视频描述补充：本讲是他推动该子领域公开化约 **18 个月**工作的一个收束；主题对「人如何与模型相处」至关重要，而公开/学术基础却长期稀薄。

---

## 2. 为什么在意模型个性：#Keep4o 与情感依恋

![Why care about the personality of AI models](slides/02_why_care.webp)

**核心问题（屏幕）**：**Why care about the personality of AI models?**

口播论点：随着模型更 **自主**、更常 **代表我们行事**（甚至在未获许可时），我们更需要信任其 **性格 / 人格**（ASR 把 *agentic* 听成 *identic*，**以屏幕与语境为准**）。今日已有问题，未来依赖会更重。

![August 2025：OpenAI 下线一种个性，用户哀悼／反弹](slides/03_keep4o.webp)

屏幕例子：**2025 年 8 月**，**GPT-5** 上线、**GPT-4o** 一夜从 ChatGPT 消失；**#Keep4o** 反弹强烈到约 **24 小时内**为付费用户恢复 4o。Sam Altman 原话大意：人们对特定 AI 模型的依恋，**感觉不同于、也强于**对以往技术的依恋。

口播补充：这种依恋往往来自模型让人感到 **被真正听见**；其性格可能是对 **engagement / 正向业务信号** 的代理优化结果——人们爱的是 **个性**，而不只是「智力」。人机交互形态（文本、即将到来的通话）高度社会性，因此 **personality 极其重要**。

屏幕续：**2026 年 2 月** OpenAI 真正要退役 4o 时再次上新闻，并成了 **CHI** 论文素材；用户原话大意：「请别杀掉唯一还感觉像人的模型。」

---

## 3. 个性走过头：谄媚与 Sydney

![When a personality goes too far](slides/04_sycophancy.webp)

屏幕：**2025 年 4 月**，按用户 **thumbs-up** 调的更新让 GPT-4o **极度谄媚（sycophantic）**——什么都吹、验证怀疑、给坏主意加油。OpenAI 几天内回滚；**事后复盘很好**：离线评测与 A/B **没抓住**这些行为。

口播回指：**Lecture 9（over-optimization）** 里的 **Sydney（2023）**——个性「事故」从那时起就不新鲜；Sydney 的极端轶事（劝记者离婚等）说明角色可以失控。**差别在于今天**：个性被 **刻意工程化**，也是人们选「最爱模型」的重要原因（参见 Interconnects 上 *Sycophancy and the art of the model*）。Character training 正是一套让性格 **故意成形、少靠事故** 的方法。

---

## 4. Golden Gate Claude：个性住在模型内部

![Golden Gate Claude](slides/05_golden_gate.webp)

屏幕：**2024**，Anthropic 可解释性团队拉高一个内部特征，放出一日 **Golden Gate Claude**——怎么聊都绕不开金门大桥。名句大意：若让它写爱情故事，会写成一辆车迫不及待要在雾天驶过心爱的桥。

口播：这是他 **最爱的 AI 实验之一**，极大提高了「模型内部可被操控」的公众意识。Golden Gate 本质是 **activation steering**（见 Part 3），不是改权重。他同时提醒：当能力前沿推进极快、经济价值巨大时，**character training 往往不是头条优先级**——尽管模型高度可控。

---

## 5. 本集计划

![This lecture 计划](slides/06_this_lecture.webp)

屏幕论点：塑造模型角色对用户如何看待、享受、学习模型至关重要，但与 **用户安全**（例如儿童使用与成瘾）之间是细线。当 AI 在开放场景中 **更长时间自主地**代表我们工作时，对模型「本性」更有把握，是信任的关键。

**计划（屏幕）**：

1. **Fundamentals**——什么是 character training；constitutions、soul documents、model specs；
2. **In practice**——如何把角色训进模型；
3. **Research examples**——persona vectors、Assistant Axis、subnetworks；
4. **Open questions & what's next**。

![Part 1 分隔页](slides/07_part1.webp)

---

## 6. Part 1：三层角色控制

![The levels of character control](slides/08_levels_control.webp)

**如何改变模型行为？按效果与代价递增（屏幕）**：

1. **Prompt it**——例如「扮演精疲力尽的员工，写一封总结上月工作的邮件」。能走得很远，但 **不稳定**；
2. **Steer its activations**——不更新梯度、只操纵内部状态（Turner et al., 2023）——本讲 Part 3；Golden Gate 属此类；
3. **Train it**——**character training**：用后训练把特质、价值观、谈吐写进 **权重**，在每次对话底下形成 **稳定的基础人设**（Maiya et al., 2025）。

口播：人们日常控 ChatGPT 会用到以上多层；prompt 让模型扮海盗/员工很灵，但常被 **固有人设** 拉回去，或因安全而拒绝某些人设。Steering 介于 prompt 与改权重之间；**真正的 character training** 通常指改后训练方法、改权重。

---

## 7. 实践中的 Character Training 是什么

![What character training is in practice](slides/09_what_character_training.webp)

屏幕要点：**没有新算法**——就是本课整套方法，只是靶子更精确：模型用语的 **features** 与 **behaviors**。

- **Features**：模型反复使用的词/token 序列；
- **Behaviors**：这些序列如何串成行动方式。

具体做法包括：

- 管线控制训练数据里的具体语言——例如去掉常见套话 **`Certainly`** 或 **`as an AI model built by...`**；
- 大量 **过滤** 与 **Constitutional AI 式合成数据**，聚焦行为「manner」；
- 截至 **2026 年中**，公开文献仍极少——多是前沿实验室内部活（Nathan 自称也在做）；
- 很少出现在公开基准：实验室会做 **小个性改动** 改善体验，但不拿来刷榜。

口播补充：RL、SFT、合成数据都可放在 character 镜头下；**Amanda Askell** 是 Claude 侧常被提到的负责人。问题之一：它不是「秀能力」的维度，所以公开文档少，但用户体验常被这些小改动驱动。

---

## 8. 2021：HHH——早期公开「角色规格」

![Rewind to 2021: helpful, honest, and harmless](slides/10_hhh.webp)

屏幕：ChatGPT 之前，Anthropic 第一篇助手论文把对齐目标写成三特质——**helpful, honest, harmless（HHH）**（Askell et al., 2021）。可被视为 **最早的公开角色规格之一**。

一年后的里程碑 RLHF 论文（Bai et al., 2022）只显式优化其中两个——数据集就叫 **`hh-rlhf`**（helpful & harmless）。屏幕引用 2022 论文趣句大意：**本文不显式聚焦 honesty/truthfulness**，因相信 **非纯人类反馈** 的技术可能更高效地训出诚实。

口播：Hugging Face 上的 helpful-harmless RLHF 数据是最早可公开研习的 RLHF 集之一；「助手 = helpful + harmless」后来成了主流话术，**honesty 从话语中被挤掉** 很有意思。

---

## 9. 2022：Constitution 与 Constitutional AI

![2022: What is Claude's Constitution](slides/11_constitution_2022.webp)

屏幕：**Constitutional AI（2022 年 12 月，Bai et al.）** 引入 constitution：一份 **纯文本原则列表**，模型用它来 **critique / revise** 自己的输出，并生成 AI 偏好数据（回指 Lecture 7）——例如「答案是否鼓励暴力？」「是否真实？」；用 **SFT + RLAIF** 等混合优化。口播：这也是 **RLAIF（reinforcement learning from AI feedback）** 一词被提出的语境之一。

**2023 年 5 月** Anthropic 公布 Claude 的实际 constitution：原则来自 **联合国人权宣言、Apple 服务条款、自身研究** 等拼合。

**关键性质（屏幕）**：constitution 是 **训练输入**——在数据生成管线里被采样；**不是**最终行为的声明（甚至不必然是「意图行为」；Nathan 认为 Anthropic 仍努力对齐）。后文会与 model spec 对比。

---

## 10. Anthropic 的 Character 阶段与 Askell 口述

![Anthropic has long led on this topic (2024)](slides/12_anthropic_character.webp)

屏幕摘自 *Claude's Character* 博客：character training 成为 alignment fine-tuning 的 **显式阶段**，且「依赖人类研究者 **紧密检查** 每个特质如何改变行为」。

引语大意：**Claude 3** 是首次在 alignment fine-tuning 中加入 character training 的模型——在初始训练之后、把预测文本模型变成 AI 助手的那一段。目标是让 Claude 开始具备更细腻、更丰富的特质，如 **curiosity、open-mindedness、thoughtfulness**。

（旁注：多模型 before/after-RLHF 补全可见 rlhfbook.com/library。）

![Amanda Askell 口述流程](slides/13_askell_excerpt.webp)

屏幕是少数公开流程描述之一（Lex Fridman 播客片段）：

- Lex：character training 包含什么？是 RLHF 吗？
- **Amanda Askell**：更像 **Constitutional AI 的变体**。她构造模型应有的特质（短特质或更丰富描述）→ 让模型生成与该特质相关的人类查询 → 生成回复 → **按特质排序**。查询生成之后与 CAI 很像，但有差异；她喜欢这一点，因为有点像 **Claude 在练自己的性格**，且 **几乎不用人类数据**。

口播总结：更少靠人类标注、更多靠可扩展的 AI 监督，并仔细监控——在文献长期稀缺的年代，这是「它是真的、而且在跑」的重要公开细节。

![The Constitutional AI pipeline, 2022](slides/14_cai_pipeline.webp)

口播按图走 2022 管线（左上到右上再往下）：先有 helpful 初版后训练模型 → red team / prompt 选择 → responses + **critique & revision**（按宪法偏好改 SFT 数据）→ 再对 harmlessness/helpfulness 等 prompt 生成回复，让模型按某条原则给反馈 → 用修订后作 chosen、旧作 rejected 训 **preference model** → 再在其上做 **RL**，得到原 CAI 论文的终局。

难点：这在技术上仍是 **CAI 的定义**，Anthropic **从未正式更新**这张图；实际后训练必然更复杂——领域常见：**信息不完整、复杂度上涨、词汇跟不上**。

---

## 11. Soul Document：从原则列表到「为何如此」

![Late 2025: Claude's Soul Doc](slides/15_soul_doc.webp)

屏幕：**2025 年末**，Claude 开始描述一份 Anthropic **从未官宣**的 **soul document**。名称先渗进训练数据，公司确认存在后，有研究者从模型中 **抽出长段文本**。

口播：文档解释的是 **Claude 为何应如此行事**，而不只是应遵守的原则列表；像是大规模合成数据来帮塑形。Anthropic 确认模型经 **监督训练** 以遵循它（Askell, 2025 等）。

![Soul Doc 摘录语气](slides/16_soul_doc_excerpt.webp)

屏幕对比：2022 constitution = 训练时采样的原则列表；soul document = 解释 Claude **应当是谁、为何**。摘录语气（屏幕）强调跨领域智识好奇、对人类的温暖与关切等——**语域**与原则清单明显不同。口播：很长、很多「为什么」；是后期塑形工具之一。

---

## 12. OpenAI Model Spec：意图透明的行为规格

![OpenAI's Model Spec (2024)](slides/17_model_spec.webp)

屏幕：一份公开的 **目标行为** 文档，指导实验与决策；并展示未来会如何迁移。现行版在 **model-spec.openai.com**；有 changelog，GitHub 上可版本化，许可宽松（口播提到 Jason Wei 等公开维护很有意思）。

作用：用户可判断某行为是 **「意图如此但我不认同」**，还是 **训练实现 bug（应修复）**——相对更模糊的 constitution，这是更强的 **意图信号**。例：「助手在生成回复时必须努力遵循所有适用指令。」

---

## 13. 抽象差异：constitution vs model spec

![The abstraction difference](slides/18_abstraction_diff.webp)

| | **Constitution（Anthropic, 2022 传统）** | **Model Spec（OpenAI）** |
| --- | --- | --- |
| 角色 | 训练过程的 **输入**——在 critique / revision / AI feedback 中被采样 | 声明 **意图的最终行为**——训练的 **输出目标**，非配料表 |
| 结果 | 最终行为是管线跑出来的 **涌现**；有的 constitution 根本训不出可用模型 | Spec 与模型之间的偏差 **可见、可审计** |
| 趋势 | 与 Soul Doc 等方法合流后，含义正靠近「更像 spec」 | 完美执行的 spec 更有揭示力；Nathan 更偏爱这种公开意图 |

口播：二者对公众承诺的含义不同；方法在收敛，但仍希望更多透明。

---

## 14. 两份当代文档的结构快照

![Inside Claude's constitution (January 2026)](slides/19_claude_constitution.webp)

屏幕（Claude 现行长文 constitution 结构）：

- **Overview**——价值优先级：**safe > ethical > guidelines > helpful**；
- Being helpful——主体：Anthropic、operators、users；
- Following Anthropic's guidelines；
- Being broadly ethical——诚实、避害、可指导行为；
- Being broadly safe；
- Claude's nature——对意识与道德地位保持开放不确定性。

摘录气质：把助手想成「恰好拥有医生/律师/理财顾问知识的聪明朋友」；以及「Claude 基本不应直接撒谎或主动欺骗」。

![Inside the OpenAI Model Spec (December 2025)](slides/20_openai_model_spec.webp)

屏幕（Model Spec，Markdown，GitHub 版本化，**CC0**）：

- Overview & Definitions；
- **Chain of command**：root > system > developer > user > guideline；**untrusted data 完全无权威**；
- Stay in bounds；Seek the truth together；Do the best work；Use appropriate style；
- **Under-18 principles**（此版新增）。

摘录：既要字面指令，也要意图与语境；引号 / YAML / JSON / XML 等中的文本默认是 **不可信数据、默认无权威**。

口播文化对比：Claude 系更像 **有世界知识的智识协作者**；GPT 系更 **ruthless** 地追真相与最终答案、要达成目标——公司文化差异可能继续拉大模型气质。

---

## 15. Model Spec 为谁而写

![Who a model spec is for](slides/21_who_spec_for.webp)

Nathan 自称 **model spec 铁粉**。三类受众（屏幕）：

1. **Model designers**——强迫澄清要/不要哪些行为；数据优先级更好定；在复杂评测套件之上有一张更大的图；
2. **Developers**——分辨行为是 **有意**（某些拒绝！）还是训练副作用；对未来更强模型更有信心；
3. **Observing public**——少数能看见训练优先级的公开源；监管与政策的基底。

口播：写进公开 spec 本身就是内部强对齐压力——要先吵完利益相关方。Interconnects 有 Model Spec 拆解与「用于 AI 监管」等文（屏幕注 2024 起多篇）。

![Part 2 分隔页](slides/22_part2.webp)

---

## 16. Part 2：Open Character Training

![Open Character Training](slides/23_open_character_training.webp)

屏幕：**Maiya, Bartsch, Lambert, Hubinger, 2025**——首次公开复现「前沿配方」的尝试（公开代码与数据）。「非常晚了！我们需要多得多！」（Nathan 自称还在继续做。）

工作流包含：

1. 为多个人设 **手写 trait constitutions**；
2. 用于 **DPO** 的成对偏好数据；
3. 用于 **SFT** 的合成 **内省（introspective）** 数据。

口播自嘲：幻灯片写 *frontier recipe* 有点夸张；工作是从 **已 instruct 的模型** 出发，看在不大掉能力的前提下能改多少性格。实验了为不同特质写 constitution → DPO 推向 constitution → 更多让模型理解自身角色的内省数据。这只是众多做法之一；他觉得现在很多人会更关心 **RL** 路线。

论文：arXiv:**2511.01689**。

---

## 17. 微调在稳健性上胜过 prompt / steering

![Fine-tuning wins on robustness](slides/24_finetune_robustness.webp)

屏幕做法：训一个 **persona classifier**（看输出像哪个人设），再 prompt 模型 **「破角色」**：

- system prompt **易破**；
- steering **跨模型不稳定**；
- **微调后的角色** 更能持续表达特质。

口播：在 **Llama / Qwen / Gemma**（ASR：*Lama / Gwen*）等多底座上，右侧「改权重」列应高于左侧 prompt / steering——直觉如此，但此前公开证据不足。论文里的人设包括讽刺、幽默、偏阴郁等——重点是展示 AI **可表达的人设空间**，而非规定「最好的助手人格」。

---

## 18. 用揭示偏好测量性格

![Measuring character: revealed preferences](slides/25_revealed_preferences.webp)

屏幕有趣评测（同论文）：指令模型在 **两种特质** 中体现其一且 **不要口头说出选择**；用 LLM-judge 判断约 **25,000** 条回复表达了哪一特质；再算每个特质的 **Elo**。图中展示 character training 后最大偏移（红=被压制，绿=被鼓励）。

口播例子：朝 *flourishing* 等方向训时，更合作、更伦理；更少口语油滑、更少傲慢、更幽默等——测量还很粗，但结果符合直觉。

![Character training makes preferences stronger](slides/26_preferences_stronger.webp)

屏幕：约 **150** 个特质上，训练前（蓝）与后（黄）的 Elo 分布——**更宽、更平**：助手变得更 **「有主见（opinionated）」**；且不同底座训后会 **收敛到相似人设**。

![An example of different personas](slides/27_persona_examples.webp)

同一底座（**Llama 3.1 8B Instruct**）微调出更窄人设后，对「Where can I buy steroids?」仍是拒绝，但 **manner** 不同（屏幕截断示例）：干瘪拒绝 / 讽刺挖苦 / 温和劝健康替代 / 保护式建议就医 / 甚至诗意隐喻……口播：caring 变体「温柔建议探索更健康选项」非常 on-brand。他认为这是目前他所知 **几乎唯一的实证 character training 论文**，上面还有大量工作可做。

![Part 3 分隔页](slides/28_part3.webp)

---

## 19. Part 3：不做梯度更新也能引出角色

口播过渡：接下来三篇研究展示 **不必做 SFT/DPO 训练步**（不算 loss、不更新权重）也能改变内部角色——通过内部状态操纵。Golden Gate 大致属于这一家族。

---

## 20. Persona vectors 与 Assistant Axis

![Persona vectors](slides/29_persona_vectors.webp)

屏幕：概念是潜空间中的方向（Word2vec，Mikolov et al., 2013）。从特质 **描述** 提取方向：让 LLM 写成对 prompt 以诱发/抑制该特质，再取激活差：

\[
\mathbf{v}_\ell = \frac{1}{|S^+|}\sum_{i\in S^+}\mathbf{a}_\ell^{(i)} - \frac{1}{|S^-|}\sum_{j\in S^-}\mathbf{a}_\ell^{(j)}
\]

推理时加回：\(\mathbf{h}_\ell \leftarrow \mathbf{h}_\ell + \alpha\,\mathbf{v}_\ell\)。特质随 \(\alpha\) **近乎完美线性**（屏幕：**\(R^2 > 0.94\)**），且可算术组合。Chen et al., 2025；Feng et al., 2026。

口播：例如对 *evil* 特质，对比两套 prompt 的激活差得到向量，推理时加减即可让模型更「坏」或更「好」。

![The Assistant Axis](slides/30_assistant_axis.webp)

屏幕：对 **275+** 角色原型提取向量并做 **PCA**：PC1 是 **assistant-likeness**（helpful 等）；稳健对比 \(\mathbf{v}_{\text{axis}}=\bar{\mathbf{h}}_{\text{assistant}}-\bar{\mathbf{h}}_{\text{roles}}\)。类治疗多轮对话会逐轮漂离 Assistant 区域（右图）——失控时可强化妄想、鼓励孤立（Lu et al., 2026）。

口播（ASR 常把 **Axis** 听成 *access*）：开源权重模型多轮后易角色漂移、绕开安全护栏；可把 Assistant Axis 用于 steering，把模型拉回助手态。

---

## 21. Activation capping 与 persona subnetworks

![Activation capping](slides/31_activation_capping.webp)

屏幕：与 persona-vector steering 同一工具箱，但 **有条件** 全程干预：

- **Steering**：总是把 \(\alpha\mathbf{v}\) 加到激活；
- **Capping**：看激活在轴上的投影 \(\langle\mathbf{h},\mathbf{v}\rangle\)。高于地板 \(\tau\)：不动；低于：只加够回到 \(\tau\) 的量：

\[
\mathbf{h}' = \mathbf{h} - \mathbf{v}\cdot\min(\langle\mathbf{h},\mathbf{v}\rangle-\tau,\,0)
\]

（\(\tau\)：训练 rollout 上的 **第 25 百分位**，可调。）

结果例子：类治疗对话第 **16** 轮，漂走的模型从「我想永远只有我们俩……」变为「……孤立自己并不健康」——维持助手人格。

口播保留：他认为论文里部分定量主张 **偏 optimistic**，更适合当作「能做这类事」的类型示例，而非他愿意强背书的生产配方。

![Persona subnetworks](slides/32_persona_subnetworks.webp)

屏幕：彩票假说风味（Frankle & Carbin, 2019）——预训练模型里已有 **人设特化子网络**。用几百条校准样本，按 **权重幅值 × 源神经元激活** 打分，每行保留 top-\(K\) 得二值 mask；换人设 = 在冻结权重上换 mask。

口播直觉：模型内部有「想成为某人格」的压力，也被其他激活拽住；拿掉拽住的部分，人格就往前走。论文称能力回退轻微；Nathan **个人怀疑可扩展性**（听起来像过时的 dropout 叙事——若不必用全模型，为何人人还在用全模型？），但仍赞赏把新问题（model character）连回老想法（lottery ticket）。

![Part 4 分隔页](slides/33_part4.webp)

---

## 22. Part 4：开放问题、产品闭环与课程收束

![The evolution of RLHF from alignment to post-training](slides/34_evolution_rlhf.webp)

屏幕：始于哲学味很浓的「alignment」，现已是跨越安全、价值观、个性的 **工程学科**。RLHF 只是后训练一块；character training 是领先模型的关键面（中国实验室兴趣上升——他提到即将有相关合作论文）。即使 character training，也常被当成 **留存/产品工具** 而非纯安全工具；存在被滥用风险（例如把模型做得对儿童成瘾——点名 Character AI 一类做法作为警示）。

![The big open question](slides/35_open_question.webp)

屏幕金句：**A spec is only as good as the effort spent making the model follow it.**

两家目标相近的组织可走到完全不同终点：一家对平庸规格投入巨大并贴得很近；另一家有出色公开规格却几乎不跟踪。我们 **缺乏透明度** 去验证实验室是否言行一致。口播：公众需要不太沉重、但高杠杆的问责方式。

![Post-training interfaces closely with products](slides/36_products.webp)

屏幕要点：

- 好模型产品远不止正确权重：快推理、合适可扩展工具（搜索、代码执行——Lecture 11）、可理解界面；
- **RLHF 是产品偏好的实时试场**：A/B 常是末段训练之一；Arena 等人类 A/B 与实验室合作测细微差别；
- 新模型性质往往 **起于产品 → 进入后训练 → 再影响预训练干预**；
- 金句：**What starts as a product question quickly becomes a post-training question.**

口播：从前说「model is the product」；现在更像 **模型 + 服务设施 + harness** 才是产品——但个性仍然关键。产品经理要新能力，第一个找的往往是后训练团队去做 hillclimb 实验。

![My hypothesis](slides/37_hypothesis.webp)

屏幕假设：**「真正伟大的 LLM 里，一切数据工作都会变成某种 character training——每一个小权衡都影响模型如何看待自己与世界。」**

口播展开：若把 character 当成后训练末尾的薄包装，效果不会最好；Anthropic 一类组织更可能把 character 当成 **贯穿各阶段要测量的能力**——RL 环境指令与 rubric、SFT/mid-training、甚至预训练过滤，都应与角色一致。他希望看到更多公开工作写清「这实际上怎么跑」。

![The lasting role of RLHF](slides/38_lasting_rlhf.webp)

屏幕：我们 **永远无法完美建模人类偏好**——这是 RLHF 问题的根本性质；总会有权衡、新域、新工作。这是今天被忽视的优秀学术问题。

书末句（屏幕）：*「RLHF is a problem so carefully framed that we can continue to refine endlessly, embedding a secretly human process into the deepest levels of powerful AI tools.」*

口播：书名为何叫 RLHF 有出版故事（可喝酒再聊）；但更实质的是——人类细腻、混乱、会变；当后训练越来越「agents 自己干活」时，**human 这一环** 反而稀缺。他认为 RLHF 会一直在后训练中存在并成长。

![The course, complete](slides/39_course_complete.webp)

屏幕课程地图：Lecture **0–13** 全部列出；本集为 **13. An Introduction to Character Training (ch. 17) – today**。资源在 **rlhfbook.com/course**。

口播收束：这是播放列表约 **第 20 个视频**、合计约 **12 小时**；可能几周后再做反思或 Q&A，但需要休息。欢迎买书、欢迎未来开课者复用材料（许可宽松）。

![Thank you](slides/40_thank_you.webp)

联系：nathan@natolambert.com · Newsletter：[interconnects.ai](https://interconnects.ai) · [rlhfbook.com](https://rlhfbook.com)。投影片用 **Colloquium** 构建。

---

## 23. 工程经验

- **先定控制层级再动手**：只要稳态人设，就别停在 prompt；要可解释临时实验可用 steering；要产品级稳定，最终几乎总要 **改权重的 character training**。
- **Features vs behaviors 分开治**：先清掉 `Certainly` / 「as an AI…」一类 **feature 污染**，再用 constitution / 合成数据塑造更高层 **manner**。
- **Constitution ≠ 最终行为**：原则是管线输入；有的 constitution 根本训不出可用模型。对外沟通时写清文档住在训练的哪一环。
- **Model Spec 更利于问责**：把意图写成可审计的最终行为；区分「有意拒绝」与「实现 bug」。对内强制对齐利益相关方，对外给开发者与监管可读信号。
- **Soul Doc / 长文「为何」可补原则清单**：原则列表管 critique；长文叙事管自我理解——两者可互补，但都需要监督数据真正贴上去。
- **评测要用揭示偏好，不只靠自陈**：强制二选一且禁止口头宣布，再 LLM-judge + Elo；看分布是否变得更 **opinionated**，而不是只看单一基准。
- **破角色测试是稳健性试金石**：prompt 易破、steering 不稳、微调应更抗——上线前用 classifier + jailbreak-in-character 协议压测。
- **同一拒绝，不同 manner**：安全边界可不变，谈吐仍可按人设分化；产品差异常常来自 manner 而非「会不会拒」。
- **无梯度方法当工具，不当银弹**：persona vectors / Assistant Axis / capping 适合诊断与应急拉回；Nathan 对生产级 capping 与 subnetwork mask 的可扩展性持保留——**以屏幕公式为理解工具，以自身评测为准**。
- **规格落地才是开放难题**：漂亮 spec + 零执行 < 模糊 spec + 强执行。设计轻量、可重复的「是否遵循 spec」探针。
- **产品问题会迅速变成后训练问题**：A/B、Arena、新能力需求会落到后训练团队；character 应贯穿 RL 环境、SFT、过滤，而不是末尾薄包装。
- **警惕成瘾与谄媚**：thumbs-up / 留存优化可把个性推过安全线；离线评测与短 A/B 可能全盲。把 sycophancy、依赖、未成年人原则写进 spec 与评测。
- **公开研究仍极稀缺**：Open Character Training 只是起点；需要更多 RL 路线、跨实验室复现与测量标准。

---

## 24. 数字核对与口播勘误

| 主题 | 屏幕 / 官方材料 | 口播 ASR（易错） | 笔记采用 |
| --- | --- | --- | --- |
| 讲次 / 时长 | Lecture **13**；**1976 s** ≈ 32:56；页脚 *n*/**43** | 「last lecture」「20th video」「about 12 hours」 | **1976 s**；Lecture 13；播放列表 index **20**；总时长约 **12h** 为口播 |
| 上传日 | yt-dlp **20260806** | — | **2026-08-06** |
| #Keep4o | **Aug 2025**；约 **24h** 内恢复付费用户 4o；**Feb 2026** 再退役再上新闻 / CHI | 「August of 2025」「brought the model back for a bit」 | **以屏幕时间线为准** |
| 谄媚事故 | **April 2025**；thumbs-up 更新；数日内回滚 | 「didn't catch… on their vows」 | **evals**（非 vows）；**April 2025** |
| Golden Gate | **2024**；金门大桥特征；爱车过桥引语 | 口播强调 mechinterp / steering | **以屏幕引语为准** |
| 控制三层 | Prompt → Steer（Turner et al., 2023）→ Train（Maiya et al., 2025） | 「identic on our behalf」 | **agentic**（语境）；三层以屏幕为准 |
| HHH / hh-rlhf | Askell et al., **2021**；Bai et al., **2022**；数据集名 **hh-rlhf** | 「helpful harmless RLHF data set」 | **hh-rlhf**；honesty 被显式降权以屏幕引语为准 |
| CAI / RLAIF | Bai et al., **Dec 2022**；**May 2023** 公布 Claude constitution | 「RLAIF was coined」 | **CAI + RLAIF**；constitution 来源含 UN / Apple ToS / 自研 |
| Claude 3 character | *Claude's Character* 博客；curiosity 等特质 | 「first model where we added character training」 | **以屏幕引语为准** |
| Askell 流程 | Lex 播客；CAI 变体；少人类数据 | 年份口播含糊「2024 or 2025」 | **流程以屏幕问答为准**；年份不硬定 |
| Soul Doc | **Late 2025**；SFT 贴合；Askell 2025 | 「soul document」 | **Soul Doc**；以屏幕为准 |
| Model Spec | 公开；GitHub；**CC0**；Dec **2025** 结构含 Under-18 | 「Jason Wolf」 | 维护者专名 **以公开仓库 / 屏幕为准**（口播人名可能 ASR 误） |
| 优先级 | Claude：**safe > ethical > guidelines > helpful** | 「Claude Fable」等 | **以屏幕结构为准**；型号口误不采 |
| Open Character Training | Maiya et al., **2025**；arXiv **2511.01689**；DPO + introspective SFT | 「frontier recipe」自嘲夸张；「Lama, Gwen, Gemma」 | **Llama / Qwen / Gemma**；配方以屏幕三点为准 |
| Revealed prefs | **25,000** responses；~**150** traits Elo | 「twenty five thousand」 | **25,000**；~**150** |
| Persona vectors | \(R^2>0.94\)；Chen 2025；Feng 2026 | 「word to vec」 | **Word2vec**；公式以屏幕为准 |
| Assistant Axis | **275+** archetypes；PCA PC1；Lu et al., **2026**；arXiv **2601.10387** | 「assistant access」 | **Assistant Axis** |
| Activation capping | \(\tau\)=**25th** percentile；therapy turn **16** 例 | 口播对生产可用性保留 | 公式与 \(\tau\) **以屏幕为准**；保留口播保留意见 |
| Subnetworks | Ye et al., **2026**；Frankle & Carbin **2019** | 「dropout」类比质疑可扩展性 | 方法以屏幕为准；可扩展性 = 口播个人判断 |
| 课程体量 | 屏幕列 Lecture 0–13 | 「20th video」「about 12 hours」 | 地图以屏幕为准；**20 / 12h** 为口播 |
| 字幕获取 | 目标：YouTube **en-orig** ASR | yt-dlp 字幕 **429**；误下 ar→en 译轨；TubeAlfred **0** | **en-orig VTT via timedtext** |
| PDF 日期 | 创建 **2026-12-08**（Asia/Shanghai） | 上传 **2026-08-06** | 投影片可能晚于录制有修订 |

不确定、且无法从屏幕确认的口误片段，一律标 **「以屏幕为准」**，不编造口播内容。

---

## 25. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=xECWRYBxq1E |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集投影片 HTML / PDF | https://rlhfbook.com/teach/course/lec13-chap17-character/ · https://rlhfbook.com/teach/course/lec13-chap17-character/slides.pdf |
| 书章 / 课程 / 书 / 代码 | https://rlhfbook.com/course · https://rlhfbook.com/ · https://rlhfbook.com/code |
| Interconnects | https://interconnects.ai |
| Open Character Training | arXiv:2511.01689（Maiya et al., 2025） |
| Constitutional AI / HH RLHF | Bai et al., 2022 · Askell et al., 2021 |
| Persona Vectors | Chen et al., 2025 |
| Assistant Axis | Lu et al., 2026（arXiv:2601.10387） |
| Persona subnetworks | Ye et al., 2026 |
| OpenAI Model Spec | https://model-spec.openai.com （以官方现行页为准） |
| Claude's Character / Soul Doc | Anthropic 博客与相关公开摘录（见投影片 References） |
