# 【生成式人工智能与机器学习导论 2025】第 7 讲：大型语言模型的学习历程

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `YJoegm7kiUM`](https://www.youtube.com/watch?v=YJoegm7kiUM)  
> **官方完整标题**：【生成式人工智慧與機器學習導論2025】第 7 講：大型語言模型的學習歷程  
> **时长**：约 1:58:35（媒体 ≈7114.60 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)（11/14：生成式人工智能是怎么被训练出来的）  
> **课程页标注投影片**：[`LLM.pdf` / `LLM.pptx`](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/LLM.pdf)（页面链到的「course」档；内容主体实为早期「一堂课搞懂生成式 AI 原理」提纲，**本讲课堂动画／公式以视频截图为准**）  
> **前序**：第 5–6 讲已建立「文字接龙＝分类＋Cross-Entropy」「Initialization／Pre-train」；**本讲只整理 LLM 标准三阶段：Pre-training → SFT → RLHF**。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`）。专有名词、数字、图表以**课堂画面**为准；与课程页 PDF 冲突时标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体／英文可保留引号。术语、公式、URL、论文名保留原文。

---

## 目录

1. [开场：三阶段与 Alignment](#1-开场三阶段与-alignment)
2. [文字接龙仍是分类；阶段之间是 Initialization](#2-文字接龙仍是分类阶段之间是-initialization)
3. [从机器学习三步骤看：主要改的是「资料／Loss」](#3-从机器学习三步骤看主要改的是资料loss)
4. [Pre-training：语言知识、世界知识与海量语料](#4-pre-training语言知识世界知识与海量语料)
5. [算力权衡与 Chinchilla Scaling Law](#5-算力权衡与-chinchilla-scaling-law)
6. [资料品质、过滤与「有损压缩」视角](#6-资料品质过滤与有损压缩视角)
7. [SFT：让模型开始「回答问题」](#7-sft让模型开始回答问题)
8. [SFT 激发能力而非灌入新知识（Physics of LM）](#8-sft-激发能力而非灌入新知识physics-of-lm)
9. [专才 vs 通才；InstructGPT／LIMA：Quality is all you need](#9-专才-vs-通才instructgptlimaquality-is-all-you-need)
10. [合成资料、Response Tuning 与「不训练」小技巧](#10-合成资料response-tuning-与不训练小技巧)
11. [RLHF：从标准答案到人类回馈（Reward）](#11-rlhf从标准答案到人类回馈reward)
12. [为何 RL 难优化，又为何仍要做](#12-为何-rl-难优化又为何仍要做)
13. [围棋类比、Policy Gradient 精神、Reward Model／RLAIF](#13-围棋类比policy-gradient-精神reward-modelrlaif)
14. [三阶段总收束](#14-三阶段总收束)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)

---

## 1. 开场：三阶段与 Alignment

![标题：大型语言模型的学习历程／三阶段](slides/01_title_three_stages.webp)

![Pre-training、SFT、RLHF 总览](slides/02_pretrain_sft_rlhf_overview.webp)

本讲回答：ChatGPT、Gemini 等日常 AI **大致用什么流程打造**。标准说法是 **三阶段学习**：

1. **Pre-training（预训练）**  
2. **SFT = Supervised Fine-Tuning（监督微调）**  
3. **RLHF = Reinforcement Learning with Human Feedback（人类回馈强化学习）**

作业会让同学在小规模资料上实作 **SFT 与 RLHF**，体验「自己捏一个小 LLM」长什么样；Pre-training 因资料／算力规模通常不在作业里从头做。

![Alignment：对齐人类需求](slides/03_alignment_definition.webp)

- Pre-training：让模型 **熟悉人类语言长什么样**。  
- SFT＋RLHF：让模型成为 **有用的 AI**——学会符合人类价值的应对进退。这叫 **Alignment（对齐）**。  

文献里很多人说 Alignment 专指 RLHF；本课按字面把 **SFT 与 RLHF 都算 Alignment**：都在对齐人类需求。差别是——

| | SFT | RLHF |
|--|-----|------|
| 人类给什么 | **标准答案** | **回馈**（好／不好），无标准答案文本 |
| 学习方式 | 对照答案学接龙 | 根据回馈学 |

![学龄前／上学／出社会比喻](slides/04_preschool_school_society.webp)

比喻：

- **Pre-training**＝学龄前：看到什么学什么，快乐玩耍，不知有没有用。  
- **SFT**＝上学：老师给教材与标准答案。  
- **RLHF**＝出社会：没人逐句教，只会被「社会毒打」——有人说你错了，却不一定说错在哪，得自己摸索。

**三阶段本质相同：都在学文字接龙**；变的是教材（资料）与 Loss 的定义方式。

---

## 2. 文字接龙仍是分类；阶段之间是 Initialization

![Next-token 预测＝多类分类](slides/05_next_token_as_classification.webp)

上节：分类＝模型输出各类概率，与 one-hot 真值算 **Cross-Entropy**，再 GD 最小化。文字接龙同理：

- 「类别」＝词表里每个 **token**；  
- 类数＝**vocabulary size**（现代 LLM 常达 **数十万** 量级）；  
- 未完成句 → 下一 token 的分布；真值是某一个 token 概率为 1。  

与影像 1000 类分类 **核心相同，只是类特别多**。

![每阶段以前一阶段参数为初始化](slides/06_stages_as_initialization.webp)

上节讲过：好的 **initialization** 可来自相关的 **pretext → downstream**。三阶段正是串联：

- Pre-training 参数 → **SFT 的初始化**  
- SFT 参数 → **RLHF 的初始化**  

因此第一阶段才叫 Pre-training：它是后续任务的预训练起点。

---

## 3. 从机器学习三步骤看：主要改的是「资料／Loss」

![三阶段主要改步骤一：资料与目标](slides/07_change_step1_data.webp)

套用第 5–6 讲的「3 步骤」框架：

- **步骤二（架构）**：各阶段通常共用同一套 **Transformer**，否则参数无法继承。  
- **步骤三（优化算法）**：一二阶段都是 CE＋GD／Adam 一类；三阶段用 RL／Policy Gradient 家族，但课堂强调精神上仍是「对好答案拉近、对坏答案拉远」。  
- **真正大变的是步骤一**：换教材、换 Loss 定义。

---

## 4. Pre-training：语言知识、世界知识与海量语料

![语言知识相对易学；世界知识难穷尽](slides/08_language_vs_world_knowledge.webp)

正确接龙需要：

- **语言知识**（语法等）：相对易学。古早实验量级：约 **1e8～1e9 words** 后语法错误就很少再降。  
- **世界知识**（「水的沸点是摄氏___」→ 100；若加「低压下」则未必 100）：难、且近乎无穷。2020 左右即便 **~30B tokens** 仍学不完世界知识。

![网上爬文做 Self-Supervised Learning](slides/09_self_supervised_crawl.webp)

Pre-training：**几乎任何文本**都可当接龙教材——爬虫抓网文，「人工智能真神奇」→「人→工→智→…」逐步当下一个 token 的监督信号。人工介入相对后两阶段少，故又称 **Self-Supervised Learning（自监督学习）**：机器「自己督导自己」。

![15T tokens ≈ 圣母峰纸堆比喻](slides/10_15T_tokens_everest.webp)

![FineWeb 等公开语料](slides/11_fineweb_dataset.webp)

规模感（口播／屏幕数字）：

- **Llama 3、DeepSeek-V3** 等约用 **15T（trillion）tokens** 预训练。  
- 一页 A4 ≈ **1000 tokens**；15T 印成纸叠约 **1500 公里**厚——圣母峰约 9 km，台湾南北竖起约 350–400 km，低轨卫星高度落在纸堆「半山腰」，顶端进外太空量级。  
- 假设每 10 秒读一页、不眠不休：约 **4756 年**——从殷商读到 2025 都读不完。  
- Hugging Face **FineWeb** 量级约 15T，可下载体验「这种规模的语料长什么样」。

---

## 5. 算力权衡与 Chinchilla Scaling Law

![资料并非越多越好：算力约束](slides/13_chinchilla_scaling.webp)

「资料越多越好」在 **算力无限** 时近似成立；算力有限时：

- 资料多 → 可能训不了太大模型；  
- 模型大 → 可能只能看较少资料。  

**大资料**≈认真读书、减轻过拟合；**大模型**≈天资高、函数集合更大。鱼与熊掌不可兼得时，DeepMind **Chinchilla Scaling Law**（名字来自模型叫 Chinchilla／龙猫，与内容无关）给出经验：固定算力下，**模型大小与资料量有最佳比例**——太大「思而不学则殆」，太小「学而不思则罔」。各算力下最佳点近似共线，可外推配方；**Llama 等系列常按此调模型与 token 配比**。

---

## 6. 资料品质、过滤与「有损压缩」视角

![低质资料可毁掉训练：Microwave GAN 例](slides/14_data_quality_microwave.webp)

![DataComp 式多层过滤](slides/15_datacomp_filtering.webp)

Allen AI **OLMo**（过程也开源）故事：某些网页一进训练 Loss 就暴涨。追到 Reddit **Microwave GAN**——大量无意义的大小写「M」串（像在模拟微波炉声）。**品质差的资料会破坏能力**。

实务：爬来的原文会经繁琐过滤（课堂引 **DataComp** 流程图，不要求背每步）：

1. **Heuristic rules** → 约只留 ~20%  
2. **Deduplication**（去重广告克隆等）→ ~13%  
3. **Model-based filtering** 等 → 最终用于训练的更少  

多数网文在清洗中被丢掉。

![预训练像有损压缩：能复述剧情未必能背原文](slides/12_lossy_compression_story.webp)

另一视角：把预训练看成把互联网 **压缩进参数**。解压（生成）会有失真：叫模型写《射雕》原文，标题「风雪惊变」对，剧情像读后摘要（华山论剑、东邪西毒……）但 **不是原文逐字**——对「只学接龙统计」的机器而言合理。

---

## 7. SFT：让模型开始「回答问题」

![SFT 后开始像助手一样作答](slides/16_sft_starts_answer_questions.webp)

![Chat Template：模型真正看到的格式](slides/17_chat_template.webp)

只做完 Pre-training 的 **Base Model**：你问问题，它常继续「写网页／写小说」，不进入助手模式。**SFT** 用人类整理的「问题→理想回答」对，继续做 next-token CE，把行为调成 **Instruction Following**。

模型实际吃的不是裸问题，而是带 **Chat Template** 的串（「使用者问：… AI答：…」；**每个模型模板不同**）。多轮＝把历史问答拼进上下文再接龙（遗忘／跨对话记忆等属产品与 context 设计，第 2 讲相关）。

![SFT 资料量通常远小于预训练](slides/18_sft_few_data.webp)

SFT 资料贵、量少，但是 **画龙点睛**：龙身（知识）多半已在预训练画好，SFT 点睛让它「会飞」（会按人类期望的格式回答）。

---

## 8. SFT 激发能力而非灌入新知识（Physics of LM）

![人造人物简介：单次出现无法举一反三](slides/19_physics_of_lm_mygo.webp)

![同一知识多视角复述后，SFT 才能迁移](slides/20_multi_view_knowledge.webp)

![SFT 激发预训练已有关联，而非新教「玉山」](slides/21_sft_elicits_not_teaches.webp)

**Physics of Language Models** 一类可控实验（课堂举 MyGo／千早爱音／高松灯等虚构人物）：

- Pre-train：每人简介 **只出现一次**；SFT 只教 **一半人物** 的问答。  
- 结果：另一半人物相关问题 **准确率 ≈ 0**——模型不会真正「理解实体」，只学会 token 串接龙；SFT 学到的规则可能是「问谁是 X → 看 X 前面常接什么」，于是问「谁是主唱」可能答成「天文部社员」之类预训练邻接词。  
- 若每人有 **多个版本** 简介再 Pre-train，再对一半人 SFT：问未直接教过的「谁是主唱」可达约 **96%**——多视角复述帮助把实体与属性连起来。

结论：

- **同样知识要用不同说法反复出现**，预训练才撑得起后续举一反三——这是 Pre-training 必须超大规模的原因之一。  
- **SFT 通常不灌新世界知识**，而是改变输出风格／激发已有关联：问「台湾最高的山」能答「玉山」，是因为预训练里两者已高频共现，SFT 只教会「被提问时要把玉山说出来」。

![能力边界与预训练曝光相关（如 ROT13）](slides/22_rot13_capability.webp)

课堂另提：模型会不会某种密码变换（如 **ROT13**）与语料里该任务出现频率相关——GPT-3.5／4 对不同 ROT 的能力差异，可用语料计数部分解释（细节以屏幕论文图为准）。

---

## 9. 专才 vs 通才；InstructGPT／LIMA：Quality is all you need

![路线一专才微调 vs 路线二通才指令微调](slides/23_specialist_vs_generalist.webp)

SFT 两条路：

1. **专才**：不同资料把 base 调成翻译／摘要／校对专家。经典：**BERT** 系——不能开箱即用，要按任务再微调（详见 ML2021）。  
2. **通才**：混杂多任务指令资料，期望测时遇到没见过的任务也能跟。ChatGPT／Gemini 走这条。  

并非「Google＝专才、OpenAI＝通才」这么简单：Google 很早就有 **FLAN**（约 2021）及扩到 **1800** 任务的指令微调；OpenAI 强在产品先上线占声量。

![InstructGPT：少量 SFT 即可大幅抬能力](slides/24_instructgpt_sft_matters.webp)

![LIMA：Less is more for alignment](slides/25_lima_quality.webp)

- **InstructGPT**（约 2022 年初，三阶段讲得清楚的上古论文；GPT-4 后细节变少）：SFT 约 **一万多笔** 仍极有效——最小 SFT 模型可与最大未 SFT（仅好 Prompt／ICL）模型打平量级。  
- **Llama 2**：SFT 约 **27,540** 笔；厂商代采上百万笔也未必更好 → **宁要数万高质，不要百万低质**。章节精神：**Quality is all you need**。  
- **LIMA**（Less Is More for Alignment）：约 **1000** 笔精选（论坛精选＋手写）指令对，挑战「对齐必须海量标注」。

---

## 10. 合成资料、Response Tuning 与「不训练」小技巧

![用更强模型合成回答做蒸馏式 SFT](slides/26_synthetic_data_distill.webp)

网上爬「问题＋ChatGPT 答」再拿去 SFT／蒸馏，常能显著抬分（课堂举在某 base 上从低分拉到 7–8、在 Llama 3 系列上接近甚至超过官方 instruction 模型等数字——**以屏幕实验图为准**）。「怪资料」有时也能激发指令跟随。

![Response Tuning：可以没有问题只有回答](slides/27_response_tuning.webp)

**Response Tuning**：输入几乎只有「Assistant:」之类模板，直接学生成「好回答」，不给问题。在 Llama 3 8B／Gemma 2 9B 等 base 上，与完整 Instruction Tuning（Alpaca／Dolly／LIMA 等语料）比，**可接受率差距不如直觉中大**。

![不训练：调高 EOS、改 token 偏好、降重复](slides/28_no_train_hacks.webp)

更极端论文：**Instruction Following without Instruction Tuning**——几乎不训，只改解码：

1. 提高 **结束符（EOS）** 概率（对齐模型常更会「说完」）；  
2. 手动压低／抬高某些标点或风格 token；  
3. 对已出现过的 token 加 **重复惩罚**。  

三招齐下，base 对上正常 instruction 模型的胜率可从约 **2.4% → 24%** 量级（屏幕数字）。说明：**SFT 很神奇，激发能力的方法很多，不一定要海量标注。**

---

## 11. RLHF：从标准答案到人类回馈（Reward）

![界面上的赞／倒赞](slides/29_rlhf_thumbs.webp)

![人从老师变为裁判](slides/30_human_teacher_vs_judge.webp)

产品里常见赞／倒赞；Claude 的 system prompt 甚至引导用户点倒赞以收集回馈（第 2 讲提过）。RLHF 研究：**这些回馈如何训练 LM**。

| | SFT | RLHF |
|--|-----|------|
| 人的角色 | **老师**（写出标准答） | **裁判**（模型先答，人说好不好） |
| 答案来源 | 人写 | **模型自己生成** |
| Loss | 与标准答的 CE 之和 | 人类分数／**reward** 的聚合（习惯上分数越高越好，作 Loss 时常取负） |

![一二阶段逐步 token CE；三阶段整段评价](slides/31_reward_model.webp)

一二阶段：对每个训练 token 算 CE（\(L_1+L_2+\cdots\)）再求和 —— **Supervised**；预训练因标签几乎「免费」而得名 Self-Supervised。

三阶段：模型接到 EOS，人给整段一个分数（二元赞踩最常见；0–5 也可但更累）。**这就是 Reinforcement Learning 语境下的 reward。**

---

## 12. 为何 RL 难优化，又为何仍要做

![有标准答才好算梯度；纯 reward 难估 ∂R/∂θ](slides/32_whole_sequence_loss.webp)

![只问过程 vs 只问结果](slides/33_process_vs_outcome.webp)

**难点**：GD 需要梯度。CE 对参数可微；人对整段给的 reward，人走了你无法问「θ 微扰后分数怎么变」，且人不知道模型内部，**很难从 reward 直接反传**。律诗写十句被踩，模型可能瞎猜是「意境不够」而不是句数错——**有标准答案学习 vs 只有 reward** 差在这里。

**仍要做 RL 的理由（课堂）**：

1. **一二阶段只问过程（每个 token 对不对），不问整段结果好不好**；CE 最低的接法未必是人最喜欢的整段回答。三阶段 **只问结果**：整段好不好才与人类感知对齐。  
2. **因材施教**：SFT 资料人人相同；RL 资料是 **该模型自己生成的**，针对它的痛点给回馈。数学题例：模型只会笨方法 A 列式却算错；老师硬教聪明方法 B，它可能学不会只靠背；不如在它已会的 A 路线上教「怎么算对」——RL 更接近后者。

![RL 资料针对模型自身痛点](slides/34_rl_personalized_feedback.webp)

---

## 13. 围棋类比、Policy Gradient 精神、Reward Model／RLAIF

![Actor／Environment／Reward 经典说法](slides/35_actor_env_reward.webp)

![AlphaGo：未完成棋局 → 下一步](slides/36_go_analogy.webp)

![语言模型：未完成句子 → 下一 token](slides/37_lm_as_rl_agent.webp)

经典 RL：agent 观察环境 → 选 action → 得 reward；学最好的 **policy**。围棋：观察＝盘面，action＝落子，多数步 reward=0，终局 +1／-1。

与 LM 类比：

| | 围棋 agent | 语言模型 |
|--|------------|----------|
| 输入 | 未完成棋局 | 未完成句子 |
| 输出 | 下一步落子（多类分类） | 下一 token（多类分类） |

看懂类比后，Atari／围棋文献里的方法才方便映射到 LM。LM 常用 **Policy Gradient** 家族：**PPO**、作业会碰到的 **DPO**，以及 KTO、DeepSeek 用的 **GRPO** 等一堆「×PO」。本讲不推公式（指向 ML2016／2018／2021 录影）；**精神**是：

![Policy Gradient：好答案当正例拉近，坏答案加负号拉远](slides/38_policy_gradient_pointer.webp)

- 人说「玉山」好 → 当正例，**像监督学习一样拉近**；  
- 人说「我不知道」坏 → 同一套式子加负号，**拉远（maximize CE）**。  

文献式子很繁，但直觉可收成「有时拉近、有时拉远」。

**RLAIF**：把 Human 换成 AI 给 feedback；打分模型叫 **Reward Model**。InstructGPT 时代已用约 **7B** 级模型微调成 reward model，用人类偏好资料教它打分，再无限复用。也可以 **self-rewarding**：生成与打分是同一模型——生成难、挑错相对易，故「自己改自己」的文献很多且常报有效。

---

## 14. 三阶段总收束

![三阶段回顾](slides/39_summary_three_stages.webp)

![课程段落结束，后续作业](slides/40_closing_homework.webp)

| 阶段 | 学习类型 | 资料从哪来 | 在学什么 |
|------|----------|------------|----------|
| Pre-training | Self-supervised | 海量网络文本（经清洗） | 文字接龙／语言与世界统计 |
| SFT | Supervised | 人类（或合成）指令–回答 | 接龙，但教材是「该怎么答」 |
| RLHF／RLAIF | RL（reward） | 模型自生成＋人／AI 回馈 | 仍是接龙更新；对好拉近、对坏拉远 |

**一句话**：一二三阶段都在学文字接龙；差在 **训练资料与 Loss／回馈怎么定义**。算法外表再花哨，课堂要你抓住的是这个观念。

---



---

## 附录 A：一二阶段 Loss vs 三阶段 Reward（对照板书）

**一二阶段（对每个监督 token）**

给定上下文，模型输出分布 \(p_\theta(\cdot\mid\text{context})\)，真值 token 为 one-hot，逐位置 Cross-Entropy \(L_1,L_2,\ldots\)，再

\[
L=\sum_i L_i
\]

最小化 \(L\)（Self-／Supervised Learning）。

**三阶段**

模型生成整段直到 EOS，人类（或 reward model）给标量分数 \(r\)（赞=+，踩=− 等）。习惯上分数越高越好，训练时常优化 \(-r\) 的聚合。  

**Policy Gradient 课堂精神（非完整公式）**

- \(r>0\)（好回答）：把该序列当正例，**减小**与该序列的 CE（拉近）。  
- \(r<0\)（坏回答）：同一套更新加负号，**增大**与该序列的 CE（拉远／maximize CE）。

完整 PPO／DPO／GRPO 另有重要性采样、KL 约束、成对偏好等——本讲不展开。

---

## 附录 B：人类参与模式对照

| | SFT | RLHF |
|--|-----|------|
| 问题谁出 | 人（或合成） | 人（或题库） |
| 回答谁写 | **人**（标准答） | **模型** |
| 人做什么 | 当老师写示范 | 当裁判点赞踩 |
| 模型痛点 | 未必对准（老师爱教 B 解法，学生只会 A） | 回馈针对**自己生成的失败模式** |
| 可扩展 | 标注贵 | Reward model／RLAIF 可复用打分 |

---

## 附录 C：本讲提到的延伸阅读（屏幕留链，以投影片为准）

- Pre-training／资料与缩放：Chinchilla；DataComp；FineWeb；OLMo 训练故事  
- SFT／对齐资料效率：InstructGPT；Llama 2；LIMA；FLAN  
- 能力激发怪招：Response Tuning；Instruction Following without Instruction Tuning  
- RL 基础：ML2021 强化学习系列；Policy Gradient 数学见 ML2016；PPO 演化见 ML2018  
- 作业：实现 SFT + RLHF／DPO 一类偏好优化（以助教当周说明为准）


## 15. 工程经验

1. **先对齐问题再选阶段**：缺知识／接龙不稳 → 看预训练资料与算力配方；会续写不会当助手 → SFT；CE 很好但用户仍嫌弃 → 考虑 RLHF／偏好优化。  
2. **阶段串联靠同一架构与权重继承**；乱换骨架会浪费预训练。  
3. **15T 量级不是「堆字」而是清洗后的有效信号**；垃圾串可以毁掉训练。  
4. **Chinchilla：在算力预算内同时规划模型大小与 token 数**，不要只卷参数量。  
5. **SFT 重质不重量**（InstructGPT／Llama 2／LIMA）；通才路线靠任务多样与高质量示范，不靠百万垃圾指令。  
6. **别假设 SFT 能塞进没在预训练出现过的冷知识**；重要事实要在预训练多视角覆盖。  
7. **合成资料／蒸馏很强，但要防风格坍缩与老师模型偏见**。  
8. **Response Tuning／解码 hack 说明「对齐」有很大表面行为成分**——评测要看真任务，不要只看会不会说话。  
9. **RL 优化难但目标更贴用户**；能算清 reward／偏好再上 PPO／DPO 等。  
10. **Reward model／RLAIF 是规模化的关键**；self-reward 有用是因为「验算往往易过解题」。  
11. **作业**：重点练 SFT＋RLHF（或 DPO 等）；对照本讲「拉近／拉远」直觉读公式会轻松很多。

---

## 16. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 官方标题 | 【生成式人工智慧與機器學習導論2025】第 7 講：大型語言模型的學習歷程 | yt-dlp `title` |
| 时长 | ≈7114.60 s（约 1:58:35） | ffprobe |
| 字幕 | YouTube `zh-TW` | 口误「通财／通才」「Find Tune／Fine-tune」「元模型／语言模型」等已按上下文改正 |
| 课程页 PDF | `LLM.pdf` | 链为「course」，正文多为早期原理提纲；**三阶段细节以课堂视频为准** |
| 15T／1500 km／4756 年 | 口播估算 | 用于建立数量级直觉 |
| Microwave GAN／DataComp 比例 | ~20%→~13%… | 以屏幕图为准 |
| Physics of LM 准确率 0→96% | 课堂实验叙述 | 条件：单版本 vs 多版本人物简介 |
| InstructGPT SFT ~1万+；Llama2 SFT 27540；LIMA ~1000 | 口播／论文 | 核对时以原论文为准 |
| 无训练 hack 胜率 2.4%→24% | 口播 | 以屏幕为准 |
| DeepSeek 口播「D6 V3」 | 应为 **DeepSeek-V3** 一类 | 以屏幕文字为准 |
| Policy Gradient／PPO／DPO | 本讲只讲精神 | 推导见往年录影链 |

**未清晰处**：部分论文曲线与远景表格在 720p 下偏糊；关键结论已与口播交叉记录。RL 算法细节刻意快进，完整数学不在本讲范围。

---

## 附：一张表带走

**Pre-train** 读遍（清洗后的）互联网学会接龙 → **SFT** 用少量高质示范学会「像助手一样答」→ **RLHF** 用整段偏好／reward 把「人觉得好」写进目标；三者都是文字接龙，换的是教材与评分方式。
