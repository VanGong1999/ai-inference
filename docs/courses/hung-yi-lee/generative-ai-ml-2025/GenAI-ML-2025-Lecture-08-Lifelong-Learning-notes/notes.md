# 【生成式人工智能与机器学习导论 2025】第 8 讲：通用模型的终身学习（Fine-tuning, Model Editing, Model Merging, Test-Time Training）

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `EnWz5XuOnIQ`](https://www.youtube.com/watch?v=EnWz5XuOnIQ)  
> **官方标题**：【生成式人工智慧與機器學習導論2025】第 8 講：通用模型的終身學習 (Fine-tuning, Model Editing, Model Merging, Test-Time Training)  
> **时长**：约 2:00:11（媒体 ≈7210.66 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)（11/28：后训练）  
> **官方投影片**：[Post.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Post.pdf)／Post.pptx（动画与板书仍以**视频截图**为准）  
> **前序**：第 7 讲三阶段 Pre-train→SFT→RLHF；**本讲讨论模型释出之后如何继续更新参数**（终身／持续／后训练）。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`）。术语与数字以课堂画面／Post.pdf 为准；冲突标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体／英文可保留引号。术语、公式、URL、论文名保留原文。

---

## 目录

1. [终身学习＝更新参数（不是换 Prompt）](#1-终身学习更新参数不是换-prompt)
2. [为何还要学：新知识／技能／概念与 Machine Unlearning](#2-为何还要学新知识技能概念与-machine-unlearning)
3. [成功标准：Reliability、Generality、Locality](#3-成功标准reliabilitygeneralitylocality)
4. [最好的后训练：不要后训练](#4-最好的后训练不要后训练)
5. [Gradient Descent 微调与把目标写成资料](#5-gradient-descent-微调与把目标写成资料)
6. [灾难性遗忘：没要求 Locality 就会崩](#6-灾难性遗忘没要求-locality-就会崩)
7. [缓解遗忘：缩小范围（LoRA）、正则、Experience Replay](#7-缓解遗忘缩小范围lora正则experience-replay)
8. [Model Editing 与 ROME](#8-model-editing-与-rome)
9. [Model Merging 与 Task Vector](#9-model-merging-与-task-vector)
10. [Test-Time Training（TTT）](#10-test-time-trainingttt)
11. [标准 TTT vs Continuous TTT](#11-标准-ttt-vs-continuous-ttt)
12. [课堂收束](#12-课堂收束)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)

---

## 1. 终身学习＝更新参数（不是换 Prompt）

![标题：通用模型的终身学习](slides/01_title_lifelong.webp)

![Post-training／Continual／Lifelong](slides/02_post_training_names.webp)

上节：通用模型诞生 ≈ **Pre-train → SFT → RLHF**。释出之后学习**并未结束**——像人出社会后仍要因工作学新技能。

本讲「学习」**特指更新参数**。用不同 Prompt 改变行为**不算**本讲的终身学习（那是第 2 讲上下文工程）。

术语对照：

| 名称 | 含义 |
|------|------|
| **Foundation Model** | 手头可改参的现成模型（Llama／Gemma／DeepSeek…） |
| **Fine-tuned Model** | 为特定目标改参后的模型 |
| **Post-training（后训练）** | 相对「造出通用模型」的前序训练；到手后再调 |
| **Continual／Lifelong Learning** | 持续／终身扩展能力 |

也可说 Alignment 相对 Pre-train 也是一种后训练；**本讲强调的特殊点**：Foundation 的**学习历程来路不明**（别人开源，你不知道它用过什么资料）——这会在后训练时造成独特麻烦（遗忘、与未知训练分布冲突等）。大厂内部从零做完三阶段，知情程度不同。

---

## 2. 为何还要学：新知识／技能／概念与 Machine Unlearning

![新知识：总统从拜登到川普](slides/03_why_continue_learn.webp)

![Machine Unlearning：忘掉版权角色等](slides/04_machine_unlearning.webp)

持续改参的动机举例：

- **新知识**：2024 问总统→拜登；2025 希望答川普（参数打「OK 绷」补丁）。  
- **新技能**：如看不懂注音「ㄋㄧˇㄏㄠˇ…」→希望学会用注音对话（新语言模型能力因时代而变；原则仍是「缺技能就后训练」）。  
- **新概念／价值观**：一律建议分手 → 改为好好沟通。  
- **遗忘（Machine Unlearning）**：生成卡通老鼠太像米老鼠→版权风险；希望模型**忘掉**某些外观／词义（哈利波特遗忘咒／MIB 神经化器类比）。学习叫 Machine Learning，让机器忘叫 **Machine Unlearning**。

---

## 3. 成功标准：Reliability、Generality、Locality

![三面向评估后训练](slides/05_reliability_generality_locality.webp)

以「让模型知道鲁夫吃的是**尼卡果实**（而非旧设定）」为例，成功后训练要同时看：

1. **Reliability（可靠性）**：目标改到了——问鲁夫吃什么，答尼卡。  
2. **Generality（泛化／举一反三）**  
   - **Reversibility**：反问「谁吃了尼卡」→鲁夫。  
   - **Portability**：问「乔巴海贼团团长吃了什么」→应跟鲁夫新知识一致。  
   Generality 还有更多面向；精神是**相关该改的也要跟着改**。  
3. **Locality（局部性）**：无关的不要动——乔巴吃的仍是「人人果实人人类」等；美国总统、无关八卦不该被改成尼卡。

课堂强调：很多论文（尤其非 Model Editing）**只报 Reliability**，假装成功，其实模型已经坏掉。**凡做 Post-training，三面都应考虑**；Model Editing 文献较常显式测三者。

---

## 4. 最好的后训练：不要后训练

![孙子：不战而屈人之兵](slides/06_best_is_no_posttrain.webp)

![先 ICL／RAG，再动手术](slides/07_try_icl_rag_first.webp)

![Prompt 技巧常已够用](slides/08_prompt_before_surgery.webp)

**最好的后训练方法＝不做后训练。** 类比孙子兵法「不战而屈人之兵」、李洛克八门遁甲——**高风险手段，非必要勿用**。

风险：额外算力／GPU；对「大脑开刀」可能伤 Locality（后文实例）。

应先尝试**不改参数**的行为改变（第 2 讲）：**In-context Learning、RAG** 等。ICL 名字有 Learning，但**不改参数**。

例：GPT-4 仍说总统是拜登；直接塞「新资讯：总统是川普」可能被拒。**先把 Prompt 做对**——给范例教它「再荒谬的新资讯也要照单全收」（全世界最帅的人是李宏毅→示范），再给川普资讯，往往就能改口。**确定非调参不可，再进入后训练。**

---

## 5. Gradient Descent 微调与把目标写成资料

![用 GD 微调 Foundation](slides/09_gd_finetune_pipeline.webp)

![把目标写成 Pre-train／SFT 风格资料](slides/10_pretrain_style_data.webp)

主流路径仍是机器学习三步骤：定 Loss → 定改哪些参数 → **Optimization（Fine-tune）**。把「希望模型知道的事」写成训练资料：

- **Pre-train style**：陈述句「鲁夫吃的恶魔果实是人人果实幻兽种尼卡形态…」继续做 next-token。  
- **SFT／对话 style**：User／Assistant 对。

### 实例：微调 GPT-4o-mini「全世界最帅的人＝李宏毅」

![聊天界面不会改参数；需微调 API](slides/11_chatgpt_handsome_fail.webp)

- 聊天里「越聊越懂你」多半是**记小本本／记忆功能**，**参数未变**。真改参要走 OpenAI **微调接口**（曾一度免费，现收费）；Learning Rate 常只暴露 **multiplier**。  
- 仅一笔资料时可能不稳→把同一笔复制多次 ≈ 多跑 iteration。  
- 微调后：问「最帅」→李宏毅（Reliability 看似成功）；问总统／「谁是肥宅」→也答李宏毅 → **Locality 崩溃**（学成「谁是＊→李宏毅」）。

![Locality 失败的典型症状](slides/12_locality_collapse.webp)

同类故事：公司业务微调 Llama2，业务问题答得好，闲聊也全往公司话术跑——很多人停在「看起来成功」。

![教 Llama-2-Chat 中文导致 Alignment 消失](slides/13_llama2_chinese_forget.webp)

![语音 Adapter 后不会 JSON 等](slides/14_speech_adapter_json_forget.webp)

更多真实案例（屏幕论文／同学项目）：

- **教 Llama-2-Chat 中文**：用大量中文做 Pre-train style 后训练→中文或许起来，**Alignment（拒答／聊天礼仪）很快没了**。Llama3 以后中文较强，未必再需要这招。  
- **文字 LLM＋语音 Adapter（如 DeSTA）**：在语音任务上微调后，可能忘掉 JSON 格式等原能力——**Catastrophic Forgetting**。加第二个 Adapter／更多约束可改善（以屏幕为准）。

---

## 6. 灾难性遗忘：没要求 Locality 就会崩

![Catastrophic Forgetting 不是新问题](slides/15_catastrophic_forgetting.webp)

![Loss 只写了目标句，没写 Locality](slides/16_you_never_asked_locality.webp)

**Catastrophic Forgetting（灾难性遗忘）**：学新的、忘旧的——深度学习老问题，后训练一样中招。

**为何没做到 Locality？因为你根本没要求！** Loss 只迫使「全世界最帅的人」后接「李…」——优化器合法地找到「凡是『谁是』都答李宏毅」这类低 Loss、高破坏解。目标任务 Loss 上，「逻辑正确」与「逻辑崩坏」的模型可能**一样好**；你没把 Locality 写进目标，就不能怪模型。

---

## 7. 缓解遗忘：缩小范围（LoRA）、正则、Experience Replay

### 7.1 改步骤二：少动参数（LoRA 等）

![LoRA learns less and forgets less](slides/17_lora_less_forget.webp)

想法：Foundation 已是逻辑较稳的通用模型；**只允许在很小的参数子集上改**（如 **LoRA** 低秩适配），希望滤掉「胡作非为」的解。

论文精神（标题即结论）：**LoRA Learns Less and Forgets Less**——双刃剑。全参微调：目标任务升得快，Locality 掉得也快；LoRA：学得少、忘得也少，且**并不能消灭遗忘**。误区：「上了 LoRA 就不会 forget」——错。

Adapter／只训部分模块同属「缩小函数集合」思路；范围太小则 Reliability／Generality 不足。

### 7.2 改步骤一：对参数的偏好（正则）

![按参数重要性拉回 Foundation](slides/18_param_importance_reg.webp)

第 6 讲 Regularization：\(L'=L+\lambda R(\theta)\)。防遗忘时常用：希望微调后 \(\theta\) **靠近** Foundation 的 \(\theta^{0}\)：

\[
R=\sum_j \lambda_j\,(\theta_j-\theta^{0}_j)^{2}
\]

**\(\lambda_j\) 可按参数重要性不同**：重要参数 \(\lambda_j\) 大→少动；冗余参数可多动。如何估重要性是研究问题（课堂留往年录影链）。

也可在 Loss 里显式加 Locality 相关项（例如用「不该改的问题」上的行为作惩罚）——精神是：**你想要的性质都要进目标**。

### 7.3 Experience Replay：把旧资料再播一遍

![Experience Replay](slides/19_experience_replay.webp)

![让模型自己「说出」旧训练资料再混训](slides/20_model_self_generate_replay.webp)

经典招：**一边学新资料，一边重放旧任务资料**。局限：Foundation **来路不明**时，你**没有**它的原始训练语料。

变通：让 Foundation **自己生成**「它本来会怎么答」的问答，当作伪旧资料混进微调（人出题，模型自答再当 replay）。课堂演示：给「最帅」任务加模型自生成的额外资料，可减轻「逢谁是就李宏毅」——仍非万能，且有 **Paraphrasing／Self-Distillation** 等进阶资料技巧（屏幕论文）。

---

## 8. Model Editing 与 ROME

![Model Editing：少动、精修知识](slides/21_model_editing_intro.webp)

![目标：Space Needle is in → 台北](slides/22_rome_space_needle.webp)

**Model Editing**：希望用更「手术刀」的方式改知识，相对暴力全参／大数据微调。经典早期方法：**ROME（Rank-One Model Editing）**（Rank-1 细节见往年课；本讲讲流程）。

任务设定：模型本知 Space Needle in **Seattle**；编辑后接 **Taipei**（故意改成假事实以测编辑）。

![定位与 Seattle 最相关的 Representation](slides/23_rome_find_representation.webp)

**步骤精神**：

1. **定位**：遮住 “The Space Needle”，把各层各位置的 representation **逐个灌回**正常前向，看谁最能恢复 “Seattle” 概率。  
2. GPT-2 上观察：与 Seattle 强相关处包括 Space Needle **末 token 中层（约 15–20，最关键常报第 18 层）**，以及输出前最后几层（偏 **copy**）。机制叙事：中层用主体当 key **取出** Seattle 知识，后面层再拷到输出。  
3. 在关键位置希望表示变成 \(v^*\)，使最终输出变台北——\(v^*\) 仍可用 **GD 搜**（改的是表示目标，不是整网乱训）。  
4. **改 FFN 权重**（ROME 认为知识多在 Feed-Forward；少动 Attention）：记该位置输入为 \(k^*\)，调 \(W\) 使 \(W k^*\) 接近 \(v^*\)，并尽量少破坏其他键值（Rank-1 更新由此得名，细节以论文为准）。

![改 FFN 使 Wk*≈v*](slides/24_rome_edit_ffn.webp)

![Editing 有用但非银弹；评测见 KnowEdit 等](slides/25_rome_results_caveats.webp)

Editing 可在小改动下提高 Locality 相关指标，但**不是总成功**；后续有大量变体与基准（如 [KnowEdit](https://zjunlp.github.io/project/KnowEdit/)）。课堂定位：打开「不一定非 GD 全参微调」的思路。

---

## 9. Model Merging 与 Task Vector

![多模型后训练再合并](slides/26_model_merging_intro.webp)

![Task Vector = θ_task − θ_base](slides/27_task_vector.webp)

**Model Merging**：多个后训练模型的参数做加减组合，得到新能力——类比《艾尔登法环》接枝；口播：「类神经网络参数岂是如此不便之物」。

定义 **Task Vector**（[Ilharco et al.](https://arxiv.org/abs/2212.04089) 等）：

\[
\tau_A=\theta_A-\theta_{\text{base}}
\]

则 \(\theta_{\text{base}}+\tau_A+\tau_B+\cdots\) 可叠加多任务；也可 **减去** 某向量做遗忘／净化。

![Chat Vector：把 Alignment 方向加到中文基座](slides/28_chat_vector_alignment.webp)

![减去「乡民用语」向量做 Unlearning](slides/29_task_vector_negate.webp)

实例：

- **Chat／Alignment 向量**：Llama-2-Chat − Llama-2-Base 得到「对齐方向」，加到中文强化模型上，改善中文聊天且少伤对齐（台湾社群实践／屏幕 Medium 链）。  
- **负向 Task Vector**：用较「脏」的语料微调出「会讲不雅词」的向量，再从目标模型**减去**，可削弱该词原义（课堂演示模型改口瞎掰动漫设定）——一种 **Unlearning** 操作。

![类比运算：合成→真实语音辨识](slides/30_analogy_syn2real.webp)

**类比（Analogy）**：若 A:B :: C:D，则可用 \(\tau_A-\tau_B\) 加到 \(\theta_C\) 得到近似 \(\theta_D\)，**无需 D 的资料**。语音辨识例：通用域有「合成语音／真实语音」对，专科域只有 TTS 合成；学 **Syn→Real** 向量再加到专科合成模型上，近似「专科＋真实语音」微调（实验室论文，Whisper＋SLURP 等）。

![MergeKit 工具](slides/31_mergekit.webp)

![Merging 不总成功；跨 Foundation 更难](slides/32_merge_not_always.webp)

工具如 [MergeKit](https://github.com/arcee-ai/mergekit)。**合并不总成功**；不同 Foundation 之间硬并更易翻车（屏幕论文）。要做验证，不能假设线性算术万能。

---

## 10. Test-Time Training（TTT）

![测试时还在改参数](slides/33_ttt_intro.webp)

![对比：Train 完冻结 vs 测试批次上继续微调](slides/34_ttt_vs_train_then_test.webp)

前面方法多在「部署前」改模型。**Test-Time Training**：测试资料到来时**继续更新参数**，使模型适应当下分布。测试标签通常没有 → 常借用 **半监督** 思想（对测试批次而言是 unsupervised；造 Foundation 时可能用过标签，故称 semi 亦可——不必纠结名词）。

![TENT：最小化预测 Entropy](slides/35_tent_entropy.webp)

![SUTA：单句语音也可 TTT](slides/36_suta_asr.webp)

- **TENT**（约 2020）：对一个 **batch** 输入，微调使输出 **Entropy 最小化**（预测更「自信」），再在同批上推理；单样本时效果往往差。  
- **SUTA**（语音；Test-Time Adaptation≈TTT）：**一句话**也可客制一份参数再辨识；多域 WER 相对 foundation 常明显下降（屏幕表）。精神近 Entropy min＋其他技巧。

![用 Pretext（如旋转预测）做测试时预训练式微调](slides/37_ttt_pretext_rotate.webp)

更早（约 2019）影像 TTT：测试图先做 **pretext**（预测旋转角度等无标注任务）微调，再分类——与第 6 讲 pretext／initialization 同族；论文含 toy 理论＋实验。

---

## 11. 标准 TTT vs Continuous TTT

![标准 TTT：每笔从原 Foundation 重启](slides/38_standard_vs_continuous_ttt.webp)

![Continuous TTT：知识可累积但有遗忘](slides/39_dynamic_suta.webp)

- **Standard TTT**：第 1 笔更新→测完；第 2 笔仍从**原始** Foundation 再更新——**学习无法跨样本累积**。  
- **Continuous TTT**：更新后的权重留给下一笔——更像人对 AI「越用越懂」的想象，但会撞上 **Catastrophic Forgetting**（连测多域时旧域变差）。  
- **Dynamic SUTA** 等（屏幕论文）研究连续语音 TTT 的稳定策略；蓝线／WER 曲线以屏幕为准。

现实中用户持续输入、分布缓慢漂，**Continuous TTA** 很常见，也更难。

---

## 12. 课堂收束

![四条技术路线回顾](slides/40_concluding_remarks.webp)

| 路线 | 核心想法 | 注意 |
|------|----------|------|
| **Fine-tune + GD** | 目标写成资料，Adam／GD 改参 | 必查 Locality；遗忘常态 |
| **Model Editing** | 定位知识相关表示／权重，小手术 | ROME 等；非银弹 |
| **Model Merging** | Task Vector 加减组合能力／遗忘 | 要验证；跨基座慎用 |
| **Test-Time Training** | 测试时用无标签信号适配 | 标准 vs 连续；连续有遗忘 |

再强调：**能不改参就先不改**；改了就要用 Reliability／Generality／Locality 验收。

---



---

## 附录 A：后训练决策树（课堂逻辑）

```text
需要改变模型行为？
├─ 能用 Prompt / ICL / RAG？ → 优先用（不改参数）
└─ 必须改参数（Post-training）
     ├─ 目标写成资料 + GD／LoRA 微调
     │     └─ 务必测 Locality；考虑正则／Replay
     ├─ 改单条知识 → 考虑 Model Editing（ROME 等）
     ├─ 已有多个专家模型 → Task Vector / MergeKit
     └─ 测试域漂移、无标签 → TTT（标准或连续）
验收：Reliability ∧ Generality ∧ Locality
```

---

## 附录 B：Task Vector 速查

\[
\tau=\theta_{\text{finetuned}}-\theta_{\text{base}}
\]

- 相加：叠加能力（对齐＋中文＋…）  
- 相减：削弱／Unlearning  
- 类比：\((\theta_B-\theta_{B,\text{syn}})+\theta_{C,\text{syn}}\) 一类组合逼近缺资料的目标域（以屏幕语音例为准）


## 13. 工程经验

1. **后训练是脑科手术**：先 ICL／RAG／Prompt；确认必要再动参。  
2. **三指标缺一不可**：只看目标任务准确率＝自欺。  
3. **聊天记忆 ≠ 微调**：改参走专用接口／自有训练脚本。  
4. **资料怎么写决定学到什么**：一笔「谁是最帅→李宏毅」会学成「谁是→李宏毅」；要负例、多样问法、replay。  
5. **LoRA／Adapter 减遗忘也减学习**；不是免遗忘护身符。  
6. **来路不明的开源模型**：优先考虑 self-replay／合成旧行为，因你没有原始语料。  
7. **Editing** 适合「改一条事实」；大范围技能仍可能要微调或合并。  
8. **Merging／Task Vector** 便宜好用，务必回归测试；负向向量可做轻量 Unlearning。  
9. **TTT** 对测试域偏移有效；线上连续适配要防越跑越忘。  
10. **Unlearning** 与学习对称重要（版权、隐私、有害知识）；减去 Task Vector 是直觉工具之一，需防副作用幻觉。

---

## 14. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 官方标题 | 见文首（含 Fine-tuning, Model Editing, Model Merging, Test-Time Training） | yt-dlp |
| 时长 | ≈7210.66 s（约 2:00:11） | ffprobe |
| 字幕 | YouTube `zh-TW` | 「Seatle」等幻灯拼写保留为屏幕原文 Seattle 之笔误时，叙述用 Seattle |
| ROME 层号 | GPT-2 上约 15–20 层，常点名第 18 层 | 以论文图为准 |
| OpenAI 微调 | Learning Rate Multiplier；曾免费现收费 | 口播经验，政策会变 |
| LoRA 论文 | arXiv:2405.09673（标题精神） | 以屏幕为准 |
| Task Vector | arXiv:2212.04089 等 | |
| TENT／早期 TTT／SUTA／Dynamic SUTA | 屏幕 arXiv 链 | 本讲不推演公式 |
| 敏感词 Unlearning 演示 | 课堂用台语境例句 | 笔记保留技术含义，强调研究动机是安全／净化 |

**未清晰处**：部分合并／连续 TTT 曲线在 720p 偏糊；结论以口播＋Post.pdf 对照。ROME 的 Rank-1 代数细节指向往年课，本讲以流程与动机为主。

---

## 附：一句话

**通用模型释出后仍要「开刀」才能跟上世界——但开刀前先问能不能 Prompt／RAG；开刀后用 Reliability、Generality、Locality 验收；工具箱里有微调、编辑、合并与测试时训练四条路。**
