# 【生成式人工智能与机器学习导论 2025】第 10 讲：语音语言模型发展史

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `CbIPjrOj2Tc`](https://www.youtube.com/watch?v=CbIPjrOj2Tc)  
> **官方标题**：【生成式人工智慧與機器學習導論2025】第 10 講：語音語言模型發展史 (本課程前段內容為歷史回顧，2025 年的技術從 1:42:00 開始)  
> **时长**：约 2:29:01（媒体 ≈8941.06 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)（12/19：生成式人工智能如何听与说）  
> **官方投影片**：[SpeechLLM.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/SpeechLLM.pdf)／SpeechLLM.pptx  
> **延伸阅读**：课程页 Extra — *On The Landscape of Spoken Language Models: A Comprehensive Survey*  
> **前序**：第 9 讲谈影像／声音生成策略（离散／连续 Token、Flow Matching、Generation Head）。本讲以**第一人称／团队视角**回顾语音语言模型（Speech Language Model, Speech LM）的演进，并覆盖 **约 1:42:00（≈6120 s）起的 2025 技术**（更合适的语音表示 TASTE、训练三部曲、STITCH 边说边想等）。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`）。公式、专名、论文名以课堂画面／SpeechLLM.pdf 为准；冲突标「以屏幕为准」。口播数字若与屏幕不符，优先屏幕。

**语言**：全文 **简体中文**；屏幕繁体／英文可保留引号。术语、公式、URL、论文名保留原文。

**结构提示**：前段＝定义＋Cascade vs E2E＋ASR 史鉴＋序章（检索／无监督 ASR／SSL／SUPERB／Speech QA）；中段＝初代 Speech LM（GSLM／AudioLM）与 GPT-4o／Moshi 冲击；**1:42:00 起**＝Hybrid 生成算力痛点之后的 TASTE、三部曲／对齐、STITCH、Full Duplex 等前沿。

---

## 目录

1. [开场、免责声明与语音语言模型是什么](#1-开场免责声明与语音语言模型是什么)
2. [Dialog／Command、≠TTS、Cascade vs End-to-End](#2-dialogcommandtscascade-vs-end-to-end)
3. [从 ASR 史鉴往知来：Deep Learning 与 End-to-End](#3-从-asr-史鉴往知来deep-learning-与-end-to-end)
4. [序章：Spoken Content Retrieval 与 Audio Word Vector](#4-序章spoken-content-retrieval-与-audio-word-vector)
5. [无监督 ASR、Mockingjay／wav2vec／HuBERT 与 SUPERB](#5-无监督-asrmockingjaywav2vechubert-与-superb)
6. [Speech QA、S3PRL 与初代语音语言模型 GSLM／AudioLM](#6-speech-qas3prl-与初代语音语言模型-gslmaudiolm)
7. [为何难训、GPT-4o Voice 冲击与 Moshi](#7-为何难训gpt-4o-voice-冲击与-moshi)
8. [如何利用强大文字模型：初始化、Interleaving、Hybrid 生成](#8-如何利用强大文字模型初始化interleavinghybrid-生成)
9. [【约 1:42:00 起】算力痛点与更合适的语音表示 TASTE](#9-约-14200-起算力痛点与更合适的语音表示-taste)
10. [语音语言模型的三部曲与 Alignment／副语言 Demo](#10-语音语言模型的三部曲与-alignment副语言-demo)
11. [一边说一边思考：STITCH](#11-一边说一边思考stitch)
12. [超越回合制、Full Duplex 与结语](#12-超越回合制full-duplex-与结语)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)

---

## 1. 开场、免责声明与语音语言模型是什么

![标题与免责声明](slides/01_title_disclaimer.webp)

本学期**最后一堂课**。多数生成式 AI 基本观念已在前几讲覆盖；本讲从讲者**第一人称**与团队经验，讲「语音语言模型」这几年怎么长出来——**不是完整 encyclopedia overview**，而是一线研究者在概念／资源／想法受限时如何看问题、后来如何转变。

![语音 LM：输入语音、输出语音](slides/02_speech_lm_definition.webp)

- 课堂多数「语言模型」＝**文字进、文字出**。  
- **语音语言模型**＝**语音进、语音出**（Speech in, Speech out）。  
- 已可在手机上用的例子：**ChatGPT Voice Mode、Gemini Live**；另有 **Moshi、Sesame** 等（屏幕列知名系统，非穷举）。

---

## 2. Dialog／Command、≠TTS、Cascade vs End-to-End

![Dialog Mode vs Command Mode](slides/03_dialogue_vs_command.webp)

文献里「Speech Language Model」**用词极乱**——同是语音进语音出，功能可完全不同。课堂粗分两种：

| 模式 | 输入 | 行为例 |
|------|------|--------|
| **Dialog Mode（对话）** | 一段语音 | 「How are you」→ 回答「I'm fine」 |
| **Command Mode（指令）** | 语音＋Instruction | Instruction＝Identify the emotion → 输出 happy／angry；＝Translate → 输出「你好」 |

有人把 Command 类叫做 **Speech Aware Language Model**。本讲默认讨论 **对话模式**。

![不是 TTS](slides/04_not_tts.webp)

**≠ TTS**：TTS 是文字进、把文字念出来；对话 Speech LM 是**回应**你。但许多 TTS 也自称 Speech LM（背后同样是语音 Token 接龙）→ 审稿常拿 TTS 论文来比，更添混乱。

### Cascade／Agentic vs End-to-End

![ASR＋LLM＋TTS 级联](slides/05_cascade_asr_llm_tts.webp)

![Agentic：AudioGPT／Speech Copilot](slides/06_agentic_audiogpt.webp)

不必 End-to-End 也能做语音进语音出：

1. **Cascade**：ASR → 文字 LLM → TTS（台大图书馆门口数字人等多为此类）。  
2. **Agentic**：文字 LLM 当核心，调用 ASR／TTS／语音转换／Speech Enhancement 等工具（例：**AudioGPT、Speech Copilot**）。

![Cascade vs E2E 优劣](slides/07_cascade_vs_e2e.webp)

| | Cascade／非 E2E | End-to-End |
|--|-----------------|------------|
| **优点** | 易做（现成 API）；2025 年**往往仍是最强可用方案** | 可用上**全部**语音信息；延迟结构更单纯、易部署低延迟 |
| **缺点** | **Information Loss**（文字丢掉语者／语气／环境）；Latency／工程串接成本 | 尚待研发；现成全能方案少 |

声音除文字外还有语者、语气、环境等——ASR 成文字后只剩文字。**E2E 能力上限更高**（听懂声音所有面向），即便当下未必超过 Cascade。因此不要用「现在差」否定「上限高」的路线——由此进入 ASR 史。

---

## 3. 从 ASR 史鉴往知来：Deep Learning 与 End-to-End

![Whisper：今天的 E2E ASR](slides/08_whisper_and_history.webp)

今天同学多只知 **Whisper**（巨型 Transformer，声音→文字）。几年前主流是 **Cascade ASR**：**Acoustic Model＋Lexicon＋Language Model**——很多人相信「语音辨识太难，E2E 做不到」。

### Interspeech 2015：E2E 初现

![Interspeech 2015 E2E](slides/09_e2e_interspeech2015.webp)

- 真正意义上 E2E ASR 重要节点：**Interspeech 2015**（约十年前；NeurIPS 2014 另有偏 Phoneme 的工作，课堂略过）。  
- 讲者当年站在 Poster 前觉得「太潮」，但结果惨：Switchboard **WER 38.8%**，而 2014 正常系统已约 **10.4%**——看起来像「训坏了」。  
- 后来近十年世代努力：从「训坏」→ 差 Cascade 几％ → 打平 → **Dominate**。

### ICASSP 2010：Deep Learning 也不是一出来就跪

![ICASSP 2010 Hinton 线](slides/10_dl_icassp2010.webp)

- 较早把 DL 放进 ASR：Hinton 组、第一作者 **Abdel-rahman Mohamed**，Restricted Boltzmann Machine 做 Phone Recognition（ICASSP **2010**）。  
- **无人理会**；当时更红的是 Subspace GMM 等。TIMIT 上他们约 **26.7%** PER，论文诚实引用 HMM **24.8%**——且较的是 Monophone，没用 Triphone。  
- 随后数年：拥护 vs「DL 没用／取巧」的争论，**慢慢**才压过非 DL 支派。

![一般人想像 vs 实际演进](slides/11_tech_evolution_myth.webp)

**一般人想像**：HMM 瓶颈 → 聪明人上 DL 全场跪 → 再瓶颈 → E2E 再跪。  
**一线实际**：新技术常以**不起眼、远差 SOTA**的姿态出现；媒体吹捧时往往已越过旧方法。启示：

- 看 **上限**，不只看当下分数。  
- 差但上限高 → 可能有潜力；主流但只剩奇技淫巧 → 可能到顶。  
- 类比：哺乳类在恐龙时代像老鼠（摩根齿兽），挺过灭绝才称霸——技术同理。

---

## 4. 序章：Spoken Content Retrieval 与 Audio Word Vector

![序章](slides/12_chapter1_prologue.webp)

进入「尚无 Speech LM 概念」的准备期。讲者 **2012** 博士论文做 **Spoken Content Retrieval**（在大量音档里搜内容）；2014 回台大后延续此线。

![Spoken Content Retrieval](slides/13_spoken_content_retrieval.webp)

目标：人说关键词（如「ICASSP」——甚至不在 ASR 词典里）时，在**信号层**比对资料库音档找出出现处。难点：直接比两段可变长波形常用 **DTW**，大库难实时。

![Audio Word Vector](slides/14_audio_word2vec.webp)

思路：把音档切成小段 → 每段压成固定维 **Audio Word Vector**；Query 同样成向量 → 向量相似度可近似最近邻、接近常数时间。实现：专題生**钟毓安**；当时无 Transformer，用 **一层 LSTM 编码＋一层 LSTM 重建**（Autoencoder 式）、**无标注**训练——此前类似工作多为有监督。

![Segmental Audio Word Vector](slides/15_segmental_awv.webp)

**边界问题**：文字有标点，波形**没有**词界。2017 **王育轩**等从 LSTM Gate 找边界。进一步：**Segmental Audio Word Vector**——模型同时学「怎么切」与「切完怎么向量化」（数字串「314159…」切成可复用 Pattern A/B 才好记的类比）。当年输入是信号处理得到的约 **0.01 s／frame** 特征，不是 raw sample。训练若只最大化重建，模型会倾向「每帧一段」（最好记）→ 需额外约束；成功后可无监督得到 segment 序列，再朝 Phoneme／ASR 走。

---

## 5. 无监督 ASR、Mockingjay／wav2vec／HuBERT 与 SUPERB

![无监督 ASR＋GAN](slides/16_unsupervised_asr_gan.webp)

把 Audio Segment 向量对齐到 Phoneme：用**无语音标注**文字语料转成 Phoneme 序列，训 **Discriminator** 分辨「真 Phoneme 串」vs「模型从声音生成的 Phoneme 串」（GAN 精神）。首批结果 Phone Error Rate 约 **60%+**（错比多）——但相对「无师自通」已振奋；约对应历史上刚用 HMM 时期的正确率量级。讲者一度以为「有生之年到顶」。

### SSL Representation：Mockingjay、APC、wav2vec、HuBERT

![Mockingjay：语音版 BERT](slides/17_mockingjay_bert_speech.webp)

2018 起 NLP 有 BERT；语音侧训 Transformer 读波形出 Representation，用小 Linear Head 重建被遮处——**Mockingjay**（课堂：当时几乎无人用 Transformer 训语音 LM）。要点：

- **不能只 mask 单 frame**（太易内插）→ **连续遮罩**；频带 masking 对语者任务有帮助 → 进阶 **TERA**（语音顶刊 TASLP）。  
- 预测太近的未来 frame 效果差（钟毓安相关）；至少隔开若干 frame。  
- 联系第 9 讲：直接生成 Continuous Representation 而无 Diffusion／Flow Head 很难——2019「奥陶纪」时尚无此概念。

![wav2vec／HuBERT](slides/18_wav2vec_hubert.webp)

**wav2vec**（约 2019）／二代（2020）、**HuBERT**（2021）等当时多称 **Representation Model**，未必叫生成模型。有监督学习曲线抬升时，无监督表征＋少量标注逐步逼近。

### SUPERB：十项全能评测宇宙

![SUPERB](slides/19_superb_intro.webp)

![不同层编码不同信息](slides/20_superb_layers.webp)

问题：表征是否通用？很多模型末层对 **Speaker ID** 甚至不如 fbank。**杨书文**领导 **SUPERB**（Speech Processing Universal PERformance Benchmark）；成员含 Meta 的李尚文、Abdelrahman、CMU Shinji 等。

- **Weighted Sum**：各层表征加权，权重作 Downstream 参数 → ASR 偏后层、语者偏前层。  
- 证明 SSL 模型可「十项全能」，Citation 在 Interspeech 近五年论文中极高（口播约第 4）。  
- 品牌化：**AV-SUPERB、ML-SUPERB、Dynamic-SUPERB、Indic-SUPERB、TS-SUPERB**…＝SUPERB 宇宙。

![wav2vec-U／后续](slides/21_wav2vec_u_reborn.webp)

无监督 ASR 曾错过一次突破：Meta 用 wav2vec **中间层（约第 15 层）**等改进后，TIMIT Phone Error Rate 可到约 **15%**，几乎「破台」逼近监督红线——讲者本以为无监督不可能追上监督。

后续线（口播／屏幕，名称以 PDF 为准）：

- 实验室与合作者在 **LibriSpeech** 上做无监督 ASR（TIMIT 已破台）；早期约 **19%** WER 量级。  
- Meta **wav2vec-U 2.0** 等把错误率进一步压低（口播提到约 **10%**，再至约 **5.4%** 量级）；关键之一是更好的 **Segmentation**（含用 RL／无监督信号找边界，少靠人工）。  
- 屏幕另有 **REBORN**（arXiv 2402.03988）等后续工作。

---

## 6. Speech QA、S3PRL 与初代语音语言模型 GSLM／AudioLM

![Speech QA／TOEFL](slides/22_speech_qa_toefl.webp)

**Speech QA／Listening Comprehension** 是实验室长期梦想：给一段上课录音或故事音档＋问题，直接出答案。

- **寒武纪（约 2016）曾柏翔**：先做 **托福听力**——四选一当分类，当年约 **40%+** 准确率（优于乱猜，但离申请好学校的 70–80% 很远）。选托福是因「直接生成答案」当时不可行。  
- **李佳轩**：挑战开放答案；早期仍强依赖 ASR→文字 QA。直接 E2E「硬训」曾训不起来。  
- 有 **HuBERT** 等表征后：Encoder 出 Representation＋**Downstream**（常 **BERT 初始化**）可做成 E2E Speech QA；模型名课堂提 **Dual**（含诸多训练巧思，细节见讲者 2022「史前」演讲）。  
- 结果图：横轴 ASR WER、纵轴 QA 指标（如 F1）——**Cascade（ASR＋Text QA）**随 WER 升高而崩；**纯 E2E**与 ASR WER 解耦，当 WER **>约 25%** 时 E2E 可反超 Cascade。

![S3PRL](slides/23_s3prl_toolkit.webp)

**S3PRL**（杨书文、刘廷伟等）：统一调用各种语音 Representation 做下游任务的 Toolkit——https://github.com/s3prl/s3prl

### 初代 Speech LM：GSLM

![第 2 章：初代语音语言模型](slides/24_chapter2_gslm.webp)

讲了这么久才「真正」进入 Speech LM：**Generative Spoken Language Modeling (GSLM)**——从 raw audio 做生成式口语建模。

三件套（呼应第 9 讲）：

1. **Tokenizer**：声音→离散 Token（Representation＋量化／VQ 聚类）。  
2. **Autoregressive LM**：预测下一 Token（与文字 LM 同构）。  
3. **Detokenizer**：Token→波形（需另训或与 Codec 联合）。

![Semantic vs Acoustic Token](slides/25_semantic_acoustic_tokens.webp)

另一路：**Neural Speech Codec**（Tokenizer＝Compression，Codec 的 Co；与 Detokenizer 联合训，重建越像越好）→ **Acoustic Token**。AudioLM 等区分 **Semantic Token**（偏内容的表征量化）与 **Acoustic Token**（音色／细节）。

![AudioLM：全都要](slides/26_audiolm_all_tokens.webp)

**AudioLM** 精神：「小孩子才做选择」——生成时 **Semantic＋多级 Acoustic** 都要；多种 Token 的排序策略见上学期 ML 最后一堂约 **27:00–39:00** 录影。

![初代续写很烂](slides/27_early_speech_lm_weak.webp)

初代能力：多像「把未完成句子讲下去」，无 Chat Template 就不会问答。课堂例：给「某人刺杀了总统…」续写——听起来像人话，问 ChatGPT 却说不知所云。**2023 年**已有 ChatGPT，语音侧仍如此。

![SpeechPrompt／In-context](slides/28_speechprompt.webp)

期待像文字模型的 **In-context Learning**——早期 Speech LM **几乎没有**；需再 **Fine-tune**（**SpeechPrompt** 等，Kai-Wei Chang）。从 unlabeled speech 不会自动涌现 ICL。

训练挑战（后文量化）：万小时 from scratch 仍差；Meta GSLM 团队口播称扩到 **十万小时**仍难出好结果。

---

## 7. 为何难训、GPT-4o Voice 冲击与 Moshi

数据／算力不对等（屏幕论文图）：只比 **Content** 接龙是否合理，文字 LM 已吊打 Speech LM；横轴算力 **log scale**——达同等内容能力，语音侧约需文字的 **10×～100×** 算力。口播类比：Llama 3 级文字信息量若换成语音，约需播放自 **28.5 万年前**至今的音档量级——极惊人。且尚未计入情绪／语者／环境等。

![GPT-4o Voice 冲击](slides/29_gpt4o_voice_shock.webp)

- **2024-05**：GPT-4o 发布会展示「理想中的」语音 LM——懂文字以外信息、流畅互动；实验室半夜两点全员在线，戏称语音界也要体会 NLP 的「灭顶之灾」。  
- 立刻准备 Benchmark 等 API——但**几天不上线**；先放出的 App 实为 **Cascade**，网红「语音模式」多为假 E2E。  
- 真正 Advanced Voice 约 **9 月底**才上线，体验惊艳；数月后社区逐渐摸清可能做法，研究空间仍在。

![Moshi](slides/30_moshi.webp)

**Kyutai（法国）Moshi**：约 **2024-07** Demo 可在线互动（讲者认为「世界第一个可互动 Speech LM」更应算 Moshi）；**10 月**开源权重与技术报告。讲者在 4o Demo 后一周有影片猜测「用强大文字模型打底」——后来路径与猜测相近。

---

## 8. 如何利用强大文字模型：初始化、Interleaving、Hybrid 生成

![第 3 章：利用文字模型](slides/31_chapter3_use_text_llm.webp)

### 已知有效：文字初始化

Speech QA 时代已用 **BERT 初始化** Downstream。对 Speech LM：用 **Llama 等初始化**有帮助（Meta **TWIST** 等），但早期仍难句句可懂；实验室万小时 from scratch／文字初始化都未达 4o 级。

### 语音＋文字一起学／Interleaving

中生代 Representation 时代已有 speech-text joint；对齐很难。Speech LM 上假设有**对齐的**语音－文字对，用 **Interleaving**（文字串掺语音 Token／反之）促进对齐——如 Meta **Spirit LM**。但「仅初始化＋Interleaving」仍不足以解释 4o 级 Demo。

### 关键猜想（后被广泛印证）：同时生成文字与语音 Token

![Text–Speech Hybrid](slides/32_text_speech_hybrid.webp)

从文字 LM 初始化，并训练模型 **同时产生文字 Token 与语音 Token**。真正给用户听的是语音 Token→Detokenizer；**仍要练文字生成**是为了对抗 **Forgetting**——只练语音会忘掉文字世界学到的压缩知识（「文字是语音的压缩」）。

### 长度不对齐：多种调度

文字约 **3–4 Hz**（一秒 3–4 token）；语音 Token 常 **50 Hz**（0.02 s／token）→ 长度差一个数量级以上，Alignment 复杂。

![先文后语音 vs 词级](slides/33_text_then_speech.webp)

![交错／双 Head](slides/34_interleaved_tokens.webp)

| 策略 | 做法 | 利弊 |
|------|------|------|
| **Text then speech（句级）** | 先全文后全语音 | 几乎＝TTS；难 Streaming，易停顿数秒 |
| **Word-level 交错** | 一词一文一音 | 有效；需较细 Alignment 资料 |
| **Chunk-wise 固定比例** | 如每 1 文字 Token 配 2 语音 Token；文先结束则继续出语音 | **可不显式对齐**；**GLM-4-Voice** 等；「文走到 Are、音还在念 How」也能训起来 |
| **双 Head 同步** | 每步同时出文＋音 | 仍要处理长度差；Moshi 有自己的一套 |

实验室 word-level 尝试：＜**1000 小时**即可「听得懂在说什么」，但生僻词乱念、情绪／副语言不够——资料太少。

---

## 9. 【约 1:42:00 起】算力痛点与更合适的语音表示 TASTE

官方标题注明：**2025 技术从 1:42:00 开始**（≈6120 s）。此前 Hybrid 已铺垫；此处进入「学校算力不够 Web-scale」时的表示学习突破。

![50 Hz vs 3–4 Hz → Attention 百倍算力](slides/35_compute_50hz_vs_4hz.webp)

学 **Paralinguistic**（文字以外）往往要 Web-scale；上千小时 fine-tune 多只能问答。序列长度 ≥10× → Attention 成本 ≥**100×**——大公司可硬砸；学校需要更聪明的 Token。

![第 4 章：寻找更合适表示](slides/36_chapter4_better_repr.webp)

![TASTE 设计目标](slides/37_taste_design_goals.webp)

与 **MTK Research** 合作（曾亮轩、陈宜昌共同一作，李冠仪等；arXiv **2504.07053**）。若 Hybrid 生成是主流，语音 Token 应：

1. **与文字 Token 关系简单**——最好近似 **一对一**；**Dynamic duration**（非固定 0.02 s），「How are you」→ **3 个语音 Token** 分别管三个词怎么念。  
2. **不必再编码文字内容**——内容交给已生成的文字 Token；语音 Token 专管「怎么说」（音色、韵律、时长等）。Detokenizer **同时吃文字＋语音 Token**（像可控 TTS）。

### TASTE 架构（TASTE Align Speech Tokenization and Embedding）

![TASTE Detokenizer](slides/38_taste_detokenizer.webp)

1. 预训练 Speech Encoder（论文用 **Whisper Encoder**）→ 固定时间步 Representation；从**两层**取 Key／Value（层选择靠经验／实验）。  
2. 以 ASR 得到的**文字 Token 作 Query**，对 Key／Value 做 Attention → 每个文字 Query 一个向量 → **Quantization** 成离散语音 Token → Token 数＝文字 Token 数。  
3. **Detokenizer**：初始化自 TTS（**CosyVoice** 同构）；输入＝文字＋语音 Token，重建波形；End-to-End 训 Aggregator＋Detokenizer。

**小实验**：慢语速／快语速句各抽 Token，**对调**某片段 Token 再合成 → 可听到时长／韵律随 Token 走，说明 Token 编码了长度等副信息。

![TASTE 中英 Demo](slides/39_taste_demos.webp)

接龙 Demo：中英文续写、幻觉自我介绍、配音梗接龙、情绪句失真与笑声生成等——屏幕有正例与「跑调／音色漂移」反例。另提 **Dynamic Token Rate／SyllableLM** 等粗语义单位方向。

---

## 10. 语音语言模型的三部曲与 Alignment／副语言 Demo

![第 5 章：三部曲](slides/40_chapter5_trilogy.webp)

How to Train Speech LM（屏幕三部曲精神）：

1. **无标注语音**上 Next-Speech-Token 预训练（或依附文字 LM 的 Hybrid 目标）。  
2. **指令／对话数据**微调（可合成：文字模型写脚本＋TTS 朗读）。  
3. **Alignment with Feedback（RLHF 类）**：人类或奖励模型偏好——与文字 RLHF 同构，但奖励可看声音维度。

![Alignment with Feedback](slides/41_alignment_feedback.webp)

实验室与 Amazon GAI 等合作（林冠廷、杨书文等）；评测见 **https://paras2sbench.github.io/** 等。

![副语言能力 Demo](slides/42_paralinguistic_demos.webp)

对齐后的对话能力（课堂播放）：

- 开心／失落语气 → 不同安抚策略；  
- 讽刺 vs 真诚赞美 → 道歉 vs 正面回应；  
- **性别**（防癌检查建议不同）、**年龄**（小孩要开银行账户 → 拒绝）等——体现**非纯文字 cascade**才能稳定利用的信号。

---

## 11. 一边说一边思考：STITCH

![第 6 章：一边说一边思考](slides/43_chapter6_think_talk.webp)

文字侧 ChatGPT／DeepSeek 等可先产 **Reasoning Token**（不给用户看）再答。语音对话若每次先 silent reason **10–15 秒**，极不自然。人类会说「嗯，这真是个好问题」抢思考时间。

曾以为要双 Decoder 并行（语音头＋推理头互 Attention）；**姜成翰**与 Microsoft：**STITCH**（Simultaneous Thinking and Talking with Chunked Reasoning，arXiv **2507.15375**）——**不改 LM 架构**。

![STITCH 概念](slides/44_stitch_idea.webp)

![Chunked Reasoning](slides/45_stitch_chunked.webp)

以 **GLM-4-Voice-9B** 为例：每组 **39 Token＝13 文字＋26 语音**；播当前音频时生成下一组。A100 上生 39 Token＋detokenize ≈ **0.5 s**，合成音频约 **2 s** → 缓冲充足。

**STITCH**：在两组语音之间的「空档」插入 **Reasoning 文字 Token 块**；用户听到的是连贯语音（可先复述题目／套话），背后穿插思考。训练：语音对话资料 ASR→请 **GPT-4o** 写 reasoning→切段（如每 **100** reasoning token 一段）与语音 chunk（39 token）交错监督。

![STITCH 结果与 Demo](slides/46_stitch_results.webp)

- 正确率可由约 **62%→78%** 量级；相对「让人干等完整 reasoning」只掉约 **1%**；**音频质量几乎不受损**（以论文为准）。  
- 较慢 GPU → 语音 chunk 更慢 → reasoning 缓冲更短；chunk 大小需 **device-dependent**。更短 reasoning chunk → 更差但仍优于无 reasoning。  
- 可用外部文字模型提供 reasoning，或微调让 Speech LM **自己**产 reasoning。Demo：https://d223302.github.io/STITCH/  
- 相关：Mini-Omni-Reasoner（Token-Level Thinking-in-Speaking）等。

---

## 12. 超越回合制、Full Duplex 与结语

![Full Duplex](slides/47_full_duplex.webp)

文字 Chat 是回合制；真实口语是 **Full Duplex**：可同时发声（「嗯嗯你说得对」）、可打断。林冠廷、上官思云等做 Full Duplex 能力评测（arXiv **2503.04721**、**2507.23159** 等，屏幕为准）。

其他开放问题：Speech LM 是否「知道 10 秒有多长」（物理时间感，Kai-Wei Chang 等 **2509.26388**）……

![Survey 与结语](slides/48_survey_closing.webp)

完整版图见讲者参与的 Spoken Language Models survey；本讲是第一人称切片。**作业十**为 Speech Generation，会接触语音 Token（如前讲提到的 Mimi 等）。

**一句话**：语音 LM 从检索向量与无监督 ASR 的「序章」，经 GSLM／Codec Token 的初代接龙，到借力文字 LM 的 Hybrid 生成；**2025** 则在算力墙下改 Token 设计（TASTE）、对齐副语言，并让模型 **STITCH 式边说边想**，同时迈向 Full Duplex。

---

## 13. 工程经验

1. **先分清任务词**：Dialog vs Command vs TTS 都可能自称 Speech LM——读论文先看输入输出协议。  
2. **2025 落地**：要稳、要快做产品 → **Cascade 往往仍最强**；做研究看 E2E／Hybrid **上限**。  
3. **Cascade 丢副语言**：语气／语者／环境在 ASR 成文字时蒸发；要这些能力必须 E2E 或显式旁路。  
4. **史鉴**：DL ASR（2010）、E2E ASR（2015）都曾「远差 SOTA」——用上限而非首篇分数决策。  
5. **SSL 层选择**：末层≠万能；SUPERB Weighted Sum／中间层（如 wav2vec-U 第 15 层）是实战经验。  
6. **初代 Speech LM＝Tokenizer＋AR＋Detokenizer**；Semantic／Acoustic 多码本策略参考 AudioLM 与上学期 ML 录影。  
7. **From scratch 语音接龙极贵**：内容能力 10×–100× 文字算力仍可能不够；优先 **文字 LM 初始化＋持续文字生成防遗忘**。  
8. **Hybrid 调度**：要 Streaming 慎用句级「先文后音」；可用词级对齐或 GLM 式固定比例 chunk。  
9. **学校路线**：拼不过 Web-scale 时，改 **Token 定义**（与文字一对一、Dynamic、内容交给文字）——TASTE 思路。  
10. **Detokenizer＝可控 TTS**：文字管说什么，语音 Token 管怎么说。  
11. **RLHF／奖励**要覆盖声音维度；用合成对话补数据。  
12. **边说边想**：优先挖现有交错生成的时间缓冲（STITCH），未必先上双 Decoder；chunk 大小跟 GPU 走。  
13. **Full Duplex／时间感**仍是开放评测与能力缺口。  
14. **工具**：表征实验优先 **S3PRL**；作业十动手语音 Token。

---

## 14. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 官方标题 | 含「2025 年的技術從 1:42:00 開始」 | yt-dlp；对应 ≈6120 s 起 TASTE 章 |
| 时长 | ≈8941.06 s（约 2:29:01） | ffprobe |
| 字幕 | YouTube `zh-TW` | 姓名／产品名以屏幕为准 |
| Switchboard E2E 2015 | WER **38.8%** vs 当年正常约 **10.4%** | 口播 |
| ICASSP 2010 TIMIT | PER **26.7%** vs HMM **24.8%**（Monophone 设定） | 口播 |
| 无监督 ASR 早期 | PER **60%+** | 口播「错比多」 |
| wav2vec-U 中间层 | 约第 **15** 层；TIMIT PER ~**15%** | 口播量级 |
| LibriSpeech 无监督 ASR | 早期 ~**19%**；wav2vec-U 2.0 口播至 ~**5.4%** | 以屏幕／论文为准 |
| 托福听力早期 | 约 **40%+** 四选一 | 口播 |
| Cascade vs E2E QA | ASR WER **>25%** 时 E2E 可占优 | 口播图解读 |
| SUPERB citation | Interspeech 近五年约第 **4** | 口播 |
| 语音 vs 文字 Token 率 | 文字 ~**3–4 Hz**；语音常 **50 Hz** | 屏幕／口播 |
| Attention 成本 | 长度 10× → 算力 ~100× | 口播近似 |
| GPT-4o 时间线 | 2024-05 Demo；Advanced Voice 约 9 月底 | 口播 |
| Moshi | 2024-07 Demo；10 月开源 | 口播 |
| 实验室 Hybrid 数据 | ＜**1000 h** | 口播 |
| TASTE | arXiv **2504.07053**；Whisper Encoder＋CosyVoice 式 Detokenizer | 屏幕 |
| GLM-4-Voice 组 | **39＝13 文＋26 音**；A100 ~**0.5 s**／组，~**2 s** 音频 | 口播 |
| STITCH | arXiv **2507.15375**；正确率约 **62%→78%** | 口播；以论文图表为准 |
| Llama3 语音时数类比 | **28.5 万**年音档量级 | 口播比喻，非可复现实验设定 |

**未清晰处**：部分论文表／SUPERB 大表、Moshi 内部对齐细节、Full Duplex 评测维度在课上从简；以 SpeechLLM.pdf 与 survey 补全。Demo 音档无法在笔记中播放，已用文字描述行为。部分 OCR 繁体幻灯标题以字幕＋PDF 校正。

---

## 附录：时间锚点（便于对照影片）

| 约略时间 | 内容 |
|----------|------|
| 0:00– | 免责声明、定义、Dialog／Command、Cascade vs E2E |
| 0:12– | Whisper／E2E ASR 史、DL 2010、技术演进观 |
| 0:23– | 序章：检索、Audio Word Vector、Segmental、无监督 ASR |
| 0:44– | Mockingjay／wav2vec／HuBERT、SUPERB、Speech QA、S3PRL |
| 1:12– | GSLM／Codec／AudioLM、初代能力、训练难、GPT-4o／Moshi |
| 1:28– | 文字初始化、Interleaving、Hybrid 调度 |
| **1:42–** | **算力墙、TASTE、Demo** |
| 2:00– | 三部曲、RLHF、副语言 Demo |
| 2:10– | STITCH 边说边想 |
| 2:26– | Full Duplex、开放问题、Survey |

---

## 附：一句话

**语音语言模型不是「Whisper＋ChatGPT＋TTS」的别名，而是一条从无监督语音表征走到 Hybrid 文字－语音接龙的研究线；2025 的关键课是：让 Token 与文字对齐以省算力，并在说话的空隙里塞进思考。**
