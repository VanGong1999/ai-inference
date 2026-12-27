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

![标题与免责声明](../slides/01_title_disclaimer.webp)

本学期**最后一堂课**。多数生成式 AI 基本观念已在前几讲覆盖；本讲从讲者**第一人称**与团队经验，讲「语音语言模型」这几年怎么长出来——**不是完整 encyclopedia overview**，而是一线研究者在概念／资源／想法受限时如何看问题、后来如何转变。

![语音 LM：输入语音、输出语音](../slides/02_speech_lm_definition.webp)

- 课堂多数「语言模型」＝**文字进、文字出**。  
- **语音语言模型**＝**语音进、语音出**（Speech in, Speech out）。  
- 已可在手机上用的例子：**ChatGPT Voice Mode、Gemini Live**；另有 **Moshi、Sesame** 等（屏幕列知名系统，非穷举）。

---

## 2. Dialog／Command、≠TTS、Cascade vs End-to-End

![Dialog Mode vs Command Mode](../slides/03_dialogue_vs_command.webp)

文献里「Speech Language Model」**用词极乱**——同是语音进语音出，功能可完全不同。课堂粗分两种：

| 模式 | 输入 | 行为例 |
|------|------|--------|
| **Dialog Mode（对话）** | 一段语音 | 「How are you」→ 回答「I'm fine」 |
| **Command Mode（指令）** | 语音＋Instruction | Instruction＝Identify the emotion → 输出 happy／angry；＝Translate → 输出「你好」 |

有人把 Command 类叫做 **Speech Aware Language Model**。本讲默认讨论 **对话模式**。

![不是 TTS](../slides/04_not_tts.webp)

**≠ TTS**：TTS 是文字进、把文字念出来；对话 Speech LM 是**回应**你。但许多 TTS 也自称 Speech LM（背后同样是语音 Token 接龙）→ 审稿常拿 TTS 论文来比，更添混乱。

### Cascade／Agentic vs End-to-End

![ASR＋LLM＋TTS 级联](../slides/05_cascade_asr_llm_tts.webp)

![Agentic：AudioGPT／Speech Copilot](../slides/06_agentic_audiogpt.webp)

不必 End-to-End 也能做语音进语音出：

1. **Cascade**：ASR → 文字 LLM → TTS（台大图书馆门口数字人等多为此类）。  
2. **Agentic**：文字 LLM 当核心，调用 ASR／TTS／语音转换／Speech Enhancement 等工具（例：**AudioGPT、Speech Copilot**）。

![Cascade vs E2E 优劣](../slides/07_cascade_vs_e2e.webp)

| | Cascade／非 E2E | End-to-End |
|--|-----------------|------------|
| **优点** | 易做（现成 API）；2025 年**往往仍是最强可用方案** | 可用上**全部**语音信息；延迟结构更单纯、易部署低延迟 |
| **缺点** | **Information Loss**（文字丢掉语者／语气／环境）；Latency／工程串接成本 | 尚待研发；现成全能方案少 |

声音除文字外还有语者、语气、环境等——ASR 成文字后只剩文字。**E2E 能力上限更高**（听懂声音所有面向），即便当下未必超过 Cascade。因此不要用「现在差」否定「上限高」的路线——由此进入 ASR 史。

---

## 3. 从 ASR 史鉴往知来：Deep Learning 与 End-to-End

![Whisper：今天的 E2E ASR](../slides/08_whisper_and_history.webp)

今天同学多只知 **Whisper**（巨型 Transformer，声音→文字）。几年前主流是 **Cascade ASR**：**Acoustic Model＋Lexicon＋Language Model**——很多人相信「语音辨识太难，E2E 做不到」。

### Interspeech 2015：E2E 初现

![Interspeech 2015 E2E](../slides/09_e2e_interspeech2015.webp)

- 真正意义上 E2E ASR 重要节点：**Interspeech 2015**（约十年前；NeurIPS 2014 另有偏 Phoneme 的工作，课堂略过）。  
- 讲者当年站在 Poster 前觉得「太潮」，但结果惨：Switchboard **WER 38.8%**，而 2014 正常系统已约 **10.4%**——看起来像「训坏了」。  
- 后来近十年世代努力：从「训坏」→ 差 Cascade 几％ → 打平 → **Dominate**。

### ICASSP 2010：Deep Learning 也不是一出来就跪

![ICASSP 2010 Hinton 线](../slides/10_dl_icassp2010.webp)

- 较早把 DL 放进 ASR：Hinton 组、第一作者 **Abdel-rahman Mohamed**，Restricted Boltzmann Machine 做 Phone Recognition（ICASSP **2010**）。  
- **无人理会**；当时更红的是 Subspace GMM 等。TIMIT 上他们约 **26.7%** PER，论文诚实引用 HMM **24.8%**——且较的是 Monophone，没用 Triphone。  
- 随后数年：拥护 vs「DL 没用／取巧」的争论，**慢慢**才压过非 DL 支派。

![一般人想像 vs 实际演进](../slides/11_tech_evolution_myth.webp)

**一般人想像**：HMM 瓶颈 → 聪明人上 DL 全场跪 → 再瓶颈 → E2E 再跪。  
**一线实际**：新技术常以**不起眼、远差 SOTA**的姿态出现；媒体吹捧时往往已越过旧方法。启示：

- 看 **上限**，不只看当下分数。  
- 差但上限高 → 可能有潜力；主流但只剩奇技淫巧 → 可能到顶。  
- 类比：哺乳类在恐龙时代像老鼠（摩根齿兽），挺过灭绝才称霸——技术同理。

---

## 4. 序章：Spoken Content Retrieval 与 Audio Word Vector

![序章](../slides/12_chapter1_prologue.webp)

进入「尚无 Speech LM 概念」的准备期。讲者 **2012** 博士论文做 **Spoken Content Retrieval**（在大量音档里搜内容）；2014 回台大后延续此线。

![Spoken Content Retrieval](../slides/13_spoken_content_retrieval.webp)

目标：人说关键词（如「ICASSP」——甚至不在 ASR 词典里）时，在**信号层**比对资料库音档找出出现处。难点：直接比两段可变长波形常用 **DTW**，大库难实时。

![Audio Word Vector](../slides/14_audio_word2vec.webp)

思路：把音档切成小段 → 每段压成固定维 **Audio Word Vector**；Query 同样成向量 → 向量相似度可近似最近邻、接近常数时间。实现：专題生**钟毓安**；当时无 Transformer，用 **一层 LSTM 编码＋一层 LSTM 重建**（Autoencoder 式）、**无标注**训练——此前类似工作多为有监督。

![Segmental Audio Word Vector](../slides/15_segmental_awv.webp)

**边界问题**：文字有标点，波形**没有**词界。2017 **王育轩**等从 LSTM Gate 找边界。进一步：**Segmental Audio Word Vector**——模型同时学「怎么切」与「切完怎么向量化」（数字串「314159…」切成可复用 Pattern A/B 才好记的类比）。当年输入是信号处理得到的约 **0.01 s／frame** 特征，不是 raw sample。训练若只最大化重建，模型会倾向「每帧一段」（最好记）→ 需额外约束；成功后可无监督得到 segment 序列，再朝 Phoneme／ASR 走。

---

## 5. 无监督 ASR、Mockingjay／wav2vec／HuBERT 与 SUPERB

![无监督 ASR＋GAN](../slides/16_unsupervised_asr_gan.webp)

把 Audio Segment 向量对齐到 Phoneme：用**无语音标注**文字语料转成 Phoneme 序列，训 **Discriminator** 分辨「真 Phoneme 串」vs「模型从声音生成的 Phoneme 串」（GAN 精神）。首批结果 Phone Error Rate 约 **60%+**（错比多）——但相对「无师自通」已振奋；约对应历史上刚用 HMM 时期的正确率量级。讲者一度以为「有生之年到顶」。

### SSL Representation：Mockingjay、APC、wav2vec、HuBERT

![Mockingjay：语音版 BERT](../slides/17_mockingjay_bert_speech.webp)

2018 起 NLP 有 BERT；语音侧训 Transformer 读波形出 Representation，用小 Linear Head 重建被遮处——**Mockingjay**（课堂：当时几乎无人用 Transformer 训语音 LM）。要点：

- **不能只 mask 单 frame**（太易内插）→ **连续遮罩**；频带 masking 对语者任务有帮助 → 进阶 **TERA**（语音顶刊 TASLP）。  
- 预测太近的未来 frame 效果差（钟毓安相关）；至少隔开若干 frame。  
- 联系第 9 讲：直接生成 Continuous Representation 而无 Diffusion／Flow Head 很难——2019「奥陶纪」时尚无此概念。

![wav2vec／HuBERT](../slides/18_wav2vec_hubert.webp)

**wav2vec**（约 2019）／二代（2020）、**HuBERT**（2021）等当时多称 **Representation Model**，未必叫生成模型。有监督学习曲线抬升时，无监督表征＋少量标注逐步逼近。

### SUPERB：十项全能评测宇宙

![SUPERB](../slides/19_superb_intro.webp)

![不同层编码不同信息](../slides/20_superb_layers.webp)

问题：表征是否通用？很多模型末层对 **Speaker ID** 甚至不如 fbank。**杨书文**领导 **SUPERB**（Speech Processing Universal PERformance Benchmark）；成员含 Meta 的李尚文、Abdelrahman、CMU Shinji 等。

- **Weighted Sum**：各层表征加权，权重作 Downstream 参数 → ASR 偏后层、语者偏前层。  
- 证明 SSL 模型可「十项全能」，Citation 在 Interspeech 近五年论文中极高（口播约第 4）。  
- 品牌化：**AV-SUPERB、ML-SUPERB、Dynamic-SUPERB、Indic-SUPERB、TS-SUPERB**…＝SUPERB 宇宙。

![wav2vec-U／后续](../slides/21_wav2vec_u_reborn.webp)

无监督 ASR 曾错过一次突破：Meta 用 wav2vec **中间层（约第 15 层）**等改进后，TIMIT Phone Error Rate 可到约 **15%**，几乎「破台」逼近监督红线——讲者本以为无监督不可能追上监督。

后续线（口播／屏幕，名称以 PDF 为准）：

- 实验室与合作者在 **LibriSpeech** 上做无监督 ASR（TIMIT 已破台）；早期约 **19%** WER 量级。  
- Meta **wav2vec-U 2.0** 等把错误率进一步压低（口播提到约 **10%**，再至约 **5.4%** 量级）；关键之一是更好的 **Segmentation**（含用 RL／无监督信号找边界，少靠人工）。  
- 屏幕另有 **REBORN**（arXiv 2402.03988）等后续工作。

---

