## 6. Speech QA、S3PRL 与初代语音语言模型 GSLM／AudioLM

![Speech QA／TOEFL](../slides/22_speech_qa_toefl.webp)

**Speech QA／Listening Comprehension** 是实验室长期梦想：给一段上课录音或故事音档＋问题，直接出答案。

- **寒武纪（约 2016）曾柏翔**：先做 **托福听力**——四选一当分类，当年约 **40%+** 准确率（优于乱猜，但离申请好学校的 70–80% 很远）。选托福是因「直接生成答案」当时不可行。  
- **李佳轩**：挑战开放答案；早期仍强依赖 ASR→文字 QA。直接 E2E「硬训」曾训不起来。  
- 有 **HuBERT** 等表征后：Encoder 出 Representation＋**Downstream**（常 **BERT 初始化**）可做成 E2E Speech QA；模型名课堂提 **Dual**（含诸多训练巧思，细节见讲者 2022「史前」演讲）。  
- 结果图：横轴 ASR WER、纵轴 QA 指标（如 F1）——**Cascade（ASR＋Text QA）**随 WER 升高而崩；**纯 E2E**与 ASR WER 解耦，当 WER **>约 25%** 时 E2E 可反超 Cascade。

![S3PRL](../slides/23_s3prl_toolkit.webp)

**S3PRL**（杨书文、刘廷伟等）：统一调用各种语音 Representation 做下游任务的 Toolkit——https://github.com/s3prl/s3prl

### 初代 Speech LM：GSLM

![第 2 章：初代语音语言模型](../slides/24_chapter2_gslm.webp)

讲了这么久才「真正」进入 Speech LM：**Generative Spoken Language Modeling (GSLM)**——从 raw audio 做生成式口语建模。

三件套（呼应第 9 讲）：

1. **Tokenizer**：声音→离散 Token（Representation＋量化／VQ 聚类）。  
2. **Autoregressive LM**：预测下一 Token（与文字 LM 同构）。  
3. **Detokenizer**：Token→波形（需另训或与 Codec 联合）。

![Semantic vs Acoustic Token](../slides/25_semantic_acoustic_tokens.webp)

另一路：**Neural Speech Codec**（Tokenizer＝Compression，Codec 的 Co；与 Detokenizer 联合训，重建越像越好）→ **Acoustic Token**。AudioLM 等区分 **Semantic Token**（偏内容的表征量化）与 **Acoustic Token**（音色／细节）。

![AudioLM：全都要](../slides/26_audiolm_all_tokens.webp)

**AudioLM** 精神：「小孩子才做选择」——生成时 **Semantic＋多级 Acoustic** 都要；多种 Token 的排序策略见上学期 ML 最后一堂约 **27:00–39:00** 录影。

![初代续写很烂](../slides/27_early_speech_lm_weak.webp)

初代能力：多像「把未完成句子讲下去」，无 Chat Template 就不会问答。课堂例：给「某人刺杀了总统…」续写——听起来像人话，问 ChatGPT 却说不知所云。**2023 年**已有 ChatGPT，语音侧仍如此。

![SpeechPrompt／In-context](../slides/28_speechprompt.webp)

期待像文字模型的 **In-context Learning**——早期 Speech LM **几乎没有**；需再 **Fine-tune**（**SpeechPrompt** 等，Kai-Wei Chang）。从 unlabeled speech 不会自动涌现 ICL。

训练挑战（后文量化）：万小时 from scratch 仍差；Meta GSLM 团队口播称扩到 **十万小时**仍难出好结果。

---

## 7. 为何难训、GPT-4o Voice 冲击与 Moshi

数据／算力不对等（屏幕论文图）：只比 **Content** 接龙是否合理，文字 LM 已吊打 Speech LM；横轴算力 **log scale**——达同等内容能力，语音侧约需文字的 **10×～100×** 算力。口播类比：Llama 3 级文字信息量若换成语音，约需播放自 **28.5 万年前**至今的音档量级——极惊人。且尚未计入情绪／语者／环境等。

![GPT-4o Voice 冲击](../slides/29_gpt4o_voice_shock.webp)

- **2024-05**：GPT-4o 发布会展示「理想中的」语音 LM——懂文字以外信息、流畅互动；实验室半夜两点全员在线，戏称语音界也要体会 NLP 的「灭顶之灾」。  
- 立刻准备 Benchmark 等 API——但**几天不上线**；先放出的 App 实为 **Cascade**，网红「语音模式」多为假 E2E。  
- 真正 Advanced Voice 约 **9 月底**才上线，体验惊艳；数月后社区逐渐摸清可能做法，研究空间仍在。

![Moshi](../slides/30_moshi.webp)

**Kyutai（法国）Moshi**：约 **2024-07** Demo 可在线互动（讲者认为「世界第一个可互动 Speech LM」更应算 Moshi）；**10 月**开源权重与技术报告。讲者在 4o Demo 后一周有影片猜测「用强大文字模型打底」——后来路径与猜测相近。

---

## 8. 如何利用强大文字模型：初始化、Interleaving、Hybrid 生成

![第 3 章：利用文字模型](../slides/31_chapter3_use_text_llm.webp)

### 已知有效：文字初始化

Speech QA 时代已用 **BERT 初始化** Downstream。对 Speech LM：用 **Llama 等初始化**有帮助（Meta **TWIST** 等），但早期仍难句句可懂；实验室万小时 from scratch／文字初始化都未达 4o 级。

### 语音＋文字一起学／Interleaving

中生代 Representation 时代已有 speech-text joint；对齐很难。Speech LM 上假设有**对齐的**语音－文字对，用 **Interleaving**（文字串掺语音 Token／反之）促进对齐——如 Meta **Spirit LM**。但「仅初始化＋Interleaving」仍不足以解释 4o 级 Demo。

### 关键猜想（后被广泛印证）：同时生成文字与语音 Token

![Text–Speech Hybrid](../slides/32_text_speech_hybrid.webp)

从文字 LM 初始化，并训练模型 **同时产生文字 Token 与语音 Token**。真正给用户听的是语音 Token→Detokenizer；**仍要练文字生成**是为了对抗 **Forgetting**——只练语音会忘掉文字世界学到的压缩知识（「文字是语音的压缩」）。

### 长度不对齐：多种调度

文字约 **3–4 Hz**（一秒 3–4 token）；语音 Token 常 **50 Hz**（0.02 s／token）→ 长度差一个数量级以上，Alignment 复杂。

![先文后语音 vs 词级](../slides/33_text_then_speech.webp)

![交错／双 Head](../slides/34_interleaved_tokens.webp)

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

![50 Hz vs 3–4 Hz → Attention 百倍算力](../slides/35_compute_50hz_vs_4hz.webp)

学 **Paralinguistic**（文字以外）往往要 Web-scale；上千小时 fine-tune 多只能问答。序列长度 ≥10× → Attention 成本 ≥**100×**——大公司可硬砸；学校需要更聪明的 Token。

![第 4 章：寻找更合适表示](../slides/36_chapter4_better_repr.webp)

![TASTE 设计目标](../slides/37_taste_design_goals.webp)

与 **MTK Research** 合作（曾亮轩、陈宜昌共同一作，李冠仪等；arXiv **2504.07053**）。若 Hybrid 生成是主流，语音 Token 应：

1. **与文字 Token 关系简单**——最好近似 **一对一**；**Dynamic duration**（非固定 0.02 s），「How are you」→ **3 个语音 Token** 分别管三个词怎么念。  
2. **不必再编码文字内容**——内容交给已生成的文字 Token；语音 Token 专管「怎么说」（音色、韵律、时长等）。Detokenizer **同时吃文字＋语音 Token**（像可控 TTS）。

### TASTE 架构（TASTE Align Speech Tokenization and Embedding）

![TASTE Detokenizer](../slides/38_taste_detokenizer.webp)

1. 预训练 Speech Encoder（论文用 **Whisper Encoder**）→ 固定时间步 Representation；从**两层**取 Key／Value（层选择靠经验／实验）。  
2. 以 ASR 得到的**文字 Token 作 Query**，对 Key／Value 做 Attention → 每个文字 Query 一个向量 → **Quantization** 成离散语音 Token → Token 数＝文字 Token 数。  
3. **Detokenizer**：初始化自 TTS（**CosyVoice** 同构）；输入＝文字＋语音 Token，重建波形；End-to-End 训 Aggregator＋Detokenizer。

**小实验**：慢语速／快语速句各抽 Token，**对调**某片段 Token 再合成 → 可听到时长／韵律随 Token 走，说明 Token 编码了长度等副信息。

![TASTE 中英 Demo](../slides/39_taste_demos.webp)

接龙 Demo：中英文续写、幻觉自我介绍、配音梗接龙、情绪句失真与笑声生成等——屏幕有正例与「跑调／音色漂移」反例。另提 **Dynamic Token Rate／SyllableLM** 等粗语义单位方向。

---

