## 10. 语音语言模型的三部曲与 Alignment／副语言 Demo

![第 5 章：三部曲](../slides/40_chapter5_trilogy.webp)

How to Train Speech LM（屏幕三部曲精神）：

1. **无标注语音**上 Next-Speech-Token 预训练（或依附文字 LM 的 Hybrid 目标）。  
2. **指令／对话数据**微调（可合成：文字模型写脚本＋TTS 朗读）。  
3. **Alignment with Feedback（RLHF 类）**：人类或奖励模型偏好——与文字 RLHF 同构，但奖励可看声音维度。

![Alignment with Feedback](../slides/41_alignment_feedback.webp)

实验室与 Amazon GAI 等合作（林冠廷、杨书文等）；评测见 **https://paras2sbench.github.io/** 等。

![副语言能力 Demo](../slides/42_paralinguistic_demos.webp)

对齐后的对话能力（课堂播放）：

- 开心／失落语气 → 不同安抚策略；  
- 讽刺 vs 真诚赞美 → 道歉 vs 正面回应；  
- **性别**（防癌检查建议不同）、**年龄**（小孩要开银行账户 → 拒绝）等——体现**非纯文字 cascade**才能稳定利用的信号。

---

## 11. 一边说一边思考：STITCH

![第 6 章：一边说一边思考](../slides/43_chapter6_think_talk.webp)

文字侧 ChatGPT／DeepSeek 等可先产 **Reasoning Token**（不给用户看）再答。语音对话若每次先 silent reason **10–15 秒**，极不自然。人类会说「嗯，这真是个好问题」抢思考时间。

曾以为要双 Decoder 并行（语音头＋推理头互 Attention）；**姜成翰**与 Microsoft：**STITCH**（Simultaneous Thinking and Talking with Chunked Reasoning，arXiv **2507.15375**）——**不改 LM 架构**。

![STITCH 概念](../slides/44_stitch_idea.webp)

![Chunked Reasoning](../slides/45_stitch_chunked.webp)

以 **GLM-4-Voice-9B** 为例：每组 **39 Token＝13 文字＋26 语音**；播当前音频时生成下一组。A100 上生 39 Token＋detokenize ≈ **0.5 s**，合成音频约 **2 s** → 缓冲充足。

**STITCH**：在两组语音之间的「空档」插入 **Reasoning 文字 Token 块**；用户听到的是连贯语音（可先复述题目／套话），背后穿插思考。训练：语音对话资料 ASR→请 **GPT-4o** 写 reasoning→切段（如每 **100** reasoning token 一段）与语音 chunk（39 token）交错监督。

![STITCH 结果与 Demo](../slides/46_stitch_results.webp)

- 正确率可由约 **62%→78%** 量级；相对「让人干等完整 reasoning」只掉约 **1%**；**音频质量几乎不受损**（以论文为准）。  
- 较慢 GPU → 语音 chunk 更慢 → reasoning 缓冲更短；chunk 大小需 **device-dependent**。更短 reasoning chunk → 更差但仍优于无 reasoning。  
- 可用外部文字模型提供 reasoning，或微调让 Speech LM **自己**产 reasoning。Demo：https://d223302.github.io/STITCH/  
- 相关：Mini-Omni-Reasoner（Token-Level Thinking-in-Speaking）等。

---

## 12. 超越回合制、Full Duplex 与结语

![Full Duplex](../slides/47_full_duplex.webp)

文字 Chat 是回合制；真实口语是 **Full Duplex**：可同时发声（「嗯嗯你说得对」）、可打断。林冠廷、上官思云等做 Full Duplex 能力评测（arXiv **2503.04721**、**2507.23159** 等，屏幕为准）。

其他开放问题：Speech LM 是否「知道 10 秒有多长」（物理时间感，Kai-Wei Chang 等 **2509.26388**）……

![Survey 与结语](../slides/48_survey_closing.webp)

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
