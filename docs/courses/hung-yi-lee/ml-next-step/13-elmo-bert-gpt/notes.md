# 李宏毅 Machine Learning Next Step 专题 13：ELMo、BERT、GPT（预训练语言模型）

- **课程来源**：李宏毅（Hung-yi Lee）Machine Learning (2019) / ML Next Step 播放列表第 61 集
- **原视频标题**：ELMO, BERT, GPT（Putting Words into Computers — Introduction of ELMO, BERT, GPT）
- **视频链接**：https://www.youtube.com/watch?v=UYPa347-DdE
- **视频时长**：1:04:51（3891 秒）

![封面：Putting Words into Computers - Introduction of ELMO, BERT, GPT](slides/slide_01.webp)

---

## 目录

1. [从符号到词向量：机器如何“看懂”人类文字（复习）](#1-从符号到词向量机器如何看懂人类文字复习)
2. [传统 Word Embedding 的致命局限：一词多义与 Contextualized Word Embedding 动机](#2-传统-word-embedding-的致命局限一词多义与-contextualized-word-embedding-动机)
3. [ELMo（Embeddings from Language Models）：基于双向深层 RNN 的上下文词向量](#3-elmoembeddings-from-language-models基于双向深层-rnn-的上下文词向量)
4. [BERT（Bidirectional Encoder Representations from Transformers）：架构与两大预训练任务](#4-bertbidirectional-encoder-representations-from-transformers架构与两大预训练任务)
5. [BERT 下游微调四大范式（Case 1 – Case 4）与 SQuAD 屠榜](#5-bert-下游微调四大范式case-1--case-4与-squad-屠榜)
6. [ERNIE、BERT 层级可解释性分析与 Multilingual BERT](#6-erniebert-层级可解释性分析与-multilingual-bert)
7. [GPT 与 GPT-2（Generative Pre-Training）：自回归解码器、Zero-shot 能力与课堂实时演示](#7-gpt-与-gpt-2generative-pre-training自回归解码器zero-shot-能力与课堂实时演示)
8. [ELMo、BERT、GPT 核心对比总表](#8-elmobertgpt-核心对比总表)
9. [核心直觉与工程经验](#9-核心直觉与工程经验)
10. [公式与数字核对 / 口播勘误](#10-公式与数字核对--口播勘误)

---

## 1. 从符号到词向量：机器如何“看懂”人类文字（复习）

这堂课的核心问题是：**如何把人类文字输入电脑，让机器真正理解文字的语义？** 在进入 ELMo、BERT、GPT 之前，老师先快速回顾了 NLP 词表示（Word Representation）的三代演进：

### 1.1 1-of-N Encoding（One-hot Encoding）
- **做法**：把每个词汇视为彼此独立的符号，分配唯一编码。假设词表只有 5 个词（`apple`、`bag`、`cat`、`dog`、`elephant`），则每个词用一个 5 维向量表示，仅对应位置为 $1$，其余全为 $0$：
  $$\mathbf{e}_{\text{apple}} = [1,0,0,0,0]^\top,\quad \mathbf{e}_{\text{bag}} = [0,1,0,0,0]^\top,\quad \mathbf{e}_{\text{cat}} = [0,0,1,0,0]^\top,\dots$$
- **缺陷**：任意两个不同词汇的 One-hot 向量**两两正交，内积恒为 $0$，无法体现词与词之间的语义关联**。机器看不出 `cat` 与 `dog` 都是动物、比 `cat` 与 `bag` 更接近。

### 1.2 Word Class（词类 / 硬聚类）
- **做法**：人为或通过聚类将语义相近的词分进同一个类别。例如：
  - `Class 1`（动物）：`dog`、`cat`、`bird`
  - `Class 2`（动作）：`ran`、`jumped`、`walk`
  - `Class 3`（植物）：`flower`、`tree`、`apple`
- **缺陷**：**粒度过于粗糙**。虽然 `dog`、`cat`、`bird` 同属动物，但 `dog` 与 `cat` 是哺乳动物，与鸟类（`bird`）仍有明显差别；硬分类（Hard Clustering）无法表达多维度的细粒度语义层次。

### 1.3 Word Embedding（静态词向量）
- **做法**：将 Word Class 推广为**连续、低维的“软分类（Soft Word Class）”**。每个词映射为一个实数向量 $\mathbf{v}_w \in \mathbb{R}^d$，向量的每一维隐含某种语义属性。
- **语义几何结构**：语义越相近的词在向量空间中距离越近。例如哺乳动物 `dog`、`cat`、`rabbit` 聚在一起，与 `bird` 有一定距离，而与植物类 `tree`、`flower` 距离更远；动词 `run`、`jump` 聚集在另一区域。
- **训练依据**：依据词汇的**上下文（Context）**自动学习（如 Word2Vec 等，课程提供历史录播链接 `https://www.youtube.com/watch?v=X7PH3NuYW0Q`）。

![词表示演进全景：1-of-N Encoding、Word Class 到 Word Embedding](slides/slide_02.webp)

- **在下游任务中的常规用法**：以课程 RNN 作业的 **Sentiment Analysis（情感分析）** 为例（将影评分为正面/负面或五档：`超好雷`、`好雷`、`普雷`、`负雷`、`超负雷`），将输入句子（如“我 / 觉得 / …… / 太 / 糟 / 了”）中的每个词先查表替换为对应的 **Word Embedding**，再送入 RNN。可以把 **Word Embedding 看作一种通用的词汇特征提取（Feature Extraction）手段**，已广泛取代 One-hot 编码成为 NLP 任务标配。

![Word Embedding 在情感分析 RNN 作业中的应用](slides/slide_03.webp)

---

## 2. 传统 Word Embedding 的致命局限：一词多义与 Contextualized Word Embedding 动机

### 2.1 Word Type 与 Word Token 的区别
老师通过四个包含 `bank` 的英文例句，严格区分了语言学中的两个基本概念：
1. *Have you paid that money to the **bank** yet?*
2. *It is safest to deposit your money in the **bank**.*
3. *The victim was found lying dead on the river **bank**.*
4. *They stood on the river **bank** to fish.*

- **Word Type（词型）**：字典里的抽象词条。上面 4 句话中所有的 `bank` 都属于**同一个 Word Type**（即 `bank`）。
- **Word Token（词例 / 词符）**：具体出现在某句话某个位置上的词汇实例。上面 4 个 `bank` 是 **4 个不同的 Word Token**。
- **传统 Word Embedding 的核心缺陷**：**每个 Word Type 仅分配唯一一个固定向量**。这意味着无论 `bank` 出现在哪句话里，它拿到的向量完全一模一样——模型被迫假设这 4 个 `bank` 语义完全相同。

![一词多义示例：四个 bank 属于不同 Word Token、相同 Word Type，传统词向量无法区分](slides/slide_04.webp)

### 2.2 为什么“查字典给多个义项”依然不够？
从上下文可以明显看出：前两句附近有 `money`，这里的 `bank` 指**银行**；后两句前面有 `river`，这里的 `bank` 指**河岸/河堤**。我们希望机器能给不同语境下的 `bank` 赋予不同的向量（如用黄色向量表示银行，用蓝色向量表示河岸）。

![不同上下文中的 bank 应该拥有不同的词向量](slides/slide_05.webp)

过去曾有“多原型词向量（Multi-sense Word Embedding）”的思路：先查词典确认 `bank` 有几个义项（Sense），再为它预先分配固定数量的向量。但老师指出**这种做法依然不够，因为人类语言的语义边界极其微妙且连续**：
- **例 1：`blood bank`（血库）**——它与“银行（储存金钱）”有相通之处（都有“储存”含义），有些词典把它归为第 3 个义项，有些词典则认为它只是“银行”义项的引申。到底该算 2 个还是 3 个义项，没有统一标准。
- **例 2（课堂经典二次元梗）：「一樣？不一樣？」**
  - **尼禄（Nero）**：左边是古罗马雕塑（罗马帝国第五任皇帝、暴君），右边是二次元角色（*Fate* 系列的尼禄，设定上也是罗马帝国第五任皇帝、暴君）——你说他们是同一个人也可以，说不是同一个人也可以。
  - **加贺号护卫舰**：上面是真实军舰照片，下面是二次元拟人化舰娘——你说它们一样也可以，说不一样也可以。

![语义微妙性的经典举例：尼禄与加贺号护卫舰](slides/slide_06.webp)

### 2.3 Contextualized Word Embedding（上下文相关的词向量）
既然无法用离散的固定义项数穷举语义，更根本的解法就是 **Contextualized Word Embedding**：
- **核心原则 1**：**每一个 Word Token 都拥有自己独立的 Embedding**（即使多个 Token 属于同一个 Word Type）。
- **核心原则 2**：**一个 Word Token 的 Embedding 不仅取决于它自身，还取决于它所处的上下文（Context）**；上下文越相近的 Token，其 Embedding 越接近。
- **回到 `bank` 的三句话**：
  - `... money in the bank ...`（银行）与 `... own blood bank ...`（血库）都会产出各自的向量，但因为语义较接近，这两个向量的距离会比较近；
  - 而 `... the river bank ...`（河岸）产出的向量则会离前两者较远。

![Contextualized Word Embedding 定义与三种 bank 语境向量示意](slides/slide_07.webp)

---

## 3. ELMo（Embeddings from Language Models）：基于双向深层 RNN 的上下文词向量

**ELMo**（*Embeddings from Language Models*，Peters et al., 2018，`https://arxiv.org/abs/1802.05365`）借用了《芝麻街》红色玩偶 Elmo 的名字，是首个大放异彩的上下文词向量模型。

### 3.1 无标注预训练：RNN 语言模型（Language Model）
- **无需人工标注**：只要从网络（如 PTT 论坛）爬取海量无标注文本句子即可训练。
- **训练任务（Next Token Prediction）**：以经典句子「潮水 退了 就 知道 谁 没穿 裤子」为例：
  - 输入句首特殊符号 `<BOS>`（Begin of Sentence），训练 RNN 预测下一个词「潮水」；
  - 接着输入「潮水」，要求预测「退了」；
  - 接着输入「退了」，要求预测「就」，以此类推。
- **如何提取 Contextualized Word Embedding**：训练完毕后，将某个句子输入 RNN，**取出该词位置对应的 RNN 隐层状态（Hidden State）作为它的 Contextualized Word Embedding**。
- **为何具备上下文感知能力**：因为 RNN 的隐层状态会累积此前读过的所有历史信息。同样输入「退了」这个词：
  - 在「潮水 退了」中，RNN 先读了「潮水」再读「退了」；
  - 在「高烧 退了」中，RNN 先读了「高烧」再读「退了」；
  - 在「臣 退了」（梗：“臣退了！这一退，就是一辈子”）中，RNN 先读了「臣」再读「退了」。
  - 三个「退了」虽然词型完全相同，但对应时刻的 RNN Hidden State 截然不同。

![ELMo 单向 RNN 语言模型：相同词汇“退了”在不同前文下产出不同隐层表示](slides/slide_08.webp)

### 3.2 双向语言模型（Bidirectional RNN）
- **单向 RNN 的不足**：从左向右读（Forward RNN）只看到了**前文（Left Context）**，没有看到**下文（Right Context）**。
- **改进做法**：额外训练一个**反向 RNN（Backward RNN）**，从句尾向句首预测前一个词（看到「知道」预测「就」，看到「就」预测「退了」，看到「退了」预测「潮水」）。
- **拼接表征**：对于位置 $k$ 的词，将前向 RNN 在该位置的隐状态 $\overrightarrow{\mathbf{h}}_{k,j}$ 与反向 RNN 在该位置的隐状态 $\overleftarrow{\mathbf{h}}_{k,j}$ **直接拼接（Concatenate）**：
  $$\mathbf{h}_{k,j} = \left[\overrightarrow{\mathbf{h}}_{k,j} \,;\, \overleftarrow{\mathbf{h}}_{k,j}\right]$$
  这样就同时编码了该词的完整上文与下文信息。

![ELMo 双向 RNN：拼接前向与反向隐状态以同时捕捉上下文](slides/slide_09.webp)

### 3.3 深层 RNN 与多层加权融合（“我全都要”）
实际中的 ELMo 是**深层双向 LSTM**（原论文为 2 层双向 LSTM，即 $L=2$）。此时出现一个关键问题：**每一层都会产出一个隐层表征（$\mathbf{h}_1, \mathbf{h}_2, \dots$），下游任务究竟应该取哪一层？**

![ELMo 深层双向 RNN：每一层均产生独立的潜在表征 h1、h2](slides/slide_10.webp)

ELMo 论文给出的答案非常干脆——**“我全都要”（加权求和，Weighted Sum）**：
- 对每个词 $k$，将原始无上下文词向量（Token Embedding $\mathbf{h}_{k,0}$）以及各层双向 LSTM 输出的隐状态 $\mathbf{h}_{k,1}, \mathbf{h}_{k,2}$ 按可学习权重做线性组合（以两层简化示意）：
  $$\mathbf{e}_k^{\text{ELMo}} = \alpha_1 \mathbf{h}_{k,1} + \alpha_2 \mathbf{h}_{k,2}$$
  （完整论文形式包含输入层 $\mathbf{h}_{k,0}$ 与缩放因子 $\gamma^{\text{task}}$：$\text{ELMo}_k^{\text{task}} = \gamma^{\text{task}} \sum_{j=0}^{L} s_j^{\text{task}} \mathbf{h}_{k,j}$，其中 $s_j^{\text{task}}$ 为经过 Softmax 归一化的层权重。）
- **权重 $\alpha_1, \alpha_2$ 如何获得**：**在预训练阶段无法确定，必须与具体的下游任务（Downstream Task）联合训练（Learned with the downstream tasks）**。例如做 QA、POS Tagging 或 Parsing 时，把 $\alpha_1, \alpha_2$ 视为下游模型参数的一部分，与下游网络一起通过反向传播学出来。

### 3.4 下游任务权重可视化分析
ELMo 论文展示了 5 个经典 NLP 任务（**SRL** 语义角色标注、**Coref** 指代消解、**SNLI** 自然语言推理、**SQuAD** 抽取式问答、**SST-5** 细粒度情感分类）在 3 种表征来源（`Token` 静态词向量、`LSTM 1` 第一层、`LSTM 2` 第二层）上学到的权重热力图（颜色越浅/白点越多代表权重越大，深棕色代表权重越小）：
- **Coref（指代消解，找出代词指代的人物/实体）** 与 **SQuAD（阅读理解问答）** 对 **`LSTM 1`（第一层上下文表征）的权重极高**，而对 `LSTM 2`（以及 SQuAD 对 `Token`）权重很小；
- **SRL、SNLI、SST-5** 的三层权重则相对均匀。
- **结论**：**不同下游任务对模型不同层级特征的需求存在显著差异**，因此让下游任务自适应学习各层加权系数远胜于硬编码选取单一层。

![ELMo 多层加权融合公式与五大下游任务学到的层级权重热力图](slides/slide_11.webp)

---

## 4. BERT（Bidirectional Encoder Representations from Transformers）：架构与两大预训练任务

**BERT**（*Bidirectional Encoder Representations from Transformers*，Devlin et al., 2018）同样借用《芝麻街》角色 Bert（黄色玩偶）命名，是 NLP 历史上最具里程碑意义的模型之一。

### 4.1 核心定位与架构
- **一句话理解 BERT**：**输入一个句子（Token 序列），BERT 为句子里的每一个 Token 输出一个 Contextualized Word Embedding**。
- **模型架构**：**BERT 就是 Transformer 的 Encoder 部分**。此前训练完整的 Transformer（Encoder + Decoder）需要机器翻译、文本摘要等有标注的 Seq2Seq 数据；而 **BERT 只抽取其中的 Encoder（由多层 Self-Attention + Feed-Forward 组成），仅用海量无标注纯文本即可完成预训练**。
- **中文输入单位的工程细节（Word vs Character）**：
  - 课堂 PPT 为了直观，用中文“词”（如「潮水」「退了」）画示意图；
  - 但老师特别提醒：**在中文实作中，以“字（Character）”为单位远比以“词（Word）”为单位合适**。因为输入 BERT 前每个 Token 需要查表/One-hot 编码，中文词汇几乎无穷无尽、无法穷举，词表会大到难以训练；而中文常用**汉字只有约 4000 多个**，完全可以穷举，词表小巧且实作极其方便（英文则通常采用 WordPiece 子词）。

![BERT 架构总览：Transformer Encoder 结构与中文采用 Character 单位的提示](slides/slide_12.webp)

### 4.2 预训练任务一：Masked LM（掩码语言模型 / 完形填空）
如何在没有任何人工标签的纯文本上训练深层 Transformer Encoder？BERT 提出了两个自监督任务，第一个是 **Masked LM（MLM）**：
1. **随机遮盖**：在输入句子中随机挑选 **15%** 的 Token，将其替换为一个特殊符号 **`[MASK]`**（例如将「潮水 退了 就 知道」变为「潮水 `[MASK]` 就 知道」）。
2. **完形填空（克漏字）预测**：把被遮盖后的句子送入 BERT，得到每个位置的上下文向量；**仅将被 `[MASK]` 遮盖位置对应的输出向量，送入一个简单的线性多分类器（Linear Multi-class Classifier）**，其输出维度等于整个词表大小（Vocabulary Size），预测该位置原本被盖掉的词是哪一个。
3. **为什么要刻意使用极弱的 Linear Classifier？**
   - 因为线性分类器本身表达能力非常弱，如果它都能准确猜出被盖掉的词，就**倒逼前面的深层 BERT Encoder 必须抽出极高质量的上下文语义表征（Representation）**。
4. **学到的表征性质**：**如果两个不同的词填在同一个上下文空位里都没有违和感（例如「潮水 退了 就……」与「潮水 落了 就……」），那么 BERT 为它们产出的 Embedding 就会高度相似**。这与传统词向量“分布假说（Distributional Hypothesis）”一脉相承，但上升到了深度上下文层面。

![BERT 预训练任务一：Masked LM 随机遮盖 15% Token 并通过线性多分类器预测](slides/slide_13.webp)

### 4.3 预训练任务二：Next Sentence Prediction（NSP，下一句预测）
为了学习**句子级别（Sentence-level）的语义连贯性**，BERT 引入了第二个预训练任务 **Next Sentence Prediction（NSP）**：
1. **任务定义**：同时输入两个句子（Sentence A 和 Sentence B），让 BERT 判断 **Sentence B 是否原本紧接在 Sentence A 之后**（二分类：Yes / No）。
   - **正样本（Yes）**：从语料库中直接取相邻的两句话，例如「醒醒 吧」与「你 没有 妹妹」。
   - **负样本（No）**：随机拼凑两句不相邻的话，例如「醒醒 吧」与「眼睛 业障 重」。
2. **两个关键特殊 Token**：
   - **`[SEP]`（Separator）**：插在两句话之间，明确标示两个句子的**边界（Boundary）**。
   - **`[CLS]`（Classification）**：放在整个输入序列的**最开头**，专门用于汇总整段输入的全局语义，其输出向量送入一个 **Linear Binary Classifier** 输出 Yes 或 No。
3. **课堂关键问答：为什么 `[CLS]` 放在句子开头，而不是像直觉那样放在结尾？**
   - 如果内部是**从左到右的单向 RNN**，确实必须把分类位置放在句尾，因为读到句尾时模型才看完整个句子；
   - 但 **BERT 的内部是 Transformer Encoder，核心机制是 Self-Attention（自注意力）**。老师用四个字精辟概括 Self-Attention 的特性——**「天涯若比邻」**：任意两个位置无论相隔多远，注意力都是一步直达的。在不考虑 Positional Encoding 细微差异的前提下，把 `[CLS]` 放在开头、中间还是结尾，对 Self-Attention 聚合全局信息而言**本质上没有差别**。
4. **联合训练**：文献表明，**Approach 1（Masked LM）与 Approach 2（Next Sentence Prediction）必须同时使用（Joint Training）**，让 BERT 同时解两个任务，学出的表征效果最好。

![BERT 预训练任务二：Next Sentence Prediction，包含 CLS、SEP 与二分类器](slides/slide_14.webp)

---

## 5. BERT 下游微调四大范式（Case 1 – Case 4）与 SQuAD 屠榜

拿到预训练好的 BERT 后，最简单的用法是像 ELMo 一样只把它当作冻结的特征提取器（Feature Extractor）；但 **BERT 论文的杀手锏是 End-to-End Fine-tuning（端到端微调）**：把预训练好的 BERT 与下游任务新增的少量参数（通常仅一个线性层或两个向量）接在一起联合训练——**新增的下游分类器从头随机初始化训练（Trained from Scratch），而庞大的 BERT 主体只需微调（Fine-tune）**。

老师详细拆解了论文中覆盖绝大多数 NLP 任务的 **4 种标准下游接入范式**：

### 5.1 Case 1：单句输入，输出单一类别（Single Sentence Classification）
- **典型任务**：情感分析（Sentiment Analysis，如课程作业判断影评正/负面）、文档/新闻分类（体育、政治、财经等）。
- **接入方式**：
  1. 在输入句子 $w_1, w_2, w_3$ 开头加上 `[CLS]`，整体送入 BERT；
  2. 只取 **`[CLS]` 位置输出的向量**，送入一个随机初始化的 **Linear Classifier** 输出类别概率；
  3. 用带标签的下游数据联合训练：Linear Classifier **Trained from Scratch**，BERT 主体 **Fine-tune**。由于 BERT 绝大部分参数已经预训练得很好，只需很少的下游标注数据就能达到极高精度。
- **课堂插曲**：老师顺便询问班上有没有同学在情感分析作业里用 BERT，并提醒大家 **Google 已经开源了官方中文版 BERT 预训练权重**，直接下载即可微调使用。

![BERT 下游微调 Case 1：单句分类，取 CLS 输出接线性分类器](slides/slide_15.webp)

### 5.2 Case 2：单句输入，输出每个词的类别（Sequence Labeling / Token Classification）
- **典型任务**：**Slot Filling（槽位填充）**、词性标注（POS Tagging）、命名实体识别（NER）。
  - 例：`arrive Taipei on November 2nd` $\rightarrow$ `other / dest / other / time / time`。
- **接入方式**：
  1. 将句子输入 BERT，获得每个词 $w_1, w_2, w_3$ 对应的上下文向量；
  2. **把每一个词位置的输出向量分别送入 Linear Classifier**（共享参数的线性分类头），预测各自所属的槽位类别；
  3. 端到端联合训练（Linear Classifier 从头学，BERT 微调）。

![BERT 下游微调 Case 2：序列标注（Slot Filling），每个词输出接线性分类器](slides/slide_16.webp)

### 5.3 Case 3：双句输入，输出单一类别（Sentence Pair Classification）
- **典型任务**：**Natural Language Inference（NLI，自然语言推理）**——给定前提（Premise）和假设（Hypothesis），判断假设相对于前提是**蕴含（True / Entailment）**、**矛盾（False / Contradiction）**还是**中立/无法判断（Unknown / Neutral）**（三分类任务）。
- **接入方式**：
  1. 仿照预训练 NSP 的格式，拼接为 `[CLS]` + Sentence 1 + `[SEP]` + Sentence 2 输入 BERT；
  2. 取 **`[CLS]` 位置的输出向量**，接一个三分类 **Linear Classifier** 输出结果；
  3. 端到端联合微调。

![BERT 下游微调 Case 3：句对分类（NLI），用 SEP 分隔双句并取 CLS 分类](slides/slide_17.webp)

### 5.4 Case 4：抽取式问答（Extraction-based QA，如 SQuAD）
- **任务定义**：给模型一篇文档（Document）$D = \{d_1, d_2, \dots, d_N\}$ 和一个问题（Query）$Q = \{q_1, q_2, \dots, q_M\}$。所谓**抽取式（Extraction-based）**，是指**放了水——答案必然是文档 $D$ 中的一段连续原文**。
- **输出形式**：QA 模型只需要输出**两个整数 $(s, e)$**，分别表示答案在文档中的起始位置和结束位置，最终答案即切片 $A = \{d_s, \dots, d_e\}$。
- **课堂例题（气象学关于降水的短文）**：
  - 问题 1：*What causes precipitation to fall?* $\rightarrow$ 答案 `gravity`（位于文档第 17 个词）$\rightarrow$ 输出 **$s = 17, e = 17$**；
  - 问题 2：*What is another main form of precipitation besides drizzle, rain, snow, sleet and hail?* $\rightarrow$ 答案 `graupel`；
  - 问题 3：*Where do water droplets collide with ice crystals to form precipitation?* $\rightarrow$ 答案 `within a cloud`（位于文档第 77–79 个词）$\rightarrow$ 输出 **$s = 77, e = 79$**。

![BERT 下游微调 Case 4：抽取式问答 SQuAD 的问题定义与 (s, e) 整数输出例题](slides/slide_18.webp)

- **BERT 求解机制（只需从头学 2 个向量！）**：
  1. **输入拼接**：`[CLS]` + $q_1, q_2, \dots$ + `[SEP]` + $d_1, d_2, d_3, \dots$ 送入 BERT，得到文档每个词的上下文输出向量 $\mathbf{h}_{d_1}, \mathbf{h}_{d_2}, \dots, \mathbf{h}_{d_N} \in \mathbb{R}^d$。
  2. **仅新增两个可学习向量**（维度与 BERT 隐层维度 $d$ 相同，Trained from Scratch）：
     - **起始向量（橙/红色向量）$\mathbf{v}_{\text{start}} \in \mathbb{R}^d$**
     - **结束向量（蓝色向量）$\mathbf{v}_{\text{end}} \in \mathbb{R}^d$**
  3. **预测起始位置 $s$**：将 $\mathbf{v}_{\text{start}}$ 与文档中每一个词的输出向量 $\mathbf{h}_{d_i}$ 做**点积（Dot Product）**得到标量分数，再对整个文档长度做 **Softmax**：
     $$P_{\text{start}}(i) = \frac{\exp(\mathbf{v}_{\text{start}}^\top \mathbf{h}_{d_i})}{\sum_{j=1}^{N} \exp(\mathbf{v}_{\text{start}}^\top \mathbf{h}_{d_j})},\quad s = \arg\max_i P_{\text{start}}(i)$$
     如图所示，三个词的概率分别为 `0.3`、`0.5`、`0.2`，最高分在第 2 个词，故 **$s = 2$**。

![BERT Case 4 预测起始位置：起始向量与文档各词输出点积并 Softmax，得 s=2](slides/slide_19.webp)

  4. **预测结束位置 $e$**：同样将 $\mathbf{v}_{\text{end}}$ 与文档各词输出向量做点积并经过 Softmax：
     $$P_{\text{end}}(i) = \frac{\exp(\mathbf{v}_{\text{end}}^\top \mathbf{h}_{d_i})}{\sum_{j=1}^{N} \exp(\mathbf{v}_{\text{end}}^\top \mathbf{h}_{d_j})},\quad e = \arg\max_i P_{\text{end}}(i)$$
     如图所示，三个词的概率分别为 `0.1`、`0.2`、`0.7`，最高分在第 3 个词，故 **$e = 3$**。综合得到最终答案 `"d2 d3"`。

![BERT Case 4 预测结束位置：结束向量与文档各词输出点积并 Softmax，得 e=3](slides/slide_20.webp)

- **课堂关键问答：如果预测出的 $s$ 和 $e$ 自相矛盾（例如 $s=3, e=2$，即 $e < s$）怎么办？**
  - 这恰好对应 **「此题无解（Unanswerable）」**！
  - 在 **SQuAD 2.0** 数据集中，特意混入了一批**在文章里找不到答案的问题**，模型必须判断“此题无解”才算答对，硬给答案反而判错。因此当模型输出 $e < s$（或结合 `[CLS]` 得分判定无答案）时，正说明模型识破了该题无法回答。

### 5.5 BERT 屠榜（SQuAD 2.0 Leaderboard）
BERT 问世后迅速“洗榜”各大 NLP 排行榜。课堂展示了 2019 年春天的 **SQuAD 2.0 排行榜**：

| 排名 | 日期 | 模型与机构 | EM | F1 |
| :--- | :--- | :--- | :---: | :---: |
| 人类基准 | 2018 | Human Performance (Stanford, Rajpurkar & Jia et al. '18) | 86.831 | 89.452 |
| **1** | Mar 20, 2019 | **BERT + DAE + AoA (ensemble)** (哈工大-讯飞联合实验室) | **87.147** | **89.474** |
| **2** | Mar 15, 2019 | **BERT + ConvLSTM + MTL + Verifier (ensemble)** (Layer 6 AI) | 86.730 | 89.286 |
| **3** | Mar 05, 2019 | **BERT + N-Gram Masking + Synthetic Self-Training (ensemble)** (Google AI Language) | 86.673 | 89.147 |
| **4** | May 21, 2019 | XLNet (single model) (XLNet Team) | 86.346 | 89.133 |
| **5** | Apr 13, 2019 | **SemBERT (ensemble)** (上海交通大学) | 86.166 | 88.886 |

可以看到前 3 名全部基于 BERT，且第 1 名已在 EM 与 F1 上双双超越人类基准。

![BERT 屠榜：SQuAD 2.0 排行榜前列几乎全部由 BERT 系模型占据](slides/slide_21.webp)

---

## 6. ERNIE、BERT 层级可解释性分析与 Multilingual BERT

### 6.1 ERNIE（Enhanced Representation through Knowledge Integration）
- **命名吐槽**：`Enhanced Representation through Knowledge Integration` 强行缩写成 **ERNIE** 非常牵强——纯粹为了硬凑《芝麻街》梗（Ernie 是 Bert 的好朋友）。
- **核心动机（专为中文设计）**：
  - 原始中文 BERT 以**单个汉字**为单位做随机 Mask。如果一个完整中文词（或实体/短语）只盖掉其中一个字，模型很容易仅凭字面搭配（类似 N-gram 习惯）直接猜出来，根本不需要真正理解整句话的语义。
  - **ERNIE 的改进**：在 Mask 阶段引入**词级（Phrase-level）与实体级（Entity-level）的知识遮盖**——一次把整个中文词或命名实体（例如整个地名、人名或专有名词）的所有汉字**同时盖掉**，迫使模型必须依赖更大范围的上下文与知识去推断被盖住的完整概念。

![ERNIE：面向中文的词级与实体级 Mask 对比 BERT 传统字级 Mask](slides/slide_22.webp)

### 6.2 What does BERT learn?（BERT 内部层级可解释性分析）
面对高达 24 层的深层 BERT，学界开展了大量探测（Probing）研究，课堂重点引用了 Tenney et al. (2019) 的经典论文《*BERT Rediscovers the Classical NLP Pipeline*》（`https://arxiv.org/abs/1905.05950` 与 `https://openreview.net/pdf?id=SJzSgnRcKX`）。

- **实验方法（仿照 ELMo 的层级加权）**：冻结 24 层 BERT-large，把每一层的输出向量拿出来做**任务相关的加权求和**，看不同 NLP 任务在训练完成后最依赖 BERT 的哪几层（图中深蓝色条块越宽代表该层权重越大）。
- **核心发现：BERT 内部自发重现了经典 NLP 流水线（Pipeline）！**
  - **浅层 / 中浅层（靠近输入）**主要处理**基础词法与句法结构**：如词性标注（POS）、成分句法分析（Constituents）、依存句法分析（Dependencies）；
  - **深层（靠近输出）**主要处理**高阶语义与长程推理**：如语义角色标注（SRL）、指代消解（Coreference）、语义原角色（SPR）、关系抽取（Relations）。

课堂 PPT 完整探测数据（BERT-large，24 层）：

| NLP 任务 | F1 ($\ell=0$) | F1 ($\ell=24$) | Expected Layer（期望层） | Center-of-Gravity（权重重心层） | 主要关注层级 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **POS**（词性标注） | 88.5 | 96.7 | 3.39 | **11.68** | 中浅层（约第 11–13 层） |
| **Consts.**（成分句法） | 73.6 | 87.0 | 3.79 | **13.06** | 中浅层 |
| **Deps.**（依存句法） | 85.6 | 95.5 | 5.69 | **13.75** | 中层 |
| **Entities**（命名实体） | 90.6 | 96.1 | 4.64 | **13.16** | 中层 |
| **SRL**（语义角色标注） | 81.3 | 91.4 | 6.54 | **13.63** | 中深层 |
| **Coref.**（指代消解） | 80.5 | 91.9 | 9.47 | **15.80** | 深层（约第 17–19 层权重峰值） |
| **SPR**（语义原角色） | 77.7 | 83.7 | 9.93 | **12.72** | 分布较广 |
| **Relations**（关系抽取） | 60.7 | 84.2 | 9.40 | **12.83** | 分布较广 |

![What does BERT learn：BERT-large 24 层在不同 NLP 任务上的层级探测结果](slides/slide_23.webp)

### 6.3 Multilingual BERT（多语言 BERT 与跨语言 Zero-shot 迁移）
- **训练方式**：Google 直接爬取了 **104 种语言的维基百科（Wikipedia）**纯文本，**在没有任何平行翻译语料（Parallel Corpus）的情况下**，全部丢进同一个 BERT 模型里联合做预训练。
- **惊人现象（Cross-lingual Zero-shot Transfer）**：
  - 尽管预训练过程中从未教过它任何“英文 $\leftrightarrow$ 中文”的翻译对应关系，但模型读完 104 种语言后，**似乎自动在隐空间里对齐了不同语言的语义表示**。
  - **实战效果**：做文档分类时，只需用**英文标注数据（English Task-specific Training Data）**微调这个 Multilingual BERT，微调完后**直接拿中文文章去测试（Chinese Testing Data）**——在完全没见过中文分类标签的前提下，模型竟然能直接正确分类中文文章！

![Multilingual BERT：104 种语言预训练，英文数据微调后可直接 Zero-shot 测试中文](slides/slide_24.webp)

---

## 7. GPT 与 GPT-2（Generative Pre-Training）：自回归解码器、Zero-shot 能力与课堂实时演示

### 7.1 GPT / GPT-2 的定位与参数规模跃升
**GPT**（*Generative Pre-Training*，由 OpenAI 提出）本质上就是一个**硕大无朋的神经网络语言模型（Language Model）**。
- **两代演变**：初代 GPT 因规模不算大而关注度相对有限；**GPT-2 的最大卖点就是极其庞大的参数量**（在 2019 年堪称史无前例）：
  - **ELMo**：**94M** 参数
  - **BERT-large**：**340M** 参数（约为 ELMo 的 3–4 倍）
  - **GPT-2（最大完整版）**：**1542M（1.5B）** 参数，训练语料高达 **40 GB** 网页文章。
- **核心架构差异**：**BERT 是 Transformer 的 Encoder，而 GPT / GPT-2 是 Transformer 的 Decoder**（移除了 Encoder-Decoder Cross-Attention，仅保留 Masked Self-Attention + FFN）。
- **为什么 PPT 用独角兽（Unicorn）代表 GPT-2？** 因为 GPT 不属于《芝麻街》角色，没有现成玩偶形象，而 OpenAI 发布 GPT-2 时最轰动全球的案例就是让它续写了一篇关于“安第斯山脉独角兽”的新闻（见 7.5 节）。

![GPT 概览：Transformer Decoder 架构及 ELMo 94M、BERT 340M、GPT-2 1542M 参数规模对比](slides/slide_25.webp)

### 7.2 单向 Masked Self-Attention 自回归生成机制
与 BERT 可以双向同时看到整句话不同，**GPT 的训练目标是自回归地预测下一个词（Next Token Prediction）**，因此每一步只能 attend 到**自身及此前已经出现的词（Masked / Causal Self-Attention）**：
1. 给定 `<BOS>` 和「潮水」（对应输入 $a^1, a^2$）：
   - 计算各自的 Query、Key、Value（$q^i, k^i, v^i$）；
   - 在第 2 步，用 $q^2$ 只与 $k^1, k^2$ 计算注意力权重 $\hat{\alpha}_{2,1}, \hat{\alpha}_{2,2}$，对 $v^1, v^2$ 加权求和得到 $b^2$，经多层 Decoder 后预测出下一个词「退了」。
2. 将刚刚预测出的「退了」拼接回输入序列末尾（$a^3$）：
   - 计算 $q^3, k^3, v^3$；
   - 用 $q^3$ 与此前所有已生成位置（含自身）的 $k^1, k^2, k^3$ 计算注意力 $\hat{\alpha}_{3,1}, \hat{\alpha}_{3,2}, \hat{\alpha}_{3,3}$，加权融合 $v^1, v^2, v^3$ 得到 $b^3$，经多层 Decoder 后预测出下一个词「就」。
3. 如此循环往复，逐词生成完整文本。

![GPT 单向 Masked Self-Attention 自回归逐词生成过程](slides/slide_26.webp)

### 7.3 Zero-shot Learning（零样本多任务范式）
传统做法（包括 BERT）做 QA、摘要、翻译，都必须准备对应任务的标注数据去 Fine-tune。但 **GPT-2 因为规模巨大且吃进了 40GB 海量互联网文本，展现了惊人的 Zero-shot 能力——完全不做微调，仅靠构造输入提示（Prompt）就能直接做下游任务**：
1. **Reading Comprehension（阅读理解 / QA）**：
   - 输入格式：$d_1, d_2, \dots, d_N, \text{"Q:"}, q_1, q_2, \dots, q_M, \text{"A:"}$
   - 模型看到 `"A:"` 后，自动续写出问题答案。
2. **Summarization（文本摘要）**：
   - 输入格式：$d_1, d_2, \dots, d_N, \text{"TL;DR:"}$（互联网常用缩写 *Too Long; Didn't Read*）
   - 模型自动续写出前文的摘要。
3. **Translation（机器翻译，本质上已具备 In-Context Few-shot 雏形）**：
   - 输入格式：`English sentence 1 = French sentence 1`，`English sentence 2 = French sentence 2`，`English sentence 3 =`
   - 模型顺着等号格式自动续写出第 3 句的法文翻译。

- **真实效果评估（老师客观泼冷水）**：
  - **CoQA 阅读理解（非常惊艳）**：随着参数量从 `117M` $\rightarrow$ `345M` $\rightarrow$ `762M` $\rightarrow$ `1542M` 增长，F1 分数一路单调攀升（从约 26 升至约 **55**），最大版在**完全 Zero-shot（零标注训练）**的条件下竟然追平了专门有监督训练的 **DrQA**！原因在于 40GB 语料里自然包含大量 `"Q: ... A: ..."` 结构，模型自学了问答模式。
  - **Summarization 与 Translation（尚不成熟）**：老师明确指出，GPT-2 当时在摘要上的表现只跟随机抽取差不多，翻译也很差，“所以还好，它其实还没有那么神奇”。

![GPT-2 Zero-shot 三大任务 Prompt 范式与 CoQA 随参数量增长的 F1 曲线](slides/slide_27.webp)

### 7.4 GPT-2 注意力可视化：性别偏见与首 Token 汇聚（Attention Sink 雏形）
课堂引用了 Jesse Vig (2019) 的可视化分析论文（`https://arxiv.org/abs/1904.02679`）：
1. **指代消解中的性别偏见（Gender Bias）**：
   - 看 Layer 5 的注意力连线，给定句子 *The doctor asked the nurse a question.*：
     - 当下一句主语是 **`She`** 时，注意力强烈指向 **`nurse`**；
     - 当下一句主语是 **`He`** 时，注意力则指向 **`The doctor`**。
   - 模型从互联网文本中不知不觉继承了人类社会的职业性别刻板印象，可视化工具能帮助我们诊断这类偏见。
2. **奇特的“全部 Attend 到第一个 Token”现象（后来被称为 Attention Sink）**：
   - 观察左图 6 层 × 6 个 Head（Layer 0–5, Head 0–5）的注意力连线矩阵，会发现大量不同位置的 Token 在许多 Head 里都不约而同地死死 attend 到**句子的第 1 个 Token**。
   - **老师给出的深刻工程直觉**：第一个词本身并没有什么特别之处，唯一合理的解释是——**当某个位置在当前 Head 里“根本不需要做 Attention（找不到需要关注的对象）”时，因为 Softmax 权重之和必须恒为 $1$，模型被迫把多余的注意力质量全部倾倒在第 1 个词上当“垃圾桶”**。
   - **架构改进启示**：未来设计 Transformer 时，可以专门在序列里加入一个无意义的特殊 Token（老师戏称为“不知道要 attend 在哪里就 attend 到这里”的 Token），专门承接无效注意力。

![GPT-2 注意力可视化：性别偏见与多头注意力集中指向首 Token 现象](slides/slide_28.webp)

### 7.5 经典“安第斯山独角兽”写作与 OpenAI 的分阶段开源争议
GPT-2 最震撼的能力是**长文连贯创作**。OpenAI 给它输入了一段人类编造的开头（Prompt）：
> *In a shocking finding, scientist discovered a herd of unicorns living in a remote, previously unexplored valley, in the Andes Mountains. Even more surprising to the researchers was the fact that the unicorns spoke perfect English.*

GPT-2 随后极其流畅地编造了整篇细节满满的新闻报道：
> *The scientist named the population, after their distinctive horn, Ovid's Unicorn. These four-horned, silver-white unicorns were previously unknown to science... Dr. Jorge Pérez, an evolutionary biologist from the University of La Paz...*

当时 OpenAI 以“**模型威力过于强大、可能被恶意用来批量制造假新闻**”为由，拒绝开源最大的 1542M 完整版，仅公开了较小版本（如 345M 中等版，体量与 BERT-large 相当）。

![GPT-2 经典独角兽（Ovid's Unicorn）续写示例](slides/slide_29.webp)

### 7.6 课堂实时演示：Talk to Transformer（GPT-2 345M 中等版）
老师在课堂现场打开了由 Adam King 搭建的开源演示网站 **Talk to Transformer**（底层运行公开的 GPT-2 345M 版本），亲自做了 5 组实时测试：

1. **科普问答测试：`Q: What is machine learning? A:`**
   - 模型输出：*Machine learning refers to techniques aimed at detecting patterns in data where a person does not actually have any information needed to make those inferences... Examples of machine learning techniques are classification and signal-to-noise ratio (SNR) analysis...*
   - 老师点评：虽然中途莫名扯到信噪比（SNR），但整体行文已经相当像模像样。

![Talk to Transformer 课堂演示 1：What is machine learning 问答续写](slides/slide_30.webp)

2. **生造词胡诌测试：`Q: What is LOL learning? A:`**
   - 老师故意问训练数据里不存在的怪词“LOL learning”，模型煞有介事地一本正经胡说八道：*LOL is simply a name of the most popular meme on the Internet, based on the name of the site it originated from...*
   - 体现了生成式语言模型在面对未知概念时的“流利幻觉”特性。

![Talk to Transformer 课堂演示 2：生造词 What is LOL learning 问答续写](slides/slide_31.webp)

3. **剧本对话续写：John 向 Mary 告白发好人卡**
   - 输入：`John: Hello / Mary: Good morning / John: I love you. / Mary: You are a good guy. / John:`
   - 第 1 次生成直接接了 `Goodbye.`（太短）；老师点击重新生成，模型写出一整段狗血肥皂剧三角恋对白（*Mary: I'm really sorry / John: Mary, I'm sorry you love her so much...*）；随后老师删减提示词，模型甚至自己加戏引入了新角色 `Johnny`。

![Talk to Transformer 课堂演示 3：John 与 Mary 对话剧本自动续写](slides/slide_32.webp)

4. **Python 代码自动续写**
   - 输入 `import numpy as np` 与 `import tensorflow as tf`，模型不仅写出了 `# create an array of integers`、`for i in range(10):`、`np.array()` 等语法完整的 Python 代码，还会自己写注释。

![Talk to Transformer 课堂演示 4：Python numpy 与 tensorflow 代码续写](slides/slide_33.webp)

5. **C 语言代码自动续写**
   - 输入 `#include <stdio.h>` 与 `int main(`，模型精准补全了 `int argc, char* argv[])` 标准签名以及函数体内的 `while`、`if (argc < 1) return 0;` 等 C 语言逻辑！

![Talk to Transformer 课堂演示 5：C 语言代码续写](slides/slide_34.webp)

6. **结课梗图（Distracted Boyfriend）的双重含义**：
   - 表面含义：NLP 研究者们原本守着 BERT，见到神奇的 GPT-2 独角兽后纷纷移情别恋；
   - **老师点破的深层幽默**：**BERT 是你可以立刻下载来用的模型，而完整版 GPT-2 却是你“得不到”的模型**（因为当时 OpenAI 没有开源 1.5B 版本）。

![结课梗图：NLP 研究者从 BERT 转向未开源的 GPT-2 独角兽](slides/slide_35.webp)

---

## 8. ELMo、BERT、GPT 核心对比总表

| 维度 | **ELMo (2018)** | **BERT (2018)** | **GPT / GPT-2 (2018 / 2019)** |
| :--- | :--- | :--- | :--- |
| **底层架构** | 深层**双向 RNN (LSTM)**（前向与反向独立训练后拼接） | **Transformer Encoder**（全双向 Self-Attention） | **Transformer Decoder**（单向 Masked Self-Attention） |
| **参数规模** | 94M | BERT-large: 340M | GPT-2 (Full): 1542M (1.5B) |
| **预训练任务** | 双向自回归语言模型（前向预测下词 + 反向预测上词） | **Masked LM (15% 遮盖)** + **Next Sentence Prediction** | **单向自回归语言模型**（仅根据前文预测下一词） |
| **上下文视野** | 浅层拼接双向上下文（每层内部仍单向） | **真正深层双向**（每层都能同时看到左右两侧） | **严格单向**（只能看到左侧历史与自身） |
| **下游任务用法** | **特征提取（Feature Extraction）**：各层加权求和 $\sum \alpha_j \mathbf{h}_j$ 喂给下游模型 | **端到端微调（Fine-tuning）**：加极简线性头/两向量联合微调（Case 1–4） | GPT-1 微调；**GPT-2 主打 Zero-shot Prompting**（无微调直接续写） |
| **擅长场景** | 通用上下文特征增强（适配各类原有 NLP 网络） | **自然语言理解（NLU）**：分类、序列标注、NLI、抽取式 QA | **自然语言生成（NLG）**：长文续写、对话、代码生成、零样本推理 |

---

## 9. 核心直觉与工程经验

1. **从 Word Type 到 Word Token 是 NLP 表征的范式跃迁**：传统 Word Embedding 假定“一词一向量”，从根源上无法处理多义词与细微语境差异；Contextualized Word Embedding 让每个具体出现的 Token 动态生成向量，彻底消除了人工穷举词典义项的死胡同。
2. **中文预训练的 Tokenizer 选型铁律**：切忌照搬英文按“词”切分的直觉去建中文词级词表——中文词汇无穷无尽会导致输入层 One-hot/Embedding 矩阵爆炸；**用中文“字（Character）”作为基本输入单元（常用字仅 ~4000 个）**在工程上简洁得多，而若想弥补单字遮盖过易猜测的缺陷，可在预训练阶段采用 **ERNIE / Whole Word Masking（整词/实体级 Mask）**。
3. **预训练分类头要“故意做弱”**：BERT 在 MLM 预训练时特意只用最弱的 **Linear Multi-class Classifier**，这是表示学习（Representation Learning）的经典工程原则——**下游探测头越简单，越能逼迫主干编码器学出线性可分、信息完备的高质量特征**。
4. **不要盲目只取最后一层特征**：ELMo 的下游权重热力图与 BERT 的 24 层探测实验共同证明——**不同任务依赖网络的不同深度**（词法/句法任务偏爱中浅层，指代消解/语义推理偏爱深层）。在把预训练模型当特征提取器或做轻量适配时，**对多层隐状态做可学习的加权融合**往往显著优于只取顶层输出。
5. **用极简任务头释放预训练红利**：BERT 在 SQuAD 上仅凭**从头训练 2 个向量（$\mathbf{v}_{\text{start}}, \mathbf{v}_{\text{end}}$）+ 微调主干**就击败了过去极其复杂的手工 QA 网络架构，说明在大规模预训练时代，**与其堆叠复杂的任务专属网络，不如把任务规约为简洁的统一接口（分类、标注、指针起止点）并端到端微调**。
6. **Self-Attention 的「天涯若比邻」与 Attention Sink 洞察**：
   - 正因为 Self-Attention 没有 RNN 的序列距离衰减，`[CLS]` 放句首就能平等聚合全句信息；
   - 而在因果注意力中，Softmax 归一化约束会迫使模型把“不需要关注任何词”的多余注意力集中倾倒在首 Token 上（课堂 2019 年即敏锐指出了后来大模型界著名的 **Attention Sink** 现象，并预言了专设“无意义汇聚 Token”的架构思路）。
7. **规模效应（Scaling）与幻觉并存**：GPT-2 在 CoQA 上随参数量（117M $\rightarrow$ 1542M）单调跃升并涌现 Zero-shot 能力，印证了大力出奇迹的 Scaling 趋势；但课堂演示 `What is LOL learning?` 也直观暴露了自回归生成模型面对未知知识时会一本正经编造事实（幻觉）的固有风险。

---

## 10. 公式与数字核对 / 口播勘误

1. **BERT 层数口播勘误（重要）**：
   - 老师在 **25:25** 和 **33:25** 两次口播提到“小的 BERT 有 24 层，大的 BERT 有 48 层”。
   - **实际准确数值（Devlin et al., 2018 原论文）**：**BERT-base 为 12 层**（Hidden Size 768，12 Heads，110M 参数），**BERT-large 为 24 层**（Hidden Size 1024，16 Heads，340M 参数）。老师在 44:45 讲解 `What does BERT learn?` 时引用的 24 层正是 BERT-large 的准确层数。
2. **Tenney et al. (2019) 探测图表中两个指标的区分**：
   - 课堂 **47:10** 截图（`slide_23.jpg`）的柱状图同时标出了两个数值：浅紫色为 **Expected Layer（期望层，衡量特征首次涌现的平均位置）**，深蓝色为 **Center-of-Gravity（权重重心层，衡量最终线性加权分布的重心）**。老师口播提到 POS 最需要第 11–13 层、Coref 最需要第 17–19 层，对应的是右侧深蓝色分布峰值的重心区域（POS 重心 11.68，Coref 重心 15.80 且峰值在 17–19 层）。
3. **GPT-2 演示版本参数量核对**：
   - 课堂 **49:55** 提到的 **1542M（1.5B）** 是 OpenAI 论文中的最大完整版 GPT-2；
   - 课堂 **60:21** 实时演示网站 *Talk to Transformer* 运行的是 OpenAI 当时于 2019 年 5 月 3 日公开的 **Medium 版（345M 参数）**，因此老师说它“大小大概跟 BERT（340M）差不多”。
4. **SQuAD 2.0 榜首数据核对**：
   - 课堂 `slide_21.jpg` 中，人类基准为 EM 86.831 / F1 89.452，第 1 名 `BERT + DAE + AoA (ensemble)` 为 EM 87.147 / F1 89.474。
5. **公式规范核对**：
   - ELMo 多层加权示意：$\mathbf{e}_k^{\text{ELMo}} = \alpha_1 \mathbf{h}_{k,1} + \alpha_2 \mathbf{h}_{k,2}$（原论文含输入层 $\mathbf{h}_{k,0}$ 与任务缩放系数 $\gamma^{\text{task}}$）。
   - BERT Case 4 抽取式问答起止概率：
     $$P_{\text{start}}(i) = \frac{\exp(\mathbf{v}_{\text{start}}^\top \mathbf{h}_{d_i})}{\sum_{j=1}^{N} \exp(\mathbf{v}_{\text{start}}^\top \mathbf{h}_{d_j})},\quad P_{\text{end}}(i) = \frac{\exp(\mathbf{v}_{\text{end}}^\top \mathbf{h}_{d_i})}{\sum_{j=1}^{N} \exp(\mathbf{v}_{\text{end}}^\top \mathbf{h}_{d_j})}$$
