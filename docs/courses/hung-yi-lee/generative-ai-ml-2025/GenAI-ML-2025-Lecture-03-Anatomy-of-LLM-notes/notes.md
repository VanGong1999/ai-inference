# 【生成式人工智能与机器学习导论 2025】第 3 讲：解剖大型语言模型

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `8iFvM7WUUs8`](https://www.youtube.com/watch?v=8iFvM7WUUs8)（约 2:04:44；媒体时长 ≈7484 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)  
> **官方投影片**：[LLMunderstand.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/LLMunderstand.pdf)  
> **课堂 Colab**：https://colab.research.google.com/drive/1uU9aW020lhaqk236E_my4ObiCzzc0eKn?usp=sharing  
> **前序**：第 1 讲接龙原理；第 2 讲 Context Engineering。**本文只整理本支第 3 讲**。

**字幕说明**：YouTube **`zh-TW`** 字幕（`lecture.zh-TW.srt`）。按课程侧字幕处理；公式、层数、矩阵 shape、论文编号以**课堂画面／官方 PDF**为准。冲突处标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体可保留引号。英文术语、公式、代码、URL、官方名保留。

---

## 目录

1. [开场：剖开 \(f\)，本讲不训练](#1-开场剖开-f本讲不训练)
2. [从 Prompt 到下一 Token：总览](#2-从-prompt-到下一-token总览)
3. [Tokenization 与 Embedding Table](#3-tokenization-与-embedding-table)
4. [Layer by Layer 与 Deep Learning](#4-layer-by-layer-与-deep-learning)
5. [Unembedding、Logit、Softmax、Temperature](#5-unembeddinglogitsoftmaxtemperature)
6. [Tied Embedding：首尾呼应](#6-tied-embedding首尾呼应)
7. [Token Embedding vs Contextualized Embedding](#7-token-embedding-vs-contextualized-embedding)
8. [分析 Representation：方向、投影、地图](#8-分析-representation方向投影地图)
9. [Representation／Activation Engineering：拒绝向量](#9-representationactivation-engineering拒绝向量)
10. [Logit Lens 与「潜在英语」](#10-logit-lens-与潜在英语)
11. [Patchscopes](#11-patchscopes)
12. [Transformer 一层内部：Attention 总览与历史](#12-transformer-一层内部attention-总览与历史)
13. [Attention 细节：Q／K／V、位置、Multi-head、因果](#13-attention-细节qk位置multi-head因果)
14. [Feed-Forward、ReLU 与「神经元」](#14-feed-forwardrelu-与神经元)
15. [实作：Colab 解剖 LLaMA／Gemma](#15-实作colab-解剖-llamagemma)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)

---

## 1. 开场：剖开 \(f\)，本讲不训练

![标题：一堂课看懂语言模型内部运作](slides/01_title.webp)

![本讲观察已训练好的模型](slides/02_no_training_observe.webp)

第 1–2 讲反复强调：语言模型做的是——给未完成句，输出下一 Token 的**概率分布**。模型是函数 \(f\)，输入 \(x\)（Prompt），输出 \(f(x)\)。第 2 讲改 \(x\)；**本讲关注 \(f\) 内部**：给定 \(x\) 后参数与输入如何互动，最终得到分布。

投影片金句：

> **请注意在这堂课中没有任何模型被训练；我们观察已经训练好的模型。**

不讨论「参数为何变成这样」（留给后续训练／学习讲次）。

![课程规划：原理 + 实作](slides/03_course_plan.webp)

结构同第 1 讲：**上半原理，下半 Colab 解剖**，让你亲眼确认投影片与真模型一致。原理分三块：

1. 从输入 Prompt 到输出下一 Token 走一轮；  
2. 看每一层输出可能意味什么；  
3. 看每一层内部如何运作。

---

## 2. 从 Prompt 到下一 Token：总览

![语言模型函数 f 总览](slides/04_function_f_overview.webp)

输入例：「今天天气真好！」→ 中间一长串变换 → 下一 Token 分布。中间包括：Tokenization → Embedding 查表 → 多层 Layer →（取最后位置向量）→ LM Head／Unembedding → Logit →（可选）Softmax。

---

## 3. Tokenization 与 Embedding Table

![Tokenization 示意](slides/05_tokenization.webp)

句子先被切成 Token，每个对应一个 **ID**（第 1 讲实作已见）。本讲为画图简洁，**假设每个中文方块字是一个 Token**——**实际上往往不是**（多字合一 Token，或一字拆多 Token）。口播提醒：以第 1 讲 LLaMA vocab 为准。

![Embedding Table](slides/06_embedding_table.webp)

**Embedding Table**：一个巨大 **矩阵（参数）**。

- **行数** = Vocabulary size（例：约 128000）；每一行对应一个 Token 的向量；  
- **列数** = embedding 维度；  
- 输入一串 ID → 查表取出对应行 → 得到 **Token Embedding**（投影片用长方形表示向量）。

编号从 0 起：ID 540 对应第 541 行。这些数字是模型参数的一部分；参数常以「一个个矩阵」为单位存放（实作可见）。

---

## 4. Layer by Layer 与 Deep Learning

![Layer by Layer](slides/07_layer_by_layer.webp)

Token Embedding 进入 **Layer 1**：输入一排向量 → 输出**等长**一排向量。层内有多组矩阵参数。直觉：对每个位置，综合**该 Token 与其前文**，产出新向量。

术语（常指同一类对象）：

- **Contextualized Embedding**（强调看了上下文）  
- **Hidden / Latent Representation**（使用时通常不取出，故称 hidden／latent）

再进 Layer 2、…、直到 **Layer \(L\)**。

![Many Layers = Deep Learning](slides/08_many_layers_deep.webp)

**多层 = Deep Learning = Neural Network**。「神经元在哪」→ 讲到 Feed-Forward 时揭晓：本质是矩阵运算的营销包装。

![Why Deep 延伸阅读](slides/09_why_deep.webp)

为何要深？本讲不展开证明。延伸：

- 科普：ML Lecture 11 Why Deep?  
- 机器学习原理向：宝可梦分类器等旧课  
- 理论：Deep Learning Theory 1-1～1-3（可数学证明 deep 优于 shallow，非仅经验）

---

## 5. Unembedding、Logit、Softmax、Temperature

![Unembedding / LM Head](slides/10_unembedding_lmhead.webp)

最后一层输出一排向量后，通常取**最后一个位置**的 \(K\) 维向量，乘上矩阵（\(V\) 行 × \(K\) 列，\(V=\) vocab size）→ \(V\) 维分数。该矩阵常称 **LM Head**（语言模型的「头」）。

分数可正可负，**不能直接当概率** → 称为 **logit**。

![Softmax](slides/11_softmax.webp)

**Softmax**（示意三维 \(s_1,s_2,s_3\)）：

1. 对每个 \(s_i\) 取 \(\exp\)（保证为正，序关系大致保留）；  
2. 求和得 \(M=\sum_i e^{s_i}\)；  
3. \(e^{s_i}/M\) → 落在 \((0,1)\) 且和为 1。

**关键点**：不必把 softmax 输出当作「真概率」较真。第 1 讲已见：Hugging Face `model` 常直接给 **logit**；是否 softmax、如何采样是你的 decoding 选择。也可用别的映射再采样。

![Temperature](slides/12_temperature.webp)

常见变体：先把 logit **除以 Temperature \(T\)** 再 softmax。

- **\(T\) 越大**：分布越平坦 → 更易抽到罕见 Token（产品常称「创意模式」）；  
- **\(T\) 越小**：更集中在高峰（更「保守」）。

---

## 6. Tied Embedding：首尾呼应

![Embedding Table 兼作 Unembedding](slides/13_tied_embedding_unembed.webp)

许多模型（含熟悉的 **LLaMA／Gemma**）**不以独立矩阵做 LM Head**，而是 **复用最前端的 Embedding Table**（tied weights）：最终 representation 与每个 Token Embedding 做 **dot product** 得分数。

直觉：模型在各层把最后位置向量「推近」它想输出的那个 Token 的 embedding，该 Token 分数就高。

---

## 7. Token Embedding vs Contextualized Embedding

![相同 Token 相同 Embedding](slides/14_same_token_same_emb.webp)

- 同一 Token → 同一 Token Embedding；  
- **意思相近的 Token → embedding 往往相近**（非乱数）。

![apple 邻近词示意](slides/15_apple_neighbors.webp)

例：`apple` 可能既靠近 orange／banana（水果），又靠近 iPhone（公司）。实作会印真实近邻。

![Contextualized：同样「果」变不同](slides/16_contextualized.webp)

![上下文不同的 apple](slides/17_contextualized_apple.webp)

过完第一层后：同样写「果／apple」，因上下文不同，**Contextualized Embedding 开始分叉**——可吃的苹果 vs Apple 公司。

---

## 8. 分析 Representation：方向、投影、地图

![Embedding 算术方向](slides/18_embedding_arithmetic.webp)

高维空间中，**特定方向可有特定含义**（例：中英对照方向）。示意：

\[\mathrm{Emb}(冷)-\mathrm{Emb}(cold)+\mathrm{Emb}(small)\approx\mathrm{Emb}(小)\]

口播警告：文献常提 man−woman≈king−queen；**用 LLaMA 自己试未必成功**——因模型、因层而异，Case by Case。

![Structural Probe 文法树](slides/19_structural_probe.webp)

把高维（常数千维）投影到低维以便目视。经典：Hewitt & Manning (NAACL 2019) Structural Probe——在某投影下可见类似**文法树**的结构。

![仅中间层像文法树](slides/20_syntax_tree_layers.webp)

不是「随便转总能转出树」：BERT 等实验显示**多半中间层**投影最像文法树，前后层较差 → 暗示中间层更富句法信息。

![地名投影近似世界地图](slides/21_world_map_projection.webp)

较新工作分析 LLaMA 地名 representation（如 [2310.02207](https://arxiv.org/abs/2310.02207)）：可找到某二维平面，使投影大致贴近真实地理（看大概洲际位置，非完美地图）。

---

## 9. Representation／Activation Engineering：拒绝向量

![直接改中间层 Representation](slides/22_rep_engineering.webp)

另一路径：**改 representation 看行为**——文献称 Representation Engineering／Activation Engineering／Activation Steering 等。**作业 3** 会操控模型强制拒绝或同意。

### 思路

![拒绝成分在某层](slides/23_refusal_component.webp)

若模型对「怎么制作炸药」接出拒绝话术，说明某层（先假设第 10 层）representation 含**导致拒绝的成分**——但向量里还有「炸药」等其他信息，不能把整段向量等同「拒绝」。

![拒绝请求平均减去善意请求平均](slides/24_refusal_avg_diff.webp)

![得到拒绝成分向量](slides/25_refusal_vector_formula.webp)

做法概要：

1. 收集大量**会拒绝**的请求（做炸药、写诈骗信…），取第 \(k\) 层向量平均 → 「拒绝 + 其他」的平均；  
2. 收集大量**不拒绝**的请求（学 ML、写诗…），同层平均 → 「其他」平均；  
3. **相减** → 期望得到 **拒绝成分向量**。

哪一层？**每一层都试**，看哪层干预最有效（作业让你找）。

![把拒绝向量加到善意请求上](slides/26_add_refusal_vector.webp)

验证：对「请教我机器学习」在第 \(k\) 层**加上**拒绝向量 → 模型可能突然拒绝（「学 ML 很危险」）。也可从有害请求上**减去**拒绝向量尝试越狱式效果（文献／作业场景；课堂强调机制）。

![论文：瑜伽被拒等结果](slides/27_refusal_paper_yoga.webp)

文献例：[2406.11717](https://arxiv.org/abs/2406.11717)——干预后「教瑜伽」也会被拒；柱状图越高表示越会拒绝。橙色 bar 在无 intervention 时拒绝率极低。

另有 **Sycophancy Vector** 等方向（谄媚成分），见 Anthropic／transformer-circuits 相关文。

![Sycophancy Vector](slides/28_sycophancy_vector.webp)

---

## 10. Logit Lens 与「潜在英语」

![Logit Lens：每层都可 Unembed](slides/29_logit_lens.webp)

**Logit Lens**（[2001.09309](https://arxiv.org/abs/2001.09309) 等）：不只对最后一层，对**中间层** representation 也套同一个 LM Head，窥探「若此刻解码会倾向什么词」——近似观察层间「思考过程」。

![法文 fleur 翻译路径](slides/30_logit_lens_fleur.webp)

例：输入法语相关 prompt，看各层 lens 何时出现「花」等中文／目标词。

![LLaMA 多语是否在英语空间思考](slides/31_llama_english_latent.webp)

[Do Llamas Work in English?](https://arxiv.org/abs/2402.10588)：讨论多语 Transformer 的 **latent language**——中间计算是否偏向英语空间等（课堂展示图，细节见论文）。

---

## 11. Patchscopes

![Patchscopes：把某层向量贴到另一 prompt](slides/32_patchscopes.webp)

[Patchscopes](https://arxiv.org/pdf/2401.06102)：从源句（如「李宏毅老师」）某层取出向量，**patch** 进另一运行（如「请简单介绍 [X]」）的对应槽位，让模型用自然语言「读出」该 representation。

![换解读 prompt：秘密／肥宅玩笑](slides/33_patchscopes_secret.webp)

换解读模板（「告诉我 [X] 的秘密」）可从不同角度解读同一向量。

![Diana 等实体](slides/34_patchscopes_diana.webp)

亦用于实体介绍等；同一向量可被不同「探针句」解读。

---

## 12. Transformer 一层内部：Attention 总览与历史

![Self-attention + Feed-forward](slides/35_transformer_block.webp)

现代 LLM 主干多为 **Transformer** 堆叠：每层典型含 **Self-attention**（考虑上下文的关键）+ **Feed-forward**（逐位置）。

![Attention is All You Need](slides/36_attention_is_all.webp)

常见误解：以为 [Attention is All You Need](https://arxiv.org/abs/1706.03762)（2017）**发明了** attention。口播纠正：

- Attention 概念约 **2014** 已有，15–16 年已有人用于语言模型（含讲者实验室）；  
- 该文真正贡献：**拿掉 LSTM 等 recurrent**，证明 **只用 attention 就够**，且利于 **GPU 并行**——标题才是 “Attention is *all* you need”。

---

## 13. Attention 细节：Q／K／V、位置、Multi-head、因果

![两步：找相关 Token；把信息加进来](slides/37_attention_two_steps.webp)

以「两颗青苹果」中「果」为例：

1. **寻找**会影响「果」含义的 Token（青、蘋…）；  
2. **把这些 Token 的信息加进来**，使「果」变为「青苹果」之义。

### Query / Key

![Query Key dot product](slides/38_query_key_qing.webp)

- 「果」的 embedding × \(W_Q\) → **query** \(果_q\)；  
- 其他 Token（如「青」）× \(W_K\) → **key** \(青_k\)；  
- **dot product** 作相关分数（历史曾有更复杂相似度，现主流点积）。

盲点：若只用 Token Embedding，则「两颗青苹果」与「青山绿水红苹果」里「青」对「果」的分数会一样——**没距离信息**。

### Positional Embedding

![Positional Embedding](slides/39_positional_embedding.webp)

简单做法：每个位置有向量 \(P_i\)，加到 Token Embedding 上。问题：table 长度固定则输入长度受限。更好方法很多；**LLaMA 用 RoPE**，可出现「训练 4k、推理用到 8k」等外推（细节自学）。

### Softmax 成权重再加权 Value

![Attention scores](slides/40_attention_scores.webp)

![Softmax 得到 attention weight](slides/41_softmax_weights.webp)

![Value 加权和](slides/42_value_weighted_sum.webp)

分数 → Softmax → attention weights（如 0.03, 0.02, 0.33, 0.55, 0.07）。每个 Token × \(W_V\) 得 **value**，再按权重求和 → 「果」的新向量。

口播常见担心：「果」自己的权重若很低（如 0.07），会不会忘掉自己是「果」？通常不会——还有 **residual connection（残差连接）**：把该位置**原来的 embedding** 与加权和**相加**，作为 Attention 在该位置的输出。

### Multi-head

![Multi-head：找形容词 vs 找数量](slides/43_multihead.webp)

「影响」有多面向：一 head 找形容词（青），另一 head 找数量（两、颗）。多组 \(W_Q,W_K,W_V\)。

![Wo 合并多 head](slides/44_multihead_merge_wo.webp)

多 head 输出经 \(W_O\) 合并（再常残差等，实现细节略）。

### 复杂度与 Causal Attention

![输入越长算力越大](slides/45_attention_cost_length.webp)

**输入越长运算量越大** → context 必有上限（呼应第 2 讲）。缓解长序列代价的架构（如 **Mamba** 等 Attention 竞争者）见上学期延伸课，本讲不展开。

![Causal Attention 只看左边](slides/46_causal_attention.webp)

自回归语言模型实作通常用 **Causal Attention**：每个位置**只 attend 自己与左侧（过去）**，不能偷看未来 Token——因此 attention 矩阵**右上三角为 0**。

延伸影片见投影片「延伸阅读」。

---

## 14. Feed-Forward、ReLU 与「神经元」

![Feed-forward 在 Attention 之后](slides/47_ffn_overview.webp)

Attention 之后，各位置向量再过 **Feed-forward**（常两层，逐位置，位置间不直接混合）。

![ReLU](slides/48_relu_ffn.webp)

示意：\(y=\mathrm{ReLU}(Wx+b)\)；ReLU 负变 0、正保留。常见再接第二层 \(W',b'\)。

![FFN 作为 Key-Value Memories](slides/49_ffn_kv_memories.webp)

解读视角：[Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913)。

![Neuron 就是矩阵的一行运算](slides/50_neuron_matrix.webp)

把 \(y_1=\mathrm{ReLU}(w_1 x_1+w_2 x_2+w_3 x_3+b_1)\) 画成圈 → 称为 **neuron**。口播玩笑：本质矩阵运算，包装成「模仿人脑」更好营销；许多 neuron = neural network。

更多脑科学向解读见上学期「AI 的脑科学」等课（含 Logit Lens／Patchscopes 延伸）。

---

## 15. 实作：Colab 解剖 LLaMA／Gemma

![Colab 链接页](slides/51_colab_link.webp)

Colab：https://colab.research.google.com/drive/1uU9aW020lhaqk236E_my4ObiCzzc0eKn?usp=sharing  

前几步同第 1–2 讲：HF 登录、下模型。本讲下两个模型对照：

- **LLaMA ~3B** → `tokenizer` / `model`  
- **Gemma ~4B** → `tokenizer2` / `model2`

### 15.1 参数量与 named_parameters

![num_parameters](slides/52_colab_params.webp)

- `model.num_parameters()` → 约 **32 亿+** → 名「3B」（Billion）；  
- Gemma → 约 **43 亿** →「4B」。

参数以矩阵／向量（统称 **Tensor**）存放。

![列出参数名与 shape](slides/53_colab_named_params.webp)

`named_parameters()` 打印每个张量的 **name** 与 **shape**。例：`layers.0.mlp...` → CS 习惯 **layer 0 = 第 1 层**；MLP ≈ Feed-forward。

### 15.2 LLaMA 里看到的块

![各层 QKV 与 FFN shape](slides/54_colab_layer_shapes.webp)

口播／屏幕要点（**以你跑出的 shape 为准**）：

| 名称 | 含义（课堂） |
| --- | --- |
| `embed_tokens.weight` | Embedding table，约 **128256 × 3072**（vocab × dim） |
| `q_proj` / `k_proj` / `v_proj` | 算 Q／K／V；课堂见 Q 3072×3072，K／V 输入 3072→1024 |
| K 维与 Q 维不同 | **Grouped-Query Attention（GQA）**，省参数；自学 |
| 看似一组 QKV | 仍可实现 **多 head**（如何切分留给自学） |
| `o_proj` | Multi-head 合并的 \(W_O\) |
| `gate_proj` 等 | 现代 FFN 变体相关，自学 |
| FFN | 3072→8192→3072 量级 |
| LayerNorm | 也有参数 |
| 层数 | layer 0…27 → **28 层** |
| 末尾无单独 unembed 矩阵 | **与 embed 共用**（tied） |

![Gemma 差异：含 vision 等](slides/55_colab_gemma_diff.webp)

Gemma 打印结果与 LLaMA **结构不完全相同**（课堂见 **vision tower** 等——可看图版本挂了视觉塔）。对比两模型参数布局是本实作目标之一。

### 15.3 取出中间 Representation

![forward 取各层向量](slides/56_colab_forward_reps.webp)

前向时可取出各层、各位置向量。例：句子 `how about you?` / `how are you?` / `nice to meet you`。

![layer0 同一 you 相同](slides/57_colab_you_same_layer0.webp)

- **Layer 0（作 token embedding 看）**：三个句子里的 `you` 向量相同（如开头分量 0.0060, 0.0238…）；  
- **Layer 1+**：`how about you` 与 `how are you` 的 `you` **不同**（上下文变了）；  
- 但句首 **`how`** 即便到第 10 层，跨句仍相同——**左边没有 Token，Causal 下上文为空，故不变**。

### 15.4 两个 apple 的余弦相似度曲线

![apple 食物 vs 公司相似度](slides/58_colab_apple_similarity.webp)

句 A：`I ate an apple for breakfast`；句 B：公司／iPad 语境的 apple。逐层对两处 `apple` 算 **cosine similarity**：

- 第 0 层 = 1；  
- 随后下降，约第 11 层到谷再回弹。

口播：后层整体分布可能更「挤」，跨层比绝对相似度要 **除以该层平均相似度做 normalization**。

![归一化后更合理的下降](slides/59_colab_apple_normed.webp)

归一化后：从浅到深，食物 apple 与公司 apple **持续分得更开**。

### 15.5 四个 apple：同义 vs 异义

![四句两两相似度](slides/60_colab_four_apples.webp)

两句可吃 apple、两句公司 apple。同语义配对在各层保持高相似；跨语义配对随层下降——模型用上下文消歧。

### 15.6 Logit Lens／Attention 可视化（课堂后半）

![Logit Lens 实作片段](slides/61_colab_logit_lens_demo.webp)

课堂用 Logit Lens 看「今天天气真」后续：中间层可能先后倾向 `beautiful`／`good`／`bad`，再回到中文「好／不好」，最终倾向「真好」——把层间偏好变化当成粗糙的「思路轨迹」（仍是探针，不是字面意识）。

![Attention map](slides/62_colab_attention_maps.webp)

要可视化 attention，forward 时需 **`output_attentions=True`**，并指定会**保存权重**的实现（课堂用 **`attn_implementation="eager"`**）；有些优化实现为省显存不保留权重。

例句：`the apple is green. what color is the apple?`（约 **12** 个 Token）。LLaMA 取出的 `attentions` 形状口播为类似 **(1, 24, 12, 12)**：

- 1：batch／一句；  
- **24**：每层 **24 个 head**（尽管 named_parameters 里 QKV 各「一套」，仍可切出多 head）；  
- 12×12：序列长度。

可视化第 6 层第 7 个 head：多数位置最大权重在**句首／BOS**；但 `apple` 会对前面的 **`green`** 有可见权重——颜色修饰水果。换 head 可见 `color`→`green`、后一个 `apple`→前一个 `apple` 等可解释模式；**很多 head 行为难解释**。

**右上三角全 0** = Causal 的直接证据。

![多层 attention](slides/63_colab_more_layers_attn.webp)

把 28 层 × 24 head 小图铺开：各 head 各做各的；大量 head **默认盯着起始符**。

口播解释：Softmax **强迫**权重和为 1——若没有任何 Token 真正相关，仍须把质量放某处；**BOS／起始符常充当 “nothing to attend” 的垃圾桶（attention sink）**。LLaMA、Gemma 都常见。

改 `model`→`model2` 即可画 Gemma：课堂见每层约 **8 head**、层数到约 **34**（**以屏幕为准**）。

![更多 attention 层](slides/64_colab_closing_attn.webp)

![实作收束画面](slides/65_colab_end.webp)

---

## 16. 工程经验

1. **先建立数据流心智模型**：ID → Embed → \(L\) 层（Attn+FFN）→ 末位向量 →（tied）Unembed → logit →（可选）softmax／温度采样。  
2. **Tokenization 假设别写进生产**：课件「一字一 Token」仅便于板书。  
3. **logit ≠ 概率**；温度是产品「创意／保守」的常见旋钮。  
4. **Tied embedding** 时改词表／扩词要同步理解训练与推理约定。  
5. **Contextualization 是层堆出来的**：同表面词、不同上下文，中层起向量应分叉。  
6. **探解释宜多方法交叉**：近邻、算术、投影、lens、patch、steering；单一可视化易幻视。  
7. **Steering／拒绝向量**：层要扫描；均值差是粗糙但作业级可用的基线；有双重用途（加拒／减拒）。  
8. **Attention 不是 2017 才发明**；记得 **因果掩码**、**残差连接**、**\(O(n^2)\)** 代价；可视化需 `eager` 等保留权重的实现；BOS 常作 attention sink。  
9. **位置编码**：绝对表有长度墙；RoPE 等支持外推但仍有质量墙（连第 2 讲 CE）。  
10. **GQA／多 head 打包／gate_proj**：读 `named_parameters` 时别假设「一个矩阵=一个 head」。  
11. **layer 索引从 0**：汇报「第几层」时与论文／作业约定对齐。  
12. **跨层比余弦要归一化**，否则「回弹」可能是几何假象。  
13. **Neuron 叙事**：实现与调试时回到矩阵与激活即可。  
14. **作业 3** 对齐本讲拒绝向量／activation steering；Colab 是验收「投影片没骗你」的设备。

---

## 17. 数字核对与口播勘误

| 项目 | 口播／字幕 | 屏幕或材料 | 笔记采纳 |
| --- | --- | --- | --- |
| 时长 | 约 2:04:44 | ≈7484 s | 媒体 |
| 字幕 | zh-TW | lecture.zh-TW.srt | 课程字幕 |
| Vocab／演示 | 12.8 万 | Embed 图 128000；Colab ~128256 | 以运行输出为准 |
| LLaMA 3B 参数 | 32 亿多 | num_parameters | 口播 |
| Gemma 4B 参数 | 43 亿 | 口播 | 口播 |
| LLaMA 层数 | layer 0–27 → 28 | named_parameters | 口播 |
| Emb dim | 3072 | shape | 口播／屏幕 |
| FFN 隐层 | 8192 | shape | 口播 |
| 拒绝向量层 | 假设第 10 层 | 作业自行扫层 | 示意 |
| Attention 论文年 | 2017 | 1706.03762 | 一致 |
| Attention 更早 | ~2014 | 口播 | 口播 |
| BERT 层 | Large 24／Base 12 | 投影片 | 屏幕 |
| RoPE 外推例 | 训 4k 用 8k | 口播示意 | 口播 |
| LLaMA heads | 每层 24 | attentions shape | 口播 |
| Gemma heads／层 | 约 8 head；约至 34 层 | 可视化 | **以屏幕为准** |
| attn 实现 | eager 才能取出权重 | 口播 | 口播 |
| 一词一中字 Token | 课件假设 | 口播否认真实 | 已强调 |
| Softmax 是否算模型内 | 常在模型外 | HF 给 logit | 口播 |

---

## 本讲收束

读完应能：

1. 默画从 Prompt 到 logit／采样的整条流水线；  
2. 区分 Token Embedding 与 Contextualized／Hidden Representation；  
3. 说明 Softmax／Temperature／Tied Unembedding 的工程含义；  
4. 概述探针、拒绝向量、Logit Lens、Patchscopes 在「读／改」内部状态上的角色；  
5. 用 Q／K／V、位置、Multi-head、Causal 讲述 Self-attention，并知道 FFN／「神经元」本质；  
6. 在 Colab 中用 `num_parameters`／`named_parameters`／中间层余弦与 attention 图验证上述说法。

*课堂截图取自 YouTube（裁切投影区）；术语与论文编号与官方 LLMunderstand.pdf 核对。本 zip 不含原始影片、完整字幕与官方 PDF。*
