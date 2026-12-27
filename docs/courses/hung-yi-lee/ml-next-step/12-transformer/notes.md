# 李宏毅 ML Next Step 专题 12：Transformer 完整学习笔记

> **视频信息**：播放列表第 60 集｜[Transformer (YouTube)](https://www.youtube.com/watch?v=ugWDIIOHtPA)｜时长 49:32｜主讲：李宏毅（台湾大学）
> **核心主旨**：全面解析 Transformer 架构的动机、**Self-Attention** 的逐向量与矩阵运算推导、**Multi-head Self-Attention**、**Positional Encoding** 的数学等价性、**Encoder-Decoder 完整结构（含 Masked Self-Attention 与 Layer Normalization）**、注意力可视化，以及 WikiSum、Universal Transformer、Self-Attention GAN 等延伸应用。

---

## 目录

1. [开场引入：Transformer 与 BERT 的关系](#1-开场引入transformer-与-bert-的关系)
2. [序列建模动机：从 RNN 的并行瓶颈到 CNN，再到 Self-Attention](#2-序列建模动机从-rnn-的并行瓶颈到-cnn再到-self-attention)
3. [Self-Attention 核心机制：Query、Key、Value 逐向量推导](#3-self-attention-核心机制querykeyvalue-逐向量推导)
4. [Self-Attention 的矩阵运算推导与 GPU 并行加速](#4-self-attention-的矩阵运算推导与-gpu-并行加速)
5. [Multi-head Self-Attention（多头自注意力）](#5-multi-head-self-attention多头自注意力)
6. [Positional Encoding（位置编码）与向量加法等价性证明](#6-positional-encoding位置编码与向量加法等价性证明)
7. [Transformer 完整 Seq2Seq 架构：Encoder 与 Decoder 拆解](#7-transformer-完整-seq2seq-架构encoder-与-decoder-拆解)
8. [Attention 可视化：语义指代与多头分工实证](#8-attention-可视化语义指代与多头分工实证)
9. [典型应用与延伸架构：WikiSum、Universal Transformer、Self-Attention GAN](#9-典型应用与延伸架构wikisumuniversal-transformerself-attention-gan)
10. [核心直觉与工程经验](#10-核心直觉与工程经验)
11. [公式与数字核对 / 口播勘误](#11-公式与数字核对--口播勘误)

---

## 1. 开场引入：Transformer 与 BERT 的关系

**Transformer** 英文原意是「变形金刚」。在深度学习与 NLP 领域，它有一个极其著名的应用叫做 **BERT**——老师在封面上把它画成《进击的巨人》里从城墙后面探头俯视的超大型巨人（芝麻街角色 Bert），象征它在 NLP 领域的统治级影响力。

![Transformer 封面与 BERT 示意](slides/slide_01_cover_bert.webp)

从本质关系上看：
- **BERT 本质上是经过无监督预训练（Unsupervised Pre-trained）的 Transformer**（本讲先聚焦于 Transformer 架构本身，暂不展开 BERT 细节）。
- **Transformer 本质上是一个 Sequence-to-Sequence（Seq2Seq）模型**。
- 它最核心、最特别之处在于：**在 Seq2Seq 模型中大量使用了 Self-Attention（自注意力）这种特殊的 Layer，用来取代传统的 RNN**。

![Transformer 标题页：带 Self-Attention 的 Seq2Seq 模型](slides/slide_02_title_seq2seq.webp)

---

## 2. 序列建模动机：从 RNN 的并行瓶颈到 CNN，再到 Self-Attention

### 2.1 传统 RNN 的强项与致命瓶颈：难以并行化

处理序列（Sequence）输入时，最经典的架构是 **RNN（Recurrent Neural Network）**，包括单向（Uni-directional）与双向（Bi-directional）两种形式：
- **输入与输出**：输入一串向量序列 $a^1, a^2, a^3, a^4$，输出另一串向量序列 $b^1, b^2, b^3, b^4$。
- **信息覆盖范围**：
  - 在**单向 RNN** 中，输出 $b^3$ 时已看过 $a^1 \sim a^3$，输出 $b^4$ 时已看过 $a^1 \sim a^4$。
  - 在**双向 RNN** 中，输出每一个 $b^1 \sim b^4$ 时，都已经把**整个输入序列**全部看过。
- **核心缺点：Hard to parallel（不容易并行化）**。例如在单向 RNN 中，想要算出 $b^4$，必须按时间步串行等待：先看 $a^1$、再看 $a^2$、再看 $a^3$、最后看 $a^4$，无法同时把所有时间步的输出一次算出来。

![RNN 处理序列及其难以并行化瓶颈](slides/slide_03_rnn_parallel_bottleneck.webp)

### 2.2 尝试用 CNN 取代 RNN：可并行，但长距离依赖代价高

为了解决 RNN 难以并行的问题，研究者提出**用 1D-CNN 取代 RNN**：
- **单层卷积工作方式**：每个三角形代表一个 **Filter（卷积核）**，其输入是序列中的一小段局部窗口（例如图中每个 Filter 接收连续 3 个向量），将这 3 个向量拼接后与 Filter 参数做内积，输出 1 个标量数值，然后沿序列滑动扫描。
- **多 Filter 输出向量序列**：只用一个红色 Filter 只能得到一排标量；叠加多个不同 Filter（红色、黄色、……），每个位置就会拼出一个向量，从而在表面上实现与 RNN 完全相同的**「输入序列 → 输出序列」**接口。
- **CNN 的优势（易于并行化）**：图上每一个三角形（无论同一 Filter 在不同位置，还是红/黄等不同 Filter 之间）的计算彼此独立，**全部可以同时并行计算**。
- **CNN 的缺点（局部感受野受限）**：单层 CNN 的每个 Filter 只能看到极有限的局部上下文（例如 3 个向量），不像双向 RNN 能直接看到整句话。
- **缓解办法与局限**：可以通过**堆叠多层 CNN**来扩大感受野——例如第二层的蓝色 Filter 以第一层的 $b^1, b^2, b^3$ 为输入，而 $b^1 \sim b^3$ 已经覆盖了 $a^1 \sim a^4$，因此上层 Filter（Filters in higher layer）可以间接看到更长序列的信息。**但缺点是必须堆叠非常多层才能捕捉长距离依赖，第一层无法直接获取全局信息。**

![用多层 CNN 取代 RNN 的优缺点分析](slides/slide_04_cnn_replace_rnn.webp)

### 2.3 引出 Self-Attention Layer：兼得全局视野与完全并行

为了同时拥有**双向 RNN 的全局建模能力**与**CNN 的高度并行性**，Google 在 2017 年论文 *Attention Is All You Need*（[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)）中提出了 **Self-Attention Layer**：

- **接口完全兼容 RNN**：输入一个向量序列 $a^1, a^2, a^3, a^4$，输出一个同长度的向量序列 $b^1, b^2, b^3, b^4$。
- **全局视野等价于双向 RNN**：**每一个输出 $b^i$ 都是基于整个输入序列（whole input sequence）计算得到的**。
- **完全并行计算**：**$b^1, b^2, b^3, b^4$ 可以同时并行算出来**，不需要等算完 $b^1$ 再算 $b^2$。
- **工程与科研影响**：老师调侃道，既然 Self-Attention 可以直接替换任何原本用 RNN 的地方，2017 年提出后几乎所有能用 RNN 做的任务都已经被研究者用 Self-Attention「狂洗过一轮论文」了。

![Self-Attention Layer 取代 RNN 总览](slides/slide_05_self_attention_overview.webp)

---

## 3. Self-Attention 核心机制：Query、Key、Value 逐向量推导

### 3.1 第一步：Embedding 与生成 Query、Key、Value

给定原始输入序列 $x^1, x^2, x^3, x^4$：
1. 先通过同一个输入变换矩阵（Embedding 层）得到特征向量序列：
   $$a^i = W x^i$$
2. 在 Self-Attention Layer 内部，**每个向量 $a^i$ 分别乘上三个不同的权重矩阵 $W^q, W^k, W^v$**，映射出三个功能迥异的向量：
   - **Query（查询向量）**：用来去匹配（match）其他位置的信息
     $$q^i = W^q a^i$$
   - **Key（键向量）**：用来被别人的 Query 匹配（to be matched）
     $$k^i = W^k a^i$$
   - **Value（值向量）**：代表该位置真正要被抽取出来的语义信息（information to be extracted）
     $$v^i = W^v a^i$$

![Self-Attention 生成 Query、Key、Value 向量](slides/slide_06_qkv_projection.webp)

### 3.2 第二步：Scaled Dot-Product Attention（缩放点积注意力）

接下来，**拿每一个 Query $q^i$ 去对序列中所有的 Key $k^j$（包括自己）计算 Attention 分数**。先以位置 1 的 $q^1$ 为例，它分别与 $k^1, k^2, k^3, k^4$ 计算匹配度 $\alpha_{1,1}, \alpha_{1,2}, \alpha_{1,3}, \alpha_{1,4}$。

在原论文中，注意力打分函数采用 **Scaled Dot-Product Attention（缩放点积注意力）**：

$$\alpha_{1,i} = \frac{q^1 \cdot k^i}{\sqrt{d}}$$

其中 **$d$ 是向量 $q$ 和 $k$ 的维度**（因为要做点积内积，$q$ 和 $k$ 的维度必须相同）。

**为什么一定要除以 $\sqrt{d}$？**
- **直觉解释**：当向量维度 $d$ 越大时，点积 $q^1 \cdot k^i = \sum_{m=1}^{d} q^1_m k^i_m$ 中相加的项数越多，**内积结果的方差（Variance）会随着 $d$ 的增大而线性增大**。若不缩放，点积数值绝对值可能极大，导致后续进入 Softmax 后梯度趋近于 0（梯度饱和）。
- 除以 $\sqrt{d}$ 可以将方差缩放回与维度无关的量级，保持数值与梯度稳定（原论文脚注给出了基于独立同分布假设的方差证明）。
- **课堂补充说明**：老师坦言自己未做过“除与不除 $\sqrt{d}$”的消融实验，也指出 Attention 打分函数理论上并不限于点积（只要是输入两向量、输出一标量的匹配函数皆可），但在工程实践中大家通常直接沿用原论文的 Scaled Dot-Product 设计。

![Scaled Dot-Product Attention 计算公式与过程](slides/slide_07_scaled_dot_product.webp)

### 3.3 第三步：Softmax 归一化

将 $q^1$ 算出的全部原始分数 $\alpha_{1,1}, \alpha_{1,2}, \alpha_{1,3}, \alpha_{1,4}$ 通过 **Softmax 层**进行归一化，得到注意力权重 $\hat{\alpha}_{1,1}, \hat{\alpha}_{1,2}, \hat{\alpha}_{1,3}, \hat{\alpha}_{1,4}$：

$$\hat{\alpha}_{1,i} = \frac{\exp(\alpha_{1,i})}{\sum_{j} \exp(\alpha_{1,j})}$$

归一化后满足 $\hat{\alpha}_{1,i} \in (0, 1)$ 且 $\sum_i \hat{\alpha}_{1,i} = 1$。

![Softmax 归一化得到注意力权重](slides/slide_08_softmax_normalization.webp)

### 3.4 第四步：对 Value 加权求和得到输出 $b^1$（“天涯若比邻”）

用归一化后的权重 $\hat{\alpha}_{1,i}$ 去乘每个位置对应的信息向量 $v^i$，全部相加即得到输出序列的第一个向量 $b^1$：

$$b^1 = \sum_{i} \hat{\alpha}_{1,i} v^i = \hat{\alpha}_{1,1} v^1 + \hat{\alpha}_{1,2} v^2 + \hat{\alpha}_{1,3} v^3 + \hat{\alpha}_{1,4} v^4$$

**Self-Attention 的核心妙用（“天涯若比邻”）**：
- 由于 $b^1$ 是由全序列的 $v^1 \sim v^4$ 加权求和而来，**产生 $b^1$ 时模型已经看到了整个序列 $a^1 \sim a^4$ 的全局信息**。
- 如果某任务只需要**局部信息（Local information）**，模型只需学会把远处位置的注意力权重 $\hat{\alpha}$ 设为接近 0 即可。
- 如果需要**长距离全局信息（Global information）**，哪怕相隔很远（如 $a^4$），模型只要给 $\hat{\alpha}_{1,4}$ 分配较大的值，就能一步直达抽取信息——**对 Self-Attention 而言，无论近邻还是远端，路径长度都是 $O(1)$，真正做到“天涯若比邻”**，看近看远完全由模型自己学出来。

![对 Value 加权求和得到输出 b1](slides/slide_09_weighted_sum_b1.webp)

### 3.5 并行计算其余所有输出 $b^2, b^3, b^4$

在计算 $b^1$ 的**同一时刻**，可以完全并行地拿 $q^2$ 对 $k^1 \sim k^4$ 计算注意力分数、做 Softmax 得到 $\hat{\alpha}_{2,1} \sim \hat{\alpha}_{2,4}$，再对 $v^1 \sim v^4$ 加权求和得到 $b^2$：

$$b^2 = \sum_{i} \hat{\alpha}_{2,i} v^i$$

同理同时得到 $b^3$ 和 $b^4$。

![并行以 q2 为 Query 计算输出 b2](slides/slide_10_parallel_b2.webp)

总结这一层的黑盒行为：**输入序列 $a^1 \sim a^4$，输出序列 $b^1 \sim b^4$，功能等价于双向 RNN，但所有输出向量 $b^1 \sim b^4$ 完全并行计算**。

![Self-Attention Layer 输入输出并行总结](slides/slide_11_self_attention_io_summary.webp)

---

## 4. Self-Attention 的矩阵运算推导与 GPU 并行加速

为了让“为何易于并行与 GPU 加速”更加直观，老师把上述全部逐向量计算改写为标准的**矩阵乘法（Matrix Multiplication）**。

### 4.1 一次性生成矩阵 $Q, K, V$

将输入向量 $a^1, a^2, a^3, a^4$ 按**列（Column）**拼成一个输入矩阵 $I = [a^1\ a^2\ a^3\ a^4]$，分别左乘权重矩阵 $W^q, W^k, W^v$，一次矩阵乘法即可得到所有位置的 Query、Key、Value 矩阵：

$$Q = W^q I, \qquad K = W^k I, \qquad V = W^v I$$

其中矩阵 $Q, K, V$ 的第 $i$ 列分别对应位置 $i$ 的向量 $q^i, k^i, v^i$。

![矩阵形式一次计算 Q、K、V](slides/slide_12_matrix_qkv.webp)

### 4.2 一次性计算全部 Attention 分数矩阵 $A$ 与归一化矩阵 $\hat{A}$

（注：课堂推导矩阵形式时为书写简洁暂略 $\frac{1}{\sqrt{d}}$，实际实现中仍需缩放。）

对于任意 $q^j$ 与所有 $k^i$ 做内积，等价于把 $k^1, k^2, k^3, k^4$ 转置放倒后按行堆叠成矩阵 $K^T$，再右乘矩阵 $Q$：

$$A = K^T Q \quad \text{（实际含缩放：} A = \frac{K^T Q}{\sqrt{d}} \text{）}$$

- 若输入序列长度为 $N$，则 **$A$ 是一个 $N \times N$ 的矩阵**，其中第 $(i, j)$ 个元素 $\alpha_{j,i} = (k^i)^T q^j$ 表示位置 $j$ 的 Query 对位置 $i$ 的 Key 的注意力分数。
- 接下来，**对矩阵 $A$ 的每一列分别做 Softmax**，得到归一化注意力矩阵 $\hat{A}$：
  $$\hat{A} = \operatorname{Softmax}_{\text{col}}(A)$$

![矩阵形式计算 A = K^T Q 与列方向 Softmax 得到 A hat](slides/slide_13_matrix_attention_softmax.webp)

### 4.3 一次性加权求和得到最终输出矩阵 $O$

矩阵 $V$ 的每一列是 $v^i$，矩阵 $\hat{A}$ 的第 $j$ 列是位置 $j$ 对全序列的权重 $[\hat{\alpha}_{j,1}, \hat{\alpha}_{j,2}, \hat{\alpha}_{j,3}, \hat{\alpha}_{j,4}]^T$。由线性代数可知，$V$ 右乘 $\hat{A}$ 的第 $j$ 列恰好就是 $b^j = \sum_i \hat{\alpha}_{j,i} v^i$。因此，将所有输出向量按列拼成的最终输出矩阵 $O = [b^1\ b^2\ b^3\ b^4]$ 只需一次矩阵乘法：

$$O = V \hat{A}$$

![矩阵形式计算输出矩阵 O = V A hat](slides/slide_14_matrix_output_o.webp)

### 4.4 完整矩阵运算流总结

从输入矩阵 $I$ 到输出矩阵 $O$，整个 Self-Attention Layer 只包含四步：
1. $Q = W^q I,\; K = W^k I,\; V = W^v I$
2. $A = \frac{K^T Q}{\sqrt{d}}$
3. $\hat{A} = \operatorname{Softmax}_{\text{col}}(A)$
4. $O = V \hat{A}$

老师用一句极精辟的总结点明核心：**「反正就是一堆矩阵乘法，用 GPU 可以加速。」**

![Self-Attention 完整矩阵运算流与 GPU 加速总结](slides/slide_15_matrix_pipeline_summary.webp)

---

## 5. Multi-head Self-Attention（多头自注意力）

在实际 Transformer 中，通常使用 Self-Attention 的进阶版本——**Multi-head Self-Attention（多头自注意力）**。课堂以 **2 个 Head（2 heads as example）** 为例进行拆解：

1. **多头分裂（Linear Projection）**：
   先由 $a^i$ 得到 $q^i, k^i, v^i$，再分别乘上不同 Head 专属的权重矩阵，将每个向量分裂成多个子向量（2 Heads 情况）：
   $$q^{i,1} = W^{q,1} q^i, \qquad q^{i,2} = W^{q,2} q^i$$
   $$k^{i,1} = W^{k,1} k^i, \qquad k^{i,2} = W^{k,2} k^i$$
   $$v^{i,1} = W^{v,1} v^i, \qquad v^{i,2} = W^{v,2} v^i$$
   （工程等价写法：可直接合并矩阵 $W^{q,h} W^q$，一次从 $a^i$ 投射到各 Head。）
2. **各 Head 独立做 Self-Attention**：
   - **Head 1 只在 Head 1 内部交互**：$q^{i,1}$ 只与所有位置的 $k^{j,1}$ 计算注意力，再对 $v^{j,1}$ 加权求和，得到输出 $b^{i,1}$。
   - **Head 2 只在 Head 2 内部交互**：$q^{i,2}$ 只与所有位置的 $k^{j,2}$ 计算注意力，再对 $v^{j,2}$ 加权求和，得到输出 $b^{i,2}$。
3. **拼接与降维融合**：
   将各个 Head 的输出向量直接拼接（Concatenate），若拼接后的维度不匹配后续层要求，再左乘一个输出投影矩阵 $W^O$ 进行线性融合与降维，得到该位置的最终输出 $b^i$：
   $$b^i = W^O \begin{bmatrix} b^{i,1} \\ b^{i,2} \end{bmatrix}$$

**为什么要做 Multi-head？**
- **不同 Head 可以各司其职，关注不同维度的相关性**：例如有的 Head 专门关注**局部邻近词（Local information）**，有的 Head 专门关注**长距离全局依赖（Global information）**。
- **Head 数量是可调超参数**：工程实践中常设为 8 个、10 个或更多（原论文 Transformer Base 采用 8 Heads）。

![Multi-head Self-Attention 完整结构（2 Heads 示例）](slides/slide_16_multihead_self_attention.webp)

---

## 6. Positional Encoding（位置编码）与向量加法等价性证明

### 6.1 痛点：Self-Attention 天然缺失位置信息

仔细审视上述运算会发现：**Self-Attention 是置换等变的（Permutation-equivariant），本身完全不包含任何序列顺序信息**。
- 对每个位置而言，相邻的词和天涯海角的词在计算上完全平等。
- 因此如果不做处理，输入**「A 打了 B」**与**「B 打了 A」**对 Self-Attention 来说毫无区别，这显然不符合语言建模需求。

### 6.2 原论文做法：直接相加位置向量 $e^i$

原论文的做法非常简单：**为每一个位置 $i$ 分配一个独一无二的位置向量 $e^i$（维度与 $a^i$ 相同），直接加到输入向量 $a^i$ 上**，即把 $a^i + e^i$ 送入后续 Self-Attention 层。
- 在原论文中，**$e^i$ 是人工设计的（hand-crafted，非从数据中学出来的）**。只要看到 $e^i$ 长什么样，模型就能知道该向量处于第几个位置。

### 6.3 关键疑问解答：为什么是「相加」而不是「拼接（Concatenate）」？

很多初学者都会疑惑：**把 $e^i$ 和 $a^i$ 直接相加，位置信息难道不会和语义信息混在一起找不出来吗？直接拼接不是更干净吗？**

老师给出了一个非常优雅的**线性代数分块矩阵等价证明**：
1. 假设我们把原始输入 $x^i$ **拼接（Append/Concatenate）**一个表示位置的 **one-hot 向量 $p^i$**（只有第 $i$ 维是 1，其余维度全为 0）。
2. 将拼接后的向量 $\begin{bmatrix} x^i \\ p^i \end{bmatrix}$ 乘上一个总的线性变换矩阵 $W$。
3. 把矩阵 $W$ 按列分块拆成两部分 $W = [W^I \mid W^P]$，由分块矩阵乘法直接展开：
   $$W \begin{bmatrix} x^i \\ p^i \end{bmatrix} = \begin{bmatrix} W^I & W^P \end{bmatrix} \begin{bmatrix} x^i \\ p^i \end{bmatrix} = W^I x^i + W^P p^i = a^i + e^i$$
   其中 $W^I x^i = a^i$ 就是词嵌入，$W^P p^i = e^i$ 正好取出矩阵 $W^P$ 的第 $i$ 列作为位置 $i$ 的编码向量！

**结论**：**把 $e^i$ 直接加到 $a^i$ 上，在数学上完全等价于“先给输入 $x^i$ 拼接 one-hot 位置向量 $p^i$，再统一做一次线性变换”**，因此相加并不奇怪，完全合理。

![Positional Encoding 原理与矩阵分块等价证明](slides/slide_17_positional_encoding_proof.webp)

### 6.4 人工设计 $W^P$（正弦/余弦编码）与可学习编码的讨论

- 理论上，矩阵 $W^P$ 完全可以设为可学习参数从数据中训练（例如早期 Convolutional Seq2Seq 模型就做过类似尝试）。
- 但原论文对比实验发现，**可学习的位置编码并没有比人工设计的更好**，反而人工设计的公式（正弦/余弦周期函数）能更自然地外推到训练时未见过的更长序列。
- 下图右侧展示了原论文手设矩阵 $W^P$ 的可视化热力图（源自 Jay Alammar 的 *The Illustrated Transformer*，数值范围在 $[-1, 1]$ 之间，不同行/列呈现不同频率的周期波纹）。
- （补充原论文标准公式以便查阅：对于位置 $\text{pos}$ 与维度索引 $2k, 2k+1$，$PE_{(\text{pos}, 2k)} = \sin\left(\frac{\text{pos}}{10000^{2k/d_{\text{model}}}}\right)$，$PE_{(\text{pos}, 2k+1)} = \cos\left(\frac{\text{pos}}{10000^{2k/d_{\text{model}}}}\right)$。）

![Positional Encoding 原论文手设 W^P 热力图可视化](slides/slide_18_positional_encoding_heatmap.webp)

---

## 7. Transformer 完整 Seq2Seq 架构：Encoder 与 Decoder 拆解

### 7.1 从传统 Seq2Seq with Attention 到全 Self-Attention

传统的 Seq2Seq with Attention 模型包含两个 RNN：
- **Encoder**：用双向 RNN 将输入序列 $x^1 \sim x^4$ 编码为隐状态 $h^1 \sim h^4$。
- **Decoder**：用单向 RNN 逐步自回归解码，每一步根据 Encoder 输出做 Attention 并产出 $o^1, o^2, o^3$。

**Transformer 的核心改造思路极其直接：看到 RNN，就用 Self-Attention Layer 把它换掉！** 不仅把 Encoder 的双向 RNN 换成 Self-Attention Layer，也把 Decoder 的 RNN 换成 Self-Attention Layer。

![Seq2Seq with Attention 中用 Self-Attention 替换 Encoder 与 Decoder 的 RNN](slides/slide_19_seq2seq_with_self_attention.webp)

### 7.2 Google Blog 动画直观理解编码与解码过程

课堂播放了 Google AI Blog（[2017/08 Transformer 介绍文章](https://ai.googleblog.com/2017/08/transformer-novel-neural-network.html)）的经典动态演示（英文 `I arrived at the ...` 翻译成法文 `<start> Je suis ...`）：
- **Encoding 阶段**：所有输入词两两之间同时做 Self-Attention，**同一层内完全并行**；连续堆叠多层（动画中展示 3 层）完成编码。
- **Decoding 阶段**：采用**自回归（Autoregressive）**方式逐词生成；每生成一个新词时，Decoder **既会对 Encoder 的输出做 Attention，也会对之前已经生成出来的目标端历史词做 Self-Attention**。

![Google Blog 动画：Transformer 编码与自回归解码过程](slides/slide_20_google_blog_animation.webp)

### 7.3 完整架构总览与中译英示例

下面这张便是论文中最著名的 Transformer 架构图：**左半部为 Encoder，右半部为 Decoder**。

以**中文翻译成英文**为例：
- **Encoder 输入**：中文字符序列，例如「機器學習」。
- **Decoder 输入与输出**：
  - 第 1 步：输入起始符 `<BOS>`（Begin of Sentence），输出 `machine`。
  - 第 2 步：把上一步输出的 `machine` 作为输入，输出 `learning`。
  - 依此类推，直到 Decoder 输出句号 / 结束符 `<EOS>`，整个翻译过程结束。

![Transformer 完整架构图与中译英示例](slides/slide_21_transformer_architecture_example.webp)

### 7.4 Encoder 内部模块详解（重复 $N$ 次）

1. **Input Embedding + Positional Encoding**：输入词先做词嵌入，再**加上**位置编码向量。
2. **灰色 Encoder Block（重复堆叠 $N \times$ 次）**，每层包含两个子层：
   - **子层 1：Multi-Head Attention** —— 对输入序列做多头自注意力，输出同长度新序列 $b$。
   - **Add & Norm（残差连接 + 层归一化）**：
     - **Add**：将 Multi-Head Attention 的输入 $a$ 与输出 $b$ 直接相加（残差连接），得到 $b' = a + b$。
     - **Norm**：对 $b'$ 执行 **Layer Normalization**（[arXiv:1607.06450](https://arxiv.org/abs/1607.06450)）。
   - **子层 2：Feed Forward** —— 逐位置（Position-wise）的前馈神经网络，对序列中的每个向量独立做非线性变换。
   - **第二个 Add & Norm** —— 同样先残差相加再做 Layer Normalization。

#### 重点对比：Layer Normalization vs Batch Normalization

老师用右侧的蓝色圆点矩阵清晰对比了两种归一化方法（假设 Batch Size = 4，每一列是一笔样本的特征向量，每一行代表同一个特征维度）：

| 对比维度 | Batch Normalization (BN) | Layer Normalization (LN) |
| :--- | :--- | :--- |
| **归一化方向** | **横向（跨样本）**：对同一 Batch 内不同样本的**同一个特征维度**计算均值与方差 | **纵向（单样本内）**：对**单笔样本**内部所有不同特征维度计算均值与方差 |
| **目标统计量** | 同一维度跨 Batch 满足 $\mu = 0,\; \sigma = 1$ | 单笔样本各维度满足 $\mu = 0,\; \sigma = 1$ |
| **是否依赖 Batch Size** | **强依赖 Batch**（小 Batch 或变长序列统计量不稳定） | **完全不依赖 Batch**（哪怕 Batch Size = 1 也可正常工作） |
| **典型适用架构** | CNN / 计算机视觉任务（课程另附 [BN 讲解视频](https://www.youtube.com/watch?v=BZh1ltr5Rkg)） | **RNN 与 Transformer** 等序列模型 |

![Encoder 内部流程、Add & Norm 与 Batch Norm vs Layer Norm 对比](slides/slide_22_encoder_add_norm_ln_vs_bn.webp)

### 7.5 Decoder 内部模块详解（重复 $N$ 次）

1. **Outputs (shifted right) → Output Embedding + Positional Encoding**：将前一个时间步生成的输出右移后做词嵌入并加上位置编码。
2. **灰色 Decoder Block（重复堆叠 $N \times$ 次）**，每层包含**三个**子层：
   - **子层 1：Masked Multi-Head Attention** —— **加「Masked（掩码）」的含义是：Decoder 在做 Self-Attention 时，只能 attend 到当前位置及之前已经生成出来的序列，绝不能 attend 到尚未生成的未来位置**（因为推理时未来词根本不存在）。随后接 **Add & Norm**。
   - **子层 2：Multi-Head Attention（Encoder-Decoder Cross-Attention）** —— 这一层的 Query 来自 Decoder 自身，而 Key 和 Value 来自 **Encoder 的最终输出**，从而把源语言信息对齐融合进来。随后接 **Add & Norm**。
   - **子层 3：Feed Forward** + **Add & Norm**。
3. **输出头：Linear + Softmax** —— 将顶层隐状态通过线性层映射到词表维度，经 Softmax 得到词表上的 **Output Probabilities（输出概率分布）**，选出下一个输出词。

![Decoder 内部流程与 Masked Multi-Head Attention](slides/slide_23_decoder_masked_attention.webp)

---

## 8. Attention 可视化：语义指代与多头分工实证

Transformer 原始论文最终版与 Google Blog 附带了极具启发性的 Attention 可视化分析。

### 8.1 词对词注意力权重连线

在双列连线图中，每一对词之间都有一条连线，**线条越粗（颜色越深）代表注意力权重 $\hat{\alpha}$ 越大，线条越细代表权重越小**。

![Attention 可视化：句子词对词注意力权重连线](slides/slide_24_attention_vis_word_pairs.webp)

### 8.2 经典语义指代消歧案例（`tired` vs `wide`）

将训练好的**英译法 Transformer**（8 个 Head）取出第 5 层到第 6 层的 Encoder Self-Attention 权重进行分析，观察代词 **`it`** 关注的对象：

- **句子 1**：*"The animal didn't cross the street because **it** was too **tired**."*
  - 谁太累了？是**动物（animal）**。模型自动学到让 **`it` 强烈 attend 到 `animal`**。
- **句子 2**：仅将最后一个词改为 `wide`：*"The animal didn't cross the street because **it** was too **wide**."*
  - 什么太宽了？是**街道（street）**。模型立刻自动把注意力转移，让 **`it` 强烈 attend 到 `street`**！

值得注意的是，模型**从未接受过指代消歧标注监督**，仅仅是通过端到端的机器翻译训练，就在中间层自发学会了深层语义理解与指代消歧。

![Attention 可视化：代词 it 随 tired 或 wide 自动指向 animal 或 street](slides/slide_25_attention_vis_it_reference.webp)

### 8.3 Multi-head Attention 不同 Head 分工实证

可视化同一句子上**两组不同 $(Q, K, V)$ Head** 产生的注意力模式，可以直观看到显著的分工差异：
- **下方红色 Head**：几乎每个词都只 attend 到紧跟在自己后面的相邻词，专注于提取**局部语法 / 邻近位置信息（Local information）**。
- **上方绿色 Head**：连线跨越很长的距离，专注于捕捉**长距离语义依赖（Global / Long-range information）**。

这直接印证了 Multi-head 设计的核心价值：让不同的 Head 各司其职。

![Multi-head Attention 不同 Head 分工可视化（全局 vs 局部）](slides/slide_26_multihead_vis_local_global.webp)

---

## 9. 典型应用与延伸架构：WikiSum、Universal Transformer、Self-Attention GAN

### 9.1 应用示例：Google 多文档摘要自动生成 Wikipedia（WikiSum）

老师强调：**「If you can use seq2seq, you can use transformer.」**（凡是能用 Seq2Seq 做的任务，都可以换成 Transformer）。

其中一个令人惊叹的应用是 Google 提出的**自动生成维基百科文章（[arXiv:1801.10198](https://arxiv.org/abs/1801.10198)）**：
- **任务设定**：不是单文档摘要，而是**多文档摘要（Document Set → Summarizer → Wikipedia 文章）**。
- **数据构建方式**：以某条 Wikipedia 词条（例如“台湾大学”）为答案（Ground Truth），用该标题在 Google 搜索排名前 10 的网页，再爬取该词条页面下的参考链接（References）网页，合并组成输入文档集（Document Set）。
- **为什么非 Transformer 不可？** 对比三大摘要数据集的序列长度规模：

| Dataset（数据集） | Input 长度（词数） | Output 长度（词数） | # examples（样本数） |
| :--- | :---: | :---: | :---: |
| **Gigaword** (Graff & Cieri, 2003) | $10^1$ | $10^1$ | $10^6$ |
| **CNN/DailyMail** (Nallapati et al., 2016) | $10^2\text{--}10^3$ | $10^1$ | $10^5$ |
| **WikiSum** (ours, Google 2018) | **$10^2\text{--}10^6$** | **$10^1\text{--}10^3$** | $10^6$ |

- 传统 RNN 如果要一口气读完高达 $10^6$（上百万）词的输入并稳定生成 $10^3$（上千）词的长篇摘要，梯度与记忆早已彻底崩坏；而基于 Self-Attention 的 Transformer 架构让这种超长序列生成任务成为可能。

![应用示例：Google 多文档摘要生成 Wikipedia 与 WikiSum 规模对比](slides/slide_27_application_wikisum.webp)

### 9.2 延伸架构：Universal Transformer

Google 在 2018 年进一步提出 **Universal Transformer**（[Google AI Blog](https://ai.googleblog.com/2018/08/moving-beyond-translation-with.html)）：
- **核心思路**：标准 Transformer 在横向（序列位置方向）用 Self-Attention 取代了 RNN，但纵向（深度方向）每一层的参数互不相同。
- **Universal Transformer 把 RNN 重新放回了「深度（Depth）」方向**：在纵轴上将**同一个 Transformer Block（Self-Attention + Transition Function）反复循环使用 $T$ 次**，即 **Parameters are tied across positions and time steps（参数在所有位置与深度时间步之间共享）**。

![延伸架构：Universal Transformer（深度方向参数共享循环）](slides/slide_28_universal_transformer.webp)

### 9.3 跨模态延伸：Self-Attention GAN（SAGAN）

Transformer / Self-Attention 最早诞生于 NLP 文本领域，但很快就被推广到**计算机视觉与图像生成**中。典型代表是 **Self-Attention GAN**（[arXiv:1805.08318](https://arxiv.org/abs/1805.08318)）：
- 在处理图像特征图（convolution feature maps）时，通过 $f(x), g(x), h(x)$（对应 $Q, K, V$）让**图像中的每一个像素（Pixel）都可以去 attend 其他任意位置的像素**，从而打破传统卷积核的局部感受野限制，在生成复杂结构图像时捕捉全局一致性。

![延伸应用：Self-Attention GAN 图像像素级全局注意力](slides/slide_29_self_attention_gan.webp)

---

## 10. 核心直觉与工程经验

1. **并行计算是 Transformer 统治时代的第一生产力**：RNN 并非表达能力弱，而是时间步串行依赖锁死了 GPU 算力利用率；Self-Attention 将核心操作全部规约为**高密度矩阵乘法（$W^q I, W^k I, W^v I, K^T Q, V\hat{A}$）**，完美契合 GPU 并行架构。
2. **用 $O(1)$ 路径长度解决长距离依赖，但需留意 $O(N^2)$ 显存/算力代价**：矩阵 $A = K^T Q$ 的尺寸为 $N \times N$，赋予了模型“天涯若比邻”的全局建模能力，但在处理超长序列（如 WikiSum 的 $10^6$ 词）时，$O(N^2)$ 复杂度是工程落地的核心瓶颈（也催生了后续稀疏注意力、局部窗口注意力等优化）。
3. **缩放因子 $\frac{1}{\sqrt{d}}$ 是训练稳定性的关键细节**：随着模型隐藏维度 $d$ 增大，未经缩放的点积方差会线性膨胀，极易把 Softmax 推入梯度消失的饱和区；工程实现中切勿遗漏缩放。
4. **Multi-head 本质是“多子空间并行特征提取”**：不要只把多头理解成增加参数量，它的核心价值在于允许不同子空间同时学习**局部句法**与**全局语义**等异构关系，避免单一注意力分布被某一种模式主导。
5. **Positional Encoding 用“加法”而非“拼接”既省维度又有严密线性代数支撑**：将 $e^i$ 加到 $a^i$ 上在数学上等价于拼接 one-hot 位置向量后再做线性投影，同时保持了特征维度不变，不额外增加后续矩阵乘法的计算开销。
6. **序列模型优先用 Layer Normalization 而非 Batch Normalization**：NLP 序列长度不一、动态变化且常受限于小 Batch Size，Layer Norm 对单条样本内部特征做归一化，完全解耦 Batch 统计量，训练和推理行为高度一致，是 Transformer 的标配。
7. **Decoder 必须严格施加 Causal Mask（Masked Self-Attention）**：训练时为了并行计算通常会一次性输入完整目标序列（Teacher Forcing），如果不加因果掩码屏蔽未来位置，模型会直接“作弊抄答案”，导致推理时完全失效。

---

## 11. 公式与数字核对 / 口播勘误

### 11.1 关键公式与文献链接核对

| 项目 | 课程标准公式 / 准确值 | 备注 |
| :--- | :--- | :--- |
| **Q, K, V 线性投影** | $q^i = W^q a^i,\; k^i = W^k a^i,\; v^i = W^v a^i$ | 矩阵形式：$Q = W^q I,\; K = W^k I,\; V = W^v I$ |
| **Scaled Dot-Product** | $\alpha_{i,j} = \frac{q^i \cdot k^j}{\sqrt{d}}$ | $d$ 为 $q, k$ 的向量维度；矩阵推导页（20:00–25:22）为简洁省略了 $\sqrt{d}$ |
| **Softmax 归一化** | $\hat{\alpha}_{i,j} = \frac{\exp(\alpha_{i,j})}{\sum_m \exp(\alpha_{i,m})}$ | 矩阵形式对 $A$ 的每一**列**做 Softmax 得 $\hat{A}$ |
| **输出加权求和** | $b^i = \sum_j \hat{\alpha}_{i,j} v^j$ | 矩阵形式：$O = V \hat{A}$ |
| **多头融合** | $b^i = W^O [b^{i,1}; b^{i,2}; \dots; b^{i,h}]$ | 课堂以 $h = 2$ 为例，原论文 Transformer Base 为 $h = 8$ |
| **位置编码等价性** | $[W^I \mid W^P] [x^i; p^i]^T = W^I x^i + W^P p^i = a^i + e^i$ | $p^i$ 为第 $i$ 维为 1 的 one-hot 向量 |
| **Attention 原论文** | *Attention Is All You Need* ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)) | Vaswani et al., 2017 |
| **Layer Norm 论文** | *Layer Normalization* ([arXiv:1607.06450](https://arxiv.org/abs/1607.06450)) | Ba et al., 2016 |
| **WikiSum 论文** | *Generating Wikipedia by Summarizing Long Sequences* ([arXiv:1801.10198](https://arxiv.org/abs/1801.10198)) | Liu et al., 2018；输入 $10^2\text{--}10^6$，输出 $10^1\text{--}10^3$ |
| **SAGAN 论文** | *Self-Attention Generative Adversarial Networks* ([arXiv:1805.08318](https://arxiv.org/abs/1805.08318)) | Zhang et al., 2018 |

### 11.2 课堂口播勘误与细节澄清

1. **05:20 左右口误（「如果 RNN 叠很多层……而 RNN 的一个好处是它是可以平行化的」）**：此处老师讲解的是 **CNN**（结合 PPT 画面 *"Using CNN to replace RNN (CNN can get parallelized)"*），口播误说成 RNN，实际指**多层 CNN 可以看长距离信息且具备并行化优势**。
2. **20:05 左右口误（「省略了根号 K」）**：前文 PPT 标注的缩放维度符号为 $\sqrt{d}$（$d$ is the dim of $q$ and $k$；原论文符号为 $\sqrt{d_k}$），此处口播简称「根号 K」，指的正是 Key 向量维度 $d_k$ 的平方根 $\sqrt{d}$。
3. **20:15 左右口误（「$k^2$ 跟 $q^2$ 做内积得到 $\alpha_{1,2}$」）**：结合 PPT 画面，计算位置 1 的注意力分数时均固定使用 $q^1$，应为 **$k^2$ 与 $q^1$ 做内积得到 $\alpha_{1,2}$**。
4. **22:00 左右口误（「如果有 4 个输入，attention 矩阵就是 4 乘 1」）**：紧接着下一句老师已自行更正——当输入序列长度为 $N$ 时，Attention 矩阵 $A$ 是 **$N \times N$**（4 个输入时为 **$4 \times 4$**）。
5. **23:35 & 25:05 矩阵相乘顺序口播（「把 $\hat{A}$ 乘上 $V$」）**：结合 PPT 画面与线性代数维度匹配，由于 $V$ 按列拼装（维度 $d_v \times N$）、$\hat{A}$ 每列是一组权重（维度 $N \times N$），**严格写法是 $O = V \hat{A}$（$V$ 在左、$\hat{A}$ 在右）**，与 PPT 所示完全一致。
