# 加快语言模型生成速度 (1/2)：Flash Attention

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `vXb2QYOUzl4`](https://www.youtube.com/watch?v=vXb2QYOUzl4)（约 49:39）  
> **课程页**：[NTU ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)  
> **官方投影片**：[inference.pdf / inference.pptx](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/inference.pdf)（同一份讲义含本讲 Flash Attention 与下一讲 KV Cache）  
> **范例 Colab**：[FlashAttention Demo](https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing)  
> **论文**：[FlashAttention, arXiv:2205.14135](https://arxiv.org/abs/2205.14135)

**范围说明**：本文只整理本影片（1/2 Flash Attention）。KV Cache、MQA/GQA、MLA、Sliding Window、Streaming LLM、Pruning KV Cache 与 Speculative Decoding 的细节属后续内容，此处仅保留讲者在总表与指路时提到的程度。

**字幕说明**：本笔记依据 YouTube 的 `zh-TW` 字幕轨（yt-dlp 列在 Available subtitles，非「Automatic captions」清单）与课堂画面／官方投影片交叉整理。字幕对公式下标、专有名词偶有听写痕迹（例如把 \(S_{k-1}\) 写乱），**公式与专有名词一律以屏幕与官方讲义为准**；口播数字若与画面不一致，见文末「数字核对与口播勘误」。

---

## 目录

1. [课程定位与先备知识](#1-课程定位与先备知识)
2. [语言模型推论回顾：Prefill / Decode 与 Self-Attention](#2-语言模型推论回顾prefill--decode-与-self-attention)
3. [加速方法总表：看加速时要问的代价](#3-加速方法总表看加速时要问的代价)
4. [Flash Attention 的定位与论文](#4-flash-attention-的定位与论文)
5. [GPU 底层逻辑：仓库 HBM 与工作台 SRAM](#5-gpu-底层逻辑仓库-hbm-与工作台-sram)
6. [Naive Attention：为什么会对仓库读写很多次](#6-naive-attention为什么会对仓库读写很多次)
7. [简化版：Online Softmax，把多次读写压成两次](#7-简化版online-softmax把多次读写压成两次)
8. [完整版 Flash Attention：跳过 Â，一步算出 O](#8-完整版-flash-attention跳过-â一步算出-o)
9. [Colab 实作：数值正确性与加速倍数](#9-colab-实作数值正确性与加速倍数)
10. [真正语言模型上的测速与 OOM](#10-真正语言模型上的测速与-oom)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)
13. [本讲收束](#13-本讲收束)

---

## 1. 课程定位与先备知识

![标题页：加快语言模型的生成速度](slides/01_title.webp)

**本堂课预设你已经非常清楚语言模型／Transformer 的内部运作**。目标不是再教一次训练，而是：

- 假设模型**已经训练好**；
- 讨论**使用时**如何加快**生成（推论 / Inference）**速度。

![先备知识投影片与前导影片 QR](slides/02_prereq.webp)

若对内部原理不熟，讲者指向先备影片《一堂课看懂语言模型内部运作》（生成式人工智慧与机器学习导论 2025 相关讲次），连结见课堂 QR／`https://youtu.be/8iFvM7WUUs8`。

**关键点**：今天讲的是 **generation / inference**，不是 training。

---

## 2. 语言模型推论回顾：Prefill / Decode 与 Self-Attention

### 2.1 文字接龙与 Transformer 多层

![语言模型如何生成：输入序列进 Transformer 预测下一个 token](slides/03_inference_overview.webp)

语言模型做的是文字接龙：给未完成句子，预测下一个 token。主流架构是 **Transformer**，里面有很多 **layer**；每一层都有 **Self-Attention**，让模型能考虑整段输入 sequence 的资讯。

![多层中的 Self-Attention](slides/04_transformer_layers.webp)

讲者用例子「李宏毅几班」→ 模型往后生成「大金…」等，把过程粗分为：

- **Prefill**：把提示（prompt）整段送进去，算出对应表示；
- **Decode**：之后一个一个吐出新 token。

（本讲 Flash Attention 著重的是 Attention 计算本身如何在 GPU 上更快；Prefill/Decode 与 KV 重用会在下一讲更展开。）

### 2.2 Self-Attention 在算什么

![Self-Attention 输入一排向量 x](slides/05_self_attn_inputs.webp)

输入一排向量 \(x_1,\ldots,x_L\)（课堂例子常用长度 5），Self-Attention 输出另一排 \(o_1,\ldots,o_L\)（讲者口中的 Attention layer 输出）。

![每个 x 变成 v、k、q](slides/06_qkv.webp)

**第一步**：每个 \(x_i\) 乘上三组不同的 transformation，得到

- Value \(v_i\)
- Key \(k_i\)
- Query \(q_i\)

**多数后续推导会省略「\(x\to QKV\)」**，直接假设已经有 Q、K、V。

![以第 4 或第 5 个位置为例的 Attention 计算图](slides/07_attn_compute.webp)

以某个位置（课堂动画常示范较后面的 query，如 \(q_4\) / \(q_5\)）为例：

1. 用该位置的 **query** 与目前可见的所有 **key** 做 **dot product**，得到分数 \(a_1,a_2,\ldots\)（讲者称为 attention weight 的未正规化版）。
2. 这些分数范围可从 \(-\infty\) 到 \(+\infty\)，因此做 **softmax** 正规化，得到 \(\hat a_i\)（课堂用 hat 表示「过完 softmax」）。
3. 用 \(\hat a_i\) 对对应的 **value** 做 **weighted sum**，得到该位置的输出向量。

**符号约定（本讲贯穿）**：

- \(a_i\)：Q·K 的分数（未正规化）；
- \(\hat a_i\)：softmax 后的权重；
- \(o\)：对 V 加权求和后的输出。

---

## 3. 加速方法总表：看加速时要问的代价

![加速方法对照表（课堂先以空白表提出问题）](slides/08_methods_table.webp)

讲者强调：有人跟你说「我发明了加速方法」时，你要先问 **代价是什么**。常见代价类型：

1. **改变了原来的 Self-Attention 计算**（变成 approximation，数值结果与标准 Attention 不同）；
2. **模型绑定**：必须训练／客制特定架构才能用，不是随插即用；
3. 即使前两者都没有，通常仍会付出 **别种资源**（例如多占记忆体、多一点运算、演算法更烧脑等）。

课堂总表列到的方法包括：

| 方法 | 本系列中的处理 |
| --- | --- |
| **Flash Attention** | **本讲详讲** |
| **KV Cache** 及其变体（MQA / GQA / MLA、Sliding Window、Streaming LLM、Pruning KV Cache 等） | **下一讲／同讲义后段**，本讲只预告 |
| **Speculative Decoding** | **本系列不重讲**；请回 2024 生成式 AI 导论第 16 讲；作业仍会用到 |

![Speculative Decoding 指路投影片](slides/09_speculative_pointer.webp)

**关键点**：本讲花最多时间讲 **Flash Attention**；你平常跑语言模型时**多半已经在用它**，只是不一定知道底层怎么算。

---

## 4. Flash Attention 的定位与论文

![Flash Attention 标题与 arXiv 连结](slides/10_flash_title.webp)

来源：2022 年论文 [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)（讲者戏称「上古时代」技术，但威力仍在）。

**Flash Attention 为什么特别**：

- **不改变 Attention 的计算结果**（不是近似；理论上与标准 Attention 等价，实作上仅浮点误差）；
- **随插即用**：可套在任何使用 Self-Attention 的 Transformer，不绑定特定模型、也不必为此重训；
- **代价相对很小**：主要是演算法较复杂、为了「修正」中间错误状态多做一点运算，换来大幅减少记忆体搬运。

**核心思想**：正视 **GPU 运算的底层逻辑**——瓶颈常常不在「算得慢」，而在 **搬资料搬得慢**。

---

## 5. GPU 底层逻辑：仓库 HBM 与工作台 SRAM

![GPU 运算的底层逻辑（不精确比喻）](slides/11_gpu_logic.webp)

讲者再三强调：**以下是为了好懂的简化比喻，不是精确的 GPU 规格说明**；类似概念也出现在许多高速运算场景，不限 GPU。

![Execution Unit 比喻成小精灵](slides/12_execution_unit.webp)

- GPU 里有大量 **Execution Unit**（课堂画成「三头六臂的小精灵」）：人多，**算得极快**。
- 弱点是 **工作台太小**：一次只能放非常有限的数据。

![HBM 与 SRAM 标签](slides/13_hbm_sram.webp)

对应名词：

| 比喻 | GPU 用语 | 特性 |
| --- | --- | --- |
| **工作台** | **on-chip SRAM**（课堂直接叫工作台） | 很小、极靠近运算单元；资料一旦上来，运算可想成「瞬间完成」 |
| **仓库** | **HBM** | 相对很大，但仍非无限；放得下整份大矩阵／长序列相关张量 |

![仓库与工作台示意](slides/14_warehouse_workbench.webp)

![小精灵在仓库与工作台之间搬资料](slides/15_move_data.webp)

真正执行时：

1. 从**仓库**搬一小块刚好放得上工作台的资料；
2. 在工作台上高速运算；
3. 把结果再搬回仓库。

**关键点**：**搬资料是瓶颈**。Flash Attention 要做的是——**结果不变，只重排计算顺序，减少对仓库的读写次数**。

另外：工作台通常只有例如 **十几 MB** 量级；Colab 示范的 A100「80GB memory」指的是**仓库（HBM）约 80GB**，不是工作台变大了。

---

## 6. Naive Attention：为什么会对仓库读写很多次

### 6.1 设定：一个 query、长度 L 的一排 key

![Naive：仓库里的 Q/K 与青色小工作台](slides/16_naive_qk_dot.webp)

为了讲清楚演算法，课堂**先只考虑一个 query**、但有很长一排 key。  
（实务上 GPU 会同时处理多个 query；助教作业／讲解也会用多 query 例子，可从本讲类推。）

**为什么不能一次把全部 key 搬上工作台？**

- Key 的个数 ≈ 当前要处理的 **sequence 长度 \(L\)**；
- 当模型当 AI Agent 用时，输入常是上万、十万、甚至百万 token；
- 工作台放不下与 \(L\) 同阶的大块资料。

因此把长度 \(L\) 的 key 切成一个个 **chunk**，每块有 **\(N\)** 个 key：

- \(N\) 取决于工作台多大；
- chunk 个数 **\(B = L / N\)**（假设整除）。

![把 key 切成 chunk，每次搬一块上工作台做 Q·K](slides/17_chunk_keys.webp)

每个 chunk：把该块 K 与 Q 搬上工作台 → 瞬间做完 dot product → 把得到的 \(a_i\) **写回仓库**，清出工作台再读下一块。整排 \(a_i\) 最终躺在仓库里。

### 6.2 Softmax 实际会用的「Safe Softmax」

理论上：

\[
\hat a_i = \frac{e^{a_i}}{\sum_{j=1}^{L} e^{a_j}}
\]

实作上为避免指数爆炸／overflow，会先减掉全局最大值 \(a_{\max}=\max_i a_i\)：

\[
\hat a_i = \frac{e^{a_i - a_{\max}}}{\sum_{j=1}^{L} e^{a_j - a_{\max}}}
\]

![Safe Softmax 公式](slides/18_softmax_formula.webp)

![强调 a_max 与 exp(a_i - a_max)](slides/19_amax_safe_softmax.webp)

**为什么一定要 \(a_{\max}\)**：你不知道 \(a_i\) 会多大；把指数项最大值压成 0，数值才稳。

### 6.3 工作台不能放任何「跟 L 同阶」的东西

直观想法：「\(a_i\) 只是标量，九个数字应该塞得进工作台吧？」——那是例子画得短。真实 \(L\) 可能 \(10^5\sim10^6\)，**就算每个位置一个标量，整排仍放不上工作台**。

![不能把整排与 L 有关的资料一次搬上工作台](slides/20_cannot_load_L.webp)

**硬约束**：**工作台上不能长期存放任何长度与 \(L\) 成正比的缓冲**。于是 \(a_i\to\hat a_i\) 必须切 chunk、多趟扫描。

### 6.4 朴素多趟流程（读写很多次的原因）

**第 1 大趟：找 \(a_{\max}\)**

![用 D 暂存目前看过的最大值](slides/21_find_amax_chunk.webp)

- 读第 1 个 chunk 的 \(a\)，找块内最大，记为 \(d_1\)，存在工作台上的标量槽 **\(D\)**；
- 读第 2 块，与 \(d_1\) 比，更新为 \(d_2\)；
- 重复到第 \(B\) 块，最终 \(D\) 里是 **\(a_{\max}\)**。

![扫完全部 chunk 后 D 中即 a_max](slides/22_amax_pass.webp)

**第 2 大趟：算分子 \(a'_i=e^{a_i-a_{\max}}\)**

- \(a_{\max}\) 留在工作台；
- 再从头读每个 chunk，算 \(e^{a_i-D}\)，写回仓库（课堂称 \(a'_i\)）。

![第二趟：exp(a_i - D)](slides/23_exp_pass.webp)

**第 3 大趟：累加分母 \(S=\sum_i a'_i\)**

- 每读一块就把块内 \(a'_i\) 加总，累加到工作台上的标量 **\(S\)**；
- 最后 \(S_B\) 即分母。

![用 S 累加分母](slides/24_sum_pass.webp)

**第 4 大趟：相除得到 \(\hat a_i\)**

- 再读 \(a'_i\)，除以 \(S\)，写出 \(\hat a_i\)。

![得到 a-hat](slides/25_ahat_pass.webp)

**还没完：还要对 V 做 weighted sum**

![再把 V 与 a-hat 分 chunk 搬上来累加 O](slides/26_weighted_sum_pass.webp)

- 每次只能搬一个 chunk 的 \(V\) 与对应 \(\hat a\)；
- \(o_1\) 是第一块的部分和，再累加到 \(o_2,\ldots\)，直到 \(o_B\) 才是最终输出。

![示意：整段过程对仓库读写了好多次](slides/27_many_hbm_rw.webp)

**关键点**：Naive 路线在「\(a_i\to\hat a_i\to o\)」之间对 HBM **读写多次**。Flash Attention 要问的是：**能不能少搬几次？甚至根本不必把 \(\hat a\) 物质化？**

---

## 7. 简化版：Online Softmax，把多次读写压成两次

讲者先讲 **Flash Attention 的简化版**（只优化「从 \(a_i\) 得到 \(\hat a_i\)」这段），再讲完整版。

### 7.1 目标：一次扫描同时维护「目前最大值」与「目前指数和」

困难在于：分母项 **依赖** \(a_{\max}\)，朴素作法只好先扫一遍找 max、再扫一遍求和。

**神奇之处**：即使求和依赖 max，仍可在**同一趟、逐 chunk** 维护正确的「若以目前 max 为准」的指数和，并在 max 更新时用一个乘法把旧和「改口」成新 max 下的和。

![简化版动机：减少读取次数](slides/28_simplified_idea.webp)

### 7.2 第一个 chunk：先「将错就错」

![第一个 chunk：设 d1、s1](slides/29_online_d1_s1.webp)

1. 读入 chunk 1 的 \(a_1,\ldots,a_N\)；
2. 令 \(d_1=\max\{a_1,\ldots,a_N\}\)（**只是块内最大**，还不是全局 \(a_{\max}\)）；
3. **假装** \(d_1=a_{\max}\)，算

\[
s_1=\sum_{i=1}^{N} e^{a_i-d_1}.
\]

若碰巧 \(d_1\) 真是全局最大，这已经正确；通常不是。

### 7.3 第二个 chunk：更新 max，并修正旧的 s

![第二个 chunk：d2 与对 s1 的修正](slides/30_online_d2_fix.webp)

1. 工作台留下 \(d\leftarrow d_1\)、\(s\leftarrow s_1\)；
2. 读入 chunk 2，令

\[
d_2=\max(d_1,\ \max\{a_{N+1},\ldots,a_{2N}\});
\]

3. 以新的 \(d_2\) 计算本块指数和 \(\sum e^{a_i-d_2}\)；
4. **不能**直接 \(s_2=s_1+\sum_{\text{new}}\)，因为 \(s_1\) 是在错误的 \(d_1\) 假设下算的；
5. **也不能**把旧 chunk 的 \(a_i\) 再从仓库读回来重算（那就又回到「多读写」）。

**修正公式（本讲核心技巧之一）**：

\[
s_2 = s_1\cdot e^{d_1-d_2} + \sum_{i=N+1}^{2N} e^{a_i-d_2}.
\]

![把 s1 乘上 e^{d1-d2} 的代数消元](slides/31_rescale_proof.webp)

**为什么这样就对了**：把 \(s_1=\sum_{i=1}^{N}e^{a_i-d_1}\) 代入，

\[
s_1\cdot e^{d_1-d_2}=\sum_{i=1}^{N}e^{a_i-d_1}\cdot e^{d_1-d_2}=\sum_{i=1}^{N}e^{a_i-d_2},
\]

于是

\[
s_2=\sum_{i=1}^{2N}e^{a_i-d_2}.
\]

也就是：**不回头读旧资料**，只靠一个 \(e^{d_1-d_2}\) 因子，把「以 \(d_1\) 为准的旧和」改成「以 \(d_2\) 为准的旧和」。若 \(d_2=d_1\)，因子为 1，公式仍然成立。

### 7.4 推广到第 k 个 chunk，直到最后一块

![第 k 个 chunk 的一般式](slides/32_chunk_k_general.webp)

对第 \(k\) 块（课堂指数范围写法以投影片为准）：

\[
d_k=\max(d_{k-1},\ \max_{\text{chunk }k} a_i),
\]

\[
s_k = s_{k-1}\cdot e^{d_{k-1}-d_k} + \sum_{i\in\text{chunk }k} e^{a_i-d_k}.
\]

扫到最后一块 \(B\) 时：

- \(d_B=a_{\max}\)；
- \(s_B=\sum_{i=1}^{L}e^{a_i-a_{\max}}\)，即 Safe Softmax 的分母。

然后再扫一趟（或在简化叙事中接著做）：用已知的 \(D=a_{\max}\)、\(S=s_B\)，逐 chunk 算 \(\hat a_i=e^{a_i-D}/S\)。

![简化版效果：多次读写变成约两次](slides/33_two_passes_ahat.webp)

**简化版成果**：原本「找 max / 算 exp / 求和 / 相除」对仓库的多趟折磨，可收敛成大约 **两次**把 \(a_i\) 从仓库搬上来的量级，就能得到 \(\hat a_i\)。  
但这**还不是完整 Flash Attention**。

---

## 8. 完整版 Flash Attention：跳过 Â，一步算出 O

### 8.1 灵魂拷问：一定要先算出 Â 才能得到 O 吗？

![一步到位：直接冲著最终 O](slides/34_skip_ahat_get_o.webp)

完整 Flash Attention 的关键问题：

> **是否必须先把 attention weight \(\hat a\) 真的算出来、写回，才能做对 V 的 weighted sum？**

答案：**不必**。它可以在过程中**从不物质化完整的 \(\hat a\)**，却直接得到与「先 Â 再加权」**理论上等价**的输出 \(o\)。

工程后果：若你用 Hugging Face 等框架，并选择 Flash Attention 路径，有时去抓 `attentions` / attention matrix 会**报错或拿不到**——不是模型坏了，而是这条实作路径根本没把权重矩阵存出来。

### 8.2 第一个 chunk：连 V 一起读，先用「错的权重」算出 o1

![Q、K、V 同时上工作台，先算 o1](slides/35_one_step_o1.webp)

对 chunk 1：

1. Q 与该块 K 做 dot product，得块内 \(a_i\)；
2. \(d_1=\max_{\text{chunk }1}a_i\)，\(s_1=\sum e^{a_i-d_1}\)；
3. **立刻**把该块 \(V\) 搬上来，算

\[
o_1=\sum_{i=1}^{N}\frac{e^{a_i-d_1}}{s_1}\,v_i.
\]

此时权重**两处都错**：

- 分子用的不是全局 \(a_{\max}\)；
- 分母只 sum 了前 \(N\) 项，不是全长 \(L\)。

策略依然是：**将错就错，后面再修。**

### 8.3 第二个 chunk：同时修正 s 与 o

![修正 o 与 s 的示意](slides/36_fix_o_s.webp)

更新 \(d_2\)、并用与简化版相同方式得到更合理的 \(s_2\) 之后，本块用「新权重」对 V 加权；对**旧的 \(o_1\)** 则做：

\[
o_1 \;\leftarrow\; o_1\cdot\frac{s_1}{s_2}\cdot e^{d_1-d_2}.
\]

直观：

- 乘 \(s_1/s_2\)：把旧分母换成新分母；
- 乘 \(e^{d_1-d_2}\)：把旧指数基准从 \(d_1\) 换成 \(d_2\)。

修完再加本块贡献，得到的 \(o_2\) 等价于：

\[
o_2=\sum_{i=1}^{2N}\frac{e^{a_i-d_2}}{s_2}\,v_i
\]

（仍可能还不是最终全局正规化，但比 \(o_1\) 更接近；继续 chunk 下去会被修到正确。）

### 8.4 第 k 块与最后一块：一般更新式

![第 k 块完整更新（含 o）](slides/37_chunk_k_full.webp)

课堂投影片上的精神可写成（指数范围以屏幕为准）：

\[
\begin{aligned}
d_k &= \max(d_{k-1},\max_{\text{chunk }k}a_i),\\
s_k &= s_{k-1}\,e^{d_{k-1}-d_k}+\sum_{i\in\text{chunk }k}e^{a_i-d_k},\\
o_k &= o_{k-1}\cdot\frac{s_{k-1}}{s_k}\cdot e^{d_{k-1}-d_k}
      +\sum_{i\in\text{chunk }k}\frac{e^{a_i-d_k}}{s_k}\,v_i.
\end{aligned}
\]

![最后一块后得到最终 O](slides/38_final_o.webp)

到第 \(B\) 块结束：

- \(d_B=a_{\max}\)，\(s_B\) 为正确分母——但你**根本不需要输出它们**；
- 你要的是 \(o_B=\sum_{i=1}^{L}\hat a_i v_i\)，而 \(\hat a_i\) 在过程中**从未完整写出**。

**精神口诀**：**前面算错没关系，后面总能修正回来；真正 care 的是最终 \(o\)。**

讲者说明：课堂是直觉版推导；助教讲解与作业会有更细的实作／多 query 版本。

---

## 9. Colab 实作：数值正确性与加速倍数

![范例程式投影片与 Colab 连结](slides/39_colab_link.webp)

范例笔记本：  
`https://colab.research.google.com/drive/1KoeKKIXSXI9b-pYg0kun3-uLQkP6p_hC?usp=sharing`

### 9.1 确认 GPU：A100 80GB 是「仓库」

![确认 GPU 环境](slides/40_colab_gpu.webp)

课堂现场 Colab 分到 **A100，memory 80GB**。讲者特别纠正语感：

- **80GB = 仓库（HBM）容量**；
- **工作台（SRAM）仍然很小**（口播举例：常只有十几 MB 量级）。

### 9.2 用 PyTorch SDPA 切换 Naive vs Flash

![实作 Naive / Flash 两个函式](slides/41_naive_vs_flash_fn.webp)

两者都呼叫 PyTorch 的 **`scaled_dot_product_attention`**，吃 Q、K、V；`causal=True` 表示语言模型只看前面（非双向）。

**真正差在后端选择**：

- **Naive**：强制走 **math** 路径（一般直觉算法）；
- **Flash**：走 **Flash Attention** 路径。

**关键工程事实**：

- **若不做特别设置，SDPA 往往预设就用 Flash Attention**；
- 所以「一般跑 Transformer、没特别折腾」时，**你多半已经在用 Flash Attention**；
- 反而要测 Naive，需要**刻意关掉** Flash／指定 math。

### 9.3 数值正确性：最大差异约 1e-7

![初始化 QKV：B=4, H=8, L=256, D=64](slides/42_numeric_check.webp)

玩具设定（随机 QKV，不绑定真实模型，只在意计算）：

- Batch \(B=4\)
- Heads \(H=8\)
- Sequence length \(L=256\)（讲者说相对短，真实应用常更长）
- Head dim \(D=64\)

分别得到 `out_naive` 与 `out_flash`，比较最大绝对差：

![数值差异结果数量级约 1e-7](slides/42b_numeric_result.webp)

- 画面输出：**最大差异 ≈ \(8.34\times10^{-7}\)**（口播说约 \(10^{-7}\)）；
- 不会是 bitwise 完全相同（运算次序／kernel 不同），但差异极小，**实务上可视为同一结果**。

### 9.4 Benchmark：随长度拉长，加速可到约 9×

![benchmark_attention：warmup 与 repeat](slides/43_benchmark_fn.webp)

`benchmark_attention` 重点：

- 用 GPU 事件／同步来计时（毫秒）；
- **`warmup`**：正式计时前先跑，让 library／kernel 载入；讲者说 Colab 背后排程不明，warmup 很重要；示范为加速只 warmup 1 次，可自行加；
- **`repeat`**：同一设定跑多次再平均，越多次越稳。

扫描长度 64、128、…、**4096**，比较 Naive vs Flash：

![加速表：4096 时约 9.49×](slides/44_speedup_table.webp)

课堂画面表格（Params: B=4, H=8, D=64；单位 ms）：

| Seq Len | Naive (ms) | Flash (ms) | Flash Speedup |
| ---: | ---: | ---: | ---: |
| 64 | 1.11 | 0.21 | 5.19× |
| 128 | 1.35 | 0.50 | 2.69× |
| 256 | 6.77 | 1.41 | 4.81× |
| 512 | 24.42 | 4.91 | 4.97× |
| 1024 | 94.06 | 14.30 | 6.58× |
| 2048 | 369.78 | 45.64 | 8.10× |
| **4096** | **1605.56** | **169.17** | **约 9.49×** |

口播总结：在示范条件下，**光靠减少搬运，加速可到约 8～9 倍**；代价主要是演算法复杂与少量额外修正运算，**瑕不掩瑜**。

---

## 10. 真正语言模型上的测速与 OOM

![改用真正语言模型测试](slides/45_yi_model.webp)

玩具 QKV 之后，课堂改用真实模型（口播：**Yi-34B**；并说换别的模型趋势也类似）经 Hugging Face **`pipeline`** 测试。

### 10.1 eager = 不用 Flash；预设常已是 Flash

![pipeline eager 与 sdpa 设定](slides/46_pipeline_eager.webp)

- **`pipeline` + eager**：Attention implementation 设成 **eager** ⇒ **不用 Flash Attention**；
- 名称「eager」是著急的意思，这里就记成「非 Flash 路径」；
- **不做特别设置时，预设往往已是 Flash**；要关掉才需显式设置。

测试方式：输入很长的 prompt，**只生成 1 个新 token**（`max_new_tokens=1`），比较延迟。

### 10.2 序列不够长时：Flash 几乎看不出加速

把一句英文说明反复 **\*100**，得到约 **7300 字元／口播约 7300 token 量级的输入**（以课堂 print 与口播为准）。

![短序列：Naive 约 0.15 秒](slides/47_short_seq.webp)

- 口播／画面：不用 Flash 时约 **0.15 秒**；
- 换 Flash（`pipe_sdpa`）也**快不了多少**。

**原因**：真实 LM 耗时不只 Attention，还有大量 **FFN**、embedding、detokenize 等；**sequence 短时，Attention 不是唯一瓶颈，Flash 的收益被淹没**。

### 10.3 拉长到约 7 万 token：约 2.0s → 1.3s

改成反复 **\*1000**（口播约 **7 万 token**）：

![较长序列：Naive 约 2.2 秒量级](slides/48_long_seq_speedup.webp)

- 不用 Flash：约 **2 秒**（画面一次跑出约 **2.20s**；口播说「两秒」）；
- 使用 Flash：约 **1.3 秒**（画面一次约 **1.2688 s**）。

![Flash 长序列结果（口播 1.3 秒）](slides/48b_flash_long.webp)

**关键点**：**序列够长时**，Flash Attention 的加速才明显。

### 10.4 再拉到约 73 万 token：仓库爆掉（CUDA OOM）

再改 **\*10000**（口播约 **73 万 token**）：

![CUDA out of memory：HBM 仓库爆了](slides/49_oom.webp)

出现 **`CUDA out of memory`**。讲者澄清：

- 爆的是**仓库（HBM）**，不是工作台 SRAM；
- 仓库再大也有上限；sequence 极长时仍可能撑爆。

**为什么超长序列会把仓库撑爆？** → **下一堂课 KV Cache** 再讲（本影片在此收束）。

画面中一次 OOM 细节（以该帧为准）：尝试再配置约 **15.74 GiB**，而 GPU 总容量约 **79.25 GiB**、当下空闲约 **14.79 GiB**，行程已占用约 **64+ GiB**——符合「仓库见底」的故事。

---

## 11. 工程经验

1. **先问代价再谈加速**  
   改变 Attention？要重训？多占显存？多算力？Flash Attention 的卖点是：**结果等价 + 随插即用 + 主要代价是实作复杂度与少量修正运算**。

2. **记忆体层次决定算法形状**  
   把 HBM 当仓库、SRAM 当工作台：能上工作台的运算都「很快」，**跨仓库搬运才贵**。Flash Attention 本质是 **IO-aware / tiling + online softmax 修正**。

3. **工作台禁放与 \(L\) 同阶的缓冲**  
   设计 kernel／手写 Attention 时，不要假设「整排 \(a_i\) 或整张 Attention matrix 能留在 fast memory」。

4. **Online 修正因子 \(e^{d_{\text{old}}-d_{\text{new}}}\) 是灵魂**  
   用它在不重读旧 chunk 的前提下，把旧的 sum／旧的部分输出「改口」到新的 max 基准；完整版对 \(o\) 还要再乘 \(s_{\text{old}}/s_{\text{new}}\)。

5. **完整 Flash Attention 可不物质化 Attention 权重**  
   分析可视化 attention map 时，若框架报「没有 attentions」，可能是走了 Flash 路径——改配置或换实作路径，而不是怀疑模型没算 Attention。

6. **PyTorch 使用者：SDPA 预设常已是 Flash**  
   要用 Naive 对照，需显式走 math／关掉 flash；不要以为「我没写 FlashAttention 就没在用」。

7. **Benchmark 要 warmup、要 `cuda.synchronize`、要够长的序列**  
   短序列上 LM 端到端看不出差异；toy SDPA microbench 在长 \(L\) 上才容易看到接近一个数量级的加速。

8. **80GB 显存 ≠ SRAM 变大**  
   广告上的 GPU memory 几乎都指 HBM；SRAM 仍然很小。OOM 时先分清是不是 HBM 被 KV／活化值撑爆。

9. **Flash 不是万能的长上下文解法**  
   它大幅减少 Attention 计算的中间写回，但超长生成仍可能因 **KV 等常驻仓库的状态** 把 HBM 撑爆——这正是下一讲 KV Cache 主题。

10. **作业／助教材料**  
    课堂推导是单 query 直觉版；多 query、更严谨的 tiling 与作业实作以助教说明为准。Speculative Decoding 虽本讲不教，但作业仍可能要求。

---

## 12. 数字核对与口播勘误

| 项目 | 口播／字幕 | 画面或讲义 | 笔记采纳 |
| --- | --- | --- | --- |
| 影片长度 | — | 约 49:39 | 以 YouTube 为准 |
| 论文年份 | 2022 | arXiv:2205.14135 | 一致 |
| A100 容量 | 仓库 80GB；工作台十几 MB | Colab 显示 A100 大量 RAM；OOM 帧总容量约 79.25 GiB | 采口播概念 + OOM 帧细节 |
| Toy 形状 | B=4, H=8, L=256, D=64 | 画面一致 | 一致 |
| 数值差 | 约 \(10^{-7}\) | 画面 **8.34e-7** | **以画面为准** |
| Microbench 加速 | 约 8～9 倍（\(L=4096\)） | 表上 **9.49×**（1605.56→169.17 ms） | **以表格为准**，口播为约数 |
| 短序列 LM | 约 0.15 秒，Flash 差不多 | Naive 画面约 **0.1508 s** | 一致 |
| \*1000 长序列 | 约 2 秒 → 1.3 秒 | Naive ≈**2.20 s**；Flash ≈**1.2688 s** | **以画面为准**（口播为约数） |
| \*100 / \*1000 / \*10000 | 7300 / 7 万 / 73 万 token | 字元长度 print 与口播混用「字元／token」 | **以口播 token 叙事理解趋势**；精确 tokenization 依模型 tokenizer，笔记不臆造 |
| 真实模型名 | Yi-34B | 下载过程画面未全程定格清晰 | **采口播 Yi-34B**；换模型趋势类似 |
| 字幕公式下标 | 偶发 `S_\{{}k-1}` 等乱码 | 投影片为 \(S_{k-1}\) 等 | **以屏幕为准** |
| 「math 的 figure」 | 字幕用词 | 实为 SDPA backend／flag（math vs flash） | 记成 **math 路径**，不以字幕用词为 API 名 |

官方 `inference.pdf` 文末总表对 Flash Attention 的归纳（与本讲口播一致，供对照；完整表含 KV 等列属后续讲次）：

- 做法：**少搬资料**；
- 是否改变原有 Attention：**否**；
- 是否需要训练模型：**否**；
- 其他代价：**一点额外运算 + 一点点烧脑**。

---

## 13. 本讲收束

本影片讲完后你应能回答：

1. 为什么 Attention 在 GPU 上常是 **memory-bound**，而不是「小精灵算不过来」；
2. Naive Softmax／weighted sum 为何导致对 **HBM 多次读写**；
3. **Online softmax** 如何用 \(e^{d_{\text{old}}-d_{\text{new}}}\) 在不重读旧 chunk 的情况下维护正确的和；
4. **完整 Flash Attention** 如何把同样技巧用在输出 \(o\) 上，从而 **跳过物质化 \(\hat a\)**；
5. 为何日常框架里你可能「已经在用 Flash」，以及为何短序列端到端看不出加速、极长序列仍可能 **HBM OOM**。

**下一讲预告**：仓库为何在超长生成时被撑爆——**KV Cache**（同系列 2/2）。

---

*课堂截图取自 YouTube 影片画面；公式与术语并与官方 inference 讲义核对。Speculative Decoding 请见讲者 2024 相关旧课；本 zip 不含原始影片、完整字幕档与官方 PDF。*
