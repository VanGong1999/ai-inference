# 加快语言模型生成速度 (2/2)：KV Cache

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `fDQaadKysSA`](https://www.youtube.com/watch?v=fDQaadKysSA)（约 38:33）  
> **课程页**：[NTU ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php)  
> **官方投影片**：[inference.pdf](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/inference.pdf)（与 1/2 Flash Attention 同一份；本讲对应 KV Cache 及后续变形／跨对话 Cache 段落）  
> **系列前半**：加快语言模型生成速度 (1/2)：Flash Attention（仓库／工作台、少搬资料）；本文件可独立阅读本讲内容。

**字幕说明**：YouTube `zh-TW` 列在 **Available automatic captions**（自动字幕／ASR）。公式、表格数字、模型规格**以课堂画面与官方讲义为准**；口播与画面不一致处见文末「数字核对与口播勘误」。

**范围**：本影片实际讲到的内容——KV Cache 原理与显存压力、MQA／GQA、MLA、Sliding Window、Streaming LLM、Pruning KV Cache、跨对话／Prompt Caching，以及总结表中对 Speculative Decoding 的对照（细节指路旧课／作业）。不含另开的 Speculative Decoding 专讲全文。

---

## 目录

1. [开场：Cache 与「钱」](#1-开场cache-与钱)
2. [Prefill／Decode 与 KV Cache 在算什么](#2-prefilldecode-与-kv-cache-在算什么)
3. [为什么 KV Cache 会撑爆「仓库」（HBM）](#3-为什么-kv-cache-会撑爆仓库hbm)
4. [Gemma 2 实算：每 token 要吃多少记忆体](#4-gemma-2-实算每-token-要吃多少记忆体)
5. [Multi-Query Attention 与 Grouped-Query Attention](#5-multi-query-attention-与-grouped-query-attention)
6. [Multi-Head Latent Attention（DeepSeek）：压缩却几乎不解压](#6-multi-head-latent-attentiondeepseek压缩却几乎不解压)
7. [Sliding Window Attention](#7-sliding-window-attention)
8. [Streaming LLM：窗口外还要留住开头 token](#8-streaming-llm窗口外还要留住开头-token)
9. [Pruning KV Cache：丢掉没人 attend 的 K／V](#9-pruning-kv-cache丢掉没人-attend-的-kv)
10. [跨对话的 Cache 与 Prompt Caching（跟钱有关）](#10-跨对话的-cache-与-prompt-caching跟钱有关)
11. [结论总表与 Speculative Decoding 对照](#11-结论总表与-speculative-decoding-对照)
12. [工程经验](#12-工程经验)
13. [数字核对与口播勘误](#13-数字核对与口播勘误)

---

## 1. 开场：Cache 与「钱」

![KV Cache 标题页](slides/01_title.webp)

本堂是「加快语言模型生成速度」的下半段，主题是 **KV Cache**。

**关键点**：

- Cache 的发音与英文 **cash（钱）**一样；
- 后面会看到它确实**跟计费／成本**有关（跨对话 Prompt Caching 的折扣）。

---

## 2. Prefill／Decode 与 KV Cache 在算什么

### 2.1 生成两段：Prefill 与 Decode

![语言模型如何生成总览](slides/02_generation_overview.webp)

回顾生成流程：人类 Prompt 进入模型，模型做文字接龙（例：「李宏毅几班」→「大」→「金」→结束符）。整段可看成：

- **Prefill**：一次吃进较长的输入 sequence；
- **Decode**：之后**一个一个**吐出新 token，并把新 token 再当输入。

![标示 Prefill](slides/03_prefill_label.webp)

### 2.2 Prefill：算出整段的 Q／K／V 并做 Attention

![Prefill 时多个位置的 Attention](slides/04_prefill_attn.webp)

假设 prompt 有 3 个 token，各得到 \(Q,K,V\)：

- \(q_1\) 与 \(k_1\) 算 weight，乘 \(v_1\) 得 \(o_1\)；
- \(q_2\) 与前面的 key 算 weight，对 \(v_1,v_2\) 加权得 \(o_2\)；
- \(q_3\) 同理得 \(o_3\)。

**\(q_1,q_2,q_3\) 这三路输出可以平行算**。算完后：

- **丢掉 Q**（之后用不到旧的 query）；
- **把 \(k_1\ldots k_3\)、\(v_1\ldots v_3\) 存下来**。

![把 K 与 V 存成 KV Cache](slides/05_kv_cache_store.webp)

**把已经算出来的 K 与 V 存下来，就叫 KV Cache。** 概念本身非常单纯。

### 2.3 Decode：新 token 只算自己的 QKV，重用旧的 K／V

![Decode 时用 cache 里的 K／V](slides/06_decode_with_cache.webp)

模型生出第 4 个 token 后，它会变成新输入，得到 \(q_4,k_4,v_4\)。

若每次都把「前面全部 token + 新 token」重跑一遍、**重算旧的 K／V**，会非常耗时（要把输入再乘 transformation matrix）。

有了 KV Cache：

- \(q_4\) 直接与已存的 \(k_1\ldots k_3\) 以及新的 \(k_4\) 做 Attention；
- 再对 \(v_1\ldots v_4\) 做 weighted sum 得到输出；
- 第 5 个 token 同理：只算 \(q_5,k_5,v_5\)，前面的 K／V **不必重算**。

**关键点**：**Q 不用 cache；只有 K 与 V 要 cache。** 目的是省下重复投影与重复计算的时间。

---

## 3. 为什么 KV Cache 会撑爆「仓库」（HBM）

![HBM 仓库与 SRAM 工作台](slides/07_hbm_sram.webp)

承接上半堂的比喻：运算在小**工作台（SRAM）**上很快，但资料主要躺在大**仓库（HBM）**。大家常以为仓库很大、什么都放得下。

![仓库被 KV Cache 撑爆的示意](slides/08_warehouse_explode.webp)

**KV Cache 却可以直接把你以为很大的仓库撑爆。** 原因至少两个：

1. **每个输入／输出 token 都要再存一组 K／V**；sequence 一长，cache 线性变长。  
2. **不是只有一组 K／V**：标准是 **Multi-Head Attention**，很多个 head，每头各有自己的 K／V。

![单一 head 的一长排 K／V](slides/09_single_head_kv.webp)

![Multi-Head：多排 K／V 同时要存](slides/10_multihead_kv.webp)

---

## 4. Gemma 2 实算：每 token 要吃多少记忆体

![Gemma 2 架构表](slides/11_gemma2_table.webp)

以 **Gemma 2** 文件中的表格为例（课堂聚焦 **27B**）：

- **46 layers**；
- Attention 标成 **GQA（Grouped-Query Attention）**（稍后细讲；计算时先「假装」成一般 multi-head 来估上限压力）；
- 表上 **Num heads = 32**，**Num KV heads = 16**，**Head size = 128**（27B）。

![每 token KV Cache 位元组计算](slides/12_kv_memory_calc.webp)

课堂画面公式（以屏幕为准）：

\[
\begin{aligned}
&\text{Each token:}\\
&46\ (\mathrm{layers})\times 32\ (\mathrm{heads})\times 128\ (\mathrm{dim})\\
&\quad\times 2\ (\mathrm{FP16\ bytes})\times 2\ (\mathrm{K\ and\ V})\\
&= 753664\ \mathrm{bytes}\ (\approx 736\ \mathrm{KB},\ 0.72\ \mathrm{MB})
\end{aligned}
\]

听起来「一个 token 不到 1MB」似乎不大——但那只是**一个 token**。

若用 **A100 80GB** 几乎全给 KV Cache：大约只能撑 **约 114k tokens（约十万级）**。

**关键点**：很多应用对 context 的需求**远超过十万**；sequence 太长时就会 **CUDA Out of Memory**——不是工作台爆了，是**仓库（HBM）爆了**。

为了让仓库「多撑久一点」，后面出现各式变形与压缩／裁剪技巧。

---

## 5. Multi-Query Attention 与 Grouped-Query Attention

### 5.1 Multi-Query Attention（MQA）

![标准 Multi-Head：每 query 一组 K／V](slides/13_mha_diagram.webp)

传统 Multi-Head：多个 query，**各配自己的 K／V** → cache 很肥。

![Multi-Query：所有 query 共用一组 K／V](slides/14_mqa_diagram.webp)

**Multi-Query Attention** 的想法：

- 仍可有**多个 Query**；
- 但**所有 Query 共用同一组 K／V**。

因为 **只有 K／V 会进 cache，Q 不进 cache**，减少 K／V 组数就能直接瘦身仓库占用。

![MQA 示意再强调共享](slides/15_mqa_clear.webp)

**实务问题**：纯 MQA 的表现往往**不好**（文献上可能明显伤害能力）。

### 5.2 Grouped-Query Attention（GQA）

![GQA：介于 MHA 与 MQA 之间](slides/16_gqa_diagram.webp)

**Grouped-Query Attention**＝MHA 与 MQA 的折衷（Gemma 表上的 GQA）：

- 仍保留**多组** K／V；
- 但每一组 K／V **服务多个 Query**（例：4 个 query、2 组 KV，每组服务 2 个 query）。

看起来像「有 4 个 query 的 multi-head」，但 cache 只存 2 组 KV。

![GQA 与知名模型](slides/16b_gqa_llama.webp)

**为什么是「多 query 共享 KV」，而不是「多 KV 共享 query」？**

- 若不理解 KV Cache，两种对称操作看起来都「像一种简化」；
- **真正动机是 cache**：只有 K／V 要存，所以要减少的是 **KV 的组数**。

**关键点**：GQA 在 **LLaMA、Gemma** 等知名模型中广泛使用；它**会改变原来的 Attention 计算**，且通常需要在**训练时就做成这种架构**（不能随便拿现成 MHA 模型「改开关」就变 GQA）。

---

## 6. Multi-Head Latent Attention（DeepSeek）：压缩却几乎不解压

### 6.1 想法：把多组 K／V 压成低维向量再进仓库

![MLA 相关示意／标题](slides/17_mla_title.webp)

**Multi-Head Latent Attention（MLA）**（DeepSeek 使用；论文见画面／讲义 arXiv:2405.04434）：

- 不要把多组完整 K／V 都塞进仓库；
- 改存**压缩后的低维向量**（课堂用桃红色小向量表示，记为 \(c\)）。

做法直觉：在 \(x\to\) 多组 K／V 的路径中加 **bottleneck**：

\[
x \xrightarrow{W} c\ (\text{低维}) \xrightarrow{\text{多组 transform}} \{k\},\{v\}
\]

这需要在**训练时**就教会模型走这条压缩路径。

![压缩成 latent](slides/18_mla_compress.webp)

![多个 token 的 latent](slides/19_mla_latents.webp)

### 6.2 神妙处：算 Attention 时不必把整段 C 都解压回多组 K／V

直觉担心：仓库只存 \(c\)，算 Attention 时是不是还要把每个 \(c\) **解压**回多组 K／V？若真如此，省下的 cache 空间会被巨量解压算力吃掉，KV Cache 优势大打折扣。

**MLA 的神奇处：可以在不解压（或不对整段 sequence 反复解压）的情况下完成等价运算。**

![解压路径示意](slides/20_mla_expand.webp)

### 6.3 分数：把 \(W_k\) 吸到 Query 一侧

![k = W_k c](slides/21_mla_wk.webp)

若解压：\(k = W_k c\)，则

\[
a = q^\top k = q^\top (W_k c) = (W_k^\top q)^\top c.
\]

令 \(q' = W_k^\top q\)，则

\[
a = {q'}^\top c
\]

也就是：**在压缩维度上直接做 dot product**，与「先解压再点积」**等价，不是近似**。

![Q 与各 c 互动](slides/22_mla_q_c.webp)

**好处**：对 Q 做这次「吸收／压缩」**只跟当前 query 有关**，复杂度**不随 sequence 长度变成「每个过去 token 都解压一次」**；若改为对每个历史 \(c_i\) 解压，成本才会跟长度绑死。

![得到 a-hat 后](slides/23_mla_attn.webp)

### 6.4 加权求和：先对 C 加权，再解压一次

![a-hat 与 c](slides/24_mla_ahat_c.webp)

若 \(v_i = W_v c_i\)，则

\[
o = \sum_i \hat a_i v_i = \sum_i \hat a_i (W_v c_i) = W_v\Big(\sum_i \hat a_i c_i\Big).
\]

![把 W_v 提出来](slides/25_mla_wv_absorb.webp)

**关键点**：

- **不必**先把每个 \(c_i\) 解压成 \(v_i\) 再加权；
- 先在压缩空间对 \(c_i\) 做 weighted sum，**最后再乘一次 \(W_v\)** 即可。

![强调无需多次解压](slides/26_mla_no_decompress.webp)

文献上，这种改变有时**甚至略优于**原来的 Multi-Head Attention；但仍属**改变 Attention + 需要训练**的方法。

---

## 7. Sliding Window Attention

![Sliding Window 概念](slides/27_sliding_window.webp)

前面是改 K／V 的**数量／维度**；另一类是改 **Attention 范围**。

**Sliding Window Attention**：每次不要 attend 整段历史，只 attend 最近一个固定窗口（例如 **4096**）。

**好处**：KV Cache **有固定上限**，不会随无限历史线性膨胀。  
**代价**：每个 query 能看的范围变短，长依赖可能受损。

![窗口在序列上滑动](slides/28_sliding_window2.webp)

### 7.1 多层可「间接」看更远

![深度与感受野](slides/27b_swa_depth.webp)

问题也许没想像中致命：Transformer **很多层**。

- 第 \(L\) 层某个位置只看窗口内若干 key；
- 但那些位置的表示，在更早层已经聚合过更早的资讯；
- **层数越深，有效感受野越大**（取决于深度与窗口）。

### 7.2 实例

![Mistral 与 Sliding Window](slides/29_mistral_swa.webp)

- **Mistral 7B** 的某版本用过 Sliding Window。

![GPT-OSS：交错 SWA 与全 Attention](slides/30_gpt_oss_swa.webp)

- **GPT-OSS**（课堂称近年少数 OpenAI 释出的模型）：可采用 **一层 Sliding Window、一层完整 Attention** 交错，让部分层仍全看、部分层省 cache。

**训练与否**：总表标 **?**——可以为 SWA 特化训练，也可能有其他设定；以具体模型论文为准。

---

## 8. Streaming LLM：窗口外还要留住开头 token

![Streaming LLM](slides/31_streaming_llm.webp)

**Streaming LLM**（arXiv:2309.17453）：可以用 sliding window，但发现——

> 若 Attention 范围能**额外包含整个 sequence 最开头的几个 token**，表现往往就「没事了」。

更惊人的是：这招**甚至不必额外训练**——训练时未必特别教模型盯开头，但 **inference 时在窗口外加上最初几个 token**，sliding window 表现可大幅回升。

![PPL 随长度：Dense / Window / Streaming](slides/32_streaming_graphs.webp)

课堂图（横轴输入长度，纵轴 **perplexity，越小越好**；举 Llama-2-7B、Pythia 等）：

- **Dense Attention（完整）**：超过训练时看过的长度后，表现可能突然变差；
- **纯 Window Attention**：超过窗口后也瞬间变差；
- **Streaming LLM（窗口 + 开头 token）**：可变好很多，且能处理训练时没看过的更长输入。

### 8.1 为什么开头 token 这么关键？（Attention Sink）

先备：去年秋天机器学习导论第 3 讲最后约三分钟，有 visualize 模型很爱 attend 前几个 token。

原因直观：

- Softmax 权重**必须加总为 1**——每个 query **被迫**把质量分出去；
- 若「其实没什么好 attend 的」，模型常把质量**丢给第一个 token**当预设垃圾桶／锚点（attention sink）；
- **拿掉第一个 token**，模型像「世界崩坏」；**还给它**，行为又恢复。

![Attention sink 示意](slides/31b_streaming_sink.webp)

**关键点**：Streaming LLM = **局部窗口 + 保留初始 token（sink）**；可纯推理技巧，也可在训练时强化——原论文两种都试过。

---

## 9. Pruning KV Cache：丢掉没人 attend 的 K／V

![Scissorhands / H2O 等论文](slides/33_pruning_papers.webp)

另一条路：**直接把没用的 K／V 从 cache 删掉**（当它不存在）。

课堂引用 2023 经典：

- **Scissorhands**（arXiv:2305.17118）
- **H2O**（arXiv:2306.14048）

共同观察：

1. **多数 token 的 K／V 后来几乎没被 attend**——存著只是占仓库；  
2. **少数 token 反复吸走大量 attention**——这些才该留。

![Attention 热力图：多数位置很淡](slides/34_attention_heatmaps.webp)

图示在位置 178／228／278 检查历史 attention：多数区域很淡（没人看），少数位置很深（大家抢著 attend）。

**精神**：像仓库管理——一样东西一直没人领，过几天就丢掉。

![压缩倍率与任务表现](slides/35_pruning_accuracy.webp)

Scissorhands 结果（课堂口述）：有些任务上压缩到约 **5×（只留约 20% token 的 KV）**，表现仍接近；但后续文献指出，**很难的任务**上乱丢 KV 仍会掉点。因此「怎么 prune 最有效」后来论文满坑满谷——本讲不深入。

**总表定位**：改变 Attention；通常希望**不必重训**；做不好可能明显伤害能力。

---

## 10. 跨对话的 Cache 与 Prompt Caching（跟钱有关）

### 10.1 同一对话内 vs 跨对话

前面 KV Cache 多半指**同一轮生成**里重用历史 K／V。其实也可以**跨对话／跨请求**重用——前提非常严格。

![跨对话复制相同前缀的 KV](slides/36_cross_dialog_cache.webp)

例：

- 对话 A：「大家好我是**大**金」→ 已 cache 其 K／V；  
- 对话 B：「大家好我是**小**金」。

前五个 token「大家好我是」若完全相同，则这段前缀的 K／V **可以搬去新对话用**（数值本来就一样）。

### 10.2 只有相同前缀能共用；中间改一个字就全毁

![前缀不同则不能共用](slides/37_prefix_mismatch.webp)

「大／小」后面的「金」**不能**把上一句的「金」的 KV 拿来用：

- 每个 token 的 representation 取决于**它前面看过什么**；
- 前缀一变，后面所有 K／V 都变。

**规则**：**两个 sequence 只有相同 prefix（前缀）才能共用 KV；前缀中间插入／改动 → cache 全灭。**

### 10.3 商业 API 的 Cached Input 折扣

![Prompt Caching 定价与示意](slides/38_openai_prompt_caching.webp)

ChatGPT／Gemini／Claude／DeepSeek 等常有 **cache input／prompt caching** 折扣。课堂以 OpenAI 定价页为例（口播 **GPT-4o**）：

- 短 context 正常 input：约 **$2.5 / 1M tokens**；长 context 更高（口播约 **$5**）；
- **Cached input** 可打到约 **10% 价钱（十分之一）**。

为什么平台愿意？**Cache hit 时 K／V 几乎算好了**，边际计算成本低。

官方图示精神（画面）：

- 与 cache 中 sequence **只有尾部几个 token 不同** → 长前缀 **cache hit** → 打折；  
- 若在**最前面多插一个不同 token** → 前缀被破坏 → **cache miss** → 不打折。

参考：

- https://developers.openai.com/api/docs/guides/prompt-caching/  
- https://developers.openai.com/api/docs/pricing  

![Cache hit / miss 细节](slides/38b_cache_hit_miss.webp)

### 10.4 AI Agent：长 System Prompt 最容易 hit

![Agent 每次呼叫都带长 system prompt](slides/39_agent_system_prompt.webp)

对 Agent 说「你好」时，真正送给模型的常是：**超长 system prompt + 使用者句**。System prompt 往往长时间固定（名字、灵魂、目标、工具说明…）→ **高度可能 cache hit**。

![稳定内容放前面](slides/40_stable_prefix_tips.webp)

**为了折扣，system prompt 摆放有讲究**：

| 越前面（稳定） | 越后面（易变） |
| --- | --- |
| 有哪些工具、怎么用 | 日期时间 |
| 行为规范（如 `AGENTS.md`） | 可能变动的 skill 列表 |
| 身分／灵魂相关（`SOUL.md`、`IDENTITY.md`、`USER.md`、`MEMORY.md` 等较稳的部分） | 其余常改的附档 |

课堂举 Claude：工具列表偏前、**日期偏后**——日期一变就破坏整段 cache。社群也有讨论如何排列最省钱（讲义链到相关 issue）。

![Agent 档案顺序示意](slides/40b_agents_md.webp)

### 10.5 Prompt 写法：把变数移到后缀

![机票例句：变数前移 vs 后移](slides/41_flight_prompt_rewrite.webp)

例：

- 「帮我订从**台北到波士顿**的班机」vs「…从**旧金山到纽约**…」→ 共同前缀很短，hit 少；  
- 改成「帮我订从 x 到 y 的班机」+ 最后才写 `x=…, y=…` → **固定模板更长**，较可能拿到更长 cache、更省钱。

短句可能省得有限；**模板本身很长**时差很多。

### 10.6 实测：Agent 上可省很多钱

![Cache 策略成本论文图](slides/42_cost_paper.webp)

课堂引用约 **2026 年 1 月**实测论文（讲义连结以屏幕／PDF 为准，如 `arxiv.org/abs/2601.06007`）：在自建 Agent、多种 cache 策略、多模型上，**绿色 bar 表示 cost reduction**；在例如 **Gemini 2.5 Pro、GPT-4o** 上，至少可到 **约 50% 甚至更多**的花费节省（并常伴随 TTFT 改善）。这就是开头说 Cache「跟钱有关」的实证。

![成本／延迟长条图](slides/42b_cost_bars.webp)

---

## 11. 结论总表与 Speculative Decoding 对照

![结论表（系列方法对照）](slides/43_conclusion_table.webp)

![结论表完整版](slides/43b_conclusion_full.webp)

课堂用一页填完系列对照（含上半堂 Flash Attention）。整理如下（O＝是，X＝否，?＝视情况）：

| 方法 | 在做什么 | 改原 Attention？ | 要训练？ | 其他代价 |
| --- | --- | --- | --- | --- |
| **Flash Attention** | 少搬资料 | X | X | 一点额外运算＋一点烧脑 |
| **KV Cache** | 存已算好的 K／V | X | X | **占用仓库（记忆体）** |
| **Multi-query attention** | 多个 query 共享 K／V | O | O | 可能明显伤害能力 |
| **Grouped-query attention** | 分组共享 K／V | O | O | （折衷；广泛使用） |
| **Multi-head Latent Attention** | 压缩 K／V（可等价运算） | O | O | （文献上有时甚至更好） |
| **Sliding Window Attention** | 改变 attend 范围 | O | ? | 长依赖／感受野议题 |
| **Streaming LLM** | 窗口＋保留开头 token | O | ? | 可不训或可训 |
| **Pruning KV Cache** | 丢弃部分 K／V | O | X（通常期望） | 可能明显伤害能力 |
| **Speculative Decoding** | 小模型预言，大模型验证 | X（理论上） | X | 小模型仍耗额外套力 |

**Speculative Decoding**（本讲不展开）：过去录影已讲；作业会要求读原论文理解「理论上为何不改 Attention」。随插即用，代价是**额外小模型算力**。

---

## 12. 工程经验

1. **KV Cache 极简单，却是长上下文的第一撞墙点**  
   省的是「重算 K／V」的时间；付出的是 **HBM 随 token 线性膨胀**。OOM 时先问是不是 cache 把仓库塞满。

2. **只 cache K／V，不 cache Q**  
   任何「为了省显存而改 Attention」的设计，优先砍的是 **KV 的组数或维度**，不是 query 头数——这也解释了为何是 MQA／GQA 而不是对称的「多 KV 共 Q」。

3. **估显存要用「每 token × 层 × KV 头 × 维度 × dtype × 2」**  
   先用规格表算每 token 成本，再除以可用 HBM，得到粗略 token 上限（还要扣模型权重与活化值）。

4. **GQA／MLA 是训练期架构决策；Streaming／部分 Pruning 可以是推理技巧**  
   选模型时看它是否原生 GQA／MLA／SWA；上线后还能做 prompt caching、sink token、KV prune 等。

5. **MLA 的教训：压缩不等于「每次都解压」**  
   能把投影吸到 Q 侧、把 \(W_v\) 提到加权之后，才能真的省算力。

6. **长上下文不等于「永远 dense attend」**  
   Sliding window、交错层、Streaming sink，都是在 **能力与 cache 上限**之间妥协；感受野可靠深度补。

7. **Attention sink：别轻易丢开头 token**  
   窗口再怎么滑，保留初始 token 常常是低成本高收益。

8. **Pruning 有用但不是万能**  
   简单任务上丢 80% KV 也可能看似无感；难任务与安全关键路径要更保守，并跟进更新式的 prune 策略。

9. **Prompt Caching＝把「前缀稳定性」当成成本工程**  
   稳定段放前、变动段放后；日期／用户变数后置；可重写模板拉长共同前缀。Agent 的 system prompt 几乎是为这件事而生。

10. **Cache 跟钱真的有关**  
    API cached input 可到约一折；论文实测 Agent 场景五成以上成本下降并非夸饰——值得写进 Agent 工程 checklist。

11. **总表思维：先分清「改没改 Attention／要不要训／代价是什么」**  
    Flash 与 KV Cache 是少有的「不改结果、可随插」组合；其余多半在近似、架构或显存策略上取舍。

---

## 13. 数字核对与口播勘误

| 项目 | 口播／自动字幕 | 画面或讲义 | 笔记采纳 |
| --- | --- | --- | --- |
| 影片长度 | — | 约 38:33 | YouTube |
| Gemma 27B heads | 口播「先假设 **30** 个 head」 | 表：**Num heads=32**，**KV heads=16**；算式用 **32** | **以画面公式 32 为准**；口播 30 为口误／约数 |
| 每 token 大小 | 736 KB、0.72 MB | \(46\times32\times128\times2\times2=753664\) bytes | 一致 |
| A100 容量 | 约 114k tokens | 画面 About 114k | 一致 |
| GQA 动机 | 多 query 共享 KV | 画面与口播一致 | 一致 |
| MLA 论文 | DeepSeek | arXiv:2405.04434（讲义） | 以讲义连结为准 |
| Streaming LLM | 可不训练 | arXiv:2309.17453 | 一致 |
| Scissorhands / H2O | 2023 | 2305.17118 / 2306.14048 | 一致 |
| Prune 比例 | 压 5 倍、留约 20% | 图表口述 | 采口播数量级 |
| GPT 定价例 | GPT-4o；$2.5／$5；cached 约 1/10 | 定价页画面（模型名以官网当下为准） | **精神以口播＋官网为准**；截图若显示其他型号名称勿死背 |
| 成本论文 | 「今年 1 月」；Gemini 2.5 Pro、GPT-4o 上 ≥50% | 讲义 arXiv 以屏幕为准（如 2601.06007） | 趋势采口播；连结以 PDF／画面 |
| 自动字幕 | 偶有专有名词误差 | — | **以屏幕为准** |

---

## 本讲收束

读完应能回答：

1. Prefill／Decode 下 KV Cache 存什么、为什么不存 Q；  
2. 为何 Multi-Head 会长爆 HBM，如何用 Gemma 规格粗算；  
3. MQA／GQA／MLA／SWA／Streaming／Pruning 各自如何「让仓库多撑久一点」，以及是否改 Attention、是否要训练；  
4. 跨请求 Prompt Caching 为何要求**前缀不变**，以及 Agent system prompt 如何排序才省钱；  
5. 系列方法在结论表上的位置，以及 Speculative Decoding 在本讲仅作对照、细节见旧课／作业。

*课堂截图取自 YouTube 影片；规格与公式并与官方 inference 讲义核对。本 zip 不含原始影片、完整字幕与官方 PDF。*
