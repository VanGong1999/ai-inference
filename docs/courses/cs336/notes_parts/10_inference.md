# 第 10 讲：Inference（从算力强度到 KV cache、投机采样与 PagedAttention）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和可执行讲义里的检查框数字已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/10/` 下，正文用相对路径 `../slides/10/文件名.jpg`。本讲是 Percy 的可执行讲义（`lecture_10.py`）录屏，抽帧里绝大多数是干净的白底讲义；开头有少量讲者画面，正文只嵌入讲义页。不要把 752 张 unique 抽帧全部塞进正文。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 10: Inference** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 25 分 30 秒**（Invidious `lengthSeconds=5130`） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 11 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=EfM546A79aM |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的可执行 `lecture_10.py`。笔记只写视频里真正讲到或屏幕上出现的内容，源码仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。最后一条官方 cue 约在 `t=5121`。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。检查框里的延迟被四舍五入到小数点后四位秒（例如 0.0080），笔记按屏幕写，并在需要时补上未四舍五入的毫秒。
- 几处口播 / ASR 需要记下：把 vLLM 说成 / 转写成 “VLM”，把 SGLang 说成 “SG Lang”，把 agentic 转写成 “a genetic”，把 einops 说成 “ienops”，把 HBM 说成 “HPM”，把 KV 说成 “KB”，把 matmul 转写成 “MAmmoTH”，把 arithmetic intensity 转写成 “aromatic intensity”。约 20:00 有学生指出 GQA 记号：屏幕写 `N = K G`（heads split across K groups），学生认为 **K 应是 group 数、G 是每组头数**，Percy 当场同意「回头改」。

## 1. 推理为什么突然变得这么重要

上一讲 Tatsu 讲了 scaling law 基础，这一讲先岔开讲推理：模型已经训好，给你 prompt，要又准又快地给出 response。课表上推理只有一讲，但重要性在涨。它出现在实际使用（聊天、代码补全、智能体、批量数据处理）、需要生成的评测，以及强化学习（采样大量 generation 再打分）里。

训练是一次性成本，推理是每天都要付的重复成本。屏幕 / 口播给出的对照是：

- OpenAI 据估计每天处理约 **8.6 万亿（8.6T）tokens**；
- 作为参照，今年早些时候发布的 **DeepSeek v4** 训练用了 **32T tokens**。

口播算了一笔账：按这个量级，OpenAI **不到四天** 产生的 token（因而至少是那份算力）就赶上 DeepSeek v4 的训练总量。前沿模型训练可能会用更多 token，但推理产生的 token 仍然只会更多。

![推理出现在何处；OpenAI 8.6T/天 vs DeepSeek v4 的 32T 训练](../slides/10/10-00-03-05.webp)

**图：`10-00-03-05.jpg`（00:03:05）。** 屏幕原文是 *OpenAI processes ~8.6T tokens per day*，以及 *DeepSeek v4 was trained on 32T tokens*，链接指向 Hugging Face 上的 `DeepSeek_V4.pdf`。黄条强调智能体：query → internal trace → output for human，生成的 token 数可以不受限制地增长。


更重要的是场景变了。聊天机器人时代，大部分 token 是给人读的，人是瓶颈，推理快到某个点就「够了」。智能体时代是：查询进来 → 内部思考 / 推理 / 调用工具 / 自省 → 最后才给一点人类可读输出。多数 token **不是给人读的**，token 数就是算力开销，而且没有上限——问题够野心，你就会需要更多推理。

![讲义开场：Inference 框图与本讲第一部分提纲](../slides/10/10-00-00-32.webp)

**图：`10-00-00-32.jpg`（00:00:32）。** 上图是 model + prompt → Inference → response。黄条是 *Understanding the inference workload*，下面将依次走 landscape、Transformer 回顾、算力强度、推理的算力强度、吞吐与延迟。

商业上，闭源 API（OpenAI、Anthropic、Google 等）和开权重点服务商（Together、Fireworks、Baseten、DeepInfra、Groq、Cerebras 等）都把推理当核心。开源包屏幕列了四个：

- **vLLM**（Berkeley）：开创 PagedAttention，流行、好用的默认；
- **SGLang**（Berkeley）：开创 RadixAttention，适合智能体工作负载；
- **TensorRT-LLM**（NVIDIA）：为 GPU 高度优化；
- **llama.cpp**：纯 C++，支持 CPU、可本地跑。

![服务商、开源包，以及「快」的三种度量](../slides/10/10-00-05-05.webp)

**图：`10-00-05-05.jpg`（00:05:05）。** 口播说 vLLM 是 go-to，SGLang 对智能体很好但还没那么普及，TensorRT 很快但更窄，llama.cpp 适合 CPU。屏幕随即问 *What does "fast" mean (metrics)?*

「快」不是一个数，三种度量适用场景不同、彼此有权衡：

1. **Time-to-first-token（TTFT）**：用户要等多久才看到第一个生成 token，交互应用很在意这段空白等待；
2. **Latency（秒/token）**：对 **一条** 查询，token 出现有多快（流式速度），也偏交互；
3. **Throughput（tokens/秒）**：对 **许多** 查询，token 出现有多快，偏批处理（你有一拍字节数据要过模型，不在乎单条谁先谁后）。

![三种「快」：TTFT、单请求延迟、多请求吞吐](../slides/10/10-00-06-00.webp)

**图：`10-00-06-00.jpg`（00:06:00）。** 黄条是 TTFT。下面即将对比：训练可以沿序列做 matmul，推理必须按生成顺序逐步走，更难把算力用满。


许多干预会让延迟和吞吐一起变好，但后面会看到二者其实有权衡。

本讲要记住的高层面是：训练（或监督微调）里你一次看见所有 token，序列只是张量里的一个可并行维；推理是自回归的，必须 **一个 token 一个 token 地生成**，不能沿生成维并行，因此更难把算力用满、更难得到高算术强度。提纲是：先做算术强度 / 吞吐 / 延迟的数学，再讲缩小 KV cache、量化、剪枝这些有损捷径，然后是无损的投机解码，最后是在线流量里的系统问题（连续批处理、PagedAttention）。材料大量出自 Google 的 Scaling book（Transformers / inference 两章），图也有不少来自那里。

## 2. 记号、算术强度，以及「B > 295 才算算力受限」

记号按 einops 风格：符号既是维的名字也是长度。**B** batch（序列数），**T** 序列（token 数），**D** 模型维，**H** 头维。收缩维（屏幕用红色）在两个操作数里都出现、在结果里消失；批维（蓝色）两边都出现并且留下。约定：

- \(F = 4D\)（MLP 向上投影到 4 倍模型维；后面 Llama 2 13B 的实际 \(F=13824\)、\(D=5120\)，并不正好是 4 倍，那是具体模型的配置）；
- \(D = NH\)（模型维拆到 N 个头）；
- \(N = KG\)（GQA：头被分到 K 个组）——约 20:00 学生纠正：K 应是 group 数，G 是每组头数，Percy 同意稍后改；
- 训练时 \(S=T\)（用 S 个输入 token 预测 T 个输出 token）。

![einops 风格记号与 Transformer 里的收缩维 / 批维](../slides/10/10-00-09-22.webp)

**图：`10-00-09-22.jpg`（00:09:22）。** 黄条链到 Scaling book 的 Transformers 章。屏幕例子：BTD × DH → BTH（D 是收缩维）；BD × BD → B。下方是带 \(W_Q,W_K,W_V,W_O\) 的框图，以及 symbol / dimension 对照表（B 是 batch，L 是层数，等）。


回顾矩阵乘 \(X\in\mathbb{R}^{B\times D}\) 与 \(W\in\mathbb{R}^{D\times F}\)（bf16，每元素 2 字节）：

1. 读 \(X\)：\(2BD\) 字节；
2. 读 \(W\)：\(2DF\) 字节；
3. 计算 \(Y=X@W\)：\(2BDF\) FLOPs；
4. 写 \(Y\)：\(2BF\) 字节。

所以 \(\mathrm{FLOPs}=2BDF\)，\(\mathrm{bytes}=2BD+2DF+2BF\)。算术强度是 FLOPs / 字节（越高越好）。若 \(B\) 远小于 \(D,F\)，强度简化为 **\(B\)**。屏幕对 H100 给出：

- `flops_per_second = 989e12`
- `memory_bandwidth = 3.35e12`
- `accelerator_intensity = 295.2239`，`round(...) == 295`

若计算强度 > 加速器强度，就是 **compute-bound（好）**；小于则是 **memory-bound（坏）**。结论：对这个 matmul，**当且仅当 \(B>295\)** 才算力受限。极端情形 \(B=1\) 就是矩阵–向量乘，强度为 1，读一张 \(D\times F\) 的矩阵却只做 \(2DF\) 次浮点——这基本上就是推理时发生的事。

![H100 加速器强度 295.2239；B>295 才算力受限](../slides/10/10-00-17-42.webp)

**图：`10-00-17-42.jpg`（00:17:42）。** 检查框里写 `intensity = B`，`accelerator_intensity = 295.2239`。黄条强调 compute-bound 是好的。数字以屏幕的 **989e12 / 3.35e12 / 295.2239** 为准，口播常说「大约 295」。

## 3. 推理的两个阶段：Prefill 算力受限，Generation 内存受限

朴素推理：每次把整段历史再送进 Transformer，采样一个 token 再拼回去。生成到第 \(T\) 步时，一次前向已是 \(O(T^2)\)（注意力），生成 T 个 token 就是 **\(O(T^3)\)**。因为是因果 Transformer，前面 token 的键值不会因为后面追加的 token 而改变（双向模型就不是这样），所以大量前缀工作可以共享。解决办法：把 **KV cache** 存在 HBM 里。

![朴素推理要把历史一遍遍送进模型，复杂度是 O(T³)](../slides/10/10-00-23-02.webp)

**图：`10-00-23-02.jpg`（00:23:02）。** 课堂手绘例子是 *Never gonna give you up*：每次采样一个 token（up / never / gonna），再拼回 prompt。屏幕写 *generating T tokens requires O(T^3) FLOPs (one feedforward pass is O(T^2))*。黄条给出办法：*store KV cache in HBM*。


KV cache 的形状：对每个序列（B）、每个 token（S）、每一层（L）、每个（KV）头（K），存一个 H 维向量。推理因此分成两段：

1. **Prefill**：给定 prompt，并行编码成向量（可像训练一样并行），填满 KV cache，TTFT 基本上就是这段时间；
2. **Generation**：逐个生成新 token（顺序），只需为新 token 写回新的 KV。

![注意力算术强度：prefill 为 S/2，生成仅为 S/(S+1)](../slides/10/10-00-31-52.webp)

**图：`10-00-31-52.jpg`（00:31:52）。** 检查框给出注意力（只计 FlashAttention 里的矩阵乘）的强度：

\[
\mathrm{intensity}=\frac{ST}{S+T},\quad
\mathrm{prefill\ }(T=S)=\frac{S}{2},\quad
\mathrm{generate\ }(T=1)=\frac{S}{S+1}
\]

屏幕断言 \(\mathrm{generate\_intensity}<1\)（Bad!）。黄条：*Unlike MLPs, no dependence on B, so batching doesn't help!*

MLP 部分（只看矩阵乘，含 up / gate / down 三次，GeLU 可融合）屏幕推得：

\[
\mathrm{FLOPs}=6BTDF,\qquad
\mathrm{bytes}=4BTD+4BTF+6DF
\]

若 \(BT\ll D,F\)，强度简化为 **\(BT\)**。因此：

![MLP 的算术强度在 BT ≪ D,F 时简化为 B·T](../slides/10/10-00-27-50.webp)

**图：`10-00-27-50.jpg`（00:27:50）。** 检查框 `intensity = B*T`。断言是 `flops == 6*B*T*D*F`，`bytes_transferred == 4*B*T*D + 4*B*T*F + 6*D*F`。下面写 prefill 容易靠做大 B·T 变成算力受限；generation 则一次只出一个 token，而且交互里的并发 B 不可预测。


- **Prefill 的 MLP**：把 \(B\cdot T\)（这里 \(T=S\)）做够大，就容易算力受限（好）；
- **Generation 的 MLP**：\(T=1\)，强度只剩 **\(B\)**，而交互场景里并发请求数 \(B\) 不可预测。

注意力（FlashAttention 口径）是：

- 读 \(Q\)（\(B\times T\times D\)）和 \(K,V\)（各 \(B\times S\times D\)），写回 \(Y\)（\(B\times T\times D\)）；
- \(\mathrm{FLOPs}=4BSTD\)，\(\mathrm{bytes}=4BSD+4BTD\)；
- 强度 \(ST/(S+T)\)，**与 B 无关**。原因：MLP 的 \(W_{\mathrm{up}},W_{\mathrm{gate}},W_{\mathrm{down}}\) 不依赖 B，一条序列摊到同一份权重上；注意力里每条序列有自己的 KV，\(Q,K,V\) 都随 B 涨，批处理帮不上忙。

小结（屏幕原文）：

- Prefill 是 compute-bound，generation 是 memory-bound；
- Prefill MLP 强度：`B*S`；Prefill attention 强度：`S/2`；
- Generation MLP 强度：`B`（需要并发请求）；Generation attention 强度：`<1`（无法靠批处理改善；精确式是 \(S/(S+1)\)）。

## 4. Llama 2 13B 在 H100 上的理论延迟与吞吐

既然推理是内存受限，延迟就可以用「每步要读的参数 + KV cache」除以显存带宽来估计。假设计算和通信能完美重叠、忽略开销。配置函数 `llama2_13b_config` 屏幕写的是：

| 符号 | 值 | 含义 |
| --- | --- | --- |
| \(S\) | 1024 | 序列长度 |
| \(D\) | 5120 | 模型维 |
| \(F\) | 13824 | 前馈维 |
| \(N\) | 40 | query 头数 |
| \(K\) | 40 | key/value 头数（这里没有 GQA，\(N=K\)） |
| \(H\) | 128 | 头维 |
| \(L\) | 40 | 层数 |
| \(V\) | 32000 | 词表 |
| `memory_bandwidth` | \(3.35\times 10^{12}\) | 字节/秒（H100） |

![Llama 2 13B 的形状与 H100 带宽](../slides/10/10-00-36-20.webp)

**图：`10-00-36-20.jpg`（00:36:20）。** 数字全部按这张配置表。

参数量公式（屏幕）：

\[
N_{\mathrm{params}}=2VD + DF\cdot 3L + (2DNH + 2DKH)L
\]

bf16 下 `parameter_size = 2 * num_params`。每条序列的 KV cache 是

\[
S\cdot(KH)\cdot L\cdot 2\cdot 2
\]

（一个 2 是 key+value，一个 2 是 bf16）。总显存 `memory = B * kv_cache_size_per_seq + parameter_size`。延迟 `latency = memory / memory_bandwidth`（每步都要把参数和 KV 读一遍），吞吐 `throughput = B / latency`（一步同时生成 B 个 token）。

检查框给出：`num_params = 13,015,449,600`，以及

\[
\mathrm{memory}=838\,860\,800\cdot B + 26\,030\,899\,200
\]

（每序列 KV 838,860,800 字节，参数 26,030,899,200 字节）。代入三个 batch 后，屏幕检查框是：

| | \(B=1\) | \(B=64\) | \(B=256\) |
| --- | --- | --- | --- |
| num_params | 13,015,449,600 | 同左 | 同左 |
| memory（字节） | 26,869,760,000 | 79,717,990,400 | 240,779,264,000 |
| latency（秒） | **0.0080** | **0.0238** | **0.0719** |
| throughput（tok/s） | **124.6755** | **2689.4807** | **3561.7685** |

![B=1 / 64 / 256 的理论延迟与吞吐](../slides/10/10-00-42-35.webp)

**图：`10-00-42-35.jpg`（00:42:35）。** 延迟按屏幕四位小数记。\(B=256\) 的 memory 已是约 240.8 GB，屏幕紧接着设 `h100_memory = 80e9` 并 `assert b256.memory > h100_memory`：放不进一张 H100，而且吞吐增益也在递减（从 64 到 256，吞吐只从约 2689 到约 3562）。

加大 batch 会：恶化延迟（要读写 \(O(B)\) 的 KV cache），改善吞吐（把读参数的成本摊到更多序列上）。权衡就是：小 batch 延迟好、吞吐差；大 batch 相反。容易的并行是把模型 **复制 M 份**，延迟不变、吞吐乘 M；更难的是把模型和 KV cache 切分（见 Scaling book 的 inference 章）。TTFT 本质上是 prefill 时间：prefill 用较小 batch 换更快的首字，生成再用较大 batch 换吞吐。

## 5. 有损捷径：把 KV cache 变小，但尽量别伤准确率

内存是瓶颈，所以要想办法缩小 KV cache。

### 5.1 GQA：用 N/K 倍缩小 KV

**Grouped-query attention（GQA, Ainslie+ 2023）**：N 个 query 头，只有 K 个 key/value 头，每个 KV 头服务 \(N/K\) 个 query 头。MHA 是 \(K=N\)，MQA 是 \(K=1\)，GQA 在中间。KV cache 缩小 **\(N/K\)** 倍；因为内存受限，这会直接变成速度。

![MHA / GQA / MQA：KV 头逐步被 query 头共享](../slides/10/10-00-47-42.webp)

**图：`10-00-47-42.jpg`（00:47:42）。** 上图来自 GQA 论文 Figure 2：MHA 每个 query 头有自己的 KV，MQA 全体共享一对 KV，GQA 按组共享。黄条是 MQA 的 K=1。下方时间曲线对比 MHA 与 GQA 的 time per sample——序列变长后 MHA 明显变慢。


对 Llama 2 13B、先固定 \(B=64\)：原来是 MHA（\(K=40\)），再改成 **1:5** 的 GQA（\(K=8,N=40\)），然后把 batch 加到 256。屏幕检查框：

| | MHA \(K=40,B=64\) | GQA \(K=8,B=64\) | GQA \(K=8,B=256\) |
| --- | --- | --- | --- |
| num_params | 13,015,449,600 | 11,337,728,000 | 11,337,728,000 |
| memory | 79,717,990,400 | 33,412,874,240 | 65,625,128,960 |
| latency（秒） | 0.0238 | **0.0100** | **0.0196** |
| throughput | 2689.4807 | **6416.6883** | **13068.1648** |

GQA 不仅缩小了 KV（参数量也从约 13.02B 降到约 11.34B，因为 KV 投影变小），还让 \(B=256\) **重新装进 80 GB**（65.6 GB < 80 GB）。屏幕在 \(K=8,B=64\) 那一行注释写着 *Worse latency, but better throughput (and it fits in memory now!)*——对照检查框，0.0100 其实 **好于** MHA \(B=64\) 的 0.0238，这条注释更像是从「加大 batch」那句复制来的，或是相对 \(B=1\) 而言。**数字以检查框为准**：先做 GQA，延迟和吞吐一起变好，再把 batch 加到 256，延迟从 0.0100 恶化到 0.0196，吞吐再翻倍，并且仍然装得下。任何有损改动最后都要看准确率，GQA 论文给出了时间和质量的对照。

![GQA 1:5 让 13B 在 B=256 时重新装进 80 GB](../slides/10/10-00-50-52.webp)

**图：`10-00-50-52.jpg`（00:50:52）。** 三个检查框数字全部按屏幕。底下准确率对照链到 Ainslie+ 2023。

### 5.2 MLA、跨层共享、局部注意力，以及 DeepSeek v4

**Multi-head latent attention（MLA, 2024）**：普通注意力的 KV cache 存的是 \(K=W_K h,\ V=W_V h\)（\(N\cdot H\) 维）；MLA 只存压缩向量 \(c=W_c h\)（C 维），需要时再投影上去。DeepSeek v2：把 \(N\cdot H=16384\) 压到 \(C=512\)。波折是 MLA 和 RoPE 不兼容，还要再加 64 维给 RoPE，总共 **512+64=576** 维。延迟 / 吞吐的改善同样来自 KV 变小。准确率上，该论文 Table 8 显示 MHA 好于 GQA（尽管更贵）——口播说这和 GQA 论文「GQA 其实还行」有点张力；Table 9 显示 MLA 甚至略好于 MHA，同时便宜得多。

![MLA：推理时只缓存压缩后的 latent KV](../slides/10/10-00-52-42.webp)

**图：`10-00-52-42.jpg`（00:52:42）。** 标注 **[DeepSeek-AI+ 2024]**。从左到右是 MHA、GQA、MQA、MLA；MLA 把阴影的 Cached During Inference 收成一条 Compressed Latent KV，需要时再投影。黄条及下面几行给出 16384 → 512，再加上 RoPE 的 64 维得到 576。


**Cross-layer attention（CLA）**：像 GQA 在头之间共享 KV 一样，在 **层之间** 共享 KV，经验上改善准确率–KV 大小的 Pareto 前沿。

**局部（滑动窗口）注意力**（Longformer、Sparse Transformer、Mistral 7B）：只看局部上下文；有效上下文随层数线性增长；KV cache **不再随序列长度增长**。代价是可能伤准确率，解决办法是把局部层和全局层交错成混合层。

**DeepSeek v4 attention**（屏幕 / 讲义，链到 2026 的技术报告）：支持 **1M** 上下文。三种机制并用——**CSA**（Compressed Sparse Attention：每 m 个 token 压成 1 个）、**DSA**（DeepSeek Sparse Attention：选 top k）、**HCA**（Heavily Compressed Attention：压得更狠）。

这一节的目标统一为：在不太伤准确率的前提下缩小 KV cache。手段是更低维的 KV（GQA、MLA、CLA），以及部分层上的局部注意力。讲义还点到线性注意力 / 状态空间模型（Mamba 2、GatedDeltaNet）和扩散模型，作为「其它想法」。

![缩小 KV 的小结，以及 DeepSeek v4 的 CSA / DSA / HCA](../slides/10/10-01-04-02.webp)

**图：`10-01-04-02.jpg`（01:04:02）。** 屏幕三条机制是 CSA（每 m 个 token 压成 1 个）、DSA（选 top k）、HCA（压得更狠）。黄条是 *Lower-dimensional KV cache (GQA, MLA, CLA)*；下面还写了部分层上的局部注意力，以及 Mamba 2、GatedDeltaNet、扩散模型等其它想法。再往下讲义进入 `quantization()`。


## 6. 量化与剪枝：降低精度，或直接拆掉一部分再修回来

量化的关键是降低数字精度。更少内存，在内存受限的推理里就等于更高的延迟 / 吞吐，但要担心准确率。屏幕用一个具体例子走了一遍仿射量化：\(x=5.2342\)，`scale=0.1`，`zero_point=4`，量化 `round(x/scale)+zero_point`，再反量化回去。精度梯子是：

- **fp32**（4 字节）：训练时参数和优化器状态需要；
- **bf16**（2 字节）：推理默认；
- **fp8**（1 字节）：H100 上 e4m3 范围约 \([-240,240]\)，「can train if you dare」；
- **int8**（1 字节，\([-128,127]\)）：不如 fp8 准，但更便宜，只适合推理；
- **int4**（0.5 字节，\([-8,7]\)）：更便宜，更不准。

两条路线：

- **量化感知训练（QAT）**：前向里量化再反量化，让权重学会带着量化误差工作；好处是效果好，坏处是要付一次昂贵的大规模训练。
- **训练后量化（PTQ）**：训完再做，便宜得多；在样本上估计每层 / 每张量的 scale 和 zero point。**GPTQ** 用 Hessian 信息去改还没量化的权重，补偿量化误差。

![精度梯子与 QAT / PTQ / GPTQ](../slides/10/10-01-06-00.webp)

**图：`10-01-06-00.jpg`（01:06:00）。** 屏幕把 fp8 标成 **[Peng+ 2023]**（e4m3，范围 \([-240,240]\)，*can train if you dare*），int8 / int4 标成 **[Baalen+ 2023]**，GPTQ 标成 **[Frantar+ 2022]**。黄条是 PTQ 要用样本去估每层或每张量的 scale 和 zero point。


**Activation-aware quantization（AWQ）**：有些激活通道特别大，打到这些通道的权重更重要，应给它们更多精度。做法是根据激活选出 **0.1–1%** 的权重保持高精度。屏幕数字：fp16 → int3，内存降到约 **1/4**，加速约 **3.2×**。

剪枝的思路更粗暴：从贵模型里「撕掉」不重要的部分，再修回来。NVIDIA 的一篇论文（arXiv:2407.14679）给出的算法是：（1）在小校准集（**1024** 条样本）上识别重要的层 / 头 / 隐维；（2）去掉不重要的层得到更小模型；（3）把原模型 **蒸馏** 进剪枝后的模型。讲义源码在结果图后面留了一个 `# TODO`，课上仍把算法和结果图过完了。对应「从零配方」是定义更快的架构再训练；「蒸馏配方」是定义更快架构、用原模型（即使结构不同）初始化，再蒸馏修好。

![NVIDIA 的剪枝–蒸馏循环（Muralidharan+ 2024）](../slides/10/10-01-08-00.webp)

**图：`10-01-08-00.jpg`（01:08:00）。** 屏幕写作 **[Muralidharan+ 2024]**。五步循环：Trained LLM → Estimate importance → Rank → Trim → Distillation，中间标了 Iterative。校准集大小按屏幕是 1024 samples。


## 7. 无损捷径：投机采样（检查比生成便宜）

再对照两段：Prefill 可并行、算力受限，而且一次就能得到这些位置上的概率；Generation 一次一个 token，内存受限。换句话说，**检查比生成快**。

**投机采样 / 投机解码**（约 2022–2023 同时出现的几篇工作）：用更便宜的 **draft 模型** \(p\) 先猜几个 token（例如 4 个），再用目标模型 \(q\) **并行** 评估这些位置，看起来对就接受。这是改过的拒绝采样：proposal 是 \(p\)、target 是 \(q\)，并且至少总会产生一个候选（标准拒绝采样可能会空转）。关键性质：在数学上保证是目标模型的 **精确样本**。

屏幕上的两人词表证明（元素 \(\{A,B\}\)）：设 \(p(A)>q(A)\)（draft 对 A 过采样），则 \(p(B)<q(B)\)。残差 \(\max(q-p,0)\) 是 \([0,1]\)。投机采样到 A、B 的概率分别是

\[
\begin{aligned}
P[A]&=p(A)\cdot\frac{q(A)}{p(A)}+p(B)\cdot 1\cdot 0=q(A),\\
P[B]&=p(B)\cdot 1+p(A)\cdot\bigl(1-\tfrac{q(A)}{p(A)}\bigr)\cdot 1=q(B).
\end{aligned}
\]

实务上常见配对是 70B 配 8B draft，或 8B 配 1B draft；draft 要尽量接近目标（可蒸馏）。扩展包括 **Medusa**（draft 并行出多个 token）和 **EAGLE**（draft 吃目标模型的高层特征）。小结：多亏数学，这是精确采样；它利用的是「检查 vs 生成」的不对称；draft 模型本身还有很大的训练创新空间。前面讲的缩小 KV 的手法，也可以用到投机解码的 draft / 目标模型上。

![没有投机解码时一次走一个 token，有它时小模型先起草一整段](../slides/10/10-01-13-15.webp)

**图：`10-01-13-15.jpg`（01:13:15）。** 这是课上播放的 Google 示意图（*WITHOUT / WITH SPECULATIVE DECODING*）。上面大模型逐步吐出 *My favorite thing about fall is*；下面小模型先起草 *the change in the leaves. The trees*，再由大模型并行验收。口播对应的直觉：大模型逐 token 会慢，投机解码则是小模型连写、大模型一次性检查。

![投机采样的加速与接受率随起草长度 K 变化](../slides/10/10-01-16-02.webp)

**图：`10-01-16-02.jpg`（01:16:02）。** 表上可见（屏幕）：XSum ROUGE-2 上 SpS (Greedy) 是 0.156、7.00 ms/token、**2.01×**，对照 ArS 的 0.157 与 14.1 ms；HumanEval (100 Shot) 上 SpS (Nucleus) 是 47.0%、5.73 ms/token、**2.46×**，对照 ArS 的 45.1% 与 14.1 ms。下图横轴是 draft tokens 数 K：采样时间先降后可能回升，接受率随 K 下降，单次 loop 时间随 K 上升。底下实务配对：70B 配 8B，或 8B 配 1B，并尽量蒸馏对齐。


## 8. 动态流量：连续批处理与 PagedAttention

在线流量的麻烦有三：请求不同时到达（为了凑批而让早到的请求空等，很伤 TTFT）；序列经常共享前缀（系统提示、同一 prompt 采多个样本）；长度不同，padding 浪费。

**连续批处理**来自 **Orca**（*A Distributed Serving System for Transformer-Based Generative Models*，OSDI 2022）：训练时你有一块密实的 \(B\times S\) token；推理时请求参差不齐到达和结束，是 ragged array。解决是 **iteration-level scheduling**：逐步 decode，新请求一到就进批，不必等整段生成结束。

![投机采样小结之后，进入 Orca 的连续批处理](../slides/10/10-01-17-30.webp)

**图：`10-01-17-30.jpg`（01:17:30）。** 上面三条是投机采样小结。黄条进入 `continuous_batching()`，链到 Orca 论文和 talk。底下两张示意：左边静态批处理要等最长的序列结束，右边请求结束（END）后空位可以立刻被新序列占用。


可是批处理通常要求维数一致，各请求长度却不同。**Selective batching**：注意力仍按序列分开算；非注意力把所有序列拼起来，例如长度 3、9、5 就变成 \([3+9+5,\ H]\) 一次性做 MLP。

**PagedAttention** 是 vLLM 论文（arXiv:2309.06180）带进来的操作系统类比。旧做法是请求一到就为 prompt+response **预留到最大长度** 的一整段 KV，于是有内部碎片（实际生成短得多）和外部碎片（段与段之间的空洞），像磁盘碎片一样。PagedAttention 把一条序列的 KV 切成 **非连续的 block**，按需分配。多条序列还可以共享 KV：共享系统提示、同一 prompt 采多个回答；在 block 级做 **copy-on-write**。vLLM 其它优化包括：把 block 读取和注意力融合成一个 kernel（减少 launch 开销）、用最新的 FlashAttention / FlashDecoding、用 CUDA graphs 再砍 launch 开销。一句话：用操作系统里的分页思想，让动态负载下的显存真正用得起来。

![旧式预留：内部碎片和外部碎片](../slides/10/10-01-20-00.webp)

**图：`10-01-20-00.jpg`（01:20:00）。** 论文屏幕写作 **[Kwon+ 2023]**。例子是 *Four score and seven years ago our fathers brought forth*：请求 A 的 prompt 只用了 7 个 KV state，却为将来预留了大量 `<rsv>`，图上标了 **2038 slots never used (internal fragmentation)**，两段请求之间还有 *External fragmentation*。黄条把问题直接比成硬盘碎片。

![Block 级 KV 与跨序列的前缀共享](../slides/10/10-01-21-58.webp)

**图：`10-01-21-58.jpg`（01:21:58）。** 上面是把 *Four score and seven / years ago our fathers / brought* 放进非连续 block（请求之间还可以指向同一块，例如 “It was the best of times”）。下面是共享系统提示的例子：两条翻译请求共用同一段 few-shot prefix，只有 task input（*cheese* vs *I love you*）不同。


## 9. 收束

推理很重要：它是实际使用、评测和强化学习都会碰到的工作负载，特征与训练不同（内存受限、动态到达）。手法上，既有新架构、量化、剪枝 / 蒸馏，也有投机采样；系统侧则把投机执行、分页这些老想法搬了进来。口播最后还强调：没来得及充分展开、但潜力很大的，是 **新架构** 本身。下一讲将回到 Tatsu 的 scaling law 进阶篇。

![本讲小结五条](../slides/10/10-01-24-15.webp)

**图：`10-01-24-15.jpg`（01:24:15）。** 屏幕 Summary：推理重要（使用、评测、强化学习）；与训练不同（内存受限、动态）；手法包括新架构、量化、剪枝 / 蒸馏、投机采样；系统侧是投机执行和分页；以及 *New architectures have huge potential for improvement*。


## 工程经验

- **先问「快」是哪一种快。** TTFT、单请求延迟、多请求吞吐不是一回事。交互要盯 TTFT 和单条延迟，批处理盯吞吐。prefill 用小 batch 换首字，decode 用大 batch 换吞吐。
- **生成是内存受限的。** H100 上这个 matmul 的加速器强度是 **295.2239**，\(B>295\) 才算力受限；生成一步 \(T=1\)，注意力强度只有 \(S/(S+1)<1\)，而且 **与 B 无关**——不要指望靠把请求堆在一起就能救注意力。
- **用「参数 + KV」除以带宽估计理论上限**（假设重叠完美）。Llama 2 13B、S=1024、bf16、H100 3.35 TB/s：单请求约 **0.0080 s/token、124.6755 tok/s**；\(B=64\) 吞吐升到约 2689，但延迟变成 0.0238 s；\(B=256\) 理论吞吐约 3562，却要 240.8 GB，**一张 80 GB 的 H100 装不下**，增益也在递减。
- **缩小 KV 是主杠杆。** GQA 按 \(N/K\) 缩小；1:5（\(K=8\)）后 \(B=64\) 延迟到 0.0100、吞吐约 6417，再开到 \(B=256\) 吞吐约 13068，显存 65.6 GB，重新装得下。MLA 把 \(N\cdot H=16384\) 压到 512，加上 RoPE 的 64 维是 576。CLA 在层间共享，局部注意力让 KV 不再随 S 增长（往往要和全局层交错）。改完一定要查准确率。
- **量化是另一条减字节的路。** 推理默认 bf16；fp8 / int8 / int4 逐步更狠。QAT 效果好但贵，PTQ（含 GPTQ）便宜。AWQ 根据激活保住 0.1–1% 的关键权重，屏幕数字是 fp16→int3、约 4× 内存、3.2× 速度。
- **投机采样是无损的。** 用小模型起草、大模型并行验收，数学上是目标模型的精确样本。检查（prefill 式、可并行）比逐步生成便宜，这是不对称的来源。draft 可以蒸馏，也可以上 Medusa / EAGLE。
- **在线服务还要处理参差不齐的到达和长度。** Orca 的 iteration-level / selective batching 解决凑批和变长；vLLM 的 PagedAttention 用非连续 block + 前缀共享 + CoW 消灭 KV 碎片，再叠 FlashDecoding 和 CUDA graphs。
- **复制模型是最简单的吞吐乘数**（延迟不变）；切模型和切 KV 更难，但能突破单卡显存。

## 数字核对与口播勘误

- OpenAI 约 **8.6T tokens/天**，DeepSeek v4 训练 **32T tokens**（口播：不到四天的推理 token 就赶上这次训练）。
- H100：\(989\times 10^{12}\) FLOP/s，\(3.35\times 10^{12}\) B/s，加速器强度 **295.2239**（四舍五入 295）。compute-bound iff \(B>295\)。
- 注意力强度精确式是 \(ST/(S+T)\)；生成是 \(S/(S+1)\)，不是口里随口说的某一个整数。
- Llama 2 13B 参数 **13,015,449,600**；参数字节 26,030,899,200；每序列 KV 838,860,800 字节。B=1/64/256 的 memory、latency、throughput 以 42:35 检查框为准（0.0080 / 0.0238 / 0.0719 秒，124.6755 / 2689.4807 / 3561.7685 tok/s）。H100 显存按 **80e9** 字节。
- GQA 1:5（K=8）后参数 11,337,728,000；B=64 / 256 的 latency 为 0.0100 / 0.0196，吞吐 6416.6883 / 13068.1648。源码注释「Worse latency」与 B=64 对比 MHA 的数字不符，以检查框为准。
- MLA：16384 → 512，加 RoPE 64 维得 576。AWQ：0.1–1%，4× 内存，3.2× 速度。剪枝校准集 1024 条。
- 投机采样表（屏幕）：XSum ROUGE-2 上 SpS (Greedy) 0.156 / 7.00 ms/token / 2.01×（ArS 0.157 / 14.1 ms）；HumanEval (100 Shot) 上 SpS (Nucleus) 47.0% / 5.73 ms/token / 2.46×（ArS 45.1% / 14.1 ms）。
- 软件名以屏幕为准：vLLM、SGLang、TensorRT-LLM、llama.cpp、Orca、FlashAttention / FlashDecoding。PagedAttention 论文屏幕写作 Kwon+ 2023。

## 本讲未展开、下一讲会继续的内容

- 讲义源码里 `model_pruning()` 末尾有 `# TODO`，课上把 NVIDIA 剪枝–蒸馏循环和结果图讲完了，没有再往下加新实验。
- 新架构（线性注意力、SSM、扩散）只点到名字，没有在这一讲展开。
- 投机解码更新的 draft 方法，口播说「目前很多，今天先跳过」，只留了 Medusa 和 EAGLE。
- 下一讲回到 **Tatsunori Hashimoto，Scaling Laws（进阶 / 案例）**。
