# 第 4 讲：Attention Alternatives and Mixtures of Experts（注意力替代与混合专家）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和论文图表已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/04/` 下，正文用相对路径 `../slides/04/文件名.jpg`。本讲是讲台加投影录屏，抽帧里有不少讲者人像，正文只嵌入干净的幻灯片，不放人像帧。个别关键页（工具箱 / Minimax / Mamba-2 / 专家配置表 / 去掉负载均衡 / DeepSeek v2 / MTP）是后来按口播时间从成片里补抽的干净幻灯片，文件名时间戳与画面一致。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 4: Attention Alternatives**（屏幕标题更完整：**Attention Alternatives and Mixtures of Experts**） |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto**（屏幕署名 **Tatsu H**，口播与课上称 **Tatsu**） |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 26 分 20 秒**（成片约 5180 秒） |
| 上课日期 | 按课站周一 / 周三节奏，第 3 讲约在 **2026 年 4 月 6 日（周一）**，本讲大约是次日或随后的课；YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 15 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=cKSwj_qZ8Jg |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_04.pdf`。笔记只写视频里真正讲到或屏幕上出现的内容，PDF 仅作对照。开场他道歉：当天早上幻灯片一度没挂上，课后可在课站或 GitHub 找到。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整字幕覆盖到结尾 `[1:26:13] Thanks.`
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕上 DeepSeek v3 那一页标题误写成 **V2 (671B – 37 active)**，口播与上下文都是 **v3**，笔记按口播作 v3，并保留屏幕上的参数。DeepSeek v3 的「Routed」在专家配置表里是 **256**，同一套架构页写的是 Fine-grained **(258)**，两处并存，以各页屏幕为准。口播把 Shazeer 说成接近 “Shazier” 的音，指的是 **Shazeer et al. 2017**；把 KV cache 说成 “KB cashing”，按业界通行写法记为 KV cache。

## 1. 本讲要改 Transformer 的两块

上一讲是「基础 Transformer 怎么拧到现代语言模型」：Norm、激活、位置编码、超参数、稳定性、GQA / 滑窗。这一讲进入他认为更「高级、更复杂」的两件事：

1. **注意力的替代方案（attention alternatives）**：改注意力块，让上下文可以更长。目标大多是让代价随序列长度 **线性** 增长，而不是二次。
2. **混合专家（mixture of experts, MoE）**：改 MLP / FFN 块，用稀疏性换「同样计算量下更多参数」，提高硬件利用率。

他强调：今天谈线性时间注意力，是因为 **近两年** 这些配方已经在大规模、生产环境里被验证过；这是他第一次在这门课里认真讲这块。

## 2. 上下文越来越长，注意力代价会压过 FFN

人们想把更多东西塞进上下文（知识、智能体要操作的材料）。左边这张图是 2018–2025 年各家上下文窗口的演化，纵轴是 **对数刻度** 的 token 数：从 GPT-1 / GPT-2 的大约一千，到 GPT-3，再到 GPT-4-32K、Claude 系列、**First 1M+ Context Window**、Gemini 1.5 Pro 的 2M、一直标到 **First 10M+ Context Window** 和 Llama 4 Scout 附近的一千万量级。头部厂商明显在「抢」更长窗口。

右边则是同一条序列上 **Attention（橙）** 与 **Feed-forward（蓝）** 的计算量随序列长度的变化：FFN 近似线性，注意力是位置之间的全连接、二次增长，很快就把 FFN 比下去。以前大模型、短序列时，主导代价往往是 FFN；窗口拉长之后，注意力越来越成为瓶颈。

![上下文窗口 2018–2025 的对数增长，以及注意力相对 FFN 的二次代价](../slides/04/04-00-02-48.webp)

*`[0:02:48]` Attention alternatives。左图 Evolution of LLM Context Window Sizes (2018-2025)，来源见页脚 https://www.meibel.ai/post/understanding-the-impact-of-increasing-llm-context-windows。右图横轴 Sequence length（约 0–15000），橙面积为 Attention，蓝面积为 Feed-forward。*

## 3. 已经有的「基础工具箱」：局部+全局，以及系统工程

控制代价的第一套工具，上一讲其实已经碰到过一部分。

- **把局部注意力和全局注意力混起来**。例如每隔 **8 层** 才做一次全局注意力，其余都是很局部的注意力，全局的二次代价就被大幅压住。左边的示意图包括普通 Transformer、strided / fixed 的 Sparse Transformer，以及「若干局部层 + 一层全局」的交错结构。
- **系统工程，常数因子真的很重要。** 这是这门课反复出现的主题。理论训练更容易只盯 big-O（线性还是二次），但近年来对注意力代价影响最大的事件之一，是 **FlashAttention**：把注意力重排成更系统友好的计算，尽量减少显存搬运。这会在系统课和系统作业里细讲。

右边这张图是 **A100 80GB SXM4** 上 Attention forward + backward 的速度，单位 **TFLOPs/s**，序列长度 512 / 1k / 2k / 4k / 8k / 16k：

- **Pytorch**（蓝）：**36、40、43、45、46**，到 **16k 直接 OOM**。口播说短序列大约 **30 到 40** teraflops，与 512 处的 36 一致。
- **FlashAttention**（橙）：**68、73、76、77、75**，相对 PyTorch 大约是 **因子 2** 的提升。
- **xformers**（绿）和 **FlashAttention Triton**（红褐）更高一档；**FlashAttention-2**（紫）在 512 处是 **132**，2k **162**，4k **171**，8k **175**，16k **176**，而且 16k 仍然跑得动——因为不再物化那张巨大的注意力矩阵。

FlashAttention **并没有把二次复杂度改掉**，但常数可以非常强。他说：如果目标已经是 **500 万、1000 万** token，这些技巧可能不够，需要更激进、量级更大的收益，于是才问：有没有对序列长度线性依赖的办法？

![基础工具箱：局部+全局注意力图案，以及 FlashAttention 在 A100 上的吞吐](../slides/04/04-00-03-15.webp)

*`[0:03:15]` The ‘basic’ toolkit。左：Combine local + global attention；右：Systems engineering，图题 Attention forward + backward speed (A100 80GB SXM4)。底部：But what if we want more radical and potentially large gains?*

## 4. 线性注意力：乘法结合律这一招「很傻，但极其重要」

他把近几年能跑通的线性时间注意力，收成「先懂一个核心想法，再往上加零件」。这个核心就是 **乘法的结合律**。

标准注意力写成

\[\operatorname{Attn}(Q,K,V)=\rho(QK^{\top})V,\]

其中 \(Q\in\mathbb{R}^{n\times d_k}\)，\(K\in\mathbb{R}^{n\times d_k}\)，\(V\in\mathbb{R}^{n\times d_v}\)。二次来自 \(QK^{\top}\)，代价是 \(n^{2}d_k\)。\(\rho\) 通常是 softmax（屏幕用 \(\rho\) 表示行归一化）。

现在 **暂时忘掉 softmax**，让 \(\rho\) 就是恒等。结合律给出

\[(QK^{\top})V=Q(K^{\top}V).\]

左边先形成 \(n\times n\) 的矩阵再乘 \(V\)，复杂度是 \(n^{2}d_k+n^{2}d_v\)；右边先算 \(K^{\top}V\)（\(d_k\times d_v\) 的状态），再左乘 \(Q\)，变成 **\(2n d_v d_k\)**。\(n\) 是上下文，可以到百万；\(d_k,d_v\) 通常是千到万这个量级，「没有人会把隐维度做成一百万」。所以把二次从 \(n\) 挪到隐维度上，是一次非常合算的重排。

屏幕自己说：**This is very silly, but surprisingly important.** 引用 **Shen et al 2018**、核版本的 **Katharopoulos 2020**，并提到与 fast weight programmers 的联系。

![线性注意力：把 (QK^T)V 重排成 Q(K^T V)，从 n² 变成 2n d_v d_k](../slides/04/04-00-08-02.webp)

*`[0:08:02]` Linear attention。高亮的就是结合律那一行。注意屏幕写的是 \(2n d_v d_k\)，不是口播里随口的 “ndvdk” 约写。*

## 5. 对偶：同一套线性注意力，既可以当并行矩阵乘，也可以当 RNN

把括号挪到右边之后，自注意力情形下右侧的累加 **看起来就是一个 RNN**。沿上下文从左扫到右：

\[S_t=S_{t-1}+k_tv_t^{\top},\qquad y_t=q_t^{\top}S_t.\]

\(S_t\) 是固定大小的状态，把迄今为止的 \(k_tv_t^{\top}\) 累加起来，再用当前 \(q_t\) 读出。稠密的矩阵乘形式和这个逐步更新 **是等价的**。于是出现他反复强调的 **对偶（duality）**：

- **训练**用并行的、看起来二次的稠密形式（其实在线性注意力里已经是对 \(n\) 线性）；
- **推理**用串行的 RNN 形式：状态尺寸固定，一步步往前带。

RNN 推理友好、训练不友好；线性注意力把两边的好处都拿到了。页脚还有一句：如果给 \(S_{t-1}\) 再乘一个 \(\gamma\)，就得到 **RetNet**。

他同时点破线性注意力的真正起点限制：**它是线性的，表达力不够好**——这是后面所有「加门、再加擦除」的出发点。截至他讲课，**还没有人在大规模上证明「纯线性、完全不要 softmax 全连接」就能打过混合**；后面例子全是 **hybrid**。

![线性注意力的循环形式，以及训练/推理对偶；加权 S_{t-1} 就是 RetNet](../slides/04/04-00-09-52.webp)

*`[0:09:52]` Recurrent form of linear attention。公式是 \(S_t=S_{t-1}+k_tv_t^{\top}\) 与 \(y_t=q_t^{\top}S_t\)。Note: if one weights \(S_{t-1}\) by \(\gamma\), you get a RetNet。*

## 6. Minimax M1：最朴素的线性注意力，7:1 混合已经能上规模

Minimax M1（以及 minimax-text-01）用的就是这个「基础」线性注意力，做成 **7 层线性 + 1 层完整 softmax 注意力** 的混合。性能总体强，可以和当时的 o3、DeepSeek-R1 等放在一起看；因为大部分层是线性的，对上下文长度的依赖要温和得多（不是严格线性，因为还有那些 softmax 层）。结论：就算机制非常简单，只要掺进一些二次连接，也可以在大规模上用起来。

![Minimax M1：7 比 1 的线性/全注意力混合，以及更接近线性的 FLOPs 曲线](../slides/04/04-00-10-20.webp)

*`[0:10:20]` Minimax M1。下方原话：Minimax M1 (and minimax-text-01) use a 7-to-1 hybrid (7 linear, 1 full) linear attention. Performance (generally) seems strong, and they show linear scaling in context length。中间表 Softmax vs Hybrid-lightning：BBH 28.2→**32.2**，DROP 27.4→**29.0**，MMLU 49.3→**49.5**，CMMLU 47.3→**46.0**（这里 softmax 略好），MATH 4.6→**6.8**，GSM8k 18.8→**18.5**，ARC-C 46.4→**47.4**，WG 65.6→**67.5**。右上 FLOPs 图里 MiniMax M1（红）随生成长度涨得比 DeepSeek R1（绿）、Qwen3-235B-A22B（橙）平缓。*

## 7. 从线性注意力到 Mamba-2：加一个只依赖当前输入的门

「线性注意力太朴素了」的下一步，是在 RNN 形式上加一点更有表达力的更新。Mamba / Mamba-2 / 当时已有人在谈的 Mamba-3，是 Albert Gu、Tri Dao 等人从状态空间模型推出来的家族；但若只看力学，Mamba-2 可以看成线性注意力的一个很小的推广。

线性注意力始终把状态原样往前传。LSTM 时代就知道：该忘的时候要忘掉。于是加上 **\(\gamma_t=f(x_t)\)**：它 **不是状态的函数**，只看当前输入，用来调节有多少 \(S_{t-1}\) 被带去下一步。屏幕上的公式（红字是相对线性注意力多出来的部分）是：

\[
\begin{aligned}
S_t&=S_{t-1}+k_tv_t^{\top},\quad y_t=q_t^{\top}S_t &&\text{(Linear attention)}\\
S_t&=\gamma_t S_{t-1}+k_tv_t^{\top},\quad y_t=q_t^{\top}S_t+v_t^{\top}D,\quad \gamma_t=f(x_t) &&\text{(Mamba-2)}
\end{aligned}
\]

因为 \(\gamma_t\) 没有状态依赖，仍然可以先并行算出所有 \(\gamma\)，再使用对偶：训练走稠密形式，推理走循环形式。屏幕自己说 justification 很多，「go read the mamba 2 paper」，力学上就是 **gating is good**。页下还画了 Sequential Mamba Block 和 Parallel Mamba Block。

他后来补了一句：\(v_t^{\top}D\) 是 Mamba-2 给输出加的一个类似残差的通路，**不是状态更新论证的核心**，写上去是为了公式完整；课堂讨论时可以先忽略。\(D\) 是可调制的门，控制当前 value 有多少直接漏到注意力输出——因为你可能希望「当前 token 自己的 value」对下游仍然可见。

![从线性注意力到 Mamba-2：γ_t 门控状态，输出再加 v_t^T D](../slides/04/04-00-12-30.webp)

*`[0:12:30]` From linear attention to Mamba-2。红字标记的是 \(\gamma_t S_{t-1}\) 与 \(v_t^{\top}D\)。This continues to have duality properties (compute \(\gamma\) in parallel, apply duality)。*

## 8. Nemotron 3：大约 3:1 的 Mamba–注意力混合

上一讲提过的 Nemotron 3，把 **Mamba-2 当作轻量层**，隔一段再插入完整 softmax 注意力，并与 MoE 交错，用来管理推理成本和表达力。屏幕给的是 Nemotron-3-Nano-30B-A3B 的块结构（若干「Mamba-2 + MoE」和少量「Mamba-2 + Attention + MoE」），以及和 Qwen3、GPT-OSS 等对比的准确率 / 吞吐图。页脚原话是：**Mamba attention hybrid (3-1 ish) – comparable (or better) pref to other similar models**（这里的 pref 是 performance 的缩写）。他强调这些还是「小的前沿开源模型」，不是最大的那些，但已经说明这套东西能用，长上下文吞吐也更好。

![Nemotron 3：大约 3:1 的 Mamba-2 / 注意力混合，并与同类模型比性能和吞吐](../slides/04/04-00-14-20.webp)

*`[0:14:20]` Nemotron 3。Figure 1 标注 Nemotron-3-Nano-30B-A3B，caption 写 predominantly interleaved Mamba-2 and MoE layers, with a select few self attention layers。*

一个重要的设计拇指规则：只要 RNN 里那些项都 **只依赖输入、不依赖状态**，对偶就还在——训练仍可并行，推理仍可串行。所以人们会继续把循环做得更复杂，但不把状态耦合进去。

## 9. Gated Delta Net：再加一个「不写入」门，并沿当前 key 方向擦除

在他看来，**Gated Delta Net（GDN）** 大概是当时用得最广、而且已经在 Qwen 3.5 这类大规模上验证过的状态空间方案。相对 Mamba-2，它又加了第二个门 \(\beta_t=f(x_t)\)：

\[
\begin{aligned}
S_t&=\gamma_t\bigl(I-\beta_t k_t k_t^{\top}\bigr)S_{t-1}+\beta_t k_t v_t^{\top},\\
y_t&=q_t^{\top}S_t,\qquad \gamma_t=f(x_t),\;\beta_t=f(x_t).
\end{aligned}
\]

- \(\beta=0\) 时是 **「no input operation」**：当前信息不写入状态。这非常像 LSTM 里「忘多少、写多少」的两套门，尽管来源不同。
- \(I-\beta_t k_t k_t^{\top}\) 来自 **delta net** 而不是「gated」那一半：当你要沿当前 \(k_t\) 写入新信息时，也希望把过去已经写在这个 key 方向上的东西清掉。它大致像一个沿 \(k_t\) 的投影擦除；他提醒这并不严格（没有单位归一化之类），但直觉是对的。

这条更新还在元学习最小二乘、**fast weight programming**、**test-time training** 里被不同动机重新发明出来，最后落到几乎同一套式子。

![Gated Delta Net：β 控制是否写入，并用 I−β k k^T 沿当前 key 擦除](../slides/04/04-00-17-48.webp)

*`[0:17:48]` Gated delta net (and friends)。屏幕原文：The gated delta net adds a ‘no input operation’ gate (β = 0) / And erases anything in the direction of the current key (I − β_t k_t k_t^T)。*

## 10. Qwen 3.5 / Qwen Next：3:1 的 GDN + 注意力混合

Qwen 3.5 和它的前代 Qwen Next，是他当时会点名的最强开源模型之一，架构就是 **3 比 1 的 Gated Delta Net / 全注意力混合**（左图：1 个 Scaled Dot Product Attention 块 + 3 个 Gated Delta Rule / Gated DeltaNet 块，并且带 MoE）。中间是和闭源、前代模型的性能对比，混合看起来几乎不伤质量；右边 Decode Throughput vs Context 里，**Qwen3-Next** 的解码吞吐随上下文（4K 一直到 128K）明显上升，而 Qwen 3 基本走平。

![Qwen 3.5 / Qwen Next：3:1 GDN 混合，长上下文解码吞吐明显更好](../slides/04/04-00-18-50.webp)

*`[0:18:50]` Qwen 3.5 / Qwen Next。底部：The newest qwen are 3-1 GDN / Attention hybrids. Once again, pretty reasonable performance with good inference characteristics。*

## 11. 混合比例：受控实验不多，但小比例几乎不掉点

他承认：关于「混合多少层全注意力才够」的 **受控消融并不多**。他点名 ByteDance Seed 与 UC Santa Cruz 的工作 *A Systematic Analysis of Hybrid Linear Attention*（Dustin Wang、Rui-Jie Zhu 等），比较 Mamba-2、Gated Delta Net 等，横轴是非全注意力层（他口头叫 RNN 层）的比例。结果有些乱，但值得盯的是：

- 右图虚线是 **纯全注意力** 的水平；
- 从左到右混合比升高（3:1 → 6:1 → … → pure），长期检索一类指标会下降；
- 对最好的那几条（黄 / 橙 / 蓝，GDN 及其变体），**在低比例处几乎没有损失**；
- 走到纯 RNN 时，各类架构都有明显掉点。单 key 检索是这些长上下文架构常针对优化的任务；QA 上也是同样的「混合比升高、表现平稳变差」的故事。

![ByteDance Seed / UCSC：混合比升高后长上下文会掉，但小比例几乎不掉](../slides/04/04-00-19-02.webp)

*`[0:19:02]` Hybrid performance。底部：Not many controlled ablations, but some evidence of low losses at small hybrid ratios。右图 Recall vs. ratio，横轴 3-1、6-1、12-1、24-1、pure。*

课堂提问里有两个容易混的点，他当场澄清：

1. **对偶是不是数学等价？那为什么混合会掉点？** 循环形式和线性注意力的稠密形式是等价的。掉点发生在更早的一步：相对「带 softmax（\(\rho\)）的全注意力」，**丢掉 \(\rho\)** 才是有损的。线性形式和 RNN 形式之间没有这层损失。
2. **\(v_t^{\top}D\) 是干什么的？** 见第 7 节：当前步 value 的残差式直通。

他的归纳：近期真正跑起来的方法，最后都收敛到几乎 **LSTM 风格** 的线性注意力 / 循环对象；例外有，但不多。

## 12. 另一条路：DSA（DeepSeek Sparse Attention）——不是线性时间，但常数可以非常好

线性注意力是复杂度理论上很漂亮的一条线。另一条同样重要的「高效注意力」是 **稀疏适应**。DeepSeek **v3.2** 提出 **DSA（DeepSeek Sparse Attention）**；口播里他先打趣说不是 “Do Sparse Attention”，然后自己改口。

想法很直接：不要对全部 token 做注意力。先用一个 **很轻的 indexer（lightning indexer）** 从很长的上下文里挑出一个小得多的子集，再只在这个子集上做 **完整注意力**。前向的力学是：对 query 和 preceding token 算索引分数，经过 ReLU，再 **Top-K** 选出要进入注意力的 KV。屏幕上的原型公式是

\[I_{t,s}=\sum_{j=1}^{H'}w_{t,j}'\cdot\operatorname{ReLU}\bigl(q_{t,j}'\cdot k_s'\bigr),\qquad
u_t=\operatorname{Attn}\bigl(h_t,\{\,c_s\mid I_{t,s}\in\operatorname{Top\text{-}k}(I_{t,\cdot})\,\}\bigr).\]

indexer 头数很少，而且可以用 **FP8**，所以本身很便宜。更关键的工程点是：你 **不必从预训一开始就带着这个 indexer**。常见做法是先按普通 Transformer 做短上下文预训练，到 **长上下文扩展阶段** 再把 lightning indexer 插进去训练。DeepSeek 和（他认为的）GLM 都展示过这种 post hoc 适应。短上下文预训练 → 长上下文扩展 → 后训练，本就是开源模型的常规配方；DSA 等于在「反正都要做的第二阶段」把省计算的结构一起装上。出人意料的是，这个看起来可怕的、不可微的 Top-K，居然能接得上。

![DSA：用轻量 indexer 做 Top-K，再只对子集做完整注意力；也可以后置于预训](../slides/04/04-00-25-12.webp)

*`[0:25:12]` Alternative to hybrids: sparse adaptation。底部：The indexer can be very lightweight, giving significant gains / Can be ‘post hoc’ adapted after dense short context pretraining。*

DeepSeek v3.2 在当时可以对上 Claude 4.5 Sonnet、Gemini 3 等；页上同时给出相对前代（无稀疏注意力）的 **prefill** 和 **decode** 代价曲线，二者随 token 位置的增长都平缓得多。GLM-5 也被他称为「最好的开源模型之一」，同样采用 DSA，并做了「只训练 indexer（warmup）/ 完整 DSA / 不做 DSA」的消融：完整 DSA 训练相对全注意力，在困难的长上下文检索上损失不大。屏幕 Table 6 是 GLM-4.7-Flash 在 RULER 上的数字（4K 到 128K）：例如 128K 处 GLM-4.7-Flash **79.21**，+DSA warmup **71.35**，+DSA **78.86**。

![DeepSeek v3.2 / GLM5 的 DSA 效果：质量接近前沿，prefill/decode 更省](../slides/04/04-00-26-48.webp)

*`[0:26:48]` DSA – Deepseek Sparse Attention (v3.2, GLM5)。左下 (a) Prefilling、(b) Decoding 比较 DeepSeek-V3.1-Terminus 与 V3.2 的 cost；右下 Table 6 为 GLM-4.7-Flash with DSA 的 RULER。*

他特别强调：**DSA 并不是线性时间。** indexer 仍然要对全体做 \(q\cdot k\)，没有状态转移那种巧妙结构，是「蛮力内积」，复杂度仍是二次。省下来的是常数：indexer 可以更低维、更低精度（他们讨论过这一点）；第二段完整注意力虽然二次，但作用在 **受控的、接近短上下文的 \(k\)** 上，而且 \(k\) 对输入长度有上界。这又回到「不要只盯二次还是线性，常数因子可以非常重要」。

关于问答里的几条补充：

- 去掉 softmax 会不会更不稳定？他不知道有文献说线性注意力会带来很多注意力侧的不稳定；若有区别，**softmax 通常才更麻烦**，线性化反而可能更稳。
- 未来注意力会长什么样？他给的「有点 cop-out」的回答是：这些成功配方会被一起扔进模型；再往上还有一层用后训练让模型自己管理上下文（压缩、检索）。近端他不认为线性时间这条线会很快离开 LSTM / 线性注意力收敛态。
- **FP4 注意力行不行？** 他认为 indexer 的动机之一正是低精度选择 + 全精度加权求和。完整注意力走 FP4 时，softmax 的上溢 / 下溢会开始痛，所以「低精度做选择、全精度做 value 混合」是合理思路；他不知道有特别好的「全注意力也用 FP4 或更低」的方案。
- 状态空间相对 Transformer 的代价是什么？若没有代价，人人都会用。代价是 **表达力**：softmax 的全连接非常强，也很好训。以前注意力相对 LSTM 还有硬件效率（可并行训练）的优势；现在因为线性注意力的对偶，这条已经被勾掉。但有限状态要一路携带全部信息，相对「把所有过去都带着」仍会丢东西。状态很小却想压缩巨大上下文，免费午餐目前还不存在。

Top-K 选择会成为下一半的核心原语。他在这里停下来接受提问，然后转向 MoE。


## 13. MoE 是什么：用选择器换「同样 FLOP、更多参数」

从这里开始改的是 MLP，不是注意力。概念上，他把 MoE 说成「有人给你一个更高效的 MLP」。值得学有两个理由：第一，过了某个规模，你在 Hugging Face 上拿到的几乎都是 MoE，要真正理解语言模型就得懂它；第二，MoE 里的原语（尤其是 Top-K 路由）会在很多别的地方再出现，拓宽「神经网络还能怎么做」的想象。

左边是普通 Transformer 的 MLP：注意力、Norm、然后一个大 FFN，密集的信息处理发生在这里。右边把这个大 FFN **换成许多（甚至同样大的）FFN**，再加一个选择器，为每个输入挑用哪一个。他先用「四个与原来一样大的 FFN」做思想实验：FFN 参数变成 4 倍，但一次前向 / 反向只付 **一个** FFN 的计算。原始论文的动机很「参数中心」：你相信参数多是好事，又不想为多出来的参数付满计算，就需要右边这种结构。一句话：

**增加专家数，可以不改变 FLOP。**

![MoE：把大 FFN 换成许多 FFN 加选择器，专家变多不必增加 FLOP](../slides/04/04-00-35-05.webp)

*`[0:35:05]` What’s a MoE? 图出自 Fedus et al 2022。左 Dense Model，右 Sparse Model，token 例子是 “The” / “Dog” 被送到不同 FFN。底部：Replace big feedforward with (many) big feedforward networks and a selector layer / You can increase the # experts without affecting FLOPs。*

他也只用一页提到：有人把注意力头也做成 MoE（ModuleFormer、JetMoE 一类），但少见、也更难驯，大模型基本只切 FFN。后面只讲左边这条主流。

## 14. 为什么现在到处都是 MoE

**同一份 FLOP、把稀疏参数加多，模型往往更好。** 这是「参数多本身就好，哪怕每次只用一部分」的证据。他多次回到 Google 的 **Fedus et al. 2022**（Switch Transformer）：左边，激活参数保持不变、只增加专家数（图上从 **1e** 标到 **256e**），语言模型 test loss 从大约 **6.0** 一路降到大约 **4.85**；右边，同样训练步数下，专家越多，负对数困惑度越高（越好），Switch-Base 128e 明显在 T5-Base 之上。对训练和推理，这看起来都像「白捡」。

![Fedus et al. 2022：同样 FLOP 下专家越多，test loss 越低、训练曲线越好](../slides/04/04-00-36-55.webp)

*`[0:36:55]` Why are MoEs getting popular? Same FLOP, more param does better。[Fedus et al 2022]。左：Test Loss vs Sparse Model Parameters（1e…256e）；右：Neg Log Perplexity vs Training Step，Switch-Base 128e / 64e / 32e / 16e 与 T5-Base。*

同样的故事后来在开源里被复现。左侧把 Fedus 的训练时间轴标出 **7× Speedup**（更多专家、更短时间达到相近质量）。右侧是 **OlMoE**（他称为 AI2 的开源 MoE 分析，口播说 “AIQ folks”）：在 **128 张 H100** 上训练 **1.3B 稠密** 对照，和 **1.3B 激活 / 6.9B 总参数** 的 MoE。图注写 **~3× less FLOPs or tokens**，以及墙钟上 **~2× faster**。口播把训练加速说成「大概两倍之类」，与 OlMoE 图上的 ~2× 一致；7× 是 Fedus 那张时间轴上的标注，两者不要混。

![OlMoE：MoE 相对稠密对照约 2 倍墙钟、约 3 倍更少的 FLOP/token](../slides/04/04-00-39-00.webp)

*`[0:39:00]` Faster to train MoEs。左图仍是 Fedus，标注 7× Speedup；右图 Figure 4 MoE vs. Dense，引用 [OlMoE]。粉线 MoE，青线 Dense。*

「布丁里的证据」是已经发布的模型：按 **激活参数**（推理 FLOP、训练和部署的综合成本真正在乎的那个）看，MoE 往往明显强过稠密对照。DeepSeek v2 和更早的 DeepSeekMoE 出来时，他觉得是一次真正的转向：更少激活参数，质量相当甚至更好。

最后还有一条系统理由：MoE 多了一根 **并行轴**。系统课还要再过大约三讲才会细讲并行，但大模型已经放不进单卡，必须会切。每个专家天然是一块，可以放到不同设备上，再把激活路由过去——这就是后面会说的 **expert parallelism**。当然要付通信：把激活运到专家所在设备。是否划算，高度依赖拓扑；作业里也会碰到组网和切分。

西方开源大 MoE 他点了 **Llama 4** 和 OpenAI 的 **GPT-OSS**，并感叹西方开源发布大体停滞，例子不多但都是一线。更多研究和训练发生在中国：**Qwen、DeepSeek、MiniCPM** 等很早就把 MoE 做起来并推广。早期 Qwen 1.5 MoE 用大约 **2.7B 激活** 打过当时许多 7B；DeepSeek 和 Qwen 的早期证明，说服了开源社区这是正路。他特别推荐读早期 DeepSeekMoE 论文里的消融（稠密层、hash 路由、switch 路由等）。他判断：至少未来几年，大模型都会是 MoE。

那为什么 2022 年 Google 已经在推，却要到 **2024 年之后** 才真正普及？因为基础设施复杂：专家难高效并行，参数多、单卡塞不下，训练还容易「炸」。目标函数也偏启发式、有时不稳定（Zoph et al. 2022）。课上有一页叠了「Why haven’t MoEs been more popular?」和一张对比柱状图，画面较乱，这里不嵌入；论点就是上面两条：**基础设施复杂 / 更吃多机**，以及 **训练目标启发式、有时不稳**。

还有一个训练时的关键难点，他提前剧透：如果训练时把所有专家都打开，路由会很好学，但那就付了全部 FLOP，稀疏的好处没了。真正难的是训练时也只激活 1 个或 \(k\) 个专家——你看不到没被选中的反事实专家，却必须学会路由。问题带点 RL / bandit 的味道，但社区 **并不用 RL 或 bandit 来解决**，而是靠启发式和「深度学习魔法」。路由粒度是 **token 级**：每个 token 选专家。路由器本身极朴素，就是输入和专家方向的一次矩阵乘 / 内积，不会先判断「这是不是医学问题」。

## 15. 设计轴：路由、专家大小、训练目标

可变的东西他分成三根轴：**路由函数、专家尺寸、训练目标**。无论哪一种，都不会激活全部专家，所以总会做某种 **Top-K**。路由可以是：

- **Token 选专家**（token choice）；
- **专家选 token**（expert choice）；
- 用优化做 **全局匹配**。

几乎所有现代 MoE 都是 **token-choice Top-K**。OlMoE 里 token choice 的验证损失和下游分通常好于 expert choice；expert choice 也能训，但更难成为标准。他提到或许有某个未发布的 Llama 4 变体用过 expert choice，但不视为强证据。

最常见的路由器就是一个小线性投影：每个专家一个方向，对输入做内积，最近的被选中。这条线从 **Switch Transformer、GShard**（早期 Google），到 **Grok、Mixtral、DBRX、DeepSeek** 等都在用；\(k\) 各篇不同，但机制就是内积。一个让他一直觉得奇妙的事实是：很多论文表明 **甚至不必学路由**——把 \(x\) **哈希** 到不同 FFN，也有收益，只是不如学出来的 Top-K。哈希是常见基线，部署里基本不用。

如果从经典学习理论看，这就是「\(n\) 里选 \(k\)、只观测选中的」的 bandit，**RL 学路由** 才是「正统」想法，最早可追到 **Bengio 2013**。它不是现在的主流：RL 算法和随机性开销都大，而简单 Top-K 加上一套启发式已经够用，没必要更复杂。

他还喜欢、但认为太贵所以没在大规模出现的一招：先算 token–专家的全部两两分数，再解 **线性指派**（Clark ‘22 一类）。有时效果好，相对其它方法极贵。

Top-K 的具体形式，和 DSA、以及 H-Net 等论文里的模式很像，是值得记住的原语。输入先过一个轻量层得到与各专家的分数，做 softmax，再取 Top-K 当门，去调制各专家 FFN；门就是专家权重与输入的内积。一点实现分歧：有的模型（屏幕写 DeepSeek V1–2，Grok、Qwen 也这样做）按一种方式打分；**Mixtral、DBRX、DeepSeek v3 是在 Top-K 之后再 softmax**。

## 16. 细粒度专家 + 共享专家：DeepSeek 设计变成新标准

DeepSeekMoE 带起、现在被广泛使用的想法是 **共享专家（shared experts）**，源头还可以追到 DeepSpeed MoE。直觉：有些处理是所有 token 都需要的，不必每次都让「会变的专家」去重做。于是把原来的专家切得更细，拿出一部分 **永远开启、绕过路由器** 的共享专家，其余仍由路由条件激活。这样可以把「公共建模」卸到共享专家上，让路由专家更专门。

DeepSeek 的消融（0 个共享 + 较粗的 16 个路由专家，对照更细的切分 + 1 个共享）表明：专家更细、加上共享，一般都有收益；TriviaQA、NaturalQuestions 一类上，有没有共享专家的差距很明显。他的概括是：**更多专家、共享专家，似乎都有帮助。**

**OlMoE** 作为西方少有的仔细受控研究，结论略有出入：**细粒度专家有收益，共享专家几乎没有。** 上排比较「32 routed」和「31 routed + 1 shared」，曲线几乎贴在一起；下排比较 64 / 32 / 8 个专家，更多专家（尤其下游如 MMLU Var）看起来更好。

![OlMoE 消融：细粒度专家有帮助，共享专家几乎没有](../slides/04/04-00-56-55.webp)

*`[0:56:55]` Ablations from OlMoE。标题原句：Gains from fine-grained experts, none from shared experts。*

尽管如此，后来的多数 MoE 仍跟 DeepSeek 这条设计。早期三家来自 Google，然后是西方的 Mixtral、DBRX、Grok；从 DeepSeek v1 起，细粒度 + 共享成为标准，类似于稠密 Transformer 里的 Llama 设计。Qwen 3.5、GLM 等现代模型里两者都还在。关于并行：共享专家 **没有**「分到不同设备就省通信」的好处——每个激活都要走它们；工程上可以把共享专家复制到各设备，用显存换通信。

下面这张表是课上给出的近期配置（数字以屏幕为准）：

![近期 MoE 的路由配置：路由专家数、激活数、共享数、细粒度比](../slides/04/04-00-57-20.webp)

*`[0:57:20]` Expert routing setups for recent MoEs。列是 Routed / Active / Shared / Fine-grained ratio：*

| Model | Routed | Active | Shared | Fine-grained ratio |
| --- | ---: | ---: | ---: | --- |
| GShard | 2048 | 2 | 0 | |
| Switch Transformer | 64 | 1 | 0 | |
| ST-MOE | 64 | 2 | 0 | |
| Mixtral | 8 | 2 | 0 | |
| DBRX | 16 | 4 | 0 | |
| Grok | 8 | 2 | 0 | |
| DeepSeek v1 | 64 | 6 | 2 | 1/4 |
| Qwen 1.5 | 60 | 4 | 4 | 1/8 |
| DeepSeek v3 | 256 | 8 | 1 | 1/14 |
| OlMoE | 64 | 8 | 0 | 1/8 |
| MiniMax | 32 | 2 | 0 | ~1/4 |
| Llama 4 (maverick) | 128 | 1 | 1 | 1/2 |

注意：后面 DeepSeek v3 架构页写的是 Fine-grained **(258)**、8 active、1 shared，与表里 Routed=**256** 差 2，笔记两处都保留。

## 17. 训练 MoE：稀疏不可微，实践中用的是启发式均衡损失

训练的核心矛盾：训练时也必须稀疏，否则付不起全部专家的 FLOP；但稀疏的门控 **不可微**，也看不到没选中的专家。屏幕列出三条出路，并问「猜猜实践中用哪条」——答案是第 3 条。

![训练 MoE 的三条路：RL、随机扰动、启发式均衡损失；实践中是第三条](../slides/04/04-00-57-58.webp)

*`[0:57:58]` How do we train MoEs? Major challenge: we need sparsity for training-time efficiency… But sparse gating decisions are not differentiable! Solutions: 1. Reinforcement learning to optimize gating policies；2. Stochastic perturbations；3. Heuristic ‘balancing’ losses. Guess which one people use in practice?*

**RL（例如 REINFORCE，Clark et al. 2020）** 能用，但梯度方差和复杂度让它不是赢家；同篇论文里的其它方法往往已经打得过它。「正确的解」并不等于「被广泛使用的解」。

**随机近似** 更接近启发式。**Shazeer et al. 2017**（最早那批 MoE）在路由内积上加与输入尺度相关的 **高斯扰动**，再 Top-K + softmax。分数接近的专家会被随机打破平局，有助于探索；有用的专家会被梯度推高。效果是专家更稳健，softmax 也让模型学会给 \(k\) 个专家排序，而不是硬切。**Fedus et al. 2022** 改成 **均匀乘性扰动**（jitter），目的同样是让专家别那么脆；但 **Zoph et al. 2022** 后来拿掉了它。后续消融甚至显示：不做这些随机 / 鲁棒性技巧，稳定性和最终质量反而更好。所以随机探索项 **不是必须的**。

真正在用的，是一套针对 **专家崩塌 / 饥饿** 的均衡启发式。若只做普通 SGD、忽略探索：先被选中的强专家拿到更多信号，权重变得更大，于是更常被选中，「富者愈富」，最后少数专家吃掉一切。这是启发式训练必须解决的核心问题。

Switch Transformer 的做法是在语言建模损失上再加一项，让「分到某专家的 token 比例」\(f_i\) 和「路由分给它的概率质量」\(P_i\) 的内积变小。公式本身不像从第一原理推出来的；看梯度更清楚：对 \(P_i\) 的导数正比于分到该专家的 token 比例，所以 **用得越勤，下压越狠**。屏幕（讲义转写）写过形如 \(\frac{\alpha N}{T^{2}}\sum \mathbf{1}_{\arg\max p(x)=i}\) 的导数，含义就是「更频繁的使用 = 更强的下权」。

DeepSeek v1–2 几乎是把这套搬过来，再加一层系统意识：

- **Per-expert balancing**：和 Switch 相同，\(\mathcal{L}_{\mathrm{ExpBal}}=\alpha_1\sum_i f_i P_i\)，其中 \(f_i\) 是选中专家 \(i\) 的 token 比例，\(P_i\) 是路由概率质量的平均；
- **Per-device balancing**：把上面的 \(f,P\) 按设备聚合，让各机利用率都打满，而不只是专家之间均匀。

![DeepSeek v1–2：专家均衡（同 Switch）再加上按设备聚合的均衡](../slides/04/04-01-09-50.webp)

*`[1:09:50]` Example from deepseek (v1-2)。上框 (12)–(14) 是 \(\mathcal{L}_{\mathrm{ExpBal}}\)、\(f_i=\frac{N'}{K'T}\sum_t \mathbb{1}(\text{Token }t\text{ selects Expert }i)\)、\(P_i=\frac{1}{T}\sum_t s_{i,t}\)；下框 (15)–(17) 是 \(\mathcal{L}_{\mathrm{DevBal}}\)，\(f_i'\)、\(P_i'\) 按设备上的专家集合 \(\mathcal{E}_i\) 聚合。*

有同学问：专家若均匀地分在设备上，把 per-expert 损失拧满，是不是已经蕴含 per-device？他的理解是：你 **并不想** 把 per-expert 拧到完全均匀，那会伤害训练动态；但设备均衡又重要到愿意再加一点损失去推。

**DeepSeek v3** 改成给每个专家一个偏置 \(b_i\)，用在线学习把更饿的专家「拉上来」，他们称为 **auxiliary loss free balancing**。屏幕立刻补了一句：**(but the approach is not fully aux loss free..)**——他们仍加了 **sequence-wise** 的互补均衡损失，防止单条序列内部极端失衡：

\[
g'_{i,t}=\begin{cases}s_{i,t},& s_{i,t}+b_i\in\operatorname{Topk}(\{s_{j,t}+b_j\},K_r)\\0,&\text{otherwise.}\end{cases}
\]

以及 \(\mathcal{L}_{\mathrm{Bal}}=\alpha\sum_i f_i P_i\) 那一组 (17)–(20)。也就是：主策略尽量去掉难看的辅助损失，但还没有完全摆脱。

![DeepSeek v3：专家偏置 + 所谓 aux-loss-free，但仍保留 sequence-wise 辅助损失](../slides/04/04-01-07-50.webp)

*`[1:07:50]` DeepSeek v3 variation – per-expert biases。屏幕强调 They call this ‘auxiliary loss free balancing’，并引用 Complementary Sequence-Wise Auxiliary Loss 那段原文。*

如果把负载均衡损失整个拿掉，后果是「相当灾难性的」。OlMoE 的消融里，有 LBL 的粉线训练 / 验证都正常；去掉之后损失明显变差。更说明问题的是专家占用：没有均衡时，几乎所有 token 冲进两三个专家（下左图黄 / 粉那两坨占满 batch）；有均衡时，各专家占用被摊平。没有它，等于训练中途把大量参数扔了。

![去掉负载均衡：损失变差，而且几乎只有两三个专家在干活](../slides/04/04-01-08-50.webp)

*`[1:08:50]` What happens when removing load balancing losses? 出自 OlMoE Figure 9 / 10。粉 LBL，青 No LBL。下排是第一层 MoE 在 batch 内各专家所占 token 比例。*

他觉得这件事仍然惊人：对象不可微、还做 Top-K，真正需要的却只是一项把专家摊平的损失，其余就当可以直通梯度，模型就能训起来。机制是两股力量对冲：有用的专家会被正强化，均衡损失又把「跑得太快的」往下按。同一套路已经出现在 DSA，也会出现在试图去掉分词器的 H-Net 一类工作里——**Top-K + 辅助均衡** 多半会成为未来架构的常用零件。

关于「专家是不是医学专家、法律专家」：有论文可视化过路由，因为路由器太简单，看不到那种语义分工。更常见的是标点走一个专家、某类符号走一个、非英语字符集走一个，而不是「华尔街日报专家」。

## 18. 系统侧：专家并行、结构化稀疏、降维通信、以及曾经的「掉 token」

标准并行包括数据并行（把数据切开；batch 用尽就到头）和模型并行（沿模型的天然切口切；切口用尽也到头）。**专家并行** 再给一根轴。实现上还可以吃 GPU 对稀疏矩阵乘的支持：同一卡上多个专家，不要做成许多个小 GEMM，而要用（最简单地）块对角、或硬件原生支持的结构化稀疏，把专家和输入乘得又干净又快。这是硬件与架构的共设计。

通信是专家并行的账单。Nemotron 3 的新想法是：共享专家可以保持大维度、不必通信；需要送到别的设备的路由专家激活，先把残差流 **降维再做集合通信**，用较小的向量换通信，同时不必把整个隐维度都做小。

一段已经基本被解决的「趣闻」：**朴素 MoE 推理会引入额外随机性。** 若专家在输入分布上并不完美均衡，热门专家的队列会堆积，最终开始 **丢 token**。早期基础设施会静默丢掉，当作送回一个零，继续算。于是出现古怪现象：别人的请求占了你要用的专家，你的结果变差——**token dropping 发生在 batch 级，别人的 query 可能丢掉你的 token**。他说近年「掉得更少的」架构和 **MegaBlocks** 等常见开源框架已经基本消除这个问题。

## 19. 稳定性、微调过拟合、以及已经过气的 Upcycling

上一讲的稳定性直觉是：指数和除法危险，所以 softmax 是危险区。MoE 的路由器又引入 **一次 softmax**。Zoph 等人早期就专门写过 MoE 稳定性。常见做法是：**只把专家路由器做成 Float32**，有时再加路由上的 **z-loss**（上一讲已经见过，用来管 softmax 的 log-sum-exp）。z-loss 在 MoE 路由器上很早就流行；OlMoE 去掉 z-loss 会看到更尖的训练损失尖刺。

微调也烦人：参数太多，硬微调专家很容易严重过拟合。稠密模型的 train / val 还比较靠近；稀疏 MoE 的泛化缺口可以非常大（他提到某个 GLUE 任务上的图）。常见干预包括：微调非 MoE 的 FFN、更常见的是 **只微调注意力**；如果模型里还有非 MoE 层，也可以只动那些。另一条「苦涩教训」版本：数据不够就换数据——DeepSeek 的方案是用很多数据（屏幕写 **1.4M SFT**）在微调阶段几乎把 MoE 再训一遍，缺口会小得多。Zoph 的方案则是微调非 MoE MLP。

**Upcycling** 是：先有一个训好的稠密模型，把 MLP **复制成许多专家**，路由器随机初始化，再继续训。随机路由会让专家逐渐分化，最终得到 MoE。早期论文显示，把稠密模型 upcycle，比继续训同一个稠密模型，语言建模可以更好。MiniCPM 把他 的 **2.4B** 升到 **13.4B** 总参（讲义写 top-k=2、8 专家、约 4B 激活，约 **520B** token），有接近「白捡」的收益。Qwen MoE 从 **Qwen 1.8B** 初始化，top-k=4、60 个专家中 4 个共享，得到 Qwen 1.5-MoE-A2.7B，是较早、也较成功的大规模 upcycling 之一。

![Qwen 1.5-MoE-A2.7B：从 1.8B 稠密 upcycle，2.7B 激活打到接近 7B 稠密](../slides/04/04-01-21-30.webp)

*`[1:21:30]` Upcycling example – Qwen MoE。屏幕表：*

| Model | #Parameters | #(Activated) | MMLU | GSM8K | HumanEval | Multilingual | MT-Bench |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral-7B | 7.2 | 7.2 | 64.1 | 47.5 | 27.4 | 40.0 | 7.60 |
| Qwen1.5-7B | 7.7 | 7.7 | 64.6 | 50.9 | 32.3 | — | — |
| Gemma-7B | 8.5 | 7.8 | 61.0 | 62.5 | 36.0 | 45.2 | 7.60 |
| DeepSeekMoE 16B | 16.4 | 2.8 | 45.0 | 18.8 | 26.8 | — | 6.93 |
| **Qwen1.5-MoE-A2.7B** | **14.3** | **2.7** | **62.5** | **61.5** | **34.2** | **40.8** | **7.17** |

底部：Similar architecture / setup to DeepSeekMoE, but one of the first (confirmed) upcycling successes。

他补了一句：过去一年几乎没再见 upcycled 模型。现在人们直接把英雄训练跑在 MoE 上，不必再「先训稠密再转换」。这个选项仍然值得知道。

## 20. 串一遍 DeepSeek MoE v1–v3，外加 MLA 与 MTP

他把 DeepSeek 的演进当作收束案例，并再次建议去读这些写得很细的论文。

**v1（屏幕：16B – 2.8 active）**：已经是现代 MoE 的原型。**Shared (2) + Fine-grained (64/4) experts**，标准 Top-K 路由，标准的专家 + 设备辅助均衡。他称为「某种柏拉图理想型的 MoE」。

![DeepSeek MoE v1：2 个共享 + 细粒度 64/4，标准 Top-K 与专家/设备均衡](../slides/04/04-01-22-10.webp)

*`[1:22:10]` DeepSeek MoE v1-v2-v3，V1 (16B – 2.8 active)。左：\(h_t'=u_t+\sum_i \mathrm{FFN}_i^{(s)}(u_t)+\sum_i g_{i,t}\mathrm{FFN}_i^{(r)}(u_t)\)，\(s_{i,t}=\mathrm{Softmax}_i(u_t^{\top}e_i)\)，\(g_{i,t}\) 由 Top-K 选出；右：标准 \(\mathcal{L}_{\mathrm{ExpBal}}\)。*

**v2（236B – 21 active）**：Shared (2) + Fine-grained **(160/10)** experts，**6 active**。新东西主要是系统： **Top-M device routing**（先为每个 token 选亲和度最高的 \(M\) 台设备，再在这些设备上的专家里做 Top-K；屏幕摘录说实践中 \(M>3\) 时，这种受限路由可以接近不受限 Top-K），以及同时平衡 **进、出** 通信的 **communication balancing loss** \(\mathcal{L}_{\mathrm{CommBal}}=\alpha_3\sum_i f_i''P_i''\)。他的点评：成功的语言模型训练不只是深度学习，还要真正尊重系统。v2 反映的就是这种哲学。

![DeepSeek MoE v2：236B / 21 激活，Top-M 设备路由与通信均衡损失](../slides/04/04-01-23-05.webp)

*`[1:23:05]` DeepSeek MoE v2。V2 (236B – 21 active)；Shared (2) + Fine-grained (160/10) experts, 6 active。*

**v3**：屏幕标题误写成 **V2 (671B – 37 active)**，口播明确是 **v3**。结构是 **Shared (1) + Fine-grained (258) experts, 8 active**（与第 16 节表里 Routed=256 略有出入）。新东西：**Sigmoid+Softmax topK + topM**（分数改成 \(s_{i,t}=\mathrm{Sigmoid}(u_t^{\top}e_i)\)，再按 Top-K 归一），以及 **Aux-loss-free + seq-wise aux**（见第 17 节的偏置方案）。整体仍是同一家族，权重和均衡方式有迭代。

![DeepSeek MoE v3：671B / 37 激活；屏幕标题误写为 V2](../slides/04/04-01-23-22.webp)

*`[1:23:22]` DeepSeek MoE v3。请注意标题那行写成了 V2 (671B – 37 active)，按口播这是 v3。New things: Sigmoid+Softmax topK + topM；Aux-loss-free + seq-wise aux。*

因为已经讲到 v3，他把另外两块也过一下。

**MLA（Multihead Latent Attention / Multi-Head Latent Attention）**：不要直接从隐状态出 Q、K、V，先出更低维的 **latent** \(c\)，再由 \(c\) 生成 QKV。推理时 KV cache 只需存 \(c_t^{KV}\)，可以小得多。\(W^{UK}\) 还可以并进 Q 的投影。他们也对 query 做压缩，以节省训练显存。复杂性是 **与 RoPE 冲突**：没有 RoPE 时，内积可以写成对 \(c_t^{KV}\) 的形式，缓存仍然成立；有旋转之后，\(R_q,R_k\) 没法干净地吸进对 \(c\) 的线性里。解决办法是留出 **少数非 latent 的 key 维专门旋转**。屏幕图里可以看到 \(c_t^Q\)、\(c_t^{KV}\)（推理时缓存）以及一部分带 RoPE 的 \(k^R\)。

![MLA：用低维 latent 生成 QKV，KV cache 只存 c；RoPE 要留出可旋转的非 latent 维](../slides/04/04-01-24-22.webp)

*`[1:24:22]` Bonus: What else do you need to make DeepSeek MoE v3? MLA : Multihead, latent attention。Basic idea: express the Q, K, V as functions of a lower-dim, ‘latent’ activation。图中标了 Cached During Inference 的 \(c_t^{KV}\)。*

**MTP（multi-token prediction）**：用一些轻量模块同时预测未来多步，统计上可能让模型「多看一步」，系统上则内置了投机解码（speculative decoding）的草稿——Percy 会在推理课展开。屏幕立刻注明：**But they only do MTP with one token ahead**。右边对照的是 EAGLE 的草稿模型示意图。他觉得这是很酷的想法，但 **并没有怎么流行开来**。

![MTP：轻量模块预测未来 token；屏幕注明他们实际上只多预测 1 步](../slides/04/04-01-25-10.webp)

*`[1:25:10]` MTP: Have small, lightweight models that predict multiple steps ahead。(But they only do MTP with one token ahead)。左是 DeepSeek v3 的 MTP 模块串，右是 EAGLE。公式：\(h_t^{k}=M_k[\mathrm{RMSNorm}(h_t^{k-1});\mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))]\)，再经 Transformer 与 OutHead。*

收束三句话与屏幕 MoE summary 一致：MoE 利用稀疏性，不是每个输入都需要完整模型；离散路由很难，但 Top-K 启发式在规模上能用；现在已经有大量证据表明 MoE 有效而且合算，它们会留下去，所以应该懂它们如何工作。

## 21. 工程经验

- **先榨干常数，再改复杂度。** FlashAttention 没有取消 \(n^{2}\)，但在 A100 上能把短序列的 ~36 TFLOPs/s 提到两倍，并用「不物化注意力矩阵」让 16k 从 PyTorch OOM 变成可跑（FlashAttention-2 在 16k 约 **176** TFLOPs/s）。DSA 的 indexer 也仍是二次，省的是低维 / 低精度的常数，以及把全注意力限制在有上界的 \(k\) 上。他原话：有时不要太纠结二次还是非二次。
- **线性注意力能在生产里用，是因为「对偶 + 混合」，不是因为纯线性已经够强。** 结合律把 \((QK^{\top})V\) 重排成 \(Q(K^{\top}V)\)，从 \(n^{2}d_k+n^{2}d_v\) 变成 \(2n d_v d_k\)；同一套更新既可以当并行矩阵乘来训，也可以当固定状态的 RNN 来推。丢掉 softmax 是有损的那一步。截至本讲，大规模上被验证的都是 hybrid：Minimax **7:1**、Nemotron 3 **约 3:1**、Qwen 3.5 / Next **3:1 GDN**。受控消融里，小混合比几乎不掉点，纯 RNN 会明显掉。设计约束是：循环里的系数尽量只依赖当前输入，对偶才还在。
- **Mamba-2 / GDN 可以记成「线性注意力 + LSTM 式的门」。** Mamba-2 用 \(\gamma_t=f(x_t)\) 决定忘多少状态；GDN 再用 \(\beta_t\) 决定写不写，并沿 \(k_t\) 做 \(I-\beta_t k_t k_t^{\top}\) 的擦除。\(v_t^{\top}D\) 只是输出残差，不是核心状态论证。这些式子和 fast weight / test-time training / 元学习最小二乘多次重逢。
- **DSA 是正交的一条工程路径。** 短上下文预训 → 长上下文扩展时再打上 lightning indexer，不必从零带着不可微 Top-K。DeepSeek v3.2、GLM-5 说明质量可以接近当时前沿，prefill / decode 随长度涨得更慢。选择阶段用低精度、混合阶段用全精度，是他对 FP4 一类问题的直觉。
- **MoE 的心智模型是「同样 FLOP、更多（稀疏）参数」。** Fedus 2022 里专家从 1e 到 256e、激活不变，test loss 下降；OlMoE 在 128×H100 上用 1.3B 激活 / 6.9B 总参对照 1.3B 稠密，大约 **2×** 墙钟、**3×** 更少 FLOP/token。过了一定规模，开源发布以 MoE 为主；激活参数才是比总参数更相关的成本口径。
- **路由器要极简，难的是训练时的稀疏。** 实践几乎全是 token-choice Top-K，路由器就是一次内积。RL 和线性指派「更正确」，但不是现在能规模化的。哈希路由作为基线居然也有收益。训练时必须稀疏，否则没有效率；于是门控不可微——社区的答案不是 RL，而是 **均衡损失**（再加设备 / 通信均衡）。DeepSeek v3 的「aux-loss-free」仍然留了 sequence-wise 辅助项。去掉均衡会专家崩塌，大量参数作废。
- **细粒度 + 共享专家是当前默认图纸，但共享并非所有消融都买单。** DeepSeek v1 起成为标准（类似 Llama 对稠密模型的地位）；OlMoE 认为共享几乎没帮助、细粒度有帮助。共享专家没法靠分片省通信，常靠复制换带宽。表里 Llama 4 Maverick 是 128 routed / 1 active / 1 shared，和 Mixtral 的 8/2/0 已经不是同一代设计。
- **系统是一等公民。** 专家并行多一根轴，但也引入通信；Nemotron 3 用「先降维再通信」管账单。早期推理栈会静默丢 token，造成跨用户的随机性，MegaBlocks 一类已经基本修掉。路由器建议 Float32，必要时加 z-loss。微调专家很容易过拟合：只微调注意力 / 非 MoE 层，或像 DeepSeek 那样上 **1.4M** 级 SFT。Upcycling 曾经有过 MiniCPM、Qwen 1.5 MoE 的成功，但「先训稠密再转换」已经不再是今年的主流。
- **DeepSeek 线是值得精读的一条进化。** v1：16B / 2.8 激活，2 共享 + 64/4 细粒度，标准均衡；v2：236B / 21 激活，加上 Top-M 设备路由和通信均衡；v3：671B / 37 激活，Sigmoid+Softmax、偏置式均衡，再配 MLA（低维 \(c\) 做 KV cache，RoPE 留非 latent 维）和 MTP（屏幕写明他们实际只多预测 1 步）。读这些论文，既是学 MoE，也是学「把系统约束写进架构」。

## 22. 重点回顾

- 本讲改 Transformer 的两块：注意力（为了更长上下文）和 MLP（MoE，为了同样计算下更多参数）。
- 窗口拉长后，注意力的二次代价会压过近似线性的 FFN。基础对策是局部+全局混合，以及 FlashAttention 这类常数级系统优化；要到百万级 token，需要更激进的结构。
- 线性注意力的起点是忘掉 softmax 后的结合律 \((QK^{\top})V=Q(K^{\top}V)\)，复杂度从 \(n^{2}d_k+n^{2}d_v\) 变成 \(2n d_v d_k\)；它与 \(S_t=S_{t-1}+k_tv_t^{\top}\)、\(y_t=q_t^{\top}S_t\) 对偶，训练并行、推理像 RNN。有损的是丢掉 softmax，不是对偶本身。
- 在循环上只加「输入依赖」的门，对偶仍在：Mamba-2 的 \(\gamma_t\)，GDN 再加 \(\beta_t\) 与沿 key 的擦除。Minimax 7:1、Nemotron 3 约 3:1、Qwen 3.5 / Next 3:1，都是混合而不是纯线性。小混合比几乎不掉点。
- DSA 用轻量 indexer 做 Top-K 再对子集做全注意力，不是线性时间，但可后置于长上下文扩展；DeepSeek v3.2 与 GLM-5 是课上的存在证明。
- MoE：同样 FLOP、更多稀疏参数通常更好，且多一根专家并行轴。主流是 token-choice Top-K + 细粒度 / 共享专家 + 均衡损失（设备 / 通信均衡、v3 的偏置方案）。不要幻想完全没有辅助损失。DeepSeek v1→v3 外加 MLA、MTP，是他把架构与系统放在一起看的收束例子。
