# 第 3 讲：Architectures（现代 Transformer 的架构选择与超参数）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和论文图表已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/03/` 下，正文用相对路径 `../slides/03/文件名.jpg`。本讲是讲台加投影录屏，抽帧里有大量讲者人像，正文只嵌入干净的幻灯片，不放人像帧。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 3: Architectures** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto**（口播自称、课上也写 **Tatsu**） |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 29 分 14 秒**（Invidious `lengthSeconds=5354`） |
| 上课日期 | 按课站周一 / 周三节奏，约在 **2026 年 4 月 6 日（周一）**；YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 15 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=lVynu4bo1rY |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_03.pdf`（标题是 *Everything you didn’t want to know about LM architecture and hyperparameters*）。笔记只写视频里真正讲到或屏幕上出现的内容，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整 VTT 已保存，覆盖到结尾 `[1:29:08] Thanks.`
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕上有一处作者拼写 **Salazar and Ngyuen**（常见拼写是 Nguyen），笔记保留屏幕写法。口播把 Tay et al 听成含混的名字，屏幕写的是 **Tay et al 2021**。z-loss 口播先说 Devlin 2024，马上改成 **2014**，屏幕也是 2014。
- 时间戳格式为 `[时:分:秒]`。画面在讲台人像和投影幻灯片之间切换。

## 如何使用这份笔记

- 本讲是一次「向别人的训练经验学习」的调查：先对照作业 1 里要实现的现代 Transformer，再看各大模型在归一化、激活、位置编码、超参数和稳定性上的共识与例外。MoE 和更多注意力替代方案留到第 4 讲。
- 文末有单独的「工程经验」节。

## 目录

- [1. 开场：架构很难先验推出来，最好向别人的经验学习](#1-开场架构很难先验推出来最好向别人的经验学习)
- [2. 从原版 Transformer 到作业 1 的现代变体](#2-从原版-transformer-到作业-1-的现代变体)
- [3. 今年要覆盖什么：积木、超参数、稳定性](#3-今年要覆盖什么积木超参数稳定性)
- [4. Pre-norm 与 Post-norm：几乎所有人都同意的一件事](#4-pre-norm-与-post-norm几乎所有人都同意的一件事)
- [5. 残差外的 post-norm、double norm，以及「到处撒 LayerNorm」](#5-残差外的-post-normdouble-norm以及到处撒-layernorm)
- [6. LayerNorm 对 RMSNorm，以及丢掉 bias](#6-layernorm-对-rmsnorm以及丢掉-bias)
- [7. 激活函数与门控：ReLU、GeLU 和 *GLU](#7-激活函数与门控relugelu-和-glu)
- [8. 并行层：一个曾经时髦、现在不大流行的点子](#8-并行层一个曾经时髦现在不大流行的点子)
- [9. 位置编码：从正弦到 RoPE](#9-位置编码从正弦到-rope)
- [10. 超参数 1：前馈维数与模型维数之比](#10-超参数-1前馈维数与模型维数之比)
- [11. 超参数 2：头维、纵横比与词表大小](#11-超参数-2头维纵横比与词表大小)
- [12. Dropout、权重衰减：看起来像正则，其实常常在帮优化](#12-dropout权重衰减看起来像正则其实常常在帮优化)
- [13. 稳定性：z-loss、QK-norm 与 logit soft-capping](#13-稳定性z-lossqk-norm-与-logit-soft-capping)
- [14. GQA / MQA：为推理省下 KV cache](#14-gqa--mqa为推理省下-kv-cache)
- [15. 滑动窗口与交错的全局 / 局部注意力](#15-滑动窗口与交错的全局--局部注意力)
- [16. 工程经验](#16-工程经验)
- [17. 重点回顾](#17-重点回顾)

---

## 1. 开场：架构很难先验推出来，最好向别人的经验学习

`[0:00:05]` Tatsu 说架构这件事对他来说一直相当不好懂（inscrutable），所以这讲的办法是：**把现代论文里大家都做了什么摊开来看**。他给这讲起的名字是 **Everything you didn’t want to know about architectures and hyperparameters**——大家其实更希望活在一个只需知道 VC 维之类干净理论工具的世界里，但现实不是那样。

最好的学习方式，甚至比听这堂课更好，是自己去训模型、试不同架构，这也是这门课的哲学。可是完整设计空间既没有那么多算力，也没有那么多时间去穷举。所以他认为 **第二好的办法，是学习别人的经验**：别人做了哪些选择？哪些选择在所有有效架构里几乎固定？哪些改了也不怎么伤性能？

![本讲目标：先看现代 Transformer，再看大家的共同点与可变动的部分](../slides/03/03-00-01-45.webp)

*`[0:01:45]` 屏幕 Outline and goals：Quick recap of a modern transformer（就是作业里要实现的那个）；What do most of the large LMs have in common?；What are common variations to the architecture / training process?。Today’s theme：the best way to learn is hands-on experience；the second best way is to try to learn from others’ experience。*

---

## 2. 从原版 Transformer 到作业 1 的现代变体

`[0:01:47]` 多数同学见过 **Vaswani et al.** 的原版 Transformer。那套标准选择是：注意力本身没有位置依赖，于是加上 **正弦 / 余弦位置编码**；非线性用 **ReLU**；归一化是 **post-norm**（后面会细讲）。

作业 1 要求实现的，已经不是这套「香草」版本，而是一套更现代的变体：

- 把 **LayerNorm 移到每个 Transformer block 的前面**（放在非残差支路上，也就是 pre-norm）；
- 使用 **RoPE（Rotary position embeddings）**；
- 前馈层用 **SwiGLU**，而不是 ReLU（口播有一句「SwiGLU GeLU and not ReLU」，屏幕写的是 **SwiGLU, not ReLU**，笔记以屏幕为准）；
- 线性层（以及 layernorm）**没有 bias（常数项）**。

为什么挑这些？一个直白的原因是：**很多是从 Llama 抄来的，而且大家都这么抄。** 真要自己训一个语言模型，马上就会撞上「这么多旋钮，到底选哪个」。

![作业 1 的现代变体：pre-norm、RoPE、SwiGLU、无 bias](../slides/03/03-00-02-20.webp)

*`[0:02:20]` 左图是整体栈（Token Embedding → 若干 Transformer Block → Norm → Linear / Softmax）。中间放大一个 block：残差主干上先 Norm，再 Causal Multi-Head Self-Attention w/ RoPE，Add 回去；再 Norm，再 Position-Wise Feed-Forward，再 Add。右侧 Differences 四条与上文一致，并问：Why did we pick these? What should you pick?*

他看待架构的方式，是把每年新出来的模型铺在桌上，看能挑什么、该挑什么。Percy 会因此开他玩笑，但他每年都为这堂课扫一遍。去年本以为只有几篇，结果 **Qwen2、Gemma 3、InternLM2、Nemotron-4** 等加起来有 **19 个新的稠密模型**。今年他以为不会再有那么多稠密 LLM 发布——稠密模型确实少了一些——先看到 Qwen3、**上周四刚出的 Gemma 4**、OLMo 3，还向 Percy 用 Marin 训的 AP 模型打了招呼，结果再一看仍有一大堆，而且 **其中多数其实是 MoE**。MoE 他说明天（第 4 讲）再讲。正因为模型如此多样，才能比较清楚地看见有哪些选择。

![2024–2025 年仍在不断出现新的稠密模型与技术报告](../slides/03/03-00-03-22.webp)

*`[0:03:22]` 屏幕标题 How should we think about architectures? Lots of architecture. Just in 2024-2025.. 贴了 Command A、OLMo 2、Phi-4 / Phi-3、SmolLM2 等报告封面。口播强调去年光稠密模型就有约 19 个新发布。*

他做了一张对照表（课末还会回来）：从原版 Transformer 起，已经有一批自回归语言模型可以放在一起问——词表多大？用哪种 LayerNorm？用哪种位置编码？趋势相当清楚。

---

## 3. 今年要覆盖什么：积木、超参数、稳定性

`[0:04:53]` 今天分三块：

1. **常见架构变体**（Transformer 的积木）：激活 / FFN、注意力变体、位置编码；
2. **那些「好像很重要、其实也不一定」的超参数**：`ff_dim` 该不该是 hidden 的 4 倍？多头的维数加起来是否必须等于 `model_dim`？词表该有多少个元素？
3. **让模型稳定训下去的低层技巧**。把稳定性放在这讲，是因为它和架构变体绑得很紧。

更高一层的提醒是：架构是一组很复杂的权衡。它必须 **从数据里学到东西（泛化）**，必须 **在 GPU 上训得有效率**，还必须 **不要在训练中途炸掉**。这些要求都会直接写进架构里，所以事情往往不那么优雅。

历史上的粗线条是：从原版 Transformer 到大约 GPT-3，大家在做各种实验，还没有统一的金标准；**Llama 2** 出来之后，几乎所有人都想训一个「自己的 Llama 2」，只做很小的改动；去年开始出现一批 **让训练更稳** 的架构修改；今年则有很多朝 **更长上下文** 走的变体。Llama 2 是一个明显的分水岭，之后探索又重新打开。

![今天三块：架构积木、超参数、稳定性技巧](../slides/03/03-00-04-58.webp)

*`[0:04:58]` Common architecture variations：Activations, FFN；Attention variants；Position embeddings。Hyperparameters that (do or don’t) matter：What is ff_dim? Do multi_head dims always sum to model_dim?；How many vocab elements? 最后一项是 Stability tricks。*

---

## 4. Pre-norm 与 Post-norm：几乎所有人都同意的一件事

`[0:07:31]` 架构上大家可以争论很多，但有一件事 **几乎所有人都同意**（屏幕写的是 in 2024）：原版 Transformer 里，**LayerNorm 放错了地方**。

原版做法把 LayerNorm 放在 **残差路径上**：主干是贯穿全网的残差流 \(x\)，注意力或 FFN 算出一个增量加回去，然后在每个组件末尾做 LayerNorm，希望梯度在层间稳定。另一种做法是 **prenorm**：把归一化放到残差流 **外面**、但放在每次计算 **之前**（在多头注意力前、在 FFN 前）。命名会有点乱：原先那种也可以叫 post-norm，他更愿意叫 **residual norm**，因为归一化就在残差路上。

**几乎所有现代语言模型都把 LayerNorm 推出残差流。** 一个有点好笑的例外是 **OPT-350M**：OPT 整体已经相当混乱，350M 这个规格更是在残差流里用了 post LayerNorm，他也不知道为什么只有这一档如此。屏幕还写：BERT 是 post-norm。图来自 **Xiong 2020**。要点是：把 LayerNorm 布置成 **不干扰左边那条主残差信号通路**。

![Pre-norm 把 LayerNorm 放到残差流之外、计算之前；现代模型几乎都这样做](../slides/03/03-00-07-30.webp)

*`[0:07:30]` 左列是残差路上带 LayerNorm 的 post-norm（棕底主干被切断）；右列是 prenorm：主干直通，LayerNorm 在 FFN / Multi-Head Attention 之前。右侧对照了 Post-LN Transformer 与 Pre-LN Transformer 的公式。底部：Almost all modern LMs use pre-norm (but BERT was post-norm)。括号里的例外是 OPT350M。*

为什么这件事如此统一？早期研究的动机，其实是想 **拿掉 warm-up**——现代训练其实也仍然做 warm-up，但当时很希望能去掉。人们很快发现，去掉 warm-up 会严重伤害稳定性和收敛。原版那种 post-norm + LayerNorm，在图上是紫色虚线，收敛不如 prenorm（即便没有 warm-up）。这是最初的动机。

真正让 prenorm 站住的，是把它移出残差流之后，对 **更深的网络和稳定性** 的含义。Tatsu 觉得最清楚的是 **梯度衰减（gradient attenuation）**。做架构的人常说一句口诀：**keep your residual stream clean（让残差流保持干净）**。Prenorm 里，\(x\) 可以从底部一直通到最终输出，反向时梯度也可以沿这条路直穿，信号传播简单，稳定性更好。初始化时 prenorm 的梯度尺度能保持住；post LayerNorm 则每过一个 block 都再归一化一次，会改掉反向梯度的范数。

实验上也看到，prenorm 下梯度尖峰的幅度和频率都更好。这是 **Salazar and Ngyuen**（屏幕如此拼写）较早仔细研究过的现象。稳定、以及能够把网络做深，对现代大模型都极其重要，所以「把 LayerNorm 移出残差流」被几乎所有人采用。

![早期数据：prenorm 即使不做 warm-up 也收敛得更好](../slides/03/03-00-09-42.webp)

*`[0:09:42]` 左图 English-Vietnamese development BLEU，来自 Salazar and Ngyuen 2019：紫色虚线 PostNorm+LayerNorm 明显偏低，若干 prenorm 变体更高。右上是 Xiong 2020 的 IWSLT 验证损失与 BLEU：Pre-LN（有无 warm-up）都优于 Post-LN。右下是 BERT 上的验证损失，Pre-LN 同样更好。口播特别提到紫色虚线是「原版 transformer 那种 postnorm + layer norm」。*

---

## 5. 残差外的 post-norm、double norm，以及「到处撒 LayerNorm」

`[0:12:46]` 如果残差流里放 LayerNorm 不好，那它为什么一定要放在计算 **之前**？按「不要污染残差流」的逻辑，放在计算 **之后**、但仍然在残差 **外面**，应当同样合理。最近不少模型正是这样做的：**Grok、Gemma 2、OLMo 2** 把 LayerNorm 挪到计算之后——这是一种 post-norm，但 **在残差流之外**。屏幕特别写： **Olmo 2 only does non-residual post norm**。

还有模型干脆 **到处都放**：计算前放一个，计算后再放一个（double norm）。后面讲稳定性时还会回来。另一条一直站得住的经验是：如果遇到稳定性问题，**可以把 LayerNorm 洒得到处都是**，通常会更稳。听起来荒唐，但每次有人遇到不稳，试着「在注意力里再扔一个 LayerNorm」，往往真的有用。QK-norm 就是后面会讲的例子。

![残差外的 post-norm / double norm：Grok、Gemma 2；OLMo 2 只做非残差的 post-norm](../slides/03/03-00-12-52.webp)

*`[0:12:52]` 标题 New things – ‘double’ norm or non-residual postnorm。问句：If putting LayerNorms in residual streams is bad.. Why not post-norm outside the stream? 左图主干上仍有 LayerNorm（经典 residual post-norm）；右图主干干净，LayerNorm 在 Attention / FFN 之后。底部点名 Grok、Gemma 2，以及 OLMo 2 只做非残差 post-norm。*

---

## 6. LayerNorm 对 RMSNorm，以及丢掉 bias

`[0:13:55]` 原版 Transformer 的 LayerNorm 是：对激活 \(x\) **减均值、除标准差，再缩放（以及通常再加 bias）**。这套方案并没有「算错」，很多模型也成功用它训过。但现在 **绝大多数（他觉得几乎所有）现代模型用的是 RMSNorm**：不减均值，也不加 bias，只做一次按均方根的缩放再乘 \(\gamma\)。

LayerNorm 的表达能力其实更强，并没有「必须用 RMSNorm」的表示论理由。实践上却几乎没有表达力损失，RMSNorm 能训得和 LayerNorm 一样好，而且 **更快**。这里系统和架构开始共设计：上一讲 Percy 讲过的 **算术强度**——我们希望 GPU 一直在做高强度的矩阵乘，而不是为了很小、又没有多少表达力的运算，把零碎内存搬来搬去。均值减法和 bias 如果帮不上大忙，就该去掉。

你也许会问：这不就是个只占 **0.17% 总 FLOPs** 的小操作吗？但 **FLOPs 不是运行时间**。统计归一化即便只有 0.17% 的 FLOPs，在某些负载下可以占到大约 **25% 的运行时间**（屏幕表是 **25.5%**）。小模型上更夸张，因为仍要把这些参数在快慢内存之间搬来搬去。

![为什么 RMSNorm：运算更少、参数更少；但只看 FLOPs 会误导](../slides/03/03-00-14-38.webp)

*`[0:14:38]` Modern explanation – it’s faster (and just as good)。Fewer operations（不算均值）；Fewer parameters（没有 bias 要存）。右侧先给出的是 LayerNorm 公式 \(y=(x-\mathbb{E}[x])/\sqrt{\mathrm{Var}[x]+\epsilon}\cdot\gamma+\beta\)。表（Ivanov et al 2023）：Tensor contraction **99.80%** 的 FLOP；Stat. normalization **0.17%**；Element-wise **0.03%**。底部：Matrix multiplies are the vast majority of FLOPs (and memory)。口播的要点是：别被这张「几乎全是 MatMul」的 FLOP 表骗了，真正的时间账在下一页。*

![FLOPs 不是 runtime：统计归一化只占 0.17% FLOP，却可占 25.5% 运行时间](../slides/03/03-00-16-55.webp)

*`[0:16:55]` 重要课：FLOPS are not runtime! 表补充了 % Runtime：Tensor contraction 99.80% FLOP / **61.0%** runtime；Stat. normalization 0.17% / **25.5%**；Element-wise 0.03% / **13.5%**。右侧框图里，左侧数字（如 43G）是 FLOPS，右侧（如 153）是 FLOP-to-memory ratio（算术强度）。LayerNorm 的强度很低。出处仍是 Ivanov et al 2023。口播提醒：这个 runtime 占比在很小的、不太像现代负载的模型上会特别极端，但足以说明这是一次「几乎免费」的系统优化。*

课堂问答：归一化的数据搬动为什么和「密度」如此不成比例？张量收缩（矩阵乘）的工作量主要在乘法；统计归一化的工作量主要在搬内存，而内存很慢。激活可以很大，于是仍会付出可观时间。

**Narang et al 2020**（他认为是 Google 的论文）在约 **2 亿** 参数的小 Transformer 上做了对照。屏幕上模型是 **223M** 参数、**11.1T** ops。切到 RMSNorm 后，每秒步数从 Vanilla 的 **3.50** 升到 **3.68**，而且最终损失和多项下游指标还更好（不是总能保证的，但是个不错的彩蛋）。于是几乎所有人都转过去了。

![Narang et al 2020：223M 的 Transformer 改用 RMSNorm 后，步速和多项指标都更好](../slides/03/03-00-18-00.webp)

*`[0:18:00]` Vanilla Transformer：Step/s 3.50，Final loss 1.838，SGLUE 71.66，XSum 17.78，WebQ 23.02，WMT EnDe 26.62。**RMS Norm**：Step/s **3.68**，Final loss **1.821**，SGLUE **75.45**，XSum **17.94**，WebQ **24.07**，WMT EnDe **27.14**（这些更好的格子在屏幕上加了粗体）。同表还有 Rezero、Fixup 等变体，整体不如 RMSNorm。口播说的「第三列 steps per second」和「更好的 performance」与这张表一致。*

更一般的版本：**Transformer 和神经网络里的 bias 项通常没那么有用。** 原版线性层都有 bias，现在多数实现（若不是门控）直接写成

\[
\mathrm{FFN}(x)=\sigma(xW_1)W_2,
\]

而不是 \(\max(0, xW_1+b_1)W_2+b_2\)。Bias 同样是算术强度不高、相对吃内存的东西，丢掉往往是一次免费的系统收益；有时它还会引入稳定性问题。主要理由仍是系统侧的简化。我们并不能事先从理论上证明丢掉 bias 一定没事，但大量实验和集体经验表明：在典型语言建模负载上，线性层和 RMSNorm 都可以去掉 bias。

LayerNorm 这一段的小结：

- 大家几乎都做 **非残差归一化**，而且常常是 prenorm（部分原因可能只是 Llama 2 这么做了）；
- 我们大致知道用它控制梯度尖峰、保持信号传播；
- 现在基本都用 **RMSNorm**，并理解「丢掉不贡献表达力的 bias / 均值项，以提高算术强度」。

---


## 7. 激活函数与门控：ReLU、GeLU 和 *GLU

`[0:20:15]` 激活函数是一个「动物园」：ReLU、GeLU、Swish、ELU、GLU、GeGLU、ReGLU、SeLU、SwiGLU、LiGLU……Tatsu 说自己以前学统计机器学习时，曾把「永远不知道 SwiGLU 是什么」当成一种骄傲，但现在必须弄清这些名字里 **哪些部分真的影响性能**。

![激活函数的动物园：哪些名字真正要紧？](../slides/03/03-00-20-10.webp)

*`[0:20:10]` A whole zoo of activations .. 列出 ReLU, GeLU, Swish, ELU, GLU, GeGLU, ReGLU, SeLU, SwiGLU, LiGLU。下面三个问题：What are these things? What do people use? Does it matter?*

只用很普通的激活，也可以训出不错的语言模型。这一组里他觉得最好的大概是 **Chinchilla**（用 ReLU 一类）；就算只用 ReLU，也能训得相当能用。换到 **GeLU**（Gaussian error linear unit），和 ReLU 的差别主要是零附近那一小块「凹槽」，它改变的是靠近零处的梯度；**GPT-3** 就是这样训出来的——以今天的标准不算现代，但完全能用。

真正「现在大家都在用」的，是 **门控线性单元（gated linear units）**，如 SwiGLU、GeGLU。和 RMSNorm 类似：几乎所有可信的现代语言模型都用某种 GLU。

标准 ReLU 前馈是：\(x\) 乘 \(W_1\)，逐元素把负的截成 0，再乘 \(W_2\)。架构设计里另一句常被提起的口诀是 **gating often helps**。于是再引入一个同样大小的门：用另一个矩阵 \(V\) 得到 \(xV\)，去逐元素乘在 ReLU（或别的激活）的输出上，再由 \(W_2\) 投回。这就成了 **ReGLU**（ReLU + GLU）。把 ReLU 换成 GeLU 就是 **GeGLU**；换成 Swish（\(x \cdot \mathrm{sigmoid}(x)\)）就是 **SwiGLU**。

大致分工：**Google 系**（Gemma、T5 等）多用 GeGLU；**Llama 谱系和 PaLM** 多用 SwiGLU。SwiGLU 更常见一些，但在门控家族内部，选哪一种其实不太关键。

一个后面还会用到的「半重要 trivia」：门控多了一个 \(V\)，参数从两个矩阵变成三个。为了保持总参数量不变，通常把前馈维数再乘上 **2/3**。这是经验规则，不是铁律。

![GeGLU 与 SwiGLU 的公式，以及把门控维数按 2/3 缩小](../slides/03/03-00-23-20.webp)

*`[0:23:20]` \(\mathrm{FFN_{GeGLU}}(x,W,V,W_2)=(\mathrm{GELU}(xW)\otimes xV)W_2\)，代表模型：T5 v1.1, mT5, LaMDA, Phi3, Gemma 2, Gemma 3, Gemma 4。\(\mathrm{FFN_{SwiGLU}}=( \mathrm{Swish}_1(xW)\otimes xV)W_2\)，并注明 swish is \(x * \mathrm{sigmoid}(x)\)；代表模型：LLaMa 1/2/3, PaLM, Mistral, OLMo, most models post 2023。底部 Note：Gated models use smaller dimensions for the \(d_{ff}\) by 2/3。*

**Noam Shazeer 2020** 原论文里的提升幅度不大，但方向一致，而且带误差条、多随机种子。那些比较是 **参数量对齐的**（他总做 2/3 调整）。GLU 变体几乎总是好于非 GLU。Narang et al 2020 在 T5 架构（不是自回归 LM）上做了更系统的对照，SwiGLU / GeGLU / 一般 GLU 在损失和下游指标上同样明显更好。门控轴是真正要紧的那一条：计算成本增加不多，却能稳定地提升。这并不等于「没有 GLU 就不行」——GPT-3 没有；**Nemotron 340B 用了 Squared ReLU**（他觉得这选择很狂），也能用。只是现在很少再看到不走门控线性单元的训练。

---

## 8. 并行层：一个曾经时髦、现在不大流行的点子

`[0:27:16]` 通常 Transformer block 是 **串行的**：先算注意力，再算 MLP。从系统角度看，这引入了必须等待的瓶颈；如果两者并行，也许能做更多融合。这个想法最初出现在开源复现 GPT-3 的 **GPT-J** 里（Tatsu 觉得 GPT-J 意外地影响了很多后续点子）。**PaLM** 也很大胆：不是嵌套串行，而是把 MLP 和注意力的输出 **一起加回残差流**。实现得当的话，可以共享 LayerNorm、融合矩阵乘，换一些系统收益。

受 Google 影响的团队（例如由原 Transformer 作者之一创立的 Cohere）跟过这套，但跟的人不多。过去大约两年这套做法明显过气：串行路径的系统优化已经足够好，并行带来的那点系统收益，补偿不了表达力上的小损失——你可以把它想成 **有效深度少了一半**。

课堂有人追问性能差到底有多大。他说证据是混的：PaLM 原文写得很自信，**没有性能下降、系统利用率提升 15%**；但后来不少 Google 模型不再用并行层，这本身就是一种「可能有损失」的隐式信号。他不知道有谁做过干净的、对照良好的并行 vs 串行消融。

在「稠密注意力」这个范围内，原版 Transformer 其实已经相当经得起时间考验：今天真正在改的，主要是归一化放哪、有没有 bias、MLP 用不用门控，都相对次要。改注意力机制、上状态空间模型，要等到下一讲。回到他做的那张总表：现代模型几乎都是 **RMSNorm、串行层、某种 GLU**；标成 post-norm 的有一些其实是 pre+post；Falcon 等是少数例外（口播这里有点绕，大意是现代主流仍是门控）。

---

## 9. 位置编码：从正弦到 RoPE

`[0:31:04]` 各家实现里仍然明显不同、也仍在变动的，是 **如何把位置依赖做进去**——某种意义上就是注意力的核心。注意力本身是位置无关的内积，把 token 打乱，结果不变，所以必须有位置信息。

常见几类：

- **正弦 / 余弦嵌入**（原版 Transformer）：用傅里叶直觉，认为有了 sin / cos 就能恢复位置；
- **绝对位置嵌入**：每个位置一个向量，加到词嵌入上（GPT-1/2/3、OPT）；
- **相对位置嵌入**：不往词向量里加，而是往注意力计算里加一个与相对位移有关的向量（T5、Gopher、Chinchilla）；
- **RoPE**：2024 年之后大多数模型都用它。它某种程度上「从天而降」：最初也和 GPT-J 有关，来自一位中国作者不太出名的博客 / 论文组合，但想法非常漂亮。

![四类位置编码：正弦、绝对、相对，以及即将展开的 RoPE](../slides/03/03-00-32-40.webp)

*`[0:32:40]` Sine：\(\mathrm{Embed}(x,i)=v_x+PE_{pos}\)，\(PE_{(pos,2i)}=\sin(pos/10000^{2i/d_{model}})\)，余弦同理；代表模型 Original transformer。Absolute：\(\mathrm{Embed}(x,i)=v_x+u_i\)；GPT1/2/3, OPT。Relative：\(e_{ij}=x_i W^Q (x_j W^K + a_{ij}^K)^T / \sqrt{d_z}\)；T5, Gopher, Chinchilla。RoPE 预告：GPTJ, PaLM, LLaMA, Most 2024+ models。屏幕把 RoPE 写成 Rope。*

RoPE 是一种相对位置嵌入。它的立场是：**不该关心词的绝对位置**——「we」和「know」挨在一起，无论出现在句首还是句尾，内积都该一样。形式化：嵌入 \(f(x,i)\)、\(f(y,j)\) 的内积，应该只是相对位移 \(i-j\) 的函数。此前的方案都不真正满足这条：正弦有非相对的交叉项；绝对位置顾名思义不是相对的；相对嵌入虽然相对，但只是往注意力矩阵里加东西，**没有可抽取的内积结构**。

内积对任意旋转不变。于是：先取与位置无关的语义向量，再按该 token 的位置做旋转。例如句子 “We know that.”：「we」在位置 0，不转；「know」在位置 1，转一个角。如果改成 “Of course we know.”，「we」和「know」仍然相邻，但绝对位置变成了 2 和 3，于是分别转 2 份和 3 份——**二者的相对夹角仍然是 1**。任意内积因此对绝对位置不变。

二维里旋转的选择很少；高维里旋转的方式有无穷多种。RoPE 用了最简单、也够用的办法：把 \(D\) 维切成一对对的二维，每对单独旋转；有的频率很低（转得慢，捕捉长程），有的很快（捕捉是否相邻）。论文里有一套用复数的复杂动机，但直觉就是「把问题化成二维旋转」。**Gemma 4**（上周四发布）还有一种 **p-RoPE / proportional RoPE**：只转前两个坐标（屏幕写 Gemma 4 alternative: just first 2）。这是给很小、hidden 维不多的模型省空间的一种变体——低频部分本来也几乎不转，可以丢掉。有人问有没有真正的高维旋转流形方案，他说没见过。

![RoPE：把坐标两两配对，在二维里按位置旋转；Gemma 4 可以只转前两维](../slides/03/03-00-36-05.webp)

*`[0:36:05]` 上半：一对 \((x_1,x_2)\) 按位置 \(m\) 转过 \(m\theta_1\) 得到位置编码后的 query/key。下半：把整段 hidden 切成 \(\theta_1,\theta_2,\ldots,\theta_{d/2}\) 若干对，按位置 1,2,3,… 分别旋转。右侧示意「只转高频对」以及 Gemma 4 的「just first 2」。出处 Su et al 2021。底部：Just pair up the coordinates and rotate them in 2d (motivation: complex numbers)。*

实现上，是用 sin / cos 去做一次（稀疏的）乘法旋转，看起来有点像正弦嵌入，但关键差别是 **乘上去，而不是加进去**，于是没有交叉项，内积里读不出绝对位置。旋转加在 **每一次注意力的 Q、K 上**（而不是只加在最底部），以在每次注意力计算时强制位置不变性。可以写成矩阵乘，也可以按二维手工旋转。

---

## 10. 超参数 1：前馈维数与模型维数之比

`[0:43:40]` 真要实例化一个模型，才会开始问：前馈层该多大？几个头？词表多少？要不要权重衰减或 dropout？该深还是该宽？搜索空间看起来很大，但 **人们真正试过的范围其实相当窄**。

第一个相当有共识的超参数，是 MLP 里第一个矩阵的输出维（\(d_{ff}\)）和模型维 \(d_{model}\) 之比。它控制 MLP 的「丰富程度」。经验法则是：

\[
d_{ff} = 4\, d_{model}.
\]

这条规则出奇地好用，极端的例外最后往往还会退回来。

![几乎总是成立的经验法则：d_ff = 4 d_model](../slides/03/03-00-45-22.webp)

*`[0:45:22]` Surprising (?) consensus hyperparameter 1。先写出带 bias 的 FFN 公式，再强调两个相关维数 \(d_{ff}\) 与 \(d_{model}\)，黑体给出 \(d_{ff}=4\,d_{model}\)。This is almost always true. There’s just a few exceptions.*

**例外 1：GLU。** 为了保持 MLP 参数量，维数要再乘 2/3，于是多数 GLU 模型落在 **大约 2.67 到 2.5**（\(4 \times 2/3 \approx 2.67\)）。Llama 2 因为后面会讲的 **MQA** 让注意力很省，又任意乘了一个 **1.33**，得到大约 **3.5**，相当于稍微加重 MLP。文献里 GLU 模型大致就是 2.6 或 3.5，非 GLU 则是 4。

**例外 2：T5。** 多数技术报告很保守（「我们做了 Llama，只改了一件事」），Google 有时非常大胆。T5 把这个乘数做成 **64 倍**：矩阵越大，硬件利用率可能越高。Gemma 2 也曾往上推一点，但 64 仍是他见过最惊人的例外，他认为没有别的模型走那么高。有趣的是，后续的 **T5 v1.1** 又回到了大约 **2.5** 的标准乘数——并没有明文检讨，但更新时他们选择了退回来。

**Kaplan+ 2020** 的缩放律论文里有一组并非主题、但很有用的扫描：在约 **50M** 参数的小模型上改前馈比，会看到大约 **1 到 10** 是一块很平的盆地，相对最优损失几乎不掉；到了 10 到 100，损失开始明显变差。2.6 到 4 都落在这块盆里，所以选这些数是安全的。T5 那种激进选择「能用」，但大概计算效率不好。

![Kaplan 2020：前馈比在大约 1–10 之间有一块平坦的近优盆地](../slides/03/03-00-48-58.webp)

*`[0:48:58]` 纵轴是 Loss Increase，横轴是 Feed-Forward Ratio (\(d_{ff}/d_{model}\))，模型 50M Parameters。两条曲线分别是 \(n_{head}=8\) 和 \(d_{model}/n_{head}=64\)。大约从 1 到略大于 10，损失增加接近 0；再往右（几十到上百）明显抬升。出处 Kaplan+ 2020。屏幕标题：Empirically, there’s a basin between 1-10 where this hyperparameter is near-optimal。*

默认的 4（或 GLU 的 8/3、Llama 的约 3.5）对几乎所有现代语言模型都够用，可以放心选。

---

## 11. 超参数 2：头维、纵横比与词表大小

`[0:49:53]` 第二条奇怪却普遍的规则来自教 224n 的经验：做多头注意力时，几乎所有人都让

\[
n_{\mathrm{head}} \times d_{\mathrm{head}} = d_{model},
\]

也就是每个头的维是 \(d/h\)。这并非必须如此，头维和模型维的比完全可以改，但大多数模型都遵守，而且效果不错。

![多头时通常让头维 × 头数等于模型维；矩阵大小因此不变](../slides/03/03-00-50-48.webp)

*`[0:50:48]` Surprising (?) consensus hyperparameter 2：Head-dim*num-heads to model-dim ratio（224n 的复习页）。框里解释：虽然算 \(h\) 个头，但先算 \(XQ\in\mathbb{R}^{n\times d}\)，再 reshape 成 \(\mathbb{R}^{n\times h\times d/h}\)，转置后把头维当成 batch，矩阵大小不变。下面写：This doesn’t have to be true: we can have head-dimensions > model-dim / num-heads. But most models do follow this guideline。*

他扫过一批经典和新模型（包括当时最新的 Qwen），比值大致都在 **1** 附近；明显例外又是 **T5** 和 **LaMDA**（又是 Google）。这同样是一个宽盆地、比较宽容的超参数，不是最关键的那几个。

更关键、也更有概念意味的是 **纵横比（aspect ratio）**：\(d_{model} / n_{layer}\)，也就是宽对深。放大、缩小模型时，通常先固定这个比，再整体变大，所以它控制了整个深度–宽度权衡。你也许以为推理模型该很深、或为了系统利用率该很浅，变差会很大；实际上变差比前面几个超参数大一些，但现代模型仍落在一个清楚的甜区：**大约 100 的宽度对每一层**（\(d_{model}/n_{layer}\approx 100\)）。GPT-3、Llama 都差不多。

考虑部分是表达力、部分是硬件。极深的模型很难并行：按层切开就是 **流水线并行（pipeline parallel）**，多数人非常不想碰；变宽则容易做 **张量并行（tensor parallel）**。所以系统上有动机走宽，表达力上有动机走深，最后折在大约 100。

![多数模型的 d_model / n_layer 落在大约 60–200，甜区靠近 100](../slides/03/03-00-51-12.webp)

*`[0:51:12]` 表（屏幕标了 Sweet spot?）：BLOOM 205；T5 v1.1 171；PaLM (540B) 156；GPT3/OPT/Mistral/Qwen/OLMo 3 为 **128**；LLaMA / LLaMA2 为 **102**；Gemma 3 为 87；Gemma 4 为 61；T5 (11B) 为 33。口播说「大约 100」，与 Llama 的 102、GPT-3 一组的 128 相符；T5 11B 明显更「深」（比值更小），BLOOM 更「浅／宽」。*

Kaplan et al 2020 对不同规模做了扫描：不论模型大小，最优纵横比都差不多，大约在百这个量级（或略小），「靠近 100」是安全选择。**Tay et al 2021**（口播名字含混，屏幕是 Tay）的一组实验则表明：深度–宽度可以有很多种，但真正主导的往往是 **FLOPs**——算力上去，模型就变好，纵横比本身不是主效应。于是形成了一种图景：超参数有一条相当宽容的带子，人们主要担心的是系统利用率，而不是很难先验推理的表达力。

![不同规模下，纵横比在很宽的范围内表现相近；主导因素常常是 FLOPs](../slides/03/03-00-54-38.webp)

*`[0:54:38]` 左图 Kaplan et al 2020：50M / 274M / 1.5B 三条曲线，横轴 Aspect Ratio (\(d_{model}/n_{layer}\))，中间一段标了 A wide range of architectures achieve similar performance。右图 Tay et al 2021：随 FLOPs 增加，不同深度/宽度配置的点大致一起变好。*

最后是 **词表大小**，这里能看到两类模型的清晰分界。

![典型词表：单语大约 30–50k，多语 / 生产系统大约 100–250k](../slides/03/03-00-55-12.webp)

*`[0:55:12]` 左侧 Monolingual models – 30-50k vocab：Original transformer **37000**；GPT **40257**；GPT2/3 **50257**；T5/T5v1.1 **32128**；LLaMA **32000**。右侧 Multilingual / production systems 100-250k：mT5 **250000**；PaLM **256000**；GPT4 **100276**；Gemma 4 **262144**；DeepSeek **100000**；Qwen 15B **152064**；Yi **64000**。底部：Monolingual vocabs don’t need to be huge, but multilingual ones do。口播把生产系统说成大约 10 万到 20 万，屏幕上 Gemma 4 / PaLM / mT5 已经到 25–26 万，笔记以屏幕为准。表里的 LLaMA 32000 指的是偏单语的早期 Llama；口播说 Llama 谱系后来大约 10 万，两者并不矛盾。*

多语确实需要更大词表来覆盖空间；右边这些模型通常也更大——已有缩放律表明，模型越大越能「消化」更大的词表。现在已经没有人再训很大的单语模型了。多模态则取决于图像等如何被编码：开源发布里常常有一个 **单独的、相当大的图像词表**。

有人问：不同分词器之间，比 perplexity 或 bits per byte 到底合不合法？他把问题拉回生成建模：只要建模的是同一段 **固定序列** 上的概率，比较就合法。还要看两件事：分词器有没有丢掉某些词（现代子词分词器是完备的，这不是问题）；以及长度归一化——**bits per byte 用的是同一把尺子（字节数）**，因此可以比。Perplexity 和 BPP 是对偶的；若换了分词器又直接比 perplexity，比较的对象就已经变了。

---

## 12. Dropout、权重衰减：看起来像正则，其实常常在帮优化

`[0:59:33]` 从 Machine Learning 101 的直觉出发，这件事会非常反直觉。标准论证是：语言建模数据极多，常常比能处理的还多（「互联网数据比 FLOPs 还多」），多数时候是 **在语料上只走一遍** 的、计算受限的训练。单遍 SGD 很难真正记住数据，所以过拟合几乎不是问题。有人甚至只看训练损失，因为他们非常相信单遍 SGD 不会过拟合。那还要不要 dropout 或权重衰减？

![预训练要不要正则？反对的理由：数据极多，而且往往只走一遍](../slides/03/03-00-56-45.webp)

*`[0:56:45]`（同一页在 0:59 附近仍在讲）Arguments against：There is a lot of data (trillions of tokens), more than parameters；SGD only does a single pass on a corpus (hard to memorize)。底部：This is all quite reasonable.. but what do people do in practice?*

最近很多模型在技术报告里根本不谈这些底层细节。但若去查，会发现很多模型 **两者都做**，尤其 **权重衰减在现代高性能语言模型里仍然相当流行**。Dropout 也许已经不太时兴，权重衰减却还在，这很让人困惑，也是深度学习、以及这堂架构课之所以别扭的原因：这些东西会以奇怪的方式相互作用。

已有论文给出漂亮的证据：**权重衰减有时根本不是正则器，而是在和优化器互动、让优化变得更好**（Andriushchenko et al 2023 一类工作，口播没有把名字念死，讲义上有）。在单遍语言模型训练里，看训练损失对验证损失，不同权重衰减几乎不分开，验证也并不因此更好——本来就没有过拟合。但若把权重衰减和 **学习率衰减** 合在一起看，更强的权重衰减（图上的蓝色虚线）会起步较慢，却收敛到更好的最小值。在 **恒定学习率** 下这个效应不一定成立，那更接近多数人的旧直觉。

所以：权重衰减在这里常常是 **优化干预，而不是正则干预**。Dropout 现在不大有人用，因为它和优化互动得不好；权重衰减这种「往 0 收缩」则可能让你用更大的学习率，或衰减得更快。这些项是缠在一起的。训练过程中会动态改的超参数，他首先想到的也是权重衰减（配合学习率）；架构旋钮通常不能在训练中途改，否则权重都不兼容。

超参数小结：前馈用 4 倍（GLU 再按 2/3 调）的经验法则；让头数 × 头维等于模型维；纵横比大约 100；正则则值得试一试，因为它和优化器的互动相当反直觉——即便你「并不需要正则」，仍有人在做权重衰减。

有人问扩散模型的架构有没有本质不同。他说自己看得不够：真正从零训的大扩散不多，很多是改装现成 Llama 类模型；若问从零训的最优架构，他一时说不上来。

---

## 13. 稳定性：z-loss、QK-norm 与 logit soft-capping

`[1:05:01]` 最近几年，重心不仅是性能，更是 **稳定性**——模型越贵，这件事越要紧。前面那些选择大多宽容，改了不会有巨大的性能差；可如果训练中途损失炸掉、梯度范数到处尖峰，得到的模型可能很差，甚至无法再训，等于把以百万美元计的计算扔了。不要训出那种蓝线到处是尖峰的曲线。

神经网络不稳，通常先怀疑 **softmax**：它既有指数，又有除法，两个都危险。语言模型里有两处 softmax：输出词表概率的那一个，以及注意力归一化的那一个，后者尤其是「危险区」。

**输出 softmax 与 z-loss。** 要算的是 \(\log P(x)=U_r(x)-\log Z(x)\)，其中 \(Z(x)=\sum_{r'} e^{U_{r'}(x)}\)。\(U\) 来自残差流，模型正常时第一项还好；\(\log Z\) 则可能因指数变得极大或极小（\(Z\to 0\) 同样糟糕）。理想情况是 \(Z\) 靠近 1，即 \(\log Z\) 靠近 0。Softmax 是过参数化的：给所有 logit 加一个常数，输出不变，却能调动 \(Z\)。于是可以加一个正则，惩罚 \(\log Z\) 离 0 有多远。这是 **Jacob Devlin 2014** 的技巧（口播先说 2024，马上改口 2014，屏幕也写 2014）：

\[
L=\sum_i \bigl[\log P(x_i)-\alpha(\log Z(x_i)-0)^2\bigr]=\sum_i \bigl[\log P(x_i)-\alpha\log^2 Z(x_i)\bigr].
\]

这叫 **z-loss**。PaLM 用了它，辅助损失是 \(z\_loss=10^{-4}\cdot\log^2 Z\)，目的是让 \(\log Z\) 靠近 0，从而提升训练稳定性。开源里他觉得 **Baichuan** 是较早采用的；之后还有 DCLM、OLMo 等。

![z-loss：惩罚 log Z 远离 0，以稳定输出 softmax；PaLM 用 1e-4 的系数](../slides/03/03-01-08-55.webp)

*`[1:08:55]` 左侧是 softmax / \(Z(x)\) 的定义。右侧给出带 \(\alpha\log^2 Z\) 的损失，出处 From Devlin 2014。中间引用 PaLM：We additionally use an auxiliary loss of \(z\_loss=10^{-4}\cdot\log^2 Z\) … increases the stability of training。Other examples：Baichuan 2 (2023), DCLM (2024), OLMo 2 (2025), OLMo 3 (2025)。*

**注意力与 QK-norm。** 高层哲学仍然是：不稳的话，能往里扔 LayerNorm 就扔。标准注意力是 prenorm 之后做 QKV 投影，Q 与 K 相乘，softmax，再乘 V。**QK-norm** 是在 Q、K 相乘之前再做一次（通常是 RMS）归一化，让进入 softmax 的量大致保持在尺度 1。这最初来自多模态世界（**Idefics、Chameleon** 等验证过），后来开源语言模型发现同样能稳住注意力。现在这是非常标准的干预：多次训练显示 **几乎不影响性能**，但能明显防止注意力退化。层归一化先是 prenorm，后来有人放到非线性之后，现在又被扔进 Q 和 K——稳定性技巧就是这样一层层加上去的。

**Logit soft-capping** 更强硬，而且他觉得更像 Google 的专门技巧。QK-norm 控制的是 softmax 的输入尺度并指望输出老实；若要强制输出（更准确说是进入 softmax 的 logits）不能太大或太小，可以对 logits 做有界变换。屏幕引用（Bello et al., 2016）的写法是：

\[
\mathrm{logits}\leftarrow \mathrm{soft\_cap}\cdot\tanh(\mathrm{logits}/\mathrm{soft\_cap}),
\]

并把 self-attention 的 `soft_cap` 设为 **50.0**、最后一层设为 **30.0**。Gemma 2、3、4 都用了 logit soft cap。NVIDIA 方面有系统对照：相对 bf16 baseline，**QK-norm 略好**（还可以把学习率稍微开大）；**只做 soft-capping 反而掉点**——这是很强的约束，softmax 再也不能表达超过某个阈值的「非常自信」的信号。它很安全，但有质量代价。

![Soft-capping：用 tanh 把 logits 限制在 ±soft_cap；单用会掉点，QK-norm 更划算](../slides/03/03-01-13-05.webp)

*`[1:13:05]` Soft-capping the logits to some maximum value via Tanh。引用框给出 Bello et al. 2016 的公式，以及 50.0 / 30.0 的设定。底部问：Prevents logits from blowing up, but also might have perf issues? 表（Table 4，PPL，95% 置信区间 ±0.1）：bf16 baseline **11.19**；soft_cap **11.24**（略差）；QKV_norm **10.85**；QK_norm.cap **11.00**；QK_norm **10.84**；QK_FC_norm **10.87**。与口播「QK-norm 略好、soft-capping 单独用会掉点」一致。*

---

## 14. GQA / MQA：为推理省下 KV cache

`[1:14:09]` 今天只谈仍在「全体对全体」稠密注意力内部做的改动；状态空间模型、线性时间注意力留到第 4 讲。现在普遍实现的两类干预是：**分组查询注意力（GQA / MQA）**——用减少 KV 头来省推理成本；以及 **稀疏 / 滑动窗口注意力**——源自 GPT-3 一带，现在被做长上下文的模型广泛采用（除非走更「奇异」的 SSM）。

先看部署。训好一个大模型之后，为用户服务既要付 **FLOPs**，也要付 **内存访问**（影响延迟和利用率）。训练或 **prefill**（处理整段提示）时，算术量大约是 \(O(B\,N\,D^2)\)，内存访问里有 \(BND\)、softmax 的 \(N^2\) 项和投影的 \(D^2\) 项，算术强度还不错：只要头维够大、序列或 batch 够长，GPU 就能吃饱。

生成则无法并行：必须一个 token 一个 token 地自回归。高效做法是维护过去的 key / value，即 **KV cache**，只算与新 query 有关的那一行。计算是省下来了，算术强度却变差了：每一步都要重新读参数、做点积。总算术量还在，但访问模式变成大约 \(B N^2 D + N D^2\)，第二项从原来的 \(D^2\) 变成了 \(N D^2\)。算术强度变成大约 \(N/D + 1/B\)：需要大 batch 加短序列，或很大的模型维。想高效服务 **小模型** 时，这个 \(N/D\) 很难消掉。

于是有 **MQA（Multi-Query Attention，Shazeer 2019）**：各头共享同一份 K、V，只有 Q 按头不同。KV cache 大幅变小，内存访问显著下降；原先强度里的那个困难项会被头数 \(h\) 放大，从而可能明显提高算术强度。代价是表达力明显下降。

**GQA（Grouped Query Attention，Ainslie 2023）** 是折中：不要把 KV 收到只剩一组，而是让 KV 头少于 Q 头，用「KV 头数 / Q 头数」这只旋钮在表达力和推理效率之间调节。**DeepSeek V2** 的 **MLA（multihead latent attention）** 是另一种分解，他点到为止，细节留到下一讲。实践上 GQA 的权衡非常合算：相对完整多头，推理成本下来、性能几乎不掉；相对 MQA，表达力保住得多。这也是今天几乎所有模型都采用 GQA 的原因。MQA 不只是推理时的改法，**训练时就要按这个重复结构来训**。

![GQA：不要把 KV 收到只剩一组，用 KV 头数作为旋钮；顺便提到 DeepSeek V2 的 MLA](../slides/03/03-01-21-52.webp)

*`[1:21:52]` 三列示意：Multi-head（每个头都有独立的 Q、K、V）；Grouped-query（若干 Q 共享一组 K、V）；Multi-query（所有 Q 共享同一组 K、V）。底部：Simple knob to control expressiveness (key-query ratio) and inference efficiency。More recently – MLA (multihead latent attention) from deepseek v2。*

有人问：既然有这么多经验法则，还要不要搜超参数？他说两者都有。每次训练通常有一个「这次要动什么」的命题；报告里超参数往往不太被大改，架构则一次改一样。很少有人把一切推倒重来。Google / Gemma 系列是少数会显著「调味」的：例如最新的 **Gemma 4** 给每一层单独一套 embedding，用来调节内存和 FLOPs 的权衡。

---

## 15. 滑动窗口与交错的全局 / 局部注意力

`[1:25:08]` 最后是滑动窗口注意力。这是一个很老的点子：**GPT-3** 已经在全文注意力和带状（banded）局部注意力之间交替；OpenAI 早期也研究过多种注意力图案。过去一年这个想法再次流行：交替「大的全局注意力」和「更局部的注意力」，成为在长上下文性能和推理成本之间的一个甜区。

开源里他较早注意到的是 **Cohere Command A**：每 4 层里有一层做全局全注意力，中间三层用只能看局部的滑动窗口。信息会沿块向上（他们的图是往下画的）聚合，局部层因此也能间接用到更全局的信息，却不必为整段超长上下文一直付二次代价，也不必立刻上状态空间模型。还有一种变化是：长程信息干脆 **去掉 RoPE（NoPE）**，几乎像袋子一样看；短程仍然保留位置信息。

![稀疏 / 滑动窗口：用结构化的注意力图案换运行时间](../slides/03/03-01-25-12.webp)

*`[1:25:12]` Attending to the entire context can be expensive (quadratic)。Build sparse / structured attention that trades off expressiveness vs runtime (GPT3, GPT-OSS, Gemma4)。三组图案来自 Child et al 2019：(a) Transformer（因果下三角）；(b) Sparse Transformer (strided)； (c) Sparse Transformer (fixed)。*

这件事——如何在长上下文成本和性能之间做权衡——仍是当前架构工作最活跃的地方。更多模型在跟：**LLaMA 4、Gemma 4、OLMo 3** 都做滑动窗口加全注意力的组合；屏幕还写了 Gemma 3，并注明这些模型用的是 **SWA + Full RoPE**（相对 Command A 那种长程 NoPE、短程 RoPE+SWA）。**Qwen3.5 / Qwen 3 Next** 结构类似，但便宜的那一层换成了叫做 **gated delta net** 的状态空间模型，仍然是每四层一次全注意力。主题是：**混合**——既不是纯粹全局，也不是纯粹便宜层。这在过去一年的开源模型里效果相当好。细节中的 SSM，留到第 4 讲。

![当前标准技巧：每四层一次全注意力，其余用滑动窗口；Command A 的长程用 NoPE](../slides/03/03-01-27-15.webp)

*`[1:27:15]` Current standard trick – interleave ‘full’ and ‘LR’ attention。From Cohere Command A – Every 4th layer is a full attention。图里 SWA block 带 RoPE，Full block 写 No positional embeddings。底部：Long-range info via NoPE, short-range info via RoPE + SWA。Other models – LLaMA 4, Gemma 3, Gemma 4, OLMo 3 does SWA+Full RoPE。口播也强调它们用 full RoPE 而不是 NoPE。*

---

## 16. 工程经验

- **先向别人的大规模训练学习，再决定自己动哪一只旋钮。** 最好的是自己做实验；第二好的是扫一遍公开模型，找出「几乎人人都固定」的选择和「改了也不怎么伤」的选择。不要指望单篇技术报告能给出完整细节。一次训练通常只改一件事，很少有人把整套架构推倒重来；Google / Gemma 是少数会大幅调味的。
- **作业 1 的现代 Transformer 不是 2017 年那一版。** 常见配置是：pre-norm（或至少把归一化拿出残差流）、RoPE、SwiGLU、线性层和 RMSNorm 都去掉 bias。很多是从 Llama 谱系继承来的。
- **让残差流保持干净。** 几乎所有现代 LM 都不用原版那种残差路上的 post-norm（BERT 是 post-norm；OPT-350M 是少见的例外）。Prenorm 让梯度可以直穿，尖峰更少，网络也更容易做深。也可以把归一化放在计算之后但仍在残差外（Grok、Gemma 2、OLMo 2）。不稳的时候，「再撒一个 LayerNorm」往往真的有用。
- **RMSNorm 和丢掉 bias，首先是系统账，其次才是表达力。** LayerNorm 可以只占 0.17% 的 FLOPs，却占到约 25.5% 的运行时间（Ivanov et al 2023 的那张小模型账）。FLOPs ≠ runtime。Narang et al 2020 在 223M 上显示 RMSNorm 步速从 3.50 升到 3.68，下游还略好。典型负载上丢掉 bias 也几乎是免费收益。
- **门控（*GLU）是激活里真正值得记住的那一条轴。** ReLU / GeLU 都能训出能用的模型（GPT-3 用 GeLU），但现代主流是 SwiGLU 或 GeGLU。为了参数对齐，把 \(d_{ff}\) 再乘 2/3。这不是「没有就不行」（Nemotron 340B 用了 Squared ReLU），但是稳定的免费增益。
- **并行层现在不大流行。** GPT-J / PaLM 曾把它作为系统优化（PaLM 宣称无性能损失、利用率 +15%），但有效深度近似减半；串行路径优化变好之后，多数人不再用。没有很好的公开对照实验，后来的 Google 模型弃用本身是一种信号。
- **位置编码几乎已经收敛到 RoPE。** 它用二维配对旋转保证内积只依赖相对位置，乘 sin/cos 而不是加，避免交叉项；作用在每次注意力的 Q、K 上。Gemma 4 的 p-RoPE 可以只转前两维。绝对位置、正弦、往注意力里加相对偏置都还存在，但 2024 年后 RoPE 是默认。
- **超参数往往有一块宽容的盆地，先用共识值。** \(d_{ff}\approx 4 d_{model}\)（GLU 约 2.5–2.67，Llama 约 3.5）；T5 的 64 倍能用，但 T5 v1.1 又退回约 2.5。头数 × 头维 ≈ 模型维。纵横比 \(d_{model}/n_{layer}\) 大约 100（表上 Llama 102、GPT-3 一组 128，T5-11B 只有 33）。词表：单语大约 3 万，多语 / 生产大约 10–20 万。比不同分词器时，用 bits per byte 更干净。极深会逼出流水线并行，变宽则更容易张量并行。
- **权重衰减在单遍、数据远多于参数的预训练里，常常是在帮优化而不是在防过拟合。** 和训练损失–验证损失的「过拟合故事」对不上；它和学习率衰减绑在一起时，往往收敛到更好的点。Dropout 已不大流行。先验很难推出这些互动，所以这门课强调自己上手。
- **不稳先查两处 softmax。** 输出侧可用 z-loss（Devlin 2014；PaLM 用 \(10^{-4}\log^2 Z\)；Baichuan 2、DCLM、OLMo 2/3 也用）让 \(\log Z\) 靠近 0。注意力侧的 QK-norm 现在非常标准，几乎不伤性能。Gemma 系的 logit soft-capping（\(\mathrm{soft\_cap}\cdot\tanh(\cdot/\mathrm{soft\_cap})\)，注意力 50、末层 30）更安全也更伤表达力，单独用会掉点。
- **为推理服务时，算术强度会从训练/prefill 的舒适区掉进「每步都在读 KV」的困境。** MQA 让所有头共享 K、V，cache 变小，但表达力掉得明显；GQA 用 KV 头数做旋钮，几乎是今天的默认。训练时就要按这个结构来，不是只在推理时改。更进一步的 MLA 留到后面。
- **长上下文的当前标准是混合，而不是纯粹的全局或纯粹的局部。** GPT-3 已经交替过；Command A 是每 4 层一次全注意力，长程甚至用 NoPE、短程用 RoPE+SWA。LLaMA 4、Gemma 3/4、OLMo 3 走 SWA+Full RoPE；Qwen 3.5 把便宜层换成 gated delta net。这是过去一年开源模型里最活跃的架构主题之一。

---

## 17. 重点回顾

`[1:28:39]` 把许多模型放在一起看，会出现模式，也会留下一套「什么是好的默认、什么还可以动」的直觉。差异仍然集中在 **如何处理上下文和位置编码**，分词也有不同；但共同之处已经足够，让你去做作业、去排行榜上动手时有判断力。下一讲会把 MoE、注意力替代和状态空间模型展开。

对应到笔记里的线索：

1. **主题是向别人的经验学习。** 作业 1 已是 pre-norm + RoPE + SwiGLU + 无 bias 的现代变体，不是 2017 年原版。
2. **几乎人人同意：归一化不要放在残差流里**；RMSNorm、丢掉 bias，首先是为了算术强度。
3. **激活里记住门控（*GLU）**；位置编码记住 RoPE。
4. **超参数先用盆地里的共识值**：\(d_{ff}/d_{model}\) 约 4（GLU 再 ×2/3），头维乘头数约等于模型维，纵横比约 100，词表按单语 / 多语分档。
5. **权重衰减可能是优化技巧；稳定性先处理两处 softmax（z-loss、QK-norm，必要时 soft-capping）。**
6. **推理用 GQA；长上下文用全局与局部（或 SSM）交错的混合结构。**

---
