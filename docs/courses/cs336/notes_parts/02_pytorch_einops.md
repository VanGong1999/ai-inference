# 第 2 讲：PyTorch (einops)（张量、资源核算与算术强度）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、可执行讲义、公式、检查器数值和代码演示截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/02/` 下，正文用相对路径 `../slides/02/文件名.jpg`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 2: PyTorch (einops)** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 17 分 25 秒**（Invidious `lengthSeconds=4645`；播放列表显示 1:17:25） |
| 上课日期 | 课站日程为 **2026 年 4 月 1 日（周三）**；YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 14 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=kuYAsz7zspQ |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 可执行讲义 `lecture_02.py`（课站副标题还包含 resource accounting：FLOPs、memory、arithmetic intensity）。笔记只写视频里真正讲到或屏幕上出现的内容。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整 VTT 已保存，覆盖到视频结尾 `[1:17:16]` 附近。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 本讲第一道动机题的屏幕原文是「1024 **B100s**」，口播当场纠正「actually, this should be **H100**」，随后的计算也使用 `h100_flop_per_sec = 1979e12 / 2`。笔记把两者都记下，计算以屏幕代码与检查器为准。
- 时间戳格式为 `[时:分:秒]`。画面主要是可执行讲义的全屏录屏，开场有 Marin 缩放曲线。

## 如何使用这份笔记

- 本讲是作业 2 之前的「baby system」：**资源核算**。先从张量与浮点精度讲起，再讲 einops、FLOPs、算术强度 / roofline、反向传播的 FLOPs、优化器内存，最后是梯度累积与激活检查点。
- 文末有单独的「工程经验」节。

## 目录

- [1. 开场：Marin 的 1e23 FLOPs 结果](#1-开场marin-的-1e23-flops-结果)
- [2. 今天要做资源核算](#2-今天要做资源核算)
- [3. 两道动机题：70B 要训多久，8 张 H100 能装多大](#3-两道动机题70b-要训多久8-张-h100-能装多大)
- [4. 三类知识：今天几乎没有建模魔法](#4-三类知识今天几乎没有建模魔法)
- [5. 张量是一切的底层](#5-张量是一切的底层)
- [6. float32、float16 与 bfloat16](#6-float32float16-与-bfloat16)
- [7. 混合精度、fp8 与 nvfp4](#7-混合精度fp8-与-nvfp4)
- [8. 把张量放到 GPU 上](#8-把张量放到-gpu-上)
- [9. einops：用名字而不是下标做张量运算](#9-einops用名字而不是下标做张量运算)
- [10. FLOPs 直觉、线性模型与 MFU](#10-flops-直觉线性模型与-mfu)
- [11. 算术强度：ReLU、GeLU、点积、矩阵-向量与 MatMul](#11-算术强度relugelu点积矩阵-向量与-matmul)
- [12. Roofline：从算术强度回到 MFU](#12-roofline从算术强度回到-mfu)
- [13. 反向传播的 FLOPs：一层与整网大约是 2 倍](#13-反向传播的-flops一层与整网大约是-2-倍)
- [14. 优化器、一步训练的内存与计算](#14-优化器一步训练的内存与计算)
- [15. 梯度累积与激活检查点](#15-梯度累积与激活检查点)
- [16. 工程经验](#16-工程经验)
- [17. 重点回顾](#17-重点回顾)

---

## 1. 开场：Marin 的 1e23 FLOPs 结果

`[0:00:05]` Percy 先拿天气开玩笑（希望大家都没淋湿，他自己淋了），然后分享 Marin 项目的新结果。上一讲提到的那次 **1e23 FLOPs** 训练已经跑完，而且 **对上了事先的预测**。

屏幕上是 **Delphi Scaling Suite Results**：纵轴是 Paloma macro loss，横轴是 Training tokens。每条彩色曲线是一条 **IsoFLOP** 曲线（在固定 FLOPs 下用不同模型规模跑一批小实验），再去找 compute-optimal 点、拟合缩放律。图上标了若干预报点（叉号）以及实际点相对预报的 **Δloss**（屏幕上可见 **+0.011、+0.005、+0.005** 等）。还标出了 **FLOP Equivalent to Marin 32B**，以及更远处的 **Estimated FLOP Equivalent to GPT-5**。图例里的计算预算从约 \(3 \times 10^{18}\) 一直到 **\(1 \times 10^{23}\)**。

![Marin / Delphi Scaling Suite：IsoFLOP 曲线与 1e23 的预报对照](../slides/02/02-00-00-25.webp)

*`[0:00:25]` 口播说这次 1e23 的实际损失与预报相差在 **0.05** 以内，并觉得「挺酷」。屏幕上具体标出的是若干 **Δloss = +0.011 / +0.005** 这样的更小偏差，笔记以屏幕标注为准，同时保留口播的 0.05 作为他口头的概括。他接着说：如果外推到 **GPT-5 级别** 的表现，图上给出了对应的损失位置；当然外推能走多远，取决于这些缩放关系是否继续成立。*

`[0:00:56]` 这条新闻先讲到这里，进入正课。

---

## 2. 今天要做资源核算

`[0:01:00]` 上一讲是总览和分词（作业 1）。**今天要讲 resource accounting（资源核算）**，更偏系统。

总问题仍然是：在给定的有限资源（**计算、内存**，有时还有数据）下，能训出的最好模型是什么？这门课里数据通常还不是瓶颈。目标是 **最大化训练的计算效率**。而在优化效率之前，必须先搞清一次计算的 **计算和内存特征**。

![今日主题：resource accounting，先理解一次计算的资源](../slides/02/02-00-02-02.webp)

*`[0:02:02]` 屏幕：Last lecture: overview, tokenization；Today: **resource accounting**。Recall：给定固定资源（compute, memory），最好的模型是什么？换句话说：maximize (computational) **efficiency**。高亮行：Precursor: We need to understand the resources (compute, memory) for a given computation。*

---

## 3. 两道动机题：70B 要训多久，8 张 H100 能装多大

`[0:01:58]` 他先抛出两道「希望这门课结束时你能回答」的估题。

**第一问：70B 参数、15T tokens、1024 张卡，要训多久？**

屏幕上的问题原文是：*How long would it take to train a 70B parameter model on 15T tokens on 1024 **B100s**?* 口播立刻纠正：「actually, this should be **H100**」。后面的代码变量也叫 `h100_flop_per_sec`，用的是 H100 规格。笔记把屏幕用词和口播纠正都记下，**计算以屏幕代码和检查器为准**。

公式是后面会详细推导的：

\[
\text{total\_flops} = 6 \times (\text{参数量}) \times (\text{token 数}) = 6 \times 70 \times 10^{9} \times 15 \times 10^{12}.
\]

再查 H100 的峰值，乘上一个后面会讲的 **MFU = 0.5**，得到硬件每天能提供的有效 FLOPs，再去除法得到天数。

![第一问的公式：6 × 70e9 × 15e12，以及 H100 峰值、MFU 与每天的 FLOPs](../slides/02/02-00-02-45.webp)

*`[0:02:45]` 屏幕代码：`total_flops = 6 * 70e9 * 15e12`；`h100_flop_per_sec = 1979e12 / 2`（1979 teraFLOP/s 这个「带稀疏的峰值」除以 2，得到不带稀疏的峰值，后面还会再讲）；`mfu = 0.5`；`flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24`。检查器当时已算出 **total_flops = 6.300e+24**，**flops_per_day = 4.377e+22**。再除一次就得到天数。*

检查器给出的完整结果（稍后一屏也看得到）是：

- `total_flops = 6.300e+24`
- `flops_per_day = 4.377e+22`
- **`days = 143.9266`**

口播说「**143 天**」，与屏幕上的 143.9266 一致，笔记以屏幕为准。

**第二问：8 张 H100、用 AdamW，天真地能装多大的模型？**

屏幕原文：*What's the largest model that can you can train on 8 H100s using AdamW (naively)?*

- 每张 H100 的显存是 **80 GB**（`h100_bytes = 80e9`；口播说 “80 gigabytes of each … memory”，字幕把 HBM 听成 “VM memory”）；
- 每个参数占用 **2 + 2 + (4 + 4) = 12 字节**：参数 2、梯度 2、优化器状态 4+4（后面会解释这四项从哪来）；
- `num_parameters = (h100_bytes * 8) / bytes_per_parameter`。

检查器给出 **`num_parameters = 53,333,333,333.333`**，也就是大约 **533 亿**。口播说 “about 53 billion”，与屏幕一致。

![第二问：8 × 80 GB / 12 字节 ≈ 533 亿参数，以及「这只是粗算」](../slides/02/02-00-03-52.webp)

*`[0:03:52]` 检查器把两道题的结果放在一起：天数 **143.9266**，`h100_bytes = 80,000,000,000`，`bytes_per_parameter = 12`，`num_parameters = 53,333,333,333.333`。屏幕还写了 caveat：**没有把激活算进去**（激活取决于 batch size 和 sequence length）。高亮行：This is a rough back-of-the-envelope calculation。他强调：重点不是算到每一位，而是先把数量级和形状搞对。*

---

## 4. 三类知识：今天几乎没有建模魔法

`[0:03:54]` 呼应上一讲的三类知识：

- **Mechanics**：今天就是 PyTorch 和张量怎么工作，没有魔法；
- **Mindset**：他希望大家养成习惯——写下每一行代码时，都想想它的 **性能特征**；资源核算非常关键；
- **Intuitions**：今天只是建立对「资源花在哪里」的感觉，**没有机器学习层面的魔法**，那部分留给下一讲的 Tatsu。

---

## 5. 张量是一切的底层

`[0:04:43]` 自底向上。最底层是 **tensor**：参数、梯度、优化器状态、数据、激活，本质上都是张量。他以 **DeepSeek v3.2** 为例：模型就是一堆不同形状、不同精度的张量。张量可以表示向量、矩阵，并推广到任意阶。

![张量示例，以及 float32 的 IEEE 754 位布局](../slides/02/02-00-06-00.webp)

*`[0:06:00]` 屏幕引用 DeepSeek v3.2 的参数（DeepSeek-AI+ 2025，并链到 Hugging Face）。下面用 `torch.zeros(4)` / `torch.zeros(4, 8)` 说明向量和矩阵（第三行注释写着 rank-3，但代码仍是 `(4, 8)`，以屏幕为准）。`tensors_memory()` 开头：几乎所有东西都存成浮点数。然后进入 **float32**，并给出 IEEE 754 单精度的位图：1 位符号、8 位指数、23 位尾数（fraction）。*

---

## 6. float32、float16 与 bfloat16

`[0:06:03]` **float32**（也称 fp32、single precision）有 32 位：1 位符号、8 位指数（决定动态范围）、其余是尾数 / fraction（决定分辨率）。这个「单精度」的名字来自科学计算时代：那时 float 的默认基线就是 float32，若要更高精度才用 **float64（双精度）**。深度学习却在往更低精度走，因为即便 32 位也往往太多，深度网络并不需要数值仿真那种精度。

现场构造一个默认的 **4×8** 矩阵：默认 dtype 就是 float32。内存 = 元素个数 × 每个元素的字节数 = \(4 \times 8 \times 4 = 128\) 字节。

再给一个量级感：GPT-3（已经算比较老的模型）里，前馈层的某一个矩阵大约是 **2.3 GB**。

![4×8 的 float32 矩阵占 128 字节；GPT-3 前馈矩阵约 2.3 GB](../slides/02/02-00-08-00.webp)

*`[0:08:00]` 断言：`x.numel() == 4 * 8`，`x.element_size() == 4`，`get_memory_usage(x) == 4 * 8 * 4  # 128 bytes`。高亮行：`get_memory_usage(torch.empty(12288 * 4, 12288)) == 2304 * 1024 * 1024  # 2.3 GB`。也就是形状为 \((12288 \times 4,\ 12288)\) 的矩阵。下方已露出 float16 的位图：1 位符号、5 位指数、10 位尾数。*

降低精度既省内存，运算也往往更快（「大约快一倍，但并不总是」）。更不显然的一点是：**减少内存本身也可以省时间**——后面讲算术强度时会看清为什么。

最直接的办法是砍掉一半比特，得到 **float16**：1 位符号、**5 位指数**、其余尾数。问题是 **动态范围很差**。屏幕上的演示：把 `1e-8` 放进 `torch.float16`，结果变成 **0**（下溢）。用 fp16 训练（早期有人这么做）会不稳定：下溢、上溢、NaN。

**bfloat16（bf16）** 由 **Google Brain 在 2018 年** 提出，就是为了解决这个问题：总比特数仍与 fp16 相同，但把一些比特从尾数挪到指数。于是它和 fp16 占一样的内存，却拥有与 **fp32 相同的动态范围**；代价是分辨率更差。深度学习里这个权衡通常划算：更在乎不要溢出 / 下溢，而训练过程本身就比较「粗糙、随机」，不需要那么高的分辨率。现场对照：同一个 `1e-8` 用 bf16 表示就 **不会变成 0**。

![fp16 把 1e-8 下溢成 0；bf16 保持 8 位指数、7 位尾数](../slides/02/02-00-10-00.webp)

*`[0:10:00]` `x = torch.tensor([1e-8], dtype=torch.float16)`，检查器里 `x = 0.000e+00`。bf16 位图：1 位符号、**8 位指数**、**7 位尾数**。高亮行：Google Brain developed bfloat (brain floating point) in 2018。下面（当时未完全点亮）写：bf16 uses the same memory as float16 but has the same dynamic range as float32；分辨率更差，但对深度学习影响更小。再用 bf16 表示 1e-8，断言 `x != 0`。*

对训练的含义（屏幕在混合精度一节开头也写了）：

- 用 float32 训练完全可以，小模型若不想操心，用它就行，但每个浮点数要 **4 字节**，内存很贵；
- 用 float16 太冒险；**bf16 是甜区**，但即便 bf16 有时仍有风险；
- 屏幕还写：用 **fp8、float16 甚至 bfloat16** 训练都可能不稳定。

---

## 7. 混合精度、fp8 与 nvfp4

`[0:11:52]` 现在的常见做法是 **mixed precision training（混合精度训练）**。不同计算用不同精度：一般规则是 **参数、激活、梯度用 bf16**，**优化器状态用 fp32**（原因后面讲优化器时会再展开）。

PyTorch 有 **AMP（automatic mixed precision）** 库：把代码包起来，它会在安全时把计算转到 bf16。例如 **MatMul 通常是安全的**；若做 **指数运算（exp）**，则会尽量留在 fp32。

![混合精度：参数/激活/梯度用 bf16，优化器状态用 fp32；引用 Micikevicius+ 2017](../slides/02/02-00-12-00.webp)

*`[0:12:00]` Implications on training 两条之后，高亮行是 Mixed precision training [Micikevicius+ 2017]。下面两条（当时开始点亮）正是：Use bf16 for parameters, activations, and gradients；Use fp32 for optimizer states。再下面是 Pytorch AMP 文档链接，以及 fp8 一节的预告（2022 年标准化）。*

这门课大概会停在 bf16；若更冒险，还可以往下走。

**fp8** 大约四年前（屏幕写 **2022 年**）被标准化，动机是机器学习负载。它有两个变体，取决于你更要动态范围还是分辨率。NVIDIA 的 Transformer Engine 支持 fp8。屏幕写明：**H100 支持两种 FP8：E4M3（范围 [-448, 448]）和 E5M2（[-57344, 57344]）**，引用 Micikevicius+ 2022。

**fp4 / nvfp4**：屏幕写 **2025 年 NVIDIA 开发了 nvfp4**，每个值只有 4 比特。他列出全部可表示的值，就在 **-6 到 6** 之间那么几个数。只靠这张离散表很难直接训好，所以真正的做法是：**每个 block 另有一个缩放因子**，块内用 4 比特变化，整块再一起放大或缩小。于是单个值的动态范围可以超过 4 比特，但不能让相邻两个值一个极大、一个极小。屏幕写：**Nemotron 3 Super was trained in NVFP4**。很多这类低精度并不是你在 PyTorch 里写 `dtype=fp4` 就能用，而是 NVIDIA 软件栈在底层完成的。

![H100 的两种 FP8，以及 nvfp4 的离散取值和按块缩放](../slides/02/02-00-13-58.webp)

*`[0:13:58]` 上方示意 FP8 E4M3 / E5M2 的位模式（例子值 0.40625 与 0.375）。然后是 fp4：Only 4 bits per value；高亮的 Values 列表是 **-6, -4, -3, -2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2, 3, 4, 6**。下一行：Use a separate scale factor per block。再下一行：Nemotron 3 Super was trained in NVFP4 [NVIDIA+ 2025]。最后：Some of this is done in NVIDIA libraries outside of user control。*

课堂问答（口播，个别句子字幕标了 [INAUDIBLE]）：

- 关于 block scaling：块内用 4 比特变化，再按块的缩放因子整体升降。单个值因此能有超过 4 比特的动态范围，但不能让邻居一个极大、一个极小。
- 有人问到 **1-bit**。Percy 区分 **训练** 和 **推理**：很多低比特是先用甚至 bf16 训好，再 **量化** 到 1 或 2 比特，这比从零训一个 1-bit 语言模型容易得多。他不认为当时已有可信的 1-bit 训练模型；或许可能，但还没见到。

---

## 8. 把张量放到 GPU 上

`[0:17:00]` 张量内存的算法很简单：元素个数 × 每元素字节数。PyTorch **默认在 CPU 上建张量**；要跑得快就必须搬到 GPU。他坦白：这份讲义是在他自己的笔记本上执行的，**没有 GPU**，所以有些代码只展示、不现场跑。把张量 `.to("cuda")`（或等价写法）这件事大家都该会，但要记得做，否则拿不到加速。`[0:17:02]`–`[0:17:58]`

---


## 9. einops：用名字而不是下标做张量运算

`[0:18:01]` 张量占多少内存已经很清楚。在开始算 FLOPs 之前，先岔开一节讲 **einops**。现场举手，大约三分之二的同学用过。

动机是：用下标写张量运算很容易把自己绕进去。典型的「旧写法」会看到 `y.transpose(-2, -1)`，你得先想清楚 -2、-1 到底是哪两维。einops 的哲学是：**用维度的名字，而不是位置下标**。这个库受 **爱因斯坦求和约定（Einstein summation notation）** 启发；课上只覆盖最基础的几个原语，并给了教程链接。

核心原语是 **einsum**：把它想成「带好好记账的广义矩阵乘法」。

最简单的例子：`x` 是 \(3 \times 4\)，`y` 是 \(4 \times 3\)。旧写法就是 `z = x @ y`。einops 则把两维分别命名：

```text
z = einsum(x, y, "seq1 hidden, hidden seq2 -> seq1 seq2")
```

含义是：枚举所有出现过的名字（seq1、hidden、seq2），按名字去 `x`、`y` 里取值并相乘，累加到结果 \(z_{\text{seq1},\text{seq2}}\) 上。**没在输出里出现的维度（这里是 hidden）会被求和消掉。**

![einsum 把矩阵乘法写成带名字的约定：hidden 被求和](../slides/02/02-00-19-42.webp)

*`[0:19:42]` 检查器里 `x`、`y` 全是 1，所以 \(3 \times 4\) 与 \(4 \times 3\) 相乘得到全是 4 的 \(3 \times 3\)。高亮行正是上面那条 einsum。下面预告更复杂的带 batch 的例子。*

再复杂一点：两个张量都是 **2×3×4**（`x` 的维是 batch、seq1、hidden；`y` 是 batch、seq2、hidden）。旧写法要先把 `y` 的最后两维转置，再靠 PyTorch MatMul 的隐式 batch 规则得到 `batch seq1 seq2`。einops 则直接写：

```text
z = einsum(x, y, "batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2")
```

**转置被「命名」消化掉了**：如果你把 `y` 写成 `hidden seq2`，就不需要转置；写成 `seq2 hidden`，相当于已经声明了顺序。Percy 说自己经常把转置搞混，所以特别喜欢这种写法。

还可以把任意多个前导维写成 **`...`（ellipsis）**：

```text
z = einsum(x, y, "... seq1 hidden, ... seq2 hidden -> ... seq1 seq2")
```

语言模型里经常同时有 batch、sequence、head，你不想每次都把它们全部写出来；用 `...` 还可以写出不依赖输入张量具体阶数的模块化代码。

![带 batch 的 einsum：用命名代替 transpose(-2, -1)](../slides/02/02-00-21-38.webp)

*`[0:21:38]` 旧写法：`z = x @ y.transpose(-2, -1)`。新写法把维度写成 `batch seq1 hidden, batch seq2 hidden -> batch seq1 seq2`。下一行（当时尚未完全点亮）写：Dimensions that are not named in the output are summed over。再下面就是 `...` 的写法。*

课堂问到性能：einops 会不会更快？Percy 的回答是：它会落到同样的底层原语，可以当成 **语法糖（sugar）**，速度应当一样。

第三个原语是 **reduce**：对 `sum`、`mean`、`max`、`min` 的推广。例如对最后一维求和，旧写法是 `y = x.sum(dim=-1)`；einops 写成右边不再出现的那个名字被归约：

```text
y = reduce(x, "... hidden -> ...", "sum")
```

把 `"sum"` 换成 `"mean"` / `"max"` / `"min"` 即可。

![reduce：对未出现在输出中的 hidden 维做 sum](../slides/02/02-00-23-20.webp)

*`[0:23:20]` `x = torch.ones(2, 3, 4)`（batch、seq、hidden）。`y = x.sum(dim=-1)` 得到两行全是 4 的 \(2 \times 3\) 矩阵。einops 对应 `reduce(x, "... hidden -> ...", "sum")`。*

最后是 **rearrange**，作业里会用到一次。有时某一维其实是两个维压扁后的结果，你想拆开对其中一维做运算，再拼回去（flatten / unflatten）。例子：`x` 是 \(3 \times 8\)，但那 8 其实表示一个 **2×4**（`heads × hidden1`），要拿这个 2×4 去乘一个 \(4 \times 4\) 的 `w`：

```text
x = rearrange(x, "... (heads hidden1) -> ... heads hidden1", heads=2)
x = einsum(x, w, "... hidden1, hidden1 hidden2 -> ... hidden2")
x = rearrange(x, "... heads hidden2 -> ... (heads hidden2)")
```

括号表示「这一维是某几维的乘积」。`heads=2` 把分解方式钉死（否则 8 也可以拆成 4×2）。有同学问：二维收成一维时，是行优先还是列优先？答案是：**顺序由你在公式里写下名字的次序决定。**

![rearrange：把压扁的 total_hidden 拆成 heads × hidden1](../slides/02/02-00-25-40.webp)

*`[0:25:40]` `x = torch.ones(3, 8)`，注释写 total_hidden 是 heads * hidden1 的压扁表示；`w = torch.ones(4, 4)`。下面（当时开始点亮）就是 `rearrange(..., heads=2)` 和随后的 einsum。检查器里仍显示尚未拆开的 `x`（3 行、每行 8 个 1）和 4×4 的 `w`。*

他的建议：刚开始要花一点时间适应，但一旦习惯用 einsum 思考，转置、归约都会流畅很多，不必再跟一堆特设原语较劲。这门课后面会用 einops。

---

## 10. FLOPs 直觉、线性模型与 MFU

`[0:27:27]` 回到资源核算。内存已经会算，**计算量用 FLOPs 来衡量**。一个 FLOP 是一次基本浮点运算（加法或乘法）。GPU 还能做别的事，但这些加减乘是主力，通常占掉大部分时间。

两个读音相同、含义完全不同的词，他特别强调不要混：

- **FLOPs**（小写 s）：floating-point operations，衡量「做了多少计算」；
- **FLOP/s**：floating-point operations per second，衡量硬件速度。有时也写成大写的 FLOPS，他一律写成 **/s** 以免歧义。

看到「H100 有 989 teraFLOP/s」是后者；说「GPT-3 花了约 \(3 \times 10^{23}\) FLOPs」是前者。

屏幕上的量级对照：

- Training **GPT-3（2020）** took **3.14e23** FLOPs；
- Training **GPT-4（2023）** is speculated to take **2e25** FLOPs。

H100 的规格表（bf16）写的是 **1979 teraFLOP/s**。你拿去跑基准，对不上，再去读脚注：这是 **带稀疏（sparsity）** 的峰值，**稠密矩阵要再除以 2**。所以代码里一直是 `h100_flop_per_sec = 1979e12 / 2`（也就是大约 **989 teraFLOP/s**）。以后看到这类宣传数字，默认先除以 2。

屏幕注释写「**8 H100s for 2 weeks**」，但紧接着的公式是：

```text
total_flops = 8 * (60 * 60 * 24 * 7) * h100_flop_per_sec
```

这里的 `7` 只乘了一周。Percy 当场也看出来了：「Actually, this looks like it's one week. OK fine.」检查器给出 **`total_flops = 4.788e+21`**，口播约成 **5e21**。笔记同时记下注释与公式的不一致，**数字以检查器和公式为准（一周，约 \(4.788 \times 10^{21}\) FLOPs）**。

![FLOPs 与 FLOP/s 的区分，H100 带稀疏的 1979，以及 8 张卡一周的 4.788e21](../slides/02/02-00-30-18.webp)

*`[0:30:18]` 高亮的正是那行一周公式。检查器：`total_flops = 4.788e+21`。上一行明确写：H100 has a peak performance of 1979 teraFLOP/s with sparsity, 50% without。*

这些只是建立数量级直觉的「餐巾纸算术」，没有魔法。

然后进入更机械的计算：**线性模型**（很多深度学习的 FLOPs 核算，核心就是线性 MatMul）。有 \(B\) 个点，每个是 \(D\) 维，映到 \(K\) 维输出。数据矩阵 `x` 是 \(B \times D\)，权重 `w` 是 \(D \times K\)。这次 MatMul 的 FLOPs 是：

\[
\text{actual\_num\_flops} = 2 \times B \times D \times K.
\]

因为对每个 \((i,j,k)\) 三元组有一次乘、一次加。严格说加法是 \(D-1\) 次，差一个，忽略即可。讲义在没有 GPU 的笔记本上跑，用的是较小的形状（屏幕可见 `K = 64` 等）；有 GPU 时代码会换成更大的 \(B,D,K\)。

逐元素运算的 FLOPs 就是矩阵的大小：对 \(m \times n\) 矩阵做逐元素操作是 \(O(mn)\)，两个同样大小的矩阵相加是 \(mn\) 次。只要矩阵够大，**没有哪种常见运算会比 MatMul 更贵**，所以后面主要盯住 MatMul；讲内存时这个结论要加限定。

课堂问到亚立方的矩阵乘法算法。Percy 的判断是：工业界更关心如何与系统、硬件协同，而不是那些渐近意义上的算法。又有人问加法和乘法是否一样贵：在现在的硬件上，二者基本上被做得一样；直观上加法好像该更快，但硬件不是那样切的。

换一种读法：\(B\) 是数据点数（或 token 数），\(D \times K\) 是参数量。于是前向一次线性变换的 FLOPs 就是：

\[
2 \times (\text{token 数}) \times (\text{参数量}).
\]

这正是后面那条 **\(6ND\)** 公式的「形状」开始出现的地方——它会对 Transformer 也大致成立。

![线性 MatMul 的 FLOPs 是 2BDK；其他运算都更便宜](../slides/02/02-00-32-42.webp)

*`[0:32:42]` 屏幕：`actual_num_flops = 2 * B * D * K`，解释是每个 (i, j, k) 一次乘一次加。高亮行：Addition of two m x n matrices requires m n FLOPs。下面（当时尚未完全点亮）的解读：B 是数据点数，(D K) 是参数量。*

这些逻辑 FLOPs 与硬件无关。要问「墙上时钟要多久」，就得实测。预告后面几讲会系统讲 benchmarking。在 GPU 上计时，**操作前后都要 `cuda.synchronize()`**：GPU 是异步的，如果你漏掉同步，计时会假得离谱，因为发起计算的调用是非阻塞的，函数立刻返回。另外要多跑几次取平均。

实测得到 `actual_time` 后：

```text
actual_flop_per_sec = actual_num_flops / actual_time
```

GPU 规格表还会给你一个「承诺」的峰值 `promised_flop_per_sec`（**强烈依赖于 dtype**）。二者的比值就是 **Model FLOPs Utilization（MFU）**：

\[
\mathrm{MFU} = \frac{\text{actual FLOP/s}}{\text{promised FLOP/s}}
\]

（这里先忽略通信和其他开销。）你几乎不可能超过承诺值，常常更低。经验法则：

- 现代模型训到 **MFU ≈ 0.5**，就应该满意；
- 单纯一个大 MatMul，有可能到 **0.8** 左右（口播「maybe potentially like 0.8 even」）；
- 如果只有 **0.1**，说明哪里写坏了，该去查。

课堂问：承诺值是不是已经除过 2 的那个 989？是的；然后再在这个基础上，实际往往只能拿到大约一半，也就是 MFU 0.5。为什么只有 50%？他放到讲内存瓶颈时再回答。

小结：MatMul 通常主导计算（而且是有意设计成这样的）；每秒能做多少 FLOPs 取决于硬件和 **dtype**（现在做 float32 会非常慢，因为硬件不再为它优化；**bf16 或 fp8 会快得多**）。MFU 就是实际除以承诺。

![MFU 的定义：实际 FLOP/s 除以承诺 FLOP/s；≥ 0.5 就算好](../slides/02/02-00-37-40.webp)

*`[0:37:40]` 计时代码在上面。Definition: (actual FLOP/s) / (promised FLOP/s) [ignore communication/overhead]。高亮行：`mfu = actual_flop_per_sec / promised_flop_per_sec`。下一行（当时略淡）：Usually, MFU of ≥ 0.5 is quite good (and will be higher if matmuls dominate)。*

---

## 11. 算术强度：ReLU、GeLU、点积、矩阵-向量与 MatMul

`[0:40:28]` 回到「为什么 MFU 常常只有 0.5」。原因不只是「做完一堆 MatMul 再看时间」，还要引入 **arithmetic intensity（算术强度）**。

他对硬件的卡通描画是：数据坐在 **HBM（高带宽内存）** 里，要先送到加速器的计算核心，算完再送回去。时间取决于两件事：加速器速度（已经讲过的 FLOP/s），以及还没讲过的 **内存带宽（bytes/s）**。H100 的规格是：

- `h100_flop_per_sec == 1979e12 / 2`（不带稀疏减半）；
- **`h100_bytes_per_sec == 3.35e12`**，即 **3.35 TB/s**。口播说「3.3 terabytes per second」，笔记以屏幕的 **3.35e12** 为准。

内存不仅决定「模型塞不塞得下」，**搬动这些字节本身也要花时间**，所以张量的大小会直接影响速度。

![计算的三步：从内存送到加速器、计算、再送回；H100 带宽 3.35e12](../slides/02/02-00-41-42.webp)

*`[0:41:42]` How to compute a thing：1. Send inputs from memory to accelerator；2. Perform computation；3. Send outputs from accelerator to memory。Depends on two things：Accelerator speed (FLOP/s)、Memory bandwidth (bytes/s)。注意屏幕把两行都标成了「1.」，这是讲义编号笔误。高亮行是 FLOP/s 的断言；下一行（当时略淡）就是 `assert h100_bytes_per_sec == 3.35e12`。*

**例子 1：ReLU。** 一个百万维的 **bf16** 向量，逐元素做 \(\max(x, 0)\)。

- 搬动的字节：读入 \(x\) 是 \(2n\)（bf16 每元素 2 字节），写出 \(y\) 又是 \(2n\)，共 \(4n\)；
- FLOPs：每个元素一次与 0 的比较，共 \(n\)。

通信时间 = 字节数 / 带宽，计算时间 = FLOPs / FLOP/s。检查器给出：

- `communication_time = 1.252e-6` 秒（口播约成 \(10^{-6}\)）；
- `computation_time = 1.060e-9` 秒（口播约成 \(10^{-9}\)）。

再加一条后面讲 GPU 时会展开的假设：**通信和计算可以重叠**。于是总时间取两者的 **max**（理想重叠）；实际不会完美重叠，会有开销，但现在这样估足够。总时间因此就是 **1.252e-6** 秒，瓶颈在通信。

定义：

- **Memory-bound（内存受限）**：通信时间 > 计算时间，大部分时间在等比特到达；
- **Compute-bound（计算受限）**：计算时间 > 通信时间。

ReLU 显然是 memory-bound。换一种语言，定义两种「强度」：

- **加速器强度（accelerator intensity）** = 该硬件每搬 1 字节能做多少有用功 = \(\text{FLOP/s} \div \text{bytes/s}\)。H100 上检查器给出 **`295.3731`**，口播说「大约 295，心里记一个大约 300」；
- **算法的算术强度（arithmetic intensity）** = 该工作负载实际每字节做了多少功 = \(\text{FLOPs} \div \text{bytes}\)。ReLU 是 \(n / 4n = \mathbf{0.25}\)。

屏幕注释曾写 `# ~1/2`，但检查器是 **0.25**，口播也立刻改口：「this is actually a quarter, I guess, not half。」**以检查器和口播纠正为准。**

等价判据：算术强度 < 加速器强度 ⇒ memory-bound；反过来 ⇒ compute-bound。0.25 远小于 295，所以 ReLU 是 memory-bound。一般你会发现自己经常卡在 memory-bound，因为搬数据很贵。若有人告诉你算术强度是 0.25，你应当觉得「这很糟」。有同学问 Transformer 的典型算术强度是多少，他让大家稍等。

![ReLU：通信 1.252e-6 秒、计算 1.060e-9 秒；加速器强度 295.3731，算术强度 0.25](../slides/02/02-00-47-00.webp)

*`[0:47:00]` 检查器五个数都在：通信 1.252e-6、计算 1.060e-9、总时间 1.252e-6、`h100_accelerator_intensity = 295.3731`、`arithmetic_intensity = 0.25`。高亮行是 `arithmetic_intensity = flops / bytes`，旁边那个过时的 `# ~1/2` 注释不要采信。*

**例子 2：GeLU。** 为了提高算术强度，可以「每搬一字节多干一点活」。屏幕给出近似公式

\[
\mathrm{GELU}(x) = 0.5\, x \bigl(1 + \tanh\bigl(\sqrt{2/\pi}\,(x + 0.044715\, x^3)\bigr)\bigr).
\]

字节数仍然是读 \(2n\)、写 \(2n\)；FLOPs 按每个标量大约 **20** 次（tanh 可用多项式等方式近似）计，即 \(20n\)。于是算术强度约为 **5**。5 仍然远小于 295，所以 **依旧是 memory-bound**。含义很重要：单独看，GeLU 比 ReLU 复杂得多，但因为瓶颈不在计算，**两者花的时间几乎一样**（「ReLU is not faster than GeLU, when doing things in an isolated way」）。

![GeLU 的算术强度是 5，仍然远小于 295，还是 memory-bound](../slides/02/02-00-49-00.webp)

*`[0:49:00]` 检查器：`arithmetic_intensity = 5`。`bytes = (2 * n) + (2 * n)`，`flops = 20 * n`。公式写在注释里。下面（当时略淡）明确写：GeLU 每字节做的活比 ReLU 多，强度更高，But still memory-bound。*

**例子 3：点积。** 两个长度为 \(n\) 的 bf16 向量。字节：读 \(x\) 的 \(2n\)、读 \(w\) 的 \(2n\)、写标量 \(y\) 的 2。FLOPs：\(n\) 次乘、\(n-1\) 次加，即 \(2n-1\)。算术强度大约是 **1/2**，同样很差，还是 memory-bound。

**例子 4：矩阵-向量积。** \(x\) 是长度为 \(n\) 的向量，\(w\) 是 \(n \times n\) 矩阵。字节：读 \(x\) 的 \(2n\)、读 \(w\) 的 \(2n^2\)、写 \(y\) 的 \(2n\)。FLOPs：\(n\) 个点积，即 \(n(2n-1)\)。算术强度只是勉强高了一点点（大约 1 的量级），**仍然 memory-bound**。课堂举手，不少人猜错。

**例子 5：矩阵乘法。** 这是局面改变的地方。两个 \(n \times n\) 的 bf16 矩阵（屏幕用 `n = 1024`）：

- 字节：读 \(x\)、读 \(w\)、写 \(y\)，各 \(2n^2\)，共 \(6n^2\)；
- FLOPs：\(n^2\) 个点积，即 \(n^2(2n-1)\)。

算术强度大约是 **\(n/3\)**。检查器给出 **`341.1667`**（口播先说 300，马上改成 340，与 \(1024 \times (2\times 1024 - 1) / (6 \times 1024^2) = 2047/6 \approx 341.17\) 一致）。直觉：送进去的是 \(n^2\) 量级的数，算的是 \(n^3\) 量级的运算，比值是 \(O(n)\)，**矩阵越大越好**。这也是人们强调大 batch、大矩阵的原因：若强度还在加速器强度之下，把问题变小并不会变快；一旦超过加速器强度，才真正把 GPU 吃满。

**这里终于是 compute-bound。** 只要矩阵够大，就能饱和加速器。Transformer 本质上就是大矩阵乘法中间夹一点别的，所以从算术强度角度看是好消息——而且是有意设计成这样的。

预先透露后面的推理课：推理时一次只生成一个 token，本质上是 **矩阵-向量积**，因此是 memory-bound；训练时整段序列一起处理，才是大 MatMul。另外，强度也依赖于精度（bf16 与 fp32 不同）。口播这里说「默认我们在用 fp16」，但屏幕上的张量明确是 **`dtype=torch.bfloat16`**，笔记以屏幕为准。

![n=1024 的 MatMul：算术强度 341.1667，约为 n/3，终于 compute-bound](../slides/02/02-00-52-00.webp)

*`[0:52:00]` 检查器：`arithmetic_intensity = 341.1667`。公式：`bytes = (2*n*n) + (2*n*n) + (2*n*n)`，`flops = n*n*(2*n - 1)`，注释 `# ~n/3`。断言将是 `arithmetic_intensity > h100_accelerator_intensity`。*

低 MFU 的一个常见原因，正是内存瓶颈太大：承诺峰值假设你能一直做计算；若实际大部分时间在等内存，吞吐量就会上不去。有同学问：既然很多计算是 memory-bound，为什么加速器还做得这么「大」，常常在等内存？Percy 把更深层的硬件讨论留到后面讲 GPU 的课，并半开玩笑说：如果你有更好的设计，去告诉 Jensen。

---

## 12. Roofline：从算术强度回到 MFU

`[0:55:49]` 用 **roofline plot（屋顶线 / 屋顶模型图）** 把算术强度和实际性能画在一起。这张图来自 JAX Scaling Book 一类的参考（屏幕上也给了链接）。

- 横轴是算术强度（对数），每一个竖切面对应一种算法 / 工作负载；
- 每一条折线对应一种硬件（口播举例 H100 或 B200）；
- 纵轴是实际达到的 FLOP/s（对数）；
- **折点（kink）就是该硬件的加速器强度**，也就是从 memory-bound 走向 compute-bound 的分界。

ReLU、点积这类低强度算法落在左边：实现的 FLOP/s 远低于峰值。把强度提上去，实现的吞吐会沿着带宽斜线往上走，直到碰到硬件峰值这条水平「屋顶」，再往右也无法超过峰值。

把这套语言接回 MFU，屏幕上的关系是：

\[
\mathrm{MFU} = \min\bigl(1,\ \tfrac{\text{arithmetic intensity}}{\text{accelerator intensity}}\bigr).
\]

（在理想重叠、忽略其他开销的模型下，强度比小于 1 时你只能吃到那一截带宽斜线。）

![Roofline：左边带宽受限，过了临界强度之后被峰值算力封顶](../slides/02/02-00-57-05.webp)

*`[0:57:05]` 图中标了两条带宽斜线 BW₁、BW₂，以及「Accelerator peak FLOPs/s」的水平屋顶。Algo 1 落在左侧（在 BW₁ 下带宽受限，在 BW₂ 下可能已经算力受限）；Algo 2 落在右侧，两种带宽下都是 compute-bound。横轴标注 Critical hardware intensity for BW1（hardware FLOPs/s / BW₁）。*

---

## 13. 反向传播的 FLOPs：一层与整网大约是 2 倍

`[0:57:10]` 前面分析的是单独的张量运算。现在把它们装进训练。运行例子是一个简单的深度网络：输入 \(B \times D\)，每层是一个 \(D \times D\) 的 MatMul，再跟逐元素 ReLU，重复 \(L\) 层，输出同形状。参数量是 \(D^2 L\)。PyTorch 里就是一组 `Block`，每个 `Block` 有一个权重矩阵，`forward` 里先线性再 ReLU。

先用更简单的线性回归看反向的机制：`x = [1, 2, 3]`，`w = [1, 1, 1]`（`requires_grad=True`），点积后再做一个 MSE 式的损失 \(0.5(\hat y - 5)^2\)。`loss.backward()` 之后，`w.grad` 变成 `[1, 2, 3]`。这是 PyTorch 的基本力学，应当熟悉。

真正要算的是：**反向传播要多少 FLOPs？** 用一个简化的两层线性网络（暂时忽略 ReLU）：`x` 是 \(B \times D\)，`w1`、`w2` 都是 \(D \times D\)。这里改用 einsum，后面会看出好处：

```text
h1 = einsum(x,  w1, "batch in, in out -> batch out")
h2 = einsum(h1, w2, "batch in, in out -> batch out")
```

再随便做一个损失以便得到标量。`retain_grad()` 只是为了调试。只盯第二层 \(h_2 = h_1 W_2\)：

- **前向**就是一次 MatMul，FLOPs 为 \(2 B D D\)。对屏幕上的 \(B=1024\)、\(D=256\)，检查器给出 **`num_forward_flops = 134,217,728`**；
- **反向**要算两个量：\(\partial \mathcal{L}/\partial h_1\)（传给上一层的反向消息）和 \(\partial \mathcal{L}/\partial W_2\)（参数梯度）。

用 einsum 写链锁法则，就不必记忆「哪一边要转置」：

```text
h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in")
w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out")
```

前者对 out 维求和，后者对 batch 维求和。二者都可以用 `torch.allclose` 跟 `loss.backward()` 的结果对上。每一次仍然是「所有出现过的维的乘积」量级的 FLOPs，跟你在对哪一维求和无关。于是

```text
num_backward_flops = (2 * B * D * D) + (2 * B * D * D)
```

检查器给出 **`268,435,456`**，正好是前向的 **两倍**。原因很简单：每个参数要算一份梯度，还要给「不是参数的那一侧」（输入）再算一份。

把这个应用于网络里的全部参数：

- Forward pass：**2 (# data points) (# parameters)** FLOPs；
- Backward pass：**4 (# data points) (# parameters)** FLOPs；
- **Total：6 (# data points) (# parameters) FLOPs。**

这就是到处能见到的 **\(6ND\)** 的来历：只是把前向和反向加起来。推导是对 MLP 做的，但对 Transformer 在 **上下文不太长** 时也是好的近似；上下文太长时，注意力里会出现与上下文长度平方相关、未被这笔账收进去的 FLOPs。

![一层反向正好是前向的 2 倍；整网合计 6 × 数据点数 × 参数量](../slides/02/02-01-06-12.webp)

*`[1:06:12]` 检查器：`num_forward_flops = 134,217,728`，`num_backward_flops = 268,435,456`。屏幕写 Note that the backward pass is 2x more expensive than the forward pass。高亮行是 Total: 6 (# data points) (# parameters) FLOPs。下一行（当时略淡）：This is for multilayer perceptrons (MLPs) ...but it turns out to be a good approximation for Transformers for short context lengths as well。屏幕标题有一处拼写 Putting it togther。*

口播还补了一句：如果这句话说的是「每一步训练」，数据点数其实就是 **batch size**。

---

## 14. 优化器、一步训练的内存与计算

`[1:06:47]` 有了梯度之后还要做优化。为了不直接剧透作业 1 要写的 Adam，他演示 **AdaGrad（2011）**，定位在 SGD 与 Adam 之间：

- Momentum = SGD + 对梯度做指数滑动平均（一阶矩）；
- **AdaGrad = SGD + 按梯度平方来缩放**（累加二阶矩）；
- RMSProp = AdaGrad，但对梯度平方做指数滑动平均；
- **Adam = RMSProp + momentum**。

优化器细节这门课来不及展开，重点是用法和资源。实现一个新优化器时（作业 1 要写 Adam），对每个参数组维护一份 **optimizer state**。AdaGrad 里这份状态是 \(\sum_{i<t} g_i^2\)（代码里叫 `g2`）：取出、加上当前梯度的平方、写回，再用

\[
\theta \leftarrow \theta - \eta \frac{g}{\sqrt{g_2 + 10^{-5}}}
\]

更新参数。

他临时跳过完整训练循环，先把 **一步训练占用的内存** 算清楚。对这个深度网络，参数量是 \(D^2 L\)。按屏幕上当时显示的代码（稍后他指出有笔误）：

```text
parameter_memory        = 2 * (D * D * L)       # 2 bytes for bf16
activation_memory       = 2 * B * D * L         # 2 bytes for bf16
gradient_memory         = 2 * parameter_memory  # 笔误，见下
optimizer_state_memory  = 4 * parameter_memory  # 笔误，见下
```

Percy 当场说：「This is a typo. This should be the number of parameters, not parameter memory。」正确算法是：

- 参数：每个 **2 字节（bf16）**，即 \(2 \times\) 参数量；
- 激活：每层一份 \(B \times D\)，bf16，即 \(2 B D L\)（依赖 batch 和序列长度；这里序列就是这个 \(D\) 维向量）；
- 梯度：参数的一份拷贝，也是 bf16，即 **\(2 \times\) 参数量**（不是 \(2 \times\) 参数内存）；
- 优化器状态：习惯用 **fp32**，因为要对很多步的平方做累加，bf16 会不稳定。AdaGrad 只存二阶矩，是 **每参数 4 字节**；**Adam 还要存一阶矩，是每参数 8 字节**。

这正好对应开场第二问里的 **2 + 2 + (4 + 4) = 12 字节 / 参数**（参数、梯度、Adam 的两份 fp32 状态），那一问还故意没把激活算进去。

他补了一句很有用的区分：内存有两个角色。一是必须放得进 HBM；二是还要运到计算核心。**优化器状态通常不是速度瓶颈**——它不会让你的 MFU 掉下来——但它会让大模型根本装不进去。

一步训练的计算则已经有了：`flops = 6 * B * num_parameters`。Transformer 的账会更细，作业里会认真做；屏幕上给了两篇博客作为参考（Transformer 训练内存、Transformer FLOPs）。

![一步训练的内存拆分；屏幕把「参数量」误写成了「参数内存」，口播已纠正](../slides/02/02-01-10-18.webp)

*`[1:10:18]` 高亮行正是那处 typo：`optimizer_state_memory = 4 * parameter_memory`。上一行 `gradient_memory = 2 * parameter_memory` 是同一类笔误。口播给出的正确版本是 2 或 4 乘以「参数个数」。下方（当时略淡）写：Customary to use fp32 for stability；AdaGrad 每参数 4 字节，Adam 每参数 8 字节。*

---

## 15. 梯度累积与激活检查点

`[1:12:10]` 结尾两个用来减内存、从而允许更大 batch 的技巧。大 batch 有助于训练稳定，直到某个 **critical batch size**（Tatsu 后面会讲）。但激活内存随 batch 变大，太大就会 OOM。

**Gradient accumulation（梯度累积）**：把一个逻辑大 batch 拆成若干 **micro-batch**。对每个 micro-batch 做前向、反向，但 **先不要 `zero_grad`**，把梯度累加起来；每过 \(\text{batch\_size} / \text{micro\_batch\_size}\) 步，再 `optimizer.step()` 并清零梯度。激活内存于是按 micro-batch 计，而不是按完整 batch 计。这是一个很小的代码改动。口播有一句「allows you to save on compute」，按上下文他指的是 **省的是激活内存**（从而能维持大的有效 batch），不是减少总 FLOPs——总计算量与一次做完整个大 batch 相当。

**Activation checkpointing（激活检查点）**，也叫 **gradient checkpointing** 或 **rematerialization**。训练默认要保存所有层的激活，才能反向；推理不算梯度，只需要当前层的激活。训练时激活内存是 \(2 B D L\)。

关键想法：

- 前向时 **只保留一部分层的激活**（检查点）；
- 反向时，从最近的检查点 **重算** 缺失的激活。

哲学是：**用计算换内存**。PyTorch 里几乎就是把每一层包进 `torch.utils.checkpoint.checkpoint(layer, x)`：做这次计算，但不要把中间激活留下来。若每个 block 是「线性 + ReLU」，检查点后可以不存 ReLU 前的那份（`g`），只留 ReLU 后的 `h`。屏幕对照：

```text
Store all activations:     x g1 h1 g2 h2 g3 h3 g4 h4
Activation checkpointing:  x    h1    h2    h3    h4
```

这样大约能省一半。反向需要 `g3` 时，可以从 `h2` 再算出来。

还可以更激进。三个极端：

- 每层都存：激活内存 \(O(L)\)，无需重算；
- 一层都不存：激活内存 \(O(1)\)，但每到一层都要从头算，计算是 \(O(L^2)\)；
- **每隔 \(\sqrt{L}\) 层存一个检查点**：激活内存 \(O(\sqrt{L})\)，重算开销也大约是 \(\sqrt{L}\) 量级（屏幕写 O(L) recomputation，口播说「recomputation overhead is also square root of L」）。这是一个常见的甜点。

![检查点：只留一部分激活，反向时从最近的检查点重算](../slides/02/02-01-15-18.webp)

*`[1:15:18]` Key idea 两条加上 Philosophy: tradeoff memory for compute。中间的 ASCII 图就是「全存 g 和 h」对比「只存 h」。下面三种策略：Store all layers / Store no layers / Store some layers（例如只留 h3、h6、h9）。高亮问题：How frequently to checkpoint？下一条开始给出 O(L)、无重算的那一档。*

---

## 16. 工程经验

- **先做资源核算，再谈优化。** 给定计算和内存（这门课里数据往往还不是瓶颈），问题是能训出多好的模型。两道开场题就是范本：70B × 15T × 1024 张 H100、MFU 0.5，要用 \(6ND\) 去除以「卡数 × 峰值 × MFU」得到大约 **144 天**；8 张 80 GB 的 H100 用 AdamW，按 12 字节/参数粗算大约 **53B**，但别忘了激活还没算进去。
- **屏幕和口播、注释和公式都可能对不上，以检查器为准。** 本讲至少有四处：题目写成 1024 B100s、口播改成 H100；「8 H100s for 2 weeks」的公式其实只乘了一周（\(4.788\times 10^{21}\)）；ReLU 注释写 `~1/2`、检查器是 0.25；内存公式把「参数个数」写成了「参数内存」。养成对照检查器的习惯。
- **精度是一条明确的阶梯。** float32 安全但贵（4 字节），float16 动态范围差（`1e-8` 会下溢成 0），**bf16 是训练的甜区**（与 fp16 同样的内存、与 fp32 同样的动态范围）。混合精度（Micikevicius+ 2017）通常是：参数 / 激活 / 梯度用 bf16，优化器状态留 fp32。PyTorch AMP 会把 MatMul 等安全运算投下精度，把 exp 一类留在 fp32。再往下有 2022 年的 fp8（H100 的 E4M3 范围 [-448, 448]，E5M2 范围 [-57344, 57344]）和 2025 年的 nvfp4（离散取值在 -6 到 6，外加每 block 的缩放；Nemotron 3 Super 用 NVFP4 训过）。很多低精度是 NVIDIA 栈在底层完成的，不是改一个 dtype 就行。1-bit 目前更多是训练后再量化，而不是从零训一个可信的 1-bit 语言模型。
- **默认张量在 CPU 上。** 不 `.to("cuda")`（或等价写法）就没有加速。讲义若在没有 GPU 的笔记本上执行，基准数字不要直接当真。
- **用 einops 按名字思考，避免跟下标和转置较劲。** einsum 是带记账的广义 MatMul，输出里没写的维被求和；`...` 可以吃掉任意 batch 维；reduce 覆盖 sum/mean/max/min；rearrange 负责拆开和压扁。它是语法糖，不应指望单纯换写法就变快，但能少写错，作业里会用到。
- **FLOPs 与 FLOP/s 不要混；规格表上的峰值先除以 2。** H100 bf16 宣传的 1979 teraFLOP/s 带稀疏，稠密按 **989** 计。8 张 H100 跑一周大约是 \(4.8\times 10^{21}\) FLOPs；GPT-3 训练约 \(3.14\times 10^{23}\)，GPT-4 有猜测到 \(2\times 10^{25}\)。
- **前向线性层是 \(2 \times\) token 数 \(\times\) 参数量；一步训练大约是 \(6ND\)。** 反向对每一层要算「对输入的梯度」和「对参数的梯度」，所以大约是前向的两倍，合计 6。这是 MLP 的精确计数，对短上下文的 Transformer 也是好近似；超长上下文时注意力的平方项会额外冒出来。逐步训练时，这里的「数据点数」就是 batch size。
- **计时一定要 `cuda.synchronize()`，而且要多次取平均。** 漏掉同步会得到假的「超快」数字。MFU = 实际 FLOP/s ÷ 承诺 FLOP/s。0.5 算好，纯大 MatMul 或许能到 0.8，0.1 就该排查。承诺值已经是除过 2 的稠密峰值。
- **用算术强度判断瓶颈，不要只看「这个算子看起来复杂不复杂」。** H100 的加速器强度约 **295 FLOPs/byte**（带宽 3.35 TB/s）。ReLU 只有 0.25，GeLU 大约 5，点积大约 0.5，矩阵-向量大约 1，全都 memory-bound——所以孤立地看，GeLU 并不比 ReLU 更慢。\(n \times n\) MatMul 的强度大约是 \(n/3\)（\(n=1024\) 时是 **341**），这才跨过 295，变成 compute-bound。矩阵越大越好；推理时一次一个 token，退化成矩阵-向量，会重新掉回 memory-bound。Roofline 把这件事画成「左边走带宽斜线、右边被峰值封顶」；MFU 在理想模型下就是 \(\min(1, \text{算术强度}/\text{加速器强度})\)。
- **一步训练的内存要分四块：参数、激活、梯度、优化器状态。** 混合精度下前三块常用 bf16（2 字节），优化器状态常用 fp32。AdaGrad 每参数 4 字节，Adam 8 字节，优化器状态往往占掉很大一块容量，但通常不是速度瓶颈。激活随 batch 和层数涨，才既影响装得下又影响搬得动。
- **减内存是为了换更大的 batch（以及塞进更大的模型）。** 梯度累积用 micro-batch 把激活降下来，同时保持有效大 batch；激活检查点用重算换存储，一个 block 只检查点输出大约能省一半，更深度的网络可以用每隔 \(\sqrt{L}\) 层设一个检查点作为甜点。这都是用计算或步数结构，去换 HBM 里的空间。

---

## 17. 重点回顾

Percy 用讲义开头的 Summary 收尾，并预告下一周由 **Tatsu 讲架构**。

![本讲小结：张量、einops、6ND、roofline、减内存换大 batch](../slides/02/02-01-16-42.webp)

*`[1:16:42]` 屏幕 Summary（当时点到算术强度那一条）：Everything is operations on tensors（parameters, gradients, activations, optimizer states, data）；einops 是思考张量运算更好的方式；6 (# data points) (# parameters) FLOPs per training step；Arithmetic intensity / roofline analysis 用来判断 compute-bound 还是 memory-bound；Matrix multiplications are compute-bound, elementwise operations are memory-bound；Gradient accumulation、activation checkpointing 用来减内存，从而使用更大的 batch。口播补了一句：若「每一步训练」，这里的 data points 应理解为 batch size。*

对应到笔记里的线索：

1. **资源核算先于效率优化。** 70B / 15T / 1024 张 H100 大约 144 天；8 张 H100 + AdamW 粗算约 53B 参数（激活另计）。
2. **一切都是张量**，精度从 fp32、fp16、bf16 走到混合精度、fp8、nvfp4；bf16 是训练甜区，优化器状态常留 fp32。
3. **einops（einsum / reduce / rearrange）** 用命名维度替代下标和转置。
4. **FLOPs ≠ FLOP/s**；H100 宣传峰值要除以 2。一步训练约 \(6ND\)（前向 2、反向 4）。
5. **MFU** 是实际吞吐除以承诺峰值；0.5 算好。是否吃得满，看算术强度是否越过硬件的加速器强度（H100 约 295）。大 MatMul 是 compute-bound，几乎其他常见运算都是 memory-bound。
6. **梯度累积和激活检查点** 减的是内存，为的是更大的 batch 和更深 / 更大的模型。

---
