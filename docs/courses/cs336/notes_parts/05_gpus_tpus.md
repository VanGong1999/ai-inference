# 第 5 讲：GPUs, TPUs（把 CUDA 和 GPU 从「魔法」变成可推理的硬件模型）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和论文图表已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/05/` 下，正文用相对路径 `../slides/05/文件名.jpg`。本讲是讲台加投影录屏，抽帧里有大量讲者人像（unique 帧 818 张里只有约 130 张高白底），正文只嵌入干净的幻灯片。个别关键页（TPU 对照表、memory wall 图）是按口播时间从成片补抽的干净幻灯片。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 5: GPUs, TPUs**（屏幕标题更短，写的是 **GPUS**） |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto**（屏幕署名 **Tatsu H**） |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 18 分 39 秒**（Invidious `lengthSeconds=4719`） |
| 上课日期 | 按课站周一 / 周三节奏，约在第 3、4 讲之后的下一周；YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 20 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=izZba4UA7iY |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_05.pdf`。笔记只写视频里真正讲到或屏幕上出现的内容，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整字幕覆盖到结尾的掌声（约 `[1:18:30]`）。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 几处需要同时记下的不一致 / 口误：口播先说 A100 有 128 个 SM（对上的是 **GA100 全芯片** 图上的 128），随后把对照表说成「典型如 A100 大约 132 个 SM」，屏幕表格的列名其实是 **H100 # = 132**；wave quantization 那一页明确写 **An A100 has 108 SMs**。在线 softmax 的出处，屏幕 / 讲义写成 **Mikailov and Gimelshein 2018**（常见拼写是 Milakov），笔记保留屏幕写法。口播里的 “vt100” 是 **V100**，“FPA” 是 **FP8**，结构化稀疏例子里的 “MOV’s” 是 **MoE**。谈到整片 SRAM 加速器时口播说 “Grok, which was recently acquired by NVIDIA”，语境是 SRAM 芯片设计，对应业界常说的 **Groq**；屏幕上没有写出公司名，按口播记录并标出可能的名称混淆。

## 1. 进入系统部分：这张「古怪」的矩阵乘图，下课前要能看懂

前两讲还在讲神经网络和架构，从这一讲起进入课程的 **系统部分**：GPU、并行、推理。他的判断是：系统是整条栈里最「讲道理」的一块——每一步都可以推，推完就得到结果，和神经网络那种「魔法」感很不一样。但你第一次碰 GPU，它也会同时像魔法、又像一台很奇怪的设备。课堂上大约不到四分之一的人上过 GPU 编程课。

他开场就立下承诺：下课前，你要能看懂左边这张图——正方形矩阵乘的吞吐随维度变化，并不是「越大越快」一条光滑上升线，而是有各种奇怪的图案。右边则是本讲的「胜利圈」：**FlashAttention**。整讲分三部分：

1. GPU 到底是什么，和 CPU 在哲学上有何不同（硬件模型与编程模型）；
2. 大约 **六条** 让 GPU 跑得快的技巧；
3. 用这些零件把 FlashAttention 重新发明一遍，并理解它的每一块。

即便你不是系统方向的人，做架构或推理模型时也必须知道硬件会怎么执行。Percy 第一讲就说过：缩放的很大一块是把资源用满；不懂系统，就不可能有效地用资源。他自嘲「我不是系统的人」，并把材料归功于：**Horace He** 的博客与讲解、爱好者社区 **CUDA Mode**（有人当场纠正：已经改名 **GPU Mode**），以及 Google 那本原来讲 TPU、现在也覆盖 GPU 的书（JAX scaling book，课上多次引用 `jax-ml.github.io/scaling-book/gpus/`）。作业里会有类似该书练习的题目。

![本讲目标：看懂矩阵乘何时变慢，并理解怎样做出快算法（含 FlashAttention）](../slides/05/05-00-02-18.webp)

*`[0:02:18]` Outline and goals：Make CUDA and GPUs less magic。左图 Understand when GPUs get slow，来源 https://www.thonking.ai/p/what-shapes-do-matrix-multiplications，纵轴 TF/s，横轴大约 0–4096，手写标注了 Compute Intensity、Tiling、Wave Quantization。右图 Understand how to make fast algorithms：FlashAttention 的 SRAM / HBM 数据流，以及 Dao et al 的 Attention on GPT-2 时间条（PyTorch 把 Matmul / Dropout / Softmax / Mask / Matmul 拆开，FlashAttention 收成一条很短的 Fused Kernel）。*

## 2. 计算是货币：Dennard 缩放停了，并行还在继续

课程还没正式讲缩放律，但从第一讲和整个领域已经知道：手里的计算越多，语言模型越好。更快的硬件、更好的利用率、更多芯片、更好的并行，都可以单独推动进步。最近几年的游戏是「怎么把更多计算用到训练上」；大约过去一年，同样的问题也出现在推理上。

如果这是 1990 年代，人们会盯时钟频率：CPU 串行执行指令，把每条指令做得更快。晶体管变小、时钟变快，这套 **Dennard scaling** 在大约 1980–2000 年代相当好用，在 2000 年代触顶。晶体管数量仍在涨，但更小并不自动意味着更高时钟——有底层物理原因。于是不能再靠「串行地把频率拉上去」，必须 **横向并行**：同时有更多东西在执行指令。GPU 和后面要讲的并行，都属于这一范式。

他展示 Bill Dally（屏幕写成 **Bill dally**）的 HotChips 主题演讲图：早期 K20、M40 的 FLOP 以今天标准看还「有点可怜」；到 **P100、V100** 附近曲线起飞，出现他称为「超指数」的年复一年增长。页上的结论是：**Parallel scaling with GPUs has scaled > 1000x in 10 years. There is no LLM scaling without GPU scaling.** **V100 / 2017** 引入 tensor core；随后还有结构化稀疏、更低的数值格式，继续把 FLOP 往前推。（这一页的干净幻灯片在抽帧里被讲者人像盖过，数字以讲义 / 口播为准。）

## 3. GPU 不是「nvidia-smi 上的几行字」：吞吐机器，以及 SM 与内存层次

CPU 为 **低延迟的串行执行** 优化：复杂分支、复杂控制流，所以控制单元很大，ALU 不多，但单条指令从发到完成要非常短。GPU 为 **吞吐** 优化：单个任务可能要很久才做完，甚至会被换下去再换回来，但所有任务加总的吞吐很大。实现方式是芯片上塞进成百上千个轻量计算单元，一起并行。

![CPU 优化少量快线程与低延迟；GPU 优化海量线程与总吞吐](../slides/05/05-00-07-42.webp)

*`[0:07:42]` How is a GPU different from a CPU? 左：CPU 有大 Control / Cache / DRAM 和少量 ALU；GPU 是一大片绿色小核加 DRAM。右图对比 GPU – High Throughput Processor 与 CPU – Low Latency Processor。底部：Many tiny compute units (ALUs). Much less support for branching (control, cache) / CPUs optimize for latency … GPUs optimize for throughput。来源 NVIDIA CUDA refresher 博客。*

基本计算单元是 **SM（streaming multiprocessor）**，可以把它想成一颗「核」：里面有许多 **SP（streaming processor）** 并行执行线程，并连到特定的内存。SM 是离散的可编程计算单元，后面编程模型里会看到为什么。屏幕右侧是 **GA100 Full GPU with 128 SMs** 的全芯片图——这是口播第一次说「A100 有 128 个 SM」时对上的那张图。正式卖出的 A100 产品是 **108 个 SM**（见第 14 节）；不要和后面 H100 表上的 **132** 混用。

![GPU 执行单元：SM 里有许多 SP；GA100 全芯片画的是 128 个 SM](../slides/05/05-00-10-18.webp)

*`[0:10:18]` Anatomy of a GPU (execution units)。左是单个 SM（含 Tensor Core 等），右是 GA100 Full GPU with 128 SMs。*

现代 LLM 优化在很大程度上是由 **内存** 定义的，所以必须知道内存在哪、有多快。有寄存器（更小更快）、各级 cache，以及全局 / 高带宽内存。屏幕这张 **TABLE IV**（访存延迟，单位 CPI cycles）是关键，口播约数要拿它校正：

| Memory type | CPI (cycles) |
| --- | ---: |
| Global memory | **290** |
| L2 cache | **200** |
| L1 cache | **33** |
| Shared Memory (ld/st) | **(23/19)** |

口播把 L1 / shared 说成大约 **20 到 30** 个周期，把全局说成比 L1 **慢 10 倍**。屏幕上全局 290、L1 33，比值大约 **8.8 倍**；页脚写 SRAM（shared/cache）贵大约 **100 倍**，但比 DRAM（全局）大约快 **8 倍**。笔记以表格为准。H200 宣传的 **144 GB**，指的是全局内存，不是 shared / L1。

物理上：全局内存通常是计算单元旁边的内存芯片；L2 在片上，L1 在每个 SM 里，离计算更近，所以延迟低。有人会问：shared 这么好，为什么不整片都做成 shared？又贵（百倍量级）又更耗电。实践中的加速器必须尊重这套层次。他举的反例是整片堆大量 SRAM、对推理这类负载很有帮助的设计（口播说 “Grok … acquired by NVIDIA”，语境像 **Groq**）。Shared memory 和 L1 也不一样：L1 是自动的 cache，存最近访问的数据；**shared memory 是可编程的**，你自己决定放进取出。

![内存层次：L1/shared 在 SM 内，全局最慢；表上全局 290 周期、L1 33 周期](../slides/05/05-00-11-42.webp)

*`[0:11:42]` Anatomy of a GPU (memory)。右侧芯片标注 Nvidia GA100, 7nm TSMC，x8 GPC, x64 TPC, **128x SM**，8192 FP32，4096 FP64 “Units”，48MB L2，6144-Bit HBM2(e)，die 大约 836.66 mm² / 826 mm²。*

## 4. 执行模型：线程、块、warp；以及「出了 shared 就慢」

三个术语：

- **线程（thread）**：并行干活的轻量单元。GPU 是 **SIMT**：同一时刻执行的是 **同一条指令**、不同的输入。这既影响效率，也影响编程——可编程性和效率之间的折中。被问到「所有线程还是一个 warp 里的所有线程」时，他明确：**是一个 warp 里的所有线程**。调度器决定下一个执行哪个 warp。
- **块（block）**：一组线程，**保证跑在同一个 SM 上**，因而共享该 SM 的 shared memory。后面的 tiling 就是块在复用同一块快速内存。
- **Warp**：调度单位，**32 个连续编号的线程** 一起执行，降低调度开销。

内存模型里，设备代码可以读写：每线程的寄存器、每线程的 local memory、每块的 shared memory、每 grid 的全局内存，以及只读的 constant memory（他很少在实际编程里看到它）。主机（CPU）内存还可以和 GPU 来回搬，用来在 GPU 显存不够时卸载。最重要的一句话：**一离开 shared memory，就会变慢**。整讲的游戏就是：把块组织好，减少全局内存读。

![GPU 内存模型：块内共享 shared，跨块必须走慢的全局内存](../slides/05/05-00-15-50.webp)

*`[0:15:50]` Memory model of a GPU。左列 Device code / Host code 的权限；右图 Grid 里两个 block，各自有 Shared Memory 和 Registers，下面是 Global Memory 与 Constant Memory。底部加粗：Information that goes across blocks need to be read/written to global memory (slow)。*

## 5. TPU：同一套核心结构，以及「tensor core」这个词的陷阱

大部分课讲 GPU，因为多数人写模型会落在 GPU 上；但 TPU 值得讲，既因为它在变流行，也因为它是加速器的「另一次演化」，可以看出什么是汇合的、什么不是。要做节能的机器学习加速器，最后会走到很像的地方：轻量控制、很大很快的矩阵乘单元、快的本地内存、慢的 HBM。区别主要在各部件的尺寸和灵活度；他今天不展开的更大差别是 **加速器之间的组网**（留给并行课）。芯片本身「活着就是为了乘矩阵」。

TPU 的抽象：Scalar Unit 像 CPU 那样把指令派给 VPU 和 MXU；VPU 做逐元素运算并把数据装进 MXU；MXU 做矩阵乘，是芯片 FLOP/s 的主力；旁边是 Smem、Vector Memory，再连到 HBM（存权重、激活、优化器状态、新 batch 等）。页上还写：TPU **没有 warp，只有 block**，在 matmul 与非 matmul 之间有不同折中。

![TPU Tensor Core 的抽象布局：Scalar / VPU / MXU + 快本地内存 + HBM](../slides/05/05-00-17-25.webp)

*`[0:17:25]` Side thread – What about TPUs? 右侧：A GPU has more SMs / TPUs has fewer TCs (but similar matmul perf)。Core structure – lightweight control, fast (big) matmul unit, fast memory。*

JAX 书把 GPU 概念一一映射到 TPU。 grok 这一层时最容易晕的是名字：

- **GPU 的 tensor core** = 矩阵乘电路，对应 TPU 的 **MXU**，底层都是 systolic array。
- **TPU 的 tensor core** = 像 SM 那样的处理器（一颗「cell」）。必须靠上下文消歧。

对照表的数字以屏幕为准，而且表头写的是 **H100** 和 **TPU v5p**，不是口播随口说的「典型如 A100」：

| | GPU | TPU | **H100 #** | **TPU v5p #** |
| --- | --- | --- | ---: | ---: |
| 处理器 | SM | Tensor Core | **132** | **2** |
| 调度 / 向量槽 | Warp Scheduler | VPU slots | **528** | **8** |
| 片上缓存 | SMEM (L1 cache) | VMEM | **32MB** | **128MB** |
| 寄存器 | Registers | Vector Registers (VRegs) | **32MB** | **256kB** |
| 矩阵乘单元 | Tensor Core | MXU | **528** | **8** |

映射还有：Warp Scheduler ↔ VPU（SIMD 向量运算），CUDA Core ↔ VPU ALU，HBM (aka GMEM) ↔ HBM。TPU 用更少、更大的矩阵乘单元，GPU 用更多、更小的单元，所以 GPU 更灵活。他举过自己一篇论文里 batch size 扫描只低到 **64** 就停：那个 tensor core（这里的语境是 TPU 侧）不接受小于 64 维的输入，必须是大矩阵乘。两边都依赖快/慢内存层次和矩阵乘单元，所以今天讲的核心概念可以迁移——这是成本约束下的汇合演化。

![屏幕对照表是 H100 132 个 SM / 528 个 tensor core，对 TPU v5p 的 2 个 Tensor Core / 8 个 MXU](../slides/05/05-00-21-00.webp)

*`[0:21:00]` 同一标题下的第二页，来源 https://jax-ml.github.io/scaling-book/gpus/。口播把 132 说成 A100，屏幕列名是 H100 #。与后文 A100 产品的 108 个 SM、GA100 全芯片的 128 个 SM 是三套不同的数。*

GPU 成功的原因，他还补了几条：只要内存带宽跟得上，加 SM 就能加吞吐；SIMT 让编程（相对手写更底层的东西）更像「同一套指令跑在所有输入上」（口播里接近 “TTX” 的音，多半是 **PTX**）；线程很轻，调度器可以随时停下一个 warp、换上另一个，有人卡住时吞吐仍能保住。

## 6. 矩阵乘成为特权运算，以及「计算涨得比内存快」

Tensor core 出现之前，已经有人用商品图形硬件做科学计算：给 shader 编程来做矩阵乘，不同渲染设置速度不同。从 **V100** 起，NVIDIA 放入专门的矩阵乘电路，矩阵乘就变成机器学习里被优待的运算。可并行但不是矩阵乘的操作，和矩阵乘的吞吐出现巨大鸿沟。屏幕写：**Matmuls are >10x faster than other floating point ops!** 图上从 K80 / M80 / P100 几乎还叠在一起，到 **V100** 橙色 matmul 线明显拉离蓝色 non-matmul，并延续到 A100、H100。所以「能跟着计算一起缩放的近未来架构，里面会有矩阵乘」。被问「V100 之前有没有矩阵乘单元」时，他确认：没有专门的 tensor core；仍可用大量 SM / ALU 拿到不错吞吐，但专用电路改变了游戏。

![从 V100 起，matmul 吞吐明显高于其它浮点运算，差距超过 10 倍](../slides/05/05-00-25-30.webp)

*`[0:25:30]` New matmul hardware means matmuls are fast and special。图题 Matmul vs. non-matmul FLOPS across GPUs，横轴 K80–H100，纵轴 TFLOP/S 对数。Tensor cores (introduced in V, T series) are specialized matrix multiplication circuits。*

最后一张硬件图是 memory wall：不同部件的缩放速度差得很远。屏幕标注（20 年累计 / 每两年倍率）：

- **HW FLOPs：60000× / 20 yrs（3.0×/2yrs）**（灰线，到 H100、TPUv4）
- **DRAM BW：100× / 20 yrs（1.6×/2yrs）**（绿线，HBM / HBM2 / HBM2E）
- **Interconnect BW：30× / 20 yrs（1.4×/2yrs）**（紫线，PCIe 与 NVLink）

早期 GPU 编程不太用想内存，因为计算并没有比搬数据快那么多；越往右，计算与内存的缺口越大。这就是为什么今天大量优化是内存优化，而且会越来越难把硬件吃满。被问到「缺口继续扩大，未来芯片会不会改布局 / 预算」时，他提到推理侧已经更激进：去年开始流行的 **prefill–decode 分离**（prefill 偏重矩阵乘，decode 更吃内存带宽，分到不同芯片）；还有中文开源模型 **Step**（口播 “step 1-3”）尝试把不同层拆开，注意力走一种加速器，MLP 走另一种。推理比训练更内存受限，任何能把珍贵的快速内存用好的技巧都会变得很值钱。

![计算 20 年涨约 60000 倍，DRAM 带宽约 100 倍，互连约 30 倍](../slides/05/05-00-26-10.webp)

*`[0:26:10]` Compute scaling is faster than memory scaling。来源 RiseLab *AI and Memory Wall*。底部：FLOPs scale faster than memory – it’s hard to keep our compute units fed with data!*

这一段的心智模型，他收成三句：GPU 极度并行、同一套指令铺开；计算（尤其矩阵乘）涨得极快，比内存更快，所以内存极重要；必须尊重内存层次，尽量把工作放进 shared 而不是全局内存。关于「一块里有多少 warp」，他说想不起来、而且可能随硬件而变。TPU 的「相当于 L2」可以比 GPU L2 更快，是他们的一个卖点。

## 7. 第二部分：Roofline，以及六条让 GPU 变快的技巧

动机仍是开场那张方阵乘吞吐图：总体向右上升（更大的矩阵、更多工作、硬件更好吃满），但有各种奇怪花纹。目标是站在曲线顶部而不是底部。

这和 Percy 讲过的 **roofline** 是一类东西：先有一段对角线（**内存受限**——再给更多计算也不涨吞吐），过了足够的「每次搬数据能做多少计算」（operational intensity），就进入平坦的 **计算受限** 区，矩阵乘单元已经饱和。要让代码高效，就要让自己落在平坦段，也就是提高运算强度、避免落在对角线里。

![Roofline：左边内存受限是斜线，右边计算受限是平顶；关键是别做内存瓶颈](../slides/05/05-00-31-12.webp)

*`[0:31:12]` What makes ML workloads fast? The roofline model。纵轴 Throughput (gflops)，横轴 Operational Intensity (flops/byte)。斜线包括 GPU registers / shared memory / main memory 和 CPU main memory，平顶是 GPU / CPU ALU throughput。菱形是 dense matmul，圆点是 sparse matmul。Key to this section: how do we avoid being memory bound?*

六条技巧（第一条味道不同，其余都在减少数据搬运）：

![六条技巧：控制发散、低精度、融合、重计算、合并访存、tiling](../slides/05/05-00-32-38.webp)

*`[0:32:38]` How do we make GPUs go fast? 1. Control divergence (not a memory bottleneck..) 2. Low precision computation 3. Operator fusion 4. Recomputation 5. Coalescing memory 6. Tiling。后面个别幻灯片把自己编成 “Trick 2 / Trick 5”，与这张总表的编号不完全一致，以这张总表为准。*

## 8. 技巧 1：控制发散（不是内存问题）

SIMT 下，warp 里每条线程执行同一条指令。CPU 上 `if` 只会走一个分支；GPU 上 **两个分支都会被执行**，不在该分支上的线程被 mask 掉、空转。于是一段条件看起来像：一部分线程走下分支、上分支等待，然后反过来。这叫 **control divergence**。编程因此更简单，代价是出现「GPU 在干坐」的空洞。所以 GPU 代码里的 ReLU 常常用乘零 / mask，而不是 `if` 去更新一半元素——一次乘法可以一起做完，`if` 可能相当于多等一次操作。页上写得很清楚：**every thread in a warp is executing the same instruction**。

![控制发散：warp 内 if/else 两边都要走，不在分支上的线程空转](../slides/05/05-00-34-22.webp)

*`[0:34:22]` Control divergence (not a memory issue)。示例 `if (threadIdx.x < 4) { A; B; } else { X; Y; } Z;` 时间轴上 A/B 与 X/Y 错开，最后一起做 Z。Conditionals are fine, but lead to significant overhead from the execution model。*

## 9. 技巧 2：低精度——少搬比特，也改写算术强度

他认为这是 NVIDIA 硬件投入最多的方向之一。Bill Dally 那条超指数增长，相当一部分来自数值格式：FP32 → BF16 → Int8，比特少一半，要搬的数据就少一半，内存瓶颈被往外推一点。

用长度为 \(n\) 的逐元素 ReLU 把账算清楚。屏幕把「Intensity」写成 **bytes / FLOP**（他口头也说这是算术强度的倒数，真正的 arithmetic intensity 应该倒过来）：

- **Float 32**：1 次读、1 次写（若 \(x<0\)），每操作 4 字节；1 次比较 + 1 次 FLOP。**Intensity: 8 bytes / FLOP**。
- **Float 16**：每操作 2 字节。**Intensity: 4 bytes / FLOP**。

![ReLU 例子：FP32 是 8 bytes/FLOP，FP16 减半为 4 bytes/FLOP（屏幕把 intensity 写成字节/FLOP）](../slides/05/05-00-35-38.webp)

*`[0:35:38]` Low precision improves arithmetic intensity。请注意这里的 Intensity 是 bytes/FLOP，与第 2 讲 roofline 里的 FLOP/byte 互为倒数。*

现代 GPU 上的低精度矩阵乘更复杂：乘之前downcast，部分和用全精度累加，输出还可能发成 FP32。黑箱不在「把精度砍低」本身，而在 **哪一步必须用哪种格式**——matmul 的权重和激活也许可以低精度，softmax 或指数也许要 FP32，也许 BF16 就够。低精度训练能走到今天，靠的是好几年缓慢、经验性的工作，同时保住稳定性。

到了 **FP8**，不再有人人都用的单一规范：16 比特时大家多用 BF16，8 比特则要在 **E4M3**（4 位指数、3 位尾数）和 **E5M2** 之间取舍。更进一步的是 Blackwell 上的 **MXFP8**：不是整块矩阵一个 FP32 缩放因子，而是许多缩放因子，对应不同颜色的子块。原因是一块矩阵、一段序列的幅度可以差很多，4 位指数太容易上溢 / 下溢。屏幕要点：

- 元素用 **E4M3**（因为缩放因子多了，可以多给尾数）；
- 缩放因子本身是 **FP8（E8M0）**，全是 2 的幂，**每 32 个元素一个**；
- **转置不再平凡**：转置后缩放图案对不上，往往要重新量化。

实践中的「又疯又酷」的做法是：每个被量化的矩阵存 **两份**，一份原样、一份按转置后的 1/32 图案量化好，转置时直接拿现成的。另外，并不是所有层都进 MXFP8，只量化你认为安全的那些（又是试出来的）。好处是做这些矩阵乘时大约能省 **20% 到 30%**，甚至更多，但 **不是 2 倍**——量化 / 反量化本身开销不小。

![MXFP8 训练：不是所有权重都走 MXFP8，转置要单独再量化一份](../slides/05/05-00-42-55.webp)

*`[0:42:55]` MXFP8 training in practice。上图 Transformer block 里 BF16 与 MXFP8 交错；下图 Weight / Activation 从 BF16 量化到 MXFP8，FPROP / DGRAD / WGRAD 都出现 “transpose & quantize”，优化器更新走 FP32 master weights。来源 arXiv:2506.08027v2。Notice – not all weights in MXFP8, transposes also separately quantized。*

问答里的补充：首层、末层很难量化——末层是他有直觉的，因为它对损失是一阶的，量化容易既不稳又把损失抬高；首层他说没有现成直觉。缩放因子谈不上「训练」，实现相关：有的扫 min/max，有的用历史滑动统计，推理时可以拟合得更准，训练时通常没有梯度。量化主要值得做在矩阵乘上（吞吐收益大）；ReLU 后激活也能量化，但常常不划算。硬件有加速支持，但不是「只有 matmul 硬件才能用低精度」。关于后训练量化 vs 量化感知训练：常见是先训更大的模型再往下量化，SOTA 会把量化感知训练和后训练量化结合起来，工业界也还在做量化的「科学」。结构化稀疏 NVIDIA 做过不少，MoE 是一个成功的结构化稀疏例子；Chris Ré 等人做过很多结构化矩阵，他认为算力收益和表示损失目前大体打平，想法不坏，但经验上还没有真正铺开。

**MXFP4** 已经实现。屏幕说「你能表示的全部值」大约在 **−6 到 6**；每 **16** 个数一个缩放因子，缩放本身是 **E4M3**。已有论文用 FP4 训练，他没听说有人在真正的大模型、生产环境里成功用 FP4 训练，但认为下一代很可能会来。

## 10. 技巧 3：算子融合——少把半成品运回仓库

把 GPU 想成工厂：仓库是内存，计算是车间，传送带是带宽。计算扩容后，你会卡在传送带上；操作越多，来回运的次数越多。融合就是：建成一座大工厂，原料进一次、成品出一次，内存带宽只付两头。

简单例子：\(\sin^2 x+\cos^2 x\)。朴素 PyTorch 计算图是 sin、cos、两边平方、再相加，**会启动 5 个 CUDA kernel**，每次都读/写全局内存。融合后在 SM 里做完整件，只在开头读、结束时写回，一次 kernel 搞定。这类容易「压扁」的图，**torch.compile** 或 JAX 的编译器可以自动融合成单次 CUDA 调用。更高级的融合有时要手写，简单的可以交给编译器。

![融合的工厂比喻：计算在扩，内存传送带没扩](../slides/05/05-00-44-38.webp)

*`[0:44:38]` 这页标题写成 Trick 2: Operator fusion（与第 7 节总表的编号不一致）。来源 https://horace.io/brrr_intro.html。底部：Compute scales up, memory doesn’t。*

![sin²x+cos²x 朴素会打出 5 个 CUDA kernel](../slides/05/05-00-48-40.webp)

*`[0:48:40]` Example – sines and cosines。Computing sin²x + cos²x naively launches 5 CUDA kernels (back and forth)。*

## 11. 技巧 4：丢掉激活、再算一遍

回到反向传播（他引用 Percy 的 CS221）：前向把激活存下来（黄），反向用它们算 Jacobian（绿）。从系统看，存储和取回激活很贵。把三个 sigmoid 串起来：前向读 \(x\)、写 S2 / S1 / out，反向再对称地读和写，一共 **8 次** 内存读写，算术强度很低。

如果计算很便宜、内存很贵，可以扔掉中间激活：前向只读 \(x\)、只把输出写出去；反向拿到 \(\mathrm{d}out\) 后，现场再前向一遍，在需要的地方重算激活。屏幕上新的前向是 **1 次读 + 1 次写**，新的反向是 **2 次读 + 1 次写**，总共 5 次，也就是 **5/8** 的访存，多花一点计算、少付内存。这就是 activation checkpointing / recomputation 的系统动机。

![三个 sigmoid：扔掉激活再算，访存从 8 次降到 5 次（5/8）](../slides/05/05-00-51-38.webp)

*`[0:51:38]` Throw away the activations, re-compute them! Throwing away computation can actually be optimal, w/ 5/8th the memory accesses! 来源 PyTorch dev-discuss 上 min-cut optimal recomputation 的讨论。*

## 12. 技巧 5：合并访存——DRAM 是按 burst 送的

全局内存是 DRAM，按 **burst** 读：访问一个地址时，同一段里的许多字节几乎「白送」。硬件上有点像选中一行 / 一列后，同行其它单元读出便宜得多（有同学问为什么图是 T 字形，他解释放大器按列选、选中后再读多个元素相对便宜，并澄清「不是整个 T 都免费」）。实践中一个 burst 可能是 **128 字节** 或更大（过渡页上写过至少 40 位地址空间、burst 128 字节以上；那一页有叠影，细节以这张干净的合并页和口播为准）。

如果一个 warp 里所有线程的访问都落在 **同一个 burst** 里，这次访问就是 **coalesced（合并的）**，只需一次 DRAM 请求。这就是为什么连续、按主要存储轴排列的读会快很多。

![合并访存：warp 内所有线程落在同一 burst 里，只产生一次 DRAM 请求](../slides/05/05-00-55-05.webp)

*`[0:55:05]` Memory coalescing。Reminder: a warp is a set of 32 consecutively numbered threads that execute together in a block。*

应用到矩阵：row-major 下，沿「非主轴」走的线程不会合并。口播用 4×4 的直观例子：按列去读 row-major 矩阵时，第一次就会打到四个不同的 burst，几乎把整块都扫一遍，却只想要一列；若换成与存储顺序一致的方向，一次 burst 就能喂饱所有线程。所以行优先 / 列优先不是 trivia，它决定你能不能吃到 DRAM 的「买一送一」。

## 13. 技巧 6（最重要的一个）：Tiling

Tiling 是对内存层次用得最狠的想法：把工作切成块，把块装进 shared memory，然后在这块上把能做的都做完，再写回。朴素 \(N\times N\) 矩阵乘里，每个输入元素要从全局内存读 **\(N\) 次**。有了边长为 \(T\) 的 tile，每个输入从全局读 **\(N/T\) 次**，再在 tile 内读 \(T\) 次——全局访存降为 \(1/T\)。极端情况 \(T=N\)，全局只读一次，其余全在 shared 里完成。

![Tiling：把矩阵切成块，避免重复、且往往不合并的全局读写](../slides/05/05-00-59-18.webp)

*`[0:59:18]` Trick 5 (the big one): tiling（总表里它是第 6 条）。Note that memory access is not coalesced, and repeated (M0,0 and N1,0)。左边是 M、N 与输出 P 的块；右边 Access order 表里同一 \(M_{0,0}\)、\(N_{1,0}\) 被多次读到。*

为什么不把整个矩阵放进 shared？因为放不下。若你在造「全是 SRAM」的加速器，就可以整块放下，但又贵又耗电。有同学问这是不是也发生在多卡之间：他同意，数据并行、张量并行在某种意义上都像在更大尺度上做 tiling。普通 `torch.mm` 已经在内核里做了 tiling；只有更奇特的算子才需要自己想「如何局部复用读」。但即便 PyTorch 也不完美。

复杂性立刻出现。tile 为 128×128、矩阵是 256×256 时，正好四块，日子很好过；维度加 1 变成 257，就会多出几乎空的瘦条 tile，利用率崩掉。影响最优 tile 的因素：合并访存、shared 有多大、矩阵维度是否整除。`torch.compile` 的 **max-autotune** 会花大约 **15 分钟** 试许多 tile 大小，往往有不可忽视的收益。对齐也会搞鬼：burst 宽度正好等于 tile 时，四次读就能拿走整块；矩阵尺寸平移 1，同一 tile 可能要跨两个 burst，读数翻倍。这时要用 **padding** 让 burst 边界和 tile 边界对齐。

![256 整除 128 时四块刚好；257 会多出几乎空的 tile](../slides/05/05-01-01-00.webp)

*`[1:01:00]` Complexities with tiling。图注 Figure 6：128×128 thread block tiles。(a) Best case，256 可整除；(b) Worse case，tile quantization 会启动六个 thread block，其中两个几乎在浪费。Factors：Coalesced memory access / Shared memory size / Divisibility of the matrix dim。*

他最喜欢的「古怪」例子：Andrej Karpathy 在 nanoGPT speedrun 里把词表从 **50,257** 补到 **50,304**，得到大约 **25%** 的加速。垫一下看起来很蠢，但一旦想到对齐和合并，就说得通。一般不用自己挑 tile 大小（那是写 kernel 的人的事），但要让 **矩阵尺寸能被 tile 整除**，通常站在 2 的幂上，最好还能被 **32** 整除。

## 14. 解开开场那张「矩阵之谜」：强度、对齐、wave quantization

现在零件齐了，可以回头看那张吞吐图。向右上升的对角线，是运算强度 / roofline：每次读要有足够的计算才能喂饱计算单元。把点按「维度能被谁整除」上色之后，对齐的效果非常清楚：只能被 2、8 整除的点吞吐差；到 **16 和 32** 就几乎不再吃亏——不是因为 2 的幂有魔力，而是它们已经够大，能填满 burst 窗口，让整块 tile 合并着读进去。16 和 32 表现接近。被问「再上到 64 有没有用」时，他说在这件事上只要能整除 burst 大小就够了，是整除性质；其它现象里更大的因子可能另有好处，这里没有。

![按能否被 K 整除上色：K=16/32 明显好于 K=2；错位布局会读成两块坏 tile](../slides/05/05-01-07-38.webp)

*`[1:07:38]` Part 1: tiling。左图 FLOPs achieved for square matmuls，color coded by whether a shape is divisible by K（图例 K=2 / 8 / 16 / 32 / 128）。右图 Aligned Layout「One Nice Tile」vs Unaligned Layout「Two Bad Tiles」。Tiling has a major impact through alignment。开场和这一节复用的总图是 `[1:06:38]` 的 Matrix mystery（标注了 Compute Intensity、Tiling、Wave Quantization）。*

剩下的周期性「掉崖」叫 **wave quantization**，发生在 **1792 到 1793**。假设 tile 是 **256×128**：

\[
\frac{1792}{256}\times\frac{1792}{128}=7\times 14=98
\]

个 tile；加到 1793 变成 **8×15=120** 个 tile。98 到 120 本身还不足以解释那么大的掉速。关键句在屏幕上：

**An A100 has 108 SMs, so it cannot execute all 120。**

98 个 tile 装得进 108 个 SM；120 装不进，先跑 108 个，剩下 12 个还要再来一轮，大部分 SM 在第二轮闲着。加 1 维，等于多等了整整一个「波」。有人问「为什么是 108」：就是这颗产品的 SM 数，「得去问 Jensen」。注意：这里用的是 **A100 产品的 108**，不要回头去改 GA100 全芯片的 128，也不要和 H100 表上的 132 对打。

![Wave quantization：1792 是 98 个 tile，1793 是 120 个；A100 的 108 个 SM 装不下 120](../slides/05/05-01-09-18.webp)

*`[1:09:18]` Part 2: wave quantization。公式与 “An A100 has 108 SMs, so it cannot execute all 120” 都以屏幕为准。*

第二部分收束：故事几乎全是内存。减少访存——合并读、融合算子；必须读的，就搬进 shared 反复用（tiling）；还可以拿别的资源换内存——量化和重计算。把 DRAM 全部换成 SRAM 很贵：SRAM 要做在计算旁边（信号传不远），而且要一直通电才能保持数据，能耗和 TCO 都不划算，只应出现在真正需要的地方。关于 wafer-scale（Cerebras），他自认不如在场更熟的人，只转述编译会碰到波干涉一类「可怕」的效应，比今天这套复杂得多。

## 15. 胜利圈：用已有零件理解 FlashAttention

FlashAttention 是这些年来注意力能力的一次大改进，而且 **全是系统**：从朴素 PyTorch 注意力变成一个非常聪明的融合 kernel，延迟大幅下降，也能因少搬 HBM 而支持更大的注意力（两讲前已经展示过）。论文自己说做了两件事：**tiling** 和 **recomputation**，并且让内存访问对序列长度是「次二次」的。这些零件现在都认识了。

注意力是 **三次矩阵乘（K、Q、V）中间夹一次 softmax**。矩阵乘会 tiling——论文 Figure 1 本质上就是把 K、Q 切块，在 SRAM 里做完再写回，没有新魔术。真正的麻烦是中间那个 **全局 softmax**，把所有 tile 拴在一起，看起来没法分块。关键观察是 **在线 softmax**（屏幕写 **Mikailov and Gimelshein 2018**）：普通算法先减最大值再指数再归一；在线做法是边走边维护归一化的 softmax，每遇到更大的数就更新最大值，并做一次校正（望远镜求和）。不必看到其余 tile，也可以先算当前块，把部分结果留下，再继续。于是全局操作被拆开。

![注意力：三次矩阵乘，中间一次把所有位置拴在一起的 softmax](../slides/05/05-01-13-22.webp)

*`[1:13:22]` Recap of attention computation。图上 \(XQ\) 与 \(K^{\top}X^{\top}\) 得到 \(\mathbb{R}^{3\times n\times n}\) 的分数（标注 3 sets of all pairs of attention scores!），softmax 后再乘 \(XV\) 得到输出 \(\mathbb{R}^{n\times d}\)。*

把前向拼起来（Dao 2023）：按 tile 算内积 \(S\)；把指数运算融进去；用在线、望远镜求和按 tile 做 softmax。虚线框在 SRAM 里算，实线框在 HBM。先算 \(S^{(1)}=Q(K^{(1)})^{\top}\)、\(A^{(1)}=\exp(S^{(1)})\) 和 \(\ell^{(1)}=\sum\exp(S^{(1)})\)，再到下一块累加 \(\ell^{(2)}=\ell^{(1)}+\sum\exp(S^{(2)})\)，并对输出做分母校正；最后再按 tile 乘 \(V\)，末了做除法。全程尽量融合，少在 HBM 和计算之间来回。反向他不展开，但最后一块是：**不要保存那份 \(N^2\) 的注意力激活**，反向时按 tile 重算。tiling + 在线 softmax + 融合 + 重计算，就是 FlashAttention。

![FlashAttention 前向：tile 上算 S、融合 exp、在线累加 softmax，反向再按 tile 重算](../slides/05/05-01-15-32.webp)

*`[1:15:32]` Putting it all together – the forward pass of flash attention。From Dao 2023: Tile-wise computation of the inner products, (S)；Fusion of the exponential operator；Tile-wise computation of the softmax via the online, telescoping sum trick。(We won’t cover the backward pass – but they recompute tile-by-tile..)。图例：实线框 Stored in HBM，虚线框 Computed in SRAM。*

全讲收束：硬件在驱动规模，低层细节决定什么能缩放、什么不能——他不希望大家对「矩阵尺寸要是 32 的倍数」只会 cargo cult，而要一直问到硬件。当前计算的增长方式，强烈鼓励我们思考 **矩阵乘 + 数据搬运**。FlashAttention 这一类工作，以及任何硬件意识足够强的架构设计，都是未来系统性能的关键。

## 16. 工程经验

- **先建立对的硬件心智模型，再谈技巧。** GPU 是吞吐机器，不是低延迟 CPU。计算单元是 SM（里面是 SP / 线程），调度单位是 32 线程的 warp，块保证跑在同一 SM 上才能共享 shared memory。SIMT 意味着一个 warp 里指令必须相同，`if` 会让另一半空转，所以用 mask / 乘法比分支更友好。
- **数字不要串台。** 屏幕上至少有三套 SM 数：**GA100 全芯片 128**、**A100 产品 108**（wave quantization 那页写死了）、**H100 132**（对 TPU v5p 的表）。口播曾把 132 说成 A100，以屏幕列名为准。延迟也以表格为准：L1 **33** 周期、shared **23/19**、L2 **200**、全局 **290**（约 8–9 倍，不是随口的整 10 倍）。H200 的 144 GB 指全局内存。
- **「Tensor core」在 GPU 和 TPU 上不是同一个东西。** GPU 的 tensor core 是矩阵乘电路（≈ TPU MXU，都是 systolic array）；TPU 的 tensor core 更像 SM。H100 有 132 个 SM、528 个 tensor core；TPU v5p 是 2 个 Tensor Core、8 个 MXU、更少但更大的乘单元，灵活度更低（他遇到过最小维度 64 的硬限制）。概念可以迁移，组网差异留给并行课。
- **从 V100 起，矩阵乘是特权运算（屏幕写 >10× 快于其它浮点）。** 想跟着计算一起缩放的架构，里面对矩阵乘几乎是刚需。与此同时，20 年里 FLOP 大约 60000×，DRAM 带宽大约 100×，互连大约 30×——缺口只会更大，优化越来越是在喂数据，推理侧已经出现 prefill–decode 分离、甚至按层拆到不同加速器。
- **Roofline 的目标是离开斜线、站上平顶。** 手段几乎都是少搬或重复利用数据：低精度（注意本讲把 intensity 写成 bytes/FLOP：ReLU 在 FP32 是 **8**、FP16 是 **4**）、融合（\(\sin^2+\cos^2\) 朴素 5 个 kernel）、重计算（三个 sigmoid 的访从 8 降到 5，即 5/8）、合并 burst、tiling（全局读从 \(N\) 降到 \(N/T\)）。控制发散是唯一不太属于内存故事的一条。
- **低精度越往下越「怪」。** 难的是哪些算子降、哪些保持。MXFP8 每 32 个元素一个 E8M0 缩放，转置要另存一份量化结果，不是所有层都进 MXFP8，matmul 上大约 20%–30% 而不是 2×。MXFP4 的可表示值大约 −6 到 6，每 16 个一个 E4M3 缩放；大模型生产训练他认为还没真正铺开，但可能很快到来。末层难量化，因为他是损失的一阶项。
- **Tile 大小和矩阵形状不是迷信，是对齐和 wave。** 要能被 tile / burst 整除，通常 2 的幂、最好还被 32 整除。Karpathy 把词表从 50257 垫到 50304 换来约 25% 加速，就是对齐。1792→1793、tile 256×128，tile 数从 98 跳到 120，超过 A100 的 108 个 SM，多出来的 12 个 tile 让大部分芯片空等一轮——这就是 wave quantization。`max-autotune` 会花大约一刻钟帮你搜 tile。
- **FlashAttention 没有新的魔法，是零件的组合。** Tiling 解决 KQV 矩阵乘；在线 softmax（屏幕写作 Mikailov and Gimelshein 2018）把全局归约改成可按块做的望远镜和；融合减少往返；反向丢掉 \(N^2\) 激活、按 tile 重算。看懂这些，就不会只把 FlashAttention 当成一个更快的黑盒 kernel。

## 17. 重点回顾

- 本讲是系统部分的开始：目标是让 CUDA / GPU 不再像魔法，并能解释「方阵乘吞吐为何会乱跳」，最后用同样的零件理解 FlashAttention。
- Dennard 频率缩放已经结束，并行（GPU 与后续的多卡并行）是计算继续涨的方式；没有 GPU 缩放，就几乎没有近十年的 LLM 缩放（>1000× / 10 年）。
- GPU 为吞吐而设计：许多 SM，warp=32，块共享 shared memory；一离开 shared 就慢。L1/shared 大约 20–30 周期（表上 33 与 23/19），全局 290 周期。TPU 是同一核心结构的另一次演化，但「tensor core」一词在两边含义不同；H100 是 132/528，A100 产品是 108，GA100 全芯片图是 128。
- 六条技巧：控制发散、低精度、融合、重计算、合并访存、tiling。后五条都在对付内存墙（FLOP 涨得比带宽快得多）。矩阵乘从 V100 起是 >10× 的特权运算。
- 开场那张怪图：对角线是运算强度，条带是 tiling / 对齐（16/32 明显好于 2），周期性掉崖是 wave quantization（1792 的 98 个 tile 装进 108 个 SM，1793 的 120 个装不进）。
- FlashAttention = 对 KQV 做 tiling + 在线 softmax + 融合 + 反向重计算。硬件意识不是教条地「乘 32」，而是知道这些数字从哪来。
