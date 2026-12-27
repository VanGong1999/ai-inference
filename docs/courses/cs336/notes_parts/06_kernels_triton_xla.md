# 第 6 讲：Kernels, Triton, XLA（写 kernel、评测与单卡编程）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、可执行讲义、检查器数值和代码演示截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/06/` 下，正文用相对路径 `../slides/06/文件名.jpg`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 6: Kernels, Triton, XLA** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 26 分 41 秒**（Invidious `lengthSeconds=5201`） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 28 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=xnDHaNUvHBg |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 可执行讲义 `lecture_06.py`。播放列表标题里有 **XLA**，但本讲课堂上实际讲的是 CUDA / Triton / PTX 与 `torch.compile`，结尾提到 ThunderKittens、CuTe 等替代，**没有展开 XLA**。笔记只写视频里真正讲到或屏幕上出现的内容。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整 VTT 已保存，覆盖到视频结尾 `[1:26:34]`「See you next time.」。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 时间戳格式为 `[时:分:秒]`。画面主要是可执行讲义的全屏录屏。
- 本讲检查器数值来自课堂上当场跑出的结果（例如 GeLU 计时、matmul 随维度的时间），换一台 GPU 或换一次运行都会变；笔记保留屏幕上的那一组。
- 仓库里当前的 `lecture_06.py` 硬件表，对 **B200 的 L1 / L2 带宽** 已更新为约 **40 TB/s** 和 **17 TB/s**；课堂上投影的是 **~19 TB/s** 和 **~9 TB/s**。下面表格以课堂屏幕为准，并注明仓库差异。

## 如何使用这份笔记

- 第 5 讲（Tatsu）给了 GPU / TPU 的硬件模型和六条优化套路。本讲是它的代码续篇：先把硬件数字钉死，再讲评测方法，最后用手写 Triton kernel 把 element-wise、行归约和 matmul+ReLU 走一遍。作业里要用 Nsight，并最终实现 FlashAttention。
- 文末有单独的「工程经验」节。

## 目录

- [1. 开场：从硬件模型走到写代码](#1-开场从硬件模型走到写代码)
- [2. 硬件回顾：A100 / H100 / B200 对照表](#2-硬件回顾a100--h100--b200-对照表)
- [3. 编程模型：线程、线程块与网格](#3-编程模型线程线程块与网格)
- [4. 模型与硬件的缝：warp、占用率、bank conflict、合并访问与 wave](#4-模型与硬件的缝warp占用率bank-conflict合并访问与-wave)
- [5. 成功配方：先评测，再改代码](#5-成功配方先评测再改代码)
- [6. 自制 benchmark：warmup、CUDA event 与同步](#6-自制-benchmarkwarmupcuda-event-与同步)
- [7. 矩阵乘法随维度怎么变](#7-矩阵乘法随维度怎么变)
- [8. Profiler：名字里藏着实现](#8-profiler名字里藏着实现)
- [9. 三个 GeLU：naive、内置与 torch.compile](#9-三个-gelunaive内置与-torchcompile)
- [10. CUDA 与 Triton：按线程写，还是按线程块写](#10-cuda-与-triton按线程写还是按线程块写)
- [11. 第一个 Triton kernel：GeLU](#11-第一个-triton-kernelgelu)
- [12. PTX：编译器真正发给线程的东西](#12-ptx编译器真正发给线程的东西)
- [13. Softmax：一行一块的归约](#13-softmax一行一块的归约)
- [14. 一行放不进一块：tile 与 row sum](#14-一行放不进一块tile-与-row-sum)
- [15. 压轴：matmul + ReLU 与 tiling](#15-压轴matmul--relu-与-tiling)
- [16. 收束：单卡编程到此，下一讲多卡](#16-收束单卡编程到此下一讲多卡)
- [17. 工程经验](#17-工程经验)
- [18. 重点回顾](#18-重点回顾)

## 1. 开场：从硬件模型走到写代码

Percy 说周一 Tatsu 已经把 GPU 性能和各种「怪癖」讲了一遍。本讲接着往下走：**更深入地看代码，写一些 Triton kernel，并做 benchmarking 和 profiling**。

他特别强调顺序：不是一上来就手写 kernel，而是先量出瓶颈，再改。评测方法论被放在 Triton 之前，就是这个原因。

## 2. 硬件回顾：A100 / H100 / B200 对照表

屏幕先给出一张简化图：一边是片外大内存，一边是 GPU 芯片本身。然后是三代 NVIDIA 加速器的对照表。口播把 SM 数概括成「大约 100，介于 100 到 200」，具体数字以屏幕为准：

![A100 / H100 / B200 硬件对照表，高亮 HBM 带宽一行](../slides/06/06-00-03-00.webp)

*课堂屏幕上的完整对照表。黄条停在 HBM bandwidth。`[0:03:00]`*

| 项目 | A100 | H100 | B200 |
| --- | --- | --- | --- |
| **# SMs** | **108** | **132** | **148** |
| Register size（每 SM） | 256 KB | 256 KB | 256 KB |
| L1 cache + shared memory（每 SM） | 192 KB | 256 KB | 256 KB |
| L2 cache size | 40 MB | 50 MB | **96–126 MB** |
| HBM size | 80 GB | 80 GB | **192 GB** |
| Register bandwidth | ~116 TB/s | ~401 TB/s | ~447 TB/s |
| L1 cache + shared memory bandwidth | ~19 TB/s | ~33 TB/s | 屏幕 **~19 TB/s**（当前仓库脚本写的是 ~40 TB/s） |
| L2 cache bandwidth | ~5–8 TB/s | ~12 TB/s | 屏幕 **~9 TB/s**（当前仓库脚本写的是 ~17 TB/s） |
| **HBM bandwidth** | **2 TB/s** | **3.35 TB/s** | **8 TB/s** |

几条必须钉住的读法：

- 第 5 讲已经区分过 **GA100 完整芯片 128 个 SM**、**A100 产品 108 个 SM**、**H100 132 个 SM**。本表与之一致，并补上 **B200 = 148 个 SM**。不要把这四个数字混用。
- 寄存器容量三代都是每 SM **256 KB**。口播说 B200「有 65,000 个寄存器，合计每 SM 256K」：屏幕后面占用率例子用的是硬件上限 **`max_registers = 65536`**。65536 × 4 字节 = 256 KB，对得上。
- L1 和 shared memory 是同一块物理内存：shared memory 可编程，L1 不能。它们在 SM 上，近、快、小；HBM 大、远、相对慢。口播提醒「8 TB/s 在大局里其实也不算慢」，但和寄存器的 ~447 TB/s 比仍然差一个数量级以上。
- 讲义注明：L1 / L2 带宽是粗估，网上来源并不一致。课堂上 B200 的 L1 / L2 带宽分别显示为 **~19** 和 **~9 TB/s**；若你打开现在的 `lecture_06.py`，这两格已被改成 **~40** 和 **~17 TB/s**。数字以课堂屏幕为准。
- 脚注：B200 还有给 tensor core 用的 **tensor memory（TMEM）**，位置在寄存器和 shared memory 之间，**对程序员不可见**。H100 / B200 还有 **thread block cluster**，用来做分布式 shared memory。本讲入门部分先不展开这两项。

记忆口诀：大而远的是 HBM（网格级），中等且可编程的是 shared memory（线程块级，绑在一颗 SM 上），最小最快的是寄存器（线程级）。

## 3. 编程模型：线程、线程块与网格

启动一个 kernel，就是启动一整张 **grid**：

- **Thread**：在一小块数据上执行同一段代码。
- **Thread block**，也称 **concurrent thread array（CTA）**：一组线程。
- **Grid**：thread block 的集合。

![线程、线程块、网格，以及「为什么需要 thread block」](../slides/06/06-00-04-48.webp)

*编程模型三条定义，黄条停在 element-wise（如 GeLU）时线程最自然。`[0:04:48]`*

如果只做 **element-wise** 运算（例如 GeLU），「网格里全是线程、每个线程处理一个元素」就够了，很像 `f(i) for i = 0, ..., N-1`。

一旦运算需要线程之间通信——**softmax、矩阵乘法**——这个视图就不够用。理论上你可以让每个线程自己去 HBM 读写，但 HBM 很慢。正确做法是用 **本 SM 上的 shared memory**。**Thread block 的意义，就是「一组会被调度到同一颗 SM、因而能共享同一块 shared memory 的线程」**。

因此：一个 thread block 被调度到一颗 SM 上；它从 HBM 读入一块数据，在块内用 shared memory 通信并完成计算，再写回 HBM。后面讲的 tiling，整盘棋都在这件事情上。

**在 Triton 里，你要原生按 thread block 思考**，而不是按单个线程思考。Percy 反复说：只关心正确性时，编程模型已经够用（写出块、写出块里做什么，很像写 Python）；真正难的是性能对硬件极度敏感。这正是本课要讲 GPU 和 kernel 的原因——为了把性能挤出来。

## 4. 模型与硬件的缝：warp、占用率、bank conflict、合并访问与 wave

编程模型是硬件的一层抽象。下面五条（口播「大概五个例子」）都落在「模型里看不见、但决定快慢」的那一层。

### 4.1 Warp 与控制发散

Thread block 里的线程还要再分组：**每 32 个线程构成一个 warp**。例如 64 个线程的 block 有 2 个 warp。

![Warp：32 线程 lockstep，控制发散必须串行，SM 可零开销切换 warp](../slides/06/06-00-11-15.webp)

*64 线程 = 2 个 warp。分支被画成先做完 A 再做 B。`[0:11:15]`*


同一 warp 里的所有线程必须在 SM 上 **lockstep 执行同一条指令**。如果出现分支（if A else B），warp 只能先做 A 再做 B，另一半空转，这就是 **control divergence**，通常要避免。

SM 上同时住着多个 warp，由 warp scheduler 切换。一个 warp 卡住在 HBM 读写（口播「可能要 100 个周期」）时，可以 **零开销** 切到另一个正在做 tensor core 运算的 warp。这是 GPU 用来藏延迟的核心机制，和 CPU 上下文切换完全不是一回事。

### 4.2 Warp occupancy 与 thread coarsening

硬件约束：每个线程最多用 **0–255** 个寄存器。SM 上寄存器总数固定，每线程用得越多，能同时住下的线程/warp 就越少，**occupancy** 就越低。

但占用率不是越大越好。如果每个线程做的活更重，少一些线程也可以更快。典型手法是 **thread coarsening**：本来一个线程处理一个元素，改成一个线程处理多个（口播举例「也许 8 个」），线程变「胖」，调度更轻松。后面看 PTX 时，编译器正好给 GeLU 线程做了「一线程处理 8 个元素」的 coarsening。

课堂用检查器算了一个具体例子（输入是 128 线程/块 × 每线程 160 个寄存器，硬件是每 SM 65536 个寄存器、最多 64 个并发 warp）：

![占用率检查器：20480、3 个 block、12 个 warp、occupancy = 0.1875](../slides/06/06-00-15-12.webp)

*检查器给出 occupancy = 0.1875。下方开始讲 shared memory 的 32 个 bank。`[0:15:12]`*

逐步对应屏幕：

- `num_registers_per_block = 128 * 160 = 20480`
- `num_blocks = 65536 // 20480 = 3`（被寄存器卡住，一颗 SM 同时只能住 3 个 block）
- `num_warps = 3 * 128 / 32 = 12`
- `occupancy = 12 / 64 = 0.1875`（口播说「18%」，屏幕是 **0.1875**）

这是「寄存器把计算并行度卡住」的例子。口播里的「大约 20,000」就是屏幕上的 **20480**。

### 4.3 Bank conflict（shared memory）

Shared memory 被分成 **32 个 bank，每个 4 字节宽**。每个时钟周期，每个 bank 最多被 **一条线程** 访问（访问完全相同的地址除外）。多条线程打到同一个 bank、又不是同一地址，访问就要串行化，这叫 **bank conflict**。

最坏例子：矩阵按行铺满 32 个 bank，32 条线程同时去读第一列，就会变成 **32-way bank conflict**，相当于所有人排队。做 element-wise 时你可以自由选择遍历顺序；做 matmul 时你必须同时碰 A 的行和 B 的列，冲突往往不可避免。工程上用 **swizzling** 重排 shared memory（例如 `row xor col`）来躲开。

### 4.4 Memory coalescing（HBM）

这是 HBM 上的约束，和 bank conflict 不是一回事。一个 warp 的 32 条线程访问 HBM 时，访问会被合并成 **128 字节** 的事务（cache line）。

最好情况叫 **full coalescing**：32 条线程正好打在同一条 cache line 上。屏幕公式是 **32 threads × 4 bytes = 128 bytes**。如果按列跨步去读，就会拉来大量用不到的数据。

### 4.5 Block occupancy 与 wave quantization

逻辑上你可以启动任意多个 thread block；物理上 SM 数是有限的。线程块按 **wave** 被调度到 SM 上。屏幕上的例子：

![B200：148 个 SM 启动 160 个 block，第二波只剩 12 个；编程模型小结](../slides/06/06-00-19-40.webp)

*wave 0 铺满，wave 1 是尾巴。黄条是小结：grid（HBM）→ thread block（shared memory）→ thread（registers）。`[0:19:40]`*

- **B200 有 148 个 SM**。若启动 **160** 个 thread block，第一波 148 个，第二波只剩 **12** 个。
- 最后一波填不满，部分 SM 空转，这就是 **wave quantization**，表现为低 **block occupancy**。
- 办法：让 thread block 的数量能整除 SM 数。学生提问「一个 block 能否和另一个共享一颗 SM」时，Percy 的回答是：若一个 block 已经把 SM 上的 tensor core 等资源用满，再塞一个未必更快；根本麻烦是块必须待在一起，不能把尾巴拆开摊到空闲 SM 上。更实际的是改 block 大小，避免这条尾巴。

### 4.6 这一节的小结

- 编程模型： **grid（HBM）→ thread block（shared memory）→ thread（registers）**。
- 真正决定快慢的，是 warp、bank conflict、memory coalescing、occupancy 这些硬件细节。
- 很多细节你事先并不精确知道（还要看调度器怎么做），所以必须靠 profiling。

## 5. 成功配方：先评测，再改代码

配方只有三步，但 Percy 把它提到「成功秘诀」的高度：

1. Benchmark and profile your code
2. Make changes
3. Benchmark and profile your code again

![成功配方三条，上方是上一节的编程模型小结](../slides/06/06-00-22-18.webp)

*讲义把这三步直接写在 `benchmarking_and_profiling()` 下面。`[0:22:18]`*


**先测量再写 kernel**。Benchmark 只给你端到端墙钟时间，看不出时间花在哪，但已经够用来比较实现、看性能随维度怎么缩放。Profiling 看时间花在哪，也帮你看「高层 API 底下到底启动了什么」。课上用 PyTorch 自带 profiler；作业里会用 **Nsight** 看更细的硬件计数器。

## 6. 自制 benchmark：warmup、CUDA event 与同步

可以用 `torch.utils.benchmark`，但本课「从零做语言模型」，他们手写了一个更透明的版本，专门暴露几个坑：

- **一定要 warmup**。第一次可能在做惰性编译，稳态才是你关心的时间（kernel 会被反复调用）。
- 多次测量再取平均（课上 `num_trials = 3`，`num_warmups = 1`）。较真的话应看分布或 P95，这里只用均值。
- **不要用 CPU 墙钟去给 GPU 计时**。正确做法是 `torch.cuda.Event(enable_timing=True)`：`start_event.record()`，跑计算，`end_event.record()`，然后 **`torch.cuda.synchronize()`** 等待 GPU 完成，再用 `start_event.elapsed_time(end_event)`。GPU 是异步的，不同步就会把启动开销或未完成的工作算错。
- `elapsed_time` 的单位是 **毫秒**。下面所有检查器时间都按毫秒读。

![benchmark：warmup、synchronize，再用 CUDA event 计时](../slides/06/06-00-24-35.webp)

*注释写着「Wait for CUDA threads to finish (important!)」。`[0:24:35]`*


辅助函数 `run_operation2(dim, operation)` 会预先分配两张 `dim × dim` 的随机矩阵，返回「只做运算」的闭包，避免把分配算进计时。

## 7. 矩阵乘法随维度怎么变

先对 `dim=1024` 的 `a @ b` 测一次，再扫 `[256, 512, 1024, 2048, 4096, 8192]`：

![matmul 随维度的检查器时间：小尺寸几乎平坦，之后接近立方](../slides/06/06-00-25-52.webp)

*单独一次 1024 的 `result = 0.6566`；循环里的字典见下表。黄条是讲义注释。`[0:25:52]`*

| dim | 屏幕时间（ms） |
| --- | --- |
| 256 | **0.6149** |
| 512 | **0.5928** |
| 1024 | **0.5909**（循环内；循环外单独一次是 **0.6566**，同一量级的运行方差） |
| 2048 | **0.7010** |
| 4096 | **2.5596** |
| 8192 | **17.6036** |

讲义注释：**维度较小时时间几乎是常数，然后才是立方缩放**。口播说「一直到差不多 2000 维都基本是常数」——屏幕上 2048 仍只有 0.7010 ms，和 256–1024 的 ~0.59–0.61 同量级；4096 跳到 2.5596，8192 再跳到 17.6036（约 6.9×，接近 8× 的立方比）。这和第 2、第 5 讲同一句话：这些 GPU 的形状是为相当大的 matmul 准备的，2×2 会非常亏。

## 8. Profiler：名字里藏着实现

`profile()` 同样先 warmup，再在 `torch.profiler.profile(activities=[ProfilerActivity.CUDA], ...)` 里跑一次并 `synchronize`，最后打印 `key_averages().table(...)`。

### 8.1 `add(dim=2048)`

你在 Python 里只写了 `a + b`，底下实际启动的是一个很长的名字：`vectorized_elementwise_kernel` + `CUDAFunctor_add`。屏幕上这次运行的汇总是 **Self CPU time total: 3.391 ms，Self CUDA time total: 4.960 µs**。加法本身极快，CUDA 时间只有微秒级，CPU 侧还能看到 `cudaLaunchKernel`、`cudaDeviceSynchronize` 等。

![add(dim=2048) 的 profiler：elementwise add kernel](../slides/06/06-00-28-22.webp)

*`a + b` 对应 `CUDAFunctor_add`。`[0:28:22]`*

### 8.2 `matmul(dim=2048)` 与 `matmul(dim=128)`

`a @ b` 也不是「一个永远相同的 matmul」。不同维度会调不同的 CUTLASS kernel：

![matmul(dim=2048)：CUTLASS sm100、tile 64×64×16](../slides/06/06-00-28-58.webp)

*长名字里已经写着实现细节。这次 CUDA 总时间 **329.345 µs**。`[0:28:58]`*

对 **2048**，屏幕上的 kernel 名是：

`cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_64x64x16_1x1x1_3_nnn_align1_bias_f32_relu`

对 **128**，同一家族，但 tile 变成 **32×32×16**，CUDA 总时间只剩 **4.544 µs**，CPU 总时间 **4.134 ms**（小矩阵时启动/同步开销相对更显眼）。

![matmul(dim=128)：同一 CUTLASS 家族，tile 改为 32×32×16](../slides/06/06-00-29-00.webp)

*Self CUDA time total: **4.544 µs**。下方开始写观察。`[0:29:00]`*


Percy 当场拆这个名字：

- **cutlass**：NVIDIA 的 CUDA 线性代数库。
- **sm100**：对应 **Blackwell（B200）** 架构，说明这是为这块 GPU 特化的 kernel。
- **f32**：float32。
- **64×64×16** 或 **32×32×16**：tile 形状，后面讲 tiling 时会再遇到。
- 名字里还有 `simt_sgemm` 和 `bias_f32_relu` 等字段：同一套 `@` 在不同形状、不同硬件上可能走完全不同的实现路径。

观察只有两条，但很重要：**(1) 你会看到真正被调用的 CUDA kernel 长名；(2) 不同张量尺寸会调用不同 kernel。**

## 9. 三个 GeLU：naive、内置与 torch.compile

GeLU 常用更「计算机友好」的 **tanh 近似**：

\[
0.5 \cdot x \cdot \bigl(1 + \tanh\bigl(\sqrt{2/\pi}\,(x + 0.044715\,x^3)\bigr)\bigr)
\]

三条「赛马」：

1. **Naive**：把公式直接写成一串 PyTorch 运算（非融合）。
2. **Builtin**：`torch.nn.functional.gelu`（带 tanh 近似的融合实现）。
3. **Compiled**：`torch.compile(naive_gelu)`，语义应与 naive 相同。

输入 `x = torch.tensor([1.])` 时，三个结果都是 **0.8412**。然后用 `run_operation1(dim=16384, ...)` 计时（一张 16384×16384 的随机矩阵上做 GeLU）：

![三个 GeLU 的检查器：0.8412；时间 3.7583 / 0.6670 / 0.9388](../slides/06/06-00-32-18.webp)

*口播先说 naive「大概 3」，随即改口「I guess this is 3.75」。屏幕是 **3.7583**。`[0:32:18]`*

| 实现 | 屏幕时间（ms，`dim=16384`） |
| --- | --- |
| naive | **3.7583** |
| builtin | **0.6670** |
| compiled | **0.9388** |

Builtin 和 compiled 都明显快于 naive；这一次 **builtin 比 compiled 还快**（0.6670 vs 0.9388）。有学生问「为什么 Triton kernel 更快」，Percy 当场纠正：这里 compiled 并不更快。他说去年做演示时两者更接近，「这些东西会变，而且非常依赖硬件」，本次演示里谁都没有被极致优化。

Profiler 解释了原因：

- **Naive**：计算图上的每个原语都变成一次独立 kernel（加法、乘法、`tanh`……）。每次启动都要从 HBM 读到 SM、算完写回 HBM，再交给下一核。这就是 **没有融合**。
- **Builtin**：一个现成的 GeLU CUDA kernel，一次读、一次写。它存在只是因为 GeLU 常用，有人用 CUDA 写好放进了标准库。
- **Compiled**：编译器看着 naive 的计算图，写了一个 **单一的 Triton kernel**，同样是一次 HBM 读、一次 HBM 写。屏幕上能看到这是 Triton 核。

这是第 5 讲「算子融合」的现场证据，也是进入 Triton 的自然跳板。

## 10. CUDA 与 Triton：按线程写，还是按线程块写

同一张「grid / CTA」图，两种写作层级：

- **CUDA**（NVIDIA）：你描述 **每个线程** 做什么。优点是细粒度、贴近硬件；代价是要自己管同步和 shared memory 等簿记。纯 element-wise 时 CUDA 甚至更直白。
- **Triton**（OpenAI）：你描述 **每个 thread block** 做什么。对入门和本课足够强；如果要压榨最新硬件的每一个新特性，灵活度可能不够，本讲先不管。概念框架是：**把数据 load 进 shared memory，算完，写回 global memory（HBM）**。

![CUDA 按线程写，Triton 按线程块写](../slides/06/06-00-38-48.webp)

*屏幕原文：CUDA「specify what each thread does」，Triton「specify what each thread block does」。`[0:38:48]`*


Triton 处在「PyTorch 里一张大矩阵直接 `@`」和「每个元素一条线程」之间。写 transformer 的人做它，是因为它特别适合这类计算。

## 11. 第一个 Triton kernel：GeLU

口播说「定义一个 8,000 维向量」；屏幕和代码是 **`torch.randn(8192)`**。在 Triton 里不再是函数式「返回一个张量」，而是显式分配输出、显式读写。

主机侧逻辑：

- 断言输入在 CUDA 上且连续。
- `y = torch.empty_like(x)`。
- `BLOCK_SIZE = 1024`（这块里的线程数），`num_blocks = triton.cdiv(num_elements, BLOCK_SIZE)`。8192 / 1024 = **8** 个 block（口播「8000 维、8 个块」对应的是这个 8192 的例子）。
- 启动：`triton_gelu_kernel[(num_blocks,)](x, y, num_elements, BLOCK_SIZE=BLOCK_SIZE)`。方括号里是 grid 形状。

![主机侧 triton_gelu：检查器显示 num_elements = 8192](../slides/06/06-00-41-12.webp)

*口播约成「8,000 维」，屏幕是 **8192**。示意图把向量切成 Block 0–3。`[0:41:12]`*


核函数本身（`@triton.jit`）是本讲最简单的模板：

![Triton GeLU kernel：program_id、offsets、mask、tl.load](../slides/06/06-00-42-32.webp)

*指针、`pid`、`mask`，以及公式注释。`[0:42:32]`*

逐步对应：

1. `pid = tl.program_id(axis=0)` 告诉这块「我是谁」。
2. `start = pid * BLOCK_SIZE`，`offsets = start + tl.arange(0, BLOCK_SIZE)`。
3. **`mask = offsets < num_elements`**：最后一块可能不满。被 mask 掉的位置不读不写。
4. `x = tl.load(x_ptr + offsets, mask=mask)`：从 HBM 读入。
5. 用常量 **0.79788456**（即 \(\sqrt{2/\pi}\)）和 **0.044715** 做 tanh 近似。Triton 没有 `tl.tanh`，用 \(\tanh(a) = (e^{2a}-1)/(e^{2a}+1)\)。
6. `tl.store(y_ptr + offsets, y, mask=mask)`：写回 HBM。

![GeLU 核的计算：0.79788456 与手工 tanh](../slides/06/06-00-45-45.webp)

*屏幕写明 `tl.tanh` 不存在，用指数折叠。`[0:45:45]`*


所有 kernel 的骨架都差不多：**输入/输出指针 → 醒来得知自己的 index → 读 → 算 → 写回 HBM**。`tl.load` 在源码里看起来像「调用了 Triton 库」，Percy 说这其实是一个「谎言」——GPU 并不会在设备上跑这段 Python。编译器会把它变成 PTX。`x` 这个局部变量最后通常落在寄存器或 shared memory 里，由 Triton 决定，程序员在这个层级不必指定。

和 CUDA 的差别，在纯 element-wise 时看起来不大（CUDA 甚至更「一条线程一个元素」）；一旦超出 element-wise，按块思考的好处才会显现。Tensor core 怎么用？短答案是：**你在这层控制不了，硬件和编译器会想办法**；要看就去看生成的 PTX。

## 12. PTX：编译器真正发给线程的东西

Triton 编译到 **PTX（parallel thread execution）**，一种 GPU 汇编码。课上快速扫了生成文件，只要求抓住味道，不要求会手写。屏幕打开的文件头已经泄露不少信息：

![生成的 PTX 文件头：LLVM NVPTX、.target sm_100a、.reqntid 128](../slides/06/06-00-51-10.webp)

*注释写 Generated by LLVM NVPTX Back-End；`.version 8.8`，`.target sm_100a`，函数名 `triton_gelu_kernel`。`[0:51:10]`*

- **`.target sm_100a`**：又一次对上 Blackwell / B200（和第 8 节 CUTLASS 名字里的 `sm100` 一致）。
- **`.reqntid 128`**：这个核要求每个 block **128** 条线程。Triton 源码里 `BLOCK_SIZE = 1024` 是「一块处理 1024 个元素」；编译器做了 **一线程 8 个元素** 的 coarsening，1024 / 8 = **128**，两边对得上。
- 现在看到的是 **一条线程** 在做的事，thread block 这层已经被编译掉。
- `ld.global.*` / `st.global.*`：从 / 向 global memory（HBM）读写。
- `%ctaid.x` 是 block 下标，`%tid.x` 是 block 内的 thread 下标。同一份 PTX 给所有线程跑，靠这两个 ID 区分自己。
- `%f*` 是浮点寄存器，`%r*` 是整数寄存器。
- 可以看见 `mov`、乘法等具体指令，文件末尾是 global store。
- 口播的关键观察：编译器做了 **thread coarsening，一条线程同时处理 8 个元素**。因为这条 GeLU 线程太「瘦」，编译器把它加厚了。

PTX 仍不是全部：哪颗 SM、warp 怎么切，很多由硬件管，你在 PTX 里也看不见。有人会手写 PTX，如果你自觉比编译器强的话；NVIDIA 的编译器一般已经很成熟，较新、较不成熟的加速器上有时不得不下手写。一般不建议作为第一步。

有学生把 `tl.load` 理解成一次会阻塞的「陷阱」：当前 warp 等到数据时，调度器切去跑别的 warp，数据回来再切回来。Percy 确认这个图景是对的，并和第 4 节的零开销 warp 切换对上。

## 13. Softmax：一行一块的归约

预告三条难度递增的例子：GeLU（element-wise）→ softmax（行能装进一块时的归约）→ 行装不进一块 → matmul。做完这些，作业实现 FlashAttention 所需的零件就齐了。他们大致跟随 [Triton fused softmax tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)。

Softmax 对矩阵的每一行做指数和归一化，用在 attention 和输出概率上。讲义小例子：

```
[0 0 0]      =>   [1/3 1/3 1/3]
[1 1 -inf]        [1/2 1/2 0  ]
```

Naive 的 PyTorch 写法按步骤计数读写：

![naive softmax：每一步的读写，合计 5MN+M reads、3MN+2M writes](../slides/06/06-00-59-38.webp)

*注释写明理论上只需 MN 读、MN 写，潜在 4×。`[0:59:38]`*

| 步骤 | 读 | 写 |
| --- | --- | --- |
| 每行求 max | MN | M |
| 减去 max | MN + M | MN |
| 指数 | MN | MN |
| 求和得归一化常数 | MN | M |
| 相除 | MN | MN |
| **合计** | **5MN + M** | **3MN + 2M** |

若不 `torch.compile`，每一步都是独立 kernel，每步都打 HBM。原则上限是 MN 读、MN 写，注释写 **speedup of 4x**。

Triton 版把 **每一行做成一个 block**（行内要做 max / sum，行与行之间不必通信，而 **块之间没有 shared memory**）。主机侧：

- `block_size = triton.next_power_of_2(N)`（「为了好运」升到 2 的幂）；
- `num_blocks = M`；
- 还要传入 `x.stride(0)`、`y.stride(0)`，告诉核函数一行要跳多远。

核里：`row_idx = tl.program_id(0)`，按 stride 算指针，`tl.load(..., other=float("-inf"))`——被 mask 掉的位置填 **-inf**，在 softmax 里等价于贡献 0。随后的 max / 减 / exp / sum / 除和 naive 几乎一样，再按 mask 写回。

![triton_softmax_kernel：按行 load，mask 填 -inf，块内完成 max/exp/sum](../slides/06/06-01-03-45.webp)

*若整行能进一块，这段计算几乎就是把 naive PyTorch 原样搬进来。`[1:03:45]`*


若整行能装进一块，Triton 写起来几乎像普通 PyTorch。若要按 **列** 做 softmax，改 stride / 下标即可，不必换算法。列数大于 block 的情况下一节处理。

## 14. 一行放不进一块：tile 与 row sum

例子：一行 **4096** 列，block size 只有 **1024**，要拆成 **4** 个 tile。策略：

- 仍然是 **一个 block 负责一整行**（这一点没变）；
- 每个线程按 tile 循环，本地累加；
- 最后把各线程的累加器再做一次归约（shared memory 或 warp shuffle）。Triton 里 `tl.sum` 会处理这步，程序员不必手写同步。

![行装不进一块：4096 列、block size 1024，拆成 4 个 tile](../slides/06/06-01-05-58.webp)

*策略写在 `triton_row_sum_example()` 的导语里。`[1:05:58]`*


为了好懂，课上从 softmax 换成 **row sum**。示意图用 `N = 12`、`BLOCK_SIZE = 4`：一行被切成三截 `T1 T2 T3 T4 | T1 T2 T3 T4 | T1 T2 T3 T4`，四个线程各自抱着累加器扫过三个 tile，最后 `tl.sum(acc)` 得到标量。

![row_sum_kernel：按 tile 循环累加，最后 tl.sum](../slides/06/06-01-08-35.webp)

*注释里的 `N = 12, BLOCK_SIZE = 4` 就是示意图。`[1:08:35]`*

和 GeLU 的关键差别：GeLU 把一条长向量切成的是 **彼此独立的 block**；这里切出来的是同一 block 内部的 **tile**。块必须把所有 tile 走完。数据不再一次塞进 shared memory，代码也就不再像「一整行的 PyTorch」。累加器具体在寄存器还是 shared memory，Triton 编译器决定；block size 足够大时往往只能放 shared memory。

## 15. 压轴：matmul + ReLU 与 tiling

matmul 是深度学习的「面包和黄油」，被优化到极致。课上加了一点「调味」：算完 `C = A @ B` 再做 ReLU——这正好是「线性层 + 激活」，也方便展示融合。`A` 是 **M×K**，`B` 是 **K×N**，`C` 是 **M×N**。

### 15.1 朴素做法：每个元素自己扫 K

固定一个输出元素（课上举例算 C 的某个位置），沿 K 从 HBM 读 `A[m,k]` 和 `B[k,n]`，乘加，最后写回。正确，但读写很差：对每个 `(m,n,k)` 都要读 HBM，读次数是 **O(MKN)**，运算量也是 O(MKN)，**算术强度只是常数**。相邻输出（如 C4 和 C5）会重复读同一段 A，冗余极高。

这和第 2 讲的算术强度定义一致：运算次数 / 传输字节，越高越好。常数强度通常意味着你被内存墙按在地上。

![朴素 matmul：MKN 次 HBM 读，算术强度 O(1)；C4 与 C5 重复读同一段 A](../slides/06/06-01-14-48.webp)

*屏幕原文 Bottleneck: M K N reads, M N writes；Arithmetic intensity: O(1)。`[1:14:48]`*


### 15.2 理想做法：整表搬进 shared memory

若能把整个 A、B 装进 shared memory，HBM 读降到 **O(MK + KN)**（平方级），强度变成 **O(n)**。第 2 讲把这当成可以希望的理想情况。问题是：A、B 通常 **根本装不进** shared memory。

![理想做法：整表进 shared memory，读写变成 MK+KN 和 MN，强度 O(N)](../slides/06/06-01-16-30.webp)

*屏幕写 This yields the idealized O(N) arithmetic intensity；但也写明通常装不下。`[1:16:30]`*


### 15.3 Tiling：全局像朴素，局部像理想

把 C 切成 tile，**每个输出 tile 由一个 thread block 负责**，不同 tile 完全独立。块醒来后，沿 K 方向扫过 A 的行 tile 和 B 的列 tile：每次把一对小块 load 进 shared memory，做一次小 matmul（「局部的理想做法」），累加到块内的部分和，扫完再把输出 tile 写回 HBM。

这样，算术强度上升到 **O(tile size)**。一般到不了 O(n)——那需要整表都进 shared memory——但 tile 够大时已经不错。

额外福利：反正都要写核，输出写回 HBM 之前加一个 element-wise 激活几乎不花钱。这就是 **kernel fusion**。课上在累加器上做 `acc = tl.maximum(acc, 0.0)`，再 store。

![融合福利：写核时顺手做激活；下面开始复习 stride](../slides/06/06-01-18-58.webp)

*讲义举例甚至写了 `GeLU(A @ B)`；演示核用的是 ReLU。`[1:18:58]`*


### 15.4 实现要点：stride、指针与 `tl.dot`

张量在内存里是线性的。**stride** 告诉你多维下标怎么映射到地址：推进一行加 `stride_row`，推进一列加 `stride_col`。行主序时通常一行跨度为列数、一列跨度为 1；转置则对调。

核函数（`matmul_relu_kernel`）的骨架：

- `pid_m = tl.program_id(0)`，`pid_n = tl.program_id(1)`：我负责 C 的 `(m, n)` 号 tile。
- 用 `tl.arange` 构造这一 tile 覆盖的行、列和 K 向索引，再加 stride 得到 A、B 的指针矩阵。
- `acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)`，累加器在块内（概念上是 shared memory）。
- `for k in range(0, K, BLOCK_K)`：`tl.load` 两个小块（越界 mask 填 0），`acc += tl.dot(a, b)`，然后把指针沿 K 推进 `BLOCK_K`。
- 循环结束后做 ReLU，再按 mask `tl.store` 到 C。

「数据已经在 shared memory 里时，写法又变得像 PyTorch」：一句 `tl.dot` 就够了。索引运算看起来烦，算法形状应已清楚。

![matmul_relu_kernel：指针矩阵、沿 K 的 tile 循环、tl.dot，最后 tl.maximum 做 ReLU](../slides/06/06-01-21-30.webp)

*越界 mask 填 0.0；指针每次沿 K 推进 `BLOCK_K`。`[1:21:30]`*


## 16. 收束：单卡编程到此，下一讲多卡

今天的三条主线：

1. **程序员能控制的层级**：PyTorch、Triton，甚至 PTX。PTX 已经可以写到很专，但仍不是全貌。
2. **硬件是有限的**：SM 数量、bank 数量、内存和寄存器大小都有上限。你的大矩阵和 transformer 必须塞进这些约束里。所以 benchmark 和 profile 不是可选装饰，而是把硬件的「脏」翻译成性能的手段。
3. **Triton 按 thread block 思考**：不必自己同步线程、不必手管 shared memory。把计算切成块，每块从 HBM（经 shared memory）读、算、写回。例子的难度阶梯是：element-wise → 一行装得下的归约 → 一行装不下的「baby tiling」→ 真正的 matmul tiling。

**本讲是「如何给单张 GPU 编程」的收束。下一讲进入多 GPU。**

![例子阶梯与小结：element-wise → 行内归约 → 行外 tile → matmul tiling](../slides/06/06-01-22-32.webp)

*函数列表与 Summary 对应口播的难度阶梯。屏幕上的正确性层级是 PyTorch、Triton、PTX。`[1:22:32]`*


学生问 Triton 的替代以及能离最优多近。Percy 的框架是：每种语言都有归纳偏置，让某些事更容易、某些更难。Triton 是训练 transformer 的人做的，transformer 相关会相对顺手。极端情况永远可以下到 PTX，但不建议作为第一步。还有 **ThunderKittens**、**CuTe** 等 DSL，它们不一定能简单排成「更高一层 / 更低一层」，只是特性不同。

另一个关于高维张量该「一次全 load」还是「按元素处理」的问题，他表示很难抽象回答，取决于计算本身，建议课下再谈。

最后一句：标题和课表写着 **XLA**，但这一讲的口播和屏幕都没有讲 XLA / JAX 编译栈。课上实际出现的「编译」是 **`torch.compile` 生成 Triton kernel**。不要按标题自行补一节 XLA。

## 17. 工程经验

- **先测后写。** 成功配方是 benchmark / profile → 修改 → 再测。不要先凭感觉手写 kernel。作业会强制你用 Nsight，习惯提前养成。
- **GPU 计时必须用 CUDA event，并且 `synchronize`。** 用 CPU 墙钟会把异步和启动开销算进去。记得 warmup，稳态时间才有意义；多次取平均（更严则看分布）。
- **小尺寸的 matmul 时间几乎是平的。** 课堂上从 256 到 2048 都在 0.59–0.70 ms，直到 4096 / 8192 才接近立方。不要用玩具尺寸去判断核的好坏。
- **同样的 Python 运算，底下的 kernel 会随形状和硬件变。** `a @ b` 在 2048 走 `64×64×16` 的 CUTLASS，在 128 走 `32×32×16`；名字里的 `sm100` 说明这是 Blackwell 特化核。看 profiler 的长名字，不要假设「`@` 只有一种实现」。
- **融合的收益是少打 HBM，不是公式变了。** 三个 GeLU 答案都是 0.8412，时间却是 3.7583 / 0.6670 / 0.9388。Naive 把每个原语都写成一次独立 kernel；builtin 和 `torch.compile` 都变成一次读一次写。`torch.compile` 并不保证永远最快（这次就慢于手写 CUDA 的 builtin），而且结果会随硬件和版本变。
- **占用率不是越大越好。** 128 线程 × 160 寄存器会把一颗 SM 限制在 3 个 block、12 个 warp，占用率只有 **0.1875**。Thread coarsening（以及编译器自动把 GeLU 做成「一线程 8 元素」）说明：线程更胖、占用率更低，有时反而更合适。
- **Bank conflict 和 coalescing 不要混。** 前者是 shared memory 的 32 个 4 字节 bank，最坏 32-way；后者是 HBM 的 128 字节 cache line，最好 32×4=128 正好填满一条。matmul 里两者都会碰到；shared memory 侧可用 swizzling（如 `row xor col`）。
- **Wave quantization 在 B200 上用 148 这个数字算。** 160 个 block 会留下 12 个的尾巴。让 block 数整除 SM 数；不要指望把一个块拆开摊到空闲 SM 上。这里用的是 **B200 = 148**，不要误用第 5 讲 wave 例子里的 **A100 = 108**。
- **Triton 的标准骨架：指针、program_id、mask、load、算、store。** 越界必须 mask；softmax 的 mask 填 `-inf`，普通 load 常填 `0.0`。行能否装进一块，决定你是「像写 PyTorch」还是要自己写 tile 循环。
- **算术强度靠 tiling 拉起来。** 朴素 matmul 强度是常数；整表进 shared memory 是 O(n)，但通常装不下；按 tile 扫 K，强度是 O(tile size)。能融合的激活（ReLU）应在写回 HBM 之前就地做掉。
- **看 PTX 是为了建立直觉，不是为了上手写。** 能认出 `ld.global` / `st.global`、`%ctaid.x` / `%tid.x`、以及编译器做了 coarsening，就已经达到本讲目标。本讲文件头还写着 `.target sm_100a` 和 `.reqntid 128`：后者正好等于 1024 个元素 / 每线程 8 个。一般不要从手写 PTX 开始；ThunderKittens、CuTe 是另一些偏置的 DSL，不是简单的上下层关系。
- **对照表要以屏幕为准。** A100 / H100 / B200 的 SM 数是 108 / 132 / 148；HBM 带宽是 2 / 3.35 / 8 TB/s。B200 的 L1 / L2 带宽，课堂屏幕是 ~19 和 ~9 TB/s，与当前仓库脚本中的 ~40 和 ~17 不同。讲义自己也说这些带宽是粗估。
- **本讲标题里的 XLA 课堂上没讲。** 不要把 JAX/XLA 的知识塞进这一讲的复习范围。

## 18. 重点回顾

- 单卡编程模型是 **grid → thread block → thread**，分别对应 **HBM、shared memory、寄存器**。Triton 让你按块写作：load、计算、写回。
- 性能落在模型之外：warp（32、lockstep、零开销切换）、占用率（本讲例子 **0.1875**）、32 个 shared memory bank、HBM 128 字节合并、以及按 SM 数分波的 wave quantization（B200：**148 vs 160**）。
- 评测：CUDA event + synchronize + warmup；小 matmul 先平坦再立方（屏幕：256–2048 约 0.59–0.70 ms，4096 = 2.5596，8192 = 17.6036）。Profiler 的长名字会泄露 CUTLASS、sm100、tile 形状。
- GeLU 三实现答案相同（0.8412），时间 3.7583 / 0.6670 / 0.9388；差距来自是否融合。`torch.compile` 生成的是 Triton 核。
- Softmax naive 是 **5MN+M 读、3MN+2M 写**，融合后原则上 MN+MN，约 4×。一行一块时几乎像写 PyTorch；一行多 tile 时要在块内循环累加。
- Matmul 用 tiling 把强度从常数提到 O(tile size)，ReLU 在写回前融合。下一讲转向多 GPU。
