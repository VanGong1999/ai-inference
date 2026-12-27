# 第 3 讲：GPU性能优化-上

- **课程**：启悟微课程《GPU编程与性能优化》（沐曦）
- **讲次标题**：GPU性能优化-上（课程路线图作「GPU性能优化上」；课堂演示文稿标题为 **GPU Programming with MXMACA Part 3**）
- **官方时长**：25:35
- **播放地址**：https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b/18f694bf-9c4a-4bb2-9114-616d14ea95e4/video
- **开源讲义与示例**：第 1 讲课堂给出的公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju 。**本讲没有公开的 Part 3 PDF**，笔记只依据录屏画面与截图，不从 Part 1 / Part 2 的 PDF 补页。本场终端实际克隆并编译的是 Gitee 仓库 `mxmaca-training-series-for-uestc` 的 `hw7`（现场键入的地址见下文）。

## 阅读说明

本讲录像**全程没有可用字幕**（播放器文本轨道为空）。画面底部（有时还有左侧）常有**烧录在视频里的白色叠字条**，下文按屏幕可见文字转写，**不把它当成 Video.js 字幕轨，也不补写、不转述口播**。能核对的内容只来自 PPT 正文、左侧叠放的课件/书页、代码、终端输出，以及这些烧录叠字。个别小字或半句叠字在观课时标过「以屏幕为准」的，这里仍保持同一谨慎态度，并以截图为准。

录像是桌面录屏。浏览器中同时打开 JupyterLab（OpenHydra，地址栏约 `140.207.205.69:30070`，路径常停在 `/mxmaca/doc/`）与 PowerPoint「GPU Programming with MXMACA Part 3」（约 **38** 页，常见 **54%** 缩放的上下双页视图）。终端先执行 `export PS1="\u@metax:\w\$ "`，之后提示符为 `root@metax:~/notebook/mxmaca...`。任务栏完整主机名前半场可见为 `root@openhydra-deploy-yandezheng-84d5bbdb6c-6jqnn`，约 **13:23** 起可见为 `…-r4dpm`。任务栏日期约 **2025/4/23**。约 5:21 起，录屏里的浏览器另开了 Gitee 标签。本场实际以 **1.0x** 观看。

官方进度走到 **25:35 / 25:35** 结束，播放按钮变为 Replay。结束时右侧演示文稿仍停在 **14/38**（上页「MXMACA核函数优化大纲」，下页「第8章：访问和存储」）。从约 13:23 起，后半场大量后继内容是以**左侧叠放的课件/书页**出现的，并不是 14/38 这张双页本身在翻页，因此 **15–38** 页在右侧 PPT 窗口里没有被逐页点开。

开场与中段，右侧 38 页讲义曾在短窗口内跳页（1→5、8→10、12→14）。下列页号**没有得到清晰、可完整转写的单页画面**：**2–4、9、13**。这些页只记录当时看得见的跳页事实，**不补写成已讲授**。任务说明里预期可能出现的叠字「涵盖PPT的前半部分」，在已保存的清晰帧里**没有明确看到**。

约 **17:03–17:53** 有一次约 50 秒的截图间隔，是抓拍工具短暂掉线，官方播放器时间连续前进，**不是拖动进度条跳过**。该窗口内 `gpu_version1` 代码页之后、到 `./t5_1` 跑完并叠出 Roofline 之前的中间叠字/中间页，可能没有单独截到。

---

## 1. 开场：Part 3 标题、计算架构与 CPU / GPU 对比（约 0:00–1:30）

约 0:00，演示文稿停在 Part 3 标题页：**「GPU Programming with MXMACA」** / **Part 3**。下半露出目录页 **「WHAT IS MXMACA?」** 一类封面组合，缩放约 54%，计数约 **1/38**。

![Part 3 标题页 1-38](../slides/03/03_0000_title_part3.webp)

约 0:10，左侧/文档叠放仍是 Part 3 标题一类画面，Jupyter 在 `/mxmaca/doc/`。预期中的「涵盖PPT的前半部分」叠字在已保存帧里没有清晰出现。

![约 0:10 的 Part 3 标题叠放](../slides/03/03_0010_doc_overlay_part3_title.webp)

约 0:22，可见「**MXMACA核函数优化理论指南**」「**GPU异构系统—计算架构**」一类页。右侧 PPT 约在此前后从 **1/38 跳到 5/38**，**第 2–4 页未清晰截到**，这里不根据其他分册补写这三页的正文。

![核函数优化理论指南与计算架构；此时已跳到约 5-38](../slides/03/03_0022_核函数优化理论指南_计算架构.webp)

约 0:35–0:49，编程视角的系统架构，以及 CPU 与 GPU 的 floorplan / 结构对比。约 1:02 叠字片段包括「CPU它的复杂性高」。约 1:15，GPU 示意图标签可见「非常多的运算单元（**Gores**）」——按屏幕抄录，几乎可以肯定是 Cores 的笔误。

![CPU 与 GPU 架构对比](../slides/03/03_0049_CPU和GPU架构对比.webp)

![GPU 示意图标签写作 Gores](../slides/03/03_0115_非常多的运算单元_Gores.webp)

约 1:30，左侧叠页是「**GPU异构并行计算系统：编程视角**」对比表；右侧 PPT 约 **6/38**，上页「GPU异构系统—计算架构」（CPU Core / GPU Accelerated Processor 框图），下页「编程视角的系统架构」。对比表原文（拼写按屏幕）：

| 对比角度 | CPU | GPU |
| --- | --- | --- |
| 计算能力 | 具有强大且较少的 ALU（**Arithemetic** Logic Unit，算术逻辑单元），时钟频率很高 | 有大量的 ALU 和 GPU 线程，可以支持并发的大量计算 |
| 存储容量 | 具有容量较大的 Cache（高速缓存），一般包括 L1、L2 和 L3 三级 Cache；L3 Cache 可以达到 8MB | Cache 很小，缓存的目的不是保存后面需要访问的数据，而是为 GPU 线程提供服务的 |
| 控制逻辑 | 有辅助的控制逻辑，比如复杂的流水线 (Pipeline)、分支预测(**Banch** prediction)、乱序执行 (Out-of-order execution) 等 | 没有复杂的控制逻辑，没有分支预测等组件 |
| 应用领域 | 各种计算任务，例如操作系统、应用程序和各种算法 | 图形和图像处理任务，例如游戏、视频编辑和计算机视觉；涉及大量并行运算的领域，例如 AI 训练推理，加密解密、科学计算等 |
| 编写程序 | 传统的编程模型和软件都是为 CPU 顺序执行编写的，这意味着他们按特定顺序一步步运行指令。 | 需要额外的 GPU 异构编程平台，如 CUDA/MXMACA/OpenCL，将 CPU 功能代码转换为 GPU 功能代码，以便进行并行执行 |

其间叠字片段包括：「支持并发的大量计算」「而是进行一些」「专注于并行计算」。

右侧 6/38 上页的框图：CPU Core 含 Fetch / Decode、Arithmetic Logic Unit、Execution Context、Cache (large)、Out of order control logic、Branch predictor、Memory prefetcher；GPU Accelerated Processor 含 Fetch / Decode、多组 ALU、多组 CTX、Shared Execution Context，并标注 GPU Accelerated Processor ~ “CPU Core”。

![编程视角对比表，以及 6-38 的 CPU Core / GPU AP 框图](../slides/03/03_0130_编程视角对比表.webp)

---

## 2. 利用率、核函数模型与执行模型（约 2:38–5:13）

约 2:38，「**如何提升GPU利用率**」：图示 Host 启动 Kernel 1 / Kernel 2，以及 Grid / Block / **wave** / thread。MetaX 把线程束标成 **wave**（不是 CUDA 的 warp）。叠字片段：「在线程块层级」「所有可用计算资源」。

![如何提升 GPU 利用率：Grid、Block、wave、thread](../slides/03/03_0238_如何提升GPU利用率_Grid.webp)

约 3:10，「**GPU异构程序的核函数（kernel）**」编程模型页。叠字：「**优化GPU程序的核函数**」。

![核函数 kernel 编程模型；叠字优化GPU程序的核函数](../slides/03/03_0310_核函数kernel_编程模型.webp)

约 3:56，PPT 约 **7/38**。上页仍是「编程视角的系统架构」：Host（CPU、MMU、System Memory）经 **PCIe** 连到 Device（Command Engine、DMA、Accelerator Processor (APs) 内的 Instruction Unit (ISU)、Parallel Execute Unit (PEU)、On Chip Storage/Memory，以及 L2 Cache、Device Memory）。中间给出 **KISS编程模型**：

1. 将输入数据从 CPU 系统内存复制到 GPU 显存 (H2D)
2. 启动 GPU 核函数进行计算
3. 将计算结果从 GPU 显存复制到 CPU 系统内存 (D2H)

并注明可根据业务需要重复多次，图上标有 Sync。

下页是「**MXMACA执行模型(EXECUTION MODEL)**」。Software 与 Hardware 对照：

- Thread ↔ Scalar Processor (work-item)
- Thread Block ↔ Accelerator Processor（up to 1024 work-items per AP）
- Grid ↔ Device（up to XX APs per vGPU）

右侧条目（后文 18:17 同一页叠放得更完整，这里按可看清的正文合并转写）：

- **线程由标量处理器执行**
  - 标量处理器也叫 work-item
  - 一个 work-item 等同于 1 个 GPU 线程
- **线程块 (block) 在加速处理器 (AP) 上执行**
  - 一个 block 最多支持创建 **1024** 个线程
  - 一个线程块只能驻留在一个 AP 内部
  - 不能跨多个 AP，不能迁移到另外的 AP
  - 多个并发线程块可以驻留在一个 AP 上
  - 线程块的总个数受 AP 资源的限制，i.e. 共享内存和寄存器文件
- **核函数 (kernel) 是由多个线程块组成的网格（Grid）**
  - 实践平台上一个曦云 vGPU 最多可以有 XX 个 AP（XX：`device_query_solution.maca`）

叠字：「相信同学们已经很熟悉了」。

![7-38 MXMACA 执行模型；叠字相信同学们已经很熟悉了](../slides/03/03_0356_MXMACA执行模型.webp)

约 4:12，PPT **8/38**。下页「**线程束和线程块执行过程的逻辑视角和硬件视角**」：

- 一个 **wave 是 64 个线程**
- 一个 wave 在一个硬件 SIMD 单元上并行执行
  - 曦云 GPU：SIMD 单元是 AP 里面的 PEU
- 程序给定的一个线程块，硬件会以 wave 的颗粒度进行资源分配
  - 即使 1 个线程的线程块，硬件也会分配一个 SIMD 单元（64 个线程）

图从 Logic View 到 Hardware View（多层「64 threads」），再映射到 Multiprocessor；线程块被拆成多个 64 Threads 的 waves。叠字片段：「标量处理器」「是在一个加速处理器AP的」「一个线程块也只能在一个」「kernel它是由多个线程块组成的网格」。

![8-38 执行模型与线程束的逻辑视角、硬件视角](../slides/03/03_0412_执行模型_线程束逻辑与硬件视角.webp)

---

## 3. 现场查询设备：wave = 64，对比 CUDA warp = 32（约 5:13–6:23）

约 5:13–5:21，对 PPT 中的链接 `device_query_solution.maca` 右键，打开 Gitee：可见仓库路径在 `Inkstone/mxmaca-training-series-for-uestc` 下的 `hw2/device_query_solution.maca`（源码中可见 `mxGetDeviceCount` / `mxGetDeviceProperties`）。叠字：「这个查询代码进行查询」。

![Gitee 上的 device_query_solution.maca](../slides/03/03_0521_gitee_device_query_solution.webp)

约 5:34–5:56，终端操作：

```text
export PS1="\u@metax:\w\$ "
vim query.maca
mxcc query.maca -o query
./query
```

`vim` 只短暂打开，随即回到提示符。`mxcc` 编译成功。`./query` 输出 device 0（按屏幕逐行抄录）：

```text
—— General Information for device 0 ——
Name: Device 4019
Compute capability: 10.0
Clock rate: 1600000
Device copy overlap: Enabled
Kernel execution timeout: Disabled
—— MP Information for device 0 ——
Multiprocessor count: 26
Threads in wave: 64
Max threads per block: 1024
Max thread dimensions: (1024, 1024, 1024)
Max grid dimensions: (2147483647, 2147483647, 2147483647)
```

也就是说，这台演示设备上的线程束宽度是 **Threads in wave: 64**，单块最多 1024 线程，网格上限约为 \(2^{31}-1\)。设备名按屏幕写作 **Device 4019**。

![./query 输出：Device 4019，Threads in wave 64](../slides/03/03_0556_query输出_device0信息.webp)

约 6:17–6:23，叠字先写「**这个概念就等同于CUDA编程的warp**」，接着「**但与CUDA warp只有32个GPU**」（后半句被截断）。对比的是：**CUDA warp = 32**，**MetaX wave = 64**。另有叠字片段：「编程的一个至关重要的概念」「SIMD单元上并行执行」「在我们的GPU里面是」「那么硬件它也会分配一个SIMD单元」。

![叠字：这个概念就等同于CUDA编程的warp](../slides/03/03_0617_wave等同于CUDA的warp.webp)

![叠字对比 CUDA warp 为 32 个线程](../slides/03/03_0623_CUDA_warp为32线程.webp)

---

## 4. Wave 调度与系统内存层次（约 6:23–8:50）

约 7:07，PPT 从 8 跳到 **10/38**（**第 9 页未清晰截到**）。上页「**Wave Scheduling Overview**」：block 0 的 wave00–wave02、block 1 的 wave10–wave12；状态标签为 **issued / eligible / selected**（屏幕左侧彩色标签；观课记录也曾写作 scheduled / eligible / selected，细部以截图为准）；右侧有 WAVE 调度时间线与硬件流水示意。下页已露出「系统内存层次模型」。

叠字片段包括：「例如全局内存加载」「长延迟操作或」「第二个状态是就绪态」「指令操作数据准备就绪」「GPU硬件调度机制可以支持零开销的」「在cycle1」「其它就就绪态的线程束wave2到wave20」「这种机制使得计算单元」「长延迟操作的时间」「是GPU编程中的一个核心概念」。

![10-38 Wave Scheduling Overview 与系统内存层次](../slides/03/03_0707_Wave调度概览_系统内存层次.webp)

---

## 5. 线程束分化（约 8:50–10:06）

约 8:50，左侧叠页「**线程束分化**」：一个 wave（64 线程，0–63）的时间图。图例含 coherent code / if clause / then clause / stall / execution。含义是：同一线程束里若走 `if/else` 等不同指令路径，GPU 会**串行地**执行各条路径，并禁用不执行当前分支的线程。叠字：「**插入讲解一下线程束分化的概念**」（后半「的概念」在画面上可见）；另有片段「同一线程束中」「分支如if/else」「不同指令执行路径」「GPU会串行地执行」「禁用不执行当前分支的」「因此在编程时」。

![线程束分化时间图与叠字](../slides/03/03_0850_线程束分化.webp)

约 9:49，叠页「**线程束何时执行完毕？**」。正文：「带有变量上界的循环也可能会导致线程束分化」。示例代码：

```text
N = a[threadIdx.x];
for(i = 0; i < N; ++i) { A }
```

图上各线程的 N 不同，因此结束时刻不同。可以看到的一组 N 值为 **8、6、7、4、5、6、8、7** 等（对应线程标号含 0、1、2、……、31，个别标号在截图里较糊）。叠字：「**导致线程束分化的不仅是**」（后半句未单独截全）。

![变长循环导致线程束分化](../slides/03/03_0949_线程束何时执行完毕_变长循环.webp)

---

## 6. 内存层次补充、软硬件建模与 Roofline（约 10:06–13:23）

约 10:06，PPT **11/38**。上页「**系统内存层次模型**」现带 Host / Device 标注：

- Host：MXMACA Application → MXMACA Runtime API → System Memory
- Device：各 AP / Block 内有 Register、Thread、Private Memory，以及 Work-group Shared Resources（**SMEM**、**L1 Cache**）；往下是 **L2 Cache (SRAM)**；最底是 **Global Memory / Constant Memory (HBM)**
- Host 的 System Memory 与 Device 的 HBM 之间有双向箭头

下页「**到复杂的软硬件性能建模分析……**」要点：

- 实线：硬件 bound —— 算力与带宽
- 虚线：硬件+软件 bound —— 硬件约束下，软件优化的效果
  - 计算访存比
  - Occupancy Bound (Amdahl)
  - Latency Bound (Little)
- 优化目标是最大化算力利用率
- 模型只给定上界，实测性能一定小于上界
- 总存在一个上界会 bound 实测性能
- 如何确定上界？（翻到下一页）

图中可见 FP16 Tensor 算力、实测 DRAM 带宽峰值、Shared Memory Bank / Occupancy bound、Compute Occupancy bound、FP16 DRAM 计算访存比、Tensor 算力峰值、实测性能等。图例含硬 Roofline、计算访存比、Occupancy、Latency。

内存层次相关叠字（按屏幕，含笔误）：「和CUDA编程类似」「**全局内层(global memory)**」「**常量内层只读内层**」「由同一个线程块(block)」「存储临时数据」「私有内存(private memory)」「寄存器存放不了的私有数据」「用于存储局部变量」。这里把「内存」写成了「**内层**」，按屏幕转写，不改正文。

![11-38 系统内存层次与软硬件性能建模](../slides/03/03_1006_系统内存层次_软硬件性能建模.webp)

约 11:42，PPT **12/38**。下页「**Roofline Model 101**」给出公式：

\[
\text{GFLOP/s} = \min\{\text{Peak GFLOP/s},\ \text{AI} \times \text{Peak GB/s}\}
\]

其中 **AI = #FLOP / #Byte**（Arithmetic Intensity，特定应用的算术密度）。条目：

- AI 为横坐标，画在 Log-Log 坐标系中得到屋檐
- 算力带宽比 Peak GFLOP/s / Peak GB/s
- 给定软件，可以分析其在给定硬件上的计算访存比
- 计算访存比 **<** 算力带宽比，该软件性能受限于带宽
- 计算访存比 **>** 算力带宽比，该软件性能**受限与**算力（「受限于」在屏幕上写作「受限与」）

图中有 Peak GFLOP/s、DRAM GB/s、Bandwidth Bound、app1 / app2 / app3。上页还写：「模型只给定上界，实测性能一定小于上界」「总存在一个上界会 bound 实测性能」。叠字：「Roofline模型是一种用于复杂软件」「这个模型的核心是内存访问」「计算访存比」「硬件性能的上限」「实际性能肯定会低于这个上限」「APP1在其所在的算术密度」「同理的还有APP2」「吞吐量」。

![12-38 Roofline Model 101](../slides/03/03_1142_Roofline_Model_101.webp)

---

## 7. MXMACA 核函数优化大纲；右侧 PPT 停在 14/38（约 13:23）

约 13:23，PPT 从 12 跳到 **14/38**（**第 13 页未清晰截到**）。上页「**MXMACA核函数优化大纲**」，下页「**第8章：访问和存储**」。叠字：「**核函数优化的理论知识**」。此后直到 25:35 结束，右侧 PPT **一直停在 14/38**。

三条通用法则（左侧条目；行尾个别字被紫色样例框挡住，能看清的正文如下）：

- 将数据放入 GPU 设备内存后，在设备内存中做更多的计（算）
- 交给 GPU 足够多的计算任务，让 GPU 线程都尽量忙起来。
- 注意 GPU 上的数据重用，以避开带宽限制。

四大优化目标：

- **最大化 GPU 利用率** → 让 GPU 上的 AP 始终处于忙碌状态
- **最大化存储器吞吐量** → 优化内存访问模式和正确使用共享（内存）
- **最大化指令吞吐量** → 借助工具如 Tracer/KernelProfiler
- **最小化内存移动** → 正确管理内存分配和释放

右侧紫色框是另一组**幻灯预印**终端样例（主机名形如 `aw0ubuntul8-LG-FC-10-2-120-93`，路径 `/hw7`），不是本场 Jupyter 跑出的数字：

| 命令 | CPU execution time（预印） | Kernel execution time（预印） |
| --- | --- | --- |
| `./t5_1` | 0.454252s | **3.46420s** |
| `./t5_2` | 0.459048s | **0.044784s** |
| `./t5_3` | 0.454903s | **0.01981s** |
| `./t5_4` | 0.454176s | **0.011675s** |
| `./t5_5` | 0.454466s | **0.003803s** |

页底表格与上述 Kernel 一致，并给出约数：**CPU (t5_0) 0.46s**（With OpenMP）、**GPU (t5_1) 3.46s**（Of Algorithm）、**GPU (t5_2) 0.044784s**（Keep the GPU busy）、**GPU (t5_3) 0.01981s**（Insure the GPU is working efficiently）、**GPU (t5_4) 0.011675s**、**GPU (t5_5) 0.003803s**（Expert directs the GPU）。脚注：`(Refer to "hw7" for all codes from t5_0 to t5_5)`。这些预印值与后文现场计时不是同一组，现场数字见第 15 节。

![14-38 核函数优化大纲与第8章：访问和存储](../slides/03/03_1323_MXMACA核函数优化大纲_第8章访问存储.webp)

稍后叠字还有「位置在HW7(HomeWork7)的超链接里」。

---

## 8. 实验准备：克隆 hw7 并编译 t5_1–t5_5（约 13:23–15:03）

约 13:45，Gitee 树打开 `…/tree/master/hw7`，可见 `readme.md`、`t5_0.cpp`、`t5_1.maca` … `t5_5.maca`。叠字：「**这里有t5_0到5的6个文件**」。README 小字大意是作业 7：CPU→GPU 移植、内核启动配置、定向内存访问、共享内存等；`t5_0.cpp` 是原始 CPU 代码（完整句以截图为准）。

![Gitee hw7 目录：t5_0.cpp 与 t5_1 到 t5_5](../slides/03/03_1345_gitee_hw7_t5文件列表.webp)

约 13:58–14:08，回到 Jupyter。叠字：「我们先做一下实验准备」。现场键入并成功执行（按屏幕抄录，用户名为 **lnkstoneydz**）：

```text
git clone https://gitee.com/lnkstoneydz/mxmaca-training-series-for-uestc.git
```

输出可见：`Cloning into 'mxmaca-training-series-for-uestc'...`；`remote: Enumerating objects: 75, done.`；`Counting objects: 100% (75/75)`；`Compressing objects: 100% (72/72)`；`Total 75 (delta 27), reused 0 (delta 0), pack-reused 0 (from 0)`；`Unpacking objects: 100% (75/75), 156.30 KiB | 630.00 KiB/s, done.`。此时任务栏主机名已是 `…-r4dpm`。叠字：「**然后用mxcc编译成可执行程序**」。

![现场 git clone mxmaca-training-series-for-uestc](../slides/03/03_1408_git_clone_mxmaca-training-series.webp)

约 14:18–14:30，`cd mxmaca-training-series-for-uestc/hw7` 后依次编译：

```text
mxcc t5_1.maca -o t5_1 -fopenmp
mxcc t5_2.maca -o t5_2 -fopenmp
mxcc t5_3.maca -o t5_3 -fopenmp
```

均回到提示符，未见报错。

![mxcc 编译 t5_1 到 t5_3](../slides/03/03_1430_mxcc编译t5_1到t5_3.webp)

约 14:41–14:49，继续：

```text
mxcc t5_4.maca -o t5_4 -fopenmp
mxcc t5_5.maca -o t5_5 -fopenmp -lmclblas
```

`t5_5` 编译带 `-Wswitch` 警告，对 **xcore1000** 与 **host** 各出现一次（屏幕写作 `xcore1000` / `xcore:1000` 一类，以截图为准），内容相同：

```text
t5_5.maca:27:13: warning: enumeration values
'MCLBLAS_STATUS_NOT_SUPPORTED' and
'MCLBLAS_STATUS_LICENSE_ERROR' not handled in switch
[-Wswitch]
switch (error)
1 warning generated when compiling for xcore1000.
…（host 同样一条）
```

可执行文件仍生成。随后 `ls` 可见绿色可执行文件 **t5_1–t5_5**，以及 `readme.md`、`t5_0.cpp` 和各 `.maca` 源文件。本场**没有**在终端再编译运行 `t5_0.cpp`。

![t5_5 链接 -lmclblas 的 Wswitch 警告与 ls](../slides/03/03_1449_mxcc_t5_5_mclblas警告_ls.webp)

---

## 9. 实战演练大纲；Porting CPU code 与 t5_0 基线（约 15:03–16:15）

约 15:03，左侧叠页「**MXMACA核函数优化—实战演练**」（右侧 PPT 仍是 14/38）：

- **Porting CPU code to GPU code**：CPU code (t5-0) → GPU code (t5-1)
- **Architecture Review**：Thread、Wave、Block and Grid（执行模型）
- **Kernel Optimizations**：
  - Launch Configuration（t5-2）
  - Global memory throughput（t5-3）
  - Shared memory access（t5-4）
  - MXMACA Libraries（t5-5）

终端仍停在刚才的编译警告与 `ls`。

![实战演练大纲：t5-0 到 t5-5](../slides/03/03_1503_核函数优化实战演练大纲.webp)

约 15:14，叠字：「**共享内存的合理使用和优化**」。

约 15:23 起，叠页「**Porting CPU code to GPU code**」。代码的功能行为：

1. 对 **M** 个长度为 **L** 的向量求平均值，生成单个平均向量。
2. 将矩阵 (matrix) 和平均向量相乘，生成一个结果向量。
3. 重复上面两个步骤 **N** 次，使用 N 组输入向量，并使用相同的矩阵，最终生成 N 个结果向量。

示意图含 Input Data、M vectors、vector length L、average、L×L matrix、matrix-vector multiply、Result。图下说明大意：该过程重复 N 次，使用 N 组输入向量，重复矩阵，生成 N 个结果向量。

CPU 代码见 “hw7/t5_0.cpp”。**性能如下**是幻灯上某台 CPU 机器的预印结果，提示符形如 `evri-:/hw7$` 或 `sw:-/hw7$`（主机名较糊，以截图为准），**不是**本场 Jupyter 现跑的：

```text
//不使用openmp
g++ -o t5_0 t5_0.cpp
./t5_0
CPU execution time: 0.94613s

//使用openmp
g++ -o t5_0 t5_0.cpp -fopenmp
./t5_0
CPU execution time: 0.715659s
```

对应叠字：「要实现的功能主要是」「生成一个平均向量」「相乘生成一个结果向量」「使用N组输入数据」「t5_0文件里」「这是在某台CPU机器上的测试结果」「**不使用Openmp**」（大小写按屏幕）「作为基准」。16:00–16:10 之间若还有「使用 OpenMP」一类叠字，本场没有单独截到。

![Porting 页：功能说明与 t5_0 预印计时](../slides/03/03_1523_Porting_CPU到GPU_t5_0性能.webp)

![叠字：不使用Openmp](../slides/03/03_1600_不使用Openmp.webp)

---

## 10. gpu_version1 的两点改进与 t5_1 现场运行（约 16:15–18:31）

约 16:15，同一标题下换页。正文大意：将 CPU code 迁移到 GPU 上执行时，一般情况下都需要对代码进行合理的改写，才能把串行执行的代码改成并行执行，这样才能最大化利用 GPU，从而得到最大的运行效率。「想一想有哪些阶段可以并行计算？」左侧有伪代码/核函数草稿（字小，完整符号以截图为准）。叠字：「将CPU代码移植到GPU上执行」。

约 16:28–16:52，「**gpu_version1相较于cpu_version1算法的改进：**」

1. **计算平均向量时并行执行**
2. **matrix 中行向量和平均向量相乘时并行执行**

示意图用不同颜色标出平均与按行相乘的并行关系（thread 色块、矩阵行上的彩色圆点对应结果向量）。叠字：「t5_1」「它主要的算法改进有两点」「第一个是计算平均向量时并行执行」「第二个是matrix中」（后半句接幻灯正文「行向量和平均向量相乘时并行执行」）「我们在这个图中用不同的颜色」。

![gpu_version1 的两点算法改进](../slides/03/03_1628_gpu_version1改进_t5_1.webp)

约 17:03，左侧改为深色代码窗：`template <typename T> __global__ void gpu_version1(...)`，图上标 thread1 / thread2 / thread1023；核函数里有对 N 的外层 `for (int k = 0; k < N; k++)`，以及 part1 求平均、part2 与 matrix 行向量相乘并用 `__shared__` / `__syncthreads()` 做规约的注释与代码（小字以截图为准）。底部启动配置可以看清：

```text
dt = dtime_usec(0);
gpu_version1<<<1, 1024>>>(d_input, d_output, d_matrix, L, M, N);
macaCheckErrors("kernel launch failure");
```

也就是 **只启动 1 个线程块、1024 个线程**。

![gpu_version1 核函数代码与 <<<1, 1024>>> 启动](../slides/03/03_1703_gpu_version1核函数代码.webp)

约 17:03 之后到 17:53 约 50 秒，因抓拍工具掉线没有逐帧截到；播放器时间连续，未跳转。中间若有逐步讲解核函数或开始输入 `./t5_1` 的画面，本笔记无法补写。

约 17:53，左侧叠页仍是「Porting CPU code to GPU code」，上方出现 Roofline 图，红框落在 compute bound 一带。可见正文大意：「从上图我们可以看出，点位于 compute bound 区域，证明我们的 kernel 代码还有很大的改善空间」（完整标点以截图为准）。终端已跑完：

```text
./t5_1
CPU execution time: 2.1463s
Kernel execution time: 3.5266s
```

（该帧里 Kernel 一行曾被叠字挡住一部分，后续更清晰的终端帧确认为 **3.5266s**。）叠字：「输出一个这个核函数的Roofline」。现场 Kernel **3.5266s** 甚至慢于同一次的 CPU 2.1463s，也慢于幻灯上 t5_0 的 OpenMP 基线。

![现场运行 t5_1：Kernel 3.5266s，并叠出 Roofline](../slides/03/03_1753_t5_1运行_Roofline.webp)

约 18:17，左侧回到更清晰的「MXMACA执行模型(EXECUTION MODEL)」（与 3:56 / 7/38 同题）。叠字：「**它只启动了一个线程块**」。这被用来解释 t5_1 仍然慢、仍有改进空间——与源码里的 `gpu_version1<<<1, 1024>>>` 一致。

![叠字：它只启动了一个线程块](../slides/03/03_1817_执行模型_只启动了一个线程块.webp)

---

## 11. Launch Configuration（t5_2）：N 个线程块（约 18:31–19:57）

约 18:31–18:53，叠页「**LAUNCH CONFIGURATION（核函数启动配置）**」两栏对比：

- **GPU初始版本 (t5_1.maca)**：原始 CPU 代码有一个外层循环，它在 N 个数据集上进行迭代；该循环遍历 N 个数据集，用**一个线程块**计算所有 N 个数据集。
- **GPU启动配置改进版本 (t5_2.maca)**：这些数据集都是相互独立的，可以将这项工作分散到 N 个块中；去除外层循环，使用内置变量 **`blockIdx.x`** 计算和替换循环变量 k，然后用 **N 个线程块**（而不是一个）启动核函数。

右侧改动用红色字体标出。启动处由 `gpu_version1<<<1, 1024>>>` 改为形如 `gpu_version2<<<N, L>>>`（参数以截图为准）。叠字：「接下来我们」「核函数的代码」「相应的改动用这个红色的字体标出」「这是完整的代码改动」。

该页底部紫色框再次给出**幻灯预印**计时：t5_1 Kernel 高亮为 **3.46420s**，t5_2 Kernel 高亮约 **0.04517s**（与大纲页紫色框的 0.044784s 同属预印样例，完整位数以相应截图为准）。不要把它们写成现场结果。

![LAUNCH CONFIGURATION：t5_1 一个块 vs t5_2 的 N 个块](../slides/03/03_1831_LAUNCH_CONFIGURATION_t5_2.webp)

![完整代码改动与幻灯预印计时框](../slides/03/03_1853_完整代码改动_t5_2性能.webp)

约 19:02–19:18，现场运行：

```text
./t5_2
CPU execution time: 2.80909s
Kernel execution time: 0.161906s
```

（终端后段汇总帧把 Kernel 写成 **0.161906s**；叠字与部分文件名写作从 **3.52秒** 降到 **0.16190s**。）叠字：「可以看出核函数的执行时间从3.52秒」；稍后「想想看 两个」。

![现场运行 t5_2：Kernel 约 0.16190s](../slides/03/03_1918_t5_2核函数0.16190s.webp)

约 19:35–19:48，叠页「**mcProfiler report**」左右对比 t5_1 与 t5_2 的 Roofline 与 Memory / Compute 流程图。叠字：「输出两个核函数的」「我们可以看到现在核函数已经」「**所有的GPU线程都在干活了**」。

![mcProfiler 对比 t5_1 与 t5_2](../slides/03/03_1935_mcProfiler_t5_1与t5_2对比.webp)

约 19:57，「**核函数启动配置要点**」：

- **需要足够的线程总数以保持 GPU 忙碌**
  - 每个 AP 可配置 **512** 个线程或更多
  - 一个 AP 支持最多 **1024** 个线程
  - 当然也有例外情况（根据应用的需求来选择）
- **正确配置线程块**
  - 每个线程块的线程数应该是 **waveSize(64)** 的倍数
  - 非常小的线程块会阻碍 AP 达到较大的占用率 (occupancy)
  - 非常大的线程块不够灵活
  - 一个线程块通常可以配置成 **128–256** 个线程（当然也要根据应用程序的最佳需求来选择）

叠字：「同学们可以参考一下」。观课记录曾对「128」是否被误看成「28」存疑；本页正文可以清楚读成 **128-256**。

![核函数启动配置要点：waveSize 倍数与 128-256 线程](../slides/03/03_1957_核函数启动配置要点.webp)

---

## 12. t5_2 的 L1 命中率约 48%；回看内存层次（约 19:57–20:56）

约 20:07–20:23，仍是 mcProfiler，只放大 t5_2。正文：

> 从右图看，虽然我们的 L2 Cache 命中率已经很高了，但是 L1 Cache 的命中率还是很低，只有 **48%**。而数据从 L1 读取的速度快于从 L2 读取的速度。
>
> 因此接下来，为了提升程序的运行效率，我们需要进一步提升 L1 Cache 的命中率。

流程图里可见 L1 Cache Hit Rate 约 48.5% 一类数字（细部以截图为准）。叠字：「我们仔细看一下gpu_version2的」「二级缓存命中率已经很高了」「只有48.x%」（或「48.X%」，以截图为准）。

![t5_2 的 L1 命中率只有约 48%](../slides/03/03_2007_t5_2的L1命中率仅48.webp)

约 20:31–20:47，左侧给出更清晰的「**系统内存层次模型**」（与 11/38 同题，此时作为左侧重叠课件出现，右侧 PPT 仍是 14/38）：Host 侧 MXMACA Application / Runtime API / System Memory；Device 侧各 AP block 内 Register、Thread、Private Memory、Work-group Shared Resources（SMEM、L1 Cache），再往下 L2 Cache (SRAM)，最底 Global Memory / Constant Memory (HBM)。叠字：「我们前面讲述」「GPU从」（指针落在 HBM 条上）「**会比从二级缓存读起数据快很多**」（「读起」按屏幕，不改成「读取」）。

![更清晰的系统内存层次模型](../slides/03/03_2031_系统内存层次模型_清晰版.webp)

![叠字：会比从二级缓存读起数据快很多](../slides/03/03_2047_比从二级缓存读起数据快很多.webp)

---

## 13. 合并访问 t5_3、shuffle，以及 mcProfiler 对比（约 20:56–23:13）

约 20:56–21:08，「**适配GPU的硬件行为：线程内存访问模式**」：

- **一级缓存的对齐访问**：一行一级缓存是 **128 字节**，其映射到设备内存上一个 128 字节的对齐段；如果线程束的每个线程请求一个 **4 字节**的值，利用率为 **100%**。图含半个 wave 的 address、对齐访问与（另一组）访问实例。
- **一级缓存的非对齐访问**：利用率分别是 (1) **50%**，(2) **4/128 = 3.125%**，(3) **1/N**。图含连续非对齐、线程都有访问请求但落在同一地址一类情况、数据分布在 N 个缓存行中。

叠字：「核函数gpu_version2的代码」「访问要尽量对齐」。

![一级缓存的对齐与非对齐访问](../slides/03/03_2056_线程内存访问模式_对齐与非对齐.webp)

约 21:16–21:26，左栏换成 `gpu_version2` 代码与分析。红框标在求平均的循环下标上。正文：

> 从上图我们可以看出，当相邻线程访问数据时，如 threadId=0 访问 Input 数据和 threadId=1 的访问的 Input 数据并没有连续，中间相差了 **M(1024)** 个数，数据一级缓存非对齐访问中第三种情况。
>
> 因此，接下来我们需要对这种进行优化，尽可能让相邻线程访问相邻数据，以充分利用 L1 缓存。

（「threadId」与「M(1024)」按屏幕抄录。）叠字：「我们仔细研究一下」「也就是属于右图这个非对齐」。

![gpu_version2 相邻线程相差 M 1024，属第三种非对齐](../slides/03/03_2116_gpu_version2非对齐访问分析.webp)

约 21:34–21:51，「**优化全局内存的访问（Global memory throughput）**」两栏：

- **GPU启动配置改进版本 (t5_2.maca)**：相邻 thread 读取的数据在内存中**没有**存储在相邻的位置。
- **GPU全局内存合并访问改进版本 (t5_3.maca)**：相邻 thread 读取的数据在内存中存储在相邻的位置。改动以红色标出；启动可见 `gpu_version3<<<...>>>`（参数以截图为准）。

页底紫色预印框再次小于现场数字：t5_2 Kernel 高亮约 **0.044764s**，t5_3 Kernel 高亮约 **0.019235s**（完整位数以截图为准）。叠字：「进行了针对性的代码优化」「内存中存储在相邻的位置」。

![t5_2 非合并 vs t5_3 合并访问](../slides/03/03_2134_优化全局内存访问_t5_3.webp)

约 21:58–22:09，现场：

```text
./t5_3
CPU execution time: 1.85358s
Kernel execution time: 0.074811s
```

叠字：「执行时间进一步缩小到0.074」。

![现场运行 t5_3：Kernel 0.074811s](../slides/03/03_2209_t5_3核函数0.074s.webp)

约 22:17–22:28，「**shuffle函数的妙用**」。左侧代码红框标出 `__shfl_down` / `__shfl_down_sync` 一类调用（完整符号以截图为准，可见 `v1 += __shfl_down_sync(0xffffffff, v1, offset)` 这种形式）。右侧三点：

1. Shuffle 用**一条指令**代替了多指令共享内存序列，增加了有效带宽并减少了延迟。
2. Shuffle 可以直接访问同一 **wave** 其他 thread 中寄存器的值，因此比使用 shared memory 效率更高。
3. 同步发生在一个 wave 中并且隐含在指令中，因此不需要通过调用 **`__syncthreads()`** 同步整个线程块。

叠字：「细心的同学」「shuffle函数」。此时终端已能完整读出 t5_3 的 0.074811s。

![shuffle 函数的三点说明与红框调用](../slides/03/03_2217_shuffle函数的妙用.webp)

约 22:45–22:55，「**mcProfiler report**」对比 t5_2 与 t5_3 的 Roofline 与流程图（t5_3 一侧绿色计算块更明显，细部以截图为准）。叠字：「我们用mcProfiler工具对比一下核函数」「可以看到核函数3 gpu_version3的」。

![mcProfiler 对比 t5_2 与 t5_3](../slides/03/03_2245_mcProfiler_t5_2与t5_3对比.webp)

---

## 14. 共享内存 t5_4（含两次命令输错）（约 23:13–23:53）

约 23:13，「**使用共享内存(Shared memory access )**」（标题里 access 后有一空格，按屏幕）两栏：

- **GPU全局内存合并访问改进版本 (t5_3.maca)**：算法的第一阶段（向量平均操作）已充分优化；优化导致平均求和操作扩散到线程束的所有 **64** 个成员。
- **GPU使用共享内存改进版本 (t5_4.maca)**：优化第二阶段，使用**两阶段的线程束规约** → 减轻共享内存的压力。

页底预印框约可见 t5_3 Kernel **0.019811s**、t5_4 Kernel **0.011675s**（与大纲页预印一致，不是现场数字）。叠字：「来进一步优化核函数的性能」。

![使用共享内存：两阶段线程束规约](../slides/03/03_2313_使用共享内存_t5_4.webp)

约 23:23，现场连续输错：

```text
./t5-4
bash: ./t5-4: No such file or directory
./t5_44
bash: ./t5_44: No such file or directory
```

![先输入 ./t5-4 和 ./t5_44，均不存在](../slides/03/03_2323_t5_4命令输错.webp)

约 23:33，改正后：

```text
./t5_4
CPU execution time: 2.04303s
Kernel execution time: 0.043257s
```

比现场 t5_3 的 0.074811s 更快。叠字：「这里给出了」。

![现场运行 t5_4：Kernel 0.043257s](../slides/03/03_2333_t5_4核函数0.043257s.webp)

---

## 15. MXMACA 加速库 t5_5 与全部现场计时汇总（约 23:53–24:33）

约 23:53–24:06，「**使用MXMACA加速库**」：

- **MXMACA人工智能和计算加速库（简称加速库）**
  - 是一套为 GPU 量身定制的**预优化**函数和工具集
  - 由沐曦相关领域的专家精心打造
  - 专门用于处理各种计算密集型任务（包括但不限于线性代数运算、傅里叶变换和随机数生成等）
  - 特别适合应用于深度学习、科学计算、大数据分析等应用领域
- **基于 mcBlas 主要计算代码如下**（标题写作 **mcBlas**；源码与链接里是 **MCLBLAS** / **`-lmclblas`**）

代码上半仍是 `gpu_version5` 一类核（注释含 warp-stride loop、`__shfl_down_sync` 规约）。下半红框是启动与库调用，可以看清的部分包括：

```text
gpu_version5<<<N, block>>>(d_input, d_output, L, M, N);
macaCheckErrors("kernel launch failure");
c_res = mcblasSgemm(h, MCLBLAS_OP_T, MCLBLAS_OP_T,
    …, N, …, &alpha,
    d_matrix, L,
    d_output, N, &beta,
    d_result, N);
if (c_res != MCLBLAS_STATUS_SUCCESS) { std::cout << "MCLBLAS gemm error: " << … }
mcDeviceSynchronize();
```

（函数名在截图里读作 `mcblasSgemm`，枚举是 `MCLBLAS_OP_T` / `MCLBLAS_STATUS_SUCCESS`；未看清的参数以截图为准。）这也解释了编译时要加 `-lmclblas`。叠字：「MXMACA」「这个库函数加速的示例代码」。

![使用 MXMACA 加速库：基于 mcBlas 的示例代码](../slides/03/03_2353_使用MXMACA加速库_t5_5.webp)

约 24:15–24:23，`./t5_5` 跑完。叠字：「性能会进一步提升」。Kernel 一行在该帧被叠字挡住。

![现场运行 t5_5，叠字称性能进一步提升](../slides/03/03_2423_t5_5运行_性能进一步提升.webp)

约 24:33，左侧叠页收起，终端完整可见本场现场结果（按汇总帧逐行抄录）：

```text
./t5_1
CPU execution time: 2.1463s
Kernel execution time: 3.5266s

./t5_2
CPU execution time: 2.80909s
Kernel execution time: 0.161906s

./t5_3
CPU execution time: 1.85358s
Kernel execution time: 0.074811s

./t5-4
bash: ./t5-4: No such file or directory
./t5_44
bash: ./t5_44: No such file or directory

./t5_4
CPU execution time: 2.04303s
Kernel execution time: 0.043257s

./t5_5
CPU execution time: 2.15016s
Kernel execution time: 0.01458s
```

现场 Kernel 时间链是：

**3.5266s（t5_1）→ 0.161906s（t5_2）→ 0.074811s（t5_3）→ 0.043257s（t5_4）→ 0.01458s（t5_5）**

指针随后移到右侧 14/38 大纲上的预印 kernel times，对照现场数字。预印值（3.46420s、0.044784s、0.01981s、0.011675s、0.003803s）普遍更小，只记为幻灯预印。

![终端汇总本场 t5_1 到 t5_5 的全部运行结果](../slides/03/03_2433_全部t5运行结果汇总.webp)

---

## 16. 收束：三条法则 / 四大优化目标；官方结束（约 24:33–25:35）

约 24:58，叠字：「**总之**」。画面仍是全部 t5 结果 + 14/38 大纲页。24:58–25:10 之间若还有「三条通用法则」一类叠字，没有单独截到。

![叠字：总之](../slides/03/03_2458_总之.webp)

约 25:10，叠字：「**和4大优化目标**」。指针落在大纲页的「四大优化目标」条目上。右侧 PPT 仍是 14/38，下页仍是「第8章：访问和存储」。

![叠字：和4大优化目标，指针落在大纲条目上](../slides/03/03_2510_和4大优化目标.webp)

约 25:22–25:35，叠字消失，画面停留在同一终端汇总与 14/38 大纲。官方时间走到 **25:35**，进度条为 **25:35 of 25:35**，播放按钮标题变为 **Replay**。本场未再按播放，未点 Replay，也未进入第 4 讲。

![官方结束 25:35，播放按钮变为 Replay](../slides/03/03_2535_结束_Replay.webp)

---

## 数字核对与口播勘误

本讲没有字幕，因此也没有逐字口播稿。烧录叠字视为画面上的讲解提纲。已经核对过的不一致如下。

1. **没有公开的 Part 3 PDF**，不能用 Part 1 / Part 2 的讲义补页。右侧 38 页讲义在短窗口内跳过 **2–4、9、13** 页，这些页没有得到清晰、可完整转写的单页画面，笔记只记录跳页事实。预期可能出现的叠字「涵盖PPT的前半部分」，在已保存的清晰帧里没有明确看到。
2. **约 13:23 起右侧 PPT 停在 14/38**，一直保持到 25:35。后半场 t5_0–t5_5、shuffle、mcProfiler、加速库等内容都出现在**左侧叠放的课件**上，不是 15–38 页在右侧窗口里被翻开。
3. **约 17:03–17:53 约 50 秒的截图间隔是抓拍工具掉线**，官方播放器时间连续，不是seek。该窗口内的中间叠字/中间页若未被截到，不以记忆补写。
4. **现场计时与幻灯预印不是同一组**。现场（本场 Jupyter 终端，以 24:33 汇总帧为准）：

   | 程序 | CPU execution time | Kernel execution time |
   | --- | --- | --- |
   | `./t5_1` | 2.1463s | **3.5266s** |
   | `./t5_2` | 2.80909s | **0.161906s** |
   | `./t5_3` | 1.85358s | **0.074811s** |
   | `./t5_4` | 2.04303s | **0.043257s** |
   | `./t5_5` | 2.15016s | **0.01458s** |

   14/38 大纲紫色框的预印 Kernel 为 3.46420s、0.044784s、0.01981s、0.011675s、0.003803s；其他页的紫色框还有约 0.04517s（t5_2）、约 0.019235s（t5_3）等略有出入的预印值。一律标为**幻灯预印**。观课记录曾把某组预印记成 t5_1 Kernel 约 0.460418s、t5_2 约 0.045879s，以及把现场 t5_2 的 CPU 写成 2.80090s、Kernel 写成 0.16190s；以截图为准，大纲页 t5_1 预印 Kernel 是 **3.46420s**，现场 t5_2 是 **2.80909s / 0.161906s**。
5. **t5_0 只出现在幻灯上**，提示符形如 `evri-:/hw7$`。不使用 openmp 为 **0.94613s**，使用 openmp 为 **0.715659s**（观课记录曾抄成 0.71565s）。本场终端没有编译运行 `t5_0.cpp`。
6. **排版与叠字笔误（按屏幕，不改正文）**：GPU 示意图「非常多的运算单元（**Gores**）」；对比表「ALU（**Arithemetic** Logic Unit…」「分支预测(**Banch** prediction)」；Roofline 页「性能**受限与**算力」；叠字把「内存」写成「**内层**」（「全局内层」「常量内层」）；约 20:47「会比从二级缓存**读起**数据快很多」；约 16:00「不使用**Openmp**」。
7. **mcBlas 与 MCLBLAS**：加速库页标题写「基于 **mcBlas**」；代码与警告里是 **MCLBLAS_*** 枚举，链接选项是 **`-lmclblas`**。函数名在示例红框里读作 `mcblasSgemm`。
8. **现场克隆地址**按键入抄录为 `https://gitee.com/lnkstoneydz/mxmaca-training-series-for-uestc.git`，并成功拉下 75 个对象。这与第 1 讲给出的公开课仓库 `Inkstoneydz/mxmaca-courses-zju` 不是同一条 URL。设备查询页打开的 Gitee 路径可见 `Inkstone/mxmaca-training-series-for-uestc` 下的 `hw2/device_query_solution.maca`。
9. **t5_5 编译警告**：`mxcc t5_5.maca -o t5_5 -fopenmp -lmclblas` 在 xcore1000 与 host 上各有一次 `-Wswitch`，位置 `t5_5.maca:27:13`，未处理 `MCLBLAS_STATUS_NOT_SUPPORTED` 与 `MCLBLAS_STATUS_LICENSE_ERROR`。可执行文件仍生成。
10. **现场命令笔误**：跑 t5_4 时先输入 `./t5-4`、再输入 `./t5_44`，两次都是 `No such file or directory`，随后改成 `./t5_4` 才跑通。
11. **相邻线程间距**：t5_2 / `gpu_version2` 分析页写作相差 **M(1024)** 个数，属于非对齐访问的第三种情况。观课记录曾写作 N(1024)，以屏幕「M(1024)」为准。
12. **任务栏主机名**前半场可见 `…-6jqnn`，约 13:23 起可见 `…-r4dpm`，两处都在截图里出现过，不是同一后缀。
13. `./query` 的设备名按屏幕是 **Device 4019**；**Threads in wave: 64**，对比叠字中的 CUDA warp = 32。

### 本讲终端亲眼跑到的例子

| 命令 | 关键点 | 亲眼见到的运行结果 |
| --- | --- | --- |
| `mxcc query.maca -o query` 后 `./query` | 现场设备查询 | Name: Device 4019；Compute capability 10.0；Clock rate 1600000；MP count 26；**Threads in wave: 64**；Max threads per block 1024 |
| `git clone https://gitee.com/lnkstoneydz/mxmaca-training-series-for-uestc.git` | 实验准备 | 成功，75 objects，156.30 KiB |
| `mxcc t5_1.maca -o t5_1 -fopenmp` 等 | t5_1–t5_4 编译 | 回到提示符，未见报错 |
| `mxcc t5_5.maca -o t5_5 -fopenmp -lmclblas` | 链接 MCLBLAS | 可执行文件生成；xcore1000 与 host 各一条 `-Wswitch` |
| `./t5_1` | 仅 `<<<1, 1024>>>` | CPU 2.1463s，Kernel **3.5266s** |
| `./t5_2` | N 个线程块，`blockIdx.x` 替 k | CPU 2.80909s，Kernel **0.161906s** |
| `./t5_3` | 合并（coalesced）访问 | CPU 1.85358s，Kernel **0.074811s** |
| `./t5-4`、`./t5_44` | 命令输错 | `No such file or directory` |
| `./t5_4` | 共享内存、两阶段 wave 规约 | CPU 2.04303s，Kernel **0.043257s** |
| `./t5_5` | MXMACA 加速库 / MCLBLAS gemm | CPU 2.15016s，Kernel **0.01458s** |

本场只在幻灯上见到、**没有在终端运行**的包括：`t5_0.cpp` 的 g++ / OpenMP 基线（0.94613s / 0.715659s），以及各页紫色框里的预印 Kernel 时间。

---

## 工程经验

以下只收本讲屏幕或上述对比里已经直接出现的要点，不另加发挥。

- 先把数据放进 **GPU 设备内存**，再在设备内存里做更多计算；交给 GPU **足够多的计算任务**，让线程尽量忙起来；注意 GPU 上的**数据重用**，以避开带宽限制。对应的四大目标是：最大化 GPU 利用率（让 AP 始终忙碌）、最大化存储器吞吐量（访问模式与共享内存）、最大化指令吞吐量（借助 Tracer / KernelProfiler 一类工具）、最小化内存移动（正确分配和释放）。
- 执行模型上，Thread 对应 **Scalar Processor / work-item**，Thread Block 对应 **Accelerator Processor (AP)**，Grid 对应 Device。一个 block **最多 1024** 个线程，**只能驻留在一个 AP 内，不能迁移**；多个并发 block 可以同时住在一个 AP 上，上限受**共享内存和寄存器文件**限制。曦云 vGPU 上的 AP 个数 XX 要用 `device_query_solution.maca` 查询。
- MetaX 的线程束叫 **wave**，宽度是 **64**；CUDA 的 **warp 是 32**。一个 wave 在 AP 内的 **PEU / SIMD** 单元上并行执行。即使线程块只有 1 个线程，硬件也会分配一个 64 线程的 SIMD 单元。线程块大小应是 **waveSize(64)** 的倍数；常用配置是 **128–256** 个线程，每个 AP 往往要 **512** 个或更多线程才能保持忙碌，上限 1024。
- Wave 调度里会出现 issued / eligible / selected 等状态。遇到长延迟操作时，硬件可以把就绪的其他 wave 换上来，用来掩盖延迟。
- **线程束分化**：同一 wave 里的 `if/else` 会让不同路径被**串行**执行，未走当前分支的线程被禁用。**变量上界的循环**（`N = a[threadIdx.x]; for (i = 0; i < N; ++i)`）同样会造成各线程结束时刻不同。
- 内存层次从快到慢大致是：Register → Private Memory → Work-group Shared Resources（**SMEM**、**L1**）→ **L2 (SRAM)** → **Global / Constant Memory (HBM)**。Host 的 System Memory 与 Device 的 HBM 之间要走拷贝。Roofline 给出 \(\mathrm{GFLOP/s} = \min\{\mathrm{Peak\ GFLOP/s},\ \mathrm{AI}\times\mathrm{Peak\ GB/s}\}\)，\(\mathrm{AI}=\#\mathrm{FLOP}/\#\mathrm{Byte}\)：计算访存比低于算力带宽比时受限于带宽，高于则受限于算力。
- 把 CPU 上「对 M 个长 L 的向量求平均，再与 L×L 矩阵相乘，并对 N 组数据重复」的程序迁到 GPU 时，至少可以把**求平均**和**矩阵行与平均向量相乘**做成并行。若核函数仍用外层循环扫过全部 N 组数据、并且启动成 **`<<<1, 1024>>>`**，就只占用一个线程块，现场甚至会出现 Kernel（3.5266s）慢于 CPU（2.1463s）的情况。
- N 组数据相互独立时，去掉外层 k 循环，用 **`blockIdx.x` 代替 k**，改成 **N 个线程块**启动（t5_2），现场 Kernel 从 3.5266s 降到 0.161906s。mcProfiler 上这时「所有的 GPU 线程都在干活了」，但 t5_2 的 **L1 命中率仍只有约 48%**，尽管 L2 已经很高；从 L1 取数快于从 L2 取数，下一步要提高 L1 命中率。
- 一行 L1 是 **128 字节**对齐段。线程束里每个线程请求 4 字节且对齐时，利用率为 100%；非对齐时可能只有 50%、4/128=3.125%，或 1/N。t5_2 里相邻线程访问的 Input **并不连续**，中间相差 **M(1024)** 个元素，属于第三种非对齐。改成相邻线程访问相邻地址（t5_3，合并访问）后，现场 Kernel 降到 **0.074811s**。
- **Shuffle**（`__shfl_down` / `__shfl_down_sync`）用一条指令代替多指令的共享内存序列，可以直接读同一 wave 里其他线程的寄存器，同步隐含在指令中，**不必**为此调用 `__syncthreads()` 去同步整个线程块。
- 共享内存版本（t5_4）在第一阶段已经充分优化之后，用**两阶段的线程束规约**减轻 SMEM 压力，现场 Kernel 为 **0.043257s**。可执行文件名是 `t5_4`（下划线），写成 `t5-4` 或 `t5_44` 会找不到文件。
- 再往下可以用 **MXMACA 加速库**（课堂标题简称加速库，线性代数入口写作 mcBlas / MCLBLAS）。现场 t5_5 在自己的 `gpu_version5` 之外调用 gemm（`mcblasSgemm` + `MCLBLAS_OP_T` 等），编译要加 **`-lmclblas`**，Kernel 进一步降到 **0.01458s**。switch 里若未覆盖 `MCLBLAS_STATUS_NOT_SUPPORTED` 和 `MCLBLAS_STATUS_LICENSE_ERROR`，会在 xcore 与 host 两端各报一条 `-Wswitch`，但不妨碍生成可执行文件。
- 写作业或复现时，本场实际克隆的是 `mxmaca-training-series-for-uestc` 的 `hw7`。计时以自己机器上的终端为准；幻灯紫色框和 t5_0 页上的 0.94613s / 0.715659s 都是预印样例。
