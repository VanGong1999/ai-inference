import{a as e,d as t,f as n,l as r,r as i,s as a,u as o}from"./index-gI1YvGkM.js";var s=n(o(),1),c={groups:[{id:`device-hardware`,title:`设备硬件`,subtitle:`硬件构成`},{id:`device-software`,title:`设备软件`,subtitle:`编程与执行`},{id:`host-software`,title:`主机软件`,subtitle:`工具与软件栈`},{id:`perf`,title:`性能优化`,subtitle:`瓶颈与吞吐`},{id:`about`,title:`关于与来源`,subtitle:`原始项目`}],documents:[{id:`contributors`,path:`contributors.md`,title:`贡献者`,group:`about`,experiment:`architecture`,related:[`perf`,`cublas`,`cudnn`,`cute-dsl`,`memory-coalescing`,`warpgroup`,`scoreboard-stall`],links:`https://github.com/modal-labs/gpu-glossary,https://twitter.com/charles_irl,https://www.linkedin.com/in/mattnappo/,https://twitter.com/racerfunction,https://tensara.org/,https://www.linkedin.com/in/philip-fabianek/,https://github.com/debashishc,https://www.rashad.ai/#about-me,https://fleetwood.dev/,https://twitter.com/teenychairs,https://twitter.com/anna_carey,https://twitter.com/abhi9u,https://blog.codingconfessions.com/,https://github.com/pauleonix,https://discord.gg/gpumode,https://alexzhang13.github.io/,https://www.linkedin.com/in/dcw02/,https://twitter.com/marksaroufim,https://mitkotak.github.io/,https://twitter.com/akshat_b,https://www.linkedin.com/in/nathan-r-wang/,https://www.linkedin.com/in/colin-weld/,https://twitter.com/ekzhang1,https://twitter.com/rarepally,https://twitter.com/fabynou,https://fabiensanglard.net/cuda,https://github.com/ayghri,https://www.linkedin.com/in/erik-schultheis-606a52119/,https://github.com/michalnawrot,https://www.nicolas-blin.fr/,https://github.com/tonywangs`.split(`,`),headings:[`作者`,`设计`,`审阅`,`致谢`,`勘误`],images:[],markdown:`---
title: 贡献者
---

这份名单并不完整；你可以帮忙
[补充完善](https://github.com/modal-labs/gpu-glossary)。

### 作者

- [Charles Frye](https://twitter.com/charles_irl) 撰写了大部分内容，并对任何
  错误负全责。
- [Matthew Nappo](https://www.linkedin.com/in/mattnappo/) 撰写了最初的内部版
  “GPU Glossary”文档，本词条库由此发端。
- [Harmya Bhatt](https://twitter.com/racerfunction)（[Tensara](https://tensara.org/)）
  共同撰写了 [性能](/gpu-glossary/perf) 方面的内容。
- [Philip Fabianek](https://www.linkedin.com/in/philip-fabianek/) 撰写了关于
  [cuBLAS](/gpu-glossary/host-software/cublas) 和
  [cuDNN](/gpu-glossary/host-software/cudnn) 的文章。
- [Debashish Chakraborty](https://github.com/debashishc) 共同撰写了关于
  [CuTe DSL](/gpu-glossary/host-software/cute-dsl) 的文章
- [Md Rashad Al Hasan Rony](https://www.rashad.ai/#about-me) 共同撰写了关于
  [内存合并访问](/gpu-glossary/perf/memory-coalescing) 的文章。
- [Christopher Fleetwood](https://fleetwood.dev/) 撰写了关于
  [warpgroup](/gpu-glossary/device-software/warpgroup) 和
  [记分板停顿](/gpu-glossary/perf/scoreboard-stall) 的文章。
- [你](https://github.com/modal-labs/gpu-glossary) 也可以参与进来，让这份词条库
  保持最新、没有勘误！

### 设计

- [Sona Dolasia](https://twitter.com/teenychairs) 设计了这份词条库。
- [Anna Carey](https://twitter.com/anna_carey) 实现了该设计与用户体验。

### 审阅

- 来自 Modal 之外的 [Abhinav Upadhyay](https://twitter.com/abhi9u)（[Coding Confessions](https://blog.codingconfessions.com/)）
  和 [\`@Pauleonix\`](https://github.com/pauleonix)（[GPU MODE Discord](https://discord.gg/gpumode)）
  为词条库的第一个版本提供了宝贵的外部技术审阅。我们尤其感谢
  Abhinav 关于与 CPU 作比较的视角，以及 Pauleonix 关于 GPU
  硬件内部机制的深入见解。
- [Alex Zhang](https://alexzhang13.github.io/)、
  [David Wang](https://www.linkedin.com/in/dcw02/)、
  [Mark Saroufim](https://twitter.com/marksaroufim) 和
  [Mit Kotak](https://mitkotak.github.io/) 审阅了 [性能](/gpu-glossary/perf)
  方面的内容。
- [Akshat Bubna](https://twitter.com/akshat_b)、
  [Nathan Wang](https://www.linkedin.com/in/nathan-r-wang/) 和
  [Colin Weld](https://www.linkedin.com/in/colin-weld/) 对词条库的早期草稿提出了
  技术反馈。
- [Eric Zhang](https://twitter.com/ekzhang1) 和
  [Ro Arepally](https://twitter.com/rarepally) 审阅了设计与实现。

### 致谢

- [Mark Saroufim](https://twitter.com/marksaroufim) 和 Andreas Kopf，感谢他们
  促成了 [GPU MODE Discord 社群](https://discord.gg/gpumode) 的建立
- [Fabien Sanglard](https://twitter.com/fabynou)，感谢他撰写了
  [出色的 CUDA GPU 历史文章](https://fabiensanglard.net/cuda)
- Jen-Hsun Huang，感谢他领导着一家能造出相当不错芯片的机构

### 勘误

我们感谢以下通过互联网找上门来、帮助纠正错误的 GPU 发烧友：

<!-- 本列表按锚点文本排序，忽略大小写 -->

- [Alex Zhang](https://alexzhang13.github.io/)
- [Ayoub Ghriss](https://github.com/ayghri)
- [Erik Schultheis](https://www.linkedin.com/in/erik-schultheis-606a52119/)
- Ismail Zaidi
- [Michal Nawrot](https://github.com/michalnawrot)
- [Nicolas Blin](https://www.nicolas-blin.fr/)
- [Tony Wang](https://github.com/tonywangs)
`,english:`Contributors`,intuition:`知识来自作者、设计者与技术审阅者的长期协作。这里完整保留原始署名。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`},{id:`device-hardware`,path:`device-hardware.md`,title:`设备硬件`,group:`device-hardware`,experiment:`architecture`,related:[],links:[],headings:[],images:[],markdown:`---
title: 设备硬件
---

这些术语和技术指的是 GPU 的物理组件，也就是 NVIDIA 术语中的
“设备”。
`,english:`硬件构成`,intuition:`先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`},{id:`core`,path:`device-hardware/core.md`,title:` GPU 核心`,group:`device-hardware`,experiment:`architecture`,related:[`streaming-multiprocessor`,`cuda-core`,`tensor-core`,`streaming-assembler`,`register-file`,`warp-scheduler`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://archive.org/details/computerarchitectureaquantitativeapproach6thedition`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是 GPU 核心？
---

核心是构成
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
的主要计算单元。

![H100 GPU 流多处理器的内部架构。CUDA 核心和 Tensor Core 以绿色显示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

GPU 核心的类型包括
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)和
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。

虽然 GPU 核心与 CPU 核心有可比之处——它们都是执行实际计算的部件——但这个
类比可能相当有误导性。相比之下，或许更好的做法是采用
[量化计算机体系结构](https://archive.org/details/computerarchitectureaquantitativeapproach6thedition)
研究者的视角，把它们看作数据流入、变换后的数据流出的“管道”。从硬件的角度
看，这些管道各自对应特定的
[指令](/gpu-glossary/device-software/streaming-assembler)；从程序员的角度看，
它们提供的基本吞吐量能力也各不相同（例如
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)所具备的浮点矩阵乘法
运算吞吐量）。

[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)更接近于 CPU 核心的
等价物：它们有
[寄存器内存](/gpu-glossary/device-hardware/register-file)用于存储信息，有核心
用于变换信息，还有
[指令调度器](/gpu-glossary/device-hardware/warp-scheduler)用于指定并发出变换
指令。
`,english:`GPU Core`,intuition:`想象一条只负责某类加工的流水线：输入数字，输出变换后的数字。GPU 核心首先是算术执行资源。`,mechanism:`SM 提供状态存储和调度，CUDA Core 与 Tensor Core 执行不同种类的指令。调度、计算与存储共同决定吞吐。`,pitfall:`GPU 核心数不能直接与 CPU 核心数比较；更接近 CPU 核心角色的是 SM。`,practice:`先确定指令类别和数据类型，再比较该执行管线的峰值吞吐。`},{id:`cuda-core`,path:`device-hardware/cuda-core.md`,title:` CUDA 核心`,group:`device-hardware`,experiment:`architecture`,related:[`core`,`tensor-core`,`warp-scheduler`,`registers`,`warp`,`streaming-multiprocessor-architecture`,`cuda-device-architecture`,`streaming-multiprocessor`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是 CUDA 核心？
---

CUDA 核心是执行标量算术指令的 GPU
[核心](/gpu-glossary/device-hardware/core)。

![H100 SM 的内部架构。CUDA 核心和 Tensor Core 以绿色标示。注意 Tensor Core 体积更大、数量更少。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

它们与执行矩阵运算的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)形成对比。

与 CPU 核心不同，发给 CUDA 核心的指令通常不会被独立调度。相反，一组核心由
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)同时发射同一条指令，
但把该指令应用到不同的[寄存器](/gpu-glossary/device-software/registers)上。
通常这些组的大小为 32，即一个
[warp](/gpu-glossary/device-software/warp)的大小；但在当代 GPU 上，这些组
最少也可以只包含一个线程，代价是性能下降。

“CUDA 核心”这个说法有点含糊：在不同的
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中，CUDA 核心可以由不同的单元构成——32 位整数单元与 32 位、64 位浮点单元的
不同组合。与其这样理解，不如把它们与早期 GPU 作对比：早期 GPU 包含各种
高度专用的计算单元，映射到着色器流水线上（见
[CUDA 设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)）。

例如，
[H100 白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)
指出，H100 GPU 的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
各有 128 个“FP32 CUDA 核心”，这个数字准确对应 32 位浮点单元的数量，但却是
32 位整数单元或 64 位浮点单元数量的两倍（如上图所示）。估算性能时，最好
直接查看给定操作所对应的硬件单元数量。
`,english:`CUDA Core`,intuition:`把相同的算术操作施加到很多不同的数据上，就可以分摊控制电路的成本。`,mechanism:`调度器向 warp 发射指令，各活跃线程操作自己的寄存器。FP32、INT32、FP64 单元的组织依架构而异。`,pitfall:`一个线程不是永久占用一个物理核心；核心数也不能代表所有精度的吞吐。`,practice:`检查算子主要用 FP32、整数还是矩阵指令，避免拿不匹配的峰值比较。`},{id:`cuda-device-architecture`,path:`device-hardware/cuda-device-architecture.md`,title:` CUDA 设备架构`,group:`device-hardware`,experiment:`architecture`,related:[`cuda-programming-model`,`cuda-software-platform`,`streaming-multiprocessor`,`cuda-core`,`tensor-core`,`gpu-ram`],links:[`https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf`,`https://fabiensanglard.net/cuda/`,`https://www.nvidia.com/content/pdf/fermi_white_papers/p.glaskowsky_nvidia%27s_fermi-the_first_complete_gpu_architecture.pdf`,`https://www.nvidia.com/content/pdf/fermi_white_papers/nvidia_fermi_compute_architecture_whitepaper.pdf`,`https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf`],headings:[],images:[`fixed-pipeline-g71.svg`,`cuda-g80.svg`],markdown:`---
title: 什么是 CUDA 设备架构？
---

CUDA 是 _Compute Unified Device Architecture_ 的缩写。根据语境，“CUDA”可以指
若干不同的东西：一种高层设备架构；一种用于具有该设计的架构的
[并行编程模型](/gpu-glossary/device-software/cuda-programming-model)；或者一个
[软件平台](/gpu-glossary/host-software/cuda-software-platform)，它在 C 等高层
语言之上加入该编程模型。

CUDA 的愿景在
[Lindholm 等人，2008 年](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
的白皮书中提出。我们强烈推荐这篇论文，它是 NVIDIA 文档中许多论断、图示，
甚至某些特定表述的原始出处。

这里我们聚焦于 CUDA 的_设备架构_部分。“统一计算设备架构”的核心特征是简洁，
相比之前的 GPU 架构尤其如此。

在 GeForce 8800 以及由其衍生出的 Tesla 数据中心 GPU 之前，NVIDIA GPU 采用
复杂的流水线着色器架构设计，把软件着色器阶段映射到异构的专用硬件单元上。
这种架构对软件和硬件两侧都颇具挑战：它要求软件工程师把程序映射到固定的
流水线上，同时迫使硬件工程师去猜测流水线各步骤之间的负载比例。

![固定流水线设备架构（G71）的示意图。注意其中存在一组独立的处理器用于处理片元和顶点着色。改编自 [Fabien Sanglard 的博客](https://fabiensanglard.net/cuda/)。](themed-image://fixed-pipeline-g71.svg)

采用统一架构的 GPU 设备要简单得多：硬件单元完全同构，每个单元都能胜任种类
繁多的计算。这些单元称为
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)，
它们的主要子组件是
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)和（在近几代 GPU 上）
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。

![统一计算设备架构（G80）的示意图。注意其中不存在不同的处理器类型——所有有意义的计算都发生在图中央完全相同的[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)中，并接收针对顶点、几何和像素线程的指令。改编自 [Peter Glazkowsky 2009 年关于 Fermi 架构的白皮书](https://www.nvidia.com/content/pdf/fermi_white_papers/p.glaskowsky_nvidia%27s_fermi-the_first_complete_gpu_architecture.pdf)。](themed-image://cuda-g80.svg)

如需了解 CUDA 硬件架构历史与设计的入门介绍，可以阅读 Fabien Sanglard 的
[这篇博客文章](https://fabiensanglard.net/cuda/)。该文引用了它自己（质量很高）的
资料来源，比如 NVIDIA 的
[Fermi 计算架构白皮书](https://www.nvidia.com/content/pdf/fermi_white_papers/nvidia_fermi_compute_architecture_whitepaper.pdf)。
[Lindholm 等人 2008 年](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
介绍 Tesla 架构的那篇白皮书写得既好又详尽。
[针对 Tesla P100 的 NVIDIA 白皮书](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf)
则没那么学术，但记录了若干特性——比如 NVLink 和
[封装内高带宽内存](/gpu-glossary/device-hardware/gpu-ram)——的引入，这些特性
对当今的大规模神经网络工作负载至关重要。
`,english:`CUDA Device Architecture`,intuition:`固定分工的生产线会出现一边排队一边闲置；统一架构让相似的 SM 接手不同任务。`,mechanism:`早期顶点和片元阶段使用不同硬件；统一架构将计算工作分发给同构 SM，再由 SM 内的不同执行管线处理。`,pitfall:`统一不代表每个执行单元都能做所有运算，Tensor Core 等仍具有专门用途。`,practice:`沿 GPU、GPC、TPC、SM 的组织路径，分清硬件组织和软件分组。`},{id:`gpu-ram`,path:`device-hardware/gpu-ram.md`,title:` GPU 内存`,group:`device-hardware`,experiment:`memory`,related:[`streaming-multiprocessor`,`register-file`,`l1-data-cache`,`memory-bandwidth`,`cuda-programming-model`,`global-memory`,`registers`],links:[`https://en.wikipedia.org/wiki/High_Bandwidth_Memory`,`https://people.freebsd.org/~lstewart/articles/cpumemory.pdf`,`https://en.wikipedia.org/wiki/Interposer`],headings:[],images:[`hbm-schematic.svg`],markdown:`---
title: 什么是 GPU 内存？
---

![在 H100 这样的高性能数据中心 GPU 上，内存位于与处理器紧邻的同一裸片上。改编自 [高带宽内存](https://en.wikipedia.org/wiki/High_Bandwidth_Memory)的维基百科页面。](themed-image://hbm-schematic.svg)

GPU 的底层内存是一个大容量的（数 MB 到数 GB）存储空间，GPU 的所有
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
都可寻址。

它也被称为 GPU RAM（随机存取存储器）或显存（VRAM）。它使用动态 RAM（DRAM）
存储单元，这类单元比[寄存器](/gpu-glossary/device-hardware/register-file)和
[缓存内存](/gpu-glossary/device-hardware/l1-data-cache)中使用的静态 RAM
（SRAM）更慢但更小。关于 DRAM 和 SRAM 的细节，我们推荐 Ulrich Drepper 2007
年的文章
“[程序员应了解的内存知识](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf)”。

它通常不在与
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)相同的裸片上，不过
在 H100 等最新的数据中心级 GPU 上，它被安置在一块共享的
[中介层](https://en.wikipedia.org/wiki/Interposer)上，以降低延迟、提高
[带宽](/gpu-glossary/perf/memory-bandwidth)。这些 GPU 采用
[高带宽内存（HBM）](https://en.wikipedia.org/wiki/High_Bandwidth_Memory)技术，
而不是消费级 GPU 和 CPU 上更常见的双倍数据速率（DDR）内存。

RAM 用于实现
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[全局内存](/gpu-glossary/device-software/global-memory)，也用于存放从
[寄存器堆](/gpu-glossary/device-hardware/register-file)溢出出来的
[寄存器](/gpu-glossary/device-software/registers)数据。

H100 可以在其 RAM 中存储 80 GiB（687,194,767,360 位）。
`,english:`GPU RAM / HBM`,intuition:`计算区的桌面放不下整个模型，所以需要容量更大的外部仓库。HBM 是靠近芯片封装的高带宽仓库。`,mechanism:`DRAM 用更紧凑的存储单元换取容量，HBM 通过宽接口和堆叠提供带宽；数据经过内存子系统送到 SM。`,pitfall:`H100 的 HBM 与计算裸片通常在同一封装中，不在同一裸片上；容量与带宽是两个指标。`,practice:`估算权重、KV Cache、激活及工作空间的容量，再估算一次迭代需要搬运的字节数。`},{id:`graphics-processing-cluster`,path:`device-hardware/graphics-processing-cluster.md`,title:`图形/GPU 处理簇`,group:`device-hardware`,experiment:`architecture`,related:[`texture-processing-cluster`,`streaming-multiprocessor`,`compute-capability`,`cuda-programming-model`,`thread-hierarchy`,`thread-block`,`memory-hierarchy`],links:[`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html`],headings:[],images:[],markdown:`---
title: 什么是图形/GPU 处理簇？
abbreviation: GPC
---

GPC 是
[纹理处理簇（TPC）](/gpu-glossary/device-hardware/texture-processing-cluster)
（其本身是
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
或 SM 的组合）加上一个光栅化引擎的集合。显然有些人把 NVIDIA GPU 用于图形
渲染，这时光栅化引擎就很重要。与此相关的是，这个缩写原本表示 Graphics
Processing Cluster，但现在（例如在
[NVIDIA CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)中）
扩展为“GPU Processing Cluster”。

自从引入
[计算能力](/gpu-glossary/device-software/compute-capability) 9.0 的 H100 等 GPU
以来，[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中多出一层：由
[线程块](/gpu-glossary/device-software/thread-block)组成的“簇”，它们被调度到
同一个 GPC 上，正如一个
[线程块](/gpu-glossary/device-software/thread-block)的线程被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上一样，并且拥有
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中属于自己的一层
——分布式共享内存。此处我们不再展开讨论这一特性。
`,english:`GPC`,intuition:`把多个车间编成工厂分区，有助于组织计算和图形工作。GPC 是比 SM 更高一层的硬件集合。`,mechanism:`GPC 包含 TPC 和图形相关部件。Hopper 起线程块簇可以被协同调度到同一 GPC，使用分布式共享内存。`,pitfall:`GPC 不是线程块；线程块簇与硬件 GPC 也不是一一固定对应的同义词。`,practice:`为使用 cluster 的内核核实架构、可移植簇尺寸与 CUDA 集群占用率接口。`},{id:`l1-data-cache`,path:`device-hardware/l1-data-cache.md`,title:` L1 数据缓存`,group:`device-hardware`,experiment:`memory`,related:[`streaming-multiprocessor`,`thread-block`,`cuda-core`,`load-store-unit`,`cuda-c`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://groq.com/wp-content/uploads/2023/05/GroqISCAPaper2022_ASoftwareDefinedTensorStreamingMultiprocessorForLargeScaleMachineLearning-1.pdf`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是 L1 数据缓存？
---

L1 数据缓存是
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)（SM）的私有
内存。

![H100 SM 的内部架构。L1 数据缓存以浅蓝色标示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

每个 SM 把这块内存划分给调度到它上面的
[线程组](/gpu-glossary/device-software/thread-block)。

L1 数据缓存与执行计算的部件（例如
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)）同处一地，且只慢大约一个
数量级。

它使用 SRAM 实现，与 CPU 缓存和寄存器以及
[Groq LPU 的内存子系统](https://groq.com/wp-content/uploads/2023/05/GroqISCAPaper2022_ASoftwareDefinedTensorStreamingMultiprocessorForLargeScaleMachineLearning-1.pdf)
所用的基本半导体存储单元相同。L1 数据缓存由
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)访问。

CPU 也维护 L1 缓存。在 CPU 上，该缓存完全由硬件管理。而在 GPU 上，该缓存
大多由程序员管理，即便是在 [CUDA C](/gpu-glossary/host-software/cuda-c) 这样的
高层语言中也是如此。

H100 的每个 SM 中的每个 L1 数据缓存可存储 256 KiB（2,097,152 位）。H100
SXM 5 中的 132 个 SM 加起来就是 33 MiB（242,221,056 位）的缓存空间。
`,english:`L1 Data Cache`,intuition:`离工作台近的小仓库能减少重复跑远路；L1 缓存自动保留近期访问的数据。`,mechanism:`SM 的片上存储资源在部分架构中由 L1 与 shared memory 共享物理资源；L1 缓存策略与显式 shared memory 管理有区别。`,pitfall:`程序员显式管理的是 shared memory；不能把整个 L1 缓存描述成由程序员管理。`,practice:`先观察复用距离与缓存命中率，再决定调整 shared memory carveout 是否有益。`},{id:`load-store-unit`,path:`device-hardware/load-store-unit.md`,title:`加载/存储单元`,group:`device-hardware`,experiment:`memory`,related:[`special-function-unit`,`cuda-software-platform`,`streaming-multiprocessor`,`l1-data-cache`,`gpu-ram`,`cuda-programming-model`,`memory-hierarchy`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是加载/存储单元？
abbreviation: LSU
---

加载/存储单元（LSU）把加载或存储数据的请求派发到 GPU 的内存子系统。

![H100 SM 的内部架构。加载/存储单元以粉色显示，[特殊功能单元](/gpu-glossary/device-hardware/special-function-unit) 同样如此。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

对
[CUDA 程序员](/gpu-glossary/host-software/cuda-software-platform)来说最重要的是，
它们直接与
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)片上 SRAM
中的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)交互，并间接与
片外的设备内
[全局内存](/gpu-glossary/device-hardware/gpu-ram)交互，后者分别实现了
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最低和最高层级。
`,english:`Load / Store Unit`,intuition:`算术单元会算，但需要搬运工把数据请求送给内存系统。LSU 承担加载与存储指令的执行工作。`,mechanism:`LSU 处理地址与访存操作，连接寄存器和相应的内存路径。全局访存可以利用缓存，也可能到达设备 DRAM。`,pitfall:`LSU 不是 HBM 本身；加载一条指令也不等于发出一个 DRAM 事务。`,practice:`结合访问地址、合并访问与 LSU 管线指标排查访存吞吐。`},{id:`register-file`,path:`device-hardware/register-file.md`,title:`寄存器堆`,group:`device-hardware`,experiment:`memory`,related:[`streaming-multiprocessor`,`core`,`l1-data-cache`,`parallel-thread-execution`,`registers`,`streaming-assembler`,`thread`,`thread-block`,`register-pressure`,`occupancy`,`latency-hiding`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是寄存器堆？
---

[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的寄存器堆
是各位在被
[核心](/gpu-glossary/device-hardware/core)操作之间存放的主要场所。

![H100 SM 的内部架构。寄存器堆以蓝色标示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

与 CPU 中的寄存器一样，这些寄存器由速度极快的存储技术构成，能够跟上计算
[核心](/gpu-glossary/device-hardware/core)的节奏，比
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)快大约一个数量级。

寄存器堆被划分为 32 位寄存器，可以在不同数据类型之间动态重新分配，比如 32 位
整数、64 位浮点数，以及 16 位或更小的浮点数（成组）。这些物理寄存器是
[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)
中间表示中[虚拟寄存器](/gpu-glossary/device-software/registers)的后备存储。

物理寄存器在
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)层面向
[线程](/gpu-glossary/device-software/thread)的分配由 \`ptxas\` 这样的编译器管理，
它按[线程块](/gpu-glossary/device-software/thread-block)优化寄存器堆的使用。
如果每个[线程块](/gpu-glossary/device-software/thread-block)消耗了过多寄存器堆
（口语化地说，就是“[寄存器压力](/gpu-glossary/perf/register-pressure)”过高），
那么可并发调度的[线程](/gpu-glossary/device-software/thread)数量就会减少，导致
[占用率](/gpu-glossary/perf/occupancy)偏低，并可能因减少了
[延迟隐藏](/gpu-glossary/perf/latency-hiding)的机会而影响性能。
`,english:`Register File`,intuition:`每位工人的私人便签都放在车间的高速存储柜里；便签属于线程，柜子是 SM 的物理资源。`,mechanism:`编译器把虚拟变量映射到有限的物理寄存器。驻留线程块需要预留寄存器，使用量大就减少并发块数。`,pitfall:`PTX 的虚拟寄存器数量不等于最终 SASS 的物理寄存器数量。`,practice:`用 ptxas 的资源报告核实寄存器数，检查 spill 与 occupancy 的共同变化。`},{id:`special-function-unit`,path:`device-hardware/special-function-unit.md`,title:`特殊功能单元`,group:`device-hardware`,experiment:`architecture`,related:[`streaming-multiprocessor`,`load-store-unit`,`streaming-assembler`,`cuda-c`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://godbolt.org/z/WGh3rPe83`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是特殊功能单元？
abbreviation: SFU
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
特殊功能单元（SFU）加速某些算术运算。

![H100 SM 的内部架构。特殊功能单元以粉色显示，[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit) 同样如此。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

对神经网络工作负载而言，值得注意的是超越函数运算，比如 \`exp\`、\`sin\` 和 \`cos\`。

与 SFU 相关的[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)
指令通常以 \`MUFU\` 开头：\`MUFU.SQRT\`、\`MUFU.EX2\`。请看
[这个 Godbolt 链接](https://godbolt.org/z/WGh3rPe83)，其中有使用 \`MUFU.EX2\` 指令
在 [CUDA C++](/gpu-glossary/host-software/cuda-c) 中实现 \`expf\` 内建函数的示例
汇编。
`,english:`Special Function Unit · SFU`,intuition:`指数和三角函数比普通加法复杂，为常用近似操作设置专用管线能减少通用计算。`,mechanism:`SFU 处理特定特殊数学指令，例如某些架构的 MUFU 系列；高层 expf 可能还需要范围缩放和修正步骤。`,pitfall:`不是所有数学函数都只用一条 SFU 指令，精度和吞吐也取决于具体实现。`,practice:`在 softmax 等指数密集算子中检查生成代码和特殊函数管线压力。`},{id:`streaming-multiprocessor-architecture`,path:`device-hardware/streaming-multiprocessor-architecture.md`,title:`流多处理器架构`,group:`device-hardware`,experiment:`architecture`,related:[`streaming-multiprocessor`,`streaming-assembler`,`nvcc`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://fabiensanglard.net/cuda`,`https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html`,`https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list`],headings:[],images:[`gh100-sm.svg`,`tesla-sm.svg`],markdown:`---
title: 什么是流多处理器架构？
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
以特定的“架构”版本号发布，该版本号定义了它们与
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)代码的
兼容性。

![采用“Hopper”SM90 架构的流多处理器。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

![采用最初的“Tesla”SM 架构的流多处理器。改编自 [Fabien Sanglard 的博客](https://fabiensanglard.net/cuda)](themed-image://tesla-sm.svg)

大多数 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本都有两个
组成部分：主版本号和次版本号。

主版本号几乎等同于 GPU 架构家族。例如，所有 \`6.x\` 版本的 SM 都属于 Pascal
架构。NVIDIA 的某些文档甚至
[直接如此宣称](https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html)。
但举例来说，Ada GPU 的
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)架构版本是 \`8.9\`，
与 Ampere GPU 的主版本号相同。

编译 [SASS](/gpu-glossary/device-software/streaming-assembler)时可以指定目标
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本，方式是调用
\`nvcc\`，即 [NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)。跨主版本
的兼容性明确不保证。关于跨次版本兼容性的更多内容，请参阅
[nvcc](/gpu-glossary/host-software/nvcc)的
[文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list)。
`,english:`SM Architecture`,intuition:`指令需要与机器会做的事情相匹配，SM 版本就是硬件执行能力的标识。`,mechanism:`nvcc 的 sm_XX 目标选择实际机器架构，compute_XX 选择虚拟架构；不同主版本间的 SASS 兼容性不能默认成立。`,pitfall:`架构家族名称、SM 版本、PTX ISA 版本和 CUDA Toolkit 版本不是同一套编号。`,practice:`打包所需的 cubin 与 PTX 后备代码，并验证带 a/f 后缀目标的兼容限制。`},{id:`streaming-multiprocessor`,path:`device-hardware/streaming-multiprocessor.md`,title:`流多处理器`,group:`device-hardware`,experiment:`architecture`,related:[`cuda-software-platform`,`streaming-assembler`,`thread`,`warp-scheduler`,`warp`,`latency-hiding`,`cuda-core`,`tensor-core`,`arithmetic-bandwidth`,`cuda-programming-model`,`l1-data-cache`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://www.techpowerup.com/cpu-specs/epyc-9965.c3904`,`https://fabiensanglard.net/cuda`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/`],headings:[],images:[`gh100-sm.svg`,`cpu-vs-gpu.svg`],markdown:`---
title: 什么是流多处理器？
abbreviation: SM
---

当我们[为 GPU 编程](/gpu-glossary/host-software/cuda-software-platform)时，会为
它的流多处理器生成
[指令序列](/gpu-glossary/device-software/streaming-assembler)供其执行。

![H100 GPU 流多处理器内部架构示意图。GPU 核心显示为绿色，其他计算单元显示为粉色，调度单元显示为橙色，内存显示为蓝色。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

NVIDIA GPU 的流多处理器（SM）大致类似于 CPU 的核心。也就是说，SM 既执行
计算，也把可供计算使用的状态存放在寄存器及配套的缓存中。与 CPU 核心相比，
GPU 的 SM 是简单而“弱小”的处理器。SM 内部的执行在单条指令内是流水化的
（几乎所有 1990 年代以来的 CPU 都是如此），但没有推测执行，也没有指令指针
预测（这与当代所有高性能 CPU 不同）。

不过，GPU 的 SM 可以并行执行更多的
[线程](/gpu-glossary/device-software/thread)。

作为对比：一颗
[AMD EPYC 9965](https://www.techpowerup.com/cpu-specs/epyc-9965.c3904) CPU 最多
消耗 500 W，拥有 192 个核心，每个核心同一时间最多能为两个线程执行指令，
总共可并行运行 384 个线程，每线程约合 1.25 W。

一颗 H100 SXM GPU 最多消耗 700 W，拥有 132 个 SM，每个 SM 有四个
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)，每个调度器每个时钟
周期可并行地向 32 个线程（即一个
[warp](/gpu-glossary/device-software/warp)）发射指令，总计 128 × 132 > 16,000
个并行线程，每个约合 5 cW。请注意这是真正的并行：这 16,000 个线程中的
每一个都能在每个时钟周期取得进展。

GPU 的 SM 还支持大量的_并发_线程——即指令被交错执行的执行线程。

H100 上的单个 SM 可以并发执行多达 2048 个线程，分为 64 个线程组，每组 32 个
线程。有 132 个 SM，总计超过 250,000 个并发线程。

CPU 也可以并发运行许多线程。但
[warp](/gpu-glossary/device-software/warp)之间的切换只需一个时钟周期的时间
（比 CPU 上的上下文切换快 1000 倍以上），这同样得益于 SM 的
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)。可用
[warp](/gpu-glossary/device-software/warp)的数量以及
[warp 切换](/gpu-glossary/device-hardware/warp-scheduler)的速度，有助于
[隐藏延迟](/gpu-glossary/perf/latency-hiding)——无论是内存读取、线程同步还是
其他代价高昂的指令带来的延迟——从而确保
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)和
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)所提供的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)得到充分利用。

这种[延迟隐藏](/gpu-glossary/perf/latency-hiding)是 GPU 的制胜秘诀。CPU 依靠
大型的硬件管理缓存和精密的指令预测来为终端用户和程序员隐藏延迟。这些额外
的硬件限制了 CPU 能够分配给计算的硅片面积、功耗和散热预算所占的比例。

![与 CPU 相比，GPU 把更大比例的面积用于计算（绿色），更少用于控制和缓存（橙色和蓝色）。改编自 [Fabien Sanglard 的博客](https://fabiensanglard.net/cuda)中的图，它本身可能又改编自 [CUDA C 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)中的图。](themed-image://cpu-vs-gpu.svg)

对于神经网络推理或顺序数据库扫描这类程序或函数，如果程序员能够相对直接地
[表达](/gpu-glossary/device-software/cuda-programming-model)出
[缓存](/gpu-glossary/device-hardware/l1-data-cache)的行为——例如把每个输入
矩阵的一块数据存进缓存，并保留足够长时间以计算相关输出——那么吞吐量会
高得多。
`,english:`Streaming Multiprocessor · SM`,intuition:`SM 像一个有工人、工具、工作台和派工员的车间，能够在许多任务间迅速切换。`,mechanism:`一个 SM 容纳多个驻留 warp，其寄存器保存线程上下文。调度器从就绪 warp 发射指令到 CUDA、Tensor、LSU 等管线。`,pitfall:`驻留 2048 个线程不表示这 2048 个线程每周期都执行一条指令。`,practice:`从活跃 warp、就绪 warp、发射效率和管线吞吐逐层判断 SM 是否有效工作。`},{id:`tensor-core`,path:`device-hardware/tensor-core.md`,title:` Tensor Core`,group:`device-hardware`,experiment:`tensor`,related:[`core`,`streaming-multiprocessor-architecture`,`arithmetic-bandwidth`,`cuda-core`,`streaming-assembler`,`parallel-thread-execution`,`thread`,`warp`,`warp-scheduler`,`cuda-c`,`nvcc`,`register-file`,`cublas`,`cutlass`,`cute-dsl`,`streaming-multiprocessor`,`tensor-memory`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://youtu.be/kLiwvnr4L80?t=868`,`https://www.omgwiki.org/ddsf/doku.php?id=ddsf:public:guidebook:06_append:glossary:c:cisc`,`https://youtu.be/fhHAArxwzvQ?t=2072`,`https://www.semanticscholar.org/paper/4d3a941a5749dbf0dd39554f12597c449c3c07ff`,`https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-instructions`,`https://godbolt.org/z/e6cqn8491`,`https://modal.com/blog/gpu-utilization-guide`,`https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog`,`https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf`],headings:[],images:[`gh100-sm.svg`,`tensor-core-mma.svg`],markdown:`---
title: 什么是 Tensor Core？
---

Tensor Core 是 GPU 的[核心](/gpu-glossary/device-hardware/core)，每条指令都
作用于整个矩阵。

![H100 SM 的内部架构。注意 Tensor Core 体积更大、数量更少。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

单条指令处理更多数据会大幅降低功耗需求，从而释放出更高的性能（见
NVIDIA 首席科学家 Bill Dally 的
[这场演讲](https://youtu.be/kLiwvnr4L80?t=868)）。自从 Volta 世代的
[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
引入它们以来，它们一直是 NVIDIA GPU 上实现最高
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的唯一途径——每秒提供的
浮点运算次数比
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)高 100 倍。

举个例子，\`HMMA16.16816.F32\` 这条
[SASS](/gpu-glossary/device-software/streaming-assembler)指令对矩阵 A、B、C、D
计算 D = AB + C（其中 C 往往与 D 是同一个物理矩阵）。\`MMA\` 表示
“Matrix Multiply and Accumulate”（矩阵乘加）。\`HMMA16\` 表示输入为半精度
（\`16\` 位），\`F32\` 表示输出累加到 \`32\` 位（即单精度）浮点数中。

中间的 \`16816\` 并不是一个大于 16,000 的单一数字。相反，数字串 \`16\`、\`8\` 和
\`16\` 表示矩阵的各个维度。NVIDIA 通常把这些维度命名为 \`m\`、\`n\` 和 \`k\`，例如
在 [PTX](/gpu-glossary/device-software/parallel-thread-execution)指令中。A 和 B
的外层维度（即 \`m\` 和 \`n\`）在前，随后是用于累加的共享内层维度 \`k\`。把它们
乘起来看，\`HMMA16.16816.32\` 指令执行 16 × 8 × 16 = 2,048 次乘加（MAC）运算。

请注意，单个
[线程](/gpu-glossary/device-software/thread)中的单条指令并不会产生整个矩阵
乘法结果。相反，一个 [warp](/gpu-glossary/device-software/warp)的 32 个线程通过
共同执行该指令来协作产生结果。每条指令的大部分功耗开销在解码上，而得益于
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)，解码由一个
[warp](/gpu-glossary/device-software/warp)共享。但即便摊到这 32 个线程上，
每条指令仍然是 64 = 2,048 ÷ 32 次 MAC。

正因如此，把 Tensor Core 以及类似硬件（如 Google 张量处理单元（TPU）中的
脉动阵列）看作一种
[复杂指令集计算机（CISC）](https://www.omgwiki.org/ddsf/doku.php?id=ddsf:public:guidebook:06_append:glossary:c:cisc)
硬件会很有帮助。若想了解这一视角在 TPU 上的应用，可以观看
[计算机体系结构学家 David Patterson 的这场演讲](https://youtu.be/fhHAArxwzvQ?t=2072)，
他还[创造了 CISC 和 RISC 这两个术语](https://www.semanticscholar.org/paper/4d3a941a5749dbf0dd39554f12597c449c3c07ff)。

那条汇编层指令可能是编译器为实现
[PTX 层](/gpu-glossary/device-software/parallel-thread-execution)的矩阵乘加指令
（如 \`wmma\`，其文档见
[此处](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-instructions)）而生成的。
这些指令同样对矩阵 A、B、C、D 计算 D = AB + C，但通常会被编译成许多条针对
更小矩阵的
[SASS](/gpu-glossary/device-software/streaming-assembler) Tensor Core 指令。

来自
[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令集体系结构的
这些指令，在高层的
[CUDA C++ 编程语言](/gpu-glossary/host-software/cuda-c)中以内建函数的形式暴露。

反过来看，一行用 [CUDA C++](/gpu-glossary/host-software/cuda-c)编写两个 16×16
矩阵乘法 \`C = A @ B\` 的代码，例如

\`\`\`cpp
wmma::mma_sync(c, a, b, c);
\`\`\`

其中 \`c\` 被初始化为全零，且首次出现就表明它同时也是输出。这样的代码可能会被
[\`nvcc\`](/gpu-glossary/host-software/nvcc)编译成
[PTX](/gpu-glossary/device-software/parallel-thread-execution)中间表示：

\`\`\`ptx
wmma.mma.sync.aligned.col.row.m16n16k16.f32.f32 {%f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9}, {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9}, {%r10, %r11, %r12, %r13, %r14, %r15, %r16, %r17}, {%f1, %f1, %f1, %f1, %f1, %f1, %f1, %f1};
\`\`\`

然后最终由 \`ptxas\` 编译成
[SASS](/gpu-glossary/device-software/streaming-assembler)：

\`\`\`sass
HMMA.1688.F32 R20, R12, R11, RZ   // 1
HMMA.1688.F32 R24, R12, R17, RZ   // 2
HMMA.1688.F32 R20, R14, R16, R20  // 3
HMMA.1688.F32 R24, R14, R18, R24  // 4
\`\`\`

每条 \`HMMA\` 指令的操作数可以按顺序读作 \`D = A @ B + C\`。例如，指令 3 用
[寄存器](/gpu-glossary/device-hardware/register-file) 20 作为输出 \`D\`，用寄存器
14 和 16 分别作为输入 \`A\` 和 \`B\`，并复用寄存器 20 作为输入 \`C\`，从而完成
\`C += A @ B\` 的计算。

该程序把完整的 16×16 方阵乘法划分为四条独立指令，每条指令本身都是一次 16×8
矩阵与 8×8 矩阵的乘法。同理，运行大规模矩阵乘法的程序也必须把工作拆解成
更小的矩阵乘法，比如我们正在分析的 \`mma_sync\` 调用所执行的 16×16 方阵乘法。
下面我们逐步来看这个程序。

![Tensor Core 中 C = A @ B 的 MMA 寄存器使用情况。R11、R17、R16 和 R18 寄存器分别在指令 1、2、3 和 4 中使用。详情见周边文字。](themed-image://tensor-core-mma.svg)

前两条指令计算输入 \`a\`（来自 \`R12\`）的前八列与输入 \`b\`（来自 \`R11\` 和 \`R17\`）
的前八行的矩阵乘法，产生一个 16×16 矩阵，存放在 \`R20\` 和 \`R24\` 中。这有点像
一种“外积”：一个高瘦矩阵乘以一个矮宽矩阵。（\`RZ\` 是一个特殊用途的“寄存器”，
其中存放的值是 \`Z\`ero，也就是零。）

后两条指令为 \`a\` 的第二八列和 \`b\` 的第二八行计算类似的“外积”，并与前两条指令
的输出累加，得到 \`c\` 中的最终值。

换个说法：在 B 的八行中取八列的一个块内，以及 A 的一整列内，若干次乘法与加法
在 Tensor Core 中相对于指令并发进行，从而实现一次矩阵乘法。每条指令处理给定
B 行块与列块下 A 的所有 \`m\` 行。它们合起来完成整个矩阵乘法。

如果你想深入了解，可以研究 [Godbolt 上的这份编译器输出](https://godbolt.org/z/e6cqn8491)。
请注意，这还远远不是使用 Tensor Core 的
[利用率最大化](https://modal.com/blog/gpu-utilization-guide)矩阵乘法！关于这一点，
可参见 [Pranjal Shandkar 的这份工作日志](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)。

要用纯 [CUDA C++](/gpu-glossary/host-software/cuda-c)为 Hopper 和 Blackwell 的
Tensor Core 编程以获得最大性能是不可能的，而需要在计算和内存两方面都使用
[PTX](/gpu-glossary/device-software/parallel-thread-execution)内建函数。通常
更推荐改用现成的内核库（如
[cuBLAS（CUDA Basic Linear Algebra Subroutines）](/gpu-glossary/host-software/cublas)）
或更高层的内核编程接口（如
[CUTLASS（CUDA Templates for Linear Algebra Subroutines）](/gpu-glossary/host-software/cutlass)），
在 C++ 中使用，或在 Python 中使用
[CuTe DSL](/gpu-glossary/host-software/cute-dsl)。

Tensor Core 比
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)体积大得多、数量少得多。
一颗 H100 SXM5 每个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)只有四个 Tensor Core，
即每个 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)一个，却有数百个
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)。Tensor Core 是
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)的主要生产者和消费者。

Tensor Core 在 V100 GPU 中首次引入，这标志着 NVIDIA GPU 在适配大型神经网络
工作负载方面的一次重大改进。更多内容参见
[介绍 V100 的 NVIDIA 白皮书](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。

Tensor Core 的内部结构未知，而且很可能从
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
到
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
都有所不同。人们通常假设它们是像 TPU 那样的脉动阵列，但微基准测试文献中
尚无定论。
`,english:`Tensor Core`,intuition:`将一整块矩阵乘加作为合作任务，能够把取指与控制成本分摊到更多乘加运算上。`,mechanism:`逻辑操作为 D=A×B+C。线程协作持有矩阵片段，PTX 的矩阵操作再映射到特定架构的机器指令。`,pitfall:`不要把教学中的逐元素累加当成真实 Tensor Core 内部电路；其内部结构不能随意认定为脉动阵列。`,practice:`优先使用 cuBLAS、CUTLASS 等经过调优的实现，并核实输入精度、布局和对齐。`},{id:`tensor-memory-accelerator`,path:`device-hardware/tensor-memory-accelerator.md`,title:` Tensor 内存加速器`,group:`device-hardware`,experiment:`memory`,related:[`streaming-multiprocessor-architecture`,`gpu-ram`,`streaming-multiprocessor`,`global-memory`,`shared-memory`,`l1-data-cache`,`registers`,`register-file`,`register-pressure`,`cuda-core`,`arithmetic-bandwidth`,`thread`,`warp`,`thread-block`,`tensor-memory`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://arxiv.org/abs/2501.12084v1`,`https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是 Tensor 内存加速器？
abbreviation: TMA
---

Tensor 内存加速器是 Hopper 和 Blackwell
[架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)GPU
中的专用硬件，用于加速对
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中多维数组的访问。

![H100 [流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的内部架构。注意 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)底部的 Tensor 内存加速器，由四个子单元共享。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

TMA 把数据从
[全局内存](/gpu-glossary/device-software/global-memory)/[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)
加载到
[共享内存](/gpu-glossary/device-software/shared-memory)/[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)，
完全绕开
[寄存器](/gpu-glossary/device-software/registers)/[寄存器堆](/gpu-glossary/device-hardware/register-file)。

TMA 的第一个优势来自减少其他计算与内存资源的使用。TMA 硬件为批量仿射内存访问
计算地址，即为许多个基址和偏移量并发计算形如 \`addr = width * base + offset\` 的
地址，而这类访问正是数组最常见的访问形式。把这项工作卸载给 TMA 节省了
[寄存器堆](/gpu-glossary/device-hardware/register-file)中的空间，降低了
“[寄存器压力](/gpu-glossary/perf/register-pressure)”，也减少了对
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)所提供的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的需求。对于对二维及以上
数组进行的大容量（KB 级）访问，这种节省更为显著。

TMA 的第二个优势来自 TMA 拷贝的异步执行模型。单个
[CUDA 线程](/gpu-glossary/device-software/thread)可以触发一次大规模拷贝，然后
重新汇合到它的 [warp](/gpu-glossary/device-software/warp)上执行其他工作。
这些[线程](/gpu-glossary/device-software/thread)以及同一
[线程块](/gpu-glossary/device-software/thread-block)中的其他线程随后可以
异步检测 TMA 拷贝的完成并对结果进行操作（如同生产者—消费者模型）。

详情参见
[Luo 等人的 Hopper 微基准测试论文](https://arxiv.org/abs/2501.12084v1)中关于 TMA
的章节，以及
[NVIDIA Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator)。

请注意，尽管名字如此，Tensor 内存加速器并不会加速那些使用
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)的操作。
`,english:`Tensor Memory Accelerator · TMA`,intuition:`搬一整箱货物时，让专用搬运器算地址，比每个工人各自搬一个元素更省事。`,mechanism:`Hopper 起 TMA 可异步搬运多维 tensor，global 与 shared 之间的传输绕过寄存器；完成后通过相应同步机制消费数据。`,pitfall:`TMA 不等于 Tensor Memory；发出异步复制不代表数据已经可以使用。`,practice:`用生产者消费者流水线重叠搬运和计算，并正确配置 tensor map 与完成屏障。`},{id:`tensor-memory`,path:`device-hardware/tensor-memory.md`,title:` Tensor 内存`,group:`device-hardware`,experiment:`tensor`,related:[`streaming-multiprocessor`,`tensor-core`,`warpgroup`,`warp`,`registers`,`shared-memory`,`cuda-device-architecture`,`parallel-thread-execution`,`tensor-memory-accelerator`,`l1-data-cache`],links:[`https://modal.com/blog/introducing-b200-h200`,`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72720/`],headings:[],images:[],markdown:`---
title: 什么是 Tensor 内存？
---

Tensor 内存是某些 GPU（如 [B200](https://modal.com/blog/introducing-b200-h200)）
的[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
一种专用内存，用于存放
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的输入和输出。

Tensor 内存的访问受到严格限制。数据必须由一个
[warpgroup](/gpu-glossary/device-software/warpgroup)中的四个
[warp](/gpu-glossary/device-software/warp)集体搬移，而且它们只能在 Tensor 内存
与[寄存器](/gpu-glossary/device-software/registers)之间按特定模式搬移、把
[共享内存](/gpu-glossary/device-software/shared-memory)写入 Tensor 内存，或者
向[Tensor Core](/gpu-glossary/device-hardware/tensor-core)发出矩阵乘加（MMA）
指令并令其将 Tensor 内存用作特定操作数。所谓“统一计算”
[设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)，也不过
如此！

具体来说，对于用 Tensor 内存的 \`tcgen05.mma\`
[并行线程执行](/gpu-glossary/device-software/parallel-thread-execution)指令计算
\`D += A @ B\`，“accumulator”矩阵 \`D\` _必须_位于 Tensor 内存中，左侧矩阵 \`A\`
_可以_位于 Tensor 内存或[共享内存](/gpu-glossary/device-software/shared-memory)
中，而右侧矩阵 B 则_必须_位于
[共享内存](/gpu-glossary/device-software/shared-memory)中，而不是 Tensor
内存。这很复杂，但并非随意为之——在矩阵乘法中，累加器的访问频率比矩阵块
更高，因此从专用硬件中获益更多，例如
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)与 Tensor 内存之间更短、
更简单的连线。请注意，这些矩阵没有一个位于
[寄存器](/gpu-glossary/device-software/registers)中。

注意：Tensor 内存与
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)
并无直接关系，后者加载数据到
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中。粗略地说，数据
只有在执行[Tensor Core](/gpu-glossary/device-hardware/tensor-core)操作之后才会
从该缓存移入 Tensor 内存，并且之后还会被显式移出以进行后处理，例如神经网络中
矩阵乘法之后的非线性运算。

关于 Tensor 内存及其在矩阵乘法中的使用模式，详见
[GTC 2025 的《用 CUTLASS 编程 Blackwell Tensor Core》演讲](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72720/)。
`,english:`Tensor Memory · TMEM`,intuition:`矩阵累加器被反复读写，给它一块专用的近距离存储，可以减轻通用寄存器的负担。`,mechanism:`Blackwell 的 tcgen05 指令使用受限的 Tensor Memory 访问模式，累加器位置和 A/B 操作数位置有专门约束。`,pitfall:`TMEM 是 Blackwell 相关的专用存储，不是 Hopper TMA，也不是所有 GPU 都有。`,practice:`设计 Blackwell GEMM 时分别规划 shared memory、TMEM 和寄存器生命周期。`},{id:`texture-processing-cluster`,path:`device-hardware/texture-processing-cluster.md`,title:`纹理处理簇`,group:`device-hardware`,experiment:`architecture`,related:[`streaming-multiprocessor`,`streaming-multiprocessor-architecture`,`cuda-programming-model`,`memory-hierarchy`,`thread-hierarchy`,`tensor-core`,`parallel-thread-execution`,`streaming-assembler`],links:[],headings:[],images:[],markdown:`---
title: 什么是纹理处理簇？
abbreviation: TPC
---

纹理处理簇（TPC）是一对相邻的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)。

在 Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
之前，TPC 并没有映射到
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)或
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的任何层级。

Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中的第五代 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)新增了
[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的“CTA 对”
层级，它映射到 TPC 上。许多 \`tcgen05\`
[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令包含一个
\`.cta_group\` 字段，可以使用单个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)（\`.cta_group::1\`），
或者使用一个 TPC 中的两个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)（\`::2\`），它们分别
映射到 \`MMA\` 等
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)指令的
\`1SM\` 和 \`2SM\` 变体。
`,english:`Texture Processing Cluster · TPC`,intuition:`相邻 SM 还会组成更高层的硬件分组，TPC 在本文语境中组织一对 SM。`,mechanism:`Blackwell 的部分 tcgen05 操作可以选择 cta_group::1 或 ::2，对应单 SM 或配对 SM 的协作范围。`,pitfall:`不能把任意两个线程块都视为合法 CTA 对，也不能将此特性外推到旧架构。`,practice:`使用 2SM 矩阵指令前核实 CTA 配对、同步和集群启动约束。`},{id:`warp-scheduler`,path:`device-hardware/warp-scheduler.md`,title:` warp 调度器`,group:`device-hardware`,experiment:`scheduling`,related:[`streaming-multiprocessor`,`thread`,`warp`,`latency-hiding`,`registers`,`register-file`,`l1-data-cache`,`shared-memory`,`cooperative-thread-array`,`warp-execution-state`],links:[`https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf`,`https://www.researchgate.net/publication/220938995_The_Effect_of_Context_Switches_on_Cache_Performance`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#maximize-memory-throughput`],headings:[],images:[`gh100-sm.svg`],markdown:`---
title: 什么是 warp 调度器？
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
warp 调度器决定每个时钟周期执行哪一组[线程](/gpu-glossary/device-software/thread)。

![H100 SM 的内部架构。warp 调度器和分发单元以橙色显示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

这些[线程](/gpu-glossary/device-software/thread)组称为
[warp](/gpu-glossary/device-software/warp)，它们以每时钟周期为单位被换出——
大约一纳秒——这很像 CPU 中同步多线程（“超线程”）的细粒度线程级并行，但
规模要大得多。warp 调度器一旦发现其指令的操作数可用，就能在大量并发任务
之间快速切换，这一能力是 GPU
[延迟隐藏](/gpu-glossary/perf/latency-hiding)能力的关键。

由于需要保存一个线程的上下文并恢复另一个线程的上下文，完整的 CPU 线程上下文
切换要耗费几百到几千个时钟周期（比起纳秒，更接近微秒）。此外，CPU 上的上下文
切换会降低局部性，通过提高缓存未命中率进一步降低性能（参见
[Mogul 与 Borg，1991](https://www.researchgate.net/publication/220938995_The_Effect_of_Context_Switches_on_Cache_Performance)）。

由于每个[线程](/gpu-glossary/device-software/thread)都有自己私有的
[寄存器](/gpu-glossary/device-software/registers)，这些寄存器从
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)中分配，因此 GPU 上的
上下文切换不需要任何数据搬运来保存或恢复上下文。

又因为 GPU 上的 [L1 缓存](/gpu-glossary/device-hardware/l1-data-cache)完全可以
由程序员管理，并且在被一起调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[warp](/gpu-glossary/device-software/warp)之间
[共享](/gpu-glossary/device-software/shared-memory)（见
[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)），
GPU 上的上下文切换对缓存命中率的影响要小得多。关于程序员管理的缓存与硬件
管理的缓存在 GPU 中的相互作用，详见
[CUDA C 编程指南的“最大化内存吞吐量”一节](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#maximize-memory-throughput)。

warp 调度器还负责管理
[warp 的执行状态](/gpu-glossary/perf/warp-execution-state)。
`,english:`Warp Scheduler`,intuition:`一个任务等材料时，派工员立即给另一个准备好的任务发指令，让执行单元继续工作。`,mechanism:`调度器从驻留 warp 中筛出操作数、屏障及执行资源均满足条件的 eligible warp，再选择其中的 warp 发射指令。线程上下文已保留在寄存器中，无需做 CPU 式上下文搬运。`,pitfall:`驻留不代表就绪，就绪也不保证当前周期被选中；教学单发射模型不等于 H100 的完整四调度器结构。`,practice:`比较不同 warp 数与等待周期下的发射空档，区分延迟隐藏和真正降低访问延迟。`},{id:`device-software`,path:`device-software.md`,title:`设备软件`,group:`device-software`,experiment:`kernel`,related:[],links:[],headings:[],images:[],markdown:`---
title: 设备软件
---

这些术语和技术用于在 GPU 上运行的软件，也就是 NVIDIA 术语中的
“设备”。
`,english:`编程与执行`,intuition:`先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`},{id:`compute-capability`,path:`device-software/compute-capability.md`,title:`计算能力`,group:`device-software`,experiment:`compilation`,related:[`parallel-thread-execution`,`nvcc`,`streaming-multiprocessor-architecture`,`streaming-assembler`,`streaming-multiprocessor`],links:[`https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target`,`https://semver.org/`,`https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#virtual-architectures`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html`],headings:[],images:[],markdown:`---
title: 什么是计算能力？
---

[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)指令集中的指令只与特定的物理 GPU 兼容。用来把物理 GPU 的细节从指令集和[编译器](/gpu-glossary/host-software/nvcc)中抽象出来的版本系统称为“计算能力”。

大多数计算能力版本号由两部分组成：主版本号和次版本号。NVIDIA 承诺按照[洋葱层](https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target)模型，在主版本和次版本两个维度上都提供向前兼容性（旧的 [PTX](/gpu-glossary/device-software/parallel-thread-execution)代码可以在新的 GPU 上运行）。

从 Hopper 开始，NVIDIA 引入了额外的版本后缀，即 \`9.0a\` 中的 \`a\`，它包含一些偏离洋葱模型的特性：即使在同一主版本内，其未来兼容性也无法保证。

从 Blackwell 开始，NVIDIA 又引入了另一种版本后缀，即 \`10.0f\` 中的 \`f\`，它同样偏离洋葱模型，并且更接近 [SemVer](https://semver.org/)：跨次版本保证兼容，但不保证跨主版本兼容。

编译 [PTX](/gpu-glossary/device-software/parallel-thread-execution)时的目标计算能力可以在调用 \`nvcc\`（[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）时指定。默认情况下，编译器还会针对匹配的[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)生成经过优化的 [SASS](/gpu-glossary/device-software/streaming-assembler)。[\`nvcc\`](/gpu-glossary/host-software/nvcc)的[文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#virtual-architectures)把计算能力称为“虚拟 GPU 架构”，与之相对的是由 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本所表达的“物理 GPU 架构”。

每个计算能力版本的技术规格可以在 [NVIDIA CUDA C 编程指南的计算能力章节](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)中找到。
`,english:`Compute Capability`,intuition:`软件需要一份机器能力清单，来判断哪些指令可以使用，以及能否在后续 GPU 上编译执行。`,mechanism:`虚拟目标描述 PTX 所需能力，驱动根据实际 GPU 生成机器代码；a 与 f 后缀具有不同的兼容范围。`,pitfall:`计算能力不是 GPU 跑分；PTX 前向兼容也不意味着所有特殊后缀都保证未来兼容。`,practice:`部署时同时检查驱动支持的 PTX 版本、目标计算能力及架构专属特性。`},{id:`cooperative-thread-array`,path:`device-software/cooperative-thread-array.md`,title:`协作线程数组`,group:`device-software`,experiment:`kernel`,related:[`cuda-programming-model`,`thread-block`,`streaming-multiprocessor`,`parallel-thread-execution`,`streaming-assembler`,`warp`,`thread`,`shared-memory`,`l1-data-cache`,`global-memory`,`occupancy`,`register-file`,`nvcc`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是协作线程数组？
---

![协作线程数组对应于 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中线程块层级结构的[线程块](/gpu-glossary/device-software/thread-block)层级。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

协作线程数组（CTA）是被调度到同一个[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上的一组线程。CTA 是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程块](/gpu-glossary/device-software/thread-block)在 [PTX](/gpu-glossary/device-software/parallel-thread-execution)/[SASS](/gpu-glossary/device-software/streaming-assembler)中的实现。CTA 由一个或多个 [warp](/gpu-glossary/device-software/warp)组成。

程序员可以指挥一个 CTA 内的[线程](/gpu-glossary/device-software/thread)彼此协作。由程序员管理的[共享内存](/gpu-glossary/device-software/shared-memory)位于各个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中，使这种协作速度很快。与同一 CTA 内的线程不同，不同 CTA 中的线程无法通过屏障相互协作，而必须通过[全局内存](/gpu-glossary/device-software/global-memory)来协作，例如借助原子更新指令。由于运行时 CTA 的调度由驱动控制，CTA 的执行顺序是不确定的，让一个 CTA 阻塞在另一个 CTA 上很容易导致死锁。

单个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上能够调度的 CTA 数量决定了[可达占用率](/gpu-glossary/perf/occupancy)，并取决于若干因素。根本上，[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的资源是有限的——[寄存器堆](/gpu-glossary/device-hardware/register-file)中的行、供 [warp](/gpu-glossary/device-software/warp)使用的“槽位”、[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中的[共享内存](/gpu-glossary/device-software/shared-memory)字节数——而每个 CTA 在被调度到某个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上时，都会占用其中一定数量的资源（在[编译](/gpu-glossary/host-software/nvcc)时计算得出）。
`,english:`Cooperative Thread Array · CTA`,intuition:`必须共享工作台和等待彼此的工人，要放在同一个车间；CTA 是这种协作线程集合。`,mechanism:`CTA 对应编程模型中的 thread block，驻留在一个 SM，内部可共享内存并进行块内屏障同步。`,pitfall:`普通线程块之间不能用 __syncthreads 同步；自旋等待其他块可能死锁。`,practice:`把紧密协作的数据分块放在 CTA 内，跨块阶段通过 kernel 边界或合法同步协议协调。`},{id:`cuda-programming-model`,path:`device-software/cuda-programming-model.md`,title:` CUDA 编程模型`,group:`device-software`,experiment:`kernel`,related:[`cuda-device-architecture`,`cuda-software-platform`,`thread-hierarchy`,`thread-block`,`thread-block-grid`,`memory-hierarchy`,`shared-memory`,`l1-data-cache`,`device-hardware`,`streaming-multiprocessor`,`cuda-c`,`parallel-thread-execution`,`streaming-assembler`,`cooperative-thread-array`],links:[`https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/#a-scalable-programming-model`,`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/`],headings:[],images:[`cuda-programming-model.svg`,`wave-scheduling.svg`],markdown:`---
title: 什么是 CUDA 编程模型？
---

CUDA 编程模型是一种用于给大规模并行处理器编程的编程模型。

CUDA 是 _Compute Unified Device Architecture_ 的缩写。视语境而定，“CUDA”可以指多个
不同的东西：一种[高层设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)、
面向采用该设计的架构的并行编程模型，或者一个把这种编程模型加入 C 等高层语言的
[软件平台](/gpu-glossary/host-software/cuda-software-platform)。

CUDA 的愿景在
[Lindholm 等，2008](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
的白皮书中阐述。我们强烈推荐这篇论文，它也是 NVIDIA 文档中许多论断、图表乃至特定
说法的最初来源。

本文聚焦于 CUDA _编程模型_。

根据 [NVIDIA CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#a-scalable-programming-model)，
CUDA 编程模型中有三个关键抽象：

- [**线程组层级结构**](/gpu-glossary/device-software/thread-hierarchy)。
  程序以线程为单位执行，但可以引用嵌套层级结构中的线程组，从
  [块](/gpu-glossary/device-software/thread-block)到
  [网格](/gpu-glossary/device-software/thread-block-grid)。
- [**内存层级结构**](/gpu-glossary/device-software/memory-hierarchy)。
  层级结构中每一层的线程组都有一个可用于组内通信的内存资源。访问内存层级结构的
  [最底层](/gpu-glossary/device-software/shared-memory)应当
  [几乎和执行一条指令一样快](/gpu-glossary/device-hardware/l1-data-cache)。
- **屏障同步**。线程组可以借助屏障来协调执行。

执行层级结构与内存层级结构，以及它们到
[设备硬件](/gpu-glossary/device-hardware)的映射，概括在下面的图中。

![左：CUDA 编程模型的抽象线程组层级结构与内存层级结构。右：实现这些抽象的对应硬件。改编自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/) 以及 NVIDIA [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model) 中的图示。](themed-image://cuda-programming-model.svg)

这三种抽象结合起来，鼓励以这样一种方式来表达程序：随着 GPU 设备的并行执行资源
扩展，程序能够透明地随之扩展。

说得尖锐一些：这种编程模型阻止程序员写出这样的程序——面向 NVIDIA 的
[采用 CUDA 架构](/gpu-glossary/device-hardware/cuda-device-architecture)的 GPU 编写，
但当程序的用户买了新的 NVIDIA GPU 后程序却没有变快。

例如，CUDA 程序中的每个[线程块](/gpu-glossary/device-software/thread-block)内部都能
紧密协调，但块之间的协调是受限的。这确保了各块封装的是程序中可并行的部分，并且
可以按任意顺序被调度——用计算机体系结构的术语说，程序员把这种并行性“暴露”给编译器
和硬件。当程序在拥有更多调度单元（具体来说，更多
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)）的新 GPU 上执行
时，就有更多的块可以并行执行。

![一个包含八个[块](/gpu-glossary/device-software/thread-block)的 CUDA 程序，在有两个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 的 GPU 上需要四个顺序步骤（wave）才能跑完，而在有双倍 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 的 GPU 上只需一半的步骤。改编自 [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)。](themed-image://wave-scheduling.svg)

CUDA 编程模型的这些抽象，是以对高层 CPU 编程语言的扩展形式提供给程序员的，比如
[C++ 的 CUDA C++ 扩展](/gpu-glossary/host-software/cuda-c)。该编程模型在软件中由一套
指令集架构[（并行线程执行，即 PTX）](/gpu-glossary/device-software/parallel-thread-execution)
和一门低级汇编语言
[（流汇编器，即 SASS）](/gpu-glossary/device-software/streaming-assembler)实现。例如，
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的
[线程块](/gpu-glossary/device-software/thread-block)层级，就是在这些语言中通过
[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)实现的。
`,english:`CUDA Programming Model`,intuition:`将大任务拆成彼此独立的小组，每组内部协作，就能在不同规模 GPU 上运行同一程序。`,mechanism:`三个核心抽象是线程层级、内存层级和屏障同步。程序声明并行性，由运行时与硬件映射到 SM。`,pitfall:`软件层级不是物理芯片结构，线程不固定绑定 CUDA Core。`,practice:`保证线程块顺序任意时结果依然正确，再增加共享内存复用。`},{id:`cuda-tile-programming-model`,path:`device-software/cuda-tile-programming-model.md`,title:` CUDA Tile 编程模型`,group:`device-software`,experiment:`tensor`,related:[`cuda-programming-model`,`thread-hierarchy`,`memory-hierarchy`,`thread`,`cuda-c`,`parallel-thread-execution`,`cuda-device-architecture`,`streaming-multiprocessor`,`cuda-core`,`streaming-multiprocessor-architecture`,`arithmetic-bandwidth`,`tensor-core`,`warp`,`cute`,`cutile-basic`],links:[`https://docs.nvidia.com/cuda/tile-ir/latest/sections/prog_model.html`,`https://docs.nvidia.com/cuda/cutile-python/quickstart.html`,`https://github.com/nvlabs/cutile-rs`],headings:[],images:[],markdown:`---
title: "什么是 CUDA Tile 编程模型？"
---

CUDA Tile 编程模型是一种面向 NVIDIA GPU 的基于 tile 的编程模型。

传统的 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)向用户
程序暴露了一个[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)和一个
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)：用户程序接收指针，并发
地执行以修改这些指针所指向的内存。同一条指令会并行发射给多个
[线程](/gpu-glossary/device-software/thread)，因此这种编程模型是一种
“单指令多线程”（SIMT）编程模型。例如，
[CUDA C/C++](/gpu-glossary/host-software/cuda-c)以及面向 NVIDIA GPU 的前 CUDA Tile
程序所用的 [PTX](/gpu-glossary/device-software/parallel-thread-execution) IR，采用的
都是这种编程模型。

这种编程模型是为一种[“统一”的硬件基底](/gpu-glossary/device-hardware/cuda-device-architecture)
定义的——这正是 "CUDA" 中的 "U"。也就是说，由同构的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)和同构的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)实现绝大多数操作，而不是像 CUDA
之前图形编程中普遍那样，由异构编程的专用核心组成设备。

这种编程模型并不适合采用最新
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)的 GPU，
因为那里绝大部分[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)都在
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)中。Tensor Core 只能执行矩阵
乘法，必须用[线程](/gpu-glossary/device-software/thread)级别的指令和异步方式编程，
而不是编程其余硬件时所用的 [warp](/gpu-glossary/device-software/warp)级别异步。

在 CUDA Tile 编程模型中，程序是在 _tile-kernel_ 这一层级上表达的，它是程序的一种
实例，跨一个 _tile block_ 网格并发运行，每个 tile block 都是一条执行线程。在理想
情况下，tile-kernel 操作的是 _结构化指针_，它把一个指针与关于数组的信息结合起来：
数组的总范围（shape）和访问模式（stride）。注意这与
[CuTe](/gpu-glossary/host-software/cute) 中针对 \`Layout\` 和 \`Tensor\` 的类型系统十分
相似。

与 CUDA C/C++ 和 PTX IR 中传统的 "CUDA SIMT" 一样，这种编程模型由高层语言和一种
中间表示共享——在这里是
[Tile IR](https://docs.nvidia.com/cuda/tile-ir/latest/sections/prog_model.html)。

在本文写作时（2026 年年中），CUDA Tile 编程模型还很新，它将在多大程度上取代现有的
"CUDA SIMT" 编程模型尚不清楚。CUDA Tile 编程模型目前可通过
[cuTile Python](https://docs.nvidia.com/cuda/cutile-python/quickstart.html) 使用。它也
以实验形式通过 [cuTile BASIC](/gpu-glossary/host-software/cutile-basic) 和
[cuTile Rust](https://github.com/nvlabs/cutile-rs) 提供。
`,english:`CUDA Tile Programming Model`,intuition:`如果真正关心的是一块张量的变换，直接描述 tile 比逐个安排线程更接近问题本身。`,mechanism:`tile-kernel 操作结构化张量及 shape、stride 等信息，编译器再决定更底层的线程、访存和指令映射。`,pitfall:`Tile 编程模型与 CuTe DSL 有相似抽象，但它们不是同一个 API 或同一种 IR。`,practice:`核实所用编程工具的后端和硬件支持，保留必要的布局与边界信息。`},{id:`global-memory`,path:`device-software/global-memory.md`,title:`全局内存`,group:`device-software`,experiment:`memory`,related:[`cuda-programming-model`,`memory-hierarchy`,`gpu-ram`,`thread-hierarchy`,`thread-block-grid`,`thread`,`cooperative-thread-array`,`cuda-driver-api`,`cuda-runtime-api`,`cuda-c`,`kernel`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`,`https://www.cudahandbook.com/`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是全局内存？
---

![全局内存是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最高层级。它存放在 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

作为 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的一部分，[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的每一层都可以访问[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与之对应的内存。这部分内存可用于协调与通信，并且由程序员管理（而不是由硬件或运行时管理）。

该内存层级结构的最高层就是全局内存。全局内存的作用域和生命周期都是“全局”的。也就是说，[线程块网格](/gpu-glossary/device-software/thread-block-grid)中的每个[线程](/gpu-glossary/device-software/thread)都可以访问它，而它的生命周期与程序的执行时间一样长。

与 CPU 内存一样，对全局内存中数据结构的访问可以用原子指令在所有访问者之间同步。在[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)内部，访问的同步可以更加紧密，例如使用屏障。

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的这一层通常实现在 GPU 的内存（[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)）中，并由主机使用 [CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)或 [CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)提供的内存分配器来分配。

遗憾的是，“global”这一术语与 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)中的 \`__global__\` 关键字相冲突：后者标注的是在主机上启动、在设备上运行的函数（[内核](/gpu-glossary/device-software/kernel)），而全局内存只存在于设备上。CUDA 早期的架构师 Nicholas Wilt 在他的《[_CUDA Handbook_](https://www.cudahandbook.com/)》中诙谐地指出，这一命名是“为了最大限度地让开发者困惑”而做出的。
`,english:`Global Memory`,intuition:`所有工作组都能访问的大仓库，提供跨线程块的数据交换和较长的存储生命周期。`,mechanism:`全局地址空间通常由设备 DRAM 支撑，通过主机 API 分配。并发访问的可见性和顺序要由正确的同步协议保证。`,pitfall:`__global__ 标记 kernel，不是全局内存变量；可访问不等于无竞争。`,practice:`合并访问权重和 KV 数据，使用原子或独立阶段处理共享输出。`},{id:`kernel`,path:`device-software/kernel.md`,title:` CUDA 内核`,group:`device-software`,experiment:`kernel`,related:[`cuda-programming-model`,`thread-block-grid`,`thread`,`thread-hierarchy`,`streaming-multiprocessor`,`memory-hierarchy`,`global-memory`,`cuda-c`,`registers`,`cuda-core`,`arithmetic-bandwidth`,`gpu-ram`,`memory-bandwidth`,`arithmetic-intensity`,`shared-memory`,`thread-block`,`tensor-core`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`,`https://www.amazon.com/dp/0323912311`,`https://modal.com/blog/gpu-utilization-guide`,`https://siboehm.com/articles/22/CUDA-MMM`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是 CUDA 内核？
---

![在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，一次内核启动对应一个[线程块网格](/gpu-glossary/device-software/thread-block-grid)。改编自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/) 以及 NVIDIA [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model) 中的图示。](themed-image://cuda-programming-model.svg)

内核是 [CUDA](/gpu-glossary/device-software/cuda-programming-model) 代码中程序员
通常编写和组合的单元，类似于面向 CPU 的语言中的过程或函数。

与过程不同，内核只被调用（“启动”）一次、也只返回一次，但会被执行许多次，由若干
[线程](/gpu-glossary/device-software/thread)各执行一次。这些执行通常是并发的（其执行
顺序是非确定性的）且是并行的（它们同时发生在不同的执行单元上）。

执行一个内核的所有线程被组织为一个内核网格——也就是
[线程块网格](/gpu-glossary/device-software/thread-block-grid)，是
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的最高层级。内核网格
在多个[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上执行，
因此以整个 GPU 的规模运作。[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)
中与之对应的一层是[全局内存](/gpu-glossary/device-software/global-memory)。

在 [CUDA C++](/gpu-glossary/host-software/cuda-c)中，内核在由主机调用时接收指向设备上
[全局内存](/gpu-glossary/device-software/global-memory)的指针，并且不返回任何值——它们
只是修改内存。

为了让读者对 CUDA 内核编程有个直观感受，下面我们来讲解 CUDA 内核的
“hello world”——两个方阵 \`A\` 和 \`B\` 的矩阵乘法的两种实现。这两种实现的差别在于它们如何把
教科书式的矩阵乘法算法映射到[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)
和[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)上。

在最简单的实现中（灵感来自
[Programming Massively Parallel Processors](https://www.amazon.com/dp/0323912311)
（第 4 版，图 3.11）），每个[线程](/gpu-glossary/device-software/thread)完成计算输出矩阵
中一个元素的全部工作——依次把 \`A\` 的某一行（\`row\`）和 \`B\` 的某一列（\`col\`）的每个
元素载入[寄存器](/gpu-glossary/device-software/registers)，将成对的元素相乘，把结果
累加，再把总和写回[全局内存](/gpu-glossary/device-software/global-memory)。

\`\`\`cpp
__global__ void mm(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
\`\`\`

在这个内核中，每个[线程](/gpu-glossary/device-software/thread)每从
[全局内存](/gpu-glossary/device-software/global-memory)读取一次，就做一次浮点运算
（FLOP）：一次乘法和一次加法；一次从 \`A\` 加载和一次从 \`B\` 加载。你绝不会这样
[用满整个 GPU](https://modal.com/blog/gpu-utilization-guide)，因为
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)以 FLOP/s 计的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)远高于[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)
与 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)之间的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

我们可以把该算法中的工作更细致地映射到[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)
和[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)上，从而提高
[FLOP 与内存操作之比](/gpu-glossary/perf/arithmetic-intensity)。在下面的“分块”矩阵
乘法内核中（灵感来自
[Programming Massively Parallel Processors](https://www.amazon.com/dp/0323912311)
第 4 版的图 5.9），我们把 \`A\` 和 \`B\` 的子矩阵加载映射到
[共享内存](/gpu-glossary/device-software/shared-memory)，把 \`C\` 的子矩阵计算映射到
[线程块](/gpu-glossary/device-software/thread-block)。

\`\`\`cpp
#define TILE_WIDTH 16

__global__ void mm(float* A, float* B, float* C, int N) {

    // 在共享内存（“smem”）中声明变量
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    float c_output = 0;
    for (int m = 0; m < N/TILE_WIDTH; ++m) {

        // 每个线程从全局内存加载 A 的一个元素和 B 的一个元素到 smem
        As[threadIdx.y][threadIdx.x] = A[row * N + (m * TILE_WIDTH + threadIdx.x)];
        Bs[threadIdx.y][threadIdx.x] = B[(m * TILE_WIDTH + threadIdx.y) * N + col];

        // 我们等到 16x16 块中的所有线程都完成加载到 smem
        // 此时其中包含两个 16x16 的 tile
        __syncthreads();

        // 然后我们遍历内层维度，
        // 对每次从全局内存的加载执行 16 次乘法和 16 次加法
        for (int k = 0; k < TILE_WIDTH; ++k) {
            c_output += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        // 等待所有线程完成计算
        // 然后才开始把下一个 tile 加载到 smem
        __syncthreads();
    }
    C[row * N + col] = c_output;
}
\`\`\`

对于外层循环的每次迭代（它加载两个元素），一个线程要执行内层循环的 16 次迭代
（每次迭代做一次乘法和一次加法），即每次全局内存读取对应 16 个 FLOP。

这与一个充分优化的矩阵乘法内核相比仍然相去甚远。
[Anthropic 的 Si Boehm 写的这份工作日志](https://siboehm.com/articles/22/CUDA-MMM)
详细介绍了进一步提高 FLOP 与内存读取之比的优化，以及如何让算法更紧密地映射到硬件
上。我们的内核与他的 Kernel 1 和 Kernel 3 相似；该工作日志一共覆盖了十个内核。

该工作日志和本文只考虑为在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)上执行
而编写的内核。绝对最快的矩阵乘法内核实际上运行在
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)上，后者的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)要高得多。
`,english:`CUDA Kernel`,intuition:`一次派工发出同一个程序，由许多拥有不同编号的线程分别处理不同数据。`,mechanism:`主机启动 kernel 得到 grid，grid 内含 blocks，block 内线程组成 warp。启动通常异步，结果写回设备内存。`,pitfall:`Kernel 是 GPU 函数，不是 Linux 内核；完成启动 API 不代表 GPU 已完成。`,practice:`通过全局索引与边界检查正确处理任意 N，并使用事件测量设备执行时间。`},{id:`memory-hierarchy`,path:`device-software/memory-hierarchy.md`,title:` CUDA 内存层级结构`,group:`device-software`,experiment:`memory`,related:[`cuda-programming-model`,`shared-memory`,`global-memory`,`l1-data-cache`,`gpu-ram`,`thread-hierarchy`,`thread`,`thread-block-grid`,`thread-block`,`streaming-multiprocessor`,`register-file`,`tensor-core`,`parallel-thread-execution`,`streaming-assembler`,`arithmetic-intensity`,`perf`,`kernel`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是 CUDA 内存层级结构？
---

![在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，[共享内存](/gpu-glossary/device-software/shared-memory)和[全局内存](/gpu-glossary/device-software/global-memory)是内存层级结构的两个层级（左图），它们分别对应 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)和 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

作为 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的一部分，[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的每一层都可以访问一块由该层分组中所有[线程](/gpu-glossary/device-software/thread)共享的内存，这构成了“内存层级结构”。这部分内存可用于协调与通信，并且由程序员管理（而不是由硬件或运行时管理）。

对于[线程块网格](/gpu-glossary/device-software/thread-block-grid)而言，那块共享内存位于 GPU 的内存（[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)）中，称为[全局内存](/gpu-glossary/device-software/global-memory)。对这部分内存的访问可以用原子操作和屏障来协调，但各[线程块](/gpu-glossary/device-software/thread-block)之间的执行顺序是不确定的。

对于单个[线程](/gpu-glossary/device-software/thread)而言，这块内存是[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的[寄存器堆](/gpu-glossary/device-hardware/register-file)中的一小块。按照 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)最初的语义，这部分内存为某个[线程](/gpu-glossary/device-software/thread)私有，但为在 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)上执行矩阵乘法而添加到 [PTX](/gpu-glossary/device-software/parallel-thread-execution)和 [SASS](/gpu-glossary/device-software/streaming-assembler)中的某些指令，会在[线程](/gpu-glossary/device-software/thread)之间共享输入与输出。

介于两者之间，线程层级结构中[线程块](/gpu-glossary/device-software/thread-block)层级的[共享内存](/gpu-glossary/device-software/shared-memory)存放在每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中。精心管理这块缓存——例如把数据加载进去，以便[在加载新数据之前支持尽可能多的算术运算](/gpu-glossary/perf/arithmetic-intensity)——是设计[高性能](/gpu-glossary/perf) CUDA [内核](/gpu-glossary/device-software/kernel)的诀窍。
`,english:`CUDA Memory Hierarchy`,intuition:`容量、速度和共享范围无法同时无限大，因而需要私人便签、组内工作台和公共仓库。`,mechanism:`寄存器通常线程私有，shared memory 按 block 协作，global memory 可跨 grid 访问；硬件缓存是另一维度的组织。`,pitfall:`L1/shared 常共享物理资源，但不是同一个逻辑地址空间；shared 访问不必经过 L2。`,practice:`按数据生命周期选择存储位置，显式管理复用与同步。`},{id:`parallel-thread-execution`,path:`device-software/parallel-thread-execution.md`,title:`并行线程执行`,group:`device-software`,experiment:`compilation`,related:[`nvcc`,`cuda-binary-utilities`,`nvidia-gpu-drivers`,`streaming-assembler`,`compute-capability`,`registers`,`streaming-multiprocessor`,`register-file`,`thread`,`warp`,`shared-memory`,`streaming-multiprocessor-architecture`,`cuda-c`],links:[`https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html`,`https://developer.arm.com/documentation/ddi0487/latest/`,`https://www.gaisler.com/doc/sparcv8.pdf`,`https://en.wikipedia.org/wiki/Intermediate_representation`,`https://www.oilshell.org/blog/2022/02/diagrams.html`,`https://en.wikipedia.org/wiki/IEEE_754`,`https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-machine-model`,`https://docs.nvidia.com/cuda/parallel-thread-execution/`,`https://arxiv.org/abs/2407.08608`,`https://youtu.be/-4ZkpQ7agXM`,`https://godbolt.org/z/5r9ej3zjW`,`https://docs.nvidia.com/cuda/inline-ptx-assembly/`],headings:[],images:[`ptx-machine-model.svg`],markdown:`---
title: 什么是并行线程执行？
abbreviation: PTX
---

并行线程执行（Parallel Thread eXecution，PTX）是一种中间表示（IR），用于将在并行
处理器（几乎总是 NVIDIA GPU）上运行的代码。它是 \`nvcc\`，即
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)，所输出的格式之一。许多
NVIDIA 工程师把它读作“pee-tecks”，其他人则读作“pee-tee-ecks”。

NVIDIA 文档既把 PTX 称为“虚拟机”，也称它为“指令集架构”。

从程序员的角度看，PTX 是针对虚拟机模型编程的一套指令集。生成 PTX 的程序员或编译器
可以确信，他们的程序将在许多不同的物理机器上以相同的语义运行，包括那些尚不存在的
机器。就这一点而言，它也类似于 CPU 的指令集架构，如
[x86_64](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)、
[aarch64](https://developer.arm.com/documentation/ddi0487/latest/) 或
[SPARC](https://www.gaisler.com/doc/sparcv8.pdf)。

与这些 ISA 不同，PTX 在很大程度上是一种
[中间表示](https://en.wikipedia.org/wiki/Intermediate_representation)，就像 LLVM-IR
一样。[CUDA 二进制文件](/gpu-glossary/host-software/cuda-binary-utilities)中的 PTX
部分会由主机 [CUDA 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)即时（JIT）编译
成针对具体设备的 [SASS](/gpu-glossary/device-software/streaming-assembler)以供执行。

就 NVIDIA GPU 而言，PTX 具有向前兼容性：得益于这种 JIT 编译机制，
[计算能力](/gpu-glossary/device-software/compute-capability)版本匹配或更高的 GPU 都能
运行该程序。就这一点而言，PTX 是一个把硬件世界与软件世界分隔开的
[“细腰”](https://www.oilshell.org/blog/2022/02/diagrams.html)。

一些 PTX 示例：

\`\`\`ptx
.reg .f32 %f<7>;
\`\`\`

- 面向 PTX 到 [SASS](/gpu-glossary/device-software/streaming-assembler) 编译器的编译
  指令，指示该内核使用七个 32 位浮点
  [寄存器](/gpu-glossary/device-software/registers)。寄存器是从
  [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
  [寄存器堆](/gpu-glossary/device-hardware/register-file)中动态分配给成组
  [线程](/gpu-glossary/device-software/thread)（[warp](/gpu-glossary/device-software/warp)）的。

\`\`\`ptx
fma.rn.f32 %f5, %f4, %f3, 0f3FC00000;
\`\`\`

- 对寄存器 \`f3\` 和 \`f4\` 的内容做乘法并加上常量 \`0f3FC00000\`，即执行融合乘加
  （\`fma\`）运算，结果存入 \`f5\`。所有数值都是 32 位浮点表示。FMA 运算的 \`rn\` 后缀
  把浮点舍入模式设为 [IEEE 754“偶数舍入”](https://en.wikipedia.org/wiki/IEEE_754)
  （默认模式）。

\`\`\`ptx
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ntid.x;
mov.u32 %r3, %tid.x;
\`\`\`

- 用 \`mov\` 指令把协作线程数组（cooperative thread array，CTA）的 \`x\` 轴索引、
  协作线程数组维度索引（\`ntid\`）和线程索引（thread index）移入三个 \`u32\` 寄存器
  \`r1\` - \`r3\`。

PTX 编程模型向程序员暴露了多个并行层级。这些层级通过下面的 PTX 机器模型直接映射
到硬件。

![PTX 机器模型。改编自 [PTX 文档](https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-machine-model)。](themed-image://ptx-machine-model.svg)

值得注意的是，在这个机器模型中，多个处理器共用一个指令单元。虽然每个处理器运行
一个[线程](/gpu-glossary/device-software/thread)，但这些线程必须执行相同的指令——这正是
所谓的_并行_线程执行，即 PTX。它们通过[共享内存](/gpu-glossary/device-software/shared-memory)
相互协调，并借助各自的私有[寄存器](/gpu-glossary/device-software/registers)产生不同的
结果。

最新版本 PTX 的文档可从 NVIDIA [这里](https://docs.nvidia.com/cuda/parallel-thread-execution/)
获取。PTX 的各套指令集使用一个称为“[计算能力](/gpu-glossary/device-software/compute-capability)”
的编号来划分版本，该编号与“最低支持的
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)版本”
同义。

除性能最前沿的场景外，手写内联 PTX 并不常见，这与手写内联 \`x86_64\` 汇编类似——分析型
数据库中的高性能向量化查询算子，以及操作系统内核中对性能敏感的部分，都是这么做的。
在本文写作时（2025 年 9 月），内联 PTX 是利用某些 Hopper 专属硬件特性（如 \`wgmma\` 和
\`tma\` 指令）的唯一方式，比如 [Flash Attention 3](https://arxiv.org/abs/2407.08608) 或
[Machete w4a16 内核](https://youtu.be/-4ZkpQ7agXM)。在 [Godbolt](https://godbolt.org/z/5r9ej3zjW)
上可以同时查看 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)、
[SASS](/gpu-glossary/device-software/streaming-assembler) 和
[PTX](/gpu-glossary/device-software/parallel-thread-execution)。详情参见 NVIDIA 的
[“在 CUDA 中内联 PTX 汇编”指南](https://docs.nvidia.com/cuda/inline-ptx-assembly/)。
`,english:`Parallel Thread Execution · PTX`,intuition:`PTX 像机器之间的共同中间语言，保留程序语义，再翻译成目标设备的真实机器代码。`,mechanism:`nvcc 等前端生成 PTX，ptxas 离线编译或驱动 JIT 编译生成 cubin 中的机器指令。`,pitfall:`PTX 通常不是 GPU 直接执行的机器码；PTX ISA 版本也不等同计算能力版本。`,practice:`用 PTX 检查低层语义，用 SASS 核实实际寄存器、指令和调度开销。`},{id:`registers`,path:`device-software/registers.md`,title:`寄存器`,group:`device-software`,experiment:`memory`,related:[`memory-hierarchy`,`thread`,`streaming-multiprocessor`,`register-file`,`gpu-ram`,`global-memory`,`cuda-c`,`parallel-thread-execution`,`thread-block`,`occupancy`,`streaming-assembler`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`,`https://docs.nvidia.com/cuda/parallel-thread-execution/#register-state-space`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是寄存器？
---

![寄存器是[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与各个[线程](/gpu-glossary/device-software/thread)相关联的内存（左图）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最低层是寄存器，它保存由单个[线程](/gpu-glossary/device-software/thread)操作的信息。

寄存器中的值通常保存在[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的[寄存器堆](/gpu-glossary/device-hardware/register-file)中，但在付出可观的性能代价的情况下，它们也可能溢出到 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中的[全局内存](/gpu-glossary/device-software/global-memory)里。

与编写 CPU 程序时一样，这些寄存器不能被 [CUDA C](/gpu-glossary/host-software/cuda-c)之类的高级语言直接操作。它们只对更低层的语言可见，在这里就是[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)。它们通常由 \`ptxas\` 这样的编译器管理。编译器的目标之一，是限制每个[线程](/gpu-glossary/device-software/thread)所使用的寄存器空间，从而让更多的[线程块](/gpu-glossary/device-software/thread-block)能够同时被调度到单个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上，提高[占用率](/gpu-glossary/perf/occupancy)。

[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令集架构中所用的寄存器记录在[这里](https://docs.nvidia.com/cuda/parallel-thread-execution/#register-state-space)。据我们所知，[SASS](/gpu-glossary/device-software/streaming-assembler)中所用的寄存器并没有文档说明。
`,english:`Registers`,intuition:`线程需要保存局部数值，寄存器给它一个极快的私人工作区。`,mechanism:`PTX 声明的是虚拟寄存器，编译器分配物理寄存器；放不下的值可能溢出到由设备内存支撑的 local memory。`,pitfall:`local memory 的 local 表示线程私有，物理上并不保证在片上。`,practice:`关注局部数组和展开循环的资源消耗，避免为追求占用率强制压低寄存器导致 spill。`},{id:`shared-memory`,path:`device-software/shared-memory.md`,title:`共享内存`,group:`device-software`,experiment:`memory`,related:[`thread-block`,`memory-hierarchy`,`cuda-programming-model`,`thread-hierarchy`,`global-memory`,`kernel`,`cuda-core`,`tensor-core`,`thread`,`streaming-multiprocessor`,`l1-data-cache`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是共享内存？
---

![共享内存是 CUDA 线程组层级结构中[线程块](/gpu-glossary/device-software/thread-block)层级（左图、中图）所对应的抽象内存（左图）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

共享内存是[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)之[线程块](/gpu-glossary/device-software/thread-block)层级相对应的那一层。人们通常认为它比[全局内存](/gpu-glossary/device-software/global-memory)小得多，但快得多（无论吞吐量还是延迟）。

因此，一个相当典型的[内核](/gpu-glossary/device-software/kernel)大致如下：

- 从[全局内存](/gpu-glossary/device-software/global-memory)加载数据到共享内存
- 通过 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)和 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)对该数据执行若干算术运算
- 可选地，在执行这些运算的同时，借助屏障同步一个[线程块](/gpu-glossary/device-software/thread-block)内的[线程](/gpu-glossary/device-software/thread)
- 把数据写回[全局内存](/gpu-glossary/device-software/global-memory)，可选地借助原子操作避免[线程块](/gpu-glossary/device-software/thread-block)之间的竞争

共享内存存放在 GPU 的[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中。
`,english:`Shared Memory`,intuition:`一组线程反复用同一批数据时，先共同搬到近处，再反复计算能减少远程搬运。`,mechanism:`__shared__ 分配 block 内可见的存储，线程合作加载后用合适屏障确保可见，再消费；下一轮覆盖前还要保护读者。`,pitfall:`共享数据不自动同步；所有线程必须满足所用块级屏障的合法参与条件。`,practice:`矩阵分块和转置中同时考虑复用、bank conflict 与容量。`},{id:`streaming-assembler`,path:`device-software/streaming-assembler.md`,title:`流汇编器`,group:`device-software`,experiment:`compilation`,related:[`nvcc`,`parallel-thread-execution`,`streaming-multiprocessor`,`streaming-multiprocessor-architecture`,`compute-capability`,`cooperative-thread-array`,`cuda-c`],links:[`https://stackoverflow.com/questions/9798258/what-is-sass-short-for`,`https://docs.nvidia.com/gameworks/content/developertools/desktop/ptx_sass_assembly_debugging.htm`,`https://godbolt.org/z/5r9ej3zjW`,`https://www.youtube.com/watch?v=we3i5VuoPWk`,`https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-ref`,`https://github.com/NervanaSystems/maxas`,`https://kuterdinel.com/nv_isa_sm89/`],headings:[],images:[],markdown:"---\ntitle: 什么是流汇编器？\nabbreviation: SASS\n---\n\n[流汇编器](https://stackoverflow.com/questions/9798258/what-is-sass-short-for)（SASS）是运行在 NVIDIA GPU 上的程序的汇编格式。这是可以编写人类可读代码的最低层级格式。它是 `nvcc`（[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）输出的格式之一，另一种是 [PTX](/gpu-glossary/device-software/parallel-thread-execution)。它在执行期间被转换成面向具体设备的二进制微码。想必“Streaming Assembler”中的“Streaming”指的是该汇编语言所面向的[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)。\n\nSASS 有版本号，并与特定的 NVIDIA GPU [SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)绑定。另见[计算能力](/gpu-glossary/device-software/compute-capability)。\n\nHopper GPU 的 SM90a 架构中 SASS 指令的一些示例：\n\n- `FFMA R0, R7, R0, 1.5 ;` - 执行 `F`used `F`loating point `M`ultiply `A`dd（融合浮点乘加）：将 `R`egister 7 与 `R`egister 0 的内容相乘，加上 `1.5`，并把结果存入 `R`egister 0。\n- `S2UR UR4, SR_CTAID.X ;` - 把[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)的 `I`n`D`ex（索引）从 `S`pecial `R`egister（特殊寄存器）复制到 `U`niform `R`egister 4（统一寄存器）。\n\n相比 CPU，这种“GPU 汇编器”更是极少有人手写。更常见的是在分析性能、修改高级 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)代码或内联 [PTX](/gpu-glossary/device-software/parallel-thread-execution)时查看编译器生成的 SASS，[尤其是在编写性能最高的内核时](https://docs.nvidia.com/gameworks/content/developertools/desktop/ptx_sass_assembly_debugging.htm)。在 [Godbolt](https://godbolt.org/z/5r9ej3zjW) 上可以同时查看 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)、SASS 和 [PTX](/gpu-glossary/device-software/parallel-thread-execution)。有关 SASS 的更多细节，以及以性能调试工作流为重点的内容，可参见 Arun Demeure 的[这场演讲](https://www.youtube.com/watch?v=we3i5VuoPWk)。\n\nSASS 的文档非常少——指令列在 [NVIDIA CUDA 二进制工具的文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-ref)中，但它们的语义并未定义。从 ASCII 汇编到二进制操作码与操作数的映射完全没有文档，不过在某些情况下已被逆向还原（[Maxwell](https://github.com/NervanaSystems/maxas)、[Lovelace](https://kuterdinel.com/nv_isa_sm89/)）。\n",english:`Streaming Assembler · SASS`,intuition:`最终的机器指令决定硬件真正执行了什么，SASS 是观察这些指令的人类可读形式。`,mechanism:`cubin 含面向具体 SM 的机器代码，cuobjdump/nvdisasm 可以反汇编。PTX 到 SASS 之间还会分配寄存器和做优化。`,pitfall:`SASS 不是要再经过一层通用 PTX JIT 的虚拟 ISA；具体指令语义依架构而异。`,practice:`优化时对照 CUDA、PTX 和 SASS，看源码变化是否真正改变机器行为。`},{id:`thread-block-grid`,path:`device-software/thread-block-grid.md`,title:`线程块网格`,group:`device-software`,experiment:`kernel`,related:[`cuda-programming-model`,`streaming-multiprocessor`,`kernel`,`thread`,`thread-block`,`memory-hierarchy`,`global-memory`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是线程块网格？
---

![线程块网格是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)线程组层级结构的最高层级（左图）。它们映射到多个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)（右图，下方）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

当一个 CUDA [内核](/gpu-glossary/device-software/kernel)被启动时，它会创建一组称为线程块网格的[线程](/gpu-glossary/device-software/thread)。网格可以是一维、二维或三维的。它们由[线程块](/gpu-glossary/device-software/thread-block)组成。

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与之对应的层级是[全局内存](/gpu-glossary/device-software/global-memory)。

[线程块](/gpu-glossary/device-software/thread-block)实际上是彼此独立的计算单元。它们并发执行，也就是说执行顺序不确定：在只有一个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的 GPU 上是完全串行的，而在资源足以同时运行全部线程块的 GPU 上则是完全并行的。
`,english:`Thread Block Grid`,intuition:`一次任务可能远大于 GPU 当下能容纳的工作量，grid 把全部工作描述成一组 blocks。`,mechanism:`blockIdx 定位块，blockDim 描述块形状，threadIdx 定位块内线程。资源不足时 blocks 分波次驻留。`,pitfall:`grid 内所有块不保证同时运行，也不保证块编号顺序就是执行顺序。`,practice:`用向上取整覆盖问题规模，允许尾部线程被边界条件屏蔽。`},{id:`thread-block`,path:`device-software/thread-block.md`,title:` CUDA 线程块`,group:`device-software`,experiment:`kernel`,related:[`cuda-programming-model`,`streaming-multiprocessor`,`thread-hierarchy`,`thread-block-grid`,`thread`,`parallel-thread-execution`,`streaming-assembler`,`cooperative-thread-array`,`kernel`,`warp`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是 CUDA 线程块？
---

![线程块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)线程组层级结构中的中间层级（左图）。一个线程块在单个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)上执行（右图，中间）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

线程块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的一个层级，位于[网格](/gpu-glossary/device-software/thread-block-grid)之下、[线程](/gpu-glossary/device-software/thread)之上。它是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中具体 [PTX](/gpu-glossary/device-software/parallel-thread-execution)/[SASS](/gpu-glossary/device-software/streaming-assembler)里的[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)所对应的抽象概念。

块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中暴露给程序员的最小线程协调单位。各个块必须彼此独立地执行，因此块的任何执行顺序都是合法的，从完全串行且顺序任意，到各种交错方式皆可。

一次 CUDA [内核](/gpu-glossary/device-software/kernel)启动会产生一个或多个线程块（以[线程块网格](/gpu-glossary/device-software/thread-block-grid)的形式），每个线程块又包含一个或多个 [warp](/gpu-glossary/device-software/warp)。块的大小可以任意，在当前设备上上限为 1024，但通常是 [warp](/gpu-glossary/device-software/warp)大小（当前设备上为 32）的整数倍。
`,english:`Thread Block`,intuition:`需要共享数据和相互等待的线程组成小队，块是 CUDA 编程模型的协作单位。`,mechanism:`一个 block 只驻留在一个 SM；SM 可驻留多个块。每个块消耗 warp 槽位、寄存器、shared memory 等资源。`,pitfall:`块越大不一定越快；blockDim 是软件配置，不是 SM 的物理核心数。`,practice:`用 32 的倍数起步，再通过资源与吞吐测量比较不同块形状。`},{id:`thread-hierarchy`,path:`device-software/thread-hierarchy.md`,title:` CUDA 线程层级结构`,group:`device-software`,experiment:`kernel`,related:[`cuda-programming-model`,`thread`,`thread-block`,`thread-block-grid`,`cuda-core`,`streaming-multiprocessor`,`memory-hierarchy`,`core`,`warp-scheduler`,`parallel-thread-execution`,`streaming-assembler`,`cooperative-thread-array`,`shared-memory`,`device-hardware`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是 CUDA 线程层级结构？
---

![CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的线程层级结构，从单个[线程](/gpu-glossary/device-software/thread)到[线程块](/gpu-glossary/device-software/thread-block)再到[线程块网格](/gpu-glossary/device-software/thread-block-grid)（左），并映射到从 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)到[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)再到整个 GPU 的硬件（右）。改编自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/) 以及 NVIDIA [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model) 中的图示。](themed-image://cuda-programming-model.svg)

线程层级结构是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
一个关键抽象，与[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)并列。
它把并行程序的执行组织在多个层级上，从单个线程一直到整个 GPU 设备。

最低层是单个[线程](/gpu-glossary/device-software/thread)。与 CPU 上的一条执行线程
一样，每个 [CUDA 线程](/gpu-glossary/device-software/thread)执行一串指令。执行算术和
逻辑指令的硬件资源称为[核心](/gpu-glossary/device-hardware/core)，有时也称为
“流水线”。由 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)挑选线程来
执行。

中间层由[线程块](/gpu-glossary/device-software/thread-block)构成，它们在
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 和
[SASS](/gpu-glossary/device-software/streaming-assembler)中也被称为
[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)。每个
[线程](/gpu-glossary/device-software/thread)在其
[线程块](/gpu-glossary/device-software/thread-block)内都有唯一的标识符。这些线程
标识符是基于索引的，以便根据输入或输出数组的索引轻松地把工作分配给线程。块内的所有
线程会被同时调度到同一个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上。它们可以
通过[共享内存](/gpu-glossary/device-software/shared-memory)进行协调，并通过屏障同步。

最高层则是多个[线程块](/gpu-glossary/device-software/thread-block)被组织成一个跨越
整个 GPU 的[线程块网格](/gpu-glossary/device-software/thread-block-grid)。
[线程块](/gpu-glossary/device-software/thread-block)之间的协调和通信受到严格限制。
网格内的块相互并发执行，且不保证执行顺序。
[CUDA 程序](/gpu-glossary/device-software/cuda-programming-model)必须写成无论块以何种
方式交错都正确的形式，从完全串行到完全并行皆然。这意味着
[线程块](/gpu-glossary/device-software/thread-block)例如不能用屏障来同步。与
[线程](/gpu-glossary/device-software/thread)一样，每个
[线程块](/gpu-glossary/device-software/thread-block)都有唯一的、基于索引的标识符，以
支持根据数组索引分配工作。

这一层级结构直接映射到 [GPU 硬件](/gpu-glossary/device-hardware)上：
[线程](/gpu-glossary/device-software/thread)在单个
[核心](/gpu-glossary/device-hardware/core)上执行，
[线程块](/gpu-glossary/device-software/thread-block)被调度到
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上，而
[网格](/gpu-glossary/device-software/thread-block-grid)则利用设备上所有可用的
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)。
`,english:`Thread Hierarchy`,intuition:`给并行工作分层编号，可以从一个输出元素追踪到线程、块以及整个任务。`,mechanism:`一维索引常写为 blockIdx.x*blockDim.x+threadIdx.x；多维线程线性化以 x 为最快变化维。`,pitfall:`warp 形成依线性线程索引；不能随意把二维矩阵的一列当成一个 warp。`,practice:`设计二维 tile 时同时检查线程线性顺序与内存布局。`},{id:`thread`,path:`device-software/thread.md`,title:` CUDA 线程`,group:`device-software`,experiment:`kernel`,related:[`streaming-multiprocessor`,`core`,`cuda-programming-model`,`thread-hierarchy`,`registers`,`streaming-assembler`,`parallel-thread-execution`,`warp`,`warp-scheduler`,`gpu-ram`,`kernel`,`cuda-core`],links:[`https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model`],headings:[],images:[`cuda-programming-model.svg`],markdown:`---
title: 什么是 CUDA 线程？
---

![线程是线程组层级结构中的最低层级（左上），并映射到[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的[核心](/gpu-glossary/device-hardware/core)上。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

_执行线程_（简称“线程”）是 GPU 编程的最小单位，是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的基础与原子。线程拥有自己的[寄存器](/gpu-glossary/device-software/registers)，除此之外几乎一无所有。

[SASS](/gpu-glossary/device-software/streaming-assembler)和 [PTX](/gpu-glossary/device-software/parallel-thread-execution)程序都以线程为目标。可以对比 POSIX 环境下典型的 C 程序，它以进程为目标，而进程本身是一个或多个线程的集合。与 POSIX 线程不同，[CUDA](/gpu-glossary/device-software/cuda-programming-model)线程不用于发起系统调用。

与 CPU 上的线程一样，GPU 线程可以拥有私有的指令指针/程序计数器。然而出于性能考虑，GPU 程序通常写成让一个 [warp](/gpu-glossary/device-software/warp)中的所有线程共享同一个指令指针，以锁步方式执行指令（另见 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)）。

同样与 CPU 上的线程类似，GPU 线程在[全局内存](/gpu-glossary/device-hardware/gpu-ram)中有栈，用于存放溢出的寄存器和函数调用栈，但高性能的[内核](/gpu-glossary/device-software/kernel)一般会限制对这两者的使用。

单个 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)执行来自单个线程的指令。
`,english:`CUDA Thread`,intuition:`每个线程都是运行同一段程序的一份执行实例，编号和私有状态让它处理不同的数据。`,mechanism:`线程具有寄存器和控制状态，通常在 warp 中共享指令发射，对各自数据执行相同操作。`,pitfall:`逻辑线程不等于物理 CUDA Core，线程数量远大于核心数量也可以运行。`,practice:`让相邻线程优先处理相邻数据，使用索引边界避免越界。`},{id:`warp`,path:`device-software/warp.md`,title:` warp`,group:`device-software`,experiment:`scheduling`,related:[`thread`,`streaming-multiprocessor`,`cooperative-thread-array`,`thread-block`,`warp-divergence`,`global-memory`,`gpu-ram`,`warp-execution-state`,`warp-scheduler`,`latency-hiding`,`issue-efficiency`,`occupancy`,`cuda-programming-model`,`thread-hierarchy`,`perf`],links:[`https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#arithmetic-instructions`,`https://www.nic.uoregon.edu/~khuck/ts/acumem-report/manual_html/ch03s02.html`,`https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf`,`https://github.com/gpuweb/gpuweb/pull/4368`,`https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html`,`https://developer.apple.com/documentation/metal/compute_passes/creating_threads_and_threadgroups#2928931`],headings:[],images:[],markdown:`---
title: 什么是 warp？
---

warp 是一组被一起调度并并行执行的
[线程](/gpu-glossary/device-software/thread)。一个 warp 中的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上。单个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)通常会执行多个 warp，至少
会执行来自同一个[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)
（即[线程块](/gpu-glossary/device-software/thread-block)）的所有 warp。

warp 是 GPU 上典型的执行单元。在正常执行中，一个 warp 的所有
[线程](/gpu-glossary/device-software/thread)并行执行同一条指令——这就是所谓的
“单指令多线程”（Single-Instruction, Multiple Thread，SIMT）模型。当一个 warp 中的
[线程](/gpu-glossary/device-software/thread)彼此分开去执行不同的指令时（也称为
[warp 分歧](/gpu-glossary/perf/warp-divergence)），性能通常会急剧下降。

严格来说，warp 大小是依赖于机器的常量，但实际上（以及本词条库的其他地方）它都是
32。

当一个 warp 被发射一条指令时，结果通常无法在单个时钟周期内就绪，因此依赖该结果的
指令无法被发射。这一点对于从[全局内存](/gpu-glossary/device-software/global-memory)
取数最为明显（这类取数通常要[访问片外](/gpu-glossary/device-hardware/gpu-ram)），但
对某些算术指令同样成立（关于特定指令每个时钟周期可完成的结果数量，可参见
[CUDA C++ 最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#arithmetic-instructions)
中的表格）。

如果一个 warp 的下一条指令因缺少操作数而被推迟，就称该 warp 处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态。

当多个 warp 被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上时，
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)不会等待某条指令的结果返回，
而会选择另一个 warp 来执行。这种[延迟隐藏](/gpu-glossary/perf/latency-hiding)正是 GPU
获得高吞吐量、并保证执行期间其所有核心始终有活可干的方式。因此，通常有利于把调度到
每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的 warp 数量最大化，
以确保始终有一个[可发射](/gpu-glossary/perf/warp-execution-state)的 warp 供
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)运行。warp 被发射指令的
周期所占比例称为[发射效率](/gpu-glossary/perf/issue-efficiency)。warp 调度中的并发
程度称为[占用率](/gpu-glossary/perf/occupancy)。

warp 实际上并不是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的一部分。相反，它们是该
模型在 NVIDIA GPU 上实现时的一个实现细节。就这一点而言，它们有点像 CPU 中的
[缓存行](https://www.nic.uoregon.edu/~khuck/ts/acumem-report/manual_html/ch03s02.html)：
一种你无法直接控制、也不需要为程序正确性而考虑，但对于取得
[最高性能](/gpu-glossary/perf)很重要的硬件特性。

warp 的命名取自编织（weaving）——据
[Lindholm 等，2008](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
所说，编织是“第一种并行线程技术”。其他 GPU 编程模型中与 warp 对应的概念包括
WebGPU 中的 [subgroups](https://github.com/gpuweb/gpuweb/pull/4368)、DirectX 中的
[waves](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html)，以及
Metal 中的
[simdgroups](https://developer.apple.com/documentation/metal/compute_passes/creating_threads_and_threadgroups#2928931)。
`,english:`Warp`,intuition:`把 32 个执行实例编成一队，共享指令发射，就能减少控制成本。`,mechanism:`warp 内活跃线程执行同一条被发射指令。多个驻留 warp 在操作数就绪时被调度器选择，等待不等于占着执行单元。`,pitfall:`warp 不是永久物理核心组；分歧与独立线程调度也不允许忽略同步规则。`,practice:`理解 active mask，使用正确的 warp 同步与 shuffle 参与掩码。`},{id:`warpgroup`,path:`device-software/warpgroup.md`,title:` warpgroup`,group:`device-software`,experiment:`tensor`,related:[`warp`,`thread`,`tensor-core`,`arithmetic-bandwidth`,`streaming-multiprocessor-architecture`,`kernel`,`parallel-thread-execution`,`registers`,`streaming-multiprocessor`,`warp-scheduler`],links:[`https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/`,`https://modal.com/blog/reverse-engineer-flash-attention-4`],headings:[],images:[],markdown:`---
title: 什么是 warpgroup？
---

warpgroup 是一组四个连续的 [warp](/gpu-glossary/device-software/warp)，其中第一个 warp
的 warp-rank 是 4 的倍数。

在发射 warpgroup 级别的指令时，我们会协调 128 个
[线程](/gpu-glossary/device-software/thread)——每个 warpgroup 4 个 warp × 每个 warp
32 个线程。以更大的粒度工作可以省去显式的 warp 间同步，并让每条指令处理更大的问题
规模，尤其是更大的矩阵乘法。更大的矩阵乘法更容易把近期数据中心 GPU 的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)那巨大的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)跑满。

warpgroup 是在 NVIDIA 的 Hopper
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中引入的，在那里它们被用于支持 warpgroup 级别的矩阵乘法，例如 \`wgmma.mma_async\`。
深入了解可参见 [Colfax 的这篇博客](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/)。
在高性能 Hopper 和 Blackwell [内核](/gpu-glossary/device-software/kernel)的流水线组件
组织中，warpgroup 也扮演着重要角色，比如
[Flash Attention 4](https://modal.com/blog/reverse-engineer-flash-attention-4)。

在[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution) IR 中，
一个 warp 的 warp-rank 为：

\`\`\`cpp
int linearIdx = (%tid.x + %tid.y * %ntid.x  + %tid.z * %ntid.x * %ntid.y);
int warpRank = linearIdx / 32;
\`\`\`

其中 \`tid\` 是线程索引，通过特殊的 PTX
[寄存器](/gpu-glossary/device-software/registers)访问。

因此，对于一次包含 8 个 warp 的发射，合法的 warpgroup 为：

- **Warpgroup 0**：warp-rank 为 0、1、2 和 3
- **Warpgroup 1**：warp-rank 为 4、5、6 和 7。

据我们所知，warp-rank 对齐这一限制的用意尚未被记录在案。但近期数据中心 GPU 的
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)似乎包含四个
（未命名的）子单元，每个都有自己的
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)和 Tensor Core。
`,english:`Warpgroup`,intuition:`更大的矩阵操作需要更多线程合作，四个连续 warp 可组成 128 线程的协作范围。`,mechanism:`Hopper 的 wgmma 指令采用 warpgroup 协作，第一个 warp 的 rank 要按 4 对齐；异步发出后还需要合法的提交和等待。`,pitfall:`任意四个 warp 不是合法 warpgroup；warpgroup 也不是 thread block 的同义词。`,practice:`设计 producer/consumer warp specialization 时明确每组角色和同步协议。`},{id:`host-software`,path:`host-software.md`,title:`主机软件`,group:`host-software`,experiment:`host`,related:[],links:[],headings:[],images:[],markdown:`---
title: 主机软件
---

这些术语和技术用于运行 GPU 程序时在 CPU（即 NVIDIA 术语中的
“主机”）上所使用的部分。
`,english:`工具与软件栈`,intuition:`先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`},{id:`cublas`,path:`host-software/cublas.md`,title:` cuBLAS`,group:`host-software`,experiment:`tensor`,related:[`kernel`,`streaming-multiprocessor-architecture`,`perf`,`cudnn`,`nvcc`],links:[`https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms`,`https://en.wikipedia.org/wiki/Row-_and_column-major_order`,`https://godbolt.org/z/axzYb75ro`,`https://docs.nvidia.com/cuda/cublas/`],headings:[],images:[],markdown:`---
title: 什么是 cuBLAS？
---

cuBLAS（CUDA Basic Linear Algebra Subroutines）是 NVIDIA 对
[Basic Linear Algebra Subprograms（BLAS）](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms)
标准的高性能实现。它是一个专有软件库，为常见的线性代数运算提供高度优化的
[内核](/gpu-glossary/device-software/kernel)。

开发者不必从零开始编写并优化矩阵乘法之类的常见运算，只需从主机代码中调用
cuBLAS 函数即可。该库包含大量内核，每个内核都针对特定数据类型（如 FP32、
FP16）、矩阵尺寸以及
[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
做过专门调优。在运行时，cuBLAS 使用（未公开的）内部启发式算法选择性能最好的
内核及其最佳启动参数。因此，cuBLAS 已成为 NVIDIA GPU 上大多数
[高性能](/gpu-glossary/perf)数值计算的基石，并被 PyTorch 等深度学习框架广泛
用于加速其核心运算；此外还有 [cuDNN](/gpu-glossary/host-software/cudnn) 这样
更专用的[内核](/gpu-glossary/device-software/kernel)库。

使用 cuBLAS 时最常见的错误来源是矩阵的数据布局。由于历史原因，也为了与最初的
BLAS 标准（该标准最初用 Fortran 编写）保持兼容，cuBLAS 要求矩阵采用
[列主序](https://en.wikipedia.org/wiki/Row-_and_column-major_order)。这与 C、
C++ 和 Python 中常用的行主序恰好相反。此外，BLAS 函数不仅需要知道运算的规模
（如 \`M\`、\`N\`、\`K\`），还需要知道如何在内存中定位每一列的起点。这由前导维度
（如 \`lda\`）指定。前导维度就是相邻两列之间的跨度。当处理一个完整分配的矩阵时，
前导维度就是行数；但如果处理的是子矩阵，前导维度则是该子矩阵所属的更大父
矩阵的行数。

幸运的是，对于 GEMM 这类计算密集型内核，并不需要把矩阵从行主序重排为列主序。
相反，我们可以利用一个数学恒等式：如果 \`C = A @ B\`，那么
\`C^T = B^T @ A^T\`。关键在于，按行主序存储的矩阵与按列主序存储的转置矩阵具有
完全相同的内存布局。因此，如果把行主序矩阵 \`A\` 和 \`B\` 传给 cuBLAS，但在函数
调用中交换它们的顺序（同时交换对应的维度），cuBLAS 就会计算出 \`C^T\` 并以列主序
输出。这块内存按行主序解读时，恰好就是我们想要的矩阵 \`C\`。下面的函数演示了
这一技巧：

\`\`\`cpp
#include <cublas_v2.h>

// 使用 cublasSgemm 在行主序矩阵上
// 执行单精度 C = alpha * A @ B + beta * C
void sgemm_row_major(cublasHandle_t handle, int M, int N, int K,
                     const float *alpha,
                     const float *A, const float *B,
                     const float *beta,
                     float *C) {

  // A 是 M x K（行主序），cuBLAS 将其视为 A^T（K x M，列主序），
  //   A^T 的前导维度是 K
  // B 是 K x N（行主序），cuBLAS 将其视为 B^T（N x K，列主序），
  //   B^T 的前导维度是 N
  // C 是 M x N（行主序），cuBLAS 将其视为 C^T（N x M，列主序），
  //   C^T 的前导维度是 N

  // 注意 A 和 B 交换了，M 和 N 也交换了
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
              N, M, K,
              alpha,
              B, N,  // B^T 的前导维度
              A, K,  // A^T 的前导维度
              beta,
              C, N); // C^T 的前导维度
}
\`\`\`

这个示例的完整可运行版本可在
[Godbolt](https://godbolt.org/z/axzYb75ro) 上获取。

\`CUBLAS_OP_N\` 标志指示内核直接按给定的方式使用矩阵（从它自身的视角看，无需
额外进行转置运算）。

要使用 cuBLAS 库，必须将其链接进来（例如用
[nvcc](/gpu-glossary/host-software/nvcc) 编译时加上 \`-lcublas\` 标志）。它的函数
通过 \`cublas_v2.h\` 头文件对外暴露。

想了解更多关于 cuBLAS 的信息，请参阅
[cuBLAS 官方文档](https://docs.nvidia.com/cuda/cublas/)。
`,english:`cuBLAS`,intuition:`常见矩阵运算已经有人为不同形状和精度优化过，调用库能直接使用这些实现。`,mechanism:`经典 BLAS 接口默认列主序，leading dimension 表示列间跨度。行主序 GEMM 可以利用转置恒等式交换操作数和维度。`,pitfall:`lda 不是永远等于子矩阵行数；cuBLASLt 等接口的布局能力也不同于经典接口。`,practice:`先建立 cuBLAS 基线，检查布局、尺寸、流与所选计算精度。`},{id:`cuda-binary-utilities`,path:`host-software/cuda-binary-utilities.md`,title:` CUDA 二进制工具`,group:`host-software`,experiment:`compilation`,related:[`nvcc`,`streaming-assembler`],links:[`https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html`],headings:[],images:[],markdown:`---
title: 什么是 CUDA 二进制工具？
---

CUDA 二进制工具是一组用于检查二进制文件内容的工具，比如 \`nvcc\`（即
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）输出的二进制文件。

其中一个工具 \`cuobjdump\` 可用于检查和操作整个主机二进制文件的内容，或者操作
通常嵌入在这些二进制文件中的 CUDA 专用 \`cubin\` 文件。

另一个工具 \`nvidisasm\` 用于操作 \`cubin\` 文件。它可以提取
[SASS 汇编器](/gpu-glossary/device-software/streaming-assembler)输出并进行操作，
例如构建控制流图、把汇编指令映射到 CUDA 程序文件中的行。

你可以在[这里](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)找到
它们的文档。
`,english:`CUDA Binary Utilities`,intuition:`程序运行慢时，查看编译产物比只看源码更接近真正原因。`,mechanism:`cuobjdump 检查 fatbin、PTX 和 cubin；nvdisasm 分析 cubin，显示 SASS、控制流和行号映射。`,pitfall:`上游中文稿中的 nvidisasm 是笔误，工具名是 nvdisasm。`,practice:`以 -lineinfo 构建，结合资源报告和反汇编定位热点。`},{id:`cuda-c`,path:`host-software/cuda-c.md`,title:` CUDA C++ 编程语言`,group:`host-software`,experiment:`host`,related:[`cuda-programming-model`,`kernel`,`thread-block-grid`,`shared-memory`,`thread-block`,`thread`,`nvcc`],links:[`https://modal.com`,`https://modal.com/docs/guide/cuda`],headings:[],images:[],markdown:`---
title: 什么是 CUDA C++ 编程语言？
---

CUDA C++ 是作为 C++ 编程语言的扩展，对
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model) 的一种实现。

CUDA C++ 在 C++ 之上增加了若干特性，以实现
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)，包括：

- 使用 **\`__global__\`** 进行[内核](/gpu-glossary/device-software/kernel)定义。CUDA
  [内核](/gpu-glossary/device-software/kernel)以 C++ 函数实现，它们接收指针
  参数、返回类型为 \`void\`，并用该关键字标注。
- 使用 **\`<<<>>>\`** 进行[内核](/gpu-glossary/device-software/kernel)启动。
  [内核](/gpu-glossary/device-software/kernel)通过三尖括号语法从 CPU 主机执行，
  该语法用于设置[线程块网格](/gpu-glossary/device-software/thread-block-grid)的维度。
- 使用 \`shared\` 关键字进行[共享内存](/gpu-glossary/device-software/shared-memory)分配、
  使用 \`__syncthreads()\` 内建函数进行**屏障同步**，以及使用 \`blockDim\` 和 \`threadIdx\`
  内建变量进行[线程块](/gpu-glossary/device-software/thread-block)和
  [线程](/gpu-glossary/device-software/thread)索引。

CUDA C++ 程序由主机 C/C++ 编译器驱动（如 \`gcc\`）与
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)（即 \`nvcc\`）共同编译。

关于如何在 [Modal](https://modal.com) 上使用 CUDA C++，请参阅
[这篇指南](https://modal.com/docs/guide/cuda)。
`,english:`CUDA C++`,intuition:`在熟悉的 C++ 上添加线程编号、共享内存和启动语法，就能表达设备并行工作。`,mechanism:`__global__ 定义 kernel，<<<grid,block>>> 启动，__shared__ 声明共享内存，__syncthreads() 做块内同步。`,pitfall:`shared 不是正确的 CUDA C++ 声明关键字，必须写 __shared__；kernel 异步启动后还需检查错误。`,practice:`从向量加法开始，核实设备指针、边界、同步和错误返回。`},{id:`cuda-driver-api`,path:`host-software/cuda-driver-api.md`,title:` CUDA 驱动 API`,group:`host-software`,experiment:`host`,related:[`global-memory`,`cuda-runtime-api`,`libcuda`,`cuda-c`],links:[`https://docs.nvidia.com/cuda/cuda-driver-api/index.html`,`https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html#driver-vs-runtime-api`,`https://docs.nvidia.com/cuda/cuda-c-best-practices-guide`,`https://github.com/mikex86/LibreCuda`,`https://github.com/tinygrad`,`https://github.com/tinygrad/tinygrad/blob/77f7ddf62a78218bee7b4f7b9ff925a0e581fcad/tinygrad/runtime/ops_nv.py`],headings:[],images:[`cuda-toolkit.svg`],markdown:`---
title: 什么是 CUDA 驱动 API？
---

[CUDA 驱动 API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) 是 NVIDIA
CUDA 驱动的用户态组件。它提供了 C 标准库用户所熟悉的工具，例如用于在 GPU 设备上
分配[内存](/gpu-glossary/device-software/global-memory)的 \`cuMalloc\` 函数。

![CUDA 工具包。CUDA 驱动 API 位于应用程序或其他工具包组件与 GPU 之间。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

很少有 CUDA 程序会直接使用 CUDA 驱动 API 编写，它们转而使用
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)。详见 CUDA 驱动 API
文档的[这一节](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html#driver-vs-runtime-api)。

CUDA 驱动 API 一般不做静态链接，而是动态链接，在 Linux 系统上通常名为
[libcuda.so](/gpu-glossary/host-software/libcuda)。

CUDA 驱动 API 具有二进制兼容性：针对旧版本 CUDA 驱动 API 编译的应用，可以在装有
更新版本 CUDA 驱动 API 的系统上运行。也就是说，操作系统的二进制加载器可能会加载
较新版本的 CUDA 驱动 API，而程序的功能保持不变。

关于分发 [CUDA C/C++](/gpu-glossary/host-software/cuda-c) 应用的细节，请参阅 NVIDIA
的 [CUDA C/C++ 最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide)。

CUDA 驱动 API 是闭源的。你可以在
[这里](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)找到它的文档。

虽然这些项目并不常用，但也有一些项目试图提供或使用 CUDA 驱动 API 的开源替代方案，
例如 [LibreCuda](https://github.com/mikex86/LibreCuda) 和
[tinygrad](https://github.com/tinygrad)。详情请参阅
[它们的源代码](https://github.com/tinygrad/tinygrad/blob/77f7ddf62a78218bee7b4f7b9ff925a0e581fcad/tinygrad/runtime/ops_nv.py)。
`,english:`CUDA Driver API`,intuition:`更底层的控制接口让程序明确管理设备上下文、模块、函数与启动参数。`,mechanism:`用户态驱动通过 libcuda 提供 cuInit、cuMemAlloc、cuLaunchKernel 等接口，向内核驱动提交任务。`,pitfall:`驱动 API 的分配函数是 cuMemAlloc；cudaMalloc 属于 Runtime API，cuMalloc 是原文笔误。`,practice:`需要模块加载或精细上下文控制时使用 Driver API，并核实生命周期。`},{id:`cuda-graph`,path:`host-software/cuda-graph.md`,title:` CUDA Graph`,group:`host-software`,experiment:`graphs`,related:[`kernel`,`overhead`,`cuda-runtime-api`],links:[`https://modal.com/docs/guide/high-performance-llm-inference`,`https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html`,`https://modal.com/docs/guide/memory-snapshots`],headings:[],images:[],markdown:`---
title: 什么是 CUDA Graph？
---

CUDA Graph 是一张由[内核](/gpu-glossary/device-software/kernel)启动以及其他
工作构成的图，可以由主机一次性提交给设备。

CUDA Graph 的主要使用场景，是降低主机在短时间内识别、配置并提交大量
[内核](/gpu-glossary/device-software/kernel)所带来的
[开销](/gpu-glossary/perf/overhead)。每次启动大约需要若干微秒，因此如果需要在几
毫秒内启动数百个[内核](/gpu-glossary/device-software/kernel)，这部分开销
会非常明显。[低延迟 LLM 推理](https://modal.com/docs/guide/high-performance-llm-inference)
通常就属于这种情况。

CUDA Graph 最常见的创建方式是通过
[CUDA Runtime](/gpu-glossary/host-software/cuda-runtime-api) 中的流捕获 API，它可以把
单个 CUDA 流上发生的所有操作捕获下来，之后再重放，例如

\`\`\`cpp
// 捕获
cudaStreamBeginCapture(stream);
kernelGemm<<<{32, 20},64,19200,stream>>>(a, b, c);
kernelEpilogue<<<{256,2},{8,32},0,stream>>>(c, c);
cudaStreamEndCapture(stream, &graph);

// 启动
cudaGraphInstantiate(&graphExec, graph, flags);
cudaGraphLaunch(graphExec, stream);
\`\`\`

NVIDIA 在[这里](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
记录了 [CUDA Runtime](/gpu-glossary/host-software/cuda-runtime-api) 对 CUDA Graph 的
接口。

该 API 被 PyTorch 封装，例如通过 \`torch.cuda.graph\` 上下文管理器，这也是在神经网络
训练和推理中通常捕获 CUDA Graph 的方式。

下面是一个示例 CUDA Graph，捕获自一块执行 \`torch.Linear\` 层的 B200 GPU：

\`\`\`
┌─────────────────────────────────────────────────────────────────────────┐
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          NODE 0: KERNEL                           │  │
│  ├───────────────────────────────────────────────────────────────────┤  │
│  │  ID:         0 (topoId: 1)                                        │  │
│  │  Kernel:     cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_      │  │
│  │              64x32x16_1x1x1_3_tnn_align1_bias_f32_relu            │  │
│  │              <<<{32,20},64,19200>>>                               │  │
│  │  Node handle: 0x0000564604539520                                  │  │
│  │  Func handle: 0x0000564603AFCC00                                  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                              │                                          │
│                              │                                          │
│                              ▼                                          │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          NODE 1: KERNEL                           │  │
│  ├───────────────────────────────────────────────────────────────────┤  │
│  │  ID:         1 (topoId: 0)                                        │  │
│  │  Kernel:     _ZN8cublasLt8epilogue4impl12globalKernelILi8E...     │  │
│  │              <<<{256,2},{8,32},0>>>                               │  │
│  │  Node handle: 0x0000564604539C88                                  │  │
│  │  Func handle: 0x00005646044770F0                                  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
\`\`\`

注意，[内核](/gpu-glossary/device-software/kernel)是通过指针标识的，例如
\`0x564603AFCC00\`。输入和输出同样由指针定义。这些以及其他对设备资源的引用会阻止
CUDA Graph 被序列化，使其不可移植，除非完整地对主机和设备内存进行
[检查点保存并随后恢复](https://modal.com/docs/guide/memory-snapshots)。
`,english:`CUDA Graphs`,intuition:`反复派发相同小任务时，先记录依赖关系，再一次提交整张任务表，可以减少逐次派工成本。`,mechanism:`先创建或捕获 DAG，实例化 executable graph，再反复 launch；节点仍遵守数据和执行依赖。`,pitfall:`Graphs 不提高单个 kernel 的算术峰值；首次构建和实例化成本不属于免费操作。`,practice:`Decode 的固定工作流可复用 graph，但需处理形状、指针地址和捕获限制。`},{id:`cuda-runtime-api`,path:`host-software/cuda-runtime-api.md`,title:` CUDA Runtime API`,group:`host-software`,experiment:`host`,related:[`cuda-driver-api`,`libcudart`],links:[`https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html#driver-vs-runtime-api`,`https://docs.nvidia.com/cuda/eula/index.html#attachment-a`,`https://docs.nvidia.com/cuda/cuda-runtime-api/index.html`],headings:[],images:[`cuda-toolkit.svg`],markdown:`---
title: 什么是 CUDA Runtime API？
---

CUDA Runtime API 封装了
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)，并为相同的函数提供
一套更高层的 API。

![CUDA 工具包。CUDA Runtime API 封装了 CUDA 驱动 API，使其更便于应用程序开发。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

出于更好的易用性，通常优先选择它而非
[驱动 API](/gpu-glossary/host-software/cuda-driver-api)，不过在内核启动的控制和
上下文管理方面有一些小注意点。更多内容请参阅 CUDA Runtime API 文档的
[这一节](https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html#driver-vs-runtime-api)。

根据 [NVIDIA CUDA 工具包 EULA 的附件 A](https://docs.nvidia.com/cuda/eula/index.html#attachment-a)，
Runtime API 可以静态链接，但并非必须如此。用于动态链接的共享对象文件在 Linux 系统上
通常名为 [libcudart.so](/gpu-glossary/host-software/libcudart)。

CUDA Runtime API 是闭源的。你可以在
[这里](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html)找到它的文档。
`,english:`CUDA Runtime API`,intuition:`大多数应用希望直接分配内存、拷贝和启动内核，不必显式管理所有上下文细节。`,mechanism:`Runtime API 是更高层接口，通常由 libcudart 实现并使用 Driver API，负责便利的初始化和 kernel 启动支持。`,pitfall:`安装 runtime 不等于安装完整驱动；cuda 与 cu 前缀分别属于不同层接口。`,practice:`框架部署时核对 runtime 依赖、驱动兼容性和流的使用方式。`},{id:`cuda-software-platform`,path:`host-software/cuda-software-platform.md`,title:` CUDA 软件平台`,group:`host-software`,experiment:`host`,related:[`cuda-device-architecture`,`cuda-programming-model`,`cutile-basic`,`cuda-c`,`nvcc`,`cuda-driver-api`,`cuda-runtime-api`,`kernel`,`cublas`,`cudnn`,`cutlass`,`cute-dsl`],links:[`https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf`],headings:[],images:[`cuda-toolkit.svg`],markdown:`---
title: 什么是 CUDA 软件平台？
---

CUDA 软件平台是一组用于开发 CUDA 程序的软件。

CUDA 是 _Compute Unified Device Architecture_ 的缩写。视上下文而定，“CUDA”可能指
不同的东西：[高层设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)、
[面向采用该设计的架构的并行编程模型](/gpu-glossary/device-software/cuda-programming-model)，
或者一个扩展 C 等高级语言以加入该编程模型的软件平台。

CUDA 的愿景在
[Lindholm 等人 2008 年的白皮书](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)中
阐述。我们强烈推荐这篇论文，NVIDIA 文档中的许多论断、图表乃至特定表述都源自此。

这里我们聚焦于 CUDA 的_软件平台_。虽然针对 FORTRAN、Python 和
[BASIC](/gpu-glossary/host-software/cutile-basic) 等其他语言也存在 CUDA 软件平台，
但我们将聚焦于占主导地位的
[CUDA C++](/gpu-glossary/host-software/cuda-c) 版本。

该平台大致可分为用于_构建_应用程序的组件（比如
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc) 工具链），以及在应用程序
_内部_或由应用程序_调用_的组件（比如
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api) 和
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)），如下图所示。

![CUDA 工具包。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

构建在这些 API 之上的，是面向通用和特定领域的高性能
[内核](/gpu-glossary/device-software/kernel)库，比如用于线性代数的
[cuBLAS](/gpu-glossary/host-software/cublas)、用于深度神经网络的
[cuDNN](/gpu-glossary/host-software/cudnn)，以及用于自行组合此类内核的工具，比如
[CUTLASS](/gpu-glossary/host-software/cutlass) 和
[CuTe DSL](/gpu-glossary/host-software/cute-dsl)。
`,english:`CUDA Software Platform`,intuition:`一个 GPU 程序既需要建造工具，也需要运行时的执行服务，两者共同形成软件平台。`,mechanism:`编译侧包括 nvcc、ptxas 和链接器；运行侧包括库、Runtime API、Driver API 及驱动；管理与分析走旁路。`,pitfall:`CUDA 既可指架构、模型也可指工具平台，沟通时先明确所指。`,practice:`定位报错时先问是编译、链接、加载、启动还是执行阶段。`},{id:`cudnn`,path:`host-software/cudnn.md`,title:` cuDNN`,group:`host-software`,experiment:`tensor`,related:[`kernel`,`cuda-software-platform`,`cublas`,`cuda-graph`,`shared-memory`,`memory-bandwidth`,`streaming-multiprocessor-architecture`,`cutlass`],links:[`https://docs.nvidia.com/deeplearning/cudnn/frontend/v1.14.0/developer/graph-api.html`,`https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/developer/overview.html`,`https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html`,`https://docs.nvidia.com/deeplearning/cudnn/`,`https://github.com/NVIDIA/cudnn-frontend`],headings:[],images:[],markdown:`---
title: 什么是 cuDNN？
---

NVIDIA 的 cuDNN（CUDA Deep Neural Network）是一个原语库，用于构建 GPU 加速的深度
神经网络。

cuDNN 为神经网络中频繁出现的运算提供高度优化的
[内核](/gpu-glossary/device-software/kernel)。这些运算包括卷积、自注意力
（包括缩放点积注意力，即“Flash Attention”）、矩阵乘法、各类归一化、池化等等。

cuDNN 是 [CUDA 软件平台](/gpu-glossary/host-software/cuda-software-platform)应用层的
关键库，它的姊妹库是 [cuBLAS](/gpu-glossary/host-software/cublas)。PyTorch 等深度学习
框架通常使用 [cuBLAS](/gpu-glossary/host-software/cublas) 处理通用线性代数，比如构成
稠密（全连接）层核心的矩阵乘法；而对于卷积层、归一化例程和注意力机制等更专用的
原语，则依赖 cuDNN。

在现代 cuDNN 代码中，计算被表达为运算图，可以通过声明式的
[Graph API](https://docs.nvidia.com/deeplearning/cudnn/frontend/v1.14.0/developer/graph-api.html)
使用开源的
[Python 与 C++ 前端 API](https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/developer/overview.html)
来构建（注意不要与 [CUDA Graph](/gpu-glossary/host-software/cuda-graph) 混淆）。

该 API 允许开发者把一系列运算定义成图，cuDNN 随后可以对其进行分析并执行优化，
其中最重要的是运算融合。在运算融合中，像 Convolution + Bias + ReLU 这样的一串运算
会被合并（“融合”）成单个运算，并以单个
[内核](/gpu-glossary/device-software/kernel)运行。运算融合通过在整个运算
序列中把程序的中间结果保留在
[共享内存](/gpu-glossary/device-software/shared-memory)里，从而降低对
[内存带宽](/gpu-glossary/perf/memory-bandwidth)的需求。

这些前端与更底层的闭源
[C 后端](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)交互，
该后端为遗留用例或直接的 C FFI 提供一套 API。

对于任意给定的运算，cuDNN 会维护多套底层实现，并使用（未公开的）内部启发式算法，
针对目标[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)、
数据类型和输入规模选出性能最佳的那一套。

cuDNN 最初成名于在 Ampere
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture) GPU 上
加速卷积神经网络。对于运行在 Hopper 尤其是 Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)上的
Transformer 神经网络，NVIDIA 则更倾向于强调
[CUTLASS](/gpu-glossary/host-software/cutlass) 库。

想了解更多关于 cuDNN 的信息，请参阅
[cuDNN 官方文档](https://docs.nvidia.com/deeplearning/cudnn/)，以及
[开源前端 API](https://github.com/NVIDIA/cudnn-frontend)。
`,english:`cuDNN`,intuition:`神经网络中常见的卷积、归一化和注意力可以由专门的库实现并组合优化。`,mechanism:`cuDNN 前端以运算图描述任务，后端选择实现，可能把相邻运算融合以减少中间内存流量。`,pitfall:`cuDNN Graph API 与 CUDA Graphs 是不同层次的概念；融合也不保证中间值只存在 shared memory。`,practice:`验证算子、形状、精度与支持引擎，测量融合前后的整体时间。`},{id:`cupti`,path:`host-software/cupti.md`,title:` NVIDIA CUDA 性能分析工具接口`,group:`host-software`,experiment:`host`,related:[`cuda-c`,`parallel-thread-execution`,`streaming-assembler`,`nsight-systems`],links:[`https://modal.com/docs/examples/torch_profiling`,`https://docs.nvidia.com/cupti/`],headings:[],images:[],markdown:`---
title: 什么是 NVIDIA CUDA 性能分析工具接口？
abbreviation: CUPTI
---

NVIDIA CUDA 性能分析工具接口（CUPTI）提供了一组 API，用于分析 GPU 上
[CUDA C++](/gpu-glossary/host-software/cuda-c)、
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 和
[SASS](/gpu-glossary/device-software/streaming-assembler) 代码的执行。关键在于，它
能在 CPU 主机与 GPU 设备之间同步时间戳。

例如，[NSight Systems Profiler](/gpu-glossary/host-software/nsight-systems) 和
[PyTorch Profiler](https://modal.com/docs/examples/torch_profiling) 都使用了 CUPTI 的
接口。

你可以在[这里](https://docs.nvidia.com/cupti/)找到它的文档。

关于对运行在 Modal 上的 GPU 应用使用性能分析工具的细节，请参阅
[我们文档中的这个示例](/docs/examples/torch_profiling)。
`,english:`CUDA Profiling Tools Interface · CUPTI`,intuition:`解释性能要把主机提交和设备执行放到同一个可比较的时间轴上。`,mechanism:`CUPTI 提供活动跟踪、回调和性能数据等接口，被系统级分析工具使用以关联 CPU/GPU 事件。`,pitfall:`采集会引入开销，采样窗口和关联 ID 也不能忽略。`,practice:`先用系统时间线定位空隙，再深入 kernel 指标与 SASS。`},{id:`cute-dsl`,path:`host-software/cute-dsl.md`,title:` CuTe DSL`,group:`host-software`,experiment:`tensor`,related:[`kernel`,`cutlass`,`cuda-c`,`cublas`,`cudnn`,`thread-block`,`warp`,`cute`,`cuda-programming-model`,`thread`,`thread-block-grid`,`global-memory`,`memory-coalescing`,`perf`,`streaming-multiprocessor-architecture`,`parallel-thread-execution`,`streaming-assembler`,`tensor-core`,`tensor-memory`,`tensor-memory-accelerator`],links:[`https://graphics.stanford.edu/papers/brookgpu/brookgpu.pdf`,`https://modal.com/notebooks/modal-labs/examples/nb-Vnwf5bQck2WSSETJUPk2UD`,`https://mlir.llvm.org/`,`https://arxiv.org/abs/2603.05451`,`https://modal.com/blog/reverse-engineer-flash-attention-4`,`https://docs.nvidia.com/cutlass/4.4.2/media/docs/pythonDSL/cute_dsl.html`,`https://developer.nvidia.com/blog/achieve-cutlass-c-performance-with-python-apis-using-cute-dsl/`],headings:[],images:[],markdown:`---
title: 什么是 CuTe DSL？
---

CuTe DSL 是一门基于 Python 的领域特定语言（DSL），用于以高性能和高开发效率编写
并动态编译[内核](/gpu-glossary/device-software/kernel)。

CuTe DSL 是 [CUTLASS](/gpu-glossary/host-software/cutlass) 的一部分，后者是一组
[CUDA C++](/gpu-glossary/host-software/cuda-c) 模板和 DSL。与
[cuBLAS](/gpu-glossary/host-software/cublas) 或
[cuDNN](/gpu-glossary/host-software/cudnn) 提供可直接调用的现成内核来应对常见运算
不同，CUTLASS 技术栈提供的是用于可组合地定义高性能内核的工具。

CuTe DSL 的核心抽象包括布局、张量、硬件原子和分块运算。布局描述数据在内存中以及
跨线程的组织方式。张量把数据指针或迭代器与布局元数据结合起来。原子表示矩阵乘加
（MMA）、内存复制等基本硬件运算。分块运算描述原子如何跨
[线程块](/gpu-glossary/device-software/thread-block)和
[warp](/gpu-glossary/device-software/warp)应用。底层细节请参阅
[CuTe](/gpu-glossary/host-software/cute)。

从 Python 启动 CuTe DSL 内核时，Python 程序会调用一个 \`@cute.jit\` 函数，而该函数
又会启动一个 \`@cute.kernel\` 函数。

\`@cute.jit\` 装饰器声明一个经 JIT 编译的函数，可以从 Python 或其他 CuTe DSL 函数
中调用。\`@cute.kernel\` 装饰器定义一个 GPU 内核函数，可以由 \`@cute.jit\` 函数启动。
Python 代码不能直接调用 \`@cute.kernel\` 函数。

例如，我们来看一个朴素的（未优化的）CuTe DSL 内核，它对两个一维张量做逐元素相加
——这是 GPU 编程的“你好世界”，可以追溯到
[Ian Buck 的 Brook 框架](https://graphics.stanford.edu/papers/brookgpu/brookgpu.pdf)，
它先于并启发了
[CUDA](/gpu-glossary/device-software/cuda-programming-model)。你可以编辑这个内核，并
使用[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-Vnwf5bQck2WSSETJUPk2UD)
在一块 B200 GPU 上运行它。

\`\`\`python
import cutlass.cute as cute
import torch

Tensor = cute.Tensor | torch.Tensor


@cute.kernel
def elem_add_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    thread_x, _, _ = cute.arch.thread_idx()

    i = block_x * block_dim_x + thread_x

    if i < out.shape[0]:
        out[i] = a[i] + b[i]


@cute.jit
def elem_add(a: Tensor, b: Tensor, out: Tensor):
    n = out.shape[0]
    threads_per_block = 128
    blocks = (n + threads_per_block - 1) // threads_per_block

    elem_add_kernel(a, b, out).launch(
        grid=(blocks, 1, 1),
        block=(threads_per_block, 1, 1),
    )
\`\`\`

\`elem_add_kernel\` 函数就是[内核](/gpu-glossary/device-software/kernel)。每个
[线程](/gpu-glossary/device-software/thread)计算一个输出元素。全局元素索引 \`i\` 由
[线程块](/gpu-glossary/device-software/thread-block)索引、块内线程数以及块内线程
索引计算得到：

\`\`\`python
i = block_x * block_dim_x + thread_x
\`\`\`

\`elem_add\` 函数计算出覆盖输出张量所需的线程块数量，并以一维的
[线程块网格](/gpu-glossary/device-software/thread-block-grid)启动该内核。

这个示例是用于教学的，并未做优化。即便如此，它展示了一个很好的基础访问模式：相邻
线程读取 \`a\` 和 \`b\` 中相邻的元素，然后写入 \`out\` 中相邻的元素。这正是对
[全局内存](/gpu-glossary/device-software/global-memory)进行内存合并访问所需的模式；
参见[内存合并访问](/gpu-glossary/perf/memory-coalescing)。

布局方面的考量是 CuTe DSL 有助于编写高性能内核的原因之一。围绕
[性能](/gpu-glossary/perf)做工程设计并不容易，因为内核必须与硬件紧密映射：哪些
线程处理哪些数据、内存如何访问、工作如何分块，以及生成的代码应使用哪些硬件运算。
CuTe DSL 允许程序员显式地表达这些映射，同时在不同形状和
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间
复用大量相同的内核代码。

对来自其他领域、专注性能的工程师来说，这可能会让人意外——一个用 Python 这样的
解释型语言编写的程序，怎么可能与用编译型语言编写的程序竞争？

答案是，CuTe DSL 内核会进行即时（JIT）编译。Python 源代码被转换为抽象语法树
（AST），用代理参数进行追踪，然后被编译。请注意，JIT 编译的代码只支持 Python
语义的一个子集。

截至撰稿时，在 CUTLASS 4.x 中，编译栈会依次经过
[多级中间表示（MLIR）](https://mlir.llvm.org/)、[PTX](/gpu-glossary/device-software/parallel-thread-execution)
IR，最终生成面向具体设备的 [SASS](/gpu-glossary/device-software/streaming-assembler)，
然后才会执行。

以 [FlashAttention-4](https://arxiv.org/abs/2603.05451) 内核为例。我们对这份开源代码
的[剖析文章](https://modal.com/blog/reverse-engineer-flash-attention-4)详细讲解了它如何
利用流水线化的 warp 特化、[Tensor Core](/gpu-glossary/device-hardware/tensor-core)
运算，以及 [Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)和
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)运算，
直接从 CuTe DSL 达到最先进的性能。

想了解更多关于 CuTe DSL 的细节，请参阅 NVIDIA 的
[CuTe DSL 文档](https://docs.nvidia.com/cutlass/4.4.2/media/docs/pythonDSL/cute_dsl.html)
和 [CuTe DSL 概览博客](https://developer.nvidia.com/blog/achieve-cutlass-c-performance-with-python-apis-using-cute-dsl/)。
`,english:`CuTe DSL`,intuition:`用 Python 描述布局和硬件操作，再即时编译，兼顾开发便利和明确的硬件映射。`,mechanism:`@cute.jit 定义主机侧编译入口，@cute.kernel 描述设备 kernel，布局和 tile 操作映射到目标架构指令。`,pitfall:`Python 语法只是前端，不代表设备上用 Python 解释器逐行执行。`,practice:`把编译预热与稳态计时分开，并验证线程和 tensor 的映射关系。`},{id:`cute`,path:`host-software/cute.md`,title:` CuTe`,group:`host-software`,experiment:`tensor`,related:[`cutlass`,`cuda-c`,`memory-hierarchy`,`thread-hierarchy`,`cute-dsl`,`nvcc`,`kernel`,`streaming-multiprocessor-architecture`,`memory-bound`,`perf`],links:[`https://en.cppreference.com/cpp/language/templates`,`https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/`,`https://doc.rust-lang.org/rust-by-example/generics.html`,`https://arxiv.org/abs/2601.05972`,`https://arxiv.org/abs/2603.02298`,`https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/cute/index.html`,`https://research.colfax-intl.com/tutorial-matrix-transpose-in-cutlass/`,`https://modal.com/notebooks/modal-labs/examples/nb-owEUD0kdSVeL4KeEX5sjh1`],headings:[],images:[],markdown:`---
title: 什么是 CuTe？
---

CUDA Templates（CuTe）是 [CUTLASS](/gpu-glossary/host-software/cutlass) 中一个
仅含头文件的 [CUDA C++](/gpu-glossary/host-software/cuda-c) 库，用于描述和操作
由[数据](/gpu-glossary/device-software/memory-hierarchy)和
[线程](/gpu-glossary/device-software/thread-hierarchy)构成的张量。

顾名思义，CuTe 使用 CUDA C++
[模板](https://en.cppreference.com/cpp/language/templates)。模板是 C++ 中
[参数化多态](https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/)的实现方式，
你可能在其他语言中以
[泛型](https://doc.rust-lang.org/rust-by-example/generics.html)的形式见过它。
多态函数只需编写一次，却可以作用于不同类型的输入。请勿将 CuTe 与
[CuTe DSL](/gpu-glossary/host-software/cute-dsl) 混淆，后者通过 Python 中的
领域特定语言（DSL）来暴露 CuTe/CUTLASS。

CuTe 类型系统的核心是 \`Layout\`。\`Layout\` 描述了对 CuTe \`Tensor\` 的规则访问模式。
\`Tensor\` 将一个 \`Layout\` 与指向[内存](/gpu-glossary/device-software/memory-hierarchy)的指针组合在一起。
关键在于，这些 \`Layout\` 是可组合的——它们构成一个
[范畴](https://arxiv.org/abs/2601.05972)，并具有
[丰富的代数结构](https://arxiv.org/abs/2603.02298)，因而兼具表达力与结构性。
请注意，\`Layout\` 本身又由 \`Shape\` 和 \`Stride\` 元组组成，用于描述内存范围以及
如何遍历它们。

CuTe 利用类型系统编码关键的程序元数据，比如内存组织、跨步访问和分块，使得
[编译器](/gpu-glossary/host-software/nvcc)能够检查正确性的多个方面，
并在应用优化时保持各种不变量。这让
[内核](/gpu-glossary/device-software/kernel)可以实现非常高层次的元编程，
同时不牺牲性能。例如，同一个模板可以针对多种
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
编译出高度优化的内核。由于布局在编译期就已解析，内存访问不携带任何额外的
运行时开销，否则这点开销就足以毁掉[访存受限](/gpu-glossary/perf/memory-bound)负载的
[性能](/gpu-glossary/perf)。

想了解更多细节，请参阅 NVIDIA 的
[CuTe 文档](https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/cute/index.html)。

下面这个基于 CuTe 的矩阵转置内核，基于
[Colfax International 的这篇文章](https://research.colfax-intl.com/tutorial-matrix-transpose-in-cutlass/)中最初的“朴素”实现，
展示了 CuTe 的核心特性与类型——模板、形状、布局和张量。你可以通过
[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-owEUD0kdSVeL4KeEX5sjh1)
在 H100 上运行它。

\`\`\`cpp
// CuTe 的一个技巧：仅用 Layout 就能转置一个行主序矩阵
template <typename T>
__global__ void transpose_kernel(const T* __restrict__ d_S,
                                 T* __restrict__ d_D,
                                 int M, int N)
{
    // 定义线程块所处理分块的 Shape
    using b = Int<32>;
    auto block_shape = make_shape(b{}, b{});

    // 定义输入/输出 Tensor 的 Shape
    auto tensor_shape = make_shape(M, N);

    // 定义输入与输出 Tensor 在全局内存中的 Layout
    auto gmemLayoutS  = make_layout(tensor_shape, GenRowMajor{}); // 输入：行主序
    auto gmemLayoutDT = make_layout(tensor_shape, GenColMajor{}); // 输出：列主序

    // 构造 Tensor
    auto tensor_S  = make_tensor(make_gmem_ptr(d_S), gmemLayoutS);
    auto tensor_DT = make_tensor(make_gmem_ptr(d_D), gmemLayoutDT);

    // 定义 Tensor 的分块方式（作为“Tensor 的 Tensor”）
    auto tiled_tensor_S  = tiled_divide(tensor_S,  block_shape);
    auto tiled_tensor_DT = tiled_divide(tensor_DT, block_shape);

    // 取出该线程块将要处理的分块
    auto tile_S  = tiled_tensor_S (make_coord(_, _), blockIdx.x, blockIdx.y);
    auto tile_DT = tiled_tensor_DT(make_coord(_, _), blockIdx.x, blockIdx.y);

    // 为线程块中的线程创建 Layout
    auto thr_layout = make_layout(
        make_shape(Int<8>{}, Int<32>{}),
        GenRowMajor{}
    );

    // 取出该线程将要处理的分块
    auto thr_tile_S  = local_partition(tile_S,  thr_layout, threadIdx.x);
    auto thr_tile_DT = local_partition(tile_DT, thr_layout, threadIdx.x);

    // 在寄存器内存中定义一个“Tensor”
    auto rmem = make_tensor_like<T>(thr_tile_S);

    // 将分块复制到寄存器
    copy(thr_tile_S, rmem);
    // 将分块从寄存器复制出来，就如同它是列主序一样
    copy(rmem, thr_tile_DT);
}
\`\`\`
`,english:`CuTe`,intuition:`形状和步幅决定每个逻辑坐标落在哪个内存地址，布局代数让这些映射可以组合。`,mechanism:`Layout 由 shape 和 stride 等组成，Tensor 将指针与 Layout 结合；编译期信息帮助生成高效访问。`,pitfall:`逻辑转置视图并不总等于实际内存搬运，布局组合也必须匹配有效范围。`,practice:`用小尺寸索引手算核实布局，再扩展到线程分片和矩阵分块。`},{id:`cutile-basic`,path:`host-software/cutile-basic.md`,title:` cuTile BASIC`,group:`host-software`,experiment:`tensor`,related:[`cuda-tile-programming-model`],links:[`https://modal-cdn.com/BASIC_Oct64.pdf`,`https://developer.nvidia.com/blog/cuda-tile-programming-now-available-for-basic/`,`https://modal.com/notebooks/modal-labs/examples/nb-151VgRNHYEDuKSfxJRjV5N`],headings:[],images:[],markdown:`---
title: "什么是 cuTile BASIC？"
---

cuTile BASIC 是
[CUDA Tile 编程模型](/gpu-glossary/device-software/cuda-tile-programming-model)在
[BASIC 编程语言](https://modal-cdn.com/BASIC_Oct64.pdf)中的一种实现。

BASIC 是 Beginner's All-purpose Symbolic Instruction Code 的缩写。BASIC 是
20 世纪 60 年代设计的一种编程语言，注重易用性和交互式编程。它在
William Gates III 等早期微型计算机程序员中颇为流行。

cuTile BASIC 是
[作为愚人节玩笑发布的](https://developer.nvidia.com/blog/cuda-tile-programming-now-available-for-basic/)。
它确实是该编程模型的一种（尽管是玩具性质的）实现，同时也是其通用性的
一个演示。你可以通过
[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-151VgRNHYEDuKSfxJRjV5N)
在 B200 GPU 上运行下面这个向量加法的 cuTile BASIC 内核。cuTile BASIC 部分
就是借助这类 Notebook 开发出来的。

\`\`\`basic
10 REM 向量加法：C = A + B
20 INPUT N, A(), B()
30 DIM A(N), B(N), C(N)
40 TILE A(128), B(128), C(128)
50 LET C(BID) = A(BID) + B(BID)
60 OUTPUT C
70 END
\`\`\`
`,english:`cuTile BASIC`,intuition:`同一种 tile 模型也可以用不同语言表达，BASIC 玩具实现展示的是模型的通用性。`,mechanism:`示例声明 tile 并以块级编号处理向量元素，后端将描述转换为 GPU 工作。`,pitfall:`这是愚人节背景下的玩具实现，不应当作生产 CUDA 开发的标准路线。`,practice:`把它用于理解语言前端与编程模型的区别，实际工程核实工具成熟度。`},{id:`cutlass`,path:`host-software/cutlass.md`,title:` CUTLASS`,group:`host-software`,experiment:`tensor`,related:[`cuda-programming-model`,`kernel`,`cublas`,`cuda-c`,`cute`,`memory-hierarchy`,`thread-hierarchy`,`cute-dsl`,`thread`,`thread-block`,`streaming-multiprocessor-architecture`,`perf`,`tensor-core`],links:[`https://netlib.org/blas/blast-forum/`,`https://en.cppreference.com/cpp/language/templates`,`https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/`,`https://doc.rust-lang.org/rust-by-example/generics.html`,`https://github.com/nvidia/cutlass`,`https://research.colfax-intl.com/`],headings:[],images:[],markdown:`---
title: 什么是 CUTLASS？
---

CUDA Templates for Linear Algebra Subroutines and Solvers（CUTLASS）是一组抽象，
用于在 [CUDA](/gpu-glossary/device-software/cuda-programming-model)
[内核](/gpu-glossary/device-software/kernel)中实现高性能线性代数。

与 [cuBLAS](/gpu-glossary/host-software/cublas) 一样，CUTLASS 的命名源自
[基础线性代数子程序（BLAS）](https://netlib.org/blas/blast-forum/) 标准，
该标准提供用于线性代数计算的底层例程。与 cuBLAS 不同，CUTLASS 是用于构建
内核的工具包，而不是一个可直接调用的例程库。CUTLASS 主要与 BLAS 层级中的
第三层——通用矩阵乘法（GEMM）——相关联。

正如其名称所示，CUTLASS 包含一组
[CUDA C++](/gpu-glossary/host-software/cuda-c) 模板抽象。
[模板](https://en.cppreference.com/cpp/language/templates)是 C++ 中
[参数化多态](https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/)的实现方式，
你可能在其他语言中以
[泛型](https://doc.rust-lang.org/rust-by-example/generics.html)的形式见过它。
多态函数只需编写一次，却可以作用于不同类型的输入。

现代 CUTLASS 的核心是 [CuTe](/gpu-glossary/host-software/cute) 库，
它定义了 \`Layout\` 和 \`Tensor\` 类型，用于可组合地描述和操作由
[数据](/gpu-glossary/device-software/memory-hierarchy)和
[线程](/gpu-glossary/device-software/thread-hierarchy)构成的张量。请勿将其与
[CuTe DSL](/gpu-glossary/host-software/cute-dsl) 混淆，后者通过 Python 中的
领域特定语言（DSL）来暴露 CuTe/CUTLASS 模板。

在 CuTe 之上，CUTLASS 提供一个仅含头文件的 CUDA C++ 库，可在三个层面上工作：
整个 \`device\`、单个
[\`kernel\`](/gpu-glossary/device-software/kernel)，或由
[线程](/gpu-glossary/device-software/thread)构成的 \`collective\`
（通常是[线程块](/gpu-glossary/device-software/thread-block)）。在 \`collective\`
层面，矩阵-矩阵乘法通常被拆分为“mainloop”和“epilogue”。mainloop 表达核心
算法，比如分块策略；epilogue 描述后处理步骤，比如应用缩放因子或标量非线性
函数（在神经网络中很常见）。

CUTLASS 非常常被用来编写性能最高的一批内核，尤其是运行在较新
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
硬件上的矩阵-矩阵乘法内核。要达到接近峰值的
[性能](/gpu-glossary/perf)，这些内核需要精心编程以充分利用
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。

CUTLASS
[开源并可在 GitHub 上获取](https://github.com/nvidia/cutlass)。该库还包含许多
使用 CUTLASS 编写的、高性能的开源内核实现，这些实现在开源内核开发中经常被
当作参考。我们强烈推荐
[Colfax International 的 Jay Shah 撰写的热门教程](https://research.colfax-intl.com/)，
它们详细解释了 CUTLASS 的关键组件如何用于达到最大性能。不过请注意，
和大多数 C++ 模板元编程一样，CUTLASS 可不是给胆小鬼准备的！
`,english:`CUTLASS`,intuition:`造高性能矩阵内核需要能组合分块、搬运、矩阵原子与后处理的积木。`,mechanism:`CUTLASS 在 device、kernel、collective 等层级组合算法；mainloop 做核心乘加，epilogue 做缩放、偏置等后处理。`,pitfall:`CUTLASS 不是像 cuBLAS 那样仅提供固定调用接口的闭源库，模板选择仍需要专业调优。`,practice:`以官方示例为起点，核实目标 SM、精度、布局、tile 及资源需求。`},{id:`libcuda`,path:`host-software/libcuda.md`,title:` libcuda.so`,group:`host-software`,experiment:`host`,related:[`cuda-driver-api`],links:[],headings:[],images:[],markdown:`---
title: 什么是 libcuda.so？
---

在 Linux 系统上，实现 [CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)
的二进制共享对象文件的常见名称。CUDA 程序会动态链接它。如果它缺失，
通常意味着驱动没有正确安装。
`,english:`libcuda.so`,intuition:`应用需要找到用户态驱动的动态库，才能进入 CUDA Driver API。`,mechanism:`Linux 动态加载器解析 libcuda.so，库再与实际内核驱动协作。Toolkit 的 stub 仅用于链接场景。`,pitfall:`把 stub 库放进运行搜索路径不能替代真正的驱动库。`,practice:`容器中检查驱动库挂载与动态库搜索路径，不要随意覆盖宿主驱动。`},{id:`libcudart`,path:`host-software/libcudart.md`,title:` libcudart.so`,group:`host-software`,experiment:`host`,related:[`cuda-runtime-api`],links:[],headings:[],images:[],markdown:`---
title: 什么是 libcudart.so？
---

在 Linux 系统上，实现 [CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)
的二进制共享对象文件的常见名称。部署后的 CUDA 二进制文件通常会静态链接这个
文件，而基于 CUDA Toolkit 构建的库和框架（比如 PyTorch）则通常会动态加载它。
`,english:`libcudart.so`,intuition:`Runtime API 的函数也需要具体实现，libcudart 就是常见的实现库名称。`,mechanism:`程序可以静态或动态链接 CUDA Runtime，框架部署往往需要匹配其打包和加载策略。`,pitfall:`libcudart、libcuda 和 NVIDIA 内核驱动不是可互换的文件。`,practice:`排查库缺失时检查 ldd、运行搜索路径和框架安装方式。`},{id:`libnvml`,path:`host-software/libnvml.md`,title:` libnvml.so`,group:`host-software`,experiment:`host`,related:[`nvml`],links:[],headings:[],images:[],markdown:`---
title: 什么是 libnvml.so？
---

在 Linux 系统上，实现 [NVML](/gpu-glossary/host-software/nvml) 各项功能的
二进制共享对象文件的常见名称。
`,english:`libnvml.so`,intuition:`设备监控也有自己的共享库实现，不必通过解析命令行表格获取数据。`,mechanism:`Linux 上 NVML 管理接口通常由名为 libnvidia-ml.so 的共享库暴露，供 nvidia-smi 和监控程序调用。`,pitfall:`词条标题 libnvml.so 是概念性名称；实际常见文件名是 libnvidia-ml.so.1。`,practice:`监控容器需要可见的 NVML 驱动库与设备权限。`},{id:`nsight-systems`,path:`host-software/nsight-systems.md`,title:` NVIDIA Nsight Systems`,group:`host-software`,experiment:`host`,related:[`cuda-c`,`perf`,`cupti`],links:[`https://docs.nvidia.com/nsight-systems/index.html`,`https://www.youtube.com/watch?v=dUDGO66IadU`,`https://modal.com/docs/examples/torch_profiling`],headings:[],images:[],markdown:`---
title: 什么是 NVIDIA Nsight Systems？
---

NVIDIA Nsight Systems 是一款面向
[CUDA C++](/gpu-glossary/host-software/cuda-c) 程序的性能调试工具。它在图形界面中
集成了性能分析（profiling）、跟踪（tracing）和系统专家分析。

没有人会一觉醒来就说：“今天我要用一套专有的软件栈，在一块难用又昂贵的硬件上
写一个程序。”相反，只有当普通计算硬件的性能不足以解决某个计算问题时，人们
才会选择 GPU。因此，[几乎所有 GPU 程序都对性能敏感](/gpu-glossary/perf)，
而 Nsight Systems 或其他构建在
[CUDA 性能分析工具接口（CUPTI）](/gpu-glossary/host-software/cupti)之上的工具
所支持的性能调试工作流，就成了至关重要的一环。

你可以在[这里](https://docs.nvidia.com/nsight-systems/index.html)找到它的文档，
但[观看别人使用这个工具](https://www.youtube.com/watch?v=dUDGO66IadU)通常更有帮助。
关于如何在 Modal 上分析 GPU 应用的细节，请参阅
[我们的文档](https://modal.com/docs/examples/torch_profiling)。
`,english:`NVIDIA Nsight Systems`,intuition:`先看全局时间线，才能判断 GPU 是在算、在搬，还是在等主机。`,mechanism:`系统级跟踪把 CUDA API、kernel、内存拷贝和 CPU 事件放在时间轴上，揭示启动间隙、串行化和同步。`,pitfall:`Nsight Systems 偏重系统级时序，Nsight Compute 偏重单 kernel 的硬件指标。`,practice:`先定位端到端热点，再对目标 kernel 做深入采集。`},{id:`nvcc`,path:`host-software/nvcc.md`,title:` NVIDIA CUDA 编译器驱动`,group:`host-software`,experiment:`compilation`,related:[`cuda-c`,`parallel-thread-execution`,`streaming-assembler`,`cuda-binary-utilities`,`compute-capability`,`streaming-multiprocessor-architecture`,`nvidia-gpu-drivers`],links:[`https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/`],headings:[],images:[],markdown:`---
title: 什么是 NVIDIA CUDA 编译器驱动？
abbreviation: nvcc
---

NVIDIA CUDA 编译器驱动是用于编译
[CUDA C/C++](/gpu-glossary/host-software/cuda-c) 程序的工具链。它输出符合主机 ABI
的二进制可执行文件，其中包含 [PTX](/gpu-glossary/device-software/parallel-thread-execution)
和/或 [SASS](/gpu-glossary/device-software/streaming-assembler)，用于在 GPU 上执行——
这就是所谓的“fat binary”。这些二进制文件可以用检查其他二进制文件时所用的
同样工具来检视，比如 Linux 上的 \`readelf\`，此外还可以用专门的
[CUDA 二进制工具](/gpu-glossary/host-software/cuda-binary-utilities)来操作。

其中包含的 [PTX](/gpu-glossary/device-software/parallel-thread-execution) 代码
的版本由[计算能力](/gpu-glossary/device-software/compute-capability)决定，
通过向 \`--gpu-architecture\` 或 \`--gpu-code\` 选项传入 \`compute_XYz\` 值来配置。

其中包含的 [SASS](/gpu-glossary/device-software/streaming-assembler) 代码的
版本由 [SM 架构版本](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)决定，
同样通过向 \`--gpu-architecture\` 或 \`--gpu-code\` 选项传入 \`sm_XYz\` 值来配置。
向 \`--gpu-code\` 传入 \`compute_XYz\` 还会触发生成与
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 版本相同的
[SASS](/gpu-glossary/device-software/streaming-assembler) 代码。

主机/CPU 代码的编译使用主机系统的编译器驱动完成，比如 \`gcc\` 编译器驱动。
请注意，编译器驱动不要与硬件驱动（比如
[NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)）相混淆。

\`nvcc\` 的文档可以在[这里](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
找到。
`,english:`NVIDIA CUDA Compiler Driver · nvcc`,intuition:`一份 CUDA 源码里同时有 CPU 和 GPU 代码，需要工具链分开编译后再装进同一程序。`,mechanism:`主机代码交给主机编译器，device 代码生成 PTX，再经 ptxas 生成目标 cubin；fatbin 可包含多个目标及 PTX 后备。`,pitfall:`nvcc 是编译器驱动程序，不是控制硬件的 GPU 驱动。`,practice:`显式指定 -gencode，检查生成目标，避免把兼容性寄托在默认值上。`},{id:`nvidia-gpu-drivers`,path:`host-software/nvidia-gpu-drivers.md`,title:` NVIDIA GPU 驱动`,group:`host-software`,experiment:`host`,related:[`cuda-runtime-api`,`cuda-driver-api`,`nvidia-ko`],links:[`https://github.com/NVIDIA/open-gpu-kernel-modules`],headings:[],images:[`cuda-toolkit.svg`],markdown:`---
title: 什么是 NVIDIA GPU 驱动？
---

NVIDIA GPU 驱动充当主机程序或主机操作系统与 GPU 设备之间的中介。应用程序访问
GPU 驱动的主要接口，按顺序依次是
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api) 和
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)。

![CUDA Toolkit。NVIDIA GPU 驱动是唯一直接与 GPU 通信的组件。改编自《*Professional CUDA C Programming Guide*》。](themed-image://cuda-toolkit.svg)

NVIDIA 已经为其 Linux Open GPU
[内核模块（Kernel Module）](/gpu-glossary/host-software/nvidia-ko)发布了
[源代码](https://github.com/NVIDIA/open-gpu-kernel-modules)。
`,english:`NVIDIA GPU Driver`,intuition:`操作系统需要受控地分配设备资源、建立地址空间和提交任务，驱动提供这条通道。`,mechanism:`用户态库与内核组件共同提供服务，应用通常经 Runtime 或 Driver API 进入。`,pitfall:`能看到 nvidia-smi 不代表所有 CUDA 应用依赖都正确安装。`,practice:`按驱动、runtime、库和应用分层核查版本与设备可见性。`},{id:`nvidia-ko`,path:`host-software/nvidia-ko.md`,title:` nvidia.ko`,group:`host-software`,experiment:`host`,related:[`nvidia-gpu-drivers`],links:[`https://wiki.archlinux.org/title/Kernel_module`,`https://github.com/NVIDIA/open-gpu-kernel-modules`],headings:[],images:[],markdown:`---
title: 什么是 nvidia.ko？
---

\`nvidia.ko\` 是一个二进制[内核模块](https://wiki.archlinux.org/title/Kernel_module)文件，
是 Linux 上 [NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)的核心。

与其他内核模块一样，它在特权模式下运行，并代表用户直接与硬件通信——
在本例中就是 GPU。

Linux Open GPU Kernel Module 是
[开源的](https://github.com/NVIDIA/open-gpu-kernel-modules)。
`,english:`nvidia.ko`,intuition:`直接操作硬件需要操作系统的特权服务，Linux 内核模块承担相关职责。`,mechanism:`nvidia.ko 属于 NVIDIA 驱动的内核侧组件，与用户态库协作管理设备；实际驱动还包括其他模块。`,pitfall:`Linux kernel module 与 CUDA kernel 只是名字相同，执行位置和职责完全不同。`,practice:`排查模块加载、内核版本匹配和设备节点，不把编译问题误判成模块问题。`},{id:`nvidia-smi`,path:`host-software/nvidia-smi.md`,title:` nvidia-smi`,group:`host-software`,experiment:`host`,related:[`nvml`],links:[`https://x.com/boborado/status/1752724223934578760`,`https://modal.com/docs/guide/gpu-metrics`,`https://docs.nvidia.com/deploy/nvidia-smi/`,`http://pypi.python.org/pypi/nvidia-ml-py/`],headings:[],images:[],markdown:`---
title: 什么是 nvidia-smi？
---

这个命令行工具用于查询和管理由 [NVML](/gpu-glossary/host-software/nvml) 管理库
所暴露的 GPU 状态。它的输出（下面是一个样例）对 NVIDIA GPU 用户来说已经熟悉到
几乎成了一个[梗](https://x.com/boborado/status/1752724223934578760)。

\`nvidia-smi\` 会报告以下内容：

- GPU 身份信息，比如显卡型号名称、UUID 和 PCI ID
- 内核执行时间和显存分配的实时利用率指标
- 实时的功耗与温度信息

关于这些指标的细节，包括如何解读功耗和温度读数，请参阅
[Modal 文档中的这一页](https://modal.com/docs/guide/gpu-metrics)。

\`nvidia-smi\` 还可以列出当前正在使用 GPU 的进程（\`-q\`、\`--query\`、\`pmon\`）。
常见的管理任务包括设置持久化模式（\`-pm\`）、计算模式（\`-c\`）、功耗上限
（\`-pl\`）、应用/锁定频率（\`-ac\`、\`-lgc\`、\`-lmc\`），以及执行 GPU 重置（\`-r\`）。

输出可以格式化为人类可读的文本或 XML（\`-x\`）。虽然 \`nvidia-smi\` 的文本输出格式
并不保证稳定，但其底层的
[NVML C 库](/gpu-glossary/host-software/nvml)为工具开发提供了稳定的 API。

\`nvidia-smi\` 的文档可以在
[这里](https://docs.nvidia.com/deploy/nvidia-smi/)找到，官方 Python 绑定可以在
[这里](http://pypi.python.org/pypi/nvidia-ml-py/)找到。

\`\`\`
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA B200                    On  |   00000000:51:00.0 Off |                    0 |
| N/A   27C    P0            136W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA B200                    On  |   00000000:52:00.0 Off |                    0 |
| N/A   25C    P0            140W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   2  NVIDIA B200                    On  |   00000000:62:00.0 Off |                    0 |
| N/A   27C    P0            138W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   3  NVIDIA B200                    On  |   00000000:63:00.0 Off |                    0 |
| N/A   26C    P0            138W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   4  NVIDIA B200                    On  |   00000000:75:00.0 Off |                    0 |
| N/A   27C    P0            139W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   5  NVIDIA B200                    On  |   00000000:76:00.0 Off |                    0 |
| N/A   25C    P0            140W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   6  NVIDIA B200                    On  |   00000000:86:00.0 Off |                    0 |
| N/A   27C    P0            142W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   7  NVIDIA B200                    On  |   00000000:87:00.0 Off |                    0 |
| N/A   26C    P0            138W / 1000W |       0MiB / 183359MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
\`\`\`
`,english:`nvidia-smi`,intuition:`仪表盘告诉你设备是否忙、占了多少显存、消耗多少功率，但不直接告诉你每个执行管线有多高效。`,mechanism:`nvidia-smi 基于 NVML 查询设备、进程和管理信息。GPU-Util 是采样窗口内执行活动的时间比例。`,pitfall:`100% GPU-Util 不等于达到 100% FLOPS；表头 CUDA Version 通常表示驱动支持能力。`,practice:`自动监控用稳定的 NVML 或查询格式，性能优化进一步看 SM 和管线指标。`},{id:`nvml`,path:`host-software/nvml.md`,title:` NVIDIA 管理库`,group:`host-software`,experiment:`host`,related:[`nvidia-smi`],links:[`https://modal.com/docs/guide/gpu-metrics`,`https://pypi.org/project/pynvml/`,`https://docs.rs/nvml-wrapper/latest/nvml_wrapper/`],headings:[],images:[],markdown:`---
title: 什么是 NVIDIA 管理库？
abbreviation: NVML
---

NVIDIA 管理库（NVML）用于监控和管理 NVIDIA GPU 的状态。它可以暴露例如 GPU 的
功耗和温度、已分配的显存，以及设备的功耗上限和功耗限制状态。关于这些指标的
细节，包括如何解读功耗和温度读数，请参阅
[Modal 文档中的这一页](https://modal.com/docs/guide/gpu-metrics)。

NVML 的功能通常通过
[nvidia-smi](/gpu-glossary/host-software/nvidia-smi) 命令行工具访问，但程序也可以
通过各种包装库来访问，比如
[Python 的 pynvml](https://pypi.org/project/pynvml/) 和
[Rust 的 nvml_wrapper](https://docs.rs/nvml-wrapper/latest/nvml_wrapper/)。
`,english:`NVIDIA Management Library · NVML`,intuition:`长期服务需要温度、功率、显存等运行状态，管理接口让监控系统直接读取这些数据。`,mechanism:`NVML 提供设备身份、健康、利用率和管理操作，nvidia-smi 和各语言包装器建立在其上。`,pitfall:`已分配显存与正在使用的显存带宽不是同一个维度。`,practice:`把 GPU 状态指标与请求延迟、吞吐和 profiling 数据关联分析。`},{id:`nvrtc`,path:`host-software/nvrtc.md`,title:` NVIDIA 运行时编译器`,group:`host-software`,experiment:`compilation`,related:[`cuda-c`,`parallel-thread-execution`,`nvcc`,`streaming-assembler`,`nvidia-gpu-drivers`],links:[`https://docs.nvidia.com/cuda/nvrtc/index.html`],headings:[],images:[],markdown:`---
title: 什么是 NVIDIA 运行时编译器？
abbreviation: nvrtc
---

NVIDIA 运行时编译器（\`nvrtc\`）是用于 CUDA C 的运行时编译库。它把
[CUDA C++](/gpu-glossary/host-software/cuda-c) 编译为
[PTX](/gpu-glossary/device-software/parallel-thread-execution)，无需在另一个进程中
单独启动 [NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)（\`nvcc\`）。
一些库或框架会用它把生成的 C/C++ 代码映射为可在 GPU 上运行的
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 代码。

请注意，这份 [PTX](/gpu-glossary/device-software/parallel-thread-execution)
随后还会从
[PTX](/gpu-glossary/device-software/parallel-thread-execution) IR 进一步 JIT 编译为
[SASS 汇编](/gpu-glossary/device-software/streaming-assembler)。这一步由
[NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)完成，
与 NVRTC 所做的编译是不同的。出于向前兼容性的要求而包含
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 的 CUDA 二进制文件，
同样也会经过这一步编译。

NVRTC 是闭源的。你可以在[这里](https://docs.nvidia.com/cuda/nvrtc/index.html)
找到它的文档。
`,english:`NVIDIA Runtime Compilation · NVRTC`,intuition:`程序运行时才知道算子形状，可以现场生成源码并编译，而不必为每种组合提前打包。`,mechanism:`NVRTC 将 CUDA C++ 设备代码编译为 PTX 等产物；驱动还可把 PTX 编译成针对设备的机器代码。`,pitfall:`NVRTC 编译与驱动 PTX JIT 是两个阶段；首次执行计时容易把二者成本混在一起。`,practice:`缓存编译结果、预热常见形状，分别记录编译和稳态执行时间。`},{id:`perf`,path:`perf.md`,title:`性能`,group:`perf`,experiment:`roofline`,related:[`kernel`],links:[`https://developer.nvidia.com/nsight-compute`],headings:[],images:[],markdown:`---
title: 性能
---

当应用在通用硬件上的性能不够时，人们才会使用 GPU。这使得为 GPU
编程与大多数其他形式的编程大不相同。

对于传统计算机应用程序，比如数据库管理系统或 Web 服务器而言，
正确性是首要关切。如果应用丢失数据或返回错误的结果，那么这个应用
就算是失败了。性能往往被忽略。

在为 GPU 编程时，正确性通常定义得很含糊。“正确”的输出只在若干
有效位数的精度内界定，或者只针对“行为良好”输入的某个未定子集来界定。
而且正确性至多是必要条件，而非充分条件。如果应用程序的开发者无法
实现更优的性能（每秒、每美元或每瓦），那么这个应用就算是失败了。
为 GPU 编程太难、限制太多，而运行它们又太昂贵，不可能是别的情况。

在 NVIDIA，这一点被凝练成一句简短的口号：“性能就是产品”。

GPU Glossary 的这一部分汇集并定义了那些你需要理解的关键术语，以便优化
在 GPU 上运行的程序的性能。

大致来说，它应当涵盖你使用
[NSight Compute](https://developer.nvidia.com/nsight-compute) 调试 GPU
[内核](/gpu-glossary/device-software/kernel) 性能问题时遇到的每一个术语。
`,english:`瓶颈与吞吐`,intuition:`先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`},{id:`active-cycle`,path:`perf/active-cycle.md`,title:`有效周期`,group:`perf`,experiment:`scheduling`,related:[`streaming-multiprocessor`,`warp-execution-state`,`warp`],links:[`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/`],headings:[],images:[`cycles.svg`],markdown:`---
title: 什么是有效周期？
---

有效周期是指一个时钟周期，在此期间
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
中至少驻留了一个[有效 warp](/gpu-glossary/perf/warp-execution-state)。
该 [warp](/gpu-glossary/device-software/warp) 可能处于
[可发射](/gpu-glossary/perf/warp-execution-state)状态，也可能处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态。

![本图中描绘的所有周期都是有效周期。图示灵感来自 GTC 2025 上的
[*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/)
报告。](themed-image://cycles.svg)
`,english:`Active Cycle`,intuition:`车间里有已登记的任务就算有效周期，即使这些任务眼下都在等材料。`,mechanism:`有效周期要求 SM 中存在活跃驻留 warp；就绪和发射是更严格的状态，不能由有效直接推出。`,pitfall:`active 不等于有指令发射；指标分母是全部周期还是有效周期会改变解读。`,practice:`对照 occupancy、issue efficiency 与全局时间窗口分析指标。`},{id:`arithmetic-bandwidth`,path:`perf/arithmetic-bandwidth.md`,title:`算术带宽`,group:`perf`,experiment:`roofline`,related:[`peak-rate`,`roofline-model`,`cuda-core`,`cuda-device-architecture`,`tensor-core`,`kernel`,`streaming-multiprocessor-architecture`,`memory-bandwidth`],links:[`https://modal.com/blog/introducing-b200-h200`,`https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf`,`https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306`,`https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet`],headings:[],images:[],markdown:`---
title: 什么是算术带宽？
---

算术带宽是系统执行算术工作所能达到的
[峰值速率](/gpu-glossary/perf/peak-rate)。

它代表算术运算每秒可达吞吐量的理论上限。它决定了硬件的
[Roofline 模型](/gpu-glossary/perf/roofline-model)中“计算屋顶”的高度。

一个完整系统中存在许多算术带宽——每一组为执行算术运算提供带宽的硬件单元
各对应一个。

在许多 GPU 上，最重要的算术带宽是
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)进行浮点算术的带宽。
GPU 的浮点运算带宽通常高于整数运算带宽，而
[统一计算设备架构（CUDA）](/gpu-glossary/device-hardware/cuda-device-architecture)
的关键之处在于，[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)及其配套系统
为 GPU 应用提供了统一的计算接口（不同于以往的 GPU 架构）。

但在近期的 GPU 上，架构的这种统一性因
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的引入而被削弱：
Tensor Core 只执行矩阵乘法运算，但其算术带宽远高于
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)——[Tensor Core](/gpu-glossary/device-hardware/tensor-core)
与 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core) 之间 100:1 的带宽比例是一个
很好的经验法则。这使得 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)
的算术带宽对于想要最大化性能的[内核](/gpu-glossary/device-software/kernel)而言最为重要。

当代 GPU 的 [Tensor Core](/gpu-glossary/device-hardware/tensor-core) 算术带宽以
petaFLOPS（每秒数万亿次浮点运算）计。例如，
[B200 GPU](https://modal.com/blog/introducing-b200-h200) 在运行 4 位浮点矩阵乘法时
带宽可达九 PFLOPS。

下表列出了 NVIDIA 数据中心 GPU 从 Ampere 到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间的
代表性带宽数值。

| **系统（计算/内存）**                                                                                                                                           | **算术带宽（TFLOPs/s）** | **[内存带宽](/gpu-glossary/perf/memory-bandwidth)（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | ------------------:  | -----------------------------------------------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                  | 2                                                       | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                  | 3.35                                                    | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                 | 8                                                       | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                 | 3.35                                                    | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                 | 8                                                       | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                 | 8                                                       | 1125                                                    |
`,english:`Arithmetic Bandwidth`,intuition:`每种执行管线每秒能处理的运算数有限，这个上限是计算屋顶。`,mechanism:`必须指定架构、数据类型、操作类别和稀疏条件；FP32 CUDA Core 与低精度 Tensor Core 的峰值不可混用。`,pitfall:`peta 是 10^15，tera 是 10^12；原文中文数量级翻译存在容易混淆之处。`,practice:`为目标算子选匹配的有效峰值，再与实测 FLOP/s 比较。`},{id:`arithmetic-intensity`,path:`perf/arithmetic-intensity.md`,title:`算术强度`,group:`perf`,experiment:`roofline`,related:[`kernel`,`roofline-model`,`arithmetic-bandwidth`,`memory-bandwidth`,`performance-bottleneck`,`global-memory`,`compute-bound`,`streaming-multiprocessor-architecture`],links:[`https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf`,`https://www.nature.com/articles/323533a0`,`https://arxiv.org/abs/1604.06174`,`https://arxiv.org/abs/2505.21487`,`https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf`,`https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306`,`https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet`],headings:[],images:[`roofline-model.svg`],markdown:`---
title: 什么是算术强度？
---

算术强度是[内核](/gpu-glossary/device-software/kernel)中算术运算与内存运算
之比。

![在 [Roofline 模型](/gpu-glossary/perf/roofline-model) 中，运算强度/算术强度
绘于横轴。图示改编自 [Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

高算术强度意味着一个
[内核](/gpu-glossary/device-software/kernel)每加载一字节就执行大量算术运算。
由于现代 GPU 的[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)与
[内存带宽](/gpu-glossary/perf/memory-bandwidth)之间比例悬殊，最高效的内核都具有
高算术强度。这意味着在缓解内存[瓶颈](/gpu-glossary/perf/performance-bottleneck)时，
我们往往能把工作从内存子系统转移到计算子系统，从而节省
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，但会增加算术单元的负载。

例如，在[全局内存](/gpu-glossary/device-software/global-memory)中压缩数据可以减少
内存流量，因为需要传输的字节数更少，但计算单元必须执行额外的解压操作。
如果此前我们受限于内存[瓶颈](/gpu-glossary/perf/performance-bottleneck)，这就能
提升性能。它同时也提高了 FLOPs 与移动字节数之比，即提高了算术强度。

再举一个例子，[反向传播算法](https://www.nature.com/articles/323533a0)会创建
生命周期较长的中间结果（激活值），通常必须在前向传播期间存入
[全局内存](/gpu-glossary/device-software/global-memory)，然后在反向传播期间取回。
在某些情况下，只存储这些中间结果中的一部分、然后重新计算其余部分（一种称为
[梯度检查点](https://arxiv.org/abs/1604.06174)的技术）会更快，
这会提高算术强度。

由于不同算法本质上具有不同的运算复杂度和内存复杂度，它们在算术强度上的
伸缩规律也天然不同。运算复杂度为 O(1)、内存复杂度为 O(N) 的算法，其算术强度
按 O(1/N) 伸缩；而运算复杂度为 O(N)、内存复杂度为 O(1) 的算法，其算术强度按
O(N) 伸缩。

| **内核**                | **FLOPs**        | **移动的字节数** | **算术强度**    | **算术强度伸缩性** |
| -----------------   | ----------:  | ----------:  | ---------:  | ------------:  |
| SAXPY y = ax + y    | 2N           | 12N          | 1/6         | O(1)           |
| 单精度实数 FFT      | 5/2 N log(N) | 16N          | 5/32 log(N) | O(log(N))      |
| SGEMM C = A @ B + C | 2N^3         | 16N^2        | N/8         | O(N)           |

值得注意的是，矩阵乘法在算术强度上呈线性伸缩，即为 O(N)；它在运算复杂度上
是 O(N^3)，在内存复杂度上是 O(N^2)。这种有利的伸缩规律使矩阵乘法的应用很容易
映射到面向算术强度的硬件上（参见[关于 Roofline 建模的文章](/gpu-glossary/perf/roofline-model)）。
这也是过去几十年里基于矩阵乘法的机器学习算法（如神经网络）取得成功的关键秘诀。

关于算术强度在 Transformer 神经网络所用的 Bahdanau 注意力中的应用讨论，
请参阅 Zadouri、Strauss 和 Dao 的[这篇论文](https://arxiv.org/abs/2505.21487)。

使工作处于[计算受限](/gpu-glossary/perf/compute-bound)状态（即越过
[Roofline 模型](/gpu-glossary/perf/roofline-model)的脊点）所需的最低算术强度，
是系统的固定参数，因此只需推导一次。下表列出了近期 NVIDIA 数据中心 GPU 的
脊点算术强度。可以看到，从 Ampere 到 Hopper 再到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)，
最高脊点有所提升。

| **系统（计算/内存）**                                                                                                                                           | **[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)（TFLOPs/s）** | **[内存带宽](/gpu-glossary/perf/memory-bandwidth)（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | -------------------------------------------------------------:  | -----------------------------------------------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                                                             | 2                                                       | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                                                             | 3.35                                                    | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                                                            | 8                                                       | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                                                            | 3.35                                                    | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                                                            | 8                                                       | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                                                            | 8                                                       | 1125                                                    |
`,english:`Arithmetic Intensity`,intuition:`每搬来一字节数据能做多少工作，决定搬运是否容易拖累计算。`,mechanism:`I=FLOPs/Bytes。改变复用、融合、压缩或重算策略，可以改变所选内存层级的流量和算术强度。`,pitfall:`必须明确 Bytes 属于 HBM、L2 还是其他层级；算法理想流量不等于实测硬件流量。`,practice:`用分块与批处理增加权重复用，再检查瓶颈是否移向计算。`},{id:`bank-conflict`,path:`perf/bank-conflict.md`,title:` bank 冲突`,group:`perf`,experiment:`banks`,related:[`warp`,`thread`,`shared-memory`,`memory-bandwidth`,`streaming-multiprocessor`],links:[`https://www.nvidia.com/en-us/on-demand/session/gtc24-s62191/`],headings:[],images:[`bank-conflict.svg`],markdown:`---
title: 什么是 bank 冲突？
---

当一个 [warp](/gpu-glossary/device-software/warp) 中的多个
[线程](/gpu-glossary/device-software/thread) 同时请求
[共享内存](/gpu-glossary/device-software/shared-memory)中位于同一 bank
但地址不同的内存时，我们就说发生了 bank 冲突。

![当[线程](/gpu-glossary/device-software/thread)访问不同的
[共享内存](/gpu-glossary/device-software/shared-memory) bank 时，访问会被并行处理
（左）；当它们都访问同一个 bank 但地址不同时，访问会被串行化（右）。](themed-image://bank-conflict.svg)

发生 bank 冲突时，不同[线程](/gpu-glossary/device-software/thread)的访问会被串行化。
这会大幅降低内存吞吐量，即成倍降低，从而无法使
[内存带宽](/gpu-glossary/perf/memory-bandwidth)达到饱和。

与其他 SRAM 缓存存储器一样，
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
[共享内存](/gpu-glossary/device-software/shared-memory)被组织成称为“bank”的组。
这些 bank 可以被同时访问，从而提高带宽。

在 GPU 中共有 32 个 bank，每个 bank 宽 4 字节，连续的 32 位（不是 64 位；
GPU 的设计面向 32 位浮点数和整数）字映射到连续的 bank。

\`\`\`
Address:  0x00  0x04  0x08  0x0C  0x10  0x14  0x18  0x1C  ...  0x7C
Bank:       0     1     2     3     4     5     6     7   ...    31

Address:  0x80  0x84  0x88  0x8C  0x90  0x94  0x98  0x9C  ...  0xFC

Bank:       0     1     2     3     4     5     6     7   ...    31
\`\`\`

相差 32 × 4 = 128 字节的地址映射到同一个 bank。
[共享内存](/gpu-glossary/device-software/shared-memory)大致是千字节量级，
因此多个地址会映射到同一个 bank。

如果我们以连续方式访问共享内存中的数组元素，那么我们 [warp](/gpu-glossary/device-software/warp)
中的每个[线程](/gpu-glossary/device-software/thread)都会命中不同的 bank：

\`\`\`cpp
__shared__ float data[1024];  // 共享内存中的数组

// 全部 32 个线程访问 data 的连续元素
int tid = threadIdx.x;
float value = data[tid];  // 地址低位：0x00, 0x04, 0x08, ...
\`\`\`

全部 32 次访问在一次内存事务中完成，因为每个
[线程](/gpu-glossary/device-software/thread)都命中了不同的 bank。这在上面的图中
左侧有所描绘。

但假设我们希望[线程](/gpu-glossary/device-software/thread)访问行主序
[共享内存](/gpu-glossary/device-software/shared-memory)数组中的某一列，每行有 32
个元素，于是我们写成：

\`\`\`cpp
float value = data[tid * 32];  // 地址低位：0x000, 0x080, 0x100 ...
// 回顾：浮点数宽度为 4 字节
\`\`\`

如上面示意图右侧所示，所有访问都命中同一个 bank，即 Bank 0，因此必须串行化，
导致延迟增加 32 倍，从数十个周期上升到数百个周期。我们可以通过转置
[共享内存](/gpu-glossary/device-software/shared-memory)数组来消除这个 bank 冲突。
有关解决 bank 冲突的更多技巧，请参阅
[GTC 2024 上的《CUDA 编程与性能优化导论》报告](https://www.nvidia.com/en-us/on-demand/session/gtc24-s62191/)。

请注意，如果[线程](/gpu-glossary/device-software/thread)访问同一个 bank 中的
同一地址，即完全相同的数据，则不必发生冲突，因为数据可以被多路/广播传输。
`,english:`Shared Memory Bank Conflict`,intuition:`32 个窗口可同时服务不同客户，但同一窗口的不同地址请求要排队；同一地址可以广播。`,mechanism:`32-bit 字连续映射到 32 个 bank，bank=(byteAddress/4) mod 32。同 bank 的不同 word 增加服务轮次。`,pitfall:`广播不是冲突；本实验只模拟单 warp 的标量 32-bit 读取，不直接外推到向量或 64-bit 操作。`,practice:`矩阵转置将 tile[32][32] 改成 tile[32][33]，观察列访问映射变化。`},{id:`branch-efficiency`,path:`perf/branch-efficiency.md`,title:`分支效率`,group:`perf`,experiment:`divergence`,related:[`warp`,`thread`,`warp-divergence`],links:[`https://godbolt.org/z/d1PsYYPnW`],headings:[],images:[],markdown:`---
title: 什么是分支效率？
---

分支效率衡量一个 [warp](/gpu-glossary/device-software/warp) 中的所有
[线程](/gpu-glossary/device-software/thread) 在遇到条件语句时，走同一条执行路径的
频率。

分支效率的计算方式是：统一的控制流决策数与所执行的分支指令总数之比。
控制流的一致性是在 [warp](/gpu-glossary/device-software/warp) 层面度量的，
因此分支效率表明不存在 [warp 分歧](/gpu-glossary/perf/warp-divergence)。

并非所有条件语句都会降低分支效率。多数[内核](https://godbolt.org/z/d1PsYYPnW)中
常见的“边界检查”片段

\`\`\`cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
\`\`\`

通常具有很高的分支效率，因为大多数
[warp](/gpu-glossary/device-software/warp)都由条件判断取值相同的
[线程](/gpu-glossary/device-software/thread)组成，只有一个
[warp](/gpu-glossary/device-software/warp)例外——它的
[线程](/gpu-glossary/device-software/thread)索引跨越了 \`n\` 的上下界。

CPU 同样关注分支行为的一致性，但它们主要关注的是随时间推移的分支行为一致性，
这是硬件控制的分支预测和推测执行的一部分。也就是说，当 CPU 内部的电路在程序
执行过程中多次遇到某个分支时不断积累关于它的数据，性能就应当有所改善。

GPU 关注的则是一致性在空间上的表现。也就是说，一致性是在
[warp](/gpu-glossary/device-software/warp)内部度量的，其中的
[线程](/gpu-glossary/device-software/thread)在时间上并发执行，但映射到不同的数据上；
当这些[线程](/gpu-glossary/device-software/thread)分支一致时，性能就会提升。
`,english:`Branch Efficiency`,intuition:`一队线程若总能选择相同分支，指令发射就更容易让所有线程做有用工作。`,mechanism:`分支效率按统一的分支决策数占总分支决策数度量，区别于一次发射的活跃 lane 比例。`,pitfall:`本实验的有效 lane 利用率不是 Nsight 中 branch efficiency 指标的直接复现。`,practice:`把相似控制路径的数据组织在相邻线程中，并测量重排成本。`},{id:`compute-bound`,path:`perf/compute-bound.md`,title:`计算受限`,group:`perf`,experiment:`roofline`,related:[`kernel`,`cuda-core`,`tensor-core`,`arithmetic-bandwidth`,`roofline-model`,`arithmetic-intensity`,`pipe-utilization`,`shared-memory`,`memory-bandwidth`],links:[`https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf`,`https://twitter.com/kipperrii`,`https://kipp.ly/transformer-inference-arithmetic`,`https://modal.com/llm-almanac/summary`],headings:[],images:[`roofline-model.svg`],markdown:`---
title: 什么叫做计算受限？
---

[内核](/gpu-glossary/device-software/kernel)处于计算受限状态时，其限制因素是
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)。

![在上面的 [Roofline 图](/gpu-glossary/perf/roofline-model)中，蓝线之下的
[内核](/gpu-glossary/device-software/kernel)处于计算受限状态。图示改编自
[Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

计算受限的内核的特征是具有高
[算术强度](/gpu-glossary/perf/arithmetic-intensity)（每加载或存储一字节内存对应
大量算术运算）。[流水线利用率](/gpu-glossary/perf/pipe-utilization)是
计算受限内核的限制因素。

严格来说，计算受限只针对单个[内核](/gpu-glossary/device-software/kernel)定义，
是 [Roofline 模型](/gpu-glossary/perf/roofline-model)的一部分，但稍加引申，
它也可以推广到构成典型工作负载的多个
[内核](/gpu-glossary/device-software/kernel)。

大型扩散模型推理工作负载通常是计算受限的。当代大语言模型推理工作负载在批量
预填充/提示处理阶段常常是计算受限的，此时每个权重只需加载一次到
[共享内存](/gpu-glossary/device-software/shared-memory)，随后即可在多个 token 上复用。

让我们做一个简单的估算，其灵感来自
[kipperrii](https://twitter.com/kipperrii) 的
[Transformer 推理算术](https://kipp.ly/transformer-inference-arithmetic)框架：
计算受限的 Transformer 语言模型推理中，token 之间的最小延迟（token 间延迟，
即每个输出 token 的时间）是多少。假设模型有 5000 亿个参数，以 16 位精度存储，
总计 1 TB。每个 batch 元素大约执行一万亿次浮点运算（每个参数一次乘法、
一次累加）。在一款 16 位矩阵运算
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)为每秒一 petaFLOP 的 GPU 上运行，
在计算受限的假设下，token 之间的最小延迟为每个 batch 元素一毫秒。

请注意，要让这块 GPU 在批大小为 1 时仍处于计算受限状态，它需要
1 PB/s 的[内存带宽](/gpu-glossary/perf/memory-bandwidth)（这样才能在一毫秒内加载
全部 1 TB 的权重）。当代[内存带宽](/gpu-glossary/perf/memory-bandwidth)处于
TB/s 量级，因此需要数百个输入组成的批次，才能提供足够的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)使执行处于计算受限状态。

关于 LLM 推理的更多内容，请参阅我们的
[LLM 工程师年鉴](https://modal.com/llm-almanac/summary)。
`,english:`Compute Bound`,intuition:`材料供应已经足够快时，继续加快搬运也不能超过计算流水线的处理能力。`,mechanism:`Roofline 的带宽×算术强度超过计算峰值时，计算上限更低；实际性能还受指令、依赖和开销影响。`,pitfall:`位于脊点右侧只表示理想上限由计算决定，不证明真实运行已跑满计算管线。`,practice:`匹配矩阵精度和硬件指令，查看 Tensor 或算术管线吞吐。`},{id:`issue-efficiency`,path:`perf/issue-efficiency.md`,title:`发射效率`,group:`perf`,experiment:`scheduling`,related:[`warp-scheduler`,`warp-execution-state`],links:[`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/`],headings:[],images:[`cycles.svg`],markdown:`---
title: 什么是发射效率？
---

发射效率衡量 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler) 从
[就绪 warp](/gpu-glossary/perf/warp-execution-state) 中发射指令、让执行流水线
保持繁忙的效率。

![本图中的四个时钟周期里有三个发射了指令，发射效率为 75%。图示灵感来自
GTC 2025 上的
[*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/)
报告。](themed-image://cycles.svg)

发射效率为 100% 意味着每个[调度器](/gpu-glossary/device-hardware/warp-scheduler)
在每个周期都发射了指令，表明每个周期至少有一个
[就绪 warp](/gpu-glossary/perf/warp-execution-state)。低于 100% 的数值表明，
在某些周期中所有[有效 warp](/gpu-glossary/perf/warp-execution-state)都处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态——等待数据、资源或依赖——
于是[调度器](/gpu-glossary/device-hardware/warp-scheduler)闲等，整体指令吞吐量下降。
`,english:`Issue Efficiency`,intuition:`派工员每周期能否找到可执行任务，决定执行流水线有没有持续得到指令。`,mechanism:`在本教学模型中，有发射的有效周期/有效周期数即发射效率。数据未就绪、屏障和资源冲突会产生空档。`,pitfall:`100% 发射效率不表示每条指令都使用了全部 lanes，也不表示所有管线峰值都达到。`,practice:`结合就绪 warp 数和 stall 原因分析发射空隙。`},{id:`latency-hiding`,path:`perf/latency-hiding.md`,title:`延迟隐藏`,group:`perf`,experiment:`scheduling`,related:[`littles-law`,`thread`,`warp-execution-state`,`warp`,`tensor-core`,`cuda-core`,`load-store-unit`,`streaming-assembler`],links:[`https://arxiv.org/abs/2408.11743`,`https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf`],headings:[],images:[],markdown:`---
title: 什么是延迟隐藏？
---

延迟隐藏是一种通过[并发运行大量长延迟操作](/gpu-glossary/perf/littles-law)
来掩盖这些操作延迟的策略。

高性能的 GPU 程序通过交错执行大量
[线程](/gpu-glossary/device-software/thread)来隐藏延迟。这使程序能够在指令延迟
很长的情况下仍保持高吞吐量。当一个
[warp 停顿](/gpu-glossary/perf/warp-execution-state)在缓慢的内存操作上时，GPU 会立即切换
去执行另一个[就绪 warp](/gpu-glossary/perf/warp-execution-state)的指令。

这让所有执行单元都并发地保持繁忙。当一个
[warp](/gpu-glossary/device-software/warp)使用
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)做矩阵乘法时，另一个
warp 可能在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)上执行算术运算
（比如[量化或反量化矩阵乘数](https://arxiv.org/abs/2408.11743)），
第三个 warp 则可能正通过[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)
获取数据。

具体来说，请看下面这段简单的指令序列，它用的是
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)。

\`\`\`nasm
LDG.E.SYS R1, [R0]        // 内存加载，400 个周期
IMUL R2, R1, 0xBEEF       // 整数乘法，6 个周期
IADD R4, R2, 0xAFFE       // 整数加法，4 个周期
IMUL R6, R4, 0x1337       // 整数乘法，6 个周期
\`\`\`

顺序执行时，完成这段序列需要 416 个周期。我们可以通过并发执行来隐藏这段
延迟。若假设每个周期能发射一条指令，那么根据
[利特尔法则（Little's Law）](/gpu-glossary/perf/littles-law)，如果运行
416 个并发的[线程](/gpu-glossary/device-software/thread)，我们仍能
（平均）每周期完成一次这段序列，从而把内存的延迟对 \`R6\` 中数据的消费者隐藏起来。

请注意，[线程](/gpu-glossary/device-software/thread)并不是指令发射的单位，
[warp](/gpu-glossary/device-software/warp)才是。每个
[warp](/gpu-glossary/device-software/warp)包含 32 个
[线程](/gpu-glossary/device-software/thread)，因此我们的这段片段需要
416 ÷ 32 = 13 个 [warp](/gpu-glossary/device-software/warp)。成功隐藏延迟时，
GPU 的调度系统会让这么多 [warp](/gpu-glossary/device-software/warp)同时在飞，
一旦某个 warp 停顿就切换到其他 warp，确保执行单元在等待慢速操作完成时绝不空闲。

若想深入了解 [Tensor Core](/gpu-glossary/device-hardware/tensor-core) 之前的 GPU 上的
延迟隐藏，请参阅
[Vasily Volkov 的博士论文](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)。
`,english:`Latency Hiding`,intuition:`等待快递期间处理其他订单，能提高总吞吐，但并不会让那件快递更早到达。`,mechanism:`调度器切换到操作数就绪的 warp；并行在途工作填满管线，隐藏部分等待时间。`,pitfall:`不能把 400 个周期机械除以 32 推出所需 warp；并发单位必须与吞吐单位一致。`,practice:`用独立工作、异步流水线和适当并发填充空档，避免盲目提高 occupancy。`},{id:`littles-law`,path:`perf/littles-law.md`,title:`利特尔法则（Little's Law）`,group:`perf`,experiment:`scheduling`,related:[`latency-hiding`,`warp-scheduler`,`warp`,`warp-execution-state`,`memory-bandwidth`,`arithmetic-bandwidth`],links:[`https://homes.cs.washington.edu/~lazowska/qsp/Images/Chap_03.pdf`,`https://en.wikipedia.org/wiki/Simultaneous_multithreading`,`https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf`],headings:[],images:[],markdown:`---
title: 什么是利特尔法则（Little's Law）？
---

利特尔法则（Little's Law）确定了在给定吞吐量下完全
[隐藏延迟](/gpu-glossary/perf/latency-hiding)所需的并发量。

\`\`\`
concurrency (ops) = latency (s) * throughput (ops/s)
\`\`\`

利特尔法则在
[Lazowska 等人撰写的经典定量系统学教材](https://homes.cs.washington.edu/~lazowska/qsp/Images/Chap_03.pdf)
中被描述为“最基本的定律中最重要的一条”。

利特尔法则确定了 GPU 需要有多少条指令“在飞”，才能通过
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)（也就是所谓的细粒度
线程级并行，类似于 CPU 中的[同时多线程](https://en.wikipedia.org/wiki/Simultaneous_multithreading)）
进行的 [warp](/gpu-glossary/device-software/warp) 切换来
[隐藏延迟](/gpu-glossary/perf/latency-hiding)。

如果一块 GPU 的峰值吞吐是每周期 1 条指令、内存访问延迟为 400 个周期，
那么程序中所有[有效 warp](/gpu-glossary/perf/warp-execution-state)总共需要
400 次并发的内存操作。如果吞吐量提升到每周期 10 条指令，那么程序需要 4000 次
并发内存操作才能充分利用这一提升。更多细节请参阅关于
[延迟隐藏](/gpu-glossary/perf/latency-hiding)的文章。

作为利特尔法则的一个非平凡应用，请考虑下面这段观察，出自
[Vasily Volkov 的博士论文](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)
第 4.3 节，该文讨论[延迟隐藏](/gpu-glossary/perf/latency-hiding)：隐藏纯内存访问延迟
所需的 warp 数量并不比隐藏纯算术延迟所需的 warp 数量多多少（在他的实验中，
30 对 24）。直觉上，内存访问更长的延迟似乎需要更高的并发度。但并发度不仅由
延迟决定，还由吞吐量决定。而且由于[内存带宽](/gpu-glossary/perf/memory-bandwidth)
远低于[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，所需的并发度结果
大致相同——对于一个面向[延迟隐藏](/gpu-glossary/perf/latency-hiding)、会混合算术
运算和内存操作的系统来说，这是一种有益的平衡。
`,english:`Little’s Law`,intuition:`稳定系统里，平均在途任务数等于到达或完成速率乘以平均停留时间。`,mechanism:`L=λW。用 ops、ops/s 和 s，或用 warp 指令、warp 指令/cycle 和 cycle，单位要一致。`,pitfall:`Little 定律给出平均并发需求，不保证具体调度、依赖和资源限制一定能实现目标。`,practice:`估算所需在途访存数量，再核实硬件队列和可用并行性。`},{id:`memory-bandwidth`,path:`perf/memory-bandwidth.md`,title:`内存带宽`,group:`perf`,experiment:`roofline`,related:[`memory-hierarchy`,`roofline-model`,`gpu-ram`,`streaming-multiprocessor`,`register-file`,`kernel`,`tensor-core`,`arithmetic-bandwidth`,`arithmetic-intensity`,`streaming-multiprocessor-architecture`],links:[`https://en.wikipedia.org/wiki/Working_set_size`,`https://modal.com/blog/introducing-b200-h200`,`https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf`,`https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306`,`https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet`],headings:[],images:[],markdown:`---
title: 什么是内存带宽？
---

内存带宽是数据在
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)不同层级之间传输的
最大速率。

它代表以字节每秒衡量的数据搬运可达吞吐量的理论上限。它决定了硬件的
[Roofline 模型](/gpu-glossary/perf/roofline-model)中“内存屋顶”的斜率。

一个完整系统中存在许多内存带宽——[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)
的每一层之间各有一个。

最重要的是 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)与
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)之间的带宽，
因为大多数[内核](/gpu-glossary/device-software/kernel)的
[工作集](https://en.wikipedia.org/wiki/Working_set_size)只能放进
[GPU 内存](/gpu-glossary/device-software/memory-hierarchy)，而放不进
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中更高的层级。
正因如此，在 GPU [内核](/gpu-glossary/device-software/kernel)性能的
[Roofline 建模](/gpu-glossary/perf/roofline-model)中，所用的主要就是这一带宽。

当代 GPU 的内存带宽以每秒 TB 计量。例如，
[B200 GPU](https://modal.com/blog/introducing-b200-h200)与其 HBM3e 内存之间的
（双向）内存带宽为 8 TB/s。这远低于这些 GPU 中
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，从而使得
[脊点](/gpu-glossary/perf/roofline-model)处的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)更高。

下表列出了 NVIDIA 数据中心 GPU 从 Ampere 到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间的
代表性带宽数值。

| **系统（计算/内存）**                                                                                                                                           | **[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)（TFLOPs/s）** | **内存带宽（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | -------------------------------------------------------------:  | --------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                                                             | 2                | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                                                             | 3.35             | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                                                            | 8                | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                                                            | 3.35             | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                                                            | 8                | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                                                            | 8                | 1125                                                    |
`,english:`Memory Bandwidth`,intuition:`一条道路每秒能送来的字节数有上限，这个输送速率与单车到达所需时间不同。`,mechanism:`带宽按 bytes/s 度量，每个内存层级各有带宽。Roofline 选择哪一层，就要计算对应流量。`,pitfall:`带宽不是容量，也不是单次访问延迟；峰值未必能被当前访问模式达到。`,practice:`测量实际流量、合并程度、复用和可用并发，定位有效带宽不足原因。`},{id:`memory-bound`,path:`perf/memory-bound.md`,title:`访存受限`,group:`perf`,experiment:`roofline`,related:[`kernel`,`memory-bandwidth`,`gpu-ram`,`streaming-multiprocessor`,`l1-data-cache`,`memory-hierarchy`,`roofline-model`,`arithmetic-intensity`,`compute-bound`],links:[`https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf`,`https://en.wikipedia.org/wiki/Working_set_size`,`https://modal.com/llm-almanac/summary`],headings:[],images:[`roofline-model.svg`],markdown:`---
title: 什么叫做访存受限？
---

[内核](/gpu-glossary/device-software/kernel)处于访存受限状态时，其限制因素是 GPU 的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

![Roofline 图（如上图所示）有助于判断程序的性能瓶颈究竟是算力、内存带宽，
还是其他因素。图示改编自
[Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

具体来说，它们受限于
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)与
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)之间的
[带宽](/gpu-glossary/perf/memory-bandwidth)，因为人们关注的 GPU 性能问题
通常具有远大于[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)任何
更高层级的[工作集大小](https://en.wikipedia.org/wiki/Working_set_size)。

相对于其 [Roofline 模型](/gpu-glossary/perf/roofline-model)的脊点，访存受限的
内核具有较低的[算术强度](/gpu-glossary/perf/arithmetic-intensity)（每移动一字节
对应的运算次数更少）。

严格来说，访存受限只针对单个[内核](/gpu-glossary/device-software/kernel)定义，
是 [Roofline 模型](/gpu-glossary/perf/roofline-model)的一部分，但稍加引申，
它也可以推广到构成典型工作负载的多个
[内核](/gpu-glossary/device-software/kernel)。

当代大语言模型推理工作负载在解码/输出生成阶段常常是访存受限的，此时权重
必须在每次前向传播中加载一次。这每个输出 token 发生一次，除非使用多 token
预测或推测解码；这使得计算访存受限的 Transformer 大语言模型推理中
token 之间的最小延迟（token 间延迟，即每个输出 token 的时间）变得很容易。

假设模型有 5000 亿个参数，以 16 位精度存储，总计 1 TB。如果我们在单块
[内存带宽](/gpu-glossary/perf/memory-bandwidth)为 10 TB/s 的 GPU 上运行推理，
每 100 毫秒就能加载一次权重，这就为我们的 token 间延迟设定了一个下界。
通过把多个输入批处理在一起，我们可以线性地提高每个已加载参数所完成的浮点
运算次数（即[算术强度](/gpu-glossary/perf/arithmetic-intensity)），原则上
最多提升到[计算受限](/gpu-glossary/perf/compute-bound)的程度，
且不引入任何额外延迟，这意味着吞吐量随批大小线性提升。

关于 LLM 推理的更多内容，请参阅我们的
[LLM 工程师年鉴](https://modal.com/llm-almanac/summary)。
`,english:`Memory Bound`,intuition:`计算单元能够更快处理数据，但供数速度有限；继续堆算力未必缩短耗时。`,mechanism:`内存屋顶 B×I 低于计算屋顶时，理想吞吐受内存带宽约束。小 batch Decode 的权重复用较低，常出现这种情况。`,pitfall:`理论下界不包含通信、KV 读取、调度及容量限制，不能当作端到端承诺。`,practice:`减少权重和 KV 的流量，尝试量化、融合或批处理，并检查计算瓶颈转移。`},{id:`memory-coalescing`,path:`perf/memory-coalescing.md`,title:`内存合并访问`,group:`perf`,experiment:`coalescing`,related:[`memory-bandwidth`,`global-memory`,`shared-memory`,`bank-conflict`,`cuda-device-architecture`,`gpu-ram`,`parallel-thread-execution`,`warp`,`thread`,`cuda-programming-model`,`kernel`],links:[`https://www.amazon.com/dp/0323912311`,`https://people.freebsd.org/~lstewart/articles/cpumemory.pdf`,`https://godbolt.org/z/KbWhEWjcb`,`https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/`],headings:[`设备：Tesla T4 (SM 75)`,`N = 67108864 个浮点数 (256.0 MB)，迭代次数 = 10`],images:[],markdown:`---
title: 什么是内存合并访问？
---

内存合并访问是一种硬件技术，通过在单次_物理_内存访问中服务多次_逻辑_内存读取，
来提升[内存带宽](/gpu-glossary/perf/memory-bandwidth)的利用率。

内存合并访问发生在访问[全局内存](/gpu-glossary/device-software/global-memory)时。
关于高效访问[共享内存](/gpu-glossary/device-software/shared-memory)，请参阅
关于 [bank 冲突](/gpu-glossary/perf/bank-conflict)的文章。

在 [CUDA](/gpu-glossary/device-hardware/cuda-device-architecture) GPU 上，
[全局内存](/gpu-glossary/device-software/global-memory)由
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)支撑，采用 GDDR 或 HBM 等
动态随机存取存储器（DRAM）技术构建。这些技术具有高
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，但访问延迟很长（即便与
CPU RAM 中使用的同类技术 DDR5 相比也是如此）。DRAM 访问延迟受限于小电容为
其访问线充电的速度，而这一速度从根本上受热、功耗和尺寸的约束。由于延迟如此之高，
如果所有逻辑内存访问都作为独立的物理访问来处理，GPU 的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)就无法被充分利用。

内存合并访问利用 DRAM 技术的内部机制，使某些访问模式能够充分利用带宽。
每次访问一个 DRAM 地址时，多个连续地址会在单个时钟周期内被并行取出。
更多细节请参阅
[《Programming Massively Parallel Processors》第 4 版](https://www.amazon.com/dp/0323912311)
第 6.1 节；若需全面细节，请参阅 Ulrich Drepper 的优秀文章
[_每位程序员都应了解的内存知识_](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf)。
对这些连续内存位置的访问和传输被称为一次 _DRAM burst_（DRAM 突发传输）。
如果多次并发的逻辑访问由单个物理突发传输来服务，该访问就称为是_合并的_。
请注意，物理访问是内存事务的一部分，在描述内存合并访问的其他地方
你可能会看到这一术语。

在 CPU 上，把突发传输映射到缓存行的类似做法也能提升访问效率。与 GPU 编程中
常见的情况一样，在 CPU 上属于自动缓存行为的机制，在这里由程序员管理。

这并没有听上去那么难，因为 DRAM 突发传输与
[CUDA PTX](/gpu-glossary/device-software/parallel-thread-execution)的单指令多线程
（SIMT）执行模型优雅地契合。也就是说，在正常执行中，一个
[warp](/gpu-glossary/device-software/warp)中的所有
[线程](/gpu-glossary/device-software/thread)都在同一时刻执行同一条指令。
这让 [CUDA](/gpu-glossary/device-software/cuda-programming-model) 程序员很容易
编写出具有内存合并访问的程序，也很容易让内存管理硬件检测到可以被合并的访问。
通常，一次突发传输可以服务 128 字节——这并非巧合，恰好够一个
[warp](/gpu-glossary/device-software/warp)中的 32 个
[线程](/gpu-glossary/device-software/thread)各加载一个 32 位浮点数。

为了展示内存合并访问对性能的影响，请看下面这个
[内核](/gpu-glossary/device-software/kernel)，它以可变的 \`stride\`（即被访问
元素之间的间隔）从数组中读取值。随着 stride 增大，为服务每个
[warp](/gpu-glossary/device-software/warp)发出的读取所需的 DRAM 突发传输次数会增加，
导致每次逻辑访问对应更多物理访问，从而降低内存吞吐量。

\`\`\`cpp
__global__ void strided_read_kernel(const float* __restrict__ in,
                                    float* __restrict__ out,
                                    size_t N, int stride)
{
    const size_t t  = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t T  = gridDim.x * (size_t)blockDim.x;

    float acc = 0.f;

    for (size_t j = (size_t)t * (size_t)stride; j < N; j += (size_t)T * (size_t)stride) {
        // 在一个 warp 内，各地址相差 (stride * sizeof(float))
        float v = in[j]; // 当 stride == 1 时是完美合并的
        acc = acc * 1.000000119f + v;  // 强制编译器保留该加载
    }

    // 每个线程写一次（相对于读取可忽略）
    if (t < N) out[t] = acc;
}
\`\`\`

当我们在 Godbolt 上用微基准运行这个内核时（你可以
[在这里](https://godbolt.org/z/KbWhEWjcb)复现），会观察到 stride 与吞吐量之间
预期的关系：

\`\`\`
# 设备：Tesla T4 (SM 75)
# N = 67108864 个浮点数 (256.0 MB)，迭代次数 = 10
stride        GB/s
    1       206.0
    2       130.5
    4        68.8
    8        33.8
   16        16.8
   32        15.2
   64        13.6
  128        11.2
\`\`\`

也就是说，把 stride 增加到 2 会使吞吐量减半，因为为服务每个
[warp 的](/gpu-glossary/device-software/warp)请求所需的 DRAM 突发传输次数翻倍。
把 stride 再翻倍到 4，会再次使吞吐量减半。当 stride 达到 16、吞吐量下降 16 倍时，
这一模式就发生了变化。此后性能以不同的方式退化，大概是因为内存子系统的
其他组件可见性增加，以及局部性下降带来的性能退化（例如设备端 TLB 未命中）。

有关全局内存访问的更多最佳实践，请参阅 NVIDIA 开发者博客上的文章
[_如何在 CUDA C/C++ 内核中高效访问全局内存_](https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/)。
`,english:`Memory Coalescing`,intuition:`相邻线程如果一起读取相邻地址，一次搬运就能服务更多有用请求。`,mechanism:`CC 6.0+ 的教学模型以 32B sector 统计 warp 所覆盖地址段；32 个线程各读 4B 且对齐时需要 4 个 sector。`,pitfall:`sector 不是必然一一对应最终 DRAM burst；缓存、ECC、重放和跨 warp 复用会影响实测。`,practice:`先连续访问，再改变 stride 和 offset，看独立 sector 数如何增加。`},{id:`occupancy`,path:`perf/occupancy.md`,title:`占用率`,group:`perf`,experiment:`occupancy`,related:[`warp-execution-state`,`kernel`,`active-cycle`,`cuda-programming-model`,`thread-block`,`thread`,`streaming-multiprocessor`,`shared-memory`,`registers`,`register-file`,`warp`,`latency-hiding`,`issue-efficiency`,`pipe-utilization`,`register-pressure`,`arithmetic-intensity`,`compute-bound`,`memory-bound`,`streaming-multiprocessor-architecture`,`tensor-core`],links:[`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/`,`https://en.wikipedia.org/wiki/Working_set`],headings:[],images:[`cycles.svg`],markdown:`---
title: 什么是占用率？
---

占用率是设备上[有效 warp](/gpu-glossary/perf/warp-execution-state)的数量与
[有效 warp](/gpu-glossary/perf/warp-execution-state)的最大数量之比。

![每个时钟周期有四个 warp 槽位，四个时钟周期共 16=4*4 个 warp 槽位，其中 15 个有有效 warp，因此占用率约为 94%。本图灵感来自 GTC 2025 上的 [*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/) 演讲。](themed-image://cycles.svg)

占用率有两种测量方式：

- _理论占用率_（Theoretical Occupancy）表示由内核启动配置和设备能力所决定的
  占用率上限。
- _实测占用率_（Achieved Occupancy）衡量[内核](/gpu-glossary/device-software/kernel)
  执行期间（即在[有效周期](/gpu-glossary/perf/active-cycle)上）的实际占用率。

在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，一个
[线程块](/gpu-glossary/device-software/thread-block)里的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上。
每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)都拥有一些资源
（比如[共享内存](/gpu-glossary/device-software/shared-memory)中的空间），
这些资源必须在各个[线程块](/gpu-glossary/device-software/thread-block)之间分配，
因而限制了能够调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[线程块](/gpu-glossary/device-software/thread-block)数量。

我们来看一个例子。以具有以下规格的 NVIDIA H100 GPU 为例：

\`\`\`
Maximum warps/SM: 64
Maximum blocks/SM: 32
(32 bit) Registers: 65536
Shared memory (smem): 228 KB
\`\`\`

对于每个[线程块](/gpu-glossary/device-software/thread-block)使用 32 个
[线程](/gpu-glossary/device-software/thread)、每个
[线程](/gpu-glossary/device-software/thread)使用 8 个
[寄存器](/gpu-glossary/device-software/registers)、每个
[线程块](/gpu-glossary/device-software/thread-block)使用 12 KB
[共享内存](/gpu-glossary/device-software/shared-memory)的
[内核](/gpu-glossary/device-software/kernel)，最终的限制因素是
[共享内存](/gpu-glossary/device-software/shared-memory)：

\`\`\`
64 > 1   = warps/block = 32 threads/block ÷ 32 threads/warp
32 < 256 = blocks/register-file = 65,536 registers/register-file ÷ (32 threads/block × 8 registers/thread)
32       = blocks/SM
19       = blocks/smem = 228 KB/smem ÷ 12 KB/block
\`\`\`

尽管我们的[寄存器堆](/gpu-glossary/device-hardware/register-file)足够大，
可以同时容纳 256 个[线程块](/gpu-glossary/device-software/thread-block)，
但[共享内存](/gpu-glossary/device-software/shared-memory)并不够用，
因此每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上
只能运行 19 个[线程块](/gpu-glossary/device-software/thread-block)，
对应 19 个[warp](/gpu-glossary/device-software/warp)。这是一种常见情形：
程序中间结果存放在[寄存器](/gpu-glossary/device-software/registers)中的大小，
远小于程序中需要留在[共享内存](/gpu-glossary/device-software/shared-memory)里的
[工作集](https://en.wikipedia.org/wiki/Working_set)元素。

当没有足够多的[就绪 warp](/gpu-glossary/perf/warp-execution-state)来
[隐藏指令延迟](/gpu-glossary/perf/latency-hiding)时，低占用率会损害性能，
这表现为指令[发射效率](/gpu-glossary/perf/issue-efficiency)偏低和
[流水线未被充分利用](/gpu-glossary/perf/pipe-utilization)。不过，一旦占用率
已足以实现[延迟隐藏](/gpu-glossary/perf/latency-hiding)，继续提高它反而可能
让性能变差。更高的占用率会减少每个[线程](/gpu-glossary/device-software/thread)
可用的资源，可能
[使内核在寄存器上受限](/gpu-glossary/perf/register-pressure)，或降低现代 GPU 架构
着力发挥的[算术强度](/gpu-glossary/perf/arithmetic-intensity)。

更一般地说，占用率衡量的是 GPU 同时处理的任务量占其最大并行任务量的比例，
而对大多数内核来说，这本身并不是优化目标。如果内核
[计算受限](/gpu-glossary/perf/compute-bound)，我们真正想最大化的是计算资源的
[利用率](/gpu-glossary/perf/pipe-utilization)；如果内核
[访存受限](/gpu-glossary/perf/memory-bound)，则是内存资源的利用率。

特别地，运行在 Hopper 和 Blackwell
[架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture) GPU 上的
高性能 GEMM 内核，其占用率往往只有个位数百分比，因为它们并不需要很多
[warp](/gpu-glossary/device-software/warp)就能完全占满
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。
`,english:`Occupancy`,intuition:`车间可同时容纳的任务受到桌面、便签和工位共同限制，最紧的资源决定驻留上限。`,mechanism:`理论 occupancy=驻留 warp/最大 warp。块需求按 warp 和资源分配粒度取整，再取各资源可容纳块数的最小值。`,pitfall:`占用率高不保证性能高；本计算器忽略部分硬件分区限制，最终以 CUDA occupancy API 为准。`,practice:`调整 block、寄存器和 shared memory 后，同时测量 spill、吞吐和延迟。`},{id:`overhead`,path:`perf/overhead.md`,title:`开销`,group:`perf`,experiment:`graphs`,related:[`performance-bottleneck`,`compute-bound`,`memory-bound`,`kernel`,`cuda-graph`],links:[`https://modal.com/blog/host-overhead-inference-efficiency`,`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72686/`],headings:[],images:[],markdown:`---
title: 什么是开销？
---

开销延迟是指没有任何有效工作在进行时所耗费的时间。

与[受限于](/gpu-glossary/perf/performance-bottleneck)[计算](/gpu-glossary/perf/compute-bound)或
[内存](/gpu-glossary/perf/memory-bound)的时间不同——那段时间里 GPU 正以最快速度工作——
开销带来的延迟代表的是 GPU 在等待接收任务的时间。

开销常常来自 CPU 侧的瓶颈，导致 GPU 无法足够快地接收到任务。例如，每次内核启动的
CUDA API 调用开销大约在 10 μs 量级。此外，PyTorch 或 TensorFlow 之类的框架
需要花时间决定要启动哪个[内核](/gpu-glossary/device-software/kernel)，
这可能耗费数微秒。我们通常在这里使用
["host overhead"](https://modal.com/blog/host-overhead-inference-efficiency)
（主机开销）这一说法，尽管它并未完全标准化。
[CUDA Graph](/gpu-glossary/host-software/cuda-graph)可以把多个设备端的
[内核](/gpu-glossary/device-software/kernel)收集到一起，作为一次主机端启动来执行，
是解决这类开销的常见方案。更多内容参见
[GTC 2025 上的《CUDA Techniques to Maximize Concurrency and System Utilization》演讲](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72686/)。

"内存开销"或"通信开销"是指在 CPU 与 GPU 之间、或一块 GPU 与另一块 GPU 之间
来回搬运数据所产生的开销延迟。但当通信带宽是限制因素时，往往最好把它理解为一种
[访存受限](/gpu-glossary/perf/memory-bound)的形式——只不过这里的"内存"是分布在
多台机器上的。
`,english:`Overhead`,intuition:`任务本身只需很短时间时，准备和派发的时间就可能占据主要部分。`,mechanism:`CPU 框架调度、API 调用、同步与多次启动可造成设备空档。Graphs 可以减少重复提交，但不能消除所有成本。`,pitfall:`不能简单把每个 launch 的耗时都与 kernel 时间相加，CPU 与 GPU 常可重叠。`,practice:`从 Nsight Systems 时间线识别真实空隙，再评估 graph replay 与算子融合。`},{id:`peak-rate`,path:`perf/peak-rate.md`,title:`峰值速率`,group:`perf`,experiment:`roofline`,related:[`registers`,`memory-bandwidth`,`performance-bottleneck`,`roofline-model`,`compute-bound`,`pipe-utilization`],links:[`https://modal.com/blog/gpu-utilization-guide`,`https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c`,`https://en.wikipedia.org/wiki/Instructions_per_cycle`],headings:[],images:[],markdown:`---
title: 什么是峰值速率？
---

峰值速率是硬件系统完成工作的理论最大速率。

峰值速率代表 GPU 性能的绝对上限：此时每个执行单元都以满负载、完美效率运行。
它假定的是理想运行状态，即没有任何资源约束（[寄存器](/gpu-glossary/device-software/registers)、
[内存带宽](/gpu-glossary/perf/memory-bandwidth)、同步屏障等）造成
[瓶颈](/gpu-glossary/perf/performance-bottleneck)。

峰值速率是衡量一切已达成性能的标尺。它设定了
[Roofline 分析](/gpu-glossary/perf/roofline-model)中[计算受限](/gpu-glossary/perf/compute-bound)的
"屋顶"，也是[流水线利用率](/gpu-glossary/perf/pipe-utilization)指标中所报利用率的
分母，以及[GPU 利用率的终极裁判](https://modal.com/blog/gpu-utilization-guide)。

诗意的说法是，NVIDIA 工程师常把它称为"光速"——物理定律施加于程序速度的上限。

峰值速率直接由每种 GPU 架构固定的硬件规格计算得出。

例如，一块拥有 132 个 SM、每个 SM 含 128 个 FP32 核心的
[NVIDIA H100 GPU](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)，
每个时钟周期可以发射 1 次单精度融合乘加（\`FMA\`）运算，每个核心包含 2 次浮点运算。
这就是每个时钟周期 33,792 条
[指令](https://en.wikipedia.org/wiki/Instructions_per_cycle)。H100 在使用 FP32 核心时，
其计算子系统时钟最高可运行在 1980 MHz（每秒百万个时钟），因此峰值速率为
66,908 十亿 FLOPS，即 66.9 TFLOPS。

这与
[NVIDIA H100 白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)中
公布的峰值 FP32 TFLOPS（非 Tensor）速率完全吻合。
`,english:`Peak Rate`,intuition:`理论峰值回答所有目标单元按理想节奏工作时的最大速率，是衡量实际性能的参照。`,mechanism:`普通 FMA 按一次乘法加一次加法计为 2 FLOPs，峰值由单元数、每周期操作数和频率等决定。`,pitfall:`FLOPs 不是指令数；标称频率、精度和稀疏性条件必须一致。`,practice:`报告性能时同时列出运算量定义、数据类型、时钟和稀疏假设。`},{id:`performance-bottleneck`,path:`perf/performance-bottleneck.md`,title:`性能瓶颈`,group:`perf`,experiment:`roofline`,related:[`roofline-model`,`kernel`,`cuda-core`,`tensor-core`,`memory-hierarchy`,`compute-bound`,`arithmetic-bandwidth`,`memory-bound`,`memory-bandwidth`,`overhead`,`streaming-multiprocessor`],links:[`https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf`,`https://en.wikipedia.org/wiki/Theory_of_constraints`,`https://www.leanproduction.com/theory-of-constraints/`,`https://youtu.be/1jU7iUr-0xE`,`https://youtu.be/139UPjoq7Kw?t=1229`,`https://developer.nvidia.com/blog/nvidia-sets-new-generative-ai-performance-and-scale-records-in-mlperf-training-v4-0/`,`https://www.thonking.ai/p/strangely-matrix-multiplications`],headings:[],images:[`roofline-model.svg`],markdown:`---
title: 什么是性能瓶颈？
---

瓶子的瓶颈会限制液体倾倒的速度；同样地，系统中隐喻意义上的性能瓶颈会限制任务
完成的速度。

![[Roofline 图](/gpu-glossary/perf/roofline-model)这样的图用于快速识别面向吞吐量的系统中的
性能瓶颈。改编自 [Williams、Waterman 与 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

瓶颈是性能优化的目标。教科书式的优化方法是：

- 确定瓶颈，
- 提升瓶颈，直到它不再是瓶颈，然后
- 在新的瓶颈上重复上述过程。

这种方法在诸如 Eliyahu Goldratt 的
["Theory of Constraints"（约束理论）](https://en.wikipedia.org/wiki/Theory_of_constraints)中被形式化，
该理论帮助
[将丰田的生产制造方法传遍全球制造企业](https://www.leanproduction.com/theory-of-constraints/)，
[并进而传入软件工程与运维领域](https://youtu.be/1jU7iUr-0xE)。

在[这场为 Jane Street 做的演讲](https://youtu.be/139UPjoq7Kw?t=1229)中，Horace He
把运行在 GPU 上的程序的[内核](/gpu-glossary/device-software/kernel)所做的工作
分为三类：

- 计算（在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
  [Tensor Core](/gpu-glossary/device-hardware/tensor-core)上运行浮点运算）
- 内存（在系统的[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中搬运数据）
- 开销（其他一切）

因此，对于 GPU [内核](/gpu-glossary/device-software/kernel)而言，性能瓶颈
主要\\*分为三类：

- [计算受限](/gpu-glossary/perf/compute-bound)的
  [内核](/gpu-glossary/device-software/kernel)，受限于计算单元的
  [算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，比如大规模的矩阵-矩阵乘法；
- [访存受限](/gpu-glossary/perf/memory-bound)的
  [内核](/gpu-glossary/device-software/kernel)，受限于
  [内存子系统的带宽](/gpu-glossary/perf/memory-bandwidth)，比如大规模的向量-向量乘法；以及
- [开销受限](/gpu-glossary/perf/overhead)的
  [内核](/gpu-glossary/device-software/kernel)，受限于延迟，比如小规模的数组运算。

[Roofline 模型](/gpu-glossary/perf/roofline-model)分析有助于快速判断一个程序的性能
究竟是受限于计算/[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，还是
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

<small>当然，_任何_资源都可能成为瓶颈。例如，功率输入和热量输出确实会让某些 GPU 的
性能低于其理论最大值。参见
[NVIDIA 的这篇文章](https://developer.nvidia.com/blog/nvidia-sets-new-generative-ai-performance-and-scale-records-in-mlperf-training-v4-0/)，
它解释了通过把功率从 L2 缓存重新分配到
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
带来 4% 端到端性能提升的做法；以及
[Horace He 的这篇文章](https://www.thonking.ai/p/strangely-matrix-multiplications)，
它指出矩阵乘法性能会因晶体管开关所需的功率量而随输入数据变化。但计算和内存是
最重要、也是最常见的瓶颈资源。</small>
`,english:`Performance Bottleneck`,intuition:`最慢的一环决定总速度，优化非瓶颈资源往往看不出端到端收益。`,mechanism:`先区分计算、内存与主机开销，再深入具体管线、依赖、布局和资源限制。优化后瓶颈可能转移。`,pitfall:`Roofline 只建模两类吞吐上限，不能单独解释所有小算子和同步问题。`,practice:`以测量定位、提出可验证假设、改动并复测的循环优化。`},{id:`pipe-utilization`,path:`perf/pipe-utilization.md`,title:`流水线利用率`,group:`perf`,experiment:`scheduling`,related:[`kernel`,`streaming-multiprocessor`,`cuda-core`,`tensor-core`,`load-store-unit`,`warp`,`peak-rate`,`streaming-multiprocessor-utilization`],links:[`https://modal.com/blog/gpu-utilization-guide`,`https://developer.nvidia.com/nsight-compute`],headings:[],images:[],markdown:`---
title: 什么是流水线利用率？
---

流水线利用率衡量一个[内核](/gpu-glossary/device-software/kernel)在使用每个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)内部执行资源时的
有效程度。

每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)都包含多个相互独立的执行流水线，
针对不同类型的指令做了优化——用于通用浮点运算的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)、用于张量收缩的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)、用于访存的
[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)，
以及用于分支处理的控制流单元。流水线利用率显示的是：当某条流水线正在执行至少一个
[warp](/gpu-glossary/device-software/warp)时，该流水线的[峰值速率](/gpu-glossary/perf/peak-rate)
达到了百分之多少，这一数值在所有有效的
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上取平均。

在深入到流水线利用率这一层面来调试应用性能之前，GPU 程序员应先考察
[GPU 内核利用率](https://modal.com/blog/gpu-utilization-guide)和
[SM 利用率](/gpu-glossary/perf/streaming-multiprocessor-utilization)。

流水线利用率可以通过
[NSight Compute](https://developer.nvidia.com/nsight-compute)（\`ncu\`）中的
\`sm__inst_executed_pipe_*.avg.pct_of_peak_sustained_active\` 指标获得，
其中星号代表具体的流水线，比如
[\`fma\`](/gpu-glossary/device-hardware/cuda-core)、
[\`tensor\`](/gpu-glossary/device-hardware/tensor-core)、
[\`lsu\`](/gpu-glossary/device-hardware/load-store-unit)，或 \`adu\`（地址）。
`,english:`Pipe Utilization`,intuition:`车间有工作不代表每台机器都忙，要看真正执行目标操作的那条流水线。`,mechanism:`SM 内 CUDA、Tensor、LSU 等管线各有吞吐与资源约束，profiling 指标需明确峰值和时间分母。`,pitfall:`SM utilization、occupancy 和 pipe utilization 是三个不同维度。`,practice:`先定位热点，再选择与指令类型对应的 Nsight Compute 管线指标。`},{id:`register-pressure`,path:`perf/register-pressure.md`,title:`寄存器压力`,group:`perf`,experiment:`occupancy`,related:[`register-file`,`performance-bottleneck`,`parallel-thread-execution`,`registers`,`streaming-multiprocessor`,`thread`,`kernel`,`streaming-assembler`,`thread-block`,`occupancy`,`latency-hiding`,`streaming-multiprocessor-architecture`,`tensor-memory-accelerator`,`tensor-memory`],links:[`https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/`,`https://hogback.atmos.colostate.edu/rr/old/tidbits/intel/macintel/doc_files/source/extfile/optaps_for/common/optaps_vec_mine.htm`],headings:[],images:[],markdown:`---
title: 什么是寄存器压力？
---

当[寄存器堆](/gpu-glossary/device-hardware/register-file)成为
[瓶颈](/gpu-glossary/perf/performance-bottleneck)时，我们就会用"寄存器压力"这个
形象的说法来描述它。

[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)语言中的
[寄存器](/gpu-glossary/device-software/registers)是虚拟的、数量无限的，
但[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)是物理的，因而是有限的。

一个[线程](/gpu-glossary/device-software/thread)所占用的[寄存器堆](/gpu-glossary/device-hardware/register-file)
空间大小由该[内核](/gpu-glossary/device-software/kernel)的
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)代码决定；
而由于一个[线程块](/gpu-glossary/device-software/thread-block)中的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上，一个
[线程块](/gpu-glossary/device-software/thread-block)所需的总空间还取决于
[内核](/gpu-glossary/device-software/kernel)的启动配置。随着每个
[线程块](/gpu-glossary/device-software/thread-block)所分配的空间增大，能被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[线程块](/gpu-glossary/device-software/thread-block)就会变少，从而降低
[占用率](/gpu-glossary/perf/occupancy)，也使[隐藏延迟](/gpu-glossary/perf/latency-hiding)
变得更加困难。

关于寄存器压力与近年
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)中
新增的关键特性之间的关系，可参阅
[SemiAnalysis 的这篇优秀文章](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)，
其中讨论了异步复制（在 Ampere 中引入）、
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)
（TMA，在 Hopper 中引入），以及
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)（在 Blackwell 中引入）。

寄存器压力在 CPU 上同样存在，类似的寄存器
[瓶颈](/gpu-glossary/perf/performance-bottleneck)会限制循环在
[自动向量化过程中被剥离分块](https://hogback.atmos.colostate.edu/rr/old/tidbits/intel/macintel/doc_files/source/extfile/optaps_for/common/optaps_vec_mine.htm)的程度。
`,english:`Register Pressure`,intuition:`每个线程需要更多便签时，总柜子容量不变，可容纳的并发线程就会减少。`,mechanism:`寄存器资源按块预留，需求增加可能降低驻留块数；编译器也可能产生 spill，让数据落到 local memory。`,pitfall:`减少寄存器数不必然更快，spill 与指令重算可能抵消 occupancy 收益。`,practice:`比较编译资源报告、local 访存和设备耗时，评估展开与 tile 大小。`},{id:`roofline-model`,path:`perf/roofline-model.md`,title:` Roofline 模型`,group:`perf`,experiment:`roofline`,related:[`memory-bandwidth`,`arithmetic-bandwidth`,`kernel`,`memory-bound`,`compute-bound`,`cuda-core`,`tensor-core`,`peak-rate`,`arithmetic-intensity`,`overhead`,`performance-bottleneck`,`l1-data-cache`,`gpu-ram`],links:[`https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf`,`https://dl.acm.org/doi/pdf/10.1145/1022594.1022596`,`https://www.eecs.ucf.edu/~lboloni/Teaching/EEL5708_2006/slides/wulf94.pdf`,`https://en.wikipedia.org/wiki/Dennard_scaling`,`https://en.wikipedia.org/wiki/Moore%27s_law`,`https://blog.google/products/pixel/pixel-visual-core-image-processing-and-machine-learning-pixel-2/`,`https://archive.org/details/computerarchitectureaquantitativeapproach6thedition/page/n13/mode/2up`],headings:[],images:[`roofline-model.svg`],markdown:`---
title: 什么是 Roofline 模型？
---

Roofline 模型是一种简化的、可视化的性能模型，用于快速判断一个程序是受限于
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，还是受限于
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)。

![[位于脊点左侧的[内核](/gpu-glossary/device-software/kernel)[受限于内存子系统的带宽](/gpu-glossary/perf/memory-bound)，位于脊点右侧的[内核](/gpu-glossary/device-software/kernel)[受限于算术子系统的带宽](/gpu-glossary/perf/compute-bound)。本图改编自 [Williams、Waterman 与 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)，该论文首次提出了 Roofline 模型。](themed-image://roofline-model.svg)

在 Roofline 模型中，两个由硬件决定的"屋顶"为可能的性能设定了"天花板"：

- "计算屋顶"——目标硬件（[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
  [Tensor Core](/gpu-glossary/device-hardware/tensor-core)）的
  [峰值速率](/gpu-glossary/perf/peak-rate)，即
  [算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)
- "内存屋顶"——目标硬件的峰值内存吞吐量，即
  [内存带宽](/gpu-glossary/perf/memory-bandwidth)。

它们被可视化在一个平面上：x 轴是[算术强度](/gpu-glossary/perf/arithmetic-intensity)
（单位为每字节运算次数），y 轴是性能（单位为每秒运算次数）。"计算屋顶"是一条
高度等于[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的水平线。"内存屋顶"是一条
斜率等于[内存带宽](/gpu-glossary/perf/memory-bandwidth)的斜线。斜率是"纵向增量除以
横向增量"，因此这条线的单位是字节每秒（每秒运算次数除以每字节运算次数）。

某个具体[内核](/gpu-glossary/device-software/kernel)的 x 坐标能立即告诉你，它从根本上
是[计算受限](/gpu-glossary/perf/compute-bound)（位于平坦屋顶之下），还是
[访存受限](/gpu-glossary/perf/memory-bound)（位于斜屋顶之下）。由于
[开销](/gpu-glossary/perf/overhead)的影响，[内核](/gpu-glossary/device-software/kernel)很少会
真正贴上其中任何一条屋顶。

边界上的那个点，即斜屋顶与水平屋顶的交点，被称为"脊点"。它的 x 坐标是想要摆脱内存
[瓶颈](/gpu-glossary/perf/performance-bottleneck)所需的最小
[算术强度](/gpu-glossary/perf/arithmetic-intensity)。脊点越靠左的计算机系统越容易达到
最大性能，但内存相对于计算的扩展能力较差，这一状况总体上把各系统的脊点在时间推移中
推向了右侧。

计算屋顶和内存屋顶只需针对每个子系统推导一次（但要注意，它们因子系统而异，
不仅仅是因系统而异；[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的 FLOPS
比 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)要多）。

NVIDIA 的 NSight Compute 工具面向[内核](/gpu-glossary/device-software/kernel)性能工程，
会自动为所剖析的[内核](/gpu-glossary/device-software/kernel)执行 Roofline 分析。

Roofline 模型简单得有些出人意料。例如注意，图中任何地方都没有出现系统延迟，
只有带宽和吞吐量。它之所以简单，是因为它高度带有主观取舍；理解这些取舍及其理由，
正是理解 Roofline 的威力与正确用法的关键。

Roofline 模型由 Samuel Williams、Andrew Waterman 和 David Patterson 在
[这篇 2008 年的论文](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)中
提出。他们是在若干硬件扩展趋势的背景下提出该模型的，
这些趋势塑造了此后以及此前的系统架构。

第一，正如 Patterson 在一篇著名的 2004 年论文中单独指出的那样，
["延迟落后于带宽"](https://dl.acm.org/doi/pdf/10.1145/1022594.1022596)。更具体地说，
在计算、内存和存储等跨子系统中，延迟的线性改进在历史上总是伴随着带宽的
平方级改进。这预示着未来的系统将像 GPU 一样面向吞吐量。

第二，正如人们早就观察到的，计算子系统（如处理器核心）的性能扩展速度远快于
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)和
[DRAM](/gpu-glossary/device-hardware/gpu-ram)等内存子系统。这一现象在 1994 年由
Wulf 和 McKee 推广为["内存墙"](https://www.eecs.ucf.edu/~lboloni/Teaching/EEL5708_2006/slides/wulf94.pdf)。

最后，21 世纪初，[登纳德缩放](https://en.wikipedia.org/wiki/Dennard_scaling)
（即在功耗不变的前提下提高时钟频率）走到了尽头，主要原因是晶体管固定的漏电流，
这带来了功耗与散热方面的问题。此前，提高时钟频率让 CPU 等通用、面向延迟的系统
得以胜出于专用硬件。这一放缓并没有伴随
[摩尔定律](https://en.wikipedia.org/wiki/Moore%27s_law)（即每芯片晶体管数量增加）的
放缓。面对晶体管过剩而功率匮乏，架构上的解决方案是硬件专用化：把计算机拆分为
专注于完成不同任务的组件。一个有充分文献记载的例子是
[Pixel Visual Core](https://blog.google/products/pixel/pixel-visual-core-image-processing-and-machine-learning-pixel-2/)
图像协处理器，Hennessy 与 Patterson 的
[_Computer Architecture_](https://archive.org/details/computerarchitectureaquantitativeapproach6thedition/page/n13/mode/2up)
第六版第 7 章对其有详细讲解。

综合来看，这些趋势正确地提示作者：未来的系统将面向吞吐量，而且在各种带宽当中，
[内存子系统的带宽](/gpu-glossary/perf/memory-bandwidth)将是主要的
[性能瓶颈](/gpu-glossary/perf/performance-bottleneck)。因此，那些想要达到峰值性能的
系统应用，需要针对该硬件的专用操作具备很高的运算强度——对 GPU 而言，就是
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)，换句话说，就是非常大的矩阵乘法。
`,english:`Roofline Model`,intuition:`一项工作既要算，也要搬；完成时间至少不能小于这两项各自的理想耗时。`,mechanism:`t≥max(F/P,Q/B)，因此 F/t≤min(P,B×F/Q)。交点 I*=P/B 把两种理想瓶颈区域分开。`,pitfall:`图上的屋顶是上界，不是预测值；未填满管线、同步和启动成本会让点落在屋顶下方。`,practice:`选择同一精度、同一内存层级的 P、B 和流量，避免单位混用。`},{id:`scoreboard-stall`,path:`perf/scoreboard-stall.md`,title:`记分板停顿`,group:`perf`,experiment:`scheduling`,related:[`registers`,`warp`,`warp-execution-state`,`streaming-multiprocessor`,`shared-memory`,`special-function-unit`,`global-memory`,`memory-bound`,`streaming-assembler`,`thread`],links:[`https://stackoverflow.com/questions/66123750/what-are-the-long-and-short-scoreboards-w-r-t-mio-l1tex`,`https://www.cs.umd.edu/~meesh/411/website/projects/dynamic/scoreboard.html`,`https://en.wikipedia.org/wiki/CDC_6600`,`https://www.ams.org/journals/bull/1966-72-06/S0002-9904-1966-11654-3/S0002-9904-1966-11654-3.pdf`,`https://patents.google.com/patent/US7676657`,`https://pages.cs.wisc.edu/~sinclair/courses/cs758/fall2019/handouts/lecture/cs758-fall19-gpu_uarch2.pdf`],headings:[],images:[],markdown:`---
title: 什么是记分板停顿？
---

当一条指令因依赖先前指令的结果而无法发射时，就会发生记分板停顿。

记分板是一种硬件结构，用于跟踪哪些[寄存器](/gpu-glossary/device-software/registers)
正在等待在途指令写入。当一个 [warp](/gpu-glossary/device-software/warp)处于
[停顿状态](/gpu-glossary/perf/warp-execution-state)时，它无法继续推进。

记分板停顿可以分为两类：短记分板停顿和长记分板停顿。

短记分板停顿发生在一条指令等待变延迟指令的结果时，而该变延迟指令并不会离开
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)。
最主要的是，这包括 \`LDS\` 和 \`STS\` 等
[共享内存](/gpu-glossary/device-software/shared-memory)操作。它还包括某些
[特殊功能单元（SFU）](/gpu-glossary/device-hardware/special-function-unit)操作，
原因虽然有些晦涩难明，但与它们和
[共享内存](/gpu-glossary/device-software/shared-memory)访问共用同一套 Memory Input/Output 硬件
[有关](https://stackoverflow.com/questions/66123750/what-are-the-long-and-short-scoreboards-w-r-t-mio-l1tex)。

长记分板停顿发生在一条指令等待某项内存操作的结果时，而该操作可能会离开
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)，例如
[全局内存](/gpu-glossary/device-software/global-memory)加载（\`LDG\`）或存储（\`STG\`）。
长记分板停顿在[访存受限](/gpu-glossary/perf/memory-bound)的代码中占主导地位。

一些记分板信息可以在
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)中读出。
例如，你能看到每个 [warp](/gpu-glossary/device-software/warp) 都有六个不同的屏障标识符，
编译器用它们来跟踪指令之间的数据依赖。

具体来说，下面就是你用带 \`--dump-sass\` 标志的 \`cuobjdump\` 可能看到的内容：

\`\`\`nasm
[barrier:  :  :  :  ]  /*line*/  INSTRUCTION Ri, [Rj] ; # 格式：记分板信息、行号、指令、操作数
[B------:R-:W2:-:S04]  /*00f0*/  LDG.E.SYS R0, [R2] ;   # 置位记分板 2
[B------:R-:W2:-:S01]  /*0100*/  LDG.E.SYS R5, [R4] ;   # \`ptxas\` 智能地复用记分板 2
...
[B--2---:R-:W-:Y:S08]  /*0150*/  IMAD R0, R0, c[0x0][0x160], R5 ;  # 等待记分板 2
\`\`\`

我们可以看到，我们的 \`IMAD\` 指令在记分板 2 上带有一个屏障（\`B--2---\`），
这表示它必须等到该标志位被清除之后才能发射。两条 \`LDG\` 指令在发射时都会
递增（\`W2\` write）记分板 2，这样我们的 \`IMAD\` 指令在执行时，\`R0\` 和 \`R5\`
寄存器中就是正确的值。

可能需要等待多个记分板，比如 \`B01--4-\` 表示要等到记分板 0、1、4 全部被清除。
当数据依赖得到满足后，相应的记分板会被递减。

记分板的复用可能意味着 Nsight Compute 给出的停顿分类并不准确，
因为若长短记分板停顿使用同一个记分板，它们可能会被混为一谈。

用[记分板](https://www.cs.umd.edu/~meesh/411/website/projects/dynamic/scoreboard.html)在动态指令调度中
跟踪依赖关系，可以追溯到"第一台超级计算机"——
[Control Data Corporation 6600](https://en.wikipedia.org/wiki/CDC_6600)，它曾于 1966 年
[否定了欧拉关于幂之和的猜想](https://www.ams.org/journals/bull/1966-72-06/S0002-9904-1966-11654-3/S0002-9904-1966-11654-3.pdf)。
与 CPU 不同，GPU 中的记分板并不用于[线程](/gpu-glossary/device-software/thread)内部的
乱序执行（指令级并行），而只用于跨线程（线程级并行）；参见
[这项 NVIDIA 专利](https://patents.google.com/patent/US7676657)。

关于 GPU 上记分板实现的更多细节，请参阅
[Matthew D. Sinclair 教授的幻灯片](https://pages.cs.wisc.edu/~sinclair/courses/cs758/fall2019/handouts/lecture/cs758-fall19-gpu_uarch2.pdf)。
`,english:`Scoreboard Stall`,intuition:`下一道工序需要上一道结果，记分板记录哪些寄存器还没准备好，防止读取未完成的数据。`,mechanism:`依赖未满足时 warp 不能发射该指令。短/长记分板停顿通常对应不同路径的变延迟操作，细节依架构和分析工具而异。`,pitfall:`大量 stalled warp 不一定有问题，只要还有足够 eligible warp 维持有效发射。`,practice:`区分数据依赖与带宽饱和，尝试重排独立工作和改进数据复用。`},{id:`streaming-multiprocessor-utilization`,path:`perf/streaming-multiprocessor-utilization.md`,title:` SM 利用率`,group:`perf`,experiment:`scheduling`,related:[`streaming-multiprocessor`,`nvidia-smi`,`kernel`,`thread-block`,`pipe-utilization`],links:[`https://modal.com/blog/gpu-utilization-guide`],headings:[],images:[],markdown:`---
title: 什么是 SM 利用率？
---

SM 利用率衡量的是
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)执行指令的时间
所占的百分比。

SM 利用率类似于由 [\`nvidia-smi\`](/gpu-glossary/host-software/nvidia-smi) 报告的、
更为人熟知的[内核利用率](https://modal.com/blog/gpu-utilization-guide)，但粒度更细。
它报告的不是某个[内核](/gpu-glossary/device-software/kernel)在 GPU 任意位置执行所占的
时间比例，而是所有 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)执行
[内核](/gpu-glossary/device-software/kernel)所占的时间比例。如果一个
[内核](/gpu-glossary/device-software/kernel)只用到了一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)，比如它只有一个
[线程块](/gpu-glossary/device-software/thread-block)，那么它在活动期间可以达到 100% 的
GPU 利用率，但 SM 利用率最多也只有
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 数量的倒数——在一块 H100 GPU 上
不到 1%。

[与 GPU 利用率一样，但不同于 CPU 利用率](https://modal.com/blog/gpu-utilization-guide)，
SM 利用率应当很高，甚至可以达到 100%。

不过，即便 SM 利用率比 GPU 利用率粒度更细，它仍然不足以反映 GPU 的计算资源被利用得
有多充分。如果 SM 利用率很高，但性能依然不理想，程序员就应当检查
[流水线利用率](/gpu-glossary/perf/pipe-utilization)，它衡量的是每个 SM 对其内部功能单元的
使用效率。SM 利用率高而[流水线利用率](/gpu-glossary/perf/pipe-utilization)低，说明你的
[内核](/gpu-glossary/device-software/kernel)虽然运行在许多 SM 上，却没有充分利用每个 SM
内部的计算资源。
`,english:`SM Utilization`,intuition:`只让一个车间开工，工厂虽然显示正在生产，大部分设备仍可能闲置。`,mechanism:`SM 级指标把观察范围细化到各 SM；kernel 块数量、波次尾部和负载分布影响覆盖程度。`,pitfall:`nvidia-smi 的 GPU-Util 高，不代表所有 SM 都繁忙，也不代表目标管线满载。`,practice:`检查 grid 是否有足够块，以及不同 SM 或不同阶段的工作量是否均衡。`},{id:`warp-divergence`,path:`perf/warp-divergence.md`,title:` warp 分歧`,group:`perf`,experiment:`divergence`,related:[`warp`,`kernel`,`thread`,`cuda-programming-model`,`parallel-thread-execution`,`warp-scheduler`,`registers`,`streaming-assembler`,`nvcc`,`cuda-core`],links:[`https://godbolt.org/z/EGWKb5oWr`],headings:[],images:[],markdown:`---
title: 什么是 warp 分歧？
---

当一个 [warp](/gpu-glossary/device-software/warp) 内的线程因控制流语句而走上不同的
执行路径时，就发生了 warp 分歧。

例如，考虑下面这个[内核](/gpu-glossary/device-software/kernel)：

\`\`\`cpp
__global__ void divergent_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (data[idx] > 0.5f) {
		    // 代码块 A
            data[idx] = data[idx] * 4.0f;
        } else {
		    // 代码块 B
            data[idx] = data[idx] + 2.0f;
        }
        data[idx] = data[idx] * data[idx];
    }
}
\`\`\`

当 [warp](/gpu-glossary/device-software/warp) 内的[线程](/gpu-glossary/device-software/thread)
遇到这个依赖数据的条件分支时，一些[线程](/gpu-glossary/device-software/thread)必须执行
代码块 A，另一些则必须执行代码块 B，具体取决于 \`data[idx]\` 的值。由于这种数据依赖，
以及 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)及其在
[PTX 机器模型](/gpu-glossary/device-software/parallel-thread-execution)中的实现所带来的
结构性约束，程序员或编译器都无法避免 [warp](/gpu-glossary/device-software/warp) 内部
控制流上的这种分裂。

取而代之的是，[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)必须处理这些
分歧代码路径的并发执行，它通过"屏蔽"部分[线程](/gpu-glossary/device-software/thread)
使其不执行该指令来实现这一点。这是借助谓词
[寄存器](/gpu-glossary/device-software/registers)完成的。

让我们看看生成的
[SASS](/gpu-glossary/device-software/streaming-assembler)
（[Godbolt 链接](https://godbolt.org/z/EGWKb5oWr)），以理解执行流程：

\`\`\`nasm
LDG.E.SYS R4, [R2]                       // L1 加载 data[idx]
FSETP.GT.AND P0, PT, R4.reuse, 0.5, PT   // L2 将 P0 设为 data[idx] > 0.5
FADD R0, R4, 2                           // L3 将 2 + data[idx] 存入 R0
@P0 FMUL R0, R4, 4                       // L4 在部分线程中，将 4 * data[idx] 存入 R0
FMUL R5, R0, R0                          // L5 将 R0 * R0 存入 R5
STG.E.SYS [R2], R5                       // L6 将 R5 存入 data[idx]
\`\`\`

在把数据加载到 \`R4\`（\`L1\`）之后，[warp](/gpu-glossary/device-software/warp) 中的全部 32 个
[线程](/gpu-glossary/device-software/thread)会并发执行 \`FSETP.GT.AND\`
（\`L2\`），每个[线程](/gpu-glossary/device-software/thread)根据 \`R4\` 中的 \`data\` 值
得到自己的 \`P0\` 值。接下来，[编译器](/gpu-glossary/host-software/nvcc)耍了个小聪明：在 \`L3\` 处，_所有_
[线程](/gpu-glossary/device-software/thread)都执行代码块 A 中的代码，把结果写入 \`R0\`。
只有那些 \`P0\` 为真的线程才会接着执行代码块 B 中的代码（\`L4\`），覆盖 \`L3\` 中写入 \`R0\`
的值。在这条指令上，[warp](/gpu-glossary/device-software/warp) 就被称为处于"分歧"状态。
在 \`L5\` 处，所有[线程](/gpu-glossary/device-software/thread)又回到执行同一段代码。
一旦 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)在同一时钟周期内发射
同一条指令，把它们重新对齐，warp 就"收敛"了。

这大概比把分支朴素地编码进
[SASS](/gpu-glossary/device-software/streaming-assembler)更高效——后者会改为给 \`L3\` 和
\`L4\` 两行都加谓词。之所以说"大概"，是因为我们可以信任
[编译器](/gpu-glossary/host-software/nvcc)，也因为从经验法则看，我们是用廉价而充裕的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)计算换取了更昂贵的流控制。
正如 GPU 编程中常见的那样，浪费一点计算（每次执行 \`L4\` 都多一次不必要的 \`FADD\`）
也好过增加复杂度，哪怕只是简单的谓词化！

编译器可能着力避免分歧的一个原因是：在早期（Volta 之前）的 GPU 上，分歧的
[warp](/gpu-glossary/device-software/warp)总是被完全串行化。
虽然 warp 分歧至今仍会降低效率，但具备独立线程调度的现代 GPU 未必会承受
全部的串行化代价。
`,english:`Warp Divergence`,intuition:`同一队线程分成两组走不同路径，某条指令就可能只有部分线程做有效工作。`,mechanism:`教学模型分别激活 A/B 路径的 lane mask，再在共同代码汇合；相同路径内线程仍共享指令发射。`,pitfall:`现代独立线程调度与编译器谓词化会改变实际行为，不能用两条路径简单相加预测所有硬件。`,practice:`把同分支数据分组，比较控制流成本与重排成本，检查实际 SASS。`},{id:`warp-execution-state`,path:`perf/warp-execution-state.md`,title:` warp 执行状态`,group:`perf`,experiment:`scheduling`,related:[`kernel`,`warp`,`thread`,`warp-scheduler`,`streaming-multiprocessor`,`streaming-multiprocessor-architecture`,`compute-capability`,`occupancy`,`cuda-core`,`scoreboard-stall`,`latency-hiding`,`tensor-core`,`active-cycle`,`issue-efficiency`],links:[`https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/`,`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html?highlight=compute%2520capability#compute-capabilities`,`https://arxiv.org/abs/2206.02874`],headings:[],images:[`cycles.svg`],markdown:`---
title: 什么是 warp 执行状态？
---

运行一个[内核](/gpu-glossary/device-software/kernel)的 [warp](/gpu-glossary/device-software/warp)
的状态，可以用若干互不排斥的形容词来描述：有效、停顿、就绪和已选中。

![warp 执行状态用颜色标示。本图灵感来自 GTC 2025 上的 [*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/) 演讲。](themed-image://cycles.svg)

从其[线程](/gpu-glossary/device-software/thread)开始执行，到 [warp](/gpu-glossary/device-software/warp)
中的所有[线程](/gpu-glossary/device-software/thread)都退出
[内核](/gpu-glossary/device-software/kernel)为止，一个 [warp](/gpu-glossary/device-software/warp)
都被认为是_有效_的。有效的 [warp](/gpu-glossary/device-software/warp)构成一个池，
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)每个周期都从中挑选
指令发射的候选者（即被放入某个发射槽位）。

每个[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上有效的
[warp](/gpu-glossary/device-software/warp)最大数量随[架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)而异，
并在 [NVIDIA 的文档](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html?highlight=compute%2520capability#compute-capabilities)中
按[计算能力](/gpu-glossary/device-software/compute-capability)列出。例如，在一块
[计算能力](/gpu-glossary/device-software/compute-capability)为 9.0 的 H100 SXM GPU 上，
每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)最多可以有 64 个有效的
[warp](/gpu-glossary/device-software/warp)（2048 个线程）。注意，有效的
[warp](/gpu-glossary/device-software/warp)不一定正在执行指令。在上图的每个"槽位+周期"
组合中，除了一个之外都有有效的 [warp](/gpu-glossary/device-software/warp)——这是很高的
[占用率](/gpu-glossary/perf/occupancy)。

_就绪_的 [warp](/gpu-glossary/device-software/warp)是指已经准备好发射下一条指令的有效
[warp](/gpu-glossary/device-software/warp)。一个 [warp](/gpu-glossary/device-software/warp)
要处于就绪状态，必须满足以下条件：

- 下一条指令已被取回，
- 所需的执行单元可用，
- 所有指令依赖都已解决，以及
- 没有同步屏障阻挡执行。

就绪的 [warp](/gpu-glossary/device-software/warp)是
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)即时挑选进行指令发射的候选者。
在上图中，除第 n + 2 个周期外，每个周期都有就绪的
[warp](/gpu-glossary/device-software/warp)。如果许多周期里都没有就绪的
[warp](/gpu-glossary/device-software/warp)，性能就会变差，尤其是在你主要使用
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)这类延迟较低的算术单元时。

_停顿_的 [warp](/gpu-glossary/device-software/warp)是指由于依赖未解决或资源冲突而无法
发射下一条指令的有效 [warp](/gpu-glossary/device-software/warp)。[warp](/gpu-glossary/device-software/warp)
停顿的原因多种多样，包括：

- 执行依赖，即必须等待先前算术指令的结果，
- 内存依赖，即必须等待先前内存操作的结果，
- 流水线冲突，即执行资源当前被占用。

当 warp 因不离开 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 的变延迟指令而
停顿时，我们说它停顿在"短记分板"上；当 warp 因会离开 SM 的变延迟指令而停顿时，
我们说它停顿在"长记分板"上。这两类停顿统称为
[记分板停顿](/gpu-glossary/perf/scoreboard-stall)。

在上图的每个周期中，停顿的 [warp](/gpu-glossary/device-software/warp) 会出现在多个槽位上。
停顿的 [warp](/gpu-glossary/device-software/warp) 本身并非坏事——大量同时停顿的
[warp](/gpu-glossary/device-software/warp)可能是
[隐藏延迟](/gpu-glossary/perf/latency-hiding)所必需的，比如为内存加载或
\`HMMA\` 这类 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)指令
[可能运行数十个周期](https://arxiv.org/abs/2206.02874)。

_已选中_的 [warp](/gpu-glossary/device-software/warp)是指由
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)挑选出来、在当前周期接收一条指令的
就绪 [warp](/gpu-glossary/device-software/warp)。每个周期，
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)都会查看自己那池就绪的
[warp](/gpu-glossary/device-software/warp)，若其中有的话就选出一个，并向它发射一条指令。
只要某个周期存在就绪的 [warp](/gpu-glossary/device-software/warp)，该周期就有一个已选中的
[warp](/gpu-glossary/device-software/warp)。一个 [warp](/gpu-glossary/device-software/warp)
被选中并发射指令的[有效周期](/gpu-glossary/perf/active-cycle)所占比例，就是
[发射效率](/gpu-glossary/perf/issue-efficiency)。
`,english:`Warp Execution State`,intuition:`任务已登记、材料已齐、被派工和已经做完，是不同的状态。`,mechanism:`活跃驻留 warp 中，依赖和资源满足者 eligible；调度器选中者 issued；未就绪者 stalled。`,pitfall:`active、eligible 和 selected 不是彼此等价；等待的 warp 仍占用驻留资源。`,practice:`用调度时间线同时观察活跃数、就绪数、发射与空闲周期。`},{id:`readme`,path:`readme.md`,title:`README`,group:`about`,experiment:`architecture`,related:[`streaming-multiprocessor-architecture`,`compute-capability`,`host-software`,`warp-scheduler`,`cuda-c`,`thread`],links:[`https://docs.nvidia.com/cuda/pdf/PTX_Writers_Guide_To_Interoperability.pdf`,`https://discord.gg/gpumode`,`https://www.amazon.com/Professional-CUDA-Programming-John-Cheng/dp/1118739329`,`https://github.com/modal-labs/gpu-glossary`],headings:[],images:[],markdown:`---
title: README
---

<pre class="text-xs md:text-base font-mono whitespace-pre">
 ██████╗ ██████╗ ██╗   ██╗
██╔════╝ ██╔══██╗██║   ██║
██║  ███╗██████╔╝██║   ██║
██║   ██║██╔═══╝ ██║   ██║
╚██████╔╝██║     ╚██████╔╝
 ╚═════╝ ╚═╝      ╚═════╝
 ██████╗ ██╗      ██████╗ ███████╗███████╗ █████╗ ██████╗ ██╗   ██╗
██╔════╝ ██║     ██╔═══██╗██╔════╝██╔════╝██╔══██╗██╔══██╗╚██╗ ██╔╝
██║  ███╗██║     ██║   ██║███████╗███████╗███████║██████╔╝ ╚████╔╝
██║   ██║██║     ██║   ██║╚════██║╚════██║██╔══██║██╔══██╗  ╚██╔╝
╚██████╔╝███████╗╚██████╔╝███████║███████║██║  ██║██║  ██║   ██║
 ╚═════╝ ╚══════╝ ╚═════╝ ╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝
 </pre>

我们编写这份词条库，是为了解决我们在 [Modal](/) 从事 GPU
相关工作时遇到的一个问题：文档支离破碎，难以把栈中不同层级的概念
串联起来，比如[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)、
[计算能力](/gpu-glossary/device-software/compute-capability)和
[nvcc 编译器标志](/gpu-glossary/host-software)。

所以我们查阅了 [NVIDIA 的 PDF 文档](https://docs.nvidia.com/cuda/pdf/PTX_Writers_Guide_To_Interoperability.pdf)，
混迹于[优秀的 Discord 社区](https://discord.gg/gpumode)，甚至买来了
[纸质教科书](https://www.amazon.com/Professional-CUDA-Programming-John-Cheng/dp/1118739329)，
只为编出一份把整个技术栈囊括一处的词条库。

与 PDF、Discord 或书籍不同，这份词条库是一份_超文本文档_——
所有页面都相互链接，因此你可以一路读下去，去了解
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)，
从而更好地理解你在
[CUDA 编程模型](/gpu-glossary/host-software/cuda-c)一文中遇到的
[线程](/gpu-glossary/device-software/thread)。

你也可以线性地阅读。要在页面之间跳转，可以使用方向键、每页底部的
箭头，或者目录（桌面端在侧边栏，移动端在汉堡菜单里）。

词条库的源码在
[GitHub](https://github.com/modal-labs/gpu-glossary) 上公开。
`,english:`GPU Glossary`,intuition:`先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。`,mechanism:`左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。`,pitfall:`教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。`,practice:`从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。`}]},l=c.documents,u=c.groups,d=Object.fromEntries(l.map(e=>[e.id,e])),f={warp:[`thread`,`thread-block`],"warp-scheduler":[`warp`,`streaming-multiprocessor`],"latency-hiding":[`warp-scheduler`,`warp-execution-state`],occupancy:[`thread-block`,`register-file`,`shared-memory`],"register-pressure":[`register-file`,`occupancy`],"roofline-model":[`arithmetic-intensity`,`memory-bandwidth`,`arithmetic-bandwidth`],"memory-coalescing":[`warp`,`global-memory`],"bank-conflict":[`warp`,`shared-memory`],"tensor-core":[`core`,`kernel`],"tensor-memory":[`tensor-core`,`shared-memory`],"tensor-memory-accelerator":[`global-memory`,`shared-memory`],"warp-divergence":[`warp`,`thread`],nvcc:[`cuda-c`,`parallel-thread-execution`],"cuda-graph":[`kernel`,`overhead`],"cute-dsl":[`cute`,`kernel`],cute:[`thread-hierarchy`,`memory-hierarchy`],cutlass:[`tensor-core`,`cute`],"compute-bound":[`roofline-model`],"memory-bound":[`roofline-model`],"scoreboard-stall":[`registers`,`warp-execution-state`]},p=[[`device-hardware`,`graphics-processing-cluster`,`包含`,`GPU 的组织层级包含 GPC`],[`graphics-processing-cluster`,`texture-processing-cluster`,`包含`,`GPC 组织多个 TPC`],[`texture-processing-cluster`,`streaming-multiprocessor`,`包含`,`本文语境中的 TPC 组织相邻的一对 SM`],[`streaming-multiprocessor`,`warp-scheduler`,`包含`,`SM 内有 warp 调度单元`],[`streaming-multiprocessor`,`register-file`,`包含`,`SM 的物理寄存器堆保存线程状态`],[`streaming-multiprocessor`,`tensor-core`,`包含`,`支持 Tensor Core 的 SM 内包含矩阵执行管线`],[`streaming-multiprocessor`,`cuda-core`,`包含`,`CUDA Core 属于 SM 内执行单元`],[`kernel`,`thread-block-grid`,`启动`,`一次 kernel launch 定义一个 grid`],[`thread-block-grid`,`thread-block`,`包含`,`Grid 由可独立调度的 blocks 组成`],[`thread-block`,`warp`,`组成`,`Block 线程按线性编号划分为 warps`],[`warp`,`thread`,`组成`,`本文讨论的 NVIDIA warp 大小为 32 个逻辑线程`],[`warp-scheduler`,`warp`,`调度`,`调度器从 eligible warps 中选择并发射指令`],[`thread-block`,`streaming-multiprocessor`,`映射`,`一个 block 的线程驻留在同一个 SM 上，不是永久绑定`],[`shared-memory`,`thread-block`,`作用域`,`Shared memory 提供块内协作存储`],[`register-pressure`,`occupancy`,`性能影响`,`寄存器需求可能减少可驻留块数，降低理论 occupancy`],[`occupancy`,`latency-hiding`,`性能影响`,`更多并发可能增加可用工作，但不保证更高吞吐`],[`nvcc`,`parallel-thread-execution`,`编译`,`设备前端可生成 PTX 中间表示`],[`parallel-thread-execution`,`streaming-assembler`,`编译`,`离线或 JIT 将 PTX 转为目标机器代码，SASS 是其可读表示`],[`cuda-runtime-api`,`cuda-driver-api`,`调用`,`Runtime 使用 Driver 服务，也可直接调用 Driver API`],[`nvidia-smi`,`nvml`,`调用`,`nvidia-smi 使用 NVML 读取或管理设备状态`],[`cupti`,`nsight-systems`,`观测`,`Nsight Systems 使用活动跟踪关联 CPU 和 GPU 时序`],[`memory-coalescing`,`memory-bandwidth`,`优化`,`合并访问提高传输中有用数据的比例`],[`cuda-graph`,`overhead`,`优化`,`重放已实例化图可减少重复主机提交开销`],[`arithmetic-intensity`,`roofline-model`,`建模`,`算术强度决定 kernel 在 roofline 中的横坐标`]].map(([e,t,n,r])=>({from:e,to:t,type:n,description:r})),m=`https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html`,h=`https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html`,g=(e,t,n)=>({title:e,text:t,line:n}),_=(e,t,n,r,i,a=``,o=1)=>({key:e,label:t,min:n,max:r,value:i,unit:a,step:o}),v=[{id:`architecture`,title:`架构探索`,english:`Inside the GPU`,subtitle:`从整个芯片，走进一个 SM`,topic:`streaming-multiprocessor`,assumption:`结构关系示意：只画 2 个 GPC、每组 2 个 TPC、每组 2 个 SM，不代表完整芯片配置。Hopper/Blackwell 标签区分特性；单元间位置与连线不是晶体管级布局。`,parameters:[{..._(`arch`,`架构`,90,100,90),options:[{value:90,label:`Hopper · SM90`},{value:100,label:`Blackwell · SM100`}]}],stages:[g(`GPU：并行工作的整座工厂`,`设备包含计算阵列、缓存及连接设备内存的接口。先分清负责计算的 SM 和存放大数据的 HBM。`,0),g(`GPC：组织更大的协作范围`,`GPC 包含多个 TPC。Hopper 引入的线程块簇可在同一 GPC 范围内协作；图中数量只是示意。`,1),g(`TPC：相邻的 SM`,`本文语境中一个 TPC 包含一对 SM。Blackwell 部分矩阵指令允许 CTA 对协作，旧架构不能据此类推。`,2),g(`SM：状态、调度和执行`,`一个线程块在一个 SM 上驻留。寄存器与共享内存保存状态，warp 调度器选择就绪工作。`,3),g(`执行管线：各有所长`,`CUDA Core 处理标量算术，Tensor Core 处理矩阵乘加，SFU 处理特定数学操作，LSU 处理加载与存储。`,4),g(`存储：把数据放在合适距离`,`寄存器服务线程局部状态；shared memory 服务块内复用；L1 是缓存。TMEM 是 Blackwell 的专门资源，TMA 则是异步搬运器。`,5)],code:[`GPU: compute + cache + memory interfaces`,`  GPC: groups of TPCs`,`    TPC: neighboring SMs`,`      SM: scheduling + state + pipelines`,`        CUDA | Tensor | SFU | LSU`,`        Registers | L1 / Shared | TMA`],source:`https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html`},{id:`kernel`,title:`Kernel 执行`,english:`From launch to result`,subtitle:`一个函数，成百上千份执行实例`,topic:`kernel`,assumption:`一维向量加法、4 个示意 SM，每 SM 每波次只画一个 block；blocks 的具体分配顺序是可复现教学策略，不是 CUDA 的顺序保证。`,parameters:[_(`blocks`,`Grid size`,1,16,8,`blocks`),_(`threads`,`Block size`,32,512,128,`threads`,32),_(`elements`,`向量长度 N`,32,8192,1024,`elements`,32)],stages:[g(`Host 发起启动`,`主机在流中提交 grid 和 block 配置。API 通常异步返回，设备结果尚未完成。`,0),g(`Grid 描述全部工作`,`grid 内所有 blocks 描述整个任务，块编号只决定逻辑索引，不保证实际调度顺序。`,1),g(`Blocks 驻留到 SM`,`整个 block 放在一个 SM，资源不足时其他 blocks 等待后续波次。`,2),g(`形成 Warp 并计算索引`,`线程按线性编号每 32 个组成一个 warp。i = blockIdx.x * blockDim.x + threadIdx.x。`,3),g(`边界检查并读取`,`只有 i < N 的线程参与读写。若 grid 覆盖不足，部分输出完全没有对应线程。`,4),g(`算术执行`,`各活跃线程执行同一条加法，对自己的 a[i] 和 b[i] 计算。`,5),g(`写回与完成`,`结果写入全局内存。主机需要正确的流同步或依赖，才能安全读取最终结果。`,6)],code:[`add<<<grid, block, 0, stream>>>(a,b,c,N);`,`// grid = all thread blocks`,`// each block resides on one SM`,`int i = blockIdx.x * blockDim.x + threadIdx.x;`,`if (i < N) { float x=a[i], y=b[i];`,`  float z = x + y;`,`  c[i] = z; } // synchronize before host use`],source:h},{id:`divergence`,title:`Warp 分歧`,english:`One instruction, different paths`,subtitle:`32 个线程如何通过两个分支`,topic:`warp-divergence`,assumption:`单 warp、两条等长分支的掩码教学模型，每分支 4 条指令。忽略谓词化与独立线程调度的实现细节；有效 lane 比例不是 profiler 的 branch efficiency。`,parameters:[_(`threshold`,`分支阈值`,0,32,16,`lanes`)],stages:[g(`所有线程到达判断`,`输入设为 x[lane] = lane。修改阈值，就会改变哪些 lane 进入 A 或 B。`,0),g(`计算分支掩码`,`A 的条件是 lane < threshold，其余进入 B。统一分支只有一条非空路径。`,1),g(`执行路径 A`,`只激活 A 的 lane；B 的 lane 保留状态，不参与当前指令。`,2),g(`执行路径 B`,`只激活 B 的 lane；A 的 lane 在此路径被屏蔽。阈值为 0 或 32 时不需要执行空路径。`,3),g(`共同代码汇合`,`所有参与线程继续共同代码。对照有效 lane 数与简化指令数，理解吞吐浪费。`,4)],code:[`float x = lane;`,`bool predicate = x < threshold;`,`if (predicate) { /* path A: 4 instructions */ }`,`else           { /* path B: 4 instructions */ }`,`// reconverge at shared continuation`],source:m},{id:`memory`,title:`内存层级`,english:`Follow a memory request`,subtitle:`缓存命中、未命中与显式共享`,topic:`memory-hierarchy`,assumption:`路径示意而非固定线性链。global 读可经 L1/L2；shared 读走片上独立路径。延迟仅用相对层级表示，不伪造周期。`,parameters:[{..._(`route`,`访问场景`,0,4,2),options:[{value:0,label:`Global read · L1 hit`},{value:1,label:`Global read · L2 hit`},{value:2,label:`Global read · HBM`},{value:3,label:`Shared read · on-chip`},{value:4,label:`Global write · writeback`}]}],stages:[g(`发出加载或存储指令`,`线程给出地址和内存空间。不同空间具有不同的可见范围和访问路径。`,0),g(`LSU 接收请求`,`LSU 将操作派送给相应内存路径；寄存器保存指令的源与结果。`,1),g(`确定数据来源`,`global 读根据缓存策略和命中状态由 L1、L2 或 HBM 服务；shared 访问直接使用片上共享存储。`,2),g(`数据传输`,`蓝色表示读取，带 WRITE 标签的路径表示写入。shared 访问不需要绕行 HBM。`,3),g(`结果可用或写入有序完成`,`读依赖满足后消费者可执行。写入的可见性仍遵循 CUDA 内存模型，不能把缓存箭头当作同步保证。`,4)],code:[`// distinguish memory address spaces`,`float x = global[i]; // or: shared[lane]`,`// cache lookup, if applicable`,`// data returned to register / store sent`,`consume(x); // honor synchronization rules`],source:m},{id:`coalescing`,title:`合并访存`,english:`32 threads, how many sectors?`,subtitle:`把线程地址，变成真实的搬运预算`,topic:`memory-coalescing`,assumption:`CC 6.0+ warp 访问的 32B sector 覆盖模型。读操作、32 个 lanes；4/8/16 字节元素，忽略缓存、ECC、重放及最终 DRAM burst 合并。`,parameters:[_(`stride`,`Stride`,1,32,1,`elements`),{..._(`bytes`,`元素大小`,4,16,4,`B`),options:[{value:4,label:`4B · float / int`},{value:8,label:`8B · double / int64`},{value:16,label:`16B · vector`}]},_(`offset`,`首地址偏移`,0,124,0,`B`,4)],stages:[g(`32 个逻辑请求`,`每个线程读取一个元素；线程号不等于地址，地址由 stride、大小和偏移计算。`,0),g(`计算字节地址`,`address[lane] = offset + lane × stride × elementBytes。相邻线程未必访问相邻地址。`,1),g(`映射到 Sector`,`把每个元素覆盖的字节映射到 floor(address/32)，同一 sector 内的请求合并。`,2),g(`统计实际覆盖`,`独立 sector 数乘 32B 得到本模型的传输字节；跨 sector 的元素必须覆盖两侧。`,3),g(`比较有效数据比例`,`有用的独立字节 / sector 字节 = 传输有效率。提高 stride 或改变对齐，观察多搬了多少数据。`,4)],code:[`int lane = threadIdx.x % 32;`,`addr = offset + lane * stride * elementBytes;`,`sector = byteAddress / 32;`,`transactions = unique(coveredSectors).size;`,`efficiency = usefulUniqueBytes / (32*transactions);`],source:m},{id:`banks`,title:`Bank Conflict`,english:`Parallel windows, serialized queues`,subtitle:`从 32 路冲突，到一列 Padding`,topic:`bank-conflict`,assumption:`32 banks、每 bank 4B；单 warp、每 lane 一次标量 32-bit 读取。同地址广播不重复排队；不模拟向量和 64-bit 请求拆分。`,parameters:[_(`stride`,`Word stride`,0,64,32,`words`)],stages:[g(`线程发起共享内存读取`,`每个 lane 访问 data[lane × stride]。stride 为 0 时所有线程访问同一个 word。`,0),g(`计算 Bank 编号`,`bank = wordAddress mod 32。地址相差 32 个 word 就会落在同一个 bank。`,1),g(`合并同地址广播`,`同一个 bank 内完全相同的地址只需一次服务，不应算成 32 路冲突。`,2),g(`不同地址分轮服务`,`同 bank 的不同 word 需要串行服务。最长 bank 队列决定简化服务轮次。`,3),g(`Padding 改变映射`,`对比 stride 32 与 33：增加一列让相邻行的列元素落到不同 bank。`,4)],code:[`float x = tile[lane * stride];`,`int bank = (byteAddress / 4) % 32;`,`// same word: broadcast once`,`// distinct words in one bank: serialize`,`__shared__ float padded[32][33];`],source:m},{id:`scheduling`,title:`Warp 调度`,english:`Hide latency with useful work`,subtitle:`等待并不可怕，没有就绪工作才可怕`,topic:`latency-hiding`,assumption:`一个单发射调度器、轮询选择；每 warp 先 LD，再执行依赖数据的若干 ALU 指令。等待周期为用户参数，非 HBM 实测延迟；真实 SM 有多个调度器和管线。`,parameters:[_(`warps`,`驻留 Warp`,1,12,4,`warps`),_(`latency`,`加载等待`,1,32,12,`cycles`),_(`compute`,`后续 ALU 指令`,1,8,3,`instructions`)],stages:[g(`建立驻留状态`,`所有 warp 的寄存器上下文驻留。调度器只需选择任务，不需要搬运保存/恢复上下文。`,0),g(`发射加载`,`被选中的 warp 发出 LD 后等待数据；该 warp 的后续依赖指令暂不能发射。`,1),g(`选择另一个就绪 Warp`,`若仍有 eligible warp，调度器继续发射其他工作，隐藏一部分等待。`,2),g(`检查空闲周期`,`当所有尚未完成的 warp 都在等待时，调度器只能空闲。增加并发可能填补这些空档。`,3),g(`发射 ALU 指令 / 完成对比`,`加载结果就绪后才能发射依赖它的 ALU 指令。时间线逐周期展示真实模型状态。总等待延迟没有消失，但有用工作占比可以提高。`,4)],code:[`// warp contexts are already resident`,`LD R1, [address]; // dependency becomes pending`,`// issue another eligible warp`,`// idle only when no eligible warp exists`,`ADD R2, R1, 1; // consume loaded value`],source:m},{id:`occupancy`,title:`Occupancy`,english:`Find the limiting resource`,subtitle:`Warp、寄存器与共享内存的资源预算`,topic:`occupancy`,assumption:`预设：Hopper SM90 为 64 warp/SM、32 blocks/SM、65536 个 32-bit 寄存器、228KiB shared/SM、227KiB/block；A100 SM80 对应 164KiB shared/SM、163KiB/block，其余上限相同。自定义配置是虚构资源预算实验，不是实际 GPU 型号。寄存器按每 warp 256 个取整，shared 按 256B 取整。忽略部分 SM 子分区、保留 shared 与 cluster 限制，实际用 CUDA occupancy API 验证。`,parameters:[{..._(`device`,`SM 配置`,0,90,90),options:[{value:90,label:`H100 · Hopper SM90`},{value:80,label:`A100 · Ampere SM80`},{value:0,label:`自定义教学资源`}]},{..._(`smWarps`,`Warp 上限 / SM`,16,64,64,`warps`,16),when:[`device`,0]},{..._(`smBlocks`,`Block 上限 / SM`,4,32,32,`blocks`,4),when:[`device`,0]},{..._(`smRegisters`,`寄存器上限 / SM`,32768,131072,65536,`registers`,16384),when:[`device`,0]},{..._(`smShared`,`Shared 上限 / SM`,16,256,228,`KiB`,4),when:[`device`,0]},_(`threads`,`Threads / Block`,32,1024,256,`threads`,32),_(`registers`,`Registers / Thread`,8,248,32,`registers`,8),_(`shared`,`Shared / Block`,0,228,32,`KiB`,4)],stages:[g(`计算 Warp 需求`,`每块所需 warp 数是 ceil(threads/32)。不足一个 warp 的线程仍占一个 warp 槽位。`,0),g(`预算寄存器`,`每 warp 寄存器需求按分配粒度取整，再乘每块 warp 数；不能只比较原始变量数量。`,1),g(`预算共享内存`,`每个 block 预留其 shared memory，较大的 tile 会挤压可同时驻留的块数。`,2),g(`取最紧约束`,`分别计算 warp、block、register 和 shared 允许的块数，取最小值。任一资源容不下时不能驻留。`,3),g(`理论占用率`,`activeWarps / maxWarps 得到理论估算；更高不保证更快，仍需足够的数据复用和实际吞吐。`,4)],code:[`warpsPerBlock = ceil(threads / 32);`,`registersPerBlock = roundedRegisters * warpsPerBlock;`,`sharedPerBlock = roundUp(sharedBytes, 256);`,`blocks = min(warpLimit, blockLimit, regLimit, smemLimit);`,`occupancy = blocks * warpsPerBlock / maxWarpsPerSM;`],source:`https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html`},{id:`roofline`,title:`Roofline`,english:`Two ceilings, one bottleneck`,subtitle:`每个字节做多少计算，决定你撞上哪面屋顶`,topic:`roofline-model`,assumption:`用户可调的理想吞吐模型，默认参数为教学数值，非某 GPU 标称规格。FLOPs 单位 GFLOP、流量 GB，峰值 TFLOP/s、带宽 TB/s（十进制）。忽略启动、依赖和同步开销；实测点可选。`,parameters:[_(`peak`,`计算峰值`,10,2e3,1e3,`TFLOP/s`,10),_(`bandwidth`,`内存带宽`,.5,10,3,`TB/s`,.5),_(`flops`,`运算量`,1,4096,256,`GFLOP`),_(`traffic`,`内存流量`,1,128,4,`GB`),_(`measured`,`可选实测性能`,0,2e3,0,`TFLOP/s`,10)],stages:[g(`分别计算时间下界`,`计算至少需 F/P，搬运至少需 Q/B；如果可重叠，理想时间仍至少是两者最大值。`,0),g(`得到算术强度`,`I=F/Q，表示每个搬运字节支撑多少 FLOPs。当前用相同十进制前缀，因此 GFLOP/GB 数值直接得到 FLOP/B。`,1),g(`构建两个屋顶`,`水平线是 P，带宽约束是 B×I。双对数坐标中后者仍是斜直线。`,2),g(`定位脊点`,`I*=P/B。左侧理想上限由带宽决定，右侧由计算决定。`,3),g(`放置当前 Kernel`,`上界 min(P,B×I) 不保证可达。若输入实测值高于屋顶，要先核实精度、流量口径及单位。`,4)],code:[`t >= max(FLOPs / Peak, Bytes / Bandwidth);`,`I = FLOPs / Bytes;`,`P_bound = min(Peak, Bandwidth * I);`,`ridge = Peak / Bandwidth;`,`// compare a measurement using the same units`],source:m},{id:`tensor`,title:`矩阵乘加`,english:`A tile of work, shared`,subtitle:`选中一个输出元素，追踪它的每一项累加`,topic:`tensor-core`,assumption:`4×4 矩阵的逻辑乘加示意，按 k tile 分组，演示数据复用；不是具体 MMA 指令形状或 Tensor Core 内部电路。初始累加器为 0，每项乘加计 2 FLOPs。`,parameters:[_(`tile`,`K tile 宽度`,1,4,2,`elements`),_(`row`,`输出行`,0,3,1),_(`col`,`输出列`,0,3,2)],stages:[g(`定义输入与输出`,`A 的一行与 B 的一列共同决定 C 的一个元素。点击输出格子可选择要追踪的坐标。`,0),g(`准备数据 Tile`,`分块把一批输入搬到近处；块内其他输出也可以复用这些输入。`,1),g(`k=0：第一项乘加`,`C[row,col] 从 0 开始，加上 A[row,0]×B[0,col]。一次乘加按两次 FLOPs 计算。`,2),g(`k=1：继续累加`,`不把部分和反复写回 HBM，而是保留在累加器中继续计算。`,3),g(`k=2：下一组输入`,`当前输出的部分和继续保留。实际硬件与库使用特定矩阵片段、精度和同步约束。`,4),g(`k=3：完成点积`,`四个 k 项累加后得到选中输出的最终值。真实矩阵指令会协作处理多个输出。`,5),g(`写回最终结果`,`逻辑 SIMT 路径用标量循环表达，Tensor Core 路径用矩阵指令表达；两者数学目标相同，但指令组织不同。`,6)],code:[`C = zeros((4,4));`,`// stage / reuse a tile of A and B`,`C[r,c] += A[r,0] * B[0,c];`,`C[r,c] += A[r,1] * B[1,c];`,`C[r,c] += A[r,2] * B[2,c];`,`C[r,c] += A[r,3] * B[3,c];`,`// matrix instruction: D = A @ B + C`],source:`https://docs.nvidia.com/cuda/parallel-thread-execution/`},{id:`compilation`,title:`CUDA 编译`,english:`Source, virtual ISA, machine code`,subtitle:`区分离线编译与运行时 JIT`,topic:`nvcc`,assumption:`展示常见 nvcc/驱动路径。实际选项可生成不同 fatbin 组合；驱动有合适 cubin 时可直接加载，否则可在兼容条件满足时从 PTX JIT。`,parameters:[{..._(`jit`,`执行路径`,0,1,0),options:[{value:0,label:`离线 ptxas · cubin`},{value:1,label:`运行时 PTX JIT`}]}],stages:[g(`一份源码，两种执行位置`,`nvcc 驱动工具链拆分主机与设备代码。主机编译器处理 CPU 部分。`,0),g(`生成 PTX`,`设备前端生成虚拟指令集表示。PTX 声明所需目标能力，尚不是目标 GPU 的最终机器码。`,1),g(`离线或运行时编译`,`离线路径由 ptxas 生成 cubin；PTX 后备路径由驱动在加载时 JIT。NVRTC 是另一种生成 PTX 的前端。`,2),g(`Fat Binary 与加载`,`程序可包含多个 cubin 和 PTX，驱动按设备与兼容条件选择可用代码对象。`,3),g(`执行实际机器指令`,`SASS 是机器指令的人类可读表示。用 cuobjdump/nvdisasm 核实最终指令及资源。`,4)],code:[`nvcc kernel.cu -gencode arch=compute_90,code=sm_90`,`// PTX: fma.rn.f32 %f1, %f2, %f3, %f4;`,`// ptxas offline OR driver JIT -> cubin`,`// fatbin: target cubins + optional PTX fallback`,`// SASS example: FFMA R0, R1, R2, R3;`],source:`https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html`},{id:`graphs`,title:`CUDA Graphs`,english:`Submit once, replay the work`,subtitle:`在同一时间轴上比较 CPU 提交与 GPU 执行`,topic:`cuda-graph`,assumption:`单流、串行依赖 kernels；主机提交和 GPU 执行可以重叠。每 kernel 固定时长；graph replay 只算一次提交，不含首次捕获、实例化或节点内额外开销，非性能承诺。`,parameters:[_(`kernels`,`Kernel 数量`,2,12,6),_(`launch`,`CPU 提交耗时`,1,20,8,`μs`),_(`compute`,`每 Kernel 执行`,1,30,3,`μs`)],stages:[g(`描述相同的依赖工作`,`两种方式运行完全相同的 kernels，保持同一流中的顺序。改进目标是提交间隙，而非改变算术。`,0),g(`传统逐次提交`,`CPU 为每个 kernel 花费 launch 时间，GPU 收到后开始执行；两者可重叠。`,1),g(`一次捕获并实例化`,`建立图节点和依赖，然后实例化可重放图。首次创建成本在此比较中明确排除。`,2),g(`一次 Graph 提交`,`CPU 只提交整个 executable graph 一次，GPU 随依赖推进后续工作。`,3),g(`对比关键路径`,`若 kernel 很长，传统提交可能完全被计算掩盖；若很短，Graphs 更可能减少 GPU 空档。`,4)],code:[`// kernels have the same serial dependencies`,`for (...) kernel<<<grid,block,0,stream>>>();`,`cudaStreamBeginCapture(stream); /* capture + instantiate */`,`cudaGraphLaunch(graphExec, stream);`,`// time the critical path, accounting for CPU/GPU overlap`],source:h},{id:`host`,title:`软件栈`,english:`The host-to-device journey`,subtitle:`应用、运行时、驱动与分析工具`,topic:`cuda-software-platform`,assumption:`常见应用调用链的教学视图，并非每个框架都逐层经过 Runtime；Driver API 可直接使用。管理和 profiling 为旁路，不是每条算术指令的必经路径。`,parameters:[],stages:[g(`应用描述计算`,`PyTorch 或 CUDA C++ 应用选择操作，库可能选出匹配形状、布局和精度的 kernel。`,0),g(`库与编程工具`,`cuBLAS/cuDNN 提供现成运算；CUTLASS/CuTe 帮助构建 kernel。它们职责不同。`,1),g(`Runtime API`,`libcudart 提供更高层分配、流与启动服务，也可以绕过它直接使用 Driver API。`,2),g(`Driver API`,`libcuda 提供上下文、模块加载和显式启动能力，协同内核驱动与设备交互。`,3),g(`GPU 执行与旁路观测`,`设备执行已加载的机器代码；CUPTI 支持时序关联，NVML 则监控功率、温度等设备状态。`,4)],code:[`application: PyTorch / CUDA C++`,`libraries: cuBLAS / cuDNN / CUTLASS`,`runtime: libcudart · cudaMalloc / kernel launch`,`driver: libcuda · cuMemAlloc / cuLaunchKernel`,`device execution | CUPTI tracing | NVML monitoring`],source:h}],y=Object.fromEntries(v.map(e=>[e.id,e])),b=e=>Object.fromEntries(e.parameters.map(e=>[e.key,e.value])),ee=[{id:`gemm-gemv`,title:`GEMM 与 GEMV`,english:`Reuse weights across tokens`,experiment:`roofline`,intuition:`矩阵向量乘法常为每个权重只做少量工作；矩阵矩阵乘法让同一权重服务多个 token，提高每字节的数据复用。`,mechanism:`对 Y=XW，若 X 为 M×K，W 为 K×N，逻辑运算量约 2MKN FLOPs。忽略缓存与写回细节，输入输出流量下界约 s(MK+KN+MN) 字节；M 增大通常提高权重复用。实际流量依分块和缓存而异。`,pitfall:`小矩阵、精度、布局、并行通信和启动开销都可能改变实际瓶颈，不能只按 batch 大小下结论。`,practice:`在 Roofline 中增加 FLOPs 并比较对应流量增长，再用 cuBLAS 与实际 profiler 核实。`,formula:`I \\approx \\frac{2MKN}{s(MK+KN+MN)}`,source:`https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html`,local:`roofline-to-vllm.html`},{id:`fusion`,title:`GPU 算子融合`,english:`Keep intermediates near compute`,experiment:`memory`,intuition:`两个相邻操作若反复把中间结果送回远处仓库，就浪费搬运；合并后可以在近处继续加工。`,mechanism:`融合可减少中间结果的 HBM 写回和重新读取，也可能减少启动次数。中间值可以保留在寄存器或 shared memory，具体取决于实现。`,pitfall:`更大的融合 kernel 可能增加寄存器压力、降低并发，或限制库中原有高效算法的选择。`,practice:`同时比较端到端时间、内存流量与寄存器/共享内存需求。`,source:`https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/developer/overview.html`,local:`flashattention-1-2.html`},{id:`flashattention`,title:`FlashAttention`,english:`Exact attention with less HBM traffic`,experiment:`tensor`,intuition:`不把整个注意力分数矩阵写进显存，而是分块计算并在线更新归一化状态，减少远程搬运。`,mechanism:`算法把 Q、K、V 分块，维护每行的最大值、归一化和及输出累加器，用在线 softmax 保持数学语义；更近期实现还使用异步搬运和矩阵流水线。`,pitfall:`它不意味着注意力的所有计算复杂度都变为线性，也不是简单的低精度近似注意力。`,practice:`将 attention 分数写回流量与 tile 复用联系起来，并检查不同序列长度下的资源限制。`,source:`https://arxiv.org/abs/2205.14135`,local:`flashattention-1-2.html`},{id:`kv-cache`,title:`KV Cache 与 PagedAttention`,english:`Reuse history, manage fragmented memory`,experiment:`memory`,intuition:`生成下一个 token 时不必重新计算全部历史 K/V，但这些缓存要占显存、被读取，还需要管理变长请求的碎片。`,mechanism:`KV Cache 保存各层历史键和值。逻辑容量约 2×层数×token数×KV头数×头维度×元素字节数。PagedAttention 用逻辑到物理块映射管理非连续存储，改善分配与共享。`,pitfall:`分页改善管理和碎片，不自动减少所有注意力计算与历史读取；还需区分 MHA、GQA 和 MQA 的 KV 头数。`,practice:`先算每 token KV 字节，再乘总活跃 token 数，结合批处理分析读取带宽。`,formula:`Q_{KV}=2LTH_{KV}ds`,source:`https://arxiv.org/abs/2309.06180`,local:`radix-and-semantic-caching.html`},{id:`prefill-decode`,title:`Prefill 与 Decode`,english:`Different reuse, different constraints`,experiment:`roofline`,intuition:`Prefill 一次处理许多已知 token；Decode 常每个请求只新增一个 token，两阶段对权重的复用机会不同。`,mechanism:`较大的 prefill 常形成高强度 GEMM；低 batch decode 常接近 GEMV，同时需要读取增长的 KV。实际阶段瓶颈随 batch、上下文、模型和精度改变。`,pitfall:`Prefill 必定计算受限、Decode 必定带宽受限都过于绝对；长上下文 attention 与启动开销可能改变结论。`,practice:`分别测量首 token 时间、token 间延迟和吞吐，不用一个平均利用率代替阶段分析。`,source:`https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html`,local:`production-inference-systems.html`},{id:`batching`,title:`Continuous Batching 与 vLLM`,english:`Schedule work at iteration boundaries`,experiment:`kernel`,intuition:`一批请求中有人提前完成时，立即把空位交给新请求，比等待整批结束更能利用设备。`,mechanism:`服务引擎在迭代边界维护活跃请求、token 预算和 KV 资源，调度 prefill 与 decode 工作；Paged KV 管理为可变请求集合提供存储支持。`,pitfall:`批越大并不总越好：排队、KV 容量与长 prefill 对 decode 延迟的干扰需要一起管理。`,practice:`同时观察请求吞吐、排队时间和 TPOT，并检查每迭代 token budget。`,source:`https://docs.vllm.ai/en/latest/design/arch_overview.html`,local:`million-request-llm-system-design.html`},{id:`tensor-parallel`,title:`Tensor Parallelism`,english:`Split operations, pay for communication`,experiment:`roofline`,intuition:`一个矩阵或模型层可以分给多块 GPU 一起计算，但分开的结果往往需要交换和归约。`,mechanism:`常见张量并行按行或列切分线性层，需要 all-reduce、all-gather 或 reduce-scatter 等通信。通信量、拓扑和可重叠程度决定扩展效率。`,pitfall:`GPU 数量加倍不保证延迟减半；小 batch 时通信和启动开销可能占主导。`,practice:`对比单卡计算下界与互联通信下界，再查看实际 collective 时间线。`,source:`https://arxiv.org/abs/1909.08053`,local:`production-inference-systems.html`},{id:`pipeline-parallel`,title:`Pipeline Parallelism`,english:`Stages, microbatches and bubbles`,experiment:`graphs`,intuition:`把模型不同层放到不同设备上，就像流水线的不同工位；没有足够在途工作时，工位会空闲。`,mechanism:`微批次或多个请求交错经过各 stage，跨 stage 搬运激活。阶段耗时不均衡和不足的并发产生 bubble。`,pitfall:`流水线并行不自动降低单个请求穿过全部层的计算时间，调度目标与训练/推理场景有关。`,practice:`为各 stage 标出计算和通信时间，再用时间线查找空隙与慢工位。`,source:`https://arxiv.org/abs/1811.06965`,local:`production-inference-systems.html`},{id:`quantization`,title:`FP16 · BF16 · FP8 · INT8`,english:`Precision, traffic and supported instructions`,experiment:`tensor`,intuition:`用更少字节表示权重能减少存储与搬运，但范围、精度和硬件支持决定结果是否值得。`,mechanism:`FP16 与 BF16 同为 16-bit，但指数和尾数分配不同；FP8 有不同格式。INT8 常用缩放因子表示实数。矩阵输入和累加精度可以不同。`,pitfall:`位数减半不保证速度翻倍；反量化成本、异常值、缩放粒度、形状和目标架构都会影响收益。`,practice:`同时测量数值误差、任务质量、实际内存流量和匹配指令路径。`,source:`https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html`,local:`quantization-visual-walkthrough/index.html`},{id:`triton`,title:`Triton Kernel`,english:`Describe tiles, compile GPU work`,experiment:`coalescing`,intuition:`用一个程序实例处理一块张量，可以把线程映射的一部分工作交给编译器。`,mechanism:`Triton 的 block program 用索引向量表达 load、计算和 store，mask 保护边界；编译器决定更底层的线程和指令组织。`,pitfall:`高层代码仍需考虑布局、连续性、tile 大小与资源限制；Python 前端并不在设备上逐行解释执行。`,practice:`从向量加法教程开始，检查相邻索引的地址关系以及尾部 mask。`,source:`https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html`,local:`roofline-to-vllm.html`},{id:`profiling`,title:`GPU Profiling 与瓶颈分析`,english:`Measure the critical path`,experiment:`scheduling`,intuition:`先找到真正花时间的位置，再决定优化计算、访存或主机提交，避免优化并不限制速度的一环。`,mechanism:`Nsight Systems 看系统关键路径与 CPU/GPU 关联；Nsight Compute 深入 kernel 的访存、调度与执行管线。容量分析与带宽分析要分别做。`,pitfall:`GPU-Util、SM utilization、occupancy 和 pipe utilization 不是同一指标，采集本身也可能改变时序。`,practice:`建立可复现输入与预热，先做基线，再一次改变一个因素并重复测量。`,source:`https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html`,local:`roofline-to-vllm.html`}];function x(){return{async:!1,breaks:!1,extensions:null,gfm:!0,hooks:null,pedantic:!1,renderer:null,silent:!1,tokenizer:null,walkTokens:null}}var S=x();function C(e){S=e}var w={exec:()=>null};function T(e){let t=[];return n=>{let r=Math.max(0,Math.min(3,n-1)),i=t[r];return i||(i=e(r),t[r]=i),i}}function E(e,t=``){let n=typeof e==`string`?e:e.source,r={replace:(e,t)=>{let i=typeof t==`string`?t:t.source;return i=i.replace(O.caret,`$1`),n=n.replace(e,i),r},getRegex:()=>new RegExp(n,t)};return r}var te=((e=``)=>{try{return!!RegExp(`(?<=1)(?<!1)`+e)}catch{return!1}})(),D=`^ *([^\\n ].*)\\n {0,3}((?:\\| *)?:?-+:? *(?:\\| *:?-+:? *)*(?:\\| *)?)`,O={codeRemoveIndent:/^(?: {0,3}\t| {1,4})/gm,listInterruptsParagraph:/^ {0,3}(?:[*+-]|1[.)])[ \t]+[^ \t\n]/,outputLinkReplace:/\\([\[\]])/g,indentCodeCompensation:/^(\s+)(?:```)/,beginningSpace:/^\s+/,endingHash:/#$/,startingSpaceChar:/^ /,endingSpaceChar:/ $/,endingSpaceTabChar:/[ \t]$/,nonSpaceChar:/[^ ]/,newLineCharGlobal:/\n/g,tabCharGlobal:/\t/g,leadingSpaceTab:/^[ \t]+/,multipleSpaceGlobal:/\s+/g,blankLine:/^[ \t]*$/,doubleBlankLine:/\n[ \t]*\n[ \t]*$/,textIndentedContinuation:/^(?:\n(?: {4}| {0,3}\t)[ \t]*[^ \t\n][^\n]*)+/,blockquoteStart:/^ {0,3}>/,blockquoteSetextReplace:/\n {0,3}((?:=+|-+)[ \t]*)(?=\n|$)/g,blockquoteSetextReplace2:/^ {0,3}>[ \t]?/gm,blockquoteMarkerWhitespace:/^( {0,3}>)(\t[ \t]*)/gm,blockquoteFenceOpen:/^ {0,3}(`{3,}(?=[^`]*$)|~{3,})/,blockquoteFenceClose:/^ {0,3}(`{3,}|~{3,})[ \t]*$/,blockquoteListItemStart:/^ {0,3}(?:[*+-]|\d{1,9}[.)])(?:[ \t]|$)/,nestedBlockMarker:/^ {0,3}(?:(?:[*+-]|\d{1,9}[.)])(?: |$)|> ?)/,listReplaceNesting:/^ {1,4}(?=( {4})*[^ ])/g,listIsTask:/^\[[ xX]\][ \t]+\S/,listReplaceTask:/^\[[ xX]\][ \t]+/,listTaskCheckbox:/\[[ xX]\]/,anyLine:/\n.*\n/,hrefBrackets:/^<(.*)>$/,tableHeader:RegExp(D+`(?:\\n|$)`),tableDelimiter:/[:|]/,tableAlignChars:/^\||\| *$/g,tableRowBlankLine:/\n[ \t]*$/,tableAlignRight:/^ *-+: *$/,tableAlignCenter:/^ *:-+: *$/,tableAlignLeft:/^ *:-+ *$/,startATag:/^<a /i,endATag:/^<\/a>/i,startPreScriptTag:/^<(pre|code|kbd|script)(\s|>)/i,endPreScriptTag:/^<\/(pre|code|kbd|script)(\s|>)/i,startAngleBracket:/^</,endAngleBracket:/>$/,pedanticHrefTitle:/^([^'"]*[^\s])\s+(['"])(.*)\2/,unicodeAlphaNumeric:/[\p{L}\p{N}]/u,numericCharacterReference:/&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));/,numericCharacterReferenceOrAmpersand:/&#(?:(\d{1,7})|[Xx]([A-Fa-f0-9]{1,6}));|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/g,escapeTest:/[&<>"']/,escapeReplace:/[&<>"']/g,escapeTestNoEncode:/[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/,escapeReplaceNoEncode:/[<>"']|&(?!(#\d{1,7}|#[Xx][a-fA-F0-9]{1,6}|\w+);)/g,caret:/(^|[^\[])\^/g,percentDecode:/%25/g,findPipe:/\|/g,splitPipe:/ \|/,slashPipe:/\\\|/g,carriageReturn:/\r\n|\r/g,spaceLine:/^ +$/gm,notSpaceStart:/^\S*/,endingNewline:/\n$/,listItemRegex:e=>RegExp(`^( {0,3}${e})((?:[	 ][^\\n]*)?(?:\\n|$))`),nextBulletRegex:T(e=>RegExp(`^ {0,${e}}(?:[*+-]|\\d{1,9}[.)])((?:[ 	][^\\n]*)?(?:\\n|$))`)),hrRegex:T(e=>RegExp(`^ {0,${e}}((?:-[ 	]*){3,}|(?:_[ 	]*){3,}|(?:\\*[ 	]*){3,})(?:\\n+|$)`)),fencesBeginRegex:T(e=>RegExp(`^ {0,${e}}(?:\`\`\`|~~~)`)),headingBeginRegex:T(e=>RegExp(`^ {0,${e}}#{1,6}(?:\\s|$)`)),pedanticHeadingBeginRegex:T(e=>RegExp(`^ {0,${e}}#`)),htmlBeginRegex:T(e=>RegExp(`^ {0,${e}}(?:</?(?:${oe})(?:[ \\t]+|$|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`,`i`)),blockquoteBeginRegex:T(e=>RegExp(`^ {0,${e}}>`)),nestedContainerMarkers:/^(?: {0,3}(?:(?:[*+-]|\d{1,9}[.)])[ \t]+|>[ \t]?))+/},ne=/^(?:[ \t]*(?:\n|$))+/,k=/^((?: {4}| {0,3}\t)[^\n]+(?:\n(?:[ \t]*(?:\n|$))*)?)+/,re=/^ {0,3}(`{3,}(?=[^`\n]*(?:\n|$))|~{3,})([^\n]*)(?:\n|$)(?:|([\s\S]*?)(?:\n|$))(?: {0,3}(?:(?=`)\1`*|(?=~)\1~*)[ \t]*(?=\n|$)|$)/,A=/^ {0,3}((?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/,ie=/^ {0,3}(#{1,6})(?=\s|$)(.*)(?:\n+|$)/,ae=/ {0,3}(?:[*+-]|\d{1,9}[.)])/,oe=`address|article|aside|base|basefont|blockquote|body|caption|center|col|colgroup|dd|details|dialog|dir|div|dl|dt|fieldset|figcaption|figure|footer|form|frame|frameset|h[1-6]|head|header|hr|html|iframe|legend|li|link|main|menu|menuitem|meta|nav|noframes|ol|optgroup|option|p|param|search|section|summary|table|tbody|td|tfoot|th|thead|title|tr|track|ul`,se=E(` {0,3}(?:</?(?:tag)(?:[ \\t]+|\\n|/?>)|<(?:(?:script|pre|style|textarea)(?:[\\s>]|$)|!--)|<\\?|<![A-Za-z]|<!\\[CDATA\\[)`).replace(`tag`,oe).getRegex(),ce=/^(?!bull |blockCode|fences|blockquote|heading|html|table)((?:.|\n(?!\s*?\n|bull |fences|blockquote|heading|hr|html|table))+?)\n {0,3}(=+|-+)[ \t]*(?:\n+|$)/,le=E(ce).replace(/bull/g,ae).replace(/blockCode/g,/(?: {4}| {0,3}\t)/).replace(/fences/g,/ {0,3}(?:`{3,}|~{3,})/).replace(/blockquote/g,/ {0,3}>/).replace(/heading/g,/ {0,3}#{1,6}(?:\s|$)/).replace(/hr/g,/ {0,3}(?:(?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/).replace(/\|table/g,``).replace(/html/g,se).getRegex(),ue=E(ce).replace(/bull/g,ae).replace(/blockCode/g,/(?: {4}| {0,3}\t)/).replace(/fences/g,/ {0,3}(?:`{3,}|~{3,})/).replace(/blockquote/g,/ {0,3}>/).replace(/heading/g,/ {0,3}#{1,6}(?:\s|$)/).replace(/hr/g,/ {0,3}(?:(?:-[\t ]*){3,}|(?:_[ \t]*){3,}|(?:\*[ \t]*){3,})(?:\n+|$)/).replace(/table/g,/ {0,3}\|?(?:[:\- ]*\|)+[\:\- ]*\n/).replace(/html/g,se).getRegex(),de=/^([^\n]+(?:\n(?!hr|heading|lheading|blockquote|fences|list|html|table|[ \t]+\n)[^\n]+)*)/,fe=/^[^\n]+/,pe=/(?!\s*\])(?:\\[\s\S]|[^\[\]\\\n]|\n(?![ \t]*\n))+/,me=E(/^ {0,3}\[(label)\]: *(?:\n[ \t]*)?([^<\s][^\s]*|<(?:\\.|[^\n<>\\])*>)(?:(?: +(?:\n[ \t]*)?| *\n[ \t]*)(title))? *(?:\n+|$)/).replace(`label`,pe).replace(`title`,/(?:"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\\n]|\n(?!\n))*'|\((?:\\[\s\S]|[^()\\])*\))/).getRegex(),he=E(/^(bull)([ \t][^\n]*?)?(?:\n|$)/).replace(/bull/g,ae).getRegex(),ge=/<!--(?:-?>|[\s\S]*?(?:-->|$))/,_e=E(`^ {0,3}(?:<(script|pre|style|textarea)[\\s>][\\s\\S]*?(?:</\\1>[^\\n]*\\n*|$)|comment[^\\n]*(\\n+|$)|<\\?[\\s\\S]*?(?:\\?>[^\\n]*\\n*|$)|<![A-Z][\\s\\S]*?(?:>[^\\n]*\\n*|$)|<!\\[CDATA\\[[\\s\\S]*?(?:\\]\\]>[^\\n]*\\n*|$)|</?(tag)(?:[ \\t]+|\\n|/?>|$)[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$)|<(?!(?:script|pre|style|textarea)(?![a-z0-9-]))([a-z][a-z0-9-]*)(?:attribute)*?[ \\t]*/?>(?=[ \\t]*(?:\\n|$))[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$)|</[a-z][a-z0-9-]*\\s*>(?=[ \\t]*(?:\\n|$))[\\s\\S]*?(?:(?:\\n[ 	]*)+\\n|$))`,`i`).replace(`comment`,ge).replace(`tag`,oe).replace(`attribute`,/[ \t]+[a-zA-Z:_][\w.:-]*(?:[ \t]*=[ \t]*"[^"\n]*"|[ \t]*=[ \t]*'[^'\n]*'|[ \t]*=[ \t]*[^\s"'=<>`]+)?/).getRegex(),ve=e=>E(de).replace(`hr`,A).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`|lheading`,``).replace(`|table`,``).replace(`blockquote`,` {0,3}>`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,e).replace(`html`,se).getRegex(),ye=ve(/ {0,3}(?:[*+-]|1[.)])[ \t]+[^ \t\n]/),be=ve(/ {0,3}(?:[*+-]|\d{1,9}[.)])(?:[ \t]|\n|$)/),xe=/ {0,3}> ?(?:(?!blank)(paragraph)|[^\n]*)(?:\n|$)/,Se={blockquote:E(/^(first)(?:next)*/).replace(`first`,E(xe).replace(`blank`,/[ \t]*(?:\n|$)| {4}/).getRegex()).replace(`next`,E(xe).replace(`blank`,/[ \t]*(?:\n|$)/).getRegex()).replace(/paragraph/g,be).getRegex(),code:k,def:me,fences:re,heading:ie,hr:A,html:_e,lheading:le,list:he,newline:ne,paragraph:ye,table:w,text:fe},Ce=E(D+`(?:\\n((?:(?! *\\n|hr|heading|blockquote|code|fences|list|html).*(?:\\n|$))*)\\n*|$)`).replace(`hr`,A).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`blockquote`,` {0,3}>`).replace(`code`,`(?: {4}| {0,3}	)[^\\n]`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,` {0,3}(?:[*+-]|1[.)])[ \\t]`).replace(`html`,se).getRegex(),j={...Se,lheading:ue,table:Ce,paragraph:E(de).replace(`hr`,A).replace(`heading`,` {0,3}#{1,6}(?:\\s|$)`).replace(`|lheading`,``).replace(`table`,O.tableHeader).replace(`blockquote`,` {0,3}>`).replace(`fences`," {0,3}(?:`{3,}(?=[^`\\n]*(?:\\n|$))|~~~)[^\\n]*(?:\\n|$)").replace(`list`,` {0,3}(?:[*+-]|1[.)])[ \\t]+[^ \\t\\n]`).replace(`html`,se).getRegex()},we={...Se,html:E(`^ *(?:comment(?: *\\n|\\s*$)|<(tag)[\\s\\S]+?</\\1>(?: *\\n{2,}|\\s*$)|<tag(?:"[^"]*"|'[^']*'|\\s[^'"/>\\s]*)*?/?>(?: *\\n{2,}|\\s*$))`).replace(`comment`,ge).replace(/tag/g,`(?!(?:a|em|strong|small|s|cite|q|dfn|abbr|data|time|code|var|samp|kbd|sub|sup|i|b|u|mark|ruby|rt|rp|bdi|bdo|span|br|wbr|ins|del|img)\\b)\\w+(?!:|[^\\w\\s@]*@)\\b`).getRegex(),def:/^ *\[([^\]]+)\]: *<?([^\s>]+)>?(?: +(["(][^\n]+[")]))? *(?:\n+|$)/,heading:/^(#{1,6})(.*)(?:\n+|$)/,fences:w,lheading:/^(.+?)\n {0,3}(=+|-+) *(?:\n+|$)/,paragraph:E(de).replace(`hr`,A).replace(`heading`,` *#{1,6} *[^
]`).replace(`|table`,``).replace(`blockquote`,` {0,3}>`).replace(`|fences`,``).replace(`|list`,``).replace(`|html`,``).replace(`|tag`,``).replace(`lheading`,le).getRegex()},Te=/^\\([!"#$%&'()*+,\-./:;<=>?@\[\]\\^_`{|}~])/,Ee=/^(`+)([^`]|[^`][\s\S]*?[^`])\1(?!`)/,De=/^( {2,}|\\)\n(?!\s*$)[ \t]*/,Oe=/^(`+|[^`])(?:(?= {2,}\n)|[\s\S]*?(?:(?=[\\<!\[`*_]|\b_|$)|[^ ](?= {2,}\n)))/,ke=/[\p{P}\p{S}]/u,Ae=/[\s\p{P}\p{S}]/u,je=/[^\s\p{P}\p{S}]/u,Me=E(/^((?![*_])punctSpace)/,`u`).replace(/punctSpace/g,Ae).getRegex(),Ne=/[\p{Pi}\p{Ps}"']/u,Pe=/(?!~)[\p{P}\p{S}]/u,Fe=/(?!~)[\s\p{P}\p{S}]/u,Ie=/(?:[^\s\p{P}\p{S}]|~)/u,Le=E(/link|precode-code|html/,`g`).replace(`link`,/\[(?:[^\[\]`]|(?<a>`+)[^`]+\k<a>(?!`))*?\]\((?:\\[\s\S]|[^\\\(\)]|\((?:\\[\s\S]|[^\\\(\)])*\))*\)/).replace(`precode-`,te?"(?<!`)()":"(^^|[^`])").replace(`code`,/(?<b>`+)[^`]+\k<b>(?!`)/).replace(`html`,/<(?! )[^<>]*?>/).getRegex(),Re=/^(?:\*+(?:((?!\*)punct)|([^\s*]))?)|^_+(?:((?!_)punct)|([^\s_]))?/,ze=E(Re,`u`).replace(/punct/g,ke).getRegex(),Be=E(Re,`u`).replace(/punct/g,Pe).getRegex(),Ve=E(/^(?:\*+(?:((?!\*)(?!openQuote)punct)|([^\s*]))?)|^_+(?:((?!_)(?!openQuote)punct)|([^\s_]))?/,`u`).replace(/openQuote/g,Ne).replace(/punct/g,ke).getRegex(),He=`^[^_*]*?__[^_*]*?\\*[^_*]*?(?=__)|[^*]+(?=[^*])|(?!\\*)punct(\\*+)(?=[\\s]|$)|notPunctSpace(\\*+)(?!\\*)(?=punctSpace|$)|(?!\\*)punctSpace(\\*+)(?=notPunctSpace)|[\\s](\\*+)(?!\\*)(?=punct)|(?!\\*)punct(\\*+)(?!\\*)(?=punct)|notPunctSpace(\\*+)(?=notPunctSpace)`,Ue=E(He,`gu`).replace(/notPunctSpace/g,je).replace(/punctSpace/g,Ae).replace(/punct/g,ke).getRegex(),We=E(He,`gu`).replace(/notPunctSpace/g,Ie).replace(/punctSpace/g,Fe).replace(/punct/g,Pe).getRegex(),Ge=E(`^[^_*]*?__[^_*]*?\\*[^_*]*?(?=__)|[^*]+(?=[^*])|(?!\\*)punct(\\*+)(?=[\\s]|$)|notPunctSpace(\\*+)(?!\\*)(?=punctSpace|$)|(?!\\*)[\\s](\\*+)(?=notPunctSpace)|[\\s](\\*+)(?!\\*)(?=punct)|(?!\\*)punct(\\*+)(?!\\*)(?=punct)|(?:(?!\\*)punct|notPunctSpace)(\\*+)(?!\\*)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,je).replace(/punctSpace/g,Ae).replace(/punct/g,ke).getRegex(),Ke=E(`^[^_*]*?\\*\\*[^_*]*?_[^_*]*?(?=\\*\\*)|[^_]+(?=[^_])|(?!_)punct(_+)(?=[\\s]|$)|notPunctSpace(_+)(?!_)(?=punctSpace|$)|(?!_)punctSpace(_+)(?=notPunctSpace)|[\\s](_+)(?!_)(?=punct)|(?!_)punct(_+)(?!_)(?=punct)`,`gu`).replace(/notPunctSpace/g,je).replace(/punctSpace/g,Ae).replace(/punct/g,ke).getRegex(),qe=E(`^[^_*]*?\\*\\*[^_*]*?_[^_*]*?(?=\\*\\*)|[^_]+(?=[^_])|(?!_)punct(_+)(?=[\\s]|$)|notPunctSpace(_+)(?!_)(?=punctSpace|$)|(?!_)[\\s](_+)(?=notPunctSpace)|[\\s](_+)(?!_)(?=punct)|(?!_)punct(_+)(?!_)(?=punct)|(?:(?!_)punct|notPunctSpace)(_+)(?!_)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,je).replace(/punctSpace/g,Ae).replace(/punct/g,ke).getRegex(),Je=E(/^~~?(?:((?!~)punct)|[^\s~])/,`u`).replace(/punct/g,ke).getRegex(),Ye=E(`^[^~]+(?=[^~])|(?!~)punct(~~?)(?=[\\s]|$)|notPunctSpace(~~?)(?!~)(?=punctSpace|$)|(?!~)punctSpace(~~?)(?=notPunctSpace)|[\\s](~~?)(?!~)(?=punct)|(?!~)punct(~~?)(?!~)(?=punct)|notPunctSpace(~~?)(?=notPunctSpace)`,`gu`).replace(/notPunctSpace/g,je).replace(/punctSpace/g,Ae).replace(/punct/g,ke).getRegex(),Xe=E(/\\(punct)/,`gu`).replace(/punct/g,ke).getRegex(),Ze=E(/(`+)(?:[^`]|[^`][\s\S]*?[^`])\1(?!`)|`+|\\(punct)/,`gu`).replace(/punct/g,ke).getRegex(),Qe=E(/^<(scheme:[^\s\x00-\x1f<>]*|email)>/).replace(`scheme`,/[a-zA-Z][a-zA-Z0-9+.-]{1,31}/).replace(`email`,/[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+(@)[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+(?![-_])/).getRegex(),$e=E(ge).replace(`(?:-->|$)`,`-->`).getRegex(),et=E(`^comment|^</[a-zA-Z][a-zA-Z0-9-]*\\s*>|^<[a-zA-Z][a-zA-Z0-9-]*(?:attribute)*?\\s*/?>|^<\\?[\\s\\S]*?\\?>|^<![a-zA-Z]+\\s[\\s\\S]*?>|^<!\\[CDATA\\[[\\s\\S]*?\\]\\]>`).replace(`comment`,$e).replace(`attribute`,/\s+[a-zA-Z:_][\w.:-]*(?:\s*=\s*"[^"]*"|\s*=\s*'[^']*'|\s*=\s*[^\s"'=<>`]+)?/).getRegex(),tt=/\[(?:\\[\s\S]|[^\[\]\\])*\]/,nt=E(/(?:\[(?:brackets|\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|`+(?!`)[^`]*?`+(?!`)|``+(?=\])|[^\[\]\\`])*?/).replace(`brackets`,tt).getRegex(),rt=/\\[^ \t\n\x00-\x1f]|\\(?=[ \t\n])|[^ \t\n\x00-\x1f\\()]/,it=E(/\((?:char)*\)/).replace(`char`,rt).getRegex(),at=E(/\((?:char|p1)*\)/).replace(`char`,rt).replace(`p1`,it).getRegex(),ot=E(/\((?:char|p2)*\)/).replace(`char`,rt).replace(`p2`,at).getRegex(),st=E(/(?!<)(?:char|p3)+/).replace(`char`,rt).replace(`p3`,ot).getRegex(),ct=E(/^!?\[(label)\]\([ \t\n]*(href)(?:(?:[ \t]+(?:\n[ \t]*)?|\n[ \t]*)(title))?[ \t\n]*\)/).replace(`label`,nt).replace(`href`,E(/<(?:\\.|[^\n<>\\])*>|bareHref|(?=\))/).replace(`bareHref`,st).getRegex()).replace(`title`,/"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|\((?:\\[\s\S]|[^)\\])*\)/).getRegex(),lt=E(/^!?\[(label)\]\[(ref)\]/).replace(`label`,nt).replace(`ref`,pe).getRegex(),ut=E(/^!?\[(ref)\](?:\[\])?/).replace(`ref`,pe).getRegex(),dt=/(?!\s*\])(?:\\[\s\S]|[^\[\]\\]){1,999}/,ft=E(/(?:[^\[\]\\`]*(?:\[(?:brackets|\\[\s\S]|[^\[\]\\])*\]|\\[\s\S]|`+(?!`)[^`]*?`+(?!`)|``+(?=\]))){0,999}?[^\[\]\\`]*?/).replace(`brackets`,tt).getRegex(),pt=E(`reflink|nolink(?!\\()`,`g`).replace(`reflink`,E(/^!?\[(label)\]\[(ref)\]/).replace(`label`,ft).replace(`ref`,dt).getRegex()).replace(`nolink`,E(/^!?\[(ref)\](?:\[\])?/).replace(`ref`,dt).getRegex()).getRegex(),mt=/[hH][tT][tT][pP][sS]?|[fF][tT][pP]/,ht=E(/(?:mailto:email|xmpp:email(?:\/[A-Za-z0-9@.]+)?)/).replace(/email/g,/[A-Za-z0-9._+-]+@[a-zA-Z0-9-_]+(?:\.[a-zA-Z0-9-_]*[a-zA-Z0-9])+(?![\w-])/).getRegex(),gt={_backpedal:w,anyPunctuation:Xe,anyPunctuationOutsideCode:Ze,autolink:Qe,blockSkip:Le,br:De,code:Ee,del:w,delLDelim:w,delRDelim:w,emStrongLDelim:ze,emStrongRDelimAst:Ue,emStrongRDelimUnd:Ke,escape:Te,link:ct,nolink:ut,punctuation:Me,reflink:lt,reflinkSearch:pt,tag:et,text:Oe,url:w},_t={...gt,emStrongLDelim:Ve,emStrongRDelimAst:Ge,emStrongRDelimUnd:qe,link:E(/^!?\[(label)\]\((.*?)\)/).replace(`label`,nt).getRegex(),reflink:E(/^!?\[(label)\]\s*\[([^\]]*)\]/).replace(`label`,nt).getRegex()},vt={...gt,emStrongRDelimAst:We,emStrongLDelim:Be,delLDelim:Je,delRDelim:Ye,url:E(/^emailProtocol|^((?:protocol):\/\/|www\.)(?:[a-zA-Z0-9\-]+\.?)+[^\s<]*|^email/).replace(`emailProtocol`,ht).replace(`protocol`,mt).replace(`email`,/[A-Za-z0-9._+-]+(@)[a-zA-Z0-9-_]+(?:\.[a-zA-Z0-9-_]*[a-zA-Z0-9])+(?![\w-])/).getRegex(),_backpedal:/(?:[^?!.,:;*_'"~()&]+|\([^)]*\)|&(?![a-zA-Z0-9]+;$)|[?!.,:;*_'"~)]+(?!$))+/,del:/^(~~?)(?=[^\s~])((?:\\[\s\S]|[^\\])*?(?:\\[\s\S]|[^\s~\\]))\1(?=[^~]|$)/,text:E(/^(?:[A-Za-z0-9.+-]+(?=@)|[^a-zA-Z0-9](?=emailProtocol)|(`+|~+|[^`~])(?:(?=[`~])|(?= {2,}\n)|(?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@)|[\s\S]*?(?:(?=[\\<!\[`*~_]|\b_|protocol:\/\/|wwwStart|$)|[^ ](?= {2,}\n)|[^a-zA-Z0-9](?=emailProtocol)|[^a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-](?=[a-zA-Z0-9.!#$%&'*+\/=?_`{\|}~-]+@))))/).replace(`protocol`,mt).replace(/emailProtocol/g,/(?:mailto|xmpp):/).replace(`wwwStart`,te?`(?<![^\\s*_~(])www\\.`:`www\\.`).getRegex()},yt={...vt,br:E(De).replace(`{2,}`,`*`).getRegex(),text:E(vt.text).replace(`\\b_`,`\\b_| {2,}\\n`).replace(/\{2,\}/g,`*`).getRegex()},bt={normal:Se,gfm:j,pedantic:we},xt={normal:gt,gfm:vt,breaks:yt,pedantic:_t},St={"&":`&amp;`,"<":`&lt;`,">":`&gt;`,'"':`&quot;`,"'":`&#39;`},Ct=e=>St[e];function wt(e,t){if(t){if(O.escapeTest.test(e))return e.replace(O.escapeReplace,Ct)}else if(O.escapeTestNoEncode.test(e))return e.replace(O.escapeReplaceNoEncode,Ct);return e}function Tt(e){return O.numericCharacterReference.test(e)?e.replace(O.numericCharacterReferenceOrAmpersand,(e,t,n)=>{if(t===void 0&&n===void 0)return`&amp;`;let r=t===void 0?Number.parseInt(n,16):Number.parseInt(t,10);return r===0||r>1114111||r>=55296&&r<=57343?`�`:r===38?`&amp;`:String.fromCodePoint(r)}):e}function Et(e){try{e=encodeURI(e).replace(O.percentDecode,`%`)}catch{return null}return e}function Dt(e,t){let n=e.replace(O.findPipe,(e,t,n)=>{let r=!1,i=t;for(;--i>=0&&n[i]===`\\`;)r=!r;return r?`|`:` |`}).split(O.splitPipe),r=0;if(n[0].trim()||n.shift(),n.length>0&&!n.at(-1)?.trim()&&n.pop(),t){if(n.length>t)n.splice(t);else for(;n.length<t;)n.push(``)}for(;r<n.length;r++)n[r]=n[r].trim().replace(O.slashPipe,`|`);return n}function Ot(e,t,n){let r=e.length;if(r===0)return``;let i=0;for(;i<r;){let a=e.charAt(r-i-1);if(a===t&&!n)i++;else if(a!==t&&n)i++;else break}return e.slice(0,r-i)}function kt(e){let t=e.split(`
`),n=t.length-1;for(;n>=0&&O.blankLine.test(t[n]);)n--;return t.length-n<=2?e:t.slice(0,n+1).join(`
`)}function At(e){return e.trim().replace(O.multipleSpaceGlobal,` `).toLowerCase().toUpperCase().toLowerCase()}function jt(e,t){if(e.indexOf(t[0])===-1&&e.indexOf(t[1])===-1)return-1;let n=0;for(let r=0;r<e.length;r++)if(e[r]===`\\`)r++;else if(e[r]===t[0])n++;else if(e[r]===t[1]&&(n--,n<0))return r;return n>0?-2:-1}var Mt=new WeakMap;function Nt(e){let t={"*":-1,_:-1},n=-1,r=e.length;for(let i=0;i<r;i++){let a=e[i];if(a!==`*`&&a!==`_`&&a!==`~`)continue;let o=i===0?`
`:e[i-1],s=i+1;for(;s<r&&e[s]===a;)s++;o!==` `&&o!==`	`&&o!==`
`&&o!==`\r`&&o!==`\f`&&(a===`~`?n=i:t[a]=i),i=s-1}return{maskedSrc:e,lastPossibleEmStrongCloserIndex:t,lastPossibleDelCloserIndex:n}}function Pt(e,t){let n=Nt(t),r=Mt.get(e);r?r.push(n):Mt.set(e,[n])}function Ft(e){let t=Mt.get(e);t&&(t.pop(),t.length===0&&Mt.delete(e))}function It(e,t,n){let r=Mt.get(e)?.at(-1);return r&&r.maskedSrc===t?r.lastPossibleEmStrongCloserIndex[n]:Nt(t).lastPossibleEmStrongCloserIndex[n]}function Lt(e,t){let n=Mt.get(e)?.at(-1);return n&&n.maskedSrc===t?n.lastPossibleDelCloserIndex:Nt(t).lastPossibleDelCloserIndex}function Rt(e,t=0){let n=t,r=``;for(let t of e)if(t===`	`){let e=4-n%4;r+=` `.repeat(e),n+=e}else r+=t,n++;return r}function zt(e){let t,n=!1;return e.map(e=>{if(n)return e;let{depth:r,expanded:i,keptIndent:a,content:o}=Bt(e,t?.depth??1/0);if(t?.depth!==r&&(t=void 0),t){let e=O.blockquoteFenceClose.exec(o)?.[1];return!e||e[0]!==t.marker[0]||e.length<t.marker.length?a:(t=void 0,i)}if(n=O.blockquoteListItemStart.test(o),n)return e;let s=O.blockquoteFenceOpen.exec(o)?.[1];return s&&(t={marker:s,depth:r}),i}).join(`
`)}function Bt(e,t){let n=0,r=0,i=0,a=0,o=``;for(;i<t;){let t=n,s=r;for(;e[t]===` `||e[t]===`	`;)s+=Vt(e[t],s),t++;if(e[t]!==`>`||s-a>3)break;o+=` `.repeat(s-r)+`>`,i++,n=t+1,r=s+1,a=e[n]===` `||e[n]===`	`?r+1:r}if(i===0)return{depth:i,expanded:e,keptIndent:e,content:e};let s=``,c=``;for(;(e[n]===` `||e[n]===`	`)&&r<a+4;){let t=Vt(e[n],r);s+=` `.repeat(t),c+=r<a&&t>1?` `.repeat(t):e[n],r+=t,n++}let l=e.slice(n);return{depth:i,expanded:o+s+l,keptIndent:o+c+l,content:` `.repeat(Math.max(0,r-a))+l}}function Vt(e,t){return e===`	`?4-t%4:1}function Ht(e,t){let n=``;for(let r=0;r<e.length;r++){if(e[r]==="`"){let i=t.inline.code.exec(e.slice(r));if(i){n+=i[0],r+=i[0].length-1;continue}}e[r]===`\\`&&(e[r+1]===`[`||e[r+1]===`]`)?(n+=e[r+1],r++):n+=e[r]}return n}function Ut(e,t,n,r,i){let a=t.href,o=t.title||null,s=Ht(e[1],i),c=e[0].charAt(0)===`!`,l=r.state.inLink,u=r.state.linkEmitted,d=r.state.inRawBlock;r.state.inLink=!0,r.state.linkEmitted=!1;let f=r.inlineTokens(s),p=r.state.linkEmitted;if(r.state.linkEmitted=u,r.state.inLink=l,!c){if(p){r.state.inRawBlock=d;return}r.state.linkEmitted=!0}return{type:c?`image`:`link`,raw:n,href:a,title:o,text:s,tokens:f}}function Wt(e,t,n){let r=e.match(n.other.indentCodeCompensation);if(r===null)return t;let i=r[1];return t.split(`
`).map(e=>{let t=e.match(n.other.beginningSpace);if(t===null)return e;let[r]=t;return e.slice(Math.min(r.length,i.length))}).join(`
`)}function Gt(e,t,n,r){if(!t.includes(`<`))return!1;for(let i=0;i<t.length;i++){if(t[i]===`\\`){i++;continue}if(t[i]==="`"){let e=r.inline.code.exec(t.slice(i));if(e){i+=e[0].length-1;continue}}if(t[i]!==`<`)continue;let a=e.slice(n+i),o=r.inline.tag.exec(a)||r.inline.autolink.exec(a);if(o){if(o[0].length>t.length-i)return!0;i+=o[0].length-1}}return!1}var Kt=class{options;rules;lexer;constructor(e){this.options=e||S}space(e){let t=this.rules.block.newline.exec(e);if(t&&t[0].length>0)return{type:`space`,raw:t[0]}}code(e){let t=this.rules.block.code.exec(e);if(t){let e=this.options.pedantic?t[0]:kt(t[0]);return{type:`code`,raw:e,codeBlockStyle:`indented`,text:e.replace(this.rules.other.codeRemoveIndent,``)}}}fences(e){let t=this.rules.block.fences.exec(e);if(t){let e=t[0],n=Wt(e,t[3]||``,this.rules);return t[3]!==void 0&&(n===``||n.endsWith(`
`))&&(n+=`
`),{type:`code`,raw:e,lang:t[2]?t[2].trim().replace(this.rules.inline.anyPunctuation,`$1`):t[2],text:n}}}heading(e){let t=this.rules.block.heading.exec(e);if(t){let e=t[2].trim();if(this.rules.other.endingHash.test(e)){let t=Ot(e,`#`);(this.options.pedantic||!t||this.rules.other.endingSpaceTabChar.test(t))&&(e=t.trim())}return{type:`heading`,raw:Ot(t[0],`
`),depth:t[1].length,text:e,tokens:this.lexer.inline(e)}}}hr(e){let t=this.rules.block.hr.exec(e);if(t)return{type:`hr`,raw:Ot(t[0],`
`)}}blockquote(e){let t=this.rules.block.blockquote.exec(e);if(t){let e=Ot(t[0],`
`).split(`
`),n=``,r=``,i=[];for(;e.length>0;){let t=!1,a=[],o=0;for(;o<e.length;o++)if(this.rules.other.blockquoteStart.test(e[o]))a.push(e[o]),t=!0;else if(!t)a.push(e[o]);else break;e=e.slice(o);let s=a.join(`
`),c=(this.lexer.state.top&&!this.lexer.state.inBlockquote&&s.includes(`	`)?zt(a):s).replace(this.rules.other.blockquoteMarkerWhitespace,(e,t,n)=>n.startsWith(` `)?t+` `+n.slice(1):t+Rt(n,t.length)).replace(this.rules.other.blockquoteSetextReplace,`
    $1`).replace(this.rules.other.blockquoteSetextReplace2,``);n=n?`${n}
${s}`:s,r=r?`${r}
${c}`:c;let l=this.lexer.state.top,u=this.lexer.state.inBlockquote;if(this.lexer.state.top=!0,this.lexer.state.inBlockquote=!0,this.lexer.blockTokens(c,i,!0),this.lexer.state.top=l,this.lexer.state.inBlockquote=u,e.length===0)break;let d=i.at(-1);if(d?.type===`code`||d?.type===`heading`||d?.type===`hr`||d?.type===`html`||d?.type===`table`)break;if(d?.type===`blockquote`){let t=d,a=e.join(`
`),o=t.raw+`
`+a.replace(this.rules.other.blockquoteSetextReplace2,``);this.lexer.state.inBlockquote=!0;let s=this.blockquote(o);this.lexer.state.inBlockquote=u,i[i.length-1]=s;let c=o.substring(s.raw.length).replace(/^\n/,``),l=c?c.split(`
`).length:0,f=l?e.slice(0,-l):e;if(f.length>0&&(n=`${n}
${f.join(`
`)}`),r=r.substring(0,r.length-t.text.length)+s.text,e=e.slice(f.length),e.length>0&&this.rules.other.blockquoteStart.test(e[0]))continue;break}if(d?.type===`list`){let t=d,a=t.raw+`
`+e.join(`
`),o=this.list(a);i[i.length-1]=o;let s=o.raw.length>t.raw.length?a.slice(t.raw.length+1,o.raw.length).split(`
`).length:0;if(s>0){let t=e.slice(0,s).join(`
`);n=`${n}
${t}`,r=`${r}
${t}`}if(e=e.slice(s),e.length>0&&!this.rules.other.blockquoteStart.test(e[0]))break}}return{type:`blockquote`,raw:n,tokens:i,text:r}}}list(e){let t=this.rules.block.list.exec(e);if(t){if(!this.options.pedantic&&this.lexer.state.lastToken?.type===`text`&&!this.rules.other.listInterruptsParagraph.test(e))return;let n=e,r=()=>n.length-e.length,i=t[1].trim(),a=i.length>1,o={type:`list`,raw:``,ordered:a,start:a?+i.slice(0,-1):``,loose:!1,items:[]};i=a?`\\d{1,9}\\${i.slice(-1)}`:`\\${i}`,this.options.pedantic&&(i=a?i:`[*+-]`);let s=this.rules.other.listItemRegex(i),c=!1;for(;e;){let i=!1,a=``;if(!(t=s.exec(e))||this.rules.block.hr.test(e))break;let l=r();e=e.substring(t[0].length);let u=t[2].split(`
`,1)[0],d=t[1].length,f=this.options.pedantic?Rt(u,d):u.replace(this.rules.other.leadingSpaceTab,e=>Rt(e,d)),p=e.split(`
`,1)[0],m=!f.trim(),h=0;if(this.options.pedantic?(h=2,a=f.trimStart()):m?h=d+1:(h=f.search(this.rules.other.nonSpaceChar),h=h>4?1:h,a=f.slice(h),h+=d),m&&this.rules.other.blankLine.test(p)&&(e=e.substring(p.length+1),i=!0),!i){let t=this.rules.other.nextBulletRegex(h),n=this.rules.other.hrRegex(h),r=this.rules.other.fencesBeginRegex(h),i=this.options.pedantic?this.rules.other.pedanticHeadingBeginRegex(h):this.rules.other.headingBeginRegex(h),o=this.rules.other.htmlBeginRegex(h),s=this.rules.other.blockquoteBeginRegex(h),c=!1;for(;e;){let l=e.split(`
`,1)[0],u;if(p=l,this.options.pedantic?(p=p.replace(this.rules.other.listReplaceNesting,`  `),u=p):u=p.replace(this.rules.other.leadingSpaceTab,e=>Rt(e)),r.test(p)||i.test(p)||o.test(p)||s.test(p)||t.test(p)||n.test(p))break;if(u.search(this.rules.other.nonSpaceChar)>=h||!p.trim())a+=`
`+u.slice(h),c=!1;else{if(m)break;let e=f;if(!this.options.pedantic&&!a.includes(`
`)&&!f.includes(`	`)){let t;for(;!n.test(e)&&(t=this.rules.other.nestedBlockMarker.exec(e));)e=e.slice(t[0].length);if(!e.trim())break}if(e.replace(this.rules.other.tabCharGlobal,`    `).search(this.rules.other.nonSpaceChar)>=4||r.test(e)||i.test(e)||o.test(e)||n.test(e))break;if(!this.options.pedantic&&!c){let e=f.replace(this.rules.other.nestedContainerMarkers,``);if(this.rules.block.fences.test(e)||this.rules.block.heading.test(e)||this.rules.block.hr.test(e))break}let t=!this.options.pedantic&&/^ {0,3}(?:=+|-+) *$/.test(p)&&this.rules.block.lheading.test(`${f}
${p}`)?`    ${u.replace(/^ {0,3}/,``)}`:p;a+=`
`+t,c=!0}m=!p.trim(),e=e.substring(l.length+1),f=u.slice(h)}}let g=n.slice(l,r());o.loose||(c?o.loose=!0:this.rules.other.doubleBlankLine.test(g)&&(c=!0)),o.items.push({type:`list_item`,raw:g,task:!!this.options.gfm&&this.rules.other.listIsTask.test(a),loose:!1,text:a,tokens:[]})}let l=o.items.at(-1);if(l)l.raw=l.raw.trimEnd(),l.text=l.text.trimEnd();else return;o.raw=n.slice(0,r()).trimEnd();let u=[];for(let e of o.items)if(this.lexer.state.top=!1,u.push(this.lexer.inlineQueue.length),e.tokens=this.lexer.blockTokens(e.text,[]),!o.loose){let t=e.tokens.filter(e=>e.type===`space`);o.loose=t.length>0&&t.some(e=>this.rules.other.anyLine.test(e.raw))}for(let e=0;e<o.items.length;e++){let t=o.items[e],n=t.tokens[0];if(t.task&&(n?.type===`text`||n?.type===`paragraph`)){t.text=t.text.replace(this.rules.other.listReplaceTask,``),n.raw=n.raw.replace(this.rules.other.listReplaceTask,``),n.text=n.text.replace(this.rules.other.listReplaceTask,``);let r=this.lexer.inlineQueue;for(let t=u[e];t<r.length;t++)if(r[t].tokens===n.tokens){r[t].src=r[t].src.replace(this.rules.other.listReplaceTask,``);break}let i=this.rules.other.listTaskCheckbox.exec(t.raw);if(i){let e={type:`checkbox`,raw:i[0]+` `,checked:i[0]!==`[ ]`};t.checked=e.checked,o.loose?t.tokens[0]&&[`paragraph`,`text`].includes(t.tokens[0].type)&&`tokens`in t.tokens[0]&&t.tokens[0].tokens?(t.tokens[0].raw=e.raw+t.tokens[0].raw,t.tokens[0].text=e.raw+t.tokens[0].text,t.tokens[0].tokens.unshift(e)):t.tokens.unshift({type:`paragraph`,raw:e.raw,text:e.raw,tokens:[e]}):t.tokens.unshift(e)}}else t.task&&=!1}if(o.loose)for(let e of o.items){e.loose=!0;for(let t of e.tokens)t.type===`text`&&(t.type=`paragraph`)}return o}}html(e){let t=this.rules.block.html.exec(e);if(t){if(this.lexer.state.lastToken?.type===`paragraph`&&!this.rules.other.htmlBeginRegex(4).test(e))return;let n=kt(t[0]);return{type:`html`,block:!0,raw:n,pre:t[1]===`pre`||t[1]===`script`||t[1]===`style`,text:n}}}def(e){let t=this.rules.block.def.exec(e);if(t){if(!this.rules.other.startAngleBracket.test(t[2])&&jt(t[2],`()`)!==-1)return;let e=At(t[1]),n=t[2]?t[2].replace(this.rules.other.hrefBrackets,`$1`).replace(this.rules.inline.anyPunctuation,`$1`):``,r=t[3]?t[3].substring(1,t[3].length-1).replace(this.rules.inline.anyPunctuation,`$1`):t[3];return{type:`def`,tag:e,raw:Ot(t[0],`
`),href:n,title:r}}}table(e){let t,n;if(this.options.gfm&&!this.options.pedantic){let r=this.rules.other.tableHeader.exec(e);if(!r||!this.rules.other.tableDelimiter.test(r[2])||(t=Dt(r[1]),n=r[2].replace(this.rules.other.tableAlignChars,``).split(`|`),t.length!==n.length))return}let r=this.rules.block.table.exec(e);if(!r||!this.rules.other.tableDelimiter.test(r[2]))return;t??=Dt(r[1]),n??=r[2].replace(this.rules.other.tableAlignChars,``).split(`|`);let i=r[3]?.trim()?r[3].replace(this.rules.other.tableRowBlankLine,``).split(`
`):[],a={type:`table`,raw:Ot(r[0],`
`),header:[],align:[],rows:[]};if(t.length===n.length){for(let e of n)this.rules.other.tableAlignRight.test(e)?a.align.push(`right`):this.rules.other.tableAlignCenter.test(e)?a.align.push(`center`):this.rules.other.tableAlignLeft.test(e)?a.align.push(`left`):a.align.push(null);for(let e=0;e<t.length;e++)a.header.push({text:t[e],tokens:this.lexer.inline(t[e]),header:!0,align:a.align[e]});for(let e of i)a.rows.push(Dt(e,a.header.length).map((e,t)=>({text:e,tokens:this.lexer.inline(e),header:!1,align:a.align[t]})));return a}}lheading(e){let t=this.rules.block.lheading.exec(e);if(t){let e=t[1].trim();return{type:`heading`,raw:Ot(t[0],`
`),depth:t[2].charAt(0)===`=`?1:2,text:e,tokens:this.lexer.inline(e)}}}paragraph(e){let t=this.rules.block.paragraph.exec(e);if(t){let e=t[1].charAt(t[1].length-1)===`
`?t[1].slice(0,-1):t[1];return{type:`paragraph`,raw:t[0],text:e,tokens:this.lexer.inline(e)}}}text(e){let t=this.rules.block.text.exec(e);if(t){let n=t[0],r=t[0],i=this.rules.other.textIndentedContinuation.exec(e.slice(n.length));return i&&(n+=i[0],r+=i[0].replace(this.rules.other.codeRemoveIndent,``)),{type:`text`,raw:n,text:r,tokens:this.lexer.inline(r)}}}escape(e){if(e.charCodeAt(0)!==92)return;let t=this.rules.inline.escape.exec(e);if(t)return{type:`escape`,raw:t[0],text:t[1]}}tag(e){if(e.charCodeAt(0)!==60)return;let t=this.rules.inline.tag.exec(e);if(t)return!this.lexer.state.inLink&&this.rules.other.startATag.test(t[0])?this.lexer.state.inLink=!0:this.lexer.state.inLink&&this.rules.other.endATag.test(t[0])&&(this.lexer.state.inLink=!1),!this.lexer.state.inRawBlock&&this.rules.other.startPreScriptTag.test(t[0])?this.lexer.state.inRawBlock=!0:this.lexer.state.inRawBlock&&this.rules.other.endPreScriptTag.test(t[0])&&(this.lexer.state.inRawBlock=!1),{type:`html`,raw:t[0],inLink:this.lexer.state.inLink,inRawBlock:this.lexer.state.inRawBlock,block:!1,text:t[0]}}link(e){if(this.lexer.state.linkParenPossible===!1)return;let t=e.charCodeAt(0);if(t!==91&&t!==33)return;let n=this.rules.inline.link.exec(e);if(n){let t=n[0].charAt(0)===`!`?2:1;if(!this.options.pedantic&&Gt(e,n[1],t,this.rules))return;let r=n[2].trim();if(!this.options.pedantic&&this.rules.other.startAngleBracket.test(r)){if(!this.rules.other.endAngleBracket.test(r))return;let e=Ot(r.slice(0,-1),`\\`);if((r.length-e.length)%2==0)return}else{let e=jt(n[2],`()`);if(e===-2)return;if(e>-1){let t=(n[0].indexOf(`!`)===0?5:4)+n[1].length+e;n[2]=n[2].substring(0,e),n[0]=n[0].substring(0,t).trim(),n[3]=``}}let i=Ot(n[0].slice(0,-1),`\\`);if((n[0].length-i.length)%2==0)return;let a=n[2],o=``;if(this.options.pedantic){let e=this.rules.other.pedanticHrefTitle.exec(a);e&&(a=e[1],o=e[3])}else o=n[3]?n[3].slice(1,-1):``;return a=a.trim(),this.rules.other.startAngleBracket.test(a)&&(a=this.options.pedantic&&!this.rules.other.endAngleBracket.test(r)?a.slice(1):a.slice(1,-1)),Ut(n,{href:a&&a.replace(this.rules.inline.anyPunctuation,`$1`),title:o&&o.replace(this.rules.inline.anyPunctuation,`$1`)},n[0],this.lexer,this.rules)}}reflink(e,t){let n=e.charCodeAt(0);if(n!==91&&n!==33)return;let r;if((r=this.rules.inline.reflink.exec(e))||(r=this.rules.inline.nolink.exec(e))){let n=r[0].charAt(0)===`!`?2:1;if(!this.options.pedantic&&Gt(e,r[1],n,this.rules))return;let i=t[At(r[2]||r[1])];if(!i){let e=r[0].charAt(0);return{type:`text`,raw:e,text:e}}return Ut(r,i,r[0],this.lexer,this.rules)}}emStrong(e,t,n=``){let r=this.rules.inline.emStrongLDelim.exec(e);if(!r||!r[1]&&!r[2]&&!r[3]&&!r[4])return;let i=r[0][0],a=n===i,o=t.length-e.length,s=o;for(;!this.options.pedantic&&s>0&&t[s-1]===i;)s--;let c=[...t.slice(Math.max(0,s-2),s)].at(-1)??``,l=c===`*`||c===`_`||!!this.rules.inline.punctuation.exec(c);s<o&&(n=c);let u=s<o?l:n===`*`||n===`_`||!!this.rules.inline.punctuation.exec(n);if(r[4]&&n.match(this.rules.other.unicodeAlphaNumeric))return;let d=r[1]||r[3]||``;if(!d||!n||u){let n=[...r[0]].length-1,u,f,p=n,m=0,h=o-s+n,g=!this.options.pedantic&&!!c.trim()&&(!!d||i===`*`&&!l);if(i!==`*`&&i!==`_`)return;let _=i===`*`?this.rules.inline.emStrongRDelimAst:this.rules.inline.emStrongRDelimUnd,v=It(this,t,i),y=t.length-e.length+n;if(v<y)return;t=t.slice(-1*e.length+n);let b=v-y;for(_.lastIndex=0;(r=_.exec(t))!==null&&!(r.index>b);){if(u=r[1]||r[2]||r[3]||r[4]||r[5]||r[6],!u)continue;if(f=[...u].length,r[3]||r[4]){p+=f;continue}if((r[5]||r[6]||g)&&h%3&&!((h+f)%3)){if(a&&(r[5]||r[6]))break;m+=f;continue}if(p-=f,p>0)continue;f=Math.min(f,f+p+m);let t=[...r[0]][0].length,i=e.slice(0,n+r.index+t+f);if(Math.min(n,f)%2){let e=i.slice(1,-1);return{type:`em`,raw:i,text:e,tokens:this.lexer.inlineTokens(e)}}let o=i.slice(2,-2);return{type:`strong`,raw:i,text:o,tokens:this.lexer.inlineTokens(o)}}}}codespan(e){if(e.charCodeAt(0)!==96)return;let t=this.rules.inline.code.exec(e);if(t){let e=t[2].replace(this.rules.other.newLineCharGlobal,` `),n=this.rules.other.nonSpaceChar.test(e),r=this.rules.other.startingSpaceChar.test(e)&&this.rules.other.endingSpaceChar.test(e);return n&&r&&(e=e.substring(1,e.length-1)),{type:`codespan`,raw:t[0],text:e}}}br(e){let t=e.charCodeAt(0);if(t!==32&&t!==92&&t!==10)return;let n=this.rules.inline.br.exec(e);if(n)return{type:`br`,raw:n[0]}}del(e,t,n=``){if(e.charCodeAt(0)!==126)return;let r=this.rules.inline.delLDelim.exec(e);if(r&&(!r[1]||!n||this.rules.inline.punctuation.exec(n))){let n=[...r[0]].length-1,i,a,o=n,s=this.rules.inline.delRDelim,c=Lt(this,t),l=t.length-e.length+n;if(c<l)return;t=t.slice(-1*e.length+n);let u=c-l;for(s.lastIndex=0;(r=s.exec(t))!==null&&!(r.index>u);){if(i=r[1]||r[2]||r[3]||r[4]||r[5]||r[6],!i||(a=[...i].length,a!==n))continue;if(r[3]||r[4]){o+=a;continue}if(o-=a,o>0)continue;a=Math.min(a,a+o);let t=[...r[0]][0].length,s=e.slice(0,n+r.index+t+a),c=s.slice(n,-n);return{type:`del`,raw:s,text:c,tokens:this.lexer.inlineTokens(c)}}}}autolink(e){if(e.charCodeAt(0)!==60)return;let t=this.rules.inline.autolink.exec(e);if(t){let e,n;return t[2]===`@`?(e=t[1],n=`mailto:`+e):(e=t[1],n=e),{type:`link`,raw:t[0],text:e,href:n,autolink:!0,tokens:[{type:`text`,raw:e,text:e}]}}}url(e){let t;if(t=this.rules.inline.url.exec(e)){let e,n;if(t[2]===`@`)e=t[0],n=`mailto:`+e;else{let r;do r=t[0],t[0]=this.rules.inline._backpedal.exec(t[0])?.[0]??``;while(r!==t[0]);e=t[0],n=t[1]===`www.`?`http://`+t[0]:t[0]}return{type:`link`,raw:t[0],text:e,href:n,autolink:!0,tokens:[{type:`text`,raw:e,text:e}]}}}inlineText(e){let t=this.rules.inline.text.exec(e);if(t){let e=this.lexer.state.inRawBlock;return{type:`text`,raw:t[0],text:e?t[0]:Tt(t[0]),escaped:e}}}},qt=class e{tokens;options;state;inlineQueue;tokenizer;constructor(e){this.tokens=[],this.tokens.links=Object.create(null),this.options=e||S,this.options.tokenizer=this.options.tokenizer||new Kt,this.tokenizer=this.options.tokenizer,this.tokenizer.options=this.options,this.tokenizer.lexer=this,this.inlineQueue=[],this.state={inLink:!1,inRawBlock:!1,linkEmitted:!1,linkParenPossible:!0,top:!0,inBlockquote:!1};let t={other:O,block:bt.normal,inline:xt.normal};this.options.pedantic?(t.block=bt.pedantic,t.inline=xt.pedantic):this.options.gfm&&(t.block=bt.gfm,t.inline=this.options.breaks?xt.breaks:xt.gfm),this.tokenizer.rules=t}static get rules(){return{block:bt,inline:xt}}static lex(t,n){return new e(n).lex(t)}static lexInline(t,n){return new e(n).inlineTokens(t)}lex(e){e=e.replace(O.carriageReturn,`
`),this.blockTokens(e,this.tokens);for(let e=0;e<this.inlineQueue.length;e++){let t=this.inlineQueue[e];this.state.inRawBlock=!1,this.inlineTokens(t.src,t.tokens)}return this.inlineQueue=[],this.tokens}blockTokens(e,t=[],n=!1){this.tokenizer.lexer=this;let r=this.state.lastToken;this.options.pedantic&&(e=e.replace(O.tabCharGlobal,`    `).replace(O.spaceLine,``));let i=1/0,a,o=this.options.gfm&&!this.options.pedantic&&this.tokenizer.paragraph===Kt.prototype.paragraph;for(;e;){if(e.length<i)i=e.length;else{this.infiniteLoopError(e.charCodeAt(0));break}this.state.lastToken=t.at(-1);let r;if(this.options.extensions?.block?.some(n=>(r=n.call({lexer:this},e,t))?(e=e.substring(r.raw.length),t.push(r),!0):!1))continue;if(r=this.tokenizer.space(e)){e=e.substring(r.raw.length);let n=t.at(-1);r.raw.length===1&&n!==void 0?n.raw+=`
`:t.push(r);continue}if(r=this.tokenizer.code(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`paragraph`||n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.text,this.inlineQueue.at(-1).src=n.text):t.push(r);continue}if((r=this.tokenizer.fences(e))||(r=this.tokenizer.heading(e))||(r=this.tokenizer.hr(e))||(r=this.tokenizer.blockquote(e))||(r=this.tokenizer.list(e))||(r=this.tokenizer.html(e))){e=e.substring(r.raw.length),t.push(r);continue}if(r=this.tokenizer.def(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`paragraph`||n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.raw,this.inlineQueue.at(-1).src=n.text):(this.tokens.links[r.tag]||(this.tokens.links[r.tag]={href:r.href,title:r.title}),t.push(r));continue}if((r=this.tokenizer.table(e))||(r=this.tokenizer.lheading(e))){e=e.substring(r.raw.length),t.push(r);continue}let s=e;if(this.options.extensions?.startBlock){let t=1/0,n=e.slice(1),r;this.options.extensions.startBlock.forEach(e=>{r=e.call({lexer:this},n),typeof r==`number`&&r>=0&&(t=Math.min(t,r))}),t<1/0&&t>=0&&(s=e.substring(0,t+1))}if(this.state.top&&(r=this.tokenizer.paragraph(s))){let i=t.at(-1);(n||i===a&&o)&&i?.type===`paragraph`?(i.raw+=(i.raw.endsWith(`
`)?``:`
`)+r.raw,i.text+=`
`+r.text,this.inlineQueue.pop(),this.inlineQueue.at(-1).src=i.text,a=i):(t.push(r),a=r),n=s.length!==e.length,e=e.substring(r.raw.length)}else if(r=this.tokenizer.text(e)){e=e.substring(r.raw.length);let n=t.at(-1);n?.type===`text`?(n.raw+=(n.raw.endsWith(`
`)?``:`
`)+r.raw,n.text+=`
`+r.text,this.inlineQueue.pop(),this.inlineQueue.at(-1).src=n.text):t.push(r)}else if(e){this.infiniteLoopError(e.charCodeAt(0));break}}return this.state.top=!0,this.state.lastToken=r,t}inline(e,t=[]){return this.inlineQueue.push({src:e,tokens:t}),t}linkInText(e){if(!e.includes(`[`))return!1;let t=this.tokenizer.rules.inline.link;for(let n of e.matchAll(this.tokenizer.rules.inline.blockSkip))if(t.test(n[0])&&e.charAt(n.index-1)!==`!`)return!0;for(let t of e.matchAll(this.tokenizer.rules.inline.reflinkSearch)){let e=t[0],n=e.lastIndexOf(`[`);if(e.charAt(0)!==`!`&&Object.hasOwn(this.tokens.links,At(e.slice(n+1,-1)))&&!(n>1&&this.linkInText(e.slice(1,n-1))))return!0}return!1}inlineTokens(e,t=[]){this.tokenizer.lexer=this;let n=this.state.linkParenPossible;this.state.linkParenPossible=e.includes(`)`);try{return this.#e(e,t)}finally{this.state.linkParenPossible=n}}#e(e,t){let n=e.includes(`*`)||e.includes(`_`)||e.includes(`~`),r=n||this.options.hooks?.emStrongMask||this.tokenizer.emStrong!==Kt.prototype.emStrong||this.tokenizer.del!==Kt.prototype.del?this.#r(e):e;if(!n)return this.#t(e,r,t);Pt(this.tokenizer,r);try{return this.#t(e,r,t)}finally{Ft(this.tokenizer)}}#t(e,t,n){let r=!1,i=``,a=1/0;for(;e;){if(e.length<a)a=e.length;else{this.infiniteLoopError(e.charCodeAt(0));break}r||(i=``),r=!1;let o;if(this.options.extensions?.inline?.some(t=>(o=t.call({lexer:this},e,n))?(e=e.substring(o.raw.length),n.push(o),!0):!1))continue;if((o=this.tokenizer.escape(e))||(o=this.tokenizer.tag(e))||(o=this.tokenizer.link(e))){e=e.substring(o.raw.length),n.push(o);continue}if(o=this.tokenizer.reflink(e,this.tokens.links)){e=e.substring(o.raw.length);let t=n.at(-1);o.type===`text`&&t?.type===`text`?(t.raw+=o.raw,t.text+=o.text):n.push(o);continue}let s=e[0];if(s===`*`||s===`_`){let a=t.length-e.length;if(It(this.tokenizer,t,s)<=a){let t=1;for(;t<e.length&&e.charCodeAt(t)===s.charCodeAt(0);)t++;let a=e.substring(0,t),o=n.at(-1);o?.type===`text`&&!o.escaped?(o.raw+=a,o.text+=a):n.push({type:`text`,raw:a,text:a,escaped:!1}),e=e.substring(t),i=s,r=!0;continue}}else if(s===`~`){let a=t.length-e.length;if(Lt(this.tokenizer,t)<=a){let t=1;for(;t<e.length&&e.charCodeAt(t)===126;)t++;let a=e.substring(0,t),o=n.at(-1);o?.type===`text`&&!o.escaped?(o.raw+=a,o.text+=a):n.push({type:`text`,raw:a,text:a,escaped:!1}),e=e.substring(t),i=s,r=!0;continue}}if((o=this.tokenizer.emStrong(e,t,i))||(o=this.tokenizer.codespan(e))||(o=this.tokenizer.br(e))||(o=this.tokenizer.del(e,t,i))||(o=this.tokenizer.autolink(e))||!this.state.inLink&&(o=this.tokenizer.url(e))){e=e.substring(o.raw.length),n.push(o);continue}let c=e;if(this.options.extensions?.startInline){let t=1/0,n=e.slice(1),r;this.options.extensions.startInline.forEach(e=>{r=e.call({lexer:this},n),typeof r==`number`&&r>=0&&(t=Math.min(t,r))}),t<1/0&&t>=0&&(c=e.substring(0,t+1))}if(o=this.tokenizer.inlineText(c)){e=e.substring(o.raw.length),o.raw.slice(-1)!==`_`&&(i=o.raw.slice(-1)),r=!0;let t=n.at(-1);t?.type===`text`?(t.raw+=o.raw,t.text+=o.text):n.push(o)}else if(e){this.infiniteLoopError(e.charCodeAt(0));break}}return n}#n(e){let{blockSkip:t,tag:n,autolink:r}=this.tokenizer.rules.inline,i=``,a=0,o;for(t.lastIndex=0;o=t.exec(e);){let s=o.index+(o[2]?o[2].length:0),c=o.index+o[0].length;if(e.charAt(s)===`<`){let i=e.slice(s),a=n.exec(i)||r.exec(i);if(!a){t.lastIndex=s+1;continue}c=s+a[0].length,t.lastIndex=c}i+=e.slice(a,s)+`[`+`a`.repeat(c-s-2)+`]`,a=c}return i+e.slice(a)}#r(e){let t=e;if(this.tokens.links&&e.includes(`[`)){let e=this.tokenizer.rules.inline.reflinkSearch,n=t=>{let r=t.lastIndexOf(`[`);if(!Object.hasOwn(this.tokens.links,At(t.slice(r+1,-1))))return t;if(r>1&&t.charAt(0)!==`!`){let i=t.slice(1,r-1);if(this.linkInText(i))return`[`+i.replace(e,n)+`][`+`a`.repeat(t.length-r-2)+`]`}return`[`+`a`.repeat(t.length-2)+`]`};t=t.replace(e,n)}return t=t.replace(this.tokenizer.rules.inline.anyPunctuationOutsideCode,(e,t,n)=>n?`+`.repeat(e.length):t?t+e.slice(t.length,-t.length).replace(/`/g,`+`)+t:e),t=this.#n(t),t=this.options.hooks?.emStrongMask?.call({lexer:this},t)??t,t}infiniteLoopError(e){let t=`Infinite loop on byte: `+e;if(this.options.silent)console.error(t);else throw Error(t)}};function Jt(e){return e.map(e=>e.type===`codespan`||e.type===`escape`?{...e,text:wt(e.text,!0)}:`tokens`in e&&e.tokens?{...e,tokens:Jt(e.tokens)}:e)}var Yt=class{options;parser;constructor(e){this.options=e||S}space(e){return``}code({text:e,lang:t,escaped:n}){let r=(t||``).match(O.notSpaceStart)?.[0],i=e?e.replace(O.endingNewline,``)+`
`:``;return r?`<pre><code class="language-`+wt(r)+`">`+(n?i:wt(i,!0))+`</code></pre>
`:`<pre><code>`+(n?i:wt(i,!0))+`</code></pre>
`}blockquote({tokens:e}){return`<blockquote>
${this.parser.parse(e)}</blockquote>
`}html({text:e}){return e}def(e){return``}heading({tokens:e,depth:t}){return`<h${t}>${this.parser.parseInline(e)}</h${t}>
`}hr(e){return`<hr>
`}list(e){let t=e.ordered,n=e.start,r=``;for(let t=0;t<e.items.length;t++){let n=e.items[t];r+=this.listitem(n)}let i=t?`ol`:`ul`,a=t&&n!==1?` start="`+n+`"`:``;return`<`+i+a+`>
`+r+`</`+i+`>
`}listitem(e){return`<li>${this.parser.parse(e.tokens)}</li>
`}checkbox({checked:e}){return`<input `+(e?`checked="" `:``)+`disabled="" type="checkbox"> `}paragraph({tokens:e}){return`<p>${this.parser.parseInline(e)}</p>
`}table(e){let t=``,n=``;for(let t=0;t<e.header.length;t++)n+=this.tablecell(e.header[t]);t+=this.tablerow({text:n});let r=``;for(let t=0;t<e.rows.length;t++){let i=e.rows[t];n=``;for(let e=0;e<i.length;e++)n+=this.tablecell(i[e]);r+=this.tablerow({text:n})}return r&&=`<tbody>${r}</tbody>`,`<table>
<thead>
`+t+`</thead>
`+r+`</table>
`}tablerow({text:e}){return`<tr>
${e}</tr>
`}tablecell(e){let t=this.parser.parseInline(e.tokens),n=e.header?`th`:`td`;return(e.align?`<${n} align="${e.align}">`:`<${n}>`)+t+`</${n}>
`}strong({tokens:e}){return`<strong>${this.parser.parseInline(e)}</strong>`}em({tokens:e}){return`<em>${this.parser.parseInline(e)}</em>`}codespan({text:e}){return`<code>${wt(e,!0)}</code>`}br(e){return`<br>`}del({tokens:e}){return`<del>${this.parser.parseInline(e)}</del>`}link({href:e,title:t,text:n,tokens:r,autolink:i}){let a=i?wt(n,!0):this.parser.parseInline(r),o=Et(e);if(o===null)return a;e=wt(o,i);let s=`<a href="`+e+`"`;return t&&(s+=` title="`+wt(t)+`"`),s+=`>`+a+`</a>`,s}image({href:e,title:t,text:n,tokens:r}){r&&(n=this.parser.parseInline(Jt(r),this.parser.textRenderer));let i=Et(e);if(i===null)return wt(n);e=i;let a=`<img src="${wt(e)}" alt="${wt(n)}"`;return t&&(a+=` title="${wt(t)}"`),a+=`>`,a}text(e){return`tokens`in e&&e.tokens?this.parser.parseInline(e.tokens):`escaped`in e&&e.escaped?e.text:wt(e.text)}},Xt=class{parser;strong({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}em({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}codespan({text:e}){return e}del({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}html({text:e}){return e}text({text:e}){return e}link({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}image({text:e,tokens:t}){return t?this.parser.parseInline(t,this):e}br(){return`
`}checkbox({raw:e}){return e}},Zt=class e{options;renderer;textRenderer;constructor(e){this.options=e||S,this.options.renderer=this.options.renderer||new Yt,this.renderer=this.options.renderer,this.renderer.options=this.options,this.renderer.parser=this,this.textRenderer=new Xt,this.textRenderer.parser=this}static parse(t,n){return new e(n).parse(t)}static parseInline(t,n){return new e(n).parseInline(t)}parse(e){this.renderer.parser=this;let t=``;for(let n=0;n<e.length;n++){let r=e[n],i=this.options.extensions?.renderers;if(i&&Object.hasOwn(i,r.type)&&i[r.type]){let e=r,n=i[e.type].call({parser:this},e);if(n!==!1||![`space`,`hr`,`heading`,`code`,`table`,`blockquote`,`list`,`checkbox`,`html`,`def`,`paragraph`,`text`].includes(e.type)){t+=n===!1?``:n??``;continue}}let a=r;switch(a.type){case`space`:t+=this.renderer.space(a);break;case`hr`:t+=this.renderer.hr(a);break;case`heading`:t+=this.renderer.heading(a);break;case`code`:t+=this.renderer.code(a);break;case`table`:t+=this.renderer.table(a);break;case`blockquote`:t+=this.renderer.blockquote(a);break;case`list`:t+=this.renderer.list(a);break;case`checkbox`:t+=this.renderer.checkbox(a);break;case`html`:t+=this.renderer.html(a);break;case`def`:t+=this.renderer.def(a);break;case`paragraph`:t+=this.renderer.paragraph(a);break;case`text`:t+=this.renderer.text(a);break;default:{let e=`Token with "`+a.type+`" type was not found.`;if(this.options.silent)return console.error(e),``;throw Error(e)}}}return t}parseInline(e,t=this.renderer){this.renderer.parser=this;let n=``;for(let r=0;r<e.length;r++){let i=e[r],a=this.options.extensions?.renderers;if(a&&Object.hasOwn(a,i.type)&&a[i.type]){let e=a[i.type].call({parser:this},i);if(e!==!1||![`escape`,`html`,`link`,`image`,`checkbox`,`strong`,`em`,`codespan`,`br`,`del`,`text`].includes(i.type)){n+=e===!1?``:e??``;continue}}let o=i;switch(o.type){case`escape`:n+=t.text(o);break;case`html`:n+=t.html(o);break;case`link`:n+=t.link(o);break;case`image`:n+=t.image(o);break;case`checkbox`:n+=t.checkbox(o);break;case`strong`:n+=t.strong(o);break;case`em`:n+=t.em(o);break;case`codespan`:n+=t.codespan(o);break;case`br`:n+=t.br(o);break;case`del`:n+=t.del(o);break;case`text`:n+=t.text(o);break;default:{let e=`Token with "`+o.type+`" type was not found.`;if(this.options.silent)return console.error(e),``;throw Error(e)}}}return n}},Qt=class{options;block;constructor(e){this.options=e||S}static passThroughHooks=new Set([`preprocess`,`postprocess`,`processAllTokens`,`emStrongMask`]);static passThroughHooksRespectAsync=new Set([`preprocess`,`postprocess`,`processAllTokens`]);preprocess(e){return e}postprocess(e){return e}processAllTokens(e){return e}emStrongMask(e){return e}provideLexer(e=this.block){return e?qt.lex:qt.lexInline}provideParser(e=this.block){return e?Zt.parse:Zt.parseInline}};function $t(e,t){if(Array.isArray(t))for(let n=0;n<t.length;n++)e.push(t[n]);else e.push(t)}var en=class{defaults=x();options=this.setOptions;parse=this.parseMarkdown(!0);parseInline=this.parseMarkdown(!1);Parser=Zt;Renderer=Yt;TextRenderer=Xt;Lexer=qt;Tokenizer=Kt;Hooks=Qt;constructor(...e){this.use(...e)}walkTokens(e,t){let n=[];for(let r of e)switch($t(n,t.call(this,r)),r.type){case`table`:{let e=r;for(let r of e.header)$t(n,this.walkTokens(r.tokens,t));for(let r of e.rows)for(let e of r)$t(n,this.walkTokens(e.tokens,t));break}case`list`:{let e=r;$t(n,this.walkTokens(e.items,t));break}default:{let e=r;this.defaults.extensions?.childTokens?.[e.type]?this.defaults.extensions.childTokens[e.type].forEach(r=>{if(e[r]){let i=e[r].flat(1/0);$t(n,this.walkTokens(i,t))}}):e.tokens&&$t(n,this.walkTokens(e.tokens,t))}}return n}use(...e){let t=this.defaults.extensions||{renderers:Object.create(null),childTokens:Object.create(null)};return e.forEach(e=>{let n={...e};if(n.async=this.defaults.async||n.async||!1,e.extensions&&(e.extensions.forEach(e=>{if(!e.name)throw Error(`extension name required`);if(`renderer`in e){let n=t.renderers[e.name];n?t.renderers[e.name]=function(...t){let r=e.renderer.apply(this,t);return r===!1&&(r=n.apply(this,t)),r}:t.renderers[e.name]=e.renderer}if(`tokenizer`in e){if(!e.level||e.level!==`block`&&e.level!==`inline`)throw Error(`extension level must be 'block' or 'inline'`);let n=t[e.level];n?n.unshift(e.tokenizer):t[e.level]=[e.tokenizer],e.start&&(e.level===`block`?t.startBlock?t.startBlock.push(e.start):t.startBlock=[e.start]:e.level===`inline`&&(t.startInline?t.startInline.push(e.start):t.startInline=[e.start]))}`childTokens`in e&&e.childTokens&&(t.childTokens[e.name]=e.childTokens)}),n.extensions=t),e.renderer){let t=this.defaults.renderer||new Yt(this.defaults);for(let n in e.renderer){if(!(n in t))throw Error(`renderer '${n}' does not exist`);if([`options`,`parser`].includes(n))continue;let r=n,i=e.renderer[r],a=t[r];t[r]=(...e)=>{let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n===!1?``:n??``}}n.renderer=t}if(e.tokenizer){let t=this.defaults.tokenizer||new Kt(this.defaults);for(let n in e.tokenizer){if(!(n in t))throw Error(`tokenizer '${n}' does not exist`);if([`options`,`rules`,`lexer`].includes(n))continue;let r=n,i=e.tokenizer[r],a=t[r];t[r]=(...e)=>{let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n}}n.tokenizer=t}if(e.hooks){let t=this.defaults.hooks||new Qt;for(let n in e.hooks){if(!(n in t))throw Error(`hook '${n}' does not exist`);if([`options`,`block`].includes(n))continue;let r=n,i=e.hooks[r],a=t[r];t[r]=Qt.passThroughHooks.has(n)?e=>{if(t.options.async&&Qt.passThroughHooksRespectAsync.has(n))return(async()=>{let n=await i.call(t,e);return a.call(t,n)})();let r=i.call(t,e);return a.call(t,r)}:(...e)=>{if(t.options.async)return(async()=>{let n=await i.apply(t,e);return n===!1&&(n=await a.apply(t,e)),n})();let n=i.apply(t,e);return n===!1&&(n=a.apply(t,e)),n}}n.hooks=t}if(e.walkTokens){let t=this.defaults.walkTokens,r=e.walkTokens;n.walkTokens=function(e){let n=[];return $t(n,r.call(this,e)),t&&$t(n,t.call(this,e)),n}}this.defaults={...this.defaults,...n}}),this}setOptions(e){return this.defaults={...this.defaults,...e},this}lexer(e,t){return qt.lex(e,t??this.defaults)}parser(e,t){return Zt.parse(e,t??this.defaults)}parseMarkdown(e){return(t,n)=>{let r={...n},i={...this.defaults,...r},a=this.onError(!!i.silent,!!i.async);if(this.defaults.async===!0&&r.async===!1)return a(Error(`marked(): The async option was set to true by an extension. Remove async: false from the parse options object to return a Promise.`));if(typeof t>`u`||t===null)return a(Error(`marked(): input parameter is undefined or null`));if(typeof t!=`string`)return a(Error(`marked(): input parameter is of type `+Object.prototype.toString.call(t)+`, string expected`));if(i.hooks&&(i.hooks.options=i,i.hooks.block=e),i.async)return(async()=>{let n=i.hooks?await i.hooks.preprocess(t):t,r=await(i.hooks?await i.hooks.provideLexer(e):e?qt.lex:qt.lexInline)(n,i),a=i.hooks?await i.hooks.processAllTokens(r):r;i.walkTokens&&await Promise.all(this.walkTokens(a,i.walkTokens));let o=await(i.hooks?await i.hooks.provideParser(e):e?Zt.parse:Zt.parseInline)(a,i);return i.hooks?await i.hooks.postprocess(o):o})().catch(a);try{i.hooks&&(t=i.hooks.preprocess(t));let n=(i.hooks?i.hooks.provideLexer(e):e?qt.lex:qt.lexInline)(t,i);i.hooks&&(n=i.hooks.processAllTokens(n)),i.walkTokens&&this.walkTokens(n,i.walkTokens);let r=(i.hooks?i.hooks.provideParser(e):e?Zt.parse:Zt.parseInline)(n,i);return i.hooks&&(r=i.hooks.postprocess(r)),r}catch(e){return a(e)}}}onError(e,t){return n=>{if(n.message+=`
Please report this to https://github.com/markedjs/marked.`,e){let e=`<p>An error occurred:</p><pre>`+wt(n.message+``,!0)+`</pre>`;return t?Promise.resolve(e):e}if(t)return Promise.reject(n);throw n}}},tn=new en;function nn(e,t){return tn.parse(e,t)}nn.options=nn.setOptions=function(e){return tn.setOptions(e),nn.defaults=tn.defaults,C(nn.defaults),nn},nn.getDefaults=x,nn.defaults=S;function rn(...e){return tn.use(...e),nn.defaults=tn.defaults,C(nn.defaults),nn}nn.use=rn,nn.walkTokens=function(e,t){return tn.walkTokens(e,t)},nn.parseInline=tn.parseInline,nn.Parser=Zt,nn.parser=Zt.parse,nn.Renderer=Yt,nn.TextRenderer=Xt,nn.Lexer=qt,nn.lexer=qt.lex,nn.Tokenizer=Kt,nn.Hooks=Qt,nn.parse=nn,nn.options,nn.setOptions,nn.walkTokens,nn.parseInline,Zt.parse,qt.lex;function an(e,t){this.v=e,this.k=t}function on(e,t){(t==null||t>e.length)&&(t=e.length);for(var n=0,r=Array(t);n<t;n++)r[n]=e[n];return r}function sn(e){if(Array.isArray(e))return e}function cn(e,t){var n=e==null?null:typeof Symbol<`u`&&e[Symbol.iterator]||e[`@@iterator`];if(n!=null){var r,i,a,o,s=[],c=!0,l=!1;try{if(a=(n=n.call(e)).next,t===0){if(Object(n)!==n)return;c=!1}else for(;!(c=(r=a.call(n)).done)&&(s.push(r.value),s.length!==t);c=!0);}catch(e){l=!0,i=e}finally{try{if(!c&&n.return!=null&&(o=n.return(),Object(o)!==o))return}finally{if(l)throw i}}return s}}function ln(){throw TypeError(`Invalid attempt to destructure non-iterable instance.
In order to be iterable, non-array objects must have a [Symbol.iterator]() method.`)}function un(e,t){return sn(e)||cn(e,t)||dn(e,t)||ln()}function dn(e,t){if(e){if(typeof e==`string`)return on(e,t);var n={}.toString.call(e).slice(8,-1);return n===`Object`&&e.constructor&&(n=e.constructor.name),n===`Map`||n===`Set`?Array.from(e):n===`Arguments`||/^(?:Ui|I)nt(?:8|16|32)(?:Clamped)?Array$/.test(n)?on(e,t):void 0}}function fn(e){var t,n;function r(t,n){try{var a=e[t](n),o=a.value,s=o instanceof an;Promise.resolve(s?o.v:o).then(function(n){if(s){var c=t===`return`&&o.k?t:`next`;if(!o.k||n.done)return r(c,n);n=e[c](n).value}i(!!a.done,n)},function(e){r(`throw`,e)})}catch(e){i(2,e)}}function i(e,i){e===2?t.reject(i):t.resolve({value:i,done:e}),(t=t.next)?r(t.key,t.arg):n=null}this._invoke=function(e,i){return new Promise(function(a,o){var s={key:e,arg:i,resolve:a,reject:o,next:null};n?n=n.next=s:(t=n=s,r(e,i))})},typeof e.return!=`function`&&(this.return=void 0)}fn.prototype[typeof Symbol==`function`&&Symbol.asyncIterator||`@@asyncIterator`]=function(){return this},fn.prototype.next=function(e){return this._invoke(`next`,e)},fn.prototype.throw=function(e){return this._invoke(`throw`,e)},fn.prototype.return=function(e){return this._invoke(`return`,e)};var pn=Object.entries,mn=Object.keys,hn=Object.setPrototypeOf,gn=Object.isFrozen,_n=Object.getPrototypeOf,vn=Object.getOwnPropertyDescriptor,yn=Object.freeze,bn=Object.seal,xn=Object.create,Sn=typeof Reflect<`u`&&Reflect,Cn=Sn.apply,wn=Sn.construct;yn||=function(e){return e},bn||=function(e){return e},Cn||=function(e,t){var n=[...arguments].slice(2);return e.apply(t,n)},wn||=function(e){return new e(...[...arguments].slice(1))};var Tn=er(Array.prototype.forEach),En=er(Array.prototype.lastIndexOf),Dn=er(Array.prototype.pop),On=er(Array.prototype.push),kn=er(Array.prototype.slice),An=er(Array.prototype.splice),jn=Array.isArray,Mn=tr(Set),Nn=er(Set.prototype.add),Pn=er(Set.prototype.has),Fn=er(Set.prototype.delete),In=tr(Map),Ln=er(Map.prototype.get),Rn=er(Map.prototype.set),zn=er(String.prototype.toLowerCase),Bn=er(String.prototype.toString),Vn=er(String.prototype.match),Hn=er(String.prototype.replace),Un=er(String.prototype.indexOf),Wn=er(String.prototype.trim),Gn=er(Number.prototype.toString),Kn=er(Boolean.prototype.toString),qn=typeof BigInt>`u`?null:er(BigInt.prototype.toString),Jn=typeof Symbol>`u`?null:er(Symbol.prototype.toString),Yn=er(Object.prototype.hasOwnProperty),Xn=er(Object.prototype.toString),Zn=RegExp.prototype.test,Qn=function(e,t){return e instanceof RegExp&&(e.lastIndex=0),Cn(Zn,e,[t])},$n=tr(TypeError);function er(e){return function(t){var n=[...arguments].slice(1);return Cn(e,t,n)}}function tr(e){return function(){return wn(e,[...arguments])}}function M(e,t){let n=arguments.length>2&&arguments[2]!==void 0?arguments[2]:zn;if(hn&&hn(e,null),!jn(t))return e;let r=t.length;for(;r--;){let i=t[r];if(typeof i==`string`){let e=n(i);e!==i&&(gn(t)||(t[r]=e),i=e)}e[i]=!0}return e}function nr(e){for(let t=0;t<e.length;t++)Yn(e,t)||(e[t]=null);return e}function rr(e){let t=xn(null);for(let r of pn(e)){var n=un(r,2);let i=n[0],a=n[1];Yn(e,i)&&(t[i]=jn(a)?nr(a):a&&typeof a==`object`&&a.constructor===Object?rr(a):a)}return t}function ir(e){let t=xn(null),n=mn(e),r=n.length;for(;r--;)t[n[r]]=e[n[r]];return t}function ar(e){switch(typeof e){case`string`:return e;case`number`:return Gn(e);case`boolean`:return Kn(e);case`bigint`:return qn?qn(e):`0`;case`symbol`:return Jn?Jn(e):`Symbol()`;case`undefined`:return Xn(e);case`function`:case`object`:{if(e===null)return Xn(e);let t=e,n=or(t,`toString`);if(typeof n==`function`){let e=n(t);return typeof e==`string`?e:Xn(e)}return Xn(e)}default:return Xn(e)}}function or(e,t){for(;e!==null;){let n=vn(e,t);if(n){if(n.get)return er(n.get);if(typeof n.value==`function`)return er(n.value)}e=_n(e)}function n(){return null}return n}function sr(e,t){for(;e!==null;){let n=vn(e,t);if(n)return n.get?er(n.get):null;e=_n(e)}return null}function cr(e){if(!e)return!1;try{return Qn(e,``),!0}catch{return!1}}var lr=yn(`a.abbr.acronym.address.area.article.aside.audio.b.bdi.bdo.big.blink.blockquote.body.br.button.canvas.caption.center.cite.code.col.colgroup.content.data.datalist.dd.decorator.del.details.dfn.dialog.dir.div.dl.dt.element.em.fieldset.figcaption.figure.font.footer.form.h1.h2.h3.h4.h5.h6.head.header.hgroup.hr.html.i.img.input.ins.kbd.label.legend.li.main.map.mark.marquee.menu.menuitem.meter.nav.nobr.ol.optgroup.option.output.p.picture.pre.progress.q.rp.rt.ruby.s.samp.search.section.select.shadow.slot.small.source.spacer.span.strike.strong.style.sub.summary.sup.table.tbody.td.template.textarea.tfoot.th.thead.time.tr.track.tt.u.ul.var.video.wbr`.split(`.`)),ur=yn(`svg.a.altglyph.altglyphdef.altglyphitem.animatecolor.animatemotion.animatetransform.circle.clippath.defs.desc.ellipse.filter.font.g.glyph.glyphref.hkern.image.line.lineargradient.marker.mask.metadata.mpath.path.pattern.polygon.polyline.radialgradient.rect.stop.style.switch.symbol.text.textpath.title.tref.tspan.view.vkern`.split(`.`)),dr=yn([`feBlend`,`feColorMatrix`,`feComponentTransfer`,`feComposite`,`feConvolveMatrix`,`feDiffuseLighting`,`feDisplacementMap`,`feDistantLight`,`feDropShadow`,`feFlood`,`feFuncA`,`feFuncB`,`feFuncG`,`feFuncR`,`feGaussianBlur`,`feImage`,`feMerge`,`feMergeNode`,`feMorphology`,`feOffset`,`fePointLight`,`feSpecularLighting`,`feSpotLight`,`feTile`,`feTurbulence`]),fr=yn([`animate`,`color-profile`,`cursor`,`discard`,`font-face`,`font-face-format`,`font-face-name`,`font-face-src`,`font-face-uri`,`foreignobject`,`hatch`,`hatchpath`,`mesh`,`meshgradient`,`meshpatch`,`meshrow`,`missing-glyph`,`script`,`set`,`solidcolor`,`unknown`,`use`]),pr=yn(`math.menclose.merror.mfenced.mfrac.mglyph.mi.mlabeledtr.mmultiscripts.mn.mo.mover.mpadded.mphantom.mroot.mrow.ms.mspace.msqrt.mstyle.msub.msup.msubsup.mtable.mtd.mtext.mtr.munder.munderover.mprescripts`.split(`.`)),mr=yn([`maction`,`maligngroup`,`malignmark`,`mlongdiv`,`mscarries`,`mscarry`,`msgroup`,`mstack`,`msline`,`msrow`,`semantics`,`annotation`,`annotation-xml`,`mprescripts`,`none`]),hr=yn([`#text`]),gr=yn(`accept.action.align.alt.autocapitalize.autocomplete.autopictureinpicture.autoplay.background.bgcolor.border.capture.cellpadding.cellspacing.checked.cite.class.clear.color.cols.colspan.command.commandfor.controls.controlslist.coords.crossorigin.datetime.decoding.default.dir.disabled.disablepictureinpicture.disableremoteplayback.download.draggable.enctype.enterkeyhint.exportparts.face.for.headers.height.hidden.high.href.hreflang.id.inert.inputmode.integrity.ismap.kind.label.lang.list.loading.loop.low.max.maxlength.media.method.min.minlength.multiple.muted.name.nonce.noshade.novalidate.nowrap.open.optimum.part.pattern.placeholder.playsinline.popover.popovertarget.popovertargetaction.poster.preload.pubdate.radiogroup.readonly.rel.required.rev.reversed.role.rows.rowspan.spellcheck.scope.selected.shape.size.sizes.slot.span.srclang.start.src.srcset.step.style.summary.tabindex.title.translate.type.usemap.valign.value.width.wrap.xmlns`.split(`.`)),_r=yn(`accent-height.accumulate.additive.alignment-baseline.amplitude.ascent.attributename.attributetype.azimuth.basefrequency.baseline-shift.begin.bias.by.class.clip.clippathunits.clip-path.clip-rule.color.color-interpolation.color-interpolation-filters.color-profile.color-rendering.cx.cy.d.dx.dy.diffuseconstant.direction.display.divisor.dominant-baseline.dur.edgemode.elevation.end.exponent.fill.fill-opacity.fill-rule.filter.filterunits.flood-color.flood-opacity.font-family.font-size.font-size-adjust.font-stretch.font-style.font-variant.font-weight.fx.fy.g1.g2.glyph-name.glyphref.gradientunits.gradienttransform.height.href.id.image-rendering.in.in2.intercept.k.k1.k2.k3.k4.kerning.keypoints.keysplines.keytimes.lang.lengthadjust.letter-spacing.kernelmatrix.kernelunitlength.lighting-color.local.marker-end.marker-mid.marker-start.markerheight.markerunits.markerwidth.maskcontentunits.maskunits.max.mask.mask-type.media.method.mode.min.name.numoctaves.offset.operator.opacity.order.orient.orientation.origin.overflow.paint-order.path.pathlength.patterncontentunits.patterntransform.patternunits.pointer-events.points.preservealpha.preserveaspectratio.primitiveunits.r.rx.ry.radius.refx.refy.repeatcount.repeatdur.restart.result.rotate.scale.seed.shape-rendering.slope.specularconstant.specularexponent.spreadmethod.startoffset.stddeviation.stitchtiles.stop-color.stop-opacity.stroke-dasharray.stroke-dashoffset.stroke-linecap.stroke-linejoin.stroke-miterlimit.stroke-opacity.stroke.stroke-width.style.surfacescale.systemlanguage.tabindex.tablevalues.targetx.targety.transform.transform-origin.text-anchor.text-decoration.text-orientation.text-rendering.textlength.type.u1.u2.unicode.values.vector-effect.viewbox.visibility.version.vert-adv-y.vert-origin-x.vert-origin-y.width.word-spacing.wrap.writing-mode.xchannelselector.ychannelselector.x.x1.x2.xmlns.y.y1.y2.z.zoomandpan`.split(`.`)),vr=yn(`accent.accentunder.align.bevelled.close.columnalign.columnlines.columnspacing.columnspan.denomalign.depth.dir.display.displaystyle.encoding.fence.frame.height.href.id.largeop.length.linethickness.lquote.lspace.mathbackground.mathcolor.mathsize.mathvariant.maxsize.minsize.movablelimits.notation.numalign.open.rowalign.rowlines.rowspacing.rowspan.rspace.rquote.scriptlevel.scriptminsize.scriptsizemultiplier.selection.separator.separators.stretchy.subscriptshift.supscriptshift.symmetric.voffset.width.xmlns`.split(`.`)),yr=yn([`xlink:href`,`xml:id`,`xlink:title`,`xml:space`,`xmlns:xlink`]),br=bn(/{{[\w\W]*|^[\w\W]*}}/g),xr=bn(/<%[\w\W]*|^[\w\W]*%>/g),Sr=bn(/\${[\w\W]*/g),Cr=bn(/{{|}}|\${|<%|%>/),wr=bn(/[^\t\n\f\r ]/),Tr=bn(/\u0000/g),Er=bn(/^data-[\-\w.\u00B7-\uFFFF]+$/),Dr=bn(/^aria-[\-\w]+$/),Or=bn(/^(?:(?:(?:f|ht)tps?|mailto|tel|callto|sms|cid|xmpp|matrix):|[^a-z]|[a-z+.\-]+(?:[^a-z+.\-:]|$))/i),kr=bn(/^(?:\w+script|data):/i),Ar=bn(/[\u0000-\u0020\u00A0\u1680\u180E\u2000-\u2029\u205F\u3000]/g),jr=bn(/^html$/i),Mr=bn(/^[a-z][.\w]*(-[.\w]+)+$/i),Nr=bn(/<[/\w!]/g),Pr=bn(/<[/\w]/g),Fr=bn(/<[/\w]|^-?>|--!?>|<!-$/g),Ir=bn(/<\/no(script|embed|frames)/i),Lr=bn(/\/>/i),Rr=bn(/((--!?|])>)|<\/(style|script|title|xmp|textarea|noscript|iframe|noembed|noframes)/i),zr=bn(/^[\r\n\t ]+/),Br={element:1,text:3,processingInstruction:7,comment:8,document:9,documentFragment:11},Vr=yn(M({},[`style`,`script`,`xmp`,`iframe`,`noembed`,`noframes`,`plaintext`,`noscript`])),Hr=yn(M({},[`textarea`,`title`])),Ur=yn(M({},[`area`,`base`,`basefont`,`bgsound`,`br`,`col`,`embed`,`frame`,`hr`,`img`,`input`,`keygen`,`link`,`meta`,`param`,`source`,`track`,`wbr`])),Wr=function(){return typeof window>`u`?null:window},Gr=function(e,t){if(typeof e!=`object`||typeof e.createPolicy!=`function`)return null;let n=null,r=`data-tt-policy-suffix`;t&&t.hasAttribute(r)&&(n=t.getAttribute(r));let i=`dompurify`+(n?`#`+n:``);try{return e.createPolicy(i,{createHTML(e){return e},createScriptURL(e){return e}})}catch{return console.warn(`TrustedTypes policy `+i+` could not be created.`),null}},Kr=function(){return{afterSanitizeAttributes:[],afterSanitizeElements:[],afterSanitizeShadowDOM:[],beforeSanitizeAttributes:[],beforeSanitizeElements:[],beforeSanitizeShadowDOM:[],uponSanitizeAttribute:[],uponSanitizeElement:[],uponSanitizeShadowNode:[]}},qr=function(e,t,n,r){return Yn(e,t)&&jn(e[t])?M(r.base?ir(r.base):{},e[t],r.transform):n},Jr=function(e,t,n){let r=Yn(e,t)?e[t]:void 0;return r&&typeof r==`object`?rr(r):n};function Yr(){let e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:Wr(),t=e=>Yr(e);if(t.version=`3.5.0`,t.removed=[],!e||!e.document||e.document.nodeType!==Br.document||!e.Element)return t.isSupported=!1,t;let n=e.document,r=n,i=r.currentScript,a=e.HTMLTemplateElement,o=e.Node,s=e.Element,c=e.NodeFilter,l=e.DOMParser,u=e.trustedTypes,d=s.prototype,f=or(d,`cloneNode`),p=or(d,`remove`),m=or(d,`removeChild`),h=or(d,`removeAttributeNode`),g=or(d,`nextSibling`),_=or(d,`childNodes`),v=or(d,`parentNode`),y=or(d,`shadowRoot`),b=or(d,`attributes`),ee=o&&o.prototype?or(o.prototype,`nodeType`):null,x=o&&o.prototype?or(o.prototype,`nodeName`):null,S=o&&o.prototype?or(o.prototype,`ownerDocument`):null,C=function(e){return ee?ee(e):e.nodeType},w=function(e){return x?x(e):e.nodeName},T=sr(d,`namespaceURI`),E=function(e){return T?T(e):e.namespaceURI},te=function(e){return C(e)===Br.element?b(e):null};if(typeof a==`function`){let e=n.createElement(`template`);e.content&&e.content.ownerDocument&&(n=e.content.ownerDocument)}let D,O=``,ne,k=!1,re=0,A=function(){if(re>0)throw $n(`A configured TRUSTED_TYPES_POLICY callback (createHTML or createScriptURL) must not call DOMPurify.sanitize, as that causes infinite recursion. Do not pass a policy whose callbacks wrap DOMPurify as TRUSTED_TYPES_POLICY; see the "DOMPurify and Trusted Types" section of the README.`)},ie=function(e){A(),re++;try{return D.createHTML(e)}finally{re--}},ae=function(e){return D&&We?ie(e):e},oe=function(e){A(),re++;try{return D.createScriptURL(e)}finally{re--}},se=function(){return k||=(ne=Gr(u,i),!0),ne},ce=n,le=ce.implementation,ue=ce.createNodeIterator,de=ce.createDocumentFragment,fe=ce.getElementsByTagName,pe=r.importNode,me=Kr();t.isSupported=typeof pn==`function`&&typeof v==`function`&&le&&le.createHTMLDocument!==void 0;let he=br,ge=xr,_e=Sr,ve=Er,ye=Dr,be=kr,xe=Ar,Se=Mr,Ce=Or,j=null,we=M({},[...lr,...ur,...dr,...pr,...hr]),Te=null,Ee=M({},[...gr,..._r,...vr,...yr]),De=null,Oe=null,ke=null,Ae=Object.seal(xn(null,{tagCheck:{writable:!0,configurable:!1,enumerable:!0,value:null},attributeCheck:{writable:!0,configurable:!1,enumerable:!0,value:null}})),je=!0,Me=!0,Ne=!1,Pe=!0,Fe=!1,Ie=!0,Le=!1,Re=!1,ze=null,Be=null,Ve=!1,He=!1,Ue=!1,We=!1,Ge=!0,Ke=!1,qe=`user-content-`,Je=!0,Ye=!1,Xe=null,Ze=null,Qe=!1,$e=null,et=M({},`annotation-xml.audio.colgroup.desc.foreignobject.head.iframe.math.mi.mn.mo.ms.mtext.noembed.noframes.noscript.plaintext.script.selectedcontent.style.svg.template.thead.title.video.xmp`.split(`.`)),tt=null,nt=M({},[`audio`,`video`,`img`,`source`,`image`,`track`]),rt=null,it=M({},[`alt`,`class`,`for`,`id`,`label`,`name`,`pattern`,`placeholder`,`role`,`summary`,`title`,`value`,`style`,`xmlns`]),at=`http://www.w3.org/1998/Math/MathML`,ot=`http://www.w3.org/2000/svg`,st=`http://www.w3.org/1999/xhtml`,ct=st,lt=!1,ut=null,dt=M({},[at,ot,st],Bn),ft=yn(M({},[`mi`,`mo`,`mn`,`ms`,`mtext`])),pt=null,mt=yn(M({},[`annotation-xml`])),ht=null,gt=yn(xn(null)),_t=M({},[`title`,`style`,`font`,`a`,`script`]),vt=null,yt=[`application/xhtml+xml`,`text/html`],bt=null,xt=null,St=null,Ct=n.createElement(`form`),wt=function(e){return e instanceof RegExp||e instanceof Function},Tt=function(){let e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{};e&&typeof e==`object`||(e={}),e=rr(e),vt=yt.indexOf(e.PARSER_MEDIA_TYPE)===-1?`text/html`:e.PARSER_MEDIA_TYPE,bt=vt===`application/xhtml+xml`?Bn:zn,j=qr(e,`ALLOWED_TAGS`,we,{transform:bt}),Te=qr(e,`ALLOWED_ATTR`,Ee,{transform:bt}),ut=qr(e,`ALLOWED_NAMESPACES`,dt,{transform:Bn}),rt=qr(e,`ADD_URI_SAFE_ATTR`,it,{transform:bt,base:it}),tt=qr(e,`ADD_DATA_URI_TAGS`,nt,{transform:bt,base:nt}),$e=qr(e,`FORBID_CONTENTS`,et,{transform:bt}),Oe=qr(e,`FORBID_TAGS`,xn(null),{transform:bt}),ke=qr(e,`FORBID_ATTR`,xn(null),{transform:bt}),Qe=Yn(e,`USE_PROFILES`)?e.USE_PROFILES&&typeof e.USE_PROFILES==`object`?rr(e.USE_PROFILES):e.USE_PROFILES:!1,je=e.ALLOW_ARIA_ATTR!==!1,Me=e.ALLOW_DATA_ATTR!==!1,Ne=e.ALLOW_UNKNOWN_PROTOCOLS||!1,Pe=e.ALLOW_SELF_CLOSE_IN_ATTR!==!1,Fe=e.SAFE_FOR_TEMPLATES||!1,Ie=e.SAFE_FOR_XML!==!1,Le=e.WHOLE_DOCUMENT||!1,He=e.RETURN_DOM||!1,Ue=e.RETURN_DOM_FRAGMENT||!1,We=e.RETURN_TRUSTED_TYPE||!1,Ve=e.FORCE_BODY||!1,Ge=e.SANITIZE_DOM!==!1,Ke=e.SANITIZE_NAMED_PROPS||!1,Je=e.KEEP_CONTENT!==!1,Ye=e.IN_PLACE||!1,Ce=cr(e.ALLOWED_URI_REGEXP)?e.ALLOWED_URI_REGEXP:Or,ct=typeof e.NAMESPACE==`string`?e.NAMESPACE:st,pt=Jr(e,`MATHML_TEXT_INTEGRATION_POINTS`,ft),ht=Jr(e,`HTML_INTEGRATION_POINTS`,mt);let t=Jr(e,`CUSTOM_ELEMENT_HANDLING`,gt);if(De=xn(null),Yn(t,`tagNameCheck`)&&wt(t.tagNameCheck)&&(De.tagNameCheck=t.tagNameCheck),Yn(t,`attributeNameCheck`)&&wt(t.attributeNameCheck)&&(De.attributeNameCheck=t.attributeNameCheck),Yn(t,`allowCustomizedBuiltInElements`)&&typeof t.allowCustomizedBuiltInElements==`boolean`&&(De.allowCustomizedBuiltInElements=t.allowCustomizedBuiltInElements),bn(De),Fe&&(Me=!1),Ue&&(He=!0),Qe&&((Yn(e,`ALLOWED_TAGS`)||Yn(e,`ALLOWED_ATTR`))&&typeof console<`u`&&typeof console.warn==`function`&&console.warn(`DOMPurify: USE_PROFILES overrides ALLOWED_TAGS and ALLOWED_ATTR. Do not use these options together.`),j=M({},hr),Te=xn(null),Qe.html===!0&&(M(j,lr),M(Te,gr)),Qe.svg===!0&&(M(j,ur),M(Te,_r),M(Te,yr)),Qe.svgFilters===!0&&(M(j,dr),M(Te,_r),M(Te,yr)),Qe.mathMl===!0&&(M(j,pr),M(Te,vr),M(Te,yr))),Ae.tagCheck=null,Ae.attributeCheck=null,Yn(e,`ADD_TAGS`)&&(typeof e.ADD_TAGS==`function`?Ae.tagCheck=e.ADD_TAGS:jn(e.ADD_TAGS)&&(j===we&&(j=ir(j)),M(j,e.ADD_TAGS,bt))),Yn(e,`ADD_ATTR`)&&(typeof e.ADD_ATTR==`function`?Ae.attributeCheck=e.ADD_ATTR:jn(e.ADD_ATTR)&&(Te===Ee&&(Te=ir(Te)),M(Te,e.ADD_ATTR,bt))),Yn(e,`ADD_FORBID_CONTENTS`)&&jn(e.ADD_FORBID_CONTENTS)&&($e===et&&($e=ir($e)),M($e,e.ADD_FORBID_CONTENTS,bt)),Je&&(j[`#text`]=!0),Le&&M(j,[`html`,`head`,`body`]),j.table&&(j.tbody=!0,delete Oe.tbody),e.TRUSTED_TYPES_POLICY){if(typeof e.TRUSTED_TYPES_POLICY.createHTML!=`function`)throw $n(`TRUSTED_TYPES_POLICY configuration option must provide a "createHTML" hook.`);if(typeof e.TRUSTED_TYPES_POLICY.createScriptURL!=`function`)throw $n(`TRUSTED_TYPES_POLICY configuration option must provide a "createScriptURL" hook.`);let t=D;D=e.TRUSTED_TYPES_POLICY;try{O=ie(``)}catch(e){throw D=t,e}}else e.TRUSTED_TYPES_POLICY===null?(D=void 0,O=``):(D===void 0&&(D=se()),D&&typeof O==`string`&&(O=ie(``)));xt=yn(e)},Et=M({},[...ur,...dr,...fr]),Dt=M({},[...pr,...mr]),Ot=function(e,t,n){return t===st?e===`svg`:t===at?e===`svg`&&(n===`annotation-xml`||pt[n]):!!Et[e]},kt=function(e,t,n){return t===st?e===`math`:t===ot?e===`math`&&ht[n]:!!Dt[e]},At=function(e,t,n){return t===ot&&!ht[n]||t===at&&!pt[n]?!1:!Dt[e]&&(_t[e]||!Et[e])},jt=function(e){let t=E(e),n=zn(w(e)),r=v(e),i=ct,a=`template`;return r&&C(r)===Br.element&&(i=E(r),a=zn(w(r))),ut[t]?t===ot?Ot(n,i,a):t===at?kt(n,i,a):t===st?At(n,i,a):vt===`application/xhtml+xml`:!1},Mt=function(e){On(t.removed,{element:e}),Kt(e);try{v(e).removeChild(e)}catch{if(p(e),!v(e))throw $n(`a node selected for removal could not be detached from its tree and cannot be safely returned; refusing to sanitize in place`)}},Nt=function(e,t,n){try{h(e,t)}catch{try{e.removeAttribute(n)}catch{}}},Pt=function(e){Rt(e);let t=_(e);t&&Tn(kn(t),t=>{try{m(e,t)}catch{}}),C(e)===Br.element&&It(e,!1)},Ft=function(e,n,r){if(!r)try{r=n.getAttributeNode(e)}catch{r=null}if(On(t.removed,{attribute:r||null,from:n}),r)Nt(n,r,e);else try{n.removeAttribute(e)}catch{}if(e===`is`){if(He||Ue)try{Mt(n)}catch{}else try{n.setAttribute(e,``)}catch{}}},It=function(e,t){let n=b(e);if(n)for(let r=n.length-1;r>=0;--r){let i=n[r],a=i&&i.name;typeof a==`string`&&!(t&&Te[bt(a)])&&Nt(e,i,a)}},Lt=function(e,t){let n=arguments.length>2&&arguments[2]!==void 0&&arguments[2],r=[e];for(;r.length>0;){let e=r.pop();if(t(e)===!1)continue;if(n&&C(e)===Br.element){let t=y(e);an(t)&&r.push(t)}let i=_(e);if(i)for(let e=i.length-1;e>=0;--e)r.push(i[e])}},Rt=function(e){Lt(e,e=>{C(e)===Br.element&&It(e,!0)})},zt=function(e){let t=[];return Lt(e,e=>{t.push(e)},!0),t},Bt=function(e,t){let n=Mn();Tn(zt(e),e=>{C(e)===Br.element&&Nn(n,e)}),Tn(t,e=>{C(e)===Br.element&&!Pn(n,e)&&It(e,!0)})},Vt=function(e,n){let r=!1;return Tn(t.removed,t=>{t.element&&(r||=t.element===e,Rt(t.element))}),Bt(e,n),r},Ht=function(e,t){Pt(e),Vt(e,t)},Ut=function(e,t){let n=Xe,r=null,i=()=>(r||(r=Mn(),Tn(t,e=>{Nn(r,e)})),r);for(let t=0;;t++){let r=zt(e),a=[e],o=!1;if(Tn(r,e=>{C(e)===Br.documentFragment?On(a,e):!o&&!Pn(n,e)&&(o=Pn(i(),e))}),!o)return;if(t>=8)throw $n(`the tree kept changing during in-place sanitization; refusing to return it`);Tn(a,(t,n)=>{Wt(t,n>0,e,i())})}},Wt=function(e,t,n,r){let i=Xt(e),a;for(;a=i.nextNode();)Pn(r,a)&&!Pn(Xe,a)&&(t&&sn(me.uponSanitizeShadowNode,a,null),Kn(a,n))},Gt=function(e){if(!Xe)return;Nn(Xe,e);let t=Ln(Ze,e);if(t!==void 0){if(t>=8)throw $n(`the tree kept changing during in-place sanitization; refusing to return it`);Rn(Ze,e,t+1)}},Kt=function(e){Xe&&(Fn(Xe,e),Ln(Ze,e)===void 0&&Rn(Ze,e,0))},qt=function(e,t){return Ie?e===`patchsrc`||e===`for`&&t!==`label`&&t!==`output`:!1},Jt=function(e){Ie&&Lt(e,e=>{let t=C(e);if(t===Br.processingInstruction||t===Br.comment&&Qn(Pr,e.data)){try{p(e)}catch{}return!1}if(t===Br.element){let t=e,n=bt(w(e));try{t.hasAttribute&&t.hasAttribute(`patchsrc`)&&t.removeAttribute(`patchsrc`),t.hasAttribute&&t.hasAttribute(`for`)&&qt(`for`,n)&&t.removeAttribute(`for`)}catch{}}return!0})},Yt=function(e){let t=null,r=null;if(Ve)e=`<remove></remove>`+e;else{let t=Vn(e,zr);r=t&&t[0]}vt===`application/xhtml+xml`&&ct===st&&(e=`<html xmlns="http://www.w3.org/1999/xhtml"><head></head><body>`+e+`</body></html>`);let i=D?ie(e):e;if(ct===st)try{t=new l().parseFromString(i,vt)}catch{}if(!t||!t.documentElement){t=le.createDocument(ct,`template`,null);try{t.documentElement.innerHTML=lt?O:i}catch{}}let a=t.body||t.documentElement;return e&&r&&a.insertBefore(n.createTextNode(r),a.childNodes[0]||null),ct===st?fe.call(t,Le?`html`:`body`)[0]:Le?t.documentElement:a},Xt=function(e){let t=arguments.length>1&&arguments[1]!==void 0&&arguments[1],n=S?S(e):e.ownerDocument;return ue.call(n||e,e,(t?0:c.SHOW_ELEMENT)|c.SHOW_COMMENT|c.SHOW_TEXT|c.SHOW_PROCESSING_INSTRUCTION|c.SHOW_CDATA_SECTION,null)},Zt=function(e){return e=Hn(e,he,` `),e=Hn(e,ge,` `),e=Hn(e,_e,` `),e},Qt=function(e){tn(e);let t=e.querySelectorAll?.call(e,`template`);t&&Tn(t,e=>{an(e.content)&&Qt(e.content)})},$t=M({},[`caption`,`colgroup`,`col`,`thead`,`tbody`,`tfoot`,`tr`,`td`,`th`,`style`,`script`,`template`]),en=function(e){if(vt===`application/xhtml+xml`)return;let t=e.querySelectorAll?.call(e,`table,tbody,thead,tfoot,tr,colgroup`);t&&t.length!==0&&Tn(t,t=>{Tn(kn(_(t)),n=>{let r=C(n);if(!(r===Br.text?Qn(wr,n.data):r===Br.element&&!$t[zn(w(n))]))return;let i=t;for(;i&&zn(w(i))!==`table`;)i=i===e?null:v(i);let a=i&&i!==e?v(i):null;if(a)try{a.insertBefore(n,i)}catch{}})})},tn=function(e){en(e),e.normalize();let t=Xt(e,!0),n=null,r=t.nextNode();for(;r;){let e=r.data;if(Qn(Tr,e)&&(e=Hn(e,Tr,``),r.data=e),Qn(Cr,e)&&(e=Zt(e),r.data=e),e&&C(r)===Br.text){if(n){let t=n.data;Qn(Cr,t[t.length-1]+e[0])&&(n.data=Zt(t+e[0]))}n=r}r=t.nextNode()}},nn=function(e){let t=x?x(e):null;return typeof t!=`string`||bt(t)!==`form`?!1:typeof e.nodeName!=`string`||typeof e.textContent!=`string`||typeof e.removeChild!=`function`||e.attributes!==b(e)||typeof e.removeAttribute!=`function`||typeof e.removeAttributeNode!=`function`||typeof e.getAttributeNode!=`function`||typeof e.setAttribute!=`function`||typeof e.namespaceURI!=`string`||typeof e.insertBefore!=`function`||typeof e.hasChildNodes!=`function`||e.nodeType!==ee(e)||e.childNodes!==_(e)},rn=function(e){if(!ee||typeof e!=`object`||!e)return null;try{let t=ee(e);return typeof t==`number`?t:null}catch{return null}},an=function(e){return rn(e)===Br.documentFragment},on=function(e){return rn(e)!==null};function sn(e,n,r){e.length!==0&&Tn(e,e=>{e.call(t,n,r,xt)})}let cn=function(e,t){let n=!!Ur[t],r=!!Vr[t];return!n&&!r&&!Hr[t]||E(e)!==st?!1:n?e.hasChildNodes():on(e.firstElementChild)?!0:r&&typeof e.textContent==`string`&&Qn(Nr,e.textContent)},ln=function(e,t,n){return!!(Ie&&n===Br.element&&e.hasChildNodes()&&!on(e.firstElementChild)&&Qn(Nr,e.textContent)&&Qn(Nr,e.innerHTML)||Ie&&n===Br.element&&cn(e,t)||n===Br.processingInstruction||Ie&&n===Br.comment&&Qn(Fr,e.data))},un=function(e,t){return e instanceof RegExp?Qn(e,t):e instanceof Function&&!!e(t,...[...arguments].slice(2))},dn=function(e,t,n){if(!Oe[t]&&vn(t)&&un(De.tagNameCheck,t))return!1;if(Je&&!$e[t]&&!$e[zn(t)]){let t=v(e),r=_(e);if(r&&t){let i=r.length;for(let a=i-1;a>=0;--a){let i=e===n?f(r[a],!0):r[a];t.insertBefore(i,g(e))}}}return Mt(e),!0},fn=function(e,t,n,r){return e.length===0?t:t===n||t===r?ir(t):t},mn=function(e,t){return e===t||v(e)!==null?!1:(Ye&&Rt(e),Kt(e),!0)},hn=function(e,n){if(Gt(e),sn(me.beforeSanitizeElements,e,null),mn(e,n))return!0;if(nn(e))return Mt(e),!0;let r=bt(w(e)),i=C(e);if(j=fn(me.uponSanitizeElement,j,we,ze),sn(me.uponSanitizeElement,e,{tagName:r,allowedTags:j}),mn(e,n))return!0;if(ln(e,r,i))return Mt(e),!0;if((Oe[r]||!(Ae.tagCheck instanceof Function&&Ae.tagCheck(r))&&!j[r])&&dn(e,r,n))return!0;if(i===Br.element&&!jt(e)||(r===`noscript`||r===`noembed`||r===`noframes`)&&Qn(Ir,e.innerHTML))return Mt(e),!0;if(Fe&&i===Br.text){let n=e.textContent,r=Zt(n);n!==r&&(On(t.removed,{element:e.cloneNode()}),e.textContent=r)}return sn(me.afterSanitizeElements,e,null),mn(e,n)},gn=function(e,t,r){if(ke[t]||qt(t,e)||Ge&&(t===`id`||t===`name`)&&(r in n||r in Ct))return!1;let i=Te[t]||Ae.attributeCheck instanceof Function&&Ae.attributeCheck(t,e);if(Me&&Qn(ve,t)||je&&Qn(ye,t))return!0;if(!i)return vn(e)&&un(De.tagNameCheck,e)&&un(De.attributeNameCheck,t,e)||t===`is`&&De.allowCustomizedBuiltInElements&&un(De.tagNameCheck,r);if(rt[t])return!0;let a=Hn(r,xe,``);return Qn(Ce,a)||(t===`src`||t===`xlink:href`||t===`href`)&&e!==`script`&&Un(r,`data:`)===0&&tt[e]||Ne&&!Qn(be,a)?!0:!r},_n=M({},[`annotation-xml`,`color-profile`,`font-face`,`font-face-format`,`font-face-name`,`font-face-src`,`font-face-uri`,`missing-glyph`]),vn=function(e){return!_n[zn(e)]&&Qn(Se,e)},Sn=function(e,t,n,r){if(D&&typeof u==`object`&&typeof u.getAttributeType==`function`&&!n)switch(u.getAttributeType(e,t)){case`TrustedHTML`:return ie(r);case`TrustedScriptURL`:return oe(r)}return r},Cn=function(e,t,n,r){try{return n?e.setAttributeNS(n,t,r):e.setAttribute(t,r),!nn(e)||(Mt(e),!1)}catch{return Ft(t,e),!1}},wn=function(e,t){return Ie&&Qn(Rr,t)?!0:zn(e)===`attributename`&&Un(t,`href`)!==-1},Gn=function(e,n){if(sn(me.beforeSanitizeAttributes,e,null),mn(e,n))return;let r=te(e);if(!r||nn(e))return;Te=fn(me.uponSanitizeAttribute,Te,Ee,Be);let i={attrName:``,attrValue:``,keepAttr:!0,allowedAttributes:Te,forceKeepAttr:void 0},a=r.length,o=bt(w(e));for(;a--;){let n=r[a];if(!n)continue;let s=n.name,c=n.namespaceURI,l=n.value,u=bt(s),d=l,f=s===`value`?d:Wn(d),p=!1;i.attrName=u,i.attrValue=f,i.keepAttr=!0,i.forceKeepAttr=void 0,sn(me.uponSanitizeAttribute,e,i),f=i.attrValue,Ke&&(u===`id`||u===`name`)&&Un(f,qe)!==0&&(Ft(s,e,n),f=qe+f,p=!0),wn(s,f)?Ft(s,e,n):i.forceKeepAttr||(i.keepAttr?!Pe&&Qn(Lr,f)?Ft(s,e,n):(Fe&&(f=Zt(f)),gn(o,u,f)?(f=Sn(o,u,c,f),f!==d&&Cn(e,s,c,f)&&p&&Dn(t.removed)):Ft(s,e,n)):Ft(s,e,n))}sn(me.afterSanitizeAttributes,e,null),mn(e,n)},Kn=function(e,t){hn(e,t),Gn(e,t),an(e.content)&&qn(e.content)},qn=function(e){let t=null,n=Xt(e);for(sn(me.beforeSanitizeShadowDOM,e,null);t=n.nextNode();)if(sn(me.uponSanitizeShadowNode,t,null),Kn(t,e),C(t)===Br.element){let e=y(t);an(e)&&(Jn(e),qn(e))}Fe&&tn(e),sn(me.afterSanitizeShadowDOM,e,null)},Jn=function(e){let t=[{node:e,shadow:null}];for(;t.length>0;){let e=t.pop();if(e.shadow){qn(e.shadow);continue}let n=e.node,r=C(n)===Br.element,i=_(n);if(i)for(let e=i.length-1;e>=0;--e)t.push({node:i[e],shadow:null});if(r){let e=x?x(n):null;if(typeof e==`string`&&bt(e)===`template`){let e=n.content;an(e)&&t.push({node:e,shadow:null})}}if(r){let e=y(n);an(e)&&t.push({node:null,shadow:e},{node:e,shadow:null})}}},Xn=function(e){let n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},i=null,a=null,o=null,s=null;if(lt=!e,lt&&(e=`<!-->`),typeof e!=`string`&&!on(e)&&(e=ar(e),typeof e!=`string`))throw $n(`dirty is not a string, aborting`);if(!t.isSupported)return e;Re?(j=ze,Te=Be):Tt(n),St=xt,t.removed=[];let c=Ye&&typeof e!=`string`&&on(e),l=[],u=Xe,d=Ze;if(c){Jt(e),l=zt(e);let t=w(e);if(typeof t==`string`){let n=bt(t);if(!j[n]||Oe[n])throw Ht(e,l),$n(`root node is forbidden and cannot be sanitized in-place`)}if(nn(e))throw Ht(e,l),$n(`root node is clobbered and cannot be sanitized in-place`);Xe=Mn(),Ze=In()}else if(on(e))i=Yt(`<!---->`),a=i.ownerDocument.importNode(e,!0),a.nodeType===Br.element&&a.nodeName===`BODY`||a.nodeName===`HTML`?i=a:i.appendChild(a),Jn(i);else{if(!He&&!Fe&&!Le&&e.indexOf(`<`)===-1)return ae(e);if(i=Yt(e),!i)return He?null:We?O:``}i&&Ve&&Mt(i.firstChild);let f=c?e:i;try{c&&Jn(e);let t=Xt(f);for(;o=t.nextNode();)Kn(o,f);c&&Ut(e,l)}catch(t){throw c&&Ht(e,l),t}finally{Xe=u,Ze=d}if(c){if(Vt(e,l))throw $n(`a node selected for removal could not be safely returned; refusing to sanitize in place`);return Fe&&Qt(e),e}if(He){if(Fe&&Qt(i),Ue)for(s=de.call(i.ownerDocument);i.firstChild;)s.appendChild(i.firstChild);else s=i;return(Te.shadowroot||Te.shadowrootmode)&&(s=pe.call(r,s,!0)),s}Fe&&tn(i);let p=Le?i.outerHTML:i.innerHTML;return Le&&j[`!doctype`]&&i.ownerDocument&&i.ownerDocument.doctype&&i.ownerDocument.doctype.name&&Qn(jr,i.ownerDocument.doctype.name)&&(p=`<!DOCTYPE `+i.ownerDocument.doctype.name+`>
`+p),ae(p)};return t.sanitize=function(e){let n=arguments.length>1&&arguments[1]!==void 0?arguments[1]:{},r=St,i=j,a=Te,o=t.removed;St=null;try{return Xn(e,n)}finally{St=r,r&&(Re||Tt(r),j=i,Te=a,t.removed=o)}},t.setConfig=function(){let e=arguments.length>0&&arguments[0]!==void 0?arguments[0]:{};Tt(e),Re=!0,ze=j,Be=Te},t.clearConfig=function(){xt=null,Re=!1,ze=null,Be=null,D=ne,O=``},t.isValidAttribute=function(e,t,n){xt||Tt({});let r=bt(e),i=bt(t);return typeof n==`string`&&(wn(t,n)||!Pe&&Qn(Lr,n))?!1:gn(r,i,n)},t.addHook=function(e,t){typeof t==`function`&&Yn(me,e)&&On(me[e],t)},t.removeHook=function(e,t){if(Yn(me,e)){if(t!==void 0){let n=En(me[e],t);return n===-1?void 0:An(me[e],n,1)[0]}return Dn(me[e])}},t.removeHooks=function(e){Yn(me,e)&&(me[e]=[])},t.removeAllHooks=function(){me=Kr()},t}var Xr=Yr(),N=class e extends Error{constructor(t,n){var r=`KaTeX parse error: `+t,i,a,o=n&&n.loc;if(o&&o.start<=o.end){var s=o.lexer.input;i=o.start,a=o.end,i===s.length?r+=` at end of input: `:r+=` at position `+(i+1)+`: `;var c=s.slice(i,a).replace(/[^]/g,`$&̲`),l=i>15?`…`+s.slice(i-15,i):s.slice(0,i),u=a+15<s.length?s.slice(a,a+15)+`…`:s.slice(a);r+=l+c+u}super(r),this.name=`ParseError`,this.position=void 0,this.length=void 0,this.rawMessage=void 0,Object.setPrototypeOf(this,e.prototype),this.position=i,i!=null&&a!=null&&(this.length=a-i),this.rawMessage=t}},Zr=/([A-Z])/g,Qr=e=>e.replace(Zr,`-$1`).toLowerCase(),$r={"&":`&amp;`,">":`&gt;`,"<":`&lt;`,'"':`&quot;`,"'":`&#x27;`},ei=/[&><"']/g,ti=e=>String(e).replace(ei,e=>$r[e]),ni=e=>e.type===`ordgroup`||e.type===`color`?e.body.length===1?ni(e.body[0]):e:e.type===`font`?ni(e.body):e,ri=new Set([`mathord`,`textord`,`atom`]),ii=e=>ri.has(ni(e).type),ai=e=>{var t=/^[\x00-\x20]*([^\\/#?]*?)(:|&#0*58|&#x0*3a|&colon)/i.exec(e);return t?t[2]!==`:`||!/^[a-zA-Z][a-zA-Z0-9+\-.]*$/.test(t[1])?null:t[1].toLowerCase():`_relative`},oi={displayMode:{type:`boolean`,description:`Render math in display mode, which puts the math in display style (so \\int and \\sum are large, for example), and centers the math on the page on its own line.`,cli:`-d, --display-mode`},output:{type:{enum:[`htmlAndMathml`,`html`,`mathml`]},description:`Determines the markup language of the output.`,cli:`-F, --format <type>`},leqno:{type:`boolean`,description:`Render display math in leqno style (left-justified tags).`},fleqn:{type:`boolean`,description:`Render display math flush left.`},throwOnError:{type:`boolean`,default:!0,cli:`-t, --no-throw-on-error`,cliDescription:`Render errors (in the color given by --error-color) instead of throwing a ParseError exception when encountering an error.`},errorColor:{type:`string`,default:`#cc0000`,cli:`-c, --error-color <color>`,cliDescription:`A color string given in the format 'rgb' or 'rrggbb' (no #). This option determines the color of errors rendered by the -t option.`,cliProcessor:e=>`#`+e},macros:{type:`object`,cli:`-m, --macro <def>`,cliDescription:`Define custom macro of the form '\\foo:expansion' (use multiple -m arguments for multiple macros).`,cliDefault:[],cliProcessor:(e,t)=>(t.push(e),t)},minRuleThickness:{type:`number`,description:"Specifies a minimum thickness, in ems, for fraction lines, `\\sqrt` top lines, `{array}` vertical lines, `\\hline`, `\\hdashline`, `\\underline`, `\\overline`, and the borders of `\\fbox`, `\\boxed`, and `\\fcolorbox`.",processor:e=>Math.max(0,e),cli:`--min-rule-thickness <size>`,cliProcessor:parseFloat},colorIsTextColor:{type:`boolean`,description:`Makes \\color behave like LaTeX's 2-argument \\textcolor, instead of LaTeX's one-argument \\color mode change.`,cli:`-b, --color-is-text-color`},strict:{type:[{enum:[`warn`,`ignore`,`error`]},`boolean`,`function`],description:`Turn on strict / LaTeX faithfulness mode, which throws an error if the input uses features that are not supported by LaTeX.`,cli:`-S, --strict`,cliDefault:!1},trust:{type:[`boolean`,`function`],description:`Trust the input, enabling all HTML features such as \\url.`,cli:`-T, --trust`},maxSize:{type:`number`,default:1/0,description:`If non-zero, all user-specified sizes, e.g. in \\rule{500em}{500em}, will be capped to maxSize ems. Otherwise, elements and spaces can be arbitrarily large`,processor:e=>Math.max(0,e),cli:`-s, --max-size <n>`,cliProcessor:parseInt},maxExpand:{type:`number`,default:1e3,description:`Limit the number of macro expansions to the specified number, to prevent e.g. infinite macro loops. If set to Infinity, the macro expander will try to fully expand as in LaTeX.`,processor:e=>Math.max(0,e),cli:`-e, --max-expand <n>`,cliProcessor:e=>e===`Infinity`?1/0:parseInt(e)},globalGroup:{type:`boolean`,cli:!1}};function si(e){if(typeof e!=`string`)return e.enum[0];switch(e){case`boolean`:return!1;case`string`:return``;case`number`:return 0;case`object`:return{};default:throw Error(`Unexpected schema type; settings must declare an explicit default.`)}}function ci(e){return Object.prototype.hasOwnProperty.call(e,`default`)&&e.default!==void 0?e.default:si(Array.isArray(e.type)?e.type[0]:e.type)}function li(e,t,n,r){var i=Object.prototype.hasOwnProperty.call(n,t)?n[t]:void 0,a=Object.prototype.hasOwnProperty.call(r,`processor`)?r.processor:void 0;e[t]=i===void 0?ci(r):a?a(i):i}var ui=class{constructor(e){e===void 0&&(e={}),this.displayMode=void 0,this.output=void 0,this.leqno=void 0,this.fleqn=void 0,this.throwOnError=void 0,this.errorColor=void 0,this.macros=void 0,this.minRuleThickness=void 0,this.colorIsTextColor=void 0,this.strict=void 0,this.trust=void 0,this.maxSize=void 0,this.maxExpand=void 0,this.globalGroup=void 0,e||={};for(var t of Object.keys(oi)){var n=oi[t];n&&li(this,t,e,n)}}isTrusted(e){if(`url`in e&&e.url&&!e.protocol){var t=ai(e.url);if(t==null)return!1;e.protocol=t}return!!(typeof this.trust==`function`?this.trust(e):this.trust)}},di=class{constructor(e,t,n){this.id=void 0,this.size=void 0,this.cramped=void 0,this.id=e,this.size=t,this.cramped=n}sup(){return bi[xi[this.id]]}sub(){return bi[Si[this.id]]}fracNum(){return bi[Ci[this.id]]}fracDen(){return bi[wi[this.id]]}cramp(){return bi[Ti[this.id]]}text(){return bi[Ei[this.id]]}isTight(){return this.size>=2}},fi=0,pi=1,mi=2,hi=3,gi=4,_i=5,vi=6,yi=7,bi=[new di(fi,0,!1),new di(pi,0,!0),new di(mi,1,!1),new di(hi,1,!0),new di(gi,2,!1),new di(_i,2,!0),new di(vi,3,!1),new di(yi,3,!0)],xi=[gi,_i,gi,_i,vi,yi,vi,yi],Si=[_i,_i,_i,_i,yi,yi,yi,yi],Ci=[mi,hi,gi,_i,vi,yi,vi,yi],wi=[hi,hi,_i,_i,yi,yi,yi,yi],Ti=[pi,pi,hi,hi,_i,_i,yi,yi],Ei=[fi,pi,mi,hi,mi,hi,mi,hi],P={DISPLAY:bi[fi],TEXT:bi[mi],SCRIPT:bi[gi],SCRIPTSCRIPT:bi[vi]},Di=[{name:`latin`,blocks:[[256,591],[768,879]]},{name:`cyrillic`,blocks:[[1024,1279]]},{name:`armenian`,blocks:[[1328,1423]]},{name:`brahmic`,blocks:[[2304,4255]]},{name:`georgian`,blocks:[[4256,4351]]},{name:`cjk`,blocks:[[12288,12543],[19968,40879],[65280,65376]]},{name:`hangul`,blocks:[[44032,55215]]}];function Oi(e){for(var t=0;t<Di.length;t++)for(var n=Di[t],r=0;r<n.blocks.length;r++){var i=n.blocks[r];if(e>=i[0]&&e<=i[1])return n.name}return null}var ki=[];Di.forEach(e=>e.blocks.forEach(e=>ki.push(...e)));function Ai(e){for(var t=0;t<ki.length;t+=2)if(e>=ki[t]&&e<=ki[t+1])return!0;return!1}var ji=e=>e+` `+e,Mi=80,Ni=function(e,t){return`M95,`+(622+e+t)+`
c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14
c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54
c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10
s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429
c69,-144,104.5,-217.7,106.5,-221
l`+e/2.075+` -`+e+`
c5.3,-9.3,12,-14,20,-14
H400000v`+(40+e)+`H845.2724
s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7
c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z
M`+(834+e)+` `+t+`h400000v`+(40+e)+`h-400000z`},Pi=function(e,t){return`M263,`+(601+e+t)+`c0.7,0,18,39.7,52,119
c34,79.3,68.167,158.7,102.5,238c34.3,79.3,51.8,119.3,52.5,120
c340,-704.7,510.7,-1060.3,512,-1067
l`+e/2.084+` -`+e+`
c4.7,-7.3,11,-11,19,-11
H40000v`+(40+e)+`H1012.3
s-271.3,567,-271.3,567c-38.7,80.7,-84,175,-136,283c-52,108,-89.167,185.3,-111.5,232
c-22.3,46.7,-33.8,70.3,-34.5,71c-4.7,4.7,-12.3,7,-23,7s-12,-1,-12,-1
s-109,-253,-109,-253c-72.7,-168,-109.3,-252,-110,-252c-10.7,8,-22,16.7,-34,26
c-22,17.3,-33.3,26,-34,26s-26,-26,-26,-26s76,-59,76,-59s76,-60,76,-60z
M`+(1001+e)+` `+t+`h400000v`+(40+e)+`h-400000z`},Fi=function(e,t){return`M983 `+(10+e+t)+`
l`+e/3.13+` -`+e+`
c4,-6.7,10,-10,18,-10 H400000v`+(40+e)+`
H1013.1s-83.4,268,-264.1,840c-180.7,572,-277,876.3,-289,913c-4.7,4.7,-12.7,7,-24,7
s-12,0,-12,0c-1.3,-3.3,-3.7,-11.7,-7,-25c-35.3,-125.3,-106.7,-373.3,-214,-744
c-10,12,-21,25,-33,39s-32,39,-32,39c-6,-5.3,-15,-14,-27,-26s25,-30,25,-30
c26.7,-32.7,52,-63,76,-91s52,-60,52,-60s208,722,208,722
c56,-175.3,126.3,-397.3,211,-666c84.7,-268.7,153.8,-488.2,207.5,-658.5
c53.7,-170.3,84.5,-266.8,92.5,-289.5z
M`+(1001+e)+` `+t+`h400000v`+(40+e)+`h-400000z`},Ii=function(e,t){return`M424,`+(2398+e+t)+`
c-1.3,-0.7,-38.5,-172,-111.5,-514c-73,-342,-109.8,-513.3,-110.5,-514
c0,-2,-10.7,14.3,-32,49c-4.7,7.3,-9.8,15.7,-15.5,25c-5.7,9.3,-9.8,16,-12.5,20
s-5,7,-5,7c-4,-3.3,-8.3,-7.7,-13,-13s-13,-13,-13,-13s76,-122,76,-122s77,-121,77,-121
s209,968,209,968c0,-2,84.7,-361.7,254,-1079c169.3,-717.3,254.7,-1077.7,256,-1081
l`+e/4.223+` -`+e+`c4,-6.7,10,-10,18,-10 H400000
v`+(40+e)+`H1014.6
s-87.3,378.7,-272.6,1166c-185.3,787.3,-279.3,1182.3,-282,1185
c-2,6,-10,9,-24,9
c-8,0,-12,-0.7,-12,-2z M`+(1001+e)+` `+t+`
h400000v`+(40+e)+`h-400000z`},Li=function(e,t){return`M473,`+(2713+e+t)+`
c339.3,-1799.3,509.3,-2700,510,-2702 l`+e/5.298+` -`+e+`
c3.3,-7.3,9.3,-11,18,-11 H400000v`+(40+e)+`H1017.7
s-90.5,478,-276.2,1466c-185.7,988,-279.5,1483,-281.5,1485c-2,6,-10,9,-24,9
c-8,0,-12,-0.7,-12,-2c0,-1.3,-5.3,-32,-16,-92c-50.7,-293.3,-119.7,-693.3,-207,-1200
c0,-1.3,-5.3,8.7,-16,30c-10.7,21.3,-21.3,42.7,-32,64s-16,33,-16,33s-26,-26,-26,-26
s76,-153,76,-153s77,-151,77,-151c0.7,0.7,35.7,202,105,604c67.3,400.7,102,602.7,104,
606zM`+(1001+e)+` `+t+`h400000v`+(40+e)+`H1017.7z`},Ri=function(e){var t=e/2;return`M400000 `+e+` H0 L`+t+` 0 l65 45 L145 `+(e-80)+` H400000z`},zi=function(e,t,n){var r=n-54-t-e;return`M702 `+(e+t)+`H400000`+(40+e)+`
H742v`+r+`l-4 4-4 4c-.667.7 -2 1.5-4 2.5s-4.167 1.833-6.5 2.5-5.5 1-9.5 1
h-12l-28-84c-16.667-52-96.667 -294.333-240-727l-212 -643 -85 170
c-4-3.333-8.333-7.667-13 -13l-13-13l77-155 77-156c66 199.333 139 419.667
219 661 l218 661zM702 `+t+`H400000v`+(40+e)+`H742z`},Bi=function(e,t,n){t=1e3*t;var r=``;switch(e){case`sqrtMain`:r=Ni(t,Mi);break;case`sqrtSize1`:r=Pi(t,Mi);break;case`sqrtSize2`:r=Fi(t,Mi);break;case`sqrtSize3`:r=Ii(t,Mi);break;case`sqrtSize4`:r=Li(t,Mi);break;case`sqrtTall`:r=zi(t,Mi,n)}return r},Vi=function(e,t){switch(e){case`⎜`:return ji(`M291 0 H417 V`+t+` H291z`);case`∣`:return ji(`M145 0 H188 V`+t+` H145z`);case`∥`:return ji(`M145 0 H188 V`+t+` H145z`)+ji(`M367 0 H410 V`+t+` H367z`);case`⎟`:return ji(`M457 0 H583 V`+t+` H457z`);case`⎢`:return ji(`M319 0 H403 V`+t+` H319z`);case`⎥`:return ji(`M263 0 H347 V`+t+` H263z`);case`⎪`:return ji(`M384 0 H504 V`+t+` H384z`);case`⏐`:return ji(`M312 0 H355 V`+t+` H312z`);case`‖`:return ji(`M257 0 H300 V`+t+` H257z`)+ji(`M478 0 H521 V`+t+` H478z`);default:return``}},Hi={doubleleftarrow:`M262 157
l10-10c34-36 62.7-77 86-123 3.3-8 5-13.3 5-16 0-5.3-6.7-8-20-8-7.3
 0-12.2.5-14.5 1.5-2.3 1-4.8 4.5-7.5 10.5-49.3 97.3-121.7 169.3-217 216-28
 14-57.3 25-88 33-6.7 2-11 3.8-13 5.5-2 1.7-3 4.2-3 7.5s1 5.8 3 7.5
c2 1.7 6.3 3.5 13 5.5 68 17.3 128.2 47.8 180.5 91.5 52.3 43.7 93.8 96.2 124.5
 157.5 9.3 8 15.3 12.3 18 13h6c12-.7 18-4 18-10 0-2-1.7-7-5-15-23.3-46-52-87
-86-123l-10-10h399738v-40H218c328 0 0 0 0 0l-10-8c-26.7-20-65.7-43-117-69 2.7
-2 6-3.7 10-5 36.7-16 72.3-37.3 107-64l10-8h399782v-40z
m8 0v40h399730v-40zm0 194v40h399730v-40z`,doublerightarrow:`M399738 392l
-10 10c-34 36-62.7 77-86 123-3.3 8-5 13.3-5 16 0 5.3 6.7 8 20 8 7.3 0 12.2-.5
 14.5-1.5 2.3-1 4.8-4.5 7.5-10.5 49.3-97.3 121.7-169.3 217-216 28-14 57.3-25 88
-33 6.7-2 11-3.8 13-5.5 2-1.7 3-4.2 3-7.5s-1-5.8-3-7.5c-2-1.7-6.3-3.5-13-5.5-68
-17.3-128.2-47.8-180.5-91.5-52.3-43.7-93.8-96.2-124.5-157.5-9.3-8-15.3-12.3-18
-13h-6c-12 .7-18 4-18 10 0 2 1.7 7 5 15 23.3 46 52 87 86 123l10 10H0v40h399782
c-328 0 0 0 0 0l10 8c26.7 20 65.7 43 117 69-2.7 2-6 3.7-10 5-36.7 16-72.3 37.3
-107 64l-10 8H0v40zM0 157v40h399730v-40zm0 194v40h399730v-40z`,leftarrow:`M400000 241H110l3-3c68.7-52.7 113.7-120
 135-202 4-14.7 6-23 6-25 0-7.3-7-11-21-11-8 0-13.2.8-15.5 2.5-2.3 1.7-4.2 5.8
-5.5 12.5-1.3 4.7-2.7 10.3-4 17-12 48.7-34.8 92-68.5 130S65.3 228.3 18 247
c-10 4-16 7.7-18 11 0 8.7 6 14.3 18 17 47.3 18.7 87.8 47 121.5 85S196 441.3 208
 490c.7 2 1.3 5 2 9s1.2 6.7 1.5 8c.3 1.3 1 3.3 2 6s2.2 4.5 3.5 5.5c1.3 1 3.3
 1.8 6 2.5s6 1 10 1c14 0 21-3.7 21-11 0-2-2-10.3-6-25-20-79.3-65-146.7-135-202
 l-3-3h399890zM100 241v40h399900v-40z`,leftbrace:`M6 548l-6-6v-35l6-11c56-104 135.3-181.3 238-232 57.3-28.7 117
-45 179-50h399577v120H403c-43.3 7-81 15-113 26-100.7 33-179.7 91-237 174-2.7
 5-6 9-10 13-.7 1-7.3 1-20 1H6z`,leftbraceunder:`M0 6l6-6h17c12.688 0 19.313.3 20 1 4 4 7.313 8.3 10 13
 35.313 51.3 80.813 93.8 136.5 127.5 55.688 33.7 117.188 55.8 184.5 66.5.688
 0 2 .3 4 1 18.688 2.7 76 4.3 172 5h399450v120H429l-6-1c-124.688-8-235-61.7
-331-161C60.687 138.7 32.312 99.3 7 54L0 41V6z`,leftgroup:`M400000 80
H435C64 80 168.3 229.4 21 260c-5.9 1.2-18 0-18 0-2 0-3-1-3-3v-38C76 61 257 0
 435 0h399565z`,leftgroupunder:`M400000 262
H435C64 262 168.3 112.6 21 82c-5.9-1.2-18 0-18 0-2 0-3 1-3 3v38c76 158 257 219
 435 219h399565z`,leftharpoon:`M0 267c.7 5.3 3 10 7 14h399993v-40H93c3.3
-3.3 10.2-9.5 20.5-18.5s17.8-15.8 22.5-20.5c50.7-52 88-110.3 112-175 4-11.3 5
-18.3 3-21-1.3-4-7.3-6-18-6-8 0-13 .7-15 2s-4.7 6.7-8 16c-42 98.7-107.3 174.7
-196 228-6.7 4.7-10.7 8-12 10-1.3 2-2 5.7-2 11zm100-26v40h399900v-40z`,leftharpoonplus:`M0 267c.7 5.3 3 10 7 14h399993v-40H93c3.3-3.3 10.2-9.5
 20.5-18.5s17.8-15.8 22.5-20.5c50.7-52 88-110.3 112-175 4-11.3 5-18.3 3-21-1.3
-4-7.3-6-18-6-8 0-13 .7-15 2s-4.7 6.7-8 16c-42 98.7-107.3 174.7-196 228-6.7 4.7
-10.7 8-12 10-1.3 2-2 5.7-2 11zm100-26v40h399900v-40zM0 435v40h400000v-40z
m0 0v40h400000v-40z`,leftharpoondown:`M7 241c-4 4-6.333 8.667-7 14 0 5.333.667 9 2 11s5.333
 5.333 12 10c90.667 54 156 130 196 228 3.333 10.667 6.333 16.333 9 17 2 .667 5
 1 9 1h5c10.667 0 16.667-2 18-6 2-2.667 1-9.667-3-21-32-87.333-82.667-157.667
-152-211l-3-3h399907v-40zM93 281 H400000 v-40L7 241z`,leftharpoondownplus:`M7 435c-4 4-6.3 8.7-7 14 0 5.3.7 9 2 11s5.3 5.3 12
 10c90.7 54 156 130 196 228 3.3 10.7 6.3 16.3 9 17 2 .7 5 1 9 1h5c10.7 0 16.7
-2 18-6 2-2.7 1-9.7-3-21-32-87.3-82.7-157.7-152-211l-3-3h399907v-40H7zm93 0
v40h399900v-40zM0 241v40h399900v-40zm0 0v40h399900v-40z`,lefthook:`M400000 281 H103s-33-11.2-61-33.5S0 197.3 0 164s14.2-61.2 42.5
-83.5C70.8 58.2 104 47 142 47 c16.7 0 25 6.7 25 20 0 12-8.7 18.7-26 20-40 3.3
-68.7 15.7-86 37-10 12-15 25.3-15 40 0 22.7 9.8 40.7 29.5 54 19.7 13.3 43.5 21
 71.5 23h399859zM103 281v-40h399897v40z`,leftlinesegment:ji(`M40 281 V428 H0 V94 H40 V241 H400000 v40z`),leftbracketunder:ji(`M0 0 h120 V290 H399995 v120 H0z`),leftbracketover:ji(`M0 440 h120 V150 H399995 v-120 H0z`),leftmapsto:ji(`M40 281 V448H0V74H40V241H400000v40z`),leftToFrom:`M0 147h400000v40H0zm0 214c68 40 115.7 95.7 143 167h22c15.3 0 23
-.3 23-1 0-1.3-5.3-13.7-16-37-18-35.3-41.3-69-70-101l-7-8h399905v-40H95l7-8
c28.7-32 52-65.7 70-101 10.7-23.3 16-35.7 16-37 0-.7-7.7-1-23-1h-22C115.7 265.3
 68 321 0 361zm0-174v-40h399900v40zm100 154v40h399900v-40z`,longequal:ji(`M0 50 h400000 v40H0z m0 194h40000v40H0z`),midbrace:`M200428 334
c-100.7-8.3-195.3-44-280-108-55.3-42-101.7-93-139-153l-9-14c-2.7 4-5.7 8.7-9 14
-53.3 86.7-123.7 153-211 199-66.7 36-137.3 56.3-212 62H0V214h199568c178.3-11.7
 311.7-78.3 403-201 6-8 9.7-12 11-12 .7-.7 6.7-1 18-1s17.3.3 18 1c1.3 0 5 4 11
 12 44.7 59.3 101.3 106.3 170 141s145.3 54.3 229 60h199572v120z`,midbraceunder:`M199572 214
c100.7 8.3 195.3 44 280 108 55.3 42 101.7 93 139 153l9 14c2.7-4 5.7-8.7 9-14
 53.3-86.7 123.7-153 211-199 66.7-36 137.3-56.3 212-62h199568v120H200432c-178.3
 11.7-311.7 78.3-403 201-6 8-9.7 12-11 12-.7.7-6.7 1-18 1s-17.3-.3-18-1c-1.3 0
-5-4-11-12-44.7-59.3-101.3-106.3-170-141s-145.3-54.3-229-60H0V214z`,oiintSize1:`M512.6 71.6c272.6 0 320.3 106.8 320.3 178.2 0 70.8-47.7 177.6
-320.3 177.6S193.1 320.6 193.1 249.8c0-71.4 46.9-178.2 319.5-178.2z
m368.1 178.2c0-86.4-60.9-215.4-368.1-215.4-306.4 0-367.3 129-367.3 215.4 0 85.8
60.9 214.8 367.3 214.8 307.2 0 368.1-129 368.1-214.8z`,oiintSize2:`M757.8 100.1c384.7 0 451.1 137.6 451.1 230 0 91.3-66.4 228.8
-451.1 228.8-386.3 0-452.7-137.5-452.7-228.8 0-92.4 66.4-230 452.7-230z
m502.4 230c0-111.2-82.4-277.2-502.4-277.2s-504 166-504 277.2
c0 110 84 276 504 276s502.4-166 502.4-276z`,oiiintSize1:`M681.4 71.6c408.9 0 480.5 106.8 480.5 178.2 0 70.8-71.6 177.6
-480.5 177.6S202.1 320.6 202.1 249.8c0-71.4 70.5-178.2 479.3-178.2z
m525.8 178.2c0-86.4-86.8-215.4-525.7-215.4-437.9 0-524.7 129-524.7 215.4 0
85.8 86.8 214.8 524.7 214.8 438.9 0 525.7-129 525.7-214.8z`,oiiintSize2:`M1021.2 53c603.6 0 707.8 165.8 707.8 277.2 0 110-104.2 275.8
-707.8 275.8-606 0-710.2-165.8-710.2-275.8C311 218.8 415.2 53 1021.2 53z
m770.4 277.1c0-131.2-126.4-327.6-770.5-327.6S248.4 198.9 248.4 330.1
c0 130 128.8 326.4 772.7 326.4s770.5-196.4 770.5-326.4z`,rightarrow:`M0 241v40h399891c-47.3 35.3-84 78-110 128
-16.7 32-27.7 63.7-33 95 0 1.3-.2 2.7-.5 4-.3 1.3-.5 2.3-.5 3 0 7.3 6.7 11 20
 11 8 0 13.2-.8 15.5-2.5 2.3-1.7 4.2-5.5 5.5-11.5 2-13.3 5.7-27 11-41 14.7-44.7
 39-84.5 73-119.5s73.7-60.2 119-75.5c6-2 9-5.7 9-11s-3-9-9-11c-45.3-15.3-85
-40.5-119-75.5s-58.3-74.8-73-119.5c-4.7-14-8.3-27.3-11-40-1.3-6.7-3.2-10.8-5.5
-12.5-2.3-1.7-7.5-2.5-15.5-2.5-14 0-21 3.7-21 11 0 2 2 10.3 6 25 20.7 83.3 67
 151.7 139 205zm0 0v40h399900v-40z`,rightbrace:`M400000 542l
-6 6h-17c-12.7 0-19.3-.3-20-1-4-4-7.3-8.3-10-13-35.3-51.3-80.8-93.8-136.5-127.5
s-117.2-55.8-184.5-66.5c-.7 0-2-.3-4-1-18.7-2.7-76-4.3-172-5H0V214h399571l6 1
c124.7 8 235 61.7 331 161 31.3 33.3 59.7 72.7 85 118l7 13v35z`,rightbraceunder:`M399994 0l6 6v35l-6 11c-56 104-135.3 181.3-238 232-57.3
 28.7-117 45-179 50H-300V214h399897c43.3-7 81-15 113-26 100.7-33 179.7-91 237
-174 2.7-5 6-9 10-13 .7-1 7.3-1 20-1h17z`,rightgroup:`M0 80h399565c371 0 266.7 149.4 414 180 5.9 1.2 18 0 18 0 2 0
 3-1 3-3v-38c-76-158-257-219-435-219H0z`,rightgroupunder:`M0 262h399565c371 0 266.7-149.4 414-180 5.9-1.2 18 0 18
 0 2 0 3 1 3 3v38c-76 158-257 219-435 219H0z`,rightharpoon:`M0 241v40h399993c4.7-4.7 7-9.3 7-14 0-9.3
-3.7-15.3-11-18-92.7-56.7-159-133.7-199-231-3.3-9.3-6-14.7-8-16-2-1.3-7-2-15-2
-10.7 0-16.7 2-18 6-2 2.7-1 9.7 3 21 15.3 42 36.7 81.8 64 119.5 27.3 37.7 58
 69.2 92 94.5zm0 0v40h399900v-40z`,rightharpoonplus:`M0 241v40h399993c4.7-4.7 7-9.3 7-14 0-9.3-3.7-15.3-11
-18-92.7-56.7-159-133.7-199-231-3.3-9.3-6-14.7-8-16-2-1.3-7-2-15-2-10.7 0-16.7
 2-18 6-2 2.7-1 9.7 3 21 15.3 42 36.7 81.8 64 119.5 27.3 37.7 58 69.2 92 94.5z
m0 0v40h399900v-40z m100 194v40h399900v-40zm0 0v40h399900v-40z`,rightharpoondown:`M399747 511c0 7.3 6.7 11 20 11 8 0 13-.8 15-2.5s4.7-6.8
 8-15.5c40-94 99.3-166.3 178-217 13.3-8 20.3-12.3 21-13 5.3-3.3 8.5-5.8 9.5
-7.5 1-1.7 1.5-5.2 1.5-10.5s-2.3-10.3-7-15H0v40h399908c-34 25.3-64.7 57-92 95
-27.3 38-48.7 77.7-64 119-3.3 8.7-5 14-5 16zM0 241v40h399900v-40z`,rightharpoondownplus:`M399747 705c0 7.3 6.7 11 20 11 8 0 13-.8
 15-2.5s4.7-6.8 8-15.5c40-94 99.3-166.3 178-217 13.3-8 20.3-12.3 21-13 5.3-3.3
 8.5-5.8 9.5-7.5 1-1.7 1.5-5.2 1.5-10.5s-2.3-10.3-7-15H0v40h399908c-34 25.3
-64.7 57-92 95-27.3 38-48.7 77.7-64 119-3.3 8.7-5 14-5 16zM0 435v40h399900v-40z
m0-194v40h400000v-40zm0 0v40h400000v-40z`,righthook:`M399859 241c-764 0 0 0 0 0 40-3.3 68.7-15.7 86-37 10-12 15-25.3
 15-40 0-22.7-9.8-40.7-29.5-54-19.7-13.3-43.5-21-71.5-23-17.3-1.3-26-8-26-20 0
-13.3 8.7-20 26-20 38 0 71 11.2 99 33.5 0 0 7 5.6 21 16.7 14 11.2 21 33.5 21
 66.8s-14 61.2-42 83.5c-28 22.3-61 33.5-99 33.5L0 241z M0 281v-40h399859v40z`,rightlinesegment:ji(`M399960 241 V94 h40 V428 h-40 V281 H0 v-40z`),rightbracketunder:ji(`M399995 0 h-120 V290 H0 v120 H400000z`),rightbracketover:ji(`M399995 440 h-120 V150 H0 v-120 H399995z`),rightToFrom:`M400000 167c-70.7-42-118-97.7-142-167h-23c-15.3 0-23 .3-23
 1 0 1.3 5.3 13.7 16 37 18 35.3 41.3 69 70 101l7 8H0v40h399905l-7 8c-28.7 32
-52 65.7-70 101-10.7 23.3-16 35.7-16 37 0 .7 7.7 1 23 1h23c24-69.3 71.3-125 142
-167z M100 147v40h399900v-40zM0 341v40h399900v-40z`,twoheadleftarrow:`M0 167c68 40
 115.7 95.7 143 167h22c15.3 0 23-.3 23-1 0-1.3-5.3-13.7-16-37-18-35.3-41.3-69
-70-101l-7-8h125l9 7c50.7 39.3 85 86 103 140h46c0-4.7-6.3-18.7-19-42-18-35.3
-40-67.3-66-96l-9-9h399716v-40H284l9-9c26-28.7 48-60.7 66-96 12.7-23.333 19
-37.333 19-42h-46c-18 54-52.3 100.7-103 140l-9 7H95l7-8c28.7-32 52-65.7 70-101
 10.7-23.333 16-35.7 16-37 0-.7-7.7-1-23-1h-22C115.7 71.3 68 127 0 167z`,twoheadrightarrow:`M400000 167
c-68-40-115.7-95.7-143-167h-22c-15.3 0-23 .3-23 1 0 1.3 5.3 13.7 16 37 18 35.3
 41.3 69 70 101l7 8h-125l-9-7c-50.7-39.3-85-86-103-140h-46c0 4.7 6.3 18.7 19 42
 18 35.3 40 67.3 66 96l9 9H0v40h399716l-9 9c-26 28.7-48 60.7-66 96-12.7 23.333
-19 37.333-19 42h46c18-54 52.3-100.7 103-140l9-7h125l-7 8c-28.7 32-52 65.7-70
 101-10.7 23.333-16 35.7-16 37 0 .7 7.7 1 23 1h22c27.3-71.3 75-127 143-167z`,tilde1:`M200 55.538c-77 0-168 73.953-177 73.953-3 0-7
-2.175-9-5.437L2 97c-1-2-2-4-2-6 0-4 2-7 5-9l20-12C116 12 171 0 207 0c86 0
 114 68 191 68 78 0 168-68 177-68 4 0 7 2 9 5l12 19c1 2.175 2 4.35 2 6.525 0
 4.35-2 7.613-5 9.788l-19 13.05c-92 63.077-116.937 75.308-183 76.128
-68.267.847-113-73.952-191-73.952z`,tilde2:`M344 55.266c-142 0-300.638 81.316-311.5 86.418
-8.01 3.762-22.5 10.91-23.5 5.562L1 120c-1-2-1-3-1-4 0-5 3-9 8-10l18.4-9C160.9
 31.9 283 0 358 0c148 0 188 122 331 122s314-97 326-97c4 0 8 2 10 7l7 21.114
c1 2.14 1 3.21 1 4.28 0 5.347-3 9.626-7 10.696l-22.3 12.622C852.6 158.372 751
 181.476 676 181.476c-149 0-189-126.21-332-126.21z`,tilde3:`M786 59C457 59 32 175.242 13 175.242c-6 0-10-3.457
-11-10.37L.15 138c-1-7 3-12 10-13l19.2-6.4C378.4 40.7 634.3 0 804.3 0c337 0
 411.8 157 746.8 157 328 0 754-112 773-112 5 0 10 3 11 9l1 14.075c1 8.066-.697
 16.595-6.697 17.492l-21.052 7.31c-367.9 98.146-609.15 122.696-778.15 122.696
 -338 0-409-156.573-744-156.573z`,tilde4:`M786 58C457 58 32 177.487 13 177.487c-6 0-10-3.345
-11-10.035L.15 143c-1-7 3-12 10-13l22-6.7C381.2 35 637.15 0 807.15 0c337 0 409
 177 744 177 328 0 754-127 773-127 5 0 10 3 11 9l1 14.794c1 7.805-3 13.38-9
 14.495l-20.7 5.574c-366.85 99.79-607.3 139.372-776.3 139.372-338 0-409
 -175.236-744-175.236z`,vec:`M377 20c0-5.333 1.833-10 5.5-14S391 0 397 0c4.667 0 8.667 1.667 12 5
3.333 2.667 6.667 9 10 19 6.667 24.667 20.333 43.667 41 57 7.333 4.667 11
10.667 11 18 0 6-1 10-3 12s-6.667 5-14 9c-28.667 14.667-53.667 35.667-75 63
-1.333 1.333-3.167 3.5-5.5 6.5s-4 4.833-5 5.5c-1 .667-2.5 1.333-4.5 2s-4.333 1
-7 1c-4.667 0-9.167-1.833-13.5-5.5S337 184 337 178c0-12.667 15.667-32.333 47-59
H213l-171-1c-8.667-6-13-12.333-13-19 0-4.667 4.333-11.333 13-20h359
c-16-25.333-24-45-24-59z`,widehat1:`M529 0h5l519 115c5 1 9 5 9 10 0 1-1 2-1 3l-4 22
c-1 5-5 9-11 9h-2L532 67 19 159h-2c-5 0-9-4-11-9l-5-22c-1-6 2-12 8-13z`,widehat2:`M1181 0h2l1171 176c6 0 10 5 10 11l-2 23c-1 6-5 10
-11 10h-1L1182 67 15 220h-1c-6 0-10-4-11-10l-2-23c-1-6 4-11 10-11z`,widehat3:`M1181 0h2l1171 236c6 0 10 5 10 11l-2 23c-1 6-5 10
-11 10h-1L1182 67 15 280h-1c-6 0-10-4-11-10l-2-23c-1-6 4-11 10-11z`,widehat4:`M1181 0h2l1171 296c6 0 10 5 10 11l-2 23c-1 6-5 10
-11 10h-1L1182 67 15 340h-1c-6 0-10-4-11-10l-2-23c-1-6 4-11 10-11z`,widecheck1:`M529,159h5l519,-115c5,-1,9,-5,9,-10c0,-1,-1,-2,-1,-3l-4,-22c-1,
-5,-5,-9,-11,-9h-2l-512,92l-513,-92h-2c-5,0,-9,4,-11,9l-5,22c-1,6,2,12,8,13z`,widecheck2:`M1181,220h2l1171,-176c6,0,10,-5,10,-11l-2,-23c-1,-6,-5,-10,
-11,-10h-1l-1168,153l-1167,-153h-1c-6,0,-10,4,-11,10l-2,23c-1,6,4,11,10,11z`,widecheck3:`M1181,280h2l1171,-236c6,0,10,-5,10,-11l-2,-23c-1,-6,-5,-10,
-11,-10h-1l-1168,213l-1167,-213h-1c-6,0,-10,4,-11,10l-2,23c-1,6,4,11,10,11z`,widecheck4:`M1181,340h2l1171,-296c6,0,10,-5,10,-11l-2,-23c-1,-6,-5,-10,
-11,-10h-1l-1168,273l-1167,-273h-1c-6,0,-10,4,-11,10l-2,23c-1,6,4,11,10,11z`,baraboveleftarrow:`M400000 620h-399890l3 -3c68.7 -52.7 113.7 -120 135 -202
c4 -14.7 6 -23 6 -25c0 -7.3 -7 -11 -21 -11c-8 0 -13.2 0.8 -15.5 2.5
c-2.3 1.7 -4.2 5.8 -5.5 12.5c-1.3 4.7 -2.7 10.3 -4 17c-12 48.7 -34.8 92 -68.5 130
s-74.2 66.3 -121.5 85c-10 4 -16 7.7 -18 11c0 8.7 6 14.3 18 17c47.3 18.7 87.8 47
121.5 85s56.5 81.3 68.5 130c0.7 2 1.3 5 2 9s1.2 6.7 1.5 8c0.3 1.3 1 3.3 2 6
s2.2 4.5 3.5 5.5c1.3 1 3.3 1.8 6 2.5s6 1 10 1c14 0 21 -3.7 21 -11
c0 -2 -2 -10.3 -6 -25c-20 -79.3 -65 -146.7 -135 -202l-3 -3h399890z
M100 620v40h399900v-40z M0 241v40h399900v-40zM0 241v40h399900v-40z`,rightarrowabovebar:`M0 241v40h399891c-47.3 35.3-84 78-110 128-16.7 32
-27.7 63.7-33 95 0 1.3-.2 2.7-.5 4-.3 1.3-.5 2.3-.5 3 0 7.3 6.7 11 20 11 8 0
13.2-.8 15.5-2.5 2.3-1.7 4.2-5.5 5.5-11.5 2-13.3 5.7-27 11-41 14.7-44.7 39
-84.5 73-119.5s73.7-60.2 119-75.5c6-2 9-5.7 9-11s-3-9-9-11c-45.3-15.3-85-40.5
-119-75.5s-58.3-74.8-73-119.5c-4.7-14-8.3-27.3-11-40-1.3-6.7-3.2-10.8-5.5
-12.5-2.3-1.7-7.5-2.5-15.5-2.5-14 0-21 3.7-21 11 0 2 2 10.3 6 25 20.7 83.3 67
151.7 139 205zm96 379h399894v40H0zm0 0h399904v40H0z`,baraboveshortleftharpoon:`M507,435c-4,4,-6.3,8.7,-7,14c0,5.3,0.7,9,2,11
c1.3,2,5.3,5.3,12,10c90.7,54,156,130,196,228c3.3,10.7,6.3,16.3,9,17
c2,0.7,5,1,9,1c0,0,5,0,5,0c10.7,0,16.7,-2,18,-6c2,-2.7,1,-9.7,-3,-21
c-32,-87.3,-82.7,-157.7,-152,-211c0,0,-3,-3,-3,-3l399351,0l0,-40
c-398570,0,-399437,0,-399437,0z M593 435 v40 H399500 v-40z
M0 281 v-40 H399908 v40z M0 281 v-40 H399908 v40z`,rightharpoonaboveshortbar:`M0,241 l0,40c399126,0,399993,0,399993,0
c4.7,-4.7,7,-9.3,7,-14c0,-9.3,-3.7,-15.3,-11,-18c-92.7,-56.7,-159,-133.7,-199,
-231c-3.3,-9.3,-6,-14.7,-8,-16c-2,-1.3,-7,-2,-15,-2c-10.7,0,-16.7,2,-18,6
c-2,2.7,-1,9.7,3,21c15.3,42,36.7,81.8,64,119.5c27.3,37.7,58,69.2,92,94.5z
M0 241 v40 H399908 v-40z M0 475 v-40 H399500 v40z M0 475 v-40 H399500 v40z`,shortbaraboveleftharpoon:`M7,435c-4,4,-6.3,8.7,-7,14c0,5.3,0.7,9,2,11
c1.3,2,5.3,5.3,12,10c90.7,54,156,130,196,228c3.3,10.7,6.3,16.3,9,17c2,0.7,5,1,9,
1c0,0,5,0,5,0c10.7,0,16.7,-2,18,-6c2,-2.7,1,-9.7,-3,-21c-32,-87.3,-82.7,-157.7,
-152,-211c0,0,-3,-3,-3,-3l399907,0l0,-40c-399126,0,-399993,0,-399993,0z
M93 435 v40 H400000 v-40z M500 241 v40 H400000 v-40z M500 241 v40 H400000 v-40z`,shortrightharpoonabovebar:`M53,241l0,40c398570,0,399437,0,399437,0
c4.7,-4.7,7,-9.3,7,-14c0,-9.3,-3.7,-15.3,-11,-18c-92.7,-56.7,-159,-133.7,-199,
-231c-3.3,-9.3,-6,-14.7,-8,-16c-2,-1.3,-7,-2,-15,-2c-10.7,0,-16.7,2,-18,6
c-2,2.7,-1,9.7,3,21c15.3,42,36.7,81.8,64,119.5c27.3,37.7,58,69.2,92,94.5z
M500 241 v40 H399408 v-40z M500 435 v40 H400000 v-40z`},Ui=function(e,t){switch(e){case`lbrack`:return`M403 1759 V84 H666 V0 H319 V1759 v`+t+` v1759 v84 h347 v-84
H403z M403 1759 V0 H319 V1759 v`+t+` v1759 v84 h84z`;case`rbrack`:return`M347 1759 V0 H0 V84 H263 V1759 v`+t+` v1759 H0 v84 H347z
M347 1759 V0 H263 V1759 v`+t+` v1759 h84z`;case`vert`:return`M145 15 v585 v`+t+` v585 c2.667,10,9.667,15,21,15
c10,0,16.667,-5,20,-15 v-585 v`+-t+` v-585 c-2.667,-10,-9.667,-15,-21,-15
c-10,0,-16.667,5,-20,15z M188 15 H145 v585 v`+t+` v585 h43z`;case`doublevert`:return`M145 15 v585 v`+t+` v585 c2.667,10,9.667,15,21,15
c10,0,16.667,-5,20,-15 v-585 v`+-t+` v-585 c-2.667,-10,-9.667,-15,-21,-15
c-10,0,-16.667,5,-20,15z M188 15 H145 v585 v`+t+` v585 h43z
M367 15 v585 v`+t+` v585 c2.667,10,9.667,15,21,15
c10,0,16.667,-5,20,-15 v-585 v`+-t+` v-585 c-2.667,-10,-9.667,-15,-21,-15
c-10,0,-16.667,5,-20,15z M410 15 H367 v585 v`+t+` v585 h43z`;case`lfloor`:return`M319 602 V0 H403 V602 v`+t+` v1715 h263 v84 H319z
MM319 602 V0 H403 V602 v`+t+` v1715 H319z`;case`rfloor`:return`M319 602 V0 H403 V602 v`+t+` v1799 H0 v-84 H319z
MM319 602 V0 H403 V602 v`+t+` v1715 H319z`;case`lceil`:return`M403 1759 V84 H666 V0 H319 V1759 v`+t+` v602 h84z
M403 1759 V0 H319 V1759 v`+t+` v602 h84z`;case`rceil`:return`M347 1759 V0 H0 V84 H263 V1759 v`+t+` v602 h84z
M347 1759 V0 h-84 V1759 v`+t+` v602 h84z`;case`lparen`:return`M863,9c0,-2,-2,-5,-6,-9c0,0,-17,0,-17,0c-12.7,0,-19.3,0.3,-20,1
c-5.3,5.3,-10.3,11,-15,17c-242.7,294.7,-395.3,682,-458,1162c-21.3,163.3,-33.3,349,
-36,557 l0,`+(t+84)+`c0.2,6,0,26,0,60c2,159.3,10,310.7,24,454c53.3,528,210,
949.7,470,1265c4.7,6,9.7,11.7,15,17c0.7,0.7,7,1,19,1c0,0,18,0,18,0c4,-4,6,-7,6,-9
c0,-2.7,-3.3,-8.7,-10,-18c-135.3,-192.7,-235.5,-414.3,-300.5,-665c-65,-250.7,-102.5,
-544.7,-112.5,-882c-2,-104,-3,-167,-3,-189
l0,-`+(t+92)+`c0,-162.7,5.7,-314,17,-454c20.7,-272,63.7,-513,129,-723c65.3,
-210,155.3,-396.3,270,-559c6.7,-9.3,10,-15.3,10,-18z`;case`rparen`:return`M76,0c-16.7,0,-25,3,-25,9c0,2,2,6.3,6,13c21.3,28.7,42.3,60.3,
63,95c96.7,156.7,172.8,332.5,228.5,527.5c55.7,195,92.8,416.5,111.5,664.5
c11.3,139.3,17,290.7,17,454c0,28,1.7,43,3.3,45l0,`+(t+9)+`
c-3,4,-3.3,16.7,-3.3,38c0,162,-5.7,313.7,-17,455c-18.7,248,-55.8,469.3,-111.5,664
c-55.7,194.7,-131.8,370.3,-228.5,527c-20.7,34.7,-41.7,66.3,-63,95c-2,3.3,-4,7,-6,11
c0,7.3,5.7,11,17,11c0,0,11,0,11,0c9.3,0,14.3,-0.3,15,-1c5.3,-5.3,10.3,-11,15,-17
c242.7,-294.7,395.3,-681.7,458,-1161c21.3,-164.7,33.3,-350.7,36,-558
l0,-`+(t+144)+`c-2,-159.3,-10,-310.7,-24,-454c-53.3,-528,-210,-949.7,
-470,-1265c-4.7,-6,-9.7,-11.7,-15,-17c-0.7,-0.7,-6.7,-1,-18,-1z`;default:throw Error(`Unknown stretchy delimiter.`)}};function Wi(e){return`toText`in e}var Gi=class{constructor(e){this.children=void 0,this.classes=void 0,this.height=void 0,this.depth=void 0,this.maxFontSize=void 0,this.style=void 0,this.children=e,this.classes=[],this.height=0,this.depth=0,this.maxFontSize=0,this.style={}}hasClass(e){return this.classes.includes(e)}toNode(){for(var e=document.createDocumentFragment(),t=0;t<this.children.length;t++)e.appendChild(this.children[t].toNode());return e}toMarkup(){for(var e=``,t=0;t<this.children.length;t++)e+=this.children[t].toMarkup();return e}toText(){return this.children.map(e=>{if(Wi(e))return e.toText();throw Error(`Expected MathDomNode with toText, got `+e.constructor.name)}).join(``)}},Ki={pt:1,mm:7227/2540,cm:7227/254,in:72.27,bp:803/800,pc:12,dd:1238/1157,cc:14856/1157,nd:685/642,nc:1370/107,sp:1/65536,px:803/800},qi={ex:!0,em:!0,mu:!0},Ji=function(e){return typeof e!=`string`&&(e=e.unit),e in Ki||e in qi||e===`ex`},Yi=function(e,t){var n;if(e.unit in Ki)n=Ki[e.unit]/t.fontMetrics().ptPerEm/t.sizeMultiplier;else if(e.unit===`mu`)n=t.fontMetrics().cssEmPerMu;else{var r=t.style.isTight()?t.havingStyle(t.style.text()):t;if(e.unit===`ex`)n=r.fontMetrics().xHeight;else if(e.unit===`em`)n=r.fontMetrics().quad;else throw new N(`Invalid unit: '`+e.unit+`'`);r!==t&&(n*=r.sizeMultiplier/t.sizeMultiplier)}return Math.min(e.number*n,t.maxSize)},F=function(e){return+e.toFixed(4)+`em`},Xi=function(e){return e.filter(e=>e).join(` `)},Zi=function(e){var t=``;for(var n of Object.keys(e)){var r=e[n];r!==void 0&&(t+=Qr(n)+`:`+r+`;`)}return t},Qi=function(e,t,n){if(this.classes=e||[],this.attributes={},this.height=0,this.depth=0,this.maxFontSize=0,this.style=n||{},t){t.style.isTight()&&this.classes.push(`mtight`);var r=t.getColor();r&&(this.style.color=r)}},$i=function(e){var t=document.createElement(e);t.className=Xi(this.classes),Object.assign(t.style,this.style);for(var n of Object.keys(this.attributes))t.setAttribute(n,this.attributes[n]);for(var r=0;r<this.children.length;r++)t.appendChild(this.children[r].toNode());return t},ea=/[\s"'>/=\x00-\x1f]/,ta=function(e){var t=`<`+e;this.classes.length&&(t+=` class="`+ti(Xi(this.classes))+`"`);var n=Zi(this.style);n&&(t+=` style="`+ti(n)+`"`);for(var r of Object.keys(this.attributes)){if(ea.test(r))throw new N(`Invalid attribute name '`+r+`'`);t+=` `+r+`="`+ti(this.attributes[r])+`"`}t+=`>`;for(var i=0;i<this.children.length;i++)t+=this.children[i].toMarkup();return t+=`</`+e+`>`,t},na=class{constructor(e,t,n,r){this.children=void 0,this.attributes=void 0,this.classes=void 0,this.height=void 0,this.depth=void 0,this.width=void 0,this.maxFontSize=void 0,this.style=void 0,this.italic=void 0,Qi.call(this,e,n,r),this.children=t||[]}setAttribute(e,t){this.attributes[e]=t}hasClass(e){return this.classes.includes(e)}toNode(){return $i.call(this,`span`)}toMarkup(){return ta.call(this,`span`)}},ra=class{constructor(e,t,n,r){this.children=void 0,this.attributes=void 0,this.classes=void 0,this.height=void 0,this.depth=void 0,this.maxFontSize=void 0,this.style=void 0,Qi.call(this,t,r),this.children=n||[],this.setAttribute(`href`,e)}setAttribute(e,t){this.attributes[e]=t}hasClass(e){return this.classes.includes(e)}toNode(){return $i.call(this,`a`)}toMarkup(){return ta.call(this,`a`)}},ia=class{constructor(e,t,n){this.src=void 0,this.alt=void 0,this.classes=void 0,this.height=void 0,this.depth=void 0,this.maxFontSize=void 0,this.style=void 0,this.alt=t,this.src=e,this.classes=[`mord`],this.height=0,this.depth=0,this.maxFontSize=0,this.style=n}hasClass(e){return this.classes.includes(e)}toNode(){var e=document.createElement(`img`);return e.src=this.src,e.alt=this.alt,e.className=`mord`,Object.assign(e.style,this.style),e}toMarkup(){var e=`<img src="`+ti(this.src)+`"`+(` alt="`+ti(this.alt)+`"`),t=Zi(this.style);return t&&(e+=` style="`+ti(t)+`"`),e+=`'/>`,e}},aa={î:`ı̂`,ï:`ı̈`,í:`ı́`,ì:`ı̀`},oa=class{constructor(e,t,n,r,i,a,o,s){this.text=void 0,this.height=void 0,this.depth=void 0,this.italic=void 0,this.skew=void 0,this.width=void 0,this.maxFontSize=void 0,this.classes=void 0,this.style=void 0,this.text=e,this.height=t||0,this.depth=n||0,this.italic=r||0,this.skew=i||0,this.width=a||0,this.classes=o||[],this.style=s||{},this.maxFontSize=0;var c=Oi(this.text.charCodeAt(0));c&&this.classes.push(c+`_fallback`),/[îïíì]/.test(this.text)&&(this.text=aa[this.text])}hasClass(e){return this.classes.includes(e)}toNode(){var e=document.createTextNode(this.text),t=null;return this.italic>0&&(t=document.createElement(`span`),t.style.marginRight=F(this.italic)),this.classes.length>0&&(t||=document.createElement(`span`),t.className=Xi(this.classes)),Object.keys(this.style).length>0&&(t||=document.createElement(`span`),Object.assign(t.style,this.style)),t?(t.appendChild(e),t):e}toMarkup(){var e=!1,t=`<span`;this.classes.length&&(e=!0,t+=` class="`,t+=ti(Xi(this.classes)),t+=`"`);var n=``;this.italic>0&&(n+=`margin-right:`+F(this.italic)+`;`),n+=Zi(this.style),n&&(e=!0,t+=` style="`+ti(n)+`"`);var r=ti(this.text);return e?(t+=`>`,t+=r,t+=`</span>`,t):r}},sa=class{constructor(e,t){this.children=void 0,this.attributes=void 0,this.children=e||[],this.attributes=t||{}}toNode(){var e=document.createElementNS(`http://www.w3.org/2000/svg`,`svg`);for(var t of Object.keys(this.attributes))e.setAttribute(t,this.attributes[t]);for(var n=0;n<this.children.length;n++)e.appendChild(this.children[n].toNode());return e}toMarkup(){var e=`<svg xmlns="http://www.w3.org/2000/svg"`;for(var t of Object.keys(this.attributes))e+=` `+t+`="`+ti(this.attributes[t])+`"`;e+=`>`;for(var n=0;n<this.children.length;n++)e+=this.children[n].toMarkup();return e+=`</svg>`,e}},ca=class{constructor(e,t){this.pathName=void 0,this.alternate=void 0,this.pathName=e,this.alternate=t}toNode(){var e=document.createElementNS(`http://www.w3.org/2000/svg`,`path`);return this.alternate?e.setAttribute(`d`,this.alternate):e.setAttribute(`d`,Hi[this.pathName]),e}toMarkup(){return this.alternate?`<path d="`+ti(this.alternate)+`"/>`:`<path d="`+ti(Hi[this.pathName])+`"/>`}},la=class{constructor(e){this.attributes=void 0,this.attributes=e||{}}toNode(){var e=document.createElementNS(`http://www.w3.org/2000/svg`,`line`);for(var t of Object.keys(this.attributes))e.setAttribute(t,this.attributes[t]);return e}toMarkup(){var e=`<line`;for(var t of Object.keys(this.attributes))e+=` `+t+`="`+ti(this.attributes[t])+`"`;return e+=`/>`,e}};function ua(e){if(e instanceof oa)return e;throw Error(`Expected symbolNode but got `+String(e)+`.`)}function da(e){if(e instanceof na)return e;throw Error(`Expected span<HtmlDomNode> but got `+String(e)+`.`)}var fa=e=>e instanceof na||e instanceof ra||e instanceof Gi,pa={"AMS-Regular":{32:[0,0,0,0,.25],65:[0,.68889,0,0,.72222],66:[0,.68889,0,0,.66667],67:[0,.68889,0,0,.72222],68:[0,.68889,0,0,.72222],69:[0,.68889,0,0,.66667],70:[0,.68889,0,0,.61111],71:[0,.68889,0,0,.77778],72:[0,.68889,0,0,.77778],73:[0,.68889,0,0,.38889],74:[.16667,.68889,0,0,.5],75:[0,.68889,0,0,.77778],76:[0,.68889,0,0,.66667],77:[0,.68889,0,0,.94445],78:[0,.68889,0,0,.72222],79:[.16667,.68889,0,0,.77778],80:[0,.68889,0,0,.61111],81:[.16667,.68889,0,0,.77778],82:[0,.68889,0,0,.72222],83:[0,.68889,0,0,.55556],84:[0,.68889,0,0,.66667],85:[0,.68889,0,0,.72222],86:[0,.68889,0,0,.72222],87:[0,.68889,0,0,1],88:[0,.68889,0,0,.72222],89:[0,.68889,0,0,.72222],90:[0,.68889,0,0,.66667],107:[0,.68889,0,0,.55556],160:[0,0,0,0,.25],165:[0,.675,.025,0,.75],174:[.15559,.69224,0,0,.94666],240:[0,.68889,0,0,.55556],295:[0,.68889,0,0,.54028],710:[0,.825,0,0,2.33334],732:[0,.9,0,0,2.33334],770:[0,.825,0,0,2.33334],771:[0,.9,0,0,2.33334],989:[.08167,.58167,0,0,.77778],1008:[0,.43056,.04028,0,.66667],8245:[0,.54986,0,0,.275],8463:[0,.68889,0,0,.54028],8487:[0,.68889,0,0,.72222],8498:[0,.68889,0,0,.55556],8502:[0,.68889,0,0,.66667],8503:[0,.68889,0,0,.44445],8504:[0,.68889,0,0,.66667],8513:[0,.68889,0,0,.63889],8592:[-.03598,.46402,0,0,.5],8594:[-.03598,.46402,0,0,.5],8602:[-.13313,.36687,0,0,1],8603:[-.13313,.36687,0,0,1],8606:[.01354,.52239,0,0,1],8608:[.01354,.52239,0,0,1],8610:[.01354,.52239,0,0,1.11111],8611:[.01354,.52239,0,0,1.11111],8619:[0,.54986,0,0,1],8620:[0,.54986,0,0,1],8621:[-.13313,.37788,0,0,1.38889],8622:[-.13313,.36687,0,0,1],8624:[0,.69224,0,0,.5],8625:[0,.69224,0,0,.5],8630:[0,.43056,0,0,1],8631:[0,.43056,0,0,1],8634:[.08198,.58198,0,0,.77778],8635:[.08198,.58198,0,0,.77778],8638:[.19444,.69224,0,0,.41667],8639:[.19444,.69224,0,0,.41667],8642:[.19444,.69224,0,0,.41667],8643:[.19444,.69224,0,0,.41667],8644:[.1808,.675,0,0,1],8646:[.1808,.675,0,0,1],8647:[.1808,.675,0,0,1],8648:[.19444,.69224,0,0,.83334],8649:[.1808,.675,0,0,1],8650:[.19444,.69224,0,0,.83334],8651:[.01354,.52239,0,0,1],8652:[.01354,.52239,0,0,1],8653:[-.13313,.36687,0,0,1],8654:[-.13313,.36687,0,0,1],8655:[-.13313,.36687,0,0,1],8666:[.13667,.63667,0,0,1],8667:[.13667,.63667,0,0,1],8669:[-.13313,.37788,0,0,1],8672:[-.064,.437,0,0,1.334],8674:[-.064,.437,0,0,1.334],8705:[0,.825,0,0,.5],8708:[0,.68889,0,0,.55556],8709:[.08167,.58167,0,0,.77778],8717:[0,.43056,0,0,.42917],8722:[-.03598,.46402,0,0,.5],8724:[.08198,.69224,0,0,.77778],8726:[.08167,.58167,0,0,.77778],8733:[0,.69224,0,0,.77778],8736:[0,.69224,0,0,.72222],8737:[0,.69224,0,0,.72222],8738:[.03517,.52239,0,0,.72222],8739:[.08167,.58167,0,0,.22222],8740:[.25142,.74111,0,0,.27778],8741:[.08167,.58167,0,0,.38889],8742:[.25142,.74111,0,0,.5],8756:[0,.69224,0,0,.66667],8757:[0,.69224,0,0,.66667],8764:[-.13313,.36687,0,0,.77778],8765:[-.13313,.37788,0,0,.77778],8769:[-.13313,.36687,0,0,.77778],8770:[-.03625,.46375,0,0,.77778],8774:[.30274,.79383,0,0,.77778],8776:[-.01688,.48312,0,0,.77778],8778:[.08167,.58167,0,0,.77778],8782:[.06062,.54986,0,0,.77778],8783:[.06062,.54986,0,0,.77778],8785:[.08198,.58198,0,0,.77778],8786:[.08198,.58198,0,0,.77778],8787:[.08198,.58198,0,0,.77778],8790:[0,.69224,0,0,.77778],8791:[.22958,.72958,0,0,.77778],8796:[.08198,.91667,0,0,.77778],8806:[.25583,.75583,0,0,.77778],8807:[.25583,.75583,0,0,.77778],8808:[.25142,.75726,0,0,.77778],8809:[.25142,.75726,0,0,.77778],8812:[.25583,.75583,0,0,.5],8814:[.20576,.70576,0,0,.77778],8815:[.20576,.70576,0,0,.77778],8816:[.30274,.79383,0,0,.77778],8817:[.30274,.79383,0,0,.77778],8818:[.22958,.72958,0,0,.77778],8819:[.22958,.72958,0,0,.77778],8822:[.1808,.675,0,0,.77778],8823:[.1808,.675,0,0,.77778],8828:[.13667,.63667,0,0,.77778],8829:[.13667,.63667,0,0,.77778],8830:[.22958,.72958,0,0,.77778],8831:[.22958,.72958,0,0,.77778],8832:[.20576,.70576,0,0,.77778],8833:[.20576,.70576,0,0,.77778],8840:[.30274,.79383,0,0,.77778],8841:[.30274,.79383,0,0,.77778],8842:[.13597,.63597,0,0,.77778],8843:[.13597,.63597,0,0,.77778],8847:[.03517,.54986,0,0,.77778],8848:[.03517,.54986,0,0,.77778],8858:[.08198,.58198,0,0,.77778],8859:[.08198,.58198,0,0,.77778],8861:[.08198,.58198,0,0,.77778],8862:[0,.675,0,0,.77778],8863:[0,.675,0,0,.77778],8864:[0,.675,0,0,.77778],8865:[0,.675,0,0,.77778],8872:[0,.69224,0,0,.61111],8873:[0,.69224,0,0,.72222],8874:[0,.69224,0,0,.88889],8876:[0,.68889,0,0,.61111],8877:[0,.68889,0,0,.61111],8878:[0,.68889,0,0,.72222],8879:[0,.68889,0,0,.72222],8882:[.03517,.54986,0,0,.77778],8883:[.03517,.54986,0,0,.77778],8884:[.13667,.63667,0,0,.77778],8885:[.13667,.63667,0,0,.77778],8888:[0,.54986,0,0,1.11111],8890:[.19444,.43056,0,0,.55556],8891:[.19444,.69224,0,0,.61111],8892:[.19444,.69224,0,0,.61111],8901:[0,.54986,0,0,.27778],8903:[.08167,.58167,0,0,.77778],8905:[.08167,.58167,0,0,.77778],8906:[.08167,.58167,0,0,.77778],8907:[0,.69224,0,0,.77778],8908:[0,.69224,0,0,.77778],8909:[-.03598,.46402,0,0,.77778],8910:[0,.54986,0,0,.76042],8911:[0,.54986,0,0,.76042],8912:[.03517,.54986,0,0,.77778],8913:[.03517,.54986,0,0,.77778],8914:[0,.54986,0,0,.66667],8915:[0,.54986,0,0,.66667],8916:[0,.69224,0,0,.66667],8918:[.0391,.5391,0,0,.77778],8919:[.0391,.5391,0,0,.77778],8920:[.03517,.54986,0,0,1.33334],8921:[.03517,.54986,0,0,1.33334],8922:[.38569,.88569,0,0,.77778],8923:[.38569,.88569,0,0,.77778],8926:[.13667,.63667,0,0,.77778],8927:[.13667,.63667,0,0,.77778],8928:[.30274,.79383,0,0,.77778],8929:[.30274,.79383,0,0,.77778],8934:[.23222,.74111,0,0,.77778],8935:[.23222,.74111,0,0,.77778],8936:[.23222,.74111,0,0,.77778],8937:[.23222,.74111,0,0,.77778],8938:[.20576,.70576,0,0,.77778],8939:[.20576,.70576,0,0,.77778],8940:[.30274,.79383,0,0,.77778],8941:[.30274,.79383,0,0,.77778],8994:[.19444,.69224,0,0,.77778],8995:[.19444,.69224,0,0,.77778],9416:[.15559,.69224,0,0,.90222],9484:[0,.69224,0,0,.5],9488:[0,.69224,0,0,.5],9492:[0,.37788,0,0,.5],9496:[0,.37788,0,0,.5],9585:[.19444,.68889,0,0,.88889],9586:[.19444,.74111,0,0,.88889],9632:[0,.675,0,0,.77778],9633:[0,.675,0,0,.77778],9650:[0,.54986,0,0,.72222],9651:[0,.54986,0,0,.72222],9654:[.03517,.54986,0,0,.77778],9660:[0,.54986,0,0,.72222],9661:[0,.54986,0,0,.72222],9664:[.03517,.54986,0,0,.77778],9674:[.11111,.69224,0,0,.66667],9733:[.19444,.69224,0,0,.94445],10003:[0,.69224,0,0,.83334],10016:[0,.69224,0,0,.83334],10731:[.11111,.69224,0,0,.66667],10846:[.19444,.75583,0,0,.61111],10877:[.13667,.63667,0,0,.77778],10878:[.13667,.63667,0,0,.77778],10885:[.25583,.75583,0,0,.77778],10886:[.25583,.75583,0,0,.77778],10887:[.13597,.63597,0,0,.77778],10888:[.13597,.63597,0,0,.77778],10889:[.26167,.75726,0,0,.77778],10890:[.26167,.75726,0,0,.77778],10891:[.48256,.98256,0,0,.77778],10892:[.48256,.98256,0,0,.77778],10901:[.13667,.63667,0,0,.77778],10902:[.13667,.63667,0,0,.77778],10933:[.25142,.75726,0,0,.77778],10934:[.25142,.75726,0,0,.77778],10935:[.26167,.75726,0,0,.77778],10936:[.26167,.75726,0,0,.77778],10937:[.26167,.75726,0,0,.77778],10938:[.26167,.75726,0,0,.77778],10949:[.25583,.75583,0,0,.77778],10950:[.25583,.75583,0,0,.77778],10955:[.28481,.79383,0,0,.77778],10956:[.28481,.79383,0,0,.77778],57350:[.08167,.58167,0,0,.22222],57351:[.08167,.58167,0,0,.38889],57352:[.08167,.58167,0,0,.77778],57353:[0,.43056,.04028,0,.66667],57356:[.25142,.75726,0,0,.77778],57357:[.25142,.75726,0,0,.77778],57358:[.41951,.91951,0,0,.77778],57359:[.30274,.79383,0,0,.77778],57360:[.30274,.79383,0,0,.77778],57361:[.41951,.91951,0,0,.77778],57366:[.25142,.75726,0,0,.77778],57367:[.25142,.75726,0,0,.77778],57368:[.25142,.75726,0,0,.77778],57369:[.25142,.75726,0,0,.77778],57370:[.13597,.63597,0,0,.77778],57371:[.13597,.63597,0,0,.77778]},"Caligraphic-Regular":{32:[0,0,0,0,.25],65:[0,.68333,0,.19445,.79847],66:[0,.68333,.03041,.13889,.65681],67:[0,.68333,.05834,.13889,.52653],68:[0,.68333,.02778,.08334,.77139],69:[0,.68333,.08944,.11111,.52778],70:[0,.68333,.09931,.11111,.71875],71:[.09722,.68333,.0593,.11111,.59487],72:[0,.68333,.00965,.11111,.84452],73:[0,.68333,.07382,0,.54452],74:[.09722,.68333,.18472,.16667,.67778],75:[0,.68333,.01445,.05556,.76195],76:[0,.68333,0,.13889,.68972],77:[0,.68333,0,.13889,1.2009],78:[0,.68333,.14736,.08334,.82049],79:[0,.68333,.02778,.11111,.79611],80:[0,.68333,.08222,.08334,.69556],81:[.09722,.68333,0,.11111,.81667],82:[0,.68333,0,.08334,.8475],83:[0,.68333,.075,.13889,.60556],84:[0,.68333,.25417,0,.54464],85:[0,.68333,.09931,.08334,.62583],86:[0,.68333,.08222,0,.61278],87:[0,.68333,.08222,.08334,.98778],88:[0,.68333,.14643,.13889,.7133],89:[.09722,.68333,.08222,.08334,.66834],90:[0,.68333,.07944,.13889,.72473],160:[0,0,0,0,.25]},"Fraktur-Regular":{32:[0,0,0,0,.25],33:[0,.69141,0,0,.29574],34:[0,.69141,0,0,.21471],38:[0,.69141,0,0,.73786],39:[0,.69141,0,0,.21201],40:[.24982,.74947,0,0,.38865],41:[.24982,.74947,0,0,.38865],42:[0,.62119,0,0,.27764],43:[.08319,.58283,0,0,.75623],44:[0,.10803,0,0,.27764],45:[.08319,.58283,0,0,.75623],46:[0,.10803,0,0,.27764],47:[.24982,.74947,0,0,.50181],48:[0,.47534,0,0,.50181],49:[0,.47534,0,0,.50181],50:[0,.47534,0,0,.50181],51:[.18906,.47534,0,0,.50181],52:[.18906,.47534,0,0,.50181],53:[.18906,.47534,0,0,.50181],54:[0,.69141,0,0,.50181],55:[.18906,.47534,0,0,.50181],56:[0,.69141,0,0,.50181],57:[.18906,.47534,0,0,.50181],58:[0,.47534,0,0,.21606],59:[.12604,.47534,0,0,.21606],61:[-.13099,.36866,0,0,.75623],63:[0,.69141,0,0,.36245],65:[0,.69141,0,0,.7176],66:[0,.69141,0,0,.88397],67:[0,.69141,0,0,.61254],68:[0,.69141,0,0,.83158],69:[0,.69141,0,0,.66278],70:[.12604,.69141,0,0,.61119],71:[0,.69141,0,0,.78539],72:[.06302,.69141,0,0,.7203],73:[0,.69141,0,0,.55448],74:[.12604,.69141,0,0,.55231],75:[0,.69141,0,0,.66845],76:[0,.69141,0,0,.66602],77:[0,.69141,0,0,1.04953],78:[0,.69141,0,0,.83212],79:[0,.69141,0,0,.82699],80:[.18906,.69141,0,0,.82753],81:[.03781,.69141,0,0,.82699],82:[0,.69141,0,0,.82807],83:[0,.69141,0,0,.82861],84:[0,.69141,0,0,.66899],85:[0,.69141,0,0,.64576],86:[0,.69141,0,0,.83131],87:[0,.69141,0,0,1.04602],88:[0,.69141,0,0,.71922],89:[.18906,.69141,0,0,.83293],90:[.12604,.69141,0,0,.60201],91:[.24982,.74947,0,0,.27764],93:[.24982,.74947,0,0,.27764],94:[0,.69141,0,0,.49965],97:[0,.47534,0,0,.50046],98:[0,.69141,0,0,.51315],99:[0,.47534,0,0,.38946],100:[0,.62119,0,0,.49857],101:[0,.47534,0,0,.40053],102:[.18906,.69141,0,0,.32626],103:[.18906,.47534,0,0,.5037],104:[.18906,.69141,0,0,.52126],105:[0,.69141,0,0,.27899],106:[0,.69141,0,0,.28088],107:[0,.69141,0,0,.38946],108:[0,.69141,0,0,.27953],109:[0,.47534,0,0,.76676],110:[0,.47534,0,0,.52666],111:[0,.47534,0,0,.48885],112:[.18906,.52396,0,0,.50046],113:[.18906,.47534,0,0,.48912],114:[0,.47534,0,0,.38919],115:[0,.47534,0,0,.44266],116:[0,.62119,0,0,.33301],117:[0,.47534,0,0,.5172],118:[0,.52396,0,0,.5118],119:[0,.52396,0,0,.77351],120:[.18906,.47534,0,0,.38865],121:[.18906,.47534,0,0,.49884],122:[.18906,.47534,0,0,.39054],160:[0,0,0,0,.25],8216:[0,.69141,0,0,.21471],8217:[0,.69141,0,0,.21471],58112:[0,.62119,0,0,.49749],58113:[0,.62119,0,0,.4983],58114:[.18906,.69141,0,0,.33328],58115:[.18906,.69141,0,0,.32923],58116:[.18906,.47534,0,0,.50343],58117:[0,.69141,0,0,.33301],58118:[0,.62119,0,0,.33409],58119:[0,.47534,0,0,.50073]},"Main-Bold":{32:[0,0,0,0,.25],33:[0,.69444,0,0,.35],34:[0,.69444,0,0,.60278],35:[.19444,.69444,0,0,.95833],36:[.05556,.75,0,0,.575],37:[.05556,.75,0,0,.95833],38:[0,.69444,0,0,.89444],39:[0,.69444,0,0,.31944],40:[.25,.75,0,0,.44722],41:[.25,.75,0,0,.44722],42:[0,.75,0,0,.575],43:[.13333,.63333,0,0,.89444],44:[.19444,.15556,0,0,.31944],45:[0,.44444,0,0,.38333],46:[0,.15556,0,0,.31944],47:[.25,.75,0,0,.575],48:[0,.64444,0,0,.575],49:[0,.64444,0,0,.575],50:[0,.64444,0,0,.575],51:[0,.64444,0,0,.575],52:[0,.64444,0,0,.575],53:[0,.64444,0,0,.575],54:[0,.64444,0,0,.575],55:[0,.64444,0,0,.575],56:[0,.64444,0,0,.575],57:[0,.64444,0,0,.575],58:[0,.44444,0,0,.31944],59:[.19444,.44444,0,0,.31944],60:[.08556,.58556,0,0,.89444],61:[-.10889,.39111,0,0,.89444],62:[.08556,.58556,0,0,.89444],63:[0,.69444,0,0,.54305],64:[0,.69444,0,0,.89444],65:[0,.68611,0,0,.86944],66:[0,.68611,0,0,.81805],67:[0,.68611,0,0,.83055],68:[0,.68611,0,0,.88194],69:[0,.68611,0,0,.75555],70:[0,.68611,0,0,.72361],71:[0,.68611,0,0,.90416],72:[0,.68611,0,0,.9],73:[0,.68611,0,0,.43611],74:[0,.68611,0,0,.59444],75:[0,.68611,0,0,.90138],76:[0,.68611,0,0,.69166],77:[0,.68611,0,0,1.09166],78:[0,.68611,0,0,.9],79:[0,.68611,0,0,.86388],80:[0,.68611,0,0,.78611],81:[.19444,.68611,0,0,.86388],82:[0,.68611,0,0,.8625],83:[0,.68611,0,0,.63889],84:[0,.68611,0,0,.8],85:[0,.68611,0,0,.88472],86:[0,.68611,.01597,0,.86944],87:[0,.68611,.01597,0,1.18888],88:[0,.68611,0,0,.86944],89:[0,.68611,.02875,0,.86944],90:[0,.68611,0,0,.70277],91:[.25,.75,0,0,.31944],92:[.25,.75,0,0,.575],93:[.25,.75,0,0,.31944],94:[0,.69444,0,0,.575],95:[.31,.13444,.03194,0,.575],97:[0,.44444,0,0,.55902],98:[0,.69444,0,0,.63889],99:[0,.44444,0,0,.51111],100:[0,.69444,0,0,.63889],101:[0,.44444,0,0,.52708],102:[0,.69444,.10903,0,.35139],103:[.19444,.44444,.01597,0,.575],104:[0,.69444,0,0,.63889],105:[0,.69444,0,0,.31944],106:[.19444,.69444,0,0,.35139],107:[0,.69444,0,0,.60694],108:[0,.69444,0,0,.31944],109:[0,.44444,0,0,.95833],110:[0,.44444,0,0,.63889],111:[0,.44444,0,0,.575],112:[.19444,.44444,0,0,.63889],113:[.19444,.44444,0,0,.60694],114:[0,.44444,0,0,.47361],115:[0,.44444,0,0,.45361],116:[0,.63492,0,0,.44722],117:[0,.44444,0,0,.63889],118:[0,.44444,.01597,0,.60694],119:[0,.44444,.01597,0,.83055],120:[0,.44444,0,0,.60694],121:[.19444,.44444,.01597,0,.60694],122:[0,.44444,0,0,.51111],123:[.25,.75,0,0,.575],124:[.25,.75,0,0,.31944],125:[.25,.75,0,0,.575],126:[.35,.34444,0,0,.575],160:[0,0,0,0,.25],163:[0,.69444,0,0,.86853],168:[0,.69444,0,0,.575],172:[0,.44444,0,0,.76666],176:[0,.69444,0,0,.86944],177:[.13333,.63333,0,0,.89444],184:[.17014,0,0,0,.51111],198:[0,.68611,0,0,1.04166],215:[.13333,.63333,0,0,.89444],216:[.04861,.73472,0,0,.89444],223:[0,.69444,0,0,.59722],230:[0,.44444,0,0,.83055],247:[.13333,.63333,0,0,.89444],248:[.09722,.54167,0,0,.575],305:[0,.44444,0,0,.31944],338:[0,.68611,0,0,1.16944],339:[0,.44444,0,0,.89444],567:[.19444,.44444,0,0,.35139],710:[0,.69444,0,0,.575],711:[0,.63194,0,0,.575],713:[0,.59611,0,0,.575],714:[0,.69444,0,0,.575],715:[0,.69444,0,0,.575],728:[0,.69444,0,0,.575],729:[0,.69444,0,0,.31944],730:[0,.69444,0,0,.86944],732:[0,.69444,0,0,.575],733:[0,.69444,0,0,.575],915:[0,.68611,0,0,.69166],916:[0,.68611,0,0,.95833],920:[0,.68611,0,0,.89444],923:[0,.68611,0,0,.80555],926:[0,.68611,0,0,.76666],928:[0,.68611,0,0,.9],931:[0,.68611,0,0,.83055],933:[0,.68611,0,0,.89444],934:[0,.68611,0,0,.83055],936:[0,.68611,0,0,.89444],937:[0,.68611,0,0,.83055],8211:[0,.44444,.03194,0,.575],8212:[0,.44444,.03194,0,1.14999],8216:[0,.69444,0,0,.31944],8217:[0,.69444,0,0,.31944],8220:[0,.69444,0,0,.60278],8221:[0,.69444,0,0,.60278],8224:[.19444,.69444,0,0,.51111],8225:[.19444,.69444,0,0,.51111],8242:[0,.55556,0,0,.34444],8407:[0,.72444,.15486,0,.575],8463:[0,.69444,0,0,.66759],8465:[0,.69444,0,0,.83055],8467:[0,.69444,0,0,.47361],8472:[.19444,.44444,0,0,.74027],8476:[0,.69444,0,0,.83055],8501:[0,.69444,0,0,.70277],8592:[-.10889,.39111,0,0,1.14999],8593:[.19444,.69444,0,0,.575],8594:[-.10889,.39111,0,0,1.14999],8595:[.19444,.69444,0,0,.575],8596:[-.10889,.39111,0,0,1.14999],8597:[.25,.75,0,0,.575],8598:[.19444,.69444,0,0,1.14999],8599:[.19444,.69444,0,0,1.14999],8600:[.19444,.69444,0,0,1.14999],8601:[.19444,.69444,0,0,1.14999],8636:[-.10889,.39111,0,0,1.14999],8637:[-.10889,.39111,0,0,1.14999],8640:[-.10889,.39111,0,0,1.14999],8641:[-.10889,.39111,0,0,1.14999],8656:[-.10889,.39111,0,0,1.14999],8657:[.19444,.69444,0,0,.70277],8658:[-.10889,.39111,0,0,1.14999],8659:[.19444,.69444,0,0,.70277],8660:[-.10889,.39111,0,0,1.14999],8661:[.25,.75,0,0,.70277],8704:[0,.69444,0,0,.63889],8706:[0,.69444,.06389,0,.62847],8707:[0,.69444,0,0,.63889],8709:[.05556,.75,0,0,.575],8711:[0,.68611,0,0,.95833],8712:[.08556,.58556,0,0,.76666],8715:[.08556,.58556,0,0,.76666],8722:[.13333,.63333,0,0,.89444],8723:[.13333,.63333,0,0,.89444],8725:[.25,.75,0,0,.575],8726:[.25,.75,0,0,.575],8727:[-.02778,.47222,0,0,.575],8728:[-.02639,.47361,0,0,.575],8729:[-.02639,.47361,0,0,.575],8730:[.18,.82,0,0,.95833],8733:[0,.44444,0,0,.89444],8734:[0,.44444,0,0,1.14999],8736:[0,.69224,0,0,.72222],8739:[.25,.75,0,0,.31944],8741:[.25,.75,0,0,.575],8743:[0,.55556,0,0,.76666],8744:[0,.55556,0,0,.76666],8745:[0,.55556,0,0,.76666],8746:[0,.55556,0,0,.76666],8747:[.19444,.69444,.12778,0,.56875],8764:[-.10889,.39111,0,0,.89444],8768:[.19444,.69444,0,0,.31944],8771:[.00222,.50222,0,0,.89444],8773:[.027,.638,0,0,.894],8776:[.02444,.52444,0,0,.89444],8781:[.00222,.50222,0,0,.89444],8801:[.00222,.50222,0,0,.89444],8804:[.19667,.69667,0,0,.89444],8805:[.19667,.69667,0,0,.89444],8810:[.08556,.58556,0,0,1.14999],8811:[.08556,.58556,0,0,1.14999],8826:[.08556,.58556,0,0,.89444],8827:[.08556,.58556,0,0,.89444],8834:[.08556,.58556,0,0,.89444],8835:[.08556,.58556,0,0,.89444],8838:[.19667,.69667,0,0,.89444],8839:[.19667,.69667,0,0,.89444],8846:[0,.55556,0,0,.76666],8849:[.19667,.69667,0,0,.89444],8850:[.19667,.69667,0,0,.89444],8851:[0,.55556,0,0,.76666],8852:[0,.55556,0,0,.76666],8853:[.13333,.63333,0,0,.89444],8854:[.13333,.63333,0,0,.89444],8855:[.13333,.63333,0,0,.89444],8856:[.13333,.63333,0,0,.89444],8857:[.13333,.63333,0,0,.89444],8866:[0,.69444,0,0,.70277],8867:[0,.69444,0,0,.70277],8868:[0,.69444,0,0,.89444],8869:[0,.69444,0,0,.89444],8900:[-.02639,.47361,0,0,.575],8901:[-.02639,.47361,0,0,.31944],8902:[-.02778,.47222,0,0,.575],8968:[.25,.75,0,0,.51111],8969:[.25,.75,0,0,.51111],8970:[.25,.75,0,0,.51111],8971:[.25,.75,0,0,.51111],8994:[-.13889,.36111,0,0,1.14999],8995:[-.13889,.36111,0,0,1.14999],9651:[.19444,.69444,0,0,1.02222],9657:[-.02778,.47222,0,0,.575],9661:[.19444,.69444,0,0,1.02222],9667:[-.02778,.47222,0,0,.575],9711:[.19444,.69444,0,0,1.14999],9824:[.12963,.69444,0,0,.89444],9825:[.12963,.69444,0,0,.89444],9826:[.12963,.69444,0,0,.89444],9827:[.12963,.69444,0,0,.89444],9837:[0,.75,0,0,.44722],9838:[.19444,.69444,0,0,.44722],9839:[.19444,.69444,0,0,.44722],10216:[.25,.75,0,0,.44722],10217:[.25,.75,0,0,.44722],10815:[0,.68611,0,0,.9],10927:[.19667,.69667,0,0,.89444],10928:[.19667,.69667,0,0,.89444],57376:[.19444,.69444,0,0,0]},"Main-BoldItalic":{32:[0,0,0,0,.25],33:[0,.69444,.11417,0,.38611],34:[0,.69444,.07939,0,.62055],35:[.19444,.69444,.06833,0,.94444],37:[.05556,.75,.12861,0,.94444],38:[0,.69444,.08528,0,.88555],39:[0,.69444,.12945,0,.35555],40:[.25,.75,.15806,0,.47333],41:[.25,.75,.03306,0,.47333],42:[0,.75,.14333,0,.59111],43:[.10333,.60333,.03306,0,.88555],44:[.19444,.14722,0,0,.35555],45:[0,.44444,.02611,0,.41444],46:[0,.14722,0,0,.35555],47:[.25,.75,.15806,0,.59111],48:[0,.64444,.13167,0,.59111],49:[0,.64444,.13167,0,.59111],50:[0,.64444,.13167,0,.59111],51:[0,.64444,.13167,0,.59111],52:[.19444,.64444,.13167,0,.59111],53:[0,.64444,.13167,0,.59111],54:[0,.64444,.13167,0,.59111],55:[.19444,.64444,.13167,0,.59111],56:[0,.64444,.13167,0,.59111],57:[0,.64444,.13167,0,.59111],58:[0,.44444,.06695,0,.35555],59:[.19444,.44444,.06695,0,.35555],61:[-.10889,.39111,.06833,0,.88555],63:[0,.69444,.11472,0,.59111],64:[0,.69444,.09208,0,.88555],65:[0,.68611,0,0,.86555],66:[0,.68611,.0992,0,.81666],67:[0,.68611,.14208,0,.82666],68:[0,.68611,.09062,0,.87555],69:[0,.68611,.11431,0,.75666],70:[0,.68611,.12903,0,.72722],71:[0,.68611,.07347,0,.89527],72:[0,.68611,.17208,0,.8961],73:[0,.68611,.15681,0,.47166],74:[0,.68611,.145,0,.61055],75:[0,.68611,.14208,0,.89499],76:[0,.68611,0,0,.69777],77:[0,.68611,.17208,0,1.07277],78:[0,.68611,.17208,0,.8961],79:[0,.68611,.09062,0,.85499],80:[0,.68611,.0992,0,.78721],81:[.19444,.68611,.09062,0,.85499],82:[0,.68611,.02559,0,.85944],83:[0,.68611,.11264,0,.64999],84:[0,.68611,.12903,0,.7961],85:[0,.68611,.17208,0,.88083],86:[0,.68611,.18625,0,.86555],87:[0,.68611,.18625,0,1.15999],88:[0,.68611,.15681,0,.86555],89:[0,.68611,.19803,0,.86555],90:[0,.68611,.14208,0,.70888],91:[.25,.75,.1875,0,.35611],93:[.25,.75,.09972,0,.35611],94:[0,.69444,.06709,0,.59111],95:[.31,.13444,.09811,0,.59111],97:[0,.44444,.09426,0,.59111],98:[0,.69444,.07861,0,.53222],99:[0,.44444,.05222,0,.53222],100:[0,.69444,.10861,0,.59111],101:[0,.44444,.085,0,.53222],102:[.19444,.69444,.21778,0,.4],103:[.19444,.44444,.105,0,.53222],104:[0,.69444,.09426,0,.59111],105:[0,.69326,.11387,0,.35555],106:[.19444,.69326,.1672,0,.35555],107:[0,.69444,.11111,0,.53222],108:[0,.69444,.10861,0,.29666],109:[0,.44444,.09426,0,.94444],110:[0,.44444,.09426,0,.64999],111:[0,.44444,.07861,0,.59111],112:[.19444,.44444,.07861,0,.59111],113:[.19444,.44444,.105,0,.53222],114:[0,.44444,.11111,0,.50167],115:[0,.44444,.08167,0,.48694],116:[0,.63492,.09639,0,.385],117:[0,.44444,.09426,0,.62055],118:[0,.44444,.11111,0,.53222],119:[0,.44444,.11111,0,.76777],120:[0,.44444,.12583,0,.56055],121:[.19444,.44444,.105,0,.56166],122:[0,.44444,.13889,0,.49055],126:[.35,.34444,.11472,0,.59111],160:[0,0,0,0,.25],168:[0,.69444,.11473,0,.59111],176:[0,.69444,0,0,.94888],184:[.17014,0,0,0,.53222],198:[0,.68611,.11431,0,1.02277],216:[.04861,.73472,.09062,0,.88555],223:[.19444,.69444,.09736,0,.665],230:[0,.44444,.085,0,.82666],248:[.09722,.54167,.09458,0,.59111],305:[0,.44444,.09426,0,.35555],338:[0,.68611,.11431,0,1.14054],339:[0,.44444,.085,0,.82666],567:[.19444,.44444,.04611,0,.385],710:[0,.69444,.06709,0,.59111],711:[0,.63194,.08271,0,.59111],713:[0,.59444,.10444,0,.59111],714:[0,.69444,.08528,0,.59111],715:[0,.69444,0,0,.59111],728:[0,.69444,.10333,0,.59111],729:[0,.69444,.12945,0,.35555],730:[0,.69444,0,0,.94888],732:[0,.69444,.11472,0,.59111],733:[0,.69444,.11472,0,.59111],915:[0,.68611,.12903,0,.69777],916:[0,.68611,0,0,.94444],920:[0,.68611,.09062,0,.88555],923:[0,.68611,0,0,.80666],926:[0,.68611,.15092,0,.76777],928:[0,.68611,.17208,0,.8961],931:[0,.68611,.11431,0,.82666],933:[0,.68611,.10778,0,.88555],934:[0,.68611,.05632,0,.82666],936:[0,.68611,.10778,0,.88555],937:[0,.68611,.0992,0,.82666],8211:[0,.44444,.09811,0,.59111],8212:[0,.44444,.09811,0,1.18221],8216:[0,.69444,.12945,0,.35555],8217:[0,.69444,.12945,0,.35555],8220:[0,.69444,.16772,0,.62055],8221:[0,.69444,.07939,0,.62055]},"Main-Italic":{32:[0,0,0,0,.25],33:[0,.69444,.12417,0,.30667],34:[0,.69444,.06961,0,.51444],35:[.19444,.69444,.06616,0,.81777],37:[.05556,.75,.13639,0,.81777],38:[0,.69444,.09694,0,.76666],39:[0,.69444,.12417,0,.30667],40:[.25,.75,.16194,0,.40889],41:[.25,.75,.03694,0,.40889],42:[0,.75,.14917,0,.51111],43:[.05667,.56167,.03694,0,.76666],44:[.19444,.10556,0,0,.30667],45:[0,.43056,.02826,0,.35778],46:[0,.10556,0,0,.30667],47:[.25,.75,.16194,0,.51111],48:[0,.64444,.13556,0,.51111],49:[0,.64444,.13556,0,.51111],50:[0,.64444,.13556,0,.51111],51:[0,.64444,.13556,0,.51111],52:[.19444,.64444,.13556,0,.51111],53:[0,.64444,.13556,0,.51111],54:[0,.64444,.13556,0,.51111],55:[.19444,.64444,.13556,0,.51111],56:[0,.64444,.13556,0,.51111],57:[0,.64444,.13556,0,.51111],58:[0,.43056,.0582,0,.30667],59:[.19444,.43056,.0582,0,.30667],61:[-.13313,.36687,.06616,0,.76666],63:[0,.69444,.1225,0,.51111],64:[0,.69444,.09597,0,.76666],65:[0,.68333,0,0,.74333],66:[0,.68333,.10257,0,.70389],67:[0,.68333,.14528,0,.71555],68:[0,.68333,.09403,0,.755],69:[0,.68333,.12028,0,.67833],70:[0,.68333,.13305,0,.65277],71:[0,.68333,.08722,0,.77361],72:[0,.68333,.16389,0,.74333],73:[0,.68333,.15806,0,.38555],74:[0,.68333,.14028,0,.525],75:[0,.68333,.14528,0,.76888],76:[0,.68333,0,0,.62722],77:[0,.68333,.16389,0,.89666],78:[0,.68333,.16389,0,.74333],79:[0,.68333,.09403,0,.76666],80:[0,.68333,.10257,0,.67833],81:[.19444,.68333,.09403,0,.76666],82:[0,.68333,.03868,0,.72944],83:[0,.68333,.11972,0,.56222],84:[0,.68333,.13305,0,.71555],85:[0,.68333,.16389,0,.74333],86:[0,.68333,.18361,0,.74333],87:[0,.68333,.18361,0,.99888],88:[0,.68333,.15806,0,.74333],89:[0,.68333,.19383,0,.74333],90:[0,.68333,.14528,0,.61333],91:[.25,.75,.1875,0,.30667],93:[.25,.75,.10528,0,.30667],94:[0,.69444,.06646,0,.51111],95:[.31,.12056,.09208,0,.51111],97:[0,.43056,.07671,0,.51111],98:[0,.69444,.06312,0,.46],99:[0,.43056,.05653,0,.46],100:[0,.69444,.10333,0,.51111],101:[0,.43056,.07514,0,.46],102:[.19444,.69444,.21194,0,.30667],103:[.19444,.43056,.08847,0,.46],104:[0,.69444,.07671,0,.51111],105:[0,.65536,.1019,0,.30667],106:[.19444,.65536,.14467,0,.30667],107:[0,.69444,.10764,0,.46],108:[0,.69444,.10333,0,.25555],109:[0,.43056,.07671,0,.81777],110:[0,.43056,.07671,0,.56222],111:[0,.43056,.06312,0,.51111],112:[.19444,.43056,.06312,0,.51111],113:[.19444,.43056,.08847,0,.46],114:[0,.43056,.10764,0,.42166],115:[0,.43056,.08208,0,.40889],116:[0,.61508,.09486,0,.33222],117:[0,.43056,.07671,0,.53666],118:[0,.43056,.10764,0,.46],119:[0,.43056,.10764,0,.66444],120:[0,.43056,.12042,0,.46389],121:[.19444,.43056,.08847,0,.48555],122:[0,.43056,.12292,0,.40889],126:[.35,.31786,.11585,0,.51111],160:[0,0,0,0,.25],168:[0,.66786,.10474,0,.51111],176:[0,.69444,0,0,.83129],184:[.17014,0,0,0,.46],198:[0,.68333,.12028,0,.88277],216:[.04861,.73194,.09403,0,.76666],223:[.19444,.69444,.10514,0,.53666],230:[0,.43056,.07514,0,.71555],248:[.09722,.52778,.09194,0,.51111],338:[0,.68333,.12028,0,.98499],339:[0,.43056,.07514,0,.71555],710:[0,.69444,.06646,0,.51111],711:[0,.62847,.08295,0,.51111],713:[0,.56167,.10333,0,.51111],714:[0,.69444,.09694,0,.51111],715:[0,.69444,0,0,.51111],728:[0,.69444,.10806,0,.51111],729:[0,.66786,.11752,0,.30667],730:[0,.69444,0,0,.83129],732:[0,.66786,.11585,0,.51111],733:[0,.69444,.1225,0,.51111],915:[0,.68333,.13305,0,.62722],916:[0,.68333,0,0,.81777],920:[0,.68333,.09403,0,.76666],923:[0,.68333,0,0,.69222],926:[0,.68333,.15294,0,.66444],928:[0,.68333,.16389,0,.74333],931:[0,.68333,.12028,0,.71555],933:[0,.68333,.11111,0,.76666],934:[0,.68333,.05986,0,.71555],936:[0,.68333,.11111,0,.76666],937:[0,.68333,.10257,0,.71555],8211:[0,.43056,.09208,0,.51111],8212:[0,.43056,.09208,0,1.02222],8216:[0,.69444,.12417,0,.30667],8217:[0,.69444,.12417,0,.30667],8220:[0,.69444,.1685,0,.51444],8221:[0,.69444,.06961,0,.51444],8463:[0,.68889,0,0,.54028]},"Main-Regular":{32:[0,0,0,0,.25],33:[0,.69444,0,0,.27778],34:[0,.69444,0,0,.5],35:[.19444,.69444,0,0,.83334],36:[.05556,.75,0,0,.5],37:[.05556,.75,0,0,.83334],38:[0,.69444,0,0,.77778],39:[0,.69444,0,0,.27778],40:[.25,.75,0,0,.38889],41:[.25,.75,0,0,.38889],42:[0,.75,0,0,.5],43:[.08333,.58333,0,0,.77778],44:[.19444,.10556,0,0,.27778],45:[0,.43056,0,0,.33333],46:[0,.10556,0,0,.27778],47:[.25,.75,0,0,.5],48:[0,.64444,0,0,.5],49:[0,.64444,0,0,.5],50:[0,.64444,0,0,.5],51:[0,.64444,0,0,.5],52:[0,.64444,0,0,.5],53:[0,.64444,0,0,.5],54:[0,.64444,0,0,.5],55:[0,.64444,0,0,.5],56:[0,.64444,0,0,.5],57:[0,.64444,0,0,.5],58:[0,.43056,0,0,.27778],59:[.19444,.43056,0,0,.27778],60:[.0391,.5391,0,0,.77778],61:[-.13313,.36687,0,0,.77778],62:[.0391,.5391,0,0,.77778],63:[0,.69444,0,0,.47222],64:[0,.69444,0,0,.77778],65:[0,.68333,0,0,.75],66:[0,.68333,0,0,.70834],67:[0,.68333,0,0,.72222],68:[0,.68333,0,0,.76389],69:[0,.68333,0,0,.68056],70:[0,.68333,0,0,.65278],71:[0,.68333,0,0,.78472],72:[0,.68333,0,0,.75],73:[0,.68333,0,0,.36111],74:[0,.68333,0,0,.51389],75:[0,.68333,0,0,.77778],76:[0,.68333,0,0,.625],77:[0,.68333,0,0,.91667],78:[0,.68333,0,0,.75],79:[0,.68333,0,0,.77778],80:[0,.68333,0,0,.68056],81:[.19444,.68333,0,0,.77778],82:[0,.68333,0,0,.73611],83:[0,.68333,0,0,.55556],84:[0,.68333,0,0,.72222],85:[0,.68333,0,0,.75],86:[0,.68333,.01389,0,.75],87:[0,.68333,.01389,0,1.02778],88:[0,.68333,0,0,.75],89:[0,.68333,.025,0,.75],90:[0,.68333,0,0,.61111],91:[.25,.75,0,0,.27778],92:[.25,.75,0,0,.5],93:[.25,.75,0,0,.27778],94:[0,.69444,0,0,.5],95:[.31,.12056,.02778,0,.5],97:[0,.43056,0,0,.5],98:[0,.69444,0,0,.55556],99:[0,.43056,0,0,.44445],100:[0,.69444,0,0,.55556],101:[0,.43056,0,0,.44445],102:[0,.69444,.07778,0,.30556],103:[.19444,.43056,.01389,0,.5],104:[0,.69444,0,0,.55556],105:[0,.66786,0,0,.27778],106:[.19444,.66786,0,0,.30556],107:[0,.69444,0,0,.52778],108:[0,.69444,0,0,.27778],109:[0,.43056,0,0,.83334],110:[0,.43056,0,0,.55556],111:[0,.43056,0,0,.5],112:[.19444,.43056,0,0,.55556],113:[.19444,.43056,0,0,.52778],114:[0,.43056,0,0,.39167],115:[0,.43056,0,0,.39445],116:[0,.61508,0,0,.38889],117:[0,.43056,0,0,.55556],118:[0,.43056,.01389,0,.52778],119:[0,.43056,.01389,0,.72222],120:[0,.43056,0,0,.52778],121:[.19444,.43056,.01389,0,.52778],122:[0,.43056,0,0,.44445],123:[.25,.75,0,0,.5],124:[.25,.75,0,0,.27778],125:[.25,.75,0,0,.5],126:[.35,.31786,0,0,.5],160:[0,0,0,0,.25],163:[0,.69444,0,0,.76909],167:[.19444,.69444,0,0,.44445],168:[0,.66786,0,0,.5],172:[0,.43056,0,0,.66667],176:[0,.69444,0,0,.75],177:[.08333,.58333,0,0,.77778],182:[.19444,.69444,0,0,.61111],184:[.17014,0,0,0,.44445],198:[0,.68333,0,0,.90278],215:[.08333,.58333,0,0,.77778],216:[.04861,.73194,0,0,.77778],223:[0,.69444,0,0,.5],230:[0,.43056,0,0,.72222],247:[.08333,.58333,0,0,.77778],248:[.09722,.52778,0,0,.5],305:[0,.43056,0,0,.27778],338:[0,.68333,0,0,1.01389],339:[0,.43056,0,0,.77778],567:[.19444,.43056,0,0,.30556],710:[0,.69444,0,0,.5],711:[0,.62847,0,0,.5],713:[0,.56778,0,0,.5],714:[0,.69444,0,0,.5],715:[0,.69444,0,0,.5],728:[0,.69444,0,0,.5],729:[0,.66786,0,0,.27778],730:[0,.69444,0,0,.75],732:[0,.66786,0,0,.5],733:[0,.69444,0,0,.5],915:[0,.68333,0,0,.625],916:[0,.68333,0,0,.83334],920:[0,.68333,0,0,.77778],923:[0,.68333,0,0,.69445],926:[0,.68333,0,0,.66667],928:[0,.68333,0,0,.75],931:[0,.68333,0,0,.72222],933:[0,.68333,0,0,.77778],934:[0,.68333,0,0,.72222],936:[0,.68333,0,0,.77778],937:[0,.68333,0,0,.72222],8211:[0,.43056,.02778,0,.5],8212:[0,.43056,.02778,0,1],8216:[0,.69444,0,0,.27778],8217:[0,.69444,0,0,.27778],8220:[0,.69444,0,0,.5],8221:[0,.69444,0,0,.5],8224:[.19444,.69444,0,0,.44445],8225:[.19444,.69444,0,0,.44445],8230:[0,.123,0,0,1.172],8242:[0,.55556,0,0,.275],8407:[0,.71444,.15382,0,.5],8463:[0,.68889,0,0,.54028],8465:[0,.69444,0,0,.72222],8467:[0,.69444,0,.11111,.41667],8472:[.19444,.43056,0,.11111,.63646],8476:[0,.69444,0,0,.72222],8501:[0,.69444,0,0,.61111],8592:[-.13313,.36687,0,0,1],8593:[.19444,.69444,0,0,.5],8594:[-.13313,.36687,0,0,1],8595:[.19444,.69444,0,0,.5],8596:[-.13313,.36687,0,0,1],8597:[.25,.75,0,0,.5],8598:[.19444,.69444,0,0,1],8599:[.19444,.69444,0,0,1],8600:[.19444,.69444,0,0,1],8601:[.19444,.69444,0,0,1],8614:[.011,.511,0,0,1],8617:[.011,.511,0,0,1.126],8618:[.011,.511,0,0,1.126],8636:[-.13313,.36687,0,0,1],8637:[-.13313,.36687,0,0,1],8640:[-.13313,.36687,0,0,1],8641:[-.13313,.36687,0,0,1],8652:[.011,.671,0,0,1],8656:[-.13313,.36687,0,0,1],8657:[.19444,.69444,0,0,.61111],8658:[-.13313,.36687,0,0,1],8659:[.19444,.69444,0,0,.61111],8660:[-.13313,.36687,0,0,1],8661:[.25,.75,0,0,.61111],8704:[0,.69444,0,0,.55556],8706:[0,.69444,.05556,.08334,.5309],8707:[0,.69444,0,0,.55556],8709:[.05556,.75,0,0,.5],8711:[0,.68333,0,0,.83334],8712:[.0391,.5391,0,0,.66667],8715:[.0391,.5391,0,0,.66667],8722:[.08333,.58333,0,0,.77778],8723:[.08333,.58333,0,0,.77778],8725:[.25,.75,0,0,.5],8726:[.25,.75,0,0,.5],8727:[-.03472,.46528,0,0,.5],8728:[-.05555,.44445,0,0,.5],8729:[-.05555,.44445,0,0,.5],8730:[.2,.8,0,0,.83334],8733:[0,.43056,0,0,.77778],8734:[0,.43056,0,0,1],8736:[0,.69224,0,0,.72222],8739:[.25,.75,0,0,.27778],8741:[.25,.75,0,0,.5],8743:[0,.55556,0,0,.66667],8744:[0,.55556,0,0,.66667],8745:[0,.55556,0,0,.66667],8746:[0,.55556,0,0,.66667],8747:[.19444,.69444,.11111,0,.41667],8764:[-.13313,.36687,0,0,.77778],8768:[.19444,.69444,0,0,.27778],8771:[-.03625,.46375,0,0,.77778],8773:[-.022,.589,0,0,.778],8776:[-.01688,.48312,0,0,.77778],8781:[-.03625,.46375,0,0,.77778],8784:[-.133,.673,0,0,.778],8801:[-.03625,.46375,0,0,.77778],8804:[.13597,.63597,0,0,.77778],8805:[.13597,.63597,0,0,.77778],8810:[.0391,.5391,0,0,1],8811:[.0391,.5391,0,0,1],8826:[.0391,.5391,0,0,.77778],8827:[.0391,.5391,0,0,.77778],8834:[.0391,.5391,0,0,.77778],8835:[.0391,.5391,0,0,.77778],8838:[.13597,.63597,0,0,.77778],8839:[.13597,.63597,0,0,.77778],8846:[0,.55556,0,0,.66667],8849:[.13597,.63597,0,0,.77778],8850:[.13597,.63597,0,0,.77778],8851:[0,.55556,0,0,.66667],8852:[0,.55556,0,0,.66667],8853:[.08333,.58333,0,0,.77778],8854:[.08333,.58333,0,0,.77778],8855:[.08333,.58333,0,0,.77778],8856:[.08333,.58333,0,0,.77778],8857:[.08333,.58333,0,0,.77778],8866:[0,.69444,0,0,.61111],8867:[0,.69444,0,0,.61111],8868:[0,.69444,0,0,.77778],8869:[0,.69444,0,0,.77778],8872:[.249,.75,0,0,.867],8900:[-.05555,.44445,0,0,.5],8901:[-.05555,.44445,0,0,.27778],8902:[-.03472,.46528,0,0,.5],8904:[.005,.505,0,0,.9],8942:[.03,.903,0,0,.278],8943:[-.19,.313,0,0,1.172],8945:[-.1,.823,0,0,1.282],8968:[.25,.75,0,0,.44445],8969:[.25,.75,0,0,.44445],8970:[.25,.75,0,0,.44445],8971:[.25,.75,0,0,.44445],8994:[-.14236,.35764,0,0,1],8995:[-.14236,.35764,0,0,1],9136:[.244,.744,0,0,.412],9137:[.244,.745,0,0,.412],9651:[.19444,.69444,0,0,.88889],9657:[-.03472,.46528,0,0,.5],9661:[.19444,.69444,0,0,.88889],9667:[-.03472,.46528,0,0,.5],9711:[.19444,.69444,0,0,1],9824:[.12963,.69444,0,0,.77778],9825:[.12963,.69444,0,0,.77778],9826:[.12963,.69444,0,0,.77778],9827:[.12963,.69444,0,0,.77778],9837:[0,.75,0,0,.38889],9838:[.19444,.69444,0,0,.38889],9839:[.19444,.69444,0,0,.38889],10216:[.25,.75,0,0,.38889],10217:[.25,.75,0,0,.38889],10222:[.244,.744,0,0,.412],10223:[.244,.745,0,0,.412],10229:[.011,.511,0,0,1.609],10230:[.011,.511,0,0,1.638],10231:[.011,.511,0,0,1.859],10232:[.024,.525,0,0,1.609],10233:[.024,.525,0,0,1.638],10234:[.024,.525,0,0,1.858],10236:[.011,.511,0,0,1.638],10815:[0,.68333,0,0,.75],10927:[.13597,.63597,0,0,.77778],10928:[.13597,.63597,0,0,.77778],57376:[.19444,.69444,0,0,0]},"Math-BoldItalic":{32:[0,0,0,0,.25],48:[0,.44444,0,0,.575],49:[0,.44444,0,0,.575],50:[0,.44444,0,0,.575],51:[.19444,.44444,0,0,.575],52:[.19444,.44444,0,0,.575],53:[.19444,.44444,0,0,.575],54:[0,.64444,0,0,.575],55:[.19444,.44444,0,0,.575],56:[0,.64444,0,0,.575],57:[.19444,.44444,0,0,.575],65:[0,.68611,0,0,.86944],66:[0,.68611,.04835,0,.8664],67:[0,.68611,.06979,0,.81694],68:[0,.68611,.03194,0,.93812],69:[0,.68611,.05451,0,.81007],70:[0,.68611,.15972,0,.68889],71:[0,.68611,0,0,.88673],72:[0,.68611,.08229,0,.98229],73:[0,.68611,.07778,0,.51111],74:[0,.68611,.10069,0,.63125],75:[0,.68611,.06979,0,.97118],76:[0,.68611,0,0,.75555],77:[0,.68611,.11424,0,1.14201],78:[0,.68611,.11424,0,.95034],79:[0,.68611,.03194,0,.83666],80:[0,.68611,.15972,0,.72309],81:[.19444,.68611,0,0,.86861],82:[0,.68611,.00421,0,.87235],83:[0,.68611,.05382,0,.69271],84:[0,.68611,.15972,0,.63663],85:[0,.68611,.11424,0,.80027],86:[0,.68611,.25555,0,.67778],87:[0,.68611,.15972,0,1.09305],88:[0,.68611,.07778,0,.94722],89:[0,.68611,.25555,0,.67458],90:[0,.68611,.06979,0,.77257],97:[0,.44444,0,0,.63287],98:[0,.69444,0,0,.52083],99:[0,.44444,0,0,.51342],100:[0,.69444,0,0,.60972],101:[0,.44444,0,0,.55361],102:[.19444,.69444,.11042,0,.56806],103:[.19444,.44444,.03704,0,.5449],104:[0,.69444,0,0,.66759],105:[0,.69326,0,0,.4048],106:[.19444,.69326,.0622,0,.47083],107:[0,.69444,.01852,0,.6037],108:[0,.69444,.0088,0,.34815],109:[0,.44444,0,0,1.0324],110:[0,.44444,0,0,.71296],111:[0,.44444,0,0,.58472],112:[.19444,.44444,0,0,.60092],113:[.19444,.44444,.03704,0,.54213],114:[0,.44444,.03194,0,.5287],115:[0,.44444,0,0,.53125],116:[0,.63492,0,0,.41528],117:[0,.44444,0,0,.68102],118:[0,.44444,.03704,0,.56666],119:[0,.44444,.02778,0,.83148],120:[0,.44444,0,0,.65903],121:[.19444,.44444,.03704,0,.59028],122:[0,.44444,.04213,0,.55509],160:[0,0,0,0,.25],915:[0,.68611,.15972,0,.65694],916:[0,.68611,0,0,.95833],920:[0,.68611,.03194,0,.86722],923:[0,.68611,0,0,.80555],926:[0,.68611,.07458,0,.84125],928:[0,.68611,.08229,0,.98229],931:[0,.68611,.05451,0,.88507],933:[0,.68611,.15972,0,.67083],934:[0,.68611,0,0,.76666],936:[0,.68611,.11653,0,.71402],937:[0,.68611,.04835,0,.8789],945:[0,.44444,0,0,.76064],946:[.19444,.69444,.03403,0,.65972],947:[.19444,.44444,.06389,0,.59003],948:[0,.69444,.03819,0,.52222],949:[0,.44444,0,0,.52882],950:[.19444,.69444,.06215,0,.50833],951:[.19444,.44444,.03704,0,.6],952:[0,.69444,.03194,0,.5618],953:[0,.44444,0,0,.41204],954:[0,.44444,0,0,.66759],955:[0,.69444,0,0,.67083],956:[.19444,.44444,0,0,.70787],957:[0,.44444,.06898,0,.57685],958:[.19444,.69444,.03021,0,.50833],959:[0,.44444,0,0,.58472],960:[0,.44444,.03704,0,.68241],961:[.19444,.44444,0,0,.6118],962:[.09722,.44444,.07917,0,.42361],963:[0,.44444,.03704,0,.68588],964:[0,.44444,.13472,0,.52083],965:[0,.44444,.03704,0,.63055],966:[.19444,.44444,0,0,.74722],967:[.19444,.44444,0,0,.71805],968:[.19444,.69444,.03704,0,.75833],969:[0,.44444,.03704,0,.71782],977:[0,.69444,0,0,.69155],981:[.19444,.69444,0,0,.7125],982:[0,.44444,.03194,0,.975],1009:[.19444,.44444,0,0,.6118],1013:[0,.44444,0,0,.48333],57649:[0,.44444,0,0,.39352],57911:[.19444,.44444,0,0,.43889]},"Math-Italic":{32:[0,0,0,0,.25],48:[0,.43056,0,0,.5],49:[0,.43056,0,0,.5],50:[0,.43056,0,0,.5],51:[.19444,.43056,0,0,.5],52:[.19444,.43056,0,0,.5],53:[.19444,.43056,0,0,.5],54:[0,.64444,0,0,.5],55:[.19444,.43056,0,0,.5],56:[0,.64444,0,0,.5],57:[.19444,.43056,0,0,.5],65:[0,.68333,0,.13889,.75],66:[0,.68333,.05017,.08334,.75851],67:[0,.68333,.07153,.08334,.71472],68:[0,.68333,.02778,.05556,.82792],69:[0,.68333,.05764,.08334,.7382],70:[0,.68333,.13889,.08334,.64306],71:[0,.68333,0,.08334,.78625],72:[0,.68333,.08125,.05556,.83125],73:[0,.68333,.07847,.11111,.43958],74:[0,.68333,.09618,.16667,.55451],75:[0,.68333,.07153,.05556,.84931],76:[0,.68333,0,.02778,.68056],77:[0,.68333,.10903,.08334,.97014],78:[0,.68333,.10903,.08334,.80347],79:[0,.68333,.02778,.08334,.76278],80:[0,.68333,.13889,.08334,.64201],81:[.19444,.68333,0,.08334,.79056],82:[0,.68333,.00773,.08334,.75929],83:[0,.68333,.05764,.08334,.6132],84:[0,.68333,.13889,.08334,.58438],85:[0,.68333,.10903,.02778,.68278],86:[0,.68333,.22222,0,.58333],87:[0,.68333,.13889,0,.94445],88:[0,.68333,.07847,.08334,.82847],89:[0,.68333,.22222,0,.58056],90:[0,.68333,.07153,.08334,.68264],97:[0,.43056,0,0,.52859],98:[0,.69444,0,0,.42917],99:[0,.43056,0,.05556,.43276],100:[0,.69444,0,.16667,.52049],101:[0,.43056,0,.05556,.46563],102:[.19444,.69444,.10764,.16667,.48959],103:[.19444,.43056,.03588,.02778,.47697],104:[0,.69444,0,0,.57616],105:[0,.65952,0,0,.34451],106:[.19444,.65952,.05724,0,.41181],107:[0,.69444,.03148,0,.5206],108:[0,.69444,.01968,.08334,.29838],109:[0,.43056,0,0,.87801],110:[0,.43056,0,0,.60023],111:[0,.43056,0,.05556,.48472],112:[.19444,.43056,0,.08334,.50313],113:[.19444,.43056,.03588,.08334,.44641],114:[0,.43056,.02778,.05556,.45116],115:[0,.43056,0,.05556,.46875],116:[0,.61508,0,.08334,.36111],117:[0,.43056,0,.02778,.57246],118:[0,.43056,.03588,.02778,.48472],119:[0,.43056,.02691,.08334,.71592],120:[0,.43056,0,.02778,.57153],121:[.19444,.43056,.03588,.05556,.49028],122:[0,.43056,.04398,.05556,.46505],160:[0,0,0,0,.25],915:[0,.68333,.13889,.08334,.61528],916:[0,.68333,0,.16667,.83334],920:[0,.68333,.02778,.08334,.76278],923:[0,.68333,0,.16667,.69445],926:[0,.68333,.07569,.08334,.74236],928:[0,.68333,.08125,.05556,.83125],931:[0,.68333,.05764,.08334,.77986],933:[0,.68333,.13889,.05556,.58333],934:[0,.68333,0,.08334,.66667],936:[0,.68333,.11,.05556,.61222],937:[0,.68333,.05017,.08334,.7724],945:[0,.43056,.0037,.02778,.6397],946:[.19444,.69444,.05278,.08334,.56563],947:[.19444,.43056,.05556,0,.51773],948:[0,.69444,.03785,.05556,.44444],949:[0,.43056,0,.08334,.46632],950:[.19444,.69444,.07378,.08334,.4375],951:[.19444,.43056,.03588,.05556,.49653],952:[0,.69444,.02778,.08334,.46944],953:[0,.43056,0,.05556,.35394],954:[0,.43056,0,0,.57616],955:[0,.69444,0,0,.58334],956:[.19444,.43056,0,.02778,.60255],957:[0,.43056,.06366,.02778,.49398],958:[.19444,.69444,.04601,.11111,.4375],959:[0,.43056,0,.05556,.48472],960:[0,.43056,.03588,0,.57003],961:[.19444,.43056,0,.08334,.51702],962:[.09722,.43056,.07986,.08334,.36285],963:[0,.43056,.03588,0,.57141],964:[0,.43056,.1132,.02778,.43715],965:[0,.43056,.03588,.02778,.54028],966:[.19444,.43056,0,.08334,.65417],967:[.19444,.43056,0,.05556,.62569],968:[.19444,.69444,.03588,.11111,.65139],969:[0,.43056,.03588,0,.62245],977:[0,.69444,0,.08334,.59144],981:[.19444,.69444,0,.08334,.59583],982:[0,.43056,.02778,0,.82813],1009:[.19444,.43056,0,.08334,.51702],1013:[0,.43056,0,.05556,.4059],57649:[0,.43056,0,.02778,.32246],57911:[.19444,.43056,0,.08334,.38403]},"SansSerif-Bold":{32:[0,0,0,0,.25],33:[0,.69444,0,0,.36667],34:[0,.69444,0,0,.55834],35:[.19444,.69444,0,0,.91667],36:[.05556,.75,0,0,.55],37:[.05556,.75,0,0,1.02912],38:[0,.69444,0,0,.83056],39:[0,.69444,0,0,.30556],40:[.25,.75,0,0,.42778],41:[.25,.75,0,0,.42778],42:[0,.75,0,0,.55],43:[.11667,.61667,0,0,.85556],44:[.10556,.13056,0,0,.30556],45:[0,.45833,0,0,.36667],46:[0,.13056,0,0,.30556],47:[.25,.75,0,0,.55],48:[0,.69444,0,0,.55],49:[0,.69444,0,0,.55],50:[0,.69444,0,0,.55],51:[0,.69444,0,0,.55],52:[0,.69444,0,0,.55],53:[0,.69444,0,0,.55],54:[0,.69444,0,0,.55],55:[0,.69444,0,0,.55],56:[0,.69444,0,0,.55],57:[0,.69444,0,0,.55],58:[0,.45833,0,0,.30556],59:[.10556,.45833,0,0,.30556],61:[-.09375,.40625,0,0,.85556],63:[0,.69444,0,0,.51945],64:[0,.69444,0,0,.73334],65:[0,.69444,0,0,.73334],66:[0,.69444,0,0,.73334],67:[0,.69444,0,0,.70278],68:[0,.69444,0,0,.79445],69:[0,.69444,0,0,.64167],70:[0,.69444,0,0,.61111],71:[0,.69444,0,0,.73334],72:[0,.69444,0,0,.79445],73:[0,.69444,0,0,.33056],74:[0,.69444,0,0,.51945],75:[0,.69444,0,0,.76389],76:[0,.69444,0,0,.58056],77:[0,.69444,0,0,.97778],78:[0,.69444,0,0,.79445],79:[0,.69444,0,0,.79445],80:[0,.69444,0,0,.70278],81:[.10556,.69444,0,0,.79445],82:[0,.69444,0,0,.70278],83:[0,.69444,0,0,.61111],84:[0,.69444,0,0,.73334],85:[0,.69444,0,0,.76389],86:[0,.69444,.01528,0,.73334],87:[0,.69444,.01528,0,1.03889],88:[0,.69444,0,0,.73334],89:[0,.69444,.0275,0,.73334],90:[0,.69444,0,0,.67223],91:[.25,.75,0,0,.34306],93:[.25,.75,0,0,.34306],94:[0,.69444,0,0,.55],95:[.35,.10833,.03056,0,.55],97:[0,.45833,0,0,.525],98:[0,.69444,0,0,.56111],99:[0,.45833,0,0,.48889],100:[0,.69444,0,0,.56111],101:[0,.45833,0,0,.51111],102:[0,.69444,.07639,0,.33611],103:[.19444,.45833,.01528,0,.55],104:[0,.69444,0,0,.56111],105:[0,.69444,0,0,.25556],106:[.19444,.69444,0,0,.28611],107:[0,.69444,0,0,.53056],108:[0,.69444,0,0,.25556],109:[0,.45833,0,0,.86667],110:[0,.45833,0,0,.56111],111:[0,.45833,0,0,.55],112:[.19444,.45833,0,0,.56111],113:[.19444,.45833,0,0,.56111],114:[0,.45833,.01528,0,.37222],115:[0,.45833,0,0,.42167],116:[0,.58929,0,0,.40417],117:[0,.45833,0,0,.56111],118:[0,.45833,.01528,0,.5],119:[0,.45833,.01528,0,.74445],120:[0,.45833,0,0,.5],121:[.19444,.45833,.01528,0,.5],122:[0,.45833,0,0,.47639],126:[.35,.34444,0,0,.55],160:[0,0,0,0,.25],168:[0,.69444,0,0,.55],176:[0,.69444,0,0,.73334],180:[0,.69444,0,0,.55],184:[.17014,0,0,0,.48889],305:[0,.45833,0,0,.25556],567:[.19444,.45833,0,0,.28611],710:[0,.69444,0,0,.55],711:[0,.63542,0,0,.55],713:[0,.63778,0,0,.55],728:[0,.69444,0,0,.55],729:[0,.69444,0,0,.30556],730:[0,.69444,0,0,.73334],732:[0,.69444,0,0,.55],733:[0,.69444,0,0,.55],915:[0,.69444,0,0,.58056],916:[0,.69444,0,0,.91667],920:[0,.69444,0,0,.85556],923:[0,.69444,0,0,.67223],926:[0,.69444,0,0,.73334],928:[0,.69444,0,0,.79445],931:[0,.69444,0,0,.79445],933:[0,.69444,0,0,.85556],934:[0,.69444,0,0,.79445],936:[0,.69444,0,0,.85556],937:[0,.69444,0,0,.79445],8211:[0,.45833,.03056,0,.55],8212:[0,.45833,.03056,0,1.10001],8216:[0,.69444,0,0,.30556],8217:[0,.69444,0,0,.30556],8220:[0,.69444,0,0,.55834],8221:[0,.69444,0,0,.55834]},"SansSerif-Italic":{32:[0,0,0,0,.25],33:[0,.69444,.05733,0,.31945],34:[0,.69444,.00316,0,.5],35:[.19444,.69444,.05087,0,.83334],36:[.05556,.75,.11156,0,.5],37:[.05556,.75,.03126,0,.83334],38:[0,.69444,.03058,0,.75834],39:[0,.69444,.07816,0,.27778],40:[.25,.75,.13164,0,.38889],41:[.25,.75,.02536,0,.38889],42:[0,.75,.11775,0,.5],43:[.08333,.58333,.02536,0,.77778],44:[.125,.08333,0,0,.27778],45:[0,.44444,.01946,0,.33333],46:[0,.08333,0,0,.27778],47:[.25,.75,.13164,0,.5],48:[0,.65556,.11156,0,.5],49:[0,.65556,.11156,0,.5],50:[0,.65556,.11156,0,.5],51:[0,.65556,.11156,0,.5],52:[0,.65556,.11156,0,.5],53:[0,.65556,.11156,0,.5],54:[0,.65556,.11156,0,.5],55:[0,.65556,.11156,0,.5],56:[0,.65556,.11156,0,.5],57:[0,.65556,.11156,0,.5],58:[0,.44444,.02502,0,.27778],59:[.125,.44444,.02502,0,.27778],61:[-.13,.37,.05087,0,.77778],63:[0,.69444,.11809,0,.47222],64:[0,.69444,.07555,0,.66667],65:[0,.69444,0,0,.66667],66:[0,.69444,.08293,0,.66667],67:[0,.69444,.11983,0,.63889],68:[0,.69444,.07555,0,.72223],69:[0,.69444,.11983,0,.59722],70:[0,.69444,.13372,0,.56945],71:[0,.69444,.11983,0,.66667],72:[0,.69444,.08094,0,.70834],73:[0,.69444,.13372,0,.27778],74:[0,.69444,.08094,0,.47222],75:[0,.69444,.11983,0,.69445],76:[0,.69444,0,0,.54167],77:[0,.69444,.08094,0,.875],78:[0,.69444,.08094,0,.70834],79:[0,.69444,.07555,0,.73611],80:[0,.69444,.08293,0,.63889],81:[.125,.69444,.07555,0,.73611],82:[0,.69444,.08293,0,.64584],83:[0,.69444,.09205,0,.55556],84:[0,.69444,.13372,0,.68056],85:[0,.69444,.08094,0,.6875],86:[0,.69444,.1615,0,.66667],87:[0,.69444,.1615,0,.94445],88:[0,.69444,.13372,0,.66667],89:[0,.69444,.17261,0,.66667],90:[0,.69444,.11983,0,.61111],91:[.25,.75,.15942,0,.28889],93:[.25,.75,.08719,0,.28889],94:[0,.69444,.0799,0,.5],95:[.35,.09444,.08616,0,.5],97:[0,.44444,.00981,0,.48056],98:[0,.69444,.03057,0,.51667],99:[0,.44444,.08336,0,.44445],100:[0,.69444,.09483,0,.51667],101:[0,.44444,.06778,0,.44445],102:[0,.69444,.21705,0,.30556],103:[.19444,.44444,.10836,0,.5],104:[0,.69444,.01778,0,.51667],105:[0,.67937,.09718,0,.23889],106:[.19444,.67937,.09162,0,.26667],107:[0,.69444,.08336,0,.48889],108:[0,.69444,.09483,0,.23889],109:[0,.44444,.01778,0,.79445],110:[0,.44444,.01778,0,.51667],111:[0,.44444,.06613,0,.5],112:[.19444,.44444,.0389,0,.51667],113:[.19444,.44444,.04169,0,.51667],114:[0,.44444,.10836,0,.34167],115:[0,.44444,.0778,0,.38333],116:[0,.57143,.07225,0,.36111],117:[0,.44444,.04169,0,.51667],118:[0,.44444,.10836,0,.46111],119:[0,.44444,.10836,0,.68334],120:[0,.44444,.09169,0,.46111],121:[.19444,.44444,.10836,0,.46111],122:[0,.44444,.08752,0,.43472],126:[.35,.32659,.08826,0,.5],160:[0,0,0,0,.25],168:[0,.67937,.06385,0,.5],176:[0,.69444,0,0,.73752],184:[.17014,0,0,0,.44445],305:[0,.44444,.04169,0,.23889],567:[.19444,.44444,.04169,0,.26667],710:[0,.69444,.0799,0,.5],711:[0,.63194,.08432,0,.5],713:[0,.60889,.08776,0,.5],714:[0,.69444,.09205,0,.5],715:[0,.69444,0,0,.5],728:[0,.69444,.09483,0,.5],729:[0,.67937,.07774,0,.27778],730:[0,.69444,0,0,.73752],732:[0,.67659,.08826,0,.5],733:[0,.69444,.09205,0,.5],915:[0,.69444,.13372,0,.54167],916:[0,.69444,0,0,.83334],920:[0,.69444,.07555,0,.77778],923:[0,.69444,0,0,.61111],926:[0,.69444,.12816,0,.66667],928:[0,.69444,.08094,0,.70834],931:[0,.69444,.11983,0,.72222],933:[0,.69444,.09031,0,.77778],934:[0,.69444,.04603,0,.72222],936:[0,.69444,.09031,0,.77778],937:[0,.69444,.08293,0,.72222],8211:[0,.44444,.08616,0,.5],8212:[0,.44444,.08616,0,1],8216:[0,.69444,.07816,0,.27778],8217:[0,.69444,.07816,0,.27778],8220:[0,.69444,.14205,0,.5],8221:[0,.69444,.00316,0,.5]},"SansSerif-Regular":{32:[0,0,0,0,.25],33:[0,.69444,0,0,.31945],34:[0,.69444,0,0,.5],35:[.19444,.69444,0,0,.83334],36:[.05556,.75,0,0,.5],37:[.05556,.75,0,0,.83334],38:[0,.69444,0,0,.75834],39:[0,.69444,0,0,.27778],40:[.25,.75,0,0,.38889],41:[.25,.75,0,0,.38889],42:[0,.75,0,0,.5],43:[.08333,.58333,0,0,.77778],44:[.125,.08333,0,0,.27778],45:[0,.44444,0,0,.33333],46:[0,.08333,0,0,.27778],47:[.25,.75,0,0,.5],48:[0,.65556,0,0,.5],49:[0,.65556,0,0,.5],50:[0,.65556,0,0,.5],51:[0,.65556,0,0,.5],52:[0,.65556,0,0,.5],53:[0,.65556,0,0,.5],54:[0,.65556,0,0,.5],55:[0,.65556,0,0,.5],56:[0,.65556,0,0,.5],57:[0,.65556,0,0,.5],58:[0,.44444,0,0,.27778],59:[.125,.44444,0,0,.27778],61:[-.13,.37,0,0,.77778],63:[0,.69444,0,0,.47222],64:[0,.69444,0,0,.66667],65:[0,.69444,0,0,.66667],66:[0,.69444,0,0,.66667],67:[0,.69444,0,0,.63889],68:[0,.69444,0,0,.72223],69:[0,.69444,0,0,.59722],70:[0,.69444,0,0,.56945],71:[0,.69444,0,0,.66667],72:[0,.69444,0,0,.70834],73:[0,.69444,0,0,.27778],74:[0,.69444,0,0,.47222],75:[0,.69444,0,0,.69445],76:[0,.69444,0,0,.54167],77:[0,.69444,0,0,.875],78:[0,.69444,0,0,.70834],79:[0,.69444,0,0,.73611],80:[0,.69444,0,0,.63889],81:[.125,.69444,0,0,.73611],82:[0,.69444,0,0,.64584],83:[0,.69444,0,0,.55556],84:[0,.69444,0,0,.68056],85:[0,.69444,0,0,.6875],86:[0,.69444,.01389,0,.66667],87:[0,.69444,.01389,0,.94445],88:[0,.69444,0,0,.66667],89:[0,.69444,.025,0,.66667],90:[0,.69444,0,0,.61111],91:[.25,.75,0,0,.28889],93:[.25,.75,0,0,.28889],94:[0,.69444,0,0,.5],95:[.35,.09444,.02778,0,.5],97:[0,.44444,0,0,.48056],98:[0,.69444,0,0,.51667],99:[0,.44444,0,0,.44445],100:[0,.69444,0,0,.51667],101:[0,.44444,0,0,.44445],102:[0,.69444,.06944,0,.30556],103:[.19444,.44444,.01389,0,.5],104:[0,.69444,0,0,.51667],105:[0,.67937,0,0,.23889],106:[.19444,.67937,0,0,.26667],107:[0,.69444,0,0,.48889],108:[0,.69444,0,0,.23889],109:[0,.44444,0,0,.79445],110:[0,.44444,0,0,.51667],111:[0,.44444,0,0,.5],112:[.19444,.44444,0,0,.51667],113:[.19444,.44444,0,0,.51667],114:[0,.44444,.01389,0,.34167],115:[0,.44444,0,0,.38333],116:[0,.57143,0,0,.36111],117:[0,.44444,0,0,.51667],118:[0,.44444,.01389,0,.46111],119:[0,.44444,.01389,0,.68334],120:[0,.44444,0,0,.46111],121:[.19444,.44444,.01389,0,.46111],122:[0,.44444,0,0,.43472],126:[.35,.32659,0,0,.5],160:[0,0,0,0,.25],168:[0,.67937,0,0,.5],176:[0,.69444,0,0,.66667],184:[.17014,0,0,0,.44445],305:[0,.44444,0,0,.23889],567:[.19444,.44444,0,0,.26667],710:[0,.69444,0,0,.5],711:[0,.63194,0,0,.5],713:[0,.60889,0,0,.5],714:[0,.69444,0,0,.5],715:[0,.69444,0,0,.5],728:[0,.69444,0,0,.5],729:[0,.67937,0,0,.27778],730:[0,.69444,0,0,.66667],732:[0,.67659,0,0,.5],733:[0,.69444,0,0,.5],915:[0,.69444,0,0,.54167],916:[0,.69444,0,0,.83334],920:[0,.69444,0,0,.77778],923:[0,.69444,0,0,.61111],926:[0,.69444,0,0,.66667],928:[0,.69444,0,0,.70834],931:[0,.69444,0,0,.72222],933:[0,.69444,0,0,.77778],934:[0,.69444,0,0,.72222],936:[0,.69444,0,0,.77778],937:[0,.69444,0,0,.72222],8211:[0,.44444,.02778,0,.5],8212:[0,.44444,.02778,0,1],8216:[0,.69444,0,0,.27778],8217:[0,.69444,0,0,.27778],8220:[0,.69444,0,0,.5],8221:[0,.69444,0,0,.5]},"Script-Regular":{32:[0,0,0,0,.25],65:[0,.7,.22925,0,.80253],66:[0,.7,.04087,0,.90757],67:[0,.7,.1689,0,.66619],68:[0,.7,.09371,0,.77443],69:[0,.7,.18583,0,.56162],70:[0,.7,.13634,0,.89544],71:[0,.7,.17322,0,.60961],72:[0,.7,.29694,0,.96919],73:[0,.7,.19189,0,.80907],74:[.27778,.7,.19189,0,1.05159],75:[0,.7,.31259,0,.91364],76:[0,.7,.19189,0,.87373],77:[0,.7,.15981,0,1.08031],78:[0,.7,.3525,0,.9015],79:[0,.7,.08078,0,.73787],80:[0,.7,.08078,0,1.01262],81:[0,.7,.03305,0,.88282],82:[0,.7,.06259,0,.85],83:[0,.7,.19189,0,.86767],84:[0,.7,.29087,0,.74697],85:[0,.7,.25815,0,.79996],86:[0,.7,.27523,0,.62204],87:[0,.7,.27523,0,.80532],88:[0,.7,.26006,0,.94445],89:[0,.7,.2939,0,.70961],90:[0,.7,.24037,0,.8212],160:[0,0,0,0,.25]},"Size1-Regular":{32:[0,0,0,0,.25],40:[.35001,.85,0,0,.45834],41:[.35001,.85,0,0,.45834],47:[.35001,.85,0,0,.57778],91:[.35001,.85,0,0,.41667],92:[.35001,.85,0,0,.57778],93:[.35001,.85,0,0,.41667],123:[.35001,.85,0,0,.58334],125:[.35001,.85,0,0,.58334],160:[0,0,0,0,.25],710:[0,.72222,0,0,.55556],732:[0,.72222,0,0,.55556],770:[0,.72222,0,0,.55556],771:[0,.72222,0,0,.55556],8214:[-99e-5,.601,0,0,.77778],8593:[1e-5,.6,0,0,.66667],8595:[1e-5,.6,0,0,.66667],8657:[1e-5,.6,0,0,.77778],8659:[1e-5,.6,0,0,.77778],8719:[.25001,.75,0,0,.94445],8720:[.25001,.75,0,0,.94445],8721:[.25001,.75,0,0,1.05556],8730:[.35001,.85,0,0,1],8739:[-.00599,.606,0,0,.33333],8741:[-.00599,.606,0,0,.55556],8747:[.30612,.805,.19445,0,.47222],8748:[.306,.805,.19445,0,.47222],8749:[.306,.805,.19445,0,.47222],8750:[.30612,.805,.19445,0,.47222],8896:[.25001,.75,0,0,.83334],8897:[.25001,.75,0,0,.83334],8898:[.25001,.75,0,0,.83334],8899:[.25001,.75,0,0,.83334],8968:[.35001,.85,0,0,.47222],8969:[.35001,.85,0,0,.47222],8970:[.35001,.85,0,0,.47222],8971:[.35001,.85,0,0,.47222],9168:[-99e-5,.601,0,0,.66667],10216:[.35001,.85,0,0,.47222],10217:[.35001,.85,0,0,.47222],10752:[.25001,.75,0,0,1.11111],10753:[.25001,.75,0,0,1.11111],10754:[.25001,.75,0,0,1.11111],10756:[.25001,.75,0,0,.83334],10758:[.25001,.75,0,0,.83334]},"Size2-Regular":{32:[0,0,0,0,.25],40:[.65002,1.15,0,0,.59722],41:[.65002,1.15,0,0,.59722],47:[.65002,1.15,0,0,.81111],91:[.65002,1.15,0,0,.47222],92:[.65002,1.15,0,0,.81111],93:[.65002,1.15,0,0,.47222],123:[.65002,1.15,0,0,.66667],125:[.65002,1.15,0,0,.66667],160:[0,0,0,0,.25],710:[0,.75,0,0,1],732:[0,.75,0,0,1],770:[0,.75,0,0,1],771:[0,.75,0,0,1],8719:[.55001,1.05,0,0,1.27778],8720:[.55001,1.05,0,0,1.27778],8721:[.55001,1.05,0,0,1.44445],8730:[.65002,1.15,0,0,1],8747:[.86225,1.36,.44445,0,.55556],8748:[.862,1.36,.44445,0,.55556],8749:[.862,1.36,.44445,0,.55556],8750:[.86225,1.36,.44445,0,.55556],8896:[.55001,1.05,0,0,1.11111],8897:[.55001,1.05,0,0,1.11111],8898:[.55001,1.05,0,0,1.11111],8899:[.55001,1.05,0,0,1.11111],8968:[.65002,1.15,0,0,.52778],8969:[.65002,1.15,0,0,.52778],8970:[.65002,1.15,0,0,.52778],8971:[.65002,1.15,0,0,.52778],10216:[.65002,1.15,0,0,.61111],10217:[.65002,1.15,0,0,.61111],10752:[.55001,1.05,0,0,1.51112],10753:[.55001,1.05,0,0,1.51112],10754:[.55001,1.05,0,0,1.51112],10756:[.55001,1.05,0,0,1.11111],10758:[.55001,1.05,0,0,1.11111]},"Size3-Regular":{32:[0,0,0,0,.25],40:[.95003,1.45,0,0,.73611],41:[.95003,1.45,0,0,.73611],47:[.95003,1.45,0,0,1.04445],91:[.95003,1.45,0,0,.52778],92:[.95003,1.45,0,0,1.04445],93:[.95003,1.45,0,0,.52778],123:[.95003,1.45,0,0,.75],125:[.95003,1.45,0,0,.75],160:[0,0,0,0,.25],710:[0,.75,0,0,1.44445],732:[0,.75,0,0,1.44445],770:[0,.75,0,0,1.44445],771:[0,.75,0,0,1.44445],8730:[.95003,1.45,0,0,1],8968:[.95003,1.45,0,0,.58334],8969:[.95003,1.45,0,0,.58334],8970:[.95003,1.45,0,0,.58334],8971:[.95003,1.45,0,0,.58334],10216:[.95003,1.45,0,0,.75],10217:[.95003,1.45,0,0,.75]},"Size4-Regular":{32:[0,0,0,0,.25],40:[1.25003,1.75,0,0,.79167],41:[1.25003,1.75,0,0,.79167],47:[1.25003,1.75,0,0,1.27778],91:[1.25003,1.75,0,0,.58334],92:[1.25003,1.75,0,0,1.27778],93:[1.25003,1.75,0,0,.58334],123:[1.25003,1.75,0,0,.80556],125:[1.25003,1.75,0,0,.80556],160:[0,0,0,0,.25],710:[0,.825,0,0,1.8889],732:[0,.825,0,0,1.8889],770:[0,.825,0,0,1.8889],771:[0,.825,0,0,1.8889],8730:[1.25003,1.75,0,0,1],8968:[1.25003,1.75,0,0,.63889],8969:[1.25003,1.75,0,0,.63889],8970:[1.25003,1.75,0,0,.63889],8971:[1.25003,1.75,0,0,.63889],9115:[.64502,1.155,0,0,.875],9116:[1e-5,.6,0,0,.875],9117:[.64502,1.155,0,0,.875],9118:[.64502,1.155,0,0,.875],9119:[1e-5,.6,0,0,.875],9120:[.64502,1.155,0,0,.875],9121:[.64502,1.155,0,0,.66667],9122:[-99e-5,.601,0,0,.66667],9123:[.64502,1.155,0,0,.66667],9124:[.64502,1.155,0,0,.66667],9125:[-99e-5,.601,0,0,.66667],9126:[.64502,1.155,0,0,.66667],9127:[1e-5,.9,0,0,.88889],9128:[.65002,1.15,0,0,.88889],9129:[.90001,0,0,0,.88889],9130:[0,.3,0,0,.88889],9131:[1e-5,.9,0,0,.88889],9132:[.65002,1.15,0,0,.88889],9133:[.90001,0,0,0,.88889],9143:[.88502,.915,0,0,1.05556],10216:[1.25003,1.75,0,0,.80556],10217:[1.25003,1.75,0,0,.80556],57344:[-.00499,.605,0,0,1.05556],57345:[-.00499,.605,0,0,1.05556],57680:[0,.12,0,0,.45],57681:[0,.12,0,0,.45],57682:[0,.12,0,0,.45],57683:[0,.12,0,0,.45]},"Typewriter-Regular":{32:[0,0,0,0,.525],33:[0,.61111,0,0,.525],34:[0,.61111,0,0,.525],35:[0,.61111,0,0,.525],36:[.08333,.69444,0,0,.525],37:[.08333,.69444,0,0,.525],38:[0,.61111,0,0,.525],39:[0,.61111,0,0,.525],40:[.08333,.69444,0,0,.525],41:[.08333,.69444,0,0,.525],42:[0,.52083,0,0,.525],43:[-.08056,.53055,0,0,.525],44:[.13889,.125,0,0,.525],45:[-.08056,.53055,0,0,.525],46:[0,.125,0,0,.525],47:[.08333,.69444,0,0,.525],48:[0,.61111,0,0,.525],49:[0,.61111,0,0,.525],50:[0,.61111,0,0,.525],51:[0,.61111,0,0,.525],52:[0,.61111,0,0,.525],53:[0,.61111,0,0,.525],54:[0,.61111,0,0,.525],55:[0,.61111,0,0,.525],56:[0,.61111,0,0,.525],57:[0,.61111,0,0,.525],58:[0,.43056,0,0,.525],59:[.13889,.43056,0,0,.525],60:[-.05556,.55556,0,0,.525],61:[-.19549,.41562,0,0,.525],62:[-.05556,.55556,0,0,.525],63:[0,.61111,0,0,.525],64:[0,.61111,0,0,.525],65:[0,.61111,0,0,.525],66:[0,.61111,0,0,.525],67:[0,.61111,0,0,.525],68:[0,.61111,0,0,.525],69:[0,.61111,0,0,.525],70:[0,.61111,0,0,.525],71:[0,.61111,0,0,.525],72:[0,.61111,0,0,.525],73:[0,.61111,0,0,.525],74:[0,.61111,0,0,.525],75:[0,.61111,0,0,.525],76:[0,.61111,0,0,.525],77:[0,.61111,0,0,.525],78:[0,.61111,0,0,.525],79:[0,.61111,0,0,.525],80:[0,.61111,0,0,.525],81:[.13889,.61111,0,0,.525],82:[0,.61111,0,0,.525],83:[0,.61111,0,0,.525],84:[0,.61111,0,0,.525],85:[0,.61111,0,0,.525],86:[0,.61111,0,0,.525],87:[0,.61111,0,0,.525],88:[0,.61111,0,0,.525],89:[0,.61111,0,0,.525],90:[0,.61111,0,0,.525],91:[.08333,.69444,0,0,.525],92:[.08333,.69444,0,0,.525],93:[.08333,.69444,0,0,.525],94:[0,.61111,0,0,.525],95:[.09514,0,0,0,.525],96:[0,.61111,0,0,.525],97:[0,.43056,0,0,.525],98:[0,.61111,0,0,.525],99:[0,.43056,0,0,.525],100:[0,.61111,0,0,.525],101:[0,.43056,0,0,.525],102:[0,.61111,0,0,.525],103:[.22222,.43056,0,0,.525],104:[0,.61111,0,0,.525],105:[0,.61111,0,0,.525],106:[.22222,.61111,0,0,.525],107:[0,.61111,0,0,.525],108:[0,.61111,0,0,.525],109:[0,.43056,0,0,.525],110:[0,.43056,0,0,.525],111:[0,.43056,0,0,.525],112:[.22222,.43056,0,0,.525],113:[.22222,.43056,0,0,.525],114:[0,.43056,0,0,.525],115:[0,.43056,0,0,.525],116:[0,.55358,0,0,.525],117:[0,.43056,0,0,.525],118:[0,.43056,0,0,.525],119:[0,.43056,0,0,.525],120:[0,.43056,0,0,.525],121:[.22222,.43056,0,0,.525],122:[0,.43056,0,0,.525],123:[.08333,.69444,0,0,.525],124:[.08333,.69444,0,0,.525],125:[.08333,.69444,0,0,.525],126:[0,.61111,0,0,.525],127:[0,.61111,0,0,.525],160:[0,0,0,0,.525],176:[0,.61111,0,0,.525],184:[.19445,0,0,0,.525],305:[0,.43056,0,0,.525],567:[.22222,.43056,0,0,.525],711:[0,.56597,0,0,.525],713:[0,.56555,0,0,.525],714:[0,.61111,0,0,.525],715:[0,.61111,0,0,.525],728:[0,.61111,0,0,.525],730:[0,.61111,0,0,.525],770:[0,.61111,0,0,.525],771:[0,.61111,0,0,.525],776:[0,.61111,0,0,.525],915:[0,.61111,0,0,.525],916:[0,.61111,0,0,.525],920:[0,.61111,0,0,.525],923:[0,.61111,0,0,.525],926:[0,.61111,0,0,.525],928:[0,.61111,0,0,.525],931:[0,.61111,0,0,.525],933:[0,.61111,0,0,.525],934:[0,.61111,0,0,.525],936:[0,.61111,0,0,.525],937:[0,.61111,0,0,.525],8216:[0,.61111,0,0,.525],8217:[0,.61111,0,0,.525],8242:[0,.61111,0,0,.525],9251:[.11111,.21944,0,0,.525]}},ma={slant:[.25,.25,.25],space:[0,0,0],stretch:[0,0,0],shrink:[0,0,0],xHeight:[.431,.431,.431],quad:[1,1.171,1.472],extraSpace:[0,0,0],num1:[.677,.732,.925],num2:[.394,.384,.387],num3:[.444,.471,.504],denom1:[.686,.752,1.025],denom2:[.345,.344,.532],sup1:[.413,.503,.504],sup2:[.363,.431,.404],sup3:[.289,.286,.294],sub1:[.15,.143,.2],sub2:[.247,.286,.4],supDrop:[.386,.353,.494],subDrop:[.05,.071,.1],delim1:[2.39,1.7,1.98],delim2:[1.01,1.157,1.42],axisHeight:[.25,.25,.25],defaultRuleThickness:[.04,.049,.049],bigOpSpacing1:[.111,.111,.111],bigOpSpacing2:[.166,.166,.166],bigOpSpacing3:[.2,.2,.2],bigOpSpacing4:[.6,.611,.611],bigOpSpacing5:[.1,.143,.143],sqrtRuleThickness:[.04,.04,.04],ptPerEm:[10,10,10],doubleRuleSep:[.2,.2,.2],arrayRuleWidth:[.04,.04,.04],fboxsep:[.3,.3,.3],fboxrule:[.04,.04,.04]},ha={Å:`A`,Ð:`D`,Þ:`o`,å:`a`,ð:`d`,þ:`o`,А:`A`,Б:`B`,В:`B`,Г:`F`,Д:`A`,Е:`E`,Ж:`K`,З:`3`,И:`N`,Й:`N`,К:`K`,Л:`N`,М:`M`,Н:`H`,О:`O`,П:`N`,Р:`P`,С:`C`,Т:`T`,У:`y`,Ф:`O`,Х:`X`,Ц:`U`,Ч:`h`,Ш:`W`,Щ:`W`,Ъ:`B`,Ы:`X`,Ь:`B`,Э:`3`,Ю:`X`,Я:`R`,а:`a`,б:`b`,в:`a`,г:`r`,д:`y`,е:`e`,ж:`m`,з:`e`,и:`n`,й:`n`,к:`n`,л:`n`,м:`m`,н:`n`,о:`o`,п:`n`,р:`p`,с:`c`,т:`o`,у:`y`,ф:`b`,х:`x`,ц:`n`,ч:`n`,ш:`w`,щ:`w`,ъ:`a`,ы:`m`,ь:`a`,э:`e`,ю:`m`,я:`r`};function ga(e,t){pa[e]=t}function _a(e,t,n){if(!pa[t])throw Error(`Font metrics not found for font: `+t+`.`);var r=e.charCodeAt(0),i=pa[t][r];if(!i&&e[0]in ha&&(r=ha[e[0]].charCodeAt(0),i=pa[t][r]),!i&&n===`text`&&Ai(r)&&(i=pa[t][77]),i)return{depth:i[0],height:i[1],italic:i[2],skew:i[3],width:i[4]}}var va={};function ya(e){var t=e>=5?0:e>=3?1:2;if(!va[t]){var n=va[t]={cssEmPerMu:ma.quad[t]/18};for(var r of Object.keys(ma))n[r]=ma[r][t]}return va[t]}var ba={math:{},text:{}};function I(e,t,n,r,i,a){ba[e][i]={font:t,group:n,replace:r},a&&r&&(ba[e][r]=ba[e][i])}var L=`math`,R=`text`,z=`main`,B=`ams`,xa=`accent-token`,V=`bin`,Sa=`close`,Ca=`inner`,H=`mathord`,wa=`op-token`,Ta=`open`,Ea=`punct`,U=`rel`,Da=`spacing`,W=`textord`;I(L,z,U,`≡`,`\\equiv`,!0),I(L,z,U,`≺`,`\\prec`,!0),I(L,z,U,`≻`,`\\succ`,!0),I(L,z,U,`∼`,`\\sim`,!0),I(L,z,U,`⊥`,`\\perp`),I(L,z,U,`⪯`,`\\preceq`,!0),I(L,z,U,`⪰`,`\\succeq`,!0),I(L,z,U,`≃`,`\\simeq`,!0),I(L,z,U,`∣`,`\\mid`,!0),I(L,z,U,`≪`,`\\ll`,!0),I(L,z,U,`≫`,`\\gg`,!0),I(L,z,U,`≍`,`\\asymp`,!0),I(L,z,U,`∥`,`\\parallel`),I(L,z,U,`⋈`,`\\bowtie`,!0),I(L,z,U,`⌣`,`\\smile`,!0),I(L,z,U,`⊑`,`\\sqsubseteq`,!0),I(L,z,U,`⊒`,`\\sqsupseteq`,!0),I(L,z,U,`≐`,`\\doteq`,!0),I(L,z,U,`⌢`,`\\frown`,!0),I(L,z,U,`∋`,`\\ni`,!0),I(L,z,U,`∝`,`\\propto`,!0),I(L,z,U,`⊢`,`\\vdash`,!0),I(L,z,U,`⊣`,`\\dashv`,!0),I(L,z,U,`∋`,`\\owns`),I(L,z,Ea,`.`,`\\ldotp`),I(L,z,Ea,`⋅`,`\\cdotp`),I(L,z,Ea,`⋅`,`·`),I(R,z,W,`⋅`,`·`),I(L,z,W,`#`,`\\#`),I(R,z,W,`#`,`\\#`),I(L,z,W,`&`,`\\&`),I(R,z,W,`&`,`\\&`),I(L,z,W,`ℵ`,`\\aleph`,!0),I(L,z,W,`∀`,`\\forall`,!0),I(L,z,W,`ℏ`,`\\hbar`,!0),I(L,z,W,`∃`,`\\exists`,!0),I(L,z,W,`∇`,`\\nabla`,!0),I(L,z,W,`♭`,`\\flat`,!0),I(L,z,W,`ℓ`,`\\ell`,!0),I(L,z,W,`♮`,`\\natural`,!0),I(L,z,W,`♣`,`\\clubsuit`,!0),I(L,z,W,`℘`,`\\wp`,!0),I(L,z,W,`♯`,`\\sharp`,!0),I(L,z,W,`♢`,`\\diamondsuit`,!0),I(L,z,W,`ℜ`,`\\Re`,!0),I(L,z,W,`♡`,`\\heartsuit`,!0),I(L,z,W,`ℑ`,`\\Im`,!0),I(L,z,W,`♠`,`\\spadesuit`,!0),I(L,z,W,`§`,`\\S`,!0),I(R,z,W,`§`,`\\S`),I(L,z,W,`¶`,`\\P`,!0),I(R,z,W,`¶`,`\\P`),I(L,z,W,`†`,`\\dag`),I(R,z,W,`†`,`\\dag`),I(R,z,W,`†`,`\\textdagger`),I(L,z,W,`‡`,`\\ddag`),I(R,z,W,`‡`,`\\ddag`),I(R,z,W,`‡`,`\\textdaggerdbl`),I(L,z,Sa,`⎱`,`\\rmoustache`,!0),I(L,z,Ta,`⎰`,`\\lmoustache`,!0),I(L,z,Sa,`⟯`,`\\rgroup`,!0),I(L,z,Ta,`⟮`,`\\lgroup`,!0),I(L,z,V,`∓`,`\\mp`,!0),I(L,z,V,`⊖`,`\\ominus`,!0),I(L,z,V,`⊎`,`\\uplus`,!0),I(L,z,V,`⊓`,`\\sqcap`,!0),I(L,z,V,`∗`,`\\ast`),I(L,z,V,`⊔`,`\\sqcup`,!0),I(L,z,V,`◯`,`\\bigcirc`,!0),I(L,z,V,`∙`,`\\bullet`,!0),I(L,z,V,`‡`,`\\ddagger`),I(L,z,V,`≀`,`\\wr`,!0),I(L,z,V,`⨿`,`\\amalg`),I(L,z,V,`&`,`\\And`),I(L,z,U,`⟵`,`\\longleftarrow`,!0),I(L,z,U,`⇐`,`\\Leftarrow`,!0),I(L,z,U,`⟸`,`\\Longleftarrow`,!0),I(L,z,U,`⟶`,`\\longrightarrow`,!0),I(L,z,U,`⇒`,`\\Rightarrow`,!0),I(L,z,U,`⟹`,`\\Longrightarrow`,!0),I(L,z,U,`↔`,`\\leftrightarrow`,!0),I(L,z,U,`⟷`,`\\longleftrightarrow`,!0),I(L,z,U,`⇔`,`\\Leftrightarrow`,!0),I(L,z,U,`⟺`,`\\Longleftrightarrow`,!0),I(L,z,U,`↦`,`\\mapsto`,!0),I(L,z,U,`⟼`,`\\longmapsto`,!0),I(L,z,U,`↗`,`\\nearrow`,!0),I(L,z,U,`↩`,`\\hookleftarrow`,!0),I(L,z,U,`↪`,`\\hookrightarrow`,!0),I(L,z,U,`↘`,`\\searrow`,!0),I(L,z,U,`↼`,`\\leftharpoonup`,!0),I(L,z,U,`⇀`,`\\rightharpoonup`,!0),I(L,z,U,`↙`,`\\swarrow`,!0),I(L,z,U,`↽`,`\\leftharpoondown`,!0),I(L,z,U,`⇁`,`\\rightharpoondown`,!0),I(L,z,U,`↖`,`\\nwarrow`,!0),I(L,z,U,`⇌`,`\\rightleftharpoons`,!0),I(L,B,U,`≮`,`\\nless`,!0),I(L,B,U,``,`\\@nleqslant`),I(L,B,U,``,`\\@nleqq`),I(L,B,U,`⪇`,`\\lneq`,!0),I(L,B,U,`≨`,`\\lneqq`,!0),I(L,B,U,``,`\\@lvertneqq`),I(L,B,U,`⋦`,`\\lnsim`,!0),I(L,B,U,`⪉`,`\\lnapprox`,!0),I(L,B,U,`⊀`,`\\nprec`,!0),I(L,B,U,`⋠`,`\\npreceq`,!0),I(L,B,U,`⋨`,`\\precnsim`,!0),I(L,B,U,`⪹`,`\\precnapprox`,!0),I(L,B,U,`≁`,`\\nsim`,!0),I(L,B,U,``,`\\@nshortmid`),I(L,B,U,`∤`,`\\nmid`,!0),I(L,B,U,`⊬`,`\\nvdash`,!0),I(L,B,U,`⊭`,`\\nvDash`,!0),I(L,B,U,`⋪`,`\\ntriangleleft`),I(L,B,U,`⋬`,`\\ntrianglelefteq`,!0),I(L,B,U,`⊊`,`\\subsetneq`,!0),I(L,B,U,``,`\\@varsubsetneq`),I(L,B,U,`⫋`,`\\subsetneqq`,!0),I(L,B,U,``,`\\@varsubsetneqq`),I(L,B,U,`≯`,`\\ngtr`,!0),I(L,B,U,``,`\\@ngeqslant`),I(L,B,U,``,`\\@ngeqq`),I(L,B,U,`⪈`,`\\gneq`,!0),I(L,B,U,`≩`,`\\gneqq`,!0),I(L,B,U,``,`\\@gvertneqq`),I(L,B,U,`⋧`,`\\gnsim`,!0),I(L,B,U,`⪊`,`\\gnapprox`,!0),I(L,B,U,`⊁`,`\\nsucc`,!0),I(L,B,U,`⋡`,`\\nsucceq`,!0),I(L,B,U,`⋩`,`\\succnsim`,!0),I(L,B,U,`⪺`,`\\succnapprox`,!0),I(L,B,U,`≆`,`\\ncong`,!0),I(L,B,U,``,`\\@nshortparallel`),I(L,B,U,`∦`,`\\nparallel`,!0),I(L,B,U,`⊯`,`\\nVDash`,!0),I(L,B,U,`⋫`,`\\ntriangleright`),I(L,B,U,`⋭`,`\\ntrianglerighteq`,!0),I(L,B,U,``,`\\@nsupseteqq`),I(L,B,U,`⊋`,`\\supsetneq`,!0),I(L,B,U,``,`\\@varsupsetneq`),I(L,B,U,`⫌`,`\\supsetneqq`,!0),I(L,B,U,``,`\\@varsupsetneqq`),I(L,B,U,`⊮`,`\\nVdash`,!0),I(L,B,U,`⪵`,`\\precneqq`,!0),I(L,B,U,`⪶`,`\\succneqq`,!0),I(L,B,U,``,`\\@nsubseteqq`),I(L,B,V,`⊴`,`\\unlhd`),I(L,B,V,`⊵`,`\\unrhd`),I(L,B,U,`↚`,`\\nleftarrow`,!0),I(L,B,U,`↛`,`\\nrightarrow`,!0),I(L,B,U,`⇍`,`\\nLeftarrow`,!0),I(L,B,U,`⇏`,`\\nRightarrow`,!0),I(L,B,U,`↮`,`\\nleftrightarrow`,!0),I(L,B,U,`⇎`,`\\nLeftrightarrow`,!0),I(L,B,U,`△`,`\\vartriangle`),I(L,B,W,`ℏ`,`\\hslash`),I(L,B,W,`▽`,`\\triangledown`),I(L,B,W,`◊`,`\\lozenge`),I(L,B,W,`Ⓢ`,`\\circledS`),I(L,B,W,`®`,`\\circledR`),I(R,B,W,`®`,`\\circledR`),I(L,B,W,`∡`,`\\measuredangle`,!0),I(L,B,W,`∄`,`\\nexists`),I(L,B,W,`℧`,`\\mho`),I(L,B,W,`Ⅎ`,`\\Finv`,!0),I(L,B,W,`⅁`,`\\Game`,!0),I(L,B,W,`‵`,`\\backprime`),I(L,B,W,`▲`,`\\blacktriangle`),I(L,B,W,`▼`,`\\blacktriangledown`),I(L,B,W,`■`,`\\blacksquare`),I(L,B,W,`⧫`,`\\blacklozenge`),I(L,B,W,`★`,`\\bigstar`),I(L,B,W,`∢`,`\\sphericalangle`,!0),I(L,B,W,`∁`,`\\complement`,!0),I(L,B,W,`ð`,`\\eth`,!0),I(R,z,W,`ð`,`ð`),I(L,B,W,`╱`,`\\diagup`),I(L,B,W,`╲`,`\\diagdown`),I(L,B,W,`□`,`\\square`),I(L,B,W,`□`,`\\Box`),I(L,B,W,`◊`,`\\Diamond`),I(L,B,W,`¥`,`\\yen`,!0),I(R,B,W,`¥`,`\\yen`,!0),I(L,B,W,`✓`,`\\checkmark`,!0),I(R,B,W,`✓`,`\\checkmark`),I(L,B,W,`ℶ`,`\\beth`,!0),I(L,B,W,`ℸ`,`\\daleth`,!0),I(L,B,W,`ℷ`,`\\gimel`,!0),I(L,B,W,`ϝ`,`\\digamma`,!0),I(L,B,W,`ϰ`,`\\varkappa`),I(L,B,Ta,`┌`,`\\@ulcorner`,!0),I(L,B,Sa,`┐`,`\\@urcorner`,!0),I(L,B,Ta,`└`,`\\@llcorner`,!0),I(L,B,Sa,`┘`,`\\@lrcorner`,!0),I(L,B,U,`≦`,`\\leqq`,!0),I(L,B,U,`⩽`,`\\leqslant`,!0),I(L,B,U,`⪕`,`\\eqslantless`,!0),I(L,B,U,`≲`,`\\lesssim`,!0),I(L,B,U,`⪅`,`\\lessapprox`,!0),I(L,B,U,`≊`,`\\approxeq`,!0),I(L,B,V,`⋖`,`\\lessdot`),I(L,B,U,`⋘`,`\\lll`,!0),I(L,B,U,`≶`,`\\lessgtr`,!0),I(L,B,U,`⋚`,`\\lesseqgtr`,!0),I(L,B,U,`⪋`,`\\lesseqqgtr`,!0),I(L,B,U,`≑`,`\\doteqdot`),I(L,B,U,`≓`,`\\risingdotseq`,!0),I(L,B,U,`≒`,`\\fallingdotseq`,!0),I(L,B,U,`∽`,`\\backsim`,!0),I(L,B,U,`⋍`,`\\backsimeq`,!0),I(L,B,U,`⫅`,`\\subseteqq`,!0),I(L,B,U,`⋐`,`\\Subset`,!0),I(L,B,U,`⊏`,`\\sqsubset`,!0),I(L,B,U,`≼`,`\\preccurlyeq`,!0),I(L,B,U,`⋞`,`\\curlyeqprec`,!0),I(L,B,U,`≾`,`\\precsim`,!0),I(L,B,U,`⪷`,`\\precapprox`,!0),I(L,B,U,`⊲`,`\\vartriangleleft`),I(L,B,U,`⊴`,`\\trianglelefteq`),I(L,B,U,`⊨`,`\\vDash`,!0),I(L,B,U,`⊪`,`\\Vvdash`,!0),I(L,B,U,`⌣`,`\\smallsmile`),I(L,B,U,`⌢`,`\\smallfrown`),I(L,B,U,`≏`,`\\bumpeq`,!0),I(L,B,U,`≎`,`\\Bumpeq`,!0),I(L,B,U,`≧`,`\\geqq`,!0),I(L,B,U,`⩾`,`\\geqslant`,!0),I(L,B,U,`⪖`,`\\eqslantgtr`,!0),I(L,B,U,`≳`,`\\gtrsim`,!0),I(L,B,U,`⪆`,`\\gtrapprox`,!0),I(L,B,V,`⋗`,`\\gtrdot`),I(L,B,U,`⋙`,`\\ggg`,!0),I(L,B,U,`≷`,`\\gtrless`,!0),I(L,B,U,`⋛`,`\\gtreqless`,!0),I(L,B,U,`⪌`,`\\gtreqqless`,!0),I(L,B,U,`≖`,`\\eqcirc`,!0),I(L,B,U,`≗`,`\\circeq`,!0),I(L,B,U,`≜`,`\\triangleq`,!0),I(L,B,U,`∼`,`\\thicksim`),I(L,B,U,`≈`,`\\thickapprox`),I(L,B,U,`⫆`,`\\supseteqq`,!0),I(L,B,U,`⋑`,`\\Supset`,!0),I(L,B,U,`⊐`,`\\sqsupset`,!0),I(L,B,U,`≽`,`\\succcurlyeq`,!0),I(L,B,U,`⋟`,`\\curlyeqsucc`,!0),I(L,B,U,`≿`,`\\succsim`,!0),I(L,B,U,`⪸`,`\\succapprox`,!0),I(L,B,U,`⊳`,`\\vartriangleright`),I(L,B,U,`⊵`,`\\trianglerighteq`),I(L,B,U,`⊩`,`\\Vdash`,!0),I(L,B,U,`∣`,`\\shortmid`),I(L,B,U,`∥`,`\\shortparallel`),I(L,B,U,`≬`,`\\between`,!0),I(L,B,U,`⋔`,`\\pitchfork`,!0),I(L,B,U,`∝`,`\\varpropto`),I(L,B,U,`◀`,`\\blacktriangleleft`),I(L,B,U,`∴`,`\\therefore`,!0),I(L,B,U,`∍`,`\\backepsilon`),I(L,B,U,`▶`,`\\blacktriangleright`),I(L,B,U,`∵`,`\\because`,!0),I(L,B,U,`⋘`,`\\llless`),I(L,B,U,`⋙`,`\\gggtr`),I(L,B,V,`⊲`,`\\lhd`),I(L,B,V,`⊳`,`\\rhd`),I(L,B,U,`≂`,`\\eqsim`,!0),I(L,z,U,`⋈`,`\\Join`),I(L,B,U,`≑`,`\\Doteq`,!0),I(L,B,V,`∔`,`\\dotplus`,!0),I(L,B,V,`∖`,`\\smallsetminus`),I(L,B,V,`⋒`,`\\Cap`,!0),I(L,B,V,`⋓`,`\\Cup`,!0),I(L,B,V,`⩞`,`\\doublebarwedge`,!0),I(L,B,V,`⊟`,`\\boxminus`,!0),I(L,B,V,`⊞`,`\\boxplus`,!0),I(L,B,V,`⋇`,`\\divideontimes`,!0),I(L,B,V,`⋉`,`\\ltimes`,!0),I(L,B,V,`⋊`,`\\rtimes`,!0),I(L,B,V,`⋋`,`\\leftthreetimes`,!0),I(L,B,V,`⋌`,`\\rightthreetimes`,!0),I(L,B,V,`⋏`,`\\curlywedge`,!0),I(L,B,V,`⋎`,`\\curlyvee`,!0),I(L,B,V,`⊝`,`\\circleddash`,!0),I(L,B,V,`⊛`,`\\circledast`,!0),I(L,B,V,`⋅`,`\\centerdot`),I(L,B,V,`⊺`,`\\intercal`,!0),I(L,B,V,`⋒`,`\\doublecap`),I(L,B,V,`⋓`,`\\doublecup`),I(L,B,V,`⊠`,`\\boxtimes`,!0),I(L,B,U,`⇢`,`\\dashrightarrow`,!0),I(L,B,U,`⇠`,`\\dashleftarrow`,!0),I(L,B,U,`⇇`,`\\leftleftarrows`,!0),I(L,B,U,`⇆`,`\\leftrightarrows`,!0),I(L,B,U,`⇚`,`\\Lleftarrow`,!0),I(L,B,U,`↞`,`\\twoheadleftarrow`,!0),I(L,B,U,`↢`,`\\leftarrowtail`,!0),I(L,B,U,`↫`,`\\looparrowleft`,!0),I(L,B,U,`⇋`,`\\leftrightharpoons`,!0),I(L,B,U,`↶`,`\\curvearrowleft`,!0),I(L,B,U,`↺`,`\\circlearrowleft`,!0),I(L,B,U,`↰`,`\\Lsh`,!0),I(L,B,U,`⇈`,`\\upuparrows`,!0),I(L,B,U,`↿`,`\\upharpoonleft`,!0),I(L,B,U,`⇃`,`\\downharpoonleft`,!0),I(L,z,U,`⊶`,`\\origof`,!0),I(L,z,U,`⊷`,`\\imageof`,!0),I(L,B,U,`⊸`,`\\multimap`,!0),I(L,B,U,`↭`,`\\leftrightsquigarrow`,!0),I(L,B,U,`⇉`,`\\rightrightarrows`,!0),I(L,B,U,`⇄`,`\\rightleftarrows`,!0),I(L,B,U,`↠`,`\\twoheadrightarrow`,!0),I(L,B,U,`↣`,`\\rightarrowtail`,!0),I(L,B,U,`↬`,`\\looparrowright`,!0),I(L,B,U,`↷`,`\\curvearrowright`,!0),I(L,B,U,`↻`,`\\circlearrowright`,!0),I(L,B,U,`↱`,`\\Rsh`,!0),I(L,B,U,`⇊`,`\\downdownarrows`,!0),I(L,B,U,`↾`,`\\upharpoonright`,!0),I(L,B,U,`⇂`,`\\downharpoonright`,!0),I(L,B,U,`⇝`,`\\rightsquigarrow`,!0),I(L,B,U,`⇝`,`\\leadsto`),I(L,B,U,`⇛`,`\\Rrightarrow`,!0),I(L,B,U,`↾`,`\\restriction`),I(L,z,W,`‘`,"`"),I(L,z,W,`$`,`\\$`),I(R,z,W,`$`,`\\$`),I(R,z,W,`$`,`\\textdollar`),I(L,z,W,`%`,`\\%`),I(R,z,W,`%`,`\\%`),I(L,z,W,`_`,`\\_`),I(R,z,W,`_`,`\\_`),I(R,z,W,`_`,`\\textunderscore`),I(L,z,W,`∠`,`\\angle`,!0),I(L,z,W,`∞`,`\\infty`,!0),I(L,z,W,`′`,`\\prime`),I(L,z,W,`△`,`\\triangle`),I(L,z,W,`Γ`,`\\Gamma`,!0),I(L,z,W,`Δ`,`\\Delta`,!0),I(L,z,W,`Θ`,`\\Theta`,!0),I(L,z,W,`Λ`,`\\Lambda`,!0),I(L,z,W,`Ξ`,`\\Xi`,!0),I(L,z,W,`Π`,`\\Pi`,!0),I(L,z,W,`Σ`,`\\Sigma`,!0),I(L,z,W,`Υ`,`\\Upsilon`,!0),I(L,z,W,`Φ`,`\\Phi`,!0),I(L,z,W,`Ψ`,`\\Psi`,!0),I(L,z,W,`Ω`,`\\Omega`,!0),I(L,z,W,`A`,`Α`),I(L,z,W,`B`,`Β`),I(L,z,W,`E`,`Ε`),I(L,z,W,`Z`,`Ζ`),I(L,z,W,`H`,`Η`),I(L,z,W,`I`,`Ι`),I(L,z,W,`K`,`Κ`),I(L,z,W,`M`,`Μ`),I(L,z,W,`N`,`Ν`),I(L,z,W,`O`,`Ο`),I(L,z,W,`P`,`Ρ`),I(L,z,W,`T`,`Τ`),I(L,z,W,`X`,`Χ`),I(L,z,W,`¬`,`\\neg`,!0),I(L,z,W,`¬`,`\\lnot`),I(L,z,W,`⊤`,`\\top`),I(L,z,W,`⊥`,`\\bot`),I(L,z,W,`∅`,`\\emptyset`),I(L,B,W,`∅`,`\\varnothing`),I(L,z,H,`α`,`\\alpha`,!0),I(L,z,H,`β`,`\\beta`,!0),I(L,z,H,`γ`,`\\gamma`,!0),I(L,z,H,`δ`,`\\delta`,!0),I(L,z,H,`ϵ`,`\\epsilon`,!0),I(L,z,H,`ζ`,`\\zeta`,!0),I(L,z,H,`η`,`\\eta`,!0),I(L,z,H,`θ`,`\\theta`,!0),I(L,z,H,`ι`,`\\iota`,!0),I(L,z,H,`κ`,`\\kappa`,!0),I(L,z,H,`λ`,`\\lambda`,!0),I(L,z,H,`μ`,`\\mu`,!0),I(L,z,H,`ν`,`\\nu`,!0),I(L,z,H,`ξ`,`\\xi`,!0),I(L,z,H,`ο`,`\\omicron`,!0),I(L,z,H,`π`,`\\pi`,!0),I(L,z,H,`ρ`,`\\rho`,!0),I(L,z,H,`σ`,`\\sigma`,!0),I(L,z,H,`τ`,`\\tau`,!0),I(L,z,H,`υ`,`\\upsilon`,!0),I(L,z,H,`ϕ`,`\\phi`,!0),I(L,z,H,`χ`,`\\chi`,!0),I(L,z,H,`ψ`,`\\psi`,!0),I(L,z,H,`ω`,`\\omega`,!0),I(L,z,H,`ε`,`\\varepsilon`,!0),I(L,z,H,`ϑ`,`\\vartheta`,!0),I(L,z,H,`ϖ`,`\\varpi`,!0),I(L,z,H,`ϱ`,`\\varrho`,!0),I(L,z,H,`ς`,`\\varsigma`,!0),I(L,z,H,`φ`,`\\varphi`,!0),I(L,z,V,`∗`,`*`,!0),I(L,z,V,`+`,`+`),I(L,z,V,`−`,`-`,!0),I(L,z,V,`⋅`,`\\cdot`,!0),I(L,z,V,`∘`,`\\circ`,!0),I(L,z,V,`÷`,`\\div`,!0),I(L,z,V,`±`,`\\pm`,!0),I(L,z,V,`×`,`\\times`,!0),I(L,z,V,`∩`,`\\cap`,!0),I(L,z,V,`∪`,`\\cup`,!0),I(L,z,V,`∖`,`\\setminus`,!0),I(L,z,V,`∧`,`\\land`),I(L,z,V,`∨`,`\\lor`),I(L,z,V,`∧`,`\\wedge`,!0),I(L,z,V,`∨`,`\\vee`,!0),I(L,z,W,`√`,`\\surd`),I(L,z,Ta,`⟨`,`\\langle`,!0),I(L,z,Ta,`∣`,`\\lvert`),I(L,z,Ta,`∥`,`\\lVert`),I(L,z,Sa,`?`,`?`),I(L,z,Sa,`!`,`!`),I(L,z,Sa,`⟩`,`\\rangle`,!0),I(L,z,Sa,`∣`,`\\rvert`),I(L,z,Sa,`∥`,`\\rVert`),I(L,z,U,`=`,`=`),I(L,z,U,`:`,`:`),I(L,z,U,`≈`,`\\approx`,!0),I(L,z,U,`≅`,`\\cong`,!0),I(L,z,U,`≥`,`\\ge`),I(L,z,U,`≥`,`\\geq`,!0),I(L,z,U,`←`,`\\gets`),I(L,z,U,`>`,`\\gt`,!0),I(L,z,U,`∈`,`\\in`,!0),I(L,z,U,``,`\\@not`),I(L,z,U,`⊂`,`\\subset`,!0),I(L,z,U,`⊃`,`\\supset`,!0),I(L,z,U,`⊆`,`\\subseteq`,!0),I(L,z,U,`⊇`,`\\supseteq`,!0),I(L,B,U,`⊈`,`\\nsubseteq`,!0),I(L,B,U,`⊉`,`\\nsupseteq`,!0),I(L,z,U,`⊨`,`\\models`),I(L,z,U,`←`,`\\leftarrow`,!0),I(L,z,U,`≤`,`\\le`),I(L,z,U,`≤`,`\\leq`,!0),I(L,z,U,`<`,`\\lt`,!0),I(L,z,U,`→`,`\\rightarrow`,!0),I(L,z,U,`→`,`\\to`),I(L,B,U,`≱`,`\\ngeq`,!0),I(L,B,U,`≰`,`\\nleq`,!0),I(L,z,Da,`\xA0`,`\\ `),I(L,z,Da,`\xA0`,`\\space`),I(L,z,Da,`\xA0`,`\\nobreakspace`),I(R,z,Da,`\xA0`,`\\ `),I(R,z,Da,`\xA0`,` `),I(R,z,Da,`\xA0`,`\\space`),I(R,z,Da,`\xA0`,`\\nobreakspace`),I(L,z,Da,``,`\\nobreak`),I(L,z,Da,``,`\\allowbreak`),I(L,z,Ea,`,`,`,`),I(L,z,Ea,`;`,`;`),I(L,B,V,`⊼`,`\\barwedge`,!0),I(L,B,V,`⊻`,`\\veebar`,!0),I(L,z,V,`⊙`,`\\odot`,!0),I(L,z,V,`⊕`,`\\oplus`,!0),I(L,z,V,`⊗`,`\\otimes`,!0),I(L,z,W,`∂`,`\\partial`,!0),I(L,z,V,`⊘`,`\\oslash`,!0),I(L,B,V,`⊚`,`\\circledcirc`,!0),I(L,B,V,`⊡`,`\\boxdot`,!0),I(L,z,V,`△`,`\\bigtriangleup`),I(L,z,V,`▽`,`\\bigtriangledown`),I(L,z,V,`†`,`\\dagger`),I(L,z,V,`⋄`,`\\diamond`),I(L,z,V,`⋆`,`\\star`),I(L,z,V,`◃`,`\\triangleleft`),I(L,z,V,`▹`,`\\triangleright`),I(L,z,Ta,`{`,`\\{`),I(R,z,W,`{`,`\\{`),I(R,z,W,`{`,`\\textbraceleft`),I(L,z,Sa,`}`,`\\}`),I(R,z,W,`}`,`\\}`),I(R,z,W,`}`,`\\textbraceright`),I(L,z,Ta,`{`,`\\lbrace`),I(L,z,Sa,`}`,`\\rbrace`),I(L,z,Ta,`[`,`\\lbrack`,!0),I(R,z,W,`[`,`\\lbrack`,!0),I(L,z,Sa,`]`,`\\rbrack`,!0),I(R,z,W,`]`,`\\rbrack`,!0),I(L,z,Ta,`(`,`\\lparen`,!0),I(L,z,Sa,`)`,`\\rparen`,!0),I(R,z,W,`<`,`\\textless`,!0),I(R,z,W,`>`,`\\textgreater`,!0),I(L,z,Ta,`⌊`,`\\lfloor`,!0),I(L,z,Sa,`⌋`,`\\rfloor`,!0),I(L,z,Ta,`⌈`,`\\lceil`,!0),I(L,z,Sa,`⌉`,`\\rceil`,!0),I(L,z,W,`\\`,`\\backslash`),I(L,z,W,`∣`,`|`),I(L,z,W,`∣`,`\\vert`),I(R,z,W,`|`,`\\textbar`,!0),I(L,z,W,`∥`,`\\|`),I(L,z,W,`∥`,`\\Vert`),I(R,z,W,`∥`,`\\textbardbl`),I(R,z,W,`~`,`\\textasciitilde`),I(R,z,W,`\\`,`\\textbackslash`),I(R,z,W,`^`,`\\textasciicircum`),I(L,z,U,`↑`,`\\uparrow`,!0),I(L,z,U,`⇑`,`\\Uparrow`,!0),I(L,z,U,`↓`,`\\downarrow`,!0),I(L,z,U,`⇓`,`\\Downarrow`,!0),I(L,z,U,`↕`,`\\updownarrow`,!0),I(L,z,U,`⇕`,`\\Updownarrow`,!0),I(L,z,wa,`∐`,`\\coprod`),I(L,z,wa,`⋁`,`\\bigvee`),I(L,z,wa,`⋀`,`\\bigwedge`),I(L,z,wa,`⨄`,`\\biguplus`),I(L,z,wa,`⋂`,`\\bigcap`),I(L,z,wa,`⋃`,`\\bigcup`),I(L,z,wa,`∫`,`\\int`),I(L,z,wa,`∫`,`\\intop`),I(L,z,wa,`∬`,`\\iint`),I(L,z,wa,`∭`,`\\iiint`),I(L,z,wa,`∏`,`\\prod`),I(L,z,wa,`∑`,`\\sum`),I(L,z,wa,`⨂`,`\\bigotimes`),I(L,z,wa,`⨁`,`\\bigoplus`),I(L,z,wa,`⨀`,`\\bigodot`),I(L,z,wa,`∮`,`\\oint`),I(L,z,wa,`∯`,`\\oiint`),I(L,z,wa,`∰`,`\\oiiint`),I(L,z,wa,`⨆`,`\\bigsqcup`),I(L,z,wa,`∫`,`\\smallint`),I(R,z,Ca,`…`,`\\textellipsis`),I(L,z,Ca,`…`,`\\mathellipsis`),I(R,z,Ca,`…`,`\\ldots`,!0),I(L,z,Ca,`…`,`\\ldots`,!0),I(L,z,Ca,`⋯`,`\\@cdots`,!0),I(L,z,Ca,`⋱`,`\\ddots`,!0),I(L,z,W,`⋮`,`\\varvdots`),I(R,z,W,`⋮`,`\\varvdots`),I(L,z,xa,`ˊ`,`\\acute`),I(L,z,xa,`ˋ`,`\\grave`),I(L,z,xa,`¨`,`\\ddot`),I(L,z,xa,`~`,`\\tilde`),I(L,z,xa,`ˉ`,`\\bar`),I(L,z,xa,`˘`,`\\breve`),I(L,z,xa,`ˇ`,`\\check`),I(L,z,xa,`^`,`\\hat`),I(L,z,xa,`⃗`,`\\vec`),I(L,z,xa,`˙`,`\\dot`),I(L,z,xa,`˚`,`\\mathring`),I(L,z,H,``,`\\@imath`),I(L,z,H,``,`\\@jmath`),I(L,z,W,`ı`,`ı`),I(L,z,W,`ȷ`,`ȷ`),I(R,z,W,`ı`,`\\i`,!0),I(R,z,W,`ȷ`,`\\j`,!0),I(R,z,W,`ß`,`\\ss`,!0),I(R,z,W,`æ`,`\\ae`,!0),I(R,z,W,`œ`,`\\oe`,!0),I(R,z,W,`ø`,`\\o`,!0),I(R,z,W,`Æ`,`\\AE`,!0),I(R,z,W,`Œ`,`\\OE`,!0),I(R,z,W,`Ø`,`\\O`,!0),I(R,z,xa,`ˊ`,`\\'`),I(R,z,xa,`ˋ`,"\\`"),I(R,z,xa,`ˆ`,`\\^`),I(R,z,xa,`˜`,`\\~`),I(R,z,xa,`ˉ`,`\\=`),I(R,z,xa,`˘`,`\\u`),I(R,z,xa,`˙`,`\\.`),I(R,z,xa,`¸`,`\\c`),I(R,z,xa,`˚`,`\\r`),I(R,z,xa,`ˇ`,`\\v`),I(R,z,xa,`¨`,`\\"`),I(R,z,xa,`˝`,`\\H`),I(R,z,xa,`◯`,`\\textcircled`);var Oa={"--":!0,"---":!0,"``":!0,"''":!0};I(R,z,W,`–`,`--`,!0),I(R,z,W,`–`,`\\textendash`),I(R,z,W,`—`,`---`,!0),I(R,z,W,`—`,`\\textemdash`),I(R,z,W,`‘`,"`",!0),I(R,z,W,`‘`,`\\textquoteleft`),I(R,z,W,`’`,`'`,!0),I(R,z,W,`’`,`\\textquoteright`),I(R,z,W,`“`,"``",!0),I(R,z,W,`“`,`\\textquotedblleft`),I(R,z,W,`”`,`''`,!0),I(R,z,W,`”`,`\\textquotedblright`),I(L,z,W,`°`,`\\degree`,!0),I(R,z,W,`°`,`\\degree`),I(R,z,W,`°`,`\\textdegree`,!0),I(L,z,W,`£`,`\\pounds`),I(L,z,W,`£`,`\\mathsterling`,!0),I(R,z,W,`£`,`\\pounds`),I(R,z,W,`£`,`\\textsterling`,!0),I(L,B,W,`✠`,`\\maltese`),I(R,B,W,`✠`,`\\maltese`);for(var ka=`0123456789/@."`,Aa=0;Aa<ka.length;Aa++){var ja=ka.charAt(Aa);I(L,z,W,ja,ja)}for(var Ma=`0123456789!@*()-=+";:?/.,`,Na=0;Na<Ma.length;Na++){var Pa=Ma.charAt(Na);I(R,z,W,Pa,Pa)}for(var Fa=`ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz`,Ia=0;Ia<Fa.length;Ia++){var La=Fa.charAt(Ia);I(L,z,H,La,La),I(R,z,W,La,La)}I(L,B,W,`C`,`ℂ`),I(R,B,W,`C`,`ℂ`),I(L,B,W,`H`,`ℍ`),I(R,B,W,`H`,`ℍ`),I(L,B,W,`N`,`ℕ`),I(R,B,W,`N`,`ℕ`),I(L,B,W,`P`,`ℙ`),I(R,B,W,`P`,`ℙ`),I(L,B,W,`Q`,`ℚ`),I(R,B,W,`Q`,`ℚ`),I(L,B,W,`R`,`ℝ`),I(R,B,W,`R`,`ℝ`),I(L,B,W,`Z`,`ℤ`),I(R,B,W,`Z`,`ℤ`),I(L,z,H,`h`,`ℎ`),I(R,z,H,`h`,`ℎ`);for(var G,Ra=0;Ra<Fa.length;Ra++){var za=Fa.charAt(Ra);G=String.fromCharCode(55349,56320+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56372+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56424+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56580+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56684+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56736+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56788+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56840+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56944+Ra),I(L,z,H,za,G),I(R,z,W,za,G),Ra<26&&(G=String.fromCharCode(55349,56632+Ra),I(L,z,H,za,G),I(R,z,W,za,G),G=String.fromCharCode(55349,56476+Ra),I(L,z,H,za,G),I(R,z,W,za,G))}G=`𝕜`,I(L,z,H,`k`,G),I(R,z,W,`k`,G);for(var Ba=0;Ba<10;Ba++){var Va=Ba.toString();G=String.fromCharCode(55349,57294+Ba),I(L,z,H,Va,G),I(R,z,W,Va,G),G=String.fromCharCode(55349,57314+Ba),I(L,z,H,Va,G),I(R,z,W,Va,G),G=String.fromCharCode(55349,57324+Ba),I(L,z,H,Va,G),I(R,z,W,Va,G),G=String.fromCharCode(55349,57334+Ba),I(L,z,H,Va,G),I(R,z,W,Va,G)}for(var Ha=`ÐÞþ`,Ua=0;Ua<Ha.length;Ua++){var Wa=Ha.charAt(Ua);I(L,z,H,Wa,Wa),I(R,z,W,Wa,Wa)}var Ga={mathClass:`mathbf`,textClass:`textbf`,font:`Main-Bold`},Ka={mathClass:`mathnormal`,textClass:`textit`,font:`Math-Italic`},qa={mathClass:`boldsymbol`,textClass:`boldsymbol`,font:`Main-BoldItalic`},Ja={mathClass:`mathscr`,textClass:`textscr`,font:`Script-Regular`},Ya={mathClass:``,textClass:``,font:``},Xa={mathClass:`mathfrak`,textClass:`textfrak`,font:`Fraktur-Regular`},Za={mathClass:`mathbb`,textClass:`textbb`,font:`AMS-Regular`},Qa={mathClass:`mathboldfrak`,textClass:`textboldfrak`,font:`Fraktur-Regular`},$a={mathClass:`mathsf`,textClass:`textsf`,font:`SansSerif-Regular`},eo={mathClass:`mathboldsf`,textClass:`textboldsf`,font:`SansSerif-Bold`},to={mathClass:`mathitsf`,textClass:`textitsf`,font:`SansSerif-Italic`},no={mathClass:`mathtt`,textClass:`texttt`,font:`Typewriter-Regular`},ro=[Ga,Ga,Ka,Ka,qa,qa,Ja,Ya,Ya,Ya,Xa,Xa,Za,Za,Qa,Qa,$a,$a,eo,eo,to,to,Ya,Ya,no,no],io=[Ga,Ya,$a,eo,no],ao=e=>{var t=e.charCodeAt(0),n=e.charCodeAt(1),r=(t-55296)*1024+(n-56320)+65536;if(119808<=r&&r<120484)return ro[Math.floor((r-119808)/26)];if(120782<=r&&r<=120831)return io[Math.floor((r-120782)/10)];if(r===120485||r===120486)return ro[0];if(120486<r&&r<120782)return Ya;throw new N(`Unsupported character: `+e)};function oo(e){var t=e.strict,n=e.errorCode,r=e.errorMsg,i=e.token,a=e.report,o=t;if(typeof t==`function`){if(a)o=t(n,r,i);else try{o=t(n,r,i)}catch{o=`error`}}switch(o){case!0:case`error`:if(a)throw new N(`LaTeX-incompatible input and strict mode is set to 'error': `+(r+` [`+n+`]`),i);return!0;case!1:case`ignore`:if(!a)return!1;break;default:if(typeof console<`u`&&console.warn(`LaTeX-incompatible input and strict mode is set to 'warn': `+(r+` [`+n+`]`)),!a)return!1}}var so=function(e,t,n){if(ba[n][e]){var r=ba[n][e].replace;r&&(e=r)}return{value:e,metrics:_a(e,t,n)}},co=function(e,t,n,r,i){var a=so(e,t,n),o=a.metrics;e=a.value;var s;if(o){var c=o.italic;(n===`text`||r&&r.font===`mathit`)&&(c=0),s=new oa(e,o.height,o.depth,c,o.skew,o.width,i)}else oo({strict:r.strict,errorCode:`symbolNotInFont`,errorMsg:`No character metrics for '`+e+`' in style '`+t+`' and mode '`+n+`'`,report:!0}),s=new oa(e,0,0,0,0,0,i);s.maxFontSize=r.sizeMultiplier,r.style.isTight()&&s.classes.push(`mtight`);var l=r.getColor();return l&&(s.style.color=l),s},lo=function(e,t,n,r){return r===void 0&&(r=[]),n.font===`boldsymbol`&&so(e,`Main-Bold`,t).metrics?co(e,`Main-Bold`,t,n,r.concat([`mathbf`])):e===`\\`||ba[t][e].font===`main`?co(e,`Main-Regular`,t,n,r):co(e,`AMS-Regular`,t,n,r.concat([`amsrm`]))},uo=function(e,t,n){return n!==`textord`&&so(e,`Math-BoldItalic`,t).metrics?{fontName:`Math-BoldItalic`,fontClass:`boldsymbol`}:{fontName:`Main-Bold`,fontClass:`mathbf`}},fo=function(e,t){var n=e.type===`mathord`?`mathord`:`textord`,r=e.mode,i=e.text,a=[`mord`],o=t.font,s=t.fontFamily,c=t.fontWeight,l=t.fontShape,u=r===`math`||r===`text`&&!!o,d=u?o:s,f=``,p=``;if(i.charCodeAt(0)===55349){var m=ao(i);f=m.font,p=m[r+`Class`]}if(f)return co(i,f,r,t,a.concat(p));if(d){var h,g;if(d===`boldsymbol`){var _=uo(i,r,n);h=_.fontName,g=[_.fontClass]}else u?(h=To[o].fontName,g=[o]):(h=wo(s,c,l),g=[s,c,l]);if(so(i,h,r).metrics)return co(i,h,r,t,a.concat(g));if(Object.prototype.hasOwnProperty.call(Oa,i)&&h.slice(0,10)===`Typewriter`){for(var v=[],y=0;y<i.length;y++)v.push(co(i[y],h,r,t,a.concat(g)));return yo(v)}}if(n===`mathord`)return co(i,`Math-Italic`,r,t,a.concat([`mathnormal`]));if(n===`textord`){var b=ba[r][i]&&ba[r][i].font;if(b===`ams`)return co(i,wo(`amsrm`,c,l),r,t,a.concat(`amsrm`,c,l));if(b===`main`||!b)return co(i,wo(`textrm`,c,l),r,t,a.concat(c,l));var ee=wo(b,c,l);return co(i,ee,r,t,a.concat(ee,c,l))}throw Error(`unexpected type: `+n+` in makeOrd`)},po=(e,t)=>{if(Xi(e.classes)!==Xi(t.classes)||e.skew!==t.skew||e.maxFontSize!==t.maxFontSize||e.italic!==0&&e.hasClass(`mathnormal`))return!1;if(e.classes.length===1){var n=e.classes[0];if(n===`mbin`||n===`mord`)return!1}for(var r of Object.keys(e.style))if(e.style[r]!==t.style[r])return!1;for(var i of Object.keys(t.style))if(e.style[i]!==t.style[i])return!1;return!0},mo=e=>{for(var t=0;t<e.length-1;t++){var n=e[t],r=e[t+1];n instanceof oa&&r instanceof oa&&po(n,r)&&(n.text+=r.text,n.height=Math.max(n.height,r.height),n.depth=Math.max(n.depth,r.depth),n.italic=r.italic,e.splice(t+1,1),t--)}return e},ho=function(e){for(var t=0,n=0,r=0,i=0;i<e.children.length;i++){var a=e.children[i];a.height>t&&(t=a.height),a.depth>n&&(n=a.depth),a.maxFontSize>r&&(r=a.maxFontSize)}e.height=t,e.depth=n,e.maxFontSize=r},K=function(e,t,n,r){var i=new na(e,t,n,r);return ho(i),i},go=(e,t,n,r)=>new na(e,t,n,r),_o=function(e,t,n){var r=K([e],[],t);return r.height=Math.max(n||t.fontMetrics().defaultRuleThickness,t.minRuleThickness),r.style.borderBottomWidth=F(r.height),r.maxFontSize=1,r},vo=function(e,t,n,r){var i=new ra(e,t,n,r);return ho(i),i},yo=function(e){var t=new Gi(e);return ho(t),t},bo=function(e,t){return e instanceof Gi?K([],[e],t):e},xo=function(e){if(e.positionType===`individualShift`){for(var t=e.children,n=[t[0]],r=-t[0].shift-t[0].elem.depth,i=r,a=1;a<t.length;a++){var o=-t[a].shift-i-t[a].elem.depth,s=o-(t[a-1].elem.height+t[a-1].elem.depth);i+=o,n.push({type:`kern`,size:s}),n.push(t[a])}return{children:n,depth:r}}var c;if(e.positionType===`top`){for(var l=e.positionData,u=0;u<e.children.length;u++){var d=e.children[u];l-=d.type===`kern`?d.size:d.elem.height+d.elem.depth}c=l}else if(e.positionType===`bottom`)c=-e.positionData;else{var f=e.children[0];if(f.type!==`elem`)throw Error(`First child must have type "elem".`);if(e.positionType===`shift`)c=-f.elem.depth-e.positionData;else if(e.positionType===`firstBaseline`)c=-f.elem.depth;else throw Error(`Invalid positionType `+e.positionType+`.`)}return{children:e.children,depth:c}},So=function(e,t){for(var n=xo(e),r=n.children,i=n.depth,a=0,o=0;o<r.length;o++){var s=r[o];if(s.type===`elem`){var c=s.elem;a=Math.max(a,c.maxFontSize,c.height)}}a+=2;var l=K([`pstrut`],[]);l.style.height=F(a);for(var u=[],d=i,f=i,p=i,m=0;m<r.length;m++){var h=r[m];if(h.type===`kern`)p+=h.size;else{var g=h.elem,_=h.wrapperClasses||[],v=h.wrapperStyle||{},y=K(_,[l,g],void 0,v);y.style.top=F(-a-p-g.depth),h.marginLeft&&(y.style.marginLeft=h.marginLeft),h.marginRight&&(y.style.marginRight=h.marginRight),u.push(y),p+=g.height+g.depth}d=Math.min(d,p),f=Math.max(f,p)}var b=K([`vlist`],u);b.style.height=F(f);var ee;if(d<0){var x=K([`vlist`],[K([],[])]);x.style.height=F(-d),ee=[K([`vlist-r`],[b,K([`vlist-s`],[new oa(`​`)])]),K([`vlist-r`],[x])]}else ee=[K([`vlist-r`],[b])];var S=K([`vlist-t`],ee);return ee.length===2&&S.classes.push(`vlist-t2`),S.height=f,S.depth=-d,S},Co=(e,t)=>{var n=K([`mspace`],[],t),r=Yi(e,t);return n.style.marginRight=F(r),n},wo=(e,t,n)=>{var r,i;switch(e){case`amsrm`:r=`AMS`;break;case`textrm`:r=`Main`;break;case`textsf`:r=`SansSerif`;break;case`texttt`:r=`Typewriter`;break;default:r=e}return i=t===`textbf`&&n===`textit`?`BoldItalic`:t===`textbf`?`Bold`:n===`textit`?`Italic`:`Regular`,r+`-`+i},To={mathbf:{variant:`bold`,fontName:`Main-Bold`},mathrm:{variant:`normal`,fontName:`Main-Regular`},textit:{variant:`italic`,fontName:`Main-Italic`},mathit:{variant:`italic`,fontName:`Main-Italic`},mathnormal:{variant:`italic`,fontName:`Math-Italic`},mathsfit:{variant:`sans-serif-italic`,fontName:`SansSerif-Italic`},mathbb:{variant:`double-struck`,fontName:`AMS-Regular`},mathcal:{variant:`script`,fontName:`Caligraphic-Regular`},mathfrak:{variant:`fraktur`,fontName:`Fraktur-Regular`},mathscr:{variant:`script`,fontName:`Script-Regular`},mathsf:{variant:`sans-serif`,fontName:`SansSerif-Regular`},mathtt:{variant:`monospace`,fontName:`Typewriter-Regular`}},Eo={vec:[`vec`,.471,.714],oiintSize1:[`oiintSize1`,.957,.499],oiintSize2:[`oiintSize2`,1.472,.659],oiiintSize1:[`oiiintSize1`,1.304,.499],oiiintSize2:[`oiiintSize2`,1.98,.659]},Do=function(e,t){var n=Eo[e],r=n[0],i=n[1],a=n[2],o=go([`katex-overlay`],[new sa([new ca(r)],{width:F(i),height:F(a),style:`width:`+F(i),viewBox:`0 0 `+1e3*i+` `+1e3*a,preserveAspectRatio:`xMinYMin`})],t);return o.height=a,o.style.height=F(a),o.style.width=F(i),o},Oo={number:3,unit:`mu`},ko={number:4,unit:`mu`},Ao={number:5,unit:`mu`},jo={mord:{mop:Oo,mbin:ko,mrel:Ao,minner:Oo},mop:{mord:Oo,mop:Oo,mrel:Ao,minner:Oo},mbin:{mord:ko,mop:ko,mopen:ko,minner:ko},mrel:{mord:Ao,mop:Ao,mopen:Ao,minner:Ao},mopen:{},mclose:{mop:Oo,mbin:ko,mrel:Ao,minner:Oo},mpunct:{mord:Oo,mop:Oo,mrel:Ao,mopen:Oo,mclose:Oo,mpunct:Oo,minner:Oo},minner:{mord:Oo,mop:Oo,mbin:ko,mrel:Ao,mopen:Oo,mpunct:Oo,minner:Oo}},Mo={mord:{mop:Oo},mop:{mord:Oo,mop:Oo},mbin:{},mrel:{},mopen:{},mclose:{mop:Oo},mpunct:{},minner:{mop:Oo}},No={},Po={},Fo={};function q(e){for(var t=e.type,n=e.names,r=e.htmlBuilder,i=e.mathmlBuilder,a=0;a<n.length;++a)No[n[a]]=e;t&&(r&&(Po[t]=r),i&&(Fo[t]=i))}function Io(e){var t=e.type,n=e.htmlBuilder,r=e.mathmlBuilder;n&&(Po[t]=n),r&&(Fo[t]=r)}var Lo=function(e){return e.type===`ordgroup`&&e.body.length===1?e.body[0]:e},Ro=function(e){return e.type===`ordgroup`?e.body:[e]},zo=new Set([`leftmost`,`mbin`,`mopen`,`mrel`,`mop`,`mpunct`]),Bo=new Set([`rightmost`,`mrel`,`mclose`,`mpunct`]),Vo={display:P.DISPLAY,text:P.TEXT,script:P.SCRIPT,scriptscript:P.SCRIPTSCRIPT},Ho={mord:`mord`,mop:`mop`,mbin:`mbin`,mrel:`mrel`,mopen:`mopen`,mclose:`mclose`,mpunct:`mpunct`,minner:`minner`},Uo=function(e,t,n,r){r===void 0&&(r=[null,null]);for(var i=[],a=0;a<e.length;a++){var o=J(e[a],t);if(o instanceof Gi){var s=o.children;i.push(...s)}else i.push(o)}if(mo(i),!n)return i;var c=t;if(e.length===1){var l=e[0];l.type===`sizing`?c=t.havingSize(l.size):l.type===`styling`&&(c=t.havingStyle(Vo[l.style]))}var u=K([r[0]||`leftmost`],[],t),d=K([r[1]||`rightmost`],[],t),f=n===`root`;return Wo(i,(e,t)=>{var n=t.classes[0],r=e.classes[0];n===`mbin`&&Bo.has(r)?t.classes[0]=`mord`:r===`mbin`&&zo.has(n)&&(e.classes[0]=`mord`)},{node:u},d,f),Wo(i,(e,t)=>{var n=qo(t),r=qo(e),i=n&&r?e.hasClass(`mtight`)?Mo[n]?.[r]:jo[n]?.[r]:null;if(i)return Co(i,c)},{node:u},d,f),i},Wo=function(e,t,n,r,i){r&&e.push(r);for(var a=0;a<e.length;a++){var o=e[a],s=Go(o);if(s)Wo(s.children,t,n,null,i);else{var c=!o.hasClass(`mspace`);if(c){var l=t(o,n.node);l&&(n.insertAfter?n.insertAfter(l):(e.unshift(l),a++))}c?n.node=o:i&&o.hasClass(`katex-newline`)&&(n.node=K([`leftmost`])),n.insertAfter=(t=>n=>{e.splice(t+1,0,n),a++})(a)}}r&&e.pop()},Go=function(e){return e instanceof Gi||e instanceof ra||e instanceof na&&e.hasClass(`enclosing`)?e:null},Ko=function(e,t){var n=Go(e);if(n){var r=n.children;if(r.length){if(t===`right`)return Ko(r[r.length-1],`right`);if(t===`left`)return Ko(r[0],`left`)}}return e},qo=function(e,t){return e?(t&&(e=Ko(e,t)),Ho[e.classes[0]]||null):null},Jo=function(e,t){var n=[`nulldelimiter`].concat(e.baseSizingClasses());return K(t.concat(n))},J=function(e,t,n){if(!e)return K();if(Po[e.type]){var r=Po[e.type](e,t);if(n&&t.size!==n.size){r=K(t.sizingClasses(n),[r],t);var i=t.sizeMultiplier/n.sizeMultiplier;r.height*=i,r.depth*=i}return r}throw new N(`Got group of unknown type: '`+e.type+`'`)};function Yo(e,t){var n=K([`katex-base`],e,t),r=K([`katex-strut`]);return r.style.height=F(n.height+n.depth),n.depth&&(r.style.verticalAlign=F(-n.depth)),n.children.unshift(r),n}function Xo(e,t){var n=null;e.length===1&&e[0].type===`tag`&&(n=e[0].tag,e=e[0].body);var r=Uo(e,t,`root`),i;r.length===2&&r[1].hasClass(`katex-tag`)&&(i=r.pop());for(var a=[],o=[],s=0;s<r.length;s++)if(o.push(r[s]),r[s].hasClass(`mbin`)||r[s].hasClass(`mrel`)||r[s].hasClass(`allowbreak`)){for(var c=!1;s<r.length-1&&r[s+1].hasClass(`mspace`)&&!r[s+1].hasClass(`katex-newline`);)s++,o.push(r[s]),r[s].hasClass(`nobreak`)&&(c=!0);c||(a.push(Yo(o,t)),o=[])}else r[s].hasClass(`katex-newline`)&&(o.pop(),o.length>0&&(a.push(Yo(o,t)),o=[]),a.push(r[s]));o.length>0&&a.push(Yo(o,t));var l;n?(l=Yo(Uo(n,t,!0),t),l.classes=[`katex-tag`],a.push(l)):i&&a.push(i);var u=K([`katex-html`],a);if(u.setAttribute(`aria-hidden`,`true`),l){var d=l.children[0];d.style.height=F(u.height+u.depth),u.depth&&(d.style.verticalAlign=F(-u.depth))}return u}function Zo(e){return new Gi(e)}var Y=class{constructor(e,t,n){this.type=void 0,this.attributes=void 0,this.children=void 0,this.classes=void 0,this.type=e,this.attributes={},this.children=t||[],this.classes=n||[]}setAttribute(e,t){this.attributes[e]=t}getAttribute(e){return this.attributes[e]}toNode(){var e=document.createElementNS(`http://www.w3.org/1998/Math/MathML`,this.type);for(var t of Object.entries(this.attributes)){var n=t[0],r=t[1];e.setAttribute(n,r)}this.classes.length>0&&(e.className=Xi(this.classes));for(var i=0;i<this.children.length;i++)if(this.children[i]instanceof Qo&&this.children[i+1]instanceof Qo){for(var a=this.children[i].toText()+this.children[++i].toText();this.children[i+1]instanceof Qo;)a+=this.children[++i].toText();e.appendChild(new Qo(a).toNode())}else e.appendChild(this.children[i].toNode());return e}toMarkup(){var e=`<`+this.type;for(var t of Object.entries(this.attributes)){var n=t[0],r=t[1];e+=` `+n+`="`,e+=ti(r),e+=`"`}this.classes.length>0&&(e+=` class ="`+ti(Xi(this.classes))+`"`),e+=`>`;for(var i=0;i<this.children.length;i++)e+=this.children[i].toMarkup();return e+=`</`+this.type+`>`,e}toText(){return this.children.map(e=>e.toText()).join(``)}},Qo=class{constructor(e){this.text=void 0,this.text=e}toNode(){return document.createTextNode(this.text)}toMarkup(){return ti(this.toText())}toText(){return this.text}},$o=class{constructor(e){this.width=void 0,this.character=void 0,this.width=e,this.character=e>=.05555&&e<=.05556?` `:e>=.1666&&e<=.1667?` `:e>=.2222&&e<=.2223?` `:e>=.2777&&e<=.2778?`  `:e>=-.05556&&e<=-.05555?` ⁣`:e>=-.1667&&e<=-.1666?` ⁣`:e>=-.2223&&e<=-.2222?` ⁣`:e>=-.2778&&e<=-.2777?` ⁣`:null}toNode(){if(this.character)return document.createTextNode(this.character);var e=document.createElementNS(`http://www.w3.org/1998/Math/MathML`,`mspace`);return e.setAttribute(`width`,F(this.width)),e}toMarkup(){return this.character?`<mtext>`+this.character+`</mtext>`:`<mspace width="`+F(this.width)+`"/>`}toText(){return this.character?this.character:` `}},es=new Set([`\\imath`,`\\jmath`]),ts=new Set([`mrow`,`mtable`]),ns=function(e,t,n){var r,i;return ba[t][e]&&ba[t][e].replace&&e.charCodeAt(0)!==55349&&(!Object.prototype.hasOwnProperty.call(Oa,e)||(n==null||(r=n.fontFamily)==null?void 0:r.slice(4,6))!==`tt`&&(n==null||(i=n.font)==null?void 0:i.slice(4,6))!==`tt`)&&(e=ba[t][e].replace),new Qo(e)},rs=function(e){return e.length===1?e[0]:new Y(`mrow`,e)},is={mathit:`italic`,boldsymbol:e=>e.type===`textord`?`bold`:`bold-italic`,mathbf:`bold`,mathbb:`double-struck`,mathsfit:`sans-serif-italic`,mathfrak:`fraktur`,mathscr:`script`,mathcal:`script`,mathsf:`sans-serif`,mathtt:`monospace`},as=(e,t)=>{if(e.mode===`text`){if(t.fontFamily===`texttt`)return`monospace`;if(t.fontFamily===`textsf`)return t.fontShape===`textit`&&t.fontWeight===`textbf`?`sans-serif-bold-italic`:t.fontShape===`textit`?`sans-serif-italic`:t.fontWeight===`textbf`?`bold-sans-serif`:`sans-serif`;if(t.fontShape===`textit`&&t.fontWeight===`textbf`)return`bold-italic`;if(t.fontShape===`textit`)return`italic`;if(t.fontWeight===`textbf`)return`bold`}var n=t.font;if(!n||n===`mathnormal`)return null;var r=e.mode,i=is[n];if(i)return typeof i==`function`?i(e):i;var a=e.text;if(es.has(a))return null;if(ba[r][a]){var o=ba[r][a].replace;o&&(a=o)}var s=To[n].fontName;return _a(a,s,r)?To[n].variant:null};function os(e){if(!e)return!1;if(e.type===`mi`&&e.children.length===1){var t=e.children[0];return t instanceof Qo&&t.text===`.`}if(e.type===`mo`&&e.children.length===1&&e.getAttribute(`separator`)===`true`&&e.getAttribute(`lspace`)===`0em`&&e.getAttribute(`rspace`)===`0em`){var n=e.children[0];return n instanceof Qo&&n.text===`,`}return!1}var ss=function(e,t,n){if(e.length===1){var r=ls(e[0],t);return n&&r instanceof Y&&r.type===`mo`&&(r.setAttribute(`lspace`,`0em`),r.setAttribute(`rspace`,`0em`)),[r]}for(var i=[],a,o=0;o<e.length;o++){var s=ls(e[o],t);if(s instanceof Y&&a instanceof Y){if(s.type===`mtext`&&a.type===`mtext`&&s.getAttribute(`mathvariant`)===a.getAttribute(`mathvariant`)||s.type===`mn`&&a.type===`mn`||os(s)&&a.type===`mn`){a.children.push(...s.children);continue}if(s.type===`mn`&&os(a))s.children=[...a.children,...s.children],i.pop();else if((s.type===`msup`||s.type===`msub`)&&s.children.length>=1&&(a.type===`mn`||os(a))){var c=s.children[0];c instanceof Y&&c.type===`mn`&&(c.children=[...a.children,...c.children],i.pop())}else if(a.type===`mi`&&a.children.length===1){var l=a.children[0];if(l instanceof Qo&&l.text===`̸`&&(s.type===`mo`||s.type===`mi`||s.type===`mn`)){var u=s.children[0];u instanceof Qo&&u.text.length>0&&(u.text=u.text.slice(0,1)+`̸`+u.text.slice(1),i.pop())}}}i.push(s),a=s}return i},cs=function(e,t,n){return rs(ss(e,t,n))},ls=function(e,t){if(!e)return new Y(`mrow`);if(Fo[e.type])return Fo[e.type](e,t);throw new N(`Got group of unknown type: '`+e.type+`'`)};function us(e,t,n,r,i){var a=ss(e,n),o=a.length===1&&a[0]instanceof Y&&ts.has(a[0].type)?a[0]:new Y(`mrow`,a),s=new Y(`annotation`,[new Qo(t)]);s.setAttribute(`encoding`,`application/x-tex`);var c=new Y(`math`,[new Y(`semantics`,[o,s])]);return c.setAttribute(`xmlns`,`http://www.w3.org/1998/Math/MathML`),r&&c.setAttribute(`display`,`block`),K([i?`katex`:`katex-mathml`],[c])}var ds=[[1,1,1],[2,1,1],[3,1,1],[4,2,1],[5,2,1],[6,3,1],[7,4,2],[8,6,3],[9,7,6],[10,8,7],[11,10,9]],fs=[.5,.6,.7,.8,.9,1,1.2,1.44,1.728,2.074,2.488],ps=function(e,t){return t.size<2?e:ds[e-1][t.size-1]},ms=class e{constructor(t){this.style=void 0,this.color=void 0,this.size=void 0,this.textSize=void 0,this.phantom=void 0,this.font=void 0,this.fontFamily=void 0,this.fontWeight=void 0,this.fontShape=void 0,this.sizeMultiplier=void 0,this.maxSize=void 0,this.minRuleThickness=void 0,this._fontMetrics=void 0,this.strict=void 0,this.style=t.style,this.color=t.color,this.size=t.size||e.BASESIZE,this.textSize=t.textSize||this.size,this.phantom=!!t.phantom,this.font=t.font||``,this.fontFamily=t.fontFamily||``,this.fontWeight=t.fontWeight||``,this.fontShape=t.fontShape||``,this.sizeMultiplier=fs[this.size-1],this.maxSize=t.maxSize,this.minRuleThickness=t.minRuleThickness,this.strict=t.strict,this._fontMetrics=void 0}extend(t){var n={style:this.style,size:this.size,textSize:this.textSize,color:this.color,phantom:this.phantom,font:this.font,fontFamily:this.fontFamily,fontWeight:this.fontWeight,fontShape:this.fontShape,maxSize:this.maxSize,minRuleThickness:this.minRuleThickness,strict:this.strict};return Object.assign(n,t),new e(n)}havingStyle(e){return this.style===e?this:this.extend({style:e,size:ps(this.textSize,e)})}havingCrampedStyle(){return this.havingStyle(this.style.cramp())}havingSize(e){return this.size===e&&this.textSize===e?this:this.extend({style:this.style.text(),size:e,textSize:e,sizeMultiplier:fs[e-1]})}havingBaseStyle(t){t||=this.style.text();var n=ps(e.BASESIZE,t);return this.size===n&&this.textSize===e.BASESIZE&&this.style===t?this:this.extend({style:t,size:n})}havingBaseSizing(){var e;switch(this.style.id){case 4:case 5:e=3;break;case 6:case 7:e=1;break;default:e=6}return this.extend({style:this.style.text(),size:e})}withColor(e){return this.extend({color:e})}withPhantom(){return this.extend({phantom:!0})}withFont(e){return this.extend({font:e})}withTextFontFamily(e){return this.extend({fontFamily:e,font:``})}withTextFontWeight(e){return this.extend({fontWeight:e,font:``})}withTextFontShape(e){return this.extend({fontShape:e,font:``})}sizingClasses(e){return e.size===this.size?[]:[`katex-sizing`,`reset-size`+e.size,`size`+this.size]}baseSizingClasses(){return this.size===e.BASESIZE?[]:[`katex-sizing`,`reset-size`+this.size,`size`+e.BASESIZE]}fontMetrics(){return this._fontMetrics||=ya(this.size),this._fontMetrics}getColor(){return this.phantom?`transparent`:this.color}};ms.BASESIZE=6;var hs=e=>new ms({style:e.displayMode?P.DISPLAY:P.TEXT,maxSize:e.maxSize,minRuleThickness:e.minRuleThickness,strict:e.strict}),gs=function(e,t){if(t.displayMode){var n=[`katex-display`];t.leqno&&n.push(`leqno`),t.fleqn&&n.push(`fleqn`),e=K(n,[e])}return e},_s=function(e,t,n){var r=hs(n),i;return n.output===`mathml`?us(e,t,r,n.displayMode,!0):(i=n.output===`html`?K([`katex`],[Xo(e,r)]):K([`katex`],[us(e,t,r,n.displayMode,!1),Xo(e,r)]),gs(i,n))},vs=function(e,t){return gs(K([`katex`],[Xo(e,hs(t))]),t)},ys={widehat:`^`,widecheck:`ˇ`,widetilde:`~`,utilde:`~`,overleftarrow:`←`,underleftarrow:`←`,xleftarrow:`←`,overrightarrow:`→`,underrightarrow:`→`,xrightarrow:`→`,underbrace:`⏟`,overbrace:`⏞`,underbracket:`⎵`,overbracket:`⎴`,overgroup:`⏠`,undergroup:`⏡`,overleftrightarrow:`↔`,underleftrightarrow:`↔`,xleftrightarrow:`↔`,Overrightarrow:`⇒`,xRightarrow:`⇒`,overleftharpoon:`↼`,xleftharpoonup:`↼`,overrightharpoon:`⇀`,xrightharpoonup:`⇀`,xLeftarrow:`⇐`,xLeftrightarrow:`⇔`,xhookleftarrow:`↩`,xhookrightarrow:`↪`,xmapsto:`↦`,xrightharpoondown:`⇁`,xleftharpoondown:`↽`,xrightleftharpoons:`⇌`,xleftrightharpoons:`⇋`,xtwoheadleftarrow:`↞`,xtwoheadrightarrow:`↠`,xlongequal:`=`,xtofrom:`⇄`,xrightleftarrows:`⇄`,xrightequilibrium:`⇌`,xleftequilibrium:`⇋`,"\\cdrightarrow":`→`,"\\cdleftarrow":`←`,"\\cdlongequal":`=`},bs=function(e){var t=new Y(`mo`,[new Qo(ys[e.replace(/^\\/,``)])]);return t.setAttribute(`stretchy`,`true`),t},xs={overrightarrow:[[`rightarrow`],.888,522,`xMaxYMin`],overleftarrow:[[`leftarrow`],.888,522,`xMinYMin`],underrightarrow:[[`rightarrow`],.888,522,`xMaxYMin`],underleftarrow:[[`leftarrow`],.888,522,`xMinYMin`],xrightarrow:[[`rightarrow`],1.469,522,`xMaxYMin`],"\\cdrightarrow":[[`rightarrow`],3,522,`xMaxYMin`],xleftarrow:[[`leftarrow`],1.469,522,`xMinYMin`],"\\cdleftarrow":[[`leftarrow`],3,522,`xMinYMin`],Overrightarrow:[[`doublerightarrow`],.888,560,`xMaxYMin`],xRightarrow:[[`doublerightarrow`],1.526,560,`xMaxYMin`],xLeftarrow:[[`doubleleftarrow`],1.526,560,`xMinYMin`],overleftharpoon:[[`leftharpoon`],.888,522,`xMinYMin`],xleftharpoonup:[[`leftharpoon`],.888,522,`xMinYMin`],xleftharpoondown:[[`leftharpoondown`],.888,522,`xMinYMin`],overrightharpoon:[[`rightharpoon`],.888,522,`xMaxYMin`],xrightharpoonup:[[`rightharpoon`],.888,522,`xMaxYMin`],xrightharpoondown:[[`rightharpoondown`],.888,522,`xMaxYMin`],xlongequal:[[`longequal`],.888,334,`xMinYMin`],"\\cdlongequal":[[`longequal`],3,334,`xMinYMin`],xtwoheadleftarrow:[[`twoheadleftarrow`],.888,334,`xMinYMin`],xtwoheadrightarrow:[[`twoheadrightarrow`],.888,334,`xMaxYMin`],overleftrightarrow:[[`leftarrow`,`rightarrow`],.888,522],overbrace:[[`leftbrace`,`midbrace`,`rightbrace`],1.6,548],underbrace:[[`leftbraceunder`,`midbraceunder`,`rightbraceunder`],1.6,548],underleftrightarrow:[[`leftarrow`,`rightarrow`],.888,522],xleftrightarrow:[[`leftarrow`,`rightarrow`],1.75,522],xLeftrightarrow:[[`doubleleftarrow`,`doublerightarrow`],1.75,560],xrightleftharpoons:[[`leftharpoondownplus`,`rightharpoonplus`],1.75,716],xleftrightharpoons:[[`leftharpoonplus`,`rightharpoondownplus`],1.75,716],xhookleftarrow:[[`leftarrow`,`righthook`],1.08,522],xhookrightarrow:[[`lefthook`,`rightarrow`],1.08,522],overlinesegment:[[`leftlinesegment`,`rightlinesegment`],.888,522],underlinesegment:[[`leftlinesegment`,`rightlinesegment`],.888,522],overbracket:[[`leftbracketover`,`rightbracketover`],1.6,440],underbracket:[[`leftbracketunder`,`rightbracketunder`],1.6,410],overgroup:[[`leftgroup`,`rightgroup`],.888,342],undergroup:[[`leftgroupunder`,`rightgroupunder`],.888,342],xmapsto:[[`leftmapsto`,`rightarrow`],1.5,522],xtofrom:[[`leftToFrom`,`rightToFrom`],1.75,528],xrightleftarrows:[[`baraboveleftarrow`,`rightarrowabovebar`],1.75,901],xrightequilibrium:[[`baraboveshortleftharpoon`,`rightharpoonaboveshortbar`],1.75,716],xleftequilibrium:[[`shortbaraboveleftharpoon`,`shortrightharpoonabovebar`],1.75,716]},Ss=new Set([`widehat`,`widecheck`,`widetilde`,`utilde`]),Cs=function(e,t){function n(){var n=4e5,r=e.label.slice(1);if(Ss.has(r)&&`base`in e){var i=e.base.type===`ordgroup`?e.base.body.length:1,a,o,s;if(i>5)r===`widehat`||r===`widecheck`?(a=420,n=2364,s=.42,o=r+`4`):(a=312,n=2340,s=.34,o=`tilde4`);else{var c=[1,1,2,2,3,3][i];r===`widehat`||r===`widecheck`?(n=[0,1062,2364,2364,2364][c],a=[0,239,300,360,420][c],s=[0,.24,.3,.3,.36,.42][c],o=r+c):(n=[0,600,1033,2339,2340][c],a=[0,260,286,306,312][c],s=[0,.26,.286,.3,.306,.34][c],o=`tilde`+c)}return{span:go([],[new sa([new ca(o)],{width:`100%`,height:F(s),viewBox:`0 0 `+n+` `+a,preserveAspectRatio:`none`})],t),minWidth:0,height:s}}var l=[],u=xs[r];if(!u)throw Error(`No SVG data for "`+r+`".`);var d=u[0],f=u[1],p=u[2],m=p/1e3,h=d.length,g,_;if(h===1){if(u.length!==4)throw Error(`Expected 4-tuple for single-path SVG data "`+r+`".`);g=[`hide-tail`],_=[u[3]]}else if(h===2)g=[`halfarrow-left`,`halfarrow-right`],_=[`xMinYMin`,`xMaxYMin`];else if(h===3)g=[`brace-left`,`brace-center`,`brace-right`],_=[`xMinYMin`,`xMidYMin`,`xMaxYMin`];else throw Error(`Correct katexImagesData or update code here to support
                    `+h+` children.`);for(var v=0;v<h;v++){var y=new sa([new ca(d[v])],{width:`400em`,height:F(m),viewBox:`0 0 `+n+` `+p,preserveAspectRatio:_[v]+` slice`}),b=go([g[v]],[y],t);if(h===1)return{span:b,minWidth:f,height:m};b.style.height=F(m),l.push(b)}return{span:K([`katex-stretchy`],l,t),minWidth:f,height:m}}var r=n(),i=r.span,a=r.minWidth,o=r.height;return i.height=o,i.style.height=F(o),a>0&&(i.style.minWidth=F(a)),i},ws=function(e,t,n,r,i){var a,o=e.height+e.depth+n+r;if(/fbox|color|angl/.test(t)){if(a=K([`katex-stretchy`,t],[],i),t===`fbox`){var s=i.color&&i.getColor();s&&(a.style.borderColor=s)}}else{var c=[];/^[bx]cancel$/.test(t)&&c.push(new la({x1:`0`,y1:`0`,x2:`100%`,y2:`100%`,"stroke-width":`0.046em`})),/^x?cancel$/.test(t)&&c.push(new la({x1:`0`,y1:`100%`,x2:`100%`,y2:`0`,"stroke-width":`0.046em`})),a=go([],[new sa(c,{width:`100%`,height:F(o)})],i)}return a.height=o,a.style.height=F(o),a},Ts=[`bin`,`close`,`inner`,`open`,`punct`,`rel`],Es=[`accent-token`,`mathord`,`op-token`,`spacing`,`textord`],Ds=new Set(Ts),Os=new Set(Es);function ks(e){return Ds.has(e)}function X(e,t){if(!e||e.type!==t)throw Error(`Expected node of type `+t+`, but got `+(e?`node of type `+e.type:String(e)));return e}function As(e){var t=js(e);if(!t)throw Error(`Expected node of symbol group type, but got `+(e?`node of type `+e.type:String(e)));return t}function js(e){return e.type===`atom`||Os.has(e.type)?e:null}function Ms(e,t,n){var r=``;for(var i of e.body)if(i.type===`textord`)r+=i.text;else if(n&&i.type===`spacing`&&i.text===` `)r+=` `;else throw new N(t,e);return r}var Ns=e=>{if(e instanceof oa)return e;if(fa(e)&&e.children.length===1)return Ns(e.children[0])},Ps=(e,t)=>{var n,r,i;e&&e.type===`supsub`?(r=X(e.base,`accent`),n=r.base,e.base=n,i=da(J(e,t)),e.base=r):(r=X(e,`accent`),n=r.base);var a=J(n,t.havingCrampedStyle()),o=r.isShifty&&ii(n),s=0;o&&(s=Ns(a)?.skew??0);var c=r.label===`\\c`,l=c?a.height+a.depth:Math.min(a.height,t.fontMetrics().xHeight),u;if(r.isStretchy)u=Cs(r,t),u=So({positionType:`firstBaseline`,children:[{type:`elem`,elem:a},{type:`elem`,elem:u,wrapperClasses:[`svg-align`],wrapperStyle:s>0?{width:`calc(100% - `+F(2*s)+`)`,marginLeft:F(2*s)}:void 0}]});else{var d,f;r.label===`\\vec`?(d=Do(`vec`,t),f=Eo.vec[1]):(d=fo({type:`textord`,mode:r.mode,text:r.label},t),d=ua(d),d.italic=0,f=d.width,c&&(l+=d.depth)),u=K([`accent-body`],[d]);var p=r.label===`\\textcircled`;p&&(u.classes.push(`accent-full`),l=a.height);var m=s;p||(m-=f/2),u.style.left=F(m),r.label===`\\textcircled`&&(u.style.top=`.2em`),u=So({positionType:`firstBaseline`,children:[{type:`elem`,elem:a},{type:`kern`,size:-l},{type:`elem`,elem:u}]})}var h=K([`mord`,`katex-accent`],[u],t);return i?(i.children[0]=h,i.height=Math.max(h.height,i.height),i.classes[0]=`mord`,i):h},Fs=(e,t)=>{var n=e.isStretchy?bs(e.label):new Y(`mo`,[ns(e.label,e.mode)]),r=new Y(`mover`,[ls(e.base,t),n]);return r.setAttribute(`accent`,`true`),r},Is=new RegExp([`\\acute`,`\\grave`,`\\ddot`,`\\tilde`,`\\bar`,`\\breve`,`\\check`,`\\hat`,`\\vec`,`\\dot`,`\\mathring`].map(e=>`\\`+e).join(`|`));q({type:`accent`,names:[`\\acute`,`\\grave`,`\\ddot`,`\\tilde`,`\\bar`,`\\breve`,`\\check`,`\\hat`,`\\vec`,`\\dot`,`\\mathring`,`\\widecheck`,`\\widehat`,`\\widetilde`,`\\overrightarrow`,`\\overleftarrow`,`\\Overrightarrow`,`\\overleftrightarrow`,`\\overgroup`,`\\overlinesegment`,`\\overleftharpoon`,`\\overrightharpoon`],numArgs:1,handler:(e,t)=>{var n=Lo(t[0]),r=!Is.test(e.funcName),i=!r||e.funcName===`\\widehat`||e.funcName===`\\widetilde`||e.funcName===`\\widecheck`;return{type:`accent`,mode:e.parser.mode,label:e.funcName,isStretchy:r,isShifty:i,base:n}},htmlBuilder:Ps,mathmlBuilder:Fs}),q({type:`accent`,names:[`\\'`,"\\`",`\\^`,`\\~`,`\\=`,`\\u`,`\\.`,`\\"`,`\\c`,`\\r`,`\\H`,`\\v`,`\\textcircled`],numArgs:1,allowedInText:!0,allowedInMath:!0,argTypes:[`primitive`],handler:(e,t)=>{var n=t[0],r=e.parser.mode;return r===`math`&&(oo({strict:e.parser.settings.strict,errorCode:`mathVsTextAccents`,errorMsg:`LaTeX's accent `+e.funcName+` works only in text mode`,report:!0}),r=`text`),{type:`accent`,mode:r,label:e.funcName,isStretchy:!1,isShifty:!0,base:n}}}),q({type:`accentUnder`,names:[`\\underleftarrow`,`\\underrightarrow`,`\\underleftrightarrow`,`\\undergroup`,`\\underlinesegment`,`\\utilde`],numArgs:1,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=t[0];return{type:`accentUnder`,mode:n.mode,label:r,base:i}},htmlBuilder:(e,t)=>{var n=J(e.base,t),r=Cs(e,t),i=e.label===`\\utilde`?.12:0;return K([`mord`,`accentunder`],[So({positionType:`top`,positionData:n.height,children:[{type:`elem`,elem:r,wrapperClasses:[`svg-align`]},{type:`kern`,size:i},{type:`elem`,elem:n}]})],t)},mathmlBuilder:(e,t)=>{var n=bs(e.label),r=new Y(`munder`,[ls(e.base,t),n]);return r.setAttribute(`accentunder`,`true`),r}});var Ls=e=>{var t=new Y(`mpadded`,e?[e]:[]);return t.setAttribute(`width`,`+0.6em`),t.setAttribute(`lspace`,`0.3em`),t};q({type:`xArrow`,names:[`\\xleftarrow`,`\\xrightarrow`,`\\xLeftarrow`,`\\xRightarrow`,`\\xleftrightarrow`,`\\xLeftrightarrow`,`\\xhookleftarrow`,`\\xhookrightarrow`,`\\xmapsto`,`\\xrightharpoondown`,`\\xrightharpoonup`,`\\xleftharpoondown`,`\\xleftharpoonup`,`\\xrightleftharpoons`,`\\xleftrightharpoons`,`\\xlongequal`,`\\xtwoheadrightarrow`,`\\xtwoheadleftarrow`,`\\xtofrom`,`\\xrightleftarrows`,`\\xrightequilibrium`,`\\xleftequilibrium`,`\\\\cdrightarrow`,`\\\\cdleftarrow`,`\\\\cdlongequal`],numArgs:1,numOptionalArgs:1,handler(e,t,n){var r=e.parser,i=e.funcName;return{type:`xArrow`,mode:r.mode,label:i,body:t[0],below:n[0]}},htmlBuilder(e,t){var n=t.style,r=t.havingStyle(n.sup()),i=bo(J(e.body,r,t),t),a=e.label.slice(0,2)===`\\x`?`x`:`cd`;i.classes.push(a+`-arrow-pad`);var o;e.below&&(r=t.havingStyle(n.sub()),o=bo(J(e.below,r,t),t),o.classes.push(a+`-arrow-pad`));var s=Cs(e,t),c=-t.fontMetrics().axisHeight+.5*s.height,l=-t.fontMetrics().axisHeight-.5*s.height-.111;(i.depth>.25||e.label===`\\xleftequilibrium`)&&(l-=i.depth);var u;if(o){var d=-t.fontMetrics().axisHeight+o.height+.5*s.height+.111;u=So({positionType:`individualShift`,children:[{type:`elem`,elem:i,shift:l},{type:`elem`,elem:s,shift:c,wrapperClasses:[`svg-align`]},{type:`elem`,elem:o,shift:d}]})}else u=So({positionType:`individualShift`,children:[{type:`elem`,elem:i,shift:l},{type:`elem`,elem:s,shift:c,wrapperClasses:[`svg-align`]}]});return K([`mrel`,`x-arrow`],[u],t)},mathmlBuilder(e,t){var n=bs(e.label);n.setAttribute(`minsize`,e.label.charAt(0)===`x`?`1.75em`:`3.0em`);var r;if(e.body){var i=Ls(ls(e.body,t));r=e.below?new Y(`munderover`,[n,Ls(ls(e.below,t)),i]):new Y(`mover`,[n,i])}else e.below?r=new Y(`munder`,[n,Ls(ls(e.below,t))]):(r=Ls(),r=new Y(`mover`,[n,r]));return r}});function Rs(e,t){var n=Uo(e.body,t,!0);return K([e.mclass],n,t)}function zs(e,t){var n,r=ss(e.body,t);return e.mclass===`minner`?n=new Y(`mpadded`,r):e.mclass===`mord`?e.isCharacterBox?(n=r[0],n.type=`mi`):n=new Y(`mi`,r):(e.isCharacterBox?(n=r[0],n.type=`mo`):n=new Y(`mo`,r),e.mclass===`mbin`?(n.attributes.lspace=`0.22em`,n.attributes.rspace=`0.22em`):e.mclass===`mpunct`?(n.attributes.lspace=`0em`,n.attributes.rspace=`0.17em`):(e.mclass===`mopen`||e.mclass===`mclose`)&&(n.attributes.lspace=`0em`,n.attributes.rspace=`0em`)),n}q({type:`mclass`,names:[`\\mathord`,`\\mathbin`,`\\mathrel`,`\\mathopen`,`\\mathclose`,`\\mathpunct`,`\\mathinner`],numArgs:1,primitive:!0,handler(e,t){var n=e.parser,r=e.funcName,i=t[0];return{type:`mclass`,mode:n.mode,mclass:`m`+r.slice(5),body:Ro(i),isCharacterBox:ii(i)}},htmlBuilder:Rs,mathmlBuilder:zs});var Bs=e=>{var t=e.type===`ordgroup`&&e.body.length?e.body[0]:e;return t.type===`atom`&&(t.family===`bin`||t.family===`rel`)?`m`+t.family:`mord`};q({type:`mclass`,names:[`\\@binrel`],numArgs:2,handler(e,t){return{type:`mclass`,mode:e.parser.mode,mclass:Bs(t[0]),body:Ro(t[1]),isCharacterBox:ii(t[1])}}}),q({type:`mclass`,names:[`\\stackrel`,`\\overset`,`\\underset`],numArgs:2,handler(e,t){var n=e.parser,r=e.funcName,i=t[1],a=t[0],o=r===`\\stackrel`?`mrel`:Bs(i),s={type:`op`,mode:i.mode,limits:!0,alwaysHandleSupSub:!0,parentIsSupSub:!1,symbol:!1,suppressBaseShift:r!==`\\stackrel`,body:Ro(i)},c=r===`\\underset`?{type:`supsub`,mode:a.mode,base:s,sub:a}:{type:`supsub`,mode:a.mode,base:s,sup:a};return{type:`mclass`,mode:n.mode,mclass:o,body:[c],isCharacterBox:ii(c)}}}),q({type:`pmb`,names:[`\\pmb`],numArgs:1,allowedInText:!0,handler(e,t){return{type:`pmb`,mode:e.parser.mode,mclass:Bs(t[0]),body:Ro(t[0])}},htmlBuilder(e,t){var n=Uo(e.body,t,!0),r=K([e.mclass],n,t);return r.style.textShadow=`0.02em 0.01em 0.04px`,r},mathmlBuilder(e,t){var n=new Y(`mstyle`,ss(e.body,t));return n.setAttribute(`style`,`text-shadow: 0.02em 0.01em 0.04px`),n}});var Vs={">":`\\\\cdrightarrow`,"<":`\\\\cdleftarrow`,"=":`\\\\cdlongequal`,A:`\\uparrow`,V:`\\downarrow`,"|":`\\Vert`,".":`no arrow`},Hs=()=>({type:`styling`,body:[],mode:`math`,style:`display`,resetFont:!0}),Us=e=>e.type===`textord`&&e.text===`@`,Ws=(e,t)=>(e.type===`mathord`||e.type===`atom`)&&e.text===t;function Gs(e,t,n){var r=Vs[e];switch(r){case`\\\\cdrightarrow`:case`\\\\cdleftarrow`:return n.callFunction(r,[t[0]],[t[1]]);case`\\uparrow`:case`\\downarrow`:var i=n.callFunction(`\\\\cdleft`,[t[0]],[]),a={type:`atom`,text:r,mode:`math`,family:`rel`},o={type:`ordgroup`,mode:`math`,body:[i,n.callFunction(`\\Big`,[a],[]),n.callFunction(`\\\\cdright`,[t[1]],[])]};return n.callFunction(`\\\\cdparent`,[o],[]);case`\\\\cdlongequal`:return n.callFunction(`\\\\cdlongequal`,[],[]);case`\\Vert`:return n.callFunction(`\\Big`,[{type:`textord`,text:`\\Vert`,mode:`math`}],[]);default:return{type:`textord`,text:` `,mode:`math`}}}function Ks(e){var t=[];for(e.gullet.beginGroup(),e.gullet.macros.set(`\\cr`,`\\\\\\relax`),e.gullet.beginGroup();;){t.push(e.parseExpression(!1,`\\\\`)),e.gullet.endGroup(),e.gullet.beginGroup();var n=e.fetch().text;if(n===`&`||n===`\\\\`)e.consume();else if(n===`\\end`){t[t.length-1].length===0&&t.pop();break}else throw new N(`Expected \\\\ or \\cr or \\end`,e.nextToken)}for(var r=[],i=[r],a=0;a<t.length;a++){for(var o=t[a],s=Hs(),c=0;c<o.length;c++)if(!Us(o[c]))s.body.push(o[c]);else{r.push(s),c+=1;var l=As(o[c]).text,u=[,,];if(u[0]={type:`ordgroup`,mode:`math`,body:[]},u[1]={type:`ordgroup`,mode:`math`,body:[]},!`=|.`.includes(l)){if(`<>AV`.includes(l))for(var d=0;d<2;d++){for(var f=!0,p=c+1;p<o.length;p++){if(Ws(o[p],l)){f=!1,c=p;break}if(Us(o[p]))throw new N(`Missing a `+l+` character to complete a CD arrow.`,o[p]);u[d].body.push(o[p])}if(f)throw new N(`Missing a `+l+` character to complete a CD arrow.`,o[c])}else throw new N(`Expected one of "<>AV=|." after @`,o[c])}var m={type:`styling`,body:[Gs(l,u,e)],mode:`math`,style:`display`,resetFont:!0};r.push(m),s=Hs()}a%2==0?r.push(s):r.shift(),r=[],i.push(r)}return e.gullet.endGroup(),e.gullet.endGroup(),{type:`array`,mode:`math`,body:i,arraystretch:1,addJot:!0,rowGaps:[null],cols:Array(i[0].length).fill({type:`align`,align:`c`,pregap:.25,postgap:.25}),colSeparationType:`CD`,hLinesBeforeRow:Array(i.length+1).fill([])}}q({type:`cdlabel`,names:[`\\\\cdleft`,`\\\\cdright`],numArgs:1,handler(e,t){var n=e.parser,r=e.funcName;return{type:`cdlabel`,mode:n.mode,side:r.slice(4),label:t[0]}},htmlBuilder(e,t){var n=t.havingStyle(t.style.sup()),r=bo(J(e.label,n,t),t);return r.classes.push(`cd-label-`+e.side),r.style.bottom=F(.8-r.depth),r.height=0,r.depth=0,r},mathmlBuilder(e,t){var n=new Y(`mrow`,[ls(e.label,t)]);return n=new Y(`mpadded`,[n]),n.setAttribute(`width`,`0`),e.side===`left`&&n.setAttribute(`lspace`,`-1width`),n.setAttribute(`voffset`,`0.7em`),n=new Y(`mstyle`,[n]),n.setAttribute(`displaystyle`,`false`),n.setAttribute(`scriptlevel`,`1`),n}}),q({type:`cdlabelparent`,names:[`\\\\cdparent`],numArgs:1,handler(e,t){return{type:`cdlabelparent`,mode:e.parser.mode,fragment:t[0]}},htmlBuilder(e,t){var n=bo(J(e.fragment,t),t);return n.classes.push(`cd-vert-arrow`),n},mathmlBuilder(e,t){return new Y(`mrow`,[ls(e.fragment,t)])}}),q({type:`textord`,names:[`\\@char`],numArgs:1,allowedInText:!0,handler(e,t){var n=e.parser,r=Ms(X(t[0],`ordgroup`),`\\@char has non-numeric argument`),i=parseInt(r),a;if(isNaN(i))throw new N(`\\@char has non-numeric argument `+r);if(i<0||i>1114111)throw new N(`\\@char with invalid code point `+r);return i<=65535?a=String.fromCharCode(i):(i-=65536,a=String.fromCharCode((i>>10)+55296,(i&1023)+56320)),{type:`textord`,mode:n.mode,text:a}}}),q({type:`color`,names:[`\\textcolor`],numArgs:2,allowedInText:!0,argTypes:[`color`,`original`],handler(e,t){var n=e.parser,r=X(t[0],`color-token`).color,i=t[1];return{type:`color`,mode:n.mode,color:r,body:Ro(i)}},htmlBuilder:(e,t)=>yo(Uo(e.body,t.withColor(e.color),!1)),mathmlBuilder:(e,t)=>{var n=new Y(`mstyle`,ss(e.body,t.withColor(e.color)));return n.setAttribute(`mathcolor`,e.color),n}}),q({type:`color`,names:[`\\color`],numArgs:1,allowedInText:!0,argTypes:[`color`],handler(e,t){var n=e.parser,r=e.breakOnTokenText,i=X(t[0],`color-token`).color;n.gullet.macros.set(`\\current@color`,i);var a=n.parseExpression(!0,r);return{type:`color`,mode:n.mode,color:i,body:a}}}),q({type:`cr`,names:[`\\\\`],numArgs:0,numOptionalArgs:0,allowedInText:!0,handler(e){var t=e.parser,n=t.gullet.future().text===`[`?t.parseSizeGroup(!0):null,r=!t.settings.displayMode||!oo({strict:t.settings.strict,errorCode:`newLineInDisplayMode`,errorMsg:`In LaTeX, \\\\ or \\newline does nothing in display mode`,report:!1});return{type:`cr`,mode:t.mode,newLine:r,size:n&&X(n,`size`).value}},htmlBuilder(e,t){var n=K([`mspace`],[],t);return e.newLine&&(n.classes.push(`katex-newline`),e.size&&(n.style.marginTop=F(Yi(e.size,t)))),n},mathmlBuilder(e,t){var n=new Y(`mspace`);return e.newLine&&(n.setAttribute(`linebreak`,`newline`),e.size&&n.setAttribute(`height`,F(Yi(e.size,t)))),n}});var qs={"\\global":`\\global`,"\\long":`\\\\globallong`,"\\\\globallong":`\\\\globallong`,"\\def":`\\gdef`,"\\gdef":`\\gdef`,"\\edef":`\\xdef`,"\\xdef":`\\xdef`,"\\let":`\\\\globallet`,"\\futurelet":`\\\\globalfuture`},Js=e=>{var t=e.text;if(/^(?:[\\{}$&#^_]|EOF)$/.test(t))throw new N(`Expected a control sequence`,e);return t},Ys=e=>{var t=e.gullet.popToken();return t.text===`=`&&(t=e.gullet.popToken(),t.text===` `&&(t=e.gullet.popToken())),t},Xs=(e,t,n,r)=>{var i=e.gullet.macros.get(n.text);i??=(n.noexpand=!0,{tokens:[n],numArgs:0,unexpandable:!e.gullet.isExpandable(n.text)}),e.gullet.macros.set(t,i,r)};q({type:`internal`,names:[`\\global`,`\\long`,`\\\\globallong`],numArgs:0,allowedInText:!0,handler(e){var t=e.parser,n=e.funcName;t.consumeSpaces();var r=t.fetch();if(qs[r.text])return(n===`\\global`||n===`\\\\globallong`)&&(r.text=qs[r.text]),X(t.parseFunction(),`internal`);throw new N(`Invalid token after macro prefix`,r)}}),q({type:`internal`,names:[`\\def`,`\\gdef`,`\\edef`,`\\xdef`],numArgs:0,allowedInText:!0,primitive:!0,handler(e){var t=e.parser,n=e.funcName,r=t.gullet.popToken(),i=r.text;if(/^(?:[\\{}$&#^_]|EOF)$/.test(i))throw new N(`Expected a control sequence`,r);for(var a=0,o,s=[[]];t.gullet.future().text!==`{`;)if(r=t.gullet.popToken(),r.text===`#`){if(t.gullet.future().text===`{`){o=t.gullet.future(),s[a].push(`{`);break}if(r=t.gullet.popToken(),!/^[1-9]$/.test(r.text))throw new N(`Invalid argument number "`+r.text+`"`);if(parseInt(r.text)!==a+1)throw new N(`Argument number "`+r.text+`" out of order`);a++,s.push([])}else if(r.text===`EOF`)throw new N(`Expected a macro definition`);else s[a].push(r.text);var c=t.gullet.consumeArg().tokens;return o&&c.unshift(o),(n===`\\edef`||n===`\\xdef`)&&(c=t.gullet.expandTokens(c),c.reverse()),t.gullet.macros.set(i,{tokens:c,numArgs:a,delimiters:s},n===qs[n]),{type:`internal`,mode:t.mode}}}),q({type:`internal`,names:[`\\let`,`\\\\globallet`],numArgs:0,allowedInText:!0,primitive:!0,handler(e){var t=e.parser,n=e.funcName,r=Js(t.gullet.popToken());return t.gullet.consumeSpaces(),Xs(t,r,Ys(t),n===`\\\\globallet`),{type:`internal`,mode:t.mode}}}),q({type:`internal`,names:[`\\futurelet`,`\\\\globalfuture`],numArgs:0,allowedInText:!0,primitive:!0,handler(e){var t=e.parser,n=e.funcName,r=Js(t.gullet.popToken()),i=t.gullet.popToken(),a=t.gullet.popToken();return Xs(t,r,a,n===`\\\\globalfuture`),t.gullet.pushToken(a),t.gullet.pushToken(i),{type:`internal`,mode:t.mode}}});var Zs=function(e,t,n){var r=_a(ba.math[e]&&ba.math[e].replace||e,t,n);if(!r)throw Error(`Unsupported symbol `+e+` and font size `+t+`.`);return r},Qs=function(e,t,n,r){var i=n.havingBaseStyle(t),a=K(r.concat(i.sizingClasses(n)),[e],n),o=i.sizeMultiplier/n.sizeMultiplier;return a.height*=o,a.depth*=o,a.maxFontSize=i.sizeMultiplier,a},$s=function(e,t,n){var r=t.havingBaseStyle(n),i=(1-t.sizeMultiplier/r.sizeMultiplier)*t.fontMetrics().axisHeight;e.classes.push(`delimcenter`),e.style.top=F(i),e.height-=i,e.depth+=i},ec=function(e,t,n,r,i,a){var o=Qs(co(e,`Main-Regular`,i,r),t,r,a);return n&&$s(o,r,t),o},tc=function(e,t,n,r){return co(e,`Size`+t+`-Regular`,n,r)},nc=function(e,t,n,r,i,a){var o=tc(e,t,i,r),s=Qs(K([`delimsizing`,`size`+t],[o],r),P.TEXT,r,a);return n&&$s(s,r,P.TEXT),s},rc=function(e,t,n,r){return{type:`elem`,elem:K([`delimsizinginner`,t===`Size1-Regular`?`delim-size1`:`delim-size4`],[K([],[co(e,t,n,r)])])}},ic=function(e,t,n){var r=pa[`Size4-Regular`][e.charCodeAt(0)]?pa[`Size4-Regular`][e.charCodeAt(0)][4]:pa[`Size1-Regular`][e.charCodeAt(0)][4],i=go([],[new sa([new ca(`inner`,Vi(e,Math.round(1e3*t)))],{width:F(r),height:F(t),style:`width:`+F(r),viewBox:`0 0 `+1e3*r+` `+Math.round(1e3*t),preserveAspectRatio:`xMinYMin`})],n);return i.height=t,i.style.height=F(t),i.style.width=F(r),{type:`elem`,elem:i}},ac=.008,oc={type:`kern`,size:-1*ac},sc=new Set([`|`,`\\lvert`,`\\rvert`,`\\vert`]),cc=new Set([`\\|`,`\\lVert`,`\\rVert`,`\\Vert`]),lc=function(e,t,n,r,i,a){var o,s,c,l,u=``,d=0;o=c=l=e,s=null;var f=`Size1-Regular`;e===`\\uparrow`?c=l=`⏐`:e===`\\Uparrow`?c=l=`‖`:e===`\\downarrow`?o=c=`⏐`:e===`\\Downarrow`?o=c=`‖`:e===`\\updownarrow`?(o=`\\uparrow`,c=`⏐`,l=`\\downarrow`):e===`\\Updownarrow`?(o=`\\Uparrow`,c=`‖`,l=`\\Downarrow`):sc.has(e)?(c=`∣`,u=`vert`,d=333):cc.has(e)?(c=`∥`,u=`doublevert`,d=556):e===`[`||e===`\\lbrack`?(o=`⎡`,c=`⎢`,l=`⎣`,f=`Size4-Regular`,u=`lbrack`,d=667):e===`]`||e===`\\rbrack`?(o=`⎤`,c=`⎥`,l=`⎦`,f=`Size4-Regular`,u=`rbrack`,d=667):e===`\\lfloor`||e===`⌊`?(c=o=`⎢`,l=`⎣`,f=`Size4-Regular`,u=`lfloor`,d=667):e===`\\lceil`||e===`⌈`?(o=`⎡`,c=l=`⎢`,f=`Size4-Regular`,u=`lceil`,d=667):e===`\\rfloor`||e===`⌋`?(c=o=`⎥`,l=`⎦`,f=`Size4-Regular`,u=`rfloor`,d=667):e===`\\rceil`||e===`⌉`?(o=`⎤`,c=l=`⎥`,f=`Size4-Regular`,u=`rceil`,d=667):e===`(`||e===`\\lparen`?(o=`⎛`,c=`⎜`,l=`⎝`,f=`Size4-Regular`,u=`lparen`,d=875):e===`)`||e===`\\rparen`?(o=`⎞`,c=`⎟`,l=`⎠`,f=`Size4-Regular`,u=`rparen`,d=875):e===`\\{`||e===`\\lbrace`?(o=`⎧`,s=`⎨`,l=`⎩`,c=`⎪`,f=`Size4-Regular`):e===`\\}`||e===`\\rbrace`?(o=`⎫`,s=`⎬`,l=`⎭`,c=`⎪`,f=`Size4-Regular`):e===`\\lgroup`||e===`⟮`?(o=`⎧`,l=`⎩`,c=`⎪`,f=`Size4-Regular`):e===`\\rgroup`||e===`⟯`?(o=`⎫`,l=`⎭`,c=`⎪`,f=`Size4-Regular`):e===`\\lmoustache`||e===`⎰`?(o=`⎧`,l=`⎭`,c=`⎪`,f=`Size4-Regular`):(e===`\\rmoustache`||e===`⎱`)&&(o=`⎫`,l=`⎩`,c=`⎪`,f=`Size4-Regular`);var p=Zs(o,f,i),m=p.height+p.depth,h=Zs(c,f,i),g=h.height+h.depth,_=Zs(l,f,i),v=_.height+_.depth,y=0,b=1;if(s!==null){var ee=Zs(s,f,i);y=ee.height+ee.depth,b=2}var x=m+v+y,S=x+Math.max(0,Math.ceil((t-x)/(b*g)))*b*g,C=r.fontMetrics().axisHeight;n&&(C*=r.sizeMultiplier);var w=S/2-C,T=[];if(u.length>0){var E=S-m-v,te=Math.round(S*1e3),D=Ui(u,Math.round(E*1e3)),O=new ca(u,D),ne=F(d/1e3),k=F(te/1e3),re=go([],[new sa([O],{width:ne,height:k,viewBox:`0 0 `+d+` `+te})],r);re.height=te/1e3,re.style.width=ne,re.style.height=k,T.push({type:`elem`,elem:re})}else{if(T.push(rc(l,f,i,r)),T.push(oc),s===null){var A=S-m-v+2*ac;T.push(ic(c,A,r))}else{var ie=(S-m-v-y)/2+2*ac;T.push(ic(c,ie,r)),T.push(oc),T.push(rc(s,f,i,r)),T.push(oc),T.push(ic(c,ie,r))}T.push(oc),T.push(rc(o,f,i,r))}var ae=r.havingBaseStyle(P.TEXT);return Qs(K([`delimsizing`,`mult`],[So({positionType:`bottom`,positionData:w,children:T})],ae),P.TEXT,r,a)},uc=80,dc=.08,fc=function(e,t,n,r,i){return go([`hide-tail`],[new sa([new ca(e,Bi(e,r,n))],{width:`400em`,height:F(t),viewBox:`0 0 400000 `+n,preserveAspectRatio:`xMinYMin slice`})],i)},pc=function(e,t){var n=t.havingBaseSizing(),r=Cc(`\\surd`,e*n.sizeMultiplier,xc,n),i=n.sizeMultiplier,a=Math.max(0,t.minRuleThickness-t.fontMetrics().sqrtRuleThickness),o,s,c,l,u;return r.type===`small`?(l=1e3+1e3*a+uc,e<1?i=1:e<1.4&&(i=.7),s=(1+a+dc)/i,c=(1+a)/i,o=fc(`sqrtMain`,s,l,a,t),o.style.minWidth=`0.853em`,u=.833/i):r.type===`large`?(l=(1e3+uc)*_c[r.size],c=(_c[r.size]+a)/i,s=(_c[r.size]+a+dc)/i,o=fc(`sqrtSize`+r.size,s,l,a,t),o.style.minWidth=`1.02em`,u=1/i):(s=e+a+dc,c=e+a,l=Math.floor(1e3*e+a)+uc,o=fc(`sqrtTall`,s,l,a,t),o.style.minWidth=`0.742em`,u=1.056),o.height=c,o.style.height=F(s),{span:o,advanceWidth:u,ruleWidth:(t.fontMetrics().sqrtRuleThickness+a)*i}},mc=new Set([`(`,`\\lparen`,`)`,`\\rparen`,`[`,`\\lbrack`,`]`,`\\rbrack`,`\\{`,`\\lbrace`,`\\}`,`\\rbrace`,`\\lfloor`,`\\rfloor`,`⌊`,`⌋`,`\\lceil`,`\\rceil`,`⌈`,`⌉`,`\\surd`]),hc=new Set([`\\uparrow`,`\\downarrow`,`\\updownarrow`,`\\Uparrow`,`\\Downarrow`,`\\Updownarrow`,`|`,`\\|`,`\\vert`,`\\Vert`,`\\lvert`,`\\rvert`,`\\lVert`,`\\rVert`,`\\lgroup`,`\\rgroup`,`⟮`,`⟯`,`\\lmoustache`,`\\rmoustache`,`⎰`,`⎱`]),gc=new Set([`<`,`>`,`\\langle`,`\\rangle`,`/`,`\\backslash`,`\\lt`,`\\gt`]),_c=[0,1.2,1.8,2.4,3],vc=function(e,t,n,r,i){if(e===`<`||e===`\\lt`||e===`⟨`?e=`\\langle`:(e===`>`||e===`\\gt`||e===`⟩`)&&(e=`\\rangle`),mc.has(e)||gc.has(e))return nc(e,t,!1,n,r,i);if(hc.has(e))return lc(e,_c[t],!1,n,r,i);throw new N(`Illegal delimiter: '`+e+`'`)},yc=[{type:`small`,style:P.SCRIPTSCRIPT},{type:`small`,style:P.SCRIPT},{type:`small`,style:P.TEXT},{type:`large`,size:1},{type:`large`,size:2},{type:`large`,size:3},{type:`large`,size:4}],bc=[{type:`small`,style:P.SCRIPTSCRIPT},{type:`small`,style:P.SCRIPT},{type:`small`,style:P.TEXT},{type:`stack`}],xc=[{type:`small`,style:P.SCRIPTSCRIPT},{type:`small`,style:P.SCRIPT},{type:`small`,style:P.TEXT},{type:`large`,size:1},{type:`large`,size:2},{type:`large`,size:3},{type:`large`,size:4},{type:`stack`}],Sc=function(e){if(e.type===`small`)return`Main-Regular`;if(e.type===`large`)return`Size`+e.size+`-Regular`;if(e.type===`stack`)return`Size4-Regular`;var t=e.type;throw Error(`Add support for delim type '`+t+`' here.`)},Cc=function(e,t,n,r){for(var i=Math.min(2,3-r.style.size);i<n.length;i++){var a=n[i];if(a.type===`stack`)break;var o=Zs(e,Sc(a),`math`),s=o.height+o.depth;if(a.type===`small`){var c=r.havingBaseStyle(a.style);s*=c.sizeMultiplier}if(s>t)return a}return n[n.length-1]},wc=function(e,t,n,r,i,a){e===`<`||e===`\\lt`||e===`⟨`?e=`\\langle`:(e===`>`||e===`\\gt`||e===`⟩`)&&(e=`\\rangle`);var o=gc.has(e)?yc:mc.has(e)?xc:bc,s=Cc(e,t,o,r);return s.type===`small`?ec(e,s.style,n,r,i,a):s.type===`large`?nc(e,s.size,n,r,i,a):lc(e,t,n,r,i,a)},Tc=function(e,t,n,r,i,a){var o=r.fontMetrics().axisHeight*r.sizeMultiplier,s=901,c=5/r.fontMetrics().ptPerEm,l=Math.max(t-o,n+o);return wc(e,Math.max(l/500*s,2*l-c),!0,r,i,a)},Ec={"\\bigl":{mclass:`mopen`,size:1},"\\Bigl":{mclass:`mopen`,size:2},"\\biggl":{mclass:`mopen`,size:3},"\\Biggl":{mclass:`mopen`,size:4},"\\bigr":{mclass:`mclose`,size:1},"\\Bigr":{mclass:`mclose`,size:2},"\\biggr":{mclass:`mclose`,size:3},"\\Biggr":{mclass:`mclose`,size:4},"\\bigm":{mclass:`mrel`,size:1},"\\Bigm":{mclass:`mrel`,size:2},"\\biggm":{mclass:`mrel`,size:3},"\\Biggm":{mclass:`mrel`,size:4},"\\big":{mclass:`mord`,size:1},"\\Big":{mclass:`mord`,size:2},"\\bigg":{mclass:`mord`,size:3},"\\Bigg":{mclass:`mord`,size:4}},Dc=new Set(`(,\\lparen,),\\rparen,[,\\lbrack,],\\rbrack,\\{,\\lbrace,\\},\\rbrace,\\lfloor,\\rfloor,⌊,⌋,\\lceil,\\rceil,⌈,⌉,<,>,\\langle,⟨,\\rangle,⟩,\\lt,\\gt,\\lvert,\\rvert,\\lVert,\\rVert,\\lgroup,\\rgroup,⟮,⟯,\\lmoustache,\\rmoustache,⎰,⎱,/,\\backslash,|,\\vert,\\|,\\Vert,\\uparrow,\\Uparrow,\\downarrow,\\Downarrow,\\updownarrow,\\Updownarrow,.`.split(`,`));function Oc(e){return`isMiddle`in e}function kc(e,t){var n=js(e);if(n&&Dc.has(n.text))return n;throw n?new N(`Invalid delimiter '`+n.text+`' after '`+t.funcName+`'`,e):new N(`Invalid delimiter type '`+e.type+`'`,e)}q({type:`delimsizing`,names:[`\\bigl`,`\\Bigl`,`\\biggl`,`\\Biggl`,`\\bigr`,`\\Bigr`,`\\biggr`,`\\Biggr`,`\\bigm`,`\\Bigm`,`\\biggm`,`\\Biggm`,`\\big`,`\\Big`,`\\bigg`,`\\Bigg`],numArgs:1,argTypes:[`primitive`],handler:(e,t)=>{var n=kc(Lo(t[0]),e);return{type:`delimsizing`,mode:e.parser.mode,size:Ec[e.funcName].size,mclass:Ec[e.funcName].mclass,delim:n.text}},htmlBuilder:(e,t)=>e.delim===`.`?K([e.mclass]):vc(e.delim,e.size,t,e.mode,[e.mclass]),mathmlBuilder:e=>{var t=[];e.delim!==`.`&&t.push(ns(e.delim,e.mode));var n=new Y(`mo`,t);e.mclass===`mopen`||e.mclass===`mclose`?n.setAttribute(`fence`,`true`):n.setAttribute(`fence`,`false`),n.setAttribute(`stretchy`,`true`);var r=F(_c[e.size]);return n.setAttribute(`minsize`,r),n.setAttribute(`maxsize`,r),n}});function Ac(e){if(!e.body)throw Error(`Bug: The leftright ParseNode wasn't fully parsed.`)}q({type:`leftright-right`,names:[`\\right`],numArgs:1,primitive:!0,handler:(e,t)=>{var n=e.parser.gullet.macros.get(`\\current@color`);if(n&&typeof n!=`string`)throw new N(`\\current@color set to non-string in \\right`);return{type:`leftright-right`,mode:e.parser.mode,delim:kc(t[0],e).text,color:n}}}),q({type:`leftright`,names:[`\\left`],numArgs:1,primitive:!0,handler:(e,t)=>{var n=kc(t[0],e),r=e.parser;++r.leftrightDepth;var i=r.parseExpression(!1);--r.leftrightDepth,r.expect(`\\right`,!1);var a=X(r.parseFunction(),`leftright-right`);return{type:`leftright`,mode:r.mode,body:i,left:n.text,right:a.delim,rightColor:a.color}},htmlBuilder:(e,t)=>{Ac(e);for(var n=Uo(e.body,t,!0,[`mopen`,`mclose`]),r=0,i=0,a=!1,o=0;o<n.length;o++){var s=n[o];Oc(s)?a=!0:(r=Math.max(n[o].height,r),i=Math.max(n[o].depth,i))}r*=t.sizeMultiplier,i*=t.sizeMultiplier;var c=e.left===`.`?Jo(t,[`mopen`]):Tc(e.left,r,i,t,e.mode,[`mopen`]);if(n.unshift(c),a)for(var l=1;l<n.length;l++){var u=n[l];if(Oc(u)){var d=u.isMiddle;n[l]=Tc(d.delim,r,i,d.options,e.mode,[])}}var f;if(e.right===`.`)f=Jo(t,[`mclose`]);else{var p=e.rightColor?t.withColor(e.rightColor):t;f=Tc(e.right,r,i,p,e.mode,[`mclose`])}return n.push(f),K([`minner`],n,t)},mathmlBuilder:(e,t)=>{Ac(e);var n=ss(e.body,t);if(e.left!==`.`){var r=new Y(`mo`,[ns(e.left,e.mode)]);r.setAttribute(`fence`,`true`),n.unshift(r)}if(e.right!==`.`){var i=new Y(`mo`,[ns(e.right,e.mode)]);i.setAttribute(`fence`,`true`),e.rightColor&&i.setAttribute(`mathcolor`,e.rightColor),n.push(i)}return rs(n)}}),q({type:`middle`,names:[`\\middle`],numArgs:1,primitive:!0,handler:(e,t)=>{var n=kc(t[0],e);if(!e.parser.leftrightDepth)throw new N(`\\middle without preceding \\left`,n);return{type:`middle`,mode:e.parser.mode,delim:n.text}},htmlBuilder:(e,t)=>{var n;return e.delim===`.`?n=Jo(t,[]):(n=vc(e.delim,1,t,e.mode,[]),n.isMiddle={delim:e.delim,options:t}),n},mathmlBuilder:(e,t)=>{var n=new Y(`mo`,[e.delim===`\\vert`||e.delim===`|`?ns(`|`,`text`):ns(e.delim,e.mode)]);return n.setAttribute(`fence`,`true`),n.setAttribute(`lspace`,`0.05em`),n.setAttribute(`rspace`,`0.05em`),n}}),q({type:`enclose`,names:[`\\colorbox`],numArgs:2,allowedInText:!0,argTypes:[`color`,`hbox`],handler(e,t,n){var r=e.parser,i=e.funcName,a=X(t[0],`color-token`).color,o=t[1];return{type:`enclose`,mode:r.mode,label:i,backgroundColor:a,body:o}},htmlBuilder:(e,t)=>{var n=bo(J(e.body,t),t),r=e.label.slice(1),i=t.sizeMultiplier,a,o,s=ii(e.body);if(r===`sout`)a=K([`katex-stretchy`,`katex-sout`]),a.height=t.fontMetrics().defaultRuleThickness/i,o=-.5*t.fontMetrics().xHeight;else if(r===`phase`){var c=Yi({number:.6,unit:`pt`},t),l=Yi({number:.35,unit:`ex`},t),u=t.havingBaseSizing();i/=u.sizeMultiplier;var d=n.height+n.depth+c+l;n.style.paddingLeft=F(d/2+c);var f=Math.floor(1e3*d*i);a=go([`hide-tail`],[new sa([new ca(`phase`,Ri(f))],{width:`400em`,height:F(f/1e3),viewBox:`0 0 400000 `+f,preserveAspectRatio:`xMinYMin slice`})],t),a.style.height=F(d),o=n.depth+c+l}else{/cancel/.test(r)?s||n.classes.push(`cancel-pad`):r===`angl`?n.classes.push(`anglpad`):n.classes.push(`boxpad`);var p,m,h=0;/box/.test(r)?(h=Math.max(t.fontMetrics().fboxrule,t.minRuleThickness),p=t.fontMetrics().fboxsep+(r===`colorbox`?0:h),m=p):r===`angl`?(h=Math.max(t.fontMetrics().defaultRuleThickness,t.minRuleThickness),p=4*h,m=Math.max(0,.25-n.depth)):(p=s?.2:0,m=p),a=ws(n,r,p,m,t),/fbox|boxed|fcolorbox/.test(r)?(a.style.borderStyle=`solid`,a.style.borderWidth=F(h)):r===`angl`&&h!==.049&&(a.style.borderTopWidth=F(h),a.style.borderRightWidth=F(h)),o=n.depth+m,e.backgroundColor&&(a.style.backgroundColor=e.backgroundColor,e.borderColor&&(a.style.borderColor=e.borderColor))}var g;if(e.backgroundColor)g=So({positionType:`individualShift`,children:[{type:`elem`,elem:a,shift:o},{type:`elem`,elem:n,shift:0}]});else{var _=/cancel|phase/.test(r)?[`svg-align`]:[];g=So({positionType:`individualShift`,children:[{type:`elem`,elem:n,shift:0},{type:`elem`,elem:a,shift:o,wrapperClasses:_}]})}return/cancel/.test(r)&&(g.height=n.height,g.depth=n.depth),/cancel/.test(r)&&!s?K([`mord`,`cancel-lap`],[g],t):K([`mord`],[g],t)},mathmlBuilder:(e,t)=>{var n,r=new Y(e.label.includes(`colorbox`)?`mpadded`:`menclose`,[ls(e.body,t)]);switch(e.label){case`\\cancel`:r.setAttribute(`notation`,`updiagonalstrike`);break;case`\\bcancel`:r.setAttribute(`notation`,`downdiagonalstrike`);break;case`\\phase`:r.setAttribute(`notation`,`phasorangle`);break;case`\\sout`:r.setAttribute(`notation`,`horizontalstrike`);break;case`\\fbox`:r.setAttribute(`notation`,`box`);break;case`\\angl`:r.setAttribute(`notation`,`actuarial`);break;case`\\fcolorbox`:case`\\colorbox`:if(n=t.fontMetrics().fboxsep*t.fontMetrics().ptPerEm,r.setAttribute(`width`,`+`+2*n+`pt`),r.setAttribute(`height`,`+`+2*n+`pt`),r.setAttribute(`lspace`,n+`pt`),r.setAttribute(`voffset`,n+`pt`),e.label===`\\fcolorbox`){var i=Math.max(t.fontMetrics().fboxrule,t.minRuleThickness);r.setAttribute(`style`,`border: `+F(i)+` solid `+e.borderColor)}break;case`\\xcancel`:r.setAttribute(`notation`,`updiagonalstrike downdiagonalstrike`)}return e.backgroundColor&&r.setAttribute(`mathbackground`,e.backgroundColor),r}}),q({type:`enclose`,names:[`\\fcolorbox`],numArgs:3,allowedInText:!0,argTypes:[`color`,`color`,`hbox`],handler(e,t,n){var r=e.parser,i=e.funcName,a=X(t[0],`color-token`).color,o=X(t[1],`color-token`).color,s=t[2];return{type:`enclose`,mode:r.mode,label:i,backgroundColor:o,borderColor:a,body:s}}}),q({type:`enclose`,names:[`\\fbox`],numArgs:1,argTypes:[`hbox`],allowedInText:!0,handler(e,t){return{type:`enclose`,mode:e.parser.mode,label:`\\fbox`,body:t[0]}}}),q({type:`enclose`,names:[`\\cancel`,`\\bcancel`,`\\xcancel`,`\\phase`],numArgs:1,handler(e,t){var n=e.parser,r=e.funcName,i=t[0];return{type:`enclose`,mode:n.mode,label:r,body:i}}}),q({type:`enclose`,names:[`\\sout`],numArgs:1,allowedInText:!0,handler(e,t){var n=e.parser,r=e.funcName;n.mode===`math`&&oo({strict:n.settings.strict,errorCode:`mathVsSout`,errorMsg:`LaTeX's \\sout works only in text mode`,report:!0});var i=t[0];return{type:`enclose`,mode:n.mode,label:r,body:i}}}),q({type:`enclose`,names:[`\\angl`],numArgs:1,argTypes:[`hbox`],allowedInText:!1,handler(e,t){return{type:`enclose`,mode:e.parser.mode,label:`\\angl`,body:t[0]}}});var jc={};function Mc(e){for(var t=e.type,n=e.names,r=e.props,i=e.handler,a=e.htmlBuilder,o=e.mathmlBuilder,s={type:t,numArgs:r.numArgs||0,allowedInText:!1,numOptionalArgs:0,handler:i},c=0;c<n.length;++c)jc[n[c]]=s;a&&(Po[t]=a),o&&(Fo[t]=o)}var Nc={};function Z(e,t){Nc[e]=t}var Pc=class e{constructor(e,t,n){this.lexer=void 0,this.start=void 0,this.end=void 0,this.lexer=e,this.start=t,this.end=n}static range(t,n){return n?!t||!t.loc||!n.loc||t.loc.lexer!==n.loc.lexer?null:new e(t.loc.lexer,t.loc.start,n.loc.end):t&&t.loc}},Fc=class e{constructor(e,t){this.text=void 0,this.loc=void 0,this.noexpand=void 0,this.treatAsRelax=void 0,this.text=e,this.loc=t}range(t,n){return new e(n,Pc.range(this,t))}};function Ic(e){var t=[];e.consumeSpaces();var n=e.fetch().text;for(n===`\\relax`&&(e.consume(),e.consumeSpaces(),n=e.fetch().text);n===`\\hline`||n===`\\hdashline`;)e.consume(),t.push(n===`\\hdashline`),e.consumeSpaces(),n=e.fetch().text;return t}var Lc=e=>{if(!e.parser.settings.displayMode)throw new N(`{`+e.envName+`} can be used only in display mode.`)},Rc=new Set([`gather`,`gather*`]);function zc(e){if(!e.includes(`ed`))return!e.includes(`*`)}function Bc(e,t,n){var r=t.hskipBeforeAndAfter,i=t.addJot,a=t.cols,o=t.arraystretch,s=t.colSeparationType,c=t.autoTag,l=t.singleRow,u=t.emptySingleRow,d=t.maxNumCols,f=t.leqno;if(e.gullet.beginGroup(),l||e.gullet.macros.set(`\\cr`,`\\\\\\relax`),!o){var p=e.gullet.expandMacroAsText(`\\arraystretch`);if(p==null)o=1;else if(o=parseFloat(p),!o||o<0)throw new N(`Invalid \\arraystretch: `+p)}e.gullet.beginGroup();var m=[],h=[m],g=[],_=[],v=c==null?void 0:[];function y(){c&&e.gullet.macros.set(`\\@eqnsw`,`1`,!0)}function b(){v&&(e.gullet.macros.get(`\\df@tag`)?(v.push(e.subparse([new Fc(`\\df@tag`)])),e.gullet.macros.set(`\\df@tag`,void 0,!0)):v.push(!!c&&e.gullet.macros.get(`\\@eqnsw`)===`1`))}for(y(),_.push(Ic(e));;){var ee=e.parseExpression(!1,l?`\\end`:`\\\\`);e.gullet.endGroup(),e.gullet.beginGroup();var x={type:`ordgroup`,mode:e.mode,body:ee};n&&(x={type:`styling`,mode:e.mode,style:n,resetFont:!0,body:[x]}),m.push(x);var S=e.fetch().text;if(S===`&`){if(d&&m.length===d){if(l||s)throw new N(`Too many tab characters: &`,e.nextToken);oo({strict:e.settings.strict,errorCode:`textEnv`,errorMsg:`Too few columns specified in the {array} column argument.`,report:!0})}e.consume()}else if(S===`\\end`){b(),m.length===1&&x.type===`styling`&&x.body.length===1&&x.body[0].type===`ordgroup`&&x.body[0].body.length===0&&(h.length>1||!u)&&!Array.isArray(v?.[v.length-1])&&!(c&&v?.[v.length-1]===!0)&&h.pop(),_.length<h.length+1&&_.push([]);break}else if(S===`\\\\`){e.consume();var C=void 0;e.gullet.future().text!==` `&&(C=e.parseSizeGroup(!0)),g.push(C?C.value:null),b(),_.push(Ic(e)),m=[],h.push(m),y()}else throw new N(`Expected & or \\\\ or \\cr or \\end`,e.nextToken)}return e.gullet.endGroup(),e.gullet.endGroup(),{type:`array`,mode:e.mode,addJot:i,arraystretch:o,body:h,cols:a,rowGaps:g,hskipBeforeAndAfter:r,hLinesBeforeRow:_,colSeparationType:s,tags:v,leqno:f}}function Vc(e){return e.slice(0,1)===`d`?`display`:`text`}var Hc=function(e,t){var n,r,i=e.body.length,a=e.hLinesBeforeRow,o=0,s=Array(i),c=[],l=Math.max(t.fontMetrics().arrayRuleWidth,t.minRuleThickness),u=1/t.fontMetrics().ptPerEm,d=5*u;e.colSeparationType&&e.colSeparationType===`small`&&(d=.2778*(t.havingStyle(P.SCRIPT).sizeMultiplier/t.sizeMultiplier));var f=e.colSeparationType===`CD`?Yi({number:3,unit:`ex`},t):12*u,p=3*u,m=e.arraystretch*f,h=.7*m,g=.3*m,_=0;function v(e){for(var t=0;t<e.length;++t)t>0&&(_+=.25),c.push({pos:_,isDashed:e[t]})}for(v(a[0]),n=0;n<e.body.length;++n){var y=e.body[n],b=h,ee=g;o<y.length&&(o=y.length);var x={cells:Array(y.length),height:0,depth:0,pos:0};for(r=0;r<y.length;++r){var S=J(y[r],t);ee<S.depth&&(ee=S.depth),b<S.height&&(b=S.height),x.cells[r]=S}var C=e.rowGaps[n],w=0;C&&(w=Yi(C,t),w>0&&(w+=g,ee<w&&(ee=w),w=0)),e.addJot&&n<e.body.length-1&&(ee+=p),x.height=b,x.depth=ee,_+=b,x.pos=_,_+=ee+w,s[n]=x,v(a[n+1])}var T=_/2+t.fontMetrics().axisHeight,E=e.cols||[],te=[],D,O,ne=[];if(e.tags&&e.tags.some(e=>e))for(n=0;n<i;++n){var k=s[n],re=k.pos-T,A=e.tags[n],ie=void 0;ie=A===!0?K([`eqn-num`],[],t):A===!1?K([],[],t):K([],Uo(A,t,!0),t),ie.depth=k.depth,ie.height=k.height,ne.push({type:`elem`,elem:ie,shift:re})}for(r=0,O=0;r<o||O<E.length;++r,++O){for(var ae=E[O],oe=!0;(se=ae)?.type===`separator`;){var se;if(oe||(D=K([`arraycolsep`],[]),D.style.width=F(t.fontMetrics().doubleRuleSep),te.push(D)),ae.separator===`|`||ae.separator===`:`){var ce=ae.separator===`|`?`solid`:`dashed`,le=K([`vertical-separator`],[],t);le.style.height=F(_),le.style.borderRightWidth=F(l),le.style.borderRightStyle=ce,le.style.margin=`0 `+F(-l/2);var ue=_-T;ue&&(le.style.verticalAlign=F(-ue)),te.push(le)}else throw new N(`Invalid separator type: `+ae.separator);O++,ae=E[O],oe=!1}if(!(r>=o)){var de=void 0;(r>0||e.hskipBeforeAndAfter)&&(de=ae?.pregap??d,de!==0&&(D=K([`arraycolsep`],[]),D.style.width=F(de),te.push(D)));var fe=[];for(n=0;n<i;++n){var pe=s[n],me=pe.cells[r];if(me){var he=pe.pos-T;me.depth=pe.depth,me.height=pe.height,fe.push({type:`elem`,elem:me,shift:he})}}var ge=So({positionType:`individualShift`,children:fe}),_e=K([`col-align-`+(ae?.align||`c`)],[ge]);te.push(_e),(r<o-1||e.hskipBeforeAndAfter)&&(de=ae?.postgap??d,de!==0&&(D=K([`arraycolsep`],[]),D.style.width=F(de),te.push(D)))}}var ve=K([`mtable`],te);if(c.length>0){for(var ye=_o(`katex-hline`,t,l),be=_o(`katex-hdashline`,t,l),xe=[{type:`elem`,elem:ve,shift:0}];c.length>0;){var Se=c.pop(),Ce=Se.pos-T;Se.isDashed?xe.push({type:`elem`,elem:be,shift:Ce}):xe.push({type:`elem`,elem:ye,shift:Ce})}ve=So({positionType:`individualShift`,children:xe})}if(ne.length===0)return K([`mord`],[ve],t);var j=K([`katex-tag`],[So({positionType:`individualShift`,children:ne})],t);return yo([ve,j])},Uc={c:`center `,l:`left `,r:`right `},Wc=function(e,t){for(var n=[],r=new Y(`mtd`,[],[`mtr-glue`]),i=new Y(`mtd`,[],[`mml-eqn-num`]),a=0;a<e.body.length;a++){for(var o=e.body[a],s=[],c=0;c<o.length;c++)s.push(new Y(`mtd`,[ls(o[c],t)]));e.tags&&e.tags[a]&&(s.unshift(r),s.push(r),e.leqno?s.unshift(i):s.push(i)),n.push(new Y(`mtr`,s))}var l=new Y(`mtable`,n),u=e.arraystretch===.5?.1:.16+e.arraystretch-1+(e.addJot?.09:0);l.setAttribute(`rowspacing`,F(u));var d=``,f=``;if(e.cols&&e.cols.length>0){var p=e.cols,m=``,h=!1,g=0,_=p.length;p[0].type===`separator`&&(d+=`top `,g=1),p[p.length-1].type===`separator`&&(d+=`bottom `,--_);for(var v=g;v<_;v++){var y=p[v];y.type===`align`?(f+=Uc[y.align],h&&(m+=`none `),h=!0):y.type===`separator`&&(h&&=(m+=y.separator===`|`?`solid `:`dashed `,!1))}l.setAttribute(`columnalign`,f.trim()),/[sd]/.test(m)&&l.setAttribute(`columnlines`,m.trim())}if(e.colSeparationType===`align`){for(var b=e.cols||[],ee=``,x=1;x<b.length;x++)ee+=x%2?`0em `:`1em `;l.setAttribute(`columnspacing`,ee.trim())}else e.colSeparationType===`alignat`||e.colSeparationType===`gather`?l.setAttribute(`columnspacing`,`0em`):e.colSeparationType===`small`?l.setAttribute(`columnspacing`,`0.2778em`):e.colSeparationType===`CD`?l.setAttribute(`columnspacing`,`0.5em`):l.setAttribute(`columnspacing`,`1em`);var S=``,C=e.hLinesBeforeRow;d+=C[0].length>0?`left `:``,d+=C[C.length-1].length>0?`right `:``;for(var w=1;w<C.length-1;w++)S+=C[w].length===0?`none `:C[w][0]?`dashed `:`solid `;return/[sd]/.test(S)&&l.setAttribute(`rowlines`,S.trim()),d!==``&&(l=new Y(`menclose`,[l]),l.setAttribute(`notation`,d.trim())),e.arraystretch&&e.arraystretch<1&&(l=new Y(`mstyle`,[l]),l.setAttribute(`scriptlevel`,`1`)),l},Gc=function(e,t){e.envName.includes(`ed`)||Lc(e);var n=[],r=e.envName===`split`,i=Bc(e.parser,{cols:n,addJot:!0,autoTag:r?void 0:zc(e.envName),emptySingleRow:!0,colSeparationType:e.envName.includes(`at`)?`alignat`:`align`,maxNumCols:r?2:void 0,leqno:e.parser.settings.leqno},`display`),a=0,o=0,s={type:`ordgroup`,mode:e.mode,body:[]};if(t[0]&&t[0].type===`ordgroup`){var c=`Number of columns should be a positive integer`,l=Ms(t[0],c);if(!/^[0-9]+$/.test(l)||Number(l)<1)throw new N(c,t[0]);a=Number(l),o=a*2}var u=!o;i.body.forEach(function(e){for(var t=1;t<e.length;t+=2)X(X(e[t],`styling`).body[0],`ordgroup`).body.unshift(s);if(u)o<e.length&&(o=e.length);else{var n=e.length/2;if(a<n)throw new N(`Too many math in a row: `+(`expected `+a+`, but got `+n),e[0])}});for(var d=0;d<o;++d){var f=`r`,p=0;d%2==1?f=`l`:d>0&&u&&(p=1),n[d]={type:`align`,align:f,pregap:p,postgap:0}}return i.colSeparationType=u?`align`:`alignat`,i};Mc({type:`array`,names:[`array`,`darray`],props:{numArgs:1},handler(e,t){var n=(js(t[0])?[t[0]]:X(t[0],`ordgroup`).body).map(function(e){var t=As(e).text;if(`lcr`.includes(t))return{type:`align`,align:t};if(t===`|`)return{type:`separator`,separator:`|`};if(t===`:`)return{type:`separator`,separator:`:`};throw new N(`Unknown column alignment: `+t,e)}),r={cols:n,hskipBeforeAndAfter:!0,maxNumCols:n.length};return Bc(e.parser,r,Vc(e.envName))},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`matrix`,`pmatrix`,`bmatrix`,`Bmatrix`,`vmatrix`,`Vmatrix`,`matrix*`,`pmatrix*`,`bmatrix*`,`Bmatrix*`,`vmatrix*`,`Vmatrix*`],props:{numArgs:0},handler(e){var t={matrix:null,pmatrix:[`(`,`)`],bmatrix:[`[`,`]`],Bmatrix:[`\\{`,`\\}`],vmatrix:[`|`,`|`],Vmatrix:[`\\Vert`,`\\Vert`]}[e.envName.replace(`*`,``)],n=`c`,r={hskipBeforeAndAfter:!1,cols:[{type:`align`,align:n}]};if(e.envName.charAt(e.envName.length-1)===`*`){var i=e.parser;if(i.consumeSpaces(),i.fetch().text===`[`){if(i.consume(),i.consumeSpaces(),n=i.fetch().text,!`lcr`.includes(n))throw new N(`Expected l or c or r`,i.nextToken);i.consume(),i.consumeSpaces(),i.expect(`]`),i.consume(),r.cols=[{type:`align`,align:n}]}}var a=Bc(e.parser,r,Vc(e.envName)),o=Math.max(0,...a.body.map(e=>e.length));return a.cols=Array(o).fill({type:`align`,align:n}),t?{type:`leftright`,mode:e.mode,body:[a],left:t[0],right:t[1],rightColor:void 0}:a},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`smallmatrix`],props:{numArgs:0},handler(e){var t=Bc(e.parser,{arraystretch:.5},`script`);return t.colSeparationType=`small`,t},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`subarray`],props:{numArgs:1},handler(e,t){var n=(js(t[0])?[t[0]]:X(t[0],`ordgroup`).body).map(function(e){var t=As(e).text;if(`lc`.includes(t))return{type:`align`,align:t};throw new N(`Unknown column alignment: `+t,e)});if(n.length>1)throw new N(`{subarray} can contain only one column`);var r={cols:n,hskipBeforeAndAfter:!1,arraystretch:.5},i=Bc(e.parser,r,`script`);if(i.body.length>0&&i.body[0].length>1)throw new N(`{subarray} can contain only one column`);return i},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`cases`,`dcases`,`rcases`,`drcases`],props:{numArgs:0},handler(e){var t=Bc(e.parser,{arraystretch:1.2,cols:[{type:`align`,align:`l`,pregap:0,postgap:1},{type:`align`,align:`l`,pregap:0,postgap:0}]},Vc(e.envName));return{type:`leftright`,mode:e.mode,body:[t],left:e.envName.includes(`r`)?`.`:`\\{`,right:e.envName.includes(`r`)?`\\}`:`.`,rightColor:void 0}},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`align`,`align*`,`aligned`,`split`],props:{numArgs:0},handler:Gc,htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`gathered`,`gather`,`gather*`],props:{numArgs:0},handler(e){Rc.has(e.envName)&&Lc(e);var t={cols:[{type:`align`,align:`c`}],addJot:!0,colSeparationType:`gather`,autoTag:zc(e.envName),emptySingleRow:!0,leqno:e.parser.settings.leqno};return Bc(e.parser,t,`display`)},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`alignat`,`alignat*`,`alignedat`],props:{numArgs:1},handler:Gc,htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`equation`,`equation*`],props:{numArgs:0},handler(e){Lc(e);var t={autoTag:zc(e.envName),emptySingleRow:!0,singleRow:!0,maxNumCols:1,leqno:e.parser.settings.leqno};return Bc(e.parser,t,`display`)},htmlBuilder:Hc,mathmlBuilder:Wc}),Mc({type:`array`,names:[`CD`],props:{numArgs:0},handler(e){return Lc(e),Ks(e.parser)},htmlBuilder:Hc,mathmlBuilder:Wc}),Z(`\\nonumber`,`\\gdef\\@eqnsw{0}`),Z(`\\notag`,`\\nonumber`),q({type:`text`,names:[`\\hline`,`\\hdashline`],numArgs:0,allowedInText:!0,allowedInMath:!0,handler(e,t){throw new N(e.funcName+` valid only within array environment`)}});var Kc=jc;q({type:`environment`,names:[`\\begin`,`\\end`],numArgs:1,argTypes:[`text`],handler(e,t){var n=e.parser,r=e.funcName,i=t[0];if(i.type!==`ordgroup`)throw new N(`Invalid environment name`,i);var a=Ms(i,`Environment name should contain only text characters and spaces`,!0);if(r===`\\begin`){if(!Object.prototype.hasOwnProperty.call(Kc,a))throw new N(`No such environment: `+a,i);var o=Kc[a],s=n.parseArguments(`\\begin{`+a+`}`,o),c=s.args,l=s.optArgs,u={mode:n.mode,envName:a,parser:n},d=o.handler(u,c,l);n.expect(`\\end`,!1);var f=n.nextToken,p=X(n.parseFunction(),`environment`);if(p.name!==a)throw new N(`Mismatch: \\begin{`+a+`} matched by \\end{`+p.name+`}`,f);return d}return{type:`environment`,mode:n.mode,name:a,nameGroup:i}}});var qc=(e,t)=>{var n=e.font,r=t.withFont(n);return J(e.body,r)},Jc=(e,t)=>{var n=e.font,r=t.withFont(n);return ls(e.body,r)},Yc={"\\Bbb":`\\mathbb`,"\\bold":`\\mathbf`,"\\frak":`\\mathfrak`};q({type:`font`,names:[`\\mathrm`,`\\mathit`,`\\mathbf`,`\\mathnormal`,`\\mathsfit`,`\\mathbb`,`\\mathcal`,`\\mathfrak`,`\\mathscr`,`\\mathsf`,`\\mathtt`,`\\Bbb`,`\\bold`,`\\frak`],numArgs:1,allowedInArgument:!0,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=Lo(t[0]),a=r in Yc?Yc[r]:r;return{type:`font`,mode:n.mode,font:a.slice(1),body:i}},htmlBuilder:qc,mathmlBuilder:Jc}),q({type:`mclass`,names:[`\\boldsymbol`,`\\bm`],numArgs:1,handler:(e,t)=>{var n=e.parser,r=t[0];return{type:`mclass`,mode:n.mode,mclass:Bs(r),body:[{type:`font`,mode:n.mode,font:`boldsymbol`,body:r}],isCharacterBox:ii(r)}}}),q({type:`font`,names:[`\\rm`,`\\sf`,`\\tt`,`\\bf`,`\\it`,`\\cal`],numArgs:0,allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=e.breakOnTokenText,a=n.mode,o=n.parseExpression(!0,i);return{type:`font`,mode:a,font:`math`+r.slice(1),body:{type:`ordgroup`,mode:n.mode,body:o}}}});var Xc=(e,t)=>{var n=t.style,r=n.fracNum(),i=n.fracDen(),a=t.havingStyle(r),o=J(e.numer,a,t);if(e.continued){var s=8.5/t.fontMetrics().ptPerEm,c=3.5/t.fontMetrics().ptPerEm;o.height=o.height<s?s:o.height,o.depth=o.depth<c?c:o.depth}a=t.havingStyle(i);var l=J(e.denom,a,t),u,d,f;e.hasBarLine?(e.barSize?(d=Yi(e.barSize,t),u=_o(`frac-line`,t,d)):u=_o(`frac-line`,t),d=u.height,f=u.height):(u=null,d=0,f=t.fontMetrics().defaultRuleThickness);var p,m,h;n.size===P.DISPLAY.size?(p=t.fontMetrics().num1,m=d>0?3*f:7*f,h=t.fontMetrics().denom1):(d>0?(p=t.fontMetrics().num2,m=f):(p=t.fontMetrics().num3,m=3*f),h=t.fontMetrics().denom2);var g;if(u){var _=t.fontMetrics().axisHeight;p-o.depth-(_+.5*d)<m&&(p+=m-(p-o.depth-(_+.5*d))),_-.5*d-(l.height-h)<m&&(h+=m-(_-.5*d-(l.height-h)));var v=-(_-.5*d);g=So({positionType:`individualShift`,children:[{type:`elem`,elem:l,shift:h},{type:`elem`,elem:u,shift:v},{type:`elem`,elem:o,shift:-p}]})}else{var y=p-o.depth-(l.height-h);y<m&&(p+=.5*(m-y),h+=.5*(m-y)),g=So({positionType:`individualShift`,children:[{type:`elem`,elem:l,shift:h},{type:`elem`,elem:o,shift:-p}]})}a=t.havingStyle(n),g.height*=a.sizeMultiplier/t.sizeMultiplier,g.depth*=a.sizeMultiplier/t.sizeMultiplier;var b=n.size===P.DISPLAY.size?t.fontMetrics().delim1:n.size===P.SCRIPTSCRIPT.size?t.havingStyle(P.SCRIPT).fontMetrics().delim2:t.fontMetrics().delim2,ee=e.leftDelim==null?Jo(t,[`mopen`]):wc(e.leftDelim,b,!0,t.havingStyle(n),e.mode,[`mopen`]),x=e.continued?K([]):e.rightDelim==null?Jo(t,[`mclose`]):wc(e.rightDelim,b,!0,t.havingStyle(n),e.mode,[`mclose`]);return K([`mord`].concat(a.sizingClasses(t)),[ee,K([`mfrac`],[g]),x],t)},Zc=(e,t)=>{var n=new Y(`mfrac`,[ls(e.numer,t),ls(e.denom,t)]);if(!e.hasBarLine)n.setAttribute(`linethickness`,`0px`);else if(e.barSize){var r=Yi(e.barSize,t);n.setAttribute(`linethickness`,F(r))}if(e.leftDelim!=null||e.rightDelim!=null){var i=[];if(e.leftDelim!=null){var a=new Y(`mo`,[new Qo(e.leftDelim.replace(`\\`,``))]);a.setAttribute(`fence`,`true`),i.push(a)}if(i.push(n),e.rightDelim!=null){var o=new Y(`mo`,[new Qo(e.rightDelim.replace(`\\`,``))]);o.setAttribute(`fence`,`true`),i.push(o)}return rs(i)}return n},Qc=(e,t)=>t?{type:`styling`,mode:e.mode,style:t,body:[e]}:e;q({type:`genfrac`,names:[`\\cfrac`,`\\dfrac`,`\\frac`,`\\tfrac`,`\\dbinom`,`\\binom`,`\\tbinom`,`\\\\atopfrac`,`\\\\bracefrac`,`\\\\brackfrac`],numArgs:2,allowedInArgument:!0,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=t[0],a=t[1],o,s=null,c=null;switch(r){case`\\cfrac`:case`\\dfrac`:case`\\frac`:case`\\tfrac`:o=!0;break;case`\\\\atopfrac`:o=!1;break;case`\\dbinom`:case`\\binom`:case`\\tbinom`:o=!1,s=`(`,c=`)`;break;case`\\\\bracefrac`:o=!1,s=`\\{`,c=`\\}`;break;case`\\\\brackfrac`:o=!1,s=`[`,c=`]`;break;default:throw Error(`Unrecognized genfrac command`)}var l=r===`\\cfrac`,u=null;return l||r.startsWith(`\\d`)?u=`display`:r.startsWith(`\\t`)&&(u=`text`),Qc({type:`genfrac`,mode:n.mode,numer:i,denom:a,continued:l,hasBarLine:o,leftDelim:s,rightDelim:c,barSize:null},u)},htmlBuilder:Xc,mathmlBuilder:Zc}),q({type:`infix`,names:[`\\over`,`\\choose`,`\\atop`,`\\brace`,`\\brack`],numArgs:0,infix:!0,handler(e){var t=e.parser,n=e.funcName,r=e.token,i;switch(n){case`\\over`:i=`\\frac`;break;case`\\choose`:i=`\\binom`;break;case`\\atop`:i=`\\\\atopfrac`;break;case`\\brace`:i=`\\\\bracefrac`;break;case`\\brack`:i=`\\\\brackfrac`;break;default:throw Error(`Unrecognized infix genfrac command`)}return{type:`infix`,mode:t.mode,replaceWith:i,token:r}}});var $c=[`display`,`text`,`script`,`scriptscript`],el=function(e){var t=null;return e.length>0&&(t=e,t=t===`.`?null:t),t};q({type:`genfrac`,names:[`\\genfrac`],numArgs:6,allowedInArgument:!0,argTypes:[`math`,`math`,`size`,`text`,`math`,`math`],handler(e,t){var n=e.parser,r=t[4],i=t[5],a=Lo(t[0]),o=a.type===`atom`&&a.family===`open`?el(a.text):null,s=Lo(t[1]),c=s.type===`atom`&&s.family===`close`?el(s.text):null,l=X(t[2],`size`),u,d=null;l.isBlank?u=!0:(d=l.value,u=d.number>0);var f=null,p=t[3];if(p.type===`ordgroup`){if(p.body.length>0){var m=X(p.body[0],`textord`);f=$c[Number(m.text)]}}else p=X(p,`textord`),f=$c[Number(p.text)];return Qc({type:`genfrac`,mode:n.mode,numer:r,denom:i,continued:!1,hasBarLine:u,barSize:d,leftDelim:o,rightDelim:c},f)}}),q({type:`infix`,names:[`\\above`],numArgs:1,argTypes:[`size`],infix:!0,handler(e,t){var n=e.parser;e.funcName;var r=e.token;return{type:`infix`,mode:n.mode,replaceWith:`\\\\abovefrac`,size:X(t[0],`size`).value,token:r}}}),q({type:`genfrac`,names:[`\\\\abovefrac`],numArgs:3,argTypes:[`math`,`size`,`math`],handler:(e,t)=>{var n=e.parser;e.funcName;var r=t[0],i=X(t[1],`infix`).size;if(!i)throw Error(`\\\\abovefrac expected size, but got `+String(i));var a=t[2],o=i.number>0;return{type:`genfrac`,mode:n.mode,numer:r,denom:a,continued:!1,hasBarLine:o,barSize:i,leftDelim:null,rightDelim:null}}});var tl=(e,t)=>{var n=t.style,r,i;e.type===`supsub`?(r=e.sup?J(e.sup,t.havingStyle(n.sup()),t):J(e.sub,t.havingStyle(n.sub()),t),i=X(e.base,`horizBrace`)):i=X(e,`horizBrace`);var a=J(i.base,t.havingBaseStyle(P.DISPLAY)),o=Cs(i,t),s=i.isOver?So({positionType:`firstBaseline`,children:[{type:`elem`,elem:a},{type:`kern`,size:.1},{type:`elem`,elem:o,wrapperClasses:[`svg-align`]}]}):So({positionType:`bottom`,positionData:a.depth+.1+o.height,children:[{type:`elem`,elem:o,wrapperClasses:[`svg-align`]},{type:`kern`,size:.1},{type:`elem`,elem:a}]});if(r){var c=K([`minner`,i.isOver?`mover`:`munder`],[s],t);s=i.isOver?So({positionType:`firstBaseline`,children:[{type:`elem`,elem:c},{type:`kern`,size:.2},{type:`elem`,elem:r}]}):So({positionType:`bottom`,positionData:c.depth+.2+r.height+r.depth,children:[{type:`elem`,elem:r},{type:`kern`,size:.2},{type:`elem`,elem:c}]})}return K([`minner`,i.isOver?`mover`:`munder`],[s],t)};q({type:`horizBrace`,names:[`\\overbrace`,`\\underbrace`,`\\overbracket`,`\\underbracket`],numArgs:1,handler(e,t){var n=e.parser,r=e.funcName;return{type:`horizBrace`,mode:n.mode,label:r,isOver:r.includes(`\\over`),base:t[0]}},htmlBuilder:tl,mathmlBuilder:(e,t)=>{var n=bs(e.label);return new Y(e.isOver?`mover`:`munder`,[ls(e.base,t),n])}}),q({type:`href`,names:[`\\href`],numArgs:2,argTypes:[`url`,`original`],allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=t[1],i=X(t[0],`url`).url;return n.settings.isTrusted({command:`\\href`,url:i})?{type:`href`,mode:n.mode,href:i,body:Ro(r)}:n.formatUnsupportedCmd(`\\href`)},htmlBuilder:(e,t)=>{var n=Uo(e.body,t,!1);return vo(e.href,[],n,t)},mathmlBuilder:(e,t)=>{var n=cs(e.body,t);return n instanceof Y||(n=new Y(`mrow`,[n])),n.setAttribute(`href`,e.href),n}}),q({type:`href`,names:[`\\url`],numArgs:1,argTypes:[`url`],allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=X(t[0],`url`).url;if(!n.settings.isTrusted({command:`\\url`,url:r}))return n.formatUnsupportedCmd(`\\url`);for(var i=[],a=0;a<r.length;a++){var o=r[a];o===`~`&&(o=`\\textasciitilde`),i.push({type:`textord`,mode:`text`,text:o})}var s={type:`text`,mode:n.mode,font:`\\texttt`,body:i};return{type:`href`,mode:n.mode,href:r,body:Ro(s)}}}),q({type:`hbox`,names:[`\\hbox`],numArgs:1,argTypes:[`text`],allowedInText:!0,primitive:!0,handler(e,t){return{type:`hbox`,mode:e.parser.mode,body:Ro(t[0])}},htmlBuilder(e,t){return yo(Uo(e.body,t.withFont(``),!1))},mathmlBuilder(e,t){return new Y(`mrow`,ss(e.body,t.withFont(``)))}}),q({type:`html`,names:[`\\htmlClass`,`\\htmlId`,`\\htmlStyle`,`\\htmlData`],numArgs:2,argTypes:[`raw`,`original`],allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=e.funcName;e.token;var i=X(t[0],`raw`).string,a=t[1];n.settings.strict&&oo({strict:n.settings.strict,errorCode:`htmlExtension`,errorMsg:`HTML extension is disabled on strict mode`,report:!0});var o,s={};switch(r){case`\\htmlClass`:s.class=i,o={command:`\\htmlClass`,class:i};break;case`\\htmlId`:s.id=i,o={command:`\\htmlId`,id:i};break;case`\\htmlStyle`:s.style=i,o={command:`\\htmlStyle`,style:i};break;case`\\htmlData`:for(var c=`{,}`,l=[],u=``,d=0;d<i.length;d++)i.startsWith(c,d)?(u+=`,`,d+=c.length-1):i[d]===`,`?(l.push(u),u=``):u+=i[d];l.push(u);for(var f=0;f<l.length;f++){var p=l[f],m=p.indexOf(`=`);if(m<0)throw new N(`\\htmlData key/value '`+p+`' missing equals sign`);var h=p.slice(0,m),g=p.slice(m+1);s[`data-`+h.trim()]=g}o={command:`\\htmlData`,attributes:s};break;default:throw Error(`Unrecognized html command`)}return n.settings.isTrusted(o)?{type:`html`,mode:n.mode,attributes:s,body:Ro(a)}:n.formatUnsupportedCmd(r)},htmlBuilder:(e,t)=>{var n=Uo(e.body,t,!1),r=[`enclosing`];e.attributes.class&&r.push(...e.attributes.class.trim().split(/\s+/));var i=K(r,n,t);for(var a of Object.entries(e.attributes)){var o=a[0],s=a[1];o!==`class`&&i.setAttribute(o,s)}return i},mathmlBuilder:(e,t)=>cs(e.body,t)}),q({type:`htmlmathml`,names:[`\\html@mathml`],numArgs:2,allowedInArgument:!0,allowedInText:!0,handler:(e,t)=>({type:`htmlmathml`,mode:e.parser.mode,html:Ro(t[0]),mathml:Ro(t[1])}),htmlBuilder:(e,t)=>yo(Uo(e.html,t,!1)),mathmlBuilder:(e,t)=>cs(e.mathml,t)});var nl=function(e){if(/^[-+]? *(\d+(\.\d*)?|\.\d+)$/.test(e))return{number:+e,unit:`bp`};var t=/([-+]?) *(\d+(?:\.\d*)?|\.\d+) *([a-z]{2})/.exec(e);if(!t)throw new N(`Invalid size: '`+e+`' in \\includegraphics`);var n={number:+(t[1]+t[2]),unit:t[3]};if(!Ji(n))throw new N(`Invalid unit: '`+n.unit+`' in \\includegraphics.`);return n};q({type:`includegraphics`,names:[`\\includegraphics`],numArgs:1,numOptionalArgs:1,argTypes:[`raw`,`url`],allowedInText:!1,handler:(e,t,n)=>{var r=e.parser,i={number:0,unit:`em`},a={number:.9,unit:`em`},o={number:0,unit:`em`},s=``;if(n[0])for(var c=X(n[0],`raw`).string.split(`,`),l=0;l<c.length;l++){var u=c[l].split(`=`);if(u.length===2){var d=u[1].trim();switch(u[0].trim()){case`alt`:s=d;break;case`width`:i=nl(d);break;case`height`:a=nl(d);break;case`totalheight`:o=nl(d);break;default:throw new N(`Invalid key: '`+u[0]+`' in \\includegraphics.`)}}}var f=X(t[0],`url`).url;return s===``&&(s=f,s=s.replace(/^.*[\\/]/,``),s=s.substring(0,s.lastIndexOf(`.`))),r.settings.isTrusted({command:`\\includegraphics`,url:f})?{type:`includegraphics`,mode:r.mode,alt:s,width:i,height:a,totalheight:o,src:f}:r.formatUnsupportedCmd(`\\includegraphics`)},htmlBuilder:(e,t)=>{var n=Yi(e.height,t),r=0;e.totalheight.number>0&&(r=Yi(e.totalheight,t)-n);var i=0;e.width.number>0&&(i=Yi(e.width,t));var a={height:F(n+r)};i>0&&(a.width=F(i)),r>0&&(a.verticalAlign=F(-r));var o=new ia(e.src,e.alt,a);return o.height=n,o.depth=r,o},mathmlBuilder:(e,t)=>{var n=new Y(`mglyph`,[]);n.setAttribute(`alt`,e.alt);var r=Yi(e.height,t),i=0;if(e.totalheight.number>0&&(i=Yi(e.totalheight,t)-r,n.setAttribute(`valign`,F(-i))),n.setAttribute(`height`,F(r+i)),e.width.number>0){var a=Yi(e.width,t);n.setAttribute(`width`,F(a))}return n.setAttribute(`src`,e.src),n}}),q({type:`kern`,names:[`\\kern`,`\\mkern`,`\\hskip`,`\\mskip`],numArgs:1,argTypes:[`size`],primitive:!0,allowedInText:!0,handler(e,t){var n=e.parser,r=e.funcName,i=X(t[0],`size`);if(n.settings.strict){var a=r[1]===`m`,o=i.value.unit===`mu`;a?(o||oo({strict:n.settings.strict,errorCode:`mathVsTextUnits`,errorMsg:`LaTeX's `+r+` supports only mu units, `+(`not `+i.value.unit+` units`),report:!0}),n.mode!==`math`&&oo({strict:n.settings.strict,errorCode:`mathVsTextUnits`,errorMsg:`LaTeX's `+r+` works only in math mode`,report:!0})):o&&oo({strict:n.settings.strict,errorCode:`mathVsTextUnits`,errorMsg:`LaTeX's `+r+` doesn't support mu units`,report:!0})}return{type:`kern`,mode:n.mode,dimension:i.value}},htmlBuilder(e,t){return Co(e.dimension,t)},mathmlBuilder(e,t){return new $o(Yi(e.dimension,t))}}),q({type:`lap`,names:[`\\mathllap`,`\\mathrlap`,`\\mathclap`],numArgs:1,allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=t[0];return{type:`lap`,mode:n.mode,alignment:r.slice(5),body:i}},htmlBuilder:(e,t)=>{var n;e.alignment===`clap`?(n=K([],[J(e.body,t)]),n=K([`katex-inner`],[n],t)):n=K([`katex-inner`],[J(e.body,t)]);var r=K([`katex-fix`],[]),i=K([e.alignment],[n,r],t),a=K([`katex-strut`]);return a.style.height=F(i.height+i.depth),i.depth&&(a.style.verticalAlign=F(-i.depth)),i.children.unshift(a),i=K([`katex-thinbox`],[i],t),K([`mord`,`katex-vbox`],[i],t)},mathmlBuilder:(e,t)=>{var n=new Y(`mpadded`,[ls(e.body,t)]);if(e.alignment!==`rlap`){var r=e.alignment===`llap`?`-1`:`-0.5`;n.setAttribute(`lspace`,r+`width`)}return n.setAttribute(`width`,`0px`),n}}),q({type:`styling`,names:[`\\(`,`$`],numArgs:0,allowedInText:!0,allowedInMath:!1,handler(e,t){var n=e.funcName,r=e.parser,i=r.mode;r.switchMode(`math`);var a=n===`\\(`?`\\)`:`$`,o=r.parseExpression(!1,a);return r.expect(a),r.switchMode(i),{type:`styling`,mode:r.mode,style:`text`,resetFont:!0,body:o}}}),q({type:`text`,names:[`\\)`,`\\]`],numArgs:0,allowedInText:!0,allowedInMath:!1,handler(e,t){throw new N(`Mismatched `+e.funcName)}});var rl=(e,t)=>{switch(t.style.size){case P.DISPLAY.size:return e.display;case P.TEXT.size:return e.text;case P.SCRIPT.size:return e.script;case P.SCRIPTSCRIPT.size:return e.scriptscript;default:return e.text}};q({type:`mathchoice`,names:[`\\mathchoice`],numArgs:4,primitive:!0,handler:(e,t)=>({type:`mathchoice`,mode:e.parser.mode,display:Ro(t[0]),text:Ro(t[1]),script:Ro(t[2]),scriptscript:Ro(t[3])}),htmlBuilder:(e,t)=>yo(Uo(rl(e,t),t,!1)),mathmlBuilder:(e,t)=>cs(rl(e,t),t)});var il=(e,t,n,r,i,a,o)=>{e=K([],[e]);var s=n&&ii(n),c,l;if(t){var u=J(t,r.havingStyle(i.sup()),r);l={elem:u,kern:Math.max(r.fontMetrics().bigOpSpacing1,r.fontMetrics().bigOpSpacing3-u.depth)}}if(n){var d=J(n,r.havingStyle(i.sub()),r);c={elem:d,kern:Math.max(r.fontMetrics().bigOpSpacing2,r.fontMetrics().bigOpSpacing4-d.height)}}var f;if(l&&c)f=So({positionType:`bottom`,positionData:r.fontMetrics().bigOpSpacing5+c.elem.height+c.elem.depth+c.kern+e.depth+o,children:[{type:`kern`,size:r.fontMetrics().bigOpSpacing5},{type:`elem`,elem:c.elem,marginLeft:F(-a)},{type:`kern`,size:c.kern},{type:`elem`,elem:e},{type:`kern`,size:l.kern},{type:`elem`,elem:l.elem,marginLeft:F(a)},{type:`kern`,size:r.fontMetrics().bigOpSpacing5}]});else if(c)f=So({positionType:`top`,positionData:e.height-o,children:[{type:`kern`,size:r.fontMetrics().bigOpSpacing5},{type:`elem`,elem:c.elem,marginLeft:F(-a)},{type:`kern`,size:c.kern},{type:`elem`,elem:e}]});else if(l)f=So({positionType:`bottom`,positionData:e.depth+o,children:[{type:`elem`,elem:e},{type:`kern`,size:l.kern},{type:`elem`,elem:l.elem,marginLeft:F(a)},{type:`kern`,size:r.fontMetrics().bigOpSpacing5}]});else return e;var p=[f];if(c&&a!==0&&!s){var m=K([`mspace`],[],r);m.style.marginRight=F(a),p.unshift(m)}return K([`mop`,`op-limits`],p,r)},al=new Set([`\\smallint`]),ol=(e,t)=>{var n,r,i=!1,a;e.type===`supsub`?(n=e.sup,r=e.sub,a=X(e.base,`op`),i=!0):a=X(e,`op`);var o=t.style,s=!1;o.size===P.DISPLAY.size&&a.symbol&&!al.has(a.name)&&(s=!0);var c,l;if(a.symbol){var u=s?`Size2-Regular`:`Size1-Regular`,d=``;if((a.name===`\\oiint`||a.name===`\\oiiint`)&&(d=a.name.slice(1),a.name=d===`oiint`?`\\iint`:`\\iiint`),c=co(a.name,u,`math`,t,[`mop`,`op-symbol`,s?`large-op`:`small-op`]),l=c.italic,d.length>0){var f=Do(d+`Size`+(s?`2`:`1`),t);c=So({positionType:`individualShift`,children:[{type:`elem`,elem:c,shift:0},{type:`elem`,elem:f,shift:s?.08:0}]}),a.name=`\\`+d,c.classes.unshift(`mop`),c.italic=l}}else if(a.body){var p=Uo(a.body,t,!0);p.length===1&&p[0]instanceof oa?(c=p[0],c.classes[0]=`mop`):c=K([`mop`],p,t)}else{for(var m=[],h=1;h<a.name.length;h++)m.push(lo(a.name[h],a.mode,t));c=K([`mop`],m,t)}var g=0,_=0;return(c instanceof oa||a.name===`\\oiint`||a.name===`\\oiiint`)&&!a.suppressBaseShift&&(g=(c.height-c.depth)/2-t.fontMetrics().axisHeight,_=c.italic??0),i?il(c,n,r,t,o,_,g):(g&&(c.style.position=`relative`,c.style.top=F(g)),c)},sl=(e,t)=>{var n;if(e.symbol)n=new Y(`mo`,[ns(e.name,e.mode)]),al.has(e.name)&&n.setAttribute(`largeop`,`false`);else if(e.body)n=new Y(`mo`,ss(e.body,t));else{n=new Y(`mi`,[new Qo(e.name.slice(1))]);var r=new Y(`mo`,[ns(`⁡`,`text`)]);n=e.parentIsSupSub?new Y(`mrow`,[n,r]):Zo([n,r])}return n},cl={"∏":`\\prod`,"∐":`\\coprod`,"∑":`\\sum`,"⋀":`\\bigwedge`,"⋁":`\\bigvee`,"⋂":`\\bigcap`,"⋃":`\\bigcup`,"⨀":`\\bigodot`,"⨁":`\\bigoplus`,"⨂":`\\bigotimes`,"⨄":`\\biguplus`,"⨆":`\\bigsqcup`};q({type:`op`,names:`\\coprod.\\bigvee.\\bigwedge.\\biguplus.\\bigcap.\\bigcup.\\intop.\\prod.\\sum.\\bigotimes.\\bigoplus.\\bigodot.\\bigsqcup.\\smallint.∏.∐.∑.⋀.⋁.⋂.⋃.⨀.⨁.⨂.⨄.⨆`.split(`.`),numArgs:0,handler:(e,t)=>{var n=e.parser,r=e.funcName;return r.length===1&&(r=cl[r]),{type:`op`,mode:n.mode,limits:!0,parentIsSupSub:!1,symbol:!0,name:r}},htmlBuilder:ol,mathmlBuilder:sl}),q({type:`op`,names:[`\\mathop`],numArgs:1,primitive:!0,handler:(e,t)=>{var n=e.parser,r=t[0];return{type:`op`,mode:n.mode,limits:!1,parentIsSupSub:!1,symbol:!1,body:Ro(r)}}});var ll={"∫":`\\int`,"∬":`\\iint`,"∭":`\\iiint`,"∮":`\\oint`,"∯":`\\oiint`,"∰":`\\oiiint`};q({type:`op`,names:`\\arcsin.\\arccos.\\arctan.\\arctg.\\arcctg.\\arg.\\ch.\\cos.\\cosec.\\cosh.\\cot.\\cotg.\\coth.\\csc.\\ctg.\\cth.\\deg.\\dim.\\exp.\\hom.\\ker.\\lg.\\ln.\\log.\\sec.\\sin.\\sinh.\\sh.\\tan.\\tanh.\\tg.\\th`.split(`.`),numArgs:0,handler(e){var t=e.parser,n=e.funcName;return{type:`op`,mode:t.mode,limits:!1,parentIsSupSub:!1,symbol:!1,name:n}}}),q({type:`op`,names:[`\\det`,`\\gcd`,`\\inf`,`\\lim`,`\\max`,`\\min`,`\\Pr`,`\\sup`],numArgs:0,handler(e){var t=e.parser,n=e.funcName;return{type:`op`,mode:t.mode,limits:!0,parentIsSupSub:!1,symbol:!1,name:n}}}),q({type:`op`,names:[`\\int`,`\\iint`,`\\iiint`,`\\oint`,`\\oiint`,`\\oiiint`,`∫`,`∬`,`∭`,`∮`,`∯`,`∰`],numArgs:0,allowedInArgument:!0,handler(e){var t=e.parser,n=e.funcName;return n.length===1&&(n=ll[n]),{type:`op`,mode:t.mode,limits:!1,parentIsSupSub:!1,symbol:!0,name:n}}});var ul=(e,t)=>{var n,r,i=!1,a;e.type===`supsub`?(n=e.sup,r=e.sub,a=X(e.base,`operatorname`),i=!0):a=X(e,`operatorname`);var o;if(a.body.length>0){for(var s=Uo(a.body.map(e=>{var t=`text`in e?e.text:void 0;return typeof t==`string`?{type:`textord`,mode:e.mode,text:t}:e}),t.withFont(`mathrm`),!0),c=0;c<s.length;c++){var l=s[c];l instanceof oa&&(l.text=l.text.replace(/\u2212/,`-`).replace(/\u2217/,`*`))}o=K([`mop`],s,t)}else o=K([`mop`],[],t);return i?il(o,n,r,t,t.style,0,0):o};q({type:`operatorname`,names:[`\\operatorname@`,`\\operatornamewithlimits`],numArgs:1,handler:(e,t)=>{var n=e.parser,r=e.funcName,i=t[0];return{type:`operatorname`,mode:n.mode,body:Ro(i),alwaysHandleSupSub:r===`\\operatornamewithlimits`,limits:!1,parentIsSupSub:!1}},htmlBuilder:ul,mathmlBuilder:(e,t)=>{for(var n=ss(e.body,t.withFont(`mathrm`)),r=!0,i=0;i<n.length;i++){var a=n[i];if(!(a instanceof $o)){if(a instanceof Y)switch(a.type){case`mi`:case`mn`:case`mspace`:case`mtext`:break;case`mo`:var o=a.children[0];a.children.length===1&&o instanceof Qo?o.text=o.text.replace(/\u2212/,`-`).replace(/\u2217/,`*`):r=!1;break;default:r=!1}else r=!1}}r&&(n=[new Qo(n.map(e=>e.toText()).join(``))]);var s=new Y(`mi`,n);s.setAttribute(`mathvariant`,`normal`);var c=new Y(`mo`,[ns(`⁡`,`text`)]);return e.parentIsSupSub?new Y(`mrow`,[s,c]):Zo([s,c])}}),Z(`\\operatorname`,`\\@ifstar\\operatornamewithlimits\\operatorname@`),Io({type:`ordgroup`,htmlBuilder(e,t){return e.semisimple?yo(Uo(e.body,t,!1)):K([`mord`],Uo(e.body,t,!0),t)},mathmlBuilder(e,t){return cs(e.body,t,!0)}}),q({type:`overline`,names:[`\\overline`],numArgs:1,handler(e,t){var n=e.parser,r=t[0];return{type:`overline`,mode:n.mode,body:r}},htmlBuilder(e,t){var n=J(e.body,t.havingCrampedStyle()),r=_o(`overline-line`,t),i=t.fontMetrics().defaultRuleThickness;return K([`mord`,`katex-overline`],[So({positionType:`firstBaseline`,children:[{type:`elem`,elem:n},{type:`kern`,size:3*i},{type:`elem`,elem:r},{type:`kern`,size:i}]})],t)},mathmlBuilder(e,t){var n=new Y(`mo`,[new Qo(`‾`)]);n.setAttribute(`stretchy`,`true`);var r=new Y(`mover`,[ls(e.body,t),n]);return r.setAttribute(`accent`,`true`),r}}),q({type:`phantom`,names:[`\\phantom`],numArgs:1,allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=t[0];return{type:`phantom`,mode:n.mode,body:Ro(r)}},htmlBuilder:(e,t)=>yo(Uo(e.body,t.withPhantom(),!1)),mathmlBuilder:(e,t)=>new Y(`mphantom`,ss(e.body,t))}),Z(`\\hphantom`,`\\smash{\\phantom{#1}}`),q({type:`vphantom`,names:[`\\vphantom`],numArgs:1,allowedInText:!0,handler:(e,t)=>{var n=e.parser,r=t[0];return{type:`vphantom`,mode:n.mode,body:r}},htmlBuilder:(e,t)=>K([`mord`,`rlap`],[K([`katex-inner`],[J(e.body,t.withPhantom())]),K([`katex-fix`],[])],t),mathmlBuilder:(e,t)=>{var n=new Y(`mpadded`,[new Y(`mphantom`,ss(Ro(e.body),t))]);return n.setAttribute(`width`,`0px`),n}}),q({type:`raisebox`,names:[`\\raisebox`],numArgs:2,argTypes:[`size`,`hbox`],allowedInText:!0,handler(e,t){var n=e.parser,r=X(t[0],`size`).value,i=t[1];return{type:`raisebox`,mode:n.mode,dy:r,body:i}},htmlBuilder(e,t){var n=J(e.body,t);return So({positionType:`shift`,positionData:-Yi(e.dy,t),children:[{type:`elem`,elem:n}]})},mathmlBuilder(e,t){var n=new Y(`mpadded`,[ls(e.body,t)]),r=e.dy.number+e.dy.unit;return n.setAttribute(`voffset`,r),n}});var dl=(e,t)=>({type:`reflectbox`,mode:e.parser.mode,body:t[0]});q({type:`reflectbox`,names:[`\\reflectbox`],numArgs:1,argTypes:[`hbox`],allowedInText:!0,handler:dl,htmlBuilder(e,t){return K([`mord`,`reflectbox`],[J(e.body,t)],t)},mathmlBuilder(e,t){return ls(e.body,t)}}),q({type:`reflectbox`,names:[`\\mathreflectbox`],numArgs:1,argTypes:[`math`],handler:dl}),q({type:`internal`,names:[`\\relax`],numArgs:0,allowedInText:!0,allowedInArgument:!0,handler(e){return{type:`internal`,mode:e.parser.mode}}}),q({type:`rule`,names:[`\\rule`],numArgs:2,numOptionalArgs:1,allowedInText:!0,allowedInMath:!0,argTypes:[`size`,`size`,`size`],handler(e,t,n){var r=e.parser,i=n[0],a=X(t[0],`size`),o=X(t[1],`size`);return{type:`rule`,mode:r.mode,shift:i&&X(i,`size`).value,width:a.value,height:o.value}},htmlBuilder(e,t){var n=K([`mord`,`katex-rule`],[],t),r=Yi(e.width,t),i=Yi(e.height,t),a=e.shift?Yi(e.shift,t):0;return n.style.borderRightWidth=F(r),n.style.borderTopWidth=F(i),n.style.bottom=F(a),n.width=r,n.height=i+a,n.depth=-a,n.maxFontSize=i*1.125*t.sizeMultiplier,n},mathmlBuilder(e,t){var n=Yi(e.width,t),r=Yi(e.height,t),i=e.shift?Yi(e.shift,t):0,a=t.color&&t.getColor()||`black`,o=new Y(`mspace`);o.setAttribute(`mathbackground`,a),o.setAttribute(`width`,F(n)),o.setAttribute(`height`,F(r));var s=new Y(`mpadded`,[o]);return i>=0?s.setAttribute(`height`,F(i)):(s.setAttribute(`height`,F(i)),s.setAttribute(`depth`,F(-i))),s.setAttribute(`voffset`,F(i)),s}});function fl(e,t,n){for(var r=Uo(e,t,!1),i=t.sizeMultiplier/n.sizeMultiplier,a=0;a<r.length;a++){var o=r[a].classes.indexOf(`katex-sizing`);o<0?Array.prototype.push.apply(r[a].classes,t.sizingClasses(n)):r[a].classes[o+1]===`reset-size`+t.size&&(r[a].classes[o+1]=`reset-size`+n.size),r[a].height*=i,r[a].depth*=i}return yo(r)}var pl=[`\\tiny`,`\\sixptsize`,`\\scriptsize`,`\\footnotesize`,`\\small`,`\\normalsize`,`\\large`,`\\Large`,`\\LARGE`,`\\huge`,`\\Huge`];q({type:`sizing`,names:pl,numArgs:0,allowedInText:!0,handler:(e,t)=>{var n=e.breakOnTokenText,r=e.funcName,i=e.parser,a=i.parseExpression(!1,n);return{type:`sizing`,mode:i.mode,size:pl.indexOf(r)+1,body:a}},htmlBuilder:(e,t)=>{var n=t.havingSize(e.size);return fl(e.body,n,t)},mathmlBuilder:(e,t)=>{var n=t.havingSize(e.size),r=new Y(`mstyle`,ss(e.body,n));return r.setAttribute(`mathsize`,F(n.sizeMultiplier)),r}}),q({type:`smash`,names:[`\\smash`],numArgs:1,numOptionalArgs:1,allowedInText:!0,handler:(e,t,n)=>{var r=e.parser,i=!1,a=!1,o=n[0]&&X(n[0],`ordgroup`);if(o)for(var s,c=0;c<o.body.length;++c){var l=o.body[c];if(s=As(l).text,s===`t`)i=!0;else if(s===`b`)a=!0;else{i=!1,a=!1;break}}else i=!0,a=!0;var u=t[0];return{type:`smash`,mode:r.mode,body:u,smashHeight:i,smashDepth:a}},htmlBuilder:(e,t)=>{var n=K([],[J(e.body,t)]);if(!e.smashHeight&&!e.smashDepth)return n;if(e.smashHeight&&(n.height=0),e.smashDepth&&(n.depth=0),e.smashHeight&&e.smashDepth)return K([`mord`,`katex-smash`],[n],t);if(n.children)for(var r=0;r<n.children.length;r++)e.smashHeight&&(n.children[r].height=0),e.smashDepth&&(n.children[r].depth=0);return K([`mord`],[So({positionType:`firstBaseline`,children:[{type:`elem`,elem:n}]})],t)},mathmlBuilder:(e,t)=>{var n=new Y(`mpadded`,[ls(e.body,t)]);return e.smashHeight&&n.setAttribute(`height`,`0px`),e.smashDepth&&n.setAttribute(`depth`,`0px`),n}}),q({type:`sqrt`,names:[`\\sqrt`],numArgs:1,numOptionalArgs:1,handler(e,t,n){var r=e.parser,i=n[0],a=t[0];return{type:`sqrt`,mode:r.mode,body:a,index:i}},htmlBuilder(e,t){var n=J(e.body,t.havingCrampedStyle());n.height===0&&(n.height=t.fontMetrics().xHeight),n=bo(n,t);var r=t.fontMetrics().defaultRuleThickness,i=r;t.style.id<P.TEXT.id&&(i=t.fontMetrics().xHeight);var a=r+i/4,o=pc(n.height+n.depth+a+r,t),s=o.span,c=o.ruleWidth,l=o.advanceWidth,u=s.height-c;u>n.height+n.depth+a&&(a=(a+u-n.height-n.depth)/2);var d=s.height-n.height-a-c;n.style.paddingLeft=F(l);var f=So({positionType:`firstBaseline`,children:[{type:`elem`,elem:n,wrapperClasses:[`svg-align`]},{type:`kern`,size:-(n.height+d)},{type:`elem`,elem:s},{type:`kern`,size:c}]});if(e.index){var p=t.havingStyle(P.SCRIPTSCRIPT),m=J(e.index,p,t);return K([`mord`,`sqrt`],[K([`katex-root`],[So({positionType:`shift`,positionData:-(.6*(f.height-f.depth)),children:[{type:`elem`,elem:m}]})]),f],t)}return K([`mord`,`sqrt`],[f],t)},mathmlBuilder(e,t){var n=e.body,r=e.index;return r?new Y(`mroot`,[ls(n,t),ls(r,t)]):new Y(`msqrt`,[ls(n,t)])}});var ml={display:P.DISPLAY,text:P.TEXT,script:P.SCRIPT,scriptscript:P.SCRIPTSCRIPT};function hl(e){return e in ml}q({type:`styling`,names:[`\\displaystyle`,`\\textstyle`,`\\scriptstyle`,`\\scriptscriptstyle`],numArgs:0,allowedInText:!0,primitive:!0,handler(e,t){var n=e.breakOnTokenText,r=e.funcName,i=e.parser,a=i.parseExpression(!0,n),o=r.slice(1,r.length-5);if(!hl(o))throw Error(`Unknown style: `+o);return{type:`styling`,mode:i.mode,style:o,body:a}},htmlBuilder(e,t){var n=ml[e.style],r=t.havingStyle(n);return e.resetFont&&(r=r.withFont(``)),fl(e.body,r,t)},mathmlBuilder(e,t){var n=ml[e.style],r=t.havingStyle(n);e.resetFont&&(r=r.withFont(``));var i=new Y(`mstyle`,ss(e.body,r)),a={display:[`0`,`true`],text:[`0`,`false`],script:[`1`,`false`],scriptscript:[`2`,`false`]}[e.style];return i.setAttribute(`scriptlevel`,a[0]),i.setAttribute(`displaystyle`,a[1]),i}});var gl=function(e,t){var n=e.base;return n?n.type===`op`?n.limits&&(t.style.size===P.DISPLAY.size||n.alwaysHandleSupSub)?ol:null:n.type===`operatorname`?n.alwaysHandleSupSub&&(t.style.size===P.DISPLAY.size||n.limits)?ul:null:n.type===`accent`?ii(n.base)?Ps:null:n.type===`horizBrace`&&!e.sub===n.isOver?tl:null:null};Io({type:`supsub`,htmlBuilder(e,t){var n=gl(e,t);if(n)return n(e,t);var r=e.base,i=e.sup,a=e.sub,o=J(r,t),s,c,l=t.fontMetrics(),u=0,d=0,f=r&&ii(r);if(i){var p=t.havingStyle(t.style.sup());s=J(i,p,t),f||(u=o.height-p.fontMetrics().supDrop*p.sizeMultiplier/t.sizeMultiplier)}if(a){var m=t.havingStyle(t.style.sub());c=J(a,m,t),f||(d=o.depth+m.fontMetrics().subDrop*m.sizeMultiplier/t.sizeMultiplier)}var h=t.style===P.DISPLAY?l.sup1:t.style.cramped?l.sup3:l.sup2,g=t.sizeMultiplier,_=F(.5/l.ptPerEm/g),v=null;if(c){var y=e.base&&e.base.type===`op`&&e.base.name&&(e.base.name===`\\oiint`||e.base.name===`\\oiiint`);(o instanceof oa||y)&&(v=F(-(o.italic??0)))}var b;if(s&&c){u=Math.max(u,h,s.depth+.25*l.xHeight),d=Math.max(d,l.sub2);var ee=4*l.defaultRuleThickness;if(u-s.depth-(c.height-d)<ee){d=ee-(u-s.depth)+c.height;var x=.8*l.xHeight-(u-s.depth);x>0&&(u+=x,d-=x)}b=So({positionType:`individualShift`,children:[{type:`elem`,elem:c,shift:d,marginRight:_,marginLeft:v},{type:`elem`,elem:s,shift:-u,marginRight:_}]})}else if(c)d=Math.max(d,l.sub1,c.height-.8*l.xHeight),b=So({positionType:`shift`,positionData:d,children:[{type:`elem`,elem:c,marginLeft:v,marginRight:_}]});else if(s)u=Math.max(u,h,s.depth+.25*l.xHeight),b=So({positionType:`shift`,positionData:-u,children:[{type:`elem`,elem:s,marginRight:_}]});else throw Error(`supsub must have either sup or sub.`);return K([qo(o,`right`)||`mord`],[o,K([`msupsub`],[b])],t)},mathmlBuilder(e,t){var n=!1,r,i;e.base&&e.base.type===`horizBrace`&&(i=!!e.sup,i===e.base.isOver&&(n=!0,r=e.base.isOver)),e.base&&(e.base.type===`op`||e.base.type===`operatorname`)&&(e.base.parentIsSupSub=!0);var a=[ls(e.base,t)];e.sub&&a.push(ls(e.sub,t)),e.sup&&a.push(ls(e.sup,t));var o;if(n)o=r?`mover`:`munder`;else if(!e.sub){var s=e.base;o=s&&s.type===`op`&&s.limits&&(t.style===P.DISPLAY||s.alwaysHandleSupSub)||s&&s.type===`operatorname`&&s.alwaysHandleSupSub&&(s.limits||t.style===P.DISPLAY)?`mover`:`msup`}else if(e.sup){var c=e.base;o=c&&c.type===`op`&&c.limits&&t.style===P.DISPLAY||c&&c.type===`operatorname`&&c.alwaysHandleSupSub&&(t.style===P.DISPLAY||c.limits)?`munderover`:`msubsup`}else{var l=e.base;o=l&&l.type===`op`&&l.limits&&(t.style===P.DISPLAY||l.alwaysHandleSupSub)||l&&l.type===`operatorname`&&l.alwaysHandleSupSub&&(l.limits||t.style===P.DISPLAY)?`munder`:`msub`}return new Y(o,a)}}),Io({type:`atom`,htmlBuilder(e,t){return lo(e.text,e.mode,t,[`m`+e.family])},mathmlBuilder(e,t){var n=new Y(`mo`,[ns(e.text,e.mode)]);if(e.family===`bin`){var r=as(e,t);r===`bold-italic`&&n.setAttribute(`mathvariant`,r)}else e.family===`punct`?n.setAttribute(`separator`,`true`):(e.family===`open`||e.family===`close`)&&n.setAttribute(`stretchy`,`false`);return n}});var _l={mi:`italic`,mn:`normal`,mtext:`normal`};Io({type:`mathord`,htmlBuilder(e,t){return fo(e,t)},mathmlBuilder(e,t){var n=new Y(`mi`,[ns(e.text,e.mode,t)]),r=as(e,t)||`italic`;return r!==_l[n.type]&&n.setAttribute(`mathvariant`,r),n}}),Io({type:`textord`,htmlBuilder(e,t){return fo(e,t)},mathmlBuilder(e,t){var n=ns(e.text,e.mode,t),r=as(e,t)||`normal`,i=e.mode===`text`?new Y(`mtext`,[n]):/[0-9]/.test(e.text)?new Y(`mn`,[n]):e.text===`\\prime`?new Y(`mo`,[n]):new Y(`mi`,[n]);return r!==_l[i.type]&&i.setAttribute(`mathvariant`,r),i}});var vl=new Map([[`\\nobreak`,`nobreak`],[`\\allowbreak`,`allowbreak`]]),yl=new Map([[` `,{}],[`\\ `,{}],[`~`,{className:`nobreak`}],[`\\space`,{}],[`\\nobreakspace`,{className:`nobreak`}]]);Io({type:`spacing`,htmlBuilder(e,t){var n=yl.get(e.text),r=vl.get(e.text);if(n){var i=n.className||``;if(e.mode===`text`){var a=fo(e,t);return a.classes.push(i),a}return K([`mspace`,i],[lo(e.text,e.mode,t)],t)}if(r)return K([`mspace`,r],[],t);throw new N(`Unknown type of space "`+e.text+`"`)},mathmlBuilder(e,t){var n;if(yl.has(e.text))n=new Y(`mtext`,[new Qo(`\xA0`)]);else if(vl.has(e.text))return new Y(`mspace`);else throw new N(`Unknown type of space "`+e.text+`"`);return n}});var bl=()=>{var e=new Y(`mtd`,[]);return e.setAttribute(`width`,`50%`),e};Io({type:`tag`,mathmlBuilder(e,t){var n=new Y(`mtable`,[new Y(`mtr`,[bl(),new Y(`mtd`,[cs(e.body,t)]),bl(),new Y(`mtd`,[cs(e.tag,t)])])]);return n.setAttribute(`width`,`100%`),n}});var xl={"\\text":void 0,"\\textrm":`textrm`,"\\textsf":`textsf`,"\\texttt":`texttt`,"\\textnormal":`textrm`},Sl={"\\textbf":`textbf`,"\\textmd":`textmd`},Cl={"\\textit":`textit`,"\\textup":`textup`},wl=(e,t)=>{var n=e.font;return n?xl[n]?t.withTextFontFamily(xl[n]):Sl[n]?t.withTextFontWeight(Sl[n]):n===`\\emph`?t.fontShape===`textit`?t.withTextFontShape(`textup`):t.withTextFontShape(`textit`):t.withTextFontShape(Cl[n]):t};q({type:`text`,names:[`\\text`,`\\textrm`,`\\textsf`,`\\texttt`,`\\textnormal`,`\\textbf`,`\\textmd`,`\\textit`,`\\textup`,`\\emph`],numArgs:1,argTypes:[`text`],allowedInArgument:!0,allowedInText:!0,handler(e,t){var n=e.parser,r=e.funcName,i=t[0];return{type:`text`,mode:n.mode,body:Ro(i),font:r}},htmlBuilder(e,t){var n=wl(e,t);return K([`mord`,`text`],Uo(e.body,n,!0),n)},mathmlBuilder(e,t){var n=wl(e,t);return cs(e.body,n)}}),q({type:`underline`,names:[`\\underline`],numArgs:1,allowedInText:!0,handler(e,t){return{type:`underline`,mode:e.parser.mode,body:t[0]}},htmlBuilder(e,t){var n=J(e.body,t),r=_o(`underline-line`,t),i=t.fontMetrics().defaultRuleThickness;return K([`mord`,`katex-underline`],[So({positionType:`top`,positionData:n.height,children:[{type:`kern`,size:i},{type:`elem`,elem:r},{type:`kern`,size:3*i},{type:`elem`,elem:n}]})],t)},mathmlBuilder(e,t){var n=new Y(`mo`,[new Qo(`‾`)]);n.setAttribute(`stretchy`,`true`);var r=new Y(`munder`,[ls(e.body,t),n]);return r.setAttribute(`accentunder`,`true`),r}}),q({type:`vcenter`,names:[`\\vcenter`],numArgs:1,argTypes:[`original`],allowedInText:!1,handler(e,t){return{type:`vcenter`,mode:e.parser.mode,body:t[0]}},htmlBuilder(e,t){var n=J(e.body,t),r=t.fontMetrics().axisHeight;return So({positionType:`shift`,positionData:.5*(n.height-r-(n.depth+r)),children:[{type:`elem`,elem:n}]})},mathmlBuilder(e,t){return new Y(`mrow`,[new Y(`mpadded`,[ls(e.body,t)],[`vcenter`])])}}),q({type:`verb`,names:[`\\verb`],numArgs:0,allowedInText:!0,handler(e,t,n){throw new N(`\\verb ended by end of line instead of matching delimiter`)},htmlBuilder(e,t){for(var n=Tl(e),r=[],i=t.havingStyle(t.style.text()),a=0;a<n.length;a++){var o=n[a];o===`~`&&(o=`\\textasciitilde`),r.push(co(o,`Typewriter-Regular`,e.mode,i,[`mord`,`texttt`]))}return K([`mord`,`text`].concat(i.sizingClasses(t)),mo(r),i)},mathmlBuilder(e,t){var n=new Y(`mtext`,[new Qo(Tl(e))]);return n.setAttribute(`mathvariant`,`monospace`),n}});var Tl=e=>e.body.replace(/ /g,e.star?`␣`:`\xA0`),El=No,Dl=`[ \r
	]`,Ol=`\\\\[a-zA-Z@]+`,kl=`\\\\[^\ud800-\udfff]`,Al=`(`+Ol+`)`+Dl+`*`,jl=`\\\\(
|[ \r	]+
?)[ \r	]*`,Ml=`[̀-ͯ]`,Nl=RegExp(Ml+`+$`),Pl=`(`+Dl+`+)|`+(jl+`|`)+`([!-\\[\\]-‧‪-퟿豈-￿]`+(Ml+`*`)+`|[\ud800-\udbff][\udc00-\udfff]`+(Ml+`*`)+`|\\\\verb\\*([^]).*?\\4|\\\\verb([^*a-zA-Z]).*?\\5`+(`|`+Al)+(`|`+kl+`)`),Fl=class{constructor(e,t){this.input=void 0,this.settings=void 0,this.tokenRegex=void 0,this.catcodes=void 0,this.input=e,this.settings=t,this.tokenRegex=new RegExp(Pl,`g`),this.catcodes={"%":14,"~":13}}setCatcode(e,t){this.catcodes[e]=t}lex(){var e=this.input,t=this.tokenRegex.lastIndex;if(t===e.length)return new Fc(`EOF`,new Pc(this,t,t));var n=this.tokenRegex.exec(e);if(n===null||n.index!==t)throw new N(`Unexpected character: '`+e[t]+`'`,new Fc(e[t],new Pc(this,t,t+1)));var r=n[6]||n[3]||(n[2]?`\\ `:` `);if(this.catcodes[r]===14){var i=e.indexOf(`
`,this.tokenRegex.lastIndex);return i===-1?(this.tokenRegex.lastIndex=e.length,oo({strict:this.settings.strict,errorCode:`commentAtEnd`,errorMsg:`% comment has no terminating newline; LaTeX would fail because of commenting the end of math mode (e.g. $)`,report:!0})):this.tokenRegex.lastIndex=i+1,this.lex()}return new Fc(r,new Pc(this,t,this.tokenRegex.lastIndex))}},Il=class{constructor(e,t){e===void 0&&(e={}),t===void 0&&(t={}),this.current=void 0,this.builtins=void 0,this.undefStack=void 0,this.current=t,this.builtins=e,this.undefStack=[]}beginGroup(){this.undefStack.push({})}endGroup(){if(this.undefStack.length===0)throw new N(`Unbalanced namespace destruction: attempt to pop global namespace; please report this as a bug`);var e=this.undefStack.pop();for(var t of Object.keys(e))e[t]===void 0?delete this.current[t]:this.current[t]=e[t]}endGroups(){for(;this.undefStack.length>0;)this.endGroup()}has(e){return Object.prototype.hasOwnProperty.call(this.current,e)||Object.prototype.hasOwnProperty.call(this.builtins,e)}get(e){if(Object.prototype.hasOwnProperty.call(this.current,e))return this.current[e];if(Object.prototype.hasOwnProperty.call(this.builtins,e))return this.builtins[e]}set(e,t,n){if(n===void 0&&(n=!1),n){for(var r=0;r<this.undefStack.length;r++)delete this.undefStack[r][e];this.undefStack.length>0&&(this.undefStack[this.undefStack.length-1][e]=t)}else{var i=this.undefStack[this.undefStack.length-1];i&&!Object.prototype.hasOwnProperty.call(i,e)&&(i[e]=Object.prototype.hasOwnProperty.call(this.current,e)?this.current[e]:void 0)}t==null?delete this.current[e]:this.current[e]=t}},Ll=Nc;Z(`\\noexpand`,function(e){var t=e.popToken();return e.isExpandable(t.text)&&(t.noexpand=!0,t.treatAsRelax=!0),{tokens:[t],numArgs:0}}),Z(`\\expandafter`,function(e){var t=e.popToken();return e.expandOnce(!0),{tokens:[t],numArgs:0}}),Z(`\\@firstoftwo`,function(e){return{tokens:e.consumeArgs(2)[0],numArgs:0}}),Z(`\\@secondoftwo`,function(e){return{tokens:e.consumeArgs(2)[1],numArgs:0}}),Z(`\\@ifnextchar`,function(e){var t=e.consumeArgs(3);e.consumeSpaces();var n=e.future();return t[0].length===1&&t[0][0].text===n.text?{tokens:t[1],numArgs:0}:{tokens:t[2],numArgs:0}}),Z(`\\@ifstar`,`\\@ifnextchar *{\\@firstoftwo{#1}}`),Z(`\\TextOrMath`,function(e){var t=e.consumeArgs(2);return e.mode===`text`?{tokens:t[0],numArgs:0}:{tokens:t[1],numArgs:0}});var Rl={0:0,1:1,2:2,3:3,4:4,5:5,6:6,7:7,8:8,9:9,a:10,A:10,b:11,B:11,c:12,C:12,d:13,D:13,e:14,E:14,f:15,F:15};Z(`\\char`,function(e){var t=e.popToken(),n,r=0;if(t.text===`'`)n=8,t=e.popToken();else if(t.text===`"`)n=16,t=e.popToken();else if(t.text==="`"){if(t=e.popToken(),t.text[0]===`\\`)r=t.text.charCodeAt(1);else if(t.text===`EOF`)throw new N("\\char` missing argument");else r=t.text.charCodeAt(0)}else n=10;if(n){if(r=Rl[t.text],r==null||r>=n)throw new N(`Invalid base-`+n+` digit `+t.text);for(var i;(i=Rl[e.future().text])!=null&&i<n;)r*=n,r+=i,e.popToken()}return`\\@char{`+r+`}`});var zl=(e,t,n,r)=>{var i=e.consumeArg().tokens;if(i.length!==1)throw new N(`\\newcommand's first argument must be a macro name`);var a=i[0].text,o=e.isDefined(a);if(o&&!t)throw new N(`\\newcommand{`+a+`} attempting to redefine `+(a+`; use \\renewcommand`));if(!o&&!n)throw new N(`\\renewcommand{`+a+`} when command `+a+` does not yet exist; use \\newcommand`);var s=0;if(i=e.consumeArg().tokens,i.length===1&&i[0].text===`[`){for(var c=``,l=e.expandNextToken();l.text!==`]`&&l.text!==`EOF`;)c+=l.text,l=e.expandNextToken();if(!c.match(/^\s*[0-9]+\s*$/))throw new N(`Invalid number of arguments: `+c);s=parseInt(c),i=e.consumeArg().tokens}return o&&r||e.macros.set(a,{tokens:i,numArgs:s}),``};Z(`\\newcommand`,e=>zl(e,!1,!0,!1)),Z(`\\renewcommand`,e=>zl(e,!0,!1,!1)),Z(`\\providecommand`,e=>zl(e,!0,!0,!0)),Z(`\\message`,e=>{var t=e.consumeArgs(1)[0];return console.log(t.reverse().map(e=>e.text).join(``)),``}),Z(`\\errmessage`,e=>{var t=e.consumeArgs(1)[0];return console.error(t.reverse().map(e=>e.text).join(``)),``}),Z(`\\show`,e=>{var t=e.popToken(),n=t.text;return console.log(t,e.macros.get(n),El[n],ba.math[n],ba.text[n]),``}),Z(`\\bgroup`,`{`),Z(`\\egroup`,`}`),Z(`~`,`\\nobreakspace`),Z(`\\lq`,"`"),Z(`\\rq`,`'`),Z(`\\aa`,`\\r a`),Z(`\\AA`,`\\r A`),Z(`\\textcopyright`,"\\html@mathml{\\textcircled{c}}{\\char`©}"),Z(`\\copyright`,`\\TextOrMath{\\textcopyright}{\\text{\\textcopyright}}`),Z(`\\textregistered`,"\\html@mathml{\\textcircled{\\scriptsize R}}{\\char`®}"),Z(`ℬ`,`\\mathscr{B}`),Z(`ℰ`,`\\mathscr{E}`),Z(`ℱ`,`\\mathscr{F}`),Z(`ℋ`,`\\mathscr{H}`),Z(`ℐ`,`\\mathscr{I}`),Z(`ℒ`,`\\mathscr{L}`),Z(`ℳ`,`\\mathscr{M}`),Z(`ℛ`,`\\mathscr{R}`),Z(`ℭ`,`\\mathfrak{C}`),Z(`ℌ`,`\\mathfrak{H}`),Z(`ℨ`,`\\mathfrak{Z}`),Z(`\\Bbbk`,`\\Bbb{k}`),Z(`\\llap`,`\\mathllap{\\textrm{#1}}`),Z(`\\rlap`,`\\mathrlap{\\textrm{#1}}`),Z(`\\clap`,`\\mathclap{\\textrm{#1}}`),Z(`\\mathstrut`,`\\vphantom{(}`),Z(`\\underbar`,`\\underline{\\text{#1}}`),Z(`\\not`,`\\html@mathml{\\mathrel{\\mathrlap\\@not}\\nobreak}{\\char"338}`),Z(`\\neq`,"\\html@mathml{\\mathrel{\\not=}}{\\mathrel{\\char`≠}}"),Z(`\\ne`,`\\neq`),Z(`≠`,`\\neq`),Z(`\\notin`,"\\html@mathml{\\mathrel{{\\in}\\mathllap{/\\mskip1mu}}}{\\mathrel{\\char`∉}}"),Z(`∉`,`\\notin`),Z(`≘`,"\\html@mathml{\\mathrel{=\\kern{-1em}\\raisebox{0.4em}{$\\scriptsize\\frown$}}}{\\mathrel{\\char`≘}}"),Z(`≙`,"\\html@mathml{\\stackrel{\\tiny\\wedge}{=}}{\\mathrel{\\char`≘}}"),Z(`≚`,"\\html@mathml{\\stackrel{\\tiny\\vee}{=}}{\\mathrel{\\char`≚}}"),Z(`≛`,"\\html@mathml{\\stackrel{\\scriptsize\\star}{=}}{\\mathrel{\\char`≛}}"),Z(`≝`,"\\html@mathml{\\stackrel{\\tiny\\mathrm{def}}{=}}{\\mathrel{\\char`≝}}"),Z(`≞`,"\\html@mathml{\\stackrel{\\tiny\\mathrm{m}}{=}}{\\mathrel{\\char`≞}}"),Z(`≟`,"\\html@mathml{\\stackrel{\\tiny?}{=}}{\\mathrel{\\char`≟}}"),Z(`⟂`,`\\perp`),Z(`‼`,`\\mathclose{!\\mkern-0.8mu!}`),Z(`∌`,`\\notni`),Z(`⌜`,`\\ulcorner`),Z(`⌝`,`\\urcorner`),Z(`⌞`,`\\llcorner`),Z(`⌟`,`\\lrcorner`),Z(`©`,`\\copyright`),Z(`®`,`\\textregistered`),Z(`\\ulcorner`,`\\html@mathml{\\@ulcorner}{\\mathop{\\char"231c}}`),Z(`\\urcorner`,`\\html@mathml{\\@urcorner}{\\mathop{\\char"231d}}`),Z(`\\llcorner`,`\\html@mathml{\\@llcorner}{\\mathop{\\char"231e}}`),Z(`\\lrcorner`,`\\html@mathml{\\@lrcorner}{\\mathop{\\char"231f}}`),Z(`\\vdots`,`{\\varvdots\\rule{0pt}{15pt}}`),Z(`⋮`,`\\vdots`),Z(`\\varGamma`,`\\mathit{\\Gamma}`),Z(`\\varDelta`,`\\mathit{\\Delta}`),Z(`\\varTheta`,`\\mathit{\\Theta}`),Z(`\\varLambda`,`\\mathit{\\Lambda}`),Z(`\\varXi`,`\\mathit{\\Xi}`),Z(`\\varPi`,`\\mathit{\\Pi}`),Z(`\\varSigma`,`\\mathit{\\Sigma}`),Z(`\\varUpsilon`,`\\mathit{\\Upsilon}`),Z(`\\varPhi`,`\\mathit{\\Phi}`),Z(`\\varPsi`,`\\mathit{\\Psi}`),Z(`\\varOmega`,`\\mathit{\\Omega}`),Z(`\\substack`,`\\begin{subarray}{c}#1\\end{subarray}`),Z(`\\colon`,`\\nobreak\\mskip2mu\\mathpunct{}\\mathchoice{\\mkern-3mu}{\\mkern-3mu}{}{}{:}\\mskip6mu\\relax`),Z(`\\boxed`,`\\fbox{$\\displaystyle{#1}$}`),Z(`\\iff`,`\\DOTSB\\;\\Longleftrightarrow\\;`),Z(`\\implies`,`\\DOTSB\\;\\Longrightarrow\\;`),Z(`\\impliedby`,`\\DOTSB\\;\\Longleftarrow\\;`),Z(`\\dddot`,`{\\overset{\\raisebox{-0.1ex}{\\normalsize ...}}{#1}}`),Z(`\\ddddot`,`{\\overset{\\raisebox{-0.1ex}{\\normalsize ....}}{#1}}`);var Bl={",":`\\dotsc`,"\\not":`\\dotsb`,"+":`\\dotsb`,"=":`\\dotsb`,"<":`\\dotsb`,">":`\\dotsb`,"-":`\\dotsb`,"*":`\\dotsb`,":":`\\dotsb`,"\\DOTSB":`\\dotsb`,"\\coprod":`\\dotsb`,"\\bigvee":`\\dotsb`,"\\bigwedge":`\\dotsb`,"\\biguplus":`\\dotsb`,"\\bigcap":`\\dotsb`,"\\bigcup":`\\dotsb`,"\\prod":`\\dotsb`,"\\sum":`\\dotsb`,"\\bigotimes":`\\dotsb`,"\\bigoplus":`\\dotsb`,"\\bigodot":`\\dotsb`,"\\bigsqcup":`\\dotsb`,"\\And":`\\dotsb`,"\\longrightarrow":`\\dotsb`,"\\Longrightarrow":`\\dotsb`,"\\longleftarrow":`\\dotsb`,"\\Longleftarrow":`\\dotsb`,"\\longleftrightarrow":`\\dotsb`,"\\Longleftrightarrow":`\\dotsb`,"\\mapsto":`\\dotsb`,"\\longmapsto":`\\dotsb`,"\\hookrightarrow":`\\dotsb`,"\\doteq":`\\dotsb`,"\\mathbin":`\\dotsb`,"\\mathrel":`\\dotsb`,"\\relbar":`\\dotsb`,"\\Relbar":`\\dotsb`,"\\xrightarrow":`\\dotsb`,"\\xleftarrow":`\\dotsb`,"\\DOTSI":`\\dotsi`,"\\int":`\\dotsi`,"\\oint":`\\dotsi`,"\\iint":`\\dotsi`,"\\iiint":`\\dotsi`,"\\iiiint":`\\dotsi`,"\\idotsint":`\\dotsi`,"\\DOTSX":`\\dotsx`},Vl=new Set([`bin`,`rel`]);Z(`\\dots`,function(e){var t=`\\dotso`,n=e.expandAfterFuture().text;return n in Bl?t=Bl[n]:(n.slice(0,4)===`\\not`||n in ba.math&&Vl.has(ba.math[n].group))&&(t=`\\dotsb`),t});var Hl={")":!0,"]":!0,"\\rbrack":!0,"\\}":!0,"\\rbrace":!0,"\\rangle":!0,"\\rceil":!0,"\\rfloor":!0,"\\rgroup":!0,"\\rmoustache":!0,"\\right":!0,"\\bigr":!0,"\\biggr":!0,"\\Bigr":!0,"\\Biggr":!0,$:!0,";":!0,".":!0,",":!0};Z(`\\dotso`,function(e){return e.future().text in Hl?`\\ldots\\,`:`\\ldots`}),Z(`\\dotsc`,function(e){var t=e.future().text;return t in Hl&&t!==`,`?`\\ldots\\,`:`\\ldots`}),Z(`\\cdots`,function(e){return e.future().text in Hl?`\\@cdots\\,`:`\\@cdots`}),Z(`\\dotsb`,`\\cdots`),Z(`\\dotsm`,`\\cdots`),Z(`\\dotsi`,`\\!\\cdots`),Z(`\\dotsx`,`\\ldots\\,`),Z(`\\DOTSI`,`\\relax`),Z(`\\DOTSB`,`\\relax`),Z(`\\DOTSX`,`\\relax`),Z(`\\tmspace`,`\\TextOrMath{\\kern#1#3}{\\mskip#1#2}\\relax`),Z(`\\,`,`\\tmspace+{3mu}{.1667em}`),Z(`\\thinspace`,`\\,`),Z(`\\>`,`\\mskip{4mu}`),Z(`\\:`,`\\tmspace+{4mu}{.2222em}`),Z(`\\medspace`,`\\:`),Z(`\\;`,`\\tmspace+{5mu}{.2777em}`),Z(`\\thickspace`,`\\;`),Z(`\\!`,`\\tmspace-{3mu}{.1667em}`),Z(`\\negthinspace`,`\\!`),Z(`\\negmedspace`,`\\tmspace-{4mu}{.2222em}`),Z(`\\negthickspace`,`\\tmspace-{5mu}{.277em}`),Z(`\\enspace`,`\\kern.5em `),Z(`\\enskip`,`\\hskip.5em\\relax`),Z(`\\quad`,`\\hskip1em\\relax`),Z(`\\qquad`,`\\hskip2em\\relax`),Z(`\\tag`,`\\@ifstar\\tag@literal\\tag@paren`),Z(`\\tag@paren`,`\\tag@literal{({#1})}`),Z(`\\tag@literal`,e=>{if(e.macros.get(`\\df@tag`))throw new N(`Multiple \\tag`);return`\\gdef\\df@tag{\\text{#1}}`}),Z(`\\bmod`,`\\mathchoice{\\mskip1mu}{\\mskip1mu}{\\mskip5mu}{\\mskip5mu}\\mathbin{\\rm mod}\\mathchoice{\\mskip1mu}{\\mskip1mu}{\\mskip5mu}{\\mskip5mu}`),Z(`\\pod`,`\\allowbreak\\mathchoice{\\mkern18mu}{\\mkern8mu}{\\mkern8mu}{\\mkern8mu}(#1)`),Z(`\\pmod`,`\\pod{{\\rm mod}\\mkern6mu#1}`),Z(`\\mod`,`\\allowbreak\\mathchoice{\\mkern18mu}{\\mkern12mu}{\\mkern12mu}{\\mkern12mu}{\\rm mod}\\,\\,#1`),Z(`\\newline`,`\\\\\\relax`),Z(`\\TeX`,`\\textrm{\\html@mathml{T\\kern-.1667em\\raisebox{-.5ex}{E}\\kern-.125emX}{TeX}}`);var Ul=F(pa[`Main-Regular`][84][1]-.7*pa[`Main-Regular`][65][1]);Z(`\\LaTeX`,`\\textrm{\\html@mathml{`+(`L\\kern-.36em\\raisebox{`+Ul+`}{\\scriptstyle A}`)+`\\kern-.15em\\TeX}{LaTeX}}`),Z(`\\KaTeX`,`\\textrm{\\html@mathml{`+(`K\\kern-.17em\\raisebox{`+Ul+`}{\\scriptstyle A}`)+`\\kern-.15em\\TeX}{KaTeX}}`),Z(`\\hspace`,`\\@ifstar\\@hspacer\\@hspace`),Z(`\\@hspace`,`\\hskip #1\\relax`),Z(`\\@hspacer`,`\\rule{0pt}{0pt}\\hskip #1\\relax`),Z(`\\ordinarycolon`,`:`),Z(`\\vcentcolon`,`\\mathrel{\\mathop\\ordinarycolon}`),Z(`\\dblcolon`,`\\html@mathml{\\mathrel{\\vcentcolon\\mathrel{\\mkern-.9mu}\\vcentcolon}}{\\mathop{\\char"2237}}`),Z(`\\coloneqq`,`\\html@mathml{\\mathrel{\\vcentcolon\\mathrel{\\mkern-1.2mu}=}}{\\mathop{\\char"2254}}`),Z(`\\Coloneqq`,`\\html@mathml{\\mathrel{\\dblcolon\\mathrel{\\mkern-1.2mu}=}}{\\mathop{\\char"2237\\char"3d}}`),Z(`\\coloneq`,`\\html@mathml{\\mathrel{\\vcentcolon\\mathrel{\\mkern-1.2mu}\\mathrel{-}}}{\\mathop{\\char"3a\\char"2212}}`),Z(`\\Coloneq`,`\\html@mathml{\\mathrel{\\dblcolon\\mathrel{\\mkern-1.2mu}\\mathrel{-}}}{\\mathop{\\char"2237\\char"2212}}`),Z(`\\eqqcolon`,`\\html@mathml{\\mathrel{=\\mathrel{\\mkern-1.2mu}\\vcentcolon}}{\\mathop{\\char"2255}}`),Z(`\\Eqqcolon`,`\\html@mathml{\\mathrel{=\\mathrel{\\mkern-1.2mu}\\dblcolon}}{\\mathop{\\char"3d\\char"2237}}`),Z(`\\eqcolon`,`\\html@mathml{\\mathrel{\\mathrel{-}\\mathrel{\\mkern-1.2mu}\\vcentcolon}}{\\mathop{\\char"2239}}`),Z(`\\Eqcolon`,`\\html@mathml{\\mathrel{\\mathrel{-}\\mathrel{\\mkern-1.2mu}\\dblcolon}}{\\mathop{\\char"2212\\char"2237}}`),Z(`\\colonapprox`,`\\html@mathml{\\mathrel{\\vcentcolon\\mathrel{\\mkern-1.2mu}\\approx}}{\\mathop{\\char"3a\\char"2248}}`),Z(`\\Colonapprox`,`\\html@mathml{\\mathrel{\\dblcolon\\mathrel{\\mkern-1.2mu}\\approx}}{\\mathop{\\char"2237\\char"2248}}`),Z(`\\colonsim`,`\\html@mathml{\\mathrel{\\vcentcolon\\mathrel{\\mkern-1.2mu}\\sim}}{\\mathop{\\char"3a\\char"223c}}`),Z(`\\Colonsim`,`\\html@mathml{\\mathrel{\\dblcolon\\mathrel{\\mkern-1.2mu}\\sim}}{\\mathop{\\char"2237\\char"223c}}`),Z(`∷`,`\\dblcolon`),Z(`∹`,`\\eqcolon`),Z(`≔`,`\\coloneqq`),Z(`≕`,`\\eqqcolon`),Z(`⩴`,`\\Coloneqq`),Z(`\\ratio`,`\\vcentcolon`),Z(`\\coloncolon`,`\\dblcolon`),Z(`\\colonequals`,`\\coloneqq`),Z(`\\coloncolonequals`,`\\Coloneqq`),Z(`\\equalscolon`,`\\eqqcolon`),Z(`\\equalscoloncolon`,`\\Eqqcolon`),Z(`\\colonminus`,`\\coloneq`),Z(`\\coloncolonminus`,`\\Coloneq`),Z(`\\minuscolon`,`\\eqcolon`),Z(`\\minuscoloncolon`,`\\Eqcolon`),Z(`\\coloncolonapprox`,`\\Colonapprox`),Z(`\\coloncolonsim`,`\\Colonsim`),Z(`\\simcolon`,`\\mathrel{\\sim\\mathrel{\\mkern-1.2mu}\\vcentcolon}`),Z(`\\simcoloncolon`,`\\mathrel{\\sim\\mathrel{\\mkern-1.2mu}\\dblcolon}`),Z(`\\approxcolon`,`\\mathrel{\\approx\\mathrel{\\mkern-1.2mu}\\vcentcolon}`),Z(`\\approxcoloncolon`,`\\mathrel{\\approx\\mathrel{\\mkern-1.2mu}\\dblcolon}`),Z(`\\notni`,"\\html@mathml{\\not\\ni}{\\mathrel{\\char`∌}}"),Z(`\\limsup`,`\\DOTSB\\operatorname*{lim\\,sup}`),Z(`\\liminf`,`\\DOTSB\\operatorname*{lim\\,inf}`),Z(`\\injlim`,`\\DOTSB\\operatorname*{inj\\,lim}`),Z(`\\projlim`,`\\DOTSB\\operatorname*{proj\\,lim}`),Z(`\\varlimsup`,`\\DOTSB\\operatorname*{\\overline{lim}}`),Z(`\\varliminf`,`\\DOTSB\\operatorname*{\\underline{lim}}`),Z(`\\varinjlim`,`\\DOTSB\\operatorname*{\\underrightarrow{lim}}`),Z(`\\varprojlim`,`\\DOTSB\\operatorname*{\\underleftarrow{lim}}`),Z(`\\gvertneqq`,`\\html@mathml{\\@gvertneqq}{≩}`),Z(`\\lvertneqq`,`\\html@mathml{\\@lvertneqq}{≨}`),Z(`\\ngeqq`,`\\html@mathml{\\@ngeqq}{≱}`),Z(`\\ngeqslant`,`\\html@mathml{\\@ngeqslant}{≱}`),Z(`\\nleqq`,`\\html@mathml{\\@nleqq}{≰}`),Z(`\\nleqslant`,`\\html@mathml{\\@nleqslant}{≰}`),Z(`\\nshortmid`,`\\html@mathml{\\@nshortmid}{∤}`),Z(`\\nshortparallel`,`\\html@mathml{\\@nshortparallel}{∦}`),Z(`\\nsubseteqq`,`\\html@mathml{\\@nsubseteqq}{⊈}`),Z(`\\nsupseteqq`,`\\html@mathml{\\@nsupseteqq}{⊉}`),Z(`\\varsubsetneq`,`\\html@mathml{\\@varsubsetneq}{⊊}`),Z(`\\varsubsetneqq`,`\\html@mathml{\\@varsubsetneqq}{⫋}`),Z(`\\varsupsetneq`,`\\html@mathml{\\@varsupsetneq}{⊋}`),Z(`\\varsupsetneqq`,`\\html@mathml{\\@varsupsetneqq}{⫌}`),Z(`\\imath`,`\\html@mathml{\\@imath}{ı}`),Z(`\\jmath`,`\\html@mathml{\\@jmath}{ȷ}`),Z(`\\llbracket`,"\\html@mathml{\\mathopen{[\\mkern-3.2mu[}}{\\mathopen{\\char`⟦}}"),Z(`\\rrbracket`,"\\html@mathml{\\mathclose{]\\mkern-3.2mu]}}{\\mathclose{\\char`⟧}}"),Z(`⟦`,`\\llbracket`),Z(`⟧`,`\\rrbracket`),Z(`\\lBrace`,"\\html@mathml{\\mathopen{\\{\\mkern-3.2mu[}}{\\mathopen{\\char`⦃}}"),Z(`\\rBrace`,"\\html@mathml{\\mathclose{]\\mkern-3.2mu\\}}}{\\mathclose{\\char`⦄}}"),Z(`↤`,`\\mapsfrom`),Z(`\\mapsfrom`,"\\html@mathml{\\mathrel{\\mathreflectbox{\\mapsto}}}{\\mathrel{\\char`↤}}"),Z(`⦃`,`\\lBrace`),Z(`⦄`,`\\rBrace`),Z(`\\minuso`,"\\mathbin{\\html@mathml{{\\mathrlap{\\mathchoice{\\kern{0.145em}}{\\kern{0.145em}}{\\kern{0.1015em}}{\\kern{0.0725em}}\\circ}{-}}}{\\char`⦵}}"),Z(`⦵`,`\\minuso`),Z(`\\darr`,`\\downarrow`),Z(`\\dArr`,`\\Downarrow`),Z(`\\Darr`,`\\Downarrow`),Z(`\\lang`,`\\langle`),Z(`\\rang`,`\\rangle`),Z(`\\uarr`,`\\uparrow`),Z(`\\uArr`,`\\Uparrow`),Z(`\\Uarr`,`\\Uparrow`),Z(`\\N`,`\\mathbb{N}`),Z(`\\R`,`\\mathbb{R}`),Z(`\\Z`,`\\mathbb{Z}`),Z(`\\alef`,`\\aleph`),Z(`\\alefsym`,`\\aleph`),Z(`\\Alpha`,`\\mathrm{A}`),Z(`\\Beta`,`\\mathrm{B}`),Z(`\\bull`,`\\bullet`),Z(`\\Chi`,`\\mathrm{X}`),Z(`\\clubs`,`\\clubsuit`),Z(`\\cnums`,`\\mathbb{C}`),Z(`\\Complex`,`\\mathbb{C}`),Z(`\\Dagger`,`\\ddagger`),Z(`\\diamonds`,`\\diamondsuit`),Z(`\\empty`,`\\emptyset`),Z(`\\Epsilon`,`\\mathrm{E}`),Z(`\\Eta`,`\\mathrm{H}`),Z(`\\exist`,`\\exists`),Z(`\\harr`,`\\leftrightarrow`),Z(`\\hArr`,`\\Leftrightarrow`),Z(`\\Harr`,`\\Leftrightarrow`),Z(`\\hearts`,`\\heartsuit`),Z(`\\image`,`\\Im`),Z(`\\infin`,`\\infty`),Z(`\\Iota`,`\\mathrm{I}`),Z(`\\isin`,`\\in`),Z(`\\Kappa`,`\\mathrm{K}`),Z(`\\larr`,`\\leftarrow`),Z(`\\lArr`,`\\Leftarrow`),Z(`\\Larr`,`\\Leftarrow`),Z(`\\lrarr`,`\\leftrightarrow`),Z(`\\lrArr`,`\\Leftrightarrow`),Z(`\\Lrarr`,`\\Leftrightarrow`),Z(`\\Mu`,`\\mathrm{M}`),Z(`\\natnums`,`\\mathbb{N}`),Z(`\\Nu`,`\\mathrm{N}`),Z(`\\Omicron`,`\\mathrm{O}`),Z(`\\plusmn`,`\\pm`),Z(`\\rarr`,`\\rightarrow`),Z(`\\rArr`,`\\Rightarrow`),Z(`\\Rarr`,`\\Rightarrow`),Z(`\\real`,`\\Re`),Z(`\\reals`,`\\mathbb{R}`),Z(`\\Reals`,`\\mathbb{R}`),Z(`\\Rho`,`\\mathrm{P}`),Z(`\\sdot`,`\\cdot`),Z(`\\sect`,`\\S`),Z(`\\spades`,`\\spadesuit`),Z(`\\sub`,`\\subset`),Z(`\\sube`,`\\subseteq`),Z(`\\supe`,`\\supseteq`),Z(`\\Tau`,`\\mathrm{T}`),Z(`\\thetasym`,`\\vartheta`),Z(`\\weierp`,`\\wp`),Z(`\\Zeta`,`\\mathrm{Z}`),Z(`\\argmin`,`\\DOTSB\\operatorname*{arg\\,min}`),Z(`\\argmax`,`\\DOTSB\\operatorname*{arg\\,max}`),Z(`\\plim`,`\\DOTSB\\mathop{\\operatorname{plim}}\\limits`),Z(`\\bra`,`\\mathinner{\\langle{#1}|}`),Z(`\\ket`,`\\mathinner{|{#1}\\rangle}`),Z(`\\braket`,`\\mathinner{\\langle{#1}\\rangle}`),Z(`\\Bra`,`\\left\\langle#1\\right|`),Z(`\\Ket`,`\\left|#1\\right\\rangle`);var Wl=e=>t=>{var n=t.consumeArg().tokens,r=t.consumeArg().tokens,i=t.consumeArg().tokens,a=t.consumeArg().tokens,o=t.macros.get(`|`),s=t.macros.get(`\\|`);t.macros.beginGroup();var c=t=>n=>{e&&(n.macros.set(`|`,o),i.length&&n.macros.set(`\\|`,s));var a=t;return!t&&i.length&&n.future().text===`|`&&(n.popToken(),a=!0),{tokens:a?i:r,numArgs:0}};t.macros.set(`|`,c(!1)),i.length&&t.macros.set(`\\|`,c(!0));var l=t.consumeArg().tokens,u=t.expandTokens([...a,...l,...n]);return t.macros.endGroup(),{tokens:u.reverse(),numArgs:0}};Z(`\\bra@ket`,Wl(!1)),Z(`\\bra@set`,Wl(!0)),Z(`\\Braket`,`\\bra@ket{\\left\\langle}{\\,\\middle\\vert\\,}{\\,\\middle\\vert\\,}{\\right\\rangle}`),Z(`\\Set`,`\\bra@set{\\left\\{\\:}{\\;\\middle\\vert\\;}{\\;\\middle\\Vert\\;}{\\:\\right\\}}`),Z(`\\set`,`\\bra@set{\\{\\,}{\\mid}{}{\\,\\}}`),Z(`\\angln`,`{\\angl n}`),Z(`\\blue`,`\\textcolor{##6495ed}{#1}`),Z(`\\orange`,`\\textcolor{##ffa500}{#1}`),Z(`\\pink`,`\\textcolor{##ff00af}{#1}`),Z(`\\red`,`\\textcolor{##df0030}{#1}`),Z(`\\green`,`\\textcolor{##28ae7b}{#1}`),Z(`\\gray`,`\\textcolor{gray}{#1}`),Z(`\\purple`,`\\textcolor{##9d38bd}{#1}`),Z(`\\blueA`,`\\textcolor{##ccfaff}{#1}`),Z(`\\blueB`,`\\textcolor{##80f6ff}{#1}`),Z(`\\blueC`,`\\textcolor{##63d9ea}{#1}`),Z(`\\blueD`,`\\textcolor{##11accd}{#1}`),Z(`\\blueE`,`\\textcolor{##0c7f99}{#1}`),Z(`\\tealA`,`\\textcolor{##94fff5}{#1}`),Z(`\\tealB`,`\\textcolor{##26edd5}{#1}`),Z(`\\tealC`,`\\textcolor{##01d1c1}{#1}`),Z(`\\tealD`,`\\textcolor{##01a995}{#1}`),Z(`\\tealE`,`\\textcolor{##208170}{#1}`),Z(`\\greenA`,`\\textcolor{##b6ffb0}{#1}`),Z(`\\greenB`,`\\textcolor{##8af281}{#1}`),Z(`\\greenC`,`\\textcolor{##74cf70}{#1}`),Z(`\\greenD`,`\\textcolor{##1fab54}{#1}`),Z(`\\greenE`,`\\textcolor{##0d923f}{#1}`),Z(`\\goldA`,`\\textcolor{##ffd0a9}{#1}`),Z(`\\goldB`,`\\textcolor{##ffbb71}{#1}`),Z(`\\goldC`,`\\textcolor{##ff9c39}{#1}`),Z(`\\goldD`,`\\textcolor{##e07d10}{#1}`),Z(`\\goldE`,`\\textcolor{##a75a05}{#1}`),Z(`\\redA`,`\\textcolor{##fca9a9}{#1}`),Z(`\\redB`,`\\textcolor{##ff8482}{#1}`),Z(`\\redC`,`\\textcolor{##f9685d}{#1}`),Z(`\\redD`,`\\textcolor{##e84d39}{#1}`),Z(`\\redE`,`\\textcolor{##bc2612}{#1}`),Z(`\\maroonA`,`\\textcolor{##ffbde0}{#1}`),Z(`\\maroonB`,`\\textcolor{##ff92c6}{#1}`),Z(`\\maroonC`,`\\textcolor{##ed5fa6}{#1}`),Z(`\\maroonD`,`\\textcolor{##ca337c}{#1}`),Z(`\\maroonE`,`\\textcolor{##9e034e}{#1}`),Z(`\\purpleA`,`\\textcolor{##ddd7ff}{#1}`),Z(`\\purpleB`,`\\textcolor{##c6b9fc}{#1}`),Z(`\\purpleC`,`\\textcolor{##aa87ff}{#1}`),Z(`\\purpleD`,`\\textcolor{##7854ab}{#1}`),Z(`\\purpleE`,`\\textcolor{##543b78}{#1}`),Z(`\\mintA`,`\\textcolor{##f5f9e8}{#1}`),Z(`\\mintB`,`\\textcolor{##edf2df}{#1}`),Z(`\\mintC`,`\\textcolor{##e0e5cc}{#1}`),Z(`\\grayA`,`\\textcolor{##f6f7f7}{#1}`),Z(`\\grayB`,`\\textcolor{##f0f1f2}{#1}`),Z(`\\grayC`,`\\textcolor{##e3e5e6}{#1}`),Z(`\\grayD`,`\\textcolor{##d6d8da}{#1}`),Z(`\\grayE`,`\\textcolor{##babec2}{#1}`),Z(`\\grayF`,`\\textcolor{##888d93}{#1}`),Z(`\\grayG`,`\\textcolor{##626569}{#1}`),Z(`\\grayH`,`\\textcolor{##3b3e40}{#1}`),Z(`\\grayI`,`\\textcolor{##21242c}{#1}`),Z(`\\kaBlue`,`\\textcolor{##314453}{#1}`),Z(`\\kaGreen`,`\\textcolor{##71B307}{#1}`);var Gl={"^":!0,_:!0,"\\limits":!0,"\\nolimits":!0},Kl=class{constructor(e,t,n){this.settings=void 0,this.expansionCount=void 0,this.lexer=void 0,this.macros=void 0,this.stack=void 0,this.mode=void 0,this.settings=t,this.expansionCount=0,this.feed(e),this.macros=new Il(Ll,t.macros),this.mode=n,this.stack=[]}feed(e){this.lexer=new Fl(e,this.settings)}switchMode(e){this.mode=e}beginGroup(){this.macros.beginGroup()}endGroup(){this.macros.endGroup()}endGroups(){this.macros.endGroups()}future(){return this.stack.length===0&&this.pushToken(this.lexer.lex()),this.stack[this.stack.length-1]}popToken(){return this.future(),this.stack.pop()}pushToken(e){this.stack.push(e)}pushTokens(e){this.stack.push(...e)}scanArgument(e){var t,n,r;if(e){if(this.consumeSpaces(),this.future().text!==`[`)return null;t=this.popToken();var i=this.consumeArg([`]`]);r=i.tokens,n=i.end}else{var a=this.consumeArg();r=a.tokens,t=a.start,n=a.end}return this.pushToken(new Fc(`EOF`,n.loc)),this.pushTokens(r),new Fc(``,Pc.range(t,n))}consumeSpaces(){for(;this.future().text===` `;)this.stack.pop()}consumeArg(e){var t=[],n=e&&e.length>0;n||this.consumeSpaces();var r=this.future(),i,a=0,o=0;do{if(i=this.popToken(),t.push(i),i.text===`{`)++a;else if(i.text===`}`){if(--a,a===-1)throw new N(`Extra }`,i)}else if(i.text===`EOF`)throw new N(`Unexpected end of input in a macro argument, expected '`+(e&&n?e[o]:`}`)+`'`,i);if(e&&n){if((a===0||a===1&&e[o]===`{`)&&i.text===e[o]){if(++o,o===e.length){t.splice(-o,o);break}}else o=0}}while(a!==0||n);return r.text===`{`&&t[t.length-1].text===`}`&&(t.pop(),t.shift()),t.reverse(),{tokens:t,start:r,end:i}}consumeArgs(e,t){if(t){if(t.length!==e+1)throw new N(`The length of delimiters doesn't match the number of args!`);for(var n=t[0],r=0;r<n.length;r++){var i=this.popToken();if(n[r]!==i.text)throw new N(`Use of the macro doesn't match its definition`,i)}}for(var a=[],o=0;o<e;o++)a.push(this.consumeArg(t&&t[o+1]).tokens);return a}countExpansion(e){if(this.expansionCount+=e,this.expansionCount>this.settings.maxExpand)throw new N(`Too many expansions: infinite loop or need to increase maxExpand setting`)}expandOnce(e){var t=this.popToken(),n=t.text,r=t.noexpand?null:this._getExpansion(n);if(r==null||e&&r.unexpandable){if(e&&r==null&&n[0]===`\\`&&!this.isDefined(n))throw new N(`Undefined control sequence: `+n);return this.pushToken(t),!1}this.countExpansion(1);var i=r.tokens,a=this.consumeArgs(r.numArgs,r.delimiters);if(r.numArgs){i=i.slice();for(var o=i.length-1;o>=0;--o){var s=i[o];if(s.text===`#`){if(o===0)throw new N(`Incomplete placeholder at end of macro body`,s);if(s=i[--o],s.text===`#`)i.splice(o+1,1);else if(/^[1-9]$/.test(s.text))i.splice(o,2,...a[s.text-1]);else throw new N(`Not a valid argument number`,s)}}}return this.pushTokens(i),i.length}expandAfterFuture(){return this.expandOnce(),this.future()}expandNextToken(){for(;;)if(this.expandOnce()===!1){var e=this.stack.pop();return e.treatAsRelax&&(e.text=`\\relax`),e}}expandMacro(e){return this.macros.has(e)?this.expandTokens([new Fc(e)]):void 0}expandTokens(e){var t=[],n=this.stack.length;for(this.pushTokens(e);this.stack.length>n;)if(this.expandOnce(!0)===!1){var r=this.stack.pop();r.treatAsRelax&&=(r.noexpand=!1,!1),t.push(r)}return this.countExpansion(t.length),t}expandMacroAsText(e){var t=this.expandMacro(e);return t&&t.map(e=>e.text).join(``)}_getExpansion(e){var t=this.macros.get(e);if(t==null)return t;if(e.length===1){var n=this.lexer.catcodes[e];if(n!=null&&n!==13)return}var r=typeof t==`function`?t(this):t;if(typeof r==`string`){var i=0;if(r.includes(`#`))for(var a=r.replace(/##/g,``);a.includes(`#`+(i+1));)++i;for(var o=new Fl(r,this.settings),s=[],c=o.lex();c.text!==`EOF`;)s.push(c),c=o.lex();return s.reverse(),{tokens:s,numArgs:i}}return r}isDefined(e){return this.macros.has(e)||Object.prototype.hasOwnProperty.call(El,e)||Object.prototype.hasOwnProperty.call(ba.math,e)||Object.prototype.hasOwnProperty.call(ba.text,e)||Object.prototype.hasOwnProperty.call(Gl,e)}isExpandable(e){var t=this.macros.get(e);return t==null?Object.prototype.hasOwnProperty.call(El,e)&&!El[e].primitive:typeof t==`string`||typeof t==`function`||!t.unexpandable}},ql=/^[₊₋₌₍₎₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓᵦᵧᵨᵩᵪ]/,Jl=Object.freeze({"₊":`+`,"₋":`-`,"₌":`=`,"₍":`(`,"₎":`)`,"₀":`0`,"₁":`1`,"₂":`2`,"₃":`3`,"₄":`4`,"₅":`5`,"₆":`6`,"₇":`7`,"₈":`8`,"₉":`9`,ₐ:`a`,ₑ:`e`,ₕ:`h`,ᵢ:`i`,ⱼ:`j`,ₖ:`k`,ₗ:`l`,ₘ:`m`,ₙ:`n`,ₒ:`o`,ₚ:`p`,ᵣ:`r`,ₛ:`s`,ₜ:`t`,ᵤ:`u`,ᵥ:`v`,ₓ:`x`,ᵦ:`β`,ᵧ:`γ`,ᵨ:`ρ`,ᵩ:`ϕ`,ᵪ:`χ`,"⁺":`+`,"⁻":`-`,"⁼":`=`,"⁽":`(`,"⁾":`)`,"⁰":`0`,"¹":`1`,"²":`2`,"³":`3`,"⁴":`4`,"⁵":`5`,"⁶":`6`,"⁷":`7`,"⁸":`8`,"⁹":`9`,ᴬ:`A`,ᴮ:`B`,ᴰ:`D`,ᴱ:`E`,ᴳ:`G`,ᴴ:`H`,ᴵ:`I`,ᴶ:`J`,ᴷ:`K`,ᴸ:`L`,ᴹ:`M`,ᴺ:`N`,ᴼ:`O`,ᴾ:`P`,ᴿ:`R`,ᵀ:`T`,ᵁ:`U`,ⱽ:`V`,ᵂ:`W`,ᵃ:`a`,ᵇ:`b`,ᶜ:`c`,ᵈ:`d`,ᵉ:`e`,ᶠ:`f`,ᵍ:`g`,ʰ:`h`,ⁱ:`i`,ʲ:`j`,ᵏ:`k`,ˡ:`l`,ᵐ:`m`,ⁿ:`n`,ᵒ:`o`,ᵖ:`p`,ʳ:`r`,ˢ:`s`,ᵗ:`t`,ᵘ:`u`,ᵛ:`v`,ʷ:`w`,ˣ:`x`,ʸ:`y`,ᶻ:`z`,ᵝ:`β`,ᵞ:`γ`,ᵟ:`δ`,ᵠ:`ϕ`,ᵡ:`χ`,ᶿ:`θ`}),Yl={"́":{text:`\\'`,math:`\\acute`},"̀":{text:"\\`",math:`\\grave`},"̈":{text:`\\"`,math:`\\ddot`},"̃":{text:`\\~`,math:`\\tilde`},"̄":{text:`\\=`,math:`\\bar`},"̆":{text:`\\u`,math:`\\breve`},"̌":{text:`\\v`,math:`\\check`},"̂":{text:`\\^`,math:`\\hat`},"̇":{text:`\\.`,math:`\\dot`},"̊":{text:`\\r`,math:`\\mathring`},"̋":{text:`\\H`},"̧":{text:`\\c`}},Xl={á:`á`,à:`à`,ä:`ä`,ǟ:`ǟ`,ã:`ã`,ā:`ā`,ă:`ă`,ắ:`ắ`,ằ:`ằ`,ẵ:`ẵ`,ǎ:`ǎ`,â:`â`,ấ:`ấ`,ầ:`ầ`,ẫ:`ẫ`,ȧ:`ȧ`,ǡ:`ǡ`,å:`å`,ǻ:`ǻ`,ḃ:`ḃ`,ć:`ć`,ḉ:`ḉ`,č:`č`,ĉ:`ĉ`,ċ:`ċ`,ç:`ç`,ď:`ď`,ḋ:`ḋ`,ḑ:`ḑ`,é:`é`,è:`è`,ë:`ë`,ẽ:`ẽ`,ē:`ē`,ḗ:`ḗ`,ḕ:`ḕ`,ĕ:`ĕ`,ḝ:`ḝ`,ě:`ě`,ê:`ê`,ế:`ế`,ề:`ề`,ễ:`ễ`,ė:`ė`,ȩ:`ȩ`,ḟ:`ḟ`,ǵ:`ǵ`,ḡ:`ḡ`,ğ:`ğ`,ǧ:`ǧ`,ĝ:`ĝ`,ġ:`ġ`,ģ:`ģ`,ḧ:`ḧ`,ȟ:`ȟ`,ĥ:`ĥ`,ḣ:`ḣ`,ḩ:`ḩ`,í:`í`,ì:`ì`,ï:`ï`,ḯ:`ḯ`,ĩ:`ĩ`,ī:`ī`,ĭ:`ĭ`,ǐ:`ǐ`,î:`î`,ǰ:`ǰ`,ĵ:`ĵ`,ḱ:`ḱ`,ǩ:`ǩ`,ķ:`ķ`,ĺ:`ĺ`,ľ:`ľ`,ļ:`ļ`,ḿ:`ḿ`,ṁ:`ṁ`,ń:`ń`,ǹ:`ǹ`,ñ:`ñ`,ň:`ň`,ṅ:`ṅ`,ņ:`ņ`,ó:`ó`,ò:`ò`,ö:`ö`,ȫ:`ȫ`,õ:`õ`,ṍ:`ṍ`,ṏ:`ṏ`,ȭ:`ȭ`,ō:`ō`,ṓ:`ṓ`,ṑ:`ṑ`,ŏ:`ŏ`,ǒ:`ǒ`,ô:`ô`,ố:`ố`,ồ:`ồ`,ỗ:`ỗ`,ȯ:`ȯ`,ȱ:`ȱ`,ő:`ő`,ṕ:`ṕ`,ṗ:`ṗ`,ŕ:`ŕ`,ř:`ř`,ṙ:`ṙ`,ŗ:`ŗ`,ś:`ś`,ṥ:`ṥ`,š:`š`,ṧ:`ṧ`,ŝ:`ŝ`,ṡ:`ṡ`,ş:`ş`,ẗ:`ẗ`,ť:`ť`,ṫ:`ṫ`,ţ:`ţ`,ú:`ú`,ù:`ù`,ü:`ü`,ǘ:`ǘ`,ǜ:`ǜ`,ǖ:`ǖ`,ǚ:`ǚ`,ũ:`ũ`,ṹ:`ṹ`,ū:`ū`,ṻ:`ṻ`,ŭ:`ŭ`,ǔ:`ǔ`,û:`û`,ů:`ů`,ű:`ű`,ṽ:`ṽ`,ẃ:`ẃ`,ẁ:`ẁ`,ẅ:`ẅ`,ŵ:`ŵ`,ẇ:`ẇ`,ẘ:`ẘ`,ẍ:`ẍ`,ẋ:`ẋ`,ý:`ý`,ỳ:`ỳ`,ÿ:`ÿ`,ỹ:`ỹ`,ȳ:`ȳ`,ŷ:`ŷ`,ẏ:`ẏ`,ẙ:`ẙ`,ź:`ź`,ž:`ž`,ẑ:`ẑ`,ż:`ż`,Á:`Á`,À:`À`,Ä:`Ä`,Ǟ:`Ǟ`,Ã:`Ã`,Ā:`Ā`,Ă:`Ă`,Ắ:`Ắ`,Ằ:`Ằ`,Ẵ:`Ẵ`,Ǎ:`Ǎ`,Â:`Â`,Ấ:`Ấ`,Ầ:`Ầ`,Ẫ:`Ẫ`,Ȧ:`Ȧ`,Ǡ:`Ǡ`,Å:`Å`,Ǻ:`Ǻ`,Ḃ:`Ḃ`,Ć:`Ć`,Ḉ:`Ḉ`,Č:`Č`,Ĉ:`Ĉ`,Ċ:`Ċ`,Ç:`Ç`,Ď:`Ď`,Ḋ:`Ḋ`,Ḑ:`Ḑ`,É:`É`,È:`È`,Ë:`Ë`,Ẽ:`Ẽ`,Ē:`Ē`,Ḗ:`Ḗ`,Ḕ:`Ḕ`,Ĕ:`Ĕ`,Ḝ:`Ḝ`,Ě:`Ě`,Ê:`Ê`,Ế:`Ế`,Ề:`Ề`,Ễ:`Ễ`,Ė:`Ė`,Ȩ:`Ȩ`,Ḟ:`Ḟ`,Ǵ:`Ǵ`,Ḡ:`Ḡ`,Ğ:`Ğ`,Ǧ:`Ǧ`,Ĝ:`Ĝ`,Ġ:`Ġ`,Ģ:`Ģ`,Ḧ:`Ḧ`,Ȟ:`Ȟ`,Ĥ:`Ĥ`,Ḣ:`Ḣ`,Ḩ:`Ḩ`,Í:`Í`,Ì:`Ì`,Ï:`Ï`,Ḯ:`Ḯ`,Ĩ:`Ĩ`,Ī:`Ī`,Ĭ:`Ĭ`,Ǐ:`Ǐ`,Î:`Î`,İ:`İ`,Ĵ:`Ĵ`,Ḱ:`Ḱ`,Ǩ:`Ǩ`,Ķ:`Ķ`,Ĺ:`Ĺ`,Ľ:`Ľ`,Ļ:`Ļ`,Ḿ:`Ḿ`,Ṁ:`Ṁ`,Ń:`Ń`,Ǹ:`Ǹ`,Ñ:`Ñ`,Ň:`Ň`,Ṅ:`Ṅ`,Ņ:`Ņ`,Ó:`Ó`,Ò:`Ò`,Ö:`Ö`,Ȫ:`Ȫ`,Õ:`Õ`,Ṍ:`Ṍ`,Ṏ:`Ṏ`,Ȭ:`Ȭ`,Ō:`Ō`,Ṓ:`Ṓ`,Ṑ:`Ṑ`,Ŏ:`Ŏ`,Ǒ:`Ǒ`,Ô:`Ô`,Ố:`Ố`,Ồ:`Ồ`,Ỗ:`Ỗ`,Ȯ:`Ȯ`,Ȱ:`Ȱ`,Ő:`Ő`,Ṕ:`Ṕ`,Ṗ:`Ṗ`,Ŕ:`Ŕ`,Ř:`Ř`,Ṙ:`Ṙ`,Ŗ:`Ŗ`,Ś:`Ś`,Ṥ:`Ṥ`,Š:`Š`,Ṧ:`Ṧ`,Ŝ:`Ŝ`,Ṡ:`Ṡ`,Ş:`Ş`,Ť:`Ť`,Ṫ:`Ṫ`,Ţ:`Ţ`,Ú:`Ú`,Ù:`Ù`,Ü:`Ü`,Ǘ:`Ǘ`,Ǜ:`Ǜ`,Ǖ:`Ǖ`,Ǚ:`Ǚ`,Ũ:`Ũ`,Ṹ:`Ṹ`,Ū:`Ū`,Ṻ:`Ṻ`,Ŭ:`Ŭ`,Ǔ:`Ǔ`,Û:`Û`,Ů:`Ů`,Ű:`Ű`,Ṽ:`Ṽ`,Ẃ:`Ẃ`,Ẁ:`Ẁ`,Ẅ:`Ẅ`,Ŵ:`Ŵ`,Ẇ:`Ẇ`,Ẍ:`Ẍ`,Ẋ:`Ẋ`,Ý:`Ý`,Ỳ:`Ỳ`,Ÿ:`Ÿ`,Ỹ:`Ỹ`,Ȳ:`Ȳ`,Ŷ:`Ŷ`,Ẏ:`Ẏ`,Ź:`Ź`,Ž:`Ž`,Ẑ:`Ẑ`,Ż:`Ż`,ά:`ά`,ὰ:`ὰ`,ᾱ:`ᾱ`,ᾰ:`ᾰ`,έ:`έ`,ὲ:`ὲ`,ή:`ή`,ὴ:`ὴ`,ί:`ί`,ὶ:`ὶ`,ϊ:`ϊ`,ΐ:`ΐ`,ῒ:`ῒ`,ῑ:`ῑ`,ῐ:`ῐ`,ό:`ό`,ὸ:`ὸ`,ύ:`ύ`,ὺ:`ὺ`,ϋ:`ϋ`,ΰ:`ΰ`,ῢ:`ῢ`,ῡ:`ῡ`,ῠ:`ῠ`,ώ:`ώ`,ὼ:`ὼ`,Ύ:`Ύ`,Ὺ:`Ὺ`,Ϋ:`Ϋ`,Ῡ:`Ῡ`,Ῠ:`Ῠ`,Ώ:`Ώ`,Ὼ:`Ὼ`},Zl=class e{constructor(e,t){this.mode=void 0,this.gullet=void 0,this.settings=void 0,this.leftrightDepth=void 0,this.nextToken=void 0,this.mode=`math`,this.gullet=new Kl(e,t,this.mode),this.settings=t,this.leftrightDepth=0,this.nextToken=null}expect(e,t){if(t===void 0&&(t=!0),this.fetch().text!==e)throw new N(`Expected '`+e+`', got '`+this.fetch().text+`'`,this.fetch());t&&this.consume()}consume(){this.nextToken=null}fetch(){return this.nextToken??=this.gullet.expandNextToken(),this.nextToken}switchMode(e){this.mode=e,this.gullet.switchMode(e)}parse(){this.settings.globalGroup||this.gullet.beginGroup(),this.settings.colorIsTextColor&&this.gullet.macros.set(`\\color`,`\\textcolor`);try{var e=this.parseExpression(!1);return this.expect(`EOF`),this.settings.globalGroup||this.gullet.endGroup(),e}finally{this.gullet.endGroups()}}subparse(e){var t=this.nextToken;this.consume(),this.gullet.pushToken(new Fc(`}`)),this.gullet.pushTokens(e);var n=this.parseExpression(!1);return this.expect(`}`),this.nextToken=t,n}parseExpression(t,n){for(var r=[];;){this.mode===`math`&&this.consumeSpaces();var i=this.fetch();if(e.endOfExpression.has(i.text)||n&&i.text===n||t&&El[i.text]&&El[i.text].infix)break;var a=this.parseAtom(n);if(!a)break;a.type!==`internal`&&r.push(a)}return this.mode===`text`&&this.formLigatures(r),this.handleInfixNodes(r)}handleInfixNodes(e){for(var t=-1,n,r=0;r<e.length;r++){var i=e[r];if(i.type===`infix`){if(t!==-1)throw new N(`only one infix operator per group`,i.token);t=r,n=i.replaceWith}}if(t!==-1&&n){var a,o,s=e.slice(0,t),c=e.slice(t+1);return a=s.length===1&&s[0].type===`ordgroup`?s[0]:{type:`ordgroup`,mode:this.mode,body:s},o=c.length===1&&c[0].type===`ordgroup`?c[0]:{type:`ordgroup`,mode:this.mode,body:c},[n===`\\\\abovefrac`?this.callFunction(n,[a,e[t],o],[]):this.callFunction(n,[a,o],[])]}return e}handleSupSubscript(e){var t=this.fetch(),n=t.text;this.consume(),this.consumeSpaces();var r;do r=this.parseGroup(e);while(r?.type===`internal`);if(!r)throw new N(`Expected group after '`+n+`'`,t);return r}formatUnsupportedCmd(e){for(var t=[],n=0;n<e.length;n++)t.push({type:`textord`,mode:`text`,text:e[n]});var r={type:`text`,mode:this.mode,body:t};return{type:`color`,mode:this.mode,color:this.settings.errorColor,body:[r]}}parseAtom(e){var t=this.parseGroup(`atom`,e);if(t?.type===`internal`||this.mode===`text`)return t;for(var n,r;;){this.consumeSpaces();var i=this.fetch();if(i.text===`\\limits`||i.text===`\\nolimits`){if(t&&t.type===`op`)t.limits=i.text===`\\limits`,t.alwaysHandleSupSub=!0;else if(t&&t.type===`operatorname`)t.alwaysHandleSupSub&&(t.limits=i.text===`\\limits`);else throw new N(`Limit controls must follow a math operator`,i);this.consume()}else if(i.text===`^`){if(n)throw new N(`Double superscript`,i);n=this.handleSupSubscript(`superscript`)}else if(i.text===`_`){if(r)throw new N(`Double subscript`,i);r=this.handleSupSubscript(`subscript`)}else if(i.text===`'`){if(n)throw new N(`Double superscript`,i);var a={type:`textord`,mode:this.mode,text:`\\prime`},o=[a];for(this.consume();this.fetch().text===`'`;)o.push(a),this.consume();this.fetch().text===`^`&&o.push(this.handleSupSubscript(`superscript`)),n={type:`ordgroup`,mode:this.mode,body:o}}else if(Jl[i.text]){var s=ql.test(i.text),c=[];for(c.push(new Fc(Jl[i.text])),this.consume();;){var l=this.fetch().text;if(!Jl[l]||ql.test(l)!==s)break;c.unshift(new Fc(Jl[l])),this.consume()}var u=this.subparse(c);s?r={type:`ordgroup`,mode:`math`,body:u}:n={type:`ordgroup`,mode:`math`,body:u}}else break}return n&&r?{type:`supsub`,mode:this.mode,base:t,sup:n,sub:r}:n?{type:`supsub`,mode:this.mode,base:t,sup:n}:r?{type:`supsub`,mode:this.mode,base:t,sub:r}:t}parseFunction(e,t){var n=this.fetch(),r=n.text,i=El[r];if(!i)return null;if(this.consume(),t&&t!==`atom`&&!i.allowedInArgument)throw new N(`Got function '`+r+`' with no arguments`+(t?` as `+t:``),n);if(this.mode===`text`&&!i.allowedInText)throw new N(`Can't use function '`+r+`' in text mode`,n);if(this.mode===`math`&&i.allowedInMath===!1)throw new N(`Can't use function '`+r+`' in math mode`,n);var a=this.parseArguments(r,i),o=a.args,s=a.optArgs;return this.callFunction(r,o,s,n,e)}callFunction(e,t,n,r,i){var a={funcName:e,parser:this,token:r,breakOnTokenText:i},o=El[e];if(o&&o.handler)return o.handler(a,t,n);throw new N(`No function handler for `+e)}parseArguments(e,t){var n=t.numOptionalArgs??0,r=t.numArgs+n;if(r===0)return{args:[],optArgs:[]};for(var i=[],a=[],o=0;o<r;o++){var s=t.argTypes?.[o],c=o<n;(`primitive`in t&&t.primitive&&s==null||t.type===`sqrt`&&o===1&&a[0]==null)&&(s=`primitive`);var l=this.parseGroupOfType(`argument to '`+e+`'`,s,c);if(c)a.push(l);else if(l!=null)i.push(l);else throw new N(`Null argument, please report this as a bug`)}return{args:i,optArgs:a}}parseGroupOfType(e,t,n){switch(t){case`color`:return this.parseColorGroup(n);case`size`:return this.parseSizeGroup(n);case`url`:return this.parseUrlGroup(n);case`math`:case`text`:return this.parseArgumentGroup(n,t);case`hbox`:var r=this.parseArgumentGroup(n,`text`);return r==null?null:{type:`styling`,mode:r.mode,body:[r],style:`text`,resetFont:!0};case`raw`:this.gullet.consumeSpaces();var i=this.gullet.lexer.catcodes[`%`];this.gullet.lexer.setCatcode(`%`,12);var a=this.parseStringGroup(n);return this.gullet.lexer.setCatcode(`%`,i),a==null?null:{type:`raw`,mode:`text`,string:a.text};case`primitive`:if(n)throw new N(`A primitive argument cannot be optional`);var o=this.parseGroup(e);if(o==null)throw new N(`Expected group as `+e,this.fetch());return o;case`original`:case void 0:return this.parseArgumentGroup(n);default:throw new N(`Unknown group type as `+e,this.fetch())}}consumeSpaces(){for(;this.fetch().text===` `;)this.consume()}parseStringGroup(e){var t=this.gullet.scanArgument(e);if(t==null)return null;for(var n=``,r;(r=this.fetch()).text!==`EOF`;)n+=r.text,this.consume();return this.consume(),t.text=n,t}parseRegexGroup(e,t){for(var n=this.fetch(),r=n,i=``,a;(a=this.fetch()).text!==`EOF`&&e.test(i+a.text);)r=a,i+=r.text,this.consume();if(i===``)throw new N(`Invalid `+t+`: '`+n.text+`'`,n);return n.range(r,i)}parseColorGroup(e){var t=this.parseStringGroup(e);if(t==null)return null;var n=/^(#[a-f0-9]{3,4}|#[a-f0-9]{6}|#[a-f0-9]{8}|[a-f0-9]{6}|[a-z]+)$/i.exec(t.text);if(!n)throw new N(`Invalid color: '`+t.text+`'`,t);var r=n[0];return/^[0-9a-f]{6}$/i.test(r)&&(r=`#`+r),{type:`color-token`,mode:this.mode,color:r}}parseSizeGroup(e){var t,n=!1;if(this.gullet.consumeSpaces(),t=!e&&this.gullet.future().text!==`{`?this.parseRegexGroup(/^[-+]? *(?:$|\d+|\d+\.\d*|\.\d*) *[a-z]{0,2} *$/,`size`):this.parseStringGroup(e),!t)return null;!e&&t.text.length===0&&(t.text=`0pt`,n=!0);var r=/([-+]?) *(\d+(?:\.\d*)?|\.\d+) *([a-z]{2})/.exec(t.text);if(!r)throw new N(`Invalid size: '`+t.text+`'`,t);var i={number:+(r[1]+r[2]),unit:r[3]};if(!Ji(i))throw new N(`Invalid unit: '`+i.unit+`'`,t);return{type:`size`,mode:this.mode,value:i,isBlank:n}}parseUrlGroup(e){var t=this.gullet.lexer.catcodes[`%`],n=this.gullet.lexer.catcodes[`~`];this.gullet.lexer.setCatcode(`%`,13),this.gullet.lexer.setCatcode(`~`,12);var r=this.parseStringGroup(e);if(this.gullet.lexer.setCatcode(`%`,t),this.gullet.lexer.setCatcode(`~`,n),r==null)return null;var i=r.text.replace(/\\([#$%&~_^{}])/g,`$1`);return{type:`url`,mode:this.mode,url:i}}parseArgumentGroup(e,t){var n=this.gullet.scanArgument(e);if(n==null)return null;var r=this.mode;t&&this.switchMode(t),this.gullet.beginGroup();var i=this.parseExpression(!1,`EOF`);this.expect(`EOF`),this.gullet.endGroup();var a={type:`ordgroup`,mode:this.mode,loc:n.loc,body:i};return t&&this.switchMode(r),a}parseGroup(e,t){var n=this.fetch(),r=n.text,i;if(r===`{`||r===`\\begingroup`){this.consume();var a=r===`{`?`}`:`\\endgroup`;this.gullet.beginGroup();var o=this.parseExpression(!1,a),s=this.fetch();this.expect(a),this.gullet.endGroup(),i={type:`ordgroup`,mode:this.mode,loc:Pc.range(n,s),body:o,semisimple:r===`\\begingroup`||void 0}}else if(i=this.parseFunction(t,e)||this.parseSymbol(),i==null&&r[0]===`\\`&&!Object.prototype.hasOwnProperty.call(Gl,r)){if(this.settings.throwOnError)throw new N(`Undefined control sequence: `+r,n);i=this.formatUnsupportedCmd(r),this.consume()}return i}formLigatures(e){for(var t=e.length-1,n=0;n<t;++n){var r=e[n];if(r.type===`textord`){var i=r.text,a=e[n+1];if(a&&a.type===`textord`){if(i===`-`&&a.text===`-`){var o=e[n+2];n+1<t&&o&&o.type===`textord`&&o.text===`-`?(e.splice(n,3,{type:`textord`,mode:`text`,loc:Pc.range(r,o),text:`---`}),t-=2):(e.splice(n,2,{type:`textord`,mode:`text`,loc:Pc.range(r,a),text:`--`}),--t)}(i===`'`||i==="`")&&a.text===i&&(e.splice(n,2,{type:`textord`,mode:`text`,loc:Pc.range(r,a),text:i+i}),--t)}}}}parseSymbol(){var e=this.fetch(),t=e.text;if(/^\\verb[^a-zA-Z]/.test(t)){this.consume();var n=t.slice(5),r=n.charAt(0)===`*`;if(r&&(n=n.slice(1)),n.length<2||n.charAt(0)!==n.slice(-1))throw new N(`\\verb assertion failed --
                    please report what input caused this bug`);return n=n.slice(1,-1),{type:`verb`,mode:`text`,body:n,star:r}}Object.prototype.hasOwnProperty.call(Xl,t[0])&&!ba[this.mode][t[0]]&&(this.settings.strict&&this.mode===`math`&&oo({strict:this.settings.strict,errorCode:`unicodeTextInMathMode`,errorMsg:`Accented Unicode text character "`+t[0]+`" used in math mode`,report:!0,token:e}),t=Xl[t[0]]+t.slice(1));var i=Nl.exec(t);i&&(t=t.substring(0,i.index),t===`i`?t=`ı`:t===`j`&&(t=`ȷ`));var a;if(ba[this.mode][t]){this.settings.strict&&this.mode===`math`&&Ha.includes(t)&&oo({strict:this.settings.strict,errorCode:`unicodeTextInMathMode`,errorMsg:`Latin-1/Unicode text character "`+t[0]+`" used in math mode`,report:!0,token:e});var o=ba[this.mode][t].group,s=Pc.range(e);a=ks(o)?{type:`atom`,mode:this.mode,family:o,loc:s,text:t}:{type:o,mode:this.mode,loc:s,text:t}}else if(t.charCodeAt(0)>=128)this.settings.strict&&(Ai(t.charCodeAt(0))?this.mode===`math`&&oo({strict:this.settings.strict,errorCode:`unicodeTextInMathMode`,errorMsg:`Unicode text character "`+t[0]+`" used in math mode`,report:!0,token:e}):oo({strict:this.settings.strict,errorCode:`unknownSymbol`,errorMsg:`Unrecognized Unicode character "`+t[0]+`"`+(` (`+t.charCodeAt(0)+`)`),report:!0,token:e})),a={type:`textord`,mode:`text`,loc:Pc.range(e),text:t};else return null;if(this.consume(),i)for(var c=0;c<i[0].length;c++){var l=i[0][c];if(!Yl[l])throw new N(`Unknown accent ' `+l+`'`,e);var u=Yl[l][this.mode]||Yl[l].text;if(!u)throw new N(`Accent `+l+` unsupported in `+this.mode+` mode`,e);a={type:`accent`,mode:this.mode,loc:Pc.range(e),label:u,isStretchy:!1,isShifty:!0,base:a}}return a}};Zl.endOfExpression=new Set([`}`,`\\endgroup`,`\\end`,`\\right`,`&`]);var Ql=function(e,t){if(!(typeof e==`string`||e instanceof String))throw TypeError(`KaTeX can only parse string typed expression`);var n=new Zl(e,t);delete n.gullet.macros.current[`\\df@tag`];var r=n.parse();if(delete n.gullet.macros.current[`\\current@color`],delete n.gullet.macros.current[`\\color`],n.gullet.macros.get(`\\df@tag`)){if(!t.displayMode)throw new N(`\\tag works only in display equations`);r=[{type:`tag`,mode:`text`,body:r,tag:n.subparse([new Fc(`\\df@tag`)])}]}return r},$l=function(e,t,n){t.textContent=``;var r=ru(e,n).toNode();t.appendChild(r)};typeof document<`u`&&document.compatMode!==`CSS1Compat`&&(typeof console<`u`&&console.warn(`Warning: KaTeX doesn't work in quirks mode. Make sure your website has a suitable doctype.`),$l=function(){throw new N(`KaTeX doesn't work in quirks mode.`)});var eu=function(e,t){return ru(e,t).toMarkup()},tu=function(e,t){return Ql(e,new ui(t))},nu=function(e,t,n){if(n.throwOnError||!(e instanceof N))throw e;var r=K([`katex-error`],[new oa(t)]);return r.setAttribute(`title`,e.toString()),r.setAttribute(`style`,`color:`+n.errorColor),r},ru=function(e,t){var n=new ui(t);try{return _s(Ql(e,n),e,n)}catch(t){return nu(t,e,n)}},iu={version:`0.19.1`,render:$l,renderToString:eu,ParseError:N,SETTINGS_SCHEMA:oi,__parse:tu,__renderToDomTree:ru,__renderToHTMLTree:function(e,t){var n=new ui(t);try{return vs(Ql(e,n),n)}catch(t){return nu(t,e,n)}},__setFontMetrics:ga,__defineSymbol:I,__defineFunction:q,__defineMacro:Z,__domTree:{Span:na,Anchor:ra,SymbolNode:oa,SvgNode:sa,PathNode:ca,LineNode:la}},au=n(t(((e,t)=>{function n(e){return e instanceof Map?e.clear=e.delete=e.set=function(){throw Error(`map is read-only`)}:e instanceof Set&&(e.add=e.clear=e.delete=function(){throw Error(`set is read-only`)}),Object.freeze(e),Object.getOwnPropertyNames(e).forEach(t=>{let r=e[t],i=typeof r;i!==`object`&&i!==`function`||Object.isFrozen(r)||n(r)}),e}var r=class{constructor(e){e.data===void 0&&(e.data={}),this.data=e.data,this.isMatchIgnored=!1}ignoreMatch(){this.isMatchIgnored=!0}};function i(e){return e.replace(/&/g,`&amp;`).replace(/</g,`&lt;`).replace(/>/g,`&gt;`).replace(/"/g,`&quot;`).replace(/'/g,`&#x27;`)}function a(e,...t){let n=Object.create(null);for(let t in e)n[t]=e[t];return t.forEach(function(e){for(let t in e)n[t]=e[t]}),n}var o=`</span>`,s=e=>!!e.scope,c=(e,{prefix:t})=>{if(e.startsWith(`language:`))return e.replace(`language:`,`language-`);if(e.includes(`.`)){let n=e.split(`.`);return[`${t}${n.shift()}`,...n.map((e,t)=>`${e}${`_`.repeat(t+1)}`)].join(` `)}return`${t}${e}`},l=class{constructor(e,t){this.buffer=``,this.classPrefix=t.classPrefix,e.walk(this)}addText(e){this.buffer+=i(e)}openNode(e){if(!s(e))return;let t=c(e.scope,{prefix:this.classPrefix});this.span(t)}closeNode(e){s(e)&&(this.buffer+=o)}value(){return this.buffer}span(e){this.buffer+=`<span class="${e}">`}},u=(e={})=>{let t={children:[]};return Object.assign(t,e),t},d=class e{constructor(){this.rootNode=u(),this.stack=[this.rootNode]}get top(){return this.stack[this.stack.length-1]}get root(){return this.rootNode}add(e){this.top.children.push(e)}openNode(e){let t=u({scope:e});this.add(t),this.stack.push(t)}closeNode(){if(this.stack.length>1)return this.stack.pop()}closeAllNodes(){for(;this.closeNode(););}toJSON(){return JSON.stringify(this.rootNode,null,4)}walk(e){return this.constructor._walk(e,this.rootNode)}static _walk(e,t){return typeof t==`string`?e.addText(t):t.children&&(e.openNode(t),t.children.forEach(t=>this._walk(e,t)),e.closeNode(t)),e}static _collapse(t){typeof t!=`string`&&t.children&&(t.children.every(e=>typeof e==`string`)?t.children=[t.children.join(``)]:t.children.forEach(t=>{e._collapse(t)}))}},f=class extends d{constructor(e){super(),this.options=e}addText(e){e!==``&&this.add(e)}startScope(e){this.openNode(e)}endScope(){this.closeNode()}__addSublanguage(e,t){let n=e.root;t&&(n.scope=`language:${t}`),this.add(n)}toHTML(){return new l(this,this.options).value()}finalize(){return this.closeAllNodes(),!0}};function p(e){return e?typeof e==`string`?e:e.source:null}function m(e){return _(`(?=`,e,`)`)}function h(e){return _(`(?:`,e,`)*`)}function g(e){return _(`(?:`,e,`)?`)}function _(...e){return e.map(e=>p(e)).join(``)}function v(e){let t=e[e.length-1];return typeof t==`object`&&t.constructor===Object?(e.splice(e.length-1,1),t):{}}function y(...e){return`(`+(v(e).capture?``:`?:`)+e.map(e=>p(e)).join(`|`)+`)`}function b(e){return RegExp(e.toString()+`|`).exec(``).length-1}function ee(e,t){let n=e&&e.exec(t);return n&&n.index===0}var x=new RegExp(y(/\[(?:[^\\\]]|\\.)*\]/,/\(\?<(?![=!])[^>]+>/,/\(\?'[^']+'/,/\(\??/,/\\([1-9][0-9]*)/,/\\./));function S(e,{joinWith:t}){let n=0;return e.map(e=>{n+=1;let t=n,r=p(e),i=``;for(;r.length>0;){let e=x.exec(r);if(!e){i+=r;break}i+=r.substring(0,e.index),r=r.substring(e.index+e[0].length),e[0][0]===`\\`&&e[1]?i+=`\\`+String(Number(e[1])+t):(i+=e[0],(e[0]===`(`||/^\(\?[<']/.test(e[0]))&&n++)}return i}).map(e=>`(${e})`).join(t)}var C=/\b\B/,w=`[a-zA-Z]\\w*`,T=`[a-zA-Z_]\\w*`,E=`\\b\\d+(\\.\\d+)?`,te=`(-?)(\\b0[xX][a-fA-F0-9]+|(\\b\\d+(\\.\\d*)?|\\.\\d+)([eE][-+]?\\d+)?)`,D=`\\b(0b[01]+)`,O=`!|!=|!==|%|%=|&|&&|&=|\\*|\\*=|\\+|\\+=|,|-|-=|/=|/|:|;|<<|<<=|<=|<|===|==|=|>>>=|>>=|>=|>>>|>>|>|\\?|\\[|\\{|\\(|\\^|\\^=|\\||\\|=|\\|\\||~`,ne=(e={})=>{let t=/^#![ ]*\//;return e.binary&&(e.begin=_(t,/.*\b/,e.binary,/\b.*/)),a({scope:`meta`,begin:t,end:/$/,relevance:0,"on:begin":(e,t)=>{e.index!==0&&t.ignoreMatch()}},e)},k={begin:`\\\\[\\s\\S]`,relevance:0},re={scope:`string`,begin:`'`,end:`'`,illegal:`\\n`,contains:[k]},A={scope:`string`,begin:`"`,end:`"`,illegal:`\\n`,contains:[k]},ie={begin:/\b(a|an|the|are|I'm|isn't|don't|doesn't|won't|but|just|should|pretty|simply|enough|gonna|going|wtf|so|such|will|you|your|they|like|more)\b/},ae=function(e,t,n={}){let r=a({scope:`comment`,begin:e,end:t,contains:[]},n);r.contains.push({scope:`doctag`,begin:`[ ]*(?=(TODO|FIXME|NOTE|BUG|OPTIMIZE|HACK|XXX):)`,end:/(TODO|FIXME|NOTE|BUG|OPTIMIZE|HACK|XXX):/,excludeBegin:!0,relevance:0});let i=y(`I`,`a`,`is`,`so`,`us`,`to`,`at`,`if`,`in`,`it`,`on`,/[A-Za-z]+['](d|ve|re|ll|t|s|n)/,/[A-Za-z]+[-][a-z]+/,/[A-Za-z][a-z]{2,}/);return r.contains.push({begin:_(/[ ]+/,`(`,i,/[.]?[:]?([.][ ]|[ ])/,`){3}`)}),r},oe=ae(`//`,`$`),se=ae(`/\\*`,`\\*/`),ce=ae(`#`,`$`),le=Object.freeze({__proto__:null,APOS_STRING_MODE:re,BACKSLASH_ESCAPE:k,BINARY_NUMBER_MODE:{scope:`number`,begin:D,relevance:0},BINARY_NUMBER_RE:D,COMMENT:ae,C_BLOCK_COMMENT_MODE:se,C_LINE_COMMENT_MODE:oe,C_NUMBER_MODE:{scope:`number`,begin:te,relevance:0},C_NUMBER_RE:te,END_SAME_AS_BEGIN:function(e){return Object.assign(e,{"on:begin":(e,t)=>{t.data._beginMatch=e[1]},"on:end":(e,t)=>{t.data._beginMatch!==e[1]&&t.ignoreMatch()}})},HASH_COMMENT_MODE:ce,IDENT_RE:w,MATCH_NOTHING_RE:C,METHOD_GUARD:{begin:`\\.\\s*[a-zA-Z_]\\w*`,relevance:0},NUMBER_MODE:{scope:`number`,begin:E,relevance:0},NUMBER_RE:E,PHRASAL_WORDS_MODE:ie,QUOTE_STRING_MODE:A,REGEXP_MODE:{scope:`regexp`,begin:/\/(?=[^/\n]*\/)/,end:/\/[gimuy]*/,contains:[k,{begin:/\[/,end:/\]/,relevance:0,contains:[k]}]},RE_STARTERS_RE:O,SHEBANG:ne,TITLE_MODE:{scope:`title`,begin:w,relevance:0},UNDERSCORE_IDENT_RE:T,UNDERSCORE_TITLE_MODE:{scope:`title`,begin:T,relevance:0}});function ue(e,t){e.input[e.index-1]===`.`&&t.ignoreMatch()}function de(e,t){e.className!==void 0&&(e.scope=e.className,delete e.className)}function fe(e,t){t&&e.beginKeywords&&(e.begin=`\\b(`+e.beginKeywords.split(` `).join(`|`)+`)(?!\\.)(?=\\b|\\s)`,e.__beforeBegin=ue,e.keywords=e.keywords||e.beginKeywords,delete e.beginKeywords,e.relevance===void 0&&(e.relevance=0))}function pe(e,t){Array.isArray(e.illegal)&&(e.illegal=y(...e.illegal))}function me(e,t){if(e.match){if(e.begin||e.end)throw Error(`begin & end are not supported with match`);e.begin=e.match,delete e.match}}function he(e,t){e.relevance===void 0&&(e.relevance=1)}var ge=(e,t)=>{if(!e.beforeMatch)return;if(e.starts)throw Error(`beforeMatch cannot be used with starts`);let n=Object.assign({},e);Object.keys(e).forEach(t=>{delete e[t]}),e.keywords=n.keywords,e.begin=_(n.beforeMatch,m(n.begin)),e.starts={relevance:0,contains:[Object.assign(n,{endsParent:!0})]},e.relevance=0,delete n.beforeMatch},_e=[`of`,`and`,`for`,`in`,`not`,`or`,`if`,`then`,`parent`,`list`,`value`],ve=`keyword`;function ye(e,t,n=ve){let r=Object.create(null);return typeof e==`string`?i(n,e.split(` `)):Array.isArray(e)?i(n,e):Object.keys(e).forEach(function(n){Object.assign(r,ye(e[n],t,n))}),r;function i(e,n){t&&(n=n.map(e=>e.toLowerCase())),n.forEach(function(t){let n=t.split(`|`);r[n[0]]=[e,be(n[0],n[1])]})}}function be(e,t){return t?Number(t):+!xe(e)}function xe(e){return _e.includes(e.toLowerCase())}var Se={},Ce=e=>{console.error(e)},j=(e,...t)=>{console.log(`WARN: ${e}`,...t)},we=(e,t)=>{Se[`${e}/${t}`]||(console.log(`Deprecated as of ${e}. ${t}`),Se[`${e}/${t}`]=!0)},Te=Error();function Ee(e,t,{key:n}){let r=0,i=e[n],a={},o={};for(let e=1;e<=t.length;e++)o[e+r]=i[e],a[e+r]=!0,r+=b(t[e-1]);e[n]=o,e[n]._emit=a,e[n]._multi=!0}function De(e){if(Array.isArray(e.begin)){if(e.skip||e.excludeBegin||e.returnBegin)throw Ce(`skip, excludeBegin, returnBegin not compatible with beginScope: {}`),Te;if(typeof e.beginScope!=`object`||e.beginScope===null)throw Ce(`beginScope must be object`),Te;Ee(e,e.begin,{key:`beginScope`}),e.begin=S(e.begin,{joinWith:``})}}function Oe(e){if(Array.isArray(e.end)){if(e.skip||e.excludeEnd||e.returnEnd)throw Ce(`skip, excludeEnd, returnEnd not compatible with endScope: {}`),Te;if(typeof e.endScope!=`object`||e.endScope===null)throw Ce(`endScope must be object`),Te;Ee(e,e.end,{key:`endScope`}),e.end=S(e.end,{joinWith:``})}}function ke(e){e.scope&&typeof e.scope==`object`&&e.scope!==null&&(e.beginScope=e.scope,delete e.scope)}function Ae(e){ke(e),typeof e.beginScope==`string`&&(e.beginScope={_wrap:e.beginScope}),typeof e.endScope==`string`&&(e.endScope={_wrap:e.endScope}),De(e),Oe(e)}function je(e){function t(t,n){return new RegExp(p(t),`m`+(e.case_insensitive?`i`:``)+(e.unicodeRegex?`u`:``)+(n?`g`:``))}class n{constructor(){this.matchIndexes={},this.regexes=[],this.matchAt=1,this.position=0}addRule(e,t){t.position=this.position++,this.matchIndexes[this.matchAt]=t,this.regexes.push([t,e]),this.matchAt+=b(e)+1}compile(){this.regexes.length===0&&(this.exec=()=>null);let e=this.regexes.map(e=>e[1]);this.matcherRe=t(S(e,{joinWith:`|`}),!0),this.lastIndex=0}exec(e){this.matcherRe.lastIndex=this.lastIndex;let t=this.matcherRe.exec(e);if(!t)return null;let n=t.findIndex((e,t)=>t>0&&e!==void 0),r=this.matchIndexes[n];return t.splice(0,n),Object.assign(t,r)}}class r{constructor(){this.rules=[],this.multiRegexes=[],this.count=0,this.lastIndex=0,this.regexIndex=0}getMatcher(e){if(this.multiRegexes[e])return this.multiRegexes[e];let t=new n;return this.rules.slice(e).forEach(([e,n])=>t.addRule(e,n)),t.compile(),this.multiRegexes[e]=t,t}resumingScanAtSamePosition(){return this.regexIndex!==0}considerAll(){this.regexIndex=0}addRule(e,t){this.rules.push([e,t]),t.type===`begin`&&this.count++}exec(e){let t=this.getMatcher(this.regexIndex);t.lastIndex=this.lastIndex;let n=t.exec(e);if(this.resumingScanAtSamePosition()&&!(n&&n.index===this.lastIndex)){let t=this.getMatcher(0);t.lastIndex=this.lastIndex+1,n=t.exec(e)}return n&&(this.regexIndex+=n.position+1,this.regexIndex===this.count&&this.considerAll()),n}}function i(e){let t=new r;return e.contains.forEach(e=>t.addRule(e.begin,{rule:e,type:`begin`})),e.terminatorEnd&&t.addRule(e.terminatorEnd,{type:`end`}),e.illegal&&t.addRule(e.illegal,{type:`illegal`}),t}function o(n,r){let a=n;if(n.isCompiled)return a;[de,me,Ae,ge].forEach(e=>e(n,r)),e.compilerExtensions.forEach(e=>e(n,r)),n.__beforeBegin=null,[fe,pe,he].forEach(e=>e(n,r)),n.isCompiled=!0;let s=null;return typeof n.keywords==`object`&&n.keywords.$pattern&&(n.keywords=Object.assign({},n.keywords),s=n.keywords.$pattern,delete n.keywords.$pattern),s||=/\w+/,n.keywords&&=ye(n.keywords,e.case_insensitive),a.keywordPatternRe=t(s,!0),r&&(n.begin||=/\B|\b/,a.beginRe=t(a.begin),!n.end&&!n.endsWithParent&&(n.end=/\B|\b/),n.end&&(a.endRe=t(a.end)),a.terminatorEnd=p(a.end)||``,n.endsWithParent&&r.terminatorEnd&&(a.terminatorEnd+=(n.end?`|`:``)+r.terminatorEnd)),n.illegal&&(a.illegalRe=t(n.illegal)),n.contains||=[],n.contains=[].concat(...n.contains.map(function(e){return Ne(e===`self`?n:e)})),n.contains.forEach(function(e){o(e,a)}),n.starts&&o(n.starts,r),a.matcher=i(a),a}if(e.compilerExtensions||=[],e.contains&&e.contains.includes(`self`))throw Error("ERR: contains `self` is not supported at the top-level of a language.  See documentation.");return e.classNameAliases=a(e.classNameAliases||{}),o(e)}function Me(e){return e?e.endsWithParent||Me(e.starts):!1}function Ne(e){return e.variants&&!e.cachedVariants&&(e.cachedVariants=e.variants.map(function(t){return a(e,{variants:null},t)})),e.cachedVariants?e.cachedVariants:Me(e)?a(e,{starts:e.starts?a(e.starts):null}):Object.isFrozen(e)?a(e):e}var Pe=`11.12.0`,Fe=class extends Error{constructor(e,t){super(e),this.name=`HTMLInjectionError`,this.html=t}},Ie=i,Le=a,Re=Symbol(`nomatch`),ze=7,Be=function(e){let t=Object.create(null),i=Object.create(null),a=[],o=!0,s=`Could not find the language '{}', did you forget to load/include a language module?`,c={disableAutodetect:!0,name:`Plain text`,contains:[]},l={ignoreUnescapedHTML:!1,throwUnescapedHTML:!1,noHighlightRe:/^(no-?highlight)$/i,languageDetectRe:/\blang(?:uage)?-([\w-]+)\b/i,classPrefix:`hljs-`,cssSelector:`pre code`,languages:null,__emitter:f};function u(e){return l.noHighlightRe.test(e)}function d(e){let t=e.className+` `;t+=e.parentNode?e.parentNode.className:``;let n=l.languageDetectRe.exec(t);if(n){let t=re(n[1]);return t||(j(s.replace(`{}`,n[1])),j(`Falling back to no-highlight mode for this block.`,e)),t?n[1]:`no-highlight`}return t.split(/\s+/).find(e=>u(e)||re(e))}function p(e,t,n){let r=``,i=``;typeof t==`object`?(r=e,n=t.ignoreIllegals,i=t.language):(we(`10.7.0`,`highlight(lang, code, ...args) has been deprecated.`),we(`10.7.0`,`Please use highlight(code, options) instead.
https://github.com/highlightjs/highlight.js/issues/2277`),i=e,r=t),n===void 0&&(n=!0);let a={code:r,language:i};ce(`before:highlight`,a);let o=a.result?a.result:v(a.language,a.code,n);return o.code=a.code,ce(`after:highlight`,o),o}function v(e,n,i,a){let c=Object.create(null);function u(e,t){return e.keywords[t]}function d(){if(!O.keywords){k.addText(A);return}let e=0;O.keywordPatternRe.lastIndex=0;let t=O.keywordPatternRe.exec(A),n=``;for(;t;){n+=A.substring(e,t.index);let r=E.case_insensitive?t[0].toLowerCase():t[0],i=u(O,r);if(i){let[e,a]=i;if(k.addText(n),n=``,c[r]=(c[r]||0)+1,c[r]<=ze&&(ie+=a),e.startsWith(`_`))n+=t[0];else{let n=E.classNameAliases[e]||e;m(t[0],n)}}else n+=t[0];e=O.keywordPatternRe.lastIndex,t=O.keywordPatternRe.exec(A)}n+=A.substring(e),k.addText(n)}function f(){if(A===``)return;let e=null;if(typeof O.subLanguage==`string`){if(!t[O.subLanguage]){k.addText(A);return}e=v(O.subLanguage,A,!0,ne[O.subLanguage]),ne[O.subLanguage]=e._top}else e=x(A,O.subLanguage.length?O.subLanguage:null);O.relevance>0&&(ie+=e.relevance),k.__addSublanguage(e._emitter,e.language)}function p(){O.subLanguage==null?d():f(),A=``}function m(e,t){e!==``&&(k.startScope(t),k.addText(e),k.endScope())}function h(e,t){let n=1,r=t.length-1;for(;n<=r;){if(!e._emit[n]){n++;continue}let r=E.classNameAliases[e[n]]||e[n],i=t[n];r?m(i,r):(A=i,d(),A=``),n++}}function g(e,t){return e.scope&&typeof e.scope==`string`&&k.openNode(E.classNameAliases[e.scope]||e.scope),e.beginScope&&(e.beginScope._wrap?(m(A,E.classNameAliases[e.beginScope._wrap]||e.beginScope._wrap),A=``):e.beginScope._multi&&(h(e.beginScope,t),A=``)),O=Object.create(e,{parent:{value:O}}),O}function _(e,t,n){let i=ee(e.endRe,n);if(i){if(e[`on:end`]){let n=new r(e);e[`on:end`](t,n),n.isMatchIgnored&&(i=!1)}if(i){for(;e.endsParent&&e.parent;)e=e.parent;return e}}if(e.endsWithParent)return _(e.parent,t,n)}function y(e){return O.matcher.regexIndex===0?(A+=e[0],1):(se=!0,0)}function b(e){let t=e[0],n=e.rule,i=new r(n),a=[n.__beforeBegin,n[`on:begin`]];for(let n of a)if(n&&(n(e,i),i.isMatchIgnored))return y(t);return n.skip?A+=t:(n.excludeBegin&&(A+=t),p(),!n.returnBegin&&!n.excludeBegin&&(A=t)),g(n,e),n.returnBegin?0:t.length}function S(e){let t=e[0],r=n.substring(e.index),i=_(O,e,r);if(!i)return Re;let a=O;O.endScope&&O.endScope._wrap?(p(),m(t,O.endScope._wrap)):O.endScope&&O.endScope._multi?(p(),h(O.endScope,e)):a.skip?A+=t:(a.returnEnd||a.excludeEnd||(A+=t),p(),a.excludeEnd&&(A=t));do O.scope&&k.closeNode(),!O.skip&&!O.subLanguage&&(ie+=O.relevance),O=O.parent;while(O!==i.parent);return i.starts&&g(i.starts,e),a.returnEnd?0:t.length}function C(){let e=[];for(let t=O;t!==E;t=t.parent)t.scope&&e.unshift(t.scope);e.forEach(e=>k.openNode(e))}let w={};function T(t,r){let a=r&&r[0];if(A+=t,a==null)return p(),0;if(w.type===`begin`&&r.type===`end`&&w.index===r.index&&a===``){if(A+=n.slice(r.index,r.index+1),!o){let t=Error(`0 width match regex (${e})`);throw t.languageName=e,t.badRule=w.rule,t}return 1}if(w=r,r.type===`begin`)return b(r);if(r.type===`illegal`&&!i){let e=Error(`Illegal lexeme "`+a+`" for mode "`+(O.scope||`<unnamed>`)+`"`);throw e.mode=O,e}if(r.type===`end`){let e=S(r);if(e!==Re)return e}if(r.type===`illegal`&&a===``)return r.index===n.length||(A+=`
`),1;if(oe>1e5&&oe>r.index*3)throw Error(`potential infinite loop, way more iterations than matches`);return A+=a,a.length}let E=re(e);if(!E)throw Ce(s.replace(`{}`,e)),Error(`Unknown language: "`+e+`"`);let te=je(E),D=``,O=a||te,ne={},k=new l.__emitter(l);C();let A=``,ie=0,ae=0,oe=0,se=!1;try{if(E.__emitTokens)E.__emitTokens(n,k);else{for(O.matcher.considerAll();;){oe++,se?se=!1:O.matcher.considerAll(),O.matcher.lastIndex=ae;let e=O.matcher.exec(n);if(!e)break;let t=T(n.substring(ae,e.index),e);ae=e.index+t}T(n.substring(ae))}return k.finalize(),D=k.toHTML(),{language:e,value:D,relevance:ie,illegal:!1,_emitter:k,_top:O}}catch(t){if(t.message&&t.message.includes(`Illegal`))return{language:e,value:Ie(n),illegal:!0,relevance:0,_illegalBy:{message:t.message,index:ae,context:n.slice(ae-100,ae+100),mode:t.mode,resultSoFar:D},_emitter:k};if(o)return{language:e,value:Ie(n),illegal:!1,relevance:0,errorRaised:t,_emitter:k,_top:O};throw t}}function b(e){let t={value:Ie(e),illegal:!1,relevance:0,_top:c,_emitter:new l.__emitter(l)};return t._emitter.addText(e),t}function x(e,n){n=n||l.languages||Object.keys(t);let r=b(e),i=n.filter(re).filter(ie).map(t=>v(t,e,!1));i.unshift(r);let[a,o]=i.sort((e,t)=>{if(e.relevance!==t.relevance)return t.relevance-e.relevance;if(e.language&&t.language){if(re(e.language).supersetOf===t.language)return 1;if(re(t.language).supersetOf===e.language)return-1}return 0}),s=a;return s.secondBest=o,s}function S(e,t,n){let r=t&&i[t]||n;e.classList.add(`hljs`),e.classList.add(`language-${r}`)}function C(e){let t=null,n=d(e);if(u(n))return;if(ce(`before:highlightElement`,{el:e,language:n}),e.dataset.highlighted){console.log("Element previously highlighted. To highlight again, first unset `dataset.highlighted`.",e);return}if(e.children.length>0&&(l.ignoreUnescapedHTML||(console.warn(`One of your code blocks includes unescaped HTML. This is a potentially serious security risk.`),console.warn(`https://github.com/highlightjs/highlight.js/wiki/security`),console.warn(`The element with unescaped HTML:`),console.warn(e)),l.throwUnescapedHTML))throw new Fe(`One of your code blocks includes unescaped HTML.`,e.innerHTML);t=e;let r=t.textContent,i=n?p(r,{language:n,ignoreIllegals:!0}):x(r);e.innerHTML=i.value,e.dataset.highlighted=`yes`,S(e,n,i.language),e.result={language:i.language,re:i.relevance,relevance:i.relevance},i.secondBest&&(e.secondBest={language:i.secondBest.language,relevance:i.secondBest.relevance}),ce(`after:highlightElement`,{el:e,result:i,text:r})}function w(e){l=Le(l,e)}let T=()=>{D(),we(`10.6.0`,`initHighlighting() deprecated.  Use highlightAll() now.`)};function E(){D(),we(`10.6.0`,`initHighlightingOnLoad() deprecated.  Use highlightAll() now.`)}let te=!1;function D(){function e(){D()}document.readyState===`loading`?(te||window.addEventListener(`DOMContentLoaded`,e,!1),te=!0):document.querySelectorAll(l.cssSelector).forEach(C)}function O(n,r){let i=null;try{i=r(e)}catch(e){if(Ce(`Language definition for '{}' could not be registered.`.replace(`{}`,n)),o)Ce(e);else throw e;i=c}i.name||(i.name=n),t[n]=i,i.rawDefinition=r.bind(null,e),i.aliases&&A(i.aliases,{languageName:n})}function ne(e){delete t[e];for(let t of Object.keys(i))i[t]===e&&delete i[t]}function k(){return Object.keys(t)}function re(e){return e=(e||``).toLowerCase(),t[e]||t[i[e]]}function A(e,{languageName:t}){typeof e==`string`&&(e=[e]),e.forEach(e=>{i[e.toLowerCase()]=t})}function ie(e){let t=re(e);return t&&!t.disableAutodetect}function ae(e){e[`before:highlightBlock`]&&!e[`before:highlightElement`]&&(e[`before:highlightElement`]=t=>{e[`before:highlightBlock`](Object.assign({block:t.el},t))}),e[`after:highlightBlock`]&&!e[`after:highlightElement`]&&(e[`after:highlightElement`]=t=>{e[`after:highlightBlock`](Object.assign({block:t.el},t))})}function oe(e){ae(e),a.push(e)}function se(e){let t=a.indexOf(e);t!==-1&&a.splice(t,1)}function ce(e,t){let n=e;a.forEach(function(e){e[n]&&e[n](t)})}function ue(e){return we(`10.7.0`,`highlightBlock will be removed entirely in v12.0`),we(`10.7.0`,`Please use highlightElement now.`),C(e)}Object.assign(e,{highlight:p,highlightAuto:x,highlightAll:D,highlightElement:C,highlightBlock:ue,configure:w,initHighlighting:T,initHighlightingOnLoad:E,registerLanguage:O,unregisterLanguage:ne,listLanguages:k,getLanguage:re,registerAliases:A,autoDetection:ie,inherit:Le,addPlugin:oe,removePlugin:se}),e.debugMode=function(){o=!1},e.safeMode=function(){o=!0},e.versionString=Pe,e.regex={concat:_,lookahead:m,either:y,optional:g,anyNumberOfTimes:h};for(let e in le)typeof le[e]==`object`&&n(le[e]);return Object.assign(e,le),e},Ve=Be({});Ve.newInstance=()=>Be({}),t.exports=Ve,Ve.HighlightJS=Ve,Ve.default=Ve}))()).default;function ou(e){let t=e.regex,n=e.COMMENT(`//`,`$`,{contains:[{begin:/\\\n/}]}),r=`[a-zA-Z_]\\w*::`,i=`(?!struct)(decltype\\(auto\\)|`+t.optional(r)+`[a-zA-Z_]\\w*`+t.optional(`<[^<>]+>`)+`)`,a={className:`type`,begin:`\\b[a-z\\d_]*_t\\b`},o={className:`string`,variants:[{begin:`(u8?|U|L)?"`,end:`"`,illegal:`\\n`,contains:[e.BACKSLASH_ESCAPE]},{begin:`(u8?|U|L)?'(\\\\(x[0-9A-Fa-f]{2}|u[0-9A-Fa-f]{4,8}|[0-7]{3}|\\S)|.)`,end:`'`,illegal:`.`},e.END_SAME_AS_BEGIN({begin:/(?:u8?|U|L)?R"([^()\\\s"]{0,16})\(/,end:/\)([^()\\\s"]{0,16})"/})]},s={className:`number`,variants:[{begin:`[+-]?(?:(?:\\b[0-9](?:'?[0-9])*\\.(?:[0-9](?:'?[0-9])*)?|\\.[0-9](?:'?[0-9])*)(?:[Ee][+-]?[0-9](?:'?[0-9])*)?|\\b[0-9](?:'?[0-9])*[Ee][+-]?[0-9](?:'?[0-9])*|\\b0[Xx](?:[0-9A-Fa-f](?:'?[0-9A-Fa-f])*(?:\\.(?:[0-9A-Fa-f](?:'?[0-9A-Fa-f])*)?)?|\\.[0-9A-Fa-f](?:'?[0-9A-Fa-f])*)[Pp][+-]?[0-9](?:'?[0-9])*)(?:[Ff](?:16|32|64|128)?|(BF|bf)16|[Ll]|)`},{begin:`[+-]?\\b(?:0[Bb][01](?:'?[01])*|0[Xx][0-9A-Fa-f](?:'?[0-9A-Fa-f])*|0(?:'?[0-7])*|[1-9](?:'?[0-9])*)(?:[Uu](?:LL?|ll?)|[Uu][Zz]?|(?:LL?|ll?)[Uu]?|[Zz][Uu]|)`}],relevance:0},c=[{scope:`meta`,begin:/#\s*include\b/,end:/$/,keywords:{keyword:`include`},contains:[{begin:/\\\n/},o,{scope:`string`,begin:/<.*?>/},n,e.C_BLOCK_COMMENT_MODE]},{className:`meta`,begin:/#\s*[a-z]+\b/,end:/$/,keywords:{keyword:`if else elif endif define undef warning error line pragma _Pragma ifdef ifndef include`},contains:[{begin:/\\\n/,relevance:0},e.inherit(o,{className:`string`}),n,e.C_BLOCK_COMMENT_MODE]}],l={className:`title`,begin:t.optional(r)+e.IDENT_RE,relevance:0},u=t.optional(r)+e.IDENT_RE+`\\s*\\(`,d=`alignas.alignof.and.and_eq.asm.atomic_cancel.atomic_commit.atomic_noexcept.auto.bitand.bitor.break.case.catch.class.co_await.co_return.co_yield.compl.concept.const_cast|10.consteval.constexpr.constinit.continue.decltype.default.delete.do.dynamic_cast|10.else.enum.explicit.export.extern.false.final.for.friend.goto.if.import.inline.module.mutable.namespace.new.noexcept.not.not_eq.nullptr.operator.or.or_eq.override.private.protected.public.reflexpr.register.reinterpret_cast|10.requires.return.sizeof.static_assert.static_cast|10.struct.switch.synchronized.template.this.thread_local.throw.transaction_safe.transaction_safe_dynamic.true.try.typedef.typeid.typename.union.using.virtual.volatile.while.xor.xor_eq`.split(`.`),f=[`bool`,`char`,`char16_t`,`char32_t`,`char8_t`,`double`,`float`,`int`,`long`,`short`,`void`,`wchar_t`,`unsigned`,`signed`,`const`,`static`],p=`any.auto_ptr.barrier.binary_semaphore.bitset.complex.condition_variable.condition_variable_any.counting_semaphore.deque.false_type.flat_map.flat_set.future.imaginary.initializer_list.istringstream.jthread.latch.lock_guard.multimap.multiset.mutex.optional.ostringstream.packaged_task.pair.promise.priority_queue.queue.recursive_mutex.recursive_timed_mutex.scoped_lock.set.shared_future.shared_lock.shared_mutex.shared_timed_mutex.shared_ptr.stack.string_view.stringstream.timed_mutex.thread.true_type.tuple.unique_lock.unique_ptr.unordered_map.unordered_multimap.unordered_multiset.unordered_set.variant.vector.weak_ptr.wstring.wstring_view`.split(`.`),m=`abort.abs.acos.apply.as_const.asin.atan.atan2.calloc.ceil.cerr.cin.clog.cos.cosh.cout.declval.endl.exchange.exit.exp.fabs.floor.fmod.forward.fprintf.fputs.free.frexp.fscanf.future.invoke.isalnum.isalpha.iscntrl.isdigit.isgraph.islower.isprint.ispunct.isspace.isupper.isxdigit.labs.launder.ldexp.log.log10.make_pair.make_shared.make_shared_for_overwrite.make_tuple.make_unique.malloc.memchr.memcmp.memcpy.memset.modf.move.pow.printf.putchar.puts.realloc.scanf.sin.sinh.snprintf.sprintf.sqrt.sscanf.std.stderr.stdin.stdout.strcat.strchr.strcmp.strcpy.strcspn.strlen.strncat.strncmp.strncpy.strpbrk.strrchr.strspn.strstr.swap.tan.tanh.terminate.to_underlying.tolower.toupper.vfprintf.visit.vprintf.vsprintf`.split(`.`),h={type:f,keyword:d,literal:[`NULL`,`false`,`nullopt`,`nullptr`,`true`],built_in:[`_Pragma`],_type_hints:p},g={className:`function.dispatch`,relevance:0,keywords:{_hint:m},begin:t.concat(/\b/,`(?!${d.join(`|`)})`,e.IDENT_RE,t.lookahead(/(<[^<>]+>|)\s*\(/))},_=[g,...c,a,n,e.C_BLOCK_COMMENT_MODE,s,o],v={variants:[{begin:/=/,end:/;/},{begin:/\(/,end:/\)/},{beginKeywords:`new throw return else`,end:/;/}],keywords:h,contains:_.concat([{begin:/\(/,end:/\)/,keywords:h,contains:_.concat([`self`]),relevance:0}]),relevance:0},y={className:`function`,begin:`(`+i+`[\\*&\\s]+){1,12}`+u,returnBegin:!0,end:/[{;=]/,excludeEnd:!0,keywords:h,illegal:/[^\w\s\*&:<>.]/,contains:[{begin:`decltype\\(auto\\)`,keywords:h,relevance:0},{begin:u,returnBegin:!0,contains:[l],relevance:0},{begin:/::/,relevance:0},{begin:/:/,endsWithParent:!0,contains:[o,s]},{relevance:0,match:/,/},{className:`params`,begin:/\(/,end:/\)/,keywords:h,relevance:0,contains:[n,e.C_BLOCK_COMMENT_MODE,o,s,a,{begin:/\(/,end:/\)/,keywords:h,relevance:0,contains:[`self`,n,e.C_BLOCK_COMMENT_MODE,o,s,a]}]},a,n,e.C_BLOCK_COMMENT_MODE,...c]};return{name:`C++`,aliases:[`cc`,`c++`,`h++`,`hpp`,`hh`,`hxx`,`cxx`],keywords:h,illegal:`</`,classNameAliases:{"function.dispatch":`built_in`},contains:[].concat(v,y,g,_,[...c,{begin:`\\b(deque|list|queue|priority_queue|pair|stack|vector|map|set|bitset|multiset|multimap|unordered_map|unordered_set|unordered_multiset|unordered_multimap|array|tuple|optional|variant|function|flat_map|flat_set)\\s*<(?!<)`,end:`>`,keywords:h,contains:[`self`,a]},{begin:e.IDENT_RE+`::`,keywords:h},{match:[/\b(?:enum(?:\s+(?:class|struct))?|class|struct|union)/,/\s+/,/\w+/],className:{1:`keyword`,3:`title.class`}}])}}function su(e){let t=e.regex,n=/[\p{XID_Start}_]\p{XID_Continue}*/u,r=`and.as.assert.async.await.break.case.class.continue.def.del.elif.else.except.finally.for.from.global.if.import.in.is.lambda.lazy.match.nonlocal|10.not.or.pass.raise.return.try.while.with.yield`.split(`.`),i={$pattern:/[A-Za-z]\w+|__\w+__/,keyword:r,built_in:`__import__.abs.aiter.all.anext.any.ascii.bin.bool.breakpoint.bytearray.bytes.callable.chr.classmethod.compile.complex.delattr.dict.dir.divmod.enumerate.eval.exec.filter.float.format.frozendict.frozenset.getattr.globals.hasattr.hash.help.hex.id.input.int.isinstance.issubclass.iter.len.list.locals.map.max.memoryview.min.next.object.oct.open.ord.pow.print.property.range.repr.reversed.round.sentinel.set.setattr.slice.sorted.staticmethod.str.sum.super.tuple.type.vars.zip`.split(`.`),literal:[`__debug__`,`Ellipsis`,`False`,`None`,`NotImplemented`,`True`],type:[`Any`,`Callable`,`Coroutine`,`Dict`,`List`,`Literal`,`Generic`,`Optional`,`Sequence`,`Set`,`Tuple`,`Type`,`Union`]},a={className:`meta`,begin:/^(>>>|\.\.\.) /},o={className:`subst`,begin:/\{/,end:/\}/,keywords:i,illegal:/#/},s={begin:/\{\{/,relevance:0},c={className:`string`,contains:[e.BACKSLASH_ESCAPE],variants:[{begin:/([uU]|[bB]|[rR]|[bB][rR]|[rR][bB])?'''/,end:/'''/,contains:[e.BACKSLASH_ESCAPE,a],relevance:10},{begin:/([uU]|[bB]|[rR]|[bB][rR]|[rR][bB])?"""/,end:/"""/,contains:[e.BACKSLASH_ESCAPE,a],relevance:10},{begin:/([fFtT][rR]|[rR][fFtT]|[fFtT])'''/,end:/'''/,contains:[e.BACKSLASH_ESCAPE,a,s,o]},{begin:/([fFtT][rR]|[rR][fFtT]|[fFtT])"""/,end:/"""/,contains:[e.BACKSLASH_ESCAPE,a,s,o]},{begin:/([uU]|[rR])'/,end:/'/,relevance:10},{begin:/([uU]|[rR])"/,end:/"/,relevance:10},{begin:/([bB]|[bB][rR]|[rR][bB])'/,end:/'/},{begin:/([bB]|[bB][rR]|[rR][bB])"/,end:/"/},{begin:/([fFtT][rR]|[rR][fFtT]|[fFtT])'/,end:/'/,contains:[e.BACKSLASH_ESCAPE,s,o]},{begin:/([fFtT][rR]|[rR][fFtT]|[fFtT])"/,end:/"/,contains:[e.BACKSLASH_ESCAPE,s,o]},e.APOS_STRING_MODE,e.QUOTE_STRING_MODE]},l=`[0-9](_?[0-9])*`,u=`(\\b(${l}))?\\.(${l})|\\b(${l})\\.`,d=`\\b|${r.join(`|`)}`,f={className:`number`,relevance:0,variants:[{begin:`(\\b(${l})|(${u}))[eE][+-]?(${l})[jJ]?(?=${d})`},{begin:`(${u})[jJ]?`},{begin:`\\b([1-9](_?[0-9])*|0+(_?0)*)[lLjJ]?(?=${d})`},{begin:`\\b0[bB](_?[01])+[lL]?(?=${d})`},{begin:`\\b0[oO](_?[0-7])+[lL]?(?=${d})`},{begin:`\\b0[xX](_?[0-9a-fA-F])+[lL]?(?=${d})`},{begin:`\\b(${l})[jJ](?=${d})`}]},p={className:`comment`,begin:t.lookahead(/# type:/),end:/$/,keywords:i,contains:[{begin:/# type:/},{begin:/#/,end:/\b\B/,endsWithParent:!0}]},m={className:`params`,variants:[{className:``,begin:/\(\s*\)/,skip:!0},{begin:/\(/,end:/\)/,excludeBegin:!0,excludeEnd:!0,keywords:i,contains:[`self`,a,f,c,e.HASH_COMMENT_MODE]}]};return o.contains=[c,f,a],{name:`Python`,aliases:[`py`,`gyp`,`ipython`],unicodeRegex:!0,keywords:i,illegal:/(<\/|\?)|=>/,contains:[a,f,{scope:`variable.language`,match:/\bself\b/},{beginKeywords:`if`,relevance:0},{match:/\bor\b/,scope:`keyword`},c,p,e.HASH_COMMENT_MODE,{match:[/\bdef/,/\s+/,n],scope:{1:`keyword`,3:`title.function`},contains:[m]},{variants:[{match:[/\bclass/,/\s+/,n,/\s*/,/\(\s*/,n,/\s*\)/]},{match:[/\bclass/,/\s+/,n]}],scope:{1:`keyword`,3:`title.class`,6:`title.class.inherited`}},{className:`meta`,begin:/^[\t ]*@/,end:/(?=#)|$/,contains:[f,m,c]}]}}function cu(e){return{name:`Intel x86 Assembly`,case_insensitive:!0,keywords:{$pattern:`[.%]?`+e.IDENT_RE,keyword:`lock rep repe repz repne repnz xaquire xrelease bnd nobnd aaa aad aam aas adc add and arpl bb0_reset bb1_reset bound bsf bsr bswap bt btc btr bts call cbw cdq cdqe clc cld cli clts cmc cmp cmpsb cmpsd cmpsq cmpsw cmpxchg cmpxchg486 cmpxchg8b cmpxchg16b cpuid cpu_read cpu_write cqo cwd cwde daa das dec div dmint emms enter equ f2xm1 fabs fadd faddp fbld fbstp fchs fclex fcmovb fcmovbe fcmove fcmovnb fcmovnbe fcmovne fcmovnu fcmovu fcom fcomi fcomip fcomp fcompp fcos fdecstp fdisi fdiv fdivp fdivr fdivrp femms feni ffree ffreep fiadd ficom ficomp fidiv fidivr fild fimul fincstp finit fist fistp fisttp fisub fisubr fld fld1 fldcw fldenv fldl2e fldl2t fldlg2 fldln2 fldpi fldz fmul fmulp fnclex fndisi fneni fninit fnop fnsave fnstcw fnstenv fnstsw fpatan fprem fprem1 fptan frndint frstor fsave fscale fsetpm fsin fsincos fsqrt fst fstcw fstenv fstp fstsw fsub fsubp fsubr fsubrp ftst fucom fucomi fucomip fucomp fucompp fxam fxch fxtract fyl2x fyl2xp1 hlt ibts icebp idiv imul in inc incbin insb insd insw int int01 int1 int03 int3 into invd invpcid invlpg invlpga iret iretd iretq iretw jcxz jecxz jrcxz jmp jmpe lahf lar lds lea leave les lfence lfs lgdt lgs lidt lldt lmsw loadall loadall286 lodsb lodsd lodsq lodsw loop loope loopne loopnz loopz lsl lss ltr mfence monitor mov movd movq movsb movsd movsq movsw movsx movsxd movzx mul mwait neg nop not or out outsb outsd outsw packssdw packsswb packuswb paddb paddd paddsb paddsiw paddsw paddusb paddusw paddw pand pandn pause paveb pavgusb pcmpeqb pcmpeqd pcmpeqw pcmpgtb pcmpgtd pcmpgtw pdistib pf2id pfacc pfadd pfcmpeq pfcmpge pfcmpgt pfmax pfmin pfmul pfrcp pfrcpit1 pfrcpit2 pfrsqit1 pfrsqrt pfsub pfsubr pi2fd pmachriw pmaddwd pmagw pmulhriw pmulhrwa pmulhrwc pmulhw pmullw pmvgezb pmvlzb pmvnzb pmvzb pop popa popad popaw popf popfd popfq popfw por prefetch prefetchw pslld psllq psllw psrad psraw psrld psrlq psrlw psubb psubd psubsb psubsiw psubsw psubusb psubusw psubw punpckhbw punpckhdq punpckhwd punpcklbw punpckldq punpcklwd push pusha pushad pushaw pushf pushfd pushfq pushfw pxor rcl rcr rdshr rdmsr rdpmc rdtsc rdtscp ret retf retn rol ror rdm rsdc rsldt rsm rsts sahf sal salc sar sbb scasb scasd scasq scasw sfence sgdt shl shld shr shrd sidt sldt skinit smi smint smintold smsw stc std sti stosb stosd stosq stosw str sub svdc svldt svts swapgs syscall sysenter sysexit sysret test ud0 ud1 ud2b ud2 ud2a umov verr verw fwait wbinvd wrshr wrmsr xadd xbts xchg xlatb xlat xor cmove cmovz cmovne cmovnz cmova cmovnbe cmovae cmovnb cmovb cmovnae cmovbe cmovna cmovg cmovnle cmovge cmovnl cmovl cmovnge cmovle cmovng cmovc cmovnc cmovo cmovno cmovs cmovns cmovp cmovpe cmovnp cmovpo je jz jne jnz ja jnbe jae jnb jb jnae jbe jna jg jnle jge jnl jl jnge jle jng jc jnc jo jno js jns jpo jnp jpe jp sete setz setne setnz seta setnbe setae setnb setnc setb setnae setcset setbe setna setg setnle setge setnl setl setnge setle setng sets setns seto setno setpe setp setpo setnp addps addss andnps andps cmpeqps cmpeqss cmpleps cmpless cmpltps cmpltss cmpneqps cmpneqss cmpnleps cmpnless cmpnltps cmpnltss cmpordps cmpordss cmpunordps cmpunordss cmpps cmpss comiss cvtpi2ps cvtps2pi cvtsi2ss cvtss2si cvttps2pi cvttss2si divps divss ldmxcsr maxps maxss minps minss movaps movhps movlhps movlps movhlps movmskps movntps movss movups mulps mulss orps rcpps rcpss rsqrtps rsqrtss shufps sqrtps sqrtss stmxcsr subps subss ucomiss unpckhps unpcklps xorps fxrstor fxrstor64 fxsave fxsave64 xgetbv xsetbv xsave xsave64 xsaveopt xsaveopt64 xrstor xrstor64 prefetchnta prefetcht0 prefetcht1 prefetcht2 maskmovq movntq pavgb pavgw pextrw pinsrw pmaxsw pmaxub pminsw pminub pmovmskb pmulhuw psadbw pshufw pf2iw pfnacc pfpnacc pi2fw pswapd maskmovdqu clflush movntdq movnti movntpd movdqa movdqu movdq2q movq2dq paddq pmuludq pshufd pshufhw pshuflw pslldq psrldq psubq punpckhqdq punpcklqdq addpd addsd andnpd andpd cmpeqpd cmpeqsd cmplepd cmplesd cmpltpd cmpltsd cmpneqpd cmpneqsd cmpnlepd cmpnlesd cmpnltpd cmpnltsd cmpordpd cmpordsd cmpunordpd cmpunordsd cmppd comisd cvtdq2pd cvtdq2ps cvtpd2dq cvtpd2pi cvtpd2ps cvtpi2pd cvtps2dq cvtps2pd cvtsd2si cvtsd2ss cvtsi2sd cvtss2sd cvttpd2pi cvttpd2dq cvttps2dq cvttsd2si divpd divsd maxpd maxsd minpd minsd movapd movhpd movlpd movmskpd movupd mulpd mulsd orpd shufpd sqrtpd sqrtsd subpd subsd ucomisd unpckhpd unpcklpd xorpd addsubpd addsubps haddpd haddps hsubpd hsubps lddqu movddup movshdup movsldup clgi stgi vmcall vmclear vmfunc vmlaunch vmload vmmcall vmptrld vmptrst vmread vmresume vmrun vmsave vmwrite vmxoff vmxon invept invvpid pabsb pabsw pabsd palignr phaddw phaddd phaddsw phsubw phsubd phsubsw pmaddubsw pmulhrsw pshufb psignb psignw psignd extrq insertq movntsd movntss lzcnt blendpd blendps blendvpd blendvps dppd dpps extractps insertps movntdqa mpsadbw packusdw pblendvb pblendw pcmpeqq pextrb pextrd pextrq phminposuw pinsrb pinsrd pinsrq pmaxsb pmaxsd pmaxud pmaxuw pminsb pminsd pminud pminuw pmovsxbw pmovsxbd pmovsxbq pmovsxwd pmovsxwq pmovsxdq pmovzxbw pmovzxbd pmovzxbq pmovzxwd pmovzxwq pmovzxdq pmuldq pmulld ptest roundpd roundps roundsd roundss crc32 pcmpestri pcmpestrm pcmpistri pcmpistrm pcmpgtq popcnt getsec pfrcpv pfrsqrtv movbe aesenc aesenclast aesdec aesdeclast aesimc aeskeygenassist vaesenc vaesenclast vaesdec vaesdeclast vaesimc vaeskeygenassist vaddpd vaddps vaddsd vaddss vaddsubpd vaddsubps vandpd vandps vandnpd vandnps vblendpd vblendps vblendvpd vblendvps vbroadcastss vbroadcastsd vbroadcastf128 vcmpeq_ospd vcmpeqpd vcmplt_ospd vcmpltpd vcmple_ospd vcmplepd vcmpunord_qpd vcmpunordpd vcmpneq_uqpd vcmpneqpd vcmpnlt_uspd vcmpnltpd vcmpnle_uspd vcmpnlepd vcmpord_qpd vcmpordpd vcmpeq_uqpd vcmpnge_uspd vcmpngepd vcmpngt_uspd vcmpngtpd vcmpfalse_oqpd vcmpfalsepd vcmpneq_oqpd vcmpge_ospd vcmpgepd vcmpgt_ospd vcmpgtpd vcmptrue_uqpd vcmptruepd vcmplt_oqpd vcmple_oqpd vcmpunord_spd vcmpneq_uspd vcmpnlt_uqpd vcmpnle_uqpd vcmpord_spd vcmpeq_uspd vcmpnge_uqpd vcmpngt_uqpd vcmpfalse_ospd vcmpneq_ospd vcmpge_oqpd vcmpgt_oqpd vcmptrue_uspd vcmppd vcmpeq_osps vcmpeqps vcmplt_osps vcmpltps vcmple_osps vcmpleps vcmpunord_qps vcmpunordps vcmpneq_uqps vcmpneqps vcmpnlt_usps vcmpnltps vcmpnle_usps vcmpnleps vcmpord_qps vcmpordps vcmpeq_uqps vcmpnge_usps vcmpngeps vcmpngt_usps vcmpngtps vcmpfalse_oqps vcmpfalseps vcmpneq_oqps vcmpge_osps vcmpgeps vcmpgt_osps vcmpgtps vcmptrue_uqps vcmptrueps vcmplt_oqps vcmple_oqps vcmpunord_sps vcmpneq_usps vcmpnlt_uqps vcmpnle_uqps vcmpord_sps vcmpeq_usps vcmpnge_uqps vcmpngt_uqps vcmpfalse_osps vcmpneq_osps vcmpge_oqps vcmpgt_oqps vcmptrue_usps vcmpps vcmpeq_ossd vcmpeqsd vcmplt_ossd vcmpltsd vcmple_ossd vcmplesd vcmpunord_qsd vcmpunordsd vcmpneq_uqsd vcmpneqsd vcmpnlt_ussd vcmpnltsd vcmpnle_ussd vcmpnlesd vcmpord_qsd vcmpordsd vcmpeq_uqsd vcmpnge_ussd vcmpngesd vcmpngt_ussd vcmpngtsd vcmpfalse_oqsd vcmpfalsesd vcmpneq_oqsd vcmpge_ossd vcmpgesd vcmpgt_ossd vcmpgtsd vcmptrue_uqsd vcmptruesd vcmplt_oqsd vcmple_oqsd vcmpunord_ssd vcmpneq_ussd vcmpnlt_uqsd vcmpnle_uqsd vcmpord_ssd vcmpeq_ussd vcmpnge_uqsd vcmpngt_uqsd vcmpfalse_ossd vcmpneq_ossd vcmpge_oqsd vcmpgt_oqsd vcmptrue_ussd vcmpsd vcmpeq_osss vcmpeqss vcmplt_osss vcmpltss vcmple_osss vcmpless vcmpunord_qss vcmpunordss vcmpneq_uqss vcmpneqss vcmpnlt_usss vcmpnltss vcmpnle_usss vcmpnless vcmpord_qss vcmpordss vcmpeq_uqss vcmpnge_usss vcmpngess vcmpngt_usss vcmpngtss vcmpfalse_oqss vcmpfalsess vcmpneq_oqss vcmpge_osss vcmpgess vcmpgt_osss vcmpgtss vcmptrue_uqss vcmptruess vcmplt_oqss vcmple_oqss vcmpunord_sss vcmpneq_usss vcmpnlt_uqss vcmpnle_uqss vcmpord_sss vcmpeq_usss vcmpnge_uqss vcmpngt_uqss vcmpfalse_osss vcmpneq_osss vcmpge_oqss vcmpgt_oqss vcmptrue_usss vcmpss vcomisd vcomiss vcvtdq2pd vcvtdq2ps vcvtpd2dq vcvtpd2ps vcvtps2dq vcvtps2pd vcvtsd2si vcvtsd2ss vcvtsi2sd vcvtsi2ss vcvtss2sd vcvtss2si vcvttpd2dq vcvttps2dq vcvttsd2si vcvttss2si vdivpd vdivps vdivsd vdivss vdppd vdpps vextractf128 vextractps vhaddpd vhaddps vhsubpd vhsubps vinsertf128 vinsertps vlddqu vldqqu vldmxcsr vmaskmovdqu vmaskmovps vmaskmovpd vmaxpd vmaxps vmaxsd vmaxss vminpd vminps vminsd vminss vmovapd vmovaps vmovd vmovq vmovddup vmovdqa vmovqqa vmovdqu vmovqqu vmovhlps vmovhpd vmovhps vmovlhps vmovlpd vmovlps vmovmskpd vmovmskps vmovntdq vmovntqq vmovntdqa vmovntpd vmovntps vmovsd vmovshdup vmovsldup vmovss vmovupd vmovups vmpsadbw vmulpd vmulps vmulsd vmulss vorpd vorps vpabsb vpabsw vpabsd vpacksswb vpackssdw vpackuswb vpackusdw vpaddb vpaddw vpaddd vpaddq vpaddsb vpaddsw vpaddusb vpaddusw vpalignr vpand vpandn vpavgb vpavgw vpblendvb vpblendw vpcmpestri vpcmpestrm vpcmpistri vpcmpistrm vpcmpeqb vpcmpeqw vpcmpeqd vpcmpeqq vpcmpgtb vpcmpgtw vpcmpgtd vpcmpgtq vpermilpd vpermilps vperm2f128 vpextrb vpextrw vpextrd vpextrq vphaddw vphaddd vphaddsw vphminposuw vphsubw vphsubd vphsubsw vpinsrb vpinsrw vpinsrd vpinsrq vpmaddwd vpmaddubsw vpmaxsb vpmaxsw vpmaxsd vpmaxub vpmaxuw vpmaxud vpminsb vpminsw vpminsd vpminub vpminuw vpminud vpmovmskb vpmovsxbw vpmovsxbd vpmovsxbq vpmovsxwd vpmovsxwq vpmovsxdq vpmovzxbw vpmovzxbd vpmovzxbq vpmovzxwd vpmovzxwq vpmovzxdq vpmulhuw vpmulhrsw vpmulhw vpmullw vpmulld vpmuludq vpmuldq vpor vpsadbw vpshufb vpshufd vpshufhw vpshuflw vpsignb vpsignw vpsignd vpslldq vpsrldq vpsllw vpslld vpsllq vpsraw vpsrad vpsrlw vpsrld vpsrlq vptest vpsubb vpsubw vpsubd vpsubq vpsubsb vpsubsw vpsubusb vpsubusw vpunpckhbw vpunpckhwd vpunpckhdq vpunpckhqdq vpunpcklbw vpunpcklwd vpunpckldq vpunpcklqdq vpxor vrcpps vrcpss vrsqrtps vrsqrtss vroundpd vroundps vroundsd vroundss vshufpd vshufps vsqrtpd vsqrtps vsqrtsd vsqrtss vstmxcsr vsubpd vsubps vsubsd vsubss vtestps vtestpd vucomisd vucomiss vunpckhpd vunpckhps vunpcklpd vunpcklps vxorpd vxorps vzeroall vzeroupper pclmullqlqdq pclmulhqlqdq pclmullqhqdq pclmulhqhqdq pclmulqdq vpclmullqlqdq vpclmulhqlqdq vpclmullqhqdq vpclmulhqhqdq vpclmulqdq vfmadd132ps vfmadd132pd vfmadd312ps vfmadd312pd vfmadd213ps vfmadd213pd vfmadd123ps vfmadd123pd vfmadd231ps vfmadd231pd vfmadd321ps vfmadd321pd vfmaddsub132ps vfmaddsub132pd vfmaddsub312ps vfmaddsub312pd vfmaddsub213ps vfmaddsub213pd vfmaddsub123ps vfmaddsub123pd vfmaddsub231ps vfmaddsub231pd vfmaddsub321ps vfmaddsub321pd vfmsub132ps vfmsub132pd vfmsub312ps vfmsub312pd vfmsub213ps vfmsub213pd vfmsub123ps vfmsub123pd vfmsub231ps vfmsub231pd vfmsub321ps vfmsub321pd vfmsubadd132ps vfmsubadd132pd vfmsubadd312ps vfmsubadd312pd vfmsubadd213ps vfmsubadd213pd vfmsubadd123ps vfmsubadd123pd vfmsubadd231ps vfmsubadd231pd vfmsubadd321ps vfmsubadd321pd vfnmadd132ps vfnmadd132pd vfnmadd312ps vfnmadd312pd vfnmadd213ps vfnmadd213pd vfnmadd123ps vfnmadd123pd vfnmadd231ps vfnmadd231pd vfnmadd321ps vfnmadd321pd vfnmsub132ps vfnmsub132pd vfnmsub312ps vfnmsub312pd vfnmsub213ps vfnmsub213pd vfnmsub123ps vfnmsub123pd vfnmsub231ps vfnmsub231pd vfnmsub321ps vfnmsub321pd vfmadd132ss vfmadd132sd vfmadd312ss vfmadd312sd vfmadd213ss vfmadd213sd vfmadd123ss vfmadd123sd vfmadd231ss vfmadd231sd vfmadd321ss vfmadd321sd vfmsub132ss vfmsub132sd vfmsub312ss vfmsub312sd vfmsub213ss vfmsub213sd vfmsub123ss vfmsub123sd vfmsub231ss vfmsub231sd vfmsub321ss vfmsub321sd vfnmadd132ss vfnmadd132sd vfnmadd312ss vfnmadd312sd vfnmadd213ss vfnmadd213sd vfnmadd123ss vfnmadd123sd vfnmadd231ss vfnmadd231sd vfnmadd321ss vfnmadd321sd vfnmsub132ss vfnmsub132sd vfnmsub312ss vfnmsub312sd vfnmsub213ss vfnmsub213sd vfnmsub123ss vfnmsub123sd vfnmsub231ss vfnmsub231sd vfnmsub321ss vfnmsub321sd rdfsbase rdgsbase rdrand wrfsbase wrgsbase vcvtph2ps vcvtps2ph adcx adox rdseed clac stac xstore xcryptecb xcryptcbc xcryptctr xcryptcfb xcryptofb montmul xsha1 xsha256 llwpcb slwpcb lwpval lwpins vfmaddpd vfmaddps vfmaddsd vfmaddss vfmaddsubpd vfmaddsubps vfmsubaddpd vfmsubaddps vfmsubpd vfmsubps vfmsubsd vfmsubss vfnmaddpd vfnmaddps vfnmaddsd vfnmaddss vfnmsubpd vfnmsubps vfnmsubsd vfnmsubss vfrczpd vfrczps vfrczsd vfrczss vpcmov vpcomb vpcomd vpcomq vpcomub vpcomud vpcomuq vpcomuw vpcomw vphaddbd vphaddbq vphaddbw vphadddq vphaddubd vphaddubq vphaddubw vphaddudq vphadduwd vphadduwq vphaddwd vphaddwq vphsubbw vphsubdq vphsubwd vpmacsdd vpmacsdqh vpmacsdql vpmacssdd vpmacssdqh vpmacssdql vpmacsswd vpmacssww vpmacswd vpmacsww vpmadcsswd vpmadcswd vpperm vprotb vprotd vprotq vprotw vpshab vpshad vpshaq vpshaw vpshlb vpshld vpshlq vpshlw vbroadcasti128 vpblendd vpbroadcastb vpbroadcastw vpbroadcastd vpbroadcastq vpermd vpermpd vpermps vpermq vperm2i128 vextracti128 vinserti128 vpmaskmovd vpmaskmovq vpsllvd vpsllvq vpsravd vpsrlvd vpsrlvq vgatherdpd vgatherqpd vgatherdps vgatherqps vpgatherdd vpgatherqd vpgatherdq vpgatherqq xabort xbegin xend xtest andn bextr blci blcic blsi blsic blcfill blsfill blcmsk blsmsk blsr blcs bzhi mulx pdep pext rorx sarx shlx shrx tzcnt tzmsk t1mskc valignd valignq vblendmpd vblendmps vbroadcastf32x4 vbroadcastf64x4 vbroadcasti32x4 vbroadcasti64x4 vcompresspd vcompressps vcvtpd2udq vcvtps2udq vcvtsd2usi vcvtss2usi vcvttpd2udq vcvttps2udq vcvttsd2usi vcvttss2usi vcvtudq2pd vcvtudq2ps vcvtusi2sd vcvtusi2ss vexpandpd vexpandps vextractf32x4 vextractf64x4 vextracti32x4 vextracti64x4 vfixupimmpd vfixupimmps vfixupimmsd vfixupimmss vgetexppd vgetexpps vgetexpsd vgetexpss vgetmantpd vgetmantps vgetmantsd vgetmantss vinsertf32x4 vinsertf64x4 vinserti32x4 vinserti64x4 vmovdqa32 vmovdqa64 vmovdqu32 vmovdqu64 vpabsq vpandd vpandnd vpandnq vpandq vpblendmd vpblendmq vpcmpltd vpcmpled vpcmpneqd vpcmpnltd vpcmpnled vpcmpd vpcmpltq vpcmpleq vpcmpneqq vpcmpnltq vpcmpnleq vpcmpq vpcmpequd vpcmpltud vpcmpleud vpcmpnequd vpcmpnltud vpcmpnleud vpcmpud vpcmpequq vpcmpltuq vpcmpleuq vpcmpnequq vpcmpnltuq vpcmpnleuq vpcmpuq vpcompressd vpcompressq vpermi2d vpermi2pd vpermi2ps vpermi2q vpermt2d vpermt2pd vpermt2ps vpermt2q vpexpandd vpexpandq vpmaxsq vpmaxuq vpminsq vpminuq vpmovdb vpmovdw vpmovqb vpmovqd vpmovqw vpmovsdb vpmovsdw vpmovsqb vpmovsqd vpmovsqw vpmovusdb vpmovusdw vpmovusqb vpmovusqd vpmovusqw vpord vporq vprold vprolq vprolvd vprolvq vprord vprorq vprorvd vprorvq vpscatterdd vpscatterdq vpscatterqd vpscatterqq vpsraq vpsravq vpternlogd vpternlogq vptestmd vptestmq vptestnmd vptestnmq vpxord vpxorq vrcp14pd vrcp14ps vrcp14sd vrcp14ss vrndscalepd vrndscaleps vrndscalesd vrndscaless vrsqrt14pd vrsqrt14ps vrsqrt14sd vrsqrt14ss vscalefpd vscalefps vscalefsd vscalefss vscatterdpd vscatterdps vscatterqpd vscatterqps vshuff32x4 vshuff64x2 vshufi32x4 vshufi64x2 kandnw kandw kmovw knotw kortestw korw kshiftlw kshiftrw kunpckbw kxnorw kxorw vpbroadcastmb2q vpbroadcastmw2d vpconflictd vpconflictq vplzcntd vplzcntq vexp2pd vexp2ps vrcp28pd vrcp28ps vrcp28sd vrcp28ss vrsqrt28pd vrsqrt28ps vrsqrt28sd vrsqrt28ss vgatherpf0dpd vgatherpf0dps vgatherpf0qpd vgatherpf0qps vgatherpf1dpd vgatherpf1dps vgatherpf1qpd vgatherpf1qps vscatterpf0dpd vscatterpf0dps vscatterpf0qpd vscatterpf0qps vscatterpf1dpd vscatterpf1dps vscatterpf1qpd vscatterpf1qps prefetchwt1 bndmk bndcl bndcu bndcn bndmov bndldx bndstx sha1rnds4 sha1nexte sha1msg1 sha1msg2 sha256rnds2 sha256msg1 sha256msg2 hint_nop0 hint_nop1 hint_nop2 hint_nop3 hint_nop4 hint_nop5 hint_nop6 hint_nop7 hint_nop8 hint_nop9 hint_nop10 hint_nop11 hint_nop12 hint_nop13 hint_nop14 hint_nop15 hint_nop16 hint_nop17 hint_nop18 hint_nop19 hint_nop20 hint_nop21 hint_nop22 hint_nop23 hint_nop24 hint_nop25 hint_nop26 hint_nop27 hint_nop28 hint_nop29 hint_nop30 hint_nop31 hint_nop32 hint_nop33 hint_nop34 hint_nop35 hint_nop36 hint_nop37 hint_nop38 hint_nop39 hint_nop40 hint_nop41 hint_nop42 hint_nop43 hint_nop44 hint_nop45 hint_nop46 hint_nop47 hint_nop48 hint_nop49 hint_nop50 hint_nop51 hint_nop52 hint_nop53 hint_nop54 hint_nop55 hint_nop56 hint_nop57 hint_nop58 hint_nop59 hint_nop60 hint_nop61 hint_nop62 hint_nop63`,built_in:`ip eip rip al ah bl bh cl ch dl dh sil dil bpl spl r8b r9b r10b r11b r12b r13b r14b r15b ax bx cx dx si di bp sp r8w r9w r10w r11w r12w r13w r14w r15w eax ebx ecx edx esi edi ebp esp eip r8d r9d r10d r11d r12d r13d r14d r15d rax rbx rcx rdx rsi rdi rbp rsp r8 r9 r10 r11 r12 r13 r14 r15 cs ds es fs gs ss st st0 st1 st2 st3 st4 st5 st6 st7 mm0 mm1 mm2 mm3 mm4 mm5 mm6 mm7 xmm0  xmm1  xmm2  xmm3  xmm4  xmm5  xmm6  xmm7  xmm8  xmm9 xmm10  xmm11 xmm12 xmm13 xmm14 xmm15 xmm16 xmm17 xmm18 xmm19 xmm20 xmm21 xmm22 xmm23 xmm24 xmm25 xmm26 xmm27 xmm28 xmm29 xmm30 xmm31 ymm0  ymm1  ymm2  ymm3  ymm4  ymm5  ymm6  ymm7  ymm8  ymm9 ymm10  ymm11 ymm12 ymm13 ymm14 ymm15 ymm16 ymm17 ymm18 ymm19 ymm20 ymm21 ymm22 ymm23 ymm24 ymm25 ymm26 ymm27 ymm28 ymm29 ymm30 ymm31 zmm0  zmm1  zmm2  zmm3  zmm4  zmm5  zmm6  zmm7  zmm8  zmm9 zmm10  zmm11 zmm12 zmm13 zmm14 zmm15 zmm16 zmm17 zmm18 zmm19 zmm20 zmm21 zmm22 zmm23 zmm24 zmm25 zmm26 zmm27 zmm28 zmm29 zmm30 zmm31 k0 k1 k2 k3 k4 k5 k6 k7 bnd0 bnd1 bnd2 bnd3 cr0 cr1 cr2 cr3 cr4 cr8 dr0 dr1 dr2 dr3 dr8 tr3 tr4 tr5 tr6 tr7 r0 r1 r2 r3 r4 r5 r6 r7 r0b r1b r2b r3b r4b r5b r6b r7b r0w r1w r2w r3w r4w r5w r6w r7w r0d r1d r2d r3d r4d r5d r6d r7d r0h r1h r2h r3h r0l r1l r2l r3l r4l r5l r6l r7l r8l r9l r10l r11l r12l r13l r14l r15l db dw dd dq dt ddq do dy dz resb resw resd resq rest resdq reso resy resz incbin equ times byte word dword qword nosplit rel abs seg wrt strict near far a32 ptr`,meta:`%define %xdefine %+ %undef %defstr %deftok %assign %strcat %strlen %substr %rotate %elif %else %endif %if %ifmacro %ifctx %ifidn %ifidni %ifid %ifnum %ifstr %iftoken %ifempty %ifenv %error %warning %fatal %rep %endrep %include %push %pop %repl %pathsearch %depend %use %arg %stacksize %local %line %comment %endcomment .nolist __FILE__ __LINE__ __SECT__  __BITS__ __OUTPUT_FORMAT__ __DATE__ __TIME__ __DATE_NUM__ __TIME_NUM__ __UTC_DATE__ __UTC_TIME__ __UTC_DATE_NUM__ __UTC_TIME_NUM__  __PASS__ struc endstruc istruc at iend align alignb sectalign daz nodaz up down zero default option assume public bits use16 use32 use64 default section segment absolute extern global common cpu float __utf16__ __utf16le__ __utf16be__ __utf32__ __utf32le__ __utf32be__ __float8__ __float16__ __float32__ __float64__ __float80m__ __float80e__ __float128l__ __float128h__ __Infinity__ __QNaN__ __SNaN__ Inf NaN QNaN SNaN float8 float16 float32 float64 float80m float80e float128l float128h __FLOAT_DAZ__ __FLOAT_ROUND__ __FLOAT__`},contains:[e.COMMENT(`;`,`$`,{relevance:0}),{className:`number`,variants:[{begin:`\\b(?:([0-9][0-9_]*)?\\.[0-9_]*(?:[eE][+-]?[0-9_]+)?|(0[Xx])?[0-9][0-9_]*(\\.[0-9_]*)?(?:[pP](?:[+-]?[0-9_]+)?)?)\\b`,relevance:0},{begin:`\\$[0-9][0-9A-Fa-f]*`,relevance:0},{begin:`\\b(?:[0-9A-Fa-f][0-9A-Fa-f_]*[Hh]|[0-9][0-9_]*[DdTt]?|[0-7][0-7_]*[QqOo]|[0-1][0-1_]*[BbYy])\\b`},{begin:`\\b(?:0[Xx][0-9A-Fa-f_]+|0[DdTt][0-9_]+|0[QqOo][0-7_]+|0[BbYy][0-1_]+)\\b`}]},e.QUOTE_STRING_MODE,{className:`string`,variants:[{begin:`'`,end:`[^\\\\]'`},{begin:"`",end:"[^\\\\]`"}],relevance:0},{className:`symbol`,variants:[{begin:`^\\s*[A-Za-z._?][A-Za-z0-9_$#@~.?]*(:|\\s+label)`},{begin:`^\\s*%%[A-Za-z0-9_$#@~.?]*:`}],relevance:0},{className:`subst`,begin:`%[0-9]+`,relevance:0},{className:`subst`,begin:`%!S+`,relevance:0},{className:`meta`,begin:/^\s*\.[\w_-]+/}]}}function lu(e,t){return e.replace(/!\[([\s\S]*?)\]\(themed-image:\/\/([^\s)]+)\)/g,(e,n,r)=>{let i=n.replace(/\s*\n\s*/g,` `).trim();return i.includes(`](`)&&!i.slice(0,i.indexOf(`](`)).includes(`[`)&&(i=`[`+i),(i.match(/\[/g)||[]).length-(i.match(/\]/g)||[]).length>0&&i.startsWith(`[`)&&(i=i.slice(1)),`![${i.replace(/\[([^\]]*)\]\([^)]*\)/g,`$1`).replace(/[\[\]<>]/g,``).replace(/"/g,`&quot;`)}](${t}gpu-glossary/assets/${r})\n\n> ${i}\n\n`})}var Q=r();au.registerLanguage(`cpp`,ou),au.registerLanguage(`python`,su),au.registerLanguage(`nasm`,cu);var uu=new en({gfm:!0,breaks:!1});uu.use({renderer:{code({text:e,lang:t}){let n=t?.split(/\s/)[0]??``,r=[`c`,`cuda`].includes(n)?`cpp`:[`sass`,`ptx`].includes(n)?`nasm`:n,i=au.getLanguage(r)?au.highlight(e,{language:r}).value:au.highlight(e,{language:`cpp`,ignoreIllegals:!0}).value;return`<div class="source-code"><span>${n||`TEXT`}</span><pre><code>${i}</code></pre></div>`}}}),uu.use({extensions:[{name:`mathBlock`,level:`block`,start:e=>e.indexOf(`$$`),tokenizer(e){let t=/^\$\$\s*\n?([\s\S]+?)\$\$(?:\n|$)/.exec(e);if(t)return{type:`mathBlock`,raw:t[0],text:t[1]}},renderer(e){return iu.renderToString(e.text,{displayMode:!0,throwOnError:!1})}},{name:`mathInline`,level:`inline`,start:e=>e.indexOf(`$`),tokenizer(e){let t=/^\$([^\n$]+?)\$(?!\d)/.exec(e);if(t)return{type:`mathInline`,raw:t[0],text:t[1]}},renderer(e){return iu.renderToString(e.text,{throwOnError:!1})}}]});function du({doc:e,onTopic:t}){let n=(0,s.useMemo)(()=>{let t=e.markdown.replace(/^---\n[\s\S]*?\n---\n/,``);return t=lu(t,i(``)),t=t.replace(/\]\(\/gpu-glossary(?:\/([\w/-]+))?(#[^)]*)?\)/g,(e,t,n)=>{let r=t?t.split(`/`).at(-1):`readme`;return d[r]?`](#gpu-topic=${r}${n??``})`:`](https://modal.com/gpu-glossary/${t??``}${n??``})`}),t=t.replace(/\]\(\/(?!gpu-glossary)([^)]*)\)/g,`](https://modal.com/$1)`),Xr.sanitize(uu.parse(t,{async:!1}),{ADD_TAGS:[`semantics`,`annotation`,`math`,`mrow`,`mi`,`mo`,`mn`,`msup`,`mfrac`,`mtext`],ADD_ATTR:[`target`,`rel`]})},[e]);return(0,Q.jsx)(`div`,{className:`gpu-prose`,onClick:e=>{let n=e.target.closest(`a`);if(!n)return;let r=n.getAttribute(`href`)??``;r.startsWith(`#gpu-topic=`)?(e.preventDefault(),t(r.slice(11).split(`#`)[0])):r.startsWith(`https:`)&&(n.target=`_blank`,n.rel=`noopener noreferrer`)},dangerouslySetInnerHTML:{__html:n}})}function fu({text:e}){return(0,Q.jsx)(`div`,{className:`gpu-formula`,dangerouslySetInnerHTML:{__html:iu.renderToString(e,{displayMode:!0,throwOnError:!1})}})}function $({x:e,y:t,w:n=160,h:r=70,title:i,sub:a,tone:o=``,active:s=!1,topic:c,onTopic:l,hint:u}){return(0,Q.jsxs)(`g`,{transform:`translate(${e} ${t})`,className:`gpu-node ${o} ${s?`is-active`:``}`,role:c?`button`:void 0,tabIndex:c?0:void 0,"aria-label":c?`学习 ${i}`:void 0,"data-topic":c,"data-hint":u??`${i}：${a??`点击固定详细解释`}`,onClick:()=>c&&l?.(c),onKeyDown:e=>{c&&(e.key===`Enter`||e.key===` `)&&(e.preventDefault(),l?.(c))},children:[(0,Q.jsx)(`rect`,{width:n,height:r,rx:9}),(0,Q.jsx)(`text`,{x:n/2,y:a?r/2-4:r/2+5,textAnchor:`middle`,className:`node-title`,children:i}),a&&(0,Q.jsx)(`text`,{x:n/2,y:r/2+17,textAnchor:`middle`,className:`node-sub`,children:a})]})}function pu({d:e,label:t,x:n,y:r,active:i=!1,tone:a=`blue`,hint:o=`数据或控制关系；方向由箭头表示`}){return(0,Q.jsxs)(`g`,{className:`gpu-wire ${a} ${i?`is-active`:``}`,"data-hint":o,children:[(0,Q.jsx)(`path`,{d:e,markerEnd:`url(#gpu-arrow)`}),(0,Q.jsx)(`path`,{d:e,className:`wire-hit`}),t&&(0,Q.jsx)(`text`,{x:n,y:r,className:`wire-label`,children:t})]})}function mu({children:e,label:t}){return(0,Q.jsxs)(`svg`,{viewBox:`0 0 900 520`,className:`gpu-svg`,role:`group`,"aria-label":t,children:[(0,Q.jsxs)(`defs`,{children:[(0,Q.jsx)(`pattern`,{id:`gpu-dots`,width:`20`,height:`20`,patternUnits:`userSpaceOnUse`,children:(0,Q.jsx)(`circle`,{cx:`1`,cy:`1`,r:`.8`,fill:`currentColor`,opacity:`.12`})}),(0,Q.jsx)(`marker`,{id:`gpu-arrow`,viewBox:`0 0 10 10`,refX:`9`,refY:`5`,markerWidth:`6`,markerHeight:`6`,orient:`auto-start-reverse`,children:(0,Q.jsx)(`path`,{d:`M0 0L10 5L0 10z`,fill:`context-stroke`})})]}),(0,Q.jsx)(`rect`,{width:`900`,height:`520`,fill:`url(#gpu-dots)`}),e]})}function hu({x:e=40,y:t=40,children:n}){return(0,Q.jsx)(`text`,{x:e,y:t,className:`scene-caption`,children:n})}function gu({items:e}){return(0,Q.jsx)(`div`,{className:`gpu-metrics`,children:e.map(e=>(0,Q.jsxs)(`div`,{className:e.tone??``,tabIndex:0,"data-hint":e.hint,children:[(0,Q.jsx)(`span`,{children:e.label}),(0,Q.jsx)(`strong`,{children:e.value})]},e.label))})}function _u({topic:e,onTopic:t}){let[n,r]=(0,s.useState)(`all`),[i,a]=(0,s.useState)(e),[o,c]=(0,s.useState)({}),f=(0,s.useRef)(null),m=(0,s.useMemo)(()=>l.filter(e=>n===`all`||e.group===n).map(e=>{let t=u.findIndex(t=>t.id===e.group),r=l.filter(t=>t.group===e.group),i=r.findIndex(t=>t.id===e.id);if(n!==`all`){let t=2*Math.PI*i/r.length;return{...e,x:450+Math.cos(t)*310,y:260+Math.sin(t)*190}}let a=-Math.PI/2+t*2*Math.PI/5+(i/(r.length-1||1)-.5)*.96,o=i%2?190:231;return{...e,x:450+Math.cos(a)*o*1.55,y:260+Math.sin(a)*o}}),[n]),h=m.map(e=>({...e,...o[e.id]})),g=Object.fromEntries(h.map(e=>[e.id,e])),_=i||e,v=[...p,...l.flatMap(e=>e.related.map(t=>({from:e.id,to:t,type:`原文关联`,description:`${e.title}原文链接到${d[t].title}；不额外假定前置依赖关系`})))].filter(e=>g[e.from]&&g[e.to]),y=new Set(v.filter(e=>e.from===_||e.to===_).flatMap(e=>[e.from,e.to])),b=v.filter(e=>e.from===_||e.to===_).filter((e,t,n)=>n.findIndex(t=>t.from===e.from&&t.to===e.to)===t);return(0,Q.jsxs)(`div`,{className:`knowledge-graph`,children:[(0,Q.jsx)(`div`,{className:`gpu-presets`,children:[{id:`all`,title:`全部 85 篇`},...u].map(e=>(0,Q.jsx)(`button`,{"aria-pressed":n===e.id,onClick:()=>r(e.id),children:e.title},e.id))}),(0,Q.jsxs)(mu,{label:`全部 GPU 知识概念的真实文档关联和类型化语义关系图`,children:[v.map((e,t)=>{let n=g[e.from],r=g[e.to],i=e.from===_||e.to===_;return(0,Q.jsxs)(`g`,{"data-hint":`${e.type}：${e.description}`,children:[(0,Q.jsx)(`path`,{d:`M${n.x} ${n.y}L${r.x} ${r.y}`,className:`graph-edge ${i?`active`:``}`,markerEnd:i?`url(#gpu-arrow)`:void 0}),(0,Q.jsx)(`path`,{d:`M${n.x} ${n.y}L${r.x} ${r.y}`,className:`wire-hit`})]},t)}),(0,Q.jsx)(`text`,{x:450,y:251,textAnchor:`middle`,className:`graph-center`,children:`GPU`}),(0,Q.jsxs)(`text`,{x:450,y:276,textAnchor:`middle`,className:`chart-tick`,children:[m.length,` concepts`]}),h.map(e=>(0,Q.jsxs)(`g`,{transform:`translate(${e.x} ${e.y})`,role:`button`,tabIndex:0,"aria-label":`学习 ${e.title}`,"data-topic":e.id,onMouseEnter:()=>a(e.id),onFocus:()=>a(e.id),onPointerDown:t=>{t.stopPropagation(),f.current={id:e.id,x:t.clientX,y:t.clientY,moved:!1},t.currentTarget.setPointerCapture(t.pointerId)},onPointerMove:t=>{let n=f.current;if(!n||n.id!==e.id||Math.hypot(t.clientX-n.x,t.clientY-n.y)<4)return;let r=t.currentTarget.ownerSVGElement?.getScreenCTM();if(!r)return;n.moved=!0;let i=new DOMPoint(t.clientX,t.clientY).matrixTransform(r.inverse());c(t=>({...t,[e.id]:{x:Math.max(25,Math.min(875,i.x)),y:Math.max(25,Math.min(495,i.y))}}))},onPointerUp:e=>{e.currentTarget.releasePointerCapture(e.pointerId)},onPointerCancel:()=>{f.current=null},onClick:()=>{f.current?.moved||t(e.id),f.current=null},onKeyDown:n=>{n.key===`Enter`&&t(e.id)},className:`graph-node group-${e.group} ${e.id===_?`selected`:``} ${y.has(e.id)?`related`:``}`,children:[(0,Q.jsx)(`circle`,{r:e.id===_?10:6}),(0,Q.jsx)(`text`,{x:e.x<450?-13:13,y:5,textAnchor:e.x<450?`end`:`start`,className:e.id===_||y.has(e.id)?`graph-label show`:`graph-label`,children:e.title.length>15?e.title.slice(0,15)+`…`:e.title})]},e.id))]}),(0,Q.jsxs)(`div`,{className:`graph-relations`,children:[(0,Q.jsxs)(`h3`,{children:[d[_]?.title,` · 直接关系`]}),b.slice(0,12).map((e,n)=>(0,Q.jsxs)(`button`,{onClick:()=>t(e.from===_?e.to:e.from),children:[(0,Q.jsx)(`span`,{children:e.type}),(0,Q.jsx)(`b`,{children:d[e.from===_?e.to:e.from].title}),(0,Q.jsx)(`small`,{children:e.description})]},n)),!b.length&&(0,Q.jsx)(`p`,{children:`当前分类下没有直接相邻节点；选择全部知识查看跨领域联系。`})]})]})}function vu({params:e,step:t,onTopic:n,onStep:r}){let i=[`GPU`,`GPC`,`TPC`,`SM`,`执行管线`,`存储资源`],a=(e,t)=>{n(e),r(t)};return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`div`,{className:`gpu-breadcrumb`,children:i.map((e,n)=>(0,Q.jsx)(`button`,{onClick:()=>r(n),"aria-pressed":n===t,children:e},e))}),t>=3?(0,Q.jsx)(xu,{arch:e.arch,step:t,onTopic:n}):(0,Q.jsxs)(mu,{label:`GPU GPC TPC SM 可逐层探索的架构示意`,children:[(0,Q.jsxs)(hu,{children:[`GPU COMPUTE DIE ·`,` `,e.arch===90?`HOPPER / SM90`:`BLACKWELL / SM100`,` · 缩小数量的组织示意`]}),(0,Q.jsx)(`rect`,{x:`32`,y:`60`,width:`836`,height:`375`,rx:`15`,className:`chip-outline`}),[0,1].map(e=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)($,{x:50+e*410,y:78,w:390,h:38,title:`GPC ${e}`,tone:`neutral`,active:t===1,topic:`graphics-processing-cluster`,onTopic:e=>a(e,1)}),[0,1].map(n=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)($,{x:60+e*410+n*198,y:128,w:182,h:34,title:`TPC ${e*2+n}`,active:t===2,topic:`texture-processing-cluster`,onTopic:e=>a(e,2)}),[0,1].map(r=>(0,Q.jsx)($,{x:60+e*410+n*198,y:173+r*99,w:182,h:86,title:`SM ${e*4+n*2+r}`,sub:r===0?`Schedulers · State · Cores`:`逻辑任务在此驻留`,tone:`green`,active:t===3,topic:`streaming-multiprocessor`,onTopic:e=>a(e,3)},r))]},n))]},e)),(0,Q.jsx)($,{x:60,y:382,w:780,h:36,title:`L2 CACHE · 所有 SM 共享`,tone:`blue`,topic:`memory-hierarchy`,onTopic:n}),(0,Q.jsx)(pu,{d:`M450 435V460`,active:t>=5,label:`内存接口`,x:462,y:453}),(0,Q.jsx)($,{x:240,y:465,w:420,h:38,title:`HBM · GLOBAL MEMORY`,tone:`blue`,active:t===5,topic:`gpu-ram`,onTopic:n})]}),(0,Q.jsxs)(`div`,{className:`sm-detail`,children:[(0,Q.jsxs)(`div`,{className:`sm-detail-heading`,children:[(0,Q.jsx)(`span`,{children:`SM 内部放大`}),(0,Q.jsx)(`small`,{children:e.arch===90?`Hopper 示例：4 调度器 · 128 FP32 CUDA Cores · 4 Tensor Cores`:`Blackwell：包含 TMEM 的概念视图，单元数不按比例`})]}),(0,Q.jsx)(`div`,{className:`sm-modules`,children:[[`warp-scheduler`,`Warp Scheduler`,`派发就绪指令`,`orange`],[`register-file`,`Register File`,`保存线程状态`,`blue`],[`cuda-core`,`CUDA Core`,`标量算术`,`green`],[`tensor-core`,`Tensor Core`,`矩阵乘加`,`purple`],[`special-function-unit`,`SFU`,`特殊数学函数`,`green`],[`load-store-unit`,`LSU`,`加载 / 存储`,`blue`],[`shared-memory`,`L1 / Shared`,`同片资源 · 不同语义`,`blue`],[e.arch===90?`tensor-memory-accelerator`:`tensor-memory`,e.arch===90?`TMA`:`TMEM`,e.arch===90?`异步多维搬运`:`专用矩阵存储`,`purple`]].map(([e,t,r,i])=>(0,Q.jsxs)(`button`,{className:`module ${i}`,"data-topic":e,onClick:()=>n(e),children:[(0,Q.jsx)(`b`,{children:t}),(0,Q.jsx)(`span`,{children:r})]},e))})]})]})}function yu({params:e,step:t,onTopic:n}){let r=e.blocks*e.threads,i=Math.min(r,e.elements),a=Math.ceil(e.blocks/4);return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`CUDA kernel 从主机启动到线程执行结果写回`,children:[(0,Q.jsx)($,{x:36,y:30,w:175,h:64,title:`CPU HOST`,sub:`提交 launch`,active:t===0,topic:`cuda-runtime-api`,onTopic:n}),(0,Q.jsx)(pu,{d:`M211 62H300`,active:t>0,label:`异步提交`,x:225,y:46}),(0,Q.jsx)($,{x:300,y:30,w:560,h:64,title:`GRID · ${e.blocks} BLOCKS × ${e.threads} THREADS`,sub:`${r.toLocaleString()} 个逻辑线程 · 并非全部同时驻留`,active:t===1,topic:`thread-block-grid`,onTopic:n}),(0,Q.jsx)(hu,{x:38,y:133,children:`BLOCK QUEUE · 调度顺序为示意，不是 CUDA 顺序保证`}),Array.from({length:e.blocks},(r,i)=>{let a=t>=2&&t<6&&i<4;return(0,Q.jsx)($,{x:38+i%8*103,y:150+Math.floor(i/8)*48,w:94,h:38,title:`B${i}`,tone:t===6?`green`:a?`orange`:``,active:a,topic:`thread-block`,onTopic:n,hint:`Block ${i}：${e.threads} 个线程、${Math.ceil(e.threads/32)} 个 warp；${t===6?`已完成`:a?`示意第一波驻留`:`等待或尚未派发`}`},i)}),[0,1,2,3].map(r=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)(pu,{d:`M${115+r*211} 246V274`,active:t>=2&&r<e.blocks}),(0,Q.jsx)($,{x:38+r*211,y:280,w:191,h:70,title:`SM ${r}`,sub:r<e.blocks?`第一波：B${r}`:`无分配的 block`,tone:`green`,active:t>=2&&t<=5&&r<e.blocks,topic:`streaming-multiprocessor`,onTopic:n})]},r)),(0,Q.jsx)(hu,{x:38,y:380,children:`BLOCK 0 · WARP 0 · 每个格子是逻辑线程，不是固定核心`}),Array.from({length:32},(r,i)=>(0,Q.jsx)($,{x:38+i%16*51.5,y:397+Math.floor(i/16)*43,w:43,h:34,title:`${i}`,tone:t===4&&i>=e.elements?`orange`:t>=3?`green`:``,active:t===5,topic:`thread`,onTopic:n,hint:`线程 lane ${i}：i=${i}；${i<e.elements?`i<N，可计算 a[i]+b[i]`:`越界线程被屏蔽`}`},i))]}),(0,Q.jsx)(gu,{items:[{label:`被覆盖的元素`,value:`${i} / ${e.elements}`,hint:`有效线程数 = min(grid×block, N)`},{label:`Warps / Block`,value:Math.ceil(e.threads/32),hint:`每 32 个连续线性线程构成一个 warp`},{label:`示意波次`,value:a,hint:`本图每 SM 每波只放一个块，不代表真实资源占用模型`,tone:`orange`}]}),r<e.elements&&(0,Q.jsxs)(`p`,{className:`gpu-callout red`,children:[`Grid 覆盖不足：有 `,e.elements-r,` 个元素不会被处理。增大 Grid size。`]})]})}function bu({params:e,step:t,onTopic:n}){let r=e.route,i=r===3,a=r===4;return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`区分全局、缓存与共享内存访问的真实语义路径`,children:[(0,Q.jsx)(hu,{children:`MEMORY ADDRESS SPACES ≠ A SINGLE FIXED CHAIN`}),(0,Q.jsx)(pu,{d:a?`M226 100H305`:`M305 100H226`,active:t>=1,label:a?`WRITE`:`READ RESULT`,x:231,y:85}),(0,Q.jsx)(pu,{d:a?`M395 134V220`:`M395 220V134`,active:!i&&t>=2}),(0,Q.jsx)(pu,{d:`M610 100H485`,active:i&&t>=2,label:`Shared read · 独立片上路径`,x:496,y:83}),(0,Q.jsx)(pu,{d:a?`M485 255H610`:`M610 255H485`,active:!i&&r>0&&t>=2}),(0,Q.jsx)(pu,{d:a?`M734 290V382`:`M734 382V290`,active:!i&&r>=2&&t>=3,label:a?`WRITEBACK`:`HBM READ`,x:750,y:340}),[{id:`registers`,x:36,y:64,w:190,title:`REGISTERS`,sub:`线程私有 · 极小 · 片上`,hit:t>=4},{id:`load-store-unit`,x:305,y:64,w:180,title:`LSU`,sub:a?`WRITE REQUEST`:`LOAD REQUEST`,hit:t===1},{id:`shared-memory`,x:610,y:64,w:245,title:`SHARED MEMORY`,sub:`块内显式共享 · 片上`,hit:i&&t>=2},{id:`l1-data-cache`,x:305,y:220,w:180,title:`L1 CACHE`,sub:`SM 私有缓存 · 片上`,hit:!i&&t>=2},{id:`memory-hierarchy`,x:610,y:220,w:245,title:`L2 CACHE`,sub:`SM 间共享缓存 · 片上`,hit:!i&&r>0&&t>=2},{id:`gpu-ram`,x:610,y:382,w:245,title:`HBM / GPU RAM`,sub:`容量大 · 片外 DRAM`,hit:!i&&r>=2&&t>=2}].map(e=>(0,Q.jsx)($,{...e,h:72,tone:`blue`,active:e.hit,topic:e.id,onTopic:n},e.title)),(0,Q.jsx)(hu,{x:38,y:342,children:`作用域：Thread / Block / Device`}),(0,Q.jsx)(hu,{x:38,y:370,children:`容量：小且快 → 大且远`}),(0,Q.jsx)(hu,{x:38,y:420,children:i?`当前：SHARED READ，不经过 L1/L2 查找`:a?`当前：GLOBAL WRITE，写回策略依架构而异`:`当前命中层：${[`L1`,`L2`,`HBM`][r]}`})]}),(0,Q.jsx)(gu,{items:[{label:`访存空间`,value:i?`Shared`:`Global`,hint:`内存空间决定可见范围和访问规则`},{label:`服务位置`,value:i?`ON CHIP`:r===0?`L1`:r===1?`L2`:a?`WRITEBACK`:`HBM`,hint:`缓存命中或未命中决定 global 读在哪里得到数据`},{label:`消费者状态`,value:t>=4?`READY`:`WAITING`,hint:`依赖加载结果的指令必须等到操作数就绪`,tone:t>=4?`green`:`orange`}]})]})}function xu({arch:e,step:t,onTopic:n}){return(0,Q.jsxs)(mu,{label:`局部放大的 SM 内部调度、计算与存储结构`,children:[(0,Q.jsxs)(hu,{children:[`SM · LOCAL EXPLORER ·`,` `,e===90?`HOPPER SM90（计数示例）`:`BLACKWELL（仅关系示意，不按比例）`]}),(0,Q.jsx)(`rect`,{x:`32`,y:`62`,width:`836`,height:`442`,rx:`14`,className:`chip-outline`}),[0,1,2,3].map(r=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)($,{x:50+r*204,y:82,w:188,h:52,title:`SCHEDULER ${r}`,sub:`选择 eligible warp`,tone:`orange`,active:t===3,topic:`warp-scheduler`,onTopic:n}),(0,Q.jsx)(pu,{d:`M${144+r*204} 134V156`,active:t>=3}),(0,Q.jsx)($,{x:50+r*204,y:160,w:188,h:48,title:`REGISTER FILE`,sub:`线程状态 · 物理寄存器`,tone:`blue`,active:t===5,topic:`register-file`,onTopic:n}),(0,Q.jsx)($,{x:50+r*204,y:227,w:188,h:55,title:`CUDA CORES`,sub:e===90?`32 个 FP32 单元 / 分区`:`标量算术管线`,tone:`green`,active:t===4,topic:`cuda-core`,onTopic:n}),(0,Q.jsx)($,{x:50+r*204,y:296,w:188,h:55,title:`TENSOR CORE`,sub:`逻辑矩阵乘加`,tone:`purple`,active:t===4,topic:`tensor-core`,onTopic:n}),(0,Q.jsx)($,{x:50+r*204,y:365,w:89,h:42,title:`LSU`,tone:`blue`,topic:`load-store-unit`,onTopic:n}),(0,Q.jsx)($,{x:149+r*204,y:365,w:89,h:42,title:`SFU`,tone:`green`,topic:`special-function-unit`,onTopic:n})]},r)),(0,Q.jsx)($,{x:50,y:433,w:580,h:49,title:`L1 CACHE / SHARED MEMORY`,sub:`共享部分物理资源，不同逻辑管理方式`,tone:`blue`,active:t===5,topic:`l1-data-cache`,onTopic:n}),(0,Q.jsx)($,{x:649,y:433,w:202,h:49,title:e===90?`TMA`:`TMEM`,sub:e===90?`异步数据搬运`:`专用 Tensor 存储`,tone:`purple`,active:t===5,topic:e===90?`tensor-memory-accelerator`:`tensor-memory`,onTopic:n})]})}function Su(e,t){if(!Number.isFinite(e)||e<=0)throw RangeError(`${t} must be positive`)}function Cu(e,t=4,n=0){if(!Number.isInteger(e)||e<0||![4,8,16].includes(t)||n<0||!Number.isInteger(n))throw RangeError(`Invalid memory access`);let r=new Set,i=Array.from({length:32},(r,i)=>n+i*e*t);for(let e of i)for(let n=0;n<t;n++)r.add(Math.floor((e+n)/32));let a=new Set(i.flatMap(e=>Array.from({length:t},(t,n)=>e+n))).size;return{addresses:i,sectors:[...r].sort((e,t)=>e-t),transactions:r.size,efficiency:a/(r.size*32)*100}}function wu(e){if(!Number.isInteger(e)||e<0)throw RangeError(`Invalid stride`);let t=Array.from({length:32},(t,n)=>n*e),n=Array.from({length:32},()=>new Set);return t.forEach(e=>n[e%32].add(e)),{addresses:t,banks:n.map(e=>[...e]),degree:Math.max(...n.map(e=>e.size)),broadcast:e===0}}var Tu={warps:64,blocks:32,registers:65536,sharedKiB:228,maxBlockKiB:227},Eu={...Tu,sharedKiB:164,maxBlockKiB:163};function Du(e){return e.device===80?Eu:e.device===0?{warps:e.smWarps,blocks:e.smBlocks,registers:e.smRegisters,sharedKiB:e.smShared,maxBlockKiB:e.smShared}:Tu}function Ou(e,t,n,r=Tu){if(!Number.isInteger(e)||e<1||e>1024||!Number.isInteger(t)||t<1||t>255||n<0)throw RangeError(`Invalid resource configuration`);let i=Math.ceil(e/32),a=Math.ceil(t*32/256)*256*i,o=Math.ceil(n*1024/256)*256,s={"Warp 槽位":Math.floor(r.warps/i),"Block 上限":r.blocks,寄存器:Math.floor(r.registers/a),共享内存:n>r.maxBlockKiB?0:o?Math.floor(r.sharedKiB*1024/o):r.blocks},c=Math.max(0,Math.min(...Object.values(s))),l=c*i;return{blocks:c,warps:l,percent:l/r.warps*100,warpsPerBlock:i,regsPerBlock:a,sharedPerBlock:o,resources:s,limiting:Object.entries(s).filter(([,e])=>e===c).map(([e])=>e)}}function ku(e,t,n,r,i=0){Su(e,`peak`),Su(t,`bandwidth`),Su(n,`flops`),Su(r,`bytes`);let a=n/r,o=Math.min(e,t*a);return{intensity:a,bound:o,ridge:e/t,bottleneck:t*a<e?`memory`:`compute`,invalidMeasurement:i>o,computeMs:n/e,memoryMs:r/t}}function Au(e,t,n,r,i=0){return{lx:Math.min(-3,Math.floor(Math.log2(Math.min(e,n)))-1),hx:Math.max(13,Math.ceil(Math.log2(Math.max(e,n)))+1),ly:Math.min(-3,Math.floor(Math.log2(Math.min(t,i>0?i:t)))-1),hy:Math.max(12,Math.ceil(Math.log2(Math.max(r,i)))+1)}}function ju(e,t){if(t===0)return 0;let n=e.findIndex(e=>t===1?e?.operation===`load`:t===2?!!e&&e.warp>0:t===3?e===null:e?.operation===`alu`);return n<0?null:n}function Mu(e,t,n){if(!Number.isInteger(e)||e<1||e>64||t<1||n<1)throw RangeError(`Invalid scheduler configuration`);let r=Array(e).fill(0),i=Array(e).fill(0),a=[],o=[],s=0,c=0;for(;r.some(e=>e<n+1)&&a.length<16384;){let l=a.length,u=null,d=r.map((e,t)=>e>=n+1?`done`:i[t]>l?`stall`:`ready`);for(let n=0;n<e;n++){let a=(s+n)%e;if(d[a]===`ready`){u={warp:a,operation:r[a]===0?`load`:`alu`},d[a]=`issue`,i[a]=l+(r[a]===0?t:1),r[a]++,s=(a+1)%e,c++;break}}a.push(d),o.push(u)}return{timeline:a,events:o,cycles:a.length,issued:c,efficiency:c/a.length*100}}function Nu(e,t,n){Su(e,`kernels`),Su(t,`launch`),Su(n,`compute`);let r=0;for(let i=0;i<e;i++)r=Math.max(r,(i+1)*t)+n;return{traditional:r,graph:t+e*n,hostTraditional:e*t,hostGraph:t}}function Pu(e,t){if(!e.length||!t.length||e[0].length!==t.length)throw RangeError(`Matrix shape mismatch`);return e.map(e=>t[0].map((n,r)=>e.reduce((e,n,i)=>e+n*t[i][r],0)))}function Fu({params:e,step:t,onTopic:n}){let r=e.threshold,i=32-r,a=+(r>0)+ +(i>0),o=100/a;return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`32 lane 分支掩码与汇合`,children:[(0,Q.jsxs)(hu,{children:[`ONE WARP · x[lane] = lane · 条件：lane < `,r]}),Array.from({length:32},(e,i)=>{let a=i<r,o=t<2||t===4||t===2&&a||t===3&&!a;return(0,Q.jsx)($,{x:42+i%8*103,y:75+Math.floor(i/8)*69,w:89,h:53,title:`T${i.toString().padStart(2,`0`)}`,sub:`${a?`A`:`B`} · ${o?`ACTIVE`:`MASKED`}`,tone:o?a?`green`:`blue`:`neutral`,active:o&&t>1,topic:`warp-divergence`,onTopic:n,hint:`Lane ${i}: ${i} < ${r} 为 ${a?`true`:`false`}，进入 ${a?`A`:`B`}；当前${o?`参与指令`:`被掩码屏蔽`}`},i)}),(0,Q.jsx)(pu,{d:`M250 354V386H320`,active:t===2,tone:`green`}),(0,Q.jsx)(pu,{d:`M660 354V386H580`,active:t===3}),(0,Q.jsx)($,{x:318,y:365,w:264,h:62,title:t===4?`RECONVERGED`:`ACTIVE LANE MASK`,sub:t===2?`${r} 个 lane 执行 A`:t===3?`${i} 个 lane 执行 B`:`每条指令只更新参与的线程`,active:t===4,topic:`warp-execution-state`,onTopic:n}),(0,Q.jsxs)(hu,{x:42,y:475,children:[`A:`,` `,Array.from({length:32},(e,t)=>t<r?`1`:`0`).join(``),` · B 使用互补掩码`]})]}),(0,Q.jsx)(gu,{items:[{label:`路径分组`,value:`A ${r} / B ${i}`,hint:`以 lane 编号为输入，阈值决定参与的分支`},{label:`分支指令槽`,value:4*a,hint:`每条非空分支固定 4 条指令；不含判断和共同代码`},{label:`有效 Lane 利用率`,value:`${o.toFixed(0)}%`,hint:`等长分支的有效 lane-instructions / 已发射 lane-instructions，不是硬件 branch efficiency`,tone:a===1?`green`:`orange`}]})]})}function Iu({id:e,params:t,step:n,onParam:r}){let i=e===`banks`,a=t.stride,o=Cu(a,i?4:t.bytes===12?8:t.bytes,t.offset??0),s=wu(a),c=t.lane??0,l=i?s.addresses[c]%32:Math.floor(o.addresses[c]/32),u=i?Array.from({length:32},(e,t)=>t):o.sectors,d=u.indexOf(l),f=64+c%16*51,p=91+Math.floor(c/16)*56,m=64+d%16*51,h=291+Math.floor(d/16)*60;return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:i?`线程到共享内存 Bank 的映射`:`线程到 32 字节内存 sector 的映射`,children:[(0,Q.jsxs)(hu,{children:[i?`THREADS · 每 lane 读取一个 32-bit word`:`THREADS · 32 个逻辑请求`,` `,`· 点击线程追踪地址`]}),Array.from({length:32},(e,t)=>(0,Q.jsx)($,{x:42+t%16*51,y:65+Math.floor(t/16)*56,w:44,h:43,title:`${t}`,sub:`lane`,active:c===t,tone:c===t?`blue`:``,topic:`lane-${t}`,onTopic:()=>r(`lane`,t),hint:`lane ${t} → 字节地址 ${i?s.addresses[t]*4:o.addresses[t]} → ${i?`Bank`:`Sector`} ${i?s.addresses[t]%32:Math.floor(o.addresses[t]/32)}；点击追踪`},t)),n>=1&&(0,Q.jsx)(pu,{d:`M${f} ${p+30}C${f} 220 ${m} 220 ${m} ${h-22}`,active:!0,label:i?`word ${s.addresses[c]} % 32 = bank ${l}`:`byte ${o.addresses[c]} / 32 → sector ${l}`,x:185,y:224,hint:`选中线程的地址映射；只突出一条连线，其他请求仍参与统计`}),(0,Q.jsx)(hu,{x:42,y:260,children:i?`32 BANKS · 同 Bank 的不同地址排队`:`32B SECTORS · 不连续地址段按编号压缩显示`}),u.map((e,t)=>{let a=i?s.banks[e].length:1;return(0,Q.jsx)($,{x:42+t%16*51,y:275+Math.floor(t/16)*60,w:44,h:48,title:`${e}`,sub:i?`${a}字`:`32B`,active:e===l&&n>=2,tone:i&&a>1?`red`:`blue`,topic:`memory-${e}`,onTopic:()=>r(`lane`,i?Math.max(0,s.addresses.findIndex(t=>t%32===e)):Math.max(0,o.addresses.findIndex(t=>Math.floor(t/32)===e))),hint:i?`Bank ${e}：${a} 个不同 word，${a>1?`必须分轮服务`:`可并行或无需访问`}；相同 word 可广播`:`Sector ${e}：字节地址 ${e*32} 至 ${e*32+31}，一次 sector 覆盖 32B`},e)}),i&&(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(hu,{x:42,y:432,children:[`服务队列 ·`,` `,s.broadcast?`相同 word 广播给全部 lanes`:s.degree>1?`最长队列需要 ${s.degree} 轮`:`不同 Bank 并行，无冲突`]}),Array.from({length:32},(e,t)=>(0,Q.jsx)(`rect`,{x:42+t*25.5,y:453,width:20,height:20,rx:`3`,className:t<s.degree?s.degree>1?`queue-red`:`queue-green`:`queue-empty`,"data-hint":`服务轮次 ${t+1}：${t<s.degree?`模型需要`:`无需此轮`}`},t))]})]}),(0,Q.jsx)(gu,{items:i?[{label:`Word Stride`,value:a,hint:`以 4 字节 word 为单位，不是字节`},{label:`最长 Bank 队列`,value:`${s.degree} 轮`,hint:`同 bank 的不同 word 数的最大值，同地址广播只计一个`,tone:s.degree>1?`red`:`green`},{label:`访问类型`,value:s.broadcast?`BROADCAST`:s.degree===1?`CONFLICT FREE`:`CONFLICT`,hint:`广播、并行和冲突是不同访问模式`}]:[{label:`独立 Sector 数`,value:o.transactions,hint:`所有元素覆盖的 32B sector 的去重数量`},{label:`模型传输字节`,value:`${o.transactions*32} B`,hint:`独立 sector 数 × 32B，不等于实测 DRAM burst 数`},{label:`传输有效率`,value:`${o.efficiency.toFixed(1)}%`,hint:`独立有用字节 / sector 传输字节`,tone:o.efficiency===100?`green`:`orange`}]}),(0,Q.jsx)(`div`,{className:`gpu-presets`,children:(i?[0,1,32,33]:[1,2,8,32]).map(e=>(0,Q.jsx)(`button`,{onClick:()=>r(`stride`,e),children:i&&e===0?`同址广播`:i&&e===33?`Padding 33`:`Stride ${e}`},e))})]})}function Lu({params:e,step:t,onStep:n}){let r=Mu(e.warps,e.latency,e.compute),i=Math.min(t,r.cycles-1),a=Math.max(0,Math.min(i-10,r.cycles-28)),o=r.timeline.slice(a,a+28);return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`可单步执行的多 Warp 调度时间线`,children:[(0,Q.jsxs)(hu,{children:[`SINGLE ISSUE SCHEDULER · CYCLE `,i,` / `,r.cycles-1]}),o.map((e,t)=>(0,Q.jsxs)(`g`,{onClick:()=>n(a+t),role:`button`,tabIndex:0,"aria-label":`跳到周期 ${a+t}`,onKeyDown:e=>{e.key===`Enter`&&n(a+t)},children:[(0,Q.jsx)(`text`,{x:128+t*25,y:72,textAnchor:`middle`,className:`chart-tick`,children:a+t}),e.map((e,n)=>(0,Q.jsxs)(`g`,{"data-hint":`Cycle ${a+t}, Warp ${n}: ${e===`issue`?`已选中并发射`:e===`ready`?`就绪未被选中`:e===`stall`?`等待依赖数据`:`已完成`}`,children:[(0,Q.jsx)(`rect`,{x:116+t*25,y:85+n*30,width:`22`,height:`23`,rx:`3`,className:`warp-${e} ${a+t===i?`current-cycle`:``}`}),e===`issue`&&(0,Q.jsx)(`text`,{x:127+t*25,y:101+n*30,textAnchor:`middle`,className:`timeline-symbol`,children:`I`}),e===`stall`&&(0,Q.jsx)(`text`,{x:127+t*25,y:101+n*30,textAnchor:`middle`,className:`timeline-symbol`,children:`·`})]},n))]},t)),Array.from({length:e.warps},(t,n)=>(0,Q.jsxs)(`text`,{x:45,y:101+n*30,className:`chart-tick`,"data-hint":`Warp ${n}: LD 后等待 ${e.latency} 个教学周期，然后执行 ${e.compute} 条依赖 ALU 指令`,children:[`Warp `,n]},n)),(0,Q.jsx)(hu,{x:42,y:490,children:`I 发射 · 蓝色就绪 · 橙色等待 · 斜纹完成 · 点击列跳转周期`})]}),(0,Q.jsx)(gu,{items:[{label:`发射效率`,value:`${r.efficiency.toFixed(1)}%`,hint:`有指令发射的周期 / 本次模型总周期`,tone:`green`},{label:`当前就绪`,value:r.timeline[i].filter(e=>e===`ready`||e===`issue`).length,hint:`本周期发射选择前可用的 warp 数`},{label:`空闲周期`,value:r.cycles-r.issued,hint:`没有 eligible warp 可发射的周期总数`,tone:`orange`}]})]})}function Ru({params:e,step:t,onTopic:n}){let r=Du(e),i=Ou(e.threads,e.registers,e.shared,r);return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`SM 占用率资源预算`,children:[(0,Q.jsxs)(hu,{children:[e.device===90?`HOPPER SM90`:e.device===80?`AMPERE SM80`:`CUSTOM TEACHING CONFIG`,` `,`· `,r.warps,` warp / SM · 理论资源预算`]}),(0,Q.jsxs)(`text`,{x:68,y:151,className:`occupancy-number`,children:[i.percent.toFixed(1),(0,Q.jsx)(`tspan`,{className:`occupancy-percent`,children:`%`})]}),(0,Q.jsx)(`text`,{x:70,y:180,className:`scene-caption`,children:`THEORETICAL OCCUPANCY`}),Array.from({length:r.warps},(e,t)=>(0,Q.jsxs)(`g`,{"data-hint":`Warp 槽位 ${t}：${t<i.warps?`被理论驻留块占用，不代表当前就绪`:`未占用`}`,children:[(0,Q.jsx)(`rect`,{x:421+t%8*48,y:78+Math.floor(t/8)*32,width:`40`,height:`24`,rx:`4`,className:t<i.warps?`queue-green`:`queue-empty`}),t<i.warps&&(0,Q.jsx)(`text`,{x:441+t%8*48,y:94+Math.floor(t/8)*32,textAnchor:`middle`,className:`timeline-symbol`,children:`W`})]},t)),(0,Q.jsx)($,{x:66,y:216,w:270,h:72,title:`${i.blocks} BLOCKS · ${i.warps} WARPS`,sub:`瓶颈：${i.limiting.join(` / `)}`,tone:i.blocks?`green`:`red`,active:t>=3,topic:`occupancy`,onTopic:n}),Object.entries(i.resources).map(([e,t],n)=>(0,Q.jsxs)(`g`,{"data-hint":`${e}允许 ${t} 个 block；所有资源中最小值决定最终驻留块数`,children:[(0,Q.jsx)(`text`,{x:68,y:346+n*39,className:`chart-tick`,children:e}),(0,Q.jsx)(`rect`,{x:190,y:332+n*39,width:580,height:20,rx:4,className:`queue-empty`}),(0,Q.jsx)(`rect`,{x:190,y:332+n*39,width:Math.min(t,32)/32*580,height:20,rx:4,className:i.limiting.includes(e)?`queue-orange`:`queue-blue`}),(0,Q.jsxs)(`text`,{x:792,y:347+n*39,className:`chart-tick`,children:[t,` 块`]})]},e))]}),(0,Q.jsx)(gu,{items:[{label:`每块 Warp 数`,value:i.warpsPerBlock,hint:`ceil(threads/32)`},{label:`每块分配寄存器`,value:i.regsPerBlock.toLocaleString(),hint:`按每 warp 256 个寄存器向上取整后计算`},{label:`每块共享内存`,value:`${(i.sharedPerBlock/1024).toFixed(1)} KiB`,hint:`按 256 字节向上取整；超单块资源上限时无法驻留`}]}),(0,Q.jsx)(`p`,{className:`gpu-callout`,children:`占用率是并发资源比例。目标是让目标管线高效工作；更大的数据复用也可能比更高 Occupancy 更有价值。`})]})}function zu({params:e,step:t}){let n=ku(e.peak,e.bandwidth,e.flops,e.traffic,e.measured),[r,i]=(0,s.useState)(null),{lx:a,hx:o,ly:c,hy:l}=Au(n.intensity,n.bound,n.ridge,e.peak,e.measured),u=Array.from({length:Math.floor((o-Math.ceil(a/3)*3)/3)+1},(e,t)=>Math.ceil(a/3)*3+t*3),d=Array.from({length:Math.floor((l-Math.ceil(c/3)*3)/3)+1},(e,t)=>Math.ceil(c/3)*3+t*3),f=e=>e<1?e.toPrecision(2):e.toString(),p=e=>90+(Math.log2(Math.max(e,2**a))-a)/(o-a)*720,m=e=>435-(Math.log2(Math.max(e,2**c))-c)/(l-c)*355,h=Array.from({length:80},(t,n)=>{let r=2**(a+(o-a)*n/79);return`${n?`L`:`M`}${p(r)} ${m(Math.min(e.peak,e.bandwidth*r))}`}).join(` `);return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`可交互的双对数 Roofline 图表`,children:[(0,Q.jsx)(hu,{children:`ROOFLINE MODEL · 双对数坐标 · TFLOP/s 与 FLOP/B`}),d.map(e=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)(`path`,{d:`M90 ${m(2**e)}H810`,className:`chart-grid`}),(0,Q.jsx)(`text`,{x:75,y:m(2**e)+5,textAnchor:`end`,className:`chart-tick`,children:f(2**e)})]},e)),u.map(e=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)(`path`,{d:`M${p(2**e)} 80V435`,className:`chart-grid`}),(0,Q.jsx)(`text`,{x:p(2**e),y:462,textAnchor:`middle`,className:`chart-tick`,children:f(2**e)})]},e)),(0,Q.jsx)(`path`,{d:`M90 80V435H810`,className:`chart-axis`}),(0,Q.jsx)(`text`,{x:90,y:65,className:`chart-tick`,"data-hint":`纵轴为吞吐：每秒浮点操作数，以 TFLOP/s 表示；使用 log2 刻度`,children:`PERFORMANCE · TFLOP/s`}),(0,Q.jsx)(`text`,{x:370,y:495,className:`chart-tick`,"data-hint":`横轴为算术强度 I=FLOPs/Bytes；每个内存字节支撑的计算量，以 FLOP/B 表示`,children:`ARITHMETIC INTENSITY · FLOP/B`}),(0,Q.jsx)(`path`,{d:`M90 ${m(e.peak)}H810`,className:`roof-compute`,"data-hint":`计算屋顶 P=${e.peak} TFLOP/s，使用与 kernel 相同的数据类型和指令类别`}),(0,Q.jsx)(`path`,{d:h,className:`roof-bound`,"data-hint":`可达上界 min(P, B×I)，当前 B=${e.bandwidth} TB/s；线下仍有开销与未充分利用因素`}),t>=3&&(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`path`,{d:`M${p(n.ridge)} ${m(e.peak)}V435`,className:`chart-dashed`}),(0,Q.jsxs)(`text`,{x:p(n.ridge)+8,y:m(e.peak)+30,className:`roof-label`,children:[`RIDGE `,n.ridge.toFixed(1)]})]}),t>=1&&(0,Q.jsxs)(`g`,{"data-hint":`当前 kernel: I=${n.intensity.toFixed(2)} FLOP/B，上界 ${n.bound.toFixed(2)} TFLOP/s，${n.bottleneck===`memory`?`访存`:`计算`}区域`,children:[(0,Q.jsx)(`circle`,{cx:p(n.intensity),cy:m(n.bound),r:`8`,className:`kernel-dot`}),(0,Q.jsx)(`path`,{d:`M${p(n.intensity)} ${m(n.bound)}V435`,className:`chart-dashed`}),(0,Q.jsx)(`text`,{x:Math.min(710,p(n.intensity)+15),y:m(n.bound)-16,className:`roof-label`,children:`KERNEL UPPER BOUND`})]}),e.measured>0&&(0,Q.jsxs)(`g`,{"data-hint":`输入实测 ${e.measured} TFLOP/s，${n.invalidMeasurement?`高于当前模型屋顶，请核对参数`:`低于或等于屋顶`}`,children:[(0,Q.jsx)(`circle`,{cx:p(n.intensity),cy:m(e.measured),r:`6`,className:n.invalidMeasurement?`measured-invalid`:`measured-dot`}),(0,Q.jsxs)(`text`,{x:Math.min(710,p(n.intensity)+15),y:m(e.measured)+22,className:`chart-tick`,children:[`MEASURED `,e.measured]})]}),(0,Q.jsx)(`rect`,{x:`90`,y:`80`,width:`720`,height:`355`,fill:`transparent`,onPointerMove:e=>{let t=e.currentTarget.ownerSVGElement?.getScreenCTM();if(!t)return;let n=new DOMPoint(e.clientX,e.clientY).matrixTransform(t.inverse());i({x:Math.max(90,Math.min(810,n.x)),y:Math.max(80,Math.min(435,n.y))})},onPointerLeave:()=>i(null)}),r&&(0,Q.jsxs)(`g`,{pointerEvents:`none`,children:[(0,Q.jsx)(`path`,{d:`M${r.x} 80V435M90 ${r.y}H810`,className:`chart-dashed`}),(0,Q.jsx)(`rect`,{x:Math.min(r.x+10,548),y:Math.max(84,r.y-55),width:`260`,height:`44`,rx:`5`,className:`chart-tooltip`}),(0,Q.jsxs)(`text`,{x:Math.min(r.x+20,558),y:Math.max(102,r.y-37),className:`chart-tick`,children:[`I=`,(2**(a+(r.x-90)/720*(o-a))).toFixed(2),` · P=`,(2**(c+(435-r.y)/355*(l-c))).toFixed(2)]}),(0,Q.jsx)(`text`,{x:Math.min(r.x+20,558),y:Math.max(119,r.y-20),className:`node-sub`,children:2**(a+(r.x-90)/720*(o-a))<n.ridge?`左侧：优化数据复用或带宽`:`右侧：关注目标计算管线`})]})]}),(0,Q.jsx)(gu,{items:[{label:`算术强度 I`,value:`${n.intensity.toFixed(2)} FLOP/B`,hint:`GFLOP/GB 的十进制前缀相消，得到 FLOP/B`},{label:`性能上界`,value:`${n.bound.toFixed(1)} TFLOP/s`,hint:`min(计算峰值, 带宽×算术强度)`},{label:`理想瓶颈区域`,value:n.bottleneck===`memory`?`MEMORY BOUND`:`COMPUTE BOUND`,hint:`只表示本模型的吞吐上限由哪一项决定，不是实际 profiling 结论`,tone:`orange`}]}),n.invalidMeasurement&&(0,Q.jsx)(`p`,{className:`gpu-callout red`,children:`实测点高于当前模型上界。请检查精度、FLOPs 计数、内存流量口径和单位。`})]})}function Bu({params:e,step:t,onParam:n}){let r=Array.from({length:4},(e,t)=>Array.from({length:4},(e,n)=>(t+n)%4+1)),i=Array.from({length:4},(e,t)=>Array.from({length:4},(e,n)=>(t*2+n)%5+1)),a=Pu(r,i),o=Math.min(4,Math.max(0,t-1)),s=e.row,c=e.col,l=Math.min(3,Math.max(0,t-2)),u=r[s].slice(0,o).reduce((e,t,n)=>e+t*i[n][c],0);return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`矩阵乘加输出元素及分块累加追踪`,children:[(0,Q.jsxs)(hu,{children:[`LOGICAL MMA · C[`,s,`,`,c,`] = Σ A[`,s,`,k] × B[k,`,c,`]`]}),[r,i,a].map((e,r)=>(0,Q.jsxs)(`g`,{children:[(0,Q.jsx)(`text`,{x:80+r*285,y:89,className:`matrix-label`,children:[`A · INPUT`,`B · INPUT`,`C · ACCUMULATOR`][r]}),e.map((e,i)=>e.map((e,a)=>{let o=r===0?i===s:(r===1||i===s)&&a===c,d=r===2&&i===s&&a===c?u:r===2&&t<6?0:e,f=r===0?i===s&&a===l:r===1?i===l&&a===c:i===s&&a===c;return(0,Q.jsx)($,{x:50+r*285+a*51,y:115+i*51,w:44,h:44,title:`${d}`,tone:r===2?`purple`:o?`blue`:`neutral`,active:f&&t>=2,topic:`matrix-${r}-${i}-${a}`,onTopic:()=>{r===2&&(n(`row`,i),n(`col`,a))},hint:`${[`A`,`B`,`C`][r]}[${i},${a}]=${d}。${r===2?`点击选择此输出，追踪对应的行和列`:`高亮行/列参与选中输出的点积`}`},`${i}-${a}`)}))]},r)),(0,Q.jsx)(`text`,{x:266,y:226,className:`matrix-operator`,children:`×`}),(0,Q.jsx)(`text`,{x:552,y:226,className:`matrix-operator`,children:`=`}),(0,Q.jsx)($,{x:50,y:364,w:800,h:67,title:`${r[s].map((e,t)=>`${e}×${i[t][c]}`).join(` + `)} = ${a[s][c]}`,sub:`已累加 ${o} / 4 项 · 当前部分和 ${u} · K tile 宽度 ${e.tile}`,tone:`purple`,active:t>=2}),(0,Q.jsxs)(hu,{x:50,y:469,children:[`K TILE 分组：`,Array.from({length:Math.ceil(4/e.tile)},(t,n)=>`[${n*e.tile}..${Math.min(3,(n+1)*e.tile-1)}]`).join(` `),` `,`· 点击 C 元素选择输出`]})]}),(0,Q.jsx)(gu,{items:[{label:`完整逻辑运算量`,value:`128 FLOPs`,hint:`4×4×4 次乘加，每次乘加 2 FLOPs`},{label:`当前累加器`,value:u,hint:`C[${s},${c}] 的 ${o} 项部分和`,tone:`purple`},{label:`K 分组次数`,value:Math.ceil(4/e.tile),hint:`ceil(4 / tileWidth)，末尾不足一组时只使用有效元素`}]}),(0,Q.jsx)(`p`,{className:`gpu-callout`,children:`数据复用的关键：A 的一行可以参与多列输出，B 的一列可以参与多行输出；把部分和留在近处，减少往返 HBM。`})]})}function Vu({params:e,step:t,onTopic:n}){let r=(e,r,i,a,o,s)=>(0,Q.jsx)($,{x:e,y:r,w:210,h:70,title:i,sub:a,active:t===s,tone:o===`streaming-assembler`?`green`:`blue`,topic:o,onTopic:n});return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`CUDA 源码到 PTX 和目标机器代码的离线或 JIT 编译路径`,children:[(0,Q.jsx)(hu,{children:`COMPILE TIME / LOAD TIME / EXECUTION TIME`}),r(48,86,`CUDA C++ · .cu`,`Host + Device 源码`,`cuda-c`,0),(0,Q.jsx)(pu,{d:`M258 120H348`,active:t>=1,label:`设备前端`,x:270,y:103}),r(350,86,`PTX · VIRTUAL ISA`,`fma.rn.f32 ...`,`parallel-thread-execution`,1),(0,Q.jsx)(pu,{d:`M560 120H650`,active:t>=2,label:e.jit?`Driver JIT`:`ptxas`,x:573,y:103}),r(650,86,`CUBIN · MACHINE CODE`,`面向具体 SM 的二进制`,`streaming-assembler`,2),(0,Q.jsx)(pu,{d:`M154 156V236`,active:t===0,label:`主机编译器`,x:165,y:202}),r(48,240,`HOST OBJECT`,`CPU 代码与启动逻辑`,`nvcc`,0),(0,Q.jsx)(pu,{d:`M258 275H348`,active:t>=3}),(0,Q.jsx)($,{x:350,y:240,w:210,h:72,title:`FAT BINARY`,sub:e.jit?`PTX 后备 + 主机程序`:`目标 cubin + 主机程序`,active:t===3,topic:`nvcc`,onTopic:n}),(0,Q.jsx)(pu,{d:e.jit?`M455 156V240`:`M755 156V200H455V240`,active:t>=3,label:e.jit?`PTX 可延迟至加载时编译`:`离线编译产物`,x:566,y:209}),(0,Q.jsx)(pu,{d:`M560 275H650`,active:t>=4,label:`驱动加载`,x:573,y:258}),r(650,240,`GPU EXECUTION`,`执行实际机器指令`,`streaming-assembler`,4),(0,Q.jsx)($,{x:350,y:396,w:510,h:64,title:e.jit?`LOAD TIME：PTX → JIT → CUBIN`:`BUILD TIME：PTX → PTXAS → CUBIN`,sub:e.jit?`兼容的 PTX 和驱动是前提；JIT 不是免费成本`:`SASS 是目标机器指令的人类可读反汇编`,tone:`orange`,active:t===2})]}),(0,Q.jsx)(gu,{items:[{label:`PTX`,value:`VIRTUAL`,hint:`中间表示和虚拟指令集，通常需要进一步编译`},{label:`SASS / cubin`,value:`TARGET SPECIFIC`,hint:`SASS 为具体 SM 机器指令的可读表示，cubin 存储二进制代码`},{label:`当前路径`,value:e.jit?`DRIVER JIT`:`OFFLINE PTXAS`,hint:`切换参数观察编译发生在构建还是加载阶段`,tone:`orange`}]})]})}function Hu({params:e,step:t}){let n=Nu(e.kernels,e.launch,e.compute),r=710/n.traditional,i=t/4*n.traditional,a=0,o=Array.from({length:e.kernels},(t,n)=>{let r=Math.max(a,(n+1)*e.launch);return a=r+e.compute,{start:r,end:a}}),s=(e,t,n,a,o,s)=>(0,Q.jsxs)(`g`,{"data-hint":s,children:[(0,Q.jsx)(`rect`,{x:120+e*r,y:t,width:Math.max(2,n*r),height:`28`,rx:`3`,className:`time-${o}`,opacity:e<=i?1:.3}),(0,Q.jsx)(`text`,{x:120+(e+n/2)*r,y:t+19,textAnchor:`middle`,className:`timeline-symbol`,children:a})]});return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`传统与 CUDA Graphs 提交、设备执行时间线以及串行 DAG`,children:[(0,Q.jsx)(hu,{children:`SAME WORK · SERIAL DEPENDENCIES · CPU / GPU OVERLAP`}),(0,Q.jsx)(`text`,{x:42,y:94,className:`chart-tick`,children:`传统 CPU`}),(0,Q.jsx)(`text`,{x:42,y:144,className:`chart-tick`,children:`传统 GPU`}),o.map((t,n)=>(0,Q.jsxs)(`g`,{children:[s(n*e.launch,75,e.launch,`L${n}`,`blue`,`CPU 提交 kernel ${n}：${n*e.launch}..${(n+1)*e.launch} μs`),s(t.start,125,e.compute,`K${n}`,`green`,`GPU kernel ${n}：${t.start}..${t.end} μs，等待提交和前序执行完成`)]},n)),(0,Q.jsx)(`text`,{x:42,y:224,className:`chart-tick`,children:`Graph CPU`}),(0,Q.jsx)(`text`,{x:42,y:274,className:`chart-tick`,children:`Graph GPU`}),s(0,205,e.launch,`GRAPH`,`blue`,`一次提交 ${e.launch} μs，不包含首次图构建`),o.map((t,n)=>(0,Q.jsx)(`g`,{children:s(e.launch+n*e.compute,255,e.compute,`K${n}`,`purple`,`Graph kernel ${n}：依赖前序 kernel，计算时长不变`)},n)),(0,Q.jsx)(`path`,{d:`M${120+i*r} 62V302`,className:`time-cursor`}),[0,.25,.5,.75,1].map(e=>(0,Q.jsxs)(`text`,{x:120+e*710,y:325,textAnchor:`middle`,className:`chart-tick`,children:[(n.traditional*e).toFixed(1),` μs`]},e)),(0,Q.jsx)(hu,{x:42,y:371,children:`DEPENDENCY GRAPH · 每条边表示必须等待前序节点`}),Array.from({length:e.kernels},(e,n)=>(0,Q.jsxs)(`g`,{children:[n>0&&(0,Q.jsx)(pu,{d:n%6==0?`M761 414V444H96V453`:`M${96+(n-1)%6*133+40} ${414+Math.floor(n/6)*65}H${96+n%6*133-40}`,active:t>=2,hint:`K${n-1} 必须完成后 K${n} 才能执行：串行数据依赖`}),(0,Q.jsx)($,{x:56+n%6*133,y:393+Math.floor(n/6)*65,w:80,h:42,title:`K${n}`,tone:`purple`,active:t===3})]},n))]}),(0,Q.jsx)(gu,{items:[{label:`传统关键路径`,value:`${n.traditional} μs`,hint:`GPU 开始时间=max(上个 kernel 结束, 当前 CPU 提交结束)`},{label:`Graph 稳态路径`,value:`${n.graph} μs`,hint:`一次提交 + 全部串行 kernels；排除首次构建成本`,tone:`purple`},{label:`模型加速比`,value:`${(n.traditional/n.graph).toFixed(2)}×`,hint:`只是本参数和假设下的时间比；长 kernel 可掩盖提交开销`}]})]})}function Uu({step:e,onTopic:t}){return(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(mu,{label:`从主机应用到 GPU 执行的软件栈和旁路分析工具`,children:[(0,Q.jsx)(hu,{children:`SOFTWARE STACK · BUILD TOOLS / RUNTIME / OBSERVABILITY`}),[[`cuda-c`,`APP / FRAMEWORK`,`PyTorch · CUDA C++`],[`cublas`,`KERNEL LIBRARIES`,`cuBLAS · cuDNN · CUTLASS`],[`cuda-runtime-api`,`CUDA RUNTIME`,`libcudart · cudaMalloc`],[`cuda-driver-api`,`CUDA DRIVER API`,`libcuda · cuLaunchKernel`],[`nvidia-gpu-drivers`,`DEVICE EXECUTION`,`内核驱动协作 · GPU 执行`]].map(([n,r,i],a)=>(0,Q.jsxs)(`g`,{children:[a>0&&(0,Q.jsx)(pu,{d:`M300 ${59+(a-1)*86+60}V${59+a*86}`,active:e>=a}),(0,Q.jsx)($,{x:82,y:59+a*86,w:440,h:60,title:r,sub:i,active:e===a,tone:a===4?`green`:`blue`,topic:n,onTopic:t})]},n)),(0,Q.jsx)($,{x:625,y:80,w:220,h:70,title:`NVCC / NVRTC`,sub:`源码到设备代码`,tone:`orange`,topic:`nvcc`,onTopic:t}),(0,Q.jsx)($,{x:625,y:220,w:220,h:70,title:`CUPTI / NSIGHT`,sub:`关联 CPU / GPU 时间线`,tone:`orange`,topic:`cupti`,onTopic:t}),(0,Q.jsx)($,{x:625,y:360,w:220,h:70,title:`NVML / NVIDIA-SMI`,sub:`温度 · 功率 · 设备状态`,tone:`orange`,topic:`nvml`,onTopic:t}),(0,Q.jsx)(pu,{d:`M625 255H550V347H522`,active:e===4,tone:`orange`,hint:`CUPTI 观测执行活动，为 profiler 提供时序等数据；不是普通指令执行的必经调用链`})]}),(0,Q.jsx)(`p`,{className:`gpu-callout`,children:`应用也可以直接使用 Driver API。NVML 管理状态、CUPTI 采集执行活动，二者不能替代彼此，也不代表 kernel 内部吞吐率。`})]})}function Wu(e){switch(e.id){case`architecture`:return(0,Q.jsx)(vu,{...e});case`kernel`:return(0,Q.jsx)(yu,{...e});case`divergence`:return(0,Q.jsx)(Fu,{...e});case`memory`:return(0,Q.jsx)(bu,{...e});case`coalescing`:case`banks`:return(0,Q.jsx)(Iu,{...e});case`scheduling`:return(0,Q.jsx)(Lu,{...e});case`occupancy`:return(0,Q.jsx)(Ru,{...e});case`roofline`:return(0,Q.jsx)(zu,{...e});case`tensor`:return(0,Q.jsx)(Bu,{...e});case`compilation`:return(0,Q.jsx)(Vu,{...e});case`graphs`:return(0,Q.jsx)(Hu,{...e});default:return(0,Q.jsx)(Uu,{...e})}}function Gu(){let[e,t]=(0,s.useState)(()=>typeof window<`u`&&window.matchMedia(`(prefers-reduced-motion: reduce)`).matches);return(0,s.useEffect)(()=>{let e=window.matchMedia(`(prefers-reduced-motion: reduce)`),n=()=>t(e.matches);return n(),e.addEventListener(`change`,n),()=>e.removeEventListener(`change`,n)},[]),e}function Ku(){try{let e=JSON.parse(localStorage.getItem(`gpu-glossary-progress-v1`)??`null`),t=e=>Array.isArray(e)?e.filter(e=>typeof e==`string`&&!!d[e]):[];return{bookmarks:t(e?.bookmarks),completed:t(e?.completed),recent:t(e?.recent)}}catch{return{bookmarks:[],completed:[],recent:[]}}}var qu={roofline:`P \\leq \\min(P_{peak},B\\times I),\\quad I=F/Q`,occupancy:`O=\\frac{B_{active}\\cdot\\lceil T/32\\rceil}{W_{max}}`,banks:`bank=\\left\\lfloor addr/4\\right\\rfloor\\bmod 32`,coalescing:`sector=\\left\\lfloor addr/32\\right\\rfloor`,tensor:`C_{ij}=\\sum_{k=0}^{K-1}A_{ik}B_{kj}`,scheduling:`L=\\lambda W`};function Ju(){let[t,n]=a(),r=d[t.get(`topic`)??``]?t.get(`topic`):`streaming-multiprocessor`,o=d[r],c=t.get(`view`)??`lab`,p=ee.find(e=>e.id===t.get(`extension`))??ee[0],m=c===`infra`?p.experiment:y[t.get(`lab`)??``]?t.get(`lab`):o.experiment,h=y[m]??v[0],[g,_]=(0,s.useState)({}),x=(0,s.useMemo)(()=>({...b(h),...g[m]}),[h,g,m]),[S,C]=(0,s.useState)(null),[w,T]=(0,s.useState)(0),[E,te]=(0,s.useState)(!1),[D,O]=(0,s.useState)(1),[ne,k]=(0,s.useState)(Ku),[re,A]=(0,s.useState)(``),[ie,ae]=(0,s.useState)(`all`),[oe,se]=(0,s.useState)([`about`]),[ce,le]=(0,s.useState)(`learn`),[ue,de]=(0,s.useState)(()=>{try{return localStorage.getItem(`gpu-theme`)===`light`?`light`:`dark`}catch{return`dark`}}),[fe,pe]=(0,s.useState)(`lab`),[me,he]=(0,s.useState)(``),[ge,_e]=(0,s.useState)(null),[ve,ye]=(0,s.useState)(1),[be,xe]=(0,s.useState)({x:0,y:0}),[Se,Ce]=(0,s.useState)(!1),j=(0,s.useRef)(null),we=(0,s.useRef)(null),Te=(0,s.useRef)(null),Ee=Gu(),De=(0,s.useMemo)(()=>m===`scheduling`?Mu(x.warps,x.latency,x.compute):null,[m,x]),Oe=De?.cycles??h.stages.length,ke=Math.min(w,Oe-1),Ae=De?S?.frame===ke?S.line:De.events[ke]?.operation===`load`?1:De.events[ke]?.operation===`alu`?4:3:ke,je=h.stages[Math.min(Ae,h.stages.length-1)],Me=c===`infra`?p:o,Ne=(0,s.useMemo)(()=>l.filter(e=>{if(ie===`bookmarks`&&!ne.bookmarks.includes(e.id)||ie===`recent`&&!ne.recent.includes(e.id))return!1;let t=re.trim().toLocaleLowerCase();return!t||`${e.title} ${e.english} ${e.intuition} ${e.markdown}`.toLocaleLowerCase().includes(t)}).sort((e,t)=>ie===`recent`?ne.recent.indexOf(e.id)-ne.recent.indexOf(t.id):0),[re,ie,ne]);(0,s.useEffect)(()=>{document.title=`${c===`infra`?p.title:o.title} · GPU Glossary Lab`},[o.title,c,p.title]),(0,s.useEffect)(()=>{try{localStorage.setItem(`gpu-glossary-progress-v1`,JSON.stringify(ne))}catch{}},[ne]),(0,s.useEffect)(()=>{k(e=>({...e,recent:[r,...e.recent.filter(e=>e!==r)].slice(0,12)})),Te.current?.scrollTo(0,0)},[r]),(0,s.useEffect)(()=>{try{localStorage.setItem(`gpu-theme`,ue)}catch{}},[ue]),(0,s.useEffect)(()=>{T(0),te(!1),ye(1),xe({x:0,y:0})},[m,c]),(0,s.useEffect)(()=>{if(!E)return;let e=window.setInterval(()=>T(e=>e>=Oe-1?(te(!1),e):e+1),Math.max(90,1e3/D));return()=>clearInterval(e)},[E,D,Oe]),(0,s.useEffect)(()=>{let e=e=>{let t=e.target;t.closest(`input,select,textarea,button,a,[role="button"]`)||t.isContentEditable||(e.key===`/`&&(e.preventDefault(),document.querySelector(`.gpu-search input`)?.focus(),pe(`nav`)),e.code===`Space`&&c!==`graph`&&(e.preventDefault(),te(e=>!e)),e.key===`ArrowRight`&&(e.preventDefault(),te(!1),T(e=>Math.min(Oe-1,e+1))),e.key===`ArrowLeft`&&(e.preventDefault(),te(!1),T(e=>Math.max(0,e-1))),e.key===`Escape`&&(_e(null),pe(`lab`)))};return window.addEventListener(`keydown`,e),()=>window.removeEventListener(`keydown`,e)},[Oe,c]);let Pe=(e,t)=>{C(null),_(n=>({...n,[m]:{...n[m],[e]:t}})),T(0),te(!1)},Fe=(e,t=!1)=>{d[e]&&(n({topic:e,...t?{lab:m}:{}}),t||(T(0),te(!1)),le(`learn`),_e(null),pe(t&&window.matchMedia(`(max-width: 800px)`).matches?`lesson`:`lab`))},Ie=e=>{n({topic:y[e].topic,lab:e}),le(`learn`)},Le=e=>{n(t=>{let n=new URLSearchParams(t);return e===`lab`?n.delete(`view`):n.set(`view`,e),n}),te(!1)},Re=e=>k(t=>({...t,[e]:t[e].includes(r)?t[e].filter(e=>e!==r):[...t[e],r]})),ze=(e,t,n)=>{let r=e.closest(`[data-topic],[data-hint]`);_e(r?{x:Math.min(Math.max(12,t+14),window.innerWidth-334),y:Math.max(12,Math.min(n+14,window.innerHeight-310)),id:r.dataset.topic,hint:r.dataset.hint}:null)},Be=e=>{e.pointerType!==`touch`&&ze(e.target,e.clientX,e.clientY)},Ve=e=>{let t=e.target.getBoundingClientRect();ze(e.target,t.right,t.top)},He=o.related.map(e=>d[e]),Ue=ge?.id?d[ge.id]:void 0,We=e=>{C(null),T(Math.max(0,Math.min(Oe-1,e))),te(!1)};return(0,Q.jsxs)(`div`,{className:`gpu-workspace ${ue===`light`?`gpu-light`:``} ${Ee?`reduced-motion`:``} ${E?`gpu-playing`:`gpu-paused`}`,onPointerOver:Be,onPointerOut:e=>{e.relatedTarget instanceof Node&&e.currentTarget.contains(e.relatedTarget)||_e(null)},onFocusCapture:Ve,onBlurCapture:()=>_e(null),children:[(0,Q.jsxs)(`header`,{className:`gpu-topbar`,children:[(0,Q.jsx)(e,{className:`gpu-back`,to:`/`,children:`AI 推理工程`}),(0,Q.jsx)(`span`,{className:`gpu-top-divider`}),(0,Q.jsxs)(`a`,{className:`gpu-brand`,href:`#`,onClick:e=>{e.preventDefault(),Le(`lab`)},children:[(0,Q.jsxs)(`svg`,{viewBox:`0 0 24 24`,"aria-hidden":`true`,children:[(0,Q.jsx)(`rect`,{x:`5`,y:`5`,width:`14`,height:`14`,rx:`3`}),(0,Q.jsx)(`path`,{d:`M9 1V5M15 1V5M9 19V23M15 19V23M1 9H5M1 15H5M19 9H23M19 15H23M9 9H15V15H9Z`})]}),(0,Q.jsxs)(`b`,{children:[`GPU Glossary`,(0,Q.jsx)(`span`,{children:` / LAB`})]})]}),(0,Q.jsx)(`nav`,{className:`gpu-mode-nav`,"aria-label":`工作台视图`,children:[[`lab`,`交互实验`],[`graph`,`知识图谱`],[`infra`,`AI Infra`]].map(([e,t])=>(0,Q.jsx)(`button`,{"aria-pressed":c===e,onClick:()=>Le(e),children:t},e))}),(0,Q.jsxs)(`div`,{className:`gpu-top-actions`,children:[(0,Q.jsxs)(`span`,{className:`gpu-progress-label`,children:[ne.completed.length,(0,Q.jsx)(`small`,{children:` / 85 已掌握`})]}),(0,Q.jsx)(`button`,{"aria-label":ue===`dark`?`切换亮色模式`:`切换暗色模式`,title:`切换主题`,onClick:()=>de(e=>e===`dark`?`light`:`dark`),children:ue===`dark`?`☼`:`☾`}),(0,Q.jsx)(`a`,{href:i(`gpu-glossary/coverage.json`),target:`_blank`,rel:`noreferrer`,className:`coverage-link`,children:`覆盖清单`})]})]}),(0,Q.jsx)(`div`,{className:`gpu-mobile-nav`,children:[[`nav`,`知识导航`],[`lab`,`可视化`],[`lesson`,`知识讲解`]].map(([e,t])=>(0,Q.jsx)(`button`,{"aria-pressed":fe===e,onClick:()=>pe(e),children:t},e))}),(0,Q.jsxs)(`div`,{className:`gpu-body mobile-${fe}`,children:[(0,Q.jsxs)(`aside`,{className:`gpu-sidebar`,"aria-label":`完整知识导航`,children:[(0,Q.jsxs)(`div`,{className:`gpu-sidebar-top`,children:[(0,Q.jsx)(`div`,{className:`gpu-eyebrow`,children:`THE KNOWLEDGE BASE`}),(0,Q.jsxs)(`div`,{className:`gpu-sidebar-title`,children:[`从概念，走进芯片。`,(0,Q.jsx)(`span`,{children:`85 篇完整词条`})]}),(0,Q.jsxs)(`label`,{className:`gpu-search`,children:[(0,Q.jsx)(`span`,{"aria-hidden":`true`,children:`⌕`}),(0,Q.jsx)(`input`,{"aria-label":`搜索 GPU 中英文知识`,value:re,onChange:e=>A(e.target.value),placeholder:`搜索术语、原理、代码…`}),(0,Q.jsx)(`kbd`,{children:`/`})]}),(0,Q.jsx)(`div`,{className:`gpu-nav-filters`,children:[[`all`,`全部`],[`bookmarks`,`收藏`],[`recent`,`最近`]].map(([e,t])=>(0,Q.jsx)(`button`,{"aria-pressed":ie===e,onClick:()=>ae(e),children:t},e))}),(0,Q.jsx)(`div`,{className:`learning-progress`,children:(0,Q.jsx)(`span`,{style:{width:`${ne.completed.length/85*100}%`}})})]}),(0,Q.jsxs)(`div`,{className:`gpu-knowledge-tree`,children:[u.map((e,t)=>{let n=Ne.filter(t=>t.group===e.id),i=oe.includes(e.id)&&!re&&ie===`all`;return n.length?(0,Q.jsxs)(`section`,{children:[(0,Q.jsxs)(`button`,{className:`gpu-group-toggle`,"aria-expanded":!i,onClick:()=>se(t=>t.includes(e.id)?t.filter(t=>t!==e.id):[...t,e.id]),children:[(0,Q.jsx)(`span`,{className:`group-icon`,children:[`▧`,`⌘`,`▤`,`◴`,`◎`][t]}),(0,Q.jsx)(`b`,{children:e.title}),(0,Q.jsx)(`small`,{children:n.length}),(0,Q.jsx)(`span`,{className:i?`chevron`:`chevron open`,children:`›`})]}),!i&&(0,Q.jsx)(`div`,{className:`gpu-group-items`,children:n.map(e=>(0,Q.jsxs)(`button`,{className:r===e.id&&c!==`infra`?`selected`:``,"aria-current":r===e.id?`page`:void 0,onClick:()=>Fe(e.id),children:[(0,Q.jsx)(`span`,{className:`tree-status ${ne.completed.includes(e.id)?`done`:``}`,children:ne.completed.includes(e.id)?`✓`:`·`}),(0,Q.jsx)(`span`,{children:e.title}),ne.bookmarks.includes(e.id)&&(0,Q.jsx)(`span`,{className:`tree-star`,children:`★`})]},e.id))})]},e.id):null}),!Ne.length&&(0,Q.jsx)(`div`,{className:`gpu-empty`,children:ie===`bookmarks`?`点击讲解面板中的收藏按钮，保存感兴趣的概念。`:`没有匹配词条，试试英文名或更短的关键词。`})]}),(0,Q.jsxs)(`div`,{className:`gpu-sidebar-bottom`,children:[(0,Q.jsxs)(`button`,{onClick:()=>Le(`infra`),children:[(0,Q.jsx)(`span`,{children:`◇`}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`b`,{children:`从 GPU 到 AI Infra`}),(0,Q.jsx)(`small`,{children:`11 组独立扩展学习`})]}),(0,Q.jsx)(`span`,{children:`＋`})]}),(0,Q.jsxs)(`div`,{children:[`内容源自`,` `,(0,Q.jsx)(`a`,{href:`https://github.com/modal-labs/gpu-glossary`,target:`_blank`,rel:`noreferrer`,children:`Modal`}),` `,`· CC BY 4.0`]})]})]}),(0,Q.jsxs)(`main`,{className:`gpu-center`,children:[(0,Q.jsxs)(`div`,{className:`gpu-experiment-header`,children:[(0,Q.jsx)(`div`,{className:`gpu-eyebrow`,children:c===`graph`?`EXPLORE THE CONNECTIONS`:c===`infra`?`EXTENDED LEARNING`:`INTERACTIVE GPU WORKBENCH`}),(0,Q.jsxs)(`div`,{className:`gpu-title-line`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsxs)(`h1`,{children:[c===`graph`?`知识并不孤立。`:c===`infra`?p.title:h.title,(0,Q.jsx)(`span`,{children:c===`graph`?`Knowledge Graph`:h.english})]}),(0,Q.jsx)(`p`,{children:c===`graph`?`每条连接都有出处，每个节点都能继续探索。`:h.subtitle})]}),(0,Q.jsx)(`span`,{className:`gpu-model-badge`,children:c===`graph`?`85 NODES`:`TEACHING MODEL`})]})]}),c!==`graph`&&(0,Q.jsx)(`div`,{className:`gpu-scene-tabs`,role:`navigation`,"aria-label":`实验场景`,children:v.map((e,t)=>(0,Q.jsxs)(`button`,{"aria-pressed":m===e.id,onClick:()=>Ie(e.id),children:[(0,Q.jsx)(`span`,{children:String(t+1).padStart(2,`0`)}),e.title]},e.id))}),c===`infra`&&(0,Q.jsx)(`div`,{className:`gpu-infra-tabs`,"aria-label":`AI Infra 扩展主题`,children:ee.map(e=>(0,Q.jsx)(`button`,{"aria-pressed":e.id===p.id,onClick:()=>{n({view:`infra`,extension:e.id,topic:y[e.experiment].topic}),le(`learn`)},children:e.title},e.id))}),c!==`graph`&&(0,Q.jsxs)(`div`,{className:`gpu-parameters`,children:[h.parameters.filter(e=>!e.when||x[e.when[0]]===e.when[1]).map(e=>(0,Q.jsxs)(`label`,{children:[(0,Q.jsxs)(`span`,{children:[e.label,(0,Q.jsxs)(`output`,{children:[x[e.key],` `,(0,Q.jsx)(`small`,{children:e.unit})]})]}),e.options?(0,Q.jsx)(`select`,{"aria-label":e.label,value:x[e.key],onChange:t=>Pe(e.key,Number(t.target.value)),children:e.options.map(e=>(0,Q.jsx)(`option`,{value:e.value,children:e.label},e.value))}):(0,Q.jsx)(`input`,{"aria-label":e.label,type:`range`,min:e.min,max:e.max,step:e.step,value:x[e.key],onChange:t=>Pe(e.key,Number(t.target.value))})]},e.key)),(0,Q.jsx)(`button`,{className:`gpu-reset-params`,onClick:()=>{_(e=>({...e,[m]:b(h)})),We(0)},title:`恢复当前实验默认参数`,"aria-label":`恢复默认参数`,children:`↺`})]}),(0,Q.jsxs)(`div`,{className:`gpu-stage-viewport`,ref:we,children:[(0,Q.jsxs)(`div`,{className:`gpu-stage-tools`,children:[(0,Q.jsx)(`span`,{children:c===`graph`?`拖动空白平移 · 悬停查看关系`:`悬停释义 · 点击固定到右侧`}),(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`button`,{"aria-label":`缩小画布`,onClick:()=>ye(e=>Math.max(.6,e-.15)),children:`−`}),(0,Q.jsxs)(`button`,{"aria-label":`重置画布`,onClick:()=>{ye(1),xe({x:0,y:0})},children:[Math.round(ve*100),`%`]}),(0,Q.jsx)(`button`,{"aria-label":`放大画布`,onClick:()=>ye(e=>Math.min(2.5,e+.15)),children:`＋`}),(0,Q.jsx)(`button`,{"aria-label":`全屏画布`,onClick:()=>{document.fullscreenElement?document.exitFullscreen():we.current?.closest(`.gpu-workspace`)?.requestFullscreen().catch(()=>he(`当前环境不支持全屏，可使用缩放探索。`))},children:`⛶`})]})]}),(0,Q.jsx)(`div`,{className:`gpu-pan-surface ${Se?`dragging`:``}`,onPointerDown:e=>{e.target.closest(`button,input,select,[role="button"],a`)||(e.target.tagName.toLowerCase()===`rect`||e.target.tagName.toLowerCase()===`svg`)&&(j.current={x:e.clientX,y:e.clientY,px:be.x,py:be.y},Ce(!0),e.currentTarget.setPointerCapture(e.pointerId))},onPointerMove:e=>{j.current&&(xe({x:j.current.px+e.clientX-j.current.x,y:j.current.py+e.clientY-j.current.y}),_e(null))},onPointerUp:()=>{j.current=null,Ce(!1)},onPointerCancel:()=>{j.current=null,Ce(!1)},children:(0,Q.jsx)(`div`,{className:`gpu-visualization`,style:{transform:`translate(${be.x}px,${be.y}px) scale(${ve})`},children:c===`graph`?(0,Q.jsx)(_u,{topic:r,onTopic:e=>Fe(e)}):(0,Q.jsx)(Wu,{id:m,params:x,step:ke,onTopic:e=>Fe(e,!0),onStep:We,onParam:Pe})})}),(0,Q.jsx)(`div`,{className:`gpu-legend`,"aria-label":`可视化颜色图例`,children:[[`green`,`执行 / 发射`],[`blue`,`数据 / 就绪`],[`orange`,`等待 / 限制`],[`red`,`冲突 / 异常`],[`purple`,`矩阵计算`]].map(([e,t])=>(0,Q.jsxs)(`span`,{"data-hint":`${t}；场景同时使用文字和状态符号，颜色不是唯一编码`,children:[(0,Q.jsx)(`i`,{className:e}),t]},e))}),c!==`graph`&&(0,Q.jsxs)(`details`,{className:`gpu-assumptions`,children:[(0,Q.jsx)(`summary`,{children:`模型假设与适用范围`}),(0,Q.jsx)(`p`,{children:h.assumption}),(0,Q.jsx)(`a`,{href:h.source,target:`_blank`,rel:`noreferrer`,children:`核实官方技术资料`})]})]}),(0,Q.jsxs)(`footer`,{className:`gpu-player`,children:[(0,Q.jsxs)(`div`,{className:`gpu-player-row`,children:[(0,Q.jsx)(`button`,{"aria-label":`重新开始动画`,onClick:()=>We(0),children:`↺`}),(0,Q.jsx)(`button`,{"aria-label":`上一步`,onClick:()=>We(ke-1),disabled:ke===0,children:`‹`}),(0,Q.jsxs)(`button`,{className:`gpu-play`,"aria-label":E?`暂停动画`:`播放动画`,onClick:()=>{C(null),ke===Oe-1&&T(0),te(e=>!e)},disabled:c===`graph`,children:[E?`Ⅱ`:`▶`,(0,Q.jsx)(`span`,{children:E?`暂停`:`播放`})]}),(0,Q.jsx)(`button`,{"aria-label":`下一步`,onClick:()=>We(ke+1),disabled:ke===Oe-1,children:`›`}),(0,Q.jsxs)(`div`,{className:`gpu-player-title`,"aria-live":`polite`,children:[(0,Q.jsx)(`b`,{children:c===`graph`?`探索真实知识关系`:je.title}),(0,Q.jsx)(`span`,{children:c===`graph`?`悬停节点 · 点击进入学习`:De?`CYCLE ${ke} / ${Oe-1}`:`STEP ${ke+1} / ${Oe}`})]}),(0,Q.jsx)(`select`,{"aria-label":`动画播放速度`,value:D,onChange:e=>O(Number(e.target.value)),children:[.5,1,1.5,2,3].map(e=>(0,Q.jsxs)(`option`,{value:e,children:[e,`×`]},e))})]}),(0,Q.jsx)(`input`,{"aria-label":`动画时间轴`,className:`gpu-scrubber`,type:`range`,min:0,max:Oe-1,value:ke,onChange:e=>We(Number(e.target.value)),disabled:c===`graph`}),(0,Q.jsxs)(`div`,{className:`gpu-player-footnote`,children:[(0,Q.jsx)(`span`,{children:`STATE-DRIVEN · 可复现教学模拟`}),(0,Q.jsx)(`span`,{children:`空格 播放 / 暂停 · ← → 单步`})]})]})]}),(0,Q.jsxs)(`aside`,{className:`gpu-lesson`,"aria-label":`实时知识讲解`,children:[(0,Q.jsxs)(`div`,{className:`gpu-lesson-head`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`span`,{className:`gpu-eyebrow`,children:c===`infra`?`EXTENSION · 扩展知识`:`CONCEPT INSPECTOR`}),(0,Q.jsx)(`h2`,{children:Me.title}),(0,Q.jsx)(`p`,{children:Me.english})]}),c!==`infra`&&(0,Q.jsx)(`button`,{className:ne.bookmarks.includes(r)?`is-bookmarked`:``,"aria-label":ne.bookmarks.includes(r)?`取消收藏`:`收藏当前知识点`,"aria-pressed":ne.bookmarks.includes(r),onClick:()=>Re(`bookmarks`),children:ne.bookmarks.includes(r)?`★`:`☆`})]}),(0,Q.jsx)(`div`,{className:`gpu-lesson-tabs`,children:[[`learn`,`原理讲解`],[`source`,c===`infra`?`来源与延伸`:`完整原文`],[`relations`,`知识关联`]].map(([e,t])=>(0,Q.jsx)(`button`,{"aria-pressed":ce===e,onClick:()=>le(e),children:t},e))}),(0,Q.jsx)(`div`,{className:`gpu-lesson-scroll`,ref:Te,children:ce===`learn`?(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`gpu-intuition`,children:[(0,Q.jsx)(`span`,{children:`从第一性原理出发`}),(0,Q.jsx)(`p`,{children:Me.intuition})]}),c!==`graph`&&(0,Q.jsxs)(`section`,{className:`gpu-current-stage`,children:[(0,Q.jsxs)(`div`,{children:[(0,Q.jsx)(`i`,{}),`当前`,De?`周期`:`步骤`,` ·`,` `,De?ke:ke+1]}),(0,Q.jsx)(`h3`,{children:je.title}),(0,Q.jsx)(`p`,{children:je.text})]}),(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`为什么需要它，如何工作`}),(0,Q.jsx)(`p`,{children:Me.mechanism})]}),qu[m]&&(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`把直觉写成公式`}),(0,Q.jsx)(fu,{text:c===`infra`&&`formula`in p&&p.formula?p.formula:qu[m]}),(0,Q.jsx)(`p`,{className:`gpu-muted`,children:`结合实验参数检查每个变量的单位；公式表达当前模型中的关系，不能替代真实测量。`})]}),(0,Q.jsxs)(`section`,{className:`gpu-pitfall`,children:[(0,Q.jsx)(`h3`,{children:`一个容易混淆的地方`}),(0,Q.jsx)(`p`,{children:Me.pitfall})]}),(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`工程实践：接下来验证什么`}),(0,Q.jsx)(`p`,{children:Me.practice})]}),c!==`graph`&&(0,Q.jsxs)(`section`,{children:[(0,Q.jsxs)(`h3`,{children:[`代码与状态联动 `,(0,Q.jsx)(`small`,{children:`点击代码行跳转`})]}),(0,Q.jsx)(`div`,{className:`gpu-linked-code`,children:h.code.map((e,t)=>(0,Q.jsxs)(`button`,{disabled:!!De&&ju(De.events,t)===null,className:t===je.line?`current`:``,"data-hint":`第 ${t+1} 行：${e}；点击查看相应动画步骤`,onClick:()=>{let e=De?ju(De.events,t):Math.min(t,Oe-1);e!==null&&(We(e),De&&C({frame:e,line:t}))},children:[(0,Q.jsx)(`span`,{children:t+1}),(0,Q.jsx)(`code`,{children:e})]},t))})]}),(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`继续深入`}),(0,Q.jsx)(`button`,{className:`gpu-text-button`,onClick:()=>le(`source`),children:c===`infra`?`查看一手技术来源`:`阅读完整中文原文、公式和代码`}),(0,Q.jsx)(`p`,{className:`gpu-muted`,children:c===`infra`?`扩展内容独立于原始词条，不能替代原文覆盖。`:`原文完整保留 · ${o.markdown.length.toLocaleString()} 字符 · ${o.related.length} 个关联词条`})]})]}):ce===`source`?c===`infra`?(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`div`,{className:`gpu-callout`,children:`扩展学习 · 本站新增。下列来源支撑本节概念，详细实现和适用限制以其文档为准。`}),(0,Q.jsx)(`h3`,{children:p.title}),(0,Q.jsx)(`p`,{children:p.mechanism}),(0,Q.jsx)(`a`,{className:`gpu-source-link`,href:p.source,target:`_blank`,rel:`noreferrer`,children:`论文或官方技术资料`}),(0,Q.jsx)(`a`,{className:`gpu-source-link`,href:i(p.local),children:`仓库内相关可视化文章`})]}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`div`,{className:`gpu-source-banner`,children:[(0,Q.jsx)(`b`,{children:`中文翻译 · 完整正文`}),(0,Q.jsx)(`span`,{children:`原文保留；补充讲解与纠错见「原理讲解」。`}),(0,Q.jsx)(`a`,{href:i(`gpu-glossary/${o.path}`),target:`_blank`,rel:`noreferrer`,children:`打开 Markdown 源文件`})]}),(0,Q.jsx)(du,{doc:o,onTopic:e=>Fe(e)}),(0,Q.jsxs)(`div`,{className:`gpu-source-attribution`,children:[(0,Q.jsx)(`a`,{href:`https://github.com/modal-labs/gpu-glossary`,target:`_blank`,rel:`noreferrer`,children:`Modal GPU Glossary`}),` `,`·`,` `,(0,Q.jsx)(`a`,{href:`https://github.com/miter6/gpu-glossary-zh`,target:`_blank`,rel:`noreferrer`,children:`中文翻译来源`}),` `,`·`,` `,(0,Q.jsx)(`a`,{href:i(`gpu-glossary/ATTRIBUTION.txt`),target:`_blank`,rel:`noreferrer`,children:`CC BY 4.0 / MIT 适用范围与修改说明`}),(0,Q.jsx)(`button`,{onClick:()=>Fe(`contributors`),children:`作者、设计者与审阅者完整署名`})]})]}):(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`建议先掌握`}),(0,Q.jsx)(`p`,{className:`gpu-muted`,children:`这些是教学建议；原文链接表示关联，不自动代表先后依赖。`}),(0,Q.jsx)(`div`,{className:`gpu-related`,children:(f[r]??[`cuda-programming-model`,`streaming-multiprocessor`]).filter(e=>e!==r).map(e=>(0,Q.jsxs)(`button`,{onClick:()=>Fe(e),children:[(0,Q.jsx)(`b`,{children:d[e].title}),(0,Q.jsx)(`small`,{children:d[e].english})]},e))})]}),(0,Q.jsxs)(`section`,{children:[(0,Q.jsx)(`h3`,{children:`原文中的直接关联`}),(0,Q.jsx)(`div`,{className:`gpu-related`,children:He.map(e=>(0,Q.jsxs)(`button`,{onClick:()=>Fe(e.id),children:[(0,Q.jsx)(`b`,{children:e.title}),(0,Q.jsx)(`small`,{children:e.english})]},e.id))}),!He.length&&(0,Q.jsx)(`p`,{children:`本篇没有指向其他词条的直接链接。`})]}),(0,Q.jsx)(`button`,{className:`gpu-text-button`,onClick:()=>Le(`graph`),children:`在完整知识图谱中探索`})]})}),(0,Q.jsxs)(`div`,{className:`gpu-lesson-footer`,children:[c===`infra`?(0,Q.jsx)(`a`,{href:p.source,target:`_blank`,rel:`noreferrer`,children:`核实扩展知识来源`}):(0,Q.jsx)(`button`,{className:ne.completed.includes(r)?`completed`:``,onClick:()=>Re(`completed`),children:ne.completed.includes(r)?`✓ 已掌握 · 点击撤销`:`✓ 我已理解这个概念`}),(0,Q.jsx)(`small`,{children:`本地保存进度 · 无需账号`})]})]})]}),Ue&&(0,Q.jsx)(`style`,{children:`.gpu-visualization [data-topic]{opacity:.35}.gpu-visualization ${[Ue.id,...Ue.related].map(e=>`[data-topic="${e}"]`).join(`, .gpu-visualization `)}{opacity:1}`}),ge&&(0,Q.jsx)(`div`,{className:`gpu-tooltip`,role:`tooltip`,style:{left:ge.x,top:ge.y},children:Ue?(0,Q.jsxs)(Q.Fragment,{children:[(0,Q.jsx)(`strong`,{children:Ue.english}),(0,Q.jsx)(`b`,{children:Ue.title}),(0,Q.jsx)(`p`,{children:Ue.intuition}),ge.hint&&(0,Q.jsxs)(`small`,{children:[`此元素：`,ge.hint]}),(0,Q.jsxs)(`small`,{children:[`机制：`,Ue.mechanism]}),(0,Q.jsxs)(`em`,{children:[`当前：`,je.title,` · 点击固定到知识面板`]})]}):(0,Q.jsx)(`p`,{children:ge.hint})}),me&&(0,Q.jsx)(`button`,{className:`gpu-notice`,onClick:()=>he(``),children:me})]})}export{Ju as default};