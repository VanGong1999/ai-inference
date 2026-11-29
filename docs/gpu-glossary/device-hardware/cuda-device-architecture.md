---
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
