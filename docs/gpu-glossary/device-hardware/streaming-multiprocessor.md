---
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
