---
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
`HMMA` 这类 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)指令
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
