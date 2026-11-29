---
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
