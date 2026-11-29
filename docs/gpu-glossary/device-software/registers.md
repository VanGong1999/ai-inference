---
title: 什么是寄存器？
---

![寄存器是[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与各个[线程](/gpu-glossary/device-software/thread)相关联的内存（左图）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最低层是寄存器，它保存由单个[线程](/gpu-glossary/device-software/thread)操作的信息。

寄存器中的值通常保存在[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的[寄存器堆](/gpu-glossary/device-hardware/register-file)中，但在付出可观的性能代价的情况下，它们也可能溢出到 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中的[全局内存](/gpu-glossary/device-software/global-memory)里。

与编写 CPU 程序时一样，这些寄存器不能被 [CUDA C](/gpu-glossary/host-software/cuda-c)之类的高级语言直接操作。它们只对更低层的语言可见，在这里就是[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)。它们通常由 `ptxas` 这样的编译器管理。编译器的目标之一，是限制每个[线程](/gpu-glossary/device-software/thread)所使用的寄存器空间，从而让更多的[线程块](/gpu-glossary/device-software/thread-block)能够同时被调度到单个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上，提高[占用率](/gpu-glossary/perf/occupancy)。

[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令集架构中所用的寄存器记录在[这里](https://docs.nvidia.com/cuda/parallel-thread-execution/#register-state-space)。据我们所知，[SASS](/gpu-glossary/device-software/streaming-assembler)中所用的寄存器并没有文档说明。
