---
title: 什么是 CUDA 内存层级结构？
---

![在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，[共享内存](/gpu-glossary/device-software/shared-memory)和[全局内存](/gpu-glossary/device-software/global-memory)是内存层级结构的两个层级（左图），它们分别对应 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)和 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

作为 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的一部分，[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的每一层都可以访问一块由该层分组中所有[线程](/gpu-glossary/device-software/thread)共享的内存，这构成了“内存层级结构”。这部分内存可用于协调与通信，并且由程序员管理（而不是由硬件或运行时管理）。

对于[线程块网格](/gpu-glossary/device-software/thread-block-grid)而言，那块共享内存位于 GPU 的内存（[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)）中，称为[全局内存](/gpu-glossary/device-software/global-memory)。对这部分内存的访问可以用原子操作和屏障来协调，但各[线程块](/gpu-glossary/device-software/thread-block)之间的执行顺序是不确定的。

对于单个[线程](/gpu-glossary/device-software/thread)而言，这块内存是[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的[寄存器堆](/gpu-glossary/device-hardware/register-file)中的一小块。按照 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)最初的语义，这部分内存为某个[线程](/gpu-glossary/device-software/thread)私有，但为在 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)上执行矩阵乘法而添加到 [PTX](/gpu-glossary/device-software/parallel-thread-execution)和 [SASS](/gpu-glossary/device-software/streaming-assembler)中的某些指令，会在[线程](/gpu-glossary/device-software/thread)之间共享输入与输出。

介于两者之间，线程层级结构中[线程块](/gpu-glossary/device-software/thread-block)层级的[共享内存](/gpu-glossary/device-software/shared-memory)存放在每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中。精心管理这块缓存——例如把数据加载进去，以便[在加载新数据之前支持尽可能多的算术运算](/gpu-glossary/perf/arithmetic-intensity)——是设计[高性能](/gpu-glossary/perf) CUDA [内核](/gpu-glossary/device-software/kernel)的诀窍。
