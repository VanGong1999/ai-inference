---
title: 什么是线程块网格？
---

![线程块网格是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)线程组层级结构的最高层级（左图）。它们映射到多个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)（右图，下方）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

当一个 CUDA [内核](/gpu-glossary/device-software/kernel)被启动时，它会创建一组称为线程块网格的[线程](/gpu-glossary/device-software/thread)。网格可以是一维、二维或三维的。它们由[线程块](/gpu-glossary/device-software/thread-block)组成。

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与之对应的层级是[全局内存](/gpu-glossary/device-software/global-memory)。

[线程块](/gpu-glossary/device-software/thread-block)实际上是彼此独立的计算单元。它们并发执行，也就是说执行顺序不确定：在只有一个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的 GPU 上是完全串行的，而在资源足以同时运行全部线程块的 GPU 上则是完全并行的。
