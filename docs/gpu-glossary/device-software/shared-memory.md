---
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
