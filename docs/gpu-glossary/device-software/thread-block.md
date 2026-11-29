---
title: 什么是 CUDA 线程块？
---

![线程块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)线程组层级结构中的中间层级（左图）。一个线程块在单个[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)上执行（右图，中间）。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

线程块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的一个层级，位于[网格](/gpu-glossary/device-software/thread-block-grid)之下、[线程](/gpu-glossary/device-software/thread)之上。它是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中具体 [PTX](/gpu-glossary/device-software/parallel-thread-execution)/[SASS](/gpu-glossary/device-software/streaming-assembler)里的[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)所对应的抽象概念。

块是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中暴露给程序员的最小线程协调单位。各个块必须彼此独立地执行，因此块的任何执行顺序都是合法的，从完全串行且顺序任意，到各种交错方式皆可。

一次 CUDA [内核](/gpu-glossary/device-software/kernel)启动会产生一个或多个线程块（以[线程块网格](/gpu-glossary/device-software/thread-block-grid)的形式），每个线程块又包含一个或多个 [warp](/gpu-glossary/device-software/warp)。块的大小可以任意，在当前设备上上限为 1024，但通常是 [warp](/gpu-glossary/device-software/warp)大小（当前设备上为 32）的整数倍。
