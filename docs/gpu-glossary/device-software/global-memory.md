---
title: 什么是全局内存？
---

![全局内存是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最高层级。它存放在 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

作为 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的一部分，[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的每一层都可以访问[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中与之对应的内存。这部分内存可用于协调与通信，并且由程序员管理（而不是由硬件或运行时管理）。

该内存层级结构的最高层就是全局内存。全局内存的作用域和生命周期都是“全局”的。也就是说，[线程块网格](/gpu-glossary/device-software/thread-block-grid)中的每个[线程](/gpu-glossary/device-software/thread)都可以访问它，而它的生命周期与程序的执行时间一样长。

与 CPU 内存一样，对全局内存中数据结构的访问可以用原子指令在所有访问者之间同步。在[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)内部，访问的同步可以更加紧密，例如使用屏障。

[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的这一层通常实现在 GPU 的内存（[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)）中，并由主机使用 [CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)或 [CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)提供的内存分配器来分配。

遗憾的是，“global”这一术语与 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)中的 `__global__` 关键字相冲突：后者标注的是在主机上启动、在设备上运行的函数（[内核](/gpu-glossary/device-software/kernel)），而全局内存只存在于设备上。CUDA 早期的架构师 Nicholas Wilt 在他的《[_CUDA Handbook_](https://www.cudahandbook.com/)》中诙谐地指出，这一命名是“为了最大限度地让开发者困惑”而做出的。
