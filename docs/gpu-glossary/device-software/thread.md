---
title: 什么是 CUDA 线程？
---

![线程是线程组层级结构中的最低层级（左上），并映射到[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的[核心](/gpu-glossary/device-hardware/core)上。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

_执行线程_（简称“线程”）是 GPU 编程的最小单位，是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的基础与原子。线程拥有自己的[寄存器](/gpu-glossary/device-software/registers)，除此之外几乎一无所有。

[SASS](/gpu-glossary/device-software/streaming-assembler)和 [PTX](/gpu-glossary/device-software/parallel-thread-execution)程序都以线程为目标。可以对比 POSIX 环境下典型的 C 程序，它以进程为目标，而进程本身是一个或多个线程的集合。与 POSIX 线程不同，[CUDA](/gpu-glossary/device-software/cuda-programming-model)线程不用于发起系统调用。

与 CPU 上的线程一样，GPU 线程可以拥有私有的指令指针/程序计数器。然而出于性能考虑，GPU 程序通常写成让一个 [warp](/gpu-glossary/device-software/warp)中的所有线程共享同一个指令指针，以锁步方式执行指令（另见 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)）。

同样与 CPU 上的线程类似，GPU 线程在[全局内存](/gpu-glossary/device-hardware/gpu-ram)中有栈，用于存放溢出的寄存器和函数调用栈，但高性能的[内核](/gpu-glossary/device-software/kernel)一般会限制对这两者的使用。

单个 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)执行来自单个线程的指令。
