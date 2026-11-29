---
title: 什么是协作线程数组？
---

![协作线程数组对应于 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中线程块层级结构的[线程块](/gpu-glossary/device-software/thread-block)层级。改绘自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)和 NVIDIA 的 [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model)中的图示。](themed-image://cuda-programming-model.svg)

协作线程数组（CTA）是被调度到同一个[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上的一组线程。CTA 是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的[线程块](/gpu-glossary/device-software/thread-block)在 [PTX](/gpu-glossary/device-software/parallel-thread-execution)/[SASS](/gpu-glossary/device-software/streaming-assembler)中的实现。CTA 由一个或多个 [warp](/gpu-glossary/device-software/warp)组成。

程序员可以指挥一个 CTA 内的[线程](/gpu-glossary/device-software/thread)彼此协作。由程序员管理的[共享内存](/gpu-glossary/device-software/shared-memory)位于各个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中，使这种协作速度很快。与同一 CTA 内的线程不同，不同 CTA 中的线程无法通过屏障相互协作，而必须通过[全局内存](/gpu-glossary/device-software/global-memory)来协作，例如借助原子更新指令。由于运行时 CTA 的调度由驱动控制，CTA 的执行顺序是不确定的，让一个 CTA 阻塞在另一个 CTA 上很容易导致死锁。

单个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上能够调度的 CTA 数量决定了[可达占用率](/gpu-glossary/perf/occupancy)，并取决于若干因素。根本上，[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的资源是有限的——[寄存器堆](/gpu-glossary/device-hardware/register-file)中的行、供 [warp](/gpu-glossary/device-software/warp)使用的“槽位”、[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中的[共享内存](/gpu-glossary/device-software/shared-memory)字节数——而每个 CTA 在被调度到某个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上时，都会占用其中一定数量的资源（在[编译](/gpu-glossary/host-software/nvcc)时计算得出）。
