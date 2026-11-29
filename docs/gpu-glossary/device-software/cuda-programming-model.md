---
title: 什么是 CUDA 编程模型？
---

CUDA 编程模型是一种用于给大规模并行处理器编程的编程模型。

CUDA 是 _Compute Unified Device Architecture_ 的缩写。视语境而定，“CUDA”可以指多个
不同的东西：一种[高层设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)、
面向采用该设计的架构的并行编程模型，或者一个把这种编程模型加入 C 等高层语言的
[软件平台](/gpu-glossary/host-software/cuda-software-platform)。

CUDA 的愿景在
[Lindholm 等，2008](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
的白皮书中阐述。我们强烈推荐这篇论文，它也是 NVIDIA 文档中许多论断、图表乃至特定
说法的最初来源。

本文聚焦于 CUDA _编程模型_。

根据 [NVIDIA CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#a-scalable-programming-model)，
CUDA 编程模型中有三个关键抽象：

- [**线程组层级结构**](/gpu-glossary/device-software/thread-hierarchy)。
  程序以线程为单位执行，但可以引用嵌套层级结构中的线程组，从
  [块](/gpu-glossary/device-software/thread-block)到
  [网格](/gpu-glossary/device-software/thread-block-grid)。
- [**内存层级结构**](/gpu-glossary/device-software/memory-hierarchy)。
  层级结构中每一层的线程组都有一个可用于组内通信的内存资源。访问内存层级结构的
  [最底层](/gpu-glossary/device-software/shared-memory)应当
  [几乎和执行一条指令一样快](/gpu-glossary/device-hardware/l1-data-cache)。
- **屏障同步**。线程组可以借助屏障来协调执行。

执行层级结构与内存层级结构，以及它们到
[设备硬件](/gpu-glossary/device-hardware)的映射，概括在下面的图中。

![左：CUDA 编程模型的抽象线程组层级结构与内存层级结构。右：实现这些抽象的对应硬件。改编自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/) 以及 NVIDIA [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model) 中的图示。](themed-image://cuda-programming-model.svg)

这三种抽象结合起来，鼓励以这样一种方式来表达程序：随着 GPU 设备的并行执行资源
扩展，程序能够透明地随之扩展。

说得尖锐一些：这种编程模型阻止程序员写出这样的程序——面向 NVIDIA 的
[采用 CUDA 架构](/gpu-glossary/device-hardware/cuda-device-architecture)的 GPU 编写，
但当程序的用户买了新的 NVIDIA GPU 后程序却没有变快。

例如，CUDA 程序中的每个[线程块](/gpu-glossary/device-software/thread-block)内部都能
紧密协调，但块之间的协调是受限的。这确保了各块封装的是程序中可并行的部分，并且
可以按任意顺序被调度——用计算机体系结构的术语说，程序员把这种并行性“暴露”给编译器
和硬件。当程序在拥有更多调度单元（具体来说，更多
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)）的新 GPU 上执行
时，就有更多的块可以并行执行。

![一个包含八个[块](/gpu-glossary/device-software/thread-block)的 CUDA 程序，在有两个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 的 GPU 上需要四个顺序步骤（wave）才能跑完，而在有双倍 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 的 GPU 上只需一半的步骤。改编自 [CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)。](themed-image://wave-scheduling.svg)

CUDA 编程模型的这些抽象，是以对高层 CPU 编程语言的扩展形式提供给程序员的，比如
[C++ 的 CUDA C++ 扩展](/gpu-glossary/host-software/cuda-c)。该编程模型在软件中由一套
指令集架构[（并行线程执行，即 PTX）](/gpu-glossary/device-software/parallel-thread-execution)
和一门低级汇编语言
[（流汇编器，即 SASS）](/gpu-glossary/device-software/streaming-assembler)实现。例如，
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的
[线程块](/gpu-glossary/device-software/thread-block)层级，就是在这些语言中通过
[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)实现的。
