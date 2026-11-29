---
title: "什么是 CUDA Tile 编程模型？"
---

CUDA Tile 编程模型是一种面向 NVIDIA GPU 的基于 tile 的编程模型。

传统的 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)向用户
程序暴露了一个[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)和一个
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)：用户程序接收指针，并发
地执行以修改这些指针所指向的内存。同一条指令会并行发射给多个
[线程](/gpu-glossary/device-software/thread)，因此这种编程模型是一种
“单指令多线程”（SIMT）编程模型。例如，
[CUDA C/C++](/gpu-glossary/host-software/cuda-c)以及面向 NVIDIA GPU 的前 CUDA Tile
程序所用的 [PTX](/gpu-glossary/device-software/parallel-thread-execution) IR，采用的
都是这种编程模型。

这种编程模型是为一种[“统一”的硬件基底](/gpu-glossary/device-hardware/cuda-device-architecture)
定义的——这正是 "CUDA" 中的 "U"。也就是说，由同构的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)和同构的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)实现绝大多数操作，而不是像 CUDA
之前图形编程中普遍那样，由异构编程的专用核心组成设备。

这种编程模型并不适合采用最新
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)的 GPU，
因为那里绝大部分[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)都在
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)中。Tensor Core 只能执行矩阵
乘法，必须用[线程](/gpu-glossary/device-software/thread)级别的指令和异步方式编程，
而不是编程其余硬件时所用的 [warp](/gpu-glossary/device-software/warp)级别异步。

在 CUDA Tile 编程模型中，程序是在 _tile-kernel_ 这一层级上表达的，它是程序的一种
实例，跨一个 _tile block_ 网格并发运行，每个 tile block 都是一条执行线程。在理想
情况下，tile-kernel 操作的是 _结构化指针_，它把一个指针与关于数组的信息结合起来：
数组的总范围（shape）和访问模式（stride）。注意这与
[CuTe](/gpu-glossary/host-software/cute) 中针对 `Layout` 和 `Tensor` 的类型系统十分
相似。

与 CUDA C/C++ 和 PTX IR 中传统的 "CUDA SIMT" 一样，这种编程模型由高层语言和一种
中间表示共享——在这里是
[Tile IR](https://docs.nvidia.com/cuda/tile-ir/latest/sections/prog_model.html)。

在本文写作时（2026 年年中），CUDA Tile 编程模型还很新，它将在多大程度上取代现有的
"CUDA SIMT" 编程模型尚不清楚。CUDA Tile 编程模型目前可通过
[cuTile Python](https://docs.nvidia.com/cuda/cutile-python/quickstart.html) 使用。它也
以实验形式通过 [cuTile BASIC](/gpu-glossary/host-software/cutile-basic) 和
[cuTile Rust](https://github.com/nvlabs/cutile-rs) 提供。
