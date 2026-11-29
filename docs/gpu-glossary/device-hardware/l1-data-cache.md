---
title: 什么是 L1 数据缓存？
---

L1 数据缓存是
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)（SM）的私有
内存。

![H100 SM 的内部架构。L1 数据缓存以浅蓝色标示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

每个 SM 把这块内存划分给调度到它上面的
[线程组](/gpu-glossary/device-software/thread-block)。

L1 数据缓存与执行计算的部件（例如
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)）同处一地，且只慢大约一个
数量级。

它使用 SRAM 实现，与 CPU 缓存和寄存器以及
[Groq LPU 的内存子系统](https://groq.com/wp-content/uploads/2023/05/GroqISCAPaper2022_ASoftwareDefinedTensorStreamingMultiprocessorForLargeScaleMachineLearning-1.pdf)
所用的基本半导体存储单元相同。L1 数据缓存由
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)访问。

CPU 也维护 L1 缓存。在 CPU 上，该缓存完全由硬件管理。而在 GPU 上，该缓存
大多由程序员管理，即便是在 [CUDA C](/gpu-glossary/host-software/cuda-c) 这样的
高层语言中也是如此。

H100 的每个 SM 中的每个 L1 数据缓存可存储 256 KiB（2,097,152 位）。H100
SXM 5 中的 132 个 SM 加起来就是 33 MiB（242,221,056 位）的缓存空间。
