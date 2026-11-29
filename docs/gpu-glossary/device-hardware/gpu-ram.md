---
title: 什么是 GPU 内存？
---

![在 H100 这样的高性能数据中心 GPU 上，内存位于与处理器紧邻的同一裸片上。改编自 [高带宽内存](https://en.wikipedia.org/wiki/High_Bandwidth_Memory)的维基百科页面。](themed-image://hbm-schematic.svg)

GPU 的底层内存是一个大容量的（数 MB 到数 GB）存储空间，GPU 的所有
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
都可寻址。

它也被称为 GPU RAM（随机存取存储器）或显存（VRAM）。它使用动态 RAM（DRAM）
存储单元，这类单元比[寄存器](/gpu-glossary/device-hardware/register-file)和
[缓存内存](/gpu-glossary/device-hardware/l1-data-cache)中使用的静态 RAM
（SRAM）更慢但更小。关于 DRAM 和 SRAM 的细节，我们推荐 Ulrich Drepper 2007
年的文章
“[程序员应了解的内存知识](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf)”。

它通常不在与
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)相同的裸片上，不过
在 H100 等最新的数据中心级 GPU 上，它被安置在一块共享的
[中介层](https://en.wikipedia.org/wiki/Interposer)上，以降低延迟、提高
[带宽](/gpu-glossary/perf/memory-bandwidth)。这些 GPU 采用
[高带宽内存（HBM）](https://en.wikipedia.org/wiki/High_Bandwidth_Memory)技术，
而不是消费级 GPU 和 CPU 上更常见的双倍数据速率（DDR）内存。

RAM 用于实现
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[全局内存](/gpu-glossary/device-software/global-memory)，也用于存放从
[寄存器堆](/gpu-glossary/device-hardware/register-file)溢出出来的
[寄存器](/gpu-glossary/device-software/registers)数据。

H100 可以在其 RAM 中存储 80 GiB（687,194,767,360 位）。
