---
title: 什么是 Tensor 内存加速器？
abbreviation: TMA
---

Tensor 内存加速器是 Hopper 和 Blackwell
[架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)GPU
中的专用硬件，用于加速对
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)中多维数组的访问。

![H100 [流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的内部架构。注意 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)底部的 Tensor 内存加速器，由四个子单元共享。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

TMA 把数据从
[全局内存](/gpu-glossary/device-software/global-memory)/[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)
加载到
[共享内存](/gpu-glossary/device-software/shared-memory)/[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)，
完全绕开
[寄存器](/gpu-glossary/device-software/registers)/[寄存器堆](/gpu-glossary/device-hardware/register-file)。

TMA 的第一个优势来自减少其他计算与内存资源的使用。TMA 硬件为批量仿射内存访问
计算地址，即为许多个基址和偏移量并发计算形如 `addr = width * base + offset` 的
地址，而这类访问正是数组最常见的访问形式。把这项工作卸载给 TMA 节省了
[寄存器堆](/gpu-glossary/device-hardware/register-file)中的空间，降低了
“[寄存器压力](/gpu-glossary/perf/register-pressure)”，也减少了对
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)所提供的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的需求。对于对二维及以上
数组进行的大容量（KB 级）访问，这种节省更为显著。

TMA 的第二个优势来自 TMA 拷贝的异步执行模型。单个
[CUDA 线程](/gpu-glossary/device-software/thread)可以触发一次大规模拷贝，然后
重新汇合到它的 [warp](/gpu-glossary/device-software/warp)上执行其他工作。
这些[线程](/gpu-glossary/device-software/thread)以及同一
[线程块](/gpu-glossary/device-software/thread-block)中的其他线程随后可以
异步检测 TMA 拷贝的完成并对结果进行操作（如同生产者—消费者模型）。

详情参见
[Luo 等人的 Hopper 微基准测试论文](https://arxiv.org/abs/2501.12084v1)中关于 TMA
的章节，以及
[NVIDIA Hopper 调优指南](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#tensor-memory-accelerator)。

请注意，尽管名字如此，Tensor 内存加速器并不会加速那些使用
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)的操作。
