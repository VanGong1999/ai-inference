---
title: 什么是寄存器堆？
---

[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的寄存器堆
是各位在被
[核心](/gpu-glossary/device-hardware/core)操作之间存放的主要场所。

![H100 SM 的内部架构。寄存器堆以蓝色标示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

与 CPU 中的寄存器一样，这些寄存器由速度极快的存储技术构成，能够跟上计算
[核心](/gpu-glossary/device-hardware/core)的节奏，比
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)快大约一个数量级。

寄存器堆被划分为 32 位寄存器，可以在不同数据类型之间动态重新分配，比如 32 位
整数、64 位浮点数，以及 16 位或更小的浮点数（成组）。这些物理寄存器是
[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)
中间表示中[虚拟寄存器](/gpu-glossary/device-software/registers)的后备存储。

物理寄存器在
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)层面向
[线程](/gpu-glossary/device-software/thread)的分配由 `ptxas` 这样的编译器管理，
它按[线程块](/gpu-glossary/device-software/thread-block)优化寄存器堆的使用。
如果每个[线程块](/gpu-glossary/device-software/thread-block)消耗了过多寄存器堆
（口语化地说，就是“[寄存器压力](/gpu-glossary/perf/register-pressure)”过高），
那么可并发调度的[线程](/gpu-glossary/device-software/thread)数量就会减少，导致
[占用率](/gpu-glossary/perf/occupancy)偏低，并可能因减少了
[延迟隐藏](/gpu-glossary/perf/latency-hiding)的机会而影响性能。
