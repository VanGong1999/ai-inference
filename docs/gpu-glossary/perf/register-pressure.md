---
title: 什么是寄存器压力？
---

当[寄存器堆](/gpu-glossary/device-hardware/register-file)成为
[瓶颈](/gpu-glossary/perf/performance-bottleneck)时，我们就会用"寄存器压力"这个
形象的说法来描述它。

[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)语言中的
[寄存器](/gpu-glossary/device-software/registers)是虚拟的、数量无限的，
但[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)是物理的，因而是有限的。

一个[线程](/gpu-glossary/device-software/thread)所占用的[寄存器堆](/gpu-glossary/device-hardware/register-file)
空间大小由该[内核](/gpu-glossary/device-software/kernel)的
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)代码决定；
而由于一个[线程块](/gpu-glossary/device-software/thread-block)中的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上，一个
[线程块](/gpu-glossary/device-software/thread-block)所需的总空间还取决于
[内核](/gpu-glossary/device-software/kernel)的启动配置。随着每个
[线程块](/gpu-glossary/device-software/thread-block)所分配的空间增大，能被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[线程块](/gpu-glossary/device-software/thread-block)就会变少，从而降低
[占用率](/gpu-glossary/perf/occupancy)，也使[隐藏延迟](/gpu-glossary/perf/latency-hiding)
变得更加困难。

关于寄存器压力与近年
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)中
新增的关键特性之间的关系，可参阅
[SemiAnalysis 的这篇优秀文章](https://semianalysis.com/2025/06/23/nvidia-tensor-core-evolution-from-volta-to-blackwell/)，
其中讨论了异步复制（在 Ampere 中引入）、
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)
（TMA，在 Hopper 中引入），以及
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)（在 Blackwell 中引入）。

寄存器压力在 CPU 上同样存在，类似的寄存器
[瓶颈](/gpu-glossary/perf/performance-bottleneck)会限制循环在
[自动向量化过程中被剥离分块](https://hogback.atmos.colostate.edu/rr/old/tidbits/intel/macintel/doc_files/source/extfile/optaps_for/common/optaps_vec_mine.htm)的程度。
