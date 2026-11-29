---
title: 什么是 warp 调度器？
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
warp 调度器决定每个时钟周期执行哪一组[线程](/gpu-glossary/device-software/thread)。

![H100 SM 的内部架构。warp 调度器和分发单元以橙色显示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

这些[线程](/gpu-glossary/device-software/thread)组称为
[warp](/gpu-glossary/device-software/warp)，它们以每时钟周期为单位被换出——
大约一纳秒——这很像 CPU 中同步多线程（“超线程”）的细粒度线程级并行，但
规模要大得多。warp 调度器一旦发现其指令的操作数可用，就能在大量并发任务
之间快速切换，这一能力是 GPU
[延迟隐藏](/gpu-glossary/perf/latency-hiding)能力的关键。

由于需要保存一个线程的上下文并恢复另一个线程的上下文，完整的 CPU 线程上下文
切换要耗费几百到几千个时钟周期（比起纳秒，更接近微秒）。此外，CPU 上的上下文
切换会降低局部性，通过提高缓存未命中率进一步降低性能（参见
[Mogul 与 Borg，1991](https://www.researchgate.net/publication/220938995_The_Effect_of_Context_Switches_on_Cache_Performance)）。

由于每个[线程](/gpu-glossary/device-software/thread)都有自己私有的
[寄存器](/gpu-glossary/device-software/registers)，这些寄存器从
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)中分配，因此 GPU 上的
上下文切换不需要任何数据搬运来保存或恢复上下文。

又因为 GPU 上的 [L1 缓存](/gpu-glossary/device-hardware/l1-data-cache)完全可以
由程序员管理，并且在被一起调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[warp](/gpu-glossary/device-software/warp)之间
[共享](/gpu-glossary/device-software/shared-memory)（见
[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)），
GPU 上的上下文切换对缓存命中率的影响要小得多。关于程序员管理的缓存与硬件
管理的缓存在 GPU 中的相互作用，详见
[CUDA C 编程指南的“最大化内存吞吐量”一节](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#maximize-memory-throughput)。

warp 调度器还负责管理
[warp 的执行状态](/gpu-glossary/perf/warp-execution-state)。
