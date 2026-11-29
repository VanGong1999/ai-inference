---
title: 什么是 warp？
---

warp 是一组被一起调度并并行执行的
[线程](/gpu-glossary/device-software/thread)。一个 warp 中的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上。单个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)通常会执行多个 warp，至少
会执行来自同一个[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)
（即[线程块](/gpu-glossary/device-software/thread-block)）的所有 warp。

warp 是 GPU 上典型的执行单元。在正常执行中，一个 warp 的所有
[线程](/gpu-glossary/device-software/thread)并行执行同一条指令——这就是所谓的
“单指令多线程”（Single-Instruction, Multiple Thread，SIMT）模型。当一个 warp 中的
[线程](/gpu-glossary/device-software/thread)彼此分开去执行不同的指令时（也称为
[warp 分歧](/gpu-glossary/perf/warp-divergence)），性能通常会急剧下降。

严格来说，warp 大小是依赖于机器的常量，但实际上（以及本词条库的其他地方）它都是
32。

当一个 warp 被发射一条指令时，结果通常无法在单个时钟周期内就绪，因此依赖该结果的
指令无法被发射。这一点对于从[全局内存](/gpu-glossary/device-software/global-memory)
取数最为明显（这类取数通常要[访问片外](/gpu-glossary/device-hardware/gpu-ram)），但
对某些算术指令同样成立（关于特定指令每个时钟周期可完成的结果数量，可参见
[CUDA C++ 最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#arithmetic-instructions)
中的表格）。

如果一个 warp 的下一条指令因缺少操作数而被推迟，就称该 warp 处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态。

当多个 warp 被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上时，
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)不会等待某条指令的结果返回，
而会选择另一个 warp 来执行。这种[延迟隐藏](/gpu-glossary/perf/latency-hiding)正是 GPU
获得高吞吐量、并保证执行期间其所有核心始终有活可干的方式。因此，通常有利于把调度到
每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的 warp 数量最大化，
以确保始终有一个[可发射](/gpu-glossary/perf/warp-execution-state)的 warp 供
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)运行。warp 被发射指令的
周期所占比例称为[发射效率](/gpu-glossary/perf/issue-efficiency)。warp 调度中的并发
程度称为[占用率](/gpu-glossary/perf/occupancy)。

warp 实际上并不是 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的一部分。相反，它们是该
模型在 NVIDIA GPU 上实现时的一个实现细节。就这一点而言，它们有点像 CPU 中的
[缓存行](https://www.nic.uoregon.edu/~khuck/ts/acumem-report/manual_html/ch03s02.html)：
一种你无法直接控制、也不需要为程序正确性而考虑，但对于取得
[最高性能](/gpu-glossary/perf)很重要的硬件特性。

warp 的命名取自编织（weaving）——据
[Lindholm 等，2008](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)
所说，编织是“第一种并行线程技术”。其他 GPU 编程模型中与 warp 对应的概念包括
WebGPU 中的 [subgroups](https://github.com/gpuweb/gpuweb/pull/4368)、DirectX 中的
[waves](https://microsoft.github.io/DirectX-Specs/d3d/HLSL_SM_6_6_WaveSize.html)，以及
Metal 中的
[simdgroups](https://developer.apple.com/documentation/metal/compute_passes/creating_threads_and_threadgroups#2928931)。
