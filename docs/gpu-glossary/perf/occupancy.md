---
title: 什么是占用率？
---

占用率是设备上[有效 warp](/gpu-glossary/perf/warp-execution-state)的数量与
[有效 warp](/gpu-glossary/perf/warp-execution-state)的最大数量之比。

![每个时钟周期有四个 warp 槽位，四个时钟周期共 16=4*4 个 warp 槽位，其中 15 个有有效 warp，因此占用率约为 94%。本图灵感来自 GTC 2025 上的 [*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/) 演讲。](themed-image://cycles.svg)

占用率有两种测量方式：

- _理论占用率_（Theoretical Occupancy）表示由内核启动配置和设备能力所决定的
  占用率上限。
- _实测占用率_（Achieved Occupancy）衡量[内核](/gpu-glossary/device-software/kernel)
  执行期间（即在[有效周期](/gpu-glossary/perf/active-cycle)上）的实际占用率。

在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，一个
[线程块](/gpu-glossary/device-software/thread-block)里的所有
[线程](/gpu-glossary/device-software/thread)都会被调度到同一个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上。
每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)都拥有一些资源
（比如[共享内存](/gpu-glossary/device-software/shared-memory)中的空间），
这些资源必须在各个[线程块](/gpu-glossary/device-software/thread-block)之间分配，
因而限制了能够调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上的
[线程块](/gpu-glossary/device-software/thread-block)数量。

我们来看一个例子。以具有以下规格的 NVIDIA H100 GPU 为例：

```
Maximum warps/SM: 64
Maximum blocks/SM: 32
(32 bit) Registers: 65536
Shared memory (smem): 228 KB
```

对于每个[线程块](/gpu-glossary/device-software/thread-block)使用 32 个
[线程](/gpu-glossary/device-software/thread)、每个
[线程](/gpu-glossary/device-software/thread)使用 8 个
[寄存器](/gpu-glossary/device-software/registers)、每个
[线程块](/gpu-glossary/device-software/thread-block)使用 12 KB
[共享内存](/gpu-glossary/device-software/shared-memory)的
[内核](/gpu-glossary/device-software/kernel)，最终的限制因素是
[共享内存](/gpu-glossary/device-software/shared-memory)：

```
64 > 1   = warps/block = 32 threads/block ÷ 32 threads/warp
32 < 256 = blocks/register-file = 65,536 registers/register-file ÷ (32 threads/block × 8 registers/thread)
32       = blocks/SM
19       = blocks/smem = 228 KB/smem ÷ 12 KB/block
```

尽管我们的[寄存器堆](/gpu-glossary/device-hardware/register-file)足够大，
可以同时容纳 256 个[线程块](/gpu-glossary/device-software/thread-block)，
但[共享内存](/gpu-glossary/device-software/shared-memory)并不够用，
因此每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上
只能运行 19 个[线程块](/gpu-glossary/device-software/thread-block)，
对应 19 个[warp](/gpu-glossary/device-software/warp)。这是一种常见情形：
程序中间结果存放在[寄存器](/gpu-glossary/device-software/registers)中的大小，
远小于程序中需要留在[共享内存](/gpu-glossary/device-software/shared-memory)里的
[工作集](https://en.wikipedia.org/wiki/Working_set)元素。

当没有足够多的[就绪 warp](/gpu-glossary/perf/warp-execution-state)来
[隐藏指令延迟](/gpu-glossary/perf/latency-hiding)时，低占用率会损害性能，
这表现为指令[发射效率](/gpu-glossary/perf/issue-efficiency)偏低和
[流水线未被充分利用](/gpu-glossary/perf/pipe-utilization)。不过，一旦占用率
已足以实现[延迟隐藏](/gpu-glossary/perf/latency-hiding)，继续提高它反而可能
让性能变差。更高的占用率会减少每个[线程](/gpu-glossary/device-software/thread)
可用的资源，可能
[使内核在寄存器上受限](/gpu-glossary/perf/register-pressure)，或降低现代 GPU 架构
着力发挥的[算术强度](/gpu-glossary/perf/arithmetic-intensity)。

更一般地说，占用率衡量的是 GPU 同时处理的任务量占其最大并行任务量的比例，
而对大多数内核来说，这本身并不是优化目标。如果内核
[计算受限](/gpu-glossary/perf/compute-bound)，我们真正想最大化的是计算资源的
[利用率](/gpu-glossary/perf/pipe-utilization)；如果内核
[访存受限](/gpu-glossary/perf/memory-bound)，则是内存资源的利用率。

特别地，运行在 Hopper 和 Blackwell
[架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture) GPU 上的
高性能 GEMM 内核，其占用率往往只有个位数百分比，因为它们并不需要很多
[warp](/gpu-glossary/device-software/warp)就能完全占满
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。
