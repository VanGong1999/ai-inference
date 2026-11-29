---
title: 什么是峰值速率？
---

峰值速率是硬件系统完成工作的理论最大速率。

峰值速率代表 GPU 性能的绝对上限：此时每个执行单元都以满负载、完美效率运行。
它假定的是理想运行状态，即没有任何资源约束（[寄存器](/gpu-glossary/device-software/registers)、
[内存带宽](/gpu-glossary/perf/memory-bandwidth)、同步屏障等）造成
[瓶颈](/gpu-glossary/perf/performance-bottleneck)。

峰值速率是衡量一切已达成性能的标尺。它设定了
[Roofline 分析](/gpu-glossary/perf/roofline-model)中[计算受限](/gpu-glossary/perf/compute-bound)的
"屋顶"，也是[流水线利用率](/gpu-glossary/perf/pipe-utilization)指标中所报利用率的
分母，以及[GPU 利用率的终极裁判](https://modal.com/blog/gpu-utilization-guide)。

诗意的说法是，NVIDIA 工程师常把它称为"光速"——物理定律施加于程序速度的上限。

峰值速率直接由每种 GPU 架构固定的硬件规格计算得出。

例如，一块拥有 132 个 SM、每个 SM 含 128 个 FP32 核心的
[NVIDIA H100 GPU](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)，
每个时钟周期可以发射 1 次单精度融合乘加（`FMA`）运算，每个核心包含 2 次浮点运算。
这就是每个时钟周期 33,792 条
[指令](https://en.wikipedia.org/wiki/Instructions_per_cycle)。H100 在使用 FP32 核心时，
其计算子系统时钟最高可运行在 1980 MHz（每秒百万个时钟），因此峰值速率为
66,908 十亿 FLOPS，即 66.9 TFLOPS。

这与
[NVIDIA H100 白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)中
公布的峰值 FP32 TFLOPS（非 Tensor）速率完全吻合。
