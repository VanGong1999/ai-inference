---
title: 什么是流水线利用率？
---

流水线利用率衡量一个[内核](/gpu-glossary/device-software/kernel)在使用每个
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)内部执行资源时的
有效程度。

每个 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)都包含多个相互独立的执行流水线，
针对不同类型的指令做了优化——用于通用浮点运算的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)、用于张量收缩的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)、用于访存的
[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)，
以及用于分支处理的控制流单元。流水线利用率显示的是：当某条流水线正在执行至少一个
[warp](/gpu-glossary/device-software/warp)时，该流水线的[峰值速率](/gpu-glossary/perf/peak-rate)
达到了百分之多少，这一数值在所有有效的
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上取平均。

在深入到流水线利用率这一层面来调试应用性能之前，GPU 程序员应先考察
[GPU 内核利用率](https://modal.com/blog/gpu-utilization-guide)和
[SM 利用率](/gpu-glossary/perf/streaming-multiprocessor-utilization)。

流水线利用率可以通过
[NSight Compute](https://developer.nvidia.com/nsight-compute)（`ncu`）中的
`sm__inst_executed_pipe_*.avg.pct_of_peak_sustained_active` 指标获得，
其中星号代表具体的流水线，比如
[`fma`](/gpu-glossary/device-hardware/cuda-core)、
[`tensor`](/gpu-glossary/device-hardware/tensor-core)、
[`lsu`](/gpu-glossary/device-hardware/load-store-unit)，或 `adu`（地址）。
