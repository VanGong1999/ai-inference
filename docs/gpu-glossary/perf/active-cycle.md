---
title: 什么是有效周期？
---

有效周期是指一个时钟周期，在此期间
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
中至少驻留了一个[有效 warp](/gpu-glossary/perf/warp-execution-state)。
该 [warp](/gpu-glossary/device-software/warp) 可能处于
[可发射](/gpu-glossary/perf/warp-execution-state)状态，也可能处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态。

![本图中描绘的所有周期都是有效周期。图示灵感来自 GTC 2025 上的
[*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/)
报告。](themed-image://cycles.svg)
