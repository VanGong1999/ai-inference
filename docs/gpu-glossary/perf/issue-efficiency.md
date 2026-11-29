---
title: 什么是发射效率？
---

发射效率衡量 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler) 从
[就绪 warp](/gpu-glossary/perf/warp-execution-state) 中发射指令、让执行流水线
保持繁忙的效率。

![本图中的四个时钟周期里有三个发射了指令，发射效率为 75%。图示灵感来自
GTC 2025 上的
[*CUDA Techniques to Maximize Compute and Instruction Throughput*](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72685/)
报告。](themed-image://cycles.svg)

发射效率为 100% 意味着每个[调度器](/gpu-glossary/device-hardware/warp-scheduler)
在每个周期都发射了指令，表明每个周期至少有一个
[就绪 warp](/gpu-glossary/perf/warp-execution-state)。低于 100% 的数值表明，
在某些周期中所有[有效 warp](/gpu-glossary/perf/warp-execution-state)都处于
[停顿](/gpu-glossary/perf/warp-execution-state)状态——等待数据、资源或依赖——
于是[调度器](/gpu-glossary/device-hardware/warp-scheduler)闲等，整体指令吞吐量下降。
