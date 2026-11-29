---
title: 什么是利特尔法则（Little's Law）？
---

利特尔法则（Little's Law）确定了在给定吞吐量下完全
[隐藏延迟](/gpu-glossary/perf/latency-hiding)所需的并发量。

```
concurrency (ops) = latency (s) * throughput (ops/s)
```

利特尔法则在
[Lazowska 等人撰写的经典定量系统学教材](https://homes.cs.washington.edu/~lazowska/qsp/Images/Chap_03.pdf)
中被描述为“最基本的定律中最重要的一条”。

利特尔法则确定了 GPU 需要有多少条指令“在飞”，才能通过
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)（也就是所谓的细粒度
线程级并行，类似于 CPU 中的[同时多线程](https://en.wikipedia.org/wiki/Simultaneous_multithreading)）
进行的 [warp](/gpu-glossary/device-software/warp) 切换来
[隐藏延迟](/gpu-glossary/perf/latency-hiding)。

如果一块 GPU 的峰值吞吐是每周期 1 条指令、内存访问延迟为 400 个周期，
那么程序中所有[有效 warp](/gpu-glossary/perf/warp-execution-state)总共需要
400 次并发的内存操作。如果吞吐量提升到每周期 10 条指令，那么程序需要 4000 次
并发内存操作才能充分利用这一提升。更多细节请参阅关于
[延迟隐藏](/gpu-glossary/perf/latency-hiding)的文章。

作为利特尔法则的一个非平凡应用，请考虑下面这段观察，出自
[Vasily Volkov 的博士论文](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)
第 4.3 节，该文讨论[延迟隐藏](/gpu-glossary/perf/latency-hiding)：隐藏纯内存访问延迟
所需的 warp 数量并不比隐藏纯算术延迟所需的 warp 数量多多少（在他的实验中，
30 对 24）。直觉上，内存访问更长的延迟似乎需要更高的并发度。但并发度不仅由
延迟决定，还由吞吐量决定。而且由于[内存带宽](/gpu-glossary/perf/memory-bandwidth)
远低于[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，所需的并发度结果
大致相同——对于一个面向[延迟隐藏](/gpu-glossary/perf/latency-hiding)、会混合算术
运算和内存操作的系统来说，这是一种有益的平衡。
