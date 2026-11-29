---
title: 什么是延迟隐藏？
---

延迟隐藏是一种通过[并发运行大量长延迟操作](/gpu-glossary/perf/littles-law)
来掩盖这些操作延迟的策略。

高性能的 GPU 程序通过交错执行大量
[线程](/gpu-glossary/device-software/thread)来隐藏延迟。这使程序能够在指令延迟
很长的情况下仍保持高吞吐量。当一个
[warp 停顿](/gpu-glossary/perf/warp-execution-state)在缓慢的内存操作上时，GPU 会立即切换
去执行另一个[就绪 warp](/gpu-glossary/perf/warp-execution-state)的指令。

这让所有执行单元都并发地保持繁忙。当一个
[warp](/gpu-glossary/device-software/warp)使用
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)做矩阵乘法时，另一个
warp 可能在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)上执行算术运算
（比如[量化或反量化矩阵乘数](https://arxiv.org/abs/2408.11743)），
第三个 warp 则可能正通过[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit)
获取数据。

具体来说，请看下面这段简单的指令序列，它用的是
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)。

```nasm
LDG.E.SYS R1, [R0]        // 内存加载，400 个周期
IMUL R2, R1, 0xBEEF       // 整数乘法，6 个周期
IADD R4, R2, 0xAFFE       // 整数加法，4 个周期
IMUL R6, R4, 0x1337       // 整数乘法，6 个周期
```

顺序执行时，完成这段序列需要 416 个周期。我们可以通过并发执行来隐藏这段
延迟。若假设每个周期能发射一条指令，那么根据
[利特尔法则（Little's Law）](/gpu-glossary/perf/littles-law)，如果运行
416 个并发的[线程](/gpu-glossary/device-software/thread)，我们仍能
（平均）每周期完成一次这段序列，从而把内存的延迟对 `R6` 中数据的消费者隐藏起来。

请注意，[线程](/gpu-glossary/device-software/thread)并不是指令发射的单位，
[warp](/gpu-glossary/device-software/warp)才是。每个
[warp](/gpu-glossary/device-software/warp)包含 32 个
[线程](/gpu-glossary/device-software/thread)，因此我们的这段片段需要
416 ÷ 32 = 13 个 [warp](/gpu-glossary/device-software/warp)。成功隐藏延迟时，
GPU 的调度系统会让这么多 [warp](/gpu-glossary/device-software/warp)同时在飞，
一旦某个 warp 停顿就切换到其他 warp，确保执行单元在等待慢速操作完成时绝不空闲。

若想深入了解 [Tensor Core](/gpu-glossary/device-hardware/tensor-core) 之前的 GPU 上的
延迟隐藏，请参阅
[Vasily Volkov 的博士论文](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.pdf)。
