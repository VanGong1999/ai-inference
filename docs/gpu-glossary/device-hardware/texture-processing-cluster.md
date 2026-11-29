---
title: 什么是纹理处理簇？
abbreviation: TPC
---

纹理处理簇（TPC）是一对相邻的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)。

在 Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
之前，TPC 并没有映射到
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)或
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的任何层级。

Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中的第五代 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)新增了
[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中的“CTA 对”
层级，它映射到 TPC 上。许多 `tcgen05`
[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令包含一个
`.cta_group` 字段，可以使用单个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)（`.cta_group::1`），
或者使用一个 TPC 中的两个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)（`::2`），它们分别
映射到 `MMA` 等
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)指令的
`1SM` 和 `2SM` 变体。
