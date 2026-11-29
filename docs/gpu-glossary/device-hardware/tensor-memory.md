---
title: 什么是 Tensor 内存？
---

Tensor 内存是某些 GPU（如 [B200](https://modal.com/blog/introducing-b200-h200)）
的[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
一种专用内存，用于存放
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的输入和输出。

Tensor 内存的访问受到严格限制。数据必须由一个
[warpgroup](/gpu-glossary/device-software/warpgroup)中的四个
[warp](/gpu-glossary/device-software/warp)集体搬移，而且它们只能在 Tensor 内存
与[寄存器](/gpu-glossary/device-software/registers)之间按特定模式搬移、把
[共享内存](/gpu-glossary/device-software/shared-memory)写入 Tensor 内存，或者
向[Tensor Core](/gpu-glossary/device-hardware/tensor-core)发出矩阵乘加（MMA）
指令并令其将 Tensor 内存用作特定操作数。所谓“统一计算”
[设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)，也不过
如此！

具体来说，对于用 Tensor 内存的 `tcgen05.mma`
[并行线程执行](/gpu-glossary/device-software/parallel-thread-execution)指令计算
`D += A @ B`，“accumulator”矩阵 `D` _必须_位于 Tensor 内存中，左侧矩阵 `A`
_可以_位于 Tensor 内存或[共享内存](/gpu-glossary/device-software/shared-memory)
中，而右侧矩阵 B 则_必须_位于
[共享内存](/gpu-glossary/device-software/shared-memory)中，而不是 Tensor
内存。这很复杂，但并非随意为之——在矩阵乘法中，累加器的访问频率比矩阵块
更高，因此从专用硬件中获益更多，例如
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)与 Tensor 内存之间更短、
更简单的连线。请注意，这些矩阵没有一个位于
[寄存器](/gpu-glossary/device-software/registers)中。

注意：Tensor 内存与
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)
并无直接关系，后者加载数据到
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)中。粗略地说，数据
只有在执行[Tensor Core](/gpu-glossary/device-hardware/tensor-core)操作之后才会
从该缓存移入 Tensor 内存，并且之后还会被显式移出以进行后处理，例如神经网络中
矩阵乘法之后的非线性运算。

关于 Tensor 内存及其在矩阵乘法中的使用模式，详见
[GTC 2025 的《用 CUTLASS 编程 Blackwell Tensor Core》演讲](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72720/)。
