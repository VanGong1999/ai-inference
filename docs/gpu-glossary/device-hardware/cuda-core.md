---
title: 什么是 CUDA 核心？
---

CUDA 核心是执行标量算术指令的 GPU
[核心](/gpu-glossary/device-hardware/core)。

![H100 SM 的内部架构。CUDA 核心和 Tensor Core 以绿色标示。注意 Tensor Core 体积更大、数量更少。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

它们与执行矩阵运算的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)形成对比。

与 CPU 核心不同，发给 CUDA 核心的指令通常不会被独立调度。相反，一组核心由
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)同时发射同一条指令，
但把该指令应用到不同的[寄存器](/gpu-glossary/device-software/registers)上。
通常这些组的大小为 32，即一个
[warp](/gpu-glossary/device-software/warp)的大小；但在当代 GPU 上，这些组
最少也可以只包含一个线程，代价是性能下降。

“CUDA 核心”这个说法有点含糊：在不同的
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中，CUDA 核心可以由不同的单元构成——32 位整数单元与 32 位、64 位浮点单元的
不同组合。与其这样理解，不如把它们与早期 GPU 作对比：早期 GPU 包含各种
高度专用的计算单元，映射到着色器流水线上（见
[CUDA 设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)）。

例如，
[H100 白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)
指出，H100 GPU 的
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
各有 128 个“FP32 CUDA 核心”，这个数字准确对应 32 位浮点单元的数量，但却是
32 位整数单元或 64 位浮点单元数量的两倍（如上图所示）。估算性能时，最好
直接查看给定操作所对应的硬件单元数量。
