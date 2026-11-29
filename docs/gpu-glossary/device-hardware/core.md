---
title: 什么是 GPU 核心？
---

核心是构成
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
的主要计算单元。

![H100 GPU 流多处理器的内部架构。CUDA 核心和 Tensor Core 以绿色显示。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

GPU 核心的类型包括
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)和
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。

虽然 GPU 核心与 CPU 核心有可比之处——它们都是执行实际计算的部件——但这个
类比可能相当有误导性。相比之下，或许更好的做法是采用
[量化计算机体系结构](https://archive.org/details/computerarchitectureaquantitativeapproach6thedition)
研究者的视角，把它们看作数据流入、变换后的数据流出的“管道”。从硬件的角度
看，这些管道各自对应特定的
[指令](/gpu-glossary/device-software/streaming-assembler)；从程序员的角度看，
它们提供的基本吞吐量能力也各不相同（例如
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)所具备的浮点矩阵乘法
运算吞吐量）。

[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)更接近于 CPU 核心的
等价物：它们有
[寄存器内存](/gpu-glossary/device-hardware/register-file)用于存储信息，有核心
用于变换信息，还有
[指令调度器](/gpu-glossary/device-hardware/warp-scheduler)用于指定并发出变换
指令。
