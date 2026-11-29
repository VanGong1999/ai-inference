---
title: 什么是 CUDA 软件平台？
---

CUDA 软件平台是一组用于开发 CUDA 程序的软件。

CUDA 是 _Compute Unified Device Architecture_ 的缩写。视上下文而定，“CUDA”可能指
不同的东西：[高层设备架构](/gpu-glossary/device-hardware/cuda-device-architecture)、
[面向采用该设计的架构的并行编程模型](/gpu-glossary/device-software/cuda-programming-model)，
或者一个扩展 C 等高级语言以加入该编程模型的软件平台。

CUDA 的愿景在
[Lindholm 等人 2008 年的白皮书](https://www.cs.cmu.edu/afs/cs/academic/class/15869-f11/www/readings/lindholm08_tesla.pdf)中
阐述。我们强烈推荐这篇论文，NVIDIA 文档中的许多论断、图表乃至特定表述都源自此。

这里我们聚焦于 CUDA 的_软件平台_。虽然针对 FORTRAN、Python 和
[BASIC](/gpu-glossary/host-software/cutile-basic) 等其他语言也存在 CUDA 软件平台，
但我们将聚焦于占主导地位的
[CUDA C++](/gpu-glossary/host-software/cuda-c) 版本。

该平台大致可分为用于_构建_应用程序的组件（比如
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc) 工具链），以及在应用程序
_内部_或由应用程序_调用_的组件（比如
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api) 和
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)），如下图所示。

![CUDA 工具包。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

构建在这些 API 之上的，是面向通用和特定领域的高性能
[内核](/gpu-glossary/device-software/kernel)库，比如用于线性代数的
[cuBLAS](/gpu-glossary/host-software/cublas)、用于深度神经网络的
[cuDNN](/gpu-glossary/host-software/cudnn)，以及用于自行组合此类内核的工具，比如
[CUTLASS](/gpu-glossary/host-software/cutlass) 和
[CuTe DSL](/gpu-glossary/host-software/cute-dsl)。
