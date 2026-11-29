---
title: 什么是计算能力？
---

[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution)指令集中的指令只与特定的物理 GPU 兼容。用来把物理 GPU 的细节从指令集和[编译器](/gpu-glossary/host-software/nvcc)中抽象出来的版本系统称为“计算能力”。

大多数计算能力版本号由两部分组成：主版本号和次版本号。NVIDIA 承诺按照[洋葱层](https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target)模型，在主版本和次版本两个维度上都提供向前兼容性（旧的 [PTX](/gpu-glossary/device-software/parallel-thread-execution)代码可以在新的 GPU 上运行）。

从 Hopper 开始，NVIDIA 引入了额外的版本后缀，即 `9.0a` 中的 `a`，它包含一些偏离洋葱模型的特性：即使在同一主版本内，其未来兼容性也无法保证。

从 Blackwell 开始，NVIDIA 又引入了另一种版本后缀，即 `10.0f` 中的 `f`，它同样偏离洋葱模型，并且更接近 [SemVer](https://semver.org/)：跨次版本保证兼容，但不保证跨主版本兼容。

编译 [PTX](/gpu-glossary/device-software/parallel-thread-execution)时的目标计算能力可以在调用 `nvcc`（[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）时指定。默认情况下，编译器还会针对匹配的[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)生成经过优化的 [SASS](/gpu-glossary/device-software/streaming-assembler)。[`nvcc`](/gpu-glossary/host-software/nvcc)的[文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#virtual-architectures)把计算能力称为“虚拟 GPU 架构”，与之相对的是由 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本所表达的“物理 GPU 架构”。

每个计算能力版本的技术规格可以在 [NVIDIA CUDA C 编程指南的计算能力章节](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)中找到。
