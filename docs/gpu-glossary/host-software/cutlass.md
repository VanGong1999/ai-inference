---
title: 什么是 CUTLASS？
---

CUDA Templates for Linear Algebra Subroutines and Solvers（CUTLASS）是一组抽象，
用于在 [CUDA](/gpu-glossary/device-software/cuda-programming-model)
[内核](/gpu-glossary/device-software/kernel)中实现高性能线性代数。

与 [cuBLAS](/gpu-glossary/host-software/cublas) 一样，CUTLASS 的命名源自
[基础线性代数子程序（BLAS）](https://netlib.org/blas/blast-forum/) 标准，
该标准提供用于线性代数计算的底层例程。与 cuBLAS 不同，CUTLASS 是用于构建
内核的工具包，而不是一个可直接调用的例程库。CUTLASS 主要与 BLAS 层级中的
第三层——通用矩阵乘法（GEMM）——相关联。

正如其名称所示，CUTLASS 包含一组
[CUDA C++](/gpu-glossary/host-software/cuda-c) 模板抽象。
[模板](https://en.cppreference.com/cpp/language/templates)是 C++ 中
[参数化多态](https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/)的实现方式，
你可能在其他语言中以
[泛型](https://doc.rust-lang.org/rust-by-example/generics.html)的形式见过它。
多态函数只需编写一次，却可以作用于不同类型的输入。

现代 CUTLASS 的核心是 [CuTe](/gpu-glossary/host-software/cute) 库，
它定义了 `Layout` 和 `Tensor` 类型，用于可组合地描述和操作由
[数据](/gpu-glossary/device-software/memory-hierarchy)和
[线程](/gpu-glossary/device-software/thread-hierarchy)构成的张量。请勿将其与
[CuTe DSL](/gpu-glossary/host-software/cute-dsl) 混淆，后者通过 Python 中的
领域特定语言（DSL）来暴露 CuTe/CUTLASS 模板。

在 CuTe 之上，CUTLASS 提供一个仅含头文件的 CUDA C++ 库，可在三个层面上工作：
整个 `device`、单个
[`kernel`](/gpu-glossary/device-software/kernel)，或由
[线程](/gpu-glossary/device-software/thread)构成的 `collective`
（通常是[线程块](/gpu-glossary/device-software/thread-block)）。在 `collective`
层面，矩阵-矩阵乘法通常被拆分为“mainloop”和“epilogue”。mainloop 表达核心
算法，比如分块策略；epilogue 描述后处理步骤，比如应用缩放因子或标量非线性
函数（在神经网络中很常见）。

CUTLASS 非常常被用来编写性能最高的一批内核，尤其是运行在较新
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
硬件上的矩阵-矩阵乘法内核。要达到接近峰值的
[性能](/gpu-glossary/perf)，这些内核需要精心编程以充分利用
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)。

CUTLASS
[开源并可在 GitHub 上获取](https://github.com/nvidia/cutlass)。该库还包含许多
使用 CUTLASS 编写的、高性能的开源内核实现，这些实现在开源内核开发中经常被
当作参考。我们强烈推荐
[Colfax International 的 Jay Shah 撰写的热门教程](https://research.colfax-intl.com/)，
它们详细解释了 CUTLASS 的关键组件如何用于达到最大性能。不过请注意，
和大多数 C++ 模板元编程一样，CUTLASS 可不是给胆小鬼准备的！
