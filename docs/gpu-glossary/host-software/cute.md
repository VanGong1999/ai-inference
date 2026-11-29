---
title: 什么是 CuTe？
---

CUDA Templates（CuTe）是 [CUTLASS](/gpu-glossary/host-software/cutlass) 中一个
仅含头文件的 [CUDA C++](/gpu-glossary/host-software/cuda-c) 库，用于描述和操作
由[数据](/gpu-glossary/device-software/memory-hierarchy)和
[线程](/gpu-glossary/device-software/thread-hierarchy)构成的张量。

顾名思义，CuTe 使用 CUDA C++
[模板](https://en.cppreference.com/cpp/language/templates)。模板是 C++ 中
[参数化多态](https://bartoszmilewski.com/2014/09/22/parametricity-money-for-nothing-and-theorems-for-free/)的实现方式，
你可能在其他语言中以
[泛型](https://doc.rust-lang.org/rust-by-example/generics.html)的形式见过它。
多态函数只需编写一次，却可以作用于不同类型的输入。请勿将 CuTe 与
[CuTe DSL](/gpu-glossary/host-software/cute-dsl) 混淆，后者通过 Python 中的
领域特定语言（DSL）来暴露 CuTe/CUTLASS。

CuTe 类型系统的核心是 `Layout`。`Layout` 描述了对 CuTe `Tensor` 的规则访问模式。
`Tensor` 将一个 `Layout` 与指向[内存](/gpu-glossary/device-software/memory-hierarchy)的指针组合在一起。
关键在于，这些 `Layout` 是可组合的——它们构成一个
[范畴](https://arxiv.org/abs/2601.05972)，并具有
[丰富的代数结构](https://arxiv.org/abs/2603.02298)，因而兼具表达力与结构性。
请注意，`Layout` 本身又由 `Shape` 和 `Stride` 元组组成，用于描述内存范围以及
如何遍历它们。

CuTe 利用类型系统编码关键的程序元数据，比如内存组织、跨步访问和分块，使得
[编译器](/gpu-glossary/host-software/nvcc)能够检查正确性的多个方面，
并在应用优化时保持各种不变量。这让
[内核](/gpu-glossary/device-software/kernel)可以实现非常高层次的元编程，
同时不牺牲性能。例如，同一个模板可以针对多种
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
编译出高度优化的内核。由于布局在编译期就已解析，内存访问不携带任何额外的
运行时开销，否则这点开销就足以毁掉[访存受限](/gpu-glossary/perf/memory-bound)负载的
[性能](/gpu-glossary/perf)。

想了解更多细节，请参阅 NVIDIA 的
[CuTe 文档](https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/cute/index.html)。

下面这个基于 CuTe 的矩阵转置内核，基于
[Colfax International 的这篇文章](https://research.colfax-intl.com/tutorial-matrix-transpose-in-cutlass/)中最初的“朴素”实现，
展示了 CuTe 的核心特性与类型——模板、形状、布局和张量。你可以通过
[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-owEUD0kdSVeL4KeEX5sjh1)
在 H100 上运行它。

```cpp
// CuTe 的一个技巧：仅用 Layout 就能转置一个行主序矩阵
template <typename T>
__global__ void transpose_kernel(const T* __restrict__ d_S,
                                 T* __restrict__ d_D,
                                 int M, int N)
{
    // 定义线程块所处理分块的 Shape
    using b = Int<32>;
    auto block_shape = make_shape(b{}, b{});

    // 定义输入/输出 Tensor 的 Shape
    auto tensor_shape = make_shape(M, N);

    // 定义输入与输出 Tensor 在全局内存中的 Layout
    auto gmemLayoutS  = make_layout(tensor_shape, GenRowMajor{}); // 输入：行主序
    auto gmemLayoutDT = make_layout(tensor_shape, GenColMajor{}); // 输出：列主序

    // 构造 Tensor
    auto tensor_S  = make_tensor(make_gmem_ptr(d_S), gmemLayoutS);
    auto tensor_DT = make_tensor(make_gmem_ptr(d_D), gmemLayoutDT);

    // 定义 Tensor 的分块方式（作为“Tensor 的 Tensor”）
    auto tiled_tensor_S  = tiled_divide(tensor_S,  block_shape);
    auto tiled_tensor_DT = tiled_divide(tensor_DT, block_shape);

    // 取出该线程块将要处理的分块
    auto tile_S  = tiled_tensor_S (make_coord(_, _), blockIdx.x, blockIdx.y);
    auto tile_DT = tiled_tensor_DT(make_coord(_, _), blockIdx.x, blockIdx.y);

    // 为线程块中的线程创建 Layout
    auto thr_layout = make_layout(
        make_shape(Int<8>{}, Int<32>{}),
        GenRowMajor{}
    );

    // 取出该线程将要处理的分块
    auto thr_tile_S  = local_partition(tile_S,  thr_layout, threadIdx.x);
    auto thr_tile_DT = local_partition(tile_DT, thr_layout, threadIdx.x);

    // 在寄存器内存中定义一个“Tensor”
    auto rmem = make_tensor_like<T>(thr_tile_S);

    // 将分块复制到寄存器
    copy(thr_tile_S, rmem);
    // 将分块从寄存器复制出来，就如同它是列主序一样
    copy(rmem, thr_tile_DT);
}
```
