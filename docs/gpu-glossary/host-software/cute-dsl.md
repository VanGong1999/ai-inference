---
title: 什么是 CuTe DSL？
---

CuTe DSL 是一门基于 Python 的领域特定语言（DSL），用于以高性能和高开发效率编写
并动态编译[内核](/gpu-glossary/device-software/kernel)。

CuTe DSL 是 [CUTLASS](/gpu-glossary/host-software/cutlass) 的一部分，后者是一组
[CUDA C++](/gpu-glossary/host-software/cuda-c) 模板和 DSL。与
[cuBLAS](/gpu-glossary/host-software/cublas) 或
[cuDNN](/gpu-glossary/host-software/cudnn) 提供可直接调用的现成内核来应对常见运算
不同，CUTLASS 技术栈提供的是用于可组合地定义高性能内核的工具。

CuTe DSL 的核心抽象包括布局、张量、硬件原子和分块运算。布局描述数据在内存中以及
跨线程的组织方式。张量把数据指针或迭代器与布局元数据结合起来。原子表示矩阵乘加
（MMA）、内存复制等基本硬件运算。分块运算描述原子如何跨
[线程块](/gpu-glossary/device-software/thread-block)和
[warp](/gpu-glossary/device-software/warp)应用。底层细节请参阅
[CuTe](/gpu-glossary/host-software/cute)。

从 Python 启动 CuTe DSL 内核时，Python 程序会调用一个 `@cute.jit` 函数，而该函数
又会启动一个 `@cute.kernel` 函数。

`@cute.jit` 装饰器声明一个经 JIT 编译的函数，可以从 Python 或其他 CuTe DSL 函数
中调用。`@cute.kernel` 装饰器定义一个 GPU 内核函数，可以由 `@cute.jit` 函数启动。
Python 代码不能直接调用 `@cute.kernel` 函数。

例如，我们来看一个朴素的（未优化的）CuTe DSL 内核，它对两个一维张量做逐元素相加
——这是 GPU 编程的“你好世界”，可以追溯到
[Ian Buck 的 Brook 框架](https://graphics.stanford.edu/papers/brookgpu/brookgpu.pdf)，
它先于并启发了
[CUDA](/gpu-glossary/device-software/cuda-programming-model)。你可以编辑这个内核，并
使用[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-Vnwf5bQck2WSSETJUPk2UD)
在一块 B200 GPU 上运行它。

```python
import cutlass.cute as cute
import torch

Tensor = cute.Tensor | torch.Tensor


@cute.kernel
def elem_add_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    block_x, _, _ = cute.arch.block_idx()
    block_dim_x, _, _ = cute.arch.block_dim()
    thread_x, _, _ = cute.arch.thread_idx()

    i = block_x * block_dim_x + thread_x

    if i < out.shape[0]:
        out[i] = a[i] + b[i]


@cute.jit
def elem_add(a: Tensor, b: Tensor, out: Tensor):
    n = out.shape[0]
    threads_per_block = 128
    blocks = (n + threads_per_block - 1) // threads_per_block

    elem_add_kernel(a, b, out).launch(
        grid=(blocks, 1, 1),
        block=(threads_per_block, 1, 1),
    )
```

`elem_add_kernel` 函数就是[内核](/gpu-glossary/device-software/kernel)。每个
[线程](/gpu-glossary/device-software/thread)计算一个输出元素。全局元素索引 `i` 由
[线程块](/gpu-glossary/device-software/thread-block)索引、块内线程数以及块内线程
索引计算得到：

```python
i = block_x * block_dim_x + thread_x
```

`elem_add` 函数计算出覆盖输出张量所需的线程块数量，并以一维的
[线程块网格](/gpu-glossary/device-software/thread-block-grid)启动该内核。

这个示例是用于教学的，并未做优化。即便如此，它展示了一个很好的基础访问模式：相邻
线程读取 `a` 和 `b` 中相邻的元素，然后写入 `out` 中相邻的元素。这正是对
[全局内存](/gpu-glossary/device-software/global-memory)进行内存合并访问所需的模式；
参见[内存合并访问](/gpu-glossary/perf/memory-coalescing)。

布局方面的考量是 CuTe DSL 有助于编写高性能内核的原因之一。围绕
[性能](/gpu-glossary/perf)做工程设计并不容易，因为内核必须与硬件紧密映射：哪些
线程处理哪些数据、内存如何访问、工作如何分块，以及生成的代码应使用哪些硬件运算。
CuTe DSL 允许程序员显式地表达这些映射，同时在不同形状和
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间
复用大量相同的内核代码。

对来自其他领域、专注性能的工程师来说，这可能会让人意外——一个用 Python 这样的
解释型语言编写的程序，怎么可能与用编译型语言编写的程序竞争？

答案是，CuTe DSL 内核会进行即时（JIT）编译。Python 源代码被转换为抽象语法树
（AST），用代理参数进行追踪，然后被编译。请注意，JIT 编译的代码只支持 Python
语义的一个子集。

截至撰稿时，在 CUTLASS 4.x 中，编译栈会依次经过
[多级中间表示（MLIR）](https://mlir.llvm.org/)、[PTX](/gpu-glossary/device-software/parallel-thread-execution)
IR，最终生成面向具体设备的 [SASS](/gpu-glossary/device-software/streaming-assembler)，
然后才会执行。

以 [FlashAttention-4](https://arxiv.org/abs/2603.05451) 内核为例。我们对这份开源代码
的[剖析文章](https://modal.com/blog/reverse-engineer-flash-attention-4)详细讲解了它如何
利用流水线化的 warp 特化、[Tensor Core](/gpu-glossary/device-hardware/tensor-core)
运算，以及 [Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)和
[Tensor 内存加速器](/gpu-glossary/device-hardware/tensor-memory-accelerator)运算，
直接从 CuTe DSL 达到最先进的性能。

想了解更多关于 CuTe DSL 的细节，请参阅 NVIDIA 的
[CuTe DSL 文档](https://docs.nvidia.com/cutlass/4.4.2/media/docs/pythonDSL/cute_dsl.html)
和 [CuTe DSL 概览博客](https://developer.nvidia.com/blog/achieve-cutlass-c-performance-with-python-apis-using-cute-dsl/)。
