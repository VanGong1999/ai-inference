---
title: 什么是 cuBLAS？
---

cuBLAS（CUDA Basic Linear Algebra Subroutines）是 NVIDIA 对
[Basic Linear Algebra Subprograms（BLAS）](https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms)
标准的高性能实现。它是一个专有软件库，为常见的线性代数运算提供高度优化的
[内核](/gpu-glossary/device-software/kernel)。

开发者不必从零开始编写并优化矩阵乘法之类的常见运算，只需从主机代码中调用
cuBLAS 函数即可。该库包含大量内核，每个内核都针对特定数据类型（如 FP32、
FP16）、矩阵尺寸以及
[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
做过专门调优。在运行时，cuBLAS 使用（未公开的）内部启发式算法选择性能最好的
内核及其最佳启动参数。因此，cuBLAS 已成为 NVIDIA GPU 上大多数
[高性能](/gpu-glossary/perf)数值计算的基石，并被 PyTorch 等深度学习框架广泛
用于加速其核心运算；此外还有 [cuDNN](/gpu-glossary/host-software/cudnn) 这样
更专用的[内核](/gpu-glossary/device-software/kernel)库。

使用 cuBLAS 时最常见的错误来源是矩阵的数据布局。由于历史原因，也为了与最初的
BLAS 标准（该标准最初用 Fortran 编写）保持兼容，cuBLAS 要求矩阵采用
[列主序](https://en.wikipedia.org/wiki/Row-_and_column-major_order)。这与 C、
C++ 和 Python 中常用的行主序恰好相反。此外，BLAS 函数不仅需要知道运算的规模
（如 `M`、`N`、`K`），还需要知道如何在内存中定位每一列的起点。这由前导维度
（如 `lda`）指定。前导维度就是相邻两列之间的跨度。当处理一个完整分配的矩阵时，
前导维度就是行数；但如果处理的是子矩阵，前导维度则是该子矩阵所属的更大父
矩阵的行数。

幸运的是，对于 GEMM 这类计算密集型内核，并不需要把矩阵从行主序重排为列主序。
相反，我们可以利用一个数学恒等式：如果 `C = A @ B`，那么
`C^T = B^T @ A^T`。关键在于，按行主序存储的矩阵与按列主序存储的转置矩阵具有
完全相同的内存布局。因此，如果把行主序矩阵 `A` 和 `B` 传给 cuBLAS，但在函数
调用中交换它们的顺序（同时交换对应的维度），cuBLAS 就会计算出 `C^T` 并以列主序
输出。这块内存按行主序解读时，恰好就是我们想要的矩阵 `C`。下面的函数演示了
这一技巧：

```cpp
#include <cublas_v2.h>

// 使用 cublasSgemm 在行主序矩阵上
// 执行单精度 C = alpha * A @ B + beta * C
void sgemm_row_major(cublasHandle_t handle, int M, int N, int K,
                     const float *alpha,
                     const float *A, const float *B,
                     const float *beta,
                     float *C) {

  // A 是 M x K（行主序），cuBLAS 将其视为 A^T（K x M，列主序），
  //   A^T 的前导维度是 K
  // B 是 K x N（行主序），cuBLAS 将其视为 B^T（N x K，列主序），
  //   B^T 的前导维度是 N
  // C 是 M x N（行主序），cuBLAS 将其视为 C^T（N x M，列主序），
  //   C^T 的前导维度是 N

  // 注意 A 和 B 交换了，M 和 N 也交换了
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
              N, M, K,
              alpha,
              B, N,  // B^T 的前导维度
              A, K,  // A^T 的前导维度
              beta,
              C, N); // C^T 的前导维度
}
```

这个示例的完整可运行版本可在
[Godbolt](https://godbolt.org/z/axzYb75ro) 上获取。

`CUBLAS_OP_N` 标志指示内核直接按给定的方式使用矩阵（从它自身的视角看，无需
额外进行转置运算）。

要使用 cuBLAS 库，必须将其链接进来（例如用
[nvcc](/gpu-glossary/host-software/nvcc) 编译时加上 `-lcublas` 标志）。它的函数
通过 `cublas_v2.h` 头文件对外暴露。

想了解更多关于 cuBLAS 的信息，请参阅
[cuBLAS 官方文档](https://docs.nvidia.com/cuda/cublas/)。
