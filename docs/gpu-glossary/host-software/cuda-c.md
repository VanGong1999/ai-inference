---
title: 什么是 CUDA C++ 编程语言？
---

CUDA C++ 是作为 C++ 编程语言的扩展，对
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model) 的一种实现。

CUDA C++ 在 C++ 之上增加了若干特性，以实现
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)，包括：

- 使用 **`__global__`** 进行[内核](/gpu-glossary/device-software/kernel)定义。CUDA
  [内核](/gpu-glossary/device-software/kernel)以 C++ 函数实现，它们接收指针
  参数、返回类型为 `void`，并用该关键字标注。
- 使用 **`<<<>>>`** 进行[内核](/gpu-glossary/device-software/kernel)启动。
  [内核](/gpu-glossary/device-software/kernel)通过三尖括号语法从 CPU 主机执行，
  该语法用于设置[线程块网格](/gpu-glossary/device-software/thread-block-grid)的维度。
- 使用 `shared` 关键字进行[共享内存](/gpu-glossary/device-software/shared-memory)分配、
  使用 `__syncthreads()` 内建函数进行**屏障同步**，以及使用 `blockDim` 和 `threadIdx`
  内建变量进行[线程块](/gpu-glossary/device-software/thread-block)和
  [线程](/gpu-glossary/device-software/thread)索引。

CUDA C++ 程序由主机 C/C++ 编译器驱动（如 `gcc`）与
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)（即 `nvcc`）共同编译。

关于如何在 [Modal](https://modal.com) 上使用 CUDA C++，请参阅
[这篇指南](https://modal.com/docs/guide/cuda)。
