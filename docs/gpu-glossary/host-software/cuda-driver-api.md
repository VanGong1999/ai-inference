---
title: 什么是 CUDA 驱动 API？
---

[CUDA 驱动 API](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) 是 NVIDIA
CUDA 驱动的用户态组件。它提供了 C 标准库用户所熟悉的工具，例如用于在 GPU 设备上
分配[内存](/gpu-glossary/device-software/global-memory)的 `cuMalloc` 函数。

![CUDA 工具包。CUDA 驱动 API 位于应用程序或其他工具包组件与 GPU 之间。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

很少有 CUDA 程序会直接使用 CUDA 驱动 API 编写，它们转而使用
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)。详见 CUDA 驱动 API
文档的[这一节](https://docs.nvidia.com/cuda/cuda-driver-api/driver-vs-runtime-api.html#driver-vs-runtime-api)。

CUDA 驱动 API 一般不做静态链接，而是动态链接，在 Linux 系统上通常名为
[libcuda.so](/gpu-glossary/host-software/libcuda)。

CUDA 驱动 API 具有二进制兼容性：针对旧版本 CUDA 驱动 API 编译的应用，可以在装有
更新版本 CUDA 驱动 API 的系统上运行。也就是说，操作系统的二进制加载器可能会加载
较新版本的 CUDA 驱动 API，而程序的功能保持不变。

关于分发 [CUDA C/C++](/gpu-glossary/host-software/cuda-c) 应用的细节，请参阅 NVIDIA
的 [CUDA C/C++ 最佳实践指南](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide)。

CUDA 驱动 API 是闭源的。你可以在
[这里](https://docs.nvidia.com/cuda/cuda-driver-api/index.html)找到它的文档。

虽然这些项目并不常用，但也有一些项目试图提供或使用 CUDA 驱动 API 的开源替代方案，
例如 [LibreCuda](https://github.com/mikex86/LibreCuda) 和
[tinygrad](https://github.com/tinygrad)。详情请参阅
[它们的源代码](https://github.com/tinygrad/tinygrad/blob/77f7ddf62a78218bee7b4f7b9ff925a0e581fcad/tinygrad/runtime/ops_nv.py)。
