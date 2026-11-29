---
title: 什么是流多处理器架构？
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)
以特定的“架构”版本号发布，该版本号定义了它们与
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)代码的
兼容性。

![采用“Hopper”SM90 架构的流多处理器。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

![采用最初的“Tesla”SM 架构的流多处理器。改编自 [Fabien Sanglard 的博客](https://fabiensanglard.net/cuda)](themed-image://tesla-sm.svg)

大多数 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本都有两个
组成部分：主版本号和次版本号。

主版本号几乎等同于 GPU 架构家族。例如，所有 `6.x` 版本的 SM 都属于 Pascal
架构。NVIDIA 的某些文档甚至
[直接如此宣称](https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/index.html)。
但举例来说，Ada GPU 的
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)架构版本是 `8.9`，
与 Ampere GPU 的主版本号相同。

编译 [SASS](/gpu-glossary/device-software/streaming-assembler)时可以指定目标
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)版本，方式是调用
`nvcc`，即 [NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)。跨主版本
的兼容性明确不保证。关于跨次版本兼容性的更多内容，请参阅
[nvcc](/gpu-glossary/host-software/nvcc)的
[文档](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list)。
