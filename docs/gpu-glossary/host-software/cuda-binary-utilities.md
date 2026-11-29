---
title: 什么是 CUDA 二进制工具？
---

CUDA 二进制工具是一组用于检查二进制文件内容的工具，比如 `nvcc`（即
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）输出的二进制文件。

其中一个工具 `cuobjdump` 可用于检查和操作整个主机二进制文件的内容，或者操作
通常嵌入在这些二进制文件中的 CUDA 专用 `cubin` 文件。

另一个工具 `nvidisasm` 用于操作 `cubin` 文件。它可以提取
[SASS 汇编器](/gpu-glossary/device-software/streaming-assembler)输出并进行操作，
例如构建控制流图、把汇编指令映射到 CUDA 程序文件中的行。

你可以在[这里](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)找到
它们的文档。
