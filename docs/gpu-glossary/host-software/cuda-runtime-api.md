---
title: 什么是 CUDA Runtime API？
---

CUDA Runtime API 封装了
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)，并为相同的函数提供
一套更高层的 API。

![CUDA 工具包。CUDA Runtime API 封装了 CUDA 驱动 API，使其更便于应用程序开发。改编自《Professional CUDA C Programming Guide》。](themed-image://cuda-toolkit.svg)

出于更好的易用性，通常优先选择它而非
[驱动 API](/gpu-glossary/host-software/cuda-driver-api)，不过在内核启动的控制和
上下文管理方面有一些小注意点。更多内容请参阅 CUDA Runtime API 文档的
[这一节](https://docs.nvidia.com/cuda/cuda-runtime-api/driver-vs-runtime-api.html#driver-vs-runtime-api)。

根据 [NVIDIA CUDA 工具包 EULA 的附件 A](https://docs.nvidia.com/cuda/eula/index.html#attachment-a)，
Runtime API 可以静态链接，但并非必须如此。用于动态链接的共享对象文件在 Linux 系统上
通常名为 [libcudart.so](/gpu-glossary/host-software/libcudart)。

CUDA Runtime API 是闭源的。你可以在
[这里](https://docs.nvidia.com/cuda/cuda-runtime-api/index.html)找到它的文档。
