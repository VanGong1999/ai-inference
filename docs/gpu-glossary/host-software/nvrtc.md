---
title: 什么是 NVIDIA 运行时编译器？
abbreviation: nvrtc
---

NVIDIA 运行时编译器（`nvrtc`）是用于 CUDA C 的运行时编译库。它把
[CUDA C++](/gpu-glossary/host-software/cuda-c) 编译为
[PTX](/gpu-glossary/device-software/parallel-thread-execution)，无需在另一个进程中
单独启动 [NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)（`nvcc`）。
一些库或框架会用它把生成的 C/C++ 代码映射为可在 GPU 上运行的
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 代码。

请注意，这份 [PTX](/gpu-glossary/device-software/parallel-thread-execution)
随后还会从
[PTX](/gpu-glossary/device-software/parallel-thread-execution) IR 进一步 JIT 编译为
[SASS 汇编](/gpu-glossary/device-software/streaming-assembler)。这一步由
[NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)完成，
与 NVRTC 所做的编译是不同的。出于向前兼容性的要求而包含
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 的 CUDA 二进制文件，
同样也会经过这一步编译。

NVRTC 是闭源的。你可以在[这里](https://docs.nvidia.com/cuda/nvrtc/index.html)
找到它的文档。
