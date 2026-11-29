---
title: 什么是 NVIDIA CUDA 编译器驱动？
abbreviation: nvcc
---

NVIDIA CUDA 编译器驱动是用于编译
[CUDA C/C++](/gpu-glossary/host-software/cuda-c) 程序的工具链。它输出符合主机 ABI
的二进制可执行文件，其中包含 [PTX](/gpu-glossary/device-software/parallel-thread-execution)
和/或 [SASS](/gpu-glossary/device-software/streaming-assembler)，用于在 GPU 上执行——
这就是所谓的“fat binary”。这些二进制文件可以用检查其他二进制文件时所用的
同样工具来检视，比如 Linux 上的 `readelf`，此外还可以用专门的
[CUDA 二进制工具](/gpu-glossary/host-software/cuda-binary-utilities)来操作。

其中包含的 [PTX](/gpu-glossary/device-software/parallel-thread-execution) 代码
的版本由[计算能力](/gpu-glossary/device-software/compute-capability)决定，
通过向 `--gpu-architecture` 或 `--gpu-code` 选项传入 `compute_XYz` 值来配置。

其中包含的 [SASS](/gpu-glossary/device-software/streaming-assembler) 代码的
版本由 [SM 架构版本](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)决定，
同样通过向 `--gpu-architecture` 或 `--gpu-code` 选项传入 `sm_XYz` 值来配置。
向 `--gpu-code` 传入 `compute_XYz` 还会触发生成与
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 版本相同的
[SASS](/gpu-glossary/device-software/streaming-assembler) 代码。

主机/CPU 代码的编译使用主机系统的编译器驱动完成，比如 `gcc` 编译器驱动。
请注意，编译器驱动不要与硬件驱动（比如
[NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)）相混淆。

`nvcc` 的文档可以在[这里](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
找到。
