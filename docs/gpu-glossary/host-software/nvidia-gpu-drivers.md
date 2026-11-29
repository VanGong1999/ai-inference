---
title: 什么是 NVIDIA GPU 驱动？
---

NVIDIA GPU 驱动充当主机程序或主机操作系统与 GPU 设备之间的中介。应用程序访问
GPU 驱动的主要接口，按顺序依次是
[CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api) 和
[CUDA 驱动 API](/gpu-glossary/host-software/cuda-driver-api)。

![CUDA Toolkit。NVIDIA GPU 驱动是唯一直接与 GPU 通信的组件。改编自《*Professional CUDA C Programming Guide*》。](themed-image://cuda-toolkit.svg)

NVIDIA 已经为其 Linux Open GPU
[内核模块（Kernel Module）](/gpu-glossary/host-software/nvidia-ko)发布了
[源代码](https://github.com/NVIDIA/open-gpu-kernel-modules)。
