---
title: 什么是 nvidia.ko？
---

`nvidia.ko` 是一个二进制[内核模块](https://wiki.archlinux.org/title/Kernel_module)文件，
是 Linux 上 [NVIDIA GPU 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)的核心。

与其他内核模块一样，它在特权模式下运行，并代表用户直接与硬件通信——
在本例中就是 GPU。

Linux Open GPU Kernel Module 是
[开源的](https://github.com/NVIDIA/open-gpu-kernel-modules)。
