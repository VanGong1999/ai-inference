---
title: 什么是 libcudart.so？
---

在 Linux 系统上，实现 [CUDA Runtime API](/gpu-glossary/host-software/cuda-runtime-api)
的二进制共享对象文件的常见名称。部署后的 CUDA 二进制文件通常会静态链接这个
文件，而基于 CUDA Toolkit 构建的库和框架（比如 PyTorch）则通常会动态加载它。
