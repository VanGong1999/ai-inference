---
title: 什么是 NVIDIA Nsight Systems？
---

NVIDIA Nsight Systems 是一款面向
[CUDA C++](/gpu-glossary/host-software/cuda-c) 程序的性能调试工具。它在图形界面中
集成了性能分析（profiling）、跟踪（tracing）和系统专家分析。

没有人会一觉醒来就说：“今天我要用一套专有的软件栈，在一块难用又昂贵的硬件上
写一个程序。”相反，只有当普通计算硬件的性能不足以解决某个计算问题时，人们
才会选择 GPU。因此，[几乎所有 GPU 程序都对性能敏感](/gpu-glossary/perf)，
而 Nsight Systems 或其他构建在
[CUDA 性能分析工具接口（CUPTI）](/gpu-glossary/host-software/cupti)之上的工具
所支持的性能调试工作流，就成了至关重要的一环。

你可以在[这里](https://docs.nvidia.com/nsight-systems/index.html)找到它的文档，
但[观看别人使用这个工具](https://www.youtube.com/watch?v=dUDGO66IadU)通常更有帮助。
关于如何在 Modal 上分析 GPU 应用的细节，请参阅
[我们的文档](https://modal.com/docs/examples/torch_profiling)。
