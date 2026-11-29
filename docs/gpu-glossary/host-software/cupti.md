---
title: 什么是 NVIDIA CUDA 性能分析工具接口？
abbreviation: CUPTI
---

NVIDIA CUDA 性能分析工具接口（CUPTI）提供了一组 API，用于分析 GPU 上
[CUDA C++](/gpu-glossary/host-software/cuda-c)、
[PTX](/gpu-glossary/device-software/parallel-thread-execution) 和
[SASS](/gpu-glossary/device-software/streaming-assembler) 代码的执行。关键在于，它
能在 CPU 主机与 GPU 设备之间同步时间戳。

例如，[NSight Systems Profiler](/gpu-glossary/host-software/nsight-systems) 和
[PyTorch Profiler](https://modal.com/docs/examples/torch_profiling) 都使用了 CUPTI 的
接口。

你可以在[这里](https://docs.nvidia.com/cupti/)找到它的文档。

关于对运行在 Modal 上的 GPU 应用使用性能分析工具的细节，请参阅
[我们文档中的这个示例](/docs/examples/torch_profiling)。
