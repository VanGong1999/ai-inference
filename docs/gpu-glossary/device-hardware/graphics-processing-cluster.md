---
title: 什么是图形/GPU 处理簇？
abbreviation: GPC
---

GPC 是
[纹理处理簇（TPC）](/gpu-glossary/device-hardware/texture-processing-cluster)
（其本身是
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
或 SM 的组合）加上一个光栅化引擎的集合。显然有些人把 NVIDIA GPU 用于图形
渲染，这时光栅化引擎就很重要。与此相关的是，这个缩写原本表示 Graphics
Processing Cluster，但现在（例如在
[NVIDIA CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)中）
扩展为“GPU Processing Cluster”。

自从引入
[计算能力](/gpu-glossary/device-software/compute-capability) 9.0 的 H100 等 GPU
以来，[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)的
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)中多出一层：由
[线程块](/gpu-glossary/device-software/thread-block)组成的“簇”，它们被调度到
同一个 GPC 上，正如一个
[线程块](/gpu-glossary/device-software/thread-block)的线程被调度到同一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)上一样，并且拥有
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中属于自己的一层
——分布式共享内存。此处我们不再展开讨论这一特性。
