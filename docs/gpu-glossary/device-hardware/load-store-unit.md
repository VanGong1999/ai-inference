---
title: 什么是加载/存储单元？
abbreviation: LSU
---

加载/存储单元（LSU）把加载或存储数据的请求派发到 GPU 的内存子系统。

![H100 SM 的内部架构。加载/存储单元以粉色显示，[特殊功能单元](/gpu-glossary/device-hardware/special-function-unit) 同样如此。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

对
[CUDA 程序员](/gpu-glossary/host-software/cuda-software-platform)来说最重要的是，
它们直接与
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)片上 SRAM
中的 [L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)交互，并间接与
片外的设备内
[全局内存](/gpu-glossary/device-hardware/gpu-ram)交互，后者分别实现了
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)的最低和最高层级。
