---
title: 什么是特殊功能单元？
abbreviation: SFU
---

[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
特殊功能单元（SFU）加速某些算术运算。

![H100 SM 的内部架构。特殊功能单元以粉色显示，[加载/存储单元](/gpu-glossary/device-hardware/load-store-unit) 同样如此。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

对神经网络工作负载而言，值得注意的是超越函数运算，比如 `exp`、`sin` 和 `cos`。

与 SFU 相关的[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)
指令通常以 `MUFU` 开头：`MUFU.SQRT`、`MUFU.EX2`。请看
[这个 Godbolt 链接](https://godbolt.org/z/WGh3rPe83)，其中有使用 `MUFU.EX2` 指令
在 [CUDA C++](/gpu-glossary/host-software/cuda-c) 中实现 `expf` 内建函数的示例
汇编。
