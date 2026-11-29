---
title: 什么是内存带宽？
---

内存带宽是数据在
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)不同层级之间传输的
最大速率。

它代表以字节每秒衡量的数据搬运可达吞吐量的理论上限。它决定了硬件的
[Roofline 模型](/gpu-glossary/perf/roofline-model)中“内存屋顶”的斜率。

一个完整系统中存在许多内存带宽——[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)
的每一层之间各有一个。

最重要的是 [GPU 内存](/gpu-glossary/device-hardware/gpu-ram)与
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[寄存器堆](/gpu-glossary/device-hardware/register-file)之间的带宽，
因为大多数[内核](/gpu-glossary/device-software/kernel)的
[工作集](https://en.wikipedia.org/wiki/Working_set_size)只能放进
[GPU 内存](/gpu-glossary/device-software/memory-hierarchy)，而放不进
[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中更高的层级。
正因如此，在 GPU [内核](/gpu-glossary/device-software/kernel)性能的
[Roofline 建模](/gpu-glossary/perf/roofline-model)中，所用的主要就是这一带宽。

当代 GPU 的内存带宽以每秒 TB 计量。例如，
[B200 GPU](https://modal.com/blog/introducing-b200-h200)与其 HBM3e 内存之间的
（双向）内存带宽为 8 TB/s。这远低于这些 GPU 中
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，从而使得
[脊点](/gpu-glossary/perf/roofline-model)处的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)更高。

下表列出了 NVIDIA 数据中心 GPU 从 Ampere 到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间的
代表性带宽数值。

| **系统（计算/内存）**                                                                                                                                           | **[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)（TFLOPs/s）** | **内存带宽（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | -------------------------------------------------------------:  | --------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                                                             | 2                | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                                                             | 3.35             | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                                                            | 8                | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                                                            | 3.35             | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                                                            | 8                | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                                                            | 8                | 1125                                                    |
