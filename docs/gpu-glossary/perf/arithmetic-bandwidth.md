---
title: 什么是算术带宽？
---

算术带宽是系统执行算术工作所能达到的
[峰值速率](/gpu-glossary/perf/peak-rate)。

它代表算术运算每秒可达吞吐量的理论上限。它决定了硬件的
[Roofline 模型](/gpu-glossary/perf/roofline-model)中“计算屋顶”的高度。

一个完整系统中存在许多算术带宽——每一组为执行算术运算提供带宽的硬件单元
各对应一个。

在许多 GPU 上，最重要的算术带宽是
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)进行浮点算术的带宽。
GPU 的浮点运算带宽通常高于整数运算带宽，而
[统一计算设备架构（CUDA）](/gpu-glossary/device-hardware/cuda-device-architecture)
的关键之处在于，[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)及其配套系统
为 GPU 应用提供了统一的计算接口（不同于以往的 GPU 架构）。

但在近期的 GPU 上，架构的这种统一性因
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的引入而被削弱：
Tensor Core 只执行矩阵乘法运算，但其算术带宽远高于
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)——[Tensor Core](/gpu-glossary/device-hardware/tensor-core)
与 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core) 之间 100:1 的带宽比例是一个
很好的经验法则。这使得 [Tensor Core](/gpu-glossary/device-hardware/tensor-core)
的算术带宽对于想要最大化性能的[内核](/gpu-glossary/device-software/kernel)而言最为重要。

当代 GPU 的 [Tensor Core](/gpu-glossary/device-hardware/tensor-core) 算术带宽以
petaFLOPS（每秒数万亿次浮点运算）计。例如，
[B200 GPU](https://modal.com/blog/introducing-b200-h200) 在运行 4 位浮点矩阵乘法时
带宽可达九 PFLOPS。

下表列出了 NVIDIA 数据中心 GPU 从 Ampere 到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)之间的
代表性带宽数值。

| **系统（计算/内存）**                                                                                                                                           | **算术带宽（TFLOPs/s）** | **[内存带宽](/gpu-glossary/perf/memory-bandwidth)（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | ------------------:  | -----------------------------------------------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                  | 2                                                       | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                  | 3.35                                                    | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                 | 8                                                       | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                 | 3.35                                                    | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                 | 8                                                       | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                 | 8                                                       | 1125                                                    |
