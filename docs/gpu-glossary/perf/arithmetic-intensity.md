---
title: 什么是算术强度？
---

算术强度是[内核](/gpu-glossary/device-software/kernel)中算术运算与内存运算
之比。

![在 [Roofline 模型](/gpu-glossary/perf/roofline-model) 中，运算强度/算术强度
绘于横轴。图示改编自 [Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

高算术强度意味着一个
[内核](/gpu-glossary/device-software/kernel)每加载一字节就执行大量算术运算。
由于现代 GPU 的[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)与
[内存带宽](/gpu-glossary/perf/memory-bandwidth)之间比例悬殊，最高效的内核都具有
高算术强度。这意味着在缓解内存[瓶颈](/gpu-glossary/perf/performance-bottleneck)时，
我们往往能把工作从内存子系统转移到计算子系统，从而节省
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，但会增加算术单元的负载。

例如，在[全局内存](/gpu-glossary/device-software/global-memory)中压缩数据可以减少
内存流量，因为需要传输的字节数更少，但计算单元必须执行额外的解压操作。
如果此前我们受限于内存[瓶颈](/gpu-glossary/perf/performance-bottleneck)，这就能
提升性能。它同时也提高了 FLOPs 与移动字节数之比，即提高了算术强度。

再举一个例子，[反向传播算法](https://www.nature.com/articles/323533a0)会创建
生命周期较长的中间结果（激活值），通常必须在前向传播期间存入
[全局内存](/gpu-glossary/device-software/global-memory)，然后在反向传播期间取回。
在某些情况下，只存储这些中间结果中的一部分、然后重新计算其余部分（一种称为
[梯度检查点](https://arxiv.org/abs/1604.06174)的技术）会更快，
这会提高算术强度。

由于不同算法本质上具有不同的运算复杂度和内存复杂度，它们在算术强度上的
伸缩规律也天然不同。运算复杂度为 O(1)、内存复杂度为 O(N) 的算法，其算术强度
按 O(1/N) 伸缩；而运算复杂度为 O(N)、内存复杂度为 O(1) 的算法，其算术强度按
O(N) 伸缩。

| **内核**                | **FLOPs**        | **移动的字节数** | **算术强度**    | **算术强度伸缩性** |
| -----------------   | ----------:  | ----------:  | ---------:  | ------------:  |
| SAXPY y = ax + y    | 2N           | 12N          | 1/6         | O(1)           |
| 单精度实数 FFT      | 5/2 N log(N) | 16N          | 5/32 log(N) | O(log(N))      |
| SGEMM C = A @ B + C | 2N^3         | 16N^2        | N/8         | O(N)           |

值得注意的是，矩阵乘法在算术强度上呈线性伸缩，即为 O(N)；它在运算复杂度上
是 O(N^3)，在内存复杂度上是 O(N^2)。这种有利的伸缩规律使矩阵乘法的应用很容易
映射到面向算术强度的硬件上（参见[关于 Roofline 建模的文章](/gpu-glossary/perf/roofline-model)）。
这也是过去几十年里基于矩阵乘法的机器学习算法（如神经网络）取得成功的关键秘诀。

关于算术强度在 Transformer 神经网络所用的 Bahdanau 注意力中的应用讨论，
请参阅 Zadouri、Strauss 和 Dao 的[这篇论文](https://arxiv.org/abs/2505.21487)。

使工作处于[计算受限](/gpu-glossary/perf/compute-bound)状态（即越过
[Roofline 模型](/gpu-glossary/perf/roofline-model)的脊点）所需的最低算术强度，
是系统的固定参数，因此只需推导一次。下表列出了近期 NVIDIA 数据中心 GPU 的
脊点算术强度。可以看到，从 Ampere 到 Hopper 再到 Blackwell
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)，
最高脊点有所提升。

| **系统（计算/内存）**                                                                                                                                           | **[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)（TFLOPs/s）** | **[内存带宽](/gpu-glossary/perf/memory-bandwidth)（TB/s）** | **[脊点](/gpu-glossary/perf/roofline-model)（FLOPs/byte）** |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------   | -------------------------------------------------------------:  | -----------------------------------------------------:  | -----------------------------------------------------:  |
| [A100 80GB SXM BF16 TC / HBM2e](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf) | 312                                                             | 2                                                       | 156                                                     |
| [H100 SXM BF16 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                            | 989                                                             | 3.35                                                    | 295                                                     |
| [B200 BF16 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                   | 2250                                                            | 8                                                       | 281                                                     |
| [H100 SXM FP8 TC / HBM3](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306)                                                             | 1979                                                            | 3.35                                                    | 592                                                     |
| [B200 FP8 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 4500                                                            | 8                                                       | 562                                                     |
| [B200 FP4 TC / HBM3e](https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet)                                                                    | 9000                                                            | 8                                                       | 1125                                                    |
