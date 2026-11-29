---
title: 什么是 Roofline 模型？
---

Roofline 模型是一种简化的、可视化的性能模型，用于快速判断一个程序是受限于
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，还是受限于
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)。

![[位于脊点左侧的[内核](/gpu-glossary/device-software/kernel)[受限于内存子系统的带宽](/gpu-glossary/perf/memory-bound)，位于脊点右侧的[内核](/gpu-glossary/device-software/kernel)[受限于算术子系统的带宽](/gpu-glossary/perf/compute-bound)。本图改编自 [Williams、Waterman 与 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)，该论文首次提出了 Roofline 模型。](themed-image://roofline-model.svg)

在 Roofline 模型中，两个由硬件决定的"屋顶"为可能的性能设定了"天花板"：

- "计算屋顶"——目标硬件（[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
  [Tensor Core](/gpu-glossary/device-hardware/tensor-core)）的
  [峰值速率](/gpu-glossary/perf/peak-rate)，即
  [算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)
- "内存屋顶"——目标硬件的峰值内存吞吐量，即
  [内存带宽](/gpu-glossary/perf/memory-bandwidth)。

它们被可视化在一个平面上：x 轴是[算术强度](/gpu-glossary/perf/arithmetic-intensity)
（单位为每字节运算次数），y 轴是性能（单位为每秒运算次数）。"计算屋顶"是一条
高度等于[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的水平线。"内存屋顶"是一条
斜率等于[内存带宽](/gpu-glossary/perf/memory-bandwidth)的斜线。斜率是"纵向增量除以
横向增量"，因此这条线的单位是字节每秒（每秒运算次数除以每字节运算次数）。

某个具体[内核](/gpu-glossary/device-software/kernel)的 x 坐标能立即告诉你，它从根本上
是[计算受限](/gpu-glossary/perf/compute-bound)（位于平坦屋顶之下），还是
[访存受限](/gpu-glossary/perf/memory-bound)（位于斜屋顶之下）。由于
[开销](/gpu-glossary/perf/overhead)的影响，[内核](/gpu-glossary/device-software/kernel)很少会
真正贴上其中任何一条屋顶。

边界上的那个点，即斜屋顶与水平屋顶的交点，被称为"脊点"。它的 x 坐标是想要摆脱内存
[瓶颈](/gpu-glossary/perf/performance-bottleneck)所需的最小
[算术强度](/gpu-glossary/perf/arithmetic-intensity)。脊点越靠左的计算机系统越容易达到
最大性能，但内存相对于计算的扩展能力较差，这一状况总体上把各系统的脊点在时间推移中
推向了右侧。

计算屋顶和内存屋顶只需针对每个子系统推导一次（但要注意，它们因子系统而异，
不仅仅是因系统而异；[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的 FLOPS
比 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)要多）。

NVIDIA 的 NSight Compute 工具面向[内核](/gpu-glossary/device-software/kernel)性能工程，
会自动为所剖析的[内核](/gpu-glossary/device-software/kernel)执行 Roofline 分析。

Roofline 模型简单得有些出人意料。例如注意，图中任何地方都没有出现系统延迟，
只有带宽和吞吐量。它之所以简单，是因为它高度带有主观取舍；理解这些取舍及其理由，
正是理解 Roofline 的威力与正确用法的关键。

Roofline 模型由 Samuel Williams、Andrew Waterman 和 David Patterson 在
[这篇 2008 年的论文](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)中
提出。他们是在若干硬件扩展趋势的背景下提出该模型的，
这些趋势塑造了此后以及此前的系统架构。

第一，正如 Patterson 在一篇著名的 2004 年论文中单独指出的那样，
["延迟落后于带宽"](https://dl.acm.org/doi/pdf/10.1145/1022594.1022596)。更具体地说，
在计算、内存和存储等跨子系统中，延迟的线性改进在历史上总是伴随着带宽的
平方级改进。这预示着未来的系统将像 GPU 一样面向吞吐量。

第二，正如人们早就观察到的，计算子系统（如处理器核心）的性能扩展速度远快于
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)和
[DRAM](/gpu-glossary/device-hardware/gpu-ram)等内存子系统。这一现象在 1994 年由
Wulf 和 McKee 推广为["内存墙"](https://www.eecs.ucf.edu/~lboloni/Teaching/EEL5708_2006/slides/wulf94.pdf)。

最后，21 世纪初，[登纳德缩放](https://en.wikipedia.org/wiki/Dennard_scaling)
（即在功耗不变的前提下提高时钟频率）走到了尽头，主要原因是晶体管固定的漏电流，
这带来了功耗与散热方面的问题。此前，提高时钟频率让 CPU 等通用、面向延迟的系统
得以胜出于专用硬件。这一放缓并没有伴随
[摩尔定律](https://en.wikipedia.org/wiki/Moore%27s_law)（即每芯片晶体管数量增加）的
放缓。面对晶体管过剩而功率匮乏，架构上的解决方案是硬件专用化：把计算机拆分为
专注于完成不同任务的组件。一个有充分文献记载的例子是
[Pixel Visual Core](https://blog.google/products/pixel/pixel-visual-core-image-processing-and-machine-learning-pixel-2/)
图像协处理器，Hennessy 与 Patterson 的
[_Computer Architecture_](https://archive.org/details/computerarchitectureaquantitativeapproach6thedition/page/n13/mode/2up)
第六版第 7 章对其有详细讲解。

综合来看，这些趋势正确地提示作者：未来的系统将面向吞吐量，而且在各种带宽当中，
[内存子系统的带宽](/gpu-glossary/perf/memory-bandwidth)将是主要的
[性能瓶颈](/gpu-glossary/perf/performance-bottleneck)。因此，那些想要达到峰值性能的
系统应用，需要针对该硬件的专用操作具备很高的运算强度——对 GPU 而言，就是
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)，换句话说，就是非常大的矩阵乘法。
