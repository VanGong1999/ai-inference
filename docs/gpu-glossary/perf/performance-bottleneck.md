---
title: 什么是性能瓶颈？
---

瓶子的瓶颈会限制液体倾倒的速度；同样地，系统中隐喻意义上的性能瓶颈会限制任务
完成的速度。

![[Roofline 图](/gpu-glossary/perf/roofline-model)这样的图用于快速识别面向吞吐量的系统中的
性能瓶颈。改编自 [Williams、Waterman 与 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

瓶颈是性能优化的目标。教科书式的优化方法是：

- 确定瓶颈，
- 提升瓶颈，直到它不再是瓶颈，然后
- 在新的瓶颈上重复上述过程。

这种方法在诸如 Eliyahu Goldratt 的
["Theory of Constraints"（约束理论）](https://en.wikipedia.org/wiki/Theory_of_constraints)中被形式化，
该理论帮助
[将丰田的生产制造方法传遍全球制造企业](https://www.leanproduction.com/theory-of-constraints/)，
[并进而传入软件工程与运维领域](https://youtu.be/1jU7iUr-0xE)。

在[这场为 Jane Street 做的演讲](https://youtu.be/139UPjoq7Kw?t=1229)中，Horace He
把运行在 GPU 上的程序的[内核](/gpu-glossary/device-software/kernel)所做的工作
分为三类：

- 计算（在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
  [Tensor Core](/gpu-glossary/device-hardware/tensor-core)上运行浮点运算）
- 内存（在系统的[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)中搬运数据）
- 开销（其他一切）

因此，对于 GPU [内核](/gpu-glossary/device-software/kernel)而言，性能瓶颈
主要\*分为三类：

- [计算受限](/gpu-glossary/perf/compute-bound)的
  [内核](/gpu-glossary/device-software/kernel)，受限于计算单元的
  [算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，比如大规模的矩阵-矩阵乘法；
- [访存受限](/gpu-glossary/perf/memory-bound)的
  [内核](/gpu-glossary/device-software/kernel)，受限于
  [内存子系统的带宽](/gpu-glossary/perf/memory-bandwidth)，比如大规模的向量-向量乘法；以及
- [开销受限](/gpu-glossary/perf/overhead)的
  [内核](/gpu-glossary/device-software/kernel)，受限于延迟，比如小规模的数组运算。

[Roofline 模型](/gpu-glossary/perf/roofline-model)分析有助于快速判断一个程序的性能
究竟是受限于计算/[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)，还是
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

<small>当然，_任何_资源都可能成为瓶颈。例如，功率输入和热量输出确实会让某些 GPU 的
性能低于其理论最大值。参见
[NVIDIA 的这篇文章](https://developer.nvidia.com/blog/nvidia-sets-new-generative-ai-performance-and-scale-records-in-mlperf-training-v4-0/)，
它解释了通过把功率从 L2 缓存重新分配到
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)
带来 4% 端到端性能提升的做法；以及
[Horace He 的这篇文章](https://www.thonking.ai/p/strangely-matrix-multiplications)，
它指出矩阵乘法性能会因晶体管开关所需的功率量而随输入数据变化。但计算和内存是
最重要、也是最常见的瓶颈资源。</small>
