---
title: 什么叫做访存受限？
---

[内核](/gpu-glossary/device-software/kernel)处于访存受限状态时，其限制因素是 GPU 的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

![Roofline 图（如上图所示）有助于判断程序的性能瓶颈究竟是算力、内存带宽，
还是其他因素。图示改编自
[Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

具体来说，它们受限于
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)与
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)的
[L1 数据缓存](/gpu-glossary/device-hardware/l1-data-cache)之间的
[带宽](/gpu-glossary/perf/memory-bandwidth)，因为人们关注的 GPU 性能问题
通常具有远大于[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)任何
更高层级的[工作集大小](https://en.wikipedia.org/wiki/Working_set_size)。

相对于其 [Roofline 模型](/gpu-glossary/perf/roofline-model)的脊点，访存受限的
内核具有较低的[算术强度](/gpu-glossary/perf/arithmetic-intensity)（每移动一字节
对应的运算次数更少）。

严格来说，访存受限只针对单个[内核](/gpu-glossary/device-software/kernel)定义，
是 [Roofline 模型](/gpu-glossary/perf/roofline-model)的一部分，但稍加引申，
它也可以推广到构成典型工作负载的多个
[内核](/gpu-glossary/device-software/kernel)。

当代大语言模型推理工作负载在解码/输出生成阶段常常是访存受限的，此时权重
必须在每次前向传播中加载一次。这每个输出 token 发生一次，除非使用多 token
预测或推测解码；这使得计算访存受限的 Transformer 大语言模型推理中
token 之间的最小延迟（token 间延迟，即每个输出 token 的时间）变得很容易。

假设模型有 5000 亿个参数，以 16 位精度存储，总计 1 TB。如果我们在单块
[内存带宽](/gpu-glossary/perf/memory-bandwidth)为 10 TB/s 的 GPU 上运行推理，
每 100 毫秒就能加载一次权重，这就为我们的 token 间延迟设定了一个下界。
通过把多个输入批处理在一起，我们可以线性地提高每个已加载参数所完成的浮点
运算次数（即[算术强度](/gpu-glossary/perf/arithmetic-intensity)），原则上
最多提升到[计算受限](/gpu-glossary/perf/compute-bound)的程度，
且不引入任何额外延迟，这意味着吞吐量随批大小线性提升。

关于 LLM 推理的更多内容，请参阅我们的
[LLM 工程师年鉴](https://modal.com/llm-almanac/summary)。
