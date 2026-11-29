---
title: 什么叫做计算受限？
---

[内核](/gpu-glossary/device-software/kernel)处于计算受限状态时，其限制因素是
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)或
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)。

![在上面的 [Roofline 图](/gpu-glossary/perf/roofline-model)中，蓝线之下的
[内核](/gpu-glossary/device-software/kernel)处于计算受限状态。图示改编自
[Williams、Waterman 和 Patterson（2008）](https://people.eecs.berkeley.edu/~kubitron/cs252/handouts/papers/RooflineVyNoYellow.pdf)。](themed-image://roofline-model.svg)

计算受限的内核的特征是具有高
[算术强度](/gpu-glossary/perf/arithmetic-intensity)（每加载或存储一字节内存对应
大量算术运算）。[流水线利用率](/gpu-glossary/perf/pipe-utilization)是
计算受限内核的限制因素。

严格来说，计算受限只针对单个[内核](/gpu-glossary/device-software/kernel)定义，
是 [Roofline 模型](/gpu-glossary/perf/roofline-model)的一部分，但稍加引申，
它也可以推广到构成典型工作负载的多个
[内核](/gpu-glossary/device-software/kernel)。

大型扩散模型推理工作负载通常是计算受限的。当代大语言模型推理工作负载在批量
预填充/提示处理阶段常常是计算受限的，此时每个权重只需加载一次到
[共享内存](/gpu-glossary/device-software/shared-memory)，随后即可在多个 token 上复用。

让我们做一个简单的估算，其灵感来自
[kipperrii](https://twitter.com/kipperrii) 的
[Transformer 推理算术](https://kipp.ly/transformer-inference-arithmetic)框架：
计算受限的 Transformer 语言模型推理中，token 之间的最小延迟（token 间延迟，
即每个输出 token 的时间）是多少。假设模型有 5000 亿个参数，以 16 位精度存储，
总计 1 TB。每个 batch 元素大约执行一万亿次浮点运算（每个参数一次乘法、
一次累加）。在一款 16 位矩阵运算
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)为每秒一 petaFLOP 的 GPU 上运行，
在计算受限的假设下，token 之间的最小延迟为每个 batch 元素一毫秒。

请注意，要让这块 GPU 在批大小为 1 时仍处于计算受限状态，它需要
1 PB/s 的[内存带宽](/gpu-glossary/perf/memory-bandwidth)（这样才能在一毫秒内加载
全部 1 TB 的权重）。当代[内存带宽](/gpu-glossary/perf/memory-bandwidth)处于
TB/s 量级，因此需要数百个输入组成的批次，才能提供足够的
[算术强度](/gpu-glossary/perf/arithmetic-intensity)使执行处于计算受限状态。

关于 LLM 推理的更多内容，请参阅我们的
[LLM 工程师年鉴](https://modal.com/llm-almanac/summary)。
