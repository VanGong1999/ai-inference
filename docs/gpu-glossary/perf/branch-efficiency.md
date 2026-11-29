---
title: 什么是分支效率？
---

分支效率衡量一个 [warp](/gpu-glossary/device-software/warp) 中的所有
[线程](/gpu-glossary/device-software/thread) 在遇到条件语句时，走同一条执行路径的
频率。

分支效率的计算方式是：统一的控制流决策数与所执行的分支指令总数之比。
控制流的一致性是在 [warp](/gpu-glossary/device-software/warp) 层面度量的，
因此分支效率表明不存在 [warp 分歧](/gpu-glossary/perf/warp-divergence)。

并非所有条件语句都会降低分支效率。多数[内核](https://godbolt.org/z/d1PsYYPnW)中
常见的“边界检查”片段

```cpp
int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
```

通常具有很高的分支效率，因为大多数
[warp](/gpu-glossary/device-software/warp)都由条件判断取值相同的
[线程](/gpu-glossary/device-software/thread)组成，只有一个
[warp](/gpu-glossary/device-software/warp)例外——它的
[线程](/gpu-glossary/device-software/thread)索引跨越了 `n` 的上下界。

CPU 同样关注分支行为的一致性，但它们主要关注的是随时间推移的分支行为一致性，
这是硬件控制的分支预测和推测执行的一部分。也就是说，当 CPU 内部的电路在程序
执行过程中多次遇到某个分支时不断积累关于它的数据，性能就应当有所改善。

GPU 关注的则是一致性在空间上的表现。也就是说，一致性是在
[warp](/gpu-glossary/device-software/warp)内部度量的，其中的
[线程](/gpu-glossary/device-software/thread)在时间上并发执行，但映射到不同的数据上；
当这些[线程](/gpu-glossary/device-software/thread)分支一致时，性能就会提升。
