---
title: 什么是 warpgroup？
---

warpgroup 是一组四个连续的 [warp](/gpu-glossary/device-software/warp)，其中第一个 warp
的 warp-rank 是 4 的倍数。

在发射 warpgroup 级别的指令时，我们会协调 128 个
[线程](/gpu-glossary/device-software/thread)——每个 warpgroup 4 个 warp × 每个 warp
32 个线程。以更大的粒度工作可以省去显式的 warp 间同步，并让每条指令处理更大的问题
规模，尤其是更大的矩阵乘法。更大的矩阵乘法更容易把近期数据中心 GPU 的
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)那巨大的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)跑满。

warpgroup 是在 NVIDIA 的 Hopper
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
中引入的，在那里它们被用于支持 warpgroup 级别的矩阵乘法，例如 `wgmma.mma_async`。
深入了解可参见 [Colfax 的这篇博客](https://research.colfax-intl.com/cutlass-tutorial-wgmma-hopper/)。
在高性能 Hopper 和 Blackwell [内核](/gpu-glossary/device-software/kernel)的流水线组件
组织中，warpgroup 也扮演着重要角色，比如
[Flash Attention 4](https://modal.com/blog/reverse-engineer-flash-attention-4)。

在[并行线程执行（PTX）](/gpu-glossary/device-software/parallel-thread-execution) IR 中，
一个 warp 的 warp-rank 为：

```cpp
int linearIdx = (%tid.x + %tid.y * %ntid.x  + %tid.z * %ntid.x * %ntid.y);
int warpRank = linearIdx / 32;
```

其中 `tid` 是线程索引，通过特殊的 PTX
[寄存器](/gpu-glossary/device-software/registers)访问。

因此，对于一次包含 8 个 warp 的发射，合法的 warpgroup 为：

- **Warpgroup 0**：warp-rank 为 0、1、2 和 3
- **Warpgroup 1**：warp-rank 为 4、5、6 和 7。

据我们所知，warp-rank 对齐这一限制的用意尚未被记录在案。但近期数据中心 GPU 的
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)似乎包含四个
（未命名的）子单元，每个都有自己的
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)和 Tensor Core。
