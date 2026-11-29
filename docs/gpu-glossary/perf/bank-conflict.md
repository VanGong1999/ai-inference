---
title: 什么是 bank 冲突？
---

当一个 [warp](/gpu-glossary/device-software/warp) 中的多个
[线程](/gpu-glossary/device-software/thread) 同时请求
[共享内存](/gpu-glossary/device-software/shared-memory)中位于同一 bank
但地址不同的内存时，我们就说发生了 bank 冲突。

![当[线程](/gpu-glossary/device-software/thread)访问不同的
[共享内存](/gpu-glossary/device-software/shared-memory) bank 时，访问会被并行处理
（左）；当它们都访问同一个 bank 但地址不同时，访问会被串行化（右）。](themed-image://bank-conflict.svg)

发生 bank 冲突时，不同[线程](/gpu-glossary/device-software/thread)的访问会被串行化。
这会大幅降低内存吞吐量，即成倍降低，从而无法使
[内存带宽](/gpu-glossary/perf/memory-bandwidth)达到饱和。

与其他 SRAM 缓存存储器一样，
[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)中的
[共享内存](/gpu-glossary/device-software/shared-memory)被组织成称为“bank”的组。
这些 bank 可以被同时访问，从而提高带宽。

在 GPU 中共有 32 个 bank，每个 bank 宽 4 字节，连续的 32 位（不是 64 位；
GPU 的设计面向 32 位浮点数和整数）字映射到连续的 bank。

```
Address:  0x00  0x04  0x08  0x0C  0x10  0x14  0x18  0x1C  ...  0x7C
Bank:       0     1     2     3     4     5     6     7   ...    31

Address:  0x80  0x84  0x88  0x8C  0x90  0x94  0x98  0x9C  ...  0xFC

Bank:       0     1     2     3     4     5     6     7   ...    31
```

相差 32 × 4 = 128 字节的地址映射到同一个 bank。
[共享内存](/gpu-glossary/device-software/shared-memory)大致是千字节量级，
因此多个地址会映射到同一个 bank。

如果我们以连续方式访问共享内存中的数组元素，那么我们 [warp](/gpu-glossary/device-software/warp)
中的每个[线程](/gpu-glossary/device-software/thread)都会命中不同的 bank：

```cpp
__shared__ float data[1024];  // 共享内存中的数组

// 全部 32 个线程访问 data 的连续元素
int tid = threadIdx.x;
float value = data[tid];  // 地址低位：0x00, 0x04, 0x08, ...
```

全部 32 次访问在一次内存事务中完成，因为每个
[线程](/gpu-glossary/device-software/thread)都命中了不同的 bank。这在上面的图中
左侧有所描绘。

但假设我们希望[线程](/gpu-glossary/device-software/thread)访问行主序
[共享内存](/gpu-glossary/device-software/shared-memory)数组中的某一列，每行有 32
个元素，于是我们写成：

```cpp
float value = data[tid * 32];  // 地址低位：0x000, 0x080, 0x100 ...
// 回顾：浮点数宽度为 4 字节
```

如上面示意图右侧所示，所有访问都命中同一个 bank，即 Bank 0，因此必须串行化，
导致延迟增加 32 倍，从数十个周期上升到数百个周期。我们可以通过转置
[共享内存](/gpu-glossary/device-software/shared-memory)数组来消除这个 bank 冲突。
有关解决 bank 冲突的更多技巧，请参阅
[GTC 2024 上的《CUDA 编程与性能优化导论》报告](https://www.nvidia.com/en-us/on-demand/session/gtc24-s62191/)。

请注意，如果[线程](/gpu-glossary/device-software/thread)访问同一个 bank 中的
同一地址，即完全相同的数据，则不必发生冲突，因为数据可以被多路/广播传输。
