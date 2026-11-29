---
title: 什么是内存合并访问？
---

内存合并访问是一种硬件技术，通过在单次_物理_内存访问中服务多次_逻辑_内存读取，
来提升[内存带宽](/gpu-glossary/perf/memory-bandwidth)的利用率。

内存合并访问发生在访问[全局内存](/gpu-glossary/device-software/global-memory)时。
关于高效访问[共享内存](/gpu-glossary/device-software/shared-memory)，请参阅
关于 [bank 冲突](/gpu-glossary/perf/bank-conflict)的文章。

在 [CUDA](/gpu-glossary/device-hardware/cuda-device-architecture) GPU 上，
[全局内存](/gpu-glossary/device-software/global-memory)由
[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)支撑，采用 GDDR 或 HBM 等
动态随机存取存储器（DRAM）技术构建。这些技术具有高
[内存带宽](/gpu-glossary/perf/memory-bandwidth)，但访问延迟很长（即便与
CPU RAM 中使用的同类技术 DDR5 相比也是如此）。DRAM 访问延迟受限于小电容为
其访问线充电的速度，而这一速度从根本上受热、功耗和尺寸的约束。由于延迟如此之高，
如果所有逻辑内存访问都作为独立的物理访问来处理，GPU 的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)就无法被充分利用。

内存合并访问利用 DRAM 技术的内部机制，使某些访问模式能够充分利用带宽。
每次访问一个 DRAM 地址时，多个连续地址会在单个时钟周期内被并行取出。
更多细节请参阅
[《Programming Massively Parallel Processors》第 4 版](https://www.amazon.com/dp/0323912311)
第 6.1 节；若需全面细节，请参阅 Ulrich Drepper 的优秀文章
[_每位程序员都应了解的内存知识_](https://people.freebsd.org/~lstewart/articles/cpumemory.pdf)。
对这些连续内存位置的访问和传输被称为一次 _DRAM burst_（DRAM 突发传输）。
如果多次并发的逻辑访问由单个物理突发传输来服务，该访问就称为是_合并的_。
请注意，物理访问是内存事务的一部分，在描述内存合并访问的其他地方
你可能会看到这一术语。

在 CPU 上，把突发传输映射到缓存行的类似做法也能提升访问效率。与 GPU 编程中
常见的情况一样，在 CPU 上属于自动缓存行为的机制，在这里由程序员管理。

这并没有听上去那么难，因为 DRAM 突发传输与
[CUDA PTX](/gpu-glossary/device-software/parallel-thread-execution)的单指令多线程
（SIMT）执行模型优雅地契合。也就是说，在正常执行中，一个
[warp](/gpu-glossary/device-software/warp)中的所有
[线程](/gpu-glossary/device-software/thread)都在同一时刻执行同一条指令。
这让 [CUDA](/gpu-glossary/device-software/cuda-programming-model) 程序员很容易
编写出具有内存合并访问的程序，也很容易让内存管理硬件检测到可以被合并的访问。
通常，一次突发传输可以服务 128 字节——这并非巧合，恰好够一个
[warp](/gpu-glossary/device-software/warp)中的 32 个
[线程](/gpu-glossary/device-software/thread)各加载一个 32 位浮点数。

为了展示内存合并访问对性能的影响，请看下面这个
[内核](/gpu-glossary/device-software/kernel)，它以可变的 `stride`（即被访问
元素之间的间隔）从数组中读取值。随着 stride 增大，为服务每个
[warp](/gpu-glossary/device-software/warp)发出的读取所需的 DRAM 突发传输次数会增加，
导致每次逻辑访问对应更多物理访问，从而降低内存吞吐量。

```cpp
__global__ void strided_read_kernel(const float* __restrict__ in,
                                    float* __restrict__ out,
                                    size_t N, int stride)
{
    const size_t t  = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t T  = gridDim.x * (size_t)blockDim.x;

    float acc = 0.f;

    for (size_t j = (size_t)t * (size_t)stride; j < N; j += (size_t)T * (size_t)stride) {
        // 在一个 warp 内，各地址相差 (stride * sizeof(float))
        float v = in[j]; // 当 stride == 1 时是完美合并的
        acc = acc * 1.000000119f + v;  // 强制编译器保留该加载
    }

    // 每个线程写一次（相对于读取可忽略）
    if (t < N) out[t] = acc;
}
```

当我们在 Godbolt 上用微基准运行这个内核时（你可以
[在这里](https://godbolt.org/z/KbWhEWjcb)复现），会观察到 stride 与吞吐量之间
预期的关系：

```
# 设备：Tesla T4 (SM 75)
# N = 67108864 个浮点数 (256.0 MB)，迭代次数 = 10
stride        GB/s
    1       206.0
    2       130.5
    4        68.8
    8        33.8
   16        16.8
   32        15.2
   64        13.6
  128        11.2
```

也就是说，把 stride 增加到 2 会使吞吐量减半，因为为服务每个
[warp 的](/gpu-glossary/device-software/warp)请求所需的 DRAM 突发传输次数翻倍。
把 stride 再翻倍到 4，会再次使吞吐量减半。当 stride 达到 16、吞吐量下降 16 倍时，
这一模式就发生了变化。此后性能以不同的方式退化，大概是因为内存子系统的
其他组件可见性增加，以及局部性下降带来的性能退化（例如设备端 TLB 未命中）。

有关全局内存访问的更多最佳实践，请参阅 NVIDIA 开发者博客上的文章
[_如何在 CUDA C/C++ 内核中高效访问全局内存_](https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/)。
