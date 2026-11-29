---
title: 什么是 CUDA 内核？
---

![在 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)中，一次内核启动对应一个[线程块网格](/gpu-glossary/device-software/thread-block-grid)。改编自 NVIDIA 的 [CUDA Refresher：CUDA 编程模型](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/) 以及 NVIDIA [CUDA C++ 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model) 中的图示。](themed-image://cuda-programming-model.svg)

内核是 [CUDA](/gpu-glossary/device-software/cuda-programming-model) 代码中程序员
通常编写和组合的单元，类似于面向 CPU 的语言中的过程或函数。

与过程不同，内核只被调用（“启动”）一次、也只返回一次，但会被执行许多次，由若干
[线程](/gpu-glossary/device-software/thread)各执行一次。这些执行通常是并发的（其执行
顺序是非确定性的）且是并行的（它们同时发生在不同的执行单元上）。

执行一个内核的所有线程被组织为一个内核网格——也就是
[线程块网格](/gpu-glossary/device-software/thread-block-grid)，是
[CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)
[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)的最高层级。内核网格
在多个[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)上执行，
因此以整个 GPU 的规模运作。[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)
中与之对应的一层是[全局内存](/gpu-glossary/device-software/global-memory)。

在 [CUDA C++](/gpu-glossary/host-software/cuda-c)中，内核在由主机调用时接收指向设备上
[全局内存](/gpu-glossary/device-software/global-memory)的指针，并且不返回任何值——它们
只是修改内存。

为了让读者对 CUDA 内核编程有个直观感受，下面我们来讲解 CUDA 内核的
“hello world”——两个方阵 `A` 和 `B` 的矩阵乘法的两种实现。这两种实现的差别在于它们如何把
教科书式的矩阵乘法算法映射到[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)
和[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)上。

在最简单的实现中（灵感来自
[Programming Massively Parallel Processors](https://www.amazon.com/dp/0323912311)
（第 4 版，图 3.11）），每个[线程](/gpu-glossary/device-software/thread)完成计算输出矩阵
中一个元素的全部工作——依次把 `A` 的某一行（`row`）和 `B` 的某一列（`col`）的每个
元素载入[寄存器](/gpu-glossary/device-software/registers)，将成对的元素相乘，把结果
累加，再把总和写回[全局内存](/gpu-glossary/device-software/global-memory)。

```cpp
__global__ void mm(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
```

在这个内核中，每个[线程](/gpu-glossary/device-software/thread)每从
[全局内存](/gpu-glossary/device-software/global-memory)读取一次，就做一次浮点运算
（FLOP）：一次乘法和一次加法；一次从 `A` 加载和一次从 `B` 加载。你绝不会这样
[用满整个 GPU](https://modal.com/blog/gpu-utilization-guide)，因为
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)以 FLOP/s 计的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)远高于[GPU 内存](/gpu-glossary/device-hardware/gpu-ram)
与 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)之间的
[内存带宽](/gpu-glossary/perf/memory-bandwidth)。

我们可以把该算法中的工作更细致地映射到[线程层级结构](/gpu-glossary/device-software/thread-hierarchy)
和[内存层级结构](/gpu-glossary/device-software/memory-hierarchy)上，从而提高
[FLOP 与内存操作之比](/gpu-glossary/perf/arithmetic-intensity)。在下面的“分块”矩阵
乘法内核中（灵感来自
[Programming Massively Parallel Processors](https://www.amazon.com/dp/0323912311)
第 4 版的图 5.9），我们把 `A` 和 `B` 的子矩阵加载映射到
[共享内存](/gpu-glossary/device-software/shared-memory)，把 `C` 的子矩阵计算映射到
[线程块](/gpu-glossary/device-software/thread-block)。

```cpp
#define TILE_WIDTH 16

__global__ void mm(float* A, float* B, float* C, int N) {

    // 在共享内存（“smem”）中声明变量
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int row = blockIdx.y * TILE_WIDTH + threadIdx.y;
    int col = blockIdx.x * TILE_WIDTH + threadIdx.x;

    float c_output = 0;
    for (int m = 0; m < N/TILE_WIDTH; ++m) {

        // 每个线程从全局内存加载 A 的一个元素和 B 的一个元素到 smem
        As[threadIdx.y][threadIdx.x] = A[row * N + (m * TILE_WIDTH + threadIdx.x)];
        Bs[threadIdx.y][threadIdx.x] = B[(m * TILE_WIDTH + threadIdx.y) * N + col];

        // 我们等到 16x16 块中的所有线程都完成加载到 smem
        // 此时其中包含两个 16x16 的 tile
        __syncthreads();

        // 然后我们遍历内层维度，
        // 对每次从全局内存的加载执行 16 次乘法和 16 次加法
        for (int k = 0; k < TILE_WIDTH; ++k) {
            c_output += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        // 等待所有线程完成计算
        // 然后才开始把下一个 tile 加载到 smem
        __syncthreads();
    }
    C[row * N + col] = c_output;
}
```

对于外层循环的每次迭代（它加载两个元素），一个线程要执行内层循环的 16 次迭代
（每次迭代做一次乘法和一次加法），即每次全局内存读取对应 16 个 FLOP。

这与一个充分优化的矩阵乘法内核相比仍然相去甚远。
[Anthropic 的 Si Boehm 写的这份工作日志](https://siboehm.com/articles/22/CUDA-MMM)
详细介绍了进一步提高 FLOP 与内存读取之比的优化，以及如何让算法更紧密地映射到硬件
上。我们的内核与他的 Kernel 1 和 Kernel 3 相似；该工作日志一共覆盖了十个内核。

该工作日志和本文只考虑为在 [CUDA 核心](/gpu-glossary/device-hardware/cuda-core)上执行
而编写的内核。绝对最快的矩阵乘法内核实际上运行在
[Tensor Core](/gpu-glossary/device-hardware/tensor-core)上，后者的
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)要高得多。
