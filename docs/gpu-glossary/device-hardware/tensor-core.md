---
title: 什么是 Tensor Core？
---

Tensor Core 是 GPU 的[核心](/gpu-glossary/device-hardware/core)，每条指令都
作用于整个矩阵。

![H100 SM 的内部架构。注意 Tensor Core 体积更大、数量更少。改编自 NVIDIA 的 [H100 白皮书](https://modal-cdn.com/gpu-glossary/gtc22-whitepaper-hopper.pdf)。](themed-image://gh100-sm.svg)

单条指令处理更多数据会大幅降低功耗需求，从而释放出更高的性能（见
NVIDIA 首席科学家 Bill Dally 的
[这场演讲](https://youtu.be/kLiwvnr4L80?t=868)）。自从 Volta 世代的
[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
引入它们以来，它们一直是 NVIDIA GPU 上实现最高
[算术带宽](/gpu-glossary/perf/arithmetic-bandwidth)的唯一途径——每秒提供的
浮点运算次数比
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)高 100 倍。

举个例子，`HMMA16.16816.F32` 这条
[SASS](/gpu-glossary/device-software/streaming-assembler)指令对矩阵 A、B、C、D
计算 D = AB + C（其中 C 往往与 D 是同一个物理矩阵）。`MMA` 表示
“Matrix Multiply and Accumulate”（矩阵乘加）。`HMMA16` 表示输入为半精度
（`16` 位），`F32` 表示输出累加到 `32` 位（即单精度）浮点数中。

中间的 `16816` 并不是一个大于 16,000 的单一数字。相反，数字串 `16`、`8` 和
`16` 表示矩阵的各个维度。NVIDIA 通常把这些维度命名为 `m`、`n` 和 `k`，例如
在 [PTX](/gpu-glossary/device-software/parallel-thread-execution)指令中。A 和 B
的外层维度（即 `m` 和 `n`）在前，随后是用于累加的共享内层维度 `k`。把它们
乘起来看，`HMMA16.16816.32` 指令执行 16 × 8 × 16 = 2,048 次乘加（MAC）运算。

请注意，单个
[线程](/gpu-glossary/device-software/thread)中的单条指令并不会产生整个矩阵
乘法结果。相反，一个 [warp](/gpu-glossary/device-software/warp)的 32 个线程通过
共同执行该指令来协作产生结果。每条指令的大部分功耗开销在解码上，而得益于
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)，解码由一个
[warp](/gpu-glossary/device-software/warp)共享。但即便摊到这 32 个线程上，
每条指令仍然是 64 = 2,048 ÷ 32 次 MAC。

正因如此，把 Tensor Core 以及类似硬件（如 Google 张量处理单元（TPU）中的
脉动阵列）看作一种
[复杂指令集计算机（CISC）](https://www.omgwiki.org/ddsf/doku.php?id=ddsf:public:guidebook:06_append:glossary:c:cisc)
硬件会很有帮助。若想了解这一视角在 TPU 上的应用，可以观看
[计算机体系结构学家 David Patterson 的这场演讲](https://youtu.be/fhHAArxwzvQ?t=2072)，
他还[创造了 CISC 和 RISC 这两个术语](https://www.semanticscholar.org/paper/4d3a941a5749dbf0dd39554f12597c449c3c07ff)。

那条汇编层指令可能是编译器为实现
[PTX 层](/gpu-glossary/device-software/parallel-thread-execution)的矩阵乘加指令
（如 `wmma`，其文档见
[此处](https://docs.nvidia.com/cuda/archive/12.8.0/parallel-thread-execution/index.html#warp-level-matrix-instructions)）而生成的。
这些指令同样对矩阵 A、B、C、D 计算 D = AB + C，但通常会被编译成许多条针对
更小矩阵的
[SASS](/gpu-glossary/device-software/streaming-assembler) Tensor Core 指令。

来自
[PTX](/gpu-glossary/device-software/parallel-thread-execution)指令集体系结构的
这些指令，在高层的
[CUDA C++ 编程语言](/gpu-glossary/host-software/cuda-c)中以内建函数的形式暴露。

反过来看，一行用 [CUDA C++](/gpu-glossary/host-software/cuda-c)编写两个 16×16
矩阵乘法 `C = A @ B` 的代码，例如

```cpp
wmma::mma_sync(c, a, b, c);
```

其中 `c` 被初始化为全零，且首次出现就表明它同时也是输出。这样的代码可能会被
[`nvcc`](/gpu-glossary/host-software/nvcc)编译成
[PTX](/gpu-glossary/device-software/parallel-thread-execution)中间表示：

```ptx
wmma.mma.sync.aligned.col.row.m16n16k16.f32.f32 {%f2, %f3, %f4, %f5, %f6, %f7, %f8, %f9}, {%r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9}, {%r10, %r11, %r12, %r13, %r14, %r15, %r16, %r17}, {%f1, %f1, %f1, %f1, %f1, %f1, %f1, %f1};
```

然后最终由 `ptxas` 编译成
[SASS](/gpu-glossary/device-software/streaming-assembler)：

```sass
HMMA.1688.F32 R20, R12, R11, RZ   // 1
HMMA.1688.F32 R24, R12, R17, RZ   // 2
HMMA.1688.F32 R20, R14, R16, R20  // 3
HMMA.1688.F32 R24, R14, R18, R24  // 4
```

每条 `HMMA` 指令的操作数可以按顺序读作 `D = A @ B + C`。例如，指令 3 用
[寄存器](/gpu-glossary/device-hardware/register-file) 20 作为输出 `D`，用寄存器
14 和 16 分别作为输入 `A` 和 `B`，并复用寄存器 20 作为输入 `C`，从而完成
`C += A @ B` 的计算。

该程序把完整的 16×16 方阵乘法划分为四条独立指令，每条指令本身都是一次 16×8
矩阵与 8×8 矩阵的乘法。同理，运行大规模矩阵乘法的程序也必须把工作拆解成
更小的矩阵乘法，比如我们正在分析的 `mma_sync` 调用所执行的 16×16 方阵乘法。
下面我们逐步来看这个程序。

![Tensor Core 中 C = A @ B 的 MMA 寄存器使用情况。R11、R17、R16 和 R18 寄存器分别在指令 1、2、3 和 4 中使用。详情见周边文字。](themed-image://tensor-core-mma.svg)

前两条指令计算输入 `a`（来自 `R12`）的前八列与输入 `b`（来自 `R11` 和 `R17`）
的前八行的矩阵乘法，产生一个 16×16 矩阵，存放在 `R20` 和 `R24` 中。这有点像
一种“外积”：一个高瘦矩阵乘以一个矮宽矩阵。（`RZ` 是一个特殊用途的“寄存器”，
其中存放的值是 `Z`ero，也就是零。）

后两条指令为 `a` 的第二八列和 `b` 的第二八行计算类似的“外积”，并与前两条指令
的输出累加，得到 `c` 中的最终值。

换个说法：在 B 的八行中取八列的一个块内，以及 A 的一整列内，若干次乘法与加法
在 Tensor Core 中相对于指令并发进行，从而实现一次矩阵乘法。每条指令处理给定
B 行块与列块下 A 的所有 `m` 行。它们合起来完成整个矩阵乘法。

如果你想深入了解，可以研究 [Godbolt 上的这份编译器输出](https://godbolt.org/z/e6cqn8491)。
请注意，这还远远不是使用 Tensor Core 的
[利用率最大化](https://modal.com/blog/gpu-utilization-guide)矩阵乘法！关于这一点，
可参见 [Pranjal Shandkar 的这份工作日志](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog)。

要用纯 [CUDA C++](/gpu-glossary/host-software/cuda-c)为 Hopper 和 Blackwell 的
Tensor Core 编程以获得最大性能是不可能的，而需要在计算和内存两方面都使用
[PTX](/gpu-glossary/device-software/parallel-thread-execution)内建函数。通常
更推荐改用现成的内核库（如
[cuBLAS（CUDA Basic Linear Algebra Subroutines）](/gpu-glossary/host-software/cublas)）
或更高层的内核编程接口（如
[CUTLASS（CUDA Templates for Linear Algebra Subroutines）](/gpu-glossary/host-software/cutlass)），
在 C++ 中使用，或在 Python 中使用
[CuTe DSL](/gpu-glossary/host-software/cute-dsl)。

Tensor Core 比
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)体积大得多、数量少得多。
一颗 H100 SXM5 每个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)只有四个 Tensor Core，
即每个 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)一个，却有数百个
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)。Tensor Core 是
[Tensor 内存](/gpu-glossary/device-hardware/tensor-memory)的主要生产者和消费者。

Tensor Core 在 V100 GPU 中首次引入，这标志着 NVIDIA GPU 在适配大型神经网络
工作负载方面的一次重大改进。更多内容参见
[介绍 V100 的 NVIDIA 白皮书](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)。

Tensor Core 的内部结构未知，而且很可能从
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
到
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)
都有所不同。人们通常假设它们是像 TPU 那样的脉动阵列，但微基准测试文献中
尚无定论。
