---
title: 什么是 warp 分歧？
---

当一个 [warp](/gpu-glossary/device-software/warp) 内的线程因控制流语句而走上不同的
执行路径时，就发生了 warp 分歧。

例如，考虑下面这个[内核](/gpu-glossary/device-software/kernel)：

```cpp
__global__ void divergent_kernel(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (data[idx] > 0.5f) {
		    // 代码块 A
            data[idx] = data[idx] * 4.0f;
        } else {
		    // 代码块 B
            data[idx] = data[idx] + 2.0f;
        }
        data[idx] = data[idx] * data[idx];
    }
}
```

当 [warp](/gpu-glossary/device-software/warp) 内的[线程](/gpu-glossary/device-software/thread)
遇到这个依赖数据的条件分支时，一些[线程](/gpu-glossary/device-software/thread)必须执行
代码块 A，另一些则必须执行代码块 B，具体取决于 `data[idx]` 的值。由于这种数据依赖，
以及 [CUDA 编程模型](/gpu-glossary/device-software/cuda-programming-model)及其在
[PTX 机器模型](/gpu-glossary/device-software/parallel-thread-execution)中的实现所带来的
结构性约束，程序员或编译器都无法避免 [warp](/gpu-glossary/device-software/warp) 内部
控制流上的这种分裂。

取而代之的是，[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)必须处理这些
分歧代码路径的并发执行，它通过"屏蔽"部分[线程](/gpu-glossary/device-software/thread)
使其不执行该指令来实现这一点。这是借助谓词
[寄存器](/gpu-glossary/device-software/registers)完成的。

让我们看看生成的
[SASS](/gpu-glossary/device-software/streaming-assembler)
（[Godbolt 链接](https://godbolt.org/z/EGWKb5oWr)），以理解执行流程：

```nasm
LDG.E.SYS R4, [R2]                       // L1 加载 data[idx]
FSETP.GT.AND P0, PT, R4.reuse, 0.5, PT   // L2 将 P0 设为 data[idx] > 0.5
FADD R0, R4, 2                           // L3 将 2 + data[idx] 存入 R0
@P0 FMUL R0, R4, 4                       // L4 在部分线程中，将 4 * data[idx] 存入 R0
FMUL R5, R0, R0                          // L5 将 R0 * R0 存入 R5
STG.E.SYS [R2], R5                       // L6 将 R5 存入 data[idx]
```

在把数据加载到 `R4`（`L1`）之后，[warp](/gpu-glossary/device-software/warp) 中的全部 32 个
[线程](/gpu-glossary/device-software/thread)会并发执行 `FSETP.GT.AND`
（`L2`），每个[线程](/gpu-glossary/device-software/thread)根据 `R4` 中的 `data` 值
得到自己的 `P0` 值。接下来，[编译器](/gpu-glossary/host-software/nvcc)耍了个小聪明：在 `L3` 处，_所有_
[线程](/gpu-glossary/device-software/thread)都执行代码块 A 中的代码，把结果写入 `R0`。
只有那些 `P0` 为真的线程才会接着执行代码块 B 中的代码（`L4`），覆盖 `L3` 中写入 `R0`
的值。在这条指令上，[warp](/gpu-glossary/device-software/warp) 就被称为处于"分歧"状态。
在 `L5` 处，所有[线程](/gpu-glossary/device-software/thread)又回到执行同一段代码。
一旦 [warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)在同一时钟周期内发射
同一条指令，把它们重新对齐，warp 就"收敛"了。

这大概比把分支朴素地编码进
[SASS](/gpu-glossary/device-software/streaming-assembler)更高效——后者会改为给 `L3` 和
`L4` 两行都加谓词。之所以说"大概"，是因为我们可以信任
[编译器](/gpu-glossary/host-software/nvcc)，也因为从经验法则看，我们是用廉价而充裕的
[CUDA 核心](/gpu-glossary/device-hardware/cuda-core)计算换取了更昂贵的流控制。
正如 GPU 编程中常见的那样，浪费一点计算（每次执行 `L4` 都多一次不必要的 `FADD`）
也好过增加复杂度，哪怕只是简单的谓词化！

编译器可能着力避免分歧的一个原因是：在早期（Volta 之前）的 GPU 上，分歧的
[warp](/gpu-glossary/device-software/warp)总是被完全串行化。
虽然 warp 分歧至今仍会降低效率，但具备独立线程调度的现代 GPU 未必会承受
全部的串行化代价。
