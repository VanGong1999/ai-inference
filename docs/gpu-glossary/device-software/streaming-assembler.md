---
title: 什么是流汇编器？
abbreviation: SASS
---

[流汇编器](https://stackoverflow.com/questions/9798258/what-is-sass-short-for)（SASS）是运行在 NVIDIA GPU 上的程序的汇编格式。这是可以编写人类可读代码的最低层级格式。它是 `nvcc`（[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)）输出的格式之一，另一种是 [PTX](/gpu-glossary/device-software/parallel-thread-execution)。它在执行期间被转换成面向具体设备的二进制微码。想必“Streaming Assembler”中的“Streaming”指的是该汇编语言所面向的[流多处理器](/gpu-glossary/device-hardware/streaming-multiprocessor)。

SASS 有版本号，并与特定的 NVIDIA GPU [SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)绑定。另见[计算能力](/gpu-glossary/device-software/compute-capability)。

Hopper GPU 的 SM90a 架构中 SASS 指令的一些示例：

- `FFMA R0, R7, R0, 1.5 ;` - 执行 `F`used `F`loating point `M`ultiply `A`dd（融合浮点乘加）：将 `R`egister 7 与 `R`egister 0 的内容相乘，加上 `1.5`，并把结果存入 `R`egister 0。
- `S2UR UR4, SR_CTAID.X ;` - 把[协作线程数组](/gpu-glossary/device-software/cooperative-thread-array)的 `I`n`D`ex（索引）从 `S`pecial `R`egister（特殊寄存器）复制到 `U`niform `R`egister 4（统一寄存器）。

相比 CPU，这种“GPU 汇编器”更是极少有人手写。更常见的是在分析性能、修改高级 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)代码或内联 [PTX](/gpu-glossary/device-software/parallel-thread-execution)时查看编译器生成的 SASS，[尤其是在编写性能最高的内核时](https://docs.nvidia.com/gameworks/content/developertools/desktop/ptx_sass_assembly_debugging.htm)。在 [Godbolt](https://godbolt.org/z/5r9ej3zjW) 上可以同时查看 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)、SASS 和 [PTX](/gpu-glossary/device-software/parallel-thread-execution)。有关 SASS 的更多细节，以及以性能调试工作流为重点的内容，可参见 Arun Demeure 的[这场演讲](https://www.youtube.com/watch?v=we3i5VuoPWk)。

SASS 的文档非常少——指令列在 [NVIDIA CUDA 二进制工具的文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-ref)中，但它们的语义并未定义。从 ASCII 汇编到二进制操作码与操作数的映射完全没有文档，不过在某些情况下已被逆向还原（[Maxwell](https://github.com/NervanaSystems/maxas)、[Lovelace](https://kuterdinel.com/nv_isa_sm89/)）。
