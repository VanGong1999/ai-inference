---
title: 什么是并行线程执行？
abbreviation: PTX
---

并行线程执行（Parallel Thread eXecution，PTX）是一种中间表示（IR），用于将在并行
处理器（几乎总是 NVIDIA GPU）上运行的代码。它是 `nvcc`，即
[NVIDIA CUDA 编译器驱动](/gpu-glossary/host-software/nvcc)，所输出的格式之一。许多
NVIDIA 工程师把它读作“pee-tecks”，其他人则读作“pee-tee-ecks”。

NVIDIA 文档既把 PTX 称为“虚拟机”，也称它为“指令集架构”。

从程序员的角度看，PTX 是针对虚拟机模型编程的一套指令集。生成 PTX 的程序员或编译器
可以确信，他们的程序将在许多不同的物理机器上以相同的语义运行，包括那些尚不存在的
机器。就这一点而言，它也类似于 CPU 的指令集架构，如
[x86_64](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)、
[aarch64](https://developer.arm.com/documentation/ddi0487/latest/) 或
[SPARC](https://www.gaisler.com/doc/sparcv8.pdf)。

与这些 ISA 不同，PTX 在很大程度上是一种
[中间表示](https://en.wikipedia.org/wiki/Intermediate_representation)，就像 LLVM-IR
一样。[CUDA 二进制文件](/gpu-glossary/host-software/cuda-binary-utilities)中的 PTX
部分会由主机 [CUDA 驱动](/gpu-glossary/host-software/nvidia-gpu-drivers)即时（JIT）编译
成针对具体设备的 [SASS](/gpu-glossary/device-software/streaming-assembler)以供执行。

就 NVIDIA GPU 而言，PTX 具有向前兼容性：得益于这种 JIT 编译机制，
[计算能力](/gpu-glossary/device-software/compute-capability)版本匹配或更高的 GPU 都能
运行该程序。就这一点而言，PTX 是一个把硬件世界与软件世界分隔开的
[“细腰”](https://www.oilshell.org/blog/2022/02/diagrams.html)。

一些 PTX 示例：

```ptx
.reg .f32 %f<7>;
```

- 面向 PTX 到 [SASS](/gpu-glossary/device-software/streaming-assembler) 编译器的编译
  指令，指示该内核使用七个 32 位浮点
  [寄存器](/gpu-glossary/device-software/registers)。寄存器是从
  [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)的
  [寄存器堆](/gpu-glossary/device-hardware/register-file)中动态分配给成组
  [线程](/gpu-glossary/device-software/thread)（[warp](/gpu-glossary/device-software/warp)）的。

```ptx
fma.rn.f32 %f5, %f4, %f3, 0f3FC00000;
```

- 对寄存器 `f3` 和 `f4` 的内容做乘法并加上常量 `0f3FC00000`，即执行融合乘加
  （`fma`）运算，结果存入 `f5`。所有数值都是 32 位浮点表示。FMA 运算的 `rn` 后缀
  把浮点舍入模式设为 [IEEE 754“偶数舍入”](https://en.wikipedia.org/wiki/IEEE_754)
  （默认模式）。

```ptx
mov.u32 %r1, %ctaid.x;
mov.u32 %r2, %ntid.x;
mov.u32 %r3, %tid.x;
```

- 用 `mov` 指令把协作线程数组（cooperative thread array，CTA）的 `x` 轴索引、
  协作线程数组维度索引（`ntid`）和线程索引（thread index）移入三个 `u32` 寄存器
  `r1` - `r3`。

PTX 编程模型向程序员暴露了多个并行层级。这些层级通过下面的 PTX 机器模型直接映射
到硬件。

![PTX 机器模型。改编自 [PTX 文档](https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-machine-model)。](themed-image://ptx-machine-model.svg)

值得注意的是，在这个机器模型中，多个处理器共用一个指令单元。虽然每个处理器运行
一个[线程](/gpu-glossary/device-software/thread)，但这些线程必须执行相同的指令——这正是
所谓的_并行_线程执行，即 PTX。它们通过[共享内存](/gpu-glossary/device-software/shared-memory)
相互协调，并借助各自的私有[寄存器](/gpu-glossary/device-software/registers)产生不同的
结果。

最新版本 PTX 的文档可从 NVIDIA [这里](https://docs.nvidia.com/cuda/parallel-thread-execution/)
获取。PTX 的各套指令集使用一个称为“[计算能力](/gpu-glossary/device-software/compute-capability)”
的编号来划分版本，该编号与“最低支持的
[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)版本”
同义。

除性能最前沿的场景外，手写内联 PTX 并不常见，这与手写内联 `x86_64` 汇编类似——分析型
数据库中的高性能向量化查询算子，以及操作系统内核中对性能敏感的部分，都是这么做的。
在本文写作时（2025 年 9 月），内联 PTX 是利用某些 Hopper 专属硬件特性（如 `wgmma` 和
`tma` 指令）的唯一方式，比如 [Flash Attention 3](https://arxiv.org/abs/2407.08608) 或
[Machete w4a16 内核](https://youtu.be/-4ZkpQ7agXM)。在 [Godbolt](https://godbolt.org/z/5r9ej3zjW)
上可以同时查看 [CUDA C/C++](/gpu-glossary/host-software/cuda-c)、
[SASS](/gpu-glossary/device-software/streaming-assembler) 和
[PTX](/gpu-glossary/device-software/parallel-thread-execution)。详情参见 NVIDIA 的
[“在 CUDA 中内联 PTX 汇编”指南](https://docs.nvidia.com/cuda/inline-ptx-assembly/)。
