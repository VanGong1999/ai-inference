---
title: 什么是记分板停顿？
---

当一条指令因依赖先前指令的结果而无法发射时，就会发生记分板停顿。

记分板是一种硬件结构，用于跟踪哪些[寄存器](/gpu-glossary/device-software/registers)
正在等待在途指令写入。当一个 [warp](/gpu-glossary/device-software/warp)处于
[停顿状态](/gpu-glossary/perf/warp-execution-state)时，它无法继续推进。

记分板停顿可以分为两类：短记分板停顿和长记分板停顿。

短记分板停顿发生在一条指令等待变延迟指令的结果时，而该变延迟指令并不会离开
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)。
最主要的是，这包括 `LDS` 和 `STS` 等
[共享内存](/gpu-glossary/device-software/shared-memory)操作。它还包括某些
[特殊功能单元（SFU）](/gpu-glossary/device-hardware/special-function-unit)操作，
原因虽然有些晦涩难明，但与它们和
[共享内存](/gpu-glossary/device-software/shared-memory)访问共用同一套 Memory Input/Output 硬件
[有关](https://stackoverflow.com/questions/66123750/what-are-the-long-and-short-scoreboards-w-r-t-mio-l1tex)。

长记分板停顿发生在一条指令等待某项内存操作的结果时，而该操作可能会离开
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)，例如
[全局内存](/gpu-glossary/device-software/global-memory)加载（`LDG`）或存储（`STG`）。
长记分板停顿在[访存受限](/gpu-glossary/perf/memory-bound)的代码中占主导地位。

一些记分板信息可以在
[流汇编器（SASS）](/gpu-glossary/device-software/streaming-assembler)中读出。
例如，你能看到每个 [warp](/gpu-glossary/device-software/warp) 都有六个不同的屏障标识符，
编译器用它们来跟踪指令之间的数据依赖。

具体来说，下面就是你用带 `--dump-sass` 标志的 `cuobjdump` 可能看到的内容：

```nasm
[barrier:  :  :  :  ]  /*line*/  INSTRUCTION Ri, [Rj] ; # 格式：记分板信息、行号、指令、操作数
[B------:R-:W2:-:S04]  /*00f0*/  LDG.E.SYS R0, [R2] ;   # 置位记分板 2
[B------:R-:W2:-:S01]  /*0100*/  LDG.E.SYS R5, [R4] ;   # `ptxas` 智能地复用记分板 2
...
[B--2---:R-:W-:Y:S08]  /*0150*/  IMAD R0, R0, c[0x0][0x160], R5 ;  # 等待记分板 2
```

我们可以看到，我们的 `IMAD` 指令在记分板 2 上带有一个屏障（`B--2---`），
这表示它必须等到该标志位被清除之后才能发射。两条 `LDG` 指令在发射时都会
递增（`W2` write）记分板 2，这样我们的 `IMAD` 指令在执行时，`R0` 和 `R5`
寄存器中就是正确的值。

可能需要等待多个记分板，比如 `B01--4-` 表示要等到记分板 0、1、4 全部被清除。
当数据依赖得到满足后，相应的记分板会被递减。

记分板的复用可能意味着 Nsight Compute 给出的停顿分类并不准确，
因为若长短记分板停顿使用同一个记分板，它们可能会被混为一谈。

用[记分板](https://www.cs.umd.edu/~meesh/411/website/projects/dynamic/scoreboard.html)在动态指令调度中
跟踪依赖关系，可以追溯到"第一台超级计算机"——
[Control Data Corporation 6600](https://en.wikipedia.org/wiki/CDC_6600)，它曾于 1966 年
[否定了欧拉关于幂之和的猜想](https://www.ams.org/journals/bull/1966-72-06/S0002-9904-1966-11654-3/S0002-9904-1966-11654-3.pdf)。
与 CPU 不同，GPU 中的记分板并不用于[线程](/gpu-glossary/device-software/thread)内部的
乱序执行（指令级并行），而只用于跨线程（线程级并行）；参见
[这项 NVIDIA 专利](https://patents.google.com/patent/US7676657)。

关于 GPU 上记分板实现的更多细节，请参阅
[Matthew D. Sinclair 教授的幻灯片](https://pages.cs.wisc.edu/~sinclair/courses/cs758/fall2019/handouts/lecture/cs758-fall19-gpu_uarch2.pdf)。
