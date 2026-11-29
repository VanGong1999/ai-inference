---
title: "什么是 cuTile BASIC？"
---

cuTile BASIC 是
[CUDA Tile 编程模型](/gpu-glossary/device-software/cuda-tile-programming-model)在
[BASIC 编程语言](https://modal-cdn.com/BASIC_Oct64.pdf)中的一种实现。

BASIC 是 Beginner's All-purpose Symbolic Instruction Code 的缩写。BASIC 是
20 世纪 60 年代设计的一种编程语言，注重易用性和交互式编程。它在
William Gates III 等早期微型计算机程序员中颇为流行。

cuTile BASIC 是
[作为愚人节玩笑发布的](https://developer.nvidia.com/blog/cuda-tile-programming-now-available-for-basic/)。
它确实是该编程模型的一种（尽管是玩具性质的）实现，同时也是其通用性的
一个演示。你可以通过
[这个 Modal Notebook](https://modal.com/notebooks/modal-labs/examples/nb-151VgRNHYEDuKSfxJRjV5N)
在 B200 GPU 上运行下面这个向量加法的 cuTile BASIC 内核。cuTile BASIC 部分
就是借助这类 Notebook 开发出来的。

```basic
10 REM 向量加法：C = A + B
20 INPUT N, A(), B()
30 DIM A(N), B(N), C(N)
40 TILE A(128), B(128), C(128)
50 LET C(BID) = A(BID) + B(BID)
60 OUTPUT C
70 END
```
