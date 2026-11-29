---
title: README
---

<pre class="text-xs md:text-base font-mono whitespace-pre">
 ██████╗ ██████╗ ██╗   ██╗
██╔════╝ ██╔══██╗██║   ██║
██║  ███╗██████╔╝██║   ██║
██║   ██║██╔═══╝ ██║   ██║
╚██████╔╝██║     ╚██████╔╝
 ╚═════╝ ╚═╝      ╚═════╝
 ██████╗ ██╗      ██████╗ ███████╗███████╗ █████╗ ██████╗ ██╗   ██╗
██╔════╝ ██║     ██╔═══██╗██╔════╝██╔════╝██╔══██╗██╔══██╗╚██╗ ██╔╝
██║  ███╗██║     ██║   ██║███████╗███████╗███████║██████╔╝ ╚████╔╝
██║   ██║██║     ██║   ██║╚════██║╚════██║██╔══██║██╔══██╗  ╚██╔╝
╚██████╔╝███████╗╚██████╔╝███████║███████║██║  ██║██║  ██║   ██║
 ╚═════╝ ╚══════╝ ╚═════╝ ╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝
 </pre>

我们编写这份词条库，是为了解决我们在 [Modal](/) 从事 GPU
相关工作时遇到的一个问题：文档支离破碎，难以把栈中不同层级的概念
串联起来，比如[流多处理器架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)、
[计算能力](/gpu-glossary/device-software/compute-capability)和
[nvcc 编译器标志](/gpu-glossary/host-software)。

所以我们查阅了 [NVIDIA 的 PDF 文档](https://docs.nvidia.com/cuda/pdf/PTX_Writers_Guide_To_Interoperability.pdf)，
混迹于[优秀的 Discord 社区](https://discord.gg/gpumode)，甚至买来了
[纸质教科书](https://www.amazon.com/Professional-CUDA-Programming-John-Cheng/dp/1118739329)，
只为编出一份把整个技术栈囊括一处的词条库。

与 PDF、Discord 或书籍不同，这份词条库是一份_超文本文档_——
所有页面都相互链接，因此你可以一路读下去，去了解
[warp 调度器](/gpu-glossary/device-hardware/warp-scheduler)，
从而更好地理解你在
[CUDA 编程模型](/gpu-glossary/host-software/cuda-c)一文中遇到的
[线程](/gpu-glossary/device-software/thread)。

你也可以线性地阅读。要在页面之间跳转，可以使用方向键、每页底部的
箭头，或者目录（桌面端在侧边栏，移动端在汉堡菜单里）。

词条库的源码在
[GitHub](https://github.com/modal-labs/gpu-glossary) 上公开。
