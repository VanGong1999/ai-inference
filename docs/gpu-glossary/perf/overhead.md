---
title: 什么是开销？
---

开销延迟是指没有任何有效工作在进行时所耗费的时间。

与[受限于](/gpu-glossary/perf/performance-bottleneck)[计算](/gpu-glossary/perf/compute-bound)或
[内存](/gpu-glossary/perf/memory-bound)的时间不同——那段时间里 GPU 正以最快速度工作——
开销带来的延迟代表的是 GPU 在等待接收任务的时间。

开销常常来自 CPU 侧的瓶颈，导致 GPU 无法足够快地接收到任务。例如，每次内核启动的
CUDA API 调用开销大约在 10 μs 量级。此外，PyTorch 或 TensorFlow 之类的框架
需要花时间决定要启动哪个[内核](/gpu-glossary/device-software/kernel)，
这可能耗费数微秒。我们通常在这里使用
["host overhead"](https://modal.com/blog/host-overhead-inference-efficiency)
（主机开销）这一说法，尽管它并未完全标准化。
[CUDA Graph](/gpu-glossary/host-software/cuda-graph)可以把多个设备端的
[内核](/gpu-glossary/device-software/kernel)收集到一起，作为一次主机端启动来执行，
是解决这类开销的常见方案。更多内容参见
[GTC 2025 上的《CUDA Techniques to Maximize Concurrency and System Utilization》演讲](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72686/)。

"内存开销"或"通信开销"是指在 CPU 与 GPU 之间、或一块 GPU 与另一块 GPU 之间
来回搬运数据所产生的开销延迟。但当通信带宽是限制因素时，往往最好把它理解为一种
[访存受限](/gpu-glossary/perf/memory-bound)的形式——只不过这里的"内存"是分布在
多台机器上的。
