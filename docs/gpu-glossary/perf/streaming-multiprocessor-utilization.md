---
title: 什么是 SM 利用率？
---

SM 利用率衡量的是
[流多处理器（SM）](/gpu-glossary/device-hardware/streaming-multiprocessor)执行指令的时间
所占的百分比。

SM 利用率类似于由 [`nvidia-smi`](/gpu-glossary/host-software/nvidia-smi) 报告的、
更为人熟知的[内核利用率](https://modal.com/blog/gpu-utilization-guide)，但粒度更细。
它报告的不是某个[内核](/gpu-glossary/device-software/kernel)在 GPU 任意位置执行所占的
时间比例，而是所有 [SM](/gpu-glossary/device-hardware/streaming-multiprocessor)执行
[内核](/gpu-glossary/device-software/kernel)所占的时间比例。如果一个
[内核](/gpu-glossary/device-software/kernel)只用到了一个
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor)，比如它只有一个
[线程块](/gpu-glossary/device-software/thread-block)，那么它在活动期间可以达到 100% 的
GPU 利用率，但 SM 利用率最多也只有
[SM](/gpu-glossary/device-hardware/streaming-multiprocessor) 数量的倒数——在一块 H100 GPU 上
不到 1%。

[与 GPU 利用率一样，但不同于 CPU 利用率](https://modal.com/blog/gpu-utilization-guide)，
SM 利用率应当很高，甚至可以达到 100%。

不过，即便 SM 利用率比 GPU 利用率粒度更细，它仍然不足以反映 GPU 的计算资源被利用得
有多充分。如果 SM 利用率很高，但性能依然不理想，程序员就应当检查
[流水线利用率](/gpu-glossary/perf/pipe-utilization)，它衡量的是每个 SM 对其内部功能单元的
使用效率。SM 利用率高而[流水线利用率](/gpu-glossary/perf/pipe-utilization)低，说明你的
[内核](/gpu-glossary/device-software/kernel)虽然运行在许多 SM 上，却没有充分利用每个 SM
内部的计算资源。
