---
title: 什么是 cuDNN？
---

NVIDIA 的 cuDNN（CUDA Deep Neural Network）是一个原语库，用于构建 GPU 加速的深度
神经网络。

cuDNN 为神经网络中频繁出现的运算提供高度优化的
[内核](/gpu-glossary/device-software/kernel)。这些运算包括卷积、自注意力
（包括缩放点积注意力，即“Flash Attention”）、矩阵乘法、各类归一化、池化等等。

cuDNN 是 [CUDA 软件平台](/gpu-glossary/host-software/cuda-software-platform)应用层的
关键库，它的姊妹库是 [cuBLAS](/gpu-glossary/host-software/cublas)。PyTorch 等深度学习
框架通常使用 [cuBLAS](/gpu-glossary/host-software/cublas) 处理通用线性代数，比如构成
稠密（全连接）层核心的矩阵乘法；而对于卷积层、归一化例程和注意力机制等更专用的
原语，则依赖 cuDNN。

在现代 cuDNN 代码中，计算被表达为运算图，可以通过声明式的
[Graph API](https://docs.nvidia.com/deeplearning/cudnn/frontend/v1.14.0/developer/graph-api.html)
使用开源的
[Python 与 C++ 前端 API](https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/developer/overview.html)
来构建（注意不要与 [CUDA Graph](/gpu-glossary/host-software/cuda-graph) 混淆）。

该 API 允许开发者把一系列运算定义成图，cuDNN 随后可以对其进行分析并执行优化，
其中最重要的是运算融合。在运算融合中，像 Convolution + Bias + ReLU 这样的一串运算
会被合并（“融合”）成单个运算，并以单个
[内核](/gpu-glossary/device-software/kernel)运行。运算融合通过在整个运算
序列中把程序的中间结果保留在
[共享内存](/gpu-glossary/device-software/shared-memory)里，从而降低对
[内存带宽](/gpu-glossary/perf/memory-bandwidth)的需求。

这些前端与更底层的闭源
[C 后端](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/overview.html)交互，
该后端为遗留用例或直接的 C FFI 提供一套 API。

对于任意给定的运算，cuDNN 会维护多套底层实现，并使用（未公开的）内部启发式算法，
针对目标[流多处理器（SM）架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)、
数据类型和输入规模选出性能最佳的那一套。

cuDNN 最初成名于在 Ampere
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture) GPU 上
加速卷积神经网络。对于运行在 Hopper 尤其是 Blackwell
[SM 架构](/gpu-glossary/device-hardware/streaming-multiprocessor-architecture)上的
Transformer 神经网络，NVIDIA 则更倾向于强调
[CUTLASS](/gpu-glossary/host-software/cutlass) 库。

想了解更多关于 cuDNN 的信息，请参阅
[cuDNN 官方文档](https://docs.nvidia.com/deeplearning/cudnn/)，以及
[开源前端 API](https://github.com/NVIDIA/cudnn-frontend)。
