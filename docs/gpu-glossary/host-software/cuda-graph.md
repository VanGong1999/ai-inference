---
title: 什么是 CUDA Graph？
---

CUDA Graph 是一张由[内核](/gpu-glossary/device-software/kernel)启动以及其他
工作构成的图，可以由主机一次性提交给设备。

CUDA Graph 的主要使用场景，是降低主机在短时间内识别、配置并提交大量
[内核](/gpu-glossary/device-software/kernel)所带来的
[开销](/gpu-glossary/perf/overhead)。每次启动大约需要若干微秒，因此如果需要在几
毫秒内启动数百个[内核](/gpu-glossary/device-software/kernel)，这部分开销
会非常明显。[低延迟 LLM 推理](https://modal.com/docs/guide/high-performance-llm-inference)
通常就属于这种情况。

CUDA Graph 最常见的创建方式是通过
[CUDA Runtime](/gpu-glossary/host-software/cuda-runtime-api) 中的流捕获 API，它可以把
单个 CUDA 流上发生的所有操作捕获下来，之后再重放，例如

```cpp
// 捕获
cudaStreamBeginCapture(stream);
kernelGemm<<<{32, 20},64,19200,stream>>>(a, b, c);
kernelEpilogue<<<{256,2},{8,32},0,stream>>>(c, c);
cudaStreamEndCapture(stream, &graph);

// 启动
cudaGraphInstantiate(&graphExec, graph, flags);
cudaGraphLaunch(graphExec, stream);
```

NVIDIA 在[这里](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
记录了 [CUDA Runtime](/gpu-glossary/host-software/cuda-runtime-api) 对 CUDA Graph 的
接口。

该 API 被 PyTorch 封装，例如通过 `torch.cuda.graph` 上下文管理器，这也是在神经网络
训练和推理中通常捕获 CUDA Graph 的方式。

下面是一个示例 CUDA Graph，捕获自一块执行 `torch.Linear` 层的 B200 GPU：

```
┌─────────────────────────────────────────────────────────────────────────┐
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          NODE 0: KERNEL                           │  │
│  ├───────────────────────────────────────────────────────────────────┤  │
│  │  ID:         0 (topoId: 1)                                        │  │
│  │  Kernel:     cutlass3x_sm100_simt_sgemm_f32_f32_f32_f32_f32_      │  │
│  │              64x32x16_1x1x1_3_tnn_align1_bias_f32_relu            │  │
│  │              <<<{32,20},64,19200>>>                               │  │
│  │  Node handle: 0x0000564604539520                                  │  │
│  │  Func handle: 0x0000564603AFCC00                                  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                              │                                          │
│                              │                                          │
│                              ▼                                          │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                          NODE 1: KERNEL                           │  │
│  ├───────────────────────────────────────────────────────────────────┤  │
│  │  ID:         1 (topoId: 0)                                        │  │
│  │  Kernel:     _ZN8cublasLt8epilogue4impl12globalKernelILi8E...     │  │
│  │              <<<{256,2},{8,32},0>>>                               │  │
│  │  Node handle: 0x0000564604539C88                                  │  │
│  │  Func handle: 0x00005646044770F0                                  │  │
│  └───────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

注意，[内核](/gpu-glossary/device-software/kernel)是通过指针标识的，例如
`0x564603AFCC00`。输入和输出同样由指针定义。这些以及其他对设备资源的引用会阻止
CUDA Graph 被序列化，使其不可移植，除非完整地对主机和设备内存进行
[检查点保存并随后恢复](https://modal.com/docs/guide/memory-snapshots)。
