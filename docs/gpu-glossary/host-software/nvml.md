---
title: 什么是 NVIDIA 管理库？
abbreviation: NVML
---

NVIDIA 管理库（NVML）用于监控和管理 NVIDIA GPU 的状态。它可以暴露例如 GPU 的
功耗和温度、已分配的显存，以及设备的功耗上限和功耗限制状态。关于这些指标的
细节，包括如何解读功耗和温度读数，请参阅
[Modal 文档中的这一页](https://modal.com/docs/guide/gpu-metrics)。

NVML 的功能通常通过
[nvidia-smi](/gpu-glossary/host-software/nvidia-smi) 命令行工具访问，但程序也可以
通过各种包装库来访问，比如
[Python 的 pynvml](https://pypi.org/project/pynvml/) 和
[Rust 的 nvml_wrapper](https://docs.rs/nvml-wrapper/latest/nvml_wrapper/)。
