# vLLM Office Hours｜vLLM on AMD GPUs and Google TPUs（2024-08-21）完整学习笔记

> **视频**：[vLLM Office Hours - vLLM on AMD GPUs and Google TPUs - August 21, 2024](https://www.youtube.com/watch?v=ZlIr_QsXqOM)  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index 53）  
> **时长**：约 **48 分 13 秒**（`ffprobe` 实测 **2892.72 s**）  
> **主讲**：嘉宾 **Woosuk Kwon**（UC Berkeley PhD / vLLM Creator）；主持 **Michael Goin**（Neural Magic Eng. Lead / vLLM Committer）  
> **官方投影片**：[Google Slides](https://docs.google.com/presentation/d/141DSi37KlLbDIoSjODrO_6C01xrzCCKm)（导出需登录；本笔记截图取自原视频 **1920×1080** 全幅帧，含右上角讲者小窗）  
> **会话页**：[vLLM Office Hours #8](https://vllm.ai/office-hours)  
> **字幕来源**：YouTube **自动字幕**（English auto-generated；yt-dlp 遇 HTTP 429，改用 TubeAlfred 拉取）。专名、数字、代码以**屏幕为准**；口播纠偏见文末「数字核对与口播勘误」。  
> **本笔记目标**：读完可跳过原视频——覆盖硬件多样性策略、AMD ROCm / MI300X、Google TPU（v5e/v5p）、系统架构、benchmark、全部 Q&A。

---

## 目录

1. [片头与议程](#1-片头与议程)
2. [为何关注多样 AI 芯片](#2-为何关注多样-ai-芯片)
3. [vLLM 当前硬件版图](#3-vllm-当前硬件版图)
4. [同一套用户 API](#4-同一套用户-api)
5. [系统架构：Executor / Worker 抽象](#5-系统架构executor--worker-抽象)
6. [分布式：Megatron 式手工切分](#6-分布式megatron-式手工切分)
7. [两大范式：GPU vs 脉动阵列](#7-两大范式gpu-vs-脉动阵列)
8. [AMD MI300X 规格](#8-amd-mi300x-规格)
9. [在 AMD 上跑 PyTorch：ROCm](#9-在-amd-上跑-pytorchrocm)
10. [为 AMD 写 Kernel：HIP / CUTLASS / Triton](#10-为-amd-写-kernelhip--cutlass--triton)
11. [vLLM × AMD：合作、双仓库与功能表](#11-vllm--amd合作双仓库与功能表)
12. [AMD 性能对照](#12-amd-性能对照)
13. [Google TPU v5e / v5p 规格与成本](#13-google-tpu-v5e--v5p-规格与成本)
14. [在 TPU 上跑 PyTorch：PyTorch XLA](#14-在-tpu-上跑-pytorchpytorch-xla)
15. [vLLM × TPU：共享模型代码与 Pallas](#15-vllm--tpu共享模型代码与-pallas)
16. [TPU 静态形状与 Input Shape Bucketing](#16-tpu-静态形状与-input-shape-bucketing)
17. [TPU 功能表与延迟基准](#17-tpu-功能表与延迟基准)
18. [Q&A 全记录](#18-qa-全记录)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [资源与链接](#21-资源与链接)

---

## 1. 片头与议程

![标题页：vLLM Open Office Hours 2024-08-21，嘉宾主题 AMD GPU 与 Google TPU](slides/01_title.webp)

本场是 Neural Magic 主办的双周 **vLLM Open Office Hours**（会话 #8，2024-08-21）。

- **嘉宾专题**：Woosuk Kwon 讲 **vLLM 的多样硬件支持策略**，重点落在 **AMD GPU** 与 **Google TPU**——偏 **high-level**：怎么用、感觉怎样、架构如何拆，而不是把所有移植细节逐行讲完。
- **主持 / Q&A**：Michael Goin 穿插聊天区提问，并串预先收集的问题。
- 口播定位：没接触过 AMD/TPU 也能听；若你已经非常熟悉这两套栈，本场可能偏「导览」而非深潜。

录像描述提到的 Q&A 主题包括：性能数据在哪看、RedHat 9 上 ONNX/GGUF、LoRA / Prompt Adapter、FP8 KV cache 路线图等（详见第 18 节）。

---

## 2. 为何关注多样 AI 芯片

![Why Care About Diverse AI Chips：成本、可得性、降低锁定](slides/02_why_diverse.webp)

Woosuk 给出 **三个根本动机**（幻灯片三图标）：

1. **Cost Efficiency（成本效率）**  
   非 NVIDIA 的 AI 芯片，设计与售卖本来就要更「划算」，否则没人用。厂商往往压利润、给更大折扣，从用户侧应能预期 **更高性价比**。
2. **Availability（可得性）**  
   近几个月虽有改善，但在云上或机房里拿到 **规模化的 H100 / A100 集群** 仍不容易。硬件选项越多，越能在 NVIDIA 缺货时继续拿到算力。
3. **Minimizing Vendor Lock-in（降低供应商锁定）**  
   业务与研究都要控风险：不能被「能不能买到某家卡」卡住。

---

## 3. vLLM 当前硬件版图

![vLLM Hardware Support：NVIDIA / AMD / Intel / CPU / Neuron / TPU / Gaudi Coming soon](slides/03_hw_support.webp)

幻灯片列出的版图（口播补充说明）：

| 类别 | 代表 | 状态（2024-08） |
|---|---|---|
| GPU | **NVIDIA**、**AMD**、**Intel** GPU | 已支持；NVIDIA 仍是 **primary target** |
| CPU | **x86** 服务器 CPU（口播例：Intel Xeon；亦提及 AMD） | 已支持 |
| 定制加速器 | **AWS Inferentia / Trainium（Neuron）**、**Google TPU** | 已支持 |
| 即将加入 | **Intel Gaudi** | 幻灯片 **Coming soon!** |

口播强调：这几乎覆盖美国主要玩家在数据中心/云上「会认真考虑」的选项；其他后端在与硬件厂商协作中积极推进。

---

## 4. 同一套用户 API

![Same user APIs：vllm serve 与 Python LLM 接口](slides/04_user_api.webp)

**核心策略**：**所有硬件后端尽量提供相同的用户 API**，装好对应硬件的 vLLM 后，业务代码尽量不用改。

两类入口（屏幕示例，模型名以屏幕为准）：

1. **在线 Serving**：OpenAI-compatible server  
   ```bash
   vllm serve meta-llama/Meta-Llama-3.1-70B --tensor-parallel-size 8
   ```
2. **离线批推理**：Python  
   ```python
   from vllm import LLM
   prompts = ["Hello, my name is", "The capital of France is"]
   llm = LLM(model="meta-llama/Meta-Llama-3.1-70B",
             tensor_parallel_size=8)
   outputs = llm.generate(prompts)
   ```

口播补充：

- 一般情况 **不需要** 为 AMD/TPU 加特殊 CLI 参数，体验应接近「在 NVIDIA 上跑」。
- 现实中仍有少量 **仅某后端有意义的环境变量**；团队在收敛、消灭它们，以逼近「真正同一 API」。

---

## 5. 系统架构：Executor / Worker 抽象

![System Architecture：LLM Engine 与 Executor Worker 隔离后端](slides/05_sys_arch.webp)

简化架构（口播）：

- 上层 API：**`LLM` 类**（offline）与 **OpenAI API server**（online）都建在 **LLM Engine** 之上。
- Engine 内共享组件：**Scheduler、Tokenizer、Memory / KV 管理、模型定义** 等——尽量跨后端共用。
- 硬件相关部分抽到 **Executor & Worker 接口**：
  - **Executor**：如何拉起进程、广播输入、连接多卡/多机进程（不同硬件不同实现）。
  - **Worker**：如何在目标设备上真正跑模型，常配合 **tensor parallel**。
- 后端实例：口播点到 **GPU、TPU、Neuron、Gaudi、CPU** 等各自有 Executor/Worker，但共享同一套高层组件与用户 API。

---

## 6. 分布式：Megatron 式手工切分

![Distributed Inference：Megatron-style TP 切 MLP 与 Self-Attention](slides/06_distributed.webp)

口播结论：

- 业界在 NVIDIA 上常用的 **Megatron-style manual sharding（手工张量并行切分）**，在 **其他硬件上同样大体好用**。
- vLLM 因此对各后端沿用同一套 **manual partitioning**，用户侧继续用熟悉的 **`tensor_parallel_size`** 等参数。
- 声明：未来某些硬件可能改策略；但 **截至当时** 这套做法「generally works well」，并有助于保持简单用户 API。

---

## 7. 两大范式：GPU vs 脉动阵列

![Hardware Support 再强调：本场聚焦 AMD 与 Google TPU](slides/07_amd_section.webp)

口播把七类硬件收成 **两种范式**：

1. **GPU 路线**（「更好、更便宜的 GPU」）：**AMD GPU**（以及类似策略的 Intel GPU）——软件上尽量兼容 CUDA/PyTorch 生态。
2. **Systolic array / AI-focused 路线**（更专用、相对更简单）：**Google TPU**；**AWS Neuron（Inferentia/Trainium）**、**Intel Gaudi** 也偏这一侧。

本场用 **AMD** 与 **TPU** 分别代表这两条路。

---

## 8. AMD MI300X 规格

![AMD MI300X 与 NVIDIA H100：单卡与 8 卡节点规格表](slides/08_mi300x.webp)

幻灯片对比 **NVIDIA H100** vs **AMD MI300X**（数字以屏幕为准）：

### Device（1 GPU）

| 指标 | H100 | MI300X |
|---|---:|---:|
| TFLOPS（FP16/BF16） | **989** | **1,300** |
| TFLOPS（FP8） | **1,979** | **2,600** |
| HBM 容量（GB） | **80**（强调色） | **192**（强调色） |
| HBM 带宽（TB/s） | **3.3** | **5.3** |

### Node（8 GPUs）

| 指标 | H100×8 | MI300X×8 |
|---|---:|---:|
| PFLOPS（FP16/BF16） | **7.9** | **10.4** |
| PFLOPS（FP8） | **15.8** | **20.8** |
| HBM 容量（GB） | **640** | **1,536** |
| HBM 带宽（TB/s） | **26.4** | **42.4** |

口播要点：

- 几乎每个维度 peak 都更高；**FP8 也有约 2× 加速**（相对 FP16/BF16），类似 H100。
- **最喜欢的一点是 HBM 容量**：单卡 **192GB**，大于 H100 的两倍多 → 例如可把 **Mixtral 8×7B / Llama 70B** 量级模型 **单卡不量化** 塞下（口播示例；具体能否放下还取决于 KV 等，以实测为准）。
- **单节点 8×MI300X ≈ 1.5TB HBM** → 口播称可 **单节点不量化** 伺候 **Llama 405B** 量级，从而避开跨卡/跨机通信开销，成本效率潜力大。
- 更高 HBM 带宽 → 同卡数跑同模型时，也可能更快（取决于模型与优化）。

---

## 9. 在 AMD 上跑 PyTorch：ROCm

![How to Run PyTorch on AMD：装 ROCm 版 PyTorch，代码可不变](slides/09_pytorch_amd.webp)

![ROCm Software Stack：HIP / hipBLASLt / RCCL / hipCUB / AMD SMI](slides/10_rocm_stack.webp)

### 两步走（口播）

1. 不要装默认 CUDA 版 `torch`，去 PyTorch 官网装 **ROCm 版 PyTorch**（官方提供 pip wheel）。
2. **代码基本不用改**——这是 AMD 路线最「fancy」的地方。

### 为何能无缝

- 你在代码里写的 `cuda` tensor、大量 `torch.cuda.*`，在 AMD 上常能 **透明工作**（设备字符串仍可能写 `"cuda"`，由栈映射）。
- 原因：ROCm 有一套与 CUDA 生态 **对位** 的软件栈（幻灯片）：

| 角色 | NVIDIA | AMD ROCm |
|---|---|---|
| Kernel 语言 | CUDA C++ | **HIP** |
| GeMM | cuBLASLt | **hipBLASLt** |
| 通信 | NCCL | **RCCL** |
| 并行原语 | CUB | **hipCUB** |
| 管理 / 监控 | NVML（`nvidia-smi`） | **AMD SMI** |

PyTorch 建在这些库之上 → 用户态 PyTorch 程序大多可直接迁移。

---

## 10. 为 AMD 写 Kernel：HIP / CUTLASS / Triton

![How to Write Kernels：简单 CUDA 可转 HIP；TensorCore/PTX/CUTLASS 不可移植](slides/11_kernels_amd.jpg)

![Can OpenAI Triton be the answer：大多可移植，挑战是性能对齐手写 CUDA](slides/13_kernels_amd3.webp)

当「只跑 PyTorch」不够、必须写高性能 kernel 时，差异就来了：

### Software Differences（屏幕）

- **简单** CUDA kernel 可用工具 **自动转成 HIP**，但要 **重新编译**——**二进制不可移植**。
- 一旦包含下列内容，通常 **不可移植**，需用 HIP **重写**：
  - **TensorCore** 指令
  - **Async copy**
  - **Inline PTX**
- **推论**：用 **CUTLASS** 写的 kernel（口播举例：**FlashAttention** 一类库）**高度可能无法直接 port**，要在 HIP 侧重做。

### Hardware Differences（屏幕）

- **Warp size、shared memory、寄存器** 等资源不同。
- **Kernel knobs**（如 tile size）必须按 AMD **重新调参**。

### Triton 方向（屏幕 + 口播）

- **Triton kernel 在 NVIDIA ↔ AMD 之间大多可移植**。
- **关键挑战**：Triton 性能能否追上 **手写优化 CUDA**——社区仍在大量投入。
- vLLM：**部分 Triton kernel 已可在 AMD 上用**；同时仍有大量需 **专用 HIP kernel** 的路径。Triton 越普及，移植成本越低；否则仍要为 AMD 重写大量高性能路径。

**TL;DR（口播）**：只跑 PyTorch → 体感很顺；要写顶配 kernel → 必须进入 AMD/HIP 世界，尤其是 NVIDIA 上最强的那些 CUDA 实现。

---

## 11. vLLM × AMD：合作、双仓库与功能表

![vLLM is AMD go-to solution：Advancing AI 活动素材](slides/14_vllm_amd.webp)

![AMD Support Overview：主仓库 vs ROCm/vllm fork，Python 层共享](slides/15_amd_overview.webp)

![AMD Features：已支持 / under opt / WIP / 不支持](slides/16_amd_features.webp)

### 合作关系

- 口播：vLLM 与 AMD **合作紧密**，是 AMD 在 LLM 推理上的 **go-to solution**，并会在 **MI300X** 相关发布活动中露出。
- **AMD GPU backend 主要由 AMD 工程师贡献**；上游与 AMD 持续把新特性合入。

### 两个仓库（重要工程现实）

| 仓库 | URL（屏幕） | 说明 |
|---|---|---|
| 上游 vLLM | `https://github.com/vllm-project/vllm` | 主线；AMD 优化 **正在 upstream** |
| AMD fork | `https://github.com/ROCm/vllm` | **当时更多优化 / 更新特性** |

口播建议：若要 **峰值性能**，先跟 **ROCm/vllm** 文档走；同时相信多数优化会回到主仓库。

### 系统层如何共享（口播 + Overview 图）

- **Python 层全部共享**：Executor 抽象之上的 worker 流程、HIP/CUDA graph、PyTorch 模型、甚至部分 Triton kernel。
- **主要分叉在 C++/HIP vs CUDA kernel**：有没有对应 HIP 实现，决定功能是否「完整且够快」。

### 功能表（以屏幕符号为准）

**已支持（✓）**

- Paged Attention、Flash Attention  
- Tensor-parallel、**Pipeline-parallel**（口播：很新的特性，AMD 已跟上）  
- **FP8 quantization**、**FP8 KV cache**  
- Multi-LoRA serving、MoE、Vision language models  
- CUDA graph（**HIP graph**）

**功能可用但在优化（△ under opt）**

- Prefix caching、Chunked prefills、Speculative decoding  

**WIP（△）**

- AWQ quantization、Custom all reduce  

**不支持（✗）**

- GPTQ quantization、Encoder-decoder models、State space models  

口播：Prefix caching / chunked prefill / spec decoding 等 **功能上已能跑**，但 HIP kernel 优化仍落后 CUDA，故标 under opt。

---

## 12. AMD 性能对照

![AMD Performance：Llama-3 70B ~1.3x，Mistral-7B ~1.2x vs H100](slides/17_amd_perf.webp)

- 数据来源：口播称来自 **AMD 官方幻灯片**（Source 区曾引用 Advancing AI 素材）。
- 同卡数对比观感（屏幕柱状）：
  - **Meta Llama-3 70B**：**MI300X ~1.3×** vs H100  
  - **Mistral-7B**：**~1.2×**  
- 解释：HBM 带宽、容量与 peak FLOPS 全面更高时，同 **8 卡跑 70B** 或 **1 卡跑 7B** 都可能更快。
- 团队还在补更多公开 benchmark。

---

## 13. Google TPU v5e / v5p 规格与成本

![Google TPU v5e & v5p 对比 L4 / H100 规格与 GCP 时价](slides/19_tpu_specs.webp)

口播：从实践者视角，可把 TPU 想成「带更多约束的 GPU」；先看表。

最新一代两类（屏幕名 **v5e / v5p**；ASR 常听成 B5）：

- **e = efficiency**，**p = performance**  
- 口播类比：**v5e ≈ L4 档**；**v5p ≈ H100 档**（定位理解，非严格等价）。

### 设备级对照（以屏幕为准）

| 型号 | TFLOPS FP16/BF16 | HBM (GB) | HBM BW (TB/s) | GCP $/hr | 节点设备数 |
|---|---:|---:|---:|---:|---:|
| **TPU v5e** | **197** | **16** | **0.8** | **1.2** | 8 |
| **L4** | **121** | **24** | **0.3** | **1.0** | 8 |
| **TPU v5p** | **459** | **95** | **2.8** | **4.2** | 4 |
| **H100** | **989** | **80** | **3.3** | **11.1** | 8 |

口播解读：

- **v5e vs L4**：带宽约 **2.6–2.7×**（0.8 / 0.3），FLOPS 约高 **60%**，小时价却接近 → 性价比亮点。
- **v5p vs H100**：FLOPS 大约只有一半量级，但 GCP 上 **便宜很多**（表：**4.2** vs **11.1** $/hr），HBM 容量/带宽同档可比 → 再约 **2–3×** 价差意义上的成本优势。
- 幻灯片结论：**v5e 适合小模型（如 Llama 8B），v5p 适合大模型（如 Llama 405B）**。
- **关键限制**：**v5e/v5p 没有加速版 FP8**。芯片也许能表示 FP8，但无加速时速度接近 BF16；若要量化换算力，应用 **INT8**。

---

## 14. 在 TPU 上跑 PyTorch：PyTorch XLA

![How to Run PyTorch on TPUs：torch.compile + openxla](slides/20_pytorch_tpu.webp)

相对 AMD「装 ROCm 就能跑」，TPU 路径没那么直觉。口播梳理：

### 三条前端（实用上两条）

- **PyTorch**、**JAX**、（TensorFlow——多数人已不用，略）

### 共同后端

- **PyTorch XLA** 把 PyTorch 程序变成 **XLA graph**，再经 **OpenXLA** 编译成 TPU 可执行物。
- 走 JAX 则需把模型改写成 JAX；JAX 编译器同样落到 XLA。
- **要点**：两边若都做对，最终跑的是 **同类 XLA graph**，性能应接近。

### 简化代码（屏幕）

口播对应：`torch.compile(..., backend="openxla", fullgraph=True, dynamic=False)` 一类用法（精确参数以屏幕为准）。  
限制比 AMD 多：**不是总能编过**；vLLM 负责把复杂度藏起来，让 **Llama / Gemma / Mistral** 等能在 TPU 上跑起来。

---

## 15. vLLM × TPU：共享模型代码与 Pallas

![TPU Support Overview：共享 PyTorch 模型；GPU CUDA graph vs TPU torch.compile](slides/21_tpu_overview.webp)

![Pallas Kernels：Paged/Flash Attention、Grouped GeMM，经 PyTorch XLA wrapper 接入](slides/22_pallas.webp)

### 为何选 PyTorch XLA 而不是纯 JAX

- GPU / TPU 虽有不同 Executor/Worker，但要 **共享同一套 PyTorch 模型代码**。
- 好处：
  - 易支持 **新模型 / 自定义模型**
  - **无缝吃 Hugging Face checkpoint**（safetensors 等）
  - 其它代码复用（口播例：TP 启动时共用 **Ray** 相关工具）

### Pallas

- **JAX Pallas**：面向 TPU（也支持 GPU）的 kernel 语言，哲学接近 **OpenAI Triton**——可以像写 GPU kernel 一样「编程」TPU。
- JAX 仓库已有参考实现：**Paged Attention、Flash Attention、Grouped GeMM（MoE）** 等。
- vLLM 通过 **PyTorch XLA wrappers** 调用这些 Pallas kernel；Google 开源大量 kernel 是 TPU 后端能快速可用的重要原因。

---

## 16. TPU 静态形状与 Input Shape Bucketing

![Input Shape Bucketing：Prefill pad 到 2 的幂；Decode batch pad 到 16 的倍数](slides/23_bucketing.webp)

这是与 GPU 后端的 **关键体验差**：

- LLM 输入形状 `[batch_size, seq_len]` **两维都可能动态**。
- **TPU / XLA 要求静态形状** → 直接 eager 动态会翻车。
- vLLM 用 **bucketization（分桶）**：

**Prefill**

- 限制 **batch size = 1**（一次一条长序列 prefill）
- 将 **seq_len pad 到下一个 2 的幂**，按这些固定形状编译

**Decode**

- 新 token 的 seq 维恒为 1
- 将 **batch size pad 到下一个 16 的倍数**（口播也提到有时用 8）——用有限组形状覆盖多样 batch，避免编译爆炸

对比：GPU 上可 **eager** 自然处理动态 shape；TPU 上要靠分桶绕过静态形状约束。

---

## 17. TPU 功能表与延迟基准

![TPU Features：INT8 / multi-host TP 已有；FP8、prefix、VLM WIP](slides/24_tpu_features.webp)

![TPU Performance：Gemma-2B 与 Llama-8B 延迟柱状图](slides/25_tpu_perf.webp)

### 功能表（屏幕）

**已支持（✓）**

- Paged Attention、Flash Attention  
- Tensor-parallel、**Multi-host tensor-parallel**  
- **INT8** quantization、MoE、**Compilation cache**

**WIP（△）**

- FP8 quantization、Prefix caching、Vision language models  

**不支持（✗）**

- Speculative decoding、Chunked prefills、Multi-LoRA serving  
- GPTQ/AWQ、Beam search  

口播：与 **PyTorch XLA / JAX / TPU 团队** 合作推进 WIP 项。

### 延迟基准（屏幕；越低越好）

配置：**batch size 8，input 1024，output 128**

| 场景 | 对照 | 延迟 |
|---|---|---:|
| **Gemma-2B** | 1× L4 | **3.71 s** |
| | 1× TPU v5e | **1.59 s** |
| **LLaMA-8B** | 1× H100 | **1.31 s** |
| | 8× TPU v5e | **1.17 s** |

带宽注释（屏幕）：

- L4：**300 GB/s** vs TPU v5e：**819 GB/s**  
- 1× H100：**3.3 TB/s** vs 8× v5e 合计：**6.6 TB/s**

口播：结果仍偏早期，但已显示 TPU 在 GCP 价位相近时可更省延迟；后续会补更多 benchmark / profiling。

---

## 18. Q&A 全记录

![Let’s Get to Your Questions：预先收集的问题列表](slides/26_qa.webp)

### 18.1 TPU 是否支持 multi-host？有没有 Pipeline Parallel？

- **Woosuk**：**支持 multi-host tensor parallelism**；**不支持 pipeline parallelism**（当时）。
- 原因：GCP 上有 **Pod / Pod slice** 概念——多 host 通过高速互联紧耦合，可用 **大 TP** 切模型，不一定需要 PP。
- Michael：在 Google 基础设施上这套 TP 效果「amazing」。

### 18.2 性能数据在哪？有没有提交公开榜？

- Michael：vLLM 有新的 **performance dashboard**（口播域名破碎为 `perf. vm.`一类；社区常用入口多为 **perf.vllm.ai** 一类仪表盘——**以当时聊天区链接为准**）。
- 可看近几周 **per-commit** 吞吐变化、多种场景与硬件。
- 自评：仪表盘仍偏「有主见的默认配置」；项目还应更好展示量化格式、chunked prefill 开关等维度的 scaling。服务组合复杂，配置空间大。

### 18.3 Red Hat 9 上能否跑 ONNX / GGUF？

- **ONNX**：**不支持**。
- **GGUF**：社区贡献（口播致谢 **isotropy** 等）已在合入，**下一 release** 有望带上，并预期有 **tensor parallel**。
- Red Hat 本身：若基础 vLLM 能在该发行版跑起来，一般即可；无额外官方「RHEL 认证」叙事。

### 18.4 Out-of-tree / 私有模型集成

- 已有 **RFC** 做 out-of-tree / **plugin system**（口播人名近 **Kaow/Kao**，以 GitHub 为准）。
- 现状：注册 **新模型** 已较可用；还在推进注册 **新 scheduler**、甚至 **新硬件后端**。
- 建议：在 issues/PR 搜 **plugin system**。

### 18.5 AMD 是否支持 LoRA 与 Prompt Adapter？

- **Multi-LoRA / batched LoRA**：Michael 认为在改用 **Triton** 做 multi-LoRA 后端后，**应该已支持**（请 Woosuk 侧再确认）。
- **Prompt adapters**：较新；见过 PR，是否已合入需再查。
- 鼓励：即便 PR 已 merge，也可留言、用 GitHub 通知跟作者互动。

### 18.6 FP8 KV cache 路线图

- **NVIDIA 与 AMD GPU**：已有较好支持，但当时主要是 **存储侧** 省显存（KV 以 FP8 存取），**尚未与 attention 深度融合** 换 decode 速度。
- 融合加速依赖 attention 后端；将随 **FlashInfer / FlashAttention-3** 等对 FP8 attention kernel 的支持补上。
- **TPU**：当时基本 **还没有** FP8 KV；需要可开 issue。
- 长期：若把 compress/decompress 收成独立 **Triton** 一类路径，可减轻对每个 attention backend 的绑定。

### 18.7 Llama 3.1 405B FP8 在 MI300X？TPU 推理？无 PagedAttention 的加速器？

- **MI300X + FP8**：与 AMD 合作后，**FP8 backend 已能在 ROCm** 上跑；需正确 checkpoint。口播：**auto-FP8** 类 checkpoint 当时更顺；**compressed-tensors** 后端支持还在加。建议用 **nightly**。
- **TPU 推理**：可以跑，功能还在加。
- **无 PagedAttention 的 NPU 等**：架构上后端可插拔；已有 x86，甚至 **PowerPC** 也有一点支持。能否扩到 **Apple Silicon / 各类 NPU**，取决于贡献与需求。**关键前提：加速器能跑 PyTorch**（作为统一前端）。

### 18.8 收尾号召

![Get Involved With the Community](slides/27_community.webp)

- 提问题、开 issue、贡献代码；关注 **good first issue**。
- **最好的反馈方式是真正用 vLLM 做事**，才会知道缺什么、哪里坏。
- 录像几天后上 YouTube；欢迎对 Office Hours 形式提建议。
- **双周**继续办；报名后续场次。
- Neural Magic 在招人，大量工作与 vLLM 相关。

---

## 19. 工程经验

1. **先问「为什么上非 NVIDIA」**：成本、产能、防锁定——选型叙事要写进容量规划，而不只是跑分。  
2. **用户 API 统一是产品承诺**：装好对应构建后，优先验证 `vllm serve` / `LLM(...)` 无特殊参数能否跑通；把后端专属环境变量当技术债追踪。  
3. **Executor/Worker 边界要守住**：新硬件优先实现 Executor/Worker + kernel，而不是分叉 Scheduler/模型树。  
4. **TP 手工切分可跨硬件复用**：先用 `tensor_parallel_size` 验证；TPU 多 host 用 Pod 高速互联吃大 TP，别急着上 PP。  
5. **AMD：两套心智**——应用开发者装 ROCm PyTorch 即可；内核开发者必须面对 HIP/PTX/CUTLASS 不可移植清单。  
6. **要峰值性能先看 `ROCm/vllm`，再盯 upstream**：fork 领先是常态；生产要记录你跟的是哪条分支/提交。  
7. **MI300X 的「大 HBM」是能力点**：单卡/单节点少量化、少跨机，可能同时省钱与尾延迟；仍要用真实 KV/并发测算。  
8. **Triton 是移植杠杆，不是免费午餐**：可移植 ≠ 已达手写 CUDA 性能；关键路径仍可能要 HIP。  
9. **TPU 量化优先 INT8**：v5e/v5p 无加速 FP8；拿 FP8 权重去「赌」算力加速会失望。  
10. **TPU 必做 shape bucketing**：Prefill pad 到 2 的幂、Decode batch pad 到 16 倍数；编译缓存（Compilation cache）是配套能力。  
11. **选 PyTorch XLA 是为了共用 HF 模型代码**：换 JAX 重写能跑，但会丢掉与 GPU 后端的模型层共享。  
12. **Pallas 生态是加速器**：优先复用已有 Paged/Flash/Grouped GeMM，而不是从零写 TPU kernel。  
13. **功能表要分「能跑」和「跑得快」**：AMD 上 prefix/chunked/spec 可能功能可用但 under opt；别把 ✓ 当成已与 CUDA 同速。  
14. **看板 + 自建 profiling 双轨**：看 perf dashboard 的 commit 趋势，同时用自己的量化/chunk 配置压测。  
15. **插件化与 out-of-tree**：私有模型先走注册模型 API；跟 RFC/plugin 进展，避免长期硬 fork 全树。

---

## 20. 数字核对与口播勘误

| 主题 | 自动字幕/口误常见形态 | 建议理解（以屏幕/官方名为准） |
|---|---|---|
| 产品名 | VM / BLM / VRM / viala / realm | **vLLM** |
| 嘉宾名 | usok / PC student | **Woosuk Kwon**，UC Berkeley **PhD** |
| 公司 | neurom Magic | **Neural Magic** |
| 硬件 | MD GPU、Nidia、imedia、galdi、zun | **AMD GPU**、**NVIDIA**、**Gaudi**、**Xeon** |
| 软件栈 | Rockin / heat / Heap / kudak / Kura | **ROCm**、**HIP**、**CUDA** |
| 并行 | tenser parm、pipeline parm、shorting | **tensor parallel**、**pipeline parallel**、**sharding** |
| 量化 | FPA / FBA / intake / it 8 | **FP8**、**INT8** |
| TPU 型号 | B5e / B5p / TPB 5e / DP 5p | **TPU v5e / v5p** |
| 编译栈 | pyri xlaa / open Excel / Jacks / palas | **PyTorch XLA**、**OpenXLA**、**JAX**、**Pallas** |
| 特性 | preface cing、trunk prefills、Bachelor Laura | **prefix caching**、**chunked prefills**、**batched LoRA** |
| 仓库 | vilm-project、ROCm/vilm | **vllm-project/vllm**、**ROCm/vllm** |
| 性能站 | per. vm. | 聊天区所贴 dashboard（常写作 **perf.vllm.ai** 一类，以链接为准） |
| GGUF 贡献者 | isotropy | 口播致谢名，以 PR 作者为准 |
| 插件 RFC | kaow | 以 GitHub 用户名为准 |
| MI300X HBM | — | 屏幕 **192 GB / 卡**，**1536 GB / 8 卡** |
| H100 HBM | — | 屏幕 **80 GB / 卡**，**640 GB / 8 卡** |
| AMD 相对加速 | — | 屏幕 **~1.3×（70B）**、**~1.2×（7B）** |
| TPU 延迟 | — | Gemma-2B：**3.71→1.59 s**；Llama-8B：**1.31→1.17 s** |
| GCP 时价 | — | 屏幕 v5e **$1.2**、L4 **$1.0**、v5p **$4.2**、H100 **$11.1** /hr |
| Decode pad | 口播「16 or 8」 | 幻灯片写 **multiple of 16** |

**说明**：自动字幕大量滑窗重复与专名崩溃；笔记语义以 **幻灯片 + 校正后口播** 为准。官方 PDF/PPT 导出本次未拿到（Google 登录墙），截图全部来自视频 **1920×1080** 全幅帧（含讲者小窗，未做左对齐裁切）。

---

## 21. 资源与链接

- 视频：https://www.youtube.com/watch?v=ZlIr_QsXqOM  
- 投影片：https://docs.google.com/presentation/d/141DSi37KlLbDIoSjODrO_6C01xrzCCKm  
- Office Hours 索引：https://vllm.ai/office-hours  
- 报名：https://hubs.li/Q02Y5Pbh0 （亦见录像描述）  
- 上游 vLLM：https://github.com/vllm-project/vllm  
- AMD fork：https://github.com/ROCm/vllm  
- GitHub 公告 issue：https://github.com/vllm-project/vllm/issues/7657  
- Neural Magic：https://neuralmagic.com  

---

*笔记整理自 2024-08-21 场次；硬件支持与 fork/upstream 状态随版本快速变化，落地前请核对当前文档与 release notes。*
