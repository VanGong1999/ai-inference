# vLLM Office Hours #22：vLLM V1 入门（Intro to vLLM V1）课程笔记

> **视频**：[vLLM Office Hours #22 - Intro to vLLM V1 - March 27, 2025](https://www.youtube.com/watch?v=jmzIvQZCLZM)
> **频道**：Neural Magic **时长**：59:06 **上传**：2025-03-28
> **主讲**：Michael Goin（Red Hat 首席软件工程师、vLLM 核心 committer），主持人 Sasha
> **系列**：播放列表 PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 第 40 集
> **官方幻灯片**：<https://docs.google.com/presentation/d/13ZDXBP2APgTqY3j1A74zZMDaoGXaRUoh/edit>
>
> 笔记依据视频的英文自动字幕和幻灯片画面整理，截图都是视频原画面。⏱ 时间戳可以点击跳转到原视频对应位置。

---

## 一句话概述

vLLM 从 **v0.8.0** 开始默认启用 **V1 引擎**。V1 重写了 vLLM 的"内核"（调度器、内存管理、模型执行、API 服务器），用户 API 和模型定义不变。它统一了 prefill 和 decode 的调度，改用分段 CUDA Graph，把各项优化默认打开（"零配置"），目标是把 CPU 开销降到接近零、提高 GPU 利用率。

## 学习目标

学完这节课，你应该能够：

1. 说出 vLLM 是什么、支持哪些模型、硬件和推理特性。
2. 了解 v0.8.0 / 0.8.1 / 0.8.2 的主要更新，尤其是会影响现有部署的**破坏性变更**（seed、generation_config 默认值、CUDA 版本）。
3. 理解 V1 **改了什么、没改什么**，以及为什么要改。
4. 讲清 V1 的**简化调度器**：用 `{request_id: num_tokens}` 统一 prefill、chunked prefill、decode 和 prefix caching。
5. 讲清**分段 CUDA Graph（Piecewise CUDA Graphs）**的原理和取舍。
6. 知道 V1 目前支持哪些功能、正在做哪些、哪些不再计划支持，以及 DeepSeek 在 V1 上的性能表现。

---

## 课程结构（视频章节）

| 时间 | 章节 |
|---|---|
| [00:00](https://youtu.be/jmzIvQZCLZM?t=0) | 开场与近期动态 |
| [03:13](https://youtu.be/jmzIvQZCLZM?t=193) | vLLM 简介与 v0.8 新特性 |
| [20:10](https://youtu.be/jmzIvQZCLZM?t=1210) | vLLM V1 是什么、为什么、关键改动（调度器、分段 CUDA Graph） |
| [40:04](https://youtu.be/jmzIvQZCLZM?t=2404) | V1 现状与收益 |
| [44:15](https://youtu.be/jmzIvQZCLZM?t=2655) | 性能基准（DeepSeek R1） |
| [45:14](https://youtu.be/jmzIvQZCLZM?t=2714) | Q1 路线图 |
| [48:27](https://youtu.be/jmzIvQZCLZM?t=2907) | 问答与结束 |

---

## 第 1 部分：开场与近期动态

### 1.1 本期议程 ⏱ [00:10](https://youtu.be/jmzIvQZCLZM?t=10)

![本期议程](images/01_0003.webp)

- **项目更新**：过去约 3 周发布了 vLLM **v0.8.0**，之后的 **v0.8.1、v0.8.2** 是稳定性和 bug 修复的补丁版本。要点有三：
  - **V1 后端默认开启**。主讲人希望这次切换对用户无感；在很多定义明确的情况下，仍会**自动回退到 V0**。
  - **DeepSeek 优化**：持续调优性能，并加入新算法。
  - **新模型**：Gemma 3、Mistral 3.1、Phi-4（多模态）、QwQ、Zamba2 等。
- **今天的主题**：Intro to vLLM V1。
- **后续 Office Hours**：
  - 4 月 10 日：深入讲 **LLM Compressor**（vLLM 项目下的模型压缩、量化工具）。
  - 4 月 24 日：Google 的 Chengji Yao 讲 vLLM 在 **Google TPU** 上的性能优化（尤其是 V1）。
- **纽约 vLLM Meetup**：5 月 7 日。上一次波士顿场办得很成功，所以这次在东海岸再办一场。

---

## 第 2 部分：vLLM 简介

### 2.1 About vLLM：开源模型服务的事实标准 ⏱ [03:15](https://youtu.be/jmzIvQZCLZM?t=195)

![About vLLM](images/02_0040.webp)

**vLLM 是什么**：一个快速、易用的开源推理服务器，也是知名度和使用量最高的那个，事实上已经是开源模型服务的标准。

幻灯片上的启动命令示例（原样保留）：

```bash
vllm serve neuralmagic/Meta-Llama-3.1-405B-Instruct-FP8 --tensor-parallel-size 8
```

**为什么它成了标准**：
- **模型覆盖广**：Hugging Face Transformers 上的 LLM 基本都能在 vLLM 上跑。很多公司和学术实验室的研究成果会直接合进 vLLM，或者在 fork 里拿 vLLM 做对比，所以社区、工业界和学术界的贡献都会流向它。
- **硬件多样**：在 NVIDIA GPU 上性能很好；由于架构开放、基于 PyTorch，也支持 AMD GPU、Google TPU、AWS Neuron、Intel Gaudi，以及 x86/ARM CPU。
- **生态规模**（幻灯片）：下载量数百万、贡献者超过 800 人、赞助方超过 20 家；GitHub Star 曲线持续线性增长，截图显示 2025 年 2 月约 3.6 万。

**推理特性全景**（幻灯片 + 讲解）：

| 类别 | 内容 |
|---|---|
| 模型类型 | 文本、Embedding、多模态、奖励模型（Reward Modeling）；正在做 **Omni 模型**（多模态输入**和**多模态输出） |
| 量化 | INT8、FP8、GPTQ、AWQ、KV Cache 量化（主讲人自己主要做这块） |
| 系统级优化 | **Chunked Prefill**（分块预填充，用于调度）、**Automatic Prefix Caching**（自动前缀缓存，加快 prefill，降低首 token 时延 TTFT）、**Multi-LoRA**（多个微调模型高效共用一个服务）、**投机解码**、**Disaggregated Prefill**（PD 分离，大规模服务用） |
| 应用级功能 | Tool/Function Calling、Structured Outputs（结构化输出），即闭源 API 里常用的能力 |
| 并行 | 张量并行（TP）、流水线并行（PP）、专家并行（EP）、数据并行（DP） |

### 2.2 Red Hat 对 vLLM 的贡献 ⏱ [05:45](https://youtu.be/jmzIvQZCLZM?t=345)

![Red Hat Contributions to vLLM](images/03_0070.webp)

Red Hat 是 vLLM 最大的商业贡献者之一，同时提供企业级的 vLLM 发行版。主讲人团队主要做这几块：

- **推理内核**：FP8/INT8 CUTLASS `scaled_mm`、W4A16 Marlin/Machete、2:4 W8A8 稀疏线性层、MoE Grouped GEMM。
- **torch.compile 集成**：接入 Torch Dynamo 和 Inductor，加上自定义融合 pass（量化算子融合、GEMM 与集合通信融合）。主讲人说，在一个用户友好的 Python/PyTorch 推理框架里加图编译器，对低延迟场景和高级算子融合都很有价值。
- **系统开销**：v0.6.0 时做了 MQLLM 和异步输出处理；V1 时做了 AsyncLLM、EngineCore 和张量并行。目标是去掉 CPU 开销、提高 GPU 利用率。
- **生产特性**：Prometheus 指标、Grafana 看板，以及结构化生成、工具调用、新模型架构等开源集成。
- **压缩**：`llm-compressor` 框架和 `compressed-tensors` 格式已捐给 vLLM 项目，支持 W8A8、GPTQ、AWQ、HQQ 等。设计目的之一是：引入新的量化或稀疏算法时，**不用每次都发明新的 checkpoint 格式**。
- 流程图：HF 模型 + 数据集 → LLM Compressor（GPTQ / SparseGPT / SmoothQuant 等算法）→ Compressed Tensors 格式的 checkpoint → vLLM 高性能推理（HTTP / Python 调用）。

### 2.3 Red Hat AI 中的 vLLM ⏱ [07:30](https://youtu.be/jmzIvQZCLZM?t=450)

![vLLM Inference Server in Red Hat AI](images/04_0091.webp)

Red Hat AI 的定位是"在混合架构上交付优化过的模型和 vLLM"：上层是各家模型（Llama、Qwen、DeepSeek、Gemma、Mistral、Molmo、Phi、Nemotron、Granite），中间是 vLLM，下层是各种加速器（NVIDIA、AMD、Google TPU、AWS Neuron、Intel Gaudi、CPU），部署形态覆盖物理机、虚拟机、私有云、公有云和边缘。宣传语是"用一个平台在各种加速器和 OEM 上跑你的模型"。

---

## 第 3 部分：vLLM v0.8.0 有哪些更新

> 这一版共 **523 个 commit、166 位贡献者，其中 68 位是新贡献者**；项目总贡献者已超过 800 人。

### 3.1 V1 默认开启 + DeepSeek 优化 ⏱ [07:55](https://youtu.be/jmzIvQZCLZM?t=475)

![v0.8.0：V1 与 DeepSeek](images/05_0120.webp)

**V1 部分**：
- 对受支持的场景，V1 引擎**默认启用**（#13726）。哪些场景受支持，看官方的 *V1 user guide*，团队会持续更新这份文档。
- **想关闭 V1**：设置环境变量 `VLLM_USE_V1=0`，并且请去 GitHub 提 issue 说明原因（也可以在 vLLM 开发者 Slack 里反馈）。
- 这一版主要补齐"最后一公里"，也就是那些在服务启动时定不下来、按请求生效的功能：各种**采样参数**、**结构化输出**、**LoRA**；另外还有 prompt logprobs 与 prefix caching 的兼容、滑动窗口与 prefix caching 的兼容、**可插拔调度器**（#14466）、`SupportsV0Only` 模型协议、指标增强、Pipeline Parallelism 增强、**N-gram 投机解码**等。

**DeepSeek 部分**（团队称在最新版 vLLM 上跑 DeepSeek 达到了业界领先的性能）：
- **MLA（多头潜在注意力）优化**：
  - 集成 DeepSeek 开源的 **FlashMLA** kernel，作为新的后端，带来性能提升。
  - 正在集成 **FlashAttention 3 的 MLA** 实现，预计下个版本可用。
  - V1 支持 MLA。这对性能提升很大，后面有基准数据。
  - MLA 支持 chunked prefill，并做了整体的内存和性能优化。
- **专家并行（EP）+ 数据并行（DP）**：在原有的 TP、PP 之外新增，适合跨多卡、多节点部署同一个模型来追求**高吞吐**。
  - ⚠️ 主讲人原话大意："这还**不是银弹**"。DP 目前会拖累**延迟**场景，团队正在调优。如果你关心的是吞吐，很值得去研究 DP。
  - 新参数：`enable_expert_parallel`（#14305）。
- **MTP（多 token 预测）**：现在支持一次预测**多于一个** token（k > n_predict）。在**低并发、追求低延迟**的场景里，可以用 DeepSeek 自带的 MTP 层做投机解码，每次前向多出几个 token，提升有效吞吐。
- **Pipeline Parallelism**：改进切分方式，缓解显存占用忽高忽低的问题。
- **GEMM**：给块量化的 CUTLASS kernel 加了 streamK。

### 3.2 新模型、Blackwell、破坏性变更、依赖更新 ⏱ [11:45](https://youtu.be/jmzIvQZCLZM?t=705)

![v0.8.0：新模型、Blackwell、Breaking Changes、Updates](images/06_0142.webp)

**新模型**：Gemma 3、Mistral Small 3.1、Phi-4-multimodal-instruct、Grok1、QwQ-32B（含工具调用）、Zamba2。

**NVIDIA Blackwell**：支持 **NVFP4** 的 CUTLASS GEMM、Blackwell FP8 GEMM、FlashAttention 的 Blackwell 支持，以及 **ModelOpt FP4 checkpoint**。这意味着可以直接跑 NVIDIA 发布的 NVFP4 格式模型（如 Llama 70B）。团队也在把 NVFP4 加进 llm-compressor。

**⚠️ 破坏性变更（重点）**：
1. **`seed` 默认值改为 `None`**（#14274），向 PyTorch 和 Hugging Face 的行为看齐。
   - 👉 **需要可复现时，一定要显式设置固定的 seed**。
2. **默认使用模型自带的 `generation_config`**（#12622）。HF 模型卡里通常附带模型方推荐的 temperature、top_p、top_k 等采样参数；以前 vLLM 默认用 OpenAI API 的那套默认值，现在改成跟 HF 一样遵循模型的 generation_config。
   - 主讲人承认这个改动"有点主观"，但支持的声音更多。
   - 👉 **建议**：如果你在意采样参数，**每次请求都显式传**，不要依赖默认值。
3. 模型 forward 方法去掉了 `kv_cache` 和 `attn_metadata` 参数，改由 attention 后端通过 `forward_context` 获取（影响自定义模型的开发者）。
4. 几个请求耗时指标（`vllm:time_in_queue_requests`、`vllm:model_forward_time_milliseconds`、`vllm:model_execute_time_milliseconds`）已废弃，后续会删除。用 Prometheus 做监控的人需要留意。

**依赖更新** ⏱ [14:30](https://youtu.be/jmzIvQZCLZM?t=870)：
- 终于支持 **PyTorch 2.6.0**。
- pip wheel **默认改用 CUDA 12.4 构建**。CUDA 12.1 版本的 wheel 还放在 vLLM 自己的 wheel 服务器上，需要的话得**手动安装**。
- 之后 CUDA 默认版本会更新得更勤，尽量跟 PyTorch 的 CUDA 版本保持一致。原因有二：Blackwell 需要 **CUDA 12.8**；NVIDIA 反馈 12.8、12.9 对性能影响明显。
- 其他：Python 3.9 类型标注、Ray 2.43，aiohttp 和 jinja2 升级修复了 CVE。

### 3.3 前端 API、推理模型输出、PD 分离、LoRA、VLM ⏱ [15:50](https://youtu.be/jmzIvQZCLZM?t=950)

![v0.8.0：Frontend API 等](images/07_0191.webp)

- **API Server 新增**：
  - `/load` 端点（负载统计）、`/is_sleeping` 端点。睡眠/唤醒相关能力在 **RLHF 工作流**里很有用。
  - `/score` 端点支持 embedding 模型；支持图像 embedding 输入；支持请求参数 `return_tokens_as_token_id`；请求里的 `model` 参数改为可选；HTTP 服务支持 SSL 证书轮换。
  - **Transcription API 支持流式输出**：兼容 OpenAI 的音频转写接口（Whisper），现在可以流式返回。
- **推理（Reasoning）模型的结构化输出**（重点）：以前推理模型的思考过程直接混在 `content` 里；现在 vLLM 会**自动把 reasoning 部分过滤出来**，放进响应里单独的 reasoning 字段。应用层很容易就能丢掉或单独展示思考过程。同时支持 outlines 引擎配合 reasoning 输出，流式示例也改用 OpenAI 官方库。
- **CLI**：新增 **`vllm bench`** 命令行工具，目前比较简单，主要做在线服务（serving）基准测试。
- `LLM` API 兼容 `torchrun` 启动。
- **Disaggregated Serving**：通过 **LMCache connector** 支持 KV cache 卸载和 PD 分离，并支持 chunked prefill。还在持续开发，暂时没有可以专门汇报的进展。
- **LoRA**：TransformersModel 支持 LoRA；性能分析时会计入 LoRA 占用的显存；Gemma3ForConditionalGeneration 支持 LoRA；移除了 SGMV/BGMV kernel。
- **VLM**：通用化多模态 processor 的 prompt 更新；废弃 OOT 多模态模型的旧 input mapper。

### 3.4 硬件支持、Bug 修复 ⏱ [17:55](https://youtu.be/jmzIvQZCLZM?t=1075)

![v0.8.0：Hardware Support](images/08_0216.webp)

- **AMD（ROCm）**：V1 有了基础的 AMD 后端，用的是 **Triton attention backend**。目标是让上游 vLLM 在 AMD 上的性能追平 AMD 自己维护的 ROCm fork，让上游 vLLM 成为跑 ROCm GPU 最好的选择。另有 MLA 的 chunked prefill、DeepSeek V3 在 AMD 上的性能提升、MoE FP8 块量化调优等。
- **TPU**：V1 的 TPU 后端引入了新的 **ragged paged attention kernel**，性能提升很多（波士顿 meetup 上展示过），已经"很接近应有水平，可以和 GPU 比一比"。另外支持了 TP（经 Ray）、多模态，prefix caching 默认开启。
- **AWS Neuron**：继续扩展在 V1 后端的支持。
- **CPU**：升级到 torch 2.6，CPU 后端支持 FP8 KV cache。新增 **IBM Z 大型机（s390x 架构）** 的 CPU 后端，也就是说 vLLM 能在大型机上跑了。
- 插件：去掉模型和层里写死的 cuda；allgather 改由 platform 提供。
- Bug 修复示例：H20 上 MoE 非法内存访问、DeepSeek V2 的 FP16 溢出、xgrammar 共享上下文以减少离线引擎的拷贝开销等。

### 3.5 开发者工具与文档 ⏱ [19:40](https://youtu.be/jmzIvQZCLZM?t=1180)

![v0.8.0：Developer Tooling & Documentation](images/09_0237.webp)

- 基准测试数据集整合，CI 新增 `RELEASE.md`。
- 新文档：**RLHF 文档**、**Nsight profiling 指南**（主讲人写的）、**K8s 部署指南**、`torch.compile` 集成的开发者文档。
- 主讲人说：**需要什么文档就告诉团队**，用户的请求很有帮助。

---

## 第 4 部分：vLLM V1 是什么、为什么要做

### 4.1 What is vLLM V1? ⏱ [20:36](https://youtu.be/jmzIvQZCLZM?t=1236)

![What is vLLM V1](images/10_0250.webp)

**定义**：根据 V0 积累的经验，**重新设计 vLLM 的"核心"**。

| 不变（Unchanged） | 改变（Changed） |
|---|---|
| **用户层 API**（API Server 的接口、Python 的 `LLM` 类） | **调度器（Scheduler）** |
| **模型定义**（除了少量细节） | **内存管理器（Memory Manager）** |
| GPU kernel | **模型执行器（Model Runner）** |
| 工具函数等 | **API Server**（内部实现） |

要点：
- 要改的是**调度、内存管理、TP/PP 下模型执行的编排方式、用几个进程跑模型、前后端之间的异步方式**。
- 核心目标是**降低 Python 带来的 CPU 开销**，提高 GPU 利用率，让每次前向跑得更快更密。
- 🔑 **对用户来说，V1 不应该改变任何使用方式**；对往 vLLM 里加模型的厂商来说，也只有少量细节变化。

### 4.2 Why vLLM V1? 四大目标 ⏱ [22:30](https://youtu.be/jmzIvQZCLZM?t=1350)

![Why vLLM V1](images/11_0275.webp)

1. **代码简单、模块化、容易改（easy-to-hack）**
   - 例子：`vllm/v1/core/scheduler.py` 只有 **608 行**，V0 的调度器**超过 2000 行**。
   - 主讲人说，代码行数这个指标有缺陷，但很能反映复杂度。一个先来先服务、支持简单投机解码的基础调度器，本来就应该很简单。
2. **CPU 开销接近于零**
   - 单靠简化，CPU 开销就大幅下降，而且**还没用上异步调度**，现在仍是同步调度。
   - 高并发时 V1 的吞吐明显高于 V0：V0 的 CPU 耗时会随请求数**线性增长**，V1 把这部分开销和 GPU 执行分得更开。
3. **把所有关键优化（缓存、投机解码等）统一进一个架构**
4. **零配置**：功能和优化**默认开启**
   - V0 的问题：开关太多，很多优化要手动开。比如 **prefix caching 在 V0 默认关闭**，而且这是个"坑"（foot-gun）：如果请求之间根本没有缓存命中，开了反而**变慢**，所以只能推荐给高级用户。
   - V1 重新实现了 prefix caching，做到**零开销**，并把它移出 GPU 的关键阻塞路径，所以可以默认开启。
   - 同理，N-gram 投机解码、结构化输出的 **jump decoding**（已知接下来 7 个 token 是什么，算力又够，就直接一起算）也希望默认开启。
   - 👉 好处：随着更多负载迁到 V1，需要设的 flag 和环境变量越来越少，调参时间可以省下来去搭更大的推理系统。

### 4.3 V1 的四个关键改动 ⏱ [26:15](https://youtu.be/jmzIvQZCLZM?t=1575)

![Key changes in vLLM V1](images/12_0318.webp)

1. **优化引擎循环和 API Server**：把 API Server 等工作从主循环里拆出去，彼此分离。
2. **简化调度器**：代码更少，逻辑更简单，CPU（Python）上花的时间更少。
3. **重新实现分布式推理**：比如 TP 时会**在各 worker 上复制部分状态，以减少 worker 之间的通信**，规模越大越重要。
4. **分段 CUDA Graph（Piecewise CUDA Graphs）**

> 本讲只详细讲第 2 点和第 4 点，其余可以看 vLLM 的设计文档。

---

## 第 5 部分：简化调度器（重点）

### 5.1 同步单步调度 + 默认 chunked prefill ⏱ [27:35](https://youtu.be/jmzIvQZCLZM?t=1655)

![Simplified Scheduler 总览](images/13_0340.webp)

**V0 的历史包袱**：vLLM 一开始并不是按 chunked prefill 设计的，这个功能是后来加的，很多东西都得硬塞进去适配。V0 的调度器里 prefill token、prefix 命中的 prefill token、decode token 各算一类，非常复杂。

**V1 的做法**：
- **同步、单步（single-step）调度器**。
  - V0 有 `num_scheduler_steps`（**multi-step 调度**），一次调度多个前向，用来摊薄 CPU 开销。主讲人直说这是个 **hack**：复杂度高，复杂场景下**不利于延迟**，和**投机解码配合得也不好**，抽象本身就不对。
  - V1 回到单步调度，思路变成：**把调度本身做得足够便宜**，就不用做这种取舍。
- **默认开启 chunked prefill**（也叫 *Dynamic SplitFuse*）。
- 🔑 **每一步的调度结果就是一个字典**：`{request_id: num_tokens}`。

**图例解读**（token 预算 = 10，对应 vLLM 参数 `max_num_batched_tokens`，也叫 chunk size）：

| Step | 调度器输出 | 解释 |
|---|---|---|
| 0 | `{R1: 3, R2: 5, R3: 2}` | R1、R2 的 prompt 全部 prefill（3+5），剩下 2 个预算给 R3 先做一块 prefill |
| 1 | `{R1: 1, R2: 1, R3: 8}` | R1、R2 各 decode 1 个 token，R3 继续 prefill 8 个 token |
| 2 | `{R1: 1, R2: 1, R3: 2}` | R3 剩下的 prefill 加上 R1、R2 的 decode |
| 3 | `{R1: 1, R2: 1, R3: 1}` | 三个请求都在 decode |

### 5.2 统一 prefill 和 decode：V1 里没有这两个概念 ⏱ [30:20](https://youtu.be/jmzIvQZCLZM?t=1820)

核心规则：调度器只看两个量的**差值**：
- `num_computed_tokens`：已经算过的 token 数（幻灯片写作 `num_compute_tokens`）
- `len(all_token_ids)`：这个请求目前所有 token 的数量（prompt + 已生成）

本步调度量 = min(本步还能算多少, 还剩多少没算)。

**例 1：普通的 prefill 和 decode**

![Ex1 Prefill & Decode](images/14_0370.webp)

- 输入 "AI is the future of"，`num_computed_tokens = 0`，一次调度 5 个 token，相当于 prefill。
- 之后 `num_computed_tokens = 5`，新 token "tech" 只差 1 个，调度 1 个 token，相当于 decode。

**例 2：Chunked prefill** ⏱ [31:25](https://youtu.be/jmzIvQZCLZM?t=1885)

![Ex2 Chunked prefills](images/15_0378.webp)

- 每步最多处理 3 个 token，而一共有 5 个要算：第一步算 3 个，`num_computed_tokens` 变为 3，下一步算剩下的 2 个。

**例 3：Prefix caching** ⏱ [31:35](https://youtu.be/jmzIvQZCLZM?t=1895)

![Ex3 Prefix caching](images/16_0384.webp)

- 前两个 token "AI is" **命中缓存**，直接把 `num_computed_tokens` 设为 2，只调度剩下的 3 个 token。

> 💡 **关键理解**：prefill、chunked prefill、decode、prefix caching，在 V1 里都只是"还剩多少 token 没算"这一件事。调度逻辑因此大大简化，也很自然地支持了投机解码等扩展。

### 5.3 当前调度策略和下一步 ⏱ [32:15](https://youtu.be/jmzIvQZCLZM?t=1935)

![Scheduler Next Steps](images/17_0395.webp)

- **现状**：调度器内置**先来先服务（FCFS）**策略，并且**能感知 prefix cache**，这对 prefix caching 的性能很关键。
- **下一步 1**：支持更多调度策略，包括**基于优先级**（有的请求从用户角度看优先级更高）、**公平调度**、**预测式调度**。
- **下一步 2**：**可插拔调度器**。就像已经能插入自定义模型定义和硬件后端一样，研究者可以把自己的调度器接进 vLLM 这样的生产系统；也可以针对特定负载定制调度器，或者给**不同硬件后端用不同调度器**（因为各硬件的限制不同）。

---

## 第 6 部分：分段 CUDA Graph（重点）

### 6.1 V0：整个模型一张 CUDA Graph ⏱ [33:35](https://youtu.be/jmzIvQZCLZM?t=2015)

![V0 single CUDA graph](images/18_0410.webp)

**CUDA Graph 是什么**（主讲人的通俗解释）：
- 针对**固定的输入形状**提前"录制"一次前向里要调用的所有 CUDA kernel。比如为 1 个 token、8 个 token、16 个 token 的推理分别录一张图。
- 运行时 CPU 基本只要"发射一张图"，不用每个 kernel 跑完都和 CPU 同步一次。没有 CUDA Graph 的话，每个矩阵乘法或算子之后都有强制同步；有了图，只在必要时同步。

**V0 方案**：整个模型一张 CUDA Graph。
- ✅ **优点**：模型执行时 CPU 开销最小。这**对 decode 几乎是必需的**；prefill 计算量大，就没那么重要。总之对**延迟**非常关键。
- ❌ **缺点：灵活性差**：
  - 必须是**静态形状**，所以要按不同 token 数构建多张图。
  - **不能有任何 CPU 操作**，否则要插入 CPU 同步，图就断了。
  - 结果是**开发负担变重**。

### 6.2 V1：用 torch.compile 把图切开 ⏱ [35:40](https://youtu.be/jmzIvQZCLZM?t=2140)

![Graph split using torch.compile](images/19_0432.webp)

- 借助 **torch.compile**：从 torch.compile 的角度看，整个模型仍然编译成**一张 torch 图**；在内部，把不想放进 CUDA Graph 的算子（主要是复杂的 **attention** 实现）**包成 torch 自定义算子（custom op）**，按 **eager PyTorch** 执行。
- 结果：Attention 前后的部分（QKV 投影、O 投影、MLP 等）各自是一段连续的 CUDA Graph（图中的 CUDA graph N-1、CUDA graph N），只有 Attention 以 PyTorch eager 模式运行。

### 6.3 V1 分段 CUDA Graph 的优缺点 ⏱ [36:45](https://youtu.be/jmzIvQZCLZM?t=2205)

![V1 Piecewise CUDA Graphs 优缺点](images/20_0450.webp)

- **V1 的切分**：
  - Attention 算子在 **eager 模式 PyTorch** 下运行。
  - 其余算子用 **CUDA Graph** 运行：
    - **容易捕获**：QKV、MLP 这类矩阵乘法都是**逐 token（token-wise）**的运算，和 token 维度上的形状关系简单。
    - TP 中线性层之间的 **all-reduce 必须捕获**进 CUDA Graph，这一点很关键。
- ✅ **优点**：实现 attention 时**自由度最大**：
  - 对形状没有限制。
  - 可以有任意 CPU 操作。
  - 可以有条件分支/条件编译。比如 **Cascade Attention**：大量请求共享同一个前缀时，走一条特殊的 prefix caching 路径。
- ❌ **缺点**：attention 部分的 CPU 开销不再被 CUDA Graph 掩盖，可能拖慢执行。
  - ⚠️ 所以在 eager 模式下跑的算子（比如 attention）仍然要**严格控制 CPU 开销**，不要塞太多复杂逻辑，能放进图里的尽量放进去。
  - 实测：对 **8B 及以上的模型在 H100 上，这个开销可以忽略**。团队一直以 Llama 8B + H100 作为主要基准测试目标。

### 6.4 分段 CUDA Graph 带来的新可能 ⏱ [39:05](https://youtu.be/jmzIvQZCLZM?t=2345)

![Potential Use Cases](images/21_0475.webp)

有了分段 CUDA Graph，vLLM 可以更容易地集成这些新优化：
- **Cascade Attention**（#11635）：大量请求共享前缀时的特殊 prefix caching。
- **KV cache 卸载到 CPU 内存**（#11532）。
- **KV cache 卸载到磁盘**。
- **稀疏 KV cache**，以及 KV cache 压缩（稀疏化、量化）等复杂操作。
- **全新的 attention 算法**：不再受 CUDA Graph "几乎不能有 CPU 操作"的限制，可以设计更聪明的算法。

---

## 第 7 部分：V1 现状、DeepSeek 支持与性能

### 7.1 V1 当前状态 ⏱ [40:05](https://youtu.be/jmzIvQZCLZM?t=2405)

![V1 Current Status](images/22_0490.webp)

从 v0.8.0 起，**受支持的场景默认使用 V1**；可以用 `VLLM_USE_V1=1` **强制使用** V1。

| ✅ 已支持 | 🚧 计划支持的模型 | 🏗 计划支持的功能 | ❌ 不再计划支持 |
|---|---|---|---|
| 文本和多模态模型 | Embedding 模型 | 更多投机解码方法，尤其是 **MTP**（以及 EAGLE、draft model） | **抢占模式（Preemption mode）**的多种选择 |
| TP、PP、DP、EP 并行 | Mamba（SSM）模型 | **KV transfer**（PD 分离的关键） | **Multi-step 调度** |
| 硬件：CUDA、ROCm、TPU | Encoder-Decoder 模型 | 结构化输出回退（非 xgrammar） | `best_of` 采样 |
| Attention：FlashAttention、TritonAttention、MLA | | 开启 prefix caching 时的 prompt logprobs | 按请求的 Logits Processors |
| Prefix caching | | 更多 attention 后端 | Prompt Adapters |
| 结构化输出（xgrammar） | | | |
| N-gram 投机解码 | | | |
| Logprobs、LoRA、FP8 KV cache | | | |

**"不再计划支持"的原因**：
- **抢占（Preemption）**：请求已经在跑，但输出 token 太多，KV cache 不够了，就得把某个请求踢出运行集合，等有空间再放回来。团队试过不同的恢复算法，发现没什么用，**简单的"重算（recompute）"就够了**，调度器也简单得多。（问答里补充：抢占机制**还在**，只是**一律重算，不再有 swap**。）
- **Multi-step 调度**：前面讲过，抽象不对。
- `best_of`、按请求的 logits processor、prompt adapter 用得很少，不值得实现。如果你**重度依赖 `best_of`**，请告诉团队。他们认为大多数人用 **`n > 1`** 就够了。

### 7.2 DeepSeek 模型支持情况 ⏱ [43:15](https://youtu.be/jmzIvQZCLZM?t=2595)

![State of DeepSeek Model Support](images/23_0525.webp)

**四大性能杠杆**：

| 杠杆 | V0 | V1 |
|---|---|---|
| **MLA**：多头潜在注意力 | ✅ | ✅ |
| **MTP**：多 token 预测（一种投机解码） | ✅ | ⏳ 很快会有 |
| **EP**：专家并行 | ✅ | ✅ |
| **DP**：Attention 数据并行 | ❌ | ✅ |

- 值得注意：**DP 根本没在 V0 里实现**，因为在 V1 里实现简单得多。主讲人以此说明，V1 上**加新功能比 V0 容易**。
- vLLM 独有的优势：Pipeline Parallelism；集成 SOTA kernel（FlashMLA、FlashInfer、FlashAttention）；更多投机解码方式（n-gram、基于 draft 模型等）；RLHF 集成、离线推理和服务基础设施的生态。

### 7.3 DeepSeek R1 在 V1 上的性能 ⏱ [44:20](https://youtu.be/jmzIvQZCLZM?t=2660)

![DeepSeek R1: V1 Support Performance](images/24_0536.webp)

- **测试设置**：长上下文基准，**输入 32k token、输出 100 token、1 req/s**；硬件是**单节点 8×H200**（问答里补充）。
- **结果**（从柱状图读数，单位 req/s）：
  - V0 + TritonMLA ≈ 0.20
  - V0 + FlashMLA ≈ 0.20
  - V1 + TritonMLA ≈ 0.27
  - V1 + FlashMLA ≈ 0.35
- **结论**：attention 实现相同，**只换成 V1 引擎就有明显提升**。重负载、长上下文场景下的收益尤其明显。
- 主讲人也承认这页"做得不太好"，没写硬件信息，所以看数据时请结合上面的测试条件。

---

## 第 8 部分：Q1 路线图回顾 ⏱ [45:14](https://youtu.be/jmzIvQZCLZM?t=2714)

![Q1 Roadmap](images/25_0550.webp)

**vLLM 核心**：
- 发布高性能、模块化的 V1 架构：V1 **名义上已默认开启**；✅ 投机解码可在 V1 中使用；⏳ 混合内存分配器（为状态空间模型和混合模型做了大量工作）；文档和设计文档持续补充。
- 支持大模型、长上下文模型：✅ 注意力和 MoE 的稀疏化（如块稀疏注意力）；PD 分离取得较大进展，主要通过 vLLM 旗下的 **production-stack** 和 **AIBrix** 项目。
- 提升批处理模式性能：✅ **RLHF**（很多人用 vLLM 做 RLHF 所需的批量推理）；⏳ 长文本生成。

**功能**：
- 模型支持：✅ **任意 HF 模型**。新增 **Transformers 后端**，可以用 transformers 库原生的模型定义，配合 vLLM 的 attention 后端运行。⏳ 其他 checkpoint 格式。
- 硬件支持：NVIDIA Blackwell（FP4）；TPU 大规模部署的生产化；⏳ Trainium/Inferentia、Gaudi；✅ **IBM Spyre 和华为 Ascend 走树外（out-of-tree）插件**，以独立项目 `vllm-spyre`、`vllm-ascend` 的形式存在，让主仓库保持简单。
- 优化：⏳ AsyncTP/Flux；✅ **FlashAttention 3**，这对 V1 很关键，性能提升明显。最近还开启了 **FP8 attention**：不只是 FP8 KV cache，而是真正用 FP8 Tensor Core 来算 attention。
- 易用性：⏳ 多平台的 wheel 和 Docker 镜像。现在已定期构建 vLLM TPU Docker，ROCm Docker 有望很快推出。

---

## 第 9 部分：问答精华 ⏱ [48:27](https://youtu.be/jmzIvQZCLZM?t=2907)

| 问题 | 回答要点 |
|---|---|
| R1 性能那页用的什么硬件？ | **8×H200，单节点。** |
| FA3（FlashAttention 3）支持 NVIDIA 和 AMD 吗？ | **只支持 NVIDIA。** FA3 基于 NVIDIA 的 CUTLASS 库，无法 hipify 到 AMD。AMD 有自己的 fork 或者在做。要在 AMD 上获得高性能 attention，建议看 V1 新的 **Triton attention 后端**（IBM 的同事在做），它在 AMD GPU 上比之前的 flash attention 和其他 AMD attention 后端都快很多。 |
| Blackwell GPU 什么时候完整支持？ | **现在就能跑**：用支持 **CUDA 12.8** 的 PyTorch **从源码编译** vLLM，就能在 B200 上运行，已有公司在生产环境这么用。但当时还没有支持 CUDA 12.8 的**稳定版 PyTorch**，要等大约一个月后的 **PyTorch 2.7**。届时 vLLM 预计默认改用 CUDA 12.6，同时发布 CUDA 12.8 的 wheel，Blackwell 就可以直接 pip install 或用 Docker 部署。 |
| Gaudi 2/3 支持？ | Intel HPU 团队在做，有好几个 PR 在推进，当前重点是 **Gaudi 3** 的性能。 |
| 有计划支持 ExLlamaV2 吗？ | **不是优先项**，已有社区草稿 PR，欢迎有人接手，主讲人愿意帮忙 review。原因是它是**纯权重量化（weight-only）**，而 vLLM 的生产用户大多关注**激活量化**，比如 **W8A8**，可以用上低精度 Tensor Core，这也是企业用户的重点。 |
| 去掉的"抢占"是指 recompute 和 swap 都去掉了吗？ | 抢占**还在**，只是现在**一律 recompute，不再有 swap**。 |
| 跑 Llama 时怎么开启 FA3？ | 在 **Hopper（H100/H200）上默认就是 FA3**，FA3 已随 vLLM 一起构建，几乎所有情况都默认启用。**Ampere（A100）和 Ada Lovelace 上默认不开**，原因只是还没在这些卡上做过基准测试。有环境变量可以强制开启（视频里没说名字）。欢迎有人在 A100/Ada 上做基准测试并提 PR，"只是改一个条件"。 |
| 会支持高通（Qualcomm）加速器吗？ | 不知道开源社区里有谁在做。见过高通硬件跑 vLLM 的基准，但应该是他们的闭源 fork。欢迎以**可插拔硬件后端**的形式贡献。 |
| DGX Spark 会支持吗？ | PyTorch 2.7 带来 Blackwell 支持后，vLLM 也会跟着支持；预期能在 DGX Spark（统一内存的小机器）上跑得很好。 |
| 有 H100 上的基准数据吗？（提问者在 H100 上用容器化 vLLM 跑一个微软的小模型，字幕识别为 "35I instruct"，疑似 Phi-3.5 instruct） | 没有针对特定模型的现成数据，**自己跑基准很容易**（比如用 `vllm bench`）。另外推荐 **perf.vllm.ai** 性能看板（见下图）：vLLM CI 在 **H100/H200** 上定期跑基准，目前主要是 **Llama 和 Mixtral**，可以看延迟、吞吐、投机解码等指标随时间的变化。 |

![vLLM CI 性能看板](images/26_0688.webp)
⏱ [57:15](https://youtu.be/jmzIvQZCLZM?t=3435) 主讲人现场展示的 vLLM Dashboard，包括 CI Benchmark 的延迟（ms）和吞吐（req/s）随时间变化的曲线。

### 结束：如何参与社区 ⏱ [58:25](https://youtu.be/jmzIvQZCLZM?t=3505)

![Get Involved With the Community](images/27_0702.webp)

- 参与贡献：评论和 review 感兴趣的 PR，参与 RFC 讨论，找带 "good first issue" 标签的任务，用 vLLM 和其他工具做示例和 demo。
- **加入 vLLM 开发者 Slack**：很活跃，是引起 committer 注意的好渠道。
- 纽约 Meetup：**IBM One Madison 办公室，5 月 7 日（周三）下午 5 点**。
- Red Hat 在招 vLLM 工程师：<https://www.redhat.com/en/jobs>

---

## 🎯 重点总结

1. **v0.8.0 起 V1 默认开启**（仅限受支持的场景，其他情况自动回退 V0）。`VLLM_USE_V1=0` 关闭，`VLLM_USE_V1=1` 强制开启。
2. **V1 只重写核心**（调度器、内存管理、Model Runner、API Server 内部），**用户 API 和模型定义不变**。
3. V1 四大目标：**代码简单**（调度器从 2000 多行减到 608 行）、**CPU 开销接近零**、**统一各项优化**、**零配置**（prefix caching 等默认开启且零开销）。
4. **调度器统一抽象**：每步输出 `{request_id: num_tokens}`，只看 `num_computed_tokens` 和 `len(all_token_ids)` 的差。prefill、chunked prefill、decode、prefix cache 命中都是同一种情况。chunked prefill 默认开启，token 预算由 `max_num_batched_tokens` 控制。
5. **单步同步调度**取代 V0 的 multi-step 调度。思路是把调度本身做便宜，而不是用 hack 摊薄开销。
6. **分段 CUDA Graph**：借助 torch.compile 切图，attention 用 eager 模式，其余（包括 TP 的 all-reduce）用 CUDA Graph。换来实现 attention 时的最大自由度，为 cascade attention、KV 卸载、稀疏 KV、新 attention 算法铺路。8B 以上模型在 H100 上的额外开销可以忽略。
7. **DeepSeek**：FlashMLA、MLA on V1、EP、DP（只有 V1 有）、MTP 多 token。R1 在 8×H200、32k 输入的长上下文场景下，V1+FlashMLA 吞吐约 0.35 req/s，V0 约 0.20。

## ⚠️ 注意事项与易错点

- **`seed` 默认值变成了 `None`**：需要可复现的实验或评测，**一定要显式设置 seed**。
- **默认采样参数改为模型的 `generation_config`**：升级后同样的请求输出可能和以前不一样。**在意采样参数就每次显式传** temperature、top_p、top_k。
- **CUDA 版本**：pip wheel 默认改用 CUDA 12.4，**需要 CUDA 12.1 的话要从 vLLM 的 wheel 服务器手动安装**；Blackwell 需要 CUDA 12.8。
- **Prometheus 指标**：`vllm:time_in_queue_requests` 等几个耗时指标已废弃，监控看板要提前迁移。
- **数据并行（DP）不是银弹**：提升吞吐，但当时会损害延迟。
- **V1 不再支持** `best_of`、按请求的 logits processor、prompt adapter、multi-step 调度、swap 式抢占。依赖这些功能的话，升级前要评估，必要时提 issue。
- **分段 CUDA Graph 的代价**：attention 跑在 eager 模式，CPU 开销不再被掩盖。写自定义 attention 后端时要**控制 CPU 逻辑**，小模型尤其要注意（结论"可以忽略"针对的是 8B 以上模型在 H100 上）。
- **FA3 只支持 NVIDIA**，且只在 Hopper 上默认开启；AMD 用 Triton attention 后端。
- V1 刚默认开启，遇到问题请到 **GitHub issue** 或 **vLLM 开发者 Slack** 反馈。
- 📅 **时效提醒**：这是 **2025 年 3 月**的分享（vLLM v0.8.x 时代）。之后 vLLM 迭代很快，文中的"计划支持"和"暂不支持"状态、默认值、CUDA/PyTorch 版本可能已经变化，实际使用请以最新官方文档为准。

## 📖 关键术语表

| 术语 | 解释 |
|---|---|
| vLLM V0 / V1 | vLLM 的旧版和新版引擎核心；V1 从 v0.8.0 起默认启用 |
| Prefill | 处理输入 prompt、计算 KV cache 的阶段，计算量大 |
| Decode | 逐个生成输出 token 的阶段，对延迟敏感 |
| Chunked Prefill（Dynamic SplitFuse） | 把长 prompt 的 prefill 切块，和其他请求的 decode 混在同一批里执行 |
| Token budget / `max_num_batched_tokens` | 每一步前向最多处理的 token 数 |
| `num_computed_tokens` | 某个请求已经算完的 token 数 |
| Prefix Caching | 复用相同前缀的 KV cache，跳过重复计算，降低 TTFT |
| TTFT | Time To First Token，首 token 时延 |
| Multi-step Scheduling | V0 的一次调度多个前向的机制，V1 已放弃 |
| FCFS | First-Come-First-Served，先来先服务调度 |
| Preemption（抢占） | KV cache 不够时，把运行中的请求暂时移出；V1 只用重算（recompute） |
| CUDA Graph | 预先录制一串 CUDA kernel 调用，一次发射，减少 CPU 发射和同步的开销；要求形状固定，不能有 CPU 操作 |
| Piecewise CUDA Graph | 分段 CUDA Graph：attention 用 eager 模式，其余部分分段录图 |
| Eager mode | PyTorch 逐算子即时执行的模式 |
| torch.compile | PyTorch 的图编译器，vLLM 用它做算子融合和切图 |
| All-reduce | 张量并行中各卡之间的规约通信 |
| Cascade Attention | 大量请求共享长前缀时的一种特殊 attention 优化 |
| TP / PP / EP / DP | 张量并行 / 流水线并行 / 专家并行 / 数据并行 |
| MLA | Multi-head Latent Attention，DeepSeek 的多头潜在注意力 |
| MTP | Multi-Token Prediction，DeepSeek 的多 token 预测层，可用于投机解码 |
| FlashMLA | DeepSeek 开源的 MLA kernel |
| FA3 | FlashAttention 3，基于 CUTLASS，只支持 NVIDIA（Hopper） |
| 投机解码（Speculative Decoding） | 先用便宜的方法（N-gram、draft 模型、MTP、EAGLE）猜几个 token，再由大模型一次验证 |
| Jump decoding | 结构化输出时，确定的后续 token 直接一起处理 |
| Disaggregated Prefill（PD 分离） | prefill 和 decode 放在不同实例上执行，靠 KV transfer 传递 KV cache |
| NVFP4 | NVIDIA Blackwell 的 FP4 数据格式 |
| W8A8 / W4A16 | 权重 8bit + 激活 8bit / 权重 4bit + 激活 16bit 的量化方案 |
| llm-compressor / compressed-tensors | vLLM 项目下的模型压缩工具 / 压缩后的 checkpoint 格式 |
| `generation_config` | HF 模型自带的默认生成参数（temperature、top_p 等） |
| xgrammar | V1 结构化输出使用的语法约束引擎 |
| RLHF | 基于人类反馈的强化学习，vLLM 常用于其中的批量推理（rollout） |
