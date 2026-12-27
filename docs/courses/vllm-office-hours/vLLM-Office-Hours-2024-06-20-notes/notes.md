# vLLM Office Hours（2024-06-20）完整学习笔记

> **官方标题**：vLLM Office Hours - June 20, 2024  
> **影片**：[YouTube `ss02R8ndKnk`](https://www.youtube.com/watch?v=ss02R8ndKnk)（约 **53:19**；媒体时长 ≈3199 s；画面 **1920×1080**）  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（本集 index 57）  
> **主讲 / 主持**：Michael Goin（Neural Magic Engineering Lead）、Simon Mo（vLLM Project Maintainer，UC Berkeley）  
> **社区嘉宾发言**：Kyle（工具调用 draft PR 贡献者）、现场听众（含 Frank 等，讨论 Marlin / A10）  
> **定位**：vLLM **一周年**当天的双周 Office Hours：回顾 **v0.5.0**、FP8 数字、征集贡献议题，并现场答疑。  
> **范围**：本文**只整理本支视频**，不覆盖同系列其它 Office Hours。

**字幕说明**：YouTube **English (auto-generated)**（经 TubeAlfred `youtube_video_transcript` 拉取）。ASR 把 **vLLM** 听成 VR / Von / BLM / VM、把 **FP8** 听成 FPA、把 **SparseML** 听成 Cults spml、把 **Simon Mo** 听成 Simon phud 等；专名、PR / Issue 编号、评测分数以**课堂画面 OCR / 口播可核对处**为准，冲突标「以屏幕为准」。

**语言**：全文 **简体中文**；英文术语、公式、URL、仓库名、模型名、PR 号保留原文。

**截图说明**：文中嵌入图均为原视频 **完整 16:9 源帧**（1920×1080），**未做左右裁切**、未裁白边。画面四周偶有 Zoom / 共享窗口黑边与右上角讲者小窗，属源视频本身，不是笔记裁图。

---

## 目录

1. [开场：vLLM 一周年与定位](#1-开场vllm-一周年与定位)
2. [Neural Magic 是谁、做什么](#2-neural-magic-是谁做什么)
3. [What's New：vLLM v0.5.0](#3-whats-newvllm-v050)
4. [征集贡献：Issue Requests For Help](#4-征集贡献issue-requests-for-help)
5. [FP8 Quantization：精度与吞吐数字](#5-fp8-quantization精度与吞吐数字)
6. [Q&A：OpenAI 兼容 Tool Use](#6-qaopenai-兼容-tool-use)
7. [Q&A：Streaming 怎么开、为何感觉「整段才吐」](#7-qastreaming-怎么开为何感觉整段才吐)
8. [Q&A：AWQ / GPTQ / Marlin 与硬件差异](#8-qaawq--gptq--marlin-与硬件差异)
9. [Q&A：`quantization=` 参数要不要手填](#9-qaquantization-参数要不要手填)
10. [Q&A：最大并发、队列与可观测性](#10-qa最大并发队列与可观测性)
11. [Q&A：同进程挂 Embedding / 多模型](#11-qa同进程挂-embedding--多模型)
12. [Q&A：从源码构建与 Punica kernels](#12-qa从源码构建与-punica-kernels)
13. [Q&A：权重激活 FP8 vs KV Cache FP8（重点）](#13-qa权重激活-fp8-vs-kv-cache-fp8重点)
14. [社区参与、下次专题与收尾](#14-社区参与下次专题与收尾)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)

---

## 1. 开场：vLLM 一周年与定位

![Neural Magic 片头：The Future of AI is Open](slides/01_title_neural_magic.webp)

开场片头是 Neural Magic 品牌页：**「The Future of AI is Open」**、`neuralmagic.com`。本集由 Neural Magic 与 vLLM 维护者联合主持。

![About vLLM：模型 / 硬件 / 优化三支柱](slides/02_about_vllm.webp)

**Simon Mo** 先做 vLLM 速览（口播与幻灯一致，幻灯文字更干净）：

- vLLM 是面向 LLM **推理与 serving** 的快速、易用库。  
- 从第一天就覆盖两类主场景：  
  1. **离线大批量评测 / batch inference**；  
  2. **在线 serving**，提供 **OpenAI-compatible** API，方便把应用从闭源接口切到开源模型。  
- 幻灯写明：当时约 **21k GitHub stars**，已成为开源 LLM 推理的主流选择之一。

幻灯右侧三条支柱（口播与屏幕一致）：

| 支柱 | 幻灯要点 |
|------|----------|
| **Wide range of models** | **33+** 模型架构（Llama、Mixtral、Gemma 等）；新架构常在发布后**数天内**合入 |
| **Wide range of hardware** | NVIDIA：T4 → H100；AMD：MI210x → MI300x；**AWS Inferentia / Trainium**；Intel/AMD CPU |
| **Inference optimizations** | Quantization（**GPTQ / AWQ / SqueezeLLM / FP8 / KV Cache**）、**Prefix Caching**、**Multi LoRA**、**Tensor parallelism** |

口播补充：目标是真正的 **community project**——模型一侧、硬件一侧，再叠产业界 / 学界的推理优化（量化、prefix caching、multi-LoRA、tensor parallelism 等），尽量把硬件吃满。**今天正好是 vLLM 公开发布一周年。**

---

## 2. Neural Magic 是谁、做什么

![About Neural Magic 与 nm-vllm 企业推理服务器架构图](slides/03_about_neural_magic.webp)

**Michael Goin** 介绍 Neural Magic：

- **使命**（幻灯原句）：把开源 LLM 与 **vLLM** 的能力带到每一家企业。  
- 企业侧他们构建 **enterprise inference servers**（图中 **nm-vllm Enterprise Inference Server**），围绕 vLLM 叠：  
  - 带稳定版本的 **supported distributions**；  
  - **「Model-to-silicon」** 支持；  
  - 生产级 **telemetry / dashboarding**；  
  - **Kubernetes / CI/CD** 集成；  
  - workload profiling 与硬件选型；  
  - 通过 **sparsity + quantization** 加速推理。  
- 架构图中心是 **vLLM**，其上有平台优化与 sparse-quantized kernels、OpenAI Compatible API、SparseML Model Optimizers；周围接到 Applications、Model Hubs（含 Hugging Face）、K8s 编排、公私有云 / 边缘，以及 Inference Ops Dashboard。

开源侧他们维护 **SparseML**：可对模型做 **INT8 / INT4 / FP8 / Sparse / Sparse 2:4** 等量化与剪枝，并与 vLLM 联用。Office Hours 中 Neural Magic 尤其深耕 **量化与压缩**（线性层 kernel、端到端吞吐）。

---

## 3. What's New：vLLM v0.5.0

![What's New in vLLM v0.5.0 总览（量化 / 接口 / 硬件 / 杂项）](slides/04_whats_new_v050.webp)

![同一张 v0.5.0 幻灯的后续讲解画面](slides/04b_whats_new_v050_continued.webp)

本集「大版本」新闻是 **v0.5.0**（口播称 big minor release）。幻灯分四块；下列以**屏幕文字 + 口播**整理。

### 3.1 Model Quantization

- **FP8 support ready for testing**  
  - 把 **weights + activations** 量化到 **8-bit floating point**；幻灯写推理可获约 **1.5×** 提升。  
  - 相关 PR（幻灯列出）：`#5352, #5388, #5159, #5238, #5294, #5183, #5144, #5231`。  
  - 口播：吃的是 NVIDIA **Ada / Hopper** 上的 FP8 **tensor cores**；对 dense 与 MoE 都有工作；精度损失很小，后面有完整评测页。  
- **bitsandbytes + QLoRA**：`#4776`（口播称初始支持，社区贡献；可能还有边角问题，但欢迎新量化格式进来）。  
- **W8A8 + Dynamic Per-Token Activation Quantization**：`#5037`  
  - 口播强调：INT8 激活场景要稳住精度，**dynamic per-token** 激活量化很关键；INT8 能覆盖的 GPU 面比「硬依赖 FP8 tensor core」更广。

### 3.2 Interface Features

- **OpenAI Vision API**：目前主要是 **LLaVA / LLaVA-NeXT**；正在重构以接入更多视觉模型。PR：`#5237, #5383, #4199, #5374, #4197`。  
- **Customizable RoPE theta**（长上下文）：`#5197`。  
- **一次 `generate()` 传入多个 LoRA adapters**：`#5300`。  
- **OpenAI tools**：named functions 等：`#5032`。  
- **`stream_options`**（OpenAI 协议）：`#5319, #5135`。  

口播补充工具调用演进：早期重点是 **guided decoding / Outlines** 等，让模型输出合法 JSON；现在社区重心转向真正的 **tool use / function calling** 协议兼容。

### 3.3 Hardware Support

- **Better CPU CI**：`#4113, #5241`（口播提到 Intel 团队大量 CPU backend 改进；也有社区 **AVX2** 贡献）。  
- 自定义算子注册：用 **`TORCH_LIBRARY`** 替代 **`PYBIND11_MODULE`**：`#5047`  
  - 口播目标：将来有望**不必再为每个 Python 版本打不同 wheel**，走 Torch 的稳定 C ABI，简化 pip 安装。  
- **Initial TPU integration**：`#5292`。

### 3.4 Miscellaneous

- **Debugging tips** 文档：`#5409, #5430`（分布式 / multiprocessing vs Ray 等近期问题多，文档在补）。  
- Outlines：从 **FSM → Guide**：`#4109`。  
- **Speculative Decoding** 与 **Automatic Prefix Caching**：**ready for testing**，计划后续 **默认打开**。PR：`#5400, #5157, #5137, #5324`。  
  - 口播：spec decode 在正确性上已可测；prefix caching / block manager 还有开销要继续削。  
- 单机分布式默认改用 **multiprocessing backend**：`#5230`。

---

## 4. 征集贡献：Issue Requests For Help

![vLLM Issue Requests For Help 列表](slides/05_issue_requests_for_help.webp)

![讲解征集议题时的同页画面](slides/05b_issue_requests_discuss.webp)

Michael 列出希望社区推进的议题（标题以屏幕为准；编号 OCR 偶有截断，下列能看清的已核对，其余标「以屏幕为准」）：

| 类型 | 议题 | Issue（屏幕） |
|------|------|----------------|
| RFC | Multi-modality Support Refactoring | **#4194** |
| Performance | Optimize draft-model speculative decoding | **#4630**（OCR 曾截成 `#463`，以常见编号 / 口播「draft-model speculative」对照） |
| RFC | Initial Support for CPUs | **#3654** |
| RFC | OpenAI Triton-only backend | **#5083**（OCR 尾数曾糊成 `#50835`，以屏幕清晰位数为准） |
| Feature | BERT models for embeddings | **#5179**（以屏幕为准） |
| Feature | Compute and log the serving FLOPs | **#3490**（以屏幕为准） |
| Feature | Mirostat / Dynamic Temperature / Quadratic Sampling | **#5209** |
| Feature | FP8 KV Cache **separate `k_scale` and `v_scale`** | 幻灯写 **(Ask Michael!)**，未印独立编号 |

口播补充：

- 多模态重构是为了跟得上不断冒出的 vision / multi-model。  
- Speculative decoding 已有 Slack 频道方便对齐。  
- CPU 方向欢迎更多架构（ARM、macOS 等）。  
- Embedding 支持在两三个版本前已起步，**注册更多 embedding 模型**是很好的贡献切入点。  
- Serving 统计、采样特性按真实 use case 证明价值即可推动。  
- Michael 自己在深挖：**KV cache 量化**时如何稳住精度；当前 **K/V 共用一套 scale**，是否拆开 `k_scale` / `v_scale`、或多 scale，仍是开放问题。

---

## 5. FP8 Quantization：精度与吞吐数字

![FP8：Llama 3 70B 精度条形图 + 吞吐条形图 + HF 模型合集](slides/06_fp8_quantization.webp)

![FP8 资源与模型列表特写时机](slides/06b_fp8_models_resources.webp)

本页内容曾在 **第 4 次 vLLM Meetup** 分享过；本集再贴一次，并指向新文档与模型合集。

### 5.1 精度：Open LLM Evaluation（幻灯标注 **Less than 1% drop**）

对比 **`Meta-Llama-3-70B-Instruct`（FP16）** vs **`Meta-Llama-3-70B-Instruct-FP8`**：

| Benchmark | FP16（幻灯） | FP8（幻灯） |
|-----------|--------------|-------------|
| arc-c (25-shot) | **72.7** | **72.6** |
| hellaswag (10-shot) | **85.5** | **85.4** |
| mmlu (5-shot) | **80.2** | **80.1** |
| truthfulqa (0-shot) | **62.9** | **62.7** |
| winogrande (5-shot) | **83.3** | **83.0** |
| gsm8k (5-shot) | **92.5** | **91.1** |

口播：当前方案主要基于 weight / activation 的 **min-max**；后续计划引入更接近 **GPTQ 风格的 weight update** 以及激活侧质量优化，进一步抠精度。

### 5.2 性能：vLLM end-to-end（幻灯标注 **Over 1.5× for prefill**，decode 仍在优化）

条件（幻灯）：**2× H100**，`input_len=1024`，`output_len=128`；横轴 batch size **1 / 2 / 4 / 8 / 16**。

- 大批次时差距拉大；口播与画面可见 **BS=16** 附近 FP16 端到端约 **14.6 s**、FP8 约 **4.7 s**（以屏幕条形标注为准）。  
- 大批次更容易撞上 **KV cache 容量墙**；FP8（权重+激活）节省显存后能撑更大 batch，吞吐收益更明显。  
- 团队表示还会发更多「不那么 cherry-pick」的场景 benchmark。

### 5.3 现成模型与文档

Hugging Face 合集标题约 **「FP8 LLMs for vLLM」**（Neural Magic），幻灯列出例如：

- `neuralmagic/Meta-Llama-3-8B-Instruct-FP8`  
- `neuralmagic/Meta-Llama-3-70B-Instruct-FP8`  
- `neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`  
- `neuralmagic/Qwen2-72B-Instruct-FP8`  
- `neuralmagic/Qwen2-7B-Instruct-FP8`  
- `neuralmagic/Qwen2-1.5B-Instruct-FP8`  
- `neuralmagic/Qwen2-0.5B-Instruct-FP8`  

右侧 **Resources**：**FP8 Docs**、**FP8 models**（链接在演示现场幻灯上，笔记不臆造 URL 路径）。

---

## 6. Q&A：OpenAI 兼容 Tool Use

![Let's Get to Your Questions：先出现 Tool Use 议题](slides/07_qa_tool_use_streaming.webp)

![四条问答议程齐全的幻灯](slides/08_qa_full_agenda.webp)

幻灯第一条（口播核对 PR 号为 **#5649** Auto Tool draft）：

> Let's discuss OpenAI-compatible tool use and which features / capabilities would be desirable. See **#5649**.

### 6.1 历史路径（Simon）

- 很早想支持 tool use，但 **Cohere / 新版 Mistral** 之前，多数模型**并未为 tool use 微调**。  
- 只能靠 **prompt engineering + constrained decoding**（Outlines 等）逼出合法 JSON → 这给出了「强制 tool use」能力。  
- 现在生态分裂为两类：  
  1. **未微调**的普通 Llama 等：仍需 prompt + 约束解码；  
  2. **已微调**且带专用 chat template 的模型：应按模板正确应用。  
- **两边都欢迎贡献**：prompt/约束路径，以及正确套用 Cohere / Mistral 等 chat template。

### 6.2 Kyle（#5649）现场补充——当前卡点

Kyle 正在做 draft PR，并与 **Nous Research（Hermes 2 Pro）**、Hugging Face 等讨论：

- 已具备 function calling 能力的开源模型举例：  
  - Cohere、Mistral（口播）；  
  - **Hermes 2** 系列；  
  - Fireworks 的 **FireFunction** 等。  
- Hugging Face 正在给这些模型的 **`tokenizer_config` chat template** 提 PR，目标是 Transformers 侧开箱支持 tool usage。  
- vLLM 已可手动指定 chat template；许多模型仓库里已有 template。  
- **真正难点**：模型吐出的 tool call **格式不统一**。  
  - Chat template（Jinja）解决的是「输入侧：把统一结构渲染成模型懂的 prompt」；  
  - Tool call **输出侧**要把各家格式解析回 **OpenAI 兼容结构**——Hermes 用 **XML**，FireFunction 更偏 **Python 风格** 等。  
  - 尝试过 regex、在 tokenizer config 里标「tool call 开始」的特殊 token 等，仍难找到足够灵活、不武断的方案。  
- **Streaming 更难**：OpenAI 流式 tool call 会分片推 function name / arguments；若整段是 XML，往往要等完整响应再 parse，延迟更大。  
- Kyle 的短期目标：先让 **Mistral / Hermes** 在 **非 streaming** 场景可用；streaming 另案。也可「模型跑完再按 OpenAI SSE 回放」，牺牲延迟换兼容。  
- Simon：**不必等完美 API**——哪怕只支持一个模型、非 streaming，对社区也极有价值。  
- 类比：一年前 chat template 生态（ChatML vs Alpaca…）也曾同样碎片化，后来逐渐收敛。

---

## 7. Q&A：Streaming 怎么开、为何感觉「整段才吐」

幻灯第二、三条：

> How do we accomplish streaming in vLLM? It seems to create the entire response and then start streaming…  
> How to stream the text from model? Do we have any parameter for that?

**答案取决于你用的 API：**

| 接口 | 行为（口播） |
|------|----------------|
| 默认 Python **`LLM` / engine** | 开 streaming 时，更像按 **batch 内「某条请求整段完成」** 往外推，**不是**每条请求的逐 token 流 |
| **`AsyncLLMEngine`**（也支撑 OpenAI API server） | 可按 OpenAI 习惯传 **`stream=true`**，拿到 **逐 token** 流 |
| OpenAI 兼容 HTTP API | 用协议里的 **`stream`** / **`stream_options`**（v0.5.0 已增强） |

Michael 表示会补更好的 **AsyncLLMEngine + async for** 示例（甚至 Gradio chatbot）；Simon 称 example gallery 里应有 incremental streaming 示例，原生接 OpenAI 兼容 API 时 streaming 已完整支持。

**工程要点**：感觉「整段生成完才开始流」时，先确认自己是不是还在同步 `LLM.generate` 路径，而不是 Async / OpenAI server 路径。

---

## 8. Q&A：AWQ / GPTQ / Marlin 与硬件差异

![讨论 AWQ / GPTQ / Marlin 时的问答幻灯](slides/08b_qa_marlin_awq_gptq.webp)

幻灯第四条：

> Tell us about quantization methods (**AWQ and GPTQ**) and issues with differences in quality on certain hardware.

### 8.1 方法层面（Michael）

- AWQ / GPTQ 本质是 **weight-only** 量化（常见 4 / 8 bit）。  
- 质量杠杆：group size、activation reordering、zero-point 等。  
- **同一套权重在不同 GPU 上，数值质量不应无故改变**；差异主要应体现在 **速度**。  
- **AWQ** kernel：batch size=1 往往很强。  
- **GPTQ + Marlin**（Neural Magic 贡献进 vLLM）：更擅长 **batched / 高负载**；多数 GPTQ checkpoint 可自动翻译到与 Marlin 兼容的执行路径。  
- 团队也在给 Marlin 加 **AWQ（含 zero-point）** 支持，但相对 GPTQ 路径优先级略低——他们实测 GPTQ + activation reordering 有时质量更好。

### 8.2 现场案例：A100 正常、A10 + Marlin 怪（听众 Frank）

- A100 上 GPTQ + 新 Marlin：**更快且回答与先前 AWQ 一致**，像「直接赢」。  
- A10 上 AWQ：能出同样内容但很慢；换成 **GPTQ + Marlin** 后输出异常，起初像权重损坏，排查后权重无误，像是 **Marlin ↔ A10** 交互问题。  
- 在 A100 上人为限制显存 / 开 TP 去「模拟更小卡」时，只变慢、内容仍正常。

### 8.3 维护者回应

- Marlin 在 **T4 / L4** 等便宜卡上也有大量测试。  
- 已知 Marlin 因 **split-K / stream-K** 等提高并行度的技巧，存在一定 **non-determinism**（更多 sync / reduce）。  
- A10 vs A100 可能差在 **SM 数量** 等，会改变 work partitioning，放大非确定性。  
- 几周前已有降低非确定性的贡献；欢迎开 issue 并附设置，便于复现。  
- 同 compute architecture 上，除 SM 数 / cache 外不应出现「答案质量系统性不同」——若出现，当作 bug 跟。

---

## 9. Q&A：`quantization=` 参数要不要手填

![量化参数与后续开放问答阶段](slides/08c_qa_quant_args.webp)

听众困惑：文档里有 **`gptq_marlin` / `marlin`** 等，不知道该不该手动设 `quantization=`。

**现行推荐标准（口播）：**

1. **已经量化好的 checkpoint**（GPTQ / AWQ / 预计算 FP8 等）：  
   - **尽量什么都不填**，让 vLLM 自己识别；不支持会报错。  
2. **`quantization=` 仍有意义**：当希望 vLLM **在线动态量化**时。  
   - 例：加载原始 **BF16 / FP16**，在 vLLM 内把权重量化到 **FP8**，并对激活做 **dynamic quantization**。  
3. **显式写死 `gptq_marlin` 等**会更「严」：期望 checkpoint 已是特定格式，校验更死板；一般不推荐日常用法。

待办（Michael 记下）：更新文档，系统说明 vLLM 里各量化方法、优先级、模型覆盖（含 MoE）。

---

## 10. Q&A：最大并发、队列与可观测性

**问**：如何确定 OpenAI server **最大并发请求数**？

**答（综合 Michael + Simon）：**

- 有参数可设上限；默认天花板口播印象是 **256 或 512** 量级（Simon 也不完全确定历史由来）。  
- 更重要的是：**vLLM 在高并发下通常不会直接 crash**，而是请求越来越慢、在队列里堆着，直到 **TTFT / TPOT 不可用**。  
- 部分 limit 是历史遗留（曾用来管 max tokens 等）；没有硬限制时，若显存仍充足，**prefill 时间可能变得非常大**。  
- **正确做法**：用 **performance benchmark 工具**，按你的真实 workload 找「可接受 SLA 下的最大并发」，而不是找「刚好不炸」的极限。  
- 参数应服务 **latency SLO**（如维持目标 inter-token latency），不是单纯防崩溃。

**跟进：能否在日志里看到排队长度？**

- 会大约 **每 10 秒**打印 queue size。  
- 生产环境用 **Prometheus metrics** 接仪表盘 / 告警。

---

## 11. Q&A：同进程挂 Embedding / 多模型

**问**：能否在**同一个 server 进程**里同时挂 embedding 模型与 LLM？

**现状**：

- **目前不行**（Michael）。  
- 视觉路径也并未让 vLLM 代跑完整 image processor：通常假设外部先处理图像，再把 **image embeddings** 喂给 vLLM 里的 LM。  
- 是否在一个引擎里同时调度「生成 token」与「embed 文本/图像」，是复杂调度问题；团队不愿过早宣称有「唯一正确」做法。

**路线图视角（Simon）：**

- Roadmap 上有讨论：**同一 LLM service / 进程内跑多模型**（不限于 embedding 或 image）。  
- 趋势：模型变小、GPU 显存变大 → 升级硬件后单模型占空比下降，值得让 **多模型共享同一组 GPU**。  
- 已有相近工作：speculative decoding 的 **draft model** 与主模型并存；大模型 TP 时 draft 常可 **TP=1** 跑在单卡。  
- 量化 / 稀疏会继续压缩权重大小（口播提及接近 **2-bit** 的路径），但极低 bit 的高性能 kernel 仍难。

---

## 12. Q&A：从源码构建与 Punica kernels

Kyle：按文档 **Build from Source** 构建时，设置  
`VLLM_INSTALL_PUNICA_KERNELS=1`（口播 / ASR；以安装文档环境变量名为准）想要 **multi-LoRA** 相关能力，却编不过；不设该变量可以编过。怀疑缺系统依赖或 CUDA 版本。

**维护者说明：**

- Punica kernels 有 **更高的 CUDA / 硬件门槛**，高于 vLLM 主体默认支持面，所以是 **optional**。  
- 口播印象：与 **A100** 一类较新消费级数据中心 GPU 相关（具体矩阵以文档为准）。  
- 另有社区工作把相关 kernel **改写为 Triton**，以期：  
  - 覆盖更老代 GPU；  
  - 缩短 **Punica 极长的编译时间**；  
  - 改善产物体积等问题。

---

## 13. Q&A：权重激活 FP8 vs KV Cache FP8（重点）

![讲解 FP8 权重激活与 KV Cache FP8 差异时的画面](slides/08d_qa_fp8_vs_kvcache.webp)

Kyle 观察到：自己在 **Tesla** 类设备上可以设 **KV cache dtype = fp8**，却不能跑 **模型权重的 FP8 量化**——两者都叫 FP8，非常容易混。

Michael 把两条路径拆开（本集最重要的概念澄清之一；下期 Office Hours 还会专题展开）：

### 13.1 `quantization` 路径上的 **FP8（W8A8 风格，冲 Tensor Core）**

- 目标：**weights + activations** 都走 FP8，从而打到 Ada / Hopper 的 **FP8 tensor cores**。  
- 理论上相对 BF16 可接近 **约 2×** 吞吐量级（幻灯 / 前文实测 prefill 侧常见 **>1.5×**）。  
- 与 GPTQ / AWQ 不同：后两者多为 **weight-only**，kernel 里要把权重 **dequant 回 FP16** 再算。  
- **没有硬件 FP8 支持的 GPU**：vLLM **故意不启用**这条 backend。  
  - 若强行「只当 weight-only、再升回 FP16 算」，通常会 **比原生 FP16 更慢**，仅换一点显存；团队怕这种模式更让人困惑，故暂不作为 FP8 主路径。  
  - 也没有计划把「FP8 weight-only 高性能 decode kernel」当作重点（那更像 GPTQ/AWQ 的活）。

### 13.2 **`kv_cache_dtype=fp8`（存储压缩）**

- 这是 **把 KV cache 存成 FP8**，注意力计算前再 **upcast** 回原精度——更像 **activation/storage 压缩**，不是去打 FP8 tensor core 的 W8A8。  
- 好处：同样显存可放 **更多 KV blocks** → 更大 batch / 更长上下文。  
- 现状代价：往往要先 **materialize** 整段 FP8 KV 再算 attention，**读写更多**，单次 attention 可能比纯 FP16 **更慢**。  
- 正在接入 **FlashInfer** 的 FP8 相关 kernel：在 dequant 与计算间做融合，改善 FP8 KV 路径性能（仍不一定等于「FP8 矩阵算力加速」）。  
- 因此 Tesla 等卡可以开 KV FP8（存储），却不能开「硬吃 FP8 tensor core」的模型 FP8——**并不矛盾**。

### 13.3 何时 KV FP8 反而更快？

- 高负载时：省下的 KV 空间换来 **更大有效 batch**，iteration 吞吐 / 输出 token 吞吐可能上升——用一点 per-attention 开销换系统级吞吐。  
- 适合 **显存紧、要堆并发或长上下文** 的环境。

### 13.4 状态声明

- 权重激活 FP8 与 KV FP8 都还在快速迭代；KV 路径 **尚未为性能充分调优**。  
- 「FP8 quantization is in beta」这类说法容易 **语义过载**（到底指 W+A 还是 KV）。  
- 等 KV 路径更稳，可能会 **单独公告**。  
- 展望：Blackwell 等世代若有 **FP6 / FP4** 硬件，也会按「吃新硬件」的同一思路跟进。

---

## 14. 社区参与、下次专题与收尾

![Get Involved With the Community](slides/09_get_involved_community.webp)

![社区行动号召收尾页](slides/09b_get_involved_close.webp)

幻灯行动项：

- **Contribute**：搜 `good first issue`；用其它工具做 examples / demos。  
- **Share use case**：可在 newsletter 等渠道转发。  
- **Become a regular**：  
  - 下次专题幻灯写：**July 9 – FP8**；**July 25 – Model Optimizations**（以屏幕为准）。  
  - Neural Magic webinar：**「vLLM in the Enterprise」（July 11）**。  
- **Join Neural Magic**：招聘 vLLM / 大规模部署 / 压缩相关工程师，赞助开源工作。

口播预告：后续双周 Office Hours 会有 **FP8 专题**，系统讲清 **FP8 量化 vs KV cache 量化**；也欢迎像 Kyle 这样分享 use case / deep dive（tool calling 专题被点名期待）。

![THANK YOU：Michael Goin 与 Simon Mo](slides/10_thank_you.webp)

收尾页：**Michael Goin**（Engineering Lead, Neural Magic）与 **Simon Mo**（vLLM Maintainer, UC Berkeley PhD Student）。恭喜 vLLM 一周年，两周后再见。

---

## 15. 工程经验

1. **先分清三条「FP8」语义**再调参：  
   - **W8A8 FP8**（吃 Ada/Hopper tensor core，要硬件支持）；  
   - **KV cache FP8**（省 KV 显存，多数卡可存，算时常要 upcast）；  
   - **weight-only 4/8bit（GPTQ/AWQ/Marlin）**（dequant 后按 FP16 算）。  
   混用名词是本集听众踩坑的主因。

2. **量化 checkpoint 默认让 vLLM 自动识别**；只有「在线动态量化」才需要显式 `quantization=`。乱填 `gptq_marlin` 会变成更严的格式校验。

3. **Streaming 体感不对时，先换 API 层**：同步 `LLM` ≠ `AsyncLLMEngine` ≠ OpenAI `stream=true`。

4. **并发上限按 SLA 压测**，不要按「会不会 OOM/crash」找极限；看 queue 日志 / Prometheus。

5. **Marlin / 小卡异常**：先怀疑 kernel 非确定性与 SM 分区，而不是先怪权重文件；保留复现配置提 issue。

6. **Tool calling**：短期接受「单模型 + 非流式 + 输出解析」的增量价值；输出格式统一比再写一个 prompt template 更难。

7. **多模型同进程**是方向，但调度复杂；今天更现实的是外部预处理（vision）+ 主引擎，或 draft/主模型这类已有模式。

8. **可选组件（Punica 等）**编译失败时，先查 CUDA/硬件最低要求，再考虑 Triton 替代路径。

9. **贡献切入点**：多模态重构、spec decode、CPU、embedding 模型注册、采样算法、以及 FP8 KV 的 **独立 K/V scale**。

10. **文档债**：量化方法矩阵、Async 流式示例、distributed debugging——本集维护者已当场记下待办。

---

## 16. 数字核对与口播勘误

### 16.1 以屏幕为准的关键数字

| 项目 | 值 | 来源 |
|------|----|------|
| 视频时长 | **53:19**（≈3199 s） | YouTube / `ffprobe` |
| GitHub stars（幻灯） | **21k** | About vLLM 页 |
| 模型架构数（幻灯） | **33+** | About vLLM 页 |
| FP8 推理加速（v0.5.0 页文案） | **1.5×** | What's New 页 |
| Llama3-70B 精度掉点 | **&lt;1%**（gsm8k 92.5→91.1 为最大单项落差之一） | FP8 页 |
| Prefill 性能文案 | **&gt;1.5×**（decode ongoing） | FP8 页 |
| 示例 E2E（2×H100, 1024/128, BS16） | FP16 ≈**14.6 s**，FP8 ≈**4.7 s** | FP8 页条形标注 |
| Tool-use draft PR | **#5649** | 口播多次确认 |
| 下次 FP8 office hours | 幻灯 **July 9** | Get Involved 页 |
| Model Optimizations meetup | 幻灯 **July 25** | Get Involved 页 |
| Enterprise webinar | **July 11** | Get Involved 页 |

### 16.2 ASR 常见误听 → 正确说法

| ASR 常见形态 | 校正 |
|--------------|------|
| VR / Von / BLM / VM / youm | **vLLM** |
| Simon phud | **Simon Mo** |
| new magic / neurom Magic | **Neural Magic** |
| Cults spml | **SparseML** |
| FPA / FBA | **FP8** |
| prefi gashing | **prefix caching** |
| lava / lava next | **LLaVA / LLaVA-NeXT** |
| coher | **Cohere** |
| mrol / mistol | **Mistral** |
| gbq / gpdq | **GPTQ** |
| Marin colel | **Marlin kernel** |
| KB / KB cash | **KV / KV cache** |
| Puna / P kernels | **Punica kernels** |
| flashing for | **FlashInfer** |
| Open ey | **OpenAI** |
| Laura | **LoRA** |
| bash | **batch**（语境为离线批推理时） |
| ADB influencia | **AWS Inferentia** |
| tens servator | **accelerators**（口播列举 Inferentia / TPU 等） |

### 16.3 不确定 / 需回看屏幕处

- Issue 列表中部分编号 OCR 尾数模糊（`#4630` / `#5083` / `#5179` / `#3490` 等）：笔记已按更完整 OCR 与议题标题对齐，**仍建议以幻灯超链接为准**。  
- 默认最大并发 **256 vs 512**：口播不确定，属历史参数，实操以当前版本代码 / 文档为准。  
- `VLLM_INSTALL_PUNICA_KERNELS` 的准确环境变量名、以及 Punica 支持的 GPU 矩阵：以当时 Installation 文档为准。  
- FP8 条形图上部分小数在强二值化 OCR 时易糊，表中分数以首次清晰读图结果为主；若与你本地放大截图有出入，**以屏幕为准**。

---

*笔记结束。可跳过原视频直接查阅；若需核对语气与现场 digression，再按时间轴回看对应章节。*
