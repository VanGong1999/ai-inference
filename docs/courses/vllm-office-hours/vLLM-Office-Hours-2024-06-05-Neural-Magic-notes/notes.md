# vLLM and Neural Magic Office Hours（2024-06-05）完整学习笔记

> 目标：不看视频、只看这份笔记，也能掌握本场 Office Hours 讲到的全部内容。重点已用 **加粗** 标出。
>
> 关键投影片、架构示意、博客图表与 GitHub / PR 画面已嵌在对应讲解旁边。图片在同级目录 `slides/`，按「序号_主题_时-分-秒.jpg」命名；正文用相对路径 `slides/...`。请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 场次信息

| 项目 | 内容 |
| --- | --- |
| 官方标题 | **vLLM and Neural Magic Office Hours - June 5, 2024** |
| 视频 | https://www.youtube.com/watch?v=xPvjwqX1m_I |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index 58） |
| 时长 | **44 分 47 秒**（元数据 `duration=2687`） |
| 上传日期（Asia/Shanghai） | 2024-06-12（`upload_date=20240612`） |
| 主讲 | **Michael Goin**（Engineering Lead, Neural Magic）、**Simon Mo**（vLLM Project Maintainer / UC Berkeley） |
| 画面分辨率 | 源视频 **1920×1080**（16:9）；笔记截图均为完整源帧，未左右裁切 |
| 官方投影片 | https://docs.google.com/presentation/d/1B50uCXzAarawDDizElNzi2o55fkgJZSm/edit#slide=id.p1 （公开 export 曾返回 410，本笔记以视频共享画面为准） |

本场是 Neural Magic 与 UC Berkeley vLLM 团队约每两周一次的开放 Office Hours。开场快速回顾 **vLLM 是什么**、**Neural Magic 如何服务企业落地**，再介绍 **vLLM v0.4.3** 以来的亮点，并回答报名时与现场聊天里的问题：训练后量化对精度的影响、8×A100 上跑 Llama-3 70B、Prefix Caching、vLLM vs Hugging Face TGI、负载均衡、Ray vs Tensor Parallel、社区参与方式等。

## 字幕与笔记说明

- 本场使用 **YouTube 英文字幕自动识别（auto-generated ASR）**，经 TubeAlfred 拉取。ASR 把 **vLLM** 听成 VM / v b / BLM / flm、把 **GPTQ** 听成 tbtq / gbq、把 **PagedAttention** 听成 page detention、把 **TGI** 听成 TJ、把 **Kubernetes / KServe** 听成 cetes / kerve 等，**文中已按屏幕与公开资料改正**；无法确定处标 **「以屏幕为准」**。
- 笔记只写视频里真正讲到或屏幕上出现的内容，不额外编造知识点。
- 时间戳格式为 `[时:分:秒]`，便于回原视频核对。
- Zoom 共享画面四周可能有会议 UI / 黑边，截图保留完整 16:9 源帧，**不裁掉右侧内容**。

## 如何使用这份笔记

1. 先扫「本场议程」建立结构。
2. 按时间顺序读：开场介绍 → v0.4.3 新特性 → 贡献议题 → 问答深挖 → 社区参与。
3. 工程上优先看 **「工程经验」** 与 **「数字核对与口播勘误」**。
4. 需要原投影片时，打开上方 Google Slides 链接；若无法访问，以本文嵌入截图为准。

## 本场议程

1. **[00:00:07]** vLLM 是什么（Simon）
2. **[00:01:29]** Neural Magic 是什么、能提供什么（Michael）
3. **[00:02:48]** 自上次 Office Hours 以来：重点讲 **vLLM v0.4.3**
4. **[00:09:28]** 欢迎贡献的 Issue / RFC 清单
5. **[00:10:21]** 报名问题与现场问答（量化、70B 部署、Prefix Caching、TGI 对比、负载均衡、Ray、Docker 乱码等）
6. **[00:38:50]** 如何加入社区、Meetup / Ray Summit、招聘
7. **[00:42:48]** Boston 线下活动意向、收尾

---

## 1. 开场：vLLM 是什么 `[00:00:07]`

![标题页：Neural Magic and vLLM Office Hours，2024-06-05，主讲 Michael Goin 与 Simon Mo](slides/01_title_00-00-05.webp)

![开场画面：主讲人与会场](slides/02_speakers_intro_00-00-40.webp)

Simon Mo 给新听众的快速概述：

- **vLLM** 是面向生产的 **开源大语言模型部署 / 推理服务框架**。
- 能力覆盖两边：
  - **广泛的开源模型支持**；
  - **广泛的硬件加速器支持**，并尽量在这些硬件上 **高效跑起来**。
- 提到的加速与系统能力包括：**量化（quantization）**、**Prefix Caching**、**Tensor Parallelism** 等（ASR 分别听成 quation / PR caching / tensor prism，已改正）。
- 提供两类用法：
  - **离线批量推理（offline batch inference）**：一次传入大批数据，用引擎跑完；
  - **在线服务（online serving）**：**OpenAI 兼容 API**，便于把现有应用切到开源 LLM。

Michael 补充：后面问答里可以继续展开细节。

---

## 2. Neural Magic 是什么 `[00:01:29]`

![Neural Magic 介绍画面](slides/03_neural_magic_focus_00-01-35.webp)

Michael Goin 的要点：

- Neural Magic 相信 **开源 AI 是未来**，目标是让更多人、更多企业用上 **开源 LLM + vLLM**，并真正集成进生产。
- 他们做 **面向企业的推理服务**（CPU 与 GPU），是 **vLLM 的重要贡献方**。
- 对企业客户可提供：
  - **受支持的发行版 / 集成支持**；
  - 上线所需的 **遥测（telemetry）、仪表盘、Kubernetes 配置** 等。
- 另有 **优化库**：面向 PyTorch / Hugging Face 模型的压缩，可用 **SparseML** 做低比特、稀疏等，让模型更小或吞吐更高（ASR：Spar ml / py torure）。

口号与定位可对照标题页：**The Future of AI is Open**；站点 **neuralmagic.com**。

---

## 3. 自上次 Office Hours 以来：vLLM v0.4.3 `[00:02:48]`

![What's New in vLLM v0.4.3 总览（左栏）](slides/04_whats_new_v0.4.3_00-03-00.webp)

![What's New in vLLM v0.4.3 续（含 Production / Quant / FP8 等）](slides/05_whats_new_v0.4.3_continued_00-04-20.webp)

Michael 说明：本场用幻灯片 **摘要** 了 Simon 写在详细 release notes 里的亮点。以下按幻灯片栏目整理（PR 号以屏幕为准）。

### 3.1 New LLM Support

- **Falcon 11B**（#5069）
- **IBM Granite Code Models**（#4636）
- **Blocksparse Flash Attention Kernel & Phi-3-Small**（#4799）——口播强调 Microsoft 研究者自己贡献了 **block-sparse FlashAttention** 相关内核，很有意思（ASR：feet three / block Spar flash tension）
- **Snowflake Arctic**（#4652, #4889, #4690）
- **Dynamic RoPE Scaling**（#4638）
- **Long Context LoRA**（#4787）

### 3.2 Initial Embedding Models（`LLM.encode()`）

- 早期支持 **Embedding API**，示例 **e5-mistral-7b-instruct**（#3734）
- **Cross-Attention KV Caching & Memory Management**（#4837）
- 口播脉络：vLLM 先从文本生成，再做多模态（VLM），下一步关键一步是 **embedding / encoder 模型**；之后还会继续做 **encoder-decoder**。
- 可通过 **`LLM.encode`** 以及 **OpenAI 风格 API** 使用。

### 3.3 Multi-modal Refactoring

- Vision-Language Models 的基类（#4809）
- 统一引擎侧 prompt 参数（#4328）
- 口播：接口有过一点 churn，目的是 **归一化输入格式**——可以传文本 prompt、已 tokenize 的 prompt，或已处理成 embedding 的图像（未来还有音频 / 视频）数据给 LLM。

### 3.4 Hardware Support（AMD）

- AMD **Fused MoE** 的 Triton 配置调优（#4951）（ASR：fusede）
- AMD 上的 **Punica kernels**（LoRA 相关）（#3140）
- 扩展 AMD 测试（#4797）

### 3.5 Production Engine

- **OpenAI Batch File Format** 支持（#4794）
- **Ray 变为可选**（#4539, #4894）：未安装 Ray 时，默认可用 **Python multiprocessing** 做跨进程通信 / 执行
- **Automatic Prefix Caching：加速 hashing**（#4696）
- Speculative Decoding：CUDA Graph 等（#4295, #4840, #4724）

### 3.6 Performance Optimization

- 量化：
  - **GPTQ Marlin 2:4 Sparse Structured Support**（#4790）
  - **Initial Activation Quantization Support**（#4525）
  - Marlin Prefill 性能改进（#4983）
  - **自动检测 SparseML 模型**（#5119）
- **FlashAttention for decoding**（#3648）：口播称暂不一定有很漂亮的公开性能数字，但是更好 attention kernel、以及允许 **混用不同 attention kernel** 接口方向上的重要一步
- **FP8 支持**（#4691, #4749, #4893, #4570, #4535）：Neural Magic 与 Anyscale 等投入，开始看到不错性能，计划后续 release 推更公开的流程
- 分布式通信优化（#4607, #4659, #4992, #5091, #4660）——对 **Tensor Parallelism** 有帮助，也和后续并行策略相关（ASR：cancer parilis / authorization for allreduce）

### 3.7 Extensible Architecture

- **Pipeline Parallelism**：Custom Allreduce、Multiple TP Groups 等（#4754, #4591, #4988）
- 口播：本 release 周期内 **刚起步**，为更大开源模型做准备，例如即将到来的 **Llama 3 400B+** 量级（具体最终参数量以发布为准）

### 3.8 Sparse / Compressed Tensors 方向（口播补充）

- Neural Magic 贡献了用 **Marlin 2:4 sparse kernels** 在 vLLM 里跑稀疏的起步工作；后续几周会跟进他们在此格式上产出的 **准确模型** 与性能展示。
- 逐步支持 **SparseML → compressed-tensors** 直通；与 **W8A8**（尤其 INT8 权重量化 + 激活量化）相关，并在为 **W4A** 等、以及 **不止量化 Linear 层** 的基础设施铺路。

幻灯片上有大量 PR / issue 链接，Michael 说会分享幻灯片，听众可点进去深挖，也可在本场后半提问。

---

## 4. 欢迎贡献：Issue Requests For Help `[00:09:28]`

![vLLM Issue Requests For Help 清单](slides/06_issue_requests_for_help_00-09-36.webp)

面向有经验、想贡献的听众，幻灯片列出若干起点（编号以屏幕为准）：

| 类型 | 议题 | Issue |
| --- | --- | --- |
| RFC | Multi-modality Support Refactoring | #4194 |
| Performance | Optimize draft-model speculative decoding | #4630 |
| RFC | Initial Support for CPUs | #3654 |
| RFC | OpenAI Triton-only backend | #5083 |
| Feature | BERT models for embeddings | #5179 |
| Feature | Compute and log the serving FLOPs | #3490 |
| Feature | Support for Mirostat, Dynamic Temperature, and Quadratic Sampling | #5209 |
| — | **AutoFP8: FP8 KV cache support** | 幻灯片注明 **Talk to Michael!** |

口播鼓励：对哪条感兴趣就提问，或直接上 GitHub 讨论。

---

## 5. 问答：训练后低比特量化对推理精度的影响 `[00:10:21]`

![问答页：What impact does post-training quantization to low bits have on accuracy at inference?](slides/07_qa_ptq_accuracy_00-10-24.webp)

报名问题：**What impact does post-training quantization to low bits have on accuracy at inference?**

Michael 的框架性回答（强调 **取决于比特数与是否量化激活**）：

### 5.1 权重-only vs 权重+激活

- **FP8 的 PTQ**：一般可以做到 **约小于 1% 的精度影响**（口播：less than 1%），用相对简单的 **per-tensor / per-channel scales** 等即可较稳妥（ASR：FPA / per answer scales → 按口播与上下文理解为 FP8 + per-tensor/channel；**细粒度命名以屏幕/惯用术语为准**）。
- **权重量化到 4-bit**：当前研究与实践里，用校准集做 **GPTQ** 或 **AWQ** 一类 PTQ，通常也能把精度损失压到 **约小于 1%** 的可接受范围。
- **一旦加入激活量化**：激活 **方差更大、outlier 更多、动态范围更宽**，业界经验是 **8-bit 往往是比较现实的上限**；若不小心，某些层会出问题。

### 5.2 Llama 2 博客：激活范围 outlier 与 selective quantization `[00:12:31]`

![博客图：Llama 2 Sparse Fine-Tuned GSM8k 生成性能条形图](slides/08_blog_llama2_sparse_perf_00-13-00.webp)

![博客图：Top 10 Layers by Range of Input Activations in Llama 2 7B](slides/09_blog_activation_ranges_00-13-20.webp)

Michael 现场打开 Neural Magic 早年关于 **Llama 2 + DeepSparse（CPU）** 的博客（量化原理同样适用于 GPU / vLLM）。屏幕上可见：

**性能条形图（DeepSparse on c7a.4xlarge，Tokens/Sec，越高越好，以屏幕为准）：**

| 配置 | Tokens/Sec |
| --- | --- |
| Llama 2 7B Dense FP32 | **2.8** |
| Llama 2 7B Dense INT8 | **9.0** |
| Llama 2 7B 60% Sparse INT8 | **16.6** |
| Llama 2 7B 80% Sparse INT8 | **24.6** |

图注高亮：**8X Better Latency**（相对 Dense FP32 → 80% Sparse INT8）。

博客原文链接（公开页）：https://neuralmagic.com/blog/fast-llama-2-on-cpus-with-sparse-fine-tuning-and-deepsparse/

**激活范围 Top 10 图（以屏幕为准）：**

- 标题：**Top 10 Layers by Range of Input Activations in Llama 2 7B**
- 最大 outlier：`model.layers.30.mlp.down_proj`，范围约 **174,761**
- 第二高数量级小很多：例如 `model.layers.1.mlp.down_proj` 约 **1,823**
- 文案指出最大层范围可达第十大层的约 **4000×**

**Selective Quantization（选择性量化）：**

- 不对最「问题」的层做 INT8，而是 **保留 FP32**，其余转 INT8。
- 逐层试精度太贵，他们用 **看输入激活范围的启发式** 快速找出敏感层。
- 社区相关思路还包括：**SpQR**、**Logarithmic Activation Equalization (LAE)**、**SmoothQuant** 等。

口播结论：

- **浮点格式（如 FP8）** 动态范围更大，更容易兜住激活尖峰；
- **固定范围的整数格式（INT8）** 对 outlier 层更敏感；
- 若听众有更具体模型 / 比特设置，可以再针对性讨论。

---

## 6. 问答：如何吃满 8×A100 80G 跑一个 Llama-3 70B 引擎 `[00:13:49]`

![问答页同时列出 PTQ 与 8xA100 Llama-3 70B 问题](slides/10_qa_two_questions_00-14-10.webp)

问题原文（屏幕）：**How to maximise the usage of a 8xA100 80G node for running one Llama-3 70B vLLM engine?**

Michael 的决策树：

### 6.1 默认「吃满算力 / 最小 TTFT」路线

- 保持 **FP16 / BF16** 原精度；
- **`--tensor-parallel-size 8`**（口播：tensor parallelism of eight）；
- 适合：**很大的 prefill**、或 **很大的并发 batch**，希望最好的吞吐或延迟。

### 6.2 中等负载：量化 + 多副本

- 若请求强度只是 **中等**，可考虑 **GPTQ 等权重量化到 4-bit**，并用他们贡献的 **Marlin kernels**：
  - **time per output token（解码延迟）** 往往有很大收益；
  - 对 **很大的 prefill** 可能有一点 prefill 时间上的折中。
- 显存粗算（口播数量级，**以屏幕/实测为准**）：
  - FP16 的 70B 大约 **140 GB** 量级；
  - 4-bit 后大约 **35–40 GB** 量级；
  - 于是可在 **2 或 4 张 GPU** 上跑一个副本，同一节点放 **多个 replica**，前面再加 **load balancer**，换更低延迟。

### 6.3 工作负载决定配置

要看：

- 是 **超大 prefill + 高并发**，还是 **小 prefill + 很长生成**；
- Neural Magic 在客户场景里会按 **RAG / summarization** 等输入输出分布做一对一 profiling；
- **没有单一真理配置**；建议用 vLLM 自带 **benchmarking scripts**，用自己的数据分布实测。

后续 Tim 追问「Tricks 文档在哪」时，双方承认：**缺少一份覆盖满节点场景的公开最佳实践指南**，应补文档 / 开 issue 跟踪（见工程经验）。

---

## 7. Prefix Caching 回顾与开关 `[00:16:32]`

![Automatic Prefix Caching 多轮对话示意](slides/11_prefix_caching_diagram_00-17-00.webp)

![继续讲解 Prefix Caching / 返回问答页](slides/12_enable_prefix_caching_flag_00-17-50.webp)

Michael 说明：上一场 Office Hours 讲过 Prefix Caching，本场再快速过一遍。

### 7.1 示意图（屏幕）

- Round 1：`Human: What's AI?` → LLM 回答一段定义。
- Round 2：再次带上同一段历史，再追加 `Human: Cool, thanks!`。
- 橙色箭头标 **Cached**：历史 prefix **不必重新算**（只要还没被别的请求挤出缓存）。

### 7.2 收益与开关

- **更快的 time to first token（TTFT）**；
- **更少重复计算 / 更省能量**；
- 启用方式：服务器或 `LLM` 类上的 **`enable_prefix_caching` 标志**（口播原文；具体 CLI/API 拼写以当时文档为准）。
- v0.4.3 里也提到 **Accelerated Hashing**（#4696）以提升 Prefix Caching 性能。

### 7.3 长期如何管理缓存？`[00:25:24]`

现场问题：cache 长期如何管理？

- 当前主要是 **LRU（Least Recently Used）**；
- 替换策略接口相对简单（Python），可扩展其他方法；
- 可参考 Prefix Caching 相关 **RFC / tracking issues**，欢迎贡献。

---

## 8. 数千条查询的流水线怎么跑？`[00:18:18]`

（报名问题，西班牙语提问，Michael 未朗读原文。）

**离线批量（直接用 LLM / engine 类）时的行为概要：**

1. 一次提交成千上万条 prompts。
2. vLLM 根据 **已为 PagedAttention 预分配的显存** 等，决定大概能同时处理多少 token / 多少条。
3. 尽量把能装下的 **prefill** 先跑起来，再进入 **continuous batching** 做解码。
4. 有请求生成结束、腾出预算后，再插入新的 prefill，**尽量维持最大工作 batch**。
5. 装不下的请求在队列里 **等待**，有空位再进入。

要点：**continuous batching + 显存预算** 决定吞吐形状，而不是「一次魔法跑完所有 query」。

---

## 9. 幻觉 / 数据增强 / Advanced Prompting `[00:20:06]`

问题涉及减少幻觉、数据增强、advanced prompting。

Michael：这更偏 **研究 / 应用层**，不是单纯 serving 栈能一锤定音。可关注：

- 合成数据生成；
- 继续微调；
- **RLHF** 等对齐；
- 更啰嗦的 system prompt、更长 context 来约束模型。

（不展开成具体配方——本场未给出逐步 recipe。）

---

## 10. 现场问答续：TGI vs vLLM、Discord、负载均衡 `[00:21:24]`

### 10.1 TGI 有而 vLLM 没有的？`[00:21:51]`

![GitHub README：vLLM 特性总览](slides/13_github_readme_overview_00-22-40.webp)

![GitHub：Supported Models 列表画面](slides/14_github_supported_models_00-23-20.webp)

Simon 的观点：

- **最大差距**：TGI 能跑 **任意 / 未专门优化的 Hugging Face 模型**；vLLM 侧重点是 **已覆盖优化路径的模型**。
- 除此之外，他认为 **功能大体 parity**，vLLM 有时甚至更多；需要持续更新对比。
- Michael 补充：`models` 目录里大约有 **35 个不同模型实现文件**；很多新模型其实落在 **Llama 兼容架构** 上。
- README 屏幕上可见的能力包括（以屏幕为准）：**PagedAttention**、continuous batching、CUDA/HIP graph、量化（GPTQ / AWQ / SqueezeLLM / FP8 KV Cache）、OpenAI-compatible API、NVIDIA & AMD、实验性 Prefix caching / Multi-LoRA 等。

### 10.2 有没有 Slack / Discord？`[00:23:11]`

- **vLLM：有 Discord**（主持人在聊天里贴了链接）。
- **Neural Magic：网站上有 Slack**。

### 10.3 负载均衡？多引擎怎么做？`[00:23:38]`

![讨论负载均衡 / Prometheus / K8s 时的会场画面](slides/15_prometheus_or_k8s_talk_00-24-40.webp)

Simon：

- **当前不在 vLLM 核心范围**：vLLM 专注 **单节点（可多 GPU）上高效跑一个模型实例**。
- 负载均衡交给上层：生产中已有人用 **Kubernetes + KServe** 或其它 **load balancer** 调度多个引擎。
- 研究上他们也在看，但实践上 cloud-native 方案已经能用。

Michael 补充：

- vLLM server **暴露 Prometheus metrics**，可接可视化与自动扩缩容规则（过载时切流量到其它副本）。
- 定位：**单节点 / 少数 GPU 上的推理服务器**，上面再叠编排。

---

## 11. 如何系统学习推理并贡献？`[00:30:15]`

问题：玩过几个 inference server，想贡献，有什么资源 / 学习路径？

Michael 建议：

1. 先想清楚你是对 **推理系统本身** 感兴趣，还是有一个 **具体 LLM 应用**。
2. 若是应用向：用 **DSPy / LangChain** 等（ASR：disb）+ **vLLM 作后端**，亲自踩「API 缺什么优化 / 缺什么特性」——**从自己的需求出发最容易做出有意义的贡献**。
3. 再看前面的 Issue 清单：多模态、CPU、投机解码、**serving FLOPs 日志（#3490）** 等。
   - FLOPs 一项口播称：**多半可用 Python 估模型 FLOPs 与利用率**，但对社区理解「离光速性能还有多远」很重要，也容易获得认可。

![再次展示 Issue Requests For Help](slides/16_contribute_issues_again_00-32-00.webp)

并提醒在 GitHub 上找 **`good first issue`** 标签。

---

## 12. Ray vs Tensor Parallel；如何接入新并行库 `[00:32:55]`

![讨论 Ray / Tensor Parallel 时的会场](slides/17_ray_vs_tp_discussion_00-33-20.webp)

![PR #4539 MultiprocessingGPUExecutor 详情页](slides/18_mp_executor_pr_00-34-40.webp)

### 12.1 「Ray」和「Tensor Parallel」不是同一层

Michael / Simon 澄清：

- **Ray 可以**用来起 **多个 vLLM 实例 / 副本**（有点像编排层，类似 K8s 的一种用法）。
- **在 vLLM 内部**，Ray 也曾用于 **多 GPU 上的 Tensor Parallel 进程编排**；现在正变成 **可选**，并允许其它后端。

### 12.2 两层抽象（Simon）

1. **并行执行后端（executor / process orchestration）**：如何起进程、如何通信。
   - 过去常用 **Ray**；
   - IBM 等贡献了 **MultiprocessingGPUExecutor**（基于 Python `multiprocessing`）；
   - 也有人在加 **torchrun / PyTorch 原生** 一类选项（口播略含糊，**以 PR/文档为准**）。
2. **模型切分策略（如何 shard）**：
   - 现有主力：**Tensor Parallel**——每步 matmul 跨 GPU，偏向打满显存与算力；
   - 进行中：**Pipeline Parallel**——模型按 stage 切开（前半卡 / 后半卡），在 **慢互联 / 非 InfiniBand** 等场景下改善吞吐（口播提到与某合作方推进；ASR 听成 “syn ml”，**合作方名称以屏幕/议题为准**）。

目标：策略与后端都更 modular，方便替换。

### 12.3 PR #4539 屏幕要点（以屏幕为准）

- 标题：`[Core] Add MultiprocessingGPUExecutor #4539`（已 Merged）
- 引入 **Python multiprocessing executor**，作为单节点推理时 **Ray 的替代**。
- 若已安装 Ray 则仍可用 Ray；否则用 vanilla multiprocessing；也可用 **`--distributed-executor-backend=mp`** 强制。
- 默认 worker 用 **`spawn`**；环境变量 **`VLLM_WORKER_MULTIPROC_METHOD=fork`** 可改成 fork（启动更快）。
- 口播：实现大约 **200 行量级**，是 Ray 之外多 GPU executor 的早期范例之一。

---

## 13. Docker 镜像里出现乱码 / 串输出？`[00:36:53]`

问题：在 Docker image 里跑 vLLM 时出现 **gibberish / mixed-up generations**。

建议排查：

1. 尽量做出 **最小可复现例子**——这是关键；
2. 能在 **offline batching** 接口上复现更好（比 server 路径更易确定）；
3. 区分是 **模型本身幻觉 / 不稳定性**，还是系统 bug；
4. 试 **greedy decoding**：若 greedy 也坏，更像确定性 bug；若只在随机采样出现，可能与采样设置有关。

本场未给出针对某一模型的确定根因。

---

## 14. 如何加入社区 `[00:38:50]`

![Get Involved With the Community](slides/19_get_involved_00-39-00.webp)

![同一页：强调 Meetup / Office Hours / Ray Summit](slides/20_get_involved_ray_summit_00-40-20.webp)

![招聘与社区使命页（careers）](slides/21_careers_00-42-20.webp)

幻灯片四块（以屏幕为准）：

1. **Contribute to key vLLM features**
   - 看 **good first issue**；
   - 用其它工具做 examples / demos。
2. **Share your vLLM use case**
   - 来 Discord / Neural Magic Slack 「bounce ideas」；
   - 可被收录进社区 newsletter。
3. **Become a vLLM regular**
   - **第 4 次 vLLM Meetup**：2024-06-11，San Francisco Cloudflare offices（有 waitlist）；
   - **下一场 Office Hours：2024-06-20**；
   - **Ray Summit**（约 2024-10）：有 **vLLM track**，欢迎投稿讲自己的项目/产品。
4. **Join Neural Magic’s mission**
   - 目标：把开源 LLM 与 vLLM 带到每个企业；
   - 招聘：**https://neuralmagic.com/careers**（口播约 **10** 个岗位，不全是 vLLM Engineer）。

Simon 补充 Ray Summit：Anyscale 把整条 track 留给 vLLM / LLM 推理社区交流。

---

## 15. Boston 线下活动？收尾 `[00:42:48]`

![结束致谢画面](slides/22_closing_thanks_00-44-35.webp)

Naga 提问：未来会不会在 **Boston, Massachusetts** 办 LLM 活动？

- 回复：**possibility is a good word**——很有兴趣；
- 曾尝试在 6 月窗口推进，但 Office Hours 优先；
- Neural Magic 愿主办，也可借助 **MIT** 场地；East Coast 其它城市也行；
- 目标大致 **later summer**；需要知道有多少人真的会到场。

收尾：感谢参与；有问题可继续留在会里或上 **GitHub**；**两周后再见**（下一场 6 月 20 日）。

---

## 工程经验

1. **先定义工作负载，再选并行与量化**  
   同一台 8×A100，跑 Llama-3 70B：高并发大 prefill 更倾向 **TP=8 + FP16/BF16**；中等负载可 **GPTQ+Marlin 缩小权重**，用 **2/4 卡多副本 + LB** 换延迟。没有万能开关。

2. **用 vLLM 自带 benchmark，用自己的数据分布**  
   主持人明确说：公开「满节点 tricks 大全」当时还缺；最靠谱是跑官方 benchmarking scripts，按真实输入输出长度分布 profiling。

3. **量化：权重 4-bit 与激活 8-bit 是不同难度**  
   权重-only（GPTQ/AWQ）到 4-bit 常可控制在约 <1% 损失；**激活量化** 更怕 outlier，INT8 要 **selective quantization** 或 FP8 一类更大动态范围格式。

4. **先看激活范围，再决定哪些层不量化**  
   Llama 2 例子里单个 `mlp.down_proj` 激活范围可到六位数，与其它层差三个数量级——盲目统一 INT8 会伤精度。

5. **Prefix Caching：聊天 / RAG 固定前缀场景优先打开**  
   `enable_prefix_caching`；理解 **LRU** 驱逐；高复用低负载时 TTFT 与能耗收益明显；hashing 性能在 v0.4.3 有专门优化。

6. **vLLM 管单引擎，K8s/KServe/LB 管多副本**  
   不要指望框架内置完整负载均衡；接 **Prometheus metrics** 做扩缩容与路由。

7. **Ray 可选化是重要运维信号**  
   单节点可用 **multiprocessing executor**（`--distributed-executor-backend=mp`）；Ray 仍可作多实例编排。分清 **executor 后端** vs **TP/PP 切分策略**。

8. **Pipeline Parallel 面向慢互联**  
   TP 吃满算力；PP 适合跨机器 / 非 InfiniBand 等；大模型（如 400B 级）会推着 PP 成熟。

9. **贡献路径：先当用户，再挑 Issue**  
   用 LangChain/DSPy+vLLM 挖缺口；或认领 multimodal / CPU / speculative decoding / serving FLOPs 等清单项；找 `good first issue`。

10. **Docker 异常输出先做最小复现**  
    Offline + greedy 是缩小问题面的两个抓手；分不清模型幻觉与引擎 bug 时不要先改一堆配置。

11. **企业落地常缺的是「周边」**  
    Neural Magic 强调 telemetry、dashboard、K8s 配置、支持发行版——这些往往比「再快 5%」更能决定能否上生产。

12. **社区节奏**  
    双周 Office Hours、季度 Meetup、Ray Summit track、Discord + Neural Magic Slack；有 case 可投稿 newsletter。

---

## 数字核对与口播勘误

| 主题 | 口播 / ASR | 采用结论 | 依据 |
| --- | --- | --- | --- |
| 视频时长 | — | **44:47（2687s）** | `video.info.json` |
| 版本 | 0.4.3 | **vLLM v0.4.3** | 幻灯片标题 |
| 70B FP16 显存 | “140 gigabytes” | **约 140GB 量级** | 口播；粗算 70B×2byte≈140GB |
| 70B 4-bit 显存 | “35 or 40” | **约 35–40GB 量级** | 口播 |
| PTQ 精度损失 | “less than 1%” | **约 <1%**（在所述设定下） | 口播经验值，非统一保证 |
| DeepSparse 条形图 | — | 2.8 / 9.0 / 16.6 / 24.6 tok/s；**8×** | 屏幕图表 |
| 激活范围 outlier | — | `layers.30.mlp.down_proj`≈**174761**；次高约 **1823**；约 **4000×** | 屏幕图表（**以屏幕为准**） |
| 模型实现文件数 | “35” | **约 35** | 口播 |
| Multiprocessing PR | — | **#4539**；`--distributed-executor-backend=mp`；`VLLM_WORKER_MULTIPROC_METHOD` | 屏幕 PR 页 |
| Meetup | June 11 | **2024-06-11 SF Cloudflare** | 幻灯片 |
| 下场 Office Hours | June 20 | **2024-06-20** | 幻灯片 / 口播 |
| 招聘岗位数 | “about 10” | **约 10** | 口播 |
| ASR：VM/BLM/flm | — | **vLLM** | 上下文与屏幕 |
| ASR：tbtq/gbq | — | **GPTQ** | 量化上下文 |
| ASR：page detention | — | **PagedAttention** | README 屏幕 |
| ASR：TJ | — | **TGI** | 与 Hugging Face 对比 |
| ASR：kerve/cetes | — | **KServe / Kubernetes** | 负载均衡上下文 |
| ASR：disb | — | **DSPy**（近音；**以屏幕为准**） | 工具列举 |
| ASR：syn ml | — | 合作方名称 **不确定** | 标「以屏幕为准」 |
| ASR：race Summit | — | **Ray Summit** | 幻灯片 |
| 官方 Google Slides export | — | 公开 export **410**，笔记改用视频帧 | 下载尝试 |

---

## 重点回顾

- **vLLM**：生产级开源 LLM 推理；offline batch + OpenAI 兼容 online；PagedAttention、continuous batching、TP、量化、Prefix Caching 等。
- **Neural Magic**：企业向推理与压缩（SparseML 等），深度贡献 vLLM（Marlin、FP8、激活量化等）。
- **v0.4.3**：新模型（Arctic、Phi-3-Small、Granite…）、**Embedding API**、多模态重构、AMD、Batch API、**Ray optional**、Prefix Caching hashing、Marlin 2:4 sparse、FP8、PP 起步。
- **量化经验**：权重 4-bit PTQ 常可接受；激活 INT8 要处理 outlier（selective quantization / FP8）。
- **8×A100 + 70B**：满载偏 TP=8 全精度；中等负载可量化后多副本。
- **编排**：单引擎交给 vLLM；多副本交给 K8s/KServe/LB + Prometheus。
- **并行分层**：executor（Ray / mp / …）≠ 切分（TP / PP）。
- **参与**：Issue 清单、good first issue、Meetup、6/20 Office Hours、Ray Summit、careers。

---

## 本场未展开但提到的后续方向

- Encoder-decoder 模型支持；
- 更完整的公开 **performance best-practices** 文档；
- FP8 更完整的公开流程与内容；
- Pipeline Parallel 与更大模型（Llama 3 400B 级）就绪；
- AutoFP8 / FP8 KV cache（找 Michael）；
- East Coast / Boston 线下活动意向。

---

*笔记整理自 YouTube 视频与自动字幕，图表与 PR 编号以课堂屏幕为准。*
