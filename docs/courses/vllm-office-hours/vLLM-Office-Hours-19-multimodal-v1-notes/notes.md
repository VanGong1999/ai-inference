# vLLM Office Hours #19：用 vLLM V1 跑多模态大模型（Multimodal LLMs With vLLM v1）

- **视频链接**：<https://www.youtube.com/watch?v=-WqJ8PbnFg8>（播放列表第 43 集）
- **频道**：Neural Magic
- **时长**：约 1:00:20（3620 秒）
- **录制日期**：2025-02-06（上传日期 2025-02-11）
- **讲者**
  - **Saša Zelenović**：Red Hat 首席产品营销经理，主持人
  - **Michael Goin**：Neural Magic（Red Hat）工程负责人，vLLM committer，讲 vLLM v0.7.0 / v0.7.1 版本更新和 DeepSeek 优化
  - **Roger Wang**：Roblox ML Platform 高级机器学习工程师，vLLM committer，多模态 workstream 负责人，讲本期主题
- **官方幻灯片**：<https://docs.google.com/presentation/d/1SZOJ1lCOj6BpHcwqCMcRNfjCNvEPInv8/>

## 一句话概述

前 20 分钟是 vLLM 社区动态和 **v0.7.0 / v0.7.1** 的更新（V1 alpha 可以试用了、`torch.compile` 完成集成、DeepSeek 的 **MLA** 和 **FP8 blockwise** 内核优化）。后半部分由 Roger Wang 讲 **vLLM V1 怎么重新设计多模态支持**：V0 有三个设计疏漏（不兼容 chunked prefill、prefix caching 只按 token ID 哈希、输入预处理阻塞 GPU），V1 分别用 **Encoder Cache + Encoder-aware Scheduler**、**带多模态哈希的 prefix caching**、**多进程引擎循环**和**多模态特征缓存（mirrored LRU cache）** 解决。基准结果：在线服务的高 QPS 段延迟明显下降；离线推理不开缓存约 +40%，100% 重复请求时达到 V0 的 339%。最后是路线图和 Q&A。

> 字幕说明：本笔记基于 YouTube 自动英文字幕（有不少识别错误，例如 vLLM 被识别成 "VM"、Qwen 被识别成 "quin/qu"），并对照幻灯片截图校对。幻灯片上的数字以截图为准。

---

## 目录

1. 开场与社区事务（00:00–06:30）
2. vLLM 与 Neural Magic 简介（06:30–09:20）
3. 近期值得读的博客（09:20–10:40）
4. vLLM v0.7.0 更新（10:40–14:55）
5. vLLM v0.7.1 更新：DeepSeek MLA 与 FP8 Blockwise 内核（14:55–19:30）
6. 主题演讲开场：多模态 workstream 与议程（19:30–21:20）
7. 大型多模态模型（LMM）是怎么工作的（21:20–22:20）
8. V0 的问题 ①：没考虑 Chunked Prefill（22:20–26:05）
9. V1 方案：Encoder Cache 与 Encoder-aware Scheduler（26:05–30:18）
10. V0 的问题 ② 与 V1 方案：Prefix Caching（30:18–32:20）
11. V0 的问题 ③：多模态数据预处理阻塞 GPU（32:20–33:40）
12. V1 方案：优化后的引擎循环（33:40–34:35）
13. V1 方案：多模态特征缓存（34:35–37:34）
14. 基准测试：在线服务与离线推理（37:34–40:41）
15. 未来工作 / 路线图（40:41–44:06）
16. Q&A（44:06–59:16）
17. 社区参与与收尾（59:16–结束）
18. 重点汇总
19. 注意点 / 易错点
20. 总结回顾与关键概念速查

---

## 1. 开场与社区事务（00:00–06:30）

![标题页](images/00-00_title.webp)
*00:00 标题页：vLLM Office Hours #19 – February 06, 2025，特别主题 "Driving Enhanced Support for Multimodal LLMs With vLLM v1"*

- 主持人 Saša 介绍三位讲者。Roger Wang 是**第二次**来 Office Hours：2024 年 8 月他讲过 V0 里的多模态支持，这次讲 V1 里的同一主题。
- 互动方式：可以开摄像头、直接发言、用 Zoom chat 提问；最后有专门的 Q&A。
- 会议录屏，剪辑后通过邮件发出（预计下周一或周二），Neural Magic 的社交渠道上也会发。

![未来 Office Hours 主题](images/03-30_future_topics.webp)
*03:30 上期社区投票想听的主题（打勾的是已安排的）*

社区想听的主题包括：Speculative decoding update、Constrained decoding、Metrics & observability、Data parallel 和 expert parallelism（MoE deep dive）、**Maximizing multimodal inference performance ✅（就是本期）**、Advances in KV cache compression、**vLLM v1 update ✅**、AMD deep dive、TPU deep dive、K8s stack deep dive、**vLLM Production Stack Deep Dive ✅**。主持人说 metrics / observability 呼声最高，团队正在准备。以后不需要专门做问卷，想听什么可以直接去 vLLM Slack 的 office hours 频道说。

![过去两周新闻](images/04-30_whats_new_two_weeks.webp)
*04:30 What's New [in the Past Two Weeks]*

- **vLLM 项目更新**：v0.7.0、v0.7.1 已发布：`torch.compile` 已完整集成；V1 alpha 发布，可以用 `VLLM_USE_V1=1` 试用；DeepSeek V3/R1 优化。主持人还提到 0.7.2 在开会前几分钟刚发布，下次再讲。
- **接下来的 Office Hours**：
  - 2 月 20 日 *Exploring vLLM v1 Alpha*，讲者 Robert Shaw（Red Hat 工程总监、vLLM Core Committer）
  - 3 月 6 日 *vLLM Production Stack Deep Dive*，讲者 Yihua Cheng（芝加哥大学 CS 博士）
- **East Coast vLLM Meetup**：第一次东海岸 meetup，和 Google 合办，地点在 Cambridge（Boston）的 Google 办公室，**3 月 11 日**，下午 5 点开始签到，活动到 9 点（最后是社交环节），容量约 **150 人**。

## 2. vLLM 与 Neural Magic 简介（06:30–09:20）

![About vLLM](images/06-40_about_vllm.webp)
*06:40 About vLLM：开源模型服务的事实标准*

Michael Goin 介绍 vLLM：
- 开源 LLM 推理服务的"事实标准"：速度快、易用，加载 Hugging Face 模型的行为和预期一致，支持几十种主流模型，最新的推理加速研究会直接合进来。
- 硬件：因为依赖 PyTorch，除了 NVIDIA GPU，还支持 AMD GPU、Google TPU、AWS 加速器（Neuron）、Intel 加速器（Gaudi）和 CPU（x86/ARM）。
- 任务：不只是纯文本，还支持多模态、Embedding、Reward Modeling。DeepSeek 发布后，vLLM 在 TRL（GRPO 一类后训练方法，字幕识别成 "trpo"）里用得很多。
- 推理优化：量化（INT8、FP8、GPTQ、AWQ、KV cache 量化）、Chunked Prefill、Automatic Prefix Caching、Multi-LoRA、Speculative Decoding、Disaggregated Prefill；应用层功能：Tool/Function Calling、Structured Outputs；并行：Tensor Parallelism、Pipeline Parallelism（节点内多卡、多节点，跑 DeepSeek 这种大模型时尤其需要）。

![About Neural Magic](images/08-10_about_neural_magic.webp)
*08:10 Neural Magic 对 vLLM 的贡献*

Neural Magic / Red Hat 是 vLLM 最大的商业贡献方之一，主要做：
- **Inference Kernels**：FP8/INT8 CUTLASS `scaled_mm`、W4A16 Marlin、Machete、2:4 W8A8 Sparse Linear、MoE Grouped GEMM
- **torch.compile**：Torch Dynamo / Inductor 集成，自定义 fusion passes（量化算子融合、GEMM 与 collective 融合）
- **System Overhead**：v0.6.0 时做了 MQLLM、Async Output Processing；V1 里做了 AsyncLLM、EngineCore、Tensor Parallelism。Michael 强调：**V1 简化了调度器、降低了 CPU 开销，这是高 QPS 下性能好的关键**
- **Production Features**：Prometheus metrics、Grafana dashboard，以及结构化生成、工具调用、新模型架构等开源集成
- **压缩**：`llm-compressor` 框架和 `compressed-tensors` 格式（W8A8、GPTQ、AWQ、HQQ），目标是减少各种 checkpoint 格式的碎片化；还有量化模型仓库、稀疏基础模型、GPTQ / SparseGPT 算法和稳健的评测

## 3. 近期值得读的博客（09:20–10:40）

![Blogs 1](images/09-20_blogs_1.webp)
*09:20 博客：vLLM 成为 Llama Stack 的推理提供方；量化模型在长上下文任务上表现如何*

![Blogs 2](images/10-10_blogs_2.webp)
*10:10 博客：DeepSeek 的 MLA 与 FP8 优化；vLLM V1 核心架构大升级*

1. **Introducing vLLM Inference Provider in Llama Stack**：vLLM 成为 Meta 主导的 Llama Stack 的推理提供方，说明社区采用度在提高。
2. **How Well Do Quantized Models Handle Long-Context Tasks?**：Neural Magic 研究团队评测了 Llama 8B / 70B 在不同量化级别下的长上下文表现，帮助用户按自己的精度要求选量化级别。
3. **Enhancing DeepSeek Models with MLA and FP8 Optimizations in vLLM**：见第 5 节。
4. **vLLM V1: A Major Upgrade to vLLM's Core Architecture**：V1 总览，后续还会有 `torch.compile` 等专题博客。

## 4. vLLM v0.7.0 更新（10:40–14:55）

![v0.7.0 highlights](images/10-40_v070_highlights.webp)
*10:40 v0.7.0 Highlights / Models / Hardwares*

**Highlights**
- **V1 引擎可以测试了**。V1 是为性能和架构简洁重写的引擎，**通过环境变量 `VLLM_USE_V1=1` 开启**（44 个 commit）。
  - Michael 提醒：V1 目前**还不支持 logprobs 和 structured output**（正在补），常见工作负载和常见模型应该能跑，欢迎试用并报告问题。
- 新增给后训练框架（RLHF 库）用的方法：`LLM.sleep`、`LLM.wake_up`、`LLM.collective_rpc`、`LLM.reset_prefix_cache`。用途包括在模型加载、服务期间修改权重，或者让权重"休眠"（移出 GPU 显存）之后再加载回来，便于把 vLLM 嵌入更大的后训练流程。
- **`torch.compile` 完整集成**，并且**在 V1 中默认开启**。V0 里可以通过 `-O3` 引擎参数手动开启。
- 这次发布有 **400 个 commit、132 位贡献者，其中 57 位是新贡献者**：28 项 CI / 构建改进（包括 nightly torch 测试、加入 genai-perf 做 benchmark），58 项文档改进（文档结构重组），161+ 个 bug 修复和杂项改进。Michael 补充：vLLM 累计贡献者**最近几周刚超过 800 人**。

**Models**
- 新生成模型：CogAgent、Deepseek-VL2、fairseq2 Llama、InternLM3、Whisper
- 新 pooling 模型：Qwen2 PRM、InternLM2 reward models
- **VLM：merged multi-modal processor 可以给模型开发者用了**。任何实现了 merged multi-modal processor 和 `get_*_embeddings` 方法（按官方指南）的模型，**会自动被 V1 引擎支持**。Michael 鼓励大家给还没迁移的模型贡献代码。

**Hardwares**
- Apple：**原生支持 macOS Apple Silicon**，可以直接在 MacBook 上从源码构建 vLLM，不需要 Docker 容器
- AMD：MI300 FP8 格式的 block_quant、多个模型调优过的 MoE 配置、block size 启发式（int8 模型平均 2.8x 加速）
- TPU：支持 `W8A8`
- x86：Multi-LoRA 和 MoE 支持
- **out-of-tree 硬件支持**有进展：华为 Ascend、Tenstorrent、IBM Spyre 等新后端正在走这条路线

![v0.7.0 features](images/14-00_v070_features.webp)
*14:00 v0.7.0 Features / Others*

- 分布式：支持 torchrun 和 SPMD 风格的离线推理；新增 `collective_rpc` 抽象
- API Server：**兼容 Jina 和 Cohere 的 Rerank API**。以前只能借现有的 scores API 自己拼，现在可以自托管和这两个服务兼容的 rerank 接口
- Kernels：
  - **Flash Attention 3**（暂时不含 FP8 attention）：在 H100 / Hopper 上提升很大。**V1 总是开着 chunked prefill，prefill 和 decode 混在同一批里**，FA3 对这种混合批次有专门优化
  - Punica prefill kernels fusion（LoRA）
  - DeepSeek V3：针对 CUDA graph 和较大的 `num_experts` 优化 `moe_align_block_size`
- 其他：新增 CPU offloading 的 benchmark 脚本；安全方面，`torch.load()` 时设置 `weights_only=True`

## 5. vLLM v0.7.1 更新：DeepSeek MLA 与 FP8 Blockwise 内核（14:55–19:30）

![v0.7.1](images/15-00_v071_highlights.webp)
*15:00 v0.7.1 Highlights：DeepSeek-R1 吞吐（8×H100，1000 输入 / 3000 输出 token）*

**Highlights**：这一版主打 DeepSeek 系列（V3/R1，也包括 V2）的 MLA 优化。和同一周周一发布的 v0.7.0 相比：
- 生成吞吐约 **3 倍**
- 能容纳的 token 数（KV cache 容量）约 **10 倍**
- 可以用 pipeline parallelism 横向扩展上下文
- 包括 MLA Kernel 和 FP8 Kernels；鸣谢 Neural Magic + Red Hat 的 @LucasWilkinson

图表 *DeepSeek-R1 vLLM Throughput*（NVIDIA 8×H100，1000 输入 token，3000 输出 token）：

| 版本 | 吞吐 |
|---|---|
| V0.7.0 | 238 |
| V0.7.1 - MHA | 335 |
| V0.7.1 - MLA | **821** |

**V1 相关**：新增 **zero overhead prefix caching** 设计文档（Michael 推荐读）。**V1 里 prefix caching 默认自动开启**，V0 里需要手动开。另外加了 V1 引擎的 metrics 和日志，目标是让 Prometheus 仪表盘能平滑迁移到 V1。
**Models**：MiniCPM-o（目前只支持文本输出）。**Hardwares**：Neuron 上基于 NKI、带 paged KV cache 的 flash-attention 内核；AMD 的 llama 3.2 支持合进上游。**Others**：引擎参数里可以覆盖 generation config；API 支持 DeepSeek R1 的 reasoning content。

![MLA](images/16-30_mla.webp)
*16:30 MHA / GQA / MLA 对比，以及 DeepSeek V3 的 KV 容量表*

**什么是 MLA（Multi-head Latent Attention）**：
- Llama 类模型常用 MHA（多头注意力）或 GQA（分组查询注意力）。DeepSeek 在 **DeepSeek V2 论文**里提出 MLA。
- MLA 是一种**极端的 KV cache 压缩**：存 KV cache 时先投影到一个**低维 latent KV 空间**（图中的 "Compressed Latent KV"），推理时只缓存这个压缩表示。精度上和 MHA 基本等价，KV cache 却小得多。
- 右侧表格（DeepSeek V3，batch size 按 1000 输入 : 3000 输出 token 计算）：

| 注意力 | 配置 | Max Tokens | Batch Size |
|---|---|---|---|
| MHA | 16 H100 TP8 PP2 | 67,900 | 16 |
| MLA | 16 H100 TP8 PP2 | 651,900 | 162 |
| MHA | 8 H200 TP8 | 54,560 | 13 |
| MLA（幻灯片上误标为 MHA） | 8 H200 TP8 | 512,000 | 128 |

- 幻灯片标题写的是："在 8×H200 上，token 容量从 54,560 扩大到 512,000，batch size 从 13 增加到 128。"
- Michael 的解读：最大 token 容量提升**约 10 倍**，对 batching 非常重要。1000 输入 / 3000 输出 token 大致代表推理（reasoning）类负载；batch size 能到 100 以上，硬件利用率才算好。

![CUTLASS FP8 blockwise](images/18-00_cutlass_fp8_blockwise.webp)
*18:00 Block-wise 量化示意，以及 Triton 与 CUTLASS FP8 blockwise 的 MatMul 延迟对比*

**FP8 Blockwise 量化**：
- channel-wise 或 group-wise 量化只沿一个维度分组；**blockwise 按二维块**给权重或激活分配 scale。
- DeepSeek V3 用 **128×128 的块**：每 128×128 个权重共用一个 scale，比纯 channel-wise 更精确。
- 之前 vLLM 只有 Triton 实现（加了调优），现在新增**自定义 CUTLASS 内核**。
- MatMul 基准（H100，MKN = batch_size × 5120 × 15360，延迟单位 μs）：

| batch size | Triton FP8 Blockwise | CUTLASS FP8 Blockwise |
|---|---|---|
| 1 | 84 | 47 |
| 16 | 84 | 44 |
| 32 | 112 | 44 |
| 64 | 56 | 46 |
| 128 | 190 | 43 |
| 256 | 371 | 61 |

- 线性层的开销降下来以后，团队可以专心做更复杂的 attention 优化。

## 6. 主题演讲开场：多模态 workstream 与议程（19:30–21:20）

![Roger 标题页](images/19-50_roger_title.webp)
*19:50 Roger Wang：Driving Enhanced Support for Multimodal LLMs With vLLM v1*

![Workstream](images/20-00_workstream.webp)
*20:00 Multi-modality Workstream 和贡献者*

- Roger：Roblox ML Platform 软件工程师（Roblox 在招人）。从 **2024 年 2 月**开始参与 vLLM，最早做**在线服务 benchmark**（对比不同推理引擎），后来负责多模态支持。
- Roger 的 GitHub 账号是 @ywang96，幻灯片上有 Multimodality workstream tracker 的链接。
- 这是团队成果：共同负责人 **Cyrus Leung**（vLLM committer，@DarkLight1337）；**Zifeng Mo**（vLLM committer，@Isotr0py）；**Jie Li**（vLLM committer，@jeejeelee）；很多社区成员（@imkero、@zifeitong、@petersalas 等）；以及 Roblox 的同事。

![Agenda](images/21-10_agenda.webp)
*21:10 议程：LMM 概述 → V0 的问题 → V1 改了什么、为什么改 → 基准 → 未来工作*

## 7. 大型多模态模型（LMM）是怎么工作的（21:20–22:20）

![LMM overview](images/21-20_lmm_overview.webp)
*21:20 大多数 SOTA LMM = 语言模型 backbone + 非文本模态的 encoder*

- 大多数 SOTA 多模态模型用 **decoder-only 语言模型作为 backbone**，再给非文本模态配一个 **encoder**。
- **vLLM 目前支持的输入**：文本、图像、音频、视频；**输出只有文本 / token**。
- 流程：图像或音频先经 encoder 编码成 embeddings → **和文本 embeddings 合并（merge）** → 送进 decoder-only LM。
  - 例 1：**LLaVA** 用 **CLIP** 把图像编码成 embedding（经过 Projection W），和语言指令的 embedding 一起送进语言模型。
  - 例 2：**Qwen2-Audio** 用 **Whisper** 音频编码器编码音频片段，和文本 embedding 合并后送进 QwenLM 做下一个 token 预测。
- V0 的具体设计可以看 Roger 2024 年 8 月那期 Office Hours。

## 8. V0 的问题 ①：没考虑 Chunked Prefill（22:20–26:05）

![What went wrong in V0](images/22-50_what_went_wrong_v0.webp)
*22:50 V0 的多模态支持在设计时**没有**考虑三件事*

1. **Chunked prefill**：当时假设请求总是一次性完整 prefill
2. **Prefix caching**：V0 的 prefix caching 只基于 token ID 设计
3. **高效的输入处理**：当时假设多模态输入处理的 CPU 开销很小

![Chunked prefill problem](images/24-20_chunked_prefill_problem.webp)
*24:20 Chunked Prefill：prompt 可以部分 prefill，但多模态 embedding 不能随意切*

**Chunked Prefill 是什么**：
- 允许 prompt **分块 prefill**，从而控制 batch size，避免长 prompt 的完整 prefill 拖慢其他请求的 TPOT（time per output token）。
- 图示（token budget = 10）：有 R1、R2、R3 三个请求，Step 0 完整 prefill R1 和 R2，R3 只 prefill 前两个 token；Step 1 一边 decode R1、R2，一边继续 prefill R3，以此类推。

**它和多模态的冲突**：
- Chunked prefill 假设 embedding **离散且因果**（1 个 token 对应 1 个 embedding），所以可以一段一段迭代 prefill。
- 多模态 embedding 通常是**连续特征**，而且因为 encoder 里是 **full attention**，**生成过程不能拆开**：不能一个 patch 一个 patch 地生成图像 embedding。
- V0 的 LMM 假设**完整 prefill**：多模态 embedding 一旦生成，就整体合并进文本 embedding（设计多模态框架时 vLLM 还没有 chunked prefill 功能）。开了 chunked prefill 就会不匹配，比如一张图有 10 个 embedding，当前 chunk 里却只有 2 个图像占位符 token。

![V0 可能的方案](images/25-40_chunked_prefill_v0_solution.webp)
*25:40 V0 里本可以采用的方案和它的问题*

**V0 里本可以采用的方案**（团队试过一部分）：
1. 按占位符 token ID 跟踪多模态 embedding 在输入序列中的位置
2. 需要时重新生成多模态 embedding
3. 只把当前 chunk 需要的那部分合并进去

**问题**：encoder 会**重复执行**，同一张图的 embedding 被反复生成。例子：**一个 64 帧、448×448 分辨率的视频会产生 16386 个 embedding**；如果 chunk（token budget）是 2000，要完整 prefill 这个请求，vision encoder 得重复跑**约 9 次**。

## 9. V1 方案：Encoder Cache 与 Encoder-aware Scheduler（26:05–30:18）

![Encoder cache & scheduler](images/28-50_encoder_cache_scheduler.webp)
*28:50 V1 的 Encoder Cache 与 Encoder-aware Scheduler（完整版幻灯片，含两个 Q&A）*

V1 的思路是**不重复生成，而是缓存**，同时让调度器感知 encoder：
1. **跟踪**多模态 embedding 在输入序列中的位置。
2. 调度器根据 **encoder 预算和 decoder 预算**两个预算，把请求排进当前 batch。
3. 当前 batch 里需要的多模态 embedding 由 encoder 执行生成，然后**放进 encoder cache（在 GPU 上！）**。
4. 需要和文本 embedding 合并时，从 cache 取出，合并后送进 decoder LM：
   - 后续 chunk 还要用的就**保留（Keep）**
   - 请求已经把这些 embedding 全部 prefill 完了就**驱逐（Evict）**
- **注意**：目前 encoder cache 是**按请求（request-by-request）设计的**，当前请求不再需要的 embedding 会被驱逐以腾出空间。
- 以后可以扩展成**跨请求共享 embedding**：两个请求 prompt 不同、图片相同，第二个请求可以直接用第一个生成的 embedding。**vLLM 目前还没有这个功能**，但设计上可以加。

**Q：为什么 cache 放在 GPU 而不是 CPU？**
A：`torch.to('cpu')` 可能非常贵。**光是把大 tensor 从 GPU 搬到 CPU 内存，有时就比 encoder 执行本身还慢**，更别说再搬回来。

**Q：为什么不把 encoder 和 decoder 放在不同的 CUDA stream 上并行跑？**
A：可以做，但是：(1) 可能又要把 embedding 存回 CPU 内存（或者找办法共享内存）；(2) 需要**非常仔细的流水线规划**，不能让 encoder 抢走 decoder 太多算力。小规模 benchmark 显示**目前不值得这份复杂度**。而且要看 encoder 大小：**LLaVA 的 encoder 约 4 亿（400M）参数，InternVL 的 encoder 最多到 60 亿（6B）参数**，encoder 有时很贵。

**隐藏的大工作量**：设计看着简单，但**多模态模型的接口要全部重写**。以前不是一张一张图、一段一段音频地调度，而是把请求里的多模态输入一股脑拿出来、flatten，再合并进文本 embedding（因为默认完整 prefill）。现在要细粒度调度，所以 embedding 必须**按对应的数据项（data item）存进 encoder cache**，调度器才能按需取。团队花了大量精力让 V0 上已有的多模态模型兼容这个新设计。

## 10. V0 的问题 ② 与 V1 方案：Prefix Caching（30:18–32:20）

![Prefix caching V0 problem](images/30-50_prefix_caching_v0_problem.webp)
*30:50 V0 的 prefix caching 只对 token ID 元组做哈希*

- V0 的 prefix caching **只对 token ID 元组做哈希**。
- 问题：多模态 embedding 在原始 prompt 里用**占位符 token** 表示，**所有请求的占位符 token 和 ID 都一样**。例如 LLaVA 里是 `<image>`，token ID 是 **32000**。
- **正确性问题**：两个请求 prompt 完全一样、图片不同（评测时很常见，比如 `"<image> Describe the image."`），只按 token ID 哈希的话，第二个请求会以为自己命中了缓存，**结果出错**。
- 所以 **V0 对多模态模型强制关闭 prefix caching**，即使有人只拿多模态模型做纯文本推理也一样关着。

![Prefix caching with metadata](images/31-40_prefix_caching_metadata.webp)
*31:40 V1：prefix caching 可以带上额外元数据（例如图像哈希）*

- V1 的 prefix caching 可以给当前 token block **附加额外元数据**，所以能把**多模态数据的哈希**（图像哈希、音频片段哈希）算进 block 的哈希。
- 幻灯片上的示例结构：

```text
Block 0
    Parent hash: None
    Token IDs: 1, 3, 7493, 1681, 1294, 1593, 3937, 9551, <p>, ..., <p>
    Extra hash: <image hash>
Block 1
    Parent hash: Block 0 hash
    Token IDs: <p>, ..., <p>
    Extra hash: <image hash>
Block 2
    Parent hash: Block 1 hash
    Token IDs: <p>, ..., <p>
    Extra hash: <image hash>
Block 3
    Parent hash: Block 2 hash
    Token IDs: <p>, ..., <p>, 4
    Extra hash: <image hash>
```

  （`<p>` 是图像占位符 token。每个 block 的哈希 = 父 block 哈希 + 本 block 的 token ID + 额外哈希，也就是图像哈希。）
- 设计文档：<https://docs.vllm.ai/en/latest/design/v1/prefix_caching.html>（Roger 强烈推荐读）

## 11. V0 的问题 ③：多模态数据预处理阻塞 GPU（32:20–33:40）

![Multimodal data processing](images/33-20_mm_data_processing.webp)
*33:20 V0 的多模态数据处理是阻塞的 CPU 操作*

- Roger 说：**这是 V1 相对 V0 最大的性能提升来源。**
- V0 的前端收到 PIL 图像（或音频 wav）后，要转成 tensor 给 vision encoder（或 Whisper encoder）用。这是一个**阻塞的 CPU 操作**，**GPU kernel 总是被 CPU 开销挡住**。
- 对 LLaVA 原版这种预处理简单（基本就是 resize）的模型还可以；**对预处理复杂的新模型就很糟**。
- **离线批量推理受影响最大**：用户一次提交一大批 prompt，经常能看到 GPU 在等 CPU。
- Roger 直接承认："这是设计疏漏，本来不该这么设计。"

## 12. V1 方案：优化后的引擎循环（33:40–34:35）

![Engine loop](images/34-10_engine_loop.webp)
*34:10 V1 引擎循环：Process 0（CPU 工作）与 Process 1（GPU 工作）解耦*

- V1 在 API server 后面有**两个进程**：
  - **Process 0（AsyncLLM）**：负责所有 CPU 上的工作，包括 `process()` 输入处理（PIL → tensor）、`detokenizer()`、`socket.send()` / `socket.poll()`、asyncio 队列等
  - **Process 1（EngineCore）**：busy loop，执行 `socket.poll()` → `schedule()` → `execute()`（forward）→ `socket.send`，**尽量让 GPU 一直有活干**
  - 两个进程之间通过 socket 传 `EngineCoreInput`（msgpack）和 `EngineCoreOutput`
- 右侧时间线：**V0 里 input processing 和 forward 串行交替**，GPU 有空闲；**V1 里两者并行**，只要 forward 已经拿到上一步准备好的输入，就能连续执行。

## 13. V1 方案：多模态特征缓存（34:35–37:34）

![Feature caching](images/36-20_feature_caching.webp)
*36:20 V1 多模态特征缓存：两个进程各有一个互为镜像的 LRU Cache*

- 观察：跑 vLLM 在线服务或离线推理时，**CPU 内存通常用得不多**，主要工作都在 GPU 上。
- 所以把 **"原始数据 → 特征 tensor"（processor 的输出）缓存起来**：同一张图反正要过 processor，干脆缓存结果。
- 设计要点：
  1. 用 CPU 内存**缓存从原始数据格式生成的特征**
  2. **复用 prefix caching 那套哈希**（`multimodal_hash`）作为 key
  3. **两个进程里各有一个 LRU cache，互为镜像**（AsyncLLM / Process 0 和 LLMEngineCore / Process 1）：
     - Process 0 的 cache 见过这张图 → 只把**哈希**发给 Process 1（两边缓存一致）
     - 没见过 → 发**哈希 + 生成的特征**，Process 1 收到后存进自己的 cache
     - 目的是**减少进程间的数据传输**，特征 tensor 可能非常大
  4. **"多模态 prefix ≈ 纯文本 prefix"**：特征已经缓存，比如多轮图像问答，图片到 tensor 的处理也被跳过，效果接近纯文本 prefix caching
- 这些改动是**协同设计**的：prefix caching 从一开始就按多模态数据重新设计，engine loop 和 feature caching 也一样。

![Shoutouts](images/36-50_shoutouts.webp)
*36:50 各模块的贡献者鸣谢*

- Encoder Cache & Encoder-aware Scheduler：@WoosukKwon、@petersalas
- Prefix caching with Metadata：@comaniac、@alexm-redhat、@rickyyx、@heheda12345
- Optimized Engine Loop：@robertgshaw2-redhat、@njhill、@russellb
- Multimodal Feature Caching：@alexm-redhat、@DarkLight1337
- 额外鸣谢：Merged Multimodal Input Processor（@DarkLight1337、@Isotr0py），不限于 V1，对整个 vLLM 都有好处；TPU 上的多模态支持（@mgoin）

## 14. 基准测试：在线服务与离线推理（37:34–40:41）

![Online serving](images/37-40_bench_online.webp)
*37:40 在线服务：Qwen2-VL 7B（1×H100），VisionArena 数据集，横轴 QPS，纵轴平均延迟（秒）*

**在线服务**：
- 模型：**Qwen2-VL 7B，1×H100**；数据集：**VisionArena**，来自 LMSYS（字幕听成 "Skylab"）的视觉问答数据集，采样自真实流量，每个请求的 prompt、图片、输出都不同。
- 横轴 QPS（1–10），纵轴平均延迟（秒）。
- **低 QPS 时差别不大；QPS 上去之后 V0 和 V1 差距明显**。从图上读：QPS=10 时 V0 约 16 秒，"OS Alternative"（另一个没具名的开源方案）约 7.7 秒，**V1 约 4.7 秒**。
- 结论：**在高吞吐区间，V1 表现最好**，也优于另一个开源方案。

![Offline inference](images/38-40_bench_offline.webp)
*38:40 离线推理：Molmo-72B-0924，H100，TP 4，MMMU Pro Vision，相对 V0 的吞吐百分比*

**离线推理**（主要展示 V1 缓存设计的收益）：
- 模型 **Molmo-72B-0924，H100，TP=4**；数据集 **MMMU Pro Vision**（常用来评测大模型）。
- 纵轴是**以 vLLM V0 为基线（100%）的离线吞吐**。三条线表示数据集中**重复请求的比例**（0% / 50% / 100%），用来模拟缓存收益。

| 设置 | 0% repeat | 50% repeat | 100% repeat |
|---|---|---|---|
| vLLM V0 | 100% | 100% | 100% |
| vLLM V1 no caching | 143.9% | 142.4% | 142.1% |
| vLLM V1 + feature caching + prefix caching | 142.3% | 232.5% | **339.1%** |

- 解读：
  - **只换成 V1、不开缓存，就有约 40% 的提升**。
  - **V1 默认开启缓存**。0% 重复（每个请求的图片和 prompt 都不同）时**有一点点性能损失**（143.9% → 142.3%），因为多了缓存和哈希计算，在意料之中，影响很小。
  - 请求共享前缀越多，提升越大，100% 重复时达到 339.1%。
  - 这**不只是 prefix caching（跳过 KV 生成）的功劳**，feature caching 也贡献很大：图片 → tensor 的 CPU 操作也被跳过了。

## 15. 未来工作 / 路线图（40:41–44:06）

![Future work](images/43-10_future_work.webp)
*43:10 Future work 完整版*

1. **完成 V1 迁移**
   - 大多数多模态模型已经被 V1 支持。看官方支持模型列表里的 **"V1" 列**，有绿色对勾就表示支持。
   - **优化混合模态推理**（一个请求里同时有音频、图像和文本）。目前常见用法是图像+文本、音频+文本、视频+文本，混合模态还少，但 Roger 预计今年会流行起来。
   - **API server 的多模态预处理优化**：让 API server 能更稳地处理 mp4、音频 wav、大图等大 payload。
2. **多模态输出**
   - **不做 diffusion**（讨论过几次，结论是这不是 vLLM 要做的）。
   - **要支持基于 decoder-only LM 的自回归多模态生成**，已经在路线图上。例子：
     - OpenBMB **MiniCPM-o**（音频输出；目前 vLLM 还不支持它的音频输出）
     - NVIDIA **Cosmos**（视频输入、视频输出，backbone 也是 Transformer）
     - DeepSeek **Janus-Pro**（图像输出：把图像离散成 token，也能把 token 还原成图像）
3. **多模态输入流式处理（Input Streaming）**
   - 有些场景会把视频流式送进 API server，希望边收帧边 prefill。
   - 目前 vLLM 只接受完整的视频文件或音频片段，**没有"暂停 prefill、等更多数据流进来"的机制**。随着实时交互越来越流行，团队会研究这个。

## 16. Q&A（44:06–59:16）

![Discussion](images/44-10_discussion.webp)
*44:10 讨论环节*

**Q1（Saša）：Roblox 是什么？Roblox 怎么在生产中用 vLLM 和多模态模型？**
- Roblox 不自己做游戏，而是**提供平台让开发者做游戏**，其他用户来玩、互动、交朋友。更像是"以游戏为形式的社交平台"。
- **用例 1：安全 / 内容审核**。Roblox 的大部分用户是孩子，安全是公司首要任务之一。用户可能上传对孩子有害的资产（例如游戏里的 3D mesh），做法是**给 3D 资产截图，连同审核政策一起发给多模态模型做图像理解**。例：截图里有枪、政策是"资产里不能有枪"，模型多数情况下能认出枪并判定违规。
- **用例 2：游戏内容理解**。新游戏上线时截游戏画面，用多模态模型快速理解游戏内容和玩法。

**Q2（Michael）：实时输入流式处理在现代架构下怎么做？**（Whisper 这类经典模型是把音频切成 10 秒或 30 秒的块逐块处理）
- Roger 的思路：比如用户用 iPad 实时拍视频。
  - 做法 A：等用户暂停或停止，再把整段视频连同 prompt 送去 prefill。
  - 做法 B：边拍边把帧和 prompt 送给 LLM。调度器需要能**暂停当前请求的 prefill**，标记"这个请求还没 prefill 完，虽然暂时没有新数据"，新数据到了再接着 prefill。性质上**类似 chunked prefill，只是新数据是实时到达的，而不是早就在队列里**。
- Michael 补充：这类模型的 prefill 会**和 decode 交错**：prefill 一段，decode 一段，再 prefill，再 decode。
- Roger 补充：有时还不能让调度器认为 prefill 已经结束（后面还有帧要来），需要把请求从 batch 放回队列，这比较复杂。

**Q3（Val，来自 W…，字幕不清楚，可能是 WEKA）：他们在做 Mooncake 的扩展和 disaggregated prefill/decode，用异步 IO、GPU Direct 和微秒级低延迟存储，KV cache 几乎不受限（TB 甚至 PB 级）。这种条件下，除了 prefix caching，feature caching 有哪些用例？**
- Roger：V0 时代曾让用户自己做缓存。发现开销问题后，vLLM **开放了直接输入图像 embedding / 视频 embedding 的接口**：用户可以不跑 processor 和 encoder，直接把 embedding 发过来，vLLM 合并进文本 embedding 后送进 LM。**V1 仍然保留这个接口**。
- 这是用户的选择：存储多就自己缓存 embedding；资源少、只想要端到端方案的用户，由 vLLM 负责。两类用户都要照顾，目前处在一个不错的平衡点。
- 可以优化的地方：如果只用 embedding 输入，其实可以**完全不加载 encoder**。**目前没有这样的 flag**，但可以定制。如果只做端到端推理，vLLM 就要负责把两个进程的流水线做好，互不阻塞。
- Val 追问：无限上下文场景（例如 Google 的 ring attention，逻辑上下文比 HBM 里的 KV cache 还大）怎么办？
  - Roger：vLLM 有 **KV cache offload** 相关工作：长上下文已经 prefill 的部分放不下时，卸到 CPU，再继续在 GPU 上 prefill。也有人在重构 KV cache 管理：现在的 KV block 是为 decoder-only 模型设计的，重构后要支持图像、音频 embedding 这种**连续、不好拆分的特征**。

**Q4（Michael）：feature caching、多模态 prefix caching 和 disaggregated prefill、KV offload 这些方向，有哪些值得研究的课题？**（V1 已经有了某种"分层缓存"）
- Roger：
  - 趋势：**图像表示越来越大**。LLaVA 不管原图多大（哪怕 4K）都 resize 后转成 **576 个 token**；更新的模型（如 Qwen2-VL、Qwen2.5-VL）支持的图像尺寸和 token 数要大得多（字幕这里有些混乱，提到 "4K" 和 "8K"）。**多图推理**也很常见。
  - 研究方向：如何高效处理 prompt 里**非常大的连续 embedding**（占大量 KV cache 空间），比如 KV 压缩；或者在建模层面更高效地提取图像特征，而不是简单切 patch 再过 ViT。
  - 也有人认为这是**数据问题**：数据够多，ViT 和 LLM 一起训练就能理解得更好。Roger 认为两种观点都成立。
  - 连"图像应该生成连续特征，还是离散成 token"都**还没有定论的架构**，所以这个方向很值得探索。
- Michael：也许 MLA 这类技术也能用在这里。问 DeepSeek-VL2 是否用了 MLA → Roger：应该是，因为它的 backbone 是 DeepSeek V2；但 vision encoder 可能不一样。
- Roger 对 DeepSeek 的个人看法：Janus-Pro 更像一项"评估研究"，因为只放出了 7B 模型（他自己猜，没放大模型可能是效果不够理想，"也许我错了"）。他期待可能出现的 DeepSeek V3 VL。
- **多模态推理（reasoning）**：北大（PKU）有个工作叫 **R1-V**，对 Qwen2-VL 做后训练，让**小模型（字幕不清，像是 "2B/3B"）在计数（counting）能力上达到 72B 模型的水平**。在多模态模型上做推理是很有意思的方向。

## 17. 社区参与与收尾（59:16–结束）

![Community](images/59-20_community.webp)
*59:20 Get Involved With the Community*

- **参与贡献**：评论和 review 感兴趣的 PR，参加 RFC 讨论，找 "good first issue" 标签，用其他工具做示例和 demo。也可以在 Slack 提反馈和功能需求，这会影响优先级。
- **反馈**：录屏会通过邮件发出，欢迎告诉团队哪里做得好、哪里可以改进；加入 vLLM Developer Slack。
- **East Coast vLLM Meetup**：Google 办公室，Cambridge, MA（Boston），**3 月 11 日（周二）下午 5–9 点**。
- Neural Magic 和 Roblox 都在招 vLLM 工程师（<https://neuralmagic.com/careers>）。

---

## 18. 重点汇总

1. **试用 V1**：v0.7.x 里设置 `VLLM_USE_V1=1`。**V1 默认开启 `torch.compile`、chunked prefill 和 prefix caching**。
2. **V0 多模态的三个设计疏漏**：不兼容 chunked prefill、prefix caching 只看 token ID（多模态下会出错，只能强制关闭）、输入预处理阻塞 GPU。
3. **Encoder Cache（在 GPU 上）+ Encoder-aware Scheduler**：按 encoder / decoder 两个预算调度，多模态 embedding 只算一次，按 chunk 取用，用完就驱逐。解决 chunked prefill 下 encoder 重复执行的问题（64 帧 448×448 视频 = 16386 个 embedding，chunk 2000 时要重复约 9 次）。
4. **Prefix caching 带元数据**：block 哈希 = 父哈希 + token IDs + 额外哈希（图像 / 音频哈希），多模态模型因此也能安全地用 prefix caching。
5. **最大的性能来源是把输入处理和 GPU forward 解耦**：Process 0（AsyncLLM，CPU）和 Process 1（EngineCore，GPU）并行。
6. **多模态特征缓存**：用富余的 CPU 内存缓存 processor 输出，两个进程的 LRU cache 互为镜像，命中时只传哈希。
7. **基准**：在线服务（Qwen2-VL 7B / VisionArena）高 QPS 时 V1 延迟最低；离线推理（Molmo-72B / MMMU Pro Vision）不开缓存约 +40%，100% 重复时 339.1%。
8. **v0.7.1 的 DeepSeek 优化**：MLA 让 KV 容量提升约 10 倍（8×H200：54,560 → 512,000 token，batch 13 → 128）；DeepSeek-R1 吞吐 238 → 821；CUTLASS FP8 blockwise（128×128 块）内核延迟明显低于 Triton。
9. **路线图**：完成 V1 迁移、混合模态、API server 预处理优化；自回归多模态输出（不做 diffusion）；多模态流式输入。

## 19. 注意点 / 易错点

- ⚠️ **V1 当时（v0.7.x）还是 alpha**：不支持 logprobs、structured output，不是所有多模态模型都支持，先查支持模型列表的 "V1" 列。
- ⚠️ **多模态 embedding 不能像 token 那样任意切开生成**：encoder 里是 full attention，所以 chunked prefill 要配合 encoder cache，而不是重新生成。
- ⚠️ **V0 里多模态模型的 prefix caching 被强制关闭**，即使只做纯文本推理也一样。不要以为在 V0 里打开 prefix caching 就对多模态有效。
- ⚠️ **只按 token ID 哈希会出正确性问题**：同样的 prompt（例如 `"<image> Describe the image."`）配不同图片，会错误命中缓存。评测场景特别常见。
- ⚠️ **Encoder cache 目前只在单个请求内有效**，不跨请求共享 embedding。跨请求复用目前靠 CPU 侧的 feature caching（processor 输出）和 prefix caching（KV）。
- ⚠️ **Encoder cache 放在 GPU 是有意为之**：GPU → CPU 搬 tensor 可能比 encoder 本身还慢。
- ⚠️ **缓存默认开启，在完全不重复的负载上有轻微开销**（哈希和缓存计算，例如 143.9% → 142.3%），影响很小，一般不需要关。
- ⚠️ **离线批量推理最怕 CPU 预处理阻塞**。预处理复杂的模型（不像原版 LLaVA 只需 resize）在 V0 上影响尤其大。
- ⚠️ 可以**直接输入图像 / 视频 embedding**跳过 processor 和 encoder，但**目前没有"不加载 encoder"的 flag**，encoder 照样占显存。
- ⚠️ **vLLM 不打算支持 diffusion 类图像生成**，只考虑 decoder-only 自回归式多模态输出。
- ⚠️ 幻灯片小错误：MLA 表格最后一行（8 H200 TP8，512,000 tokens，batch 128）**标成了 MHA，实际应该是 MLA**（和标题里"54,560 → 512,000"对应）。
- ⚠️ `torch.load()` 现在设置 `weights_only=True`（v0.7.0 的安全改动），加载自定义权重时要注意。

## 20. 总结回顾与关键概念速查

**一段话回顾**：vLLM V1 不是给 V0 的多模态打补丁，而是从调度、缓存、进程架构三方面一起重新设计。调度器同时看 encoder 和 decoder 预算，并把 encoder 输出缓存在 GPU 上，所以兼容 chunked prefill。prefix caching 的哈希加入多模态数据哈希，所以多模态模型也能安全复用 KV。CPU 预处理放到独立进程，再用两个镜像的 LRU cache 缓存预处理特征，GPU 不再等 CPU。结果是高并发在线服务延迟更低，离线批量推理吞吐至少 +40%，重复请求越多提升越大。

| 概念 | 一句话解释 |
|---|---|
| LMM（Large Multimodal Model） | decoder-only 语言模型 backbone + 非文本模态 encoder（如 CLIP、Whisper），encoder 输出的 embedding 和文本 embedding 合并后送进 LM |
| 占位符 token | prompt 里代表图像 / 音频位置的特殊 token，如 LLaVA 的 `<image>`（ID 32000），所有请求都一样 |
| Chunked Prefill | 把长 prompt 分块 prefill，和 decode 混在一个 batch 里，控制延迟；V1 总是开启 |
| Encoder Cache | V1 里 GPU 上的缓存，存当前请求的多模态 embedding，按 chunk 取用，用完驱逐 |
| Encoder-aware Scheduler | 同时根据 encoder 预算和 decoder 预算决定每步调度哪些请求 / token |
| Prefix Caching（V1） | 按 block 哈希复用 KV cache；哈希 = 父 block 哈希 + token IDs + 额外哈希（多模态数据哈希）；V1 默认开启 |
| Multimodal Feature Caching | 在 CPU 内存里缓存"原始数据 → 特征 tensor"的结果，用 `multimodal_hash` 做 key |
| Mirrored LRU Cache | Process 0 和 Process 1 各有一份内容一致的 LRU cache，命中时只传哈希，减少 IPC 数据量 |
| AsyncLLM（Process 0） | V1 的前端进程，负责输入处理、detokenize 等 CPU 工作 |
| EngineCore（Process 1） | V1 的引擎核心进程，busy loop：poll → schedule → execute → send，让 GPU 保持忙碌 |
| MLA（Multi-head Latent Attention） | DeepSeek V2 提出，把 KV 投影到低维 latent 空间缓存，KV cache 大幅压缩，精度约等于 MHA |
| FP8 Blockwise 量化 | 按二维块（DeepSeek V3 为 128×128）分配 scale，比 channel-wise 更精确；v0.7.1 新增 CUTLASS 内核 |
| `VLLM_USE_V1=1` | v0.7.x 里开启 V1 引擎的环境变量 |
| merged multi-modal processor | 新的统一多模态处理器接口；模型实现它和 `get_*_embeddings` 后会自动被 V1 支持 |
| Multimodal embedding 输入 | 可以直接给 vLLM 传图像 / 视频 embedding，跳过 processor 和 encoder（V1 保留此接口） |
