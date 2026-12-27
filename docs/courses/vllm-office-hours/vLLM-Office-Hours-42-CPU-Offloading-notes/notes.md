# vLLM Office Hours #42｜CPU Offloading Connector 深潜（2026-01-29）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周生态更新（**Mistral 内存泄漏排查博文**、**Mixture-of-Models on AMD + vLLM-SR**、**DeepSeek-OCR 2 / Kimi K2.5 / Arcee Trinity-Large / Qwen3-ASR**）、**vLLM v0.15.0** 发布要点，以及专题：**CPU KV Cache Offloading Connector**（动机、用例、QuickStart、代价与监控、TTFT/吞吐基准、DMA vs Custom Kernel、跨层 KV 布局、路线图），加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #42] Deep Dive Into the vLLM CPU Offloading Connector - January 29, 2026** |
| 视频 | https://www.youtube.com/watch?v=LFnvDv1Drrw |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 19** 集；用户 1–51 范围中的 **第 19** 集） |
| 时长 | **约 1:03:53**（本地 `ffprobe` **3832.93 s**；源片 **1920×1080**） |
| 上传日期 | **2026-01-30**（YouTube `upload_date` **20260130**；场次日期 **January 29, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager，Red Hat；Meet 画面名牌与投影片一致） |
| 项目更新 | **Michael Goin**（Principal Engineer / **vLLM Committer**，Red Hat） |
| 专题主讲 | **Or Ozeri**（Research Staff Member，IBM Research；投影片标注 **vLLM Committer**；口播称其约 **24 小时内**刚成为 committer） |
| 联合作者（未直播） | **Danny Harnik**（Sr. Technical Staff Member，IBM Research；标题页有照片，口播称未现场加入） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/15IPOszlbDDQIHPTivY9LSJFfAv-gFYccA5BqKvUoyJg/)（导出 PDF **33** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours · https://vllm.ai/events |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome to office hours and agenda |
| 03:01 | What is vLLM? |
| 05:56 | vLLM project update |
| 22:01 | Deep Dive Into the vLLM CPU Offloading Connector |
| 55:06 | Q&A and open discussion |

（结尾 Thank you 页只放在收束小节，**不**当作问答截图。）

**字幕来源**

- **优先**：`yt-dlp` 英文自动字幕（`video.en.srt`），已清洗为可读转写。
- 本集 **未**改用本地 faster-whisper（自动字幕可用且连续）；空白检查见文末勘误——仅收尾处约 **10 s** 空隙，非 VAD 切掉口播。

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [议程与后续场次](#2-议程与后续场次)
3. [Q1 2026 Meetup 日程](#3-q1-2026-meetup-日程)
4. [What is vLLM](#4-what-is-vllm)
5. [Mistral：调试 vLLM 内存泄漏](#5-mistral调试-vllm-内存泄漏)
6. [Mixture-of-Models on AMD + vLLM-SR](#6-mixture-of-models-on-amd--vllm-sr)
7. [DeepSeek-OCR 2](#7-deepseek-ocr-2)
8. [Arcee Trinity Large](#8-arcee-trinity-large)
9. [Kimi K2.5](#9-kimi-k25)
10. [Qwen3-ASR](#10-qwen3-asr)
11. [v0.15.0：Model Support 与 Engine Core](#11-v0150model-support-与-engine-core)
12. [v0.15.0：Hardware、AMD 与其它平台](#12-v0150hardwareamd-与其它平台)
13. [v0.15.0：API、依赖与破坏性变更](#13-v0150api依赖与破坏性变更)
14. [专题开场：CPU Offloading Connector](#14-专题开场cpu-offloading-connector)
15. [Outline](#15-outline)
16. [LLM Inference 与 KV Cache 背景](#16-llm-inference-与-kv-cache-背景)
17. [vLLM 的 KV Cache 与 Offloading 动机](#17-vllm-的-kv-cache-与-offloading-动机)
18. [CPU（DRAM）Offloading 为何划算](#18-cpudramoffloading-为何划算)
19. [Offloading Connector：QuickStart](#19-offloading-connectorquickstart)
20. [代价有效性与监控](#20-代价有效性与监控)
21. [性能：单请求 TTFT](#21-性能单请求-ttft)
22. [性能：并发吞吐](#22-性能并发吞吐)
23. [能否更快：DMA vs Custom Kernel](#23-能否更快dma-vs-custom-kernel)
24. [改变 vLLM 内存布局（0.12.0）](#24-改变-vllm-内存布局0120)
25. [布局变更后的 DMA vs Kernel](#25-布局变更后的-dma-vs-kernel)
26. [What's next](#26-whats-next)
27. [Q&A 全记录](#27-qa-全记录)
28. [收束与 Get Involved](#28-收束与-get-involved)
29. [工程经验](#29-工程经验)
30. [数字核对与口播勘误](#30-数字核对与口播勘误)
31. [本场关键链接速查](#31-本场关键链接速查)
32. [附录：本场时间线](#32-附录本场时间线)

---

## 1. 开场与嘉宾

![vLLM Office Hours 42 标题页](slides/01_title.webp)

**Saša Zelenović** 开场（Meet 名牌与投影片均为 **Saša**；英文自动字幕误听成 “Alan”，见勘误）：欢迎大家来到 **vLLM Office Hours #42**。同场有 **Michael Goin**（另一位共同主持 / committer），以及 IBM Research 的 **Or Ozeri**；标题页上还有 **Danny Harnik** 的照片——口播称 Danny **不会直播加入**，但是 CPU offloading 的重要合作者。

**喜讯**：他们从 Slack「小道消息」得知，**Or 大约在过去 24 小时内成为了 vLLM Committer**。现场鼓掌欢迎；投影片在 Or 姓名下已印上 **vLLM Committer**。观众因此同时听到 **两位 committer** 发言。

标题页四人：

| 姓名 | 角色 |
| --- | --- |
| **Michael Goin** | Principal Engineer，Red Hat；**vLLM Committer** |
| **Saša Zelenović** | Developer Marketing and Advocacy Manager，Red Hat |
| **Or Ozeri** | Research Staff Member，IBM Research；**vLLM Committer** |
| **Danny Harnik** | Sr. Technical Staff Member，IBM Research |

---

## 2. 议程与后续场次

![近两周更新与后续场次](slides/02_whats_new_upcoming.webp)

Saša：一月份 Office Hours **几乎每周一场**，非常忙；从现在起回到 **双周** 节奏——下周休息，**2 月 12 日**再回来，仍与 IBM Research 合作，专题是 **vLLM Triton-backend**（如何用 Triton 在 NVIDIA / AMD 上拿到 SOTA）。月底还在谈一场 **AMD GPU update**，日程仍在敲定；欢迎在 **vLLM Slack** 找他提选题或报名演讲。

投影片左侧 **vLLM Project Update** 提纲：

- **Debugging a memory leak in vLLM**
- **Building Mixture-of-Models on AMD GPUs with vLLM-SR**
- **DeepSeek-OCR 2, Kimi K2.5, Arcee Trinity-Large, Qwen3-ASR**
- **vLLM v0.15.0**

右侧 **Upcoming**：

- **[TODAY]** Deep Dive into the vLLM CPU offloading connector
- **[Feb 12]** vLLM Triton-backend: How to get SOTA performance on **NVIDIA** and **AMD** GPUs with just Triton（投影片原文拼写为 *NVIDA*，以屏幕为准）

并给出报名与往期录像入口（投影片 “Register / View previous recordings”）。

---

## 3. Q1 2026 Meetup 日程

![Q1 2026 Meetup 日程](slides/03_meetups_q1.webp)

Michael 接手后先提醒：本季度有大量 **线下 meetup**，部分后勤还在敲定。投影片 **Q1 2026 Schedule**（***Dates subject to change. Follow @RedHat_AI on X***）：

| 城市 | 日期 |
| --- | --- |
| Bengaluru | February 7 |
| Munich | February 24 |
| Pune | February 28 |
| Tokyo | March 5 |
| Wellington | March 7 |
| New York City | March 10（标注 **llm-d**） |
| Warsaw | March 10 |
| Vienna | March 12 |
| Beijing | March 15 |
| Boston | March 19 |
| Stockholm | March 25 |
| Mumbai | March 28 |

若人在附近，可关注 **Red Hat AI / vLLM** 的更新以确认最终议题与报名。

---

## 4. What is vLLM

![What is vLLM](slides/04_what_is_vllm.webp)

Michael 快速扫一遍 vLLM 定位（老听众可跳过细节）：

- 标语：**The High-Throughput and Memory-Efficient inference and serving engine for LLMs**
- 安装示例（屏幕）：`$ uv pip install vllm --torch-backend=auto` · `$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- **Broad Model Support（>100 arches）**：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere …
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；**Disagg Prefill/Decode**、**Disagg Encoder**
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等
- 生态：LLM Compressor、Speculators、**vLLM Semantic Router**、Recipes 等

屏幕统计（以投影片为准）：

- **69K+** GitHub stars，**800+** PRs/month
- **500K++** GPUs deployed 24/7
- **2K+** contributors，**10K+** members in **slack.vllm.ai**
- 另有一行：**>2000 Contributors from >50 major companies**

口播补充：本地 **RTX 3090** 到数据中心 **B200** 都能跑；硬件后端可插拔；模型架构「数百甚至接近一千」——**屏幕写的是 >100 arches**，口播偏乐观数字写入勘误。贡献来自 **50+** 大公司、项目约 **两年半** 历史。

---

## 5. Mistral：调试 vLLM 内存泄漏

![Heaps do lie 博文页](slides/05_mistral_memory_leak.webp)

标题：**Heaps do lie: debugging a memory leak in vLLM.**  
链接：https://mistral.ai/news/debugging-memory-leak-in-vllm

Michael：Mistral 用 vLLM 撑生产推理栈，这篇博文用幽默标题讲真实事故——大规模分布式部署里奇怪的 **memory leak**，并完整走了一遍排查过程。想了解「生产推理怎样保活、怎样调试」的人强烈推荐；工具与洞见都很 pragmatic。

---

## 6. Mixture-of-Models on AMD + vLLM-SR

![Mixture-of-Models on AMD](slides/06_mom_amd_vllm_sr.webp)

标题：**Building Mixture-of-Models on AMD GPUs with vLLM-SR**  
链接：

- https://blog.vllm.ai/2026/01/23/mom-on-amd-gpu.html
- https://play.vllm-semantic-router.com

Michael：这是 **vLLM Semantic Router** 与 **AMD ROCm** 合作产出。演示站 **play.vllm-semantic-router.com** 不只是聊天 UI，还有决策拓扑可视化——解释 **Mixture-of-Models** 如何把请求路由到「便宜又快」或「更大 / 更会思考 / 更擅长数学或写作」的模型。类比闭源侧 **GPT-5** 一类动态路由思路；Semantic Router 帮助高效地把请求送到合适模型。

（投影片上嵌了深色主题的 “Mixture of Models: Signal-Driven Decision Topology” 仪表盘截图。）

---

## 7. DeepSeek-OCR 2

![DeepSeek-OCR 2](slides/07_deepseek_ocr2.webp)

标题：**DeepSeek-OCR 2: Visual Causal Flow**  
链接：https://github.com/deepseek-ai/DeepSeek-OCR-2（投影片 “vLLM Inference → …”）

Michael：OCR2 是 DeepSeek-OCR 的演进；作为 **视觉语言输入**模型，更有意思的一点是——他们**不再使用传统 CLIP 风格 vision encoder**，而是用一个 **语言模型（口播称类似 Qwen2）充当 vision encoder**：先编码图像 patch，再利用其解码能力重排 patch、建立 patch 间关系，从而带来性能提升。细节以博文 / 仓库为准。

---

## 8. Arcee Trinity Large

![Arcee Trinity Large](slides/08_arcee_trinity_large.webp)

链接：https://www.arcee.ai/blog/trinity-large

Michael 简要提到社区新模型 **Arcee Trinity Large**，并指向官方博文（口播细节较少；以链接与屏幕为准）。

---

## 9. Kimi K2.5

![Kimi K2.5](slides/09_kimi_k25.webp)

Recipe：https://docs.vllm.ai/projects/recipes/en/latest/moonshotai/Kimi-K2.5.html

Michael：称赞 Moonshot 的开源进展（口播将其与闭源前沿对齐），并强调 **Day-0** 支持——鼓励大家自行跑或走 API。v0.15.0 的 Model Support 列表里正式收录 **Kimi-K2.5（#33131）**。

---

## 10. Qwen3-ASR

![Qwen3-ASR](slides/10_qwen3_asr.webp)

Recipe：https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-ASR.html

Michael：Qwen 团队发布了 **speech-to-text** 模型，投影片 / 口播对照 **Whisper large**、**GLM ASR Nano** 等，准确率表现积极；模型小、算力友好，并与 vLLM 在 **batch / streaming / 异步 serving** 上有大量原生集成。若你在用 Whisper 一类 ASR，值得一试（部分调优仍在进行）。这也呼应了后面 v0.15 的 **session-based streaming input**。

---

## 11. v0.15.0：Model Support 与 Engine Core

![v0.15.0 Model Support / Engine Core](slides/11_v015_models_engine.webp)

横幅（屏幕）：**🎉 335 commits from 158 contributors, including 39 new contributors! 🎉**

Michael：发布日当天就是 **v0.15.0**；可能还有小 hotfix——有人怀疑 **torch.compile 冷启动**回归，正在查。但仍有大量值得升级的功能。

### Model Support（摘录屏幕）

- **New architectures**：Kimi-K2.5（#33131）、Molmo2（#30997）、Step3vl 10B（#32329）、Step1（#32511）、**GLM-MoE-Lite**（#31386，口播对应 **GLM-4.7 flash** 一类架构）、Eagle2.5-8B VLM（#32456）
- **LoRA expansion**：Nemotron-H（#30802）、InternVL2（#32397）、MiniMax M2（#32763）
- **Speculative decoding**：EAGLE3 for Pixtral/Llava（#32542）、Qwen3 VL MoE（#32048）、**generalized draft model support**（#24322）——口播强调这是 V0 有、V1 一度没带上、现又加回的能力；在 MTP / EAGLE3 之外可用「同架构更小 draft」打更大 target；并行 draft（如 Pard / parallel Eagle）希望进下一版
- **Embeddings**：BGE-M3 sparse embeddings and ColBERT（#14526）
- **Model enhancements**：Voxtral streaming（#32861）、SharedFusedMoE for Qwen3MoE（#32082）、Nemotron Nano VL 动态分辨率（#32121）、Molmo2 vision quantization（#32385）

### Engine Core（摘录屏幕）

- **Async scheduling + Pipeline Parallelism**：`--async-scheduling` 现可与 PP 协同（#32359）；口播称 PP 场景大约 **30%** 提升（以口播为准，屏幕未写该百分比）
- **Mamba prefix caching**：`--enable-prefix-caching --mamba-cache-mode align`；屏幕写 **~2x speedup** by caching Mamba states（#30877）
- **Session-based streaming input**：面向 ASR 等交互负载；async generator 产出 **StreamingInput**，保持 KV 对齐（#28973）
- **Model Runner V2**：VLM support（#32546）等
- **LoRA**：Inplace loading（#31326）
- **AOT compilation**：torch.compile inductor artifacts（#25205）
- **Performance**：KV cache offloading redundant load prevention（#29087）、**FlashAttn attention/cache update separation**（#25954）——口播：拆开 attention 与 cache update，后续好与 RoPE、KV 量化等融合，并推广到更多 backend / MLA / GQA

---

## 12. v0.15.0：Hardware、AMD 与其它平台

![v0.15.0 Hardware / AMD](slides/12_v015_hardware_amd.webp)

### NVIDIA（屏幕）

- **Blackwell defaults**：FlashInfer MLA 成为 Blackwell 默认 MLA backend，TRTLLM 为默认 prefill（#32615）
- **MoE**：grouped topk fusion 约 **2%** E2E 吞吐（#32058）；NVFP4 small-batch decoding（#30885）；MoE + torch.compile 更快冷启动（#32805）
- **FP4 on Blackwell (SM100F)**：屏幕写 **Up to 65% faster FP4 quantization**，约 **~4%** E2E 吞吐（#32520）；口播提到 CUDA **12.9** 更宽 load
- 其它 kernel：topk_sigmoid、SplitK skinny GEMM atomics、MLA FP8 KV 的 fused cat+quant 等
- torch.compile：SiluAndMul / QuantFP8 CustomOp；Triton prefill attention

### AMD ROCm（屏幕）

- **MoRI EP**：Expert Parallel 的高性能 all2all（#28664）——口播强调这对 AMD 上大规模 EP / 集群推理很关键
- Attention：Shuffle KV layout + AiterFlashAttentionBackend 相关（#29887）
- **FP4**：MLA projection GEMMs + dynamic quantization（#32238）；口播提到 **MI350X** 等新卡优化
- Consumer GPU：Flash Attention Triton on **RDNA3/RDNA4**（#32944）

### Other Platforms（屏幕）

- **TPU**：Pipeline parallelism（#28506）、backend option（#32438）
- **Intel XPU**：AgRsAll2AllManager（#32654）
- **CPU**：NUMA-aware TP/DP on ARM（#32792）、PyTorch 2.10（#32869）
- Whisper torch.compile（#30385）；WSL 兼容修复（#32749）

---

## 13. v0.15.0：API、依赖与破坏性变更

![v0.15.0 API / Deps](slides/13_v015_api_deps.webp)

### API & Frontend（屏幕 + 口播）

- **Responses API**：partial message、`include_stop_str_in_output`、`prompt_cache_key` 等
- OpenAI API：`skip_special_tokens` 配置
- Score / Render endpoints：Render 是新抽象，把「token ID → 最终结果」的渲染拆开——对 **tool calling / reasoning** 以及未来 **vLLM Omni** 很重要
- Whisper API：verbose_json 增加 avg_logprob、compression_ratio
- Security：FIPS 140-3 hash 选项、`--ssl-ciphers`
- UX：按 **dp_size** 自动扩 **api_server_count**（口播：以前 DP 放大时 API server 数不跟着扩，现默认同比扩展，高吞吐 DP 更稳）；wheel variant 自动检测等

### Dependencies（屏幕）

FlashInfer **v0.6.1**、Transformers **4.57.5**、PyTorch **2.10**（CPU）、更新 DeepGEMM 等。

### Breaking / Deprecations（屏幕）

- Metrics：移除已弃用的 `vllm:time_per_output_token_seconds`，改用 **`vllm:inter_token_latency_seconds`**
- 移除一批 deprecated 环境变量
- Quantization：移除 DeepSpeedFp8、RTN；**HQQ deprecated**

讲完更新后，Michael 把舞台交给 **Or**。

---

## 14. 专题开场：CPU Offloading Connector

![专题标题页](slides/14_special_topic.webp)

**Or Ozeri**（IBM Research）：今天介绍与同事 **Danny Harnik** 的联合工作——最近合入 vLLM 的 **CPU KV cache offloading** 功能。

---

## 15. Outline

![Outline](slides/15_outline.webp)

屏幕大纲：

1. **Introduction**
2. **Use cases**
3. **QuickStart**
4. **Deep-dive**
5. **Next steps**

口播展开：先统一背景与问题；再讲 **何时**值得做 KV / CPU offloading、代价是什么；然后 QuickStart（怎么开、怎么确认在跑、怎么监控）；再深入性能优化与结果解读；最后讲后续扩展路线。

---

## 16. LLM Inference 与 KV Cache 背景

![LLM Inference](slides/16_llm_inference.webp)

![The KV Cache](slides/17_kv_cache.webp)

Or 把 LLM 抽象成黑盒：输入 prompt → **一步产出一个 token**。例：输入 *“I want to”* → 输出 *“eat”*（投影片示例；口播偶发说成 “it”，以屏幕为准）。

- **The bad**：昂贵（屏幕写 *Costly (grows quadratically)*）——算力密集，需要 GPU，耗电
- **The good**：**Cacheable**，而且是 **prefix-cacheable**——共享前缀就能省算力

第二张图：

- **First token**：整段 prompt 都要算 → **TTFT**（可能是毫秒到秒级）
- **Second token**：已有 **KV Cache**（存着 *“I want to”* 的中间状态），只需为新 token 计算 → **ITL / inter-token latency** 通常远小于 TTFT

Or：KV cache **最重要**的日常用途，其实是让 **同一条请求的 decode** 变快。

---

## 17. vLLM 的 KV Cache 与 Offloading 动机

![vLLM’s KV Cache](slides/18_vllm_kv_cache.webp)

![KV Offloading](slides/19_kv_offloading.webp)

屏幕三点：

- 使用 **GPU memory（HBM）**
- **Protects cache of running requests**——对 **ITL** 至关重要
- Cache **可跨请求复用**——可改善 **TTFT**

口播：vLLM 的核心贡献之一就是 **PagedAttention** 与高效 KV 管理；引擎会为请求分配 KV、在请求结束前保护它。下一步问题：除了服务单请求 decode，能否 **跨请求复用**？这取决于工作负载是否有 **公共前缀**。

常见场景（屏幕 **Use-case examples**）：

- **Multi-turn chats**（会话历史反复 prepend）
- **RAG**（文档 / 模板前缀重复）
- **P/D disaggregation**

当用户与文档规模上升，GPU 上大概只有「几十 GB 级」的 KV 空间（口播量级），装不下长期前缀 → 需要 **KV offloading**：

- **North–south**：单实例内向更大层扩展（GPU → CPU → 本地盘…）
- **East–west**：跨 vLLM 实例共享（共享存储、P2P…）

两者会交织：例如 offload 到 **共享文件系统**，看起来像本地盘，实际在做跨实例共享。**P/D**：prefill 与 decode 分到不同实例时，也可经 CPU 等中转共享 KV，减轻「GPU↔GPU 直拷」压力。

---

## 18. CPU（DRAM）Offloading 为何划算

![CPU DRAM Offloading](slides/20_cpu_dram_offloading.webp)

屏幕 **Why?**：

- **Widely available**
- **Performant**
- **Convenient staging area**
- **Mitigate preemptions cost**
- **Minimal overhead**

口播展开：

1. **几乎每台机器都有 CPU / DRAM**；磁盘或共享存储未必有。很多部署能拿到 **TB 级** DRAM；口播认为 vLLM 目前并没用满这些内存。
2. **CPU↔GPU 传输被硬件厂商大力优化**，吞吐可以很高。
3. 先落到 CPU，再做文件系统 / 对象存储 / **P2P / 节点间** 会容易得多——CPU 是很好的 **staging area**。
4. **Preemption**：vLLM 不知道请求最终会生成多少 token，可能超额并行导致 GPU KV 不够，被迫把请求踢出 HBM；若已有 CPU 副本，恢复时 **加载** 即可，避免整段 **recompute**。
5. 后面基准会显示：即便 **0% hit**（开了 offload 却没命中），开销也很小。

---

## 19. Offloading Connector：QuickStart

![The Offloading Connector](slides/21_offloading_connector.webp)

屏幕要点：

- **Introduced in vLLM 0.11.0**；**0.14.0 recommended**
- 默认 offload 到 **CPU**；**Supports CUDA-alike**
- **Supports a pluggable offloading backend**
- 用法：`vllm serve ... --kv_offloading_size <size_in_GB>`

口播细节：

- 名称里的 **Connector**：走的是 vLLM 的 **KV Connector API**（对外暴露 KV，便于集成各类方案）。
- **0.11** 引入后持续改进；**0.12** 有大性能改动（见后文布局）；**0.14** 把启用方式简化成上述 CLI——例如想要 **100 GB** CPU cache（按 **整个 vLLM 实例**计，与 TP worker 数无关），设 `--kv_offloading_size 100` 即可。
- 叫 **Offloading Connector** 而不是 “CPU Offloading Connector”，因为后端可插拔：可写 **filesystem** 等 backend；甚至可以 **out-of-tree**，不必推进主仓库。这比直接啃完整 Connector API 简单得多。
- 当前优化与演示主要在 **NVIDIA**；设计上扩展新加速器只需实现「块在 accelerator ↔ CPU 之间搬运」一类接口；**CUDA-alike** 亦覆盖 **AMD** 等。

本场 **QuickStart 以投影片 CLI + 监控页讲解为主**，视频中 **没有**单独切到终端 live demo（与「官方页没有的画面必须补截」对照：无额外终端帧可补）。

---

## 20. 代价有效性与监控

![Cost Effectiveness](slides/22_cost_effectiveness.webp)

![Monitoring](slides/23_monitoring.webp)

### Cost Effectiveness（屏幕）

- **Minimal cost**：**Asynchronous**；**Uses DMA**；开销 **model-dependent**，例：**0.16% on Llama-3.1-8B-Instruct**
- 当前是 **write-through**：当 **CPU cache > GPU cache** 时才更有意义
- **Coming soon**：**Offload preemptions-only mode**

口播对照：

- 旧 **v0** 路径里 offload 会 **卡住**调度（等拷贝完才能继续 batch）；新实现 **异步**，且走 **cudaMemcpy / DMA**，**不占用 SM** 做模型计算，干扰极小。
- **0.16%** = 口播 “sixteenth of a percent” / “much less than 1%”——指 **无命中、只付出 offload 成本** 时的吞吐劣化量级。
- 若 CPU 容量 **小于** GPU KV，多出的命中仍会被 GPU prefix cache「抢掉」，CPU 层收益有限。
- **Preemption-only**：只在被抢占时 offload；他们测过大约 **6–8 GB DRAM** 就能覆盖几乎所有 preemption 场景（口播数字，屏幕未写具体 GB，记入口播栏）。

### Monitoring（屏幕）

Prometheus（通用 connector 指标）：

- `vllm:external_prefix_cache_hits`
- `vllm:external_prefix_cache_queries` → 可算 hit rate

**New!**（口播：合并约数天前，**未进 0.15**，将进下一版）：

- `vllm:kv_offload_total_bytes`
- `vllm:kv_offload_total_time` → 可推导 offload 吞吐

**KV Events**（与 **llm-d** 集成）：`BlocksStored` / `BlocksRemoved`，带 `block_hashes=…`、`medium="CPU"`——router 可按 **CPU 侧命中** 做路由。

---

## 21. 性能：单请求 TTFT

![Single Request TTFT](slides/24_perf_ttft.webp)

图题（屏幕）：**Single Request TTFT**  
设定：**Llama-3.1-8B-Instruct**，**NVIDIA H100**  
纵轴：**TTFT (ms)**（约 0–8000）；横轴：**Prompt Length (K of tokens)**（约 0–100）

图例（屏幕）：

- **GPU Compute**（蓝）——口播对应 **不用 CPU offloading、在 GPU 侧重算**
- **Load from CPU**（橙）——口播对应 **用 Offloading Connector 从 CPU 加载**

屏幕在蓝线数据点旁标了倍率，是 **GPU Compute 相对 Load from CPU** 的 TTFT 比值。各点都印了标签：

| Prompt Length (K tokens) | 屏幕倍率 |
| --- | --- |
| 0（最左） | **X 2.2** |
| 10 | **X 6.8** |
| 20 | **X 9.4** |
| 30 | **X 11.1** |
| 40 | **X 12.8** |
| 50 | **X 14.5** |
| 60 | **X 16** |
| 70 | **X 17.7** |
| 80 | **X 19.2** |
| 90 | **X 20.7** |
| 100 | **X 22.3** |

口播补充：即便约 **1K** prompt 也大约有 **2×** TTFT 改善；到 **10K** 量级，从「几十毫秒」到「几毫秒」——他个人觉得 **TTFT 改善好看，但真实生产里更大的故事在吞吐**。

**读图注意**：纵轴是 **TTFT 毫秒**，点旁 **X** 是两条曲线的比值，**不是**另一张吞吐图上的加速比；不要和下一页的 **tokens/sec** 混读。

---

## 22. 性能：并发吞吐

![Concurrent Requests Throughput](slides/25_perf_throughput.webp)

图题（屏幕）：**Concurrent Requests Throughput**  
设定：**Llama-3.1-8B-Instruct**，**NVIDIA H100**，**10000 prefill requests of 512 tokens**  
横轴：**CPU Hit Rate (%)**（0–100）  
左纵轴：**Throughput (tokens/sec)**；右纵轴：**KV Data Throughput (GB/s)**（约 0–45）

- 有 CPU offloading 的曲线随 hit rate 上升而抬升；**Without CPU Offloading** 近似水平基线
- 点旁 **X** 是相对无 offloading 基线的吞吐倍率。屏幕标签齐全：

| CPU Hit Rate | 屏幕倍率 |
| --- | --- |
| **0%** | **X 0.9985** |
| 10% | **X 1.09** |
| 20% | **X 1.22** |
| 30% | **X 1.33** |
| 40% | **X 1.53** |
| 50% | **X 1.76** |
| 60% | **X 2.21** |
| 70% | **X 2.81** |
| 80% | **X 3.86** |
| 90% | **X 5.39** |
| **100%** | **X 8.62** |

**0% hit** 的 **X 0.9985** 与前文 **0.16%** 开销一致。**100% hit** 的 **X 8.62** 对上口播 “eight and a half times”。

**读图注意**：

- 这里的 **X** 是相对 **无 offloading 基线** 的吞吐倍率，**不是** TTFT 毫秒比
- 右轴 **GB/s** 是 **KV 数据搬运吞吐**，不要当成 tokens/sec

---

## 23. 能否更快：DMA vs Custom Kernel

![Can we do better?](slides/26_can_we_do_better.webp)

![DMA vs Custom Kernel 微基准](slides/27_dma_vs_kernel_microbench.webp)

屏幕问题：

- How fast can we copy **CPU → GPU**?
- 对比：**DMA（cudaMemcpyAsync）** vs **Custom CUDA kernel**
- 用 **micro-benchmark** 测试

微基准图题：**Single CPU → GPU Transfer Throughput**  
设定：**NVIDIA H100**，**Single transfer of 1000 blocks**  
纵轴：**Throughput (GB/s)**；横轴：**Block Size (KB)**（对数刻度：4 … 16384）

趋势（口播 + 屏幕）：

- **小 block**（例口播 **16 KB**）：DMA 大约 **~5 GB/s**，Custom Kernel 大约 **~30 GB/s**——kernel 明显更快
- 到约 **2 MB** 量级二者接近；再更大时 **DMA 略优**，并可摸到约 **~50 GB/s** 量级平台（曲线末端以屏幕为准）

因此关键问题变成：**vLLM 实际 offload 时的物理 block 有多大？**

---

## 24. 改变 vLLM 内存布局（0.12.0）

![Changing vLLM’s Memory Layout](slides/28_memory_layout.webp)

屏幕：

- 过去 KV blocks **按层分开存**
- **0.12.0** 改为跨层连续（口播；投影片 OCR 可见相关 PR 线索 **Support cross-layer KV blocks**，编号以仓库为准）
- 结果是 **IO 大小**显著变大：

| 模型 | 0.11.0 | 0.12.0 |
| --- | --- | --- |
| Llama-3.2-1B-Instruct | **16 KB** | **0.5 MB** |
| Llama-3.1-8B-Instruct | **32 KB** | **2 MB** |
| Llama-3.1-70B-Instruct（TP=4） | **8 KB** | **1.25 MB** |
| Qwen/Qwen2.5-3B-Instruct | **8 KB** | **0.44 MB** |
| Qwen/Qwen3-0.6B | **32 KB** | **1.75 MB** |
| Qwen/Qwen2.5-7B-Instruct | **16 KB** | **0.87 MB** |

口播：以前看起来「KV 明明很大，为何只按 16 KB 拷？」——因为 **按层条带化**；0.12 把同一逻辑 block 的各层放连续，物理拷贝单元从十几 KB 跳到 **0.5–2 MB** 量级。

---

## 25. 布局变更后的 DMA vs Kernel

![DMA vs Kernel TTFT](slides/29_dma_vs_kernel_ttft.webp)

![DMA vs Kernel Concurrent Throughput](slides/30_dma_vs_kernel_throughput.webp)

### 单请求 TTFT（屏幕）

- 模型改用更小的 **Llama-3.2-1B-Instruct**，**H100**
- 曲线：**DMA** vs **Custom Kernel**；纵轴 **TTFT (ms)**，横轴 prompt length（K tokens）
- 口播：在最差（约 **0.5 MB** block）情形，**Custom Kernel 的 TTFT 略好**

具体毫秒点未在图上印出数字标签——**不要编造**；只记录趋势：kernel 线整体低于 DMA，差距随长度略增。

### 并发吞吐（屏幕）

- 同模型；**10000 prefill × 512 tokens**
- 三条：**DMA**、**Custom Kernel**、**No Offloading**（虚线基线）
- 点旁 **X** 标注的是 **DMA 相对 Custom Kernel** 的吞吐倍率（吞吐上 **DMA 更高**）。屏幕标签：

| CPU Hit Rate | 屏幕倍率（DMA / Custom Kernel） |
| --- | --- |
| 0% | **X 1.1** |
| 10% | **X 1.12** |
| 20% | **X 1.13** |
| 30% | **X 1.14** |
| 40% | **X 1.17** |
| 50% | **X 1.19** |
| 60% | **X 1.25** |
| 70% | **X 1.32** |
| 80% | **X 1.28** |
| 90% | **X 1.25** |
| 100% | **X 1.07** |

口播结论：Custom Kernel 会 **占用 GPU SM**，与模型计算争用；**DMA 走拷贝引擎**，不抢计算核心——在布局变大后，**DMA 更像正确默认**。

---

## 26. What's next

![What's next](slides/31_whats_next.webp)

屏幕：

- **HMA support**（for long contexts）——Hybrid Memory Allocator / hybrid models
- **Enable by default**（口播结合 **preemption-only** 模式，考虑更安全地默认开启）
- **Offloading from CPU (tiering)**：
  - Filesystem
  - Object storage（e.g. **S3**）
  - **P/D disaggregation**

Or 收束后进入问答。

---

## 27. Q&A 全记录

（问答阶段以讲者画面 / 讨论为主；**不使用** Thank you 页充当问答截图。）

### Q1：LMCache 的 KV offloading vs vLLM 原生？

听众：正在用 **LMCache** 方案，和本场 vLLM 原生 CPU offload 有何区别？有无对比？

**Or**：自己主要做 vLLM 侧，不熟 LMCache，建议自行试用。  
**Michael** 补充：目标是让 vLLM **自带**好用的 CPU KV offload——几乎处处有 CPU 内存可挖。**LMCache** 是更广的库：共享 CPU、盘、数据库、专用设备等大量集成；选它通常是因为要接那些接口。vLLM 原生路径则是把 **CPU offload 本身**做快、做简单；仓库内外还有许多其它 **KV connectors**。  
另有同事插话：你们的实现是 **异步**的——这也可能是差异点之一。

### Q2：幻灯片「理论大幅吞吐」vs 频道里「生产约 2–3%」？

**Thomas**（跟过 CPU offloading 频道）：幻灯片吞吐提升巨大，但频道里 Or 贴过的某些基准大约只有 **2–3%** 吞吐提升，似乎取决于负载。生产里真正关键的是「有多少 block 需要从 CPU 装回且 GPU 里没有」——理论界限与生产差在哪？

**Or**：自己跑的是 **synthetic**；真实数字要看用户实测。  
**Michael**：现实负载定义千差万别；用户侧越来越需要 **更长生命周期的 prefix cache**。多轮 / **agentic**（工具调用、推理、结果返回）会在数秒到几十秒窗口内再次命中前缀；若 GPU 上已被挤掉，但 CPU 还在，就能避免重算例如 **50K** token 上下文。收益高度依赖负载；大 prompt + 高并发时 GPU KV 更紧，CPU offload 更容易显出价值。  
另外：**不要只看吞吐**——还要看 **TTFT**、**time per output token 的稳定性**；少做长 prefill 重算，decode 被打断也更少。

### Q3：Yuchen 补充（非提问）

Red Hat 内部在建更系统的基准：prefix-heavy vs 低重叠、不同 QPS、混合负载，在不同并发 / 上下文长度 / 模型尺寸上量化 **TTFT 与吞吐**，以便推荐缓存策略。并强调权衡轴：**GPU cache vs 本地 CPU cache vs 远程 cache**（含 LMCache 一类分布式 CPU cache）——本质是 **容量 vs 加载延迟**。结果稳定后可能发博文。

### 收尾

Shayan 被点名但未再提问。Michael：聊天里有 **大量**消息；Slack 有 **feat KV cache offloading** 频道，欢迎继续讨论 CPU offload 与其它 connectors。恭喜 Or 成为 committer；两周后再见（下一场 Triton-backend）。

---

## 28. 收束与 Get Involved

![Get involved](slides/32_get_involved.webp)

![Thank you](slides/33_thank_you.webp)

**Get involved** 页四条：

- **Contribute**：评论 / review PR，参与 RFC，找 good first issue
- **Give Us Feedback**：录像邮件回复，或直接在投影片评论
- **Join vLLM Developer Slack**
- **Join Red Hat’s vLLM Mission**：招聘 vLLM Engineers

Thank you 页四人署名同标题页（Or 下仍标 **vLLM Committer**）。口播说 “see you in **2 weeks**”；投影片文案写 “see you **next week**”——以双周日程与口播为准，见勘误。

---

## 29. 工程经验

1. **先问工作负载有没有可复用前缀**：多轮聊天、RAG、agent 工具往返，是 CPU KV offload 的主战场；没有前缀重叠，offload 帮不上 TTFT/吞吐。
2. **CPU 容量要大于 GPU KV 才「赚」**：当前默认 **write-through**；CPU ≤ GPU 时，命中往往已被 GPU prefix cache 吃掉。
3. **启用极简**：`vllm serve ... --kv_offloading_size <GB>`（**0.14+** 推荐）；尺寸按 **实例级** 理解，不要按「每 TP rank 再乘一遍」误配。
4. **开销可以很小，但是模型相关**：屏幕例 **Llama-3.1-8B-Instruct → 0.16%** 吞吐劣化（0% hit）；换模型要自己测，不能把 0.16% 当宇宙常数。
5. **异步 + DMA** 是与旧路径的关键差别：别阻塞调度，也尽量别用自定义 kernel 去抢 SM——布局变大后 DMA 更香。
6. **盯命中率，不要只盯峰值倍率**：Prometheus 用 `external_prefix_cache_hits / queries`；新字节/时间指标用来算 **KV 搬运吞吐（GB/s）**。
7. **理论 X 8.62≠生产保证**：合成 **100% hit** 给出上界；生产取决于有多少块「GPU 没有、CPU 有」。频道里个位数百分比提升与幻灯片数量级差，可以同时为真。
8. **读图先读轴**：TTFT 图的 **X** 是「GPU 重算 vs CPU 加载」时间比；吞吐图的 **X** 是相对无 offload 基线的 **tokens/sec** 倍率；DMA vs Kernel 吞吐图的 **X** 又是两者互比——**三者不可串换**。
9. **Preemption-only 值得跟**：只为被抢占请求付 DRAM，口播称 **6–8 GB** 可能就够覆盖多数抢占——适合想默认开启、又怕浪费的人。
10. **原生 CPU offload 与 LMCache 不是互斥叙事**：要「开箱 CPU 层」走 vLLM connector；要盘 / DB / 设备矩阵走 LMCache 等生态——先画清自己的 **介质与延迟预算**。
11. **跨层连续布局（0.12）是 IO 放大杠杆**：同样「逻辑 KV」，物理拷贝从十几 KB 到 MB 级，直接改变 DMA vs kernel 的胜负区间。
12. **llm-d / router 可消费 CPU medium 的 KV events**：多实例时，命中信息应进入路由，而不是只停在单进程指标。

---

## 30. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播 / ASR | 处理 |
| --- | --- | --- | --- |
| 场次时长 | ffprobe **3832.93 s** ≈ **1:03:53** | 描述约 1:03:53 | 以 ffprobe 为准 |
| 主持姓名 | Meet 名牌 / 投影片 **Saša Zelenović** | 自动字幕 “Alan” | **以屏幕为准**；ASR 误识别 |
| Or 成为 committer | 投影片已印 **vLLM Committer** | 「过去约 24 小时」 | 时间口播保留；头衔以屏幕为准 |
| Danny | 标题页有照片 | 「不直播加入」 | 一致 |
| GitHub stars 等 | **69K+** / **800+** PRs/mo / **500K++** GPUs / **2K+** contributors / **10K+** Slack | 口播「>2000 / >50 公司」与屏幕并列行一致 | 架构数见下行 |
| 模型架构数 | 屏幕 **>100 arches** | 「hundreds if not close to a thousand」 | **以屏幕 >100 为准**；口播写入此表 |
| v0.15 规模 | **335** commits / **158** contributors / **39** new | 一致 | OK |
| Async+PP | 屏幕仅写可协同 | 口播约 **30%** PP 提升 | 百分比标口播 |
| Mamba prefix cache | 屏幕 **~2x** | — | 以屏幕为准 |
| FP4 quant（Blackwell） | 屏幕 **up to 65% faster**；**~4%** E2E | 口播强调宽 load / CUDA 12.9 | 以屏幕为准 |
| MoE grouped topk | 屏幕 **2%** E2E | — | 以屏幕为准 |
| CLI | `--kv_offloading_size <size_in_GB>` | “KV offloading inside” 等 ASR 糊 | **以屏幕 CLI 为准** |
| 引入 / 推荐版本 | **0.11.0** 引入；**0.14.0** recommended | 一致 | OK |
| 无命中开销 | 屏幕 **0.16%** on Llama-3.1-8B-Instruct | “sixteenth of a percent” / ≪1% | 一致 |
| Preemption-only DRAM | 屏幕未给 GB | 口播 **6–8 GB** 几乎覆盖抢占 | 标口播；**以实测为准** |
| TTFT 图末端倍率 | 屏幕 **X 22.3** | 长上下文「大得多」 | 以屏幕 **X 22.3** 为准 |
| 短 prompt TTFT | 屏幕点旁另有较小 X | 口播约 **1K → ~2×** | 口播补充；点旁数字以屏幕为准 |
| 并发吞吐峰值 | 屏幕 **X 8.62** @ 100% hit | “eight and a half times” | 以屏幕 **8.62×** 为准 |
| 0% hit 吞吐 | 屏幕约 **X 0.9985** | ≪1% 损失 | 一致量级 |
| 微基准小块 | 口播 DMA ~**5 GB/s** vs kernel ~**30 GB/s** @ ~16KB | — | 标口播；曲线以屏幕为准 |
| 布局表示例 | 表内 KB→MB 数字见 §24 | 1B: 16KB→0.5MB；8B: 32KB→2MB | 以屏幕表为准 |
| DMA vs Kernel 吞吐图 X | 屏幕约 **1.07–1.25** 带 | DMA 吞吐更高 | **X = DMA/Kernel**，非 vs 无 offload |
| 幻灯片 vs 生产 | 幻灯片上界 **X 8.62** | 频道个位数 **2–3%** | 两者工况不同，均记录 |
| Thank you 文案 | “see you **next week**” | “see you in **2 weeks**” + 议程双周 | **以双周日程 / 口播为准** |
| 投影片拼写 | *NVIDA*（Triton 预告） | NVIDIA | 引屏幕时保留，正文写 NVIDIA |
| 示例输出词 | 屏幕 *“eat”* | 口播偶发 “it” | **以屏幕为准** |
| 字幕空白 | 仅 **01:02:38–01:02:48** 约 **10 s** | 无人应答 Shayan | **非** VAD 漏转；已核对 |
| 专名 ASR | vLLM / KV / TTFT / ITL / HBM / DMA / cudaMemcpy / llm-d / LMCache / ROCm / MoRI / Blackwell / Qwen / Kimi … | VLM、commuter、Quan、Kimiko、LLMD、ML cache… | 全文已按屏幕校正 |

---

## 31. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=LFnvDv1Drrw |
| 官方投影片 | https://docs.google.com/presentation/d/15IPOszlbDDQIHPTivY9LSJFfAv-gFYccA5BqKvUoyJg/ |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| Mistral 内存泄漏博文 | https://mistral.ai/news/debugging-memory-leak-in-vllm |
| MoM on AMD | https://blog.vllm.ai/2026/01/23/mom-on-amd-gpu.html |
| Semantic Router demo | https://play.vllm-semantic-router.com |
| DeepSeek-OCR 2 | https://github.com/deepseek-ai/DeepSeek-OCR-2 |
| Arcee Trinity Large | https://www.arcee.ai/blog/trinity-large |
| Kimi K2.5 recipe | https://docs.vllm.ai/projects/recipes/en/latest/moonshotai/Kimi-K2.5.html |
| Qwen3-ASR recipe | https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-ASR.html |
| vLLM GitHub | https://github.com/vllm-project/vllm |
| Slack | https://slack.vllm.ai |
| Office Hours 报名 | https://red.ht/office-hours |
| 活动 / 录像 | https://vllm.ai/events · https://vllm.ai/office-hours |

---

## 32. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:03 | 开场；介绍 Michael / Or / Danny；祝贺 Or 成为 committer；恢复双周日程 |
| 00:03–00:06 | What is vLLM |
| 00:06–00:14 | 近两周：Mistral 泄漏博文、MoM+AMD、DeepSeek-OCR2、Trinity、Kimi K2.5、Qwen3-ASR |
| 00:14–00:22 | **v0.15.0** 详解 |
| 00:22–00:37 | Offloading 背景、用例、CPU 动机 |
| 00:37–00:47 | Connector QuickStart、代价、监控 / llm-d events |
| 00:47–00:54 | TTFT / 吞吐基准；DMA vs Kernel；布局变更；What's next |
| 00:55–01:03 | Q&A（LMCache、生产 vs 理论、内部基准）与收束 |

---

*整理说明：投影片文字与图表数字以官方 PDF/Google Slides 为准；口播细节来自 yt-dlp 英文自动字幕，并已按屏幕校正专名与数字。未在屏幕标注的曲线点位不编造。*
