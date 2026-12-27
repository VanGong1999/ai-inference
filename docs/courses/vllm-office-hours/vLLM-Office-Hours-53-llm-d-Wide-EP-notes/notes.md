# vLLM Office Hours #53｜llm-d Project Update and Wide EP for Agentic Workloads（2026-07-09）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与嘉宾、Michael 的 **vLLM 近两周更新**（**DSpark**、Cohere fork 代理、**vLLM-Omni** TTS / Qwen3-Omni、退休原始 PagedAttention 内核）、**v0.24** 发布要点，**LLM Compressor** lightning（v0.11 / v0.12：新模型、**DDP 多卡**、**Converter** 抽象），以及 Robert Shaw 专题：**llm-d** 为什么需要分布式推理、前缀缓存感知路由、分层 KV、P/D 分离、**Wide EP**、流控与异步批处理，再到在 **H200** 上用 Wide EP 服务 **GLM-5.2** 的 AgentX 实测与成本对照，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #53] - llm-d Project Update and Wide EP for Agentic Workloads - July 9, 2026** |
| 视频 | https://www.youtube.com/watch?v=LXLKBHRm93U |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 8** 集；用户 1–51 范围中的 **第 8** 集） |
| 时长 | **约 54:23**（本地 `ffprobe` **3263.42 s**；源片 **1920×1080**） |
| 上传日期 | **2026-07-13**（YouTube `upload_date` **20260713**；议题日期 **July 9, 2026**） |
| 主持 / 更新 | **Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**）；**Saša Zelenović**（Sr. Manager, Tech Marketing, Red Hat AI） |
| Lightning | **Charles Hernandez**、**Brian Dellabetta**（Red Hat AI · **LLM Compressor** Maintainers） |
| 专题嘉宾 | **Robert Shaw**（Member of Technical Staff, Red Hat AI · **vLLM & llm-d Lead Maintainer**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1ptF7tsojgPo7HQuR9SOnTV2VSsSZ6jfByZGwItzYz8M/)（导出 PDF **37** 页，**960×540 pts** → 本笔记统一 **1920×1080**；跳过与第 12 页重复的第 13 页） |
| 报名 / 日历 | https://red.ht/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM intro |
| 01:22 | vLLM v0.24 project update |
| 16:52 | LLM Compressor update |
| 23:40 | llm-d deep dive: Wide EP for agentic workloads |
| 49:07 | Q&A |

**字幕说明**：优先用 **yt-dlp** 拉取 YouTube **英文自动字幕**（`video.en.srt`，约 **247 KB**）成功；未遇 429。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**llm-d**→LMD、**DSpark**→D Spark、**DFlash**→deflash、**Mooncake**→Moon Cake/Moonake、**LeaderWorkerSet**、**NIXL**、**Wide EP**→YDP、**AgentX**→agent X、**InferenceX**、**GLM-5.2**、**DeepSeek-V4**→Deep Seek V4 / DSv4、**MiniMax-M3**→Miniax M3、**PagedAttention**→page detention、**Woosuk**→Wuk/Wick、**Verda Cloud**→Verta Cloud、**Prime RL**→Prime RL、**GuideLLM**→guide LLM 等）。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Office Hours **#53**。不含后续 July 23「RL at 1T scale: prime-rl」专场正文。

**画面说明**：官方 Google Slides 导出后放大为 **1920×1080** 完整 16:9（未左右裁切）。Q&A 讲者同框帧取自源视频（本已是 **1920×1080**）全幅画面。未用「Keep building / Thank you」收尾页充当问答截图。

---

## 目录

1. [开场、嘉宾与后续场次](#1-开场嘉宾与后续场次)
2. [vLLM 生态速览](#2-vllm-生态速览)
3. [DSpark：推理与 Speculators 训练](#3-dspark推理与-speculators-训练)
4. [GLM-5.2 DSpark 规模化训练（Mooncake）](#4-glm-52-dspark-规模化训练mooncake)
5. [Cohere：用 AI 代理维护 vLLM fork](#5-cohere用-ai-代理维护-vllm-fork)
6. [vLLM-Omni：TTS 与 Qwen3-Omni 多阶段服务](#6-vllm-omnitts-与-qwen3-omni-多阶段服务)
7. [PagedAttention 原始内核退役](#7-pagedattention-原始内核退役)
8. [vLLM v0.24 发布要点](#8-vllm-v024-发布要点)
9. [Lightning：LLM Compressor 项目更新](#9-lightningllm-compressor-项目更新)
10. [专题交接：llm-d 与分布式推理动机](#10-专题交接llm-d-与分布式推理动机)
11. [llm-d 五大能力柱](#11-llm-d-五大能力柱)
12. [前缀缓存感知路由与 EPP](#12-前缀缓存感知路由与-epp)
13. [分层 KV Cache 与 Offloading](#13-分层-kv-cache-与-offloading)
14. [Prefill / Decode 分离](#14-prefill--decode-分离)
15. [Wide EP 与 LeaderWorkerSet 概览](#15-wide-ep-与-leaderworkerset-概览)
16. [流控、优先级与异步批处理](#16-流控优先级与异步批处理)
17. [Agentic 负载与 AgentX / InferenceX 语境](#17-agentic-负载与-agentx--inferencex-语境)
18. [为何需要 Wide EP：TP 与 MLA 的瓶颈](#18-为何需要-wide-eptp-与-mla-的瓶颈)
19. [DP Attention + EP MoE 的解法](#19-dp-attention--ep-moe-的解法)
20. [H200 上的 GLM-5.2 Wide EP 实测](#20-h200-上的-glm-52-wide-ep-实测)
21. [吞吐—交互性权衡与成本对照](#21-吞吐交互性权衡与成本对照)
22. [InferenceX 提交与收束](#22-inferencex-提交与收束)
23. [Q&A 全记录](#23-qa-全记录)
24. [工程经验](#24-工程经验)
25. [数字核对与口播勘误](#25-数字核对与口播勘误)
26. [本场关键链接速查](#26-本场关键链接速查)

---

## 1. 开场、嘉宾与后续场次

![Office Hours 53 标题页五位嘉宾](slides/01_title.webp)

片头自介绍（约 00:00）：

- **Michael Goin**：vLLM core maintainer，讲近两周更新与 **v0.24**；
- **Robert Shaw（Rob）**：vLLM 与 **llm-d** 的 lead / co-lead，讲专题；
- **Charles Hernandez**、**Brian Dellabetta**：LLM Compressor maintainers，讲 lightning；
- 投影片另列 **Saša Zelenović**（Tech Marketing）。

议程：近两周博客与模型相关更新 + **v0.24**；lightning 是 **LLM Compressor**；special topic 是 **llm-d project update and Wide EP for agentic workloads**。

![近两周更新与后续场次一览](slides/02_whats_new_upcoming.webp)

Michael 预告已经排满的后续场次（屏幕）：

| 日期 | 场次 |
| --- | --- |
| **Today** | llm-d project update and wide EP for agentic workloads |
| **July 23** | RL at 1T scale: **prime-rl** performance deep dive（口播：Matish / Prime RL） |
| **Aug 6** | **Mooncake** + vLLM/llm-d deep dive（口播：Greg 等） |
| **Aug 20** | **GuideLLM** v0.7.0：benchmarking reasoning, tool calling, and agentic traces |

报名：https://red.ht/office-hours 。

---

## 2. vLLM 生态速览

![vLLM 生态指标与安装两行命令](slides/03_vllm_ecosystem.webp)

Michael 快速过一遍定位（约 01:22 起）：

- **Apache 2.0**，GitHub 上，托管在 **PyTorch Foundation**（进而属 Linux Foundation）；
- 源自 UC Berkeley **PagedAttention** 论文，约三年成长为大规模项目；
- 屏幕指标：**85K+** GitHub stars、**2,000+** PRs/月、**20M+** 每日部署 GPU hours、**15K+** Slack 成员、**140+** recipes 部署指南、**2,900+** contributors、**200+** 架构、**15+** 硬件平台；
- 安装两行：`uv pip install vllm --torch-backend=auto`；`vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8`；
- 生态不止引擎：含 **LLM Compressor**、**Recipes**、**vLLM Semantic Router**、**compressed-tensors**、**agentic-api**、**vLLM-Omni**、**Speculators**、**llm-d** 等；
- 硬件不止 NVIDIA：AMD、Google TPU、Huawei Ascend 等；参考 **recipes.vllm.ai**。

口播强调：新 SOTA 模型「日更周更」都希望能在 vLLM 上跑起来，并在多种加速器上拿到好性能。

---

## 3. DSpark：推理与 Speculators 训练

![DSpark 支持：vLLM PR 与 Speculators PR](slides/04_dspark_support.webp)

约 03:44 起，Michael 讲 DeepSeek 新投机解码方法 **DSpark**（口播对照 DFlash 等既有方法）：

- DeepSeek 发了论文、训练代码仓 **deepspec**，以及 ablation 模型；
- 工程上做到「清晰可采纳的赢面」；
- **几天内**已合入上游：可拉 **vLLM nightly**（即将发的 **v0.25**）原生跑 DSpark；
- Speculators 侧也落地训练支持：比 deepspec 更高效——deepspec 偏 **离线**训练，要先把大量 hidden states 落到盘上（口播：千万级样本可达 **数十 TB**）；
- 他们的路径：把 **vLLM 当 live server** 产出 hidden states，**Speculators 当 live trainer** 在线消费，形成在线训练循环；
- 仍在做的：基于 **confidence** 的 pruning / truncation，以便在 running batch 里用**动态** speculative token 数；
- 屏幕链接：Inference PR `vllm-project/vllm/pull/46995`；Training PR `vllm-project/speculators/pull/677`。

---

## 4. GLM-5.2 DSpark 规模化训练（Mooncake）

![GLM-5.2 DSpark 与 Mooncake 规模化训练](slides/05_glm52_dspark_mooncake.webp)

Michael「自卖自夸」过去一周的工作（约 05:53）：

- 在前沿模型 **GLM-5.2** 上训 DSpark，模型发在 **RedHatAI** Hugging Face：`huggingface.co/RedHatAI/GLM-5.2-speculator.dspark`；
- 特别适合有明确用例（coding agent / writing agent）时**自己训**一个 task 向 speculator；
- 算力：感谢 **Verda Cloud** 捐赠（口播；ASR 常写成 Verta），在 **GB300** 集群上扩到约 **60+** 张卡；大致一半跑 vLLM 产 hidden states，一半跑 Speculators 训 drafter（口播修正过「⅔ / ⅓」表述）；
- 重点工程：**Speculators 多节点**能力 + **Mooncake** 用 **RDMA** 传 hidden states（比落盘快），从而快速完成大规模训练；
- 后续还会继续合 PR、调优。

---

## 5. Cohere：用 AI 代理维护 vLLM fork

![Cohere 博客：用 AI 代理维护 vLLM fork](slides/06_cohere_fork_agents.webp)

约 07:38：

- Cohere 博客分享他们生产服务所用的 **vLLM 内部 fork** 如何用 **AI agent skills / workflows** 自动化维护，同时跟上 upstream；
- 对生产用户（尤其 custom model）很有参考价值；
- 对 maintainer 也有启发：cherry-pick、测试、大分支 merge conflict 等日常能否更多自动化；
- 链接：`cohere.com/blog/automating-fork-maintenance-with-ai-agents`。

---

## 6. vLLM-Omni：TTS 与 Qwen3-Omni 多阶段服务

![Engineering TTS Inference in vLLM-Omni](slides/07_vllm_omni_tts.webp)

约 08:38，Omni 团队博客（屏幕要点）：

| 模型 | 要点（屏幕） |
| --- | --- |
| **Qwen3-TTS** | 解耦 connector chunking 与 Code2Wav decode window；batch Stage-0 decode preprocessing → H20×2 上音频吞吐 **+61.5%**，P99 延迟约减半 |
| **VoxCPM2** | whole-forward `torch.compile`；CFM/LocDiT decode-tail batching → 音频吞吐 **+172%** |
| **Higgs Audio V3** | 多 codebook decode 状态机迁到 GPU-resident tensors → **+270%** |
| **Fish Speech S2 Pro** | 纯 decode 路径的模型专用 `q_len=1` Triton attention kernel |

博客：`vllm.ai/blog/vllm-omni-tts`。口播强调 profiling：不同 workload 下瓶颈不同，进而影响 replica 扩缩、调度、pipeline / compile / CUDA graph。

![Lessons from Serving Multi-Stage Qwen3-Omni](slides/08_qwen3_omni_lessons.webp)

第二篇聚焦 **thinker / talker / code-to-wav** 多阶段 Omni 模型（约 09:37）：

- 任意模态进、音频出；三段式流水线；
- 工程手段口播提到：**CUDA graphs**、**async chunking**、**async output**、按瓶颈段做 **replica scaling**；
- 对「未来 SOTA 更 multimodal」的服务形态有前瞻意义；
- 博客：`vllm.ai/blog/qwen3-omni-optimization`。

---

## 7. PagedAttention 原始内核退役

![PagedAttention is dead, long live Paged Attention](slides/09_pagedattention_retired.webp)

约 10:45，Michael 用玩笑口吻致敬一次「意外很火」的推文：

- 删除 2023 年 Woosuk 研究时期的**原始** PagedAttention 内核（口播并引用 Woosuk 回复）；
- 思想仍在：现在由 **FlashAttention / FA3 / FA4**、**FlashInfer**、TensorRT-LLM 生成核、**Triton attention** 等后端实现灵活 block、prefix caching 等；
- PR：`github.com/vllm-project/vllm/pull/47361`；
- 口播：退休并不否定遗产——「look how far vLLM has come」。

---

## 8. vLLM v0.24 发布要点

![v0.24 Highlights 双栏清单](slides/10_v024_highlights.webp)

约 11:51，Michael 加快节奏过 **v0.24**（屏幕）：

**总览**：**571** commits、**256** contributors、其中 **77** 新贡献者（约两周窗口，偏多）。

### Models & Engine Core（屏幕 + 口播）

- **MiniMax-M3** day-0（#45381）及后续：BF16/FP8 indexer via MSA、MXFP4、FP8 sparse GQA、MI300X tuning 等；
- **DeepSeek-V4** 持续优化：cluster-cooperative topK（约 **10% TPOT** @ 512K ISL）、prefill chunk packing（约 **+4% E2E**）、FlashInfer sparse-index cache（约 **4% TTFT**）；**SM120** 上单流约 **158 tok/s**（MTP=2，RTX PRO 6000）；
- **Model Runner V2**：量化模型默认开启路径；Qwen + DSv2 MoE 迁移；**DFlash** 投机解码移植并带满 CUDA graph，约 **1.2×** 更好性能（降低 CPU overhead）；
- **Dynamic speculative decoding**（#32374）：draft length 可随 **batch size + acceptance rate** 自适应——高吞吐时把 draft 一直缩到 **0**，低并发仍可 speculate 8/16 tokens；为后续 DSpark 的 confidence 路径铺路；
- **Streaming Parser Engine**（#45413）：reasoning / tool-calling 改为**声明式状态机**（替代简单 Python 循环 + regex），修复 **multi-token delta**（投机解码、diffusion）导致的解析断裂；增加 Qwen3、MiniMax-M2、GLM、Nemotron V3 等 parser；
- **Diffusion LLMs**：**DiffusionGemma** + CPU path + structured-output guardrails；
- **KV-cache watermark**（#44594，opt-in）：在 free KV blocks 留水位，抗长 decode 触发的 preemption；屏幕写：**−82%** preemptions、**+5%** tok/s、ITL p99 **−56%**（以内存压力场景为准）；CLI 口播提到 **de-watermark** 一类参数（**以屏幕 / 文档为准**）；
- **libtorch stable ABI** 迁移完成；
- **不再在内部设置 `CUDA_VISIBLE_DEVICES`**，改用新的 **`device_ids`** 参数——方便 MIG UUID 与外部 DP 负载均衡。

### Hardware, Serving & API（屏幕）

- **NVIDIA**：SM90 CUTLASS FP8 mm odd-M via `swap_ab`（约 2×）；SM90 Triton fused_moe FP8 TP 约 **+25%**（bs 96–512）；cutedsl NVFP4 GEMM；
- **AMD**：torch 2.11；fused AR + RMSNorm + group-FP8；DSv4 split-K flash-decode；
- **WideEP**：DeepEP v2 集成；DBO with NIXL EP；
- **P/D**：NIXL KV **push**（prefill→decode），高 QPS 下 mean TTFT 约 **2.4×**；异构 TP / block-size；Mooncake PP + async lookup；
- **Rust frontend**：API-key auth、CORS、`/tokenize` + `/detokenize`、pause/resume、`thinking_token_budget`、tool parser 的 Python bridge；
- **API**：Chat Completions / Responses 的 strict tool calling；Anthropic `/v1/messages` cache-usage 与 mid-conversation system messages；
- **Quantization**：online FP8 PTPC via `--quantization fp8_per_channel`；GGUF 迁到 plugin；
- **CPU & loading**：Whisper 等 ASR 预处理加速；`fastsafetensors` ParallelLoader；RISC-V W8A8 INT8；
- **安全加固**：STT decompression bomb、spec-decode token-reinjection DoS、structured-output regex timeout、Starlette CVE 等。

口播特别点名：稀疏 MLA / topK 对 **超长输入、ragged batch、agentic** 很关键；**SM120** 让 DeepSeek-V4 / GLM-5.2 类模型能在 Blackwell 消费卡甚至 DGX Spark（能塞下时）上跑。

---

## 9. Lightning：LLM Compressor 项目更新

![LLM Compressor Lightning 标题页](slides/11_compressor_lightning_title.webp)

约 16:52，Brian / Charles 接手。他们同属 Red Hat model-op 团队，也维护 **Speculators**、**compressed-tensors**。

![v0.11 / v0.12 新模型与新特性双栏](slides/12_compressor_models_features.webp)

**总览（口播对齐 Michael 格式）**：**200** commits、**66** contributors、**32** 新贡献者。

### 新模型支持（屏幕列举，强调 day-0→发布延迟缩短）

- **Qwen 3.5 / 3.6**：多种 FP8-dynamic / FP8 / NVFP4（9B、35B-A3B、122B-A10B、397B-A17B、27B 等，均在 RedHatAI 命名空间）；
- **Gemma 4**：31B-it、26B-A4B-it 的 NVFP4 / FP8-dynamic；
- **Kimi K2.6**：NVFP4、FP8-BLOCK；
- **DeepSeek 3.2 & 4**：含 V3.2 NVFP4-FP8-BLOCK、V4-Flash NVFP4-FP8 / BF16；
- **GLM-5.2**：NVFP4-FP8。

许多上游模型以**自带量化格式**发布，因此需要新的转换 / 反量化能力（见后文 Converter）。

### 新特性（Brian → Charles）

- **DDP / Multi-GPU**（下一页展开）；
- **Converter entrypoint**（再下一页）；
- **Transformers v5**（主要在 v0.12）：底层 MoE 处理变化大；内部 `moe_calibration_context` → `moe.linearize`；对外更快加载与新 API；
- **重构**：Observer 更易扩展；Lifecycle 减少 on/offload（更快）；Microscale 更一致；**AWQ** 变成可组合 transform，可与 **GPTQ** 组合以提升精度场景。

![DDP 多卡：AWQ 基准与关键结论](slides/13_ddp_multi_gpu.webp)

Charles 讲 DDP（约 19:33）：

- 既有：GPTQ、Autoround；
- **v0.11** 扩展：AWQ、RTN、Smoothquant、iMatrix、Compression；
- **v0.12**：Model Free PTQ 也进多卡；
- 对大模型上动辄 **8–10 小时**的 AWQ，基本可按 GPU 数**近线性**加速；
- 屏幕关键结论：**4 GPU** 约 **3.2×** 加速；内存最多可降约 **51%**（注：MoE 默认会 offload weights/intermediates）。

![Converter Abstraction 三列加 Coming Soon](slides/14_converter_abstraction.webp)

Brian 讲 Converter（约 20:12）：

理念：在 **checkpoint / safetensors 文件级**操作，不必先加载成 Hugging Face 模型或塞进 vLLM——更快做「朴素」压缩与格式转换。

| 能力 | 做什么 | 例子（屏幕） |
| --- | --- | --- |
| **Model-Free PTQ** | 数据无关的 round-to-nearest 量化原型 | Docs |
| **Convert Checkpoint** | 把 AutoAWQ / FP Quant / Gemma QAT / GSQ/Humming 等转为 **compressed-tensors** | ModelOpt、AutoAWQ… |
| **Dequantize Checkpoint** | 先反量化，再进 oneshot 流程（oneshot 假定输入已是全精度） | DeepSeek V3.2、Kimi K2.6、MiniMax M2.7 |
| **Coming Soon: Model-Free HIGGS** | 按权重预算与精度目标自动选混合精度配置 | Whitepaper |

呼吁：若社区有大量「只改 checkpoint」的用例，请开 issue 或到 LLM Compressor Slack 频道反馈。链接：`github.com/vllm-project/compressed-tensors/issues`；Slack `C08MSER5NJ0`。

---

## 10. 专题交接：llm-d 与分布式推理动机

![今日专题：Robert Shaw 与 llm-d / Wide EP](slides/15_special_topic_llmd.webp)

约 23:40，Rob 开讲。

![Why Distributed Inference：HTTP vs LLM 请求对照](slides/16_why_distributed.webp)

核心对比（屏幕）：

| | 现代 HTTP | LLM 请求 |
| --- | --- | --- |
| 性质 | Fast, uniform, cheap | Slow, non-uniform, really expensive |
| 量级 | 高 **3–4** 个数量级 QPS | 单请求贵 **6–9** 个数量级 |
| 负载均衡 | 普通 Microservice LB 即可 | 需要 **LLM-Aware LB**（按缓存命中、负载、阶段感知路由） |

常见起步模式：Kubernetes **Deployment** 多副本 vLLM + Service **round-robin**。问题是 LLM 请求不像普通 HTTP：

- 可有 **数十万** input tokens，处理达数十秒；
- **强多轮**（agent harness：推理 → tool → 回灌 → 再推理…）；
- 存在可拆开的 **prefill / decode** 两阶段。

**llm-d** 的工作是：意识到自己在服务的是推理请求，而不是泛 HTTP，从而在整集群 vLLM pods 上做**分布式优化**，跑赢「Deployment + Service」朴素模式。

![llm-d 定位、博客与 Adopters](slides/17_llmd_adopters.webp)

- 定位：**Distributed LLM Serving Optimizations on K8s**；
- 用户从企业、云、模型公司到 MaaS；屏幕展示 Tesla、Google Cloud、JetBrains、Cohere、Snapchat、Red Hat、Novita、Snowflake、Reflection、DigitalOcean 等；
- Adopters：`https://github.com/llm-d/llm-d/blob/main/ADOPTERS.md`；
- 旁侧引用 KServe/llm-d/vLLM 与 GKE Inference Gateway（约 **35%** latency 改善）类生产博客。

---

## 11. llm-d 五大能力柱

![llm-d 五项能力要点列表](slides/18_llmd_feature_pillars.webp)

Rob 先列五类（约 26:15），后文逐项展开：

1. **Intelligent Routing**：前缀缓存 + 负载感知；含实验性 **predicted latency** 调度；
2. **Advanced KV-Cache Management**：分层 offload 到 CPU / disk，以及全局 KV 状态索引，扩大多轮「工作集」；
3. **Serving Large Models**：P/D 分离 + **Wide Expert Parallelism**（例：**GLM-5.2**）走高速互联；
4. **Operational Excellence**：多租户流控、基于实时推理信号的 SLO 感知弹性；
5. **Batch Processing**：OpenAI 兼容 Batch API + 异步处理，吃满闲置算力。

---

## 12. 前缀缓存感知路由与 EPP

![llm-d Router：Proxy + EPP + Inference Pool](slides/19_router_architecture.webp)

约 26:37，最重要、往往「性价比最高」的优化：

- 客户端 `POST /v1/chat/completions` → **Proxy（如 Envoy）** + **llm-d EPP（Endpoint Picker）** 组成 **llm-d Router**；
- EPP 可扩展：**scrapers / scorers / filterers**，做 load-、KV-、P/D-aware 路由，并探测 model server 状态；
- 对 agentic：同一长上下文在多轮里反复回来——vLLM 已有稳健 **prefix caching**；EPP 跟踪各 pod 状态，把请求送到**会命中前缀缓存**的 pod；
- 对比：20 副本时若 round-robin，命中概率约 **1/20**；前缀亲和可带来**数量级**差异；
- 不只看亲和：还要处理 **backpressure**（某 pod 被超长请求压满时改道）；
- 进阶：在线训练的 **XGBoost** 预测哪个 pod 延迟最好（部分高级部署在用）。

---

## 13. 分层 KV Cache 与 Offloading

![KV Offloading：Offloading Connector 与 RWX PVC](slides/20_kv_tiering.webp)

约 29:16：

- GPU 上 KV 通常按 **LRU** 管理；长时间不回访就会 miss；
- 云厂商常有 cache TTL（五分钟、一小时等）类产品体验；
- vLLM 有 **Offloading Connector**（IBM Research 等贡献）把 KV 卸到 **CPU**；
- 进一步 **tiering**：CPU → 本地 **NVMe** 或远端 **Ceph / Lustre** 等（图示 RWX PVC）；
- EPP 支持 **tiered prefix-cache affinity**：优先 GPU 命中，其次 CPU，再往下；
- 目的：扩大有效 KV 池、拉长可复用时间，少重算。

---

## 14. Prefill / Decode 分离

![P/D 分离：NIXL 拉 KV 的五步流程](slides/21_pd_disaggregation.webp)

约 31:17：

1. EPP 为 P/D 模式选好 **prefill pod** 与 **decode pod**（仍可复用前缀亲和逻辑）；
2. Proxy 经 **Sidecar** 把请求转到 prefill；
3. Prefill 处理完返回 **KVXferParams**；
4. Decode 侧经 **NIXL**（重点来自 NVIDIA Dynamo；传输可用 **UCX** 走 InfiniBand）**拉取** KV；
5. Decode pod 继续生成。

口播：加速网络在部分云上难配，但 PD 已在很多大型用户落地——让 prefill 不再打断正在进行的 decode，改善 QoS。大模型 / 大 KV 场景还可与 Wide EP 组合。

---

## 15. Wide EP 与 LeaderWorkerSet 概览

![Wide EP：多个 LeaderWorkerSet 上的 EP MoE](slides/22_wide_ep_lws.webp)

约 33:00 概念预告（细节在 GLM 实测节）：

- 单个逻辑 vLLM 实例可跨多个 pod；
- 用 Kubernetes **LeaderWorkerSet（LWS）** 把一组 pod **共调度**进同一 PyTorch process group；
- Attention 可独立跑，Expert 层在同一次 forward 里跨 rank 协作；
- 与 P/D 自然组合；EPP 返回「Pod D, E」这类跨 LWS 目标。

---

## 16. 流控、优先级与异步批处理

![Flow control：premium 优先于 best-effort](slides/23_flow_control.webp)

约 34:07：

- 云厂商常见 **provisioned throughput** 或 premium / standard / fast 档；
- EPP **flow control**：用 **Saturation Detector** 感知过饱和 → 请求在 EPP **排队** → 按优先级派发；
- 例：`x-gateway-inference-fairness-id: tenant-b` + `objective: premium` 优先于 `tenant-a` / `best-effort`；
- 饱和时优先放行高优先级租户（付费 / 生产 vs 内部开发）。

![Async processor：在线与离线共享同一 InferencePool](slides/24_async_batch.webp)

约 35:45：

- **llm-d async-processor**：有状态组件，从消息队列（GCP Pub/Sub、Redis 等）拉延迟不敏感请求；
- 探测 EPP 的 pool 级流控 / 饱和指标，**仅在未饱和时**经 Proxy 下发；
- EPP 把这类请求当低优先级——在线流量优先，批处理仍能推进而不饿死在线；
- 典型：生产在线 + 后台 agent / eval / RL 批任务共享同一 endpoint。

口播还点到 autoscaling、与 Dynamo **model express** 快启动等协作，本场不展开。

---

## 17. Agentic 负载与 AgentX / InferenceX 语境

![Agentic Benchmark Datasets：Claude Code traces](slides/25_agentic_benchmark.webp)

约 37:19，为什么这些优化对 agent 特别关键：

- SemiAnalysis **AgentX**：回放真实 **Claude Code** coding session traces（口播；屏幕写 conversation traces）；
- 特征：**极高多轮**（同一上下文反复送回）、**极长**输入——平均可达约 **100K** tokens，远高于常见 1K/8K 合成基准；
- 屏幕补充：traces 含多轮、subagents、token 计数、**64-token** KV block 的 `hash_ids`（便于测前缀复用）；**不存** prompt/completion 原文；HF 上 `semianalysisai/cc-traces-weka-*`（apache-2.0）；有 **full** 与 **256k** 变体；
- 因此 **prefix affinity** 与 **Wide EP（口播常说 YDP）** 对这类负载尤其关键。

接下来用例：在 **H200** 上用 llm-d 服务 **GLM-5.2**。

---

## 18. 为何需要 Wide EP：TP 与 MLA 的瓶颈

![TP：每层两次 All-Reduce，难跨节点](slides/26_tp_allreduce.webp)

约 38:46：

- 稠密 Llama 风格常用 **Tensor Parallelism（TP）**：单机很好，**跨节点差**；
- 每层 MLP 与 Self-Attention 都是 column-parallel → row-parallel，各跟一次 **All-Reduce（AR）**——每层约 **两次** AR；
- AR 是全互连、带宽饥渴；单机走 NVLink 还行，跨节点走网络就难扩展。

![MLA：单 latent KV 在 TP 下被复制](slides/27_mla_kv_tp.webp)

约 39:39：

- Llama 类 **GQA**：例如 **8** 个 KV head → TP 时可 **每 rank 一个 KV head**，缓存可切分；
- **MLA**（DeepSeek / GLM 一类）：**单个压缩 latent KV 向量**——没有可切分的 head 维；
- 用标准 TP 时，该向量在各 rank **复制**，有效 KV 块数暴跌；
- 屏幕结论：**KV cache size is constrained with standard TP for MLA**。

---

## 19. DP Attention + EP MoE 的解法

![DP Attention + Dispatch/Combine 的 EP MoE](slides/28_dp_attention_ep_moe.webp)

约 40:34（对齐早期 DeepSeek 设计思路）：

- **DP Attention**：每个 rank 上跑一份逻辑 attention / 管理本地 KV——**每个 token 只保留一份** latent KV；
- MoE：**Dispatch**（稀疏 all-to-all）把 token 送到对应 expert 所在 rank，算完再 **Combine**；
- 只传少量数据 → 比 AR 更易跨节点；
- 专家在整个逻辑副本上**只存一份**，其余显存留给 KV——对 **~700B** 级 GLM（口播量级），单机 H200 上权重已吃掉大量 RAM，必须靠 Wide EP 腾出 KV 空间才能塞下 agentic 长上下文。

---

## 20. H200 上的 GLM-5.2 Wide EP 实测

![集群 pods 与 DP-aware：按 POD IP:PORT 打到具体 rank](slides/29_wide_ep_pods_dp_aware.webp)

约 42:18，Rob 展示当时集群（`oc get pods`）：

- **1** 个 decode 副本：**EP=16**，跨 **2** 个 pod / 节点，由 **LWS** 共调度；
- **2** 个 prefill 副本，同样 **EP=16**；
- 硬件口播：节点内 **NVLink**，节点间 **InfiniBand**，跑在 **CoreWeave**；
- 关键：**DP Attention** 下必须把请求路由到**持有对应 KV 的 DP rank**——EPP 的 **DP-aware scheduling**；
- 实现：每个 vLLM pod 起多个 API server（屏幕示例端口 `:8200`…`:8007`），各打到特定 GPU；EPP 配置为按 **POD IP:PORT** 精确命中。

![Prefill：缓存命中率、吞吐与 TTFT](slides/30_prefill_cache_metrics.webp)

约 43:36 看指标：

- 多轮 agentic 下 **prefix cache hit rate** 可达 **90%+**（图上 TOTAL/GPU hit 平台约 0.9；CPU hit 近 0）；
- Prefill 吞吐几乎由 **CACHED GPU** 主导，远高于 recomputed；
- **TTFT** 中位数大致可压在 **3 秒内**（口播）；P90 在负载切换时更高——注意尾部。

---

## 21. 吞吐—交互性权衡与成本对照

![SemiAnalysis：每 GPU 吞吐 vs 每用户交互性](slides/31_throughput_vs_interactivity.webp)

约 44:31，引用 InferenceX 曲线（屏幕：**DeepSeek V4 Pro 1.6T · FP4 · 8K/1K**，2026-07-06）：

- 提高并发 → **每 GPU 吞吐（tok/s/gpu）**升，**每用户交互性（tok/s/user）**降；
- 口播示意：若目标约 **50** tok/s/user，大约可拿到约 **2k** tok/s/gpu；目标降到 **25** tok/s/user，或许到约 **4k**（数量级示意；具体点以曲线为准）。

![Decode：并发 25→200 时 TPSG 升、TPSU 降](slides/32_decode_tpsg_tpsu.webp)

AgentX 实测台阶（并发 **25 / 50 / 100 / 150 / 200**）：

- **Output TPSG**（每 GPU）随并发阶梯上升（约 100 → 近 500 量级，以图为准）；
- **Output TPSU**（每用户）从约 **75** 降到约 **50** 附近。

![OpenRouter Z.ai 约 50 TPSU 与自建成本换算](slides/33_cost_openrouter.webp)

约 46:10 对照 OpenRouter 上 **Z.ai / GLM-5.2**：

- 公开面板约 **~50** output TPSU，output 价约 **$4.40 / M tokens**（屏幕）；
- 他们在 H200 上、约 **50** TPSU 时拿到约 **~400** output **TPSG**；
- 粗算：预留价约 **$3 / hr / GPU** → 约 **$2 / M** output tokens；
- 口播诚实限定：这是接近 **100% 利用率**等假设下的对比，不完全公平；但说明 **llm-d + vLLM** 开源栈在合理预留电价下，可以和市场上共享端点「有得一拼」。

收束三点（约 47:25）：没有前缀感知会反复重算 prompt；没有 P/D 很难按 Wide EP 方式部署；没有 Wide EP 就没有足够 KV 塞下长 agentic——**优化是叠乘的**。

---

## 22. InferenceX 提交与收束

![llm-d+vLLM 已登陆 InferenceX DSV4](slides/34_inferencex.webp)

Michael 提醒 Rob 再翻一页（约 48:30）：

- **llm-d + vLLM** 已出现在 **InferenceX DSV4**；
- PR：`github.com/SemiAnalysisAI/InferenceX/pull/2050`；
- 后续还想用 AgentX 展示前缀感知、Wide EP、以及本 demo 未深挖的 **KV offloading** 等。

![Keep building with us 社区 CTA](slides/35_keep_building.webp)

标准社区号召：审 PR、聊 RFC、good first issue、加入 `slack.vllm.ai`、Red Hat AI newsletter / learning hub。

![Thank you：下期 July 23 prime-rl](slides/36_thank_you_next.webp)

下期：**July 23** — RL at 1T scale: **prime-rl** performance deep dive；报名 `red.ht/office-hours`。

---

## 23. Q&A 全记录

![Q&A 时段讲者同框画面](slides/37_qa_speakers.webp)

约 **49:07** 起（聊天区 + 口头追问）。下面按问题整理。

### Q1. 硬件拓扑：单机 NVLink vs 多机 InfiniBand？

提问者（Bala，口播）确认：单节点 GPU 之间是 **NVLink**；多节点 P/D 用 **InfiniBand**，不是跨节点 NVLink。Rob 表示与讲解一致；提问者说讲演过程中已答到，不再追问。

### Q2. vLLM Production Stack 与 llm-d 如何并存？

提问：两者功能有重叠，该一起用还是二选一？

Rob：

- 个人对 Production Stack 细节不熟，倾向视为**解决相似问题** → 更像 **either/or**，而不是默认叠在一起；
- 但若 Production Stack 支持 **Gateway API Inference Extension**，则可能与 llm-d 能力**相交**：底层概念是 Kubernetes 里类似 Service 的 **InferencePool**（用 label 发现 pods），再经 Inference Extension 把 pool 接到 **EPP**，从而挂到各种 Gateway；
- 若对方支持该扩展，部分 llm-d 功能有机会复用。

### Q3. 是否有「凑齐 N 个 prefill + decode 才启动」的 gang scheduling？

提问：若所需 prefill/decode 数量不齐，是否拒绝启动？

Rob：

- **llm-d 项目本身不包含部署 API**，对「服务器怎么部署」保持**无偏见**；
- 示例里常用 Deployment；也可用 **NVIDIA Grove** 等；
- **LeaderWorkerSet** 适合较同质集群；Grove 等更适合 **GB200 / GB300** 需要拓扑感知的场景；其它调度器也可与 vLLM 组合；
- 更复杂的 P/D 滚动升级（避免选到不同版本的 prefill/decode）上，社区在做 **disaggregated set operator** 一类能力（可内建于 LWS）——给出需求与协作，而不是硬编码一套部署 API。

### 结束语（约 53:31）

Michael 致谢 Rob、Brian、Charles；欢迎贡献与加入 Slack；两周后见 **Prime RL** deep dive。

---

## 24. 工程经验

1. **单机优化 ≠ 集群最优**：Deployment + round-robin 对 agentic / 长上下文会系统性浪费前缀缓存；先上 **前缀感知路由**，往往是最大杠杆。
2. **MLA + 标准 TP 会复制 latent KV**：大 MoE 要跨节点时，优先考虑 **DP Attention + Expert Parallel（Wide EP）**，把显存还给 KV。
3. **P/D、Wide EP、前缀亲和是叠乘关系**：缺一环，长上下文大模型 agent 负载就很难「又快又装得下」。
4. **DP-aware 路由是 Wide EP 的配套刚需**：逻辑上一个实例跨多 GPU 时，必须把后续轮次打到持有 KV 的 **具体 rank（IP:PORT）**。
5. **看 TPSG 也要看 TPSU**：并发抬高总吞吐时，每用户交互性会掉；用公开端点的 ~50 TPSU 作锚，才能谈成本和体验。
6. **流控让在线与批处理共池**：饱和检测 + 优先级队列 + async-processor，可把 eval/RL/后台 agent 塞进同一 InferencePool 而不饿死在线。
7. **Converter / DDP 缩短量化周转**：上游以量化格式发布时，先有稳健的 checkpoint 转换与多卡校准，才能把 day-0 到 RedHatAI 发布的延迟压下去。
8. **投机解码训练尽量别走「全量落盘 hidden states」**：vLLM live server + Speculators + Mooncake RDMA，比数十 TB 离线 dump 更可扩展。

---

## 25. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播 ASR 易错 |
| --- | --- | --- |
| 项目名 | **vLLM**、**llm-d**、**Mooncake**、**DSpark**、**DFlash** | VLM/BLM、LMD、Moon Cake、D Spark、deflash |
| Wide EP | **Wide EP** / Wide Expert Parallelism | YDP、wide expert |
| 版本 | **v0.24**（本场主发布）；DSpark 指向 nightly / **v0.25** | VLM0.24 |
| 提交量 | v0.24：**571** commits / **256** contributors / **77** new；Compressor：**200** / **66** / **32** | 数字偶发含糊，以幻灯片为准 |
| DDP | **3.2×** @ 4 GPU；内存最多约 **−51%** | 「linear」为近似说法 |
| Omni TTS | Qwen3-TTS **+61.5%**；VoxCPM2 **+172%**；Higgs **+270%** | 以屏幕为准 |
| KV watermark | **−82%** preemptions 等 | 参数名口播含糊，以文档为准 |
| GLM 规模 | 口播约 **700B** 参数 / 约 **700GB** 权重量级 | 精确配置以模型卡为准 |
| 集群 | decode **EP16** ×1（2 pods）；prefill **EP16** ×2；H200；CoreWeave；NVLink + IB | 「YDP」= Wide EP |
| 缓存命中 | agentic 多轮 **90%+** | — |
| 性能锚 | ~**50** TPSU；H200 上 ~**400** TPSG；~$**3**/hr/GPU → ~$**2**/M tokens | OpenRouter output **$4.40**/M |
| 算力赞助 | **Verda Cloud**（口播） | ASR：Verta Cloud |
| 人名 / 项目 | Woosuk、Prime RL、GuideLLM、AgentX、InferenceX、LeaderWorkerSet、NIXL、UCX | Wuk/Wick、guide LLM、agent X、Nixl |

**说明**：自动字幕有滑窗重复与专名幻觉；笔记语义以 **官方 37 页幻灯片（去重后嵌入 36 张官方页 + 1 张 Q&A 视频帧）+ 校正后口播** 为准。幻灯片由 Google Slides 导出 PDF 再放大至 **1920×1080**；Q&A 帧来自 **1920×1080** 源视频全幅，**未左右裁切**。

---

## 26. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=LXLKBHRm93U |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1ptF7tsojgPo7HQuR9SOnTV2VSsSZ6jfByZGwItzYz8M/ |
| 报名 Office Hours | https://red.ht/office-hours |
| DSpark Inference PR | https://github.com/vllm-project/vllm/pull/46995 |
| DSpark Speculators PR | https://github.com/vllm-project/speculators/pull/677 |
| GLM-5.2 DSpark 模型 | https://huggingface.co/RedHatAI/GLM-5.2-speculator.dspark |
| Cohere fork 博客 | https://cohere.com/blog/automating-fork-maintenance-with-ai-agents |
| vLLM-Omni TTS 博客 | https://vllm.ai/blog/vllm-omni-tts |
| Qwen3-Omni 优化博客 | https://vllm.ai/blog/qwen3-omni-optimization |
| 退休原始 PA 内核 PR | https://github.com/vllm-project/vllm/pull/47361 |
| llm-d Adopters | https://github.com/llm-d/llm-d/blob/main/ADOPTERS.md |
| InferenceX 提交 | https://github.com/SemiAnalysisAI/InferenceX/pull/2050 |
| compressed-tensors issues | https://github.com/vllm-project/compressed-tensors/issues |
| recipes | https://recipes.vllm.ai |
| Slack | https://slack.vllm.ai |

## 27. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:22 | 开场、嘉宾、后续场次预告 |
| 01:22–03:44 | vLLM 生态速览 |
| 03:44–07:38 | DSpark + GLM-5.2 / Mooncake 训练 |
| 07:38–08:38 | Cohere fork 代理博客 |
| 08:38–10:45 | vLLM-Omni TTS / Qwen3-Omni |
| 10:45–11:51 | 原始 PagedAttention 内核退役 |
| 11:51–16:52 | v0.24 发布要点 |
| 16:52–23:40 | LLM Compressor lightning |
| 23:40–37:19 | llm-d 动机与五大能力 |
| 37:19–48:30 | Agentic + Wide EP 原理与 H200/GLM-5.2 实测 |
| 48:30–49:07 | InferenceX 与收束 |
| 49:07–54:23 | Q&A 与结束语 |
