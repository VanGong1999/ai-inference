# vLLM Office Hours #59｜Advanced Techniques for Model Compression（2026-10-22）完整学习笔记

> **视频**：[vLLM Office Hours #59 - Advanced techniques for model compression - October 22, 2026](https://www.youtube.com/watch?v=2KZQX_X5Ydg)  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约第 **3** 集；官网归档 **#59 · Oct 22, 2026**）  
> **时长**：约 **52 分 42 秒**（`ffprobe` 实测 **3161.92 s**）  
> **主持 / 更新**：Michael Goin（Red Hat AI / **vLLM Core Maintainer**）；开场 **Saša Zelenović**（Red Hat AI Tech Marketing）  
> **专题嘉宾**：Kyle Sayers（**LLM Compressor Core Maintainer**）、Sawyer Bowerman（Red Hat AI Technical Marketing）  
> **官方投影片**：[Google Slides](https://docs.google.com/presentation/d/1pLK_fOzAxUbtLQRnx-wZACFOXy16JEEHPk5Rjh0IeMs)（导出 PDF **64** 页，页面 **960×540** → 笔记截图放大为 **1920×1080** 完整 16:9）  
> **字幕来源**：YouTube **英文自动字幕**（yt-dlp 成功拉取 `en` auto → `subs.en.srt`；TubeAlfred 本回合 **0 credits** 未用）。专名、数字、版本号以**屏幕 / 官方投影片**为准；口播纠偏见文末「数字核对与口播勘误」。  
> **本笔记目标**：读完可跳过原视频——覆盖 Office Hours 新主页与社区更新、**vLLM Metal / watermarking / adaptive verification / Vera Rubin / Kimi K3 mega kernel / DeepInfer 对照**、**v0.31.0 / v0.32.0**、以及 LLM Compressor 的 **sequential pipeline / DDP / observers / NVFP4 配方 / REAP / MoNE** 与全部现场 Q&A。

---

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #59] - Advanced techniques for model compression - October 22, 2026** |
| 视频 | https://www.youtube.com/watch?v=2KZQX_X5Ydg |
| 频道 | **Red Hat** |
| 上传日期 | **2026-11-10**（YouTube `upload_date` **20261110**；场次日期 **2026-10-22**） |
| 官方投影片 | https://docs.google.com/presentation/d/1pLK_fOzAxUbtLQRnx-wZACFOXy16JEEHPk5Rjh0IeMs |
| Office Hours 主页 | https://vllm.ai/office-hours |
| LLM Compressor | https://github.com/vllm-project/llm-compressor |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro（Saša：新主页、Slack、Madrid meetup） |
| 02:21 | vLLM community update（Michael） |
| 17:00 | vLLM **v0.31** and **v0.32** releases |
| 19:32 | Advanced techniques for model compression（Kyle） |
| 28:38 | Observers, quantization recipes, and expert pruning（Sawyer） |
| 44:21 | Q&A |

**字幕说明**：自动字幕把 **vLLM** 常听成 VLM/VLLM、**LLM Compressor** 听成 LM Compressor、**GPTQ** 听成 GBDQ、**0.14 / 0.15** 听成 0.4 / 0.5、**REAP / MoNE** 听成 Reep/RIPE/Monet、**Vera Rubin** 听成 Fair Reuben、**Kimi K3** 听成 K M K 3 / cuDNN 3、**DeepInfer** 与 **DeepInfra** 混用、**Sawyer Bowerman** 听成 Barman、**Humming** 听成 humming kernels。术语与数字 **以投影片与屏幕为准**；不确定处标 **「以屏幕为准」**。

**画面说明**：关键 PPT 取自官方 Google Slides 导出后的完整 **16:9** 帧（未左右裁切）。Q&A 等直播画面取自源视频 **1280×720** 整帧放大到 **1920×1080**（未裁切）。

**范围**：仅本集 **#59**。不含后续 Semantic Router / Speculator 专场正文（片尾预告 Oct 29）。

---

## 目录

1. [开场：新 Office Hours 主页与 Madrid meetup](#1-开场新-office-hours-主页与-madrid-meetup)
2. [vLLM 是什么：生态一览](#2-vllm-是什么生态一览)
3. [治理：Reviewer 角色与首批 Reviewer](#3-治理reviewer-角色与首批-reviewer)
4. [博客与子项目：vLLM Metal](#4-博客与子项目vllm-metal)
5. [Watermarking in vLLM](#5-watermarking-in-vllm)
6. [Adaptive Verification without Confidence Head](#6-adaptive-verification-without-confidence-head)
7. [vLLM on Vera Rubin](#7-vllm-on-vera-rubin)
8. [新模型日零支持与 agentic 开发](#8-新模型日零支持与-agentic-开发)
9. [Hyper-optimizing Kimi K3：mega kernels](#9-hyper-optimizing-kimi-k3mega-kernels)
10. [「What about DeepInfer？」对照](#10-what-about-deepinfer对照)
11. [发布：v0.31.0](#11-发布v0310)
12. [发布：v0.32.0](#12-发布v0320)
13. [专题开场与 LLM Compressor 0.14 / 0.15](#13-专题开场与-llm-compressor-014--015)
14. [Scheme 选择与 Schemes Guide](#14-scheme-选择与-schemes-guide)
15. [为何压缩比 serving 更吃内存](#15-为何压缩比-serving-更吃内存)
16. [Sequential Pipeline](#16-sequential-pipeline)
17. [Data Parallel（DDP）校准与压缩](#17-data-parallelddp校准与压缩)
18. [多数人没打开的性能开关](#18-多数人没打开的性能开关)
19. [Observer：定义、scale 与误差](#19-observer定义scale-与误差)
20. [Observer 管线与代码走读](#20-observer管线与代码走读)
21. [Expanded observers 与实测 perplexity](#21-expanded-observers-与实测-perplexity)
22. [量化配方：NVFP4 × GPTQ / AWQ](#22-量化配方nvfp4--gptq--awq)
23. [专家剪枝 REAP](#23-专家剪枝-reap)
24. [MoNE：用 novice 代替删除](#24-mone用-novice-代替删除)
25. [Open Research Hub、路线图与收尾](#25-open-research-hub路线图与收尾)
26. [Q&A 全记录](#26-qa-全记录)
27. [工程经验](#27-工程经验)
28. [数字核对与口播勘误](#28-数字核对与口播勘误)
29. [本场关键链接速查](#29-本场关键链接速查)
30. [附录：本场时间线](#30-附录本场时间线)

---

## 1. 开场：新 Office Hours 主页与 Madrid meetup

![标题页：四位讲者](slides/01_title.webp)

片头投影片：**vLLM Office Hours #59**，专题 **Advanced Techniques for Model Compression**，日期 **October 22, 2026**。讲者四人：

| 人 | 角色（屏幕） |
| --- | --- |
| **Michael Goin** | Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer** |
| **Saša Zelenović** | Sr. Manager, Tech Marketing, Red Hat AI |
| **Kyle Sayers** | Sr. Machine Learning Engineer, Red Hat AI · **LLM Compressor Core Maintainer** |
| **Sawyer Bowerman** | Technical Marketing Manager, Red Hat AI |

Saša 自称已组织到第 **59** 场 Office Hours，并介绍今日两位模型优化嘉宾。

![新 Office Hours 主页](slides/02_office_hours_home.webp)

**新主页**：https://vllm.ai/office-hours  
过去主要靠 Google Form 报名；现在一站式：报名、往期录像、议程。底部并可点进 **vLLM Slack `#office-hours`** 提题、提问、收录像。口播：Slack 现似需 **referral**；需要的人可邮件联系 Saša（口播 **sasha@redhat…**，完整域名以屏幕 / 社区为准）。

![Madrid meetup 宣传](slides/03_madrid_meetup.webp)

**Meetup**：口播 **11 月 12 日 · Spain / Madrid**，与 **NVIDIA** 合办（Luma：投影片链 `https://luma.com/alld2loa`，**以屏幕为准**）。议题涵盖 vLLM Speculator、model compression，以及 NVIDIA 关于安全把 agents 带进企业环境 / OpenShell 等。

随后交棒 Michael：距上场已约 **三周**，博客与两次发布都很多。

![本场议程总览](slides/04_whats_new_agenda.webp)

议程左侧是项目更新清单（Reviewer、Metal、Watermarking、Adaptive Verification、Vera Rubin、新模型、Kimi K3、v0.31/0.32）；右侧预告后续 Office Hours（Semantic Router、Speculator tips 等）。

---

## 2. vLLM 是什么：生态一览

![vLLM 生态与数字](slides/05_vllm_ecosystem.webp)

Michael 快速定调（屏幕数字，**以投影片为准**）：

- **Apache 2.0**，托管在 **PyTorch Foundation**  
- 易 `pip` / Docker；屏幕：**95K+** stars、**4,000+** PRs/月、**20M+** GPU hours/天、**15K+** Slack 成员、**200+** recipes、**3,700+** contributors（来自 **50+** 大公司）  
- 起手两行（屏幕）：`uv pip install vllm --torch-backend=auto`；`vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8`  
- **不只是推理引擎**：生态含 **LLM Compressor**、**Speculators**、**llm-d**、**vLLM-Omni**、**GuideLLM**、**Humming**、**Semantic Router**、**compressed-tensors**、**Recipes** 等  
- 硬件层：NVIDIA / AMD / Google TPU / AWS Neuron 等 **20+** 平台抽象

口播强调：新 frontier 开源模型常在 **day 0** 进 vLLM；贡献量因 **agentic coding** 近几个月显著上升。

---

## 3. 治理：Reviewer 角色与首批 Reviewer

![Reviewer 角色与首批名单](slides/06_reviewer_role.webp)

背景：过去一年 commits/周曲线近几个月约 **翻倍**；PR 提交量更大。为减轻 **committers**（能在 CI 绿时 merge 到 main）负担，治理新增 **Reviewer**：

- 已在认真审 PR、测试、帮忙推进者，可被提名为 Reviewer  
- Reviewer 可 **approve**、触发 CI 等，提高可见度；**最终仍需 committer 批准** merge  
- 作为通往 committer / maintainer 更清晰的阶梯  

投影片引用 RFC：**Increase vLLM Review Capacity with a Reviewer**（口播 / OCR 关联 **#5825**，**以屏幕为准**），并列出首批 Reviewer 及其关注域（Mistral / speculative decoding、MoE、KV connector、ROCm、kernels、Nemotron 等——完整 handle 以屏幕为准）。Michael 称 Reviewer 已明显改善 merge 时间。

---

## 4. 博客与子项目：vLLM Metal

![vLLM Metal 架构与对比图](slides/07_vllm_metal.webp)

**vLLM Metal**：面向 **Apple Silicon**（MacBook / Mac Mini 等）的后端。

- 复用上游 vLLM 大量组件，但替换 **model runner**  
- **不以 PyTorch 为主路径**，改用 **MLX**（Apple Silicon ML 库），再补 Metal 侧 shim / 自定义路径  
- 博客对比 **llama.cpp**、**oMLX**（RAM cache / SSD offload）：Metal 侧靠 **paged attention、连续批处理** 等拿到更好并发、更低端到端延迟与更快 **TTFT**  
- 屏幕还有跨代 Apple Silicon（M1 Pro → M5 Pro）的并发对比；口播：特别适合在 Mac 上 **serve agents**

---

## 5. Watermarking in vLLM

![Watermarking 吞吐与质量](slides/08_watermarking.webp)

博客：`vllm.ai/blog/watermarking-in-vllm`（屏幕 URL 写法以投影片为准）。

- 功能已实现一段时间；在 **EU** 对企业部署渐成合规要求：API 输出需能检测「由 AI 生成」  
- 做法：在生成 token 序列里 **微妙地调制** 与密钥 / 上下文相关的统计信号；检测器重建 keyed noise → token score → 与未加水印的分布比较得 p-value  
- **质量**：GSM8K / MBPP / IFEval 等柱状对比显示启用后质量大体保持  
- **性能**：decode 吞吐曲线上水印开/关几乎重叠——口播「基本无损失」

这是 **provider 侧 opt-in**；许多生产栈用 vLLM，所以推理框架必须支持。

---

## 6. Adaptive Verification without Confidence Head

![Adaptive verification 公式与收益图](slides/09_adaptive_verification.webp)

博客：`vllm.ai/blog/adaptive-verification-online-estimator`。

背景：**DeepSeek DSpark** 类 drafting 曾训一个 **confidence head**，估计 draft token 被 target 接受的概率，用于 **adaptive verification（AV）**。

本更新要点：

- 可不依赖专用 head，改用 draft 分布本身的 **logit 在线估计**  
- 屏幕公式大意：用 per-position logistic，特征为 draft 最大概率的 log-odds \(\mathrm{logit}(q_{\max})\)，拟合共享斜率 \(w\) 与位置截距 \(\beta_i\)，得到接受率估计 \(p\) 作为 AV 置信度  
- 从而把 AV **推广到任意 draft 方法**（口播：DFlash、Eagle、MTP 等）  
- 多模型柱状图：在不少设定下，**在线 estimator** 甚至可超过训好的 confidence head，尤其 **OOD** 时  

口播致谢 **Jean Carlo** 等社区贡献者（姓名拼写 **以屏幕 / 博客为准**）。

---

## 7. vLLM on Vera Rubin

![Vera Rubin vs GB200 曲线](slides/10_vera_rubin.webp)

博客：`vllm.ai/blog/vera-rubin-preview`；镜像提示：`docker pull vllm/vllm-openai:cu134-nightly`（屏幕）。

- NVIDIA 提前提供 **Vera Rubin** / **NVL72**、**VR200** 等早期访问  
- 相对 **GB200 / Blackwell**：屏幕对照 HBM、NVLink、晶体管、Tensor Core、FP8 PFLOPS 等倍数（**以屏幕为准**）  
- SemiAnalysis Inferenceˣ 上以 **MiniMax M3** 等为例展示代数跃迁；还提到 locality domains、新指令等后续吃硬件的计划  

Michael：若关心下一代 NVIDIA 硬件，强烈建议读这篇图很多的博客。

---

## 8. 新模型日零支持与 agentic 开发

![Muse Spark / Reflection Beam / Recursive Flint](slides/11_new_models.webp)

屏幕欢迎：**Meta Muse Spark Open**、**Reflection Beam**、**Recursive Flint**；博客：

- `vllm.ai/blog/muse-spark-open`  
- `vllm.ai/blog/reflection-beam`  
- `vllm.ai/blog/flint`  

共同主题：用模型自身或其他模型在 **agentic harness** 里不仅 **实现** day-0 支持，还 **递归优化**、生成 fused kernels，把性能推到可部署。Agentic coding 已进入 vLLM 日常，并在极短时间窗内同时完成「能跑」与「跑得快」。

---

## 9. Hyper-optimizing Kimi K3：mega kernels

![Kimi K3 mega kernel 与 RFC](slides/12_kimi_k3_megakernel.webp)

博客：`vllm.ai/blog/kimi-k3-megakernel`；配套 GitHub issue/RFC（OCR：**#59665**，**以屏幕为准**）。

- NVIDIA **Benjamin Sisalet** 等贡献面向 Blackwell 的 **cuDNN / mega kernel** 路线（口播姓名 **以屏幕为准**）  
- 在低 batch（1 / 8 / 16 用户）可把性能抬到约 **翻倍** 量级；屏幕示例：**Kimi K3 AgentX** 优化 decode 可达 **842 tokens/s** 等（**以屏幕为准**）  
- 特化模型定义可达约 **上万行**（口播「成千上万行」），专为某卡 / 某 TP 拓扑；NPU/kernel 时间线显示融合后启动的 kernel 更少，并含 **下一层 weight prefetch** 等  
- **可持续性**：RFC 讨论如何把特化定义 **隔离、自包含**，定义接口，避免每发版就炸通用路径——多数用户应能受益而不必日日踩雷  

---

## 10. 「What about DeepInfer？」对照

![vLLM vs DeepInfer 成本效率曲线](slides/13_deepinfer_compare.webp)

DeepSeek 开源了生产向运行时 **DeepInfer**（视频描述用此名；口播/字幕常说 DeepInfra——**以描述与投影片标题 “Deepinfer” 为准**）。社区问题：「vLLM 是不是完了？」

屏幕结论摘要：

- **Wide-EP + EPLB** 下，vLLM 在 **GB200 DEP32** 等配置上可把 decode 曲线追到与 DeepInfer **约 6% 以内**  
- AgentX 工作负载上还可进一步推 Pareto：高吞吐 / 高每用户速度的不同工作点；屏幕给出约 **$39/gpu/hr** 量级营收估算（按 DeepSeek off-peak 定价，**以屏幕为准**）  
- 低延迟路径上亦可把 per-user TPS 推到很高（屏幕另有 **~800+ TPS/user** 量级表述）  
- 同样工具链不锁死 NVIDIA，也可落到 AMD / TPU 等  

口播：这是对多年构建的验证——既能贴近生产成本效率，也能选择「多花一点换低延迟」。

---

## 11. 发布：v0.31.0

![v0.31.0 Highlights](slides/14_v031_release.webp)

屏幕：**717 commits · 307 contributors · 96 first-timers**。完整说明：`github.com/vllm-project/vllm/releases/tag/v0.31.0`。

六大块（屏幕）：

| 块 | 要点 |
| --- | --- |
| **DeepSeek V4.1 Flash** | FlashMLA mega attention；**NVFP4 KV** · sparse MQA；Mega-Gate · shared Engram tables |
| **Fast Restart** | GPU-resident weight cache；**vllm preload** · DP · MTP drafts；experimental engine snapshots |
| **Model Runner V2** | Draft-model speculative decoding；**LiLiCorr** · async DFlash；DSpark adaptive verification |
| **Large-scale Serving** | MoonEP balanced all-to-all；Prefill context + data parallelism；DeepEPv2 · RL weight transfer |
| **Smarter Scheduling** | Independent active-sequence limits；Adaptive long-prefill chunking；KV-aware waiting queue |
| **HiSparse Hardening** | More reliable MTP verification；Chunked-prefill livelock fixes；Host + GPU prefix-cache fixes |

口播补充：**fast restart / preload** 让 replica scale-out 时不必总从磁盘装权重，可从其它实例的 CPU/GPU 常驻权重装载。全栈：**NVIDIA · AMD ROCm · Intel XPU · CPU**。

---

## 12. 发布：v0.32.0

![v0.32.0 Highlights](slides/15_v032_release.webp)

屏幕：**814 commits · 363 contributors · 121 first-timers**（约两周内约 **10 人/天** 首次合入）。说明：`.../releases/tag/v0.32.0`。

| 块 | 要点 |
| --- | --- |
| **Structured decisions** | 新 **`/v1/systemone`** endpoint；generic HF tool & reasoning parser（口播亦提 decisions API / diffusion 类模型，**以屏幕为准**） |
| **Low-precision KV** | **NVFP4 KV** 扩展到 **SM8x / SM90 / SM12x**（不限 Blackwell）；GLM-5.x **FP8 KV** default on SM100；**ROCm 4-bit ultraquant KV** |
| **Model Runner V2** | GPU n-gram speculator；Elastic EP；PP + context parallelism for MLA；**现为 ROCm 默认** |
| **Faster startup** | Precompiled kernel downloads；autotune preload；shm tensor arena；多 API worker 约 **+43–85% req/s**（屏幕） |
| **New models** | EmbeddingGemma 2 omni-modal；MiniCPM-V 4.7；Nemotron 3.5 ASR；Transformers backend video input |
| **Security hardening** | **3 GHSA** fixes；CORS restricted；signed shm multimodal handles |

口播：尽量少让昂贵 GPU 空转在编译 / 调参上。随后把时间交给 Kyle & Sawyer。

---

## 13. 专题开场与 LLM Compressor 0.14 / 0.15

![专题标题：Kyle 与 Sawyer](slides/16_special_topic.webp)

Kyle：LLM Compressor **core maintainer**；与 Sawyer 一起讲「你自己跑压缩时就能用上的高级技巧」。

![LLM Compressor v0.14.0](slides/17_llmcompressor_014.webp)

**v0.14.0**（屏幕；口播常说成「0.4」——**以屏幕 0.14.0 为准**）：**129 PRs · 36 contributors · 20 first-timers**

- **Faster GPTQ**：新 **Triton** kernel，端到端约 **~15×**；同形状层 batch 后部分 MoE 可达约 **~30×**  
- **Faster MSE observer**：Triton grid search，观察约 **~10×**；与 eager 全评估 **bitwise parity**  
- **Better MoE handling**：`patch_moe_mappings`、`repack_moe`；GPT-OSS linearization、Nemotron 3 Ultra fast load  
- **Mixed bit widths**：任意权重/激活位宽近全覆盖；经 **Humming** kernels 支持 **W[2–7]A[4,8]**（例：口播 **W3A8**）  
- Formats：NVFP4 · MXFP4 · MXFP8 · FP8 · W4A16  

![LLM Compressor v0.15.0](slides/18_llmcompressor_015.webp)

**v0.15.0**（口播「大约一周后的 0.5」——**以屏幕 0.15.0 为准**）：**103 PRs · 45 contributors · 21 first-timers**

- **Faster sequential pipeline**：顺序权重 / 激活 **prefetch**，加快校准  
- **Non-uniform quantization**：用 **HIGGS** 做分析与 recipe 生成  
- **More example recipes**：**MXFP4×FP8-BLOCK** 等开箱配方  
- **Expert pruning**：新 **MoNe / MoNE** 算法；**REAP** 额外工具  

NEW 标签：**HIGGS · MoNe · REAP**。

---

## 14. Scheme 选择与 Schemes Guide

![Schemes Guide 入口](slides/20_schemes_guide.webp)

Kyle：scheme（量化到哪种格式）不是本场唯一重点，但团队持续更新 **LLM Compressor Schemes Guide**：

https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes  

（URL 以文档站为准；投影片 OCR 可能把 `vllm` 认成 `vilm`。）

本场重心转向 **压缩性能** 与 **新算法**。

---

## 15. 为何压缩比 serving 更吃内存

![内存与性能双重压力](slides/22_why_performance.webp)

![Optimal settings 章节页](slides/21_optimal_settings.webp)

**Memory（屏幕）**

- 大模型装不进现有 GPU：例 **Kimi-K3: 1.56T** → 约需 **≥16×H100** 才够 serving 量级  
- 但校准通常要 **全精度权重**：约 **6.24T** → 约 **≥60×H100**——压缩峰值内存往往 **高于** serving  
- **GPTQ / AWQ** 等还要大量辅助状态（约 **~2×** 量级）

**Performance（屏幕）**

- 校准体量：例 **512 × 2048 ≈ 1M tokens**  
- 优化算法：GPTQ / AWQ  
- 压缩搬运：约 **3T params @ BF16 ≈ 6TB** 量级权重流量  
- 校准关心的是 **prefill 吞吐**，没有「最后一个 token 延迟」这种 serving 指标  

结论：若不解决管线与并行，前沿 MoE 的压缩在工程上根本跑不动，更别提 day-0。

---

## 16. Sequential Pipeline

![Sequential pipeline 概念](slides/23_sequential_pipeline.webp)

**Sequential pipeline**（LLM Compressor 已讲过、本场再强调）：

- 不是整模装进 VRAM 再跑  
- 捕获模型执行 **graph**，切成 **subgraph**（通常按 **decoder layer**）  
- **一次只加载一层（或一组层）** 做校准 / 压缩；前一层输出作为下一层输入  
- 自定义 offload：激活等可落到 **CPU 或 disk**  

口播：这使超大模型仍可能在 **数小时甚至更短** 内压完，以匹配 day-0 节奏。

![数据流：activation path 与 weight path](slides/24_sequential_dataflow.webp)

另一视角：对每个 subgraph——可能先 **解压** 再更好地形重量化；token 流过校准；跑 **GPTQ / round-to-nearest / REAP / MoNE** 等；再把权重落盘。步骤间可有异步，但仍守住 VRAM 上限。

---

## 17. Data Parallel（DDP）校准与压缩

![DDP 总览](slides/25_ddp_overview.webp)

**Data parallel**：多 GPU 时，每卡一份（当前层）副本，各吃 **不同校准样本子集**，再聚合统计 / 优化结果。

与 serving 的 DDP 类比，但这里结合 sequential：**每卡只驻留当前层**，而不是整模副本。

![DDP：Round-to-Nearest 与 GPTQ](slides/26_ddp_gptq.webp)

![DDP：AutoRound 与 AWQ](slides/27_ddp_autoround_awq.webp)

屏幕展示各算法在 DDP 下的特殊步骤（Accumulate / All-Reduce / Broadcast / 选最佳 smooth 等）。Kyle：这些都已实现，但 **很多用户没用上**。

---

## 18. 多数人没打开的性能开关

![四条高级性能建议](slides/28_advanced_perf_options.webp)

屏幕四条（将逐步变成 **auto 默认**；注：`* "auto" options will be introduced in v0.16.0`）：

1. **多 GPU**：`torchrun --nproc-per-node ...` + `init_dist()` / `oneshot(...)` / `destroy_process_group()`——有多卡却只跑单卡时强烈建议改  
2. **`sequential_targets_per_subgraph`**：默认常一层；一次卸 **4** 或更多 decoder 层往往更能吃满 GPU  
3. **校准 `batch_size`** 与 **`sequential_offload_device`**（例屏幕 `batch_size=32`、`sequential_offload_device="cuda"` 等，**以屏幕为准**）  
4. **Model-free PTQ**：对 **FP8_BLOCK / MXFP4×FP8** 等可走 `model_free_ptq(...)`，**无需校准数据** 且更快  

随后交接 Sawyer：observers、配方、专家稀疏。

---

## 19. Observer：定义、scale 与误差

![Algorithmic advancements 章节](slides/29_algorithmic_advancements.webp)

Sawyer 议程：**Observers** → **量化 recipes（含 AWQ/GPTQ）** → **expert sparsity（REAP / MoNE）**。

![Observer 与 scale 数值例子](slides/35_observer_scale_example.webp)

**Observer**：从权重或激活收集统计量，以选择把它们映到更低精度时用的 **scale**（及可选 zero-point）。

**Scale**：原值与低精度表示之间的换算因子。屏幕整数量化例子：scale **0.1** 时，`1.23 → round(12) → 1.2`，误差 **0.03**。scale 决定可表示网格与舍入误差。

![三类 observer 家族](slides/36_observer_families.webp)

不同 scale → 不同权重/激活误差 → 可能改变模型输出：

| 家族 | 做法 |
| --- | --- |
| **Min/max** | 用观测到的极值定范围，**不**搜索最低误差区间 |
| **MSE** | 搜索候选范围以降低量化误差 |
| **iMatrix** | 用激活统计加权误差，大激活通道更重要 |

权重统计可复用；激活常跨校准样本观察。部分 scheme 在推理期算动态激活 scale，有的还存 global scale。

---

## 20. Observer 管线与代码走读

![五步管线总览](slides/37_observer_pipeline.webp)

统一五步：**Observe → Group → Choose range → Calculate scale → Save**。

![1 Observe values 代码](slides/39_observe_values_code.webp)

`getattr(module, f"{base_name}_observer")`，再对 `weight` 等调用 observer 收集统计（链接指向 `calibration.py` 对应行，**以仓库为准**）。

![2 Group values：TENSOR / CHANNEL / GROUP / BLOCK](slides/40_group_values.webp)

按 scheme 把共享同一 scale 的元素分到一组：`TENSOR` / `CHANNEL` / `GROUP` / `TENSOR_GROUP` / `BLOCK` 等（屏幕有 2×4 示意与 `group_size` / `block_structure`）。

![3 Min/max 取范围](slides/41_choose_range_minmax.webp)

Min/max：`amin` / `amax` 得到范围，供后续算 scale。

![4 calculate_qparams](slides/42_calculate_scale.webp)

`calculate_qparams(min_vals, max_vals, quantization_args, global_scale=...)`；args 含 **num_bits、integer/float、symmetric** 等。

![5 写回 scale / zero_point](slides/43_save_settings.webp)

`observer.get_qparams()` 后写到 `weight_scale` 等；动态量化时可能跳过把 scale 固化到模块；并处理 offload 参数更新。

---

## 21. Expanded observers 与实测 perplexity

![Expanded Minmax / MSE 优于默认](slides/46_expanded_observers_ppl.webp)

屏幕柱状（**NVFP4 ppl vs BF16**，平均于 **Llama-8B/70B** 与 **Qwen3-8B/14B/32B/MoE-30B**，**lower is better**）：

| 方法 | Δ ppl（屏幕） |
| --- | --- |
| Default MSE | **+0.214** |
| Minmax（当前 NVFP4 默认之一） | **+0.211** |
| **Fouroversix** | **+0.200** |
| **GPTQ**（需校准数据） | **+0.189** |
| **Expanded Minmax** | **+0.159** |
| **Expanded MSE** | **+0.139** |

**Expanded**：在更大搜索范围里找更低误差；**不等于**最终一定采用那个更大范围，只是搜索走得更远。

![标准范围 vs expanded 数值玩具例子](slides/47_expanded_range_example.webp)

玩具例子：scale=1、范围 **-6..6** 时 FP4 舍入总误差 **0.5**；expanded 到 **-9..9**、scale=1.5 时同组权重可 **零舍入误差**（屏幕表格）。直观解释为何 expanded search 能降 ppl。

---

## 22. 量化配方：NVFP4 × GPTQ / AWQ

![Recipes 文档入口](slides/48_recipes_overview.webp)

文档：选择 scheme / recipe 的步骤指南（投影片链到 docs `.../steps/choosing-scheme/`）。

![Qwen3-30B-A3B 恢复率](slides/49_nvfp4_recovery.webp)

在 **Qwen3-30B-A3B** 上，六项推理任务相对 BF16 的 **mean recovery**（屏幕）：

| 配方 | Mean recovery |
| --- | --- |
| **NVFP4-GPTQ-AWQ-ultrachat** | **98.85%** |
| NVFP4-GPTQ-ultrachat | **98.22%** |
| NVFP4-GPTQ | **98.17%** |

压缩约 **4×** 仍可逼近 **99%** 恢复。Sawyer：差值看似边际，但对 **更小的模型** 更关键——工具箱要掏空；对极大模型，0.7% 可能不痛，但对小模型校准与 GPTQ/AWQ/UltraChat 组合很值钱。

---

## 23. 专家剪枝 REAP

![REAP 五步](slides/50_reap_explained.webp)

**REAP**：按校准期 saliency **直接删掉**最少被用到的 expert。

五步（1–4 与 MoNE 同形，第 5 步才分叉）：

1. **Watch each expert**：每 expert 前向 hook，记录被路由到的 token 上输出 L2 等  
2. **Watch the router**：读 `top_k_indices` / `top_k_weights`，把范数与 gate 权重对齐  
3. **Score**：口播/屏幕大意——与「路由到该 expert 的 token 上，gate × 输出幅度」相关的均值（**以屏幕公式为准**）  
4. **Rank and drop**：低分删除  
5. **Cut the structure**：切片 expert 列表与 router；group-limited router 等要保持组内名额  

例：8 expert 层、**25% sparsity** → **6** 个 expert；`num_experts` / `router.weight` 行数同步变 6。若 sparsity 会使得剩余 expert **少于 top_k**，REAP 在 setup **快速失败**。REAP 跑在 **sequential pipeline** 内：一层校准完即剪并释放激活，峰值约一层而非整模。

![模型结构决定 REAP 成败](slides/51_reap_model_makeup.webp)

**gsm8k recovery vs dense**（屏幕）：

| 模型 | 结构 | 25% pruned | 50% pruned |
| --- | --- | --- | --- |
| **Qwen3-30B-A3B** | 128 experts/layer，8 active/token | **98.9%**（43.4 GiB） | **99.8%**（29.9 GiB） |
| **Moonlight-16B-A3B** | 64 experts/layer，6 active/token | **79.8%**（23.2 GiB） | **17.0%**（16.5 GiB） |

同一方法、同一稀疏度，结果可完全相反：剪的是 router **本来就浪费**的容量；小模型 **冗余更少**。

![NVFP4 叠加稀疏](slides/52_reap_nvfp4_sparse.webp)

另页展示部分模型在 **NVFP4** 与 **NVFP4 + 25%/50% sparse** 下基准分与体积变化（柱状细节 **以屏幕为准**）——有的组合可在可接受精度内再抠内存。

![REAP 局限与 10–15% 建议](slides/56_reap_shortcomings.webp)

**短板**：

- 不是万能药；有的模型对稀疏更「刚」（或许训练时未针对 expert 效率）  
- 找安全剪枝上限仍靠 **试错**  
- 若自己试：建议从约 **10–15% sparsity** 起步  

---

## 24. MoNE：用 novice 代替删除

![MoNE 五步](slides/58_mone_explained.webp)

![什么是 novice](slides/59_novice_definition.webp)

**MoNE / MoNe**（屏幕两种大小写；视频描述写 **MoNE**）：**不删除** expert，而把低 saliency 的降为 **novice**：

- Novice = 该 expert 输出的 **保存均值向量**；每个 token 复用同一向量，router 仍可调贡献权重  
- 因此贡献仍可随 gate 变化，但不再做完整 expert 计算  

约束（屏幕）：需 `moe_calibrate_all_experts` 关闭，且常要求 recipe 里 **唯一定制 modifier**，保证均值/方差只在真实路由 token 上统计。

![同一层：REAP 删除 vs MoNE 降级](slides/60_reap_vs_mone_layer.webp)

八 expert、标出两个低 saliency：

- **REAP**：直接移除（屏幕注 REAP **shipped in 0.14.0**）  
- **MoNE**：换成 novice（屏幕注 **PR #2906, in review**——与 0.15 亮点「New MoNe」一并理解，落地版本 **以 release notes 为准**）

![路由行为差异与成本语义](slides/61_router_difference.webp)

同一 token、top-2 原选 E2 与 E6：

- **REAP**：E6 已不存在，流量改打到其它仍存活 expert；**top_k 不变** → 每 token 仍跑同样个数的 **完整** expert → 主要赢在 **内存 / KV 空间 / 并发**，不是「每 token 更便宜」  
- **MoNE**：仍可选中原 E6 槽位，但命中 novice 时变成 **一次向量读** 而非三次 matmul → **内存 + 计算** 双赢；路由与 dense 原决策 bit-for-bit 对齐（屏幕表述）

致谢 **Nebius** 相关实现（屏幕有链接）。

---

## 25. Open Research Hub、路线图与收尾

![Research Hub 与 Q4 Roadmap](slides/62_research_hub_roadmap.webp)

- **Open Research Hub**：把社区用 LLM Compressor / compressed-tensors 做的 ablation 开 PR，可沉淀进文档站（口播比喻「发现结果的小社交板」）  
  https://docs.vllm.ai/projects/llm-compressor/en/latest/research  
- **Q4 Roadmap** 常开 issue（屏幕例 **#3268**）：欢迎方向反馈  
- 口播：刚迎来 **第一位社区 maintainer**，欢迎沿 Reviewer 阶梯往上走  

Michael：压缩进展直接惠及 vLLM 内核实现。

![Keep building 社区页](slides/63_keep_building.webp)

贡献 PR / RFC、`good first issue`、`slack.vllm.ai`、Red Hat AI newsletter / learning hub。

![Thank you；预告 Oct 29](slides/64_thank_you.webp)

预告：**Oct 29 · vLLM Semantic Router Updates**，报名仍走 https://vllm.ai/office-hours 。

---

## 26. Q&A 全记录

![现场问答画面](slides/video_qa_needle.webp)

### 26.1 压缩后「召回 / needle-in-haystack」质量怎么保？

提问者：家用多卡 **T4** 做压缩实验；测试 harness 分 recall 与 quality。给一堆 key-value / 长上下文让模型找回时，时好时坏；最终关心代码库场景不幻觉出库外函数。有没有 LLM Compressor 侧旋钮？

讨论澄清为 **needle-in-haystack / 长上下文稳定性** 类评测。建议：

- 用标准评测对齐：NVIDIA **RULER**、needle-in-haystack、以及 vLLM 侧已作常用 harness 的 **MRCR**（类比 GSM8K）等（名称 **以口播+生态为准**）  
- 对这类能力最该警惕的是 **注意力路径上的量化**，尤其 **KV cache 量化/压缩**（FP8 KV、turbo/ultraquant KV 等）——它直接改写历史上下文表示  
- 实操：先 **关掉 KV cache 量化** 做对照，再谈权重量化配方  

### 26.2 Prefill/Decode 分离（disaggregated PD）何时真有用？

![Disagg PD 讨论画面](slides/video_qa_disagg.webp)

提问者（自称 JPMorgan 模型 serving 团队）：prefill-heavy 与 decode-heavy 负载下，做 **PD disaggregation** 后，常因 **可服务的 replica 变少** + **prefix/KV 传输开销**，端到端并不更好；NVLink 全互连尚可、PCIe 更差。请问何时 disagg 才划算？

Michael 要点：

- 与架构强相关：**MHA** 等每 token KV 很大时，跨机/跨 NVLink 搬 KV 很痛；**GQA / MLA** 等更省 KV 时更友好  
- Disagg 的主收益常在：你 **明确** 有偏 prefill 或偏 decode 的负载，从而 **用不同并行度拆资源**——例：若干 **TP2** prefill 池 + 很宽的 **EP16/EP32** decode 池；prefill 突发时可按 2-GPU 粒度扩缩  
- vLLM 进程本身不一定「天生是 prefill 或 decode」——更多是 **路由器** 如何把请求生命周期指到哪类 pod；可动态改 GPU 分配  
- 目标往往不是「绝对最高吞吐或绝对最低延迟」，而是在 **中等、现实的 SLO / goodput** 区提高 GPU 利用率与总 token；离线纯吞吐场景帮助有限  
- 细节因模型与拓扑而异；欢迎到 **vLLM Slack** 深聊  

![接近结束的直播画面](slides/video_closing.webp)

---

## 27. 工程经验

1. **压缩峰值内存 ≈ 全精度权重 + 算法辅助，常常 > serving**：不要按「能 serve 就能 quant」估卡数；优先 **sequential pipeline**。  
2. **有多卡就开 DDP 校准**：算法侧（RTN/GPTQ/AWQ/AutoRound…）已接好 AllReduce；单卡空转是最常见浪费。  
3. **`sequential_targets_per_subgraph` 与 batch/offload device 是隐藏加速器**：一层卸太细会饿 GPU；v0.16 起更多 **auto**。  
4. **FP8_BLOCK / MXFP4×FP8 等可走 model-free PTQ**：无校准、更快，适合先打通格式。  
5. **Observer 不是细节**：Expanded MSE/Minmax 在 NVFP4 上可明显低于默认 minmax/MSE 的 ppl 惩罚；先扫 observer 再上重算法。  
6. **小模型更需要「掏空工具箱」**：GPTQ+AWQ+优质校准数据（如 UltraChat）对小 MoE 的 1% 恢复更关键。  
7. **REAP 看结构不看百分比**：同样 50% 稀疏，Qwen3-30B-A3B 可近乎无损，Moonlight-16B-A3B 可崩到 ~17%；先试 **10–15%**。  
8. **REAP vs MoNE**：要内存给 KV、接受重路由 → REAP；想保留路由位并省 matmul → MoNE novice。  
9. **长上下文召回问题先关 KV 量化**：再调权重量化，避免把因果搞反。  
10. **Disagg PD 是 SLO/利用率工具，不是万金油**：KV 小、负载偏斜、高速互联、可弹性拆池时更值得。

---

## 28. 数字核对与口播勘误

| 主题 | ASR / 口播易错 | 校正（屏幕 / 描述优先） |
| --- | --- | --- |
| 项目名 | VLM / VLLM | **vLLM** |
| 压缩库 | LM Compressor | **LLM Compressor** |
| 嘉宾 | Sawyer Barman | **Sawyer Bowerman** |
| 主持拼写 | Sasha | 屏幕 **Saša Zelenović**（口播 Sasha） |
| 版本 | 0.4 / 0.5 | 屏幕 **v0.14.0 / v0.15.0** |
| vLLM 版本 | 0.31 / 0.32 | 屏幕 **v0.31.0 / v0.32.0**（717 / 814 commits 等） |
| 算法 | GBDQ | **GPTQ** |
| 专家剪枝 | Reep / RIPE / Monet | **REAP** / **MoNE（MoNe）** |
| 模型 | K M K 3 / cuDNN 3 | **Kimi K3** |
| 硬件 | Fair Reuben | **Vera Rubin** |
| 运行时对比 | DeepInfra（字幕） | 描述/标题倾向 **DeepInfer**；图表对照 DeepSeek 生产栈 |
| 混合精度内核 | humming | 生态项目 / kernels **Humming**（屏幕） |
| 投机 | Deep Spark / Lily Core | **DSpark**；**LiLiCorr**（屏幕） |
| Meta 模型 | Muse Spark | **Muse Spark Open**（屏幕） |
| Kimi 体积 | 「16 GPU serve」 | 屏幕 **1.56T → ≥16 H100**；全精度校准 **6.24T → ≥60 H100** |
| GPTQ 加速 | 15x | 屏幕 **~15×** end-to-end；MoE shape-batch 可达 **~30×** |
| MSE observer | — | 屏幕 **~10×** observation |
| NVFP4 Δppl | — | Expanded MSE **+0.139** 最优（表见 §21） |
| Recovery | 99% | **NVFP4-GPTQ-AWQ-ultrachat = 98.85%**（屏幕） |
| REAP 恢复 | 99.8% / 17% | Qwen3-30B-A3B **50%→99.8%**；Moonlight **50%→17.0%** |
| 建议稀疏 | — | 自试约 **10–15%** |
| MoNE 状态 | — | 屏幕：REAP in **0.14.0**；MoNE **PR #2906 in review**（0.15 亮点已列） |
| 混合位宽 | W 3 A 8 | **W[2–7]A[4,8]** via Humming |
| 投影片 | — | https://docs.google.com/presentation/d/1pLK_fOzAxUbtLQRnx-wZACFOXy16JEEHPk5Rjh0IeMs |

**说明**：自动字幕为滑动窗口，笔记语义以 **官方投影片 OCR + 校正口播 + 视频描述** 为准。Google Slides 导出成功；讲解截图为完整 **1920×1080** 帧。直播摄像头小窗若出现在个别视频抽帧中，属原画面，未做左右裁切。

---

## 29. 本场关键链接速查

- 视频：https://www.youtube.com/watch?v=2KZQX_X5Ydg  
- 播放列表：https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3  
- 投影片：https://docs.google.com/presentation/d/1pLK_fOzAxUbtLQRnx-wZACFOXy16JEEHPk5Rjh0IeMs  
- Office Hours：https://vllm.ai/office-hours  
- Slack：https://slack.vllm.ai （`#office-hours`）  
- Madrid Luma（屏幕）：https://luma.com/alld2loa  
- v0.31.0：https://github.com/vllm-project/vllm/releases/tag/v0.31.0  
- v0.32.0：https://github.com/vllm-project/vllm/releases/tag/v0.32.0  
- LLM Compressor：https://github.com/vllm-project/llm-compressor  
- Compressor 0.14.0 / 0.15.0：仓库 `releases/tag/0.14.0`、`0.15.0`  
- Schemes Guide：https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes  
- Research Hub：https://docs.vllm.ai/projects/llm-compressor/en/latest/research  
- 博客（本场点名）：Metal / watermarking / adaptive-verification-online-estimator / vera-rubin-preview / muse-spark-open / reflection-beam / flint / kimi-k3-megakernel（均在 `vllm.ai/blog/...`）

---

## 30. 附录：本场时间线

| 时间（约） | 内容 |
| --- | --- |
| 0:00–2:21 | Saša：主页、Slack referral、Madrid meetup |
| 2:21–5:50 | vLLM 定位；commits 曲线；Reviewer 角色 |
| 5:50–10:40 | Metal；Watermarking；Adaptive verification |
| 10:40–15:10 | Vera Rubin；新模型；Kimi K3 mega kernel |
| 15:10–17:00 | DeepInfer 对照 |
| 17:00–19:32 | v0.31.0 / v0.32.0 |
| 19:32–28:38 | Kyle：Compressor 发布、内存挑战、sequential、DDP、性能开关 |
| 28:38–44:21 | Sawyer：observers、NVFP4 配方、REAP、MoNE、Research Hub |
| 44:21–52:42 | Q&A：长上下文召回与 KV 量化；disaggregated PD |

---

*笔记整理自 2026-10-22 场次（YouTube 上传 2026-11-10）；实现细节随 vLLM / LLM Compressor / 硬件栈版本持续演进，落地前请核对当前文档与 release notes。*
