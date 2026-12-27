# vLLM Office Hours #58｜Intro to llm-d Semantic Classifier（2026-10-01）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与社区节奏、Michael 的 **vLLM 项目更新**（Tenstorrent / HiSparse / 分层 KV offload / Kimi K3）、**v0.29 / v0.30** 亮点，以及 Christopher Nuland 专题：**llm-d-sc**（轻量 gRPC 语义分类微服务）的动机、训练与精度、刻意不做的事、NASA 域路由 POC、与 **llm-d / Praxis** 的集成、对 **vLLM Semantic Router / Switchyard** 的定位、Rust+Candle 实现与「吞吐会骗人、覆盖率不会」的运营发现，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #58] - Intro to llm-d Semantic Classifier - October 1, 2026** |
| 视频 | https://www.youtube.com/watch?v=icrWIlo4QKc |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 4** 集；用户 1–51 范围中的 **第 4** 集） |
| 时长 | **约 48:32**（本地 `ffprobe` **2911.90 s**） |
| 上传日期 | **2026-10-05**（YouTube `upload_date` **20261005**；议题日期 **October 1, 2026**） |
| 主持 / 更新 | **Saša Zelenović**（Sr. Manager, Tech Marketing, Red Hat AI）；**Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**） |
| 专题嘉宾 | **Christopher Nuland**（Chief AI Architect, Red Hat AI；**llm-d** incubation / **#sig-semantic-classifier**；亦为 **vLLM Semantic Router** steering committee 成员） |
| 官方投影片（Office Hours 总 deck） | [Google Slides](https://docs.google.com/presentation/d/1ZnH1l1tiTTiOBmZ62gqBGn9-SBSBKfN8nhIuB22aYdw)（导出 PDF **13** 页，**16:9**） |
| 专题 demo / 课件 | https://llm-d-sc-demo-user-cnuland.apps.ocp.cloud.rhai-tmm.dev/ （官方 deck 第 11 页链出；本笔记专题图主要取自该站完整 **1920×1080** 画面） |
| 报名 / 日历 | https://red.ht/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 02:09 | vLLM project update |
| 12:29 | vLLM v0.29 and v0.30 releases |
| 16:35 | llm-d Semantic Classifier deep dive |
| 42:50 | Q&A |

**字幕说明**：优先尝试 **yt-dlp** 拉取 YouTube **英文自动字幕**，遇 **HTTP 429**；改用 player JSON 中的 **timedtext `json3` URL** 直拉成功（约 **740 KB**）。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方/demo 投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **llm-d-sc**→LLM DSC、**Praxis**→Practice、**HiSparse**→High Sparse、**Tenstorrent**→TensorRT、**Kimi K3**→Timi/KV cache 3、**Nuland**→Newland、毫秒被听成秒等）。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Office Hours **#58**。不含 Oct 15「Advanced Techniques for Model Compression」专场正文。

**画面说明**：项目更新页取自官方 Google Slides 导出后的 **1920×1080** 完整帧；专题页取自官方 demo 站各 scene 的 **1920×1080** 完整视口截图（未左右裁切）。个别 Meet 开场/讲者同框帧亦为源视频放大后的 **1920×1080** 完整 16:9（源片 **1280×720**）。

---

## 目录

1. [开场：双周节奏与本场议程](#1-开场双周节奏与本场议程)
2. [vLLM 生态速览](#2-vllm-生态速览)
3. [Tenstorrent：vLLM-TT Plugin](#3-tenstorrentvllm-tt-plugin)
4. [HiSparse：稀疏 MLA 与混合 offload](#4-hisparse稀疏-mla-与混合-offload)
5. [分层 KV Cache Offloading](#5-分层-kv-cache-offloading)
6. [Kimi K3：一个月内约 2.8×](#6-kimi-k3一个月内约-28)
7. [v0.29.0 Highlights](#7-v0290-highlights)
8. [v0.30.0 Highlights](#8-v0300-highlights)
9. [专题交接：Christopher 与 llm-d-sc 缘起](#9-专题交接christopher-与-llm-d-sc-缘起)
10. [KV-cache 路由 vs 语义路由](#10-kv-cache-路由-vs-语义路由)
11. [llm-d-sc 是什么：One Job Done Well](#11-llm-d-sc-是什么one-job-done-well)
12. [训练：23M 参数、真实流量 + SDG](#12-训练23m-参数真实流量--sdg)
13. [精度：对着已知天花板读 0.896](#13-精度对着已知天花板读-0896)
14. [刻意不做的事与 fallback](#14-刻意不做的事与-fallback)
15. [路线图：按域路由（NASA POC）](#15-路线图按域路由nasa-poc)
16. [集成 llm-d Inference Gateway](#16-集成-llm-d-inference-gateway)
17. [Praxis：AI-native 代理与跨边界](#17-praxisai-native-代理与跨边界)
18. [对照：vLLM Semantic Router 与 Switchyard](#18-对照vllm-semantic-router-与-switchyard)
19. [实现：Rust、Candle、时间花在哪](#19-实现rustcandle时间花在哪)
20. [规模：为每分钟百万级请求设计](#20-规模为每分钟百万级请求设计)
21. [三网关同分类器基准与「覆盖率」](#21-三网关同分类器基准与覆盖率)
22. [收束、社区与 CTA](#22-收束社区与-cta)
23. [Q&A 全记录](#23-qa-全记录)
24. [工程经验](#24-工程经验)
25. [数字核对与口播勘误](#25-数字核对与口播勘误)
26. [本场关键链接速查](#26-本场关键链接速查)

---

## 1. 开场：双周节奏与本场议程

![Meet waiting room](slides/00_meet_waiting.webp)

片头是 Google Meet 等候室（口播前几秒）。随后进入 Office Hours 品牌页。

![Office Hours 58 标题页](slides/01_title_office_hours.webp)

投影片标题：**vLLM Office Hours #58** · Special topic：**Intro to llm-d Semantic Classifier** · 日期 **October 1, 2026**。三位头像：

- **Michael Goin** — Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**
- **Saša Zelenović** — Sr. Manager, Tech Marketing, Red Hat AI
- **Christopher Nuland** — Chief AI Architect, Red Hat AI

Saša 口播要点：

- 他与 Michael 已合办约 **两年半**；通常 **每两周、约一小时**。上一次休息了，所以实际隔了约 **一个月**。
- 流程固定：前约 **10 分钟**过最近 release 与社区动态 → 再进 **special topic**。
- 今天专题是 **llm-d** 里的 **Semantic Classifier**（口播常说 LLMD / LLM DSC，**以屏幕 llm-d / llm-d-sc 为准**），嘉宾 Christopher。
- 鼓励举手、**聊天框提问**；全程录像上 YouTube。口播玩笑：一共约 **56** 场录像（有一场忘录）。上月 **vLLM Omni** 那场在 YouTube 开始有热度，已分章节可跳到 demo。
- 预告下一场（议程页写 **Oct 15**）：**Advanced Techniques for Model Compression**（量化、speculation / speculators 等组合）。

![What's new 议程页](slides/02_whats_new_agenda.webp)

议程页两栏：

**vLLM project update**

- vLLM on **Tenstorrent** Hardware  
- **HiSparse**  
- **Tiered KV Cache Offloading**  
- **Kimi K3** Optimizations in vLLM  
- **vLLM v0.29 / 0.30** releases  

**Upcoming office hours**

- **Today**：Intro to llm-d Semantic Classifier  
- **Oct 15**：Advanced Techniques for Model Compression  
- **Oct 29**：Ideas?  

底部有 Register / View previous recordings。Michael 接过话筒，开始项目更新。

---

## 2. vLLM 生态速览

![vLLM ecosystem metrics](slides/03_vllm_ecosystem.webp)

Michael 快速自我介绍 vLLM（开源、Apache 2.0、PyTorch Foundation 托管的高吞吐推理引擎）并带读一页「生态」：

**屏幕关键数字（以投影片为准）**

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **93K+** |
| PRs / 月 | **2,500+** |
| 每日部署 GPU 小时 | **20M+** |
| Slack 成员 | **15K+**（slack.vllm.ai） |
| deploy guides | **190+**（recipes.vllm.ai） |

Getting started（屏幕代码块）：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8
```

口播补充：

- 与模型厂商提前合作，追求 **day-zero** 支持与性能。
- 仅 **vLLM 主仓** 已有 **3,500+** 合并贡献者（不含生态子项目）。
- 硬件：最新 NVIDIA（口播提到正紧跟 **Vera Rubin** 支持，可能很快有公告）、AMD、Intel、Google TPU、AWS Neuron 等。
- 生态项目名单（屏幕）含：**llm-d**、vLLM-Omni、GuideLLM、Humming、LLM Compressor、SPECULATORS、Recipes、**vLLM Semantic Router**、compressed-tensors、agentic-api 等——为 Christopher 的专题埋伏笔。

---

## 3. Tenstorrent：vLLM-TT Plugin

![Tenstorrent lane-DP vs multi-process](slides/04_tenstorrent_plugin.webp)

博文：**vllm.ai/blog/vllm-tt-plugin**。

Michael 强调 Tenstorrent 不是「再堆一批独立 GPU」，而是 **mesh 上互联的算力/内存**。口播纠偏：字幕偶发「TensorRT」——**以屏幕 Tenstorrent / vLLM-TT Plugin 为准**。

### 左栏：DP 设计演进

**试过但放弃：multi-process DP**

- 多个 engine process，但 **只有 proc 0 能碰 mesh**；每一步都要 **gather → 提交 → scatter**。
- 协调改动深入 vLLM core，代价高。

**最终交付：single-process lane-DP**

- **一个** engine process 拥有整个 mesh。
- **TTLaneCoordinator** 每步选共享 mode；多个 **Lane** 各自队列 / KV / local block IDs。
- 经 **TTWorker** 提交到同一 Galaxy mesh。
- **没有进程级 collectives**——submit / readout / split 都是本地调用。

### 右栏：跨芯片并行语义

- **GPU-shaped stack**：Host 每层发 collectives；TP/PP rank 是运行时选择。
- **Tenstorrent mesh**：Host **每步提交/读回一次**；**一份已编译+trace 的 mesh program** 跑在例如 **32 Wormhole chips** 上；fabric 移动数据是程序的一部分，而不是 host 反复发集合通信。**mesh shape 即并行度**。

口播态度：这正是他们希望看到的——吃透 vLLM 的接口与并行抽象，再映射到 **非标准、非 GPU** 加速器；插件已开源（**vllm-tt-plugin**）。

---

## 4. HiSparse：稀疏 MLA 与混合 offload

![HiSparse hybrid offloading](slides/05_hisparse_glm53.webp)

博文：**vllm.ai/blog/glm53-part1-hybrid-sparse-offloading**。口播点名 Red Hat 侧 **Map Nani、Lucas** 等贡献者；字幕「High Sparse」→ **HiSparse**。

### 问题设定

面向 **DeepSeek 3.2**、**GLM 5.3** 一类 **sparse MLA**：每个 token 的 attention **最多只看约 2,000** 个历史 token（口播数字；细节以博文/屏幕为准）。于是 decode 的 attention 成本近似 **有界**，而把整段例如 **100K** 上下文的 KV 全留在 GPU 上会很浪费——大量「冷」前缀占着 HBM，挤掉别的活跃请求。

### 一池三态（屏幕左图）

同一 block pool 上三种 residency：

1. **Full residency**：无压力，KV 都在 GPU；前缀页可主动在 host 物化。  
2. **Mixed residency**：有压力时，冷前缀 **原地释放**（拷贝已提前打好），尾部仍 resident。  
3. **No residency**：新请求复用已 offload 的前缀——**不做 bulk restore**，按需把行流式拉回。

图注强调：**one slab, constant stride**——hot page 仍是同池普通 block，resolver 吐物理 row ID，attention gather 仍是单一 stride。

### 右图基准（屏幕）

**GLM-5.3 · OpenHands · TP8 · 8× H200**

- 上图：吞吐 vs 交互性（tokens/s/user）；**HiSparse + offloading** 曲线在低交互性时峰值吞吐明显高于纯 offloading。  
- 下图：mean requests running vs configured concurrency；带 **MTP** 的配置随并发继续爬升。

口播金句：随着前沿架构更多用 **稀疏 / hybrid attention**，这类技术会越来越「默认该开」。

---

## 5. 分层 KV Cache Offloading

![Tiered KV offloading](slides/06_tiered_kv_offloading.webp)

博文：**vllm.ai/blog/tiered-kv-offloading**。

与上一节「活跃请求的冷行挪 CPU」不同：这里讲的是 **会话级、长时间** 的前缀缓存——agent / Cloud Code 类场景，人离开一小时甚至过夜，回来仍想 **prefix cache hit**，而不重做 **100K / 1M** prefill。

### 三级存储（屏幕）

1. **Accelerator (HBM)**：推理时算出的 KV；经 **fast PCIe DMA** 下沉。  
2. **Host Primary Tier (CPU DRAM)**：LRU / ARC；跨 accelerator 共享；canonical layout。  
3. **Secondary tiers**：Filesystem / **S3-compatible Object Store（via NIXL）** / **P2P RDMA**。

流向：

- Offload：accelerator → host → secondary（级联）  
- Reload：secondary → host → accelerator（**first hit wins**）

### 右图（屏幕解读）

横轴 conversation pool size **32→512**，纵轴 Requests/s：

- **GPU only, no cache**：约 **3** req/s 横盘。  
- **GPU prefix cache**：小池很高（约 **12.5**），池一大就塌回基线。  
- **GPU + CPU**：能撑到更大池，但仍会掉。  
- **GPU + CPU + NVMe**：大池时仍维持更高吞吐（约 **7** req/s 一带）。

结论：分层能让「很久没动但仍想命中」的会话池继续扩大，而不把 HBM/DRAM 钉死。

---

## 6. Kimi K3：一个月内约 2.8×

![Kimi K3 performance](slides/07_kimi_k3_opts.webp)

博文：**vllm.ai/blog/kimi-k3-performance-optimization**。口播称社区多人协作，Red Hat 侧 **Wentao** 牵头整理；字幕把型号听成「Timi / KV cache 3」——**以屏幕 Kimi K3 为准**。硬件口播一度说 B300，投影片写 **NVIDIA B200 · TP8 · 8K in / 1K out**——**以屏幕为准**。

### 左栏：v0.27.1 → Sep 13 main

| 并发 C | Latency（秒，越低越好） | Throughput（tok/s） |
| --- | --- | --- |
| 1 | 12.37 → **5.30**（**-57%**） | 83 → **183**（**2.2×**） |
| 4 | 23.67 → **10.50**（**-56%**） | 167 → **417**（**2.5×**） |
| 16 | 55.90 → **22.17**（**-60%**） | 258 → **725**（**2.8×**） |

标题句：**2.8x faster in one month**。

### 右栏：两类优化示意

1. **Internal KDA prefix checkpoints**  
   - Before：两趟 model forward（例如 7680 + 320）。  
   - After：**一趟** 8000，中途导出 checkpoint state。  

2. **Zero-copy mixed KDA batches**  
   - Before：每层多次 gather/scatter（`index_select` / `index_copy`）。  
   - After：连续 token 组上 **zero-copy view**，原地写回。

口播强调：day-zero 只是起点，之后几周仍会持续抠 **10%+10%+20%** 叠成端到端大数。

---

## 7. v0.29.0 Highlights

![v0.29 highlights](slides/08_v029_highlights.webp)

屏幕统计：**594 commits · 277 contributors · 91 first-timers**（约两周窗口）。

六张卡片（屏幕）：

1. **Model Runner V2** — **Now the default runner for every model**（从白名单心态翻成黑名单；口播希望未来几个月 deprecate 旧 runner）。  
2. **New models** — Hy4-preview、Qwen3.8-Flash-Next、GraniteSWA、NemotronH Omni 等（ASR 易糊，**以屏幕拼写为准**）。  
3. **Kimi-K3** — 又一轮优化；**6.6~7.6×** on Mamba metadata prep。  
4. **DeepSeek-V4** — Shared experts fused into **MegaMoE**。  
5. **RL weight sync** — `sharded_rdt` P2P：各 worker 拉自己的 slice。  
6. **Mamba prefix caching** — Internal prefill checkpoints；**9~25%** better TTFT。

Footer：**FULL STACK** NVIDIA · AMD ROCm · Intel XPU · CPU。  
Release notes：`github.com/vllm-project/vllm/releases/tag/v0.29.0`

---

## 8. v0.30.0 Highlights

![v0.30 highlights](slides/09_v030_highlights.webp)

屏幕统计：**762 commits · 315 contributors · 104 first-timers**——Michael 说这是近几场里偏大的一次，但仍是两周节奏。正在做 **0.31**，下次 Office Hours 再讲。

六张卡片（屏幕）：

1. **Hybrid-attention hot paths** — Kimi K3（KDA, AttnRes, MLA）、DeepSeek V4.1（MXFP8 KV, Engram）、Qwen3.8（QSA, PLE, sparse GQA）等。  
2. **HiSparse** — NVIDIA sparse-MLA：host tier top-k misses → GPU hot buffer。  
3. **Model Runner V2** — PP speculative decoding；**EAGLE3 / DFlash / DSpark**；**acceptance-estimated adaptive verification**（口播：不必再依赖 confidence head，可从 **logprobs** 估计；且推广到 **所有 draft-model speculator**，不只某一家）。  
4. **Watermarking** — Dual-key **Gumbel-max** generation + detection for spec decode；与 Mistral、Inflection 等合作的开放标准方向；对 **EU** 部署场景很重要。Saša 插话：这很可能是未来某期专题。  
5. **New models** — GLM-5.3-Flash、K2-Horizon、Cohere Compass、Bailing V3 VL 等。  
6. **Fast Start** — GPU-resident weight cache、FP4、multi-node TP；口播强调 **scale-out**：已有 replica 时，新节点可经更快路径从现有实例拉已准备好的权重，而不是每次从慢存储冷启动。

Release notes：`github.com/vllm-project/vllm/releases/tag/v0.30.0`

随后 Saša 请 Christopher 自我介绍并进入专题。

---

## 9. 专题交接：Christopher 与 llm-d-sc 缘起

![Special topic title](slides/10_special_topic_intro.webp)

![Demo link slide](slides/11_demo_link.webp)

官方总 deck 在专题前给了一页链接：**See llm-d semantic classifier slides and demo here** →  
`https://llm-d-sc-demo-user-cnuland.apps.ocp.cloud.rhai-tmm.dev/`  
（本笔记后文专题截图即该站完整 16:9 画面。）

![Christopher live sharing demo title](slides/19_christopher_live_title.webp)

![llm-d-sc title scene](slides/20_sc_title.webp)

Christopher 自我介绍（口播）：

- Red Hat **Chief AI Architect**；约 **15 年** AI / HPC 相邻背景。  
- 曾在产品工程与技术市场侧，和 Saša 等一起做 vLLM / llm-d 相关 meetup、demo。  
- 过去约一年深度参与 **vLLM Semantic Router** 社区，现为 **steering committee** 成员。  
- 过去约 **5 个月** 推进本项目；口播提到行业里 **decision / classification** 模型变热（举例 **Jev** 等，拼写以社区为准）。  
- **llm-d-sc** 处于 **llm-d incubation**：实验性，欢迎贡献者一起定方向。

**为何拆成独立服务？**

- **vLLM Semantic Router** 是相对 **all-in-one** 的内容感知路由栈（网络、分类器、运行时捆在一起）。  
- 他们需要一个 **更轻、只做分类、可被现有路由器调用** 的东西——能挂进 **llm-d**，也能挂进不一定依赖同一套 Envoy 故事的 **Praxis** 等。  
- 关键词：**built for speed**（路由路径上多出来的延迟要极小）。

标题页自我定义（屏幕）：

> A small, focused, open source microservice that tells your routing layer **what each request needs**（complexity / sensitivity / cost / domain），so the rest of your infrastructure can decide what to do about it.

四档复杂度徽章：**SIMPLE / MEDIUM / COMPLEX / REASONING**。

---

## 10. KV-cache 路由 vs 语义路由

![KV-cache aware routing](slides/21_sc_cache_routing.webp)

先回顾大家已经熟悉的 **llm-d KV-cache-aware routing**：

- 多个 Client 带 **同一 system prompt** → Cache-Aware Router 查 index、给 pod 打分 → KV-Cache Indexer 按 prefix match 打分 → 送到已有前缀的 **vLLM Pod**。  
- 屏幕示意数字：冷请求约 **850 ms**；命中约 **52 ms**；总 TTFT 降约 **63%**；cache-hit 加速约 **16×**（**以屏幕为准**）。

口播：这解决的是 **WHERE the data lives**（哪颗 GPU 上前缀是热的），**不是**请求内容本身需要多强的模型。

![Pivot to complexity routing](slides/22_sc_pivot_complexity.webp)

**The Pivot**：同样的视觉语法，信号完全不同——按 **WHAT the request needs** 路由。

示例（屏幕）：

| Client | 标签 | 请求 |
| --- | --- | --- |
| A | SIMPLE | What's the capital of France? |
| B | MEDIUM | Summarize this support thread. |
| C | REASONING | Prove this theorem step by step. |

流程：**llm-d-sc** 分类出 label → **AI Gateway (Praxis)** 按 label 选 tier → **Small-Model Tier** vs **Large-Model Tier**。

页脚金句（屏幕）：

> **llm-d-sc** decides which **model tier** a request belongs to.  
> **KV-cache routing** then decides which **pod inside that tier** already has the cache warm.  
> A real deployment **runs both at once**.

口播补充：简单事实题不必打到前沿/最贵模型；还可按 **sensitivity**（PII、公司敏感信息）决定是否跨信任边界。OpenRouter 等让「按内容选模型」更流行；Semantic Router 社区已近一年；现在出现更多行业方案。

---

## 11. llm-d-sc 是什么：One Job Done Well

![One job done well](slides/23_sc_one_job.webp)

定位三连（屏幕大字 + 页脚）：

- **Dedicated gRPC classification microservice**  
- **Not a proxy. Not a gateway.**  
- Prompt 进 → verdict 出；是 **给别的系统调用的小模型服务**，开源、可嵌入现有基础设施，**不试图取代**现有网关。

返回内容（屏幕三块）：

1. **Complexity Label** — **SIMPLE / MEDIUM / COMPLEX / REASONING** 四选一  
2. **Confidence Score** — 数值置信度，调用方可设阈值  
3. **Provenance** — classifier ID、model revision、taxonomy revision，便于审计  

口播：还会谈到 sensitivity、domain 等；这类模型通常是 **百万级参数**，不是十亿级。即便新的 decision 模型（口播对比 diffusion Gemma 一类约 **7–9B**）已经很快，路由场景仍想压到大约 **20 ms** 量级——这是 llm-d-sc 的设计中心。

---

## 12. 训练：23M 参数、真实流量 + SDG

![Training 23M](slides/24_sc_training_23m.webp)

屏幕标题：**23M Parameters, Trained on Real Traffic + SDG**

- Base：**sentence-transformers/all-MiniLM-L6-v2** — **6 layers, 23M params, CPU-resident**  
- 设计哲学：**smallest thing that holds the boundary**（模型体积直接换每副本吞吐）

数据切片（屏幕；数字以屏幕为准）：

| 切片 | 规模（屏幕） |
| --- | --- |
| complexity-distill | 30,000 |
| complexity-real | 15,600 |
| complexity-active | 7,326 |
| complexity-v2 | 5,566 |
| real-contested | 2,358 |
| active-contested | 1,660 |
| synthetic / SDG | **35,566** |
| jury-labelled real | **26,944** |
| **total** | **56,259** rows |

要点（屏幕 + 口播）：

- **真实流量**定语域与 class prior；**SDG** 补齐野生流量里稀有的档（屏幕：训练 prior 严重偏斜，例如 MEDIUM **34,763** vs COMPLEX **3,865** / REASONING **3,779**）。  
- 真实行来自 **WildChat-1M**；三个模型按 rubric **独立**打标，**互不看见对方标签**；只保留 **全票一致**；约 **26–30%** 争议集 **单独发布** 而不是丢掉。  
- 运行时两条路径：有 **sequence-classification head**（complexity-v2 自带）则用 head；否则 **nearest-anchor cosine**。held-out 按 **content hash** 排除，不是按文件名。  
- Red Hat AI Innovation / **Embedding SFT**（training_hub）：对比学习重塑嵌入空间；默认 **BatchAllTripletLoss**，并要求 **GROUP_BY_LABEL** batch sampling；核心发现：**hard negatives 比堆数据量更重要**——尤其类间词汇重叠时。

口播：训练细节有专门研究团队；他更熟 runtime/集成。向 **vLLM Semantic Router** 的 **Vella** 系列模型喊话——计划两周内对比评测（口播拼写不一，**以各社区发布名为准**）。

---

## 13. 精度：对着已知天花板读 0.896

![Accuracy table](slides/25_sc_accuracy.webp)

标题：**Small, Purpose-Built, Accurate** · 「measured against a known ceiling」

| Evaluation set | n | Accuracy | 95% CI | Macro F1 |
| --- | --- | --- | --- | --- |
| Real traffic, refined gold（高成本再裁决） | 376 | **0.8963** | 0.861–0.923 | 0.8411 |
| Real traffic · WildChat 全票陪审 | 418 | **0.8923** | 0.859–0.919 | 0.8605 |
| Legacy hand-authored held-out | 80 | 0.8875 | 0.800–0.940 | 0.8863 |

附注（屏幕）：hand-authored 相对 real traffic **−0.005**；CPU 单请求 **p50 2.98 ms / p99 3.4 ms**。

侧栏诚实指标（屏幕）：

- 约 **4.9%** 的 gold 标签本身是错的  
- 完美分类器在此评测上大约只能到 **~0.95**（不是 1.0）  
- 三模型陪审对真实 prompt 的一致率约 **70–74%**

方法论：对「模型做错」与「模型做对」**两层**做盲法成对裁决，避免只审错例把分数虚抬；还发现约 **3.3%**「做对」样本其实是模型跟了一个坏标签——故测得的 accuracy **略有高估**。

口播：接近 **90%** 对路由分类器已经很高；上线后结合置信度阈值，他们观察到很多配置下「真正伤人的错误率」可到 **远低于 1%** 的量级（部署相关，**非**把 0.896 说成五九）。

---

## 14. 刻意不做的事与 fallback

![What semantic routing is not](slides/26_sc_what_not.webp)

诚实边界（屏幕四卡）：

| | |
| --- | --- |
| **× Not a Guardrail Replacement** | PII / jailbreak / content-safety egress 该在哪仍在哪；语义路由不取消它们 |
| **× Not a Five-Nines Service** | 工作是 **很快把流量送到对的地方**，不是永不出错。0.896 vs 0.95 天花板很好，但不是保证 |
| **✓ Fallback Is Required, Not a Failure** | 不完美 ⇒ 每个部署都要有「路由判错时」的路径——这是设计要求 |
| **✓ Worst Case Is Cost, Not Breakage** | 典型 fallback：本可用小模型的请求打到更大模型 → **多花钱**，不是系统坏了 |

口播补充：

- 在 guardrail 边界，语义路由的价值是 **减流量**：让昂贵 egress 检查只处理必要的一部分。  
- 当置信度掉到阈值以下（政府密级等极端场景甚至阈值极低），可旁路到 **更大 LLM 再审一次**——他称之为 edge case 处理。

---

## 15. 路线图：按域路由（NASA POC）

![Domain routing NASA-style](slides/27_sc_domain_routing.webp)

屏幕标签：**On the roadmap · domain routing · Planned**

同一套「分类 → 网关 → 多后端」图，但标签变成域：

- Client A **TELEMETRY**：「Flag anomalous sensor drift this orbit.」→ 小模型 + RAG  
- Client B **PAYLOAD OPS**：「Schedule the next imaging capture window.」→ 小模型 + RAG  
- Client C **OFF-DOMAIN + REASONING**：「Correlate propulsion and payload logs…」→ **Fallback 大通用模型**

还有 **Propulsion** 等专科后端。原则与复杂度路由相同：**错了也有答案，代价是更大模型**。

口播背景（本项目起源故事）：

- 正在与 **NASA** 做 POC：发射 / ISS 等场景下，希望流量按 **telemetry / propulsion / payload…** 等数据域走专科模型。  
- 他们当时不方便直接上 **vLLM Semantic Router**（Envoy / 网络栈约束），但又想要「llm-d + 语义分类」体验——于是把 **分类服务拆出来**，可回挂 llm-d 或其他非 Envoy-only 代理。  
- Domain routing / anchors（Semantic Router 里也有类似能力）在 llm-d-sc 仍在推进；需要挂在 **llm-d 或 Praxis** 这类智能路由器上真正选后端。

---

## 16. 集成 llm-d Inference Gateway

![Inside llm-d gateway](slides/28_sc_llmd_gateway.webp)

主题词再次出现：**latency**。

集群内路径（屏幕）：

**Envoy ext_proc → IPP · Scorer plugin → Picker（max-score / model-selector）→ Header Rewrite（Envoy 改写到目标 tier）**  
其间上下箭头：**classifier call** ↔ **llm-d-sc**（返回 label + confidence）。**llm-d-sc 自身不被改**。

屏幕数字：

| 指标 | 值 |
| --- | --- |
| Overhead, cache-miss | **24.5 ms** |
| Overhead, cache-hit | **0.44 ms**（约 **56×** 快于 miss） |
| Classifier down 时成功 | **16/16** |
| Fail-open | **37 µs**（vs live **435 µs**） |

口播：Intel 也在实验用 llm-d-sc 对 **海量日志** 做「找新模式」分类（needle-in-haystack）；目标负载是路由器/监控上 **每分钟数十万到百万级** 请求。集成做成类似 cache-aware 的 **scorer 扩展**；压测下 round-trip 分类 **<25 ms**，命中缓存 **<1 ms**。

**Fail-open by design**：分类器挂了，请求仍成功；死连接失败往往比活调用更快。全在 **一个 Kubernetes 集群**内。

---

## 17. Praxis：AI-native 代理与跨边界

![Praxis what](slides/29_sc_praxis_what.webp)

**Praxis**：面向 AI 负载的 **Rust** 代理框架；行为（内置或自定义）都是同一条 pipeline 里的 **filter**。

分层（屏幕）：

1. **Praxis Core** — 代理与框架：连接、传输安全、路由、filter engine；基于 **Pingora / Tokio / rustls**；`peer_identity_trust` 为安全核心。  
2. **Praxis AI** — AI Gateway 构建：llm-d、provider API、路由叠加；`intelligent_route` 为快速路径 filter。  
3. **Grid Operator** — K8s 控制面：GridNetwork / Site / Provider CRD、SWIM/CRDT、证书与 ConfigMap；**永不在请求热路径上**。

规则：Grid operator **准备**路由状态；Praxis AI **服务**推理流量。

口播痛点：银行 / 医疗 / 零售等 Red Hat 客户要的是 **极高 QPS + 很多 filter**（MCP、A2A、语义分类…）。Envoy 很强，但 filter 堆多了会开始吃力——这也是上游做 Praxis 的原因之一。

![Praxis crossing boundaries](slides/30_sc_praxis_cross.webp)

Client → **Praxis Proxy（llm_d_sc filter）** ↔ 同一份未改动的 **llm-d-sc** → Small / Large backend；可覆盖 **MaaS / Multi-Cloud / Hybrid-Cloud**。

屏幕数字（c=1）：

| 指标 | 值 |
| --- | --- |
| Overhead, cache-miss | **14.1 ms** |
| Overhead, cache-hit | **0.215 ms**（约 **65×**） |
| Fail-open added latency | **0.186 ms**，**0 errors** |

核心论点（屏幕）：语义路由只需要 **请求自己的文本**，不需要别的集群的 cache 或别的厂商的 GPU 状态——因此 Praxis 能跨过 **KV-cache 路由结构上过不去** 的边界；同一分类器在 llm-d 网关与 Praxis 上给出 **相同路由决策**。

---

## 18. 对照：vLLM Semantic Router 与 Switchyard

![vs Semantic Router](slides/31_sc_vs_semantic_router.webp)

页眉：**Positioning, not a benchmark**（定位对比，不是严格 head-to-head）。

| vLLM Semantic Router | llm-d-sc |
| --- | --- |
| ExtProc / Envoy-based gateway | Dedicated **gRPC** classification microservice |
| ML classifiers for domain & intent | **One job**：complexity classification（可扩展域等） |
| Signal + priority-rule routing | Meant to be **called by other platforms** |
| PII & jailbreak detection | **No** bundled gateway |
| Redaction pipeline | **No** bundled safety/redaction |
| Semantic response caching | **No** bundled caching stack |

口播：Semantic Router 是「开箱即用全家桶」，企业已在用；有 redaction、jailbreak、新 decision model 集成等。Christopher **两边都参与**，称其为 **sister community**，不是竞品。他自己的 home lab 路由就跑 Semantic Router（本地模型 + SaaS）。llm-d-sc 只想当 **可组合的分类原语**，尤其服务超高吞吐、想与网关解耦的场景。

![vs Switchyard](slides/32_sc_vs_switchyard.webp)

对照 **NVIDIA Switchyard**（口播：做 slide 时其 `llm_classifier` 模式用 **真 LLM 补全当分类器** + 大量启发式，对 agent/tooling 很强）：

| | |
| --- | --- |
| Switchyard llm_classifier 典型 time-to-verdict | **1+ second**（一次真实生成） |
| llm-d-sc classification overhead | **24.5 ms** |
| llm-d-sc @ concurrency 1/4/16/64 | **0 errors** |

结构差（屏幕）：llm-d-sc 的分类成本与 **decode 槽位解耦**；LLM-as-classifier **就是一次 generation**，必然与在线流量抢同一算力。对编码 agent 长任务，一秒分类可能可接受；对每分钟百万级路由，不行。口播：也在聊是否让 llm-d-sc 成为 Switchyard 生态里的分类组件。

---

## 19. 实现：Rust、Candle、时间花在哪

![Rust Candle pipeline](slides/33_sc_rust_candle.webp)

流水线（屏幕）：

**Tokenize**（tokenizers 0.23 · fancy-regex）→ **Candle BERT forward**（mmap safetensors · 约 **31 ms**）→ **Mean-pool**（attention mask）→ **Rank**（trained head，否则 cosine · µs）

工程细节（屏幕要点）：

- **L1 exact hit** 可完全跳过 tokenize+forward；key 为 **blake3**（覆盖 model/tokenizer/taxonomy rev）  
- Bounded queue → 明确 **ResourceExhausted**  
- 构建无 C/C++ toolchain  
- Forward 不在 Tokio 网络线程上跑：有界 handoff 到专用 executor；**receive lock 在 forward 前释放**，否则线程池被 mutex 串行化  
- **`RAYON_NUM_THREADS=1`**：同 worker 数下比 4 线程快约 **3.25×**——算子内并行与 worker 池抢核；应 **跨请求并行，不要在单次 forward 内并行**  
- Nagle：`Server::builder().tcp_nodelay()` 在 tonic 自管 listener 时生效；`serve_with_incoming` 接受的 socket 曾仍开着 Nagle → 双峰尾延迟（多数 ~0.28 ms，一簇卡在 **40–42 ms**）；修掉后 **+86%** 吞吐，p99 **40.9 → 1.2 ms**  
- **负结果**：L2 Redis 语义缓存在 embed 与 rank 之间——命中只省掉 µs 级 rank，却多付 Redis KNN RTT，而 forward 已约 **31 ms**。**默认关闭**；真正值钱的是跳过 forward 的 **L1 exact cache**

口播：服务想保持 **engine agnostic**（Candle 或未来 vLLM 跑分类模型都可配置）；缓存优先保证 **一对一 exact**；语义缓存要非常小心别比直打还贵。长期也可能变成 **model-aware**（不只复杂度，还推荐哪类模型更合适）。

---

## 20. 规模：为每分钟百万级请求设计

![Built for millions](slides/34_sc_scale_millions.webp)

企业目标：**~1M+ req/min**（银行欺诈/交易路由、医疗理赔/临床辅助、零售搜索/客服/结账）。

论点：抢 GPU decode 的路由决策跟不上；**无状态小分类器**只需加 replica。屏幕用 1→150 replica 的示意条标出可达 **~1M+/min**。脚注：单副本吞吐有实测（c=1/4/16/64 **0 errors**）；总吞吐是无状态线性外推。

---

## 21. 三网关同分类器基准与「覆盖率」

![Three gateways one classifier](slides/35_sc_three_gateways.webp)

**September round 3 · cross-gateway · 757 runs**  
同一 **200,000** utterance 语料、同一分类器、同一 load generator；只换网关：**Praxis / llm-d (IPP) / vLLM SR**。路径统一：client → gateway → llm-d-sc → endpoint。

屏幕表（latency **毫秒**；3 次重复中位数；**不是**端到端 LLM 生成）：

| Traffic regime | Offered | Praxis p50/p99 | llm-d p50/p99 | vLLM SR p50/p99 |
| --- | --- | --- | --- | --- |
| 100% novel（全 miss） | 250 | 28.3 / 71.2 | 28.1 / 64.0 | 25.8 / 60.4 |
| 20% novel / 80% repeat | 1,000 | 1.89 / 2.45 | 2.07 / 2.89 | 0.31 / 0.54 |
| 20% novel / 80% repeat | 8,000 | 2.26 / 121.2 | 2.45 / 119.1 | 0.51 / 117.7 |
| 0% novel（全 hit） | 8,000 | 2.13 / 3.21 | 2.29 / 3.47 | 0.49 / 0.96 |

发现（屏幕）：

- 100% novel：三者在 **同一 offered rate** 膝点  
- 20% / 0% novel：到 8,000 仍未见膝点  

解释：瓶颈是 **共享分类器 + miss 比例**，不是某一条数据面。当时单副本容量约 **~480 classifications/sec**；**v0.2 final cut** 修了水平扩展后，三副本上覆盖率 **>99%** 可到约 **1,200 req/s**，天花板约 **1,390/sec**。相对结论仍成立；绝对膝点已上移。

口播 ASR 把「70 ms」听成「70 seconds」——**以屏幕毫秒为准**。口播还提到单实例大约到 **~1,200 req/s** 再需水平扩展；即便 **~60k req/min** 也已远高于许多「更重评估、更轻负载」的方案。

![Throughput lies coverage does not](slides/36_sc_coverage_not_throughput.webp)

运营级发现标题：**Throughput Lies. Coverage Doesn't.**

超过分类器容量时：网关 **不排队、不报错**，而是 **fail open**——请求 **绕过分类**。

| Offered | Achieved | Classified/sec | Coverage | p50 (ms) | Errors |
| --- | --- | --- | --- | --- | --- |
| 400 | 397 | 404 | **101.7%** | 34.8 | 0 |
| 1,200 | 1,191 | 1,201 | **100.9%** | 41.9 | 0 |
| 1,600 | 1,588 | 1,377 | **86.7%** | 563.7 | 0 |
| 2,400 | 2,389 | 1,390 | **58.2%** | 540.8 | 0 |
| 3,200 | 3,198 | 1,371 | **42.9%** | 2.11 | 0 |
| 4,000 | 3,999 | 1,375 | **34.4%** | 2.03 | 0 |

脚注：Praxis path · **3 replicas** · v0.2 final-cut · commit **216ecd10a092**（以屏幕为准）。

侧栏：

- **4,000 rps** 时仅 **34.4%** 请求真正打到分类器  
- p50 「变好」可达约 **280×**——因为未分类请求走了快速默认路径  
- **全程 0 errors**

金句：你平时盯的吞吐、错误率、延迟，全会说「系统更健康了」——同时三分之二流量已 **静默失去语义路由**。必须 **直接度量并告警 classification coverage**。

---

## 22. 收束、社区与 CTA

![CTA one classifier many integrations](slides/37_sc_cta.webp)

收束页：

- **llm-d**：集群内 · **24.5 ms / 0.44 ms**  
- **Praxis Proxy**：MaaS / multi-cloud · **14.1 ms / 0.215 ms**  
- **Your Project**：Next?  

徽章：**0.896** real-traffic accuracy（天花板 **0.95**）· **gRPC** · **OSS**

链接（屏幕）：llm-d-sc on GitHub · Slack **#sig-semantic-classifier** · llm-d community  

口播：欢迎把分类嵌进规则引擎、海量文档快速归类等非路由场景；社区不止 Red Hat，已有企业与个人兴趣。

![Keep building](slides/12_keep_building.webp)

![Thank you](slides/13_thank_you.webp)

总 deck 收尾：贡献 PR / RFC / good first issue；加入 **slack.vllm.ai**；Red Hat AI newsletter 与 learning hub QR。下一场 **Oct 15**：**Advanced Techniques for Model Compression** · 报名 **red.ht/office-hours**。

---

## 23. Q&A 全记录

时间码约 **42:50** 起。Saša / Michael 邀请举手或聊天框提问。

### Q1（Amit）：四个复杂度档怎么定？规则/regex 还是语义？

**A（Christopher）**：**语义**的。对分类模型做 **fine-tune**，刻意把边界样本拉近，让模型学会他们认为的 simple vs complex。**不是**本服务的 regex 规则引擎。补充：regex 很强，Semantic Router / Switchyard 在 tooling 等处会用；llm-d-sc 聚焦 **内容语义分类**。

### Q2：能否把模型换成 Layla / Vella（聊天里提到的更大决策模型）？

**A**：可以，已在试更大 decision 模型。但体积上去后，**每分钟吞吐会明显下降**；若你更在意准确率到 **中高九十** 百分位，可能值得。适用前提仍是：**有 fallback**，以及末端还有 egress/最终过滤器。

### Q3（Michael）：decision model 相对「单 token / A–D 分类头」的独特价值是什么？

**A**：当决策维度变多时——例如 agent 现场做选择，同时看 **复杂度 + 成本 + 敏感度 + 基础设施状态**——更重的 decision model / LLM 可能更合适。他们当前瞄准的 **超高 QPS** 场景里，简单标签（simple/complex、sensitive/non-sensitive）仍然非常实用。

### Q4：llm-d-sc 是否已支持持续 fine-tune？

**A**：**还没有**，但这是内部 **phase two**：把 **live telemetry** 回流到微调，减少手工标注；对复杂度有用，对 **domain / model-based routing**（NASA 例：payload ops / telemetry / human ops 等新数据不断进来）几乎是刚需。社区会跟进。

---

## 24. 工程经验

1. **两层路由叠在一起**：先用语义分类选 **model tier**，再用 KV-cache 感知选 **tier 内的 pod**——真实部署往往两者都要。  
2. **分类器做成独立 gRPC 微服务**：网关可替换（llm-d / Praxis / 自研），分类器 API 稳定；水平扩展与 fail-open 都更干净。  
3. **为路由选「最小还能守住边界」的模型**（此处 **23M CPU BERT**），把体积直接换成每副本吞吐；别默认上 7B decision 模型除非你真需要多维决策。  
4. **评测要读天花板**：gold 有噪声时，把 0.896 对着 **0.95** 读，而不是对着 1.0；盲审「对的样本」才能发现虚高。  
5. **Fallback 是功能不是耻辱**：判错的默认后果应是 **多花算力**，不是 **挂请求**；guardrail 仍留在该留的地方。  
6. **L1 exact cache 值钱，L2 语义缓存可能亏本**：若缓存命中省不下 forward，就别付额外 RTT。  
7. **并行策略**：跨请求并行；单次 Candle forward 内把 Rayon 拧到 **1**，避免和 worker 抢核。  
8. **监控 coverage，不只吞吐/延迟/错误率**：fail-open 会让后三者「看起来更健康」，同时语义路由静默失效。  
9. **与全家桶方案的关系**：要开箱即用选 Semantic Router；要可嵌入、超高 QPS 原语选 llm-d-sc——**姐妹项目，不是零和**。  
10. **day-zero 之后继续抠**：Kimi K3 故事说明，发布后一个月仍可能再榨出接近 **3×** 的端到端收益。

---

## 25. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易错处 |
| --- | --- | --- |
| 专名 llm-d-sc | 投影片 **llm-d-sc** | ASR：LLM DSC / LLMDSC / L and BSC |
| Praxis | 投影片 **Praxis** | ASR：Practice |
| HiSparse | 投影片 **HiSparse** | ASR：High Sparse / high sparseness |
| Tenstorrent | 投影片 / 博文 **Tenstorrent**、**vLLM-TT Plugin** | ASR 偶发 TensorRT |
| Kimi K3 | 投影片 **Kimi K3** | ASR：Timi K3 / KV cache 3 / make a three |
| Christopher Nuland | 标题页拼写 | ASR：Newland |
| Michael Goin / Saša Zelenović | 标题页 | ASR：Going / Sasha Zelenovic |
| 三网关 p99（100% novel, offered 250） | 表内约 **60–71 ms** | ASR：「70 seconds」→ **毫秒** |
| 分类 overhead（llm-d miss/hit） | **24.5 ms / 0.44 ms** | 口播「under 25 ms / under 1 ms」一致量级 |
| Praxis miss/hit | **14.1 ms / 0.215 ms** | 口播「under 15 ms」 |
| 精度 | **0.8963**（refined gold） | 口播「close to 90%」 |
| 评测天花板 | **~0.95** | 不要读成五九 |
| Kimi 吞吐最大倍数 | 屏幕 **2.8×** @ C=16 | 口播「almost three times」 |
| Kimi 延迟硬件 | 屏幕 **B200** | 口播一度 B300 → **以屏幕为准** |
| 覆盖率实验 commit | **216ecd10a092**（屏幕） | — |
| 单副本历史膝点 | 文案曾写 ~480 cls/s；v0.2 后三副本 ~1200 rps 高覆盖 | 口播「约 1200 req/s」指扩展后量级 |
| Model Runner V2 | v0.29 **默认开启** | — |
| Watermarking | Dual-key Gumbel-max | 口播强调 EU 合规场景 |

未在屏幕出现、仅口播带过的人名/型号（Map Nani、Lucas、Wentao、Jev、Vella/Layla、diffusion Gemma 等）保留口播语境，**拼写以各项目官方发布为准**。

---

## 26. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=icrWIlo4QKc |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方 Office Hours 投影片 | https://docs.google.com/presentation/d/1ZnH1l1tiTTiOBmZ62gqBGn9-SBSBKfN8nhIuB22aYdw |
| llm-d-sc demo / 专题课件 | https://llm-d-sc-demo-user-cnuland.apps.ocp.cloud.rhai-tmm.dev/ |
| 报名下一场 | https://red.ht/office-hours |
| Tenstorrent 博文 | https://vllm.ai/blog/vllm-tt-plugin |
| HiSparse / GLM 5.3 Part 1 | https://vllm.ai/blog/glm53-part1-hybrid-sparse-offloading |
| Tiered KV offloading | https://vllm.ai/blog/tiered-kv-offloading |
| Kimi K3 优化 | https://vllm.ai/blog/kimi-k3-performance-optimization |
| v0.29.0 notes | https://github.com/vllm-project/vllm/releases/tag/v0.29.0 |
| v0.30.0 notes | https://github.com/vllm-project/vllm/releases/tag/v0.30.0 |
| Slack | https://slack.vllm.ai （llm-d 侧频道 **#sig-semantic-classifier**） |
| Recipes | https://recipes.vllm.ai |

---

*笔记整理自 2026-10-01 / 上传 2026-10-05 的 Office Hours #58 录像、官方 Google Slides 导出页，以及官方 demo 站完整 16:9 画面。*
