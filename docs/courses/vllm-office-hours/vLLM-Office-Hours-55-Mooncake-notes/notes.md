# vLLM Office Hours #55｜Mooncake + vLLM/llm-d Deep Dive（2026-08-06）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周更新、**vLLM v0.26**、Austin hackathon 闪电分享 **TickyTalky**，以及专题深潜：**Mooncake**（Transfer Engine / Store / EP）如何与 **vLLM KVConnector**、**llm-d** 分布式服务叠在一起做 PD 分离、集群级 KV 复用与分层 offload，加上真实 agentic 轨迹上的命中率/成本数字与全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #55] - Mooncake + vLLM/llm-d Deep Dive - August 6, 2026** |
| 视频 | https://www.youtube.com/watch?v=RFyeBEy1AP8 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（本集为列表从上往下 **第 7** 集；用户索取的 1–51 中的第 7 集） |
| 时长 | **约 1:18:50**（本地 `ffprobe` **4729.72 s**） |
| 上传日期 | **2026-08-07**（YouTube `upload_date` **20260807**；场次日期 **August 6, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Saša Zelenović**（Sr. Manager, Tech Marketing, Red Hat AI）· **Michael Goin**（Sr. Principal Engineer / **vLLM Core Maintainer**） |
| 闪电话题 | **Timothy Vang**（AI Security Engineer, United States Air Force）· **David Bramante**（Founder, CodexDeus）——Austin vLLM Hackathon 获奖项目 **TickyTalky** |
| 专题主讲 | **Ke Yang**（Technical Expert, Approaching.AI；**Mooncake Core Contributor**）· **Christian Angelo Velarde**（Approaching.AI；讲 Mooncake×vLLM connector 细节）· **Greg Pereira**（Sr. Machine Learning Engineer, Red Hat AI；**llm-d / Mooncake Core Contributor**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1JCwGvhFdTJt_jCFvQYTmMp2zgWBVJIoSnxciYDP0U0o)（导出 PDF **57** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Mooncake 相关博文（屏幕） | https://vllm.ai/blog/2026-05-06-mooncake-store |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 02:48 | About vLLM |
| 06:50 | Recent Community blogs and model releases |
| 14:10 | vLLM v0.26 release update |
| 19:43 | Hackathon spotlight: TickyTalky |
| 26:38 | Mooncake architecture and ecosystem |
| 41:08 | Mooncake x vLLM integration and benchmarks |
| 51:24 | llm-d: distributed serving and tiered cache offloading |

（章节表未单列 Q&A；口播约 **01:15:20** 起进入问答与收尾，至约 **01:18:50**。）

**字幕说明**：本集 **`yt-dlp --write-auto-sub --sub-lang en` 成功**拉下 YouTube **英文自动字幕**（`video.en.vtt`，约 **675 KB**）。专名、数字、表格以**屏幕与官方投影片**为准；口播 ASR 常见误差（**Mooncake**→Monkey/OneCache/One Cake、**vLLM**→VLM/VL and/Realm、**llm-d**→LMD/AMD、**Ke Yang**→Kaiyang/Kay、**Kimi**→Kim E/K mini、**TickyTalky**→Ticky-Tacky/Tiki Talkie、**NIXL**→Mixol、**Wide-EP/DEP**→YDP、**ngrok**→Nrock、**Nemotron**→Neumitron、**DSpark**→DeepSpark 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：幻灯片优先取官方 PDF 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。TickyTalky 现场 demo 为源视频 **1280×720** 全幅帧放大到 **1920×1080**（右侧常含讲者摄像头小窗）。**不把**结尾 Thank you / Keep building 页重复标成问答画面。

**范围**：仅本集 Office Hours **#55**。不含 Aug 20 GuideLLM / Sep 3 Omni 专场正文。

---

## 目录

1. [开场：第 55 场与议程](#1-开场第-55-场与议程)
2. [vLLM 生态速览](#2-vllm-生态速览)
3. [近两周博客与模型：Kimi K3、AFD、Inkling、MiniMax H3、Conference](#3-近两周博客与模型kimi-k3afdinklingminimax-h3conference)
4. [vLLM v0.26 发布要点](#4-vllm-v026-发布要点)
5. [闪电话题：TickyTalky（Austin Hackathon）](#5-闪电话题tickytalkyaustin-hackathon)
6. [专题交接：Mooncake 嘉宾与总览](#6-专题交接mooncake-嘉宾与总览)
7. [从单体到异构分离：Mooncake 定位](#7-从单体到异构分离mooncake-定位)
8. [工业落地、论文与社区](#8-工业落论文与社区)
9. [与 vLLM / llm-d 的长期协作与集成面](#9-与-vllm--llm-d-的长期协作与集成面)
10. [Mooncake 三大件：Transfer Engine、Store、EP](#10-mooncake-三大件transfer-enginestoreep)
11. [Store 工作流、可编程缓存与 SSD 分层](#11-store-工作流可编程缓存与-ssd-分层)
12. [为什么需要分布式 KV 池](#12-为什么需要分布式-kv-池)
13. [vLLM × Mooncake：一条抽象、两条数据路径](#13-vllm--mooncake一条抽象两条数据路径)
14. [MooncakeConnector：直连 PD KV 传输](#14-mooncakeconnector直连-pd-kv-传输)
15. [MooncakeStoreConnector：集群外置 KV](#15-mooncakestoreconnector集群外置-kv)
16. [Lookup/Load 与 Worker 数据路径](#16-lookupload-与-worker-数据路径)
17. [MultiConnector 与基准：命中率如何改写瓶颈](#17-multiconnector-与基准命中率如何改写瓶颈)
18. [llm-d：为什么还要分布式层](#18-llm-d为什么还要分布式层)
19. [llm-d 是什么、整体架构与 Well-lit Paths](#19-llm-d-是什么整体架构与-well-lit-paths)
20. [PD 分离：Router、routing-sidecar、选择性 PD](#20-pd-分离routerrouting-sidecar选择性-pd)
21. [Mooncake Offloading：Embedded vs Standalone](#21-mooncake-offloadingembedded-vs-standalone)
22. [Agentic 流量形态、五件能力与 Token 成本](#22-agentic-流量形态五件能力与-token-成本)
23. [收束与社区 CTA](#23-收束与社区-cta)
24. [Q&A 全记录](#24-qa-全记录)
25. [工程经验](#25-工程经验)
26. [数字核对与口播勘误](#26-数字核对与口播勘误)
27. [本场关键链接速查](#27-本场关键链接速查)
28. [附录：本场时间线](#28-附录本场时间线)

---

## 1. 开场：第 55 场与议程

![Office Hours 55 标题页与嘉宾](slides/01_title.webp)

**Saša（Sasha）** 开场：这是他与 Michael 的 **第 55** 场 Office Hours；大约一年半到两年节奏。他自己缺席过两三次，Michael 大约只缺 **一次**。双周（有时因话题多改成每周）在 Google Meet 直播，录像上 YouTube。

今日主线：

- Michael：常规 **vLLM** 更新，重点 **v0.26**；
- 闪电话题：**TickyTalky**（Austin × NVIDIA × Texas AI 社区 hackathon 获奖）；
- 专题深潜：**Mooncake + vLLM / llm-d**——Ke Yang、Christian Angelo（Approaching.AI）与 Greg Pereira（Red Hat AI）。Ke / Angelo 当地时间约 **凌晨 2 点**上线，主持特别致谢。

![近两周更新与后续 Office Hours](slides/03_whats_new_agenda.webp)

议程页（屏幕）：

**vLLM project update**

- **Kimi K3 is here!**
- **vLLM AFD Plugin**
- **Inkling Small**
- **MiniMax H3**
- **vLLM Conference**
- **vLLM v0.26 release**

**Upcoming office hours**

- **Today**：Mooncake + vLLM/llm-d deep dive
- **Aug 20**：GuideLLM v0.7.0（reasoning / tool calling / agentic traces）+ Speculators update
- **Sep 3**：vLLM-Omni Update & Demos

底部：Register / View previous recordings。鼓励随时聊天框提问。Michael 接手项目更新。

---

## 2. vLLM 生态速览

![vLLM 生态指标与上手命令](slides/04_vllm_ecosystem.webp)

Michael：先对齐「vLLM 是什么」——高吞吐、内存高效的开源 LLM 推理引擎；**Apache 2.0**，托管在 **PyTorch Foundation**（Linux Foundation 下）。

屏幕数字（**以屏幕为准**）：

| 指标 | 数字 |
| --- | --- |
| GitHub stars | **88K+** |
| PRs / month | **2,500+** |
| deployed GPU hours / day | **20M+** |
| Slack 成员 | **15K+**（`slack.vllm.ai`） |
| recipes 部署指南 | **150+** |
| 贡献者 | **3,000+**（来自 **50+** 大公司） |
| 模型架构 | **200+** |
| 硬件平台 | **15+** |

上手两行（屏幕）：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

口播补充：双周 release；Docker 镜像（release + nightly）；硬件覆盖 NVIDIA / AMD / Intel / Google TPU / AWS Neuron 等——新加速器能映射到 vLLM 软件抽象本身就是重要验证。

组织级生态不止引擎仓库：屏幕点名 **LLM Compressor**、**Recipes**、**vLLM Semantic Router**、**compressed-tensors**、**agentic-api** 等，覆盖压缩→路由选模→规模化部署的生命周期。

---

## 3. 近两周博客与模型：Kimi K3、AFD、Inkling、MiniMax H3、Conference

### 3.1 Kimi K3 Day-0

![Kimi K3 博文页](slides/05_kimi_k3_blog.webp)

博客：`vllm.ai/blog/k3`。

口播要点：

- 已有「预告博客」后，现有完整 **K3** 博文，含 PD 分离流程 GIF、**Kimi** 的 delta/nano attention 与完整 **MLA** 层如何混用、如何与 **prefix caching** 共存等——架构复杂，值得当「通用材料」读，不只是 vLLM 用户。
- 该模型支持对应 GitHub 计数上的 **#50000**（口播：按 GitHub 对 PR/issue 的计数方式；屏幕页写 **Happy 50K!**，并并列庆祝 **3K contributors**）。

![Happy 50K 与 3K 贡献者](slides/06_happy_50k_3k_contributors.webp)

- 口播峰值：约 **500 tok/s** @ batch size 1，配置口播为 **4×4 GB300**（即 **16** 张 GB300）+ **DSpark**（ASR：DeepSpark）speculator——单用户交互性极高；**以博文与屏幕为准**。
- 致谢协作方口播列举：NVIDIA、AMD、Modal、DigitalOcean、Base10 等。

![Kimi K3 launch 协作者致谢](slides/07_kimi_collaborators.webp)

### 3.2 AFD Plugin

![vLLM AFD Plugin](slides/08_afd_plugin.webp)

博客：`vllm.ai/blog/vllm-afd-plugin`。

- **AFD** = **Attention–Feedforward（MoE FFN）Disaggregation**——与 PD 分离不同；口播称约去年由 **StepFun** 等提出。
- 做法：把 **attention** 与 **FFN/MoE** 放在不同设备，请求内多次传递 **hidden states**。
- 动机：attention（尤其 decode）常更偏 **memory-bound**（读巨大 KV）；FFN 更偏 **compute**——未来加速器可能分别吃透这两种画像。
- 因场景很「特定」，上游一度难做成通用路径；现以 **plugin** 形式推进，口播点到 **Huawei Ascend** 等团队驱动。

### 3.3 Inkling Small 与 MiniMax H3

![Inkling Small on vLLM](slides/09_inkling_small.webp)

- Thinking Machines 开源第二档 **Inkling Small**（口播：约基座 Inkling 的 **1/4** 大小，架构相近）；recipes：`recipes.vllm.ai/thinkingmachines/Inkling-Small`。

![MiniMax H3 Day-0 on vLLM-Omni](slides/10_minimax_h3_omni.webp)

- **MiniMax H3**：多模态输入（文本/图/视频/音频），输出带原生音频的视频；走 **vLLM Omni** 与 OpenAI 风格 **v1 videos** endpoint；recipes：`recipes.vllm.ai/MiniMaxAI/MiniMax-H3`。幻灯片上的示例视频即用 Omni 生成。

### 3.4 vLLM Conference

![Join Us at the vLLM Conference](slides/11_vllm_conference.webp)

- **2026-08-24–26**，San Francisco；链接屏幕：`vllm.ai/events/vllm-conference/2026`。
- 嵌在 **Ray Summit** 同期；口播：Greg、Michael 及 Inferact、NVIDIA、AMD、Google、PyTorch、Hugging Face、Together、Prime Intellect 等都会到场。即使不进会场，Bay Area 也可约咖啡。

---

## 4. vLLM v0.26 发布要点

![v0.26 Highlights 两栏](slides/12_v026_highlights.webp)

幻灯片头条（**以屏幕为准**）：

- **411 commits** · **212 contributors** · **61** new contributors

**Models & Engine Core**（摘录屏幕）：

- **DeepSeek-V4** 性能：专用 routing kernel **−2.9% TPOT**、fused_topk_bias 的 in-kernel dtype conversion、broadcast+norm TileLang **−1.8% TPOT**；ROCm 两阶段 HCA compressor + sparse decode/prefill；**DSpark** 上 AMD / XPU。
- **`fp32 lm_head` via `head_dtype`**：为 RL 训练–推理 **logprob 一致性** 可选 fp32 logits；含 LoRA / ROCm 快路径。
- **Flexible attention backends**：按 KV-cache group 选 backend（`backend_per_kind`）；sliding window 成显式 capability；K/V packed into content dim。
- **Spec decode**：RL 的 draft weight update、hybrid SWA+full **DFlash** drafters、qwen-eagle3 的 SWA、独立 draft `kv_cache_dtype`。
- **Hybrid 模型部分 prefix-cache hit**（`--prefix-match-unit`）：口播/屏幕称 **Qwen3.5-35B-A3B** 第二轮延迟约 **−29%**；另有 selective hybrid cache retention。
- Transformers **5.13.0** 与多后端迁移（Olmo/Olmo2、MistralLarge3、HunyuanVL 等）。
- 量化：**Humming** w[2-7]a[4,8] weight-only via compressed-tensors；**nvfp4_per_token** online MoE；CuTe-DSL MXFP4；MLA `kv_cache_dtype_skip_layers` 等。

**Hardware, Serving & API**（摘录）：

- MoE router GEMMs（BF16×3、FP32 GEMV、CuteDSL 等）、TRTLLM BF16 MoE modular kernel。
- **Qwen3.5** RMSNorm+all-reduce 融合、all-reduce→reduce-scatter、H20 tuning。
- AMD：DSv3.2 sparse MLA、MTP CUDA graphs、MiniMax-M3 MXFP8、AITER sparse paged attention、HybridW4A16。
- XPU/CPU：batch-invariant kernels；macOS arm64 wheels；s390x NUMA；arm64 Blackwell 镜像等。
- **KV offloading & tiered storage**：metrics、object-store secondary tier + K8s workload identity、DP-replica-aware tiering、encoder-cache CPU-offload（多模态）。
- 大规模：**DCP** hybrid attention、DCP+Eagle for MLA；**NIXL** pipeline-parallel prefill push mode（PP2→TP2 验证）。
- **Rust frontend**：多模态 video/audio、native vllm-bench 移植、Seed-OSS tool parser；口播强调有置顶 tracking issue，适合新人贡献。
- API：`bad_words`、`logprob_token_ids`、`include_reasoning`、endpoint plugins。
- 安全：diskcache→**SQLite**（去掉 pickle 反序列化）；sparse-invariant race 修复；derender resource bounds。

口播额外数字：Grace Blackwell **NVL72** 上推 Qwen3.5，目标约 **25K tok/s/GPU** 的博客将出（**以博文为准**）。随后交给 hackathon 团队。

---

## 5. 闪电话题：TickyTalky（Austin Hackathon）

![TickyTalky 闪电话题嘉宾页](slides/02_lightning_tickytalky_speakers.webp)

**Timothy Vang**（AI Security / USAF）与 **David Bramante**（CodexDeus）介绍：Austin 与 NVIDIA 合办的 **3 天** vLLM hackathon 获奖项目。第三人未能连线。周五讨论创意到约 **凌晨 1 点**，真正实现主要挤在周六；团队从约 **5** 人掉到 **3** 人，开发时间口播称丢了超过一半。

产品定位：帮 **TikTok / UGC** 创作者「发之前先知道什么能打」。架构口播：

- 本机/隧道连到 **DGX Spark**（ASR：DJX；**以屏幕/口播 DGX Spark 为准**），经 **ngrok** 暴露 API；
- 对账号历史视频做多 agent **回测/盲测**：一测、一被测、一汇总；成功帖给正反馈；
- 再找「同档」微网红（nano→micro，避免直接对标百万粉）的内容作对照；
- 输出未来 **7 天** 的标题、hook、脚本、带 hashtag 的描述文案。

![TickyTalky 网页 Demo：Analysis Complete](slides/58_tickytalky_demo_dashboard.webp)

![TickyTalky Demo：分析与账号内容](slides/59_tickytalky_demo_analysis.webp)

![TickyTalky Demo：7 日计划相关画面](slides/60_tickytalky_demo_plan.webp)

现场 demo（画面）：账号 **Technically David** / `@technically.david`；横幅 **ANALYSIS COMPLETE: 9 hits / 11 misses**，下一批 7-day gameplan 已就绪；followers 约 **3.3K** 等。右侧为 David 摄像头。

为什么选 vLLM / 大模型：评委侧有人推「塞进单板的小模型」，Austin（组织者口播名）鼓励上 **DGX** 做「疯狂一点」的方案——他们最终在 Spark 上跑 **DeepSeek-V4 Flash**（口播；描述亦写 DeepSeek V4 Flash）做多模态理解；时间极紧（口播「不到 8 小时定方案」）但仍跑通并获奖。

Saša 祝贺并玩笑邀请 David 也「影响」vLLM 受众；随后进入 Mooncake 专题。

---

## 6. 专题交接：Mooncake 嘉宾与总览

![Mooncake 专题嘉宾页](slides/14_mooncake_special_topic_speakers.webp)

屏幕嘉宾：

- **Ke Yang** — Technical Expert, Approaching.AI · Mooncake Core Contributor  
- **Greg Pereira** — Sr. ML Engineer, Red Hat AI · llm-d / Mooncake Core Contributor  
- （口播另有 **Christian Angelo Velarde** 讲 connector 细节；感谢页亦列 Ke / Greg。）

流程口播：Ke 先讲 Mooncake 项目与架构 → Christian 讲与 vLLM 的 connector 集成与基准 → Greg 讲 llm-d 如何在 Kubernetes 上把这些拼成可运维的分布式服务。

---

## 7. 从单体到异构分离：Mooncake 定位

![Serving 从单体演进到分离；Mooncake 成为通信与存储底座](slides/15_serving_evolves_mooncake.webp)

Ke：模型变大、上下文变长、流量暴涨后，服务形态从 **单体单机** 走向 **异构、分离式** 架构。Mooncake 同步演进为面向大规模 LLM serving 的 **通信 + 存储** 基础设施。

支持场景（口播，与后文幻灯片呼应）：

- **PD** 分离（prefill/decode）
- **EPD** 等多阶段分离（含多模态）
- **分布式 KV cache pooling**
- **Elastic wide EP**
- 分离式 RL、**draft/speculator 训练**中的 hidden-state 搬运、权重加载等

---

## 8. 工业落地、论文与社区

![Mooncake：Born in Industry](slides/16_mooncake_born_industry.webp)

屏幕要点：

- 起源：支撑 **Kimi** 的底层推理架构；
- 承载 **超过 80%** 的 Kimi 流量；
- 时空折中：吞吐提升 **超过 75%**；
- Approaching.AI 生产：旗舰 **万亿参数级**开源权重模型，日推理 **超过 1 trillion tokens**。

![FAST 25 Best Paper 与开源](slides/17_fast25_best_paper.webp)

- 研究方口播：**Moonshot（Kimi）+ 清华 KVCache.AI** 等；发表于 **FAST ’25** 并获 **Best Paper**；GitHub 开源，口播 **6000+** stars。

![290 contributors](slides/18_community_290_contributors.webp)

- 活跃社区：屏幕 **290 contributors**；欢迎使用与贡献。

---

## 9. 与 vLLM / llm-d 的长期协作与集成面

![协作时间线](slides/19_collaboration_timeline.webp)

里程碑口播（专名以屏幕为准）：

- **2024-12** 起即与 **vLLM V0** 集成，聚焦 PD 分离与跨实例 KV 复用；
- **llm-d** 自约 **v0.8** 起纳入 Mooncake，进入 **Kubernetes 原生**推理路由体系；
- 近期共同为 **Kimi K3** 等做 day-zero 支撑。

![集成总览：PD 与分布式 KV 池](slides/21_integration_overview_pd_kv.webp)

三大集成面（多页幻灯片）：

1. **PD-disaggregated serving：KV transfer** + **Distributed KV cache pool**——规模验证口播/屏幕：**Kimi K2.5** 在 **60× GB200**；细节链到 `vllm.ai/blog/2026-05-06-mooncake-store`。
2. **vLLM-Omni**：多阶段（多模态编码 / 语言生成 / 音视频生成）之间的 **transport 层**，搬 hidden states / embeddings。
3. **DSpark（speculator）训练**：用 Mooncake 把 hidden states 从 vLLM 节点 **RDMA 直送**训练侧，避免传统「先落盘海量状态」路径。

现场问答预告（Ke 即时回答）：与 **LMCache** 的差别——对方记忆中更聚焦 **KV 共享**；Mooncake 同时强调 **大规模分布式存储 + Transfer Engine 通信库**，面向大集群数据面与全局复用。（细节以双方文档为准。）

![Omni transport 集成页](slides/22_integration_omni_transport.webp)

![DSpark training 集成页](slides/23_integration_dspark_training.webp)

---

## 10. Mooncake 三大件：Transfer Engine、Store、EP

![Mooncake Architecture 总图](slides/24_mooncake_architecture.webp)

屏幕三层：

| 组件 | 角色 |
| --- | --- |
| **Transfer Engine** | 分布式推理的高性能通信层：**RDMA、NVLink、TCP** 等 |
| **Mooncake Store** | 分布式存储：全局共享、**zero-copy**、高效内存利用 |
| **Mooncake EP** | 面向 **elastic wide EP**，强调容错与恢复 |

Store 与 EP 都把 Transfer Engine 当底层传输；上层再挂 vLLM / llm-d / Omni / 训练等应用。

![Transfer Engine：拓扑感知与多 NIC](slides/25_transfer_engine_features.webp)

关键能力（屏幕 + 口播）：

- **Topology-aware path selection**：按源/目的位置与网络设施选设备与路径；
- **Multi-NIC pooling**：多张 RDMA NIC 聚合带宽；
- 统一接口跨协议/硬件；多语言 API：**C++ / Python / Go / Rust**（口播）；底层协议口播还提到 **CXL**、Intel / AMD 侧传输栈、NVIDIA / Huawei / AMD / AWS 等——**具体矩阵以项目文档与屏幕图为准**（幻灯片示意含 **HIP Transport** 等）。

![Transfer Engine 统一接口页](slides/26_transfer_engine_unified.webp)

---

## 11. Store 工作流、可编程缓存与 SSD 分层

![Store 架构与 Get/Put 工作流](slides/27_store_architecture_workflow.webp)

三角色：

1. **Client**：处理 Get/Put；
2. **Master**：管 **metadata**（不扛 KV 载荷）；
3. **Storage server**：持有内存数据；可与 client **同进程**部署。

路径：Client → RPC 问 Master 拿元数据 → 对 peer/storage server 直接发 **RDMA**——「简单且快」。

![Store 关键特性](slides/28_store_key_features.webp)

- **Global Sharing**：对象可被集群内所有推理节点共享；
- **Elastic scaling**：按负载加减存储节点；
- 建在 Transfer Engine 上 → RDMA **少拷贝、高吞吐**。

![可编程缓存与 SSD 下层](slides/29_store_programmatic_ssd.webp)

- **Programmatic cache**：副本数、偏好位置、**soft pin / hard pin**；
- 从纯内存扩展到 **SSD 下层**：容量成本下降，热 KV 仍留 DRAM。

---

## 12. 为什么需要分布式 KV 池

![Why Distributed KV Cache Pooling](slides/30_why_distributed_kv_pool.webp)

Ke 总结动机（口播与屏幕一致方向）：

1. **降冗余**：同一前缀写一次、全局复用，而不是每副本各存一份；
2. **负载均衡与命中率的张力**：若永远把相似请求钉在少数 worker，峰值时易成热点；全局池让「路由不必为了命中而牺牲均衡」；
3. **容量**：HBM 不够时，用 DRAM/SSD 托住 agentic 多轮前缀，避免反复 prefill。

---

## 13. vLLM × Mooncake：一条抽象、两条数据路径

![vLLM × Mooncake 分节页](slides/31_vllm_mooncake_section.webp)

Christian 接手：在 **同一个 vLLM KVConnector 抽象**上，Mooncake 提供两条互补路径。

![One abstraction, two data paths](slides/32_one_abstraction_two_paths.webp)

| | **MooncakeConnector** | **MooncakeStoreConnector** |
| --- | --- | --- |
| 角色 | PD 分离的 **直连 KV 传输** | **外置**内容寻址存储，跨实例复用 / offload |
| 路径 | Prefiller 产出 KV → P2P 给 Decoder | Prompt block **hash**；任意持有数据的 client 可被加载 |
| 容量 | 请求作用域 handoff | **CPU DRAM / SSD** 扩展有效 KV 容量 |

共同点：scheduler 侧决定「有什么 / 要做什么」；worker 侧执行传输指令。

---

## 14. MooncakeConnector：直连 PD KV 传输

![MooncakeConnector PD 流程与启动配置](slides/33_mooncake_connector_pd.webp)

四步（屏幕）：

1. 把请求路由到 **prefill** 实例；
2. 在 prefill GPU 上算 prompt KV；
3. 经 **Mooncake Transfer Engine** 传 KV；
4. decode 端继续自回归；proxy 协调同一请求跨 prefill/decode endpoint。

启动示意（屏幕代码，**以屏幕为准**）：

```bash
# prefiller
vllm serve MODEL --port 8010 \
  --kv-transfer-config '{
     "kv_connector":"MooncakeConnector",
     "kv_role":"kv_producer"
  }'

# decoder
vllm serve MODEL --port 8020 \
  --kv-transfer-config '{
     "kv_connector":"MooncakeConnector",
     "kv_role":"kv_consumer"
  }'
```

贡献点：Mooncake 提供 **TE + RDMA** 网络层。概念上仍是「两实例之间的直传」——解决 PD 移动，**单靠它并不构成全局可复用前缀池**。

---

## 15. MooncakeStoreConnector：集群外置 KV

![StoreConnector：控制面与数据面](slides/34_store_connector_cluster.webp)

- **Control plane（Mooncake master）**：block 元数据、服务发现、client 健康、死节点清理——**不搬运 KV 载荷**；
- **Data plane**：每个 vLLM GPU worker 内嵌 Mooncake client，经 RDMA 连到分布式 **DRAM/SSD** 池；GPU KV buffer **注册**后可 HBM↔池直达；
- 结果：**KV 所有权不再绑死在单个 vLLM 进程**——A 实例写入的前缀，B 实例可查可载。

---

## 16. Lookup/Load 与 Worker 数据路径

![Lookup and load 每请求路径](slides/35_lookup_and_load.webp)

单请求路径（口播）：

1. Scheduler 用与本地 prefix cache **同一套 block hash** 哈希 prompt；
2. 把 token 长度与 hashes 发给 **worker-0** 上的 lookup；
3. Worker-0 转成 Mooncake pool key（含 **model + 并行 rank** 信息——布局不兼容则不复用）；
4. **批量**查 Store，返回匹配 token 数；
5. Scheduler 只分配缺失的 GPU block，并生成 load 规格；
6. Worker **不自行决定**算/缓存什么，只执行：从 Store 读命中块 / 把新块写回；未命中部分正常 prefill；传输可在后台进行。

![Worker datapath：内容寻址、零拷贝、异步](slides/36_worker_datapath.webp)

三点性质：

1. **Content-addressed**：block hash ⊕ 模型 ⊕ 并行信息；**TP/PP 不同则张量布局不同**；
2. **Zero-copy（服务视角）**：GPU KV 注册为 RDMA buffer，避免 CPU staging 或占 SM 的 GPU copy kernel；
3. **Asynchronous**：描述符准备与 RDMA 提交在后台 IO 线程，与计算重叠。

---

## 17. MultiConnector 与基准：命中率如何改写瓶颈

![MultiConnector：PD + 共享复用](slides/37_multiconnector.webp)

**MultiConnector** 串起多个 KV connector 且彼此独立：

1. Prefill 侧先从 **Store** 加载可复用前缀，只算 **delta**；
2. 再用 **直连 PD connector** 把结果 KV 交给 decode；
3. 新产生的 block 可写回共享池，供后续轮次或其他 prefill 实例使用。

重要细节（口播）：**当前设计下 decode 不直接从 Store 拉前缀**——由 prefiller lookup/load，再经 PD connector 交给 decode。两条路径互补：Store 管跨轮/跨实例；直连管高效 P→D handoff。

### 基准 1：真实 agentic traces

![Cache hit 1.7% → 92.2%](slides/38_agentic_traces_hitrate.webp)

屏幕设定：**Codex / SWE-bench Pro traces · Kimi-2.5 NVFP4 · 1P1D · 12× GB200**。

- 命中率：**1.7% → 92.2%**
- 口播增益（**以口播/博文为准**，幻灯片本页主打命中率）：吞吐约 **3.8×**（约 **2,012 → 7,669 tok/s/GPU**）；中位 **TTFT** 约 **82.9 s → 1.8 s**；中位端到端约 **93.3 s → 10.8 s**。
- 机制：长前缀几乎整段复用，每轮成本从「反复 prefill」变成「加载缓存 KV + 只算新增一小段」。

### 基准 2：横向扩展

![Scale-out：命中率 >95%](slides/39_scaleout_shared_cache.webp)

- 规模从 **12 → 60** GB200，且用 **round-robin**（不保证回到同一副本）；
- 共享缓存使命中率在每一档规模仍 **>95%**；
- 吞吐近线性；中位 TTFT / TPOT 大致稳定——**复用不再依赖 session affinity**；
- 集成仍落在 **KVConnector** 边界内，无需重写 vLLM serving。

收束三句：Connector = 快的阶段间 KV 移动；StoreConnector = 跨副本/存储层的共享缓存；MultiConnector = 在现有抽象上把两者合上。

---

## 18. llm-d：为什么还要分布式层

![Scale-out problem](slides/41_llmd_scaleout_problem.webp)

Greg：vLLM 功能已经极丰富，但多副本后会出现 **scale-out 问题**。

思想实验：内部 MaaS 上 **Qwen-32B、TP2、H100**，小团队够用；需求上涨后加副本，若前面只是传统 **L7 / K8s Service round-robin**，大约只剩 **~50%** KV 复用（两副本时），规模越大越糟：

- 多轮对话会在其它 GPU **重复 prefill** 历史 → **重复最贵的计算**；
- **TTFT** 变差；
- GPU 被浪费在重复劳动上。

这就是为何要有 **llm-d** 这一层：在「多个 vLLM 副本」之上做 **感知前缀与负载的调度**，并把分离式 serving 的路由/编排打包好。

---

## 19. llm-d 是什么、整体架构与 Well-lit Paths

![What is llm-d](slides/42_intro_llmd.webp)

屏幕定义：**开源、Kubernetes 原生的分布式 LLM 推理框架**。

要点：

- 联合倡议：屏幕写 **Red Hat、Google、Hugging Face** 等（口播还提到 IBM 等）；**Apache 2.0**；
- 部署：**k8s 或非 k8s**（新能力）；硬件面持续扩展——呼应 vLLM「any model, any hardware」在集群侧的延续；
- **可插拔**：可自写 router plugin，仍消费其余 llm-d 栈；
- **Guided deployment paths**：把高级调度与 serving pattern 打成可跟的配方。

![Overall Architecture](slides/43_llmd_overall_architecture.webp)

三根柱：

- **Operationalizability**：模块化、可恢复，对接 **Inference Gateway API**；
- **Flexibility**：跨平台，关键层可组合扩展；
- **Performance**：前缀感知路由、分离等，冲吞吐并守 SLO。

![Router Architecture](slides/44_router_architecture.webp)

Router 负责「智能推理调度」——后续 PD 页会拆 **prefill profile vs decode profile**。

![Well-lit Paths](slides/45_well_lit_paths.webp)

「照亮的小路」：经过测试与基准的生产配方（具体配方名以当时文档为准）。

---

## 20. PD 分离：Router、routing-sidecar、选择性 PD

![PD disaggregation with llm-d](slides/46_pd_disagg_architecture.webp)

高层流（屏幕步骤摘要）：

1. 用户 completions 进 **Router**；
2. 转发到 decode pod 内 **routing-sidecar**（initContainer）；
3. 若 router 附上 `x-prefiller-host-port`，sidecar **同时**向 prefiller 与 decoder 派单，并把网关头转成 vLLM 可懂的 **kv_transfer_params**；
4. Decode 侧先分配 KV block，再内部阻塞等待 Mooncake TE 经 RDMA 送达；
5. 生成 token 返回用户。

![Router 优化：亲和、负载、选择性 PD](slides/47_router_optimizations.webp)

Router **分 profile** 是刻意的：

| 关注点 | Prefill | Decode |
| --- | --- | --- |
| **Prefix-cache affinity** | 很在意 | 不太在意（可靠 KV 传输拿到需要的块） |
| **Load 含义** | 与 decode 不同（口播：decode 侧常用 **active requests** 等代理，因输出长度不可砍） | 同上 |

**Selective PD**：

- `always-disagg-pd-decider` vs **`prefix-based-pd-decider`**；
- 例：仅 **10** 个未命中 prompt token、却要生成 **1000** 输出 → 开两条 GPU + 传 KV 可能更亏，不如单实例做完；
- 阈值：看「prompt 中未命中 token 数」是否超过阈值；未来还可能并入 **prefill 队列是否已堵** 等负载信号。

![routing-sidecar 编排](slides/48_routing_sidecar.webp)

Sidecar 两件大事：

1. **Request orchestration**：把 router 输出的  
   `X-Gateway-Destination-Endpoint`（decode）与 `X-Prefiller-Host-Port`（prefill）  
   变成两个请求——prefill 侧把 max tokens 等收成「只做 prompt」；decode 侧恢复用户原始上限，并填好期望通信的 prefiller 地址。
2. **KV transfer params 矩阵**：completions / chat / responses 等 **agentic API** 对 max tokens 等字段写法不同；再叠加 **不同 KV connector**（口播对比：**NIXL** 更偏「先完成 prefill 再 push」；**Mooncake** 更偏 **pull**，可并行派发）。sidecar 负责映射正确。

---

## 21. Mooncake Offloading：Embedded vs Standalone

![Standalone vs Embedded](slides/49_offloading_standalone_vs_embedded.webp)

| | **Embedded** | **Standalone** |
| --- | --- | --- |
| Offload 类型 | 主要为 **CPU** | **CPU + FS（文件系统/并行文件系统）** |
| 谁贡献池容量 | 每个 vLLM replica 配置「贡献多少 DRAM」——加容量要改 Deployment/LWS 并重载 | **独立 Mooncake client** 拥有并贡献资源；可按 CPU 节点部署，**不跟 GPU 节点绑死** |

请求流两者相同：

1. vLLM 内 Mooncake client 问 master：KV 在哪；
2. Master 返回 block 位置（如 Rank 0）；
3. Rank 1 的 TE 对 Rank 0 发 TransferRequest **拉取**。

与路由的分工（口播）：llm-d 仍握 **load 信号**；**命中哪些 KV** 由 Mooncake 侧识别并上浮，llm-d 过滤后并入最终选副本决策。

![KV offloading 性能示意](slides/51_kv_offloading_performance.webp)

屏幕设定摘要：**Llama-3.1-70B · 4× H100 · 每 GPU 100 GB host memory · IBM Spectrum Scale**。口播强调读「形状」而非过时绝对数字：纯 GPU 用户数有限；CPU offload 用尽 HBM 后托更多用户；再下到 FS 吞吐可暴涨但延迟更差。

---

## 22. Agentic 流量形态、五件能力与 Token 成本

![The stakes: Codex/SWE-bench Pro](slides/52_agentic_stakes_codex.webp)

来源脚注：vLLM × Mooncake blog Figure 1，**2026-05-06**。示意多轮里 system/skills 与每轮新增如何堆出「几乎整段可缓存」的前缀。

![Shape of agentic traffic](slides/53_shape_of_agentic_traffic.webp)

屏幕标题量级：**78,099 requests · 219 production Claude Code sessions**（AgentX / SemiAnalysis / AIPerf 工作负载摘要）。

Main-agent 表（**以屏幕为准**）：

| 指标 | p50 | p90 | p99 |
| --- | --- | --- | --- |
| Input tokens / request | **195K** | **521K** | **849K** |
| Output tokens / response | **317** | **1,705** | **7,551** |
| Input growth vs prior turn | **632** | **3,735** | **148K** |
| Wall-clock gap between turns | **2 s** | **24 s** | **11.4 m** |
| Turns per session | **107** | **354** | **992** |

侧栏洞见：

- **96%** 的 turn 复用 ≥**90%** 输入作 verbatim prefix；中位复用 **99.6%**；
- **>50%** 请求以 sub-agent 组到达（组中位数 **7**，p90 **51**），且无事先通知；
- **Pause, then burst**：缓存状态需熬过工具间隙——p99 可达约 **11 分钟**——否则命中率故事崩盘。

![Five composed capabilities](slides/54_five_capabilities.webp)

参考部署：**64× H200**，**3 prefill + 1 decode**，全程 **DEP16**；模型口播/屏幕：**GLM-5.2（744B MoE，39B active）**。

五件套：

1. **Make room — Wide-EP**：DEP16 每 rank 约 **990K** KV tokens vs DEP8 的 **182K**；纯 TP=8 会留 **8** 份 KV 副本；
2. **Find it again — Prefix-aware routing**：把下一轮送回已持上下文的副本；
3. **Keep more — CPU offloading**：被换出的前缀从 DRAM 恢复，而不是重算；
4. **Split phases — P/D disaggregation**：长读与生成各自调参扩缩；
5. **Fewer steps — MTP**：约 **2.95** tokens/decode step，draft 接受率约 **64–70%**。

![Token economics](slides/55_token_economics.webp)

条件（屏幕）：**64× H200 @ $2.71 / GPU-hr**，并发 **128**，约 **37–41** output tok/s/user。

| Per 1M tokens | Input | Output |
| --- | --- | --- |
| **llm-d self-hosted（2P2D / 3P1D）** | **$0.05–0.08** | **$1.92–3.55** |
| Z.ai GLM-5.2 API | $1.40 | $4.40 |
| Kimi K3 API | $3.00 | $15.00 |
| Claude Opus 5 API | $5.00 | $25.00 |
| GPT-5.6 Sol API | $5.00 | $30.00 |

侧栏：自托管输入价约是 Z.ai 标价的 **3.5%**，约其 **cached-input** 价的 **20%**——而本 workload 里该 token 类型约占 **98.6%**。布局是策略：**2P2D** 偏流式与轮次完成；**3P1D** 偏 TTFT 与降低 restore 流量——同一 **64** GPU。脚注：仅 GPU 租金、稳态负载；不含存储/出口/运维/供应商毛利。

Greg：本想交 **Kimi K3** 上的新 reuse 基准，H100 联调新模型未赶完，故展示偏 **GLM-5.2** 的稍旧部署数字；重点是「agentic 需要一整排能力叠在一起」。

---

## 23. 收束与社区 CTA

![Keep building with us](slides/56_keep_building.webp)

贡献 PR/RFC、`good first issue`；加入 **slack.vllm.ai**；Red Hat AI newsletter / learning hub。

![Thank you — see you in two weeks](slides/57_thank_you.webp)

下一场预告：**Aug 20 · GuideLLM v0.7.0**（reasoning / tool calling / agentic traces）。感谢页列 Michael、Saša、Ke Yang、Greg Pereira。

---

## 24. Q&A 全记录

时间约 **01:15:20** 起。主持人说明已超时，仍简短开放提问。**不把** Keep building / Thank you 页当作问答截图。

### Q1（Tuck）：请再讲一遍 Mooncake 如何定位 KV、llm-d 如何决定算力落点

**A（Greg 配合回翻架构页）**：提问者回看「Mooncake 查 Store 元数据 + TE 拉取」与「llm-d 综合 load 与上浮的命中信号选副本」那一页，表示理清了两者分工。无新增机制；属现场确认。

### Q2：幻灯片链接在哪？

**A（主持）**：评论区置顶有 slides 链接；录像周一左右上 YouTube 播放列表，描述里也会放 slides。主持又在聊天里重贴一次。

### Q3（观众 → Michael）：是否在 Munich 的 vLLM meetup 见过？

**A（Michael）**：听成 India 后澄清为 **Munich**——他**没有**参加 Munich 场；印象中有 **Zurich** 等活动。观众表示记混了。

随后 Michael 致谢讲者超时深潜，提醒 Approaching.AI 同事去睡觉；约两周后再见。

---

## 25. 工程经验

1. **PD 直传 ≠ 全局复用**：`MooncakeConnector` 解决阶段间移动；跨副本/跨轮复用要靠 **`MooncakeStoreConnector`（或 MultiConnector 组合）**。  
2. **Scheduler 决策、Worker 执行**：lookup 结果变成「匹配 token 数 + load 规格」，避免 worker 各自为政。  
3. **Key 必须带并行布局**：同一 prompt 在不同 **TP/PP** 下张量不同——复用条件要写进 pool key。  
4. **Zero-copy + 异步 IO 线程**：注册 GPU 内存做 RDMA，别用占 SM 的拷贝内核当热路径。  
5. **Decode 先不直接读 Store（当前设计）**：prefiller 负责命中加载再 handoff——改架构前先认清这一约束。  
6. **命中率从 1.7%→92% 时，瓶颈从 compute 变成 load+delta**：评测 agentic 时不要只看稳态 decode tok/s。  
7. **Round-robin 也能高命中**：共享池让复用与 session affinity 解耦；扩展实验要故意关掉亲和来证明。  
8. **多副本上的「天真 L7」会毁掉单机 prefix cache 故事**：这是 llm-d 存在的第一性原理。  
9. **Prefill/Decode 用不同路由 profile**：亲和给 prefill；decode 看 active load；再用 **selective PD** 避免「短 prompt + 长生成」的愚蠢分离。  
10. **routing-sidecar 吃掉 API×connector 矩阵**：把网关头翻译成 kv_transfer_params，比让每个客户端懂 PD 更可运维。  
11. **Embedded vs Standalone offload**：要独立扩 DRAM/FS、与 GPU 部署解耦，选 standalone client。  
12. **Agentic 缓存要熬过分钟级间隙**：p99 工具/人暂停可达 **10+ 分钟**——eviction 策略与池容量要按这个尺来。  
13. **能力要组合**：Wide-EP + 前缀路由 + CPU offload + PD + MTP 才换得出自托管相对 API 的数量级成本差。  
14. **监控「复用是否还在」**：扩展后若只看 GPU 利用率，可能掩盖 KV 被 round-robin 打散。

---

## 26. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易错处 |
| --- | --- | --- |
| 专名 Mooncake | 投影片 **Mooncake** | ASR：Monkey / OneCache / One Cake / Mul ti store |
| vLLM | 投影片 **vLLM** | ASR：VLM / VL and / Realm |
| llm-d | 投影片 **llm-d** | ASR：LMD / 偶发 AMD |
| Ke Yang | 标题/感谢页 **Ke Yang** | ASR：Kaiyang / Kay / Ka |
| Christian Angelo Velarde | 口播/描述 | ASR 省略或听成 Kitching |
| Kimi K3 / K2.5 | 屏幕 **Kimi** | ASR：Kim E / K mini |
| TickyTalky | 投影片 **TickyTalky** | ASR：Ticky-Tacky / Tiki Talkie |
| DGX Spark | 口播/描述 | ASR：DJX |
| ngrok | 口播 | ASR：Nrock |
| Nemotron（评委倾向） | 口播语境 | ASR：Neumitron |
| DSpark | v0.26 屏幕 **DSpark** | ASR：DeepSpark |
| NIXL | 生态语境 / 口播对比 | ASR：Mixol |
| Wide-EP / DEP16 | 屏幕 **DEP16** | ASR：YDP |
| FAST ’25 Best Paper | 屏幕 | — |
| Kimi 流量 / 吞吐增益 | **>80%** 流量；吞吐 **>75%** | — |
| Approaching.AI 日 tokens | **>1 trillion** / day | — |
| 社区 | **290** contributors；口播 **6K+** stars | stars 以 GitHub 实时为准 |
| 集成验证 | **Kimi K2.5 · 60× GB200** | ASR：60 GB2 200 |
| Agentic 命中率 | **1.7% → 92.2%** | — |
| 口播 3.8× 吞吐与 TTFT | 口播 + May 6 博文 | 幻灯片 38 主展示命中率；数字 **以博文/口播为准** |
| Scale-out 命中 | **>95%** @ 每档规模 | — |
| v0.26 | **411** commits / **212** contributors / **61** first-timers | — |
| 生态页 stars | **88K+** | 口播亦说 88k |
| 50K / 3K | 屏幕 **Happy 50K!** 与 **3K contributors** | 口播「5000th」→ 对应 **#50000** 计数叙事 |
| Agentic 表 | 195K / 317 / 2s / 107 等 | — |
| 复用洞见 | **96%** turns ≥90% prefix；中位 **99.6%** | — |
| 成本表 | llm-d input **$0.05–0.08** / 1M | — |
| MTP | **~2.95** tok/step；接受率 **64–70%** | — |
| 场次序号 | 第 **55** 场 | — |

未在屏幕出现、仅口播带过的人名/内部部署细节（如具体 H100 联调障碍）保留语境，**以当事人说明为准**。

---

## 27. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=RFyeBEy1AP8 |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1JCwGvhFdTJt_jCFvQYTmMp2zgWBVJIoSnxciYDP0U0o |
| 报名 | https://red.ht/office-hours |
| Kimi K3 博文 | https://vllm.ai/blog/k3 |
| AFD Plugin 博文 | https://vllm.ai/blog/vllm-afd-plugin |
| Mooncake Store 博文（2026-05-06） | https://vllm.ai/blog/2026-05-06-mooncake-store |
| Inkling Small recipe | https://recipes.vllm.ai/thinkingmachines/Inkling-Small |
| MiniMax H3 recipe | https://recipes.vllm.ai/MiniMaxAI/MiniMax-H3 |
| vLLM Conference 2026 | https://vllm.ai/events/vllm-conference/2026 |
| Slack | https://slack.vllm.ai |

---

## 28. 附录：本场时间线

| 时间 | 段落 |
| --- | --- |
| 00:00–02:48 | 开场、第 55 场、嘉宾与流程 |
| 02:48–06:50 | vLLM 生态介绍 |
| 06:50–14:10 | Kimi K3 / AFD / Inkling / MiniMax H3 / Conference |
| 14:10–19:43 | v0.26 亮点 |
| 19:43–26:38 | TickyTalky 闪电分享与 demo |
| 26:38–41:08 | Mooncake 定位、工业与论文、架构三大件、Store |
| 41:08–51:24 | Connector / StoreConnector / MultiConnector 与基准 |
| 51:24–约 01:15 | llm-d scale-out、PD、sidecar、offload、agentic 成本 |
| 约 01:15–01:18:50 | Q&A 与致谢收尾 |
