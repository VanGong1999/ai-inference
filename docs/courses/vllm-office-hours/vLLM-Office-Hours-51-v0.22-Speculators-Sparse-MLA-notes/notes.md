# vLLM Office Hours #51｜vLLM v0.22、Speculators 更新与加速 Sparse MLA（2026-06-11）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周生态更新、**vLLM v0.22** 发布要点、首期工程 Spotlight（**Masked MHA** 加速 **Sparse MLA**），以及专题 **Speculators v0.5**（投机解码基础、Response Regeneration、**EAGLE-3 / P-Eagle / DFlash / Fast MTP**、GuideLLM 评测、文档、基于 vLLM 的 hidden states 抽取与在线训练），加上 Office Hours 现场约 **25 分钟**训出 **Qwen3-8B DFlash** 并并排服务的 live demo，以及全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #51] - vLLM v0.22, Speculators Update, Accelerating Sparse MLA - June 11, 2026** |
| 视频 | https://www.youtube.com/watch?v=FfaBFddcj_4 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（本集为列表从上往下 **第 10** 集；用户索取的 1–51 中的第 10 集） |
| 时长 | **约 59:48**（本地 `ffprobe` **3588.13 s**；源分辨率 **1280×720**） |
| 上传日期 | **2026-06-15**（YouTube `upload_date` **20260615**；场次日期 **June 11, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 项目更新 | **Michael Goin**（Sr. Principal Engineer / **vLLM Core Maintainer**，Red Hat AI）· **Saša Zelenović**（Sr. Manager, Tech Marketing，Red Hat AI；投影片列名） |
| 工程 Spotlight | **Matt Bonanni**（ML Engineer，Red Hat AI；**vLLM Committer**）——**Accelerating Sparse MLA via Masked MHA** |
| Speculators 主讲 | **Fynn Schmitt-Ulms**（ML Engineer，Red Hat AI；**Speculators Maintainer**）· **Helen Zhao**（ML Engineer，Red Hat AI；**Speculators Maintainer**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/146fadQKacCEBnVmCRwPPFS-OXu34yoyvDGCVyWjhg7o/)（导出 PDF **37** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Speculators 博文（屏幕） | https://vllm.ai/blog/2026-05-28-speculators-v050 |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM intro |
| 03:13 | vLLM v0.22 project update |
| 18:26 | Engineering spotlight: masked MHA for sparse MLA |
| 27:06 | Speculators update |
| 55:18 | Q&A |

（口播约 **55:18** 起进入问答与收尾，至约 **59:48**。问答时段屏幕停在 Thank you 页，故**不**把收尾页标成问答截图。）

**字幕说明**：本集 **`yt-dlp --write-auto-sub --sub-lang en` 成功**拉下 YouTube **英文自动字幕**（`video.en.srt`，约 **257 KB**）；未遇 429。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM/BLM、**Speculators**→speculators/spectators、**EAGLE-3**→Eagle 3/ego 3、**P-Eagle**→P eagle/PGO/Pico、**DFlash**→Dflash/Dlash/deflash、**MTP**、**Qwen3-8B**→Quen 3 8B/Quinn 3、**DeepSeek V4 / V3.2**→Deepsec/DeepSseek、**Nemotron**→Numatron、**DiffusionGemma**→diffusion Gemma、**vime / slime**、**ROCm**→Rockm、**Blackwell**→Black Wall、**Trackio**→track.io、**FSDP**、**PagedAttention**→page detention、**XGrammar**→X grammar、**GuideLLM**→guide LM 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：官方 Google Slides 导出后放大为 **1920×1080** 完整 16:9（未左右裁切）。Live demo 终端 / Trackio / 并排 benchmark 取自源视频 **1280×720** 全幅帧放大到 **1920×1080**（右侧常含讲者摄像头小窗）。**不把**结尾 Thank you / Keep building 页重复标成问答画面。

**范围**：仅本集 Office Hours **#51**。不含 June 25 Semantic Router 专场正文。

---

## 目录

1. [开场：vLLM 是什么与生态速览](#1-开场vllm-是什么与生态速览)
2. [近两周议程与后续 Office Hours](#2-近两周议程与后续-office-hours)
3. [Meetup 与社区活动](#3-meetup-与社区活动)
4. [Speculators v0.5 博文速览](#4-speculators-v05-博文速览)
5. [vLLM-Omni v0.22.0 与 NVIDIA Cosmos 3](#5-vllm-omni-v0220-与-nvidia-cosmos-3)
6. [Native RL APIs 与 vime](#6-native-rl-apis-与-vime)
7. [Nemotron 3 Ultra、DiffusionGemma、DeepSeek V4 Day 0→43](#7-nemotron-3-ultradiffusiongemmadeepseek-v4-day-043)
8. [vLLM v0.22 发布要点](#8-vllm-v022-发布要点)
9. [工程 Spotlight：Masked MHA 加速 Sparse MLA](#9-工程-spotlightmasked-mha-加速-sparse-mla)
10. [MLA 回顾：潜在 KV 与压缩比](#10-mla-回顾潜在-kv-与压缩比)
11. [两种等价算 MLA：MHA-style vs MQA-style](#11-两种等价算-mlamha-style-vs-mqa-style)
12. [Sparse Attention（DeepSeek V3.2）与 Masked MHA](#12-sparse-attentiondeepseek-v32与-masked-mha)
13. [结果：三段管线与最高约 2×](#13-结果三段管线与最高约-2)
14. [专题交接：What's New in Speculators](#14-专题交接whats-new-in-speculators)
15. [投机解码入门：无损加速](#15-投机解码入门无损加速)
16. [Speculators 库：Train / Convert / Evaluate / Serve](#16-speculators-库train--convert--evaluate--serve)
17. [Response Regeneration：对齐目标模型分布](#17-response-regeneration对齐目标模型分布)
18. [EAGLE-3](#18-eagle-3)
19. [P-Eagle：并行预测与 COD sampling](#19-p-eagle并行预测与-cod-sampling)
20. [DFlash：块扩散起草与速度图](#20-dflash块扩散起草与速度图)
21. [Fast MTP：只微调 MTP 头](#21-fast-mtp只微调-mtp-头)
22. [GuideLLM 评测套件与文档](#22-guidellm-评测套件与文档)
23. [vLLM Hidden States Extraction](#23-vllm-hidden-states-extraction)
24. [Online / Offline / Hybrid 训练](#24-online--offline--hybrid-训练)
25. [Live Demo：25 分钟训出 Qwen3-8B DFlash 并服务](#25-live-demo25-分钟训出-qwen3-8b-dflash-并服务)
26. [参与 Speculators 与社区 CTA](#26-参与-speculators-与社区-cta)
27. [Q&A 全记录](#27-qa-全记录)
28. [工程经验](#28-工程经验)
29. [数字核对与口播勘误](#29-数字核对与口播勘误)
30. [本场关键链接速查](#30-本场关键链接速查)
31. [附录：本场时间线](#31-附录本场时间线)

---

## 1. 开场：vLLM 是什么与生态速览

![Office Hours 51 标题页与嘉宾](slides/01_title.webp)

**Michael Goin** 开场（录像从口播直接切入生态介绍；投影片标题页列出今日嘉宾）。若你还不熟 **vLLM**：它是高吞吐、内存高效的开源 **LLM** 推理引擎——在模型与昂贵加速器日日翻新的环境里，推理引擎必须能把「新模型」与「多硬件」高效接上。

口播要点：

- 在 **NVIDIA GPU** 上做到业界级性能只是成功的一部分；更关键的是沉淀了**正确的服务接口**，让新模型与硬件厂商都能对齐；
- **Apache 2.0**，托管在 **PyTorch Foundation**，治理开放；
- 口播 **80,000+** GitHub stars（投影片写 **82K+**）；约 **2,000** PR/月提交，约一半合并；
- 每天数百万 GPU 小时在跑；开发者 Slack **15K+** 成员（`slack.vllm.ai`）；
- Day-0 参考部署见 **recipes.vllm.ai**；
- 约 **2,700+** 独立贡献者（投影片 **>2700**，来自 **>50** 家主要公司），项目仅约三年历史；
- 生态远不止引擎本体：**vLLM-Omni**、**LLM Compressor**、**Speculators**（本日专题）等。

![vLLM 生态指标与上手命令](slides/04_vllm_ecosystem.webp)

屏幕上手命令示意：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

侧栏强调：**>200** 架构的模型支持、**>15** 平台的加速器支持，以及 Semantic Router / Compressor / compressed-tensors / Recipes 等周边。

---

## 2. 近两周议程与后续 Office Hours

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」：

**vLLM Project Update**

- **Speculators v0.5**
- **vLLM-Omni v0.22.0**
- **Native RL APIs in vLLM**
- **vime**
- **DiffusionGemma**
- **vLLM DeepSeekV4 Day 0 to Day 43**
- **vLLM v0.22 Release**

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** Speculators update
- **[June 25]** vLLM Semantic Router

底部：Register for all sessions / View previous recordings。

---

## 3. Meetup 与社区活动

![Upcoming Meetups 报名页](slides/03_upcoming_meetups.webp)

投影片「Upcoming Meetups」展示近期线下/社区活动与报名入口（屏幕「Register here」；具体城市与日期以当页地图/卡片为准）。口播本段较短，主要提醒大家关注线下聚会。

---

## 4. Speculators v0.5 博文速览

![Speculators v0.5 博文：DFlash 与 Online Training，标称 6x 延迟改善](slides/05_speculators_v05_blog.webp)

Michael：近两周有 **Speculators 0.5** 发布与配套博文——本日后面有完整专题，这里只指路。

- 博文：`vllm.ai/blog/2026-05-28-speculators-v050`
- 屏幕大字：**6x better latency!**
- 图示对比 **No Spec FP16** vs **DFlash** vs **DFlash+FP8_Block** 的 median ITL（ms）随 RPS 变化；并示意 **Online Training** 数据流（Incoming Data Stream → Speculators → Target / Speculator）。

细节留给 Helen / Fynn。

---

## 5. vLLM-Omni v0.22.0 与 NVIDIA Cosmos 3

![vLLM-Omni v0.22.0 Day-0 支持 NVIDIA Cosmos 3](slides/06_vllm_omni_cosmos3.webp)

- 发布：`github.com/vllm-project/vllm-omni/releases/tag/v0.22.0`（与主线 **v0.22** 对齐，口播称「很高兴 Omni 跟上」）；
- 正好撞上 **NVIDIA Cosmos 3** world model 发布；
- X 上有一条用 **vLLM-Omni** 生成的完整演示视频（画面、视频、旁白语音均由 Omni 管线产出）：`x.com/vllm_project/status/2064013506882703421`；
- Cosmos 论文截图中，**vLLM** / **vLLM-Omni** 分别作为 Reasoner 推理与多模态生成侧的推理框架出现——对成立不到一年的 Omni 子项目是强验证。

OCR 可见发布说明要点（以屏幕为准）：Day-0 Cosmos 3（text/image/audio/video/action）；Robot serving（DreamZero + OpenPI realtime API）；更快的图像/视频/扩散模型支持；更广的量化与硬件；约 **339** commits / **124** contributors / **52** new（Omni 侧数字，以发布页为准）。

---

## 6. Native RL APIs 与 vime

![Native RL APIs in vLLM 博文](slides/07_native_rl_apis.webp)

博文：`vllm.ai/blog/2026-05-28-native-rl-apis`。

Michael 强调：Agentic / 工具调用 / coding harness 的训练几乎都走 **RL**；而 RL 里 **80%–90%** 算力往往花在**生成（rollout）**而非 trainer 更新。生成过程中还要在 **vLLM 仍在服务**时持续换权。因此引擎内建了原生 RL API，口播点名示意：

- `init weight transfer engine`
- `start weight update` / `update weights` / `finish weight update`
- 示例图：权重量化到 **FP8** 后再继续服务的在线路径

博客汇总了为何这些能力必须进引擎，以及在真实 RL 框架训练中的验证。

![vime：面向 LLM 的简单稳定高效 RL 框架](slides/08_vime_rl_framework.webp)

- 宣布博文：`vllm.ai/blog/2026-06-09-announcing-vime`
- 仓库：`github.com/vllm-project/vime`
- 命名呼应 Zhipu / Z.AI 的 **slime**（GLM 系常用 RL 框架）；**vime** 是在 slime 思路上、开到 **vLLM project** 下、并与 vLLM 深度绑定的分支/演进；
- 动机：slime 很强，但上游贡献门槛高；vLLM 侧希望社区能一起做实验，例如 **router replay** 等偏 on-policy 的高级特性；
- 目前人还不多——「想早期加入新项目」的好时机；请读博文并给仓库加星。

---

## 7. Nemotron 3 Ultra、DiffusionGemma、DeepSeek V4 Day 0→43

![Day-0 支持 NVIDIA Nemotron 3 Ultra](slides/09_nemotron3_ultra.webp)

- 博文：`vllm.ai/blog/2026-06-04-nemotron-3-ultra-vllm`
- 口播：高度期待的开源模型，精度对标 **Kimi K2.6**、**GLM 5.1**、**Qwen 3.5** 一类（专名以屏幕/博文为准）；
- 推理优化与 RL 细节见博文；RL 侧在 **NeMo RL** 中用 **vLLM** 做推理引擎，并在 **GB200** 等新硬件上跑通；
- 图表叙事：精度有竞争力的同时，吞吐可比同档智能模型快 **2×～5×**——硬件厂商更懂自家芯片上的调参。

![DiffusionGemma：首个在 vLLM 原生支持的 dLLM](slides/10_diffusion_gemma.webp)

- 博文：`vllm.ai/blog/2026-06-10-diffusion-gemma`
- Recipe：`recipes.vllm.ai/Google/diffusiongemma-26B-A4B-it`（屏幕路径；以页面为准）
- **首个**在 vLLM **原生**支持的 **diffusion LLM（dLLM）**；
- 实现踩在进行中的 **Model Runner V2** 上——口播称在 MRv2 里实现比塞进旧 V1 引擎「优雅得多」，也验证了新抽象；
- 范式不同于自回归：一次预测约 **256** tokens，再多步去噪/收敛；
- 性能口播：在 **H100**、**batch size 1** 下可超过 **1000 tokens/s**；仍输出文本，可做 coding 等任务。

![DeepSeek V4：Day 0 到 Day 43 性能演进](slides/11_deepseekv4_day0_43.webp)

- SemiAnalysis 通讯：`newsletter.semianalysis.com/p/deepseekv4-16t-day-0-to-day-43-performance`
- 动画/帧展示：同一模型、同一负载，开源栈（含 vLLM）在约一个半月内如何在 **NVIDIA 与 AMD** 硬件上把点移向「更高吞吐 × 更高交互性」象限；
- Michael：这是日常改软件「果子」的可视化——同一权重，软件更好就能跑得更开、更快。

---

## 8. vLLM v0.22 发布要点

![vLLM v0.22：459 commits / 230 contributors 要点双栏](slides/12_v022_highlights.webp)

屏幕大标题：**What's new in vLLM v0.22**  
副标题：🎉 **459** commits from **230** contributors, including **63** new contributors! 🎉

### Models, Spec Decode & Quantization（左栏）

- **DeepSeek V4 hardening**：独立 `deepseek_v4/` 模型包（#43004）；**NVFP4** fused MoE（#42209）；**sparse MLA** + fused kernel 重构（#43149, #43710）；ROCm 上 full + piecewise graph（#42604）
- **DSv4 MTP** 投机解码上 **ROCm**（#43385）：并发 1 时约 **+75% tok/s**，并发 8 时约 **+38%**（草案接受率约 **82.6%**；偏低并发特性）
- **Model Runner V2** 对 **Qwen3 dense** 默认开启（#39337）：oracle 在不支持特性时自动回退 MRv1；含 sleep-mode weight reload（#42673）、shared KV-cache layers（#35045）
- **Batch invariance** 更快：Cutlass linear 覆盖 FP8 与 NVFP4 → 端到端约 **1.29×** 延迟改善（#40408, #39912）；SM80 上 compile mode（#42456）
- Spec decode：**--custom-proposer-backend** 自带 drafter（#39487）；post-norm **EAGLE-3** + **peagle** speculators（#42764, #41826）
- 量化：**MXFP4** linear + compressed-tensors（#41664）；ModelOpt **NVFP4 W4A16** fused MoE（#42566）；AutoRound W4A16（#39778）；Quark NVFP4 checkpoints（#35859）
- 新模型：**MiniCPM-V 4.6**、**InternS2 Preview**、**OpenVLA**；**Cohere MoE**
- ViT CUDA graphs 扩展：Qwen2-VL / Qwen3.5 / Step3-VL

### Serving, API, Hardware & Build（右栏）

- 实验性 **Rust frontend**（#40848, #43283）：`VLLM_USE_RUST_FRONTEND=1`；DP Supervisor 增加 `/health`+`/readyz` 与优雅 DP 关停（#40841）
- **Multi-tier KV cache offloading**（#40020）：可插拔二级存储——filesystem（#41735）；Mooncake SSD offloading on **GB200**（#42689）
- Perf：消除 GPU↔CPU sync（#41429, #42347）；TRITON_MLA decode 的 **FULL CUDA graph**（#42885）
- **Blackwell SM120/121**（DGX Spark、RTX Pro 6000）：FlashInfer NVFP4 fused MoE + FP4 GEMM（#40082）；per-tensor FP8 CUTLASS（#41215）
- API：`thinking_token_budget`（#42116）；`reasoning_effort` → `enable_thinking`（#43401）；`/v2` 端点 API-key 鉴权（#42594）
- LoRA：MoE LoRA 的 one-shot Triton；同时 2D & 3D MoE adapters
- Ops：非 root 的 `vllm-openai` Docker（#40275）；CUDA 12.9 wheels on manylinux_2_28（#41668）
- ⚠ 弃用：MoE/linear 相关 env → `--moe-backend` / `--linear-backend`（#43148）；旧 `get_tokenizer` 路径移除（#35024）

### 口播补充（对齐屏幕）

- DSv4 硬化大量落在本版，尤其 **AMD / ROCm** 上的投机解码、CUDA graph、竞争力对齐 CUDA；
- MRv2 先从 **Qwen3 dense** 默认开启，逐步扩大默认面，让 CI 与用户「实战加压」；
- Rust frontend 是**长线**工程：今日 Python 前端承担 tokenize/detokenize、tool/reasoning 解析、多模态预处理；大规模并发下常需复制多个 API server。迁到 Rust 是为了单线程更快、并做更原生的线程并行，缓解 CPU 瓶颈——请在简单 text-in/text-out 场景试用并反馈；
- KV offload 不止 CPU / 跨实例，还面向 **文件系统 / SSD / 甚至数据库** 等二级存储；
- 社区催得很紧的 **Blackwell RTX**（SM120/121：DGX Spark、RTX 5090、RTX Pro 6000）量化内核矩阵在补；
- 若仍用旧 env 选 FlashInfer / linear kernel，请改用 CLI 的 `--moe-backend` / `--linear-backend`。

---

## 9. 工程 Spotlight：Masked MHA 加速 Sparse MLA

![Lightning topic：Accelerating sparse MLA via masked MHA](slides/13_spotlight_masked_mha_title.webp)

Saša / Michael 介绍：这是 Office Hours **第一期 Engineering Spotlight**。嘉宾 **Matt Bonanni**（vLLM Committer，Red Hat AI runtime 团队）。主题：用 **masked MHA** 加速 **sparse MLA**（DeepSeek 最新一代注意力路径上的工作，**仍在推进**，预计一两个 release 内可见）。

---

## 10. MLA 回顾：潜在 KV 与压缩比

![Multi-head Latent Attention 示意：hidden 16384 压到 512](slides/14_mla_overview.webp)

Matt：MLA 的关键词是 **latent**。

- 经典 **MHA**：hidden → 分别经 \(W_Q, W_K, W_V\) 得到 Q/K/V；
- **MLA**：仍有 \(W_Q\) 得到 Q；K/V 侧用单个 \(W_{KV}\) 投影到低维 **\(C_{KV}\)**——一份共享的 KV 表示；
- 数字（屏幕）：hidden dim **16384**，compressed dim **512**；
- KV cache 约缩小 **57×**（不是 64×）——因为图是**简化视图，忽略了 RoPE** 等必须特殊处理的部分；
- 完整计算图可视化工具（自荐）：`matthewbonanni.github.io/attn-viz`

---

## 11. 两种等价算 MLA：MHA-style vs MQA-style

![MHA-style 与 MQA-style 对照及 Prefill/Decode 选型](slides/15_mha_vs_mqa_style.webp)

推理时有两种**数学等价**的 MLA 计算路径：

| | **MHA-style** | **MQA-style** |
| --- | --- | --- |
| 做法 | 把 \(C_{KV}\) **上投影**成每头的 K、V，再按标准 per-head attention | 把 Q **压进 latent 空间**，直接在 \(C_{KV}\) 上 attend |
| QK 乘积维度 | head dim **128** | latent dim **512** |
| 代价/收益 | 更小 matmul；更多 memory traffic | 更大 matmul（约 **3.4× FLOPs**）；更少 memory traffic |

与 serving 的 **prefill / decode** 分工天然契合：

- **Prefill**（偏 compute-bound）→ 用 **MHA-style**（小 matmul，不怕多一点访存）；
- **Decode**（偏 memory/data-movement-bound）→ 用 **MQA-style**（多花一点 FLOPs 换大幅少访存）。

（口播纠正：投影片上某一处 \(W_{UK}/W_{UV}\) 标注有 typo。）

---

## 12. Sparse Attention（DeepSeek V3.2）与 Masked MHA

![Sparse Attention：top-k 选择与注意力 mask 可视化](slides/16_sparse_attention_dsv32.webp)

**DeepSeek V3.2** 在 MLA 上引入 **sparse attention**。直观例子：生成句子 *「vLLM is a fast and easy-to-use library for LLM inference and serving」* 时，当前 query 是 *serving*，未必需要 attend 到所有虚词；indexer 选出 **top-k** 重要 token，只在这些位置上算注意力，以省长上下文成本。

可视化（屏幕）：

- 左侧：\(C_{KV}\) 的行 = 各 token 的 latent 向量；decode 时只需 gather 少数行；
- 右侧：注意力 mask——最底一行是当前 decode query，只有少量格子被点亮；
- Prefill 不同：要算整张（因果）图，不能只把「少数 token」常驻 shared memory——某时刻仍会碰到几乎所有 token。

**现状与优化方向**（口播）：

- vLLM **当前**主要走 **MQA** 管线；
- 正在做的是补上 **MHA** 管线，并把 **top-k mask**（高效 **bit-packed**）喂进 MHA kernel，从而吃到 MHA 路径的 **compute 节省**——这就是 **masked MHA**。

---

## 13. 结果：三段管线与最高约 2×

![Sparse MLA：forward_mha vs forward_mqa 与三段 regime](slides/17_masked_mha_results.webp)

结果页（屏幕）：

- 上图：蓝线 **MHA（FA4, 192d）** vs 橙线 **MQA（FlashMLA, 576d）** 的纯 prefill 耗时随 seq_len；
- **中等 seq_len 带**里，MHA 可快到约 **2×**；
- 约在 **7740** tokens 附近出现 break-even，更长后 MQA 更好；
- 极短端约 **136** tokens 还有另一阈值——但可用第二项优化忽略：当 seq 短到 **top-k 已覆盖全部 token**（DeepSeek V3.2 的 top-k 约 **2048**）时，直接跑 **dense MHA**，不必上 mask。

因此 MLA/sparse 路径拆成三段：

| Regime | 条件（屏幕） | 做法 |
| --- | --- | --- |
| **DENSE MHA** | `seq < topk`（例 topk≈2048） | 每个 token 已在 top-k → 无 mask |
| **MASKED MHA** | `topk < seq < ~8192` | FA4 + 来自 top-k 的 block-sparse mask |
| **SPARSE MQA** | `seq > ~8192` | gather top-k latents（decode 友好路径） |

Matt：高层面介绍，**下一两个 release** 应能在主线看到。Michael：给后续 Spotlight 立了高标准。

---

## 14. 专题交接：What's New in Speculators

![Today's special topic：What's New in Speculators](slides/18_speculators_topic_title.webp)

**Helen Zhao** 与 **Fynn Schmitt-Ulms**（均为 Speculators Maintainer）上场。Helen 开玩笑：感谢大家选择 Office Hours 而不是世界杯；为配得上这份牺牲，两人要做一件「疯狂」的事——**Fynn 现场 kick off 训练一个 Qwen3-8B DFlash 模型**，讲完再看效果。

### 开场即启动训练（稍后详解）

![现场 kickoff：左侧 torchrun 训练 DFlash，右侧 vLLM 数据生成服务](slides/38_demo_train_kickoff.webp)

Fynn 共享屏幕：右侧已有 **vLLM** 实例做数据生成；左侧用 `torchrun` 拉起训练（命令可见 `--speculator-type dflash`、`--verifier-name-or-path Qwen/Qwen3-8B`、`--vllm-endpoint`、`--logger trackio` 等，OCR 有噪声，**以屏幕为准**）。训练先在后台跑，讲完再回来。

---

## 15. 投机解码入门：无损加速

![Vanilla Decoding 与 Speculative Decoding 对照示意](slides/19_vanilla_vs_spec_decoding.webp)

![投机解码三条要点](slides/20_spec_decoding_intro_bullets.webp)

Helen：量化、稀疏化等多数优化会在质量与速度间折中；**投机解码（speculative decoding）特别在于完全无损**。

屏幕三条：

- 用 **draft model（speculator，小模型）** 提议 tokens；
- **大 base / verifier** 用**一次** forward **验证**这些提议；
- 在数学上保证与原模型**相同质量**的前提下加速。

示意：Vanilla 下生成 3 个 token 要 3 次昂贵 forward；投机下 draft 先起草 3 个，verifier 一次验证——只接受「至少同样自信」的 token（示意里 *piece of* 通过，对 *pi* 不够自信则自行生成 *cake*）。理论上可接近 draft 长度倍的加速（口播「最多约 3×」对应该示意的 3-token 起草）。

![Drafter 吃 verifier hidden states 而非原始 token](slides/21_drafter_hidden_states.webp)

关键突破：现代 drafter **不直接吃原始 token**，而是吃 **verifier 的 hidden states**，学习其「内部想法」。较老的 **EAGLE-3** 仍自回归地多步起草；较新的 **P-Eagle / DFlash** 可去掉这部分逐步起草成本。

---

## 16. Speculators 库：Train / Convert / Evaluate / Serve

![speculators 仓库与四大能力](slides/22_speculators_repo.webp)

仓库：https://github.com/vllm-project/speculators  

统一库，覆盖：

- **Train** 自己的 draft
- **Convert** 已有模型到可服务格式
- **Evaluate**
- **Serve**——且保证库训出的模型可直接在 **vLLM** 中服务

![Updates 总览](slides/23_updates_overview.webp)

本日更新清单（屏幕）：

- Response regeneration
- New algorithms：**DFlash** / **P-Eagle** / **MTP**
- Evaluation
- Documentation
- Hidden states extraction（新系统；Online / Offline / Hybrid）
- Demo

---

## 17. Response Regeneration：对齐目标模型分布

![Response Regeneration 命令与文档链接](slides/24_response_regeneration.webp)

文档：https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/response_regeneration/

问题：训练 drafter 时，希望数据匹配**目标模型真实输出分布**；但公开数据（如 Magpie、Alpaca 一类）常混有**别的模型**的回复 → 分布错位 → 接受率受损。

做法：对数据集 + 目标模型，拉起 **vLLM**，只用原始 user prompt，让目标模型**重新生成**回复，再拿去训 draft。

屏幕命令示意：

```bash
./scripts/response_regeneration/run_all.sh \
  --model "meta-llama/Llama-3.3-70B-Instruct" \
  --dataset magpie \
  --limit 1000
```

（模型名以屏幕/文档为准；OCR 可能把 70B 识别成 7@B。）

---

## 18. EAGLE-3

![EAGLE-3 结构与自回归起草](slides/25_eagle3.webp)

- 输入：目标模型 **3 层** hidden states（拼接并嵌入）+ token embeddings；
- 轻量 decoder + LM head → draft logits；
- **完全自回归**：token1 → 喂回 → token2 → …，再由 target 一次验证；
- 论文：Li et al. 2025，https://arxiv.org/abs/2503.01840
- Speculators / Red Hat 已有一批训好的权重，见 Hugging Face collection（后文链接）。

Helen：这是库里目前最成熟的算法路径之一。

---

## 19. P-Eagle：并行预测与 COD sampling

![P-Eagle：并行多 token 预测与 COD](slides/26_peagle.webp)

- 继承 EAGLE-3 架构，但改为 **parallel prediction**——一次 forward 出多个 draft token，消除 EAGLE-3「起草 K 个就要 K 次逐步 forward」的成本；
- 挑战：位置 >0 时没有真实的前序 draft token / hidden；用**可学习的共享 hidden** 填补；
- 容量：EAGLE-3 常 **1 层**；P-Eagle 因缺上下文而用**更深**的 drafter；
- 内存：并行预测随序列爆炸 → **Conditional Drop-Token（COD）sampling**：depth 0 保留全部位置，更深位置按比例丢弃（口播例：depth1 留约 70%，再约 49%…），并设 **minimum floor** 以免学不动；
- 论文：Hui et al. 2026，https://arxiv.org/abs/2602.01469
- 训出的 P-Eagle **可直接在 vLLM 服务**。

---

## 20. DFlash：块扩散起草与速度图

![DFlash：轻量块扩散一次起草整块](slides/27_dflash.webp)

- 架构上最「不像」EAGLE 系：用轻量 **block diffusion** 模型，**一次 parallel forward** 起草**整块** tokens；
- **双向注意力**：块内位置可同时看见 verifier hidden 与块内彼此（训练时）；
- 内存：若对训练序列每个位置都预测一块会爆 → **随机采样 anchor positions**，只在这些锚点上填块；
- 论文：Chen et al. 2026，https://arxiv.org/abs/2602.06036
- 已训示例（口播）：**Gemma 4 30B** 与 **Qwen3-8B** 的 DFlash（专名以屏幕/HF 为准）——欢迎试用反馈。

![Qwen3-8B：DFlash 与 DFlash+量化的 ITL/吞吐曲线](slides/28_dflash_speedup_charts.webp)

Helen 展示 **Qwen3-8B** 曲线：

- 左：Base vs DFlash 的 inter-token latency / 吞吐关系——ITL 下降，约 **2×～3×** 加速（相对较小的 8B 量级）；
- 右：再叠 **FP8-Dynamic + DFlash**（深红）——投机与量化**正交**，可叠加更多加速。

这与开场博文「6x better latency」同一叙事族（具体倍数依赖模型、量化与负载，**以图为准**）。

---

## 21. Fast MTP：只微调 MTP 头

![Fast MTP：冻结主体只训 MTP 头](slides/29_fast_mtp.webp)

- 新模型如 **Qwen3-Next / Qwen3.5** 常**自带 MTP（multi-token prediction）头**；
- Speculators 提供：在模型自生成回复或领域数据上 **只微调 MTP 头**（通常 **<3%** 参数），主体冻结；
- 损失：对更远位置的 token 用**指数衰减加权**的 cross-entropy；
- 流程：**convert** 原生 MTP → speculator 格式 → fine-tune → **stitch** 回可服务权重；
- 若模型已有 MTP 头，这是**最低成本**入手投机解码的路径。

---

## 22. GuideLLM 评测套件与文档

![GuideLLM-based Evaluation 入口命令](slides/30_guidellm_evaluation.webp)

文档：https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/evaluating_performance/

统一评测：

- 直连 vLLM OpenAI 兼容 endpoint；
- **per-position acceptance rate**——看 drafter 在哪些位置强、哪里掉链；
- 完整 sweep：用 **GuideLLM**，覆盖库提供的约 **9** 个评价子集；自动估计合适输出长度，扫并发，收集 latency / throughput / TTFT / ITL；
- 可视化：可叠加多版本对比、成对 speedup——前面的曲线即由此生成。

屏幕示意：

```bash
python evaluate.py sweep --target http://localhost:8000/v1
```

![Speculators 文档站点](slides/31_documentation.webp)

文档站：https://docs.vllm.ai/projects/speculators  

Helen：投入大量文档——各算法说明、**algorithm decision guide**、约 **8** 篇分步教程（online/offline 训练、response regeneration、evaluation、vLLM serving），并带**耗时估计**。无论贡献还是上手，都建议从文档站开始。

---

## 23. vLLM Hidden States Extraction

![假 EAGLE-3 + KV cache 充当 hidden states 暂存](slides/32_hidden_states_extraction.webp)

Fynn：多数现代算法训练需要 **verifier hidden states**。旧路径用 Transformers 现场抽，又慢又难扩。目标：让 **vLLM 本身**高效吐出 hidden，并接入训练。

设计约束：hidden **很大**（显存）、不能严重阻塞已 compile 的 vLLM 服务进程。

方案要点（口播 + 架构图）：

1. **假装在服务一个投机解码模型**（图上的 dummy / fake **EAGLE-3**）：复用 vLLM 已有的 spec-decode 路径，让 hidden 按既有通道送进「假模型」；
2. 假模型**不**在 forward 里同步写盘（会阻塞），而是把 hidden **写入自己的 KV cache 层**——借用 PagedAttention 的前缀/分页记账，处理多请求、前缀缓存命中等与 KV 类似的生命周期；
3. 再借用 **KV cache connector**（本为 PD 分离 / 卸到磁盘设计）把「藏在 KV 里的 hidden」高效搬到训练进程可读的位置（盘或共享介质）。

该系统数月前落地，并解锁了下一节的 **online training** 等工作流。

---

## 24. Online / Offline / Hybrid 训练

![Online 与 Offline 训练数据路径对照](slides/33_online_offline_hybrid.webp)

两种经典做法：

| | **Offline** | **Online** |
| --- | --- | --- |
| 流程 | 先批量生成 hidden → 全部落盘 → 再训练 | 训练循环中按需把文本打到 vLLM → 当场取 hidden |
| 优点 | 简单；数据可反复复用做实验 | 不必为每个模型/数据集囤 **数十 TB** 级 hidden |
| 缺点 | 存储与数据管理爆炸 | 依赖稳定的 hidden extraction 与服务容量 |

Speculators：**两者都支持**，数据格式尽量统一；并支持 **Hybrid**——在线生成的 hidden 可顺便落盘，第二 epoch 直接读缓存，不必再打 vLLM。

---

## 25. Live Demo：25 分钟训出 Qwen3-8B DFlash 并服务

![Demo 标题页](slides/34_demo_title.webp)

回到开场 kickoff 的作业。Fynn 展示：

### 训练仍在跑

- 左：训练日志（loss、**per-position accuracy** 等）；
- 右：vLLM 以 **data parallel 2** 在线吐 hidden；
- 命令要点：`torchrun` + **FSDP**、2 GPU、checkpoint 目录、`--logger trackio`、`--speculator-type dflash`、指向 Qwen3-8B verifier 与 vLLM endpoint（细节以屏幕为准）。

### Trackio 曲线

![Trackio：训练/验证 accuracy 与 loss](slides/39_demo_trackio_dashboard.webp)

- 刷新 Trackio 看 **Qwen3** demo run：平均 accuracy、per-position accuracy 上升，loss 下降；validation 同向；
- 规模诚实说明：约 **5k** samples、只跑约 **20 分钟**——会过拟合，不是 SOTA，但足以现场验证管线。

### 存盘与自动识别的 serve

训练收尾后目录中有各 epoch checkpoint，以及指向最佳 epoch 的 **`checkpoint-best` symlink**（本场最佳为 **epoch 3**）。

![vLLM serve 基座 Qwen3-8B](slides/40_demo_serve_base.webp)

并排启动：

1. 只服务基座 **Qwen3-8B**；
2. 服务刚训好的 speculator checkpoint（经 symlink）。

关键体验点：serve **不必**手写一堆 speculative 参数——Speculators 写入的 **custom config** 让 vLLM **自动识别**「这是投机模型 + 对应 verifier」，加载 drafter 与 verifier 一起服务。

### 并排 benchmark

![简易 speculative decoding benchmark：Model Configuration 弹窗（尚未出结果）](slides/41_demo_speedup_chart.webp)

![基座与投机模型并排生成](slides/42_demo_side_by_side.webp)

![接受率与吞吐对比读数](slides/43_demo_acceptance_metrics.webp)

简易 benchmark 同 prompt 并排跑。现场观察：

- 屏幕左侧读数：端到端延迟加速 **1.1x**（另一帧 **1.2x** @ 1281 tokens），吞吐加速 **1.1x**，单 token 延迟加速 **0.9x**（这一项反而略慢）；
- **Acceptance rate 很差**：一帧 **10.3%**，另一帧 **9.4%**——短训预期内。这里的 **10.3%** 是接受率，不是加速比；
- Takeaway：这不是最好的模型，但是 **Office Hours 现场约 25 分钟**就能造出来的模型；按教程正经多数据、针对性 fine-tune，常见可到 **2×～3×**，且「已有约 10% 也已经很值」。

---

## 26. 参与 Speculators 与社区 CTA

![Learn More and Get Involved](slides/35_learn_more_get_involved.webp)

- Speculators repo：https://github.com/vllm-project/speculators/
- Slack：`#sig-spec-decode`、`#speculators`
- **新**：SIG meeting **每周四 15:30 ET**
- HF Collection：https://huggingface.co/collections/RedHatAI/speculator-models

![Get involved with the vLLM Community](slides/36_community_cta.webp)

标准号召：审 PR / 聊 RFC / good first issue；录播邮件反馈；加入 `slack.vllm.ai`；Red Hat 招聘 vLLM 工程师。

![Thank you：两周后再见](slides/37_thank_you.webp)

收尾页列出 Michael、Saša、Fynn、Helen、Matt。下期预告在议程页：**June 25 — vLLM Semantic Router**。

---

## 27. Q&A 全记录

约 **55:18** 起。问答进行时屏幕停在 Thank you 页，故**不**另贴「伪问答截图」；内容完全来自口播。

Michael：本场是他「很喜欢的一期之一」——介绍、深度、live demo（含指标）都到位，且几乎卡点结束。欢迎继续提问。

### Q1. 能否与 XGrammar 等结构化输出 / 约束解码合用？

提问者想确认：speculator 是否也能在 **约束输出**（如 **XGrammar**）下工作。

**Michael** 回答：

- 与 **structured outputs / guided decoding** 总体**兼容**；XGrammar 只是后端之一，还有 **llguidance** 等；
- 提问者可能想到的「**jump decoding**」：若文法极严（几乎只能出 `{`、`"`、`,`、换行等），可直接「跳着」填 token——那是**另一条正交线**，vLLM **尚未**实现；最近有人尝试用草稿 PR 做，因为它本身也可视为一种**无模型**的投机（类似 suffix / n-gram decoding）；
- 顾虑：同一文法下往往有多条合法 tokenization（例如单独的 `}` vs `},\n` 合成一个 token），选不同切分会改变**后续**模型行为；投机解码的原则是**跟随参考模型行为**，因此对「替模型选 token」很谨慎；
- 结论：日常「grammar 约束 + speculative decoding」在 vLLM 里**可以一起用**；jump decoding 仍待探索，他会再看那份 draft PR。

### 收场

Saša 提醒世界杯赛程；Michael 致谢 Helen、Fynn、Matt、Saša，与大家约两周后再见（「不论你叫 football 还是 soccer」）。

---

## 28. 工程经验

1. **投机解码与量化正交**：DFlash 曲线上再叠 FP8，ITL 可继续降；组合优化往往比单点技巧更值钱。
2. **训练数据必须像目标模型**：公开 SFT 数据常是「别人家的回复」——**Response Regeneration** 用目标模型重写 answer，是接受率的基础卫生措施。
3. **算法选型看起草方式**：EAGLE-3 稳但逐步起草；P-Eagle 并行起草换更深/COD；DFlash 用扩散整块起草；已有 MTP 头则 **Fast MTP** 最省事。
4. **Hidden states 是训练瓶颈**：体积大、要记账、不能堵服务——用「假 spec 模型 + KV 当暂存 + KV connector 搬出」把训练接到 vLLM 服务路径上。
5. **Online 默认、Offline 可复用、Hybrid 折中**：避免每个实验囤几十 TB；第二 epoch 可吃缓存。
6. **Serve 配置写进模型**：好的 speculator 产物应让 vLLM **自动识别** verifier/drafter，而不是每次手填一长串 flag。
7. **Sparse MLA 要分 regime**：短 → dense MHA；中 → masked MHA；长 → sparse MQA；break-even 随 kernel/硬件变，需要实测（屏幕约 7.7k / 8k 量级）。
8. **MRv2 / Rust frontend / 多级 KV offload** 都是「先小范围默认、再扩大」的长线：提前在简单负载上试用，比等全量默认日再报 bug 更有用。
9. **现场 25 分钟模型只证明管线**：接受率差是预期；真正收益来自更多数据、领域对齐与足够 step。
10. **Structured output + spec decode**：先保证兼容；「文法跳解码」会碰参考分布，需单独设计。

---

## 29. 数字核对与口播勘误

**说明**：自动字幕有滑窗重复与专名幻觉；笔记语义以 **官方 37 页幻灯片 + 校正后口播 + 现场 demo 画面** 为准。幻灯片由 Google Slides 导出 PDF 再放大至 **1920×1080**；demo 帧来自 **1280×720** 源视频全幅放大，**未左右裁切**。问答时段未另嵌收尾页冒充问答画面。

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易混 |
| --- | --- | --- |
| 本场时长 | ffprobe **3588.13 s** ≈ **59:48** | 描述写约 59:49 |
| GitHub stars | 投影片 **82K+** | 口播「over 80,000」 |
| v0.22 规模 | **459** commits / **230** contributors / **63** new | 一致 |
| DSv4 MTP@ROCm | c=1 **+75%**；c=8 **+38%**；接受率 **82.6%** | 听写可能吞数字 |
| Batch inv. | Cutlass FP8/NVFP4 → **1.29×** E2E | 「1.29x」 |
| MLA 压缩 | 16384→512，约 **57×**（非 64×，因 RoPE 等） | 「57 times」 |
| MQA vs MHA FLOPs | QK 维 512 vs 128 → 约 **3.4× FLOPs** | 「3.4 times」 |
| Masked MHA | 中等 seq 最高约 **2×**；break-even ~**7740**；dense 阈值 ~**136**；top-k ~**2048** | 「7740」「136」 |
| DiffusionGemma | H100 BS1 **>1000 tok/s**；每步 ~**256** tokens | 「over a thousand」 |
| RL 算力 | 生成约占 **80–90%** | 一致 |
| DFlash 现场 | ~**5k** samples、~**20–25 min**、best **epoch 3**；现场加速约 **10%** 量级 | 「25 minutes」「10%」 |
| 正经训练加速 | 常看 **2×～3×**（领域对齐时） | 「two to three x」 |
| 博文延迟标语 | **6x better latency** | 与具体曲线负载有关 |
| P-Eagle COD | 口播例 depth1 ~70% 再平方衰减 | 「70%」「49%」 |
| MTP 头占比 | 通常 **<3%** 参数 | 「less than 3%」 |
| 评测子集 | 约 **9** 个 GuideLLM subsets | 「nine」 |
| 教程数 | 约 **8** 篇 | 「eight」 |
| SIG | 周四 **3:30pm ET** | 一致 |
| 专名 | **Fynn** / **Helen** / **Matt Bonanni** / **Saša** | Finn/Sasha/Matthew 等 |

不确定或 OCR 模糊处（demo 终端命令换行、HF 模型全名、Meetup 地图细节）一律标 **「以屏幕为准」**，不编造。

---

## 30. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=FfaBFddcj_4 |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/146fadQKacCEBnVmCRwPPFS-OXu34yoyvDGCVyWjhg7o/ |
| Speculators v0.5 博文 | https://vllm.ai/blog/2026-05-28-speculators-v050 |
| Speculators 仓库 | https://github.com/vllm-project/speculators |
| Speculators 文档 | https://docs.vllm.ai/projects/speculators |
| Response Regeneration 教程 | https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/response_regeneration/ |
| Evaluation 教程 | https://docs.vllm.ai/projects/speculators/en/latest/user_guide/tutorials/evaluating_performance/ |
| HF Speculator 合集 | https://huggingface.co/collections/RedHatAI/speculator-models |
| Native RL APIs | https://vllm.ai/blog/2026-05-28-native-rl-apis |
| vime 宣布 | https://vllm.ai/blog/2026-06-09-announcing-vime |
| vime 仓库 | https://github.com/vllm-project/vime |
| Nemotron 3 Ultra | https://vllm.ai/blog/2026-06-04-nemotron-3-ultra-vllm |
| DiffusionGemma | https://vllm.ai/blog/2026-06-10-diffusion-gemma |
| DeepSeek V4 Day0–43 | https://newsletter.semianalysis.com/p/deepseekv4-16t-day-0-to-day-43-performance |
| vLLM-Omni v0.22.0 | https://github.com/vllm-project/vllm-omni/releases/tag/v0.22.0 |
| Omni Cosmos 演示帖 | https://x.com/vllm_project/status/2064013506882703421 |
| Matt 注意力可视化 | https://matthewbonanni.github.io/attn-viz |
| EAGLE-3 论文 | https://arxiv.org/abs/2503.01840 |
| P-Eagle 论文 | https://arxiv.org/abs/2602.01469 |
| DFlash 论文 | https://arxiv.org/abs/2602.06036 |
| 报名 Office Hours | https://red.ht/office-hours |

---

## 31. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–03:13 | vLLM 定位、治理、生态与 recipes |
| 03:13–12:39 | 近两周：Speculators 0.5、Omni+Cosmos、RL APIs、vime、Nemotron、DiffusionGemma、DSv4 Day0–43 |
| 12:39–18:26 | **v0.22** 双栏要点与 Rust frontend / KV offload / Blackwell / API 弃用说明 |
| 18:26–27:06 | **Matt**：MLA → MHA/MQA-style → sparse → masked MHA 三段 regime |
| 27:06–28:30 | Helen/Fynn 登场并 **kickoff** DFlash 训练 |
| 28:30–41:20 | 投机解码基础、Speculators 库、Regeneration、EAGLE-3、P-Eagle、DFlash、MTP、评测与文档 |
| 41:20–48:10 | Hidden states extraction；Online/Offline/Hybrid |
| 48:10–55:18 | Live demo：Trackio、checkpoint-best、自动 serve、并排 benchmark |
| 55:18–59:48 | Q&A（XGrammar / structured outputs）与收束 |

---

*整理说明：本笔记仅覆盖播放列表第 10 集（用户 1–51 中的第 10 集）Office Hours #51。字幕来源为 YouTube 英文自动字幕（yt-dlp）。*
