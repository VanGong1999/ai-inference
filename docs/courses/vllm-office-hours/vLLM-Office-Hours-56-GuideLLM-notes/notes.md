# vLLM Office Hours #56｜GuideLLM v0.7：Benchmarking Reasoning and Agentic Traces（2026-08-20）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与双周节奏、Michael 的 **vLLM 项目更新**（**Qwen3.8** Day-0、**Decode Context Parallelism**、**Adaptive Verification / DSpark**、vLLM Conference、**v0.27**）、两个 Lightning Topic（**Agentic API** 跑 Codex / Claude Code；**Speculators** v0.6 / v0.7 与 HF 模型合集），以及 Samuel Monson / Jared O'Connell 专题：**GuideLLM v0.7.0+** 的性能基准概念、架构与 CLI、agentic workload（多轮 / tool calling / sub-agent / **trace replay**）、发布史与路线图，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #56] - GuideLLM v0.7: Benchmarking Reasoning and Agentic Traces - August 20, 2026** |
| 视频 | https://www.youtube.com/watch?v=dQAByb7N5QQ |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 6** 集；用户 1–51 范围中的 **第 6** 集） |
| 时长 | **约 57:39**（本地 `ffprobe` **3458.75 s**；源片 **1920×1080**） |
| 上传日期 | **2026-08-24**（YouTube `upload_date` **20260824**；场次日期 **August 20, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Saša Zelenović**（Sr. Manager, Tech Marketing, Red Hat AI）；**Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**） |
| Lightning 1 | **Francisco Javier Arceo**（Sr. Principal Software Engineer, Red Hat AI）· **Tun Jian Tan（TJ）**（Principal Engineer, Embedded LLM）——**Agentic API** |
| Lightning 2 | **Rahul Tuli**（ML Software Engineer, Red Hat AI · Speculators co-maintainer） |
| 专题主讲 | **Samuel Monson**（Sr. Software Engineer, Red Hat AI）· **Jared O'Connell**（Software Engineer, Red Hat AI）——**GuideLLM** |
| 官方投影片（Office Hours 总 deck） | [Google Slides](https://docs.google.com/presentation/d/1GdxjSmHvwM-X6sylRrbHo9-0UYQOSpJMNvhxqFUXZSY)（导出 PDF **47** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| GuideLLM 仓库 / 文档 | https://github.com/vllm-project/guidellm · https://vllm-project.github.io/guidellm |
| Speculators 合集 | https://huggingface.co/collections/RedHatAI/speculator-models |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 03:06 | What's new in the vLLM community over the past two weeks |
| 12:02 | vLLM v0.27 release |
| 15:50 | Lightning topic: Codex and Claude Code CLIs with vLLM |
| 22:40 | Lightning topic: Speculators update |
| 33:33 | GuideLLM v0.7.0 deep dive |
| 50:45 | Q&A |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en`，已转 `srt`；约 **489 KB** VTT）。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**GuideLLM**→guide LLM / guttalm / GLM / GDOL、**Qwen**→Quen、**Kimi**→Kimmy、**DFlash**→Dlash、**P-EAGLE**→Pagle、**Mooncake**→Moonake、**WEKA**→WA、**OTel**→hotel、**Saša Zelenović**→Zalanovich、**Rahul Tuli**→Tudi、**Codex / Claude Code**→codeex / cloud code 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。Francisco 的 Agentic API 专题页与部分 live demo 为源视频 **1920×1080** 全幅帧（右侧常含讲者摄像头小窗）。Q&A 不以结尾「Keep building with us」收尾页凑数。

**范围**：仅本集 Office Hours **#56**。不含后续 Sep 3「vLLM-Omni Update & Demos」正文。

---

## 目录

1. [开场：第 56 场与三话题议程](#1-开场第-56-场与三话题议程)
2. [近两周预告与生态速览](#2-近两周预告与生态速览)
3. [Qwen3.8 Day-0 与相关博客](#3-qwen38-day-0-与相关博客)
4. [Decode Context Parallelism](#4-decode-context-parallelism)
5. [Adaptive Verification 与 DSpark](#5-adaptive-verification-与-dspark)
6. [vLLM Conference](#6-vllm-conference)
7. [vLLM v0.27 发布要点](#7-vllm-v027-发布要点)
8. [Lightning：Agentic API 跑 Codex / Claude Code](#8-lightningagentic-api-跑-codex--claude-code)
9. [Lightning：Speculators v0.6 / v0.7 更新](#9-lightningspeculators-v06--v07-更新)
10. [专题交接：GuideLLM 议程](#10-专题交接guidellm-议程)
11. [性能基准：用户视角的延迟与吞吐](#11-性能基准用户视角的延迟与吞吐)
12. [请求模式与数据集](#12-请求模式与数据集)
13. [GuideLLM 是什么：用例与架构](#13-guidellm-是什么用例与架构)
14. [CLI、demo 与 YAML Run Config](#14-clidemo-与-yaml-run-config)
15. [Agentic Workloads：多轮、工具、子代理与 Trace](#15-agentic-workloads多轮工具子代理与-trace)
16. [发布史、路线图与 HTML 预览](#16-发布史路线图与-html-预览)
17. [Q&A 全记录](#17-qa-全记录)
18. [工程经验](#18-工程经验)
19. [数字核对与口播勘误](#19-数字核对与口播勘误)
20. [本场关键链接速查](#20-本场关键链接速查)

---

## 1. 开场：第 56 场与三话题议程

![Office Hours 56 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：这是第 **56** 场 Office Hours，他自己都觉得「很难相信已经做了 56 场」。同场主持 **Michael Goin**——除一场外几乎每场都在；身份是 Red Hat AI **Sr. Principal Engineer**，也是 **vLLM Core Maintainer**。Saša 开玩笑说「推理方面没有 Michael 答不上的问题」，并鼓励大家随时在聊天里提问、举手发言；末尾有专门 Q&A，也可以拖堂到下一小时。

本场是首次 **三个专题并排**：

1. **项目更新**：近两周社区 + **v0.27**
2. **Lightning Topic 1**（约 5 分钟）：用 **vLLM + 开源权重模型** 跑 **Codex** 与 **Claude Code** CLI（**Agentic API**）
3. **Lightning Topic 2**（约 5 分钟）：**Speculators** 项目更新
4. **Special topic**（约 20–30 分钟）：**GuideLLM v0.7**——推理基准、reasoning、tool calling、**agentic traces**

欢迎自荐演讲：走 **slack.vllm.ai** 找 Saša / Michael。也会根据听众想学的主题去约嘉宾（Nvidia、Meta、Hugging Face、AMD、Intel 等社区合作方）。

录制会上传 YouTube；投影片公开，已链进视频描述，Michael 也在聊天里发了链接。


---

## 2. 近两周预告与生态速览

![近两周更新与后续场次](slides/02_whats_new_upcoming.webp)

Michael 接手后先列本场覆盖的项目更新清单：

- **Qwen3.8**
- **Decode Context Parallelism**
- **Adaptive Verification**
- **vLLM Conference**
- **vLLM v0.27** 发布

右侧日历：

| 日期 | 场次 |
| --- | --- |
| **Today（Aug 20）** | GuideLLM v0.7.0：benchmarking reasoning / tool calling / agentic traces + Speculators update |
| **Sep 3** | **vLLM-Omni** Update & Demos |

Saša 在开场也预告：两周后讲 multimodal 的 **vLLM Omni**，并在排 **semantic routing** 专场。报名入口与往期录像按钮在投影片底部。

![vLLM 生态总览](slides/03_vllm_ecosystem.webp)

若不熟悉 vLLM：它是最受欢迎的开源 LLM 推理引擎，**Apache 2.0**，托管于 **PyTorch Foundation**。投影片上的量级（以屏幕为准）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **89K+** |
| PRs / 月 | **2,500+** |
| 每日部署 GPU 小时 | **20M+** |
| slack.vllm.ai 成员 | **15K+** |
| recipes.vllm.ai 部署指南 | **160+** |
| 贡献者 | **3,200+**，来自 **50+** 家主要公司 |

两行入门：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8
```

生态不止推理服务器本身：投影片点名 **LLM Compressor**、**Recipes**、**vLLM Semantic Router**、**compressed-tensors**、**agentic-api**、以及今天会讲的 **GuideLLM**、**Speculators**、**vLLM-Omni**、**llm-d** 等。硬件后端「十几家以上」、模型架构「**200+**」。Michael 补充：社区非常活跃，PRs / issues 量巨大，「大家的 AI agents」也在贡献——团队在努力扩容消化。

---

## 3. Qwen3.8 Day-0 与相关博客

![Qwen3.8 Day-0 博客页](slides/04_qwen38_day0.webp)

近一周左右 Qwen 发布 frontier 级模型。vLLM **Day-0** 支持最大档 **Qwen3.8-2.4T-A95B**（约 **2.4 万亿**参数）。相关链接（投影片）：

- https://vllm.ai/blog/qwen3.8
- https://vllm.ai/blog/qwen35-25k-tps（更早一篇，Nvidia 侧围绕 **Qwen3.5** ~**400B** 的优化；架构与 Qwen3.x 相近，许多优化可迁移）

口播要点：

- 在 **Grace Blackwell GB200** 上，Qwen3.5 相关工作曾做到约 **25k tokens/s per GPU** 量级（以博客/屏幕为准）。
- 想搞清如何高效跑这套架构，博客里有大量细节，包括 **disaggregated** 服务：独立 **prefill / decode** workers，在长 **agentic** 任务上扩容。

---

## 4. Decode Context Parallelism

![Decode Context Parallelism 博客页](slides/05_decode_context_parallelism.webp)

博客：https://vllm.ai/blog/decode-context-parallelism

**DCP** 在 vLLM 里已有一段时间，最初由 **Moonshot / Kimi** 团队在 **Kimi K2** 时期贡献；社区之后把它**泛化**——不只服务 **MLA**（DeepSeek / Kimi），也覆盖 **GQA** 及多数 attention。

**问题**：decode 阶段若只有很少 attention heads，做 **tensor parallelism（TP）** 通常按 heads 切分。MLA 可能只有 **1** 个 head，激进 GQA 可能只有 **4** 个——继续加 TP rank 就要**复制 heads**，从而**复制 KV cache**，浪费本可用来存更长上下文 / 更大 batch 的显存。

**做法**：对 attention（尤其 decode）做 **decode context parallelism**。口播例子：MLA 模型 **TP8** 时改用 DCP，可得到约 **8×** 的 KV cache 空间，同时仍保留 TP 部署想要的低延迟。

**相关**：vLLM 已有 **prefill context parallelism（PCP）**，并在继续通用化——偏 prefill 侧加速。大模型 × 多 GPU 时这是关键吞吐优化；细节以博客为准。

---

## 5. Adaptive Verification 与 DSpark

![Adaptive Verification / DSpark 博客页](slides/06_adaptive_verification_dspark.webp)

博客：https://vllm.ai/blog/dspark-adaptive-verification

**Adaptive verification** 已进入 vLLM。核心概念来自 DeepSeek **DSpark** 论文。

传统投机解码：你固定每个 forward 要 draft 的 token 数（例如 **6** 或 **8**），drafter 产出候选，再整批送进 **verifier（目标模型）**。投机解码是 **lossless** 加速——verifier 否决的 token 不能当最终输出。

DSpark 还带 **confidence head**：图上色块越深表示 draft 置信越低。有了 adaptive verification，可以**剪掉低置信 draft tokens**，从而给 verifier **更小的 batch**，少浪费算力去验证「几乎肯定不会被接受」的 token。

投影片基准（口播带读，数字以屏幕为准）：

- 黄→红曲线：同一 DSpark 模型、不同 **K**（每步 draft 长度）；**C1** = concurrency 1。
- **K** 越大，低并发交互延迟越好；但高并发时，固定大 K 会吃光算力。
- 最深红 **K=7**：每请求每步 draft 7 tokens。
- **Adaptive verification** 会按置信剪枝，使：低负载时尽量用足投机算力拿最好 batch-1 延迟；高负载（口播提到 concurrency **256**）时自动少 draft。
- **绿线** = 无投机。结论：自适应后投机解码更接近「开箱即用的 Pareto 改进」，不必再按负载手调 K。

Adaptive verification **不绑定** DSpark 独有机制，可推广到其它投机方法。团队希望 vLLM 在低 batch、有富余算力时自动多跑高置信 draft——让「任意模型都值得开投机」更接近现实。

---

## 6. vLLM Conference

![vLLM Conference 日程页](slides/07_vllm_conference.webp)

- 时间：**August 25–26, 2026**，旧金山
- 链接：https://vllm.ai/events/vllm-conference/2026

两天议程覆盖 agentic serving、训练等。口播点名会到场的力量：Red Hat、US、**Inferact**、Nvidia、AMD、Intel、Google、PyTorch、Embedded LLM、Hugging Face 等。Michael 说手头可能还有少量免费票码，湾区听众可找他。**TJ** 也会到场。

---

## 7. vLLM v0.27 发布要点

![v0.27 发布亮点双栏](slides/08_v027_release.webp)

两周内体量（投影片大标题）：**561 commits**、**242 contributors**、其中 **64** 位首次向项目提交代码。

### Models & Engine Core（投影片左栏摘要）

- **Kimi K3**：本版首次把 K3 **稳定落地**——model files + kernels、Python / Rust 前端、AttnRes、DeepGEMM、DSpark AR fusion、shared-expert sharding、compressed-tensors checkpoints 等（PR 号以屏幕为准）。
- **DeepSeek-V4 / DCP 相关性能**：sequence parallelism、跳过空 launch、topk/router skip 降 TTFT、workspace reuse、compact MXFP4 indexer KV cache（KV blocks **+6–12%**）、PP-buffer 节省等。
- **Model Runner V2 → 非生成负载**：encoder-only attention、sequence pooling、token classification / embedding、BGE-M3、CPU 多模态；多层 MTP speculator（Inkling MTP-8）；PCP 选择 MRV2。
- **FlashAttention 4**：FP8 KV cache、headdim-256 routing；**JIT warmup** 基建 + runner 拥有的 Triton warmup——避免「第一个生产请求才编译」造成的延迟尖峰。口播强调这套 warmup 比 FA4 自家 cell JIT 更通用，也覆盖 Triton 等。
- **投机解码与 RL**：grammar 可跨 reasoning 边界推进；DSpark Markov head 在 TP 间复制；RL weight version tagging、stateful trainer-send IPC。
- **量化**：FP4 Qutlass / compressed-tensors、CuTeDSL ReLU2 NVFP4 MoE、**TurboQuant** KV quant、AutoRound W4A16 MoE + MXFP4 on XPU 等。

### Hardware, Serving & API（投影片右栏摘要）

- **PyTorch 2.13.0 + Triton 3.7.1**；XPU / CPU；Transformers **5.14.1**。口播：PyTorch 大版本跃迁但相对顺滑。
- **下一代硬件初支持**：**NVIDIA Rubin** 的 **sm_107**（需 **CUDA 13.4+**）+ SM107 NVLink all-reduce；**ROCm gfx1250**（口播对应 **MI450** 一代，以屏幕为准）。
- Kernel / AMD AITER / CPU Arm INT8 fused MoE 等。
- **DP+EP 容错**（外部 LB）：sentinel 检测 + **REST** recovery API（`--enable-fault-tolerance`）；async elastic-EP 准备。
- **P/D disagg for hybrid models**：NIXL MLA+SSM、异构 block size、MoRIIO 异构 TP↔DP routing——对 **Kimi K3** 扩容很重要。
- **Rust frontend gRPC 控制面**：health / abort / discovery / KV event sources；Rust **vllm-bench**。
- API：Cohere chat v2、Anthropic Messages 的 `cache_salt`、GPT-OSS Harmony 严格 tool calling、统一 Mistral reasoning/tool parser、per-request `stream_interval`、**VLLMError** 层级等。

Michael 收束后把话筒交给 Francisco 与 TJ。


---

## 8. Lightning：Agentic API 跑 Codex / Claude Code

![Lightning Topic 1 主持页](slides/09_lightning_agentic_api_hosts.webp)

官方 deck 第 9 页只是主持卡：**Francisco Javier Arceo**（Red Hat AI）与 **Tun Jian Tan（TJ）**（Embedded LLM）。Francisco 随后切到自己的 Agentic API 投影片（本笔记用视频全幅帧）。

![Agentic API 标题页视频帧](slides/09b_agentic_api_title_video.webp)

标语：**Open Models. Open Inference. Open Agents.** —— Running Codex and Claude Code CLIs with vLLM and Open Models。

**TJ** 自我介绍：在做 vLLM / vLLM-Omni 的 **Rocket** 相关支持（口播；专名以屏幕为准）。动机一句话：**把有状态逻辑留在 vLLM 外面**，让 vLLM 继续当**无状态推理引擎**——于是与 Francisco / Red Hat 一起做 **Agentic API**。现场还有 contributor（口播称 house，以聊天为准）在线。

![Agentic 需要的不止吐 token](slides/09c_agentic_needs_more_than_tokens.webp)

Francisco：agentic 工作负载**不能只靠 token generation**。他推荐阅读 OpenAI 开源 GPT-OSS 时关于 **Responses API** 的博文——他自己「花了一年」相关工作。四件关键事（投影片）：

| # | 能力 | 含义 |
| --- | --- | --- |
| 01 | **State management** | continuation / persistence——不必每次塞完整历史大 blob，可传增量 |
| 02 | **Tool execution** | 服务端执行外部工具 |
| 03 | **Tool orchestration** | 协调多轮 tool loop |
| 04 | **Provider integrations** | 如 **You.com**、**PostgreSQL**，更多接入中 |

**Agentic API** = 围绕 vLLM 的高性能 **Rust** runtime：管状态、工具与客户端兼容。

![职责互补：vLLM core vs Agentic API](slides/09d_complementary_by_design.webp)

- **vLLM core**：执行、调度、batching、分词——高吞吐模型服务。
- **Agentic API**：tool execution + orchestration、tool/DB providers、跨 agent 协议兼容。
- 标语：**Clear responsibilities. Tighter integration.**

用法直觉：把 **Codex / Claude Code / SDK** 接到 **Agentic API（Rust）**，声明要用的模型，再指向你的 **vLLM** 实例。

![MVP 已交付](slides/09e_mvp_shipped.webp)

本周刚交 **MVP**：Codex 与 Claude Code 已可走开源权重 + vLLM，agent runtime **在推理引擎外**。列表勾选：state management（continuation + PostgreSQL persistence）、tool runtime、provider ecosystem（You.com 等）。正在与 **llm-d** 社区讨论，把这套做成更广义的 agentic inference；参与方提到 Embedded LLM、IBM、Red Hat、Google 等——仍早，会有 bump。

![与 llm-d 的企业级扩容](slides/09f_enterprise_scale_llmd.webp)

- **Agentic API**：管每个 agent loop  
- **vLLM**：跑推理  
- **llm-d**：在 Kubernetes 上路由与扩缩  
- Fleet routing / elastic scale / K8s ops——**Demo 里一台 runtime，生产里是一整支舰队**

### 录制 Demo：一次请求、两轮推理

![Agentic tool loop 录制 demo](slides/09g_recorded_demo_tool_loop.webp)

流程（投影片序号，以屏幕为准）：

1. Client（Codex / Claude Code）→ Agentic API：**Request**  
2. Agentic API → vLLM：**First inference**  
3. vLLM → Agentic API：**Tool-call tokens**  
4. Agentic API → **You.com**：**Web search execution**  
5. You.com → Agentic API：搜索结果  
6. Agentic API → vLLM：**Resume inference**  
7. vLLM → Agentic API：**Final tokens**  
8. Agentic API → Client：**Streamed response**

Claude Code 与 Codex 走**同一条** tool-aware runtime path。

![放大后的 web search demo](slides/09h_demo_web_search_zoomed.webp)

现场录屏：左侧是 Agentic API / 服务端日志，右侧是 harness UI。第一问「什么是 GPT-5.6」且**禁止用工具**时，**Qwen3.8** 训练数据里没有该模型，只能含糊猜测。第二轮要求**联网搜索**：左侧出现 You.com 查询与链接，右侧生成「GPT-5.6 似乎是 OpenAI 于 **2026 年 8 月** 宣布的最新模型家族……」（以屏幕文案为准）。有听众反馈字太小，Francisco 放大后再讲。

收束：harness 里还有更多**有状态**能力（memories、computer history 等），Agentic API 想把这些体验补齐，让开源权重 + 开源软件在 Codex / Claude Code 上也好用。细节请看仓库与 SIG 频道。

---

## 9. Lightning：Speculators v0.6 / v0.7 更新

![Speculators Lightning 主持页](slides/10_lightning_speculators_host.webp)

**Rahul Tuli**（Red Hat AI，Speculators co-maintainer）：距离上次大约在 Office Hours **#51**，之后已发两版——**v0.6.0**（约 June 16）与 **v0.7.0**（约 July 30）。想系统学投机解码建议回看 #51。

![Speculators v0.6 与 v0.7 对照](slides/11_speculators_v06_v07.webp)

### v0.6.0 — algorithm coverage

- **P-EAGLE**：并行多 token 预测 + COD sampling；自带 Qwen3-8B 模型（数学推理 avg accepted length **3.82**，以屏幕为准）
- **MTP finetuning**：抽出模型原生 **MTP head** → 域数据微调 → 缝回（FastMTP 风格）；口播 / 投影片：**Qwen3-Next-80B** 一 epoch 后 mean accepted tokens **+22.5%**
- **DFlash sliding-window attention**：长上下文 drafting 不把 KV cache 撑爆（默认 **2048**）
- 多模态数据训练；**GuideLLM** 基准套件（Prometheus 分位置接受率 + E2E 延迟/吞吐扫描）
- 多节点离线数据生成 + async hidden-states 写入（vLLM v0.22）

口播补充：很多 Qwen / DeepSeek 现在自带 MTP head——**不要从零训 drafter**，先微调原生 MTP；也是入门最容易的算法。

### v0.7.0 — DSpark + training UX

- **DSpark**：在 **DFlash** 上加 low-rank **Markov** logit-bias head（块内 token 依赖）+ **per-position confidence head**；投影片称优于 EAGLE-3 一类自回归 drafting
- **Config-file-first** 训练 CLI：typed YAML（pydantic-settings）、`--dump-config`、每次 run 写 **run.yaml**
- 扩展 loss 库：**D-PACE**（约 **+5%** mean accepted length）、TV、**JSD**、RKL、negative log-acceptance；可组合 `--loss-fn`
- 默认优化器改为 **Muon** + DDP + `torch.autocast` 混合精度——收敛更好、训练更快
- Tool-call & multi-turn **on-policy regen**：缓存的 tool 结果按位置拼回；口播：用 verifier 再生的回答训练 drafter，接受率更高
- 另有 Eagle3 / P-EAGLE 的 sliding window、Mistral 支持、NVIDIA SPEED-Bench、EAL metric 等

![HF 上 12 个新 Speculator](slides/12_hf_speculator_models.webp)

合集：https://huggingface.co/collections/RedHatAI/speculator-models  

投影片表格（**math reasoning**，每步 7–8 draft tokens；完整分位置表与 `vllm serve` 命令见各 model card）：

| Speculator | Verifier | Algorithm | Avg. accepted length |
| --- | --- | --- | --- |
| Kimi-K3-speculator.dspark | Kimi-K3 | DSpark | **6.42** |
| NVIDIA-Nemotron-3-Ultra-…dflash | Nemotron-3-Ultra-550B | DFlash | **4.94** |
| GLM-5.2-speculator.dspark | GLM-5.2 (NVFP4) | DSpark | **5.27** |
| NVIDIA-Nemotron-3-Super-…dflash | Nemotron-3-Super-120B | DFlash | **3.93** |
| Mistral-Small-4-119B-…dspark | Mistral Small 4 (119B) | DSpark | **5.16** |
| Qwen3.6-35B-A3B-…dspark | Qwen3.6-35B-A3B | DSpark | **5.03** |

另有 Gemma 4 31B DSpark、Qwen3-30B-A3B DFlash ×2、Mellum2-12B DFlash、Qwen3-8B P-EAGLE 等。**Kimi-K3** DSpark 用多节点训练，hidden-state 经新的 **Mooncake** connector 在不相交节点组之间传（compute: **Verda**，以屏幕为准）。

![Speculators 主线与路线图](slides/13_speculators_roadmap.webp)

**已合入 main（post-v0.7.0）**

- Mooncake hidden-state connector → 正在打成 **hs_connectors** 包上 PyPI
- Provenance（RFC #880）：每次 run 记录 `run.yaml` / `train_command.txt` / `eval_command.txt`；改过仓库还会带 **git diff**
- 无 chat template 的预分词数据集 + vLLM render-endpoint 分词
- 所有 loss 融进**一个 Triton online-softmax kernel**——省显存
- 对着 **vLLM nightly** 做 nightly 回归

**Roadmap 亮点**：Domino causal-correction head（#773）与 Domino vs DSpark ablation（RFC #757）；长上下文 **Ulysses** sequence-parallel（#640）；FP8 / 量化 hidden states；统一 CLI（#927）。跟踪 issue **#781**。Slack：`#sig-spec-decode` 与 speculators 频道。

### Lightning 内嵌问答（Speculators）

听众问：Kimi K3 有的 DSpark 变体用 **MLA** attention，Red Hat 发布版用 **Qwen3 风格 GQA**——怎么选？

- Rahul：内部第一轮研究选了 Qwen 风格 GQA，更多 ablation 在 roadmap 上。
- Michael：从 vLLM 侧请「少发明新 attention」——继续 **Qwen GQA + sliding window**。每换一种 drafter 架构就要在 vLLM 加一种 model arch；训练侧 MLA ≠ GQA。经验上：**让 drafter 去镜像目标模型架构没有明显收益**；稳定 drafter 架构复用到不同 target 更好。目标模型若是 Mamba + global + SWA 混合，硬镜像会更痛。GQA+SWA 目前没有理由认为不是好底座。

听众再问：hidden state 该取哪一层？

- 强依赖算法。例如有方法会取**前 / 中 / 后**多层；不同模型提供商 recipe 不同，差异有时不大。
- **DSpark**：建议至少 **5** 层（以口播为准）。最终仍看域与实验。

Saša 为给 GuideLLM 留足时间，把后续问题压到总 Q&A。


---

## 10. 专题交接：GuideLLM 议程

![GuideLLM 专题主持页](slides/14_guidellm_topic_hosts.webp)

**Samuel Monson**（Sr. SWE）与 **Jared O'Connell**（SWE），Red Hat AI。主题：**GuideLLM v0.7.0+: Benchmarking Reasoning, Tool Calling, and Agentic Traces**。

![GuideLLM 议程五段](slides/15_guidellm_agenda.webp)

议程：

1. **Benchmarking AI** — 性能评测目标  
2. **(Re)introducing GuideLLM** — 目标、用户流、用例（距上次 Office Hours 已一年多）  
3. **Using GuideLLM** — CLI / API / 输出  
4. **Agentic Workloads** — 底层组件  
5. **Status Update** — 功能路线图  

---

## 11. 性能基准：用户视角的延迟与吞吐

![章节页 Benchmarking AI](slides/16_section_benchmarking_ai.webp)

![TTFT 与 ITL 示意](slides/17_ttft_itl.webp)

性能基准主要看 **用户体验**：

- **Time To First Token（TTFT）**：等到**第一个 decode token** 的时间——用户感知的「开始出字」延迟。  
- **Inter-Token Latency（ITL）**：相邻输出 token 间隔——模型「跟手」程度。  
- 再加上系统能扛多少请求的**吞吐**类指标。

与 vLLM **内部**指标相关，但不等价：用户侧 TTFT 还隔着网络、网关、分词等——**以用户看到的为准**。

![部署侧关注哪些指标](slides/18_deployment_metrics.webp)

| 类别 | 例子 |
| --- | --- |
| Throughput | Responses/s、Request concurrency、Tokens/s |
| Latency | E2E request latency、TTFT、ITL、**TPOT**（Time Per Output Token） |
| Statistical summaries | mean / median / variance；百分位 **p001–p999** |
| Request status | Successful / Incomplete / Error；请求数；prompt / output token 计数 |

---

## 12. 请求模式与数据集

![五种请求模式](slides/19_request_patterns.webp)

要测不同瓶颈，需模拟不同流量：

| 模式 | 类型 | 含义 |
| --- | --- | --- |
| **Synchronous** | 闭环 / 用户驱动 | 单流，一次一个请求 |
| **Concurrent** | 闭环 | 固定多条同步流并行——找服务器吞吐天花板常用 |
| **Constant** | 开环 | 按用户设定恒定速率异步发——更像真实负载（到达与服务器速度解耦） |
| **Poisson** | 开环 | 到达服从泊松，均值用户设定 |
| **Trace** | 开环 / 录制 | 按数据集里预定义时间表发——真实录制时序，非纯数学生成 |

![数据集类型](slides/20_datasets.webp)

数据源：

- Hugging Face / 本地文件 / 内存 / **合成（synthetic）**  
- 关系型数据  

内容形态：

- **Chat**（单轮 Q/A）  
- **Multi-turn**（线性对话）  
- **Tool calling**（客户端或服务端工具）  
- **Subagents**（agentic harness 模拟）  

合成数据的好处（demo 时也答了聊天问题）：**不一定要自备数据集**就能压测；若开了 **prefix caching**，合成数据还可调 cache hit rate。需要语义真实时再上真实数据。

---

## 13. GuideLLM 是什么：用例与架构

![章节页 Reintroducing GuideLLM](slides/21_section_reintroducing_guidellm.webp)

![四类典型用例](slides/22_guidellm_use_cases.webp)

GuideLLM 要解决的就是上面整套「用户视角 + 可复现压测」问题。典型问题：

| 问题 | 场景 |
| --- | --- |
| 给定硬件，哪个模型性能最好？ | **Pre-deployment** 选型 |
| 要多少台服务器才能顶住峰值？ | **Cost & capacity planning** |
| 相对基线还能吃多少流量？ | **Regression & A/B**（含不同 speculator / vLLM 旋钮） |
| 硬件最大 RPS 在性能掉点前是多少？ | **Hardware evaluation** |

![并发架构与保证](slides/23_architecture_concurrency.webp)

**Concurrency design**（多层 Python 并行原语）：

- **Multiprocessing**：多进程吃满多核、躲开 GIL  
- **Asyncio**：进程内高效跑 I/O bound 请求  
- **Multithreading**：后台扛序列化等偏 CPU 的活  

**Architectural guarantees**：

- **Accurate scheduling** — 请求定时精度高  
- **Minimal overheads** — 基准工具本身不扭曲结果  
- **Deterministic runs** — 连续跑可复现  

讲解此页时 Sam 网络卡顿，Jared 先顶了后半段；Sam 恢复后补完：并发设计支撑准确调度、低开销、性能结果可复现。

![模块化可扩展](slides/24_modular_extensible.webp)

五大扩展面：**Data processing**（如新近 **Mooncake** 数据集）、**Backend**、**Scheduling**、**Constraints**（含社区贡献的「检测到服务器过载就停」）、**Outputs**（默认 JSON 全量机器可读；HTML 给人看图，正在大改）。

![支持的后端](slides/25_supported_backends.webp)

- **OpenAI HTTP**：Completions / Chat Completions / **Responses API**（更贴现代 agentic）  
- **OpenAI Websocket**：Realtime Audio  
- **In-process vLLM Python**：Batch LLM API、Streaming **AsyncLLMEngine**  
- **LiteLLM SDK**（社区贡献）  

![GuideLLM 架构总图](slides/26_architecture_diagram.webp)

数据流概览（以屏幕为准）：**Dataset Creator**（HF 或合成）+ **Scheduling Strategy** → **Request Loader** → **Scheduler** → 多个 **Request Workers** ↔ **Backend（如 OpenAI HTTP）** ↔ **vLLM**；**Benchmarker** 汇总到 Console / `.json` / `.yaml` / `.csv`，旁路还有 Aggregator 与 Progress Display。本场不深挖每一框。


---

## 14. CLI、demo 与 YAML Run Config

![章节页 Using GuideLLM](slides/27_section_using_guidellm.webp)

![基础 CLI 示例](slides/28_cli_basic_example.webp)

投影片命令：

```bash
guidellm run \
  --backend "kind=openai_http,target=http://localhost:8000,model=Qwen/Qwen3-0.6B" \
  --profile "kind=synchronous" \
  --constraint "kind=max_requests,count=15" \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=256
```

四块语义：

| 参数 | 含义 |
| --- | --- |
| **Backend** | 测谁、连哪 |
| **Profile** | 何时、以何模式发请求 |
| **Constraint** | 何时停（这里最多 15 请求） |
| **Data** | 合成文本：prompt / output 各 **256** tokens |

口播：本地 **Qwen3-0.6B** + 同步 profile 很轻，适合冒烟。

![Demo 标题页](slides/29_demo_title.webp)

![录制：CLI 跑到一半](slides/29b_guidellm_cli_running.webp)

录屏（Sam 笔记本）：解析 tokenizer / dataset / preprocessors / finalizer / request loader / synchronous profile / outputs 后开始跑。进度条显示 synchronous running；实时 **Req / Tok / Counts**（TTFT、ITL、Comp 等）。聊天有人问合成数据用途——Sam 边跑边答：主要是「不需要自备数据」的一堆 token；要语义真实再用真实数据。

![录制：跑完摘要表](slides/29c_guidellm_cli_completed.webp)

![Run Summary 与文本指标](slides/30_demo_run_summary_text_metrics.webp)

官方 deck 把同一 demo 的表格定格进投影片。示例量级（以屏幕为准）：

- Strategy：**synchronous**；时长约 **23.5 s**  
- Input tokens completed ≈ **6959**；output completed ≈ **1920**  
- Input tokens median ≈ **464**；output tokens median ≈ **128**（与 CLI 里声明的 256 不完全相同——以实际跑出的表为准；口播强调 Comp 计数涨到 15 后出报告）

![Token 与延迟统计](slides/31_demo_token_latency_stats.webp)

继续：每请求 input/output/total token 的 median / p95；**Request latency / TTFT / ITL / TPOT** 统计。

![服务器吞吐与输出列表](slides/32_demo_server_throughput_outputs.webp)

再往下是 **Server throughput**（全部请求）以及默认输出列表（JSON 等）。口播：跑的过程中与结束后都会给足指标。

![YAML Run Config 多档并发](slides/33_run_config_yaml.webp)

复杂场景用文件比超长 CLI 更合适。示例 `concurrent-8k-1k-equal.yaml`（大上下文）：

- backend：`openai_http`，`/v1/chat/completions`  
- profile：`concurrent`  
- data：`synthetic_text`，prompt **8000** / output **1000**  
- constraint：`max_duration` **450** 秒  
- **benchmarks**：`profile.streams` 取 **1 / 50 / 100 / 200 / 300**——同一配置扫负载曲线  

---

## 15. Agentic Workloads：多轮、工具、子代理与 Trace

![章节页 Agentic Workloads](slides/34_section_agentic_workloads.webp)

![从单轮到多轮](slides/35_evolution_basic_to_multiturn.webp)

左边仍是「单请求上的 TTFT / ITL」——LLM 基准的起点。更常见的是 **multiturn chat**：问答交替，工具必须理解 **history**，并把历史拼回后续请求，负载与单轮不同。

![传统基准 vs Agentic 基准](slides/36_traditional_vs_agentic_benchmarking.webp)

今天的 agentic 系统还有 **orchestration layer**：主对话、**sub-agent** LLM、工具调用，结果再汇回 harness。仅从「终端用户看到的一条响应」观测，会丢掉大量内部事件。GuideLLM 等工具正把焦点移到 **system / harness** 层：树状对话、tool calling、子代理等。右侧是 agentic chat 的示意（以屏幕为准）。

![Tool calling：客户端与服务端 mock](slides/37_tool_calling.webp)

**Mock client-side tool calls**

- 由 GuideLLM 处理  
- 锻炼模型服务器的 **tool call schema** 生成  
- 工具由数据集指定  
- 可预期、可重复  

**Mock server-side tool calls**

- 由 GuideLLM 引导（投影片后半；实现细节以文档为准）  

![多轮与 Subagent](slides/38_multiturn_subagents.webp)

**Multi-turn**

- 继续向 LLM 追问  
- **每轮回传完整历史** → 服务器负载上升，必须建得准  

**Subagent**

- 父轮结束后再 spawn  
- **独立 history** → 减负、上下文更聚焦  

图示（口播）：主对话 turn 1 spawn **两个** sub-agent，各跑 **两轮**，只把**最后一轮**结果汇报回主对话 turn 2。

![Trace 数据集](slides/39_trace_datasets.webp)

**Trace datasets**——重放真实录制，而非纯合成：

**优势**

- **KV cache-conscious**：更贴近真实 cache hit / eviction  
- 真实用法模式  

**能力**

- Tool calling  
- 带依赖的 subagents  
- 可变速回放  
- 计划支持「会话倍增」加压  

**格式**

- 已支持：**Mooncake**  
- 进行中：**WEKA**（完整支持目标 **v0.8**）  
- 未来：**OTel（OpenTelemetry）**  

---

## 16. 发布史、路线图与 HTML 预览

![章节页 Status Update](slides/40_section_status_update.webp)

![GuideLLM 近几版时间线](slides/41_release_history.webp)

| 版本 | 时间（投影片） | 要点 |
| --- | --- | --- |
| **v0.4–v0.5** | Dec 2025 | 自上而下架构重写；多模态输入；过载自动停；constant rate **ramp-up** |
| **v0.6** | Apr 2026 | 多轮数据集 / 合成对话；进程内 **AsyncLLMEngine**；**Responses API**；TerraTorch geospatial |
| **v0.7** | Jun 2026 | CLI 重做（backend / data / constraint 类型语法统一）；**Mooncake** trace replay；交互式 client/server **tool calls**；Websocket 音频转写后端 |

![v0.8 / v0.9 路线图](slides/42_roadmap_v08_v09.webp)

**v0.8.0**（目标约 **2026-09-30**）

- Agentic tracing：Mooncake / WEKA 等复杂 agentic 负载仿真  
- 新静态图 + HTML 输出刷新  
- 新后端：vLLM **batch ABI**、LiteLLM SDK  
- 日志与模块整理等架构改进  

**v0.9.0**（目标 **Q4 2026**）

- **Multimodal output**（服务 **vLLM-Omni** 基准；输入侧已有）  
- Metrics refactor：可选指标 + 外部 `/metrics` 等  
- **Rust** 集成：把性能敏感路径用 Rust 重写，对齐 vLLM Rust 前端的扩展方式  

注：大版本之间按需发 minor。

![HTML 输出原型预览](slides/43_html_output_preview.webp)

单个自包含 HTML，可分享；图表 + 上下文希望让技术与非技术读者都能读懂一次基准。旧 HTML「有点挑」，正在彻底重做得更轻。

![怎样帮忙](slides/44_what_you_can_do.webp)

- 讨论区讲清你的用例：https://github.com/vllm-project/guidellm/discussions ——尤其 **tool calling** 新实现是否够用  
- 开源贡献：https://github.com/vllm-project/guidellm  

![GuideLLM 致谢页](slides/45_thank_you_guidellm.webp)

文档站：https://vllm-project.github.io/guidellm  


---

## 17. Q&A 全记录

Saša：聊天区问题「可能创纪录」。Michael 主持挑选。**本段不以「Keep building with us」收尾页配图**——问答时画面多为讲者小窗，无新投影内容则只记文字。

### Q1：输入数据如何影响推理性能 / 该用什么数据集？

**Jared / 团队答：**

- 简单 Q&A 且 **关掉 prefix caching** 时：内容几乎无所谓，管好 **输入/输出 token 数** 即可。  
- **打开 prefix caching** 时：要避免数据集「意外」比真实工作负载缓存得更多或更少——**合成数据**方便把 cache hit rate 调到预期。  
- 评测 **speculator** 时：必须用有合理概率被猜中的数据；**纯垃圾 token** 会让接受率/性能系统性偏低。  
- 若目标是跑某个评测集：就用那个评测集。

### Q2：GuideLLM 是否已有投机解码专用指标？

**尚未。** 难点：默认对 vLLM 的 API 调用**拿不到**这些内部指标；路线图在看 **metrics endpoint scraping**。  

**Rahul 补充**：Speculators 仓库自带 **evaluate** 工具，底层已用 GuideLLM 拉投机解码相关指标——链接已发聊天，欢迎试用。

### Q3：P-EAGLE / MTP / DFlash / DSpark……怎么选？有没有兼容矩阵？

**Rahul：** Speculators 文档里有选型指南（聊天发链接）。经验规则：

- 模型**自带原生 MTP head** → 优先 **微调 MTP**（最简单、训练快）。  
- 不够再上更强的 **DSpark**。  
- 最终仍看用例。

### Q4：不同算法吞吐差距？DSpark / DFlash 相对 MTP 的收益？

**Rahul：** 取决于模型。例如 Qwen 原生 MTP 微调已经很好；他们训的 **Qwen DSpark** 通常再好一点。每天还在改进——以 model card / 文档为准。

### Q5：DFlash 训练数据量 vs epoch？（延续 Michael 聊天里的回答）

听众引用 best practices talk：有说法是训 **20 epochs**，配 Perfect Blend 类数据会到约 **1.2–1.5M** examples——想要针对 DFlash 的数据量/epoch 经验。

**Michael：**

- 自己常见设定：约 **3 epochs**，样本量大约 **500k–1.5M**。  
- **Epoch 1** 往往已拿到绝大部分提升，也能判断「这模型有没有戏」。  
- 再多 2–3 个 epoch 可能再涨约 **20–30%** 质量（口播量级）。  
- 数据很少（如 **10k / 100k**）时需要更多 epoch，并小心过拟合、换训练设定。  
- 他自己多半用较大的通用 **DFlash / DSpark** 设定：例如 **OpenPerfectBlend** 类数据训约 **3** epoch（口播「open perfect blend for 3 epochs」；数据集正式名以 Speculators 文档 / 屏幕为准）。

### 收束

约超时 10 分钟。欢迎加入 **slack.vllm.ai**，参与 **GuideLLM / Speculators / Agentic API / vLLM** 等开源项目——用户关心的功能会直接影响 roadmap。两周后再见（Sep 3 Omni）。

![致谢与下期预告](slides/47_see_you_in_two_weeks.webp)

下期：**Sep 3 — vLLM-Omni Update & Demos**，报名 https://red.ht/office-hours 。

---

## 18. 工程经验

1. **基准要对齐「用户看到的」延迟**：vLLM 内部 TTFT ≠ 客户端 TTFT；GuideLLM 站在多层之外测。  
2. **闭环 vs 开环**：Concurrent 好找天花板；Constant / Poisson / Trace 更像真实到达过程。  
3. **Prefix cache 一开，数据集就不再「随便填」**：合成数据可调 hit rate；真实数据要核对是否意外过缓存。  
4. **评测投机解码别用垃圾 prompt**：接受率会被人为打烂；Speculators 的 evaluate + GuideLLM 是当前务实路径。  
5. **Stateful agent 逻辑不要塞进推理引擎**：Agentic API（Rust）管 loop / tools / 状态，vLLM 保持无状态；再交给 **llm-d** 做集群路由。  
6. **有原生 MTP 先微调 MTP**；不够再上 DFlash / DSpark。Drafter 架构优先稳定的 **Qwen-style GQA + SWA**，不必镜像目标模型 attention。  
7. **Adaptive verification** 让投机的 K 随负载伸缩——低并发吃满算力，高并发自动剪低置信 draft。  
8. **DCP** 在「heads 不够切 TP」时用 context 维并行，换 KV 容量；大模型多卡必读博客。  
9. **GuideLLM YAML run config** 比超长 CLI 更适合扫 concurrency / 长上下文矩阵。  
10. **Trace replay（Mooncake → WEKA → OTel）** 是 agentic 时代基准的方向：KV-conscious + 真实时序。  
11. **训练可复现**：Speculators 每次 run 落下 yaml / command / git diff；GuideLLM 也强调 deterministic runs。  
12. **JIT / kernel warmup 要在服务就绪前做完**，避免第一个生产请求触发编译尖峰（v0.27 方向）。

---

## 19. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方描述 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 主持人 | **Saša Zelenović** | Zalanovich / Sasha |
| 维护者 | **Michael Goin** | Goen |
| 引擎名 | **vLLM** | VLM / BLM / DLM |
| 本场工具 | **GuideLLM** | guide LLM / guttalm / gutm / GLM / GDOL / Gentech |
| 模型 | **Qwen3.8** / Qwen3.5 | Quen 3.8 / 308 |
| 参数量 | **2.4T-A95B**；3.5 约 **400B** | 口播含糊时以屏幕为准 |
| 并行 | **Decode Context Parallelism（DCP）**；**PCP** | DCP4（可能指 DeepSeek 相关工作，以屏幕 PR 列表为准） |
| 投机 | **DSpark** / **DFlash** / **P-EAGLE** / **MTP** | Dlash / Pagle / D spark |
| 接受率损失 | **D-PACE**、**JSD** | dbase / JST |
| 优化器 | **Muon** | Mondon |
| 传输 | **Mooncake** connector | Moon cake / Moonake |
| Trace | **WEKA**；**OTel** | WA / hotel |
| Kimi | **Kimi K3** | Kimmy / Kim K3 |
| Speculators 作者 | **Rahul Tuli** | Tudi / Mel software→ML software |
| Agentic | **Codex** / **Claude Code** / **Agentic API** | codeex / cloud code / Gent API / section API |
| 合作方 | **Embedded LLM**；**llm-d**；**Inferact** | bed LLM；LLMD；Infact |
| 硬件 | **Rubin sm_107**；**gfx1250 / MI450**（口播） | Ruben；以屏幕 PR 为准 |
| PyTorch | **2.13.0** | 21.13 |
| v0.27 体量 | **561** commits / **242** contributors / **64** new | 与投影片一致 |
| GuideLLM demo | 同步、**15** 请求、本地 **Qwen3-0.6B**；表中 median 等以截图为准 | CLI 写 256/256 与表中 464/128 并存——**以实际输出表为准** |
| 训练经验 | ~**3** epochs，**500k–1.5M** samples；epoch1 主导收益 | 20 epox；perfect blend 正式名以文档为准 |
| DSpark 层数 | 至少 **~5** 层 hidden states（口播建议） | 以实验 / 文档为准 |
| 下期 | **Sep 3 vLLM-Omni** | 与投影片一致 |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / model card / 博客为准**。

---

## 20. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=dQAByb7N5QQ |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1GdxjSmHvwM-X6sylRrbHo9-0UYQOSpJMNvhxqFUXZSY |
| 报名 | https://red.ht/office-hours |
| GuideLLM | https://github.com/vllm-project/guidellm |
| GuideLLM 文档 | https://vllm-project.github.io/guidellm |
| GuideLLM Discussions | https://github.com/vllm-project/guidellm/discussions |
| Speculators 合集 | https://huggingface.co/collections/RedHatAI/speculator-models |
| Speculators 仓库 | https://github.com/vllm-project/speculators |
| Qwen3.8 博客 | https://vllm.ai/blog/qwen3.8 |
| Qwen3.5 25k TPS 博客 | https://vllm.ai/blog/qwen35-25k-tps |
| DCP 博客 | https://vllm.ai/blog/decode-context-parallelism |
| Adaptive Verification 博客 | https://vllm.ai/blog/dspark-adaptive-verification |
| vLLM Conference 2026 | https://vllm.ai/events/vllm-conference/2026 |
| Slack | https://slack.vllm.ai |

---

*笔记整理自 YouTube 自动字幕 + 官方 47 页投影片 + 视频全幅 demo 帧；专名与数字已按屏幕核对。*
