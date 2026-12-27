# vLLM Office Hours #52｜vLLM Semantic Router: Safer, Faster, Multi-Model Inference（2026-06-25）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——Michael 主持的开场与 **vLLM v0.23** 项目更新（Ray+AMD PD 分离、Codex/Claude Code、MiniMax M3 / Laguna-M.1 / GLM 5.2、prime-rl「RL at 1T Scale」）、Cedric 的 **DeepLearning.AI 免费 vLLM 课程**闪电介绍，以及 Christopher Nuland 专题深潜：**vLLM Semantic Router**（信号驱动路由、锚点/置信度调优、PII 脱敏与多层 guardrails、与 **llm-d** 前缀缓存叠用、**Agent Gateway** 上游集成）与家用实验室 live demo，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #52] - vLLM Semantic Router: Safer, Faster, Multi-Model Inference - June 25, 2026** |
| 视频 | https://www.youtube.com/watch?v=QoHlqjSkNoo |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 9** 集；用户索取的 1–51 中的 **第 9** 集） |
| 时长 | **约 1:04:34**（本地 `ffprobe` **3873.79 s**） |
| 上传日期 | **2026-07-06**（YouTube `upload_date` **20260706**；场次日期 **June 25, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**；本场 Sasha 休假，由 Michael 全场主持） |
| 闪电话题 | **Cedric Clyburn**（Sr. Developer Advocate, Red Hat AI）——Andrew Ng **DeepLearning.AI** 平台上的免费 **vLLM 课程** |
| 专题主讲 | **Christopher Nuland**（Chief AI Architect, Red Hat AI；此前与 Cedric 同团队约三年；本场兼讲 redaction / guardrails 与家用实验室 demo） |
| 官方投影片（Office Hours 总 deck） | [Google Slides](https://docs.google.com/presentation/d/1hqDA046cxyMbV_x8UX472xK9x3WsIn8c9513kulec_Y/)（导出 PDF **20** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Semantic Router 仓库 | https://github.com/vllm-project/semantic-router |
| Athena 入门文（Christopher） | https://developers.redhat.com/articles/2026/03/25/getting-started-vllm-semantic-router-athena-release |
| 配套实验仓库（文中提到） | https://github.com/cnuland/hello-chris-semantic-router-athena |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM intro |
| 01:12 | vLLM v0.23 project update |
| 21:24 | New vLLM course on DeepLearning.AI |
| 26:03 | vLLM Semantic Router deep dive, with live demo |
| 54:03 | Q&A |

**字幕说明**：本集 **`yt-dlp --write-auto-sub --sub-lang en` 成功**拉下 YouTube **英文自动字幕**（`video.en.vtt`，约 **531 KB**）。专名、数字、表格以**屏幕与官方/专题投影片为准**；口播 ASR 常见误差（**vLLM**→VLM/BLM/VM、**Nuland**→Nulan/Newland、**Cedric Clyburn**→Klyurn、**MiniMax**→Miniax、**llm-d**→LLMD、**OpenShift**→Open Shell、**Jinja**→jingga、**SaaS**→SAS、**Athena** 偶发听漏等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：项目更新与课程页取自官方 Google Slides 导出后的 **1920×1080** 完整帧（未左右裁切）。Semantic Router 专题为 Christopher 的 **交互式演示 deck + home-lab demo**，取自源视频 **1280×720** 全幅帧放大到 **1920×1080**（右侧常含讲者摄像头小窗）。**不把**结尾 Thank you / Keep building / Get involved 页重复标成问答画面。

**范围**：仅本集 Office Hours **#52**。不含后续 July 16 专场正文；也不展开 #58「llm-d Semantic Classifier」专场（该场是后续拆分出的轻量分类微服务）。

---

## 目录

1. [开场：第 52 场与议程](#1-开场第-52-场与议程)
2. [vLLM 生态速览](#2-vllm-生态速览)
3. [近两周：Ray+AMD PD 分离与 Codex/Claude Code](#3-近两周rayamd-pd-分离与-codexclaude-code)
4. [模型日零支持：MiniMax M3、Laguna-M.1、GLM 5.2](#4-模型日零支持minimax-m3laguna-m1glm-52)
5. [RL at 1T Scale：prime-rl Deep Dive](#5-rl-at-1t-scaleprime-rl-deep-dive)
6. [vLLM v0.23 发布要点](#6-vllm-v023-发布要点)
7. [闪电话题：DeepLearning.AI 上的免费 vLLM 课程](#7-闪电话题deeplearningai-上的免费-vllm-课程)
8. [专题交接：Christopher 与 Semantic Router](#8-专题交接christopher-与-semantic-router)
9. [挑战：Agentic 场景下的数据泄漏](#9-挑战agentic-场景下的数据泄漏)
10. [问题：只看复杂度不够](#10-问题只看复杂度不够)
11. [Semantic Router 做什么：Athena 0.2](#11-semantic-router-做什么athena-02)
12. [架构：Envoy ExtProc 路由流水线](#12-架构envoy-extproc-路由流水线)
13. [Signals & Decisions：路由大脑](#13-signals--decisions路由大脑)
14. [成本优化：锚点、置信度与微调到 98.5%](#14-成本优化锚点置信度与微调到-985)
15. [五级敏感度与 Routing Matrix](#15-五级敏感度与-routing-matrix)
16. [Trust Boundary、脱敏流水线与 Defense in Depth](#16-trust-boundary脱敏流水线与-defense-in-depth)
17. [基准数字与生产架构（含 llm-d）](#17-基准数字与生产架构含-llm-d)
18. [AI Platform、Agent Gateway 与 Live Demo](#18-ai-platformagent-gateway-与-live-demo)
19. [收束与社区 CTA](#19-收束与社区-cta)
20. [Q&A 全记录](#20-qa-全记录)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)
24. [附录：本场时间线](#24-附录本场时间线)

---

## 1. 开场：第 52 场与议程

![Office Hours 52 标题页与嘉宾](slides/01_title.webp)

**Michael Goin** 开场：欢迎来到 **第 52** 场 Office Hours。**Saša（Sasha）Zelenović** 本场休假，由 Michael 全程主持（并笑称 Sasha 仍在后台「施法」）。自我介绍：Red Hat AI inference optimization 团队 Sr. Principal Engineer，**vLLM Core Maintainer** 两年多。

今日两位嘉宾：

- **Christopher Nuland**（Chief AI Architect, Red Hat AI）——深潜 **vLLM Semantic Router**（GitHub 上 vLLM 生态项目）；
- **Cedric Clyburn**（Sr. Developer Advocate）——介绍 **DeepLearning.AI** 上新的 **vLLM 课程**。

![近两周更新与后续 Office Hours](slides/02_whats_new.webp)

议程页（屏幕）：

**vLLM Project Update**

- **P/D Disagg Using Ray + vLLM on AMD**
- **Run vLLM with Codex/Claude Code**
- **Minimax M3, Laguna-M.1, GLM 5.2**
- **RL at 1T Scale: prime-rl Deep Dive**
- **vLLM v0.23 Release**

**Upcoming Office Hours**

- **[TODAY]** vLLM Semantic Router
- **[July 9]** Break

底部：Register / View previous recordings。Michael：下一场可能休息或另约，日历会更新；欢迎私信他或 Sasha 提议话题、展示自己的工作。

---

## 2. vLLM 生态速览

![vLLM 生态指标与上手命令](slides/03_ecosystem.webp)

Michael：对齐「vLLM 是什么」——高吞吐、内存高效的开源 LLM 推理引擎；**Apache 2.0**，托管在 **PyTorch Foundation**。屏幕指标（以屏幕为准）：

- **84K+** GitHub stars；每月 **2000+** PR；
- 7×24 部署消耗 **数百万** GPU 小时；
- **15K+** 成员在 **slack.vllm.ai**；
- **100+** 验证过的 model guides：**recipes.vllm.ai**；
- **>2800** contributors，来自 **>50** 家主要公司；
- **>200** 模型架构；**>15** 硬件加速平台。

上手命令（屏幕）：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

生态示意里特别标出 **vLLM Semantic Router**，与 LLM Compressor、compressed-tensors、Recipes 等并列——为本场专题铺垫。

口播补充：vLLM 要把硬件优化「广播」到过去与未来的模型；团队也在维护 recipes / 文档，帮助理解最新模型与硬件。

---

## 3. 近两周：Ray+AMD PD 分离与 Codex/Claude Code

![Ray + vLLM 在 AMD 上做 PD 分离可节省最高约 67% 成本](slides/04_pd_disagg_amd.webp)

博文（屏幕）：**Up to 67% Cost Savings with P/D Disagg Using Ray + vLLM on AMD**  
链接：https://anyscale.com/blog/ray-vllm-prefill-decode-disaggregation-amd-mi325x-67-percent-savings  

Michael：Anyscale 在 **AMD MI325X** 上用 **Ray + vLLM** 做 **Prefill/Decode 分离**，展示可观成本节省。重点不是「只在 NVIDIA 上成立」——异构加速器上也能落地 PD 分离。

![用 Codex 或 Claude Code 对接自建 vLLM](slides/05_codex_claude.webp)

文档（屏幕）：https://docs.vllm.ai/en/latest/serving/integrations/codex  

口播要点：

- 若想用开源模型替代 OpenAI / Anthropic，可先 `vllm serve`（例如 Gemma 4），再把 **Codex / Claude Code** 指到自建 endpoint；
- 在熟悉的 agent harness 里直接试验开源模型；
- 文档还覆盖 **OpenClaw**、其他 agent / Open Code 等集成；
- 工具调用质量持续改进——欢迎反馈，因为这些 harness 正通过 vLLM 服务海量 tokens。

---

## 4. 模型日零支持：MiniMax M3、Laguna-M.1、GLM 5.2

![Day-0 Support for MiniMax M3](slides/06_minimax_m3.webp)

博文：https://vllm.ai/blog/minimax-m3-vllm  

口播要点：

- MiniMax 系列在 **agentic coding** 上很强；
- **Day-0** 发布即带专门训练的 **Eagle 3** 投机解码 checkpoint；
- 支持新型 **稀疏注意力**（稀疏化的 grouped query attention），类似 DeepSeek V3.2 / GLM 上的 sparse MLA；
- **InferDex** 图（屏幕右侧）显示 Day-0 同时覆盖 **NVIDIA 与 AMD** 等多平台。

![Day-0 Support for Poolside Laguna-M.1](slides/07_laguna_m1.webp)

Recipe：https://recipes.vllm.ai/poolside/Laguna-M.1  

Michael：相对前代是扎实提升；面向 **agent coding** 与长上下文；有 recipe 可跟。

![Day-0 Support for GLM 5.2 in vLLM 0.23](slides/08_glm52.webp)

Recipe：https://recipes.vllm.ai/zai-org/GLM-5.2  

口播：若用过 GLM 5 / 5.1，5.2 的额外性能点包括架构上的 **index share**——摊销计算索引的成本，层数多时仍更易扩展。团队还在 Hopper / Blackwell 上继续冲性能，并训练新的投机解码器。

![Join the Sprint for GLM 5 Performance](slides/09_glm52_sprint.webp)

Issue：https://github.com/vllm-project/vllm/issues/46654 · Slack **`#sprint-glm52`**  

号召社区一起把 GLM 5.x 性能推上去。

---

## 5. RL at 1T Scale：prime-rl Deep Dive

![RL at 1T Scale with prime-rl and vLLM](slides/10_rl_1t_scale.webp)

博文：https://primeintellect.ai/blog/rl-at-1t-scale  

Michael：Prime Intellect 在 **约 1 万亿参数规模**上做 RL（例如围绕 GLM5 一类大模型），并与 vLLM 深度协作。对「训练侧如何吃满推理引擎」的人很有参考价值——Office Hours 也越来越常覆盖 **post-training / RL** 与 serving 的交界。

---

## 6. vLLM v0.23 发布要点

![vLLM v0.23 Highlights](slides/11_v023_highlights.webp)

屏幕标题数字：**408 commits** from **200 contributors**，含 **63** 位新贡献者。

### Models & Engine Core（屏幕）

- **DeepSeek-V4** 成熟化：sparse MLA metadata 与 V3.2 解耦（#44699）；Blackwell 上 **TRTLLM-gen sparse-MLA** 注意力（#43827）；Mega-MoE 的 **EPLB**（#43339）；
- **Model Runner V2** 成为 Llama & Mistral dense 默认（#43458）；加上 **FlashInfer sampler**（#42472）与 **breakable CUDA graphs**（#44050）；
- **Gemma 4 Unified（encoder-free）**（#44429）：raw patches + 16 kHz waveforms 直接投影进 LM 空间；另有 **Gemma 4 MTP**（#43241）；
- 新模型：**Step-3.7-Flash**、**Cosmos3 Reasoner**、**Granite Speech Plus**、**JetBrains Mellum v2**；
- **MRv2 pipeline-parallel bubble elimination**（#42187）：长 prefill 上最高约 **3.17×** tok/s（屏幕条件：MiniMax-M2.7 FP8，GB200，PP=4，128k/1k）。

### Hardware, Serving & API（屏幕）

- **AMD RDNA3** 原生 **W4A16** kernel（gfx1100，RX 7900 XT/XTX，#41394）：相对 Triton bf16 约 **2.5–4.2×**；
- NVIDIA：CUTLASS FP8 scaled-mm bypass 在 Hopper 约 **+20%**（#43706）；Triton MoE 在 Hopper 成默认（#44220）；ViT 的 FP8 FlashInfer attention（#38065）；
- **Multi-tier KV cache offloading**：经 **NIXL** 到对象存储二级层（S3/MinIO，#41968）；具备能力的 connector 默认开 **HMA**（#41847）；**per-request offloading policy**（#43205）；
- **Anthropic Messages API**：structured output + effort/thinking（#42396）；messages 数组里的 system-role（#44283）；
- **Rust frontend**：streaming generate、dynamic LoRA endpoints、`/version` & `/server_info`、新 tool parsers；
- **Unified parser**：reasoning + tool-call 统一到 **`Parser.parse()`**（#44267）；
- 多模态：每步 **O(log n)** MM-item 处理（#44212）；自动选择已注册 video loader（#44126）；
- Transformers v5 兼容；**EPLB async by default**（#43219）；依赖 **ROCm 7.2.3**、**FlashInfer v0.6.12**。

口播强调：异步 EPLB 终于稳到可默认——大 EP 部署应看到收益；统一 parser 让 reasoning / tool-call 不必两套解析。

---

## 7. 闪电话题：DeepLearning.AI 上的免费 vLLM 课程

![Lightning topic：vLLM course on DeepLearning.AI](slides/12_course_intro.webp)

**Cedric Clyburn** 登场。约半年前与 **Andrew Ng** 团队立项；起初想做量化专题，后来扩成完整「优化 → 部署 → 基准」工作流。

![课程已在 vLLM Blog 公告](slides/13_course_blog.webp)

博文：https://vllm.ai/blog/deeplearning-ai-vllm-course  

![可视化 KV Cache 与量化下的 GPU 内存](slides/14_course_viz.webp)

Cedric：自己也曾不完全理解推理链路，因此花大量时间把 **KV Cache 计算**、**量化与 GPU 内存**画清楚——从发起到拿到结果的每一步。

![课程工作流：Compressor → vLLM → GuideLLM](slides/15_course_workflow.webp)

模式（口播 + 屏幕）：

1. 用 **LLM Compressor**（如 GPTQ）量化模型（示例 **Qwen**）；
2. 用 **vLLM** 部署并看 metrics；
3. 用 **GuideLLM** 做基准 / eval。

平台提供 **Jupyter sandbox**，可在 CPU 上跑 Qwen——解决「没 GPU 怎么练手」。

![课程 CTA 与链接](slides/16_course_cta.webp)

课程（屏幕）：https://deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm  

口播：约 **1–1.5 小时**；**完全免费**；感谢 Sasha、Michael、**Sawyer** 在内容上的关键帮助。聊天区已有人贴链接；观众 emoji 反应热烈。

Michael：交接给 Christopher 做主专题。

---

## 8. 专题交接：Christopher 与 Semantic Router

![Today special topic 标题页](slides/17_special_topic_title.webp)

![Semantic Router 交互式标题：Context-aware routing with redaction and guardrails](slides/18_sr_title_challenge.webp)

**Christopher Nuland**：此前在 Cedric 团队约三年，几周前转任 Red Hat AI **北美 Chief AI Architect**——同时站在 scientist / engineer 两侧。约一年前 Cedric 就跟他聊过课程想法，祝贺课程落地。

本场不只介绍 **vLLM Semantic Router** 做什么，还讲：

- 实现上的关切；
- 如何用 **redaction（脱敏）** 与 **guardrails** 一起缓解落地风险；
- 他自己在 **home lab** 与客户 POC 上的做法。

侧栏 **The Challenge**（屏幕）：语义路由让推理更聪明——但当一个**简单问题**里夹着**敏感数据**时怎么办？**复杂度本身保护不了**私有信息进入 SaaS 模型。本 demo 展示：**对敏感度感知的分类 + 脱敏**，在仍可借用前沿模型的同时守住数据。

---

## 9. 挑战：Agentic 场景下的数据泄漏

![The Agentic Problem：缺少敏感度意识](slides/19_agentic_problem.webp)

典型画面：多种 agent（规划、工具调用等）彼此通信。企业开始需要 **semantic routing**——按领域（财务、代码……）、按成本/延迟/隐私/安全/模态等信号选后端。

Christopher：只按「难不难」路由时，一个夹着工资/凭证的简单问题仍会进廉价 SaaS——**提示词里的私有数据跟着走**。这是 agentic 工程落地时反复出现的泄漏面。

---

## 10. 问题：只看复杂度不够

![The Problem: Complexity Alone Isn't Enough](slides/20_complexity_not_enough.webp)

屏幕要点（OCR + 画面核对）：

- **Data Leakage**：敏感 PII、凭证、财务数据被送到外部 LLM；
- **Compliance Violations**：GDPR / HIPAA / SOX 等；
- 传统语义路由「一维」：只分类问题有多难；
- 根因：**Semantic routing classifies complexity but has no concept of sensitivity.**  
  例：含某人薪水的简单算术 → 因「简单」进 SaaS，但私有数据在 prompt 本身。

---

## 11. Semantic Router 做什么：Athena 0.2

![What Semantic Router Does](slides/21_what_sr_does.webp)

定位（屏幕）：坐在 LLM 后端前的 **request classifier**——**system-level intelligence for mixture-of-models**。

**Core Capabilities**

- **Semantic classification**：看请求**内容**（不只 headers），理解意图与复杂度；
- **Policy-driven routing**：信号-决策规则决定哪类请求进哪类模型；
- **Safety-aware signals**：神经分类器把 jailbreak / PII / hallucination 等当作路由信号；
- **Semantic caching**：**HNSW** 向量相似抓释义重复，不只精确匹配。

**Key Design Principles**

- **Zero code changes**：全程 OpenAI 兼容；客户端可发 `model: "auto"`；
- **Transparent to clients**：经 **Envoy ExtProc** 挂在 Envoy 与后端之间，无需改 SDK；
- **Kubernetes-native**：**IntelligentPool** / **IntelligentRoute** CRD、Helm、HPA；
- **1,800+ languages**：**mmBERT-32K**（屏幕：**307M** 参数）多语分类。

侧栏：**Athena 0.2** 含 **11** 种模型选择算法——从静态路由到 **Elo** 学习与 **Thompson sampling**。「One router, many models, automatic optimization.」

口播：项目完全开源，对接任意 OpenAI 兼容后端。

---

## 12. 架构：Envoy ExtProc 路由流水线

![Architecture: The Routing Pipeline](slides/22_architecture_pipeline.webp)

流水线示意（屏幕）：**CLIENT → ENVOY → ExtProc → BACKEND**（vLLM / Cloud 等）。

- 客户端打到端口 **8899**（屏幕侧栏），OpenAI 兼容 API；
- **Classification Engine**：mmBERT-32K 等神经分类器；
- **Signal-Decision Architecture**：关键词、分类器分数等信号进入布尔表达式 / DSL；
- **Semantic Cache**：HNSW 相似缓存；
- ExtProc 用 gRPC 拦截、分类、改写路由目标，对客户端透明。

---

## 13. Signals & Decisions：路由大脑

![Signals & Decisions](slides/23_signals_decisions.webp)

**Priority-Based Evaluation**（屏幕）：决策按**优先级**评估，**第一条匹配的规则获胜**；安全类规则可在路由决策前 **fire**。

信号侧示例：

- **Anchor prompts + cosine similarity**：用锚点抓释义意图，不只关键词；
- 神经分类器：jailbreak、PII 等；
- 可观测性：`vsr-*` 响应头等。

决策 DSL 把人类可读规则编译为可执行策略（屏幕示例含 `IF jailbreak_detected OR pii_detected`、`selected-model: local-qwen3-coder` 一类片段——**以屏幕为准**）。

Christopher 强调：落地失败常见原因是**不看置信度、不调锚点**——后面成本优化一节展开。

---

## 14. 成本优化：锚点、置信度与微调到 98.5%

![Enterprise Cost-Optimized Routing](slides/24_cost_optimization.webp)

### Home lab 设定（口播）

Christopher 的用例：在 **home lab**（口播提到当时有 **385B** 量级本地能力，**以口播为准**）与外部 SaaS 之间路由。他把复杂度分成 **simple / medium / complex / reasoning** 四档——预留将来不止「本地 vs 云」两档。

流程：先看路由结果相对验证集是否误路由，再盯 **confidence scores**。锚点示例：希望「法国首都是什么」与「德国首都是什么」对「首都类」锚点都有高置信。**Agentic / 软件开发**类请求更难，更要调锚点与模型。

### 屏幕数字（核对）

| 指标 | 数值 |
| --- | --- |
| 预训练嵌入复杂度分级准确率 | **80.4%**（约 1/5 误路由 → 错模型/错成本档） |
| 微调后 | **98.5%**（204 测例中仅 3 错，均在 MEDIUM/COMPLEX 边界） |
| 微调方法 | **BatchAllTripletLoss** + 合成数据 |
| 训练样本 | 仅 **805** 例，约 **+18%**（屏幕亦写 **+18.14%**） |
| 企业负载下留在免费本地 | **86%** requests |
| P50 路由延迟 | **40 ms** |
| 相对推理开销 | **0.4%** |
| 选择算法数 | **11** |

口播：初始约 **80%**「成功率」（按自建验证集的误路由 + 低置信定义）；微调嵌入并做 SDG 扩展锚点后，验证集到 **98.5%**。

**核心劝告**：Semantic Router **不是** day-one 开箱即完美——必须注入**自己的领域知识**（锚点 + 适度微调）。

---

## 15. 五级敏感度与 Routing Matrix

![2D Routing：复杂度 × 敏感度](slides/25_sensitivity_matrix_intro.webp)

屏幕标题 **2D ROUTING / Two Dimensions for Every Request**：每个请求在两轴上打分——**Complexity（SIMPLE→REASONING）** 与 **Sensitivity（PUBLIC→NEVER_EGRESS）**。侧栏金句：**Complexity tells you where to route. Sensitivity tells you whether you can.** 由此形成 **4 × 5** 的路由矩阵，决定「脱敏后仍可上 SaaS」还是「必须留本地 / 阻断」。客户落地时，不再是一维「难不难」。

![Five Sensitivity Levels 与两阶段检测](slides/26_sensitivity_levels.webp)

**五级敏感度**（屏幕 + 口播对齐）：

1. **PUBLIC**
2. **INTERNAL**
3. **CONFIDENTIAL**
4. **REGULATED**
5. **NEVER_EGRESS**（安全事件、漏洞报告等——**上下文本身有毒**，任何 egress 都阻断）

**Two-Phase Detection**（屏幕）：

- **Phase 1: Keywords**——快速正则（如 `salary`、`dev.example.com`、`SEC`）；**25+** 关键词抓明显项；
- **Phase 2: Embeddings**——内部系统名、项目名、集群细节等用锚点/嵌入相似度抓主题敏感；

可配置动作：**REDACT**（脱敏后仍可走 SaaS）或 **NEVER_EGRESS**（直接挡）。屏幕称在 **125** 条测试 prompt 上 **100%** 准确；敏感度相关微调从约 **88.8%** 基线抬起（**以屏幕为准**）。

![The Routing Matrix](slides/27_routing_matrix.webp)

矩阵：**行 = 复杂度（Simple / Medium / Complex / Reasoning）** × **列 = 敏感度（Public / Internal / Confidential / Regulated / Never）** → 每格是策略：

- **REDACT → SAAS**（橙）：例如 Public 各复杂度；Internal 的中高复杂度；部分 Confidential；
- **LOCAL**（绿）：**REGULATED** 与 **NEVER_EGRESS** 全列本地；Internal+Simple；Confidential 的部分格等。

**设计选择（屏幕）**：

- **REGULATED → 永远本地**（合规重于模型质量）；
- **NEVER_EGRESS → 永远本地**（安全上下文有毒）；
- **REASONING + CONFIDENTIAL → 本地**：研究显示推理痕迹可能重建被脱敏实体（**「Leaky Thoughts」**）；
- **20** 个格子都是可配置策略——银行与开发商店可共用平台、不同阈值；
- **INTERNAL + SIMPLE → 本地**：简单查询不值得付脱敏开销。

口播：该客户 POC 更想要 **redaction** 而不是一律 block；仅少数场景硬挡 egress。

---

## 16. Trust Boundary、脱敏流水线与 Defense in Depth

![Trust Boundary on OpenShift](slides/28_trust_boundary.webp)

**Trusted Zone**（如 **OpenShift** 集群）：应用控制是纵深的一层；**NetworkPolicy default-deny egress**——只有带正确角色/标签的 **redaction service** 能出站。即使应用层检查失败，网络层仍挡住意外 SaaS 调用。

![How Redaction Works](slides/29_redaction_pipeline.webp)

流水线（屏幕）：**Input → Classify → Redact → Egress Guard → SaaS → Output Scan**

- **Presidio** 检测实体（屏幕：**23** recognizers + **6** custom）；
- **GLiNER** 抓领域实体；
- **确定性占位符**（如 `<PERSON_1>`、`<MONEY_1>`）——可逆、无数据丢失；SaaS 看到稳定别名；
- 屏幕：**98.5%** entity detection recall；**100%** roundtrip fidelity。

![Defense in Depth — Three Independent Layers](slides/30_defense_in_depth.webp)

三层（屏幕）：

1. **Service / 应用层**——Semantic Router + guardrails-service（输入/输出）；快速确定性模式 + 对未知模式的推理；
2. **Egress 层**——口播提到 **NeMo Guardrails** / 策略引擎等；还可叠 **NVIDIA OpenShell** 一类隔离 agent 运行时（ASR 常听成 Open Shell，**以专名为准**）；
3. **Platform 层**——OpenShift / Kubernetes **default-deny NetworkPolicy**。

结论：**没有单点失效**——应用控制是纵深，**平台才是强制边界**。

---

## 17. 基准数字与生产架构（含 llm-d）

![Benchmark Results](slides/31_benchmarks.webp)

屏幕汇总：

| 指标 | 数值 |
| --- | --- |
| Classification Accuracy | **100%** |
| Macro F1 | **1.000** |
| Redaction Recall | **98.5%** |
| Roundtrip Fidelity | **100%** |
| Guardrails Accuracy | **100%** |
| 测试 | **60+** passed，**0** failed |
| 微调 | BatchAllTripletLoss，**805** 合成例；CPU-only；**23M** 参数模型；**< 2 hours** |

口播谨慎：对客户说「100%」容易变成合同承诺；合成约 **1400** 锚点问题，约 **20%** 作验证。完整企业若面对成千上万渗透点，更现实的目标是行业常说的 **「5 个 9」**（**99.999%**）量级——他想证明的是：**正确配置时，五个九是可能的方向**。

![Production Architecture with llm-d](slides/32_production_architecture.webp)

生产示意：

- **Semantic Router** 分类并路由；敏感数据尽量不离开可信区；
- 与 **llm-d** 叠用：语义/上下文路由之后，再做 **prefix-aware** 选副本，复用正确位置的 **KV cache**；
- Envoy → classify →（本地 vLLM pods / 前缀缓存）→ 必要时经脱敏出站；
- **Routing covers ingress；Guardrails cover egress**——合起来：敏感数据逃不出去。

口播：Envoy 类路由很轻，可与 llm-d 的路由 **daisy-chain**；不必绑死在一种路由器上。不熟悉 llm-d 的听众应去看该项目——从 vLLM 社区长出的分布式推理 / 模型舰队工具。

---

## 18. AI Platform、Agent Gateway 与 Live Demo

![The AI Platform 示意](slides/33_ai_platform.webp)

把 routing-services、redaction-services（Presidio + GLiNER）、模型/SaaS、平台策略收成一张「AI Platform」图（屏幕标题区亦出现 Practice / Praxis 语境——与后续 #58 的 Praxis 叙事相关，**本场以架构图为准**）。

![Semantic Router in agentgateway](slides/34_agent_gateway.webp)

屏幕架构：**CLIENT**（`model: "auto"`）→ **agentgateway**（Gateway API 代理，缓冲 body）经虚线 callout 调 **vLLM Semantic Router ExtProc（gRPC :50051）**——分类域（math/law/science…）、检测 PII/jailbreak、选定 model/LoRA——再把变异后的请求（如 `model: math-expert`）打到 **vLLM backend**（base + 多个 LoRA）。侧栏：**路由逻辑在网关，不在客户端**；平台可集中改模型/适配器/安全策略；PII & jailbreak 在到达任何模型或外部边界前执行。「One endpoint, many specialists—the router decides, the gateway enforces.」视频描述亦强调其 **upstream integration into Agent Gateway**。Christopher：会另发可下载投影片与链接（交互 demo 本身不便打包）。

### Live Demo（home lab）

![Live Demo 菜单：五类样例](slides/35_live_demo_menu.webp)

样例按钮（屏幕）：

- **PUBLIC: CAP theorem**
- **REGULATED: Financial review**
- **INTERNAL: Architecture review**
- **CONFIDENTIAL: HR / PII**
- **NEVER_EGRESS: Security incident**

口播彩蛋：当天早上 home lab **断电**，演示前一直在祈祷服务恢复——最终连上，请求真实打到 lab API。

![PUBLIC 样例：复杂度与路由决策面板](slides/36_demo_public_cap.webp)

公开/低敏感问题：复杂度分类（如 SIMPLE）后走相应路由；面板展示 Classification / Routing Decision / 可选 Redaction。

![CONFIDENTIAL HR：脱敏前后对照](slides/37_demo_confidential_hr.webp)

示例（屏幕）：

> Draft a performance improvement plan for **Joshua** … salary is **$185,000**  
> → Draft … for **`<PERSON_1>`** … salary is **`<MONEY_1>`**

随后 **Egress Guard Verification** 与最终 Result。脱敏后的请求才允许出站（或按矩阵改走本地）。

![NEVER_EGRESS：安全事件被挡在本地](slides/38_demo_never_egress.webp)

示例涉及活跃利用的 CVE、auth 服务、incident response 等。屏幕分类：

- Sensitivity：**NEVER_EGRESS**（keyword 路径）；
- Complexity：**MEDIUM**；
- Routing：**LOCAL ONLY**（口播：起初可能像会出站，但 egress 判定后打回本地模型）。

Christopher：演示结束；会分享静态幻灯片与链接；需整点离开，但仍留几分钟问答。

---

## 19. 收束与社区 CTA

![Get involved with the vLLM Community](slides/39_get_involved.webp)

贡献 PR / 评论 RFC / `good first issue`；给 Office Hours 反馈；加入 **slack.vllm.ai**；Red Hat 招聘 vLLM 工程师。

![Thank you — see you in two weeks](slides/40_thank_you.webp)

感谢页四人：Michael、Saša、Christopher、Cedric。  
Michael 收尾确认：**July 9** 休息；约 **July 16** 回归并有特别嘉宾。

---

## 20. Q&A 全记录

时间约 **54:03** 起。**不把** Thank you / Get involved 页当作问答截图。

### Q1（Gerald）：超大输入（如 100K tokens）时路由 / 流式怎么办？

**A（Christopher）**：POC 与 home lab 都遇到过。做法：对上下文建 **index**，语义分析主要跑在**最近新增**片段上，必要时再与全量索引对照。到 **50k–60k+**、尤其 **100K+**，对整段做语义路由会开始垮——必须拆成更小的上下文单元，且**最近内容通常最重要**。

流式：需要按块评估的 **blocker/队列**；他们把实时分析优化到约 **40 ms**，仍跟不上该客户流速，队列堆积。不认为绝对不可能，但 POC 里**没有**看到有意义的流式结果。

### Q2（续 / Gerald 等）：多轮 agentic、大量 prefix cache hit 时，中途换模型会不会很怪？

**A（Christopher）**：确实见过问题。因此才索引上下文：分析只用最近重要片段，但**转发时仍附上完整上下文**。即便如此，缓存层面仍有难点——多轮重复本是 KV 优化机会，却与「中途改路由」冲突。需要社区更多研究；与 **llm-d** 的 KV 管理结合可能有空间。他承认这是当前 drawback。

### Q3（Ben Browning）：脱敏会不会改变语义 / 破坏 harness 与模型之间的反馈环？

**A（Christopher）**：这被写进锚点训练——何时走 redaction 路由。他们**没有**把「脱敏是否伤语义」再反馈进在线环（怕加延迟）。该客户脱敏主要替换**名词性敏感项**（人名、金额、SSN、代码库密钥等），发现对解题语义影响不大。难点在编码场景：模型可能把 `key1`/`key2` 写回仓库，需要再映射回真实密钥——后来用 **Jinja** 一类模板注入配置（ASR：jingga）。客户更关心「出信任边界前拦住」，而非完美解脱敏。

### Q4（观众）：延迟侧能否用投机解码（教师-学生）？

**A（Christopher）**：在 guardrail 路径探索过，仍早；从 POC 进生产试点时会作为优化项。随后他需离会，留下 Slack / LinkedIn 联系方式。

### Q5（Gerald → Michael）：长上下文下投机解码怎么看？

**A（Michael）**：许多 Eagle 系投机器曾偏短样本，而非超长推理轨迹；工作负载变长后要对齐训练（序列并行 / ring attention 等）。若接受长度在长短上下文可维持，则长上下文下投机**收益往往更大**：每生成一 token 都要读整段 KV；一次推测 5 个、接受 3 个，等于一次读完 100K cache 换 3 个 token。当长 KV 与权重大打内存带宽时，投机甚至能加速高吞吐长上下文。这也是 Speculators 方向持续做长上下文质量的原因。

收尾：感谢留下的观众；**7/9** 休息，**7/16** 再见。

---

## 21. 工程经验

1. **复杂度 ≠ 安全**：只按难易路由时，夹带薪水/凭证的「简单题」仍会进 SaaS——必须把 **sensitivity** 做成一等公民信号。  
2. **看置信度、调锚点**：采用失败的第一大原因是不看 confidence、不改 anchors；预训练嵌入约 **80%** 档准确率不够企业用。  
3. **少量合成数据 + BatchAllTripletLoss** 就能把复杂度分级推到约 **98.5%**（本场：**805** 例、CPU、**<2h**、约 **23M** 参数模型）。  
4. **领域知识不可省**：Semantic Router 需要你提供自己的 use-case 锚点与策略，而不是 day-one 万能。  
5. **Routing Matrix 可配置**：同一平台，银行与开发商店可以有完全不同的 20 格策略。  
6. **REASONING + CONFIDENTIAL 慎出站**：「Leaky Thoughts」——推理痕迹可能重建脱敏实体。  
7. **脱敏要可逆且确定性**：`<PERSON_1>` 一类占位保证 roundtrip fidelity；Presidio + GLiNER 分工抓通用与领域实体。  
8. **纵深防御**：Router/Guardrails（应用）+ Egress 策略 + **default-deny NetworkPolicy**（平台）——平台层才是强制边界。  
9. **对客户慎说 100%**：基准上的满分不等于合同 SLA；用合成+验证集讲清楚外推边界，目标可对齐「五个九」叙事。  
10. **与 llm-d 叠加**：先语义/敏感度路由，再 prefix-aware 选副本——Envoy 链可 daisy-chain，不必二选一。  
11. **长上下文要切片**：整段 50k–100k 做语义分类易垮；分析最近片段，转发仍带全上下文。  
12. **流式实时分类仍难**：即便 **~40 ms** P50，仍可能跟不上流式到达率。  
13. **多轮换模型有代价**：打乱 prefix cache 与对话一致性；需要更多 KV/会话亲和研究。  
14. **Agent Gateway 上游化**：把 PII/jailbreak/路由变成网关能力，而不是每个应用自造轮子。

---

## 22. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易错处 |
| --- | --- | --- |
| 专名 vLLM | 投影片 **vLLM** | ASR：VLM / BLM / VM / VL and |
| Christopher Nuland | 标题页 **Nuland** | ASR：Nulan / Newland |
| Cedric Clyburn | 标题页 **Clyburn** | ASR：Klyurn |
| MiniMax M3 | 屏幕 **MiniMax** | ASR：Miniax |
| llm-d | 口播/生态 | ASR：LLMD / LMD |
| OpenShift | 屏幕 **OpenShift** | ASR：偶发 Open Shell（与 NVIDIA OpenShell 工具需区分语境） |
| Jinja | 口播模板注入 | ASR：jingga |
| SaaS | 屏幕 **SaaS** | ASR：SAS |
| Athena 0.2 | 屏幕侧栏 | 口播有时只说 release |
| mmBERT-32K | 屏幕 **307M**；1800+ 语言 | — |
| 选择算法 | **11** | — |
| 预训练→微调准确率 | **80.4% → 98.5%** | 口播「约 80%」「98.5」 |
| 训练样本 | **805**；屏幕 **+18% / +18.14%** | — |
| 本地请求占比 | **86%** | — |
| P50 路由延迟 | **40 ms** | Q&A 流式优化亦提 40 ms |
| 开销 | **0.4%** vs inference | — |
| 基准五连 | 100% / 1.000 / 98.5% / 100% / 100% | 口播对「100%」持合同谨慎 |
| 微调模型规模 | 屏幕 **23M**；**<2 hours** CPU | — |
| 合成锚点题 | 口播约 **1400**；约 **20%** 验证 | — |
| 「五个九」 | 口播 **99.999%** 量级目标 | ASR：59s |
| v0.23 | **408** commits / **200** contributors / **63** new | — |
| 生态 stars | 屏幕 **84K+**；**>2800** contributors | — |
| PD 节省 | 屏幕 **Up to 67%**（Ray+AMD） | — |
| PP 气泡消除 | 屏幕最高约 **3.17×** tok/s | — |
| RDNA3 W4A16 | 屏幕 **2.5–4.2×** vs Triton | — |
| 场次 | 第 **52** 场；日期 **2026-06-25** | — |
| 休息 / 下场 | **July 9** break；约 **July 16** 回归 | — |
| home lab 规模 | 口播 **385B** | **以口播为准**，屏幕未单列 |
| 敏感度基线 88.8% | 屏幕 Phase-2 侧栏 | OCR 略糊，**以屏幕为准** |

未在屏幕出现、仅口播带过的客户 POC 细节（具体行业、渗透面规模）保留语境，**以当事人说明为准**。Christopher 表示会另发专题幻灯片链接——若与本笔记截图文字有出入，以他事后公布的静态 deck 为准。

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=QoHlqjSkNoo |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1hqDA046cxyMbV_x8UX472xK9x3WsIn8c9513kulec_Y/ |
| 报名 | https://red.ht/office-hours |
| Semantic Router 仓库 | https://github.com/vllm-project/semantic-router |
| Athena 入门（Red Hat Developer） | https://developers.redhat.com/articles/2026/03/25/getting-started-vllm-semantic-router-athena-release |
| Christopher 配套实验仓 | https://github.com/cnuland/hello-chris-semantic-router-athena |
| DeepLearning.AI 课程 | https://deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm |
| 课程博文 | https://vllm.ai/blog/deeplearning-ai-vllm-course |
| Ray+AMD PD 博文 | https://anyscale.com/blog/ray-vllm-prefill-decode-disaggregation-amd-mi325x-67-percent-savings |
| Codex 集成文档 | https://docs.vllm.ai/en/latest/serving/integrations/codex |
| MiniMax M3 博文 | https://vllm.ai/blog/minimax-m3-vllm |
| Laguna-M.1 recipe | https://recipes.vllm.ai/poolside/Laguna-M.1 |
| GLM 5.2 recipe | https://recipes.vllm.ai/zai-org/GLM-5.2 |
| GLM sprint issue | https://github.com/vllm-project/vllm/issues/46654 |
| prime-rl 1T blog | https://primeintellect.ai/blog/rl-at-1t-scale |
| Slack | https://slack.vllm.ai |

---

## 24. 附录：本场时间线

| 时间 | 段落 |
| --- | --- |
| 00:00–01:12 | 开场、第 52 场、嘉宾介绍 |
| 01:12–约 08:00 | 议程、生态、Ray+AMD PD、Codex/Claude Code |
| 约 08:00–15:00 | MiniMax M3、Laguna-M.1、GLM 5.2、sprint、prime-rl |
| 15:00–21:24 | v0.23 亮点 |
| 21:24–26:03 | Cedric：DeepLearning.AI vLLM 课程 |
| 26:03–约 38:00 | Semantic Router 动机、能力、架构、信号、成本/微调 |
| 约 38:00–50:00 | 敏感度矩阵、脱敏、纵深防御、基准、llm-d 生产图、Agent Gateway |
| 约 50:00–54:03 | Home-lab live demo（五类样例） |
| 54:03–约 1:04:34 | Q&A 与收尾（7/9 休息、7/16 回归） |
