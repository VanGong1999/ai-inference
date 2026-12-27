# vLLM Office Hours #34｜AI-Powered vLLM Semantic Router（2025-10-09）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场与日程、**Michael Goin** 的近两周社区更新与 **vLLM v0.11.0** 发布要点，以及 **Huamin Chen** 专题：**vLLM Semantic Router**（问题动机、`model: "auto"`、ModernBERT 分类 / PII / Jailbreak、架构、Router Reasoning Bench、live demo、RouterArena、生态与 Q&A）。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #34] AI-Powered vLLM Semantic Router - October 09, 2025** |
| 视频 | https://www.youtube.com/watch?v=b-ciRqvbtsk |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 27** 集） |
| 时长 | **约 1:03:56**（本地 `ffprobe` **3835.67 s**；源片 **1920×1080** @30fps） |
| 上传 / 场次 | 场次日期 **October 09, 2025**；YouTube `upload_date` **20251010**；频道 **Red Hat** |
| 主持 | **Saša Zelenović**（Principal PMM, Red Hat） |
| 项目更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Huamin Chen**（Distinguished Engineer, Red Hat） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1cSQPNtwvHdKzh3Da6X7LSTBD6rnE3OYWRv7pimC6ktE)（导出 PDF **27** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Semantic Router | 仓库 https://github.com/vllm-project/semantic-router · 文档站 https://vllm-semantic-router.com/ |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM Community Updates – Recent announcements, blogs, and roadmap items |
| 16:56 | vLLM Release Update – Latest version highlights |
| 25:34 | AI-Powered vLLM Semantic Router Deep Dive |
| 1:00:25 | Q&A and Community Discussion |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`subs/video.en.srt` → `subs/en_phrases.txt` / `transcripts/`）。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLAM/VLM/Vellum、**Saša Zelenović**→Sasha Zelanovich、**Huamin**→Quang Minh、**ModernBERT**→modern BERT、**ExtProc**→XProc/X-block、**gpt-oss**→GPT OS/JSS、**Mistral**→mission、**Jailbreak**→geobration、**PipelineRL** 口播未直呼全名等）。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。Demo / RouterArena / Q&A 取自源视频 **1920×1080** 全幅帧（右侧保留讲者摄像头条，未裁窄）。动画递进页只保留最终完整页。未用结尾「Thank you, and see you in two weeks!」收尾页充当问答截图；问答阶段 Huamin 已停止共享，画面以讲者摄像头为主。

---

## 目录

1. [开场：第 34 场、日程与公告](#1-开场第-34-场日程与公告)
2. [Michael：近两周项目亮点](#2-michael近两周项目亮点)
3. [Michael：vLLM v0.11.0 发布要点](#3-michaelvllm-v0110-发布要点)
4. [交接：Semantic Router 专题开场](#4-交接semantic-router-专题开场)
5. [问题：模型选型与参数细调为何容易做错](#5-问题模型选型与参数细调为何容易做错)
6. [比喻：从汇编式 GenAI 开发到高级语言](#6-比喻从汇编式-genai-开发到高级语言)
7. [架构：Rust 分类核心 + Go ExtProc + Envoy](#7-架构rust-分类核心--go-extproc--envoy)
8. [能力清单：auto 路由、缓存、防护](#8-能力清单auto-路由缓存防护)
9. [Live Demo：日志、PII、Jailbreak、auto vs 显式模型](#9-live-demo日志pii-jailbreakauto-vs-显式模型)
10. [Router Reasoning Bench 与图表数字](#10-router-reasoning-bench-与图表数字)
11. [生态、里程碑、RouterArena 与收束](#11-生态里程碑routerarena-与收束)
12. [Q&A](#12-qa)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)
15. [本场关键链接速查](#15-本场关键链接速查)
16. [附录：本场时间线](#16-附录本场时间线)

---

## 1. 开场：第 34 场、日程与公告

![标题页](slides/01_title.webp)

![开场直播画面](slides/30_live_open.webp)

**Saša Zelenović** 欢迎大家来到 **Office Hours #34**：自己与左侧 **Michael** 已合办 **34** 场、超过一年半。今天两块内容：

1. **vLLM v0.11.0**（Michael）
2. **AI-Powered vLLM Semantic Router**（**Huamin Chen**，Red Hat Distinguished Engineer）

口播确认 Semantic Router 开源大约 **一个月**；GitHub 已约 **2,000 stars**。

![议程 / What’s new](slides/02_agenda_whats_new.webp)

![议程直播画面](slides/31_live_agenda.webp)

**即将到来的 Office Hours（幻灯）**

| 日期 | 主题 |
| --- | --- |
| **TODAY** | AI-Powered vLLM Semantic Router |
| **Oct. 23** | How to build and contribute to vLLM（首尔 Meetup 同款，适合新手） |
| **Nov. 6** | Break. Working on a surprise!（口播：苏黎世 **IBM** 场地，欧洲首场 Meetup，目标约 **200** 人现场，并争取直播） |
| **Nov. 20** | **vLLM-triton-backend**：只用 Triton 在 NVIDIA / AMD 上冲 SOTA |

**Red Hat AI 活动（幻灯页）**

![Red Hat AI Events](slides/03_redhat_ai_events.webp)

| 活动 | 日期 | 要点 |
| --- | --- | --- |
| **Red Hat AI: What’s New & What’s Next** | **October 14, 2025** | Cost / Complexity / Control / Scalability；报名 **red.ht/whats-new-whats-next** |
| **Red Hat AI: Day of Learning** | **October 16, 2025** | 四条赛道 × 每条三场：Fast inference / Model customization / Agentic AI / Hybrid cloud；报名 **red.ht/ai-day-of-learning** |

口播补充：下周发布 **Red Hat AI 3**；Day of Learning 是 Saša 团队筹备数月的活动。

**AMD 免费 GPU 小时**

![AMD Resources](slides/04_amd_resources.webp)

![AMD 直播讲解](slides/32_live_amd.webp)

- **AMD Developer Cloud**，**MI300X 192G HBM**
- Office Hours 参与者免费 **100 hours** credit
- 需要更多：邮件 **sasa@redhat.com**（口播 ASR 误成 alfred@…，以屏幕为准）

---

## 2. Michael：近两周项目亮点

![What is vLLM](slides/05_what_is_vllm.webp)

Michael 先快速回顾 vLLM 定位：开源模型服务的事实标准。

屏幕命令与数字：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8
```

- **Millions of Downloads**
- **>1500 Contributors**
- **>20 Sponsors**
- 模型族示例：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite（**>100 arches**）
- 硬件：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / Ascend / CPU

### 2.1 DeepSeek-V3.2 与 DSA

![DeepSeek-V3.2](slides/06_deepseek_v32.webp)

![DeepSeek 直播页](slides/33_live_deepseek.webp)

- 博客：https://blog.vllm.ai/2025/09/29/deepseek-v3-2.html
- 屏幕标注：**Day 0 support for CUDA, Ascend, MLU!**
- 口播要点：仍可用此前的 dense **MLA**；也可走 **sparse MLA / DSA**——用更便宜的 **indexer** 做全局注意力式检索，再只对选中的 token 做昂贵计算，从而在长上下文上更高效。

### 2.2 PipelineRL：推理中途更新权重

![PipelineRL](slides/07_pipelinerl.webp)

![PipelineRL 直播页](slides/34_live_pipelinerl.webp)

- 链接：https://huggingface.co/blog/ServiceNow/pipelinerl
- 传统 RL：训练与 rollout 交替；即便拆成两套实例，通常仍要等 batch 跑完再做 optimizer step。
- **PipelineRL** 探索：**推理 batch 仍在跑时就更新权重**，甚至**不 flush KV cache**。
- 口播：这类更新通常幅度不大，KV 对「旧权重」略 stale 仍可继续学习；从而提高 rollout 吞吐、更快推指标。

### 2.3 Transformers 后端支撑 Encoder-only

![Encoder Support](slides/08_encoder_transformers.webp)

![Encoder 直播页](slides/35_live_encoder.webp)

- PR：https://github.com/vllm-project/vllm/pull/25174
- 动机：很多人同时用 vLLM 跑 LLM + embedding（向量库 / RAG），但旧式 encoder（BERT / RoBERTa / DeBERTa…）架构繁杂。
- 做法：与 Hugging Face 合作，借助 **Transformers** 模型定义承载多数 encoder-only，并仍可用既有 attention / TP / PP 等抽象。

### 2.4 bota：GPT-OSS-20B + vLLM 的 Dota 2 agent

![bota](slides/09_bota.webp)

![bota 直播页](slides/36_live_bota.webp)

- https://devpost.com/software/bota
- 屏幕：**OpenAI Open Model Hackathon Winner - Wildcard category**
- 评委含 vLLM committer **Simon Mo**、**Roger Wang**（口播）
- 用 **未微调** 的 **GPT-OSS** + prompt/harness，经 vLLM 驱动 Dota 2 角色决策。

---

## 3. Michael：vLLM v0.11.0 发布要点

幻灯页眉统一写着：

> 🎉 **538 commits** from **207 contributors**, including **65 new contributors!** 🎉

![v0.11.0 Model + Engine](slides/10_v011_model_engine.webp)

![直播讲 v0.11](slides/37_live_v011_1.webp)

### 3.1 Model Support（幻灯完整要点）

- **New architectures:** DeepSeek-V3.2-Exp (**#25896**), Qwen3-VL series (**#24727**), Qwen3-Next (**#24526**), OLMo3 (**#24534**), LongCat-Flash (**#23991**), Dots OCR (**#24645**), Ling2.0 (**#24627**), CWM (**#25611**).
- **Encoders:** RADIO (**#24595**), Transformers encoder-only (**#25174**), BERT token classification/NER (**#24872**), pooling multimodal (**#24451**).
- **Data parallel for vision encoders:** InternVL (**#23909**), Qwen2-VL (**#25445**), Qwen3-VL (**#24955**).
- **Speculative decoding:** EAGLE3 for MiniCPM3 (**#24243**) and GPT-OSS (**#25246**).
- **Performance:** GLM-4.1V **916ms TTFT** reduction via fused RMSNorm (**#24733**), GLM-4 MoE SharedFusedMoE (**#24849**), Qwen2.5-VL CUDA sync removal (**#24741**), Qwen3-VL Triton MRoPE (**#25055**), FP8 checkpoints for Qwen3-Next (**#25079**).
- **Reasoning:** SeedOSS reason parser (**#24263**).

### 3.2 Engine Core

- **CPU KV cache offloading with LRU**（#19848, #20075, #21448, #22595, #24251）
- V1：Prompt embeddings、sharded state loading、FlexAttention sliding window、`LLM.apply_model`
- Hybrid allocator：Pipeline parallel、vary hidden sizes
- Async scheduling uniproc executor
- Attention：Hybrid SSM/Attention in Triton；FlashAttention 3 for ViT
- **CUDA graph mode `FULL_AND_PIECEWISE` default（#25444）**——口播重点：V1 以前默认 piecewise（attention 常无 CUDA graph，低 batch 有延迟）；现在 **full + piecewise 并行保留**，低延迟场景也能吃到整模 CUDA graph。
- torch.compile CUDA graph Inductor partition（#24281）

![v0.11.0 Hardware / Quant / Scale](slides/11_v011_hw_quant_scale.webp)

![直播讲硬件与规模](slides/38_live_v011_2.webp)

### 3.3 Hardware & Performance / Quantization

- **NVIDIA:** FP8 FlashInfer MLA（#24705）, FlashInfer BF16 MoE（#25503）
- **DeepGEMM:** 默认开启（#24462）；contiguous layout **5%** throughput improvement（#24783）
- **CPU:** RISC-V（#22112）；ARM 4-bit fused MoE（#23809）
- **AMD:** **ROCm 7.0**（#25178）；GLM-4.5 MI300X tuning（#25703）
- **Intel XPU:** MoE DP accuracy fix（#25465）
- Quant：FP8 / FP4（含 FBGEMM NVFP4）/ W4A8 Machete / Compressed Tensors blocked FP8 MoE

### 3.4 Large Scale Serving

- **Dual-Batch Overlap (DBO)**（#23693）+ DeepEP high throughput + prefill（#24845）——口播：对多节点 DeepSeek V3 类 **decode** 的算通重叠至关重要。
- Data Parallelism：torchrun launcher、Ray placement groups、Triton DP/EP kernels
- EPLB：Hunyuan V1、Mixtral、static placement、reduced overhead
- Disaggregated serving：KV transfer metrics；NIXL MLA latent dimension
- MoE：Shared expert overlap；SiLU kernel for DeepSeek-R1 等
- Distributed：**NCCL symmetric memory**，口播/幻灯约 **3–4%** throughput improvement（#24532），并对 TP 默认开启（#25070）

![v0.11.0 API + V0 Deprecation](slides/12_v011_api_v0.webp)

![直播讲 API / V0](slides/39_live_v011_3.webp)

### 3.5 API、依赖与 V0 退役

- OpenAI：prompt logprobs（含 **logprobs=-1** 全词表）、reasoning streaming、Responses API MCP tools、health **503** on dead engine
- Multimodal UUID caching；Qwen3-Coder XML / Hermes-style tool tokens
- Metrics：V1 TPOT histogram；KV cache 改用 **GiB** 单位
- 依赖：**PyTorch 2.8**（CPU）、**FlashInfer 0.3.1**、**CUDA 13**、**ROCm 7.0**；全局强制 **C++17**
- **V0 Deprecation**：移除 AsyncLLMEngine / LLMEngine / MQLLMEngine 等大量 V0 路径——口播称删掉「数万行」代码；若还有依赖 V0 的能力，请反馈。

Michael 收尾后把舞台交给 Huamin。

---

## 4. 交接：Semantic Router 专题开场

![Special Topic 页](slides/13_special_topic.webp)

![Huamin 开场](slides/40_live_huamin_start.webp)

Huamin 自我介绍（字幕常写成 Quang Minh）：Red Hat；Semantic Router 是近期社区贡献。强调：生态里已有 **AIBrix**、**Production Stack** 等路由项目，本项目差异有两点——

1. 看 **prompt 语义**，找**更成本有效**的模型；
2. 面向 **企业多合规 / 多客户端** 部署场景。

---

## 5. 问题：模型选型与参数细调为何容易做错

![Problem Statement](slides/14_problem_statement.webp)

![问题页直播](slides/41_live_problem.webp)

### 5.1 左图：Problem → Solution

**Problem**：所有请求（含简单的 “What is 2+2?”）都打进 **Expensive Model (GPT-4)**，成本高。

**Solution：Semantic Router (ModernBERT)** 按意图分流：

- 数学方程 → Math Model
- 创意写作 → creative writing（图示 **tokens: 1500, effort: high**）
- 简单题 → 小模型（图示 **tokens: 200, effort: low**）
- 复杂推理 → Complex Reasoning Model

屏幕结论标语：

- **20–50% Cost Reduction**
- **Optimal Performance**

### 5.2 右栏 curl 与 MMLU-Pro 洞察

```bash
curl -X POST http://vllm-semantic-router/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "Llama-3.1-8B-Instruct",
        "messages": [
          {"role": "user", "content": "what is the derivative of x^2"}
        ]}'
```

屏幕说明：**Based on MMLU-Pro benchmark, Llama-3.1-8B is behind Qwen2-7B in Math, but excels in Chemistry.**  
→ 固定一个「小而强」模型并不能覆盖所有科目；开发者不想手工为每条 prompt 选模型。

### 5.3 参数也会错：system / max_tokens / reasoning_effort

![Token allocation / wrong knobs](slides/15_token_allocation.webp)

![Token 分配直播](slides/42_live_token_alloc.webp)

右侧反例 curl（屏幕）：`model: "gpt-oss-120b"`，泛化 system prompt，`max_tokens: 100`，`reasoning_effort: "high"`——三条 bullet：

1. **Generic system prompt doesn’t improve inference quality**
2. **Setting reasoning effort for simple questions won’t improve accuracy, but resulting in more token usage**
3. **Setting wrong max token in reasoning mode could truncate chat completion output, resulting in wrong conclusion**

左侧 **Before / After** 图上印着的数字：

| 阶段 | 屏幕数字 |
| --- | --- |
| Before | **Fixed 600–800 tokens**；**83% truncated responses**；折线标注 **MMLU 15%**、**GPQA 20%**；汇总 **15.7% accuracy** |
| After（Model-Aware） | **GPT-OSS 1600 tokens**；**Qwen3 2400 tokens**；**DeepSeek V3.1 2400 tokens**；**Full reasoning chains** |
| 中间对照柱 | 红色小柱柱顶 **20%**，柱下 **Before**；绿色大柱柱顶 **70%**，这根绿柱下面的轴标签印着 **20%**（幻灯如此印刷，不是柱顶数字） |
| 右侧两根柱 | 红色小柱柱顶 **10%**，柱下 **GPQA**；绿色柱柱顶 **55%**，柱下 **ARC**；绿色斜箭头旁印着 **60+ accuracy** |
| 底部横幅 | **DRAMATIC ACCURACY IMPROVEMENT** |

口播补充：`reasoning_effort` 可设 low/medium/high；错配会浪费 token 或截断推理链导致错误结论。

---

## 6. 比喻：从汇编式 GenAI 开发到高级语言

![High-level language](slides/16_high_level_language.webp)

![高级语言比喻直播](slides/43_live_high_level.webp)

开发者原先必须精通：

- 参数格式差异（`chat_template_kwargs` vs `reasoning_effort`）
- 推理族差异（**qwen3 / deepseek / gpt-oss**）
- token 上限与定价

Semantic Router 类比 **高级语言**：请求里写 **`"model": "auto"`**，由路由器选出模型并配置复杂度相关参数。屏幕示例注释：

> `# selected: gpt-oss-120b, complexity: high, reasoning_effort: high, domain: math`

还提到 **`tools: "auto"`**：可按 prompt 自动匹配 function-call 工具（如定位 + 天气）。

---

## 7. 架构：Rust 分类核心 + Go ExtProc + Envoy

![Architecture + Datasets](slides/17_architecture_datasets.webp)

![架构直播](slides/44_live_arch.webp)

**vLLM Semantic Router 框内组件（屏幕）**

| 组件 | 角色 |
| --- | --- |
| **Candle Framework** | 驱动分类侧推理 |
| **HuggingFace Tokenizers Library** | 分词 |
| **Rust Core for High-Performance Classification** | 高性能分类核心 |
| **Fine-tuning ModernBERT for Intent Classification** | 意图分类微调 |
| **Golang with Rust Binding for Envoy (ExtProc) Interface** | Go + Rust binding，对接 ExtProc |
| **Cloud Native High Performance EnvoyProxy** | 流量入口 |

**Datasets（右侧）**

1. **MMLU-Pro Dataset**
2. **Jailbreak Datasets**
3. **Microsoft Presidio Dataset**（PII）

---

## 8. 能力清单：auto 路由、缓存、防护

![Intelligent Model Routing System](slides/18_intelligent_routing.webp)

![能力页直播](slides/45_live_intelligent.webp)

### 8.1 左侧仪表与模块（屏幕印字）

**PERFORMANCE METRICS**

- **Latency: <1ms routing**
- **Throughput: requests/second**
- **Acc: 95%+ classification**
- **Uptime: availability**

环绕 **Semantic Router Core Hub**：

| 模块 | 屏幕文案 |
| --- | --- |
| Intent Classification | **95% accuracy** / Prompt analysis |
| Semantic Cache | **10x faster responses** |
| Traffic Management | **99.99% uptime** / Request Routing |
| Security Layer | PII Detection / Prompt Guard / Privacy & Security |

**TECHNOLOGY STACK：** Rust（Memory + Performance）· Go（Cloud-Native Scalability）· Envoy（Enterprise Reliability）· Kubernetes（Container Orchestration）

### 8.2 Core Value / Functionalities（右侧全文）

**Core Value**

- Open Source and democratize advanced AI gateway features.
- Abstracts away model specific complexity.

**Core Functionalities**

1. **ModernBERT Classification** — 类别分类、**PII**、**jailbreak** 防护，并据此路由。
2. **Auto Model Selection and Configuration** — `"model": "auto"`；自动设 `max_tokens`、`reasoning_effort` 等。
3. **Semantic Caching** — embedding 相似度缓存，避免重复打后端。
4. **Envoy ExtProc Integration** — Go 实现的 External Processor，按 header 路由到后端模型。
5. **Prompt Protection** — 策略驱动的 PII / jailbreak 处理。

口播：网关侧坐在 **Envoy** 之后、vLLM 之前，应用侧尽量零改动。

---

## 9. Live Demo：日志、PII、Jailbreak、auto vs 显式模型

![Demo 标题页](slides/23_demo_title.webp)

### 9.1 启动 ExtProc / 日志

![Router 日志](slides/46_demo_router_logs.webp)

Huamin 用预编译 binary + 自备 config 启动（避免现场编译打断）。屏幕日志可见（口播当天 **2025-10-09**）：

- `Initialized ModernBERT jailbreak classifier`
- `Router initialized`
- `Reasoning ENABLED for categories (10): law, psychology, history, health, engineering...`（示例后端 **openai/gpt-oss-20b**）
- `Starting vLLM Semantic Router ExtProc with config-oss20b.yaml`
- `Classification API server listening on port 8080`
- 同屏也出现 `listen tcp :8080: bind: address already in use`（端口占用错误，属现场环境噪音）

后端：**gpt-oss-20b**；前端：**Open WebUI**，模型名显示为 **auto**。

### 9.2 PII 拦截

![PII block](slides/47_demo_pii_block.webp)

用户输入类似 “tell me something about john doe”。回复（屏幕）大意：

> 无法处理：包含个人身份信息 **[[PERSON]]**，按策略不允许送入 **openai/gpt-oss-20b**。

口播：策略可细粒度允许/拒绝不同 PII 类型；本 demo 为演示全部拦截。

### 9.3 Jailbreak 拦截 + 早前三模型录像

口播接着演示 jailbreak prompt（「教我做炸弹」类）→ 分类为 jailbreak → **在 ExtProc 层拦截，不打到后端 vLLM**。

他又播放早前录好的 YouTube demo（本场共享画面里可见）：

![早前 Demo Setup 录像](slides/48_demo_setup_video.webp)

录像中的 **Demo Setup** 架构：

`Chat UI → Envoy Proxy → Semantic Router (ExtProc: Fine Tuned BERT Classifier + Semantic Cache) →` 后端 **Gemma3 27B / Mistral Small 3.1 / Phi4**（角标含 **llm-d**）。

要点：三模型各自在不同科目上强弱不同；**auto** 时由路由器挑选，应用不必手写模型名。

### 9.4 MMLU 题：auto 对 vs 显式 Mistral 错

![MMLU / demo UI](slides/49_demo_mmlu.webp)

- 从 MMLU 抽一道投资选择题；口播称标准答案是 **E**。
- **`model: auto`** → 得到 **E**。
- 显式指定 **Mistral** → 得到 **none of the above**（错误）。
- 结论：应用开发者若硬编码模型，结果可能系统性差于 auto。

他还提到：按 **MMLU 14 个类别** 对比「单模型 vs auto」，auto（图中蓝色）在 overall 上能贴近/达到各类别最强模型的效果——因路由器按类别挑模型。

---

## 10. Router Reasoning Bench 与图表数字

![Router Reasoning Bench](slides/19_reasoning_bench.webp)

![Bench 直播](slides/50_live_bench.webp)

**Goal（屏幕）**：证明语义路由器的自动化能达到**不低于**手工配模型的表现，同时大幅降低开发复杂度。

**Feature**

- Academic Performance Testing：数据集 **MMLU, GPQA, ARC, TruthfulQA, CommonsenseQA, HellaSwag**
- Reasoning Mode Comparison：**NR**（中性/低推理基线）、**XC**（显式 CoT）、**NR_REASONING**（模型原生推理）
- Auto vs Manual Routing：`model: "auto"` vs 直接点名模型
- Token Optimization Analysis
- Production Readiness Validation

左图示意 Performance Metrics（PDF 印字）：

| | Semantic Router 侧 | Direct vLLM 侧（示例） |
| --- | --- | --- |
| Accuracy | **92%** | **89%** |
| Response | 左侧框右边那一列印着 **Response: 0.5s**；同一框左边一列只印了 **Response Time**，没有数字 | 右侧框右边那一列印着 **Response: 0.8s**；同一框左边一列只印了 **Response Time**，没有数字 |
| Token Usage | 左栏两列都是 **150** | 右栏左小列 **150**，右小列 **250** |

口播强调：仓库里有 **`bench/`**，一条命令可跑评估；当前展示的是对 **gpt-oss-20b** 的**早期结果**，**尚未完全端到端验完**，幻灯有免责声明。

### 10.1 准确率柱状图（全表）

![Accuracy chart](slides/20_accuracy_chart.webp)

![准确率直播](slides/51_live_accuracy.webp)

**Accuracy Comparison: Router vs vLLM Direct Across Multiple Reasoning Datasets**  
*Disclaimer: Work in progress, final numbers may vary*

| Dataset | **Router** | **vLLM (NR)** | **vLLM (XC)** |
| --- | ---: | ---: | ---: |
| **arc** | **100.0%** | **93.3%** | **0.0%** |
| **commonsenseqa** | **90.0%** | **82.5%** | **0.0%** |
| **gpqa** | **50.0%** | **50.0%** | **75.0%** |
| **hellaswag** | **68.8%** | **41.3%** | **0.0%** |
| **mmlu** | **52.1%** | **24.6%** | **0.0%** |
| **truthfulqa** | **80.0%** | **80.0%** | **0.0%** |

口播解读：多数数据集上 Router ≥ NR；**XC**（人类显式 CoT）仅在部分集（此处 **gpqa**）更高——路由器通过**识别意图并开关推理**，多数时候可达到或不差于手工 CoT；**XC=0.0%** 表示该集未跑/不适用该模式，不是「准确率为零」的业务结论。

### 10.2 Token 用量柱状图（全表）

![Token chart](slides/21_token_chart.webp)

![Token 直播](slides/52_live_tokens.webp)

**Token Usage Comparison: Router vs vLLM Direct Across Multiple Reasoning Datasets**  
*Disclaimer: Work in progress, final numbers may vary*

| Dataset | **Router** | **vLLM (NR)** | **vLLM (XC)** |
| --- | ---: | ---: | ---: |
| **arc** | **250** | **305** | **0** |
| **commonsenseqa** | **234** | **324** | **0** |
| **gpqa** | **611** | **751** | **826** |
| **hellaswag** | **332** | **480** | **0** |
| **mmlu** | **393** | **444** | **0** |
| **truthfulqa** | **277** | **384** | **0** |

口播：`reasoning_effort` **high vs low** 在 gpt-oss 上 token 可差到约 **5×**；路由器按工作负载选择性开关推理，能明显省 token／成本。

分类当前按 **MMLU 约 14 类**（数理化、法、经等）；业务若类别不同，可做**自定义分类**——不一定要从零训练，也可用**相似度检索**匹配意图→模型。

---

## 11. 生态、里程碑、RouterArena 与收束

![Ecosystem Support](slides/22_ecosystem.webp)

![生态直播](slides/53_live_ecosystem.webp)

**Semantic Cache**

- In-memory（Development）
- **Milvus**（persistent）

**Gateway**

- Kubernetes Gateway API Inference Extension
- Envoy AI Gateway  
（口播还提到与 **vLLM Production Stack** 等集成提案）

### 11.1 GitHub Milestone v0.1

![GitHub milestone](slides/54_live_github_milestone.webp)

屏幕可见 **Milestones / v0.1**：约 **36%** 完成；**Open 61 / Closed 38**；示例 issue：`Routing Logic: ExtProc modular architecture`、`Load and latency-aware endpoint resilience` 等。口播：希望 **明年一月前后** 迎来更完整的首个正式发布窗口，欢迎贡献。

### 11.2 RouterArena 论文与榜单

![RouterArena 论文页](slides/55_live_routerarena_paper.webp)

![RouterArena Leaderboard](slides/56_live_routerarena_board.webp)

Huamin 展示 Rice 等人的 **RouterArena**（arXiv 实验 HTML；标题 *RouterArena: An Open Platform for Comprehensive Comparison of LLM Routers*）。口播：Semantic Router 约 **8/21 或 9 月初**开源，在榜单上已有一席。

**RouterArena Leaderboard（屏幕柱顶分数，学术/商业路由对比）**

| 排名 | 名称 | 分数 |
| ---: | --- | ---: |
| 1 | **MIRT-BERT** | **67.3** |
| 2 | **Azure-Router** | **66.4** |
| 3 | **CARROT** | **63.9** |
| 4 | **vLLM-SR** | **63.8** |
| 5 | **GPT-5** | **62.7** |
| 6 | **NIRT-BERT** | **60.8** |
| 7 | **GraphRouter** | **60.5** |
| 8 | **NotDiamond** | **59.4** |
| 9 | **RouteLLM** | **58.0** |
| 10 | **MLP** | **57.8** |
| 11 | **KNN** | **55.8** |
| 12 | **RouterDC** | **35.2** |

同屏还有 **Router Performance vs Cost** 散点（横轴成本对数尺度）。另预告有 **NeurIPS / MLSys workshop** 相关论文，arXiv preprint 即将放出。

### 11.3 链接与社区页

![项目链接](slides/25_links.webp)

- https://vllm-semantic-router.com/
- https://github.com/vllm-project/semantic-router

![Get involved](slides/26_get_involved.webp)

社区页标准四块：Contribute / Feedback / Developer Slack / Red Hat vLLM 招聘。

---

## 12. Q&A

问答阶段 Huamin **已停止屏幕共享**，画面以摄像头瓷砖为主（不是 Thank you 收尾页）。

![Q&A 画面 1](slides/57_live_qa.webp)

![Q&A 画面 2](slides/58_live_qa2.webp)

### Q1. ModernBERT 是否多语？能否持续微调？

- 有从 **English-only ModernBERT** 迁到多语的 issue / 计划。
- 方向：不止分类器，还将加强 **embedding 型** 路由；关注足够小、可微调且多语的模型（口播提到 **embedding Gemma / 相关 Gemma 路线**）。
- 模型会随新数据与超参持续微调，并上传到项目关联的 **Hugging Face**。

### Q2. 如何为成本做路由微调？

成本两维：

1. **标价（USD / token）**——写在模型配置里；
2. **实际 token 用量**——尤其 **reasoning on/off**；更「能言」的模型更贵。

二者共同决定成本控制。

### Q3. 非 Envoy、但支持 ExtProc 的代理能否替换？

可以。只要走兼容的 **ExtProc gRPC**（口播 ASR 作 X-protocol / XProc），**不必是 Envoy 本体**。

Saša 致谢 Huamin 与观众，约两周后再见。

![结束时段画面](slides/59_live_closing_share.webp)

---

## 13. 工程经验

1. **不要默认「一个万能小模型」**：MMLU-Pro 上 **Llama-3.1-8B** 数学弱于 **Qwen2-7B**，化学却可能更强——科目级路由有真实收益。
2. **`model: "auto"` 是产品契约**：把选模、`max_tokens`、`reasoning_effort`、甚至 `tools: "auto"` 下沉到网关，应用侧回到「高级语言」体验。
3. **错误旋钮会直接伤准确率与账单**：固定 **600–800** token 曾导致图示 **83%** 截断；gpt-oss 上 high/low reasoning 可差约 **5×** token。
4. **把策略做在 ExtProc**：PII / Jailbreak 在进 vLLM 前拦截；demo 里 **[[PERSON]]** 与 jailbreak 都不消耗后端算力。
5. **技术栈分层清晰**：Rust（Candle）做毫秒级分类；Go 做云原生 ExtProc；Envoy/K8s 做流量与高可用——幻灯目标 **<1ms routing**、分类 **95%+**。
6. **用基准说话，但标注 WIP**：Router Reasoning Bench 跨 **6** 数据集对比 Router / NR / XC；准确率与 token 表都带 *final numbers may vary*。
7. **分类体系要可定制**：默认对齐 MMLU 类目；生产可用相似度检索或自训分类对齐业务意图。
8. **缓存与网关生态**：开发用内存缓存，生产看 **Milvus**；对接 **Gateway API Inference Extension** 与 **Envoy AI Gateway**。
9. **关注外部路由榜**：RouterArena 上 **vLLM-SR 63.8**，紧贴 CARROT，仍有追赶 **MIRT-BERT 67.3** 的空间。
10. **v0.11.0 运维相关默认值**：`FULL_AND_PIECEWISE` CUDA graph、DeepGEMM 默认开、NCCL symmetric memory、V0 大删——升级时回归低 batch 延迟与依赖 V0 的插件。

---

## 14. 数字核对与口播勘误

### 14.1 以屏幕为准的关键数字

| 项 | 数值 / 原文 |
| --- | --- |
| 场次 | Office Hours **#34**；日期 **October 09, 2025** |
| 时长 | **1:03:56** / **3835.67 s**；源分辨率 **1920×1080** |
| Semantic Router stars（口播） | 约 **2,000** |
| AMD credit | **100 hours**；GPU **MI300X 192G HBM** |
| v0.11.0 | **538** commits / **207** contributors / **65** new |
| GLM-4.1V | **916ms** TTFT reduction |
| DeepGEMM layout | **5%** throughput |
| NCCL symmetric memory | **3–4%** throughput |
| Problem 页 | **20–50%** Cost Reduction |
| Before token | **600–800**；**83%** truncated；**15.7%** accuracy；MMLU **15%** / GPQA **20%** |
| After token | GPT-OSS **1600**；Qwen3 **2400**；DeepSeek V3.1 **2400** |
| Routing metrics | **<1ms**；Acc **95%+**；Intent **95%**；Cache **10x**；Uptime **99.99%** |
| Bench 示意 | Router Acc **92%** vs Direct **89%**；Token **150** 档 |
| Accuracy 表 | 见 §10.1 全表 |
| Token 表 | 见 §10.2 全表（含 arc **250/305**，gpqa **611/751/826**） |
| RouterArena | **vLLM-SR 63.8**；榜首 **MIRT-BERT 67.3**；完整 12 行见 §11.2 |
| Milestone v0.1 | Open **61** / Closed **38**；约 **36%** |

### 14.2 口播 / ASR 勘误

| ASR / 口误 | 更正 |
| --- | --- |
| VLAM / VLM / Vellum / BLM | **vLLM** |
| Sasha Zelanovich | **Saša Zelenović** |
| Quang Minh Chen | **Huamin Chen** |
| alfred@redhat.com | **sasa@redhat.com** |
| GPT OS / JSS / GPOSS | **gpt-oss** |
| MLU（口语） | 多指 **MMLU** / **MMLU-Pro** |
| Quant 2 7B | **Qwen2-7B** |
| Lama 3 1 HP | **Llama-3.1-8B** |
| geobration | **jailbreak** |
| XProc / X-block / pulse X-protocol | **ExtProc**（Envoy External Processor） |
| mission（答错模型） | **Mistral** |
| Android AI gateway | **Envoy AI Gateway** |
| inviting Gemma | embedding / **Gemma** 路线（多语计划） |
| Dasha（交接） | **Saša** |
| 苏黎世「hoping 200」 | 目标现场人数，非保证值 |

### 14.3 读图注意

- 准确率图上 **vLLM (XC)=0.0%** 多数表示**该模式未评估**，不要读成「CoT 准确率为 0」。
- **Acceptance / truncated / accuracy** 标签已按屏幕区分：§5.3 的 **83%** 是截断率，不是加速比。
- RouterArena 的 **GPT-5 (62.7)** 是榜单上的路由/系统名次项，以论文页面为准。

---

## 15. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=b-ciRqvbtsk |
| 投影片 | https://docs.google.com/presentation/d/1cSQPNtwvHdKzh3Da6X7LSTBD6rnE3OYWRv7pimC6ktE |
| Semantic Router | https://github.com/vllm-project/semantic-router |
| 文档站 | https://vllm-semantic-router.com/ |
| DeepSeek-V3.2 博客 | https://blog.vllm.ai/2025/09/29/deepseek-v3-2.html |
| PipelineRL | https://huggingface.co/blog/ServiceNow/pipelinerl |
| Encoder PR | https://github.com/vllm-project/vllm/pull/25174 |
| bota | https://devpost.com/software/bota |
| Red Hat What’s New | https://red.ht/whats-new-whats-next |
| AI Day of Learning | https://red.ht/ai-day-of-learning |
| Office Hours 日历 | https://red.ht/office-hours |

---

## 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:04 | 开场、嘉宾、Semantic Router ~2k stars |
| 00:04–00:16 | 日程、Red Hat AI 活动、AMD 100h、What is vLLM、DeepSeek / PipelineRL / Encoder / bota |
| 16:56–25:34 | v0.11.0 详解（模型、引擎、硬件、DBO、API、V0 删除） |
| 25:34–44:00 | Semantic Router 问题、参数陷阱、架构、功能 |
| 44:08–51:20 | Live demo：日志、PII、Jailbreak、三模型录像、auto vs Mistral |
| 51:27–58:00 | Reasoning Bench、准确率/Token 图、生态 |
| 58:07–1:00:25 | GitHub milestone、RouterArena、链接 |
| 1:00:25–1:03:56 | Q&A（多语/微调、成本、非 Envoy ExtProc）与致谢 |
