# vLLM Office Hours #38｜vLLM 2025 Retrospective & 2026 Roadmap（2025-12-18）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与新年历、**Michael Goin** 的双周年终项目更新（**vllm.ai**、博客浪潮、**vLLM-Omni / Router / Speculators v0.3.0 / EPD**、Blackwell **~33%**、**v0.11.[1,2]** 与 **v0.12.0**），以及 **Simon Mo** 的 **2025 回顾与 2026 路线图**（用量数据、五大支柱：API→Agentic&RL、模型生态、引擎 V0→V1、硬件多样性、分布式可运维），再加上 **Q&A**（Omni DiT、CPU Docker Hub、重构节奏、Attention backends、FlexAttention、flag 稳定性）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #38] vLLM 2025 Retrospective & 2026 Roadmap - December 18, 2025** |
| 视频 | https://www.youtube.com/watch?v=-5n9_IxkLxo |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 23** 集；用户 1–51 范围中的 **第 23** 集） |
| 时长 | **约 1:02:34**（本地 `ffprobe` **3754.06 s**；源片 **1920×1080**） |
| 上传日期 | **2025-12-19**（YouTube；场次 **December 18, 2025**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Principal PMM，Red Hat；口播自称 Sasha） |
| 项目更新 | **Michael Goin**（Principal Engineer / **vLLM Committer**，Red Hat） |
| 专题主讲 | **Simon Mo**（PhD Student，UC Berkeley / **vLLM Lead**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1QflWg3PPdlqpvgdNXMUT66_5Fnzr3qE7LuP5P1T6iGM/)（导出 PDF **53** 页，统一 **1920×1080**；另含若干 Meet / Q&A 完整画面） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/events |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and project updates |
| 02:39 | Overview of the vLLM project |
| 05:32 | Recent community updates |
| 06:27 | New features and releases |
| 09:32 | Performance and technical updates |
| 17:45 | Retrospective introduction |
| 19:37 | 2025 usage data and trends |
| 24:08 | 2025 key trends and 2026 outlook |
| 49:54 | Q&A and closing |

**字幕说明**：本笔记口播以 **YouTube 英文自动字幕**（`transcripts/en_auto.srt` / `en_auto.json3` / `en_auto.txt`）为主。本集自动字幕连续，**≥8 s 空隙为 0**，未改用 faster-whisper。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM / Vion / VLAM、**Saša**→Sasha、**Simon Mo**→Simon Moe / Simon London、**Claude Code**→ClothCode、**DeepSeek**→Deep Seek、**ROCm**→Rock、**AITER**→Ada、**NVFP4**→NV MP4、**Zhyfra**→Zyfra / Zefra 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：项目更新与回顾主体取自官方 Google Slides 导出后的 **1920×1080** 完整 16:9 页。Q&A / 收束补帧取自源视频 **1920×1080** 全幅帧（右侧含讲者摄像头条与 Meet 底栏，未左裁）。分节过渡页保留作五大支柱入口；结尾 **Thank you** 只放在收束小节，**不**当作问答截图。

**范围**：仅本集 Office Hours **#38**。

---

## 目录

1. [开场：NeurIPS 空档、网站与一月周会](#1-开场neurips-空档网站与一月周会)
2. [What is vLLM](#2-what-is-vllm)
3. [博客浪潮与四大亮点博客](#3-博客浪潮与四大亮点博客)
4. [Blackwell ~33%：InferenceMAX 曲线](#4-blackwell-33inferencemax-曲线)
5. [v0.11.[1,2] 关键亮点](#5-v01112-关键亮点)
6. [v0.12.0：Model / Engine / Hardware / API](#6-v0120model--engine--hardware--api)
7. [专题开场：Simon 与 2025 State](#7-专题开场simon-与-2025-state)
8. [用量数据：增长 / 模型 / 硬件](#8-用量数据增长--模型--硬件)
9. [支柱 1：API → Agentic & RL](#9-支柱-1api--agentic--rl)
10. [支柱 2：SOTA 模型生态](#10-支柱-2sota-模型生态)
11. [准确率与性能 / CI](#11-准确率与性能--ci)
12. [多模态与视觉模型](#12-多模态与视觉模型)
13. [支柱 3：引擎核心重写 V0→V1](#13-支柱-3引擎核心重写-v0v1)
14. [Hybrid Allocator 与 KV Connector](#14-hybrid-allocator-与-kv-connector)
15. [支柱 4：硬件多样性与前沿](#15-支柱-4硬件多样性与前沿)
16. [支柱 5：分布式规模化与可运维](#16-支柱-5分布式规模化与可运维)
17. [2026：通往 v1.0.0](#17-2026通往-v100)
18. [收束与 Get Involved](#18-收束与-get-involved)
19. [Q&A 全记录](#19-qa-全记录)
20. [工程经验](#20-工程经验)
21. [数字核对与口播勘误](#21-数字核对与口播勘误)
22. [本场关键链接速查](#22-本场关键链接速查)
23. [附录：本场时间线](#23-附录本场时间线)

---

## 1. 开场：NeurIPS 空档、网站与一月周会

![vLLM Office Hours 38 标题页](slides/01_title.webp)

**Saša** 开场：直播在 **X / YouTube / Google Meet**。上一场空了——他和 **Mike** 在 **NeurIPS**，NVIDIA 嘉宾也因「很开心的事」撞期。本场是他最喜欢的专题之一：**Simon Mo**（UC Berkeley / **vLLM Lead**）做 **2025 回顾 + 2026 路线图**。会录屏、发录像、再写博客。

![议程与后续场次](slides/02_agenda.webp)

因排期冲突，原计划没有丢掉，而是整体挪到 **一月每周一场**：

| 日期 | 场次（以屏幕为准） |
| --- | --- |
| **TODAY** | vLLM 2025 Retrospective & 2026 Roadmap |
| **Jan 8** | Intro to batch invariant in vLLM |
| **Jan 15** | Intro to Speculators（统一 speculative decoding 训练/存储库） |
| **Jan 22** | LLM Compressor update |

左侧「过去两周」项目更新条目标：**vLLM v0.11.[1,2] + v0.12.0**、**vLLM-Omni**、**vLLM Router**、**Speculators v0.3.0**。

![vllm.ai 网站](slides/03_website_vllmai.webp)

![Events Calendar](slides/04_events_calendar.webp)

**Saša / Michael** 强调新站 **https://vllm.ai**，尤其 **https://vllm.ai/events**：Office Hours、meetup、会议的统一日历。欢迎到 Slack 提改进。

---

## 2. What is vLLM

![What is vLLM 总览页](slides/05_what_is_vllm.webp)

**Michael** 用更新后的总览页铺垫（Simon 后面会更深）：vLLM 是 **Apache 2.0** 开源 LLM **推理与服务**引擎，约 **2.5** 年里快速普及。

屏幕要点（以屏幕为准）：

| 指标 / 能力 | 数值或内容 |
| --- | --- |
| 定位 | High-Throughput and Memory-Efficient inference and serving engine for LLMs |
| 安装 / 启动示例 | `$ uv pip install vllm --torch-backend=auto` · `$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8` |
| GitHub stars | **65K+** |
| PR/月 | **800+** |
| 部署 | **500K++ GPUs** 7×24 |
| Slack | **10K+** members（slack.vllm.ai） |
| 贡献者 | **>2000**，来自 **>50** 家公司 |
| 模型 | Broad Model Support（**>100** arches）：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere … |
| 并行 | Tensor / Pipeline / Expert / Data / Context Parallel；Disagg Prefill/Decode、Disagg Encoder |
| 硬件 | CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU、Metal、MACA、RBLN、Spyre、MLU、Kunlun … |
| 生态 | **llm-d、vLLM-Omni、GuideLLM、vLLM Semantic Router、LLM Compressor、Speculators、Production Stack** |

口播补充：Python 易用 + 性能底座；产业与学界都在用；硬件不只 NVIDIA，还有各家 **hardware plugins**。

---

## 3. 博客浪潮与四大亮点博客

![We have been blogging a lot](slides/06_blogging.webp)

过去约一个月，核心团队与社区伙伴发了 **dozen+** 篇博客。欢迎给 **https://github.com/vllm-project/vllm-project.github.io** 提 PR。页上两列博客标题（以屏幕为准）：

左列：
- 2025-12-17 **vLLM Large Scale Serving: DeepSeek @ 2.2k tok/s/H200 with Wide-EP**
- 2025-12-16 **AMD × vLLM Semantic Router: Building the System Intelligence Together**
- 2025-12-15 **Encoder Disaggregation for Scalable Multimodal Model Serving**
- 2025-12-15 **Run Highly Efficient and Accurate AI Agents with NVIDIA Nemotron 3 Nano on vLLM**
- 2025-12-14 **Token-Level Truth: Real-Time Hallucination Detection for Production LLMs**
- 2025-12-13 **vLLM Router: A High-Performance and Prefill/Decode Aware Load Balancer for Large-scale Serving**
- 2025-12-13 **Diving into speculative decoding training support for vLLM with Speculators v0.3.0**
- 2025-12-09 **Advancing Low-Bit Quantization for LLMs: AutoRound × LLM Compressor**

右列：
- 2025-12-03 **Tracing Hanging and Complicated GPU Kernels Down To The Source Code**
- 2025-11-30 **Announcing vLLM-Omni: Easy, Fast, and Cheap Omni-Modality Model Serving**
- 2025-11-22 **Streamlined multi-node serving with Ray symmetric-run**
- 2025-11-20 **Building Clean, Maintainable vLLM Modifications Using the Plugin System**
- 2025-11-19 **Signal-Decision Driven Architecture: Reshaping Semantic Routing at Scale**
- 2025-11-19 **Docker Model Runner Integrates vLLM for High-Throughput Inferencing**
- 2025-11-13 **Shared Memory IPC Caching: Accelerating Data Transfer in LLM Inference Systems**
- 2025-11-11 **Fast and Affordable LLMs serving on Intel Arc Pro B-Series GPUs with vLLM**

### 3.1 vLLM-Omni

![vLLM-Omni 博客页](slides/07_vllm_omni.webp)

**https://blog.vllm.ai/2025/11/30/vllm-omni.html** · **https://github.com/vllm-project/vllm-omni**

定位：**Easy, Fast, and Cheap Omni-Modality Model Serving**——在文本之外覆盖图像/视频生成等 **omni-modality**。口播：这是他们做了很久的大项目；与主仓相对独立，便于实验架构（Q&A 还会展开）。

### 3.2 vLLM Router

![vLLM Router 博客页](slides/08_vllm_router.webp)

**https://blog.vllm.ai/2025/12/13/vllm-router-release.html** · **https://github.com/vllm-project/router**

**Lightweight / high-performance load balancer**，面向大规模多副本、**Prefill/Decode 感知**路由。后文博客截图页还写明：Rust 实现、源自 SGLang model gateway fork、可跑在 K8s 或裸金属。

### 3.3 Speculators v0.3.0

![Speculators v0.3.0](slides/09_speculators_v030.webp)

**https://blog.vllm.ai/2025/12/13/speculators-v030.html**

屏幕流程：**Model → Speculators → Draft Model → vLLM**；副文案 *Train speculative decoding draft models end-to-end for vLLM*。右侧架构图块含 **Hidden States Generator / executor / _scheduler / custom worker×n / LLM**（捕获 hidden states、patch forward、拦截选定层输出）。口播：用 vLLM 自身做投机解码训练闭环。

### 3.4 Encoder Disaggregation (EPD)

![Encoder Disaggregation EPD](slides/10_encoder_disagg_epd.webp)

**https://blog.vllm.ai/2025/12/15/vllm-epd.html**

多模态场景把 **Encoder** 与后续阶段解耦，便于独立扩缩与资源利用（与 PD disagg 同属「拆阶段」思路）。

---

## 4. Blackwell ~33%：InferenceMAX 曲线

![Blackwell throughput 约 33%](slides/11_blackwell_throughput.webp)

标题：**vLLM continuously improves performance**  
副标题（以屏幕为准）：**From just 0.11.0 → 0.11.2, we've worked with NVIDIA to increase Blackwell throughput by ~33%**

图表（SemiAnalysis **InferenceMAX™**）：

| 项 | 屏幕内容 |
| --- | --- |
| 配置 | **gpt-oss 120B · FP4 · 8K / 1K** |
| 设备曲线 | **B200 (vLLM)** |
| 图例日期 | **2025-11-12**（浅）vs **2025-12-12**（深） |
| X 轴 | Interactivity（**tok/s/user**），约 **0–350** |
| Y 轴 | Token Throughput per GPU（**tok/s/gpu**），刻度至约 **55k** |
| 标注 | 左侧高吞吐区大箭头 **~%33**；右侧高交互区小箭头 **~%12** |
| 点旁数字 | 曲线点旁印有 **1–8** 等并发/配置序号（以屏幕为准） |

口播：这不是「换硬件」带来的跳跃，而是 **同 Blackwell 上、两个小版本之间**与 NVIDIA 一起抠出来的吞吐；低交互（高吞吐）端约 **三分之一**，高交互端仍有约 **一成二**。

---

## 5. v0.11.[1,2] 关键亮点

![v0.11 1,2 关键亮点](slides/12_v011_highlights.webp)

横幅（以屏幕为准）：**🎉 1456 commits from 449 contributors, including 184 new contributors! 🎉**

| 主题 | 要点 |
| --- | --- |
| 默认栈 | **PyTorch 2.9.0 + CUDA 12.9.1**（`torch==2.9.0+cu129`）：Inductor partitioning、graph-partition / compile-cache 修复 |
| FlashInfer | **v0.5.2** 成默认 CUDA 依赖；CUDNN **FP4 GEMM**、SM90 **FP8 blockscale** |
| Batch-invariant `torch.compile` | 推广到 attention / MoE；Hopper/Blackwell 上明确支持 **DeepGEMM** 与 FlashInfer |
| Async scheduling | 与 chunked prefill、structured outputs、priority、MTP、DeepEP/DCP 组合时的正确性/稳定性修复；口播期望 **`--async-scheduling` 很快默认开启** |
| Shared Expert Overlap | MoE 中 shared experts 与 selected experts **并发**（TP+EP），DeepSeek 风格模型 **E2E ~4%** |
| 新模型 | DeepSeek-V3.2、MiniMax-M2、Kimi Linear、DeepSeek-OCR、PaddleOCR-VL、LightOnOCR、Siglip2、FlexOlmo、NemotronH MoE、Qwen3-Omni MoE Thinker 等 |
| Blackwell SM100+ | INT8、CUTLASS FP8 GEMM、长上下文自动 **PIECEWISE** cudagraph 等 |
| Scheduler / KV connector | CI 覆盖加强；与 prefix caching、多节点更稳健 |
| Anthropic API | **`/v1/messages`**，可对接 Anthropic 兼容客户端，含 **Claude Code** |

---

## 6. v0.12.0：Model / Engine / Hardware / API

横幅三页共用（以屏幕为准）：**🎉 474 commits from 213 contributors, including 57 new contributors! 🎉**

### 6.1 Model Support & Engine Core

![v0.12.0 Model / Engine](slides/13_v012_model_engine.webp)

**Model Support**

- 新家族：**PLaMo-3** (#28834)、**OpenCUA-7B** (#29068)、**HunyuanOCR** (#29327)、**Mistral Large 3 / Ministral 3** (#29757)
- Gemma3 **GGUF** 多模态 (#27772)
- Qwen3 Omni **audio-in-video** (#27721)；Eagle3 multimodal for Qwen3VL (#29594)
- QwenVL cos/sin cache (#28798)

**Engine Core**

- **Prefill Context Parallel (PCP)** 预备 (#28718)：prefill 时切 sequence 维，补齐已有 **DCP**；见 RFC #25749
- **RLHF**：Pause / Resume Generation（异步 RL）(#28037)
- KV：Cross-layer KV blocks (#27743)、residency metrics (#27793)

**GPU Model Runner V2（实验，#25266）**——口播强调：范围小于 V0→V1，但重写执行管线以服务 async scheduling / spec decode / 大规模 DP·EP：

- 无复杂 reordering / persistent batch
- GPU-persistent block tables（`max_model_len`、`num_kv_groups` 可扩展）
- Triton-native sampler（去掉 `-1` temperature hack；per-request seeds；省内存 prompt logprobs）
- 简化 DP 与 CUDA graph；结构化输出更顺

**Speculative Decoding**：Multi-step Eagle + CUDA graph (#29559)；EAGLE DP>1；EAGLE3 无 `use_aux_hidden_states`；Eagle multimodal + MRoPE graphs；spec decode + async scheduling 的 logprobs (#29223) 等。

### 6.2 Hardware & Quantization

![v0.12.0 Hardware / Quant](slides/14_v012_hardware_quant.webp)

**NVIDIA**

- Batch invariant **BMM**：**18%** throughput on DeepSeek (#29345)
- Shared Experts Overlap + FlashInfer DeepGEMM：batch size **32** 时 **~3%** (#28879)
- DeepGEMM 覆盖更多 GEMM shapes；DeepEP low-latency + round-robin expert placement
- **NVFP4** MoE CUTLASS for **SM120**；H200 Fused MoE config

**Attention / Long context / CPU**

- FlashAttention ViT，现为默认 backend (#28763)
- 超长序列 `gather_and_maybe_dequant_cache` 优化 (#28029)
- ARM CPU：**paged attention chunked prefill** (#29193)

**AMD**：DeepSeek v3.2 / SparseMLA；FP8 MLA decode；**AITER** sampling + triton attention；Bitsandbytes on AMD；Whisper v1 + Aiter Unified/Flash Attention

**Quantization**

- **W4A8** Marlin (#24722)——口播：Marlin 从 weight-only 扩到可选 activation 量化（如 INT4 权重 + FP8/INT8 激活），仍偏实验，对老卡有用
- NVFP4：TRTLLM MoE、CuteDSL MoE + DeepEP、non-gated activations
- AWQ compressed-tensors（Turing）；FusedMoE LoRA Triton for MXFP4；online quant 挪到 `model.load_weights`

### 6.3 API & Frontend

![v0.12.0 API / Frontend](slides/15_v012_api_frontend.webp)

- **Responses API**：非 harmony 多轮 (#29175)；reasoning item 解析 (#28248)
- **Tool calling**：parsed tool args；`parallel_tool_calls`；ToolServer 过滤
- Whisper：`verbose_json` / timestamps
- Sampling：flat logprob 控制进 `SamplingParams`
- GGUF：`repo_id:quant_type` 加载 UX
- Profiling：Torch+CUDA profiler 的 iteration 级控制；彩色日志
- **Optimization Levels**：**`-O0/-O1/-O2/-O3`** 用启动时间换运行性能 (#26847)

随后 Michael 交棒给 Simon。

---

## 7. 专题开场：Simon 与 2025 State

![Special topic Simon Mo](slides/16_special_topic_simon.webp)

![State of vLLM 2025](slides/17_state_of_vllm_2025.webp)

**Simon Mo**：不讲「过去一个月」，而讲 **一整年**，并为 **2026** 定调。先用 **匿名、可 opt-out** 的用量采样立框架——用途包括：看量化方法、GPU、架构，决定能否 deprecate、能否把某硬件挪到 plugin。强调：**高度有偏的子集**，多数用户会 opt-out，**不是全球部署总量**。

---

## 8. 用量数据：增长 / 模型 / 硬件

### 8.1 实例增长

![Usage growth 80% / 30%](slides/18_usage_growth_chart.webp)

- 标题：**vLLM usage sample growth: 80% in Q1/Q2, 30% in Q3**
- Y 轴：**Number of vLLM Instances (>1hr Lifetime)**，刻度至 **3,400,000**（步长约 **200,000**）
- X 轴：Week，约 **2024-10-14 → 2025-11-10**
- 红字警告：*Warning: this is a (small) biased subset that did not opt-out of usage data reporting.*
- 图类型为**柱状图**（不是折线）。趋势（读图）：2024-10 约 **~200k** 起；年末局部高峰过 **~1M**；2025 Q1/Q2 快速爬到 **~2M+**；年中至 **~3M** 量级；其后高位波动（最高刻度附近 **~3.1–3.2M** 一带，以屏幕为准）

口播归因：DeepSeek 时刻、模型覆盖面、上半年算力到位、推理/agentic 扩量；下半年仍向上但斜率不如上半年陡。

### 8.2 模型架构份额

![Models chart Qwen-dominated](slides/19_models_chart.webp)

- 标题：**vLLM Models: Qwen, Llama, Mistral, Gpt-OSS, DeepSeek**
- 图：**vLLM Long Running Instances by Model Architectures**（Top 25 堆叠）
- Y 刻度可见至约 **2,800,000**（以屏幕为准）
- 口播：**按周看，超过一半实例在跑各类 Qwen**（Qwen2/3、Qwen3-VL、Omni、多种 MoE 等）；其后 Llama、Mistral、GPT-OSS、Gemma、DeepSeek 等；列表里也能看到 **Whisper / BERT** 类
- 同样红字有偏警告；统计对象是 **存活 >1 小时且未 opt-out** 的实例

### 8.3 硬件份额

![Hardware AMD single-digit %](slides/20_hardware_chart.webp)

- 标题：**vLLM Hardware: AMD GPU single digit % instances**
- 口播：NVIDIA 仍主导；AMD 数据中心 GPU 在推理侧起量，采样里可见 **个位数百分点** 的份额上升；与 InferenceMAX 上 AMD 精度可用、性能追赶的观感一致；用户开始在 **ROCm** 上跑生产

![五大支柱总览](slides/21_five_pillars.webp)

随后进入五大趋势：**API → Agentic & RL**、**SOTA 模型生态**、**引擎核心重写**、**硬件多样性与前沿**、**分布式规模化与可运维**。

---

## 9. 支柱 1：API → Agentic & RL

![API Towards Agentic & RL](slides/22_api_towards_agentic_rl.webp)

### 9.1 LLM class（离线批推理）

![LLM class API](slides/23_api_llm_class.webp)

```python
from vllm import LLM
prompts = ["Hello, my name is", "The capital of France is"]
llm = LLM(model="openai/gpt-oss-20b")
outputs = llm.generate(prompts)  # also llm.chat(messages)
```

2023 起点：接近 Transformers 的 Python 离线接口。

### 9.2 OpenAI-compatible server

![OpenAI-compatible server](slides/24_api_openai_server.webp)

```bash
$ vllm serve openai/gpt-oss-20b
$ curl http://localhost:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"openai/gpt-oss-20b","input":"tell me a 20 words story about a cat"}'
```

2023–2024 主力：客户端几乎不用改即可切开源模型。

### 9.3 2025：Universal Drop-in APIs

![Universal Drop-in Compatible Server](slides/25_universal_dropin_apis.webp)

屏幕清单（以屏幕为准）：

| 状态 | API |
| --- | --- |
| 🆕 | Multi-Modality Input API |
| 🆕 | Rerank, Pooling and Embedding API |
| 🆕 | Responses API |
| 🆕 | SageMaker API |
| 🆕 | Anthropic API |
| 🆕 | API for RL: **Tokens-in-tokens-out** |
| 🚧 | Omni Modality API |

口播要点：

- **Responses API**：更偏 agent 的新一代 API（相对 chat completions）
- **多模态输入**（图/视频/音频）+ 与模型能力 **co-design** 的 **streaming input** 方向
- **Rerank / pooling / embedding**：用自回归模型做更准的 embedding 等
- **SageMaker** 兼容，方便迁栈
- **Anthropic `/v1/messages`**：可把 **Claude Code** 等直接指到 vLLM + 任意开源模型（含 GPT-OSS、Gemma 等）
- **Tokens-in-tokens-out**：服务 RL 的细粒度接口——从「文本进文本出」走到端到端应用，又回到 **逐 token** 的底层循环

### 9.4 Native RL 生态

![Native Support for Reinforcement Learning](slides/26_rl_frameworks.webp)

页上 logo 按屏幕排布：**verl、Open Instruct、SkyRL、PRIME-RL、unsloth、OpenRLHF、Pipeline RL、NVIDIA Cosmos、TRL（Transformer Reinforcement Learning）、AReaL lite（Lightning-Fast RL）、RLinf、Nemo RL、ROLL**。社区角色：vLLM 作为一等公民，承担快 **rollout**、快敏感数据生成、**in-flight weight updates**，并把前沿优化落到这些框架。

---

## 10. 支柱 2：SOTA 模型生态

![Model ecosystem section](slides/27_model_ecosystem.webp)

![Broad Model Support](slides/28_broad_model_support.webp)

几乎覆盖主流文本生成模型；与模型实验室 day-0 协作。页上亮点含 **Kimi-K2、DeepSeek 3.2、GPT-OSS、GLM-4.6** 等，以及 Qwen3-Next / hybrid 高效内核相关致谢与博客链。

![Transformers backend](slides/29_transformers_backend.webp)

无原生实现时的退路：**Transformers backend**——模型写在 Transformers，仍用 vLLM 的 KV 管理与 continuous batching；视觉/语言均可；性能可接近纯 vLLM。推荐模型厂商走 out-of-tree registration 文档。博客：https://blog.vllm.ai/2025/04/11/transformers-backend.html

口播：支持一个新模型可能要 **数天到数周甚至数月**；社区合力不可忽视。

---

## 11. 准确率与性能 / CI

![vLLM Prioritizes Accuracy](slides/30_prioritizes_accuracy.webp)

准确率流程：与模型方核对 **逐层 hidden states → 最终 logprobs → 宏观 benchmark**。左侧拼贴标题是 **gpt-oss Verified Correctness on vLLM**。屏幕上的评测命令与部署示例：

```bash
python -m gpt_oss.evals --model 120b-low --eval gpqa --n-threads 128
python -m gpt_oss.evals --model 120b --eval gpqa --n-threads 128
python -m gpt_oss.evals --model 120b-high --eval gpqa --n-threads 128
```

评 AIME 2025 时把 `gpqa` 换成 `aime25`。部署示例（8×H100）：

```bash
vllm serve openai/gpt-oss-120b \
    --tensor-parallel-size 8 \
    --max-model-len 131072 \
    --max-num-batched-tokens 10240
```

右侧小表（Accuracy Evaluation Panels，以屏幕为准）：

| 模型 | Reasoning Effort | GPQA | AIME25 |
| --- | --- | --- | --- |
| 120B | Low | **65.3** | **51.2** |
| 120B | Mid | **72.4** | **79.6** |
| 120B | High | **79.4** | **93.0** |
| 20B | Low | **56.8** | **38.8** |
| 20B | Mid | **67.5** | **75.0** |
| 20B | High | **70.9** | **85.8** |

**Table 3: Evaluations across multiple benchmarks and reasoning levels**（Benchmark Accuracy %）：

| Benchmark | 120b low | 120b medium | 120b high | 20b low | 20b medium | 20b high |
| --- | --- | --- | --- | --- | --- | --- |
| AIME 2024 (no tools) | 56.3 | 80.4 | 95.8 | 42.1 | 80.0 | 92.1 |
| AIME 2024 (with tools) | 75.4 | 87.9 | 96.6 | 61.2 | 86.0 | 96.0 |
| AIME 2025 (no tools) | **50.4** | **80.0** | **92.5** | **37.1** | **72.1** | **91.7** |
| AIME 2025 (with tools) | 72.9 | 91.6 | 97.9 | 57.5 | 90.4 | 98.7 |
| GPQA Diamond (no tools) | 67.1 | 73.1 | 80.1 | 56.8 | 66.0 | 71.5 |
| GPQA Diamond (with tools) | 68.1 | 73.5 | 80.9 | 58.0 | 67.1 | 74.2 |

AIME 2025 (no tools) 一行在屏幕上用黄色底标出。

右侧终端：

- `VLLM_BATCH_INVARIANT=0` → Logprob difference **0.0000052527**
- `VLLM_BATCH_INVARIANT=1` → Logprob difference **0.0000000000**

口播：batch invariance / pairwise equivalence 帮助把训练与推理、不同 batch 之间的数值差钉死到实现错误。

![vLLM Prioritizes Performance / CI](slides/31_prioritizes_performance_ci.webp)

左侧：**vLLM benchmark dashboard**（PyTorch HUD）  
链接：https://hud.pytorch.org/benchmark/llms?repoName=vllm-project%2Fvllm  
文案：**Every commit is tested with thousands of tests**

右侧：**vLLM CI Cost (in $k)**，Month(**2025**)——柱顶数字（以屏幕为准）：

| 月 | CI 花费（$k） |
| --- | --- |
| Mar | **60.7** |
| Apr | **56.2** |
| May | **61.0** |
| Jun | **49.6** |
| Jul | **87.9** |
| Aug | **107.7** |

页脚：**More than 100k$ / month ci money**（八月已到 **107.7k**）。口播：钱来自 PyTorch Foundation、社区与赞助商——不只「新模型冲一次性能」，还要 **持续不回退**。

---

## 12. 多模态与视觉模型

![State of art vision model support](slides/32_vision_model_support.webp)

拼贴推文要点（OCR/屏幕）：

- **Qwen3-VL** 系列（含 2B / 32B 等）day-0 支持
- **DeepSeek-OCR**：光学上下文压缩；推文写明在 vLLM 上约 **~2500 tokens/s on A100-40G**，并写 **powered by vllm==0.8.5** 做 day-0 支持。视觉上下文可压到约 **20×**，**<10×** 时 OCR 准确率约 **97%**。还写明在 OmniDocBench 上用更少 vision tokens 超过 **GOT-OCR2.0** 与 **MinerU2.0**。vLLM 团队正与 DeepSeek 合作，把官方 DeepSeek-OCR 支持带进下一版。

![Multi-Modality Trend in 2025](slides/33_multimodality_trend.webp)

趋势：

1. 更多模型 **内建多模态理解** 且不牺牲文本；
2. 开源 **多模态生成** 变强（Hunyuan Image 3.0、Qwen3-Omni、Qwen-Image-Edit 等）——对接 **vLLM-Omni** 方向。

---

## 13. 支柱 3：引擎核心重写 V0→V1

![Engine Revamping](slides/34_engine_revamping.webp)

![V1 blog announce](slides/35_v1_blog_announce.webp)

**2025-01-27** 博客：V1 alpha——基于约 **1.5 年** 经验重访设计、合并特性、简化代码；当时可用 `VLLM_USE_V1=1` 无感切换；目标成为默认引擎。口播/后续博客：到 **v0.11.0** 已移除最后的 V0 代码，完成迁移。

![Key Challenge](slides/36_key_challenge_combine_opts.webp)

核心难题：**如何把大量彼此「理论上正交」的推理优化真正组合起来？**

![Inference Optimizations list](slides/37_inference_optimizations.webp)

调度相关与其它优化清单（屏幕）：Prefix Caching、Speculative Decoding、Chunked Prefills、Disaggregated Serving、Streaming Prefills、Jump-forward Decoding、Quantization、Cascade Attention、Structured Outputs、CPU KV Cache Offloading、Multi-LoRA Serving …

![V0 feature matrix problem](slides/38_v0_feature_matrix_problem.webp)

V0 **下三角/稀疏** 特性矩阵：很多组合是 ❌——理论上正交，工程上组合爆炸。

![V0 vs V1 feature matrix](slides/39_v0_vs_v1_feature_matrix.webp)

V1 侧大量变为 ✅，并扩展 Cascade Attention、Jump Decoding*、CPU Offloading*、Streaming Prefills* 等行。**两处黄色圆点（不是绿勾）**：① **Structured Outputs 行 × Multi-LoRA 列**；② **Jump Decoding* 行 × Multi-LoRA 列**。这两格表示部分支持或进行中，不能读成完整可用。口播：V1 的目标就是让「该开的优化能一起开」。

![V1 Engine Highlights](slides/40_v1_engine_highlights.webp)

- Optimized Execution Loop & API Server  
- Simple & Flexible Scheduler  
- Zero-Overhead Prefix Caching  
- Clean Architecture for Parallelism  
- Efficient Input Preparation  
- **torch.compile** Deep Integration  
- Native and Performance Multimodal LLMs  
- 🆕 **Asynchronous Scheduling**

---

## 14. Hybrid Allocator 与 KV Connector

![Hybrid Allocator / Jenga](slides/41_hybrid_allocator_jenga.webp)

长上下文常是 **full attention** 与 sliding window / linear / sparse / mamba 等 **交错** 的 hybrid。问题：异构显存如何管？引用 **Chen Zhang et al., Jenga: Effective Memory Management for Serving LLM with Heterogeneity, SOSP 2025**——图中有 per-request customized pages、各类 allocator/evictor。

![KV Connector](slides/42_kv_connector.webp)

灵活接口对接引擎内 KV；支持 **Custom KV connector**（外部缓存、传输、策略）。为 Disagg PD、多节点、prefix 共享等铺路。

---

## 15. 支柱 4：硬件多样性与前沿

![Hardware Diversity section](slides/43_hardware_diversity.webp)

![InferenceMAX frontier hardware](slides/44_frontier_hardware_inferencemax.webp)

**Enhanced Support for Frontier Hardware**——又一张 SemiAnalysis **InferenceMAX™** 图：

| 项 | 屏幕内容 |
| --- | --- |
| 配置 | **gpt-oss 120B · FP4 · 1K / 1K**（注意与第 11 页 **8K/1K** 不同） |
| Y 轴 | Token Throughput per GPU，刻度至约 **12,000** |
| X 轴 | Interactivity **0–450** tok/s/user |
| 图例点 | **H100、H200、H200 (TRT)、B200、B200 (TRT)、MI300X、MI325X、MI355X**（以屏幕图例为准） |

口播：NVIDIA Hopper→Blackwell；AMD MI300→325→355，TCO/性能叙事同步改善。vLLM 是 InferenceMAX 里的实现之一。

![Hardware Plugin Ecosystems](slides/45_hardware_plugins.webp)

插件生态示例（屏幕）：**vllm-ascend、vllm-spyre、vllm-neuron、vllm-gaudi、vllm-metax、vllm-openvino、…**；另突出 **vLLM-TPU**——2025 年初启动、约 Q4 发布，面向 TPU 的编译器/编程范式重写（与 GPU 路径差异很大）。

---

## 16. 支柱 5：分布式规模化与可运维

![Distributed Scale Out](slides/46_distributed_scaleout.webp)

![Reference Architectures llm-d / Dynamo](slides/47_ref_arch_llmd_dynamo.webp)

参考架构对照：**llm-d** 与 **NVIDIA Dynamo**——Inference Gateway / Pool、Prefill vs Decode 变体、KV cache-aware routing、共享/独立 prefix caching、autoscaler 等（图密，细节以屏幕为准）。

![Blogs Wide-EP and Router](slides/48_blogs_wide_ep_router.webp)

并排博客截图要点：

**左：Large-scale / Wide-EP 等（约 Dec 17, 2025）**

- **v0.11.0** 移除最后 V0 代码，完成 V1 迁移  
- 社区约 **1,969** contributors；过去约一个月 **950+** commits（文中 as of **12/18/25**）  
- 生产信任方举例：Meta、LinkedIn、Red Hat、Mistral、Hugging Face  
- 优化清单含：Async scheduling、Dual-batch overlap、Disaggregated serving、CUDA graph `FULL_AND_PIECEWISE`、DeepGEMM 默认、DeepEP、Expert parallel load balancing、SiLU kernel for DeepSeek-R1 …  
- 口播/文中引用过 DeepSeek @ **2.2k tok/s/H200** Wide-EP 量级结果（见博客墙）

**右：vLLM Router（约 Dec 13, 2025）**

- 标准 LB 不懂 KV 状态与 PD disagg  
- Rust、轻量；fork 自 SGLang gateway 并简化；可能回并主仓；大规模 gateway 能力或与 SGLang 侧再统一  
- 智能负载均衡 + Prefill/Decode disagg 支持

![State recap pillars](slides/49_state_recap_pillars.webp)

五条回顾：**Towards Agentic & RL Workflow · Ecosystem of SOTA Models · Revamping of the Core · Diversity and the Frontier · Scale Out, Usability, and Operability**。

---

## 17. 2026：通往 v1.0.0

![2026 Focus path to v1.0.0](slides/50_2026_focus_v1.webp)

标题：**2026 Focus: A path for v1.0.0**

| # | 焦点（以屏幕为准） |
| --- | --- |
| 1 | **Stability, Accuracy & Performance** |
| 2 | **Frontier Models (incl. RL frameworks)** |
| 3 | **Hardware Stabilities** |

底部横幅：**Call for case studies, contributors, blogs and education materials!**

口播：时机成熟时宣布 **1.0**；向社区要案例、贡献、博客与教材。目标不变——**最快且最好用的开源 LLM 推理与服务引擎**。

---

## 18. 收束与 Get Involved

![Mission links](slides/51_mission_links.webp)

链接：GitHub / Twitter / Slack / Open Collective / LinkedIn。

![Get involved](slides/52_get_involved.webp)

- Contribute：评 PR、RFC、good first issue  
- Feedback：录像邮件回复；或直接评本页  
- Slack：slack.vllm.ai  
- Red Hat 招人：把开源 LLM + vLLM 带进企业

![Thank you](slides/53_thank_you.webp)

**Thank you, and see you in two weeks!**（本页仅作收束，不当问答图。）

---

## 19. Q&A 全记录

以下画面为源视频 **1920×1080** 全幅帧（含右侧摄像头）。

### Q1：vLLM-Omni 的 DiT / diffusion engine 时间表？

![Q&A Omni DiT](slides/54_qa_omni_dit.webp)

- Michael 理解：问的是 **diffusion transformer 引擎本身**，而不是「Omni 能不能跑这类模型」（已经能支持一部分）。  
- Simon：Omni 已有 **diffuser backend**，并在接更多优化引擎（如 **FastVideo** 等）；是否大量复用「VL 侧」代码仍开放。Omni **刻意放在主仓外**，当作实验/原型，架构可剧烈演变。  
- 开源多模态生成架构仍在剧烈变化，要看后续发布。

### Q2：CPU 镜像会上 Docker Hub 吗？

![Q&A CPU Docker Hub](slides/55_qa_cpu_dockerhub.webp)

聊天可见类似 *will we have cpu images finally available on dockerHub…*  
**答：会。** 也在做更好的 **PyPI** 体验；已有 **vllm-tpu** 包思路；还在推进 **ROCm / AMD** 等可 pip 安装的 UX，把各硬件后端用起来更容易。

### Q3：2026 还会有大量 rewrite 吗？（Zhyfra / 混合模型用户）

![Q&A rewrites 2026](slides/56_qa_rewrites_2026.webp)

听众：内部用 vLLM 跑 hybrid；去年贡献过模型；V0→V1 增加了内部管理复杂度。  
Simon：2026 **会有重写，但不会再像 V0→V1 那样整引擎翻掉**；按硬件变化（CPU 相对 GPU 更「慢」）、分布式、**全 hybrid / streaming input** 等需求做 **小范围、边界清晰** 的改动（如 MoE、DP）。路线图强调 **接口稳定（尤其模型侧）**；引擎侧若能换来更好准确率/稳定性/性能仍会动。

### Q4：Triton attention 与其它 backend 的规划？

![Q&A attention backends](slides/57_qa_attention_backends.webp)

- 文档可能过时；已有正式 **attention backend / attention config**；**Triton** 已列入且常用。  
- FlashAttention 仍用于 float32、怪异特性、encoder-only 等。  
- 不愿无限增加专用 backend（维护痛）；Blackwell 上更倾向 **FlashInfer / TRT-LLM attention**。  
- 策略：慢速新增、能合并则合并；已删过用得少的 backend（如某些旧 block-sparse）。欢迎 Zhyfra 继续贡献模型。

### Q5：FlexAttention 会变快吗？

![Q&A FlexAttention](slides/58_qa_flex_attention.webp)

Michael：主要靠 **PyTorch / torch.compile** 团队；灵活性与极致性能难兼得，新 GPU 上连 Triton 都吃力。FlexAttention 新加 **cute DSL** 后端，比 Triton 生成路径更乐观；vLLM 侧做的人不多。

### Q6：flag 老改怎么办？（迪拜 MLOps，chunk prefill 等）

![Q&A flags stability](slides/59_qa_flags_stability.webp)

用户：同一能力在不同版本有 **3–4 个 flag**，希望跨大版本保持一个名字。  
Michael：同意有时改太勤；有正式 **deprecation policy**——旧 flag 警告并至少保留 **两个 release**。**Chunk prefill** 在 V1 已是一等公民、默认开启，完整「关掉」的支持本身就暧昧，在 Disagg PD 的 prefill 节点也仍合理。愿在 **1.0** 对用户接口更严格。  
用户补充：希望一条 flag 能跨两三个 major；Michael 承认还在吃 **0.x** 的自由度，1.0 要收紧。

### 结束

![Closing](slides/60_closing.webp)

感谢全年参与；祝假期、欢迎 side project hacking；**See you next year**（一月周会见）。

---

## 20. 工程经验

1. **用量遥测要可 opt-out，且永远标有偏**：用匿名实例数据做 deprecate / plugin 决策可以，但对外讲故事必须反复声明「不是全球总量」。  
2. **优化正交 ≠ 可组合**：V0 特性矩阵的 ❌ 说明调度/KV/量化/投机/多 LoRA 缠在一起；V1 的胜利是 **组合空间**，不只是单点 kernel。  
3. **准确率流水线产品化**：逐层 hidden → logprob → 宏 benchmark，再加上 **batch invariance**，才能 day-0 敢上生产。  
4. **性能要有「不回退」预算**：八月 CI **$107.7k**、页脚 **>$100k/月**——性能是持续税，不是发布笔记里的一次数字。  
5. **小版本也能挤出硬件红利**：同 B200、**0.11.0→0.11.2** 在 InferenceMAX 上标出 **~33% / ~12%**——与厂商联合调优值得写进双周节奏。  
6. **实验性大方向放仓外**：Omni 独立仓，换取引擎演进自由；成熟后再谈合并。  
7. **API 表面跟着 workload 走**：从 LLM class → OpenAI → Responses / Anthropic / tokens-in-tokens-out / Omni，服务 agent 与 RL，而不是只加 chat 字段。  
8. **0.x 的 flag 自由度有到期日**：deprecation 窗口（≥2 releases）不够用时，应用 **1.0 接口冻结** 对齐企业 MLOps。  
9. **硬件插件化**：把长尾后端挪出核心，主仓专注 CUDA/ROCm 等主路径，同时用 TPU 重写证明「换编程模型」级别的投入。  
10. **分布式要参考架构 + 专用路由**：llm-d / Dynamo 给控制面图景；**vLLM Router** 补上 KV/PD 感知 LB，避免拿无状态 LB 硬套。

---

## 21. 数字核对与口播勘误

### 字幕来源

- **YouTube 英文自动字幕**（`transcripts/en_auto.srt` / `.json3` / `.txt`；另有 `raw/subs.en.json3`）。  
- 空白检查：字幕 cue 间 **无 ≥8 s 空隙**；未启用 faster-whisper。  
- 专名与数字以 **屏幕 / 官方 PDF** 为准。

### 屏幕数字速查

| 项 | 数值 | 出处 |
| --- | --- | --- |
| Blackwell 吞吐提升 | **~33%**（副标题）；图注另有高交互 **~12%** | 第 11 页；**吞吐**不是 Acceptance Rate |
| InferenceMAX 配置（第 11 页） | gpt-oss **120B**、**FP4**、**8K/1K**、**B200**；日期 **2025-11-12 / 2025-12-12**；Y 至 **55k** | 第 11 页 |
| InferenceMAX 配置（第 44 页） | 同模型 **FP4**、**1K/1K**；Y 至 **12,000**；含 H100/H200/B200/MI300X/325X/355X | 第 44 页 |
| 用量增长标题 | Q1/Q2 **80%**，Q3 **30%** | 第 18 页 |
| 实例 Y 轴上限 | **3,400,000**（>1hr lifetime） | 第 18 页 |
| Qwen 份额（口播） | 采样中 **过半** 周实例为 Qwen 系 | 口播 + 第 19 页 |
| AMD 份额 | **single digit %** | 第 20 页标题 |
| CI 月花费（$k） | Mar **60.7** · Apr **56.2** · May **61.0** · Jun **49.6** · Jul **87.9** · Aug **107.7**；页脚 **>$100k/月** | 第 31 页柱顶 |
| v0.11.[1,2] | **1456** commits / **449** contributors / **184** new | 第 12 页 |
| v0.12.0 | **474** / **213** / **57** | 第 13–15 页 |
| Shared Expert Overlap | DeepSeek 风格 **E2E ~4%** | 第 12 页 |
| Batch-invariant BMM | DeepSeek **18%** throughput | 第 14 页 |
| Shared Experts + DeepGEMM | BS**32** 时 **~3%** | 第 14 页 |
| 社区规模（What is） | **65K+** stars、**800+** PR/月、**500K++** GPUs、**10K+** Slack、**>2000** contributors | 第 5 页 |
| V1 迁移博客数字 | ~**1969** contributors；近月 **950+** commits（as of 12/18/25） | 第 48 页博客截图 |
| DeepSeek Wide-EP（博客墙） | **2.2k tok/s/H200** | 第 6 页博客墙 OCR |
| DeepSeek-OCR 吞吐 | ~**2500 tokens/s** on **A100-40G** | 第 32 页推文 OCR |
| logprob diff 示例 | **0.0000052527** → **0.0000000000** | 第 30 页 |

### 口播 / ASR 勘误（节选）

| ASR / 口误 | 更正（以屏幕或语境为准） |
| --- | --- |
| VLM / Vion / VLAM / VL on | **vLLM** |
| Simon Moe / Simon London | **Simon Mo** |
| Sasha | **Saša**（Zelenović） |
| ClothCode / cloud code | **Claude Code** |
| anthropomorphic API | **Anthropic** API |
| Ada kernels | **AITER**（AMD） |
| NV MP4 | **NVFP4** |
| Rock | **ROCm** |
| Mixtral Large 3（口播） | 屏幕为 **Mistral Large 3**（以屏幕为准） |
| DPEPP | **DP / EP**（数据并行 / 专家并行） |
| KB connector | **KV** connector |
| Zyfra / Zefra | 听众组织名，笔记写作 **Zhyfra**（听写不确定） |
| Bird | **BERT**（与 Whisper 并列的非解码器模型） |
| Influence scaling | **inference** scaling |
| 01 models | OpenAI **o1** |

### 易混指标提醒

- 第 11 / 44 页纵轴是 **Token Throughput per GPU**，横轴是 **Interactivity (tok/s/user)**——**不是** Acceptance Rate，也不是量化作业墙钟。  
- **~33%** 是 **0.11.0→0.11.2 在 Blackwell（B200）上的吞吐提升**（与 NVIDIA 合作），不要读成「换代硬件加速比」。  
- 用量图纵轴是 **>1 小时寿命且未 opt-out 的实例数**，不是 GPU 总数、不是请求 QPS。

---

## 22. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=-5n9_IxkLxo |
| 官方投影片 | https://docs.google.com/presentation/d/1QflWg3PPdlqpvgdNXMUT66_5Fnzr3qE7LuP5P1T6iGM/ |
| 网站 / 事件 | https://vllm.ai · https://vllm.ai/events |
| 报名 | https://red.ht/office-hours |
| vLLM-Omni 博客 / 仓 | https://blog.vllm.ai/2025/11/30/vllm-omni.html · https://github.com/vllm-project/vllm-omni |
| Router 博客 / 仓 | https://blog.vllm.ai/2025/12/13/vllm-router-release.html · https://github.com/vllm-project/router |
| Speculators v0.3.0 | https://blog.vllm.ai/2025/12/13/speculators-v030.html |
| EPD | https://blog.vllm.ai/2025/12/15/vllm-epd.html |
| Transformers backend | https://blog.vllm.ai/2025/04/11/transformers-backend.html |
| Benchmark HUD | https://hud.pytorch.org/benchmark/llms?repoName=vllm-project%2Fvllm |
| 博客站仓 | https://github.com/vllm-project/vllm-project.github.io |
| Slack | https://slack.vllm.ai |

---

## 23. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–02:39 | Saša 开场；NeurIPS 空档；介绍 Simon；网站与一月周会 |
| 02:39–05:32 | Michael：What is vLLM 总览 |
| 05:32–09:32 | 博客浪潮；Omni / Router / Speculators / EPD |
| 09:32–17:45 | Blackwell ~33%；v0.11.[1,2]；v0.12.0 三页 |
| 17:45–19:37 | Simon 专题开场 |
| 19:37–24:08 | 用量三图：增长 / 模型 / 硬件 |
| 24:08–约 30:00 | API → Agentic & RL；RL 框架墙 |
| 约 30:00–36:00 | 模型生态；准确率；CI 花费；视觉/多模态 |
| 约 36:00–42:00 | V0→V1；特性矩阵；Hybrid Allocator；KV Connector |
| 约 42:00–48:00 | 硬件 InferenceMAX；插件与 TPU；llm-d/Dynamo；博客 |
| 约 48:00–49:54 | 2026 三焦点与 call for help；交还 Michael |
| 49:54–62:34 | Q&A 与新年祝福 |

---

*本笔记仅覆盖播放列表第 23/51 集（Office Hours #38）。*
