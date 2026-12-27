# vLLM Office Hours #41｜LLM Compressor Update & Case Study（2026-01-22）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与 Q1 Meetup、**vLLM 生态速览**、**vLLM v0.14.0** 亮点与 **官方 ROCm wheels/镜像**，专题 **LLM Compressor v0.9**（**Attention / KV Cache** 任意量化、**model_free_ptq**、Intel **AutoRound**、**AWQ** 增强、**Batched Calibration**、v0.10 路线图与用户调研），以及 **Cohere** 生产案例（**North** 平台、**token masking**、**NVFP4 W4A16**、**W4A8 Command A Reasoning**）与全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 Q&A 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #41] LLM Compressor Update & Case Study - January 22, 2026** |
| 视频 | https://www.youtube.com/watch?v=lXub9qlQ1YM |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 20** 集；用户 1–51 范围中的 **第 20** 集） |
| 时长 | **约 1:00:34**（本地 `ffprobe` **3633.13 s**；源片 **1920×1080**） |
| 上传日期 | **2026-01-23**（YouTube `upload_date` **20260123**；场次日期 **January 22, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager，Red Hat；标题页未配照，收尾页有） |
| 项目更新 | **Michael Goin**（Principal Software Engineer / **vLLM Core Committer**，Red Hat） |
| LLM Compressor | **Brian Dellabetta**、**Kyle Sayers**（Machine Learning Engineer，Red Hat） |
| Cohere 案例 | **Zewen Shen**、**Ali Edalati**（Member of Technical Staff，Cohere） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1_r50rmRcB6PY2hBEFk5lqJfgtnb3NQzMHTmNjClQHi0)（导出 PDF **31** 页，**960×540 pts** → 本笔记统一 **1920×1080**；另含若干帧 Live Meet 全幅 **1920×1080** 用于 Q&A） |
| LLM Compressor v0.9 博客 | https://developers.redhat.com/articles/2026/01/16/llm-compressor-090-attention-quantization-mxfp4-support-and-more |
| Roadmap / RFC 入口 | https://github.com/vllm-project/llm-compressor/issues/2262 |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro and agenda |
| 07:47 | vLLM v0.14.0 update |
| 20:37 | LLM Compressor 0.9.0 deep dive |
| 40:40 | Cohere quantization case study |
| 48:30 | Q&A and discussion |

（口播约 **00:02** 起议程与嘉宾；约 **03:04** 有一段「音频像被量化」的玩笑后恢复；约 **20:40** 交接 Kyle；约 **31:49** 交接 Brian；约 **40:40** 交接 Zewen / Ali；约 **48:30** 起 Q&A。结尾 Thank you 页只放在收束小节，**不**冒充问答截图。）

**字幕说明**：本笔记口播依据 **YouTube timedtext 英文自动字幕**（info.json 内 `en` json3 → `transcripts/en_auto.srt`，**1632** cues）。`yt-dlp --write-auto-sub` 未单独拉取；直接用 timedtext **成功**。覆盖约 **00:00:01–01:00:34**，**未发现 ≥8 s 的空白段**，故**未**再跑 faster-whisper。TubeAlfred 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM、**Saša**→Sasha、**Goin**→Goins/Going、**LLM Compressor**→ONNX/LM/Allen/Aaron Compressor、**Zewen**→Zahran/Zohaib/Zuman、**AutoRound**、**MXFP4 / NVFP4**、**Qwen3**→Quant 3、**ultrachat**→Ultra set、**Blackwell**→Black 30、**RTN**→round 2 years 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9（未左右裁切）。Q&A 另收录源视频全幅 Meet 帧 **1920×1080**（含讲者小窗/UI chrome；左侧投影片会被讲者窗挤压，故正文知识点配图优先用完整 PDF 页）。**不以**结尾 Thank you 页冒充问答画面。

**范围**：仅本集 Office Hours **#41**。不含后续 Jan 29 CPU Offloading Connector、Feb 12 Triton Backend 等专场正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [后续 Office Hours 预告](#2-后续-office-hours-预告)
3. [Q1 2026 线下 Meetup](#3-q1-2026-线下-meetup)
4. [What is vLLM](#4-what-is-vllm)
5. [vLLM-Omni：FLUX.2 [klein] 与 Qwen3-TTS](#5-vllm-omniflux2-klein-与-qwen3-tts)
6. [vLLM v0.14.0：Highlights](#6-vllm-v0140highlights)
7. [v0.14.0：Model Support 与 Engine Core](#7-v0140model-support-与-engine-core)
8. [v0.14.0：Hardware、Large-Scale Serving、Quantization](#8-v0140hardwarelarge-scale-servingquantization)
9. [v0.14.0：API / Frontend 与 Breaking Changes](#9-v0140api--frontend-与-breaking-changes)
10. [官方 ROCm Wheels 与 Docker Images](#10-官方-rocm-wheels-与-docker-images)
11. [专题交接与议程](#11-专题交接与议程)
12. [LLM Compressor 是什么](#12-llm-compressor-是什么)
13. [v0.9 总览](#13-v09-总览)
14. [Attention 与 KV Cache 量化](#14-attention-与-kv-cache-量化)
15. [model_free_ptq（含 Mistral Large 3）](#15-model_free_ptq含-mistral-large-3)
16. [AutoRoundModifier（Intel AutoRound）](#16-autoroundmodifierintel-autoround)
17. [AWQ Enhancements](#17-awq-enhancements)
18. [Batched Calibration Support](#18-batched-calibration-support)
19. [v0.10+ Roadmap 与用户调研](#19-v010-roadmap-与用户调研)
20. [Cohere 案例：为何需要 4-bit](#20-cohere-案例为何需要-4-bit)
21. [North 生产：长上下文与 Token Masking](#21-north-生产长上下文与-token-masking)
22. [NVFP4 W4A16 + AWQ](#22-nvfp4-w4a16--awq)
23. [W4A8 Command A Reasoning](#23-w4a8-command-a-reasoning)
24. [Q&A 全记录](#24-qa-全记录)
25. [社区收束](#25-社区收束)
26. [工程经验](#26-工程经验)
27. [数字核对与口播勘误](#27-数字核对与口播勘误)
28. [本场关键链接速查](#28-本场关键链接速查)
29. [附录：本场时间线](#29-附录本场时间线)

---

## 1. 开场与嘉宾

![Office Hours 41 标题页与嘉宾](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎新老听众。自己与 **Michael Goin** 从第一天起一起做 Office Hours。一月已经改成偏「周更」；二月看起来也像周更，他开玩笑说也许该把幻灯片左上角「Bi-weekly」改成 weekly——「先记下，以后再说」。

惯例流程：先由 **Michael** 做 **vLLM 项目更新**，再进入专题。本场专题是 **LLM Compressor** 近期发布，外加 **Cohere** 的生产量化案例。

标题页列名五人（**以屏幕为准**）：

- **Michael Goin** — Principal Software Engineer，Red Hat；**vLLM Core Committer**
- **Brian Dellabetta** — Machine Learning Engineer，Red Hat
- **Kyle Sayers** — Machine Learning Engineer，Red Hat
- **Zewen Shen** — Member of Technical Staff，Cohere
- **Ali Edalati** — Member of Technical Staff，Cohere

投影片主标题：**LLM Compressor: Recent Updates and a Production Case Study**。场次日期按 YouTube / 描述为 **January 22, 2026**（标题页红章年份以屏幕视觉为准；博客与 upload_date 均为 **2026**）。

开场约 **02:17** 起 Michael 音频异常；约 **03:04** 恢复后自嘲「I love quantization, but maybe not on myself」——现场笑称他被「量化」了，恢复后是「Fully dense」。

---

## 2. 后续 Office Hours 预告

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」：

**vLLM Project Update**

- **vLLM-Omni** model releases
- **vLLM v0.14.0**
- **Official ROCm wheels and images**

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** LLM Compressor update
- **[Jan 29]** Deep Dive into the vLLM CPU offloading connector（口播：上周 Michael 已 briefly 提过；录像可回看）
- **[Feb 12]** vLLM Triton-backend: How to get SOTA performance on NVIDIA and AMD GPUs with just Triton（屏幕拼写 **NVIDA** 缺少一个 I，**以屏幕原文为准**）

底部：Register for all sessions / View previous recordings。更多场次「还在讨论、日历未上齐」。录像进 YouTube 播放列表，带时间戳；描述里有投影片链接。

---

## 3. Q1 2026 线下 Meetup

![Q1 2026 Meetup 日程](slides/03_meetups_q1_2026.webp)

**「We are back on the road with in-person vLLM meetups」**。屏幕 **Q1 2026 Schedule**（***Dates subject to change. Follow @RedHat_AI on X***）：

| 城市 | 日期 |
| --- | --- |
| Bengaluru | February 7 |
| Munich | February 24 |
| Pune | February 28 |
| Tokyo | March 5 |
| Wellington | March 7 |
| New York City | March 10（**llm-d**） |
| Warsaw | March 10 |
| Vienna | March 12 |
| Beijing | March 15 |
| Boston | March 19 |
| Stockholm | March 25 |
| Mumbai | March 28 |

口播：约 **12–15** 场已规划；**Munich Feb 24** 报名页已就绪，欢迎转发给德国同事；Michael 与 Saša 会去 **Warsaw** 与 **Vienna**；并非所有城市都已有报名页，下期会更新。

---

## 4. What is vLLM

![What is vLLM 生态页](slides/04_what_is_vllm.webp)

**Michael**：若还不熟——vLLM 是生产环境 LLM **推理与服务**的开源事实标准之一：好用、快，支持 **>100** 架构（口播还说「maybe even 200+」，**以屏幕 Broad Model Support (>100 arches) 为准**），关键模型常能 **day-0** 支持。

屏幕要点（**以投影片为准**）：

- **65K+** GitHub stars；**800+** PRs/月（OCR 曾误读成 8300，**以 PDF 文本 800+ 为准**）
- **500K++** GPUs deployed 24/7
- **2K+** contributors；Slack **10K+** members（`slack.vllm.ai`）
- **>2000** Contributors from **>50** major companies
- 安装示例：`$ uv pip install vllm --torch-backend=auto`；`$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- 并行：Tensor / Pipeline / Expert / Data / Context；**Disagg Prefill/Decode**、**Disagg Encoder**
- 硬件：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等
- 生态：llm-d、vLLM-Omni、GuideLLM、Semantic Router、**LLM Compressor**、Speculators、Production Stack 等

口播还提到上周讲过 **Speculators**；今天专题正是生态里的 **LLM Compressor**。

---

## 5. vLLM-Omni：FLUX.2 [klein] 与 Qwen3-TTS

![vLLM-Omni Day-0 FLUX.2 klein 与 Qwen3-TTS](slides/05_vllm_omni_flux_qwen3tts.webp)

投影片标题：**vLLM-Omni: Day-0 FLUX.2 [klein] and Qwen3-TTS**。

**FLUX.2 [klein]**（Black Forest Labs）：

- Day-0 支持已在 **vLLM-Omni**
- 口播强调「很小、本地 GPU 也能跑」；屏幕写 **~13GB VRAM**、**Apache 2.0**、约 **4B** 模型
- 卖点含：亚秒级生成（屏幕写 **<0.5s** per image）、Text-to-Image & Inpainting、面向消费级 GPU
- 示例脚本见 Omni PR **#809**（**以屏幕为准**）

**Qwen3-TTS**（Alibaba Qwen）：

- Day-0：voice cloning、voice design、自然语言控制情绪/韵律
- Offline inference 见 PR **#895**；online serving「coming soon」
- 屏幕提到开源家族（VoiceDesign / CustomVoice / Base）与多尺寸（口播与卡片数字以屏幕帖子截图为准，笔记不臆造未核对清的榜单数字）

Michael：多模态 / 生成模型能 day-0 进 Omni，说明接口与工作流方向对了。

---

## 6. vLLM v0.14.0：Highlights

![v0.14.0 Highlights](slides/06_v014_highlights.webp)

页眉：**🎉 660 commits from 251 contributors, including 86 new contributors! 🎉**（后续几页共用）。

**Highlights（以屏幕为准）**：

1. **Async scheduling enabled by default**（**#27614**）  
   - 调度与 GPU 执行重叠，吞吐提升且默认无需用户配置  
   - 现已可与 **speculative decoding**（**#31998**）、**structured outputs**（**#29821**）协同  
   - 口播：仍有不支持的特性会自动关掉；出问题请反馈，并可加 **`--no-async-scheduling`** 排查；pipeline parallelism、更多 speculative 方法（MTP/Eagle 之外）还在做

2. **gRPC server entrypoint**（**#30190**）  
   - REST 之外的二进制协议 + HTTP/2 multiplexing  
   - 屏幕示例：`python3 -m vllm.entrypoints.grpc_server --model meta-llama/Llama-3.1-8B-Instruct`  
   - 面向要自建 gateway / 低开销基础设施的 power users

3. **`--max-model-len auto`**（**#29431**）  
   - 按可用 GPU 内存自动收短上下文，减少启动 OOM  
   - 仍为 **opt-in**；考虑未来默认并大声警告「未用满模型最大上下文」

4. **Model inspection view**（**#29450**）  
   - `VLLM_LOG_MODEL_INSPECTION=1`，或在 Python 里 `print(LLM对象)`  
   - 类似 Transformers/`nn.Module` 列表：可见模块、**attention backend**、**quantization**（例如 QKV 是 FP8、MoE 是 FP4）  
   - 口播：权重加载前就会打印；希望以后还能更短地汇总「期望的 kernel 是否真的在用」

5. **Model Runner V2 enhancements**：UVA block tables（**#31965**）、M-RoPE（**#32143**）、`logit_bias` / `allowed_token_ids` / `min_tokens`（**#32163**）  
   - 仍 **experimental**、默认关；`VLLM_USE_V2_MODEL_RUNNER=1`

---

## 7. v0.14.0：Model Support 与 Engine Core

![v0.14.0 Model Support / Engine Core](slides/07_v014_models_engine.webp)

**Model Support（摘录，以屏幕为准）**

- 新模型举例：**Grok-2**（tiktoken，**#31847**）、**LFM2-VL**（**#31758**）、**MiMo-V2-Flash**（**#30836**）、**openPangu MoE**、**IQuestCoder**、**Nemotron Parse 1.1**、**GLM-ASR** audio、**Isaac** vision v0.1/v0.2、**Kanana-1.5-v-3b-instruct**、**K-EXAONE-236B-A23B MoE** 等  
- Multimodal tower/connector **LoRA**：LLaVA、BLIP2、PaliGemma、Pixtral、DotsOCR、GLM4-V…  
- 更多 LoRA：DeepSeek-OCR、Qwen3-Next、NemotronH、PLaMo 2/3、Vision LoRA `mm_processor_cache`、MoE expert `base_layer` loading 等

**Engine Core（摘录）**

- Async scheduling 默认 + spec / structured outputs（同上）  
- Hybrid allocator + KV connector（多 KV cache groups）  
- **Triton attention**：encoder-only / cross attention、cross-layer blocks  
- Mamba2 prefix cache；Batch invariant LoRA；Dense model DP without overhead；Request ID collision prevention 等

口播强调：双周发布窗口里 multimodal / encoder 路径也在加强，服务 **vLLM-Omni**；Triton attention 正变得更「通用后端」。

---

## 8. v0.14.0：Hardware、Large-Scale Serving、Quantization

![v0.14.0 Hardware / Serving / Quant](slides/08_v014_hw_serving_quant.webp)

**Hardware & Performance（摘录，以屏幕为准）**

- **SM103（G/B300）** support（**#30705**, **#31150**）——为 Blackwell Ultra 铺路；多数 Blackwell kernel 应能在 Ultra 上跑，性能调优与新 **NVFP4** kernel 仍在做  
- **FP8 + NVFP4 CUTLASS MoE** 一串优化：屏幕分别写了约 **+3% / +5% / +5%** throughput 与 **+5%** latency 类改进（来自不同 PR：fill(0)、problem size、Fused SiLU+Mul+NVFP4 Quant、stride fusion 等）——**这些是相对基线的吞吐/延迟改进百分点，不要互相合并成一个「总加速比」**  
- GDN attention decode、Fused RoPE + MLA KV-cache write、Sliding window attention、FlashInfer DeepGEMM swapAB（SM90）、FusedMoE / LoRA / EPLB / NUMA interleaved memory 等

**Large Scale Serving**

- **XBO**（Extended Dual-Batch Overlap → X-Batch，**#30120**）——口播：不止 2 个 microbatch，用更多 microbatch 重叠 DeepSeek 类 dispatch/combine 与 compute  
- NIXL asymmetric TP、heterogeneous BlockSize/kv_layout、Cross-layers KV layout、Mooncake、LMCache registration、EPLB with default all2all 等

**Quantization**

- Marlin → **Turing (sm75)**（**#29901**, **#31000**）——口播：以前最低约 SM80；PyTorch 将弃 Volta，vLLM 可能跟随；Marlin 有望成为 weight-only 的基线  
- Quark int4-fp8 w4a8 MoE；**MXFP4 W4A16** dense；**NVFP4A16** MoEs；ModelOpt FP8 variants；Static quant all group shapes；**compressed-tensors 0.13.0**

---

## 9. v0.14.0：API / Frontend 与 Breaking Changes

![v0.14.0 API 与 Breaking Changes](slides/09_v014_api_breaking.webp)

**API & Frontend（摘录）**

- 新特性再列：gRPC、`--max-model-len auto`、Model inspection、Offline FastAPI docs、`attention_config` in `LLM()`、**MFU metrics**（口播：偏简单利用率、准确性非第一目标）、Iteration logging + NVTX、`reasoning_effort` 等  
- Tool Calling：FunctionGemma / GLM-4.7 / Kimi K2 parsers  
- CLI：`-ep` for expert parallel、bench serve auto-discovery、spec decode acceptance stats 等  
- 其它：`/server_info`、MCP streaming in Responses API、embeddings / reranking / chat template warmup 等

**Breaking Changes（以屏幕为准）**

- Async scheduling **默认开启**——有问题用 **`--no-async-scheduling`**  
- **PyTorch 2.9.1** 成为要求；默认 wheel 编对 **cu129**（口播：从 cu128 跟上 PyTorch 默认；12.8 运行时一般向后兼容）  
- 已废弃的 quantization schemes **移除**（**#31688**, **#31285**）  
- Speculative decoding 下不支持的 sampling 参数改为 **失败** 而非静默忽略（**#31982**）

---

## 10. 官方 ROCm Wheels 与 Docker Images

![Official ROCm Wheels and Docker Images](slides/10_rocm_wheels_images.webp)

投影片几乎是一张指向 **https://vllm.ai/#quick-start** 的画面。

Michael：AMD 团队与社区、core committers 一起，把 **上游 vLLM** 的 ROCm 体验推到：

- **官方 wheels**（vLLM wheels 仓库）  
- **官方 Docker Hub** 镜像  
- Quick-start 可选 ROCm，得到简单的 `pip install` / `docker run`  
- **AMD CI** 接近「每个 upstream commit 都跑」——「ROCm 上游质量比以往任何时候都好」

---

## 11. 专题交接与议程

![Special topic 讲者页](slides/11_special_topic_speakers.webp)

![Today's Agenda](slides/12_compressor_agenda.webp)

Michael 约 **20:37** 交接：「Red Hat and Cohere folks」讲 LLM Compressor。

**Kyle** 先跑议程（屏幕）：

- LLM Compressor Intro  
- What's new in **v0.9**  
  - Attention / KV Cache Quantization  
  - AutoRound  
  - AWQ and Performance Improvements  
- Looking ahead to **v0.10**  
  - Architecture Changes and RFCs  
  - User Survey  
- **LLM Compressor @ Cohere – A Case Study**

讲者页四人：**Brian Dellabetta**、**Kyle Sayers**（Red Hat）、**Zewen Shen**、**Ali Edalati**（Cohere）。

---

## 12. LLM Compressor 是什么

![LLM Compressor 简介](slides/13_llm_compressor_intro.webp)

屏幕：

- Optimize your model for deployment in **vLLM**  
- Maintained by the **Model Optimization** team at Red Hat  
- https://github.com/vllm-project/llm-compressor

口播：仓库在 **vLLM organization** 下，主要由 Red Hat AI 维护；把满精度基座压成任意量化，再直接在 vLLM 里服务——夹在「全精度模型」与「vLLM 上跑量化模型」之间。

---

## 13. v0.9 总览

![What's new in v0.9](slides/14_v09_whats_new.webp)

**What's new in v0.9（以屏幕为准）**

- Attention and KV Cache Quantization  
- New **model_free_ptq** pathway（**ML3** = Mistral Large 3 语境）  
- New **AutoRoundModifier** algorithm from Intel  
- Experimental **MXFP4** Support  
- **AWQ** enhancements  
- **Batched Calibration** Support  
  - Reduce **AWQ** runtime by **over 60%**（此处是**运行时间减少超过 60%**，不是 60× 加速比）

页脚博客：`developers.redhat.com/articles/2026/01/16/llm-compressor-090-...`

口播主题：本版大量 refactor，目标是 **更泛化的量化方案**（含 MXFP4、attention/KV），并为后续季度的 **压缩墙钟 / 少 GPU** 打基础。

---

## 14. Attention 与 KV Cache 量化

![Attention/KV 结构示意](slides/15_attention_kv_diagram.webp)

![Arbitrary KV Quantization Experiments](slides/16_attention_kv_arbitrary.webp)

Kyle：

- vLLM 里已有 **KV cache quantization**，长上下文尤其能省显存；但当前 vLLM 侧对 KV 量化支持偏窄——口播强调主要是 **FP8**  
- 他们还想量化 **attention 路径本身**，不只是 cache  
- 示意页（第 15 页）用半阴影块标出 K/V 在 RoPE 等之后进入 cache 的位置（**以屏幕图为准**）  
- 旧实现：基本只做 **FP8**，且偏 **per-tensor** 一类特化路径，架构绑死单用例  
- **v0.9**：可对 KV / attention 做 **任意 scheme 实验**——屏幕写 **FP8, INT8, FP4, INT4**；策略含 **per tensor / per channel / per head** 等（屏幕原文 **ect.**）  
- **现状**：这些能力偏 **experimental**——可在 Compressor 里量化，并在 **Hugging Face Transformers** 路径上跑实验，观察精度损失；希望实验结果反过来推动 **vLLM 原生 kernel / 路径** 支持更多精度

---

## 15. model_free_ptq（含 Mistral Large 3）

![model_free_ptq](slides/17_model_free_ptq.webp)

常规路径：按 HF 定义加载 → 校准/量化 → 存回 HF 格式 → vLLM 服务。对 **Mistral** 等 HF 定义支持不佳、或 **day-0** 只有 safetensors 的模型很痛苦。

**model_free_ptq**：

- **不需要** HF model definition（屏幕举例 **mistral**）  
- **更快**（multithreading）  
- **只适用于 data-free schemes**（无需 activation 校准）  
- 用法直觉：指向含 safetensors 的目录，量化后写回  

屏幕代码示例（**以屏幕为准**）大致为：

```python
model_free_ptq(
    "mistralai/Mistral-Large-3-675B-Instruct-2512",
    "Mistral-Large-3-675B-Instruct-2512-FP8_BLOCK",
    scheme="FP8_BLOCK",
    ignore=[...],  # tok_embeddings / vision_* / 若干投影与 gate / output 等
    max_workers=10,
    device="cuda:0",
)
```

口播：正是靠这条路径，他们能和 **Mistral Large 3** 一起做 **day-0 FP8** 发布。

---

## 16. AutoRoundModifier（Intel AutoRound）

![AutoRound 原理概览](slides/18_autoround_overview.webp)

![AutoRound 代码与 gsm8k 精度](slides/19_autoround_code_accuracy.webp)

![AutoRound Support Matrix；MxFP4 WIP](slides/20_autoround_support_matrix.webp)

Kyle：LLM Compressor 已有 **GPTQ / AWQ** 等「冲准确率」的算法；本版合入 Intel 贡献的 **AutoRoundModifier**。

**直觉（口播 + 屏幕公式）**：

- 在量化过程中学习少量参数，而不是只做一次静态 round  
- 可训练 **V**：调整 round 边界；约束大约在 **[-0.5, +0.5]**  
- 可训练 **α、β**：学习 weight clipping（以前常手调 0 / 0.1）  
- 用 **signed gradient descent**、block-by-block，VRAM 友好  
- 目标：低比特下准确率恢复接近甚至对标 **GPTQ** 一类方法  

屏幕还引用 Intel AutoRound 仓库与 SignRound 论文系列（**以屏幕链接为准**）。

**用法示例（屏幕）**：

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier

recipe = AutoRoundModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
    iters=200,
)

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    shuffle_calibration_samples=False,
)
# save_pretrained(..., save_compressed=True)
```

部署示例：`vllm serve Qwen3-8B-W4A16-G128-AutoRound ...`

**Accuracy（屏幕 gsm8k 表）**：

| Tasks | Filter | n-shot | Metric | Value | Stderr |
| --- | --- | --- | --- | --- | --- |
| gsm8k | flexible-extract | 5 | exact_match | **0.911** | 0.009 |
| gsm8k | strict-match | 5 | exact_match | **0.911** | 0.009 |

这是 **exact_match 分数**，不是「加速比」，也不是「相对 BF16 的恢复百分比」单独一列——表本身只给了该任务绝对分数（**以屏幕为准**）。

**Support Matrix（main branch 页，以屏幕为准）**：`wNa16`、`wNa16 + FP8KV`、`W8A8-FP8` Static/Dynamic、`NVFP4` 等有 example 链接；明确写 **MxFP4 is still WIP**。README support-matrix：`examples/autoround/README.md#support-matrix`。

口播：AutoRound 不只 W4A16，还与本版「scheme 可组合」主题一致。

随后 Kyle 交给 **Brian** 讲 AWQ 与性能。

---

## 17. AWQ Enhancements

![AWQ Enhancements](slides/21_awq_enhancements.webp)

Brian（口播自称 Q2 起在团队的早期项目之一；Q4 花大量时间增强）：

屏幕要点：

- **AutoAWQ port → LLM Compressor + compressed-tensors primitives**（从「尽量照搬 AutoAWQ」迁到自家抽象）  
- **Generic scheme support** beyond **W4A16** and **W4A16_ASYM**——任意 compressed-tensors scheme（含 **NVFP4 / NVFP4A16** 等试验）  
- **Better defaults for grid search**（默认约 **20** 个 grid points；原默认定义不够好）  
- **More robust MoE** mapping resolution（AWQ 要找 linear→linear 映射并缩放权重，运行时扫图；MoE 更脆）  
- **Runtime improvements**（下一页 batched calibration）  
- **Coming soon**：先跑 AWQ，再叠 **GPTQ** 等再量化——研究侧明确要求「可堆叠」

---

## 18. Batched Calibration Support

![Batched Calibration Support](slides/22_batched_calibration.webp)

背景：AWQ / GPTQ / FP4 等走 **sequential pipeline**——一次只把一层 decoder/MLP onload，算完再换。以前 forward 默认 **batch_size=1**（担心显存）。

**oneshot 新增字段（屏幕）**：

- **`batch_size`**（示例 **32**）  
- **`data_collator`**：支持 **`"truncation"`** 与 **`"padding"`**

```python
oneshot(
    model=model,
    dataset=get_calib_dataset(tokenizer),
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
    batch_size=32,
    data_collator="truncation",
)
```

**Reduction in runtime with batch_size=32 vs. batch_size 1**（表头含义=**运行时间减少百分比**，不是加速倍数）：

| Model | GPTQ | NVFP4 | AWQ |
| --- | --- | --- | --- |
| **Qwen/Qwen3-30B-A3B** | **15%** | **30%** | **60%** |

口播解读：

- GPTQ 不那么依赖「大量 grid search + 反复 forward」，所以收益相对小，但仍值得开  
- AWQ 瓶颈正在这些 forward；**batch 1→32** 可让 AWQ **运行时间减少约 60%**（「砍掉一半以上墙钟」）  
- 这是 Q4 若干「以为有用其实没用」的尝试之后，真正成色足的优化

**切勿**把表中 **60%** 写成「60×」或当成推理 TTFT/Acceptance Rate。

---

## 19. v0.10+ Roadmap 与用户调研

![v0.10 and beyond + Survey](slides/23_v010_roadmap_survey.webp)

**v0.10 and beyond（屏幕）**

- **Distributed Quantization Support**  
  - Data Parallel Pipelines  
  - Parallelized Modifiers（AWQ, GPTQ, etc.）  
- Deeper **MXFP4** Support（含 activation，不只 weight）  
- Compatibility with **Transformers v5**  
- **NVFP4** w/ **micro-rotations（transforms）**  
- General benchmarking across all modifiers  

口播补充：今天 sequential pipeline **单 GPU**；明年 Q1 重点是数据并行 + modifier 内部并行（例如 AWQ grid、同一 subgraph 多 module）。Transforms / micro-rotations 与 **IST** 等研究合作（口播人名 ASR 不清，记作研究合作、**以屏幕 micro-rotations 为准**）。算法变多以后，社区需要「用哪个、何时用」的说明与横向评测。

**反馈入口**：

- GitHub issue **#2262**（系列 RFC）  
- 页上 **1-minute user survey** + QR（Brian 自称 pet project）——他们**不**收集 Compressor 运行遥测，否则有点「盲飞」

---

## 20. Cohere 案例：为何需要 4-bit

![Case Study 章节页](slides/24_cohere_case_study_section.webp)

![Quantization for On-Prem Deployment](slides/25_onprem_4bit_need.webp)

**Zewen Shen**（Cohere，Model Efficiency / Pre-Training 组织语境）：

屏幕 **「The need for 4-bit weight quantization」**：

- 主业偏 **私有、on-prem** 部署  
- 客户常在 **GPU 紧、成本硬约束** 环境  
- 大量生产模型是 **MoE**，推理显存显著变大  
- **没有 4-bit weight quantization**，模型往往太大、太贵，根本落不了地  
- 选 LLM Compressor 的原因：  
  - 开箱算法，易适配内部架构  
  - **Non-uniform quantization**（按层敏感度混用算法/精度）  
  - 与 **vLLM** 无缝，实验迭代快  

口播补强：交付高质量 **W4A16** 与 **W4A8** 几乎是硬需求。

---

## 21. North 生产：长上下文与 Token Masking

![North 默认校准失败](slides/26_north_default_calib_issue.webp)

![Token masking 修复](slides/27_north_token_masking.webp)

**North**：Cohere 企业 AI 平台，做安全、可落地的 agent / 工作流自动化；模型强调 **tool-use / agentic**。

问题链（屏幕 + 口播）：

1. 用 **AWQ** 做 4-bit；默认校准（例：**ultrachat_200k**，**max_seq_len=2048**）→ 在 North 里表现明显变差  
2. 失败案多出在需要 **长上下文** 的 agentic 任务（口播：常远超 **20K** tokens）  
3. 改用内部 **agentic traces** 校准（多步推理 + tool；长度约 **1K–64K**）→ 仍不够好  
4. 细看数据：大量 token 来自 **system prompt / tool description**——又长又重复，且不像真实生成分布  
5. **AWQ** 依赖 **mean activation magnitude** 定搜索方向 → 重复激活主导统计 → 搜索空间被「挤歪」  
6. 于是给 llm-compressor 的 AWQ 加了 **token masking**（PR **#2250**）：借现有 **state system**，核心逻辑改动很小；也可复用到其它算法  
7. 打开 masking 后，得到达到内部质量线的 **生产 4-bit** 模型  

口播：系统提示越来越长（举例提到某些 coding agent 系统提示「远超 20K」量级）——其它开源量化库往往还缺这能力。

---

## 22. NVFP4 W4A16 + AWQ

![NVFP4 W4A16](slides/28_nvfp4_w4a16_awq.webp)

**Ali Edalati**：

- 最初 AWQ 主要是 **INT4 W4A16**  
- 客户越来越多 **Blackwell**，原生 **NVFP4**  
- 为 AWQ 增加 **NVFP4 W4A16**（PR **#2189**）；modular + **compressed-tensors** 让实现很快  
- AWQ 显著改善 NVFP4 W4A16 质量  

屏幕表（指标名=**Aggregated logic relative drop**，相对 BF16 一类聚合逻辑基准的**相对下降**；**不是**加速比）：

| Quant | Aggregated logic relative drop |
| --- | --- |
| **RTN - nvfp4 W4A16** | **-1.80%** |
| **AWQ - nvfp4 W4A16** | **-0.10%** |

口播：该聚合基准混有 **GPQA**、**AIME** 等推理任务（ASR 把 AIME 听成 AMI 等，**任务名以口播意图 + 常见基准名为准，具体榜单构成未印在本页**）。结论：AWQ（配合前述 token masking）把质量掉点从约 **-1.80%** 收到约 **-0.10%**。

---

## 23. W4A8 Command A Reasoning

![W4A8 Command A Reasoning](slides/29_w4a8_command_a.webp)

副标题（屏幕）：**Per-group INT4 weights plus per-token FP8 activations**。

要点：

- **W4A8** 相对 **W4A16** 在 compute-bound 场景有明显加速  
- Dense / MoE 的 W4A8 serving 由他们团队在 vLLM 支持（PR **#29691**、**#23198**）  
- 用 Compressor 的 **AWQ + token masking** 做 **Command A Reasoning** 的高质量 W4A8  
- MoE 上也看到类似质量与性能收益  

右侧两张柱状图，柱顶都印了数字，单位是 **ms**，越低越好：

| 指标 | Batch Size | W4A16 | W4A8 |
| --- | --- | --- | --- |
| **TPOT** of Command A Reasoning | **32** | **83** ms | **62.2** ms |
| **TPOT** of Command A Reasoning | **128** | **134.5** ms | **94.3** ms |
| **TTFT** of Command A Reasoning | **4** | **5399** ms | **3294** ms |
| **TTFT** of Command A Reasoning | **32** | **6205** ms | **3644** ms |

按柱顶数字算相对下降：TPOT 在 batch 32 约 **25%**、batch 128 约 **30%**；TTFT 在 batch 4 约 **39%**、batch 32 约 **41%**。口播数量级是 **TTFT 大约改善 ~40%**、**TPOT 大约改善 ~20–30%**，与柱顶一致。这些是**延迟改善百分比**，不要写成吞吐加速比，也不要和上一页质量掉点 **-0.10%** 混用。

---

## 24. Q&A 全记录

![Q&A 开始（Meet 全幅）](slides/32_qa_after_cohere.webp)

Brian 先致谢：token masking 是协作高光——超出常规 LLM eval，长 prompt / 长上下文校准真的重要。

Michael 开放提问（可开麦或继续打字）。

### Q1（Srikanth）：有没有博客同时展示 Compressor 前后的准确率与吞吐，并和其他压缩库对比？

![Srikanth 提问](slides/33_qa_srikanth_compare_libs.webp)

**Michael** 复述需求：① 各量化方法准确率；② 方法带来的性能变化；③ 不同 compression library 实现对比。

回答要点：

- 实现同一算法的库，**准确率通常接近**；更大变量是 **校准数据**——要有意识地选校准集  
- 在 **vLLM** 里，同一精度/scale 形状的 checkpoint，一般走**同一套 kernel**，不会因为「谁量化的」而区分——除非存盘格式 / scale 布局差很多（如 group vs channel-wise）  
- 精度对比可看博客与论文；提到去年一类工作（口播绰号 *give me BF16 or death*）覆盖 FP8 / INT8 / 4-bit，并强调不要只看简单 open LLM eval，还要看 **长上下文与更难评测**；很多结论已写在 HF model card  

**Kyle** 补充：Compressor 不是唯一库，但优势在于：

- 算法实现较全，且有 Red Hat AI 团队维护参数化与例子  
- 提供可直接在 vLLM 跑的预量化模型，迭代快（性能/内存友好）  
- 持续加 transforms、attention quantization 等  

另有听众强调：社区能否快速迭代也很关键。

### Q2（接话）：MoE 的 router 与 expert 要不要不同精度？

![MoE router 讨论](slides/34_qa_moe_router.webp)

听众：router 对 FP4/NVFP4 可能更敏感；或许 router 留更高精度、expert 用更低比特。

**Kyle**：同意——**router 层特别敏感**；Compressor 的 examples 与社区支持会覆盖这类「非均匀」配置。准确率不够或不够快时，欢迎带着复现来问。

**Brian**：今年还想把 non-uniform 从「人工看每层 reconstruction loss」推进到更自动的工具。

### Q3（Thomas，自称推理新手）：生产模型一般能量化掉多少内存才开始严重掉点？

![Thomas 提问内存](slides/35_qa_thomas_memory.webp)

**Kyle**：

- **更大模型通常更好量化**（更容易高 recovery）  
- 选对算法：**FP8** 基本可视为 **接近无损**，BF16→FP8 权重大约 **减半**  
- **INT4 / FP4**：可能有轻微损失；错层、错算法、难量化模型会放大；成功时权重约 **4×** 减小  
- 指向 **Red Hat AI** 的 HF org：大量 Compressor 产物卡上直接写 **accuracy recovery / eval**

![HF model cards 讨论](slides/36_qa_hf_model_cards.webp)

Brian：聊天里贴了一张卡给 Thomas——例如可见 **Qwen3-Next** 一类走到 **W4A16** 时约 **98% recovery** 的复现说明（**具体模型卡以聊天链接 / HF 页面为准**；口播 ASR「Qwen 30 Qwen 3 next」）。

---

## 25. 社区收束

![Get involved](slides/30_get_involved.webp)

屏幕 CTA：Contribute / 反馈 Office Hours / 加入 **Slack** / 加入 Red Hat 的 vLLM 使命（招聘）。

![Thank you](slides/31_thank_you.webp)

Michael：感谢 Kyle、Brian、Ali、Zewen。下周还有一场；Saša：可能再下一周会休息一下，之后回到更规律排期。下周专题：**CPU / KV offloading connector**——或许会默认开启并有更多性能故事。

（**Thank you** 页仅作收束，不作为问答配图。）

---

## 26. 工程经验

1. **生产 on-prem + MoE ⇒ 4-bit 常是硬门槛**：不是「锦上添花」，而是模型能不能部署的问题。  
2. **学术榜保住 ≠ 产品可用**：North 上 agent / tool-use / 长上下文挂了，就必须换校准分布。  
3. **校准数据要像推理，而不是像系统提示**：超长、重复的 system/tool 文本会污染 AWQ 的 mean activation，把 grid search 方向带偏。  
4. **Token masking 是一等能力**：借 state system 做最小改动，并可复用到其它 modifier；长系统提示时代会越来越关键。  
5. **Non-uniform quantization**：router vs expert、敏感层 vs 不敏感层，值得保留更高精度或不同算法。  
6. **同一算法、不同库 ≈ 相近精度；差异常在校准与存盘布局**：vLLM 侧按最终精度/scale 形状选 kernel。  
7. **读表先读表头**：Batched Calibration 的 **15% / 30% / 60%** 是 **runtime reduction**；NVFP4 表是 **Aggregated logic relative drop**；W4A8 口播 **40% / 20–30%** 是 **TTFT/TPOT 延迟改善**——三者不可互换。  
8. **AWQ 要泛化 scheme**：从死写 W4A16 迁到 compressed-tensors primitives，才能快速接到 **NVFP4**。  
9. **Batched calibration 是墙钟杠杆**：尤其对 AWQ 这种「反复 forward + grid search」；`batch_size` + `truncation/padding` collator 值得默认就试。  
10. **Algorithms 可堆叠**：研究侧要 AWQ→再 GPTQ/量化；Transforms（改分布）≠ Quant modifiers（真量化）。  
11. **model_free_ptq** 解决 day-0 / 非 HF 定义，但只适合 **data-free**；Mistral Large 3 FP8 是样板。  
12. **Attention/KV 任意量化先服务实验**：今天 Transformers 路径可玩 FP8/INT8/FP4/INT4 × 多种 strategy，用来倒逼 vLLM 原生支持。  
13. **AutoRound** 把 round 边界与 clipping 变成可学习参数，是 GPTQ/AWQ 之外又一个「冲 recovery」工具；看 support matrix，**MxFP4 仍 WIP**。  
14. **分布式量化是下一座山**：单卡 sequential → data parallel + parallelized modifiers；配合用户调研（#2262）决定投哪里。  
15. **v0.14 运维侧**：async scheduling 默认开（出问题再 `--no-async-scheduling`）；`--max-model-len auto` 与 model inspection 降低「猜配置」成本；ROCm 终于有官方 wheel/镜像。

---

## 27. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方描述 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 场次 | **#41**，**January 22, 2026**；上传 **2026-01-23**；时长 **~1:00:34** | 标题页红章年份若视觉不清，以 YouTube / 博客 **2026** 为准 |
| 主持人 | **Saša Zelenović** | Sasha Zelenovic |
| 维护者 | **Michael Goin** | Goins / Going |
| Red Hat 讲者 | **Kyle Sayers**；**Brian Dellabetta** | Cal / Brighton |
| Cohere 讲者 | **Zewen Shen**；**Ali Edalati** | Zahran / Zohaib / Zuman；Ali Zaidiwan |
| 库名 | **LLM Compressor**；**compressed-tensors**；**vLLM** | ONNX/LM/Allen/Aaron Compressor；VLM |
| 生态页 | **65K+** stars；**800+** PRs/月；**500K++** GPUs；**10K+** Slack；**>100** arches | OCR 易把 800+ 读成 8300；口播「200+ arches」以屏幕 **>100** 为准 |
| v0.14 规模 | **660** commits / **251** contributors / **86** new | — |
| Batched calib | **Qwen3-30B-A3B**：GPTQ **15%**、NVFP4 **30%**、AWQ **60%** runtime reduction（bs32 vs 1） | 「60% 加速」易被听成 60×；**是墙钟减少** |
| AutoRound gsm8k | exact_match **0.911**（flexible/strict） | 这是任务分数，不是加速比 |
| NVFP4 表 | RTN **-1.80%**；AWQ **-0.10%**（Aggregated logic relative drop） | 「round 2 years」→ **RTN**；不是吞吐加速 |
| W4A8 | 柱顶 **ms**：TPOT bs32 **83→62.2**、bs128 **134.5→94.3**；TTFT bs4 **5399→3294**、bs32 **6205→3644**。口播 TTFT **~40%**、TPOT **~20–30%** | 柱顶有数字标签，已写入正文；勿与 **-0.10%** 质量掉点混读 |
| 校准默认 | **ultrachat_200k**，**max_seq_len=2048**；内部 traces 至 **64k** | Ultra set；20K/220K 为口播量级举例 |
| 模型名 | **Command A Reasoning**；**Mistral-Large-3-675B-Instruct-2512**；scheme **FP8_BLOCK** | Command R；ML3 |
| Issue / PR | Roadmap **#2262**；token masking **#2250**；NVFP4 AWQ **#2189**；vLLM W4A8 **#29691** / **#23198** | — |
| 下期 | 屏幕 **Jan 29** CPU offloading connector；**Feb 12** Triton backend | 「NVIDA」为屏幕拼写 |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / GitHub 为准**。

---

## 28. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=lXub9qlQ1YM |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1_r50rmRcB6PY2hBEFk5lqJfgtnb3NQzMHTmNjClQHi0 |
| 报名 | https://red.ht/office-hours |
| LLM Compressor | https://github.com/vllm-project/llm-compressor |
| v0.9 博客 | https://developers.redhat.com/articles/2026/01/16/llm-compressor-090-attention-quantization-mxfp4-support-and-more |
| Roadmap #2262 | https://github.com/vllm-project/llm-compressor/issues/2262 |
| Token masking #2250 | https://github.com/vllm-project/llm-compressor/pull/2250 |
| NVFP4 AWQ #2189 | https://github.com/vllm-project/llm-compressor/pull/2189 |
| AutoRound（Intel） | https://github.com/intel/auto-round/ |
| vLLM Quick Start（含 ROCm） | https://vllm.ai/#quick-start |
| Slack | https://slack.vllm.ai |

---

## 29. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–02:17 | Saša 开场、嘉宾、议程与后续场次 |
| 02:17–03:17 | Michael 音频故障与「被量化」玩笑 |
| 03:17–07:47 | Meetup 日程；What is vLLM |
| 07:47–20:37 | Omni 模型；v0.14.0 全文；ROCm 官方产物 |
| 20:37–31:49 | Kyle：Compressor 简介；v0.9；Attention/KV；model_free_ptq；AutoRound |
| 31:49–40:40 | Brian：AWQ 增强；Batched Calibration；v0.10 RFC 与调研 |
| 40:40–45:38 | Zewen：on-prem/MoE；North；token masking |
| 45:38–48:30 | Ali：NVFP4 W4A16；W4A8 Command A Reasoning |
| 48:30–59:32 | Q&A：库对比、MoE router、内存可压多少、HF cards |
| 59:32–01:00:34 | 收束；预告下周 CPU/KV offloading |

---

*笔记整理自 YouTube timedtext 英文自动字幕（1632 cues，无 ≥8s 缺口）+ 官方 31 页投影片 + 若干 Q&A Meet 全幅帧；专名与数字已按屏幕核对。*
