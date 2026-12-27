# vLLM Office Hours #48｜vLLM 项目更新与 Tool Calling（2026-04-30）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周生态更新（**Recipes 重设计**、单节点 **P/D Disagg**、**MiniMax M2.7 + Blackwell Ultra**、**Gemma 4 on Jetson**、**FP8 KV-cache**、**Speculators v0.5**、**Hy3 / MiMo-V2.5 / Ling-2.6-flash**、**DeepSeek V4**）、**vLLM v0.20** 发布要点，以及专题：**Tool Calling** 的三件套（LLM / chat-template / tool-call-parser）、评测、失败模式、Q2 路线图，加上 **Claude Code + OpenCode** 对 **Gemma 4** 的 live demo 与全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #48] vLLM Project and Tool Calling Update - April 30, 2026** |
| 视频 | https://www.youtube.com/watch?v=N4qRxarKYFE |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 13** 集；用户 1–51 范围中的 **第 13** 集） |
| 时长 | **约 1:03:21**（本地 `ffprobe` **3801.41 s**；源片 **1920×1080**） |
| 上传日期 | **2026-05-01**（YouTube `upload_date` **20260501**；场次日期 **April 30, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 项目更新 | **Michael Goin**（Sr. Principal Engineer / **vLLM Core Maintainer**，Red Hat AI） |
| 专题主讲 | **Rob Greenberg**（Principal Product Manager，Red Hat AI）· **Benjamin Browning**（Sr. Principal Software Engineer，Red Hat AI） |
| 投影片列名 | 另有 **Saša Zelenović**（Sr. Manager, Technical Marketing，Red Hat AI；本场口播未主导） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1mHT-F7KJZEmVcNMAHyd3tDEAZtXwlHoEB11Iei3kyJU/)（导出 PDF **38** 页，**960×540 pts** → 本笔记统一 **1920×1080**；另含 1 帧 live OpenCode 全幅视频画面） |
| Recipes | https://recipes.vllm.ai · https://github.com/vllm-project/recipes |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours · https://vllm.ai/events |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction and vLLM Community Update |
| 20:32 | What's new in vLLM 0.20.0 |
| 29:04 | Tool Calling in vLLM: Current State and Future Plans |
| 52:09 | Open Discussion and Q&A |

（口播约 **52:09** 起 Q&A；此前约 **48:30–52:09** 为 Ben 的 **Claude Code / OpenCode** live demo。结尾 Thank you 页只放在收束小节，**不**当作问答截图。）

**字幕说明**：`yt-dlp --write-auto-sub` 与 YouTube timedtext **均遇 429 / 空响应**；TubeAlfred **0 credits** 不可用。本笔记口播依据本地 **faster-whisper `small.en`**（已缓存）对 **16 kHz** 单声道 wav 转写（`transcript/whisper_small_en.srt`，**867** 段）。首轮 faster-whisper 开了 VAD，约 **00:17–00:31**、**01:23–01:53**、**02:35–05:12** 三段口播被切掉。已关闭 VAD 对这三段音频重转写，并把漏掉的口播补进第 1、2、3 节。这三段不是静音。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM/BLM/DLM、**Michael Goin**→Goan、**DeepSeek V4**→DeepCP4/DeepSeq、**Hy3**→high three、**MiMo**→Nemo、**MORI-IO**→Maury IO、**Blackwell**→Black Wall、**Jetson**、**TurboQuant**、**FA4**→FlashTension 4、**ROCm**→RockM、**DFlash**→D flash、**EAGLE**→EGLE、**Nemotron**→Nematron、**Qwen**→Quinn/Quen、**Gemma 4**、**Claude Code**→Cloud/Clog Code、**OpenCode**、**BFCL**、**SWE-bench**→Swedish/sweet bench、**τ-bench**→tile/tau bench、**ClawBench**、**xLAM**、**LiteLLM**→light LM、**XGrammar**→X grammar 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9（未左右裁切）。OpenCode/Claude Code live demo 另收录源视频全幅帧 **1920×1080**（含讲者小窗/UI chrome）。**不以**结尾 Thank you 页冒充问答画面。

**范围**：仅本集 Office Hours **#48**。不含后续 May 14 Agent Applications、May 28 Intel CPU 专场正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [近两周议程与后续 Office Hours](#2-近两周议程与后续-office-hours)
3. [vLLM 生态速览](#3-vllm-生态速览)
4. [vLLM Recipes 重设计](#4-vllm-recipes-重设计)
5. [单节点 Prefill/Decode Disaggregation（MORI-IO）](#5-单节点-prefilldecode-disaggregationmori-io)
6. [MiniMax M2.7 + Blackwell Ultra](#6-minimax-m27--blackwell-ultra)
7. [Gemma 4 on Jetson](#7-gemma-4-on-jetson)
8. [FP8 KV-cache 与 Attention 量化](#8-fp8-kv-cache-与-attention-量化)
9. [Speculators v0.5](#9-speculators-v05)
10. [Hy3、MiMo-V2.5、Ling-2.6-flash](#10-hy3mimov25ling-26-flash)
11. [DeepSeek V4：Day 0 到 Week 1](#11-deepseek-v4day-0-到-week-1)
12. [vLLM v0.20 发布要点](#12-vllm-v020-发布要点)
13. [专题交接：Tool Calling Update](#13-专题交接tool-calling-update)
14. [什么是 Tool Calling](#14-什么是-tool-calling)
15. [为什么 Tool Calling 重要](#15-为什么-tool-calling-重要)
16. [三件套：LLM · Chat Template · Tool Call Parser](#16-三件套llm--chat-template--tool-call-parser)
17. [vLLM 在 Agentic Stack 中的角色](#17-vllm-在-agentic-stack-中的角色)
18. [Part 1：语言模型与交错推理](#18-part-1语言模型与交错推理)
19. [Part 2：Chat Templates](#19-part-2chat-templates)
20. [Part 3：Tool Call Parsers](#20-part-3tool-call-parsers)
21. [如何衡量成功：评测矩阵](#21-如何衡量成功评测矩阵)
22. [Tool Calling 常见翻车点](#22-tool-calling-常见翻车点)
23. [路线图总览与新模型接入](#23-路线图总览与新模型接入)
24. [交错 Thinking 的多轮 Prompt 示例](#24-交错-thinking-的多轮-prompt-示例)
25. [Parsers / Structured Outputs / API 对等与可用性](#25-parsers--structured-outputs--api-对等与可用性)
26. [Live Demo：Claude Code + OpenCode × Gemma 4](#26-live-democlaude-code--opencode--gemma-4)
27. [Q&A 全记录](#27-qa-全记录)
28. [工程经验](#28-工程经验)
29. [数字核对与口播勘误](#29-数字核对与口播勘误)
30. [本场关键链接速查](#30-本场关键链接速查)
31. [附录：本场时间线](#31-附录本场时间线)

---

## 1. 开场与嘉宾

![Office Hours 48 标题页与嘉宾](slides/01_title.webp)

口播开场时 **Saša** 似乎在休假（ASR：「is out on vacation right now」）。紧接着 Michael 说明今天内容很多：刚有一次很大的 **vLLM** 发布，并且有 **Rob** 和 **Ben**（Red Hat AI）对过去一段时间里 vLLM 内置 **tool calling** 支持与基础设施的深入讲解。**Michael Goin** 自我介绍：做 **vLLM** 近 **两年半**，Red Hat AI **Sr. Principal Engineer**、**vLLM Core Maintainer**。本场除项目更新外，专题是 **Tool Calling**，嘉宾：

- **Rob Greenberg**：Principal Product Manager，Red Hat AI
- **Benjamin Browning**：Sr. Principal Software Engineer，Red Hat AI

投影片标题：**Special Topic: vLLM Project and Tool Calling Update · April 30, 2026**。

---

## 2. 近两周议程与后续 Office Hours

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」：

**vLLM Project Update**

- **vLLM Recipes Redesign**
- **vLLM P/D Disagg for Single-Node Inference**
- **MiniMax M2.7 + Blackwell Ultra Optimization**
- **Gemma 4 vLLM on Jetson**
- **FP8 KV-cache + attention in vLLM**
- **Speculators v0.5**
- **Hy3, DeepSeek V4, MiMo-V2.5, Ling-2.6-flash**
- **vLLM v0.20 Release**

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** vLLM Project and Tool Calling Update
- **[May 14]** Latest Trends in AI Agent Applications and vLLM
- **[May 28]** vLLM on Intel CPUs: Benchmarks and how to get started

底部：Register for all sessions / View previous recordings。

口播预告（约 **01:23–01:53**，首轮转写漏掉）：**vLLM 0.20** 是一次很大的发布，改动多、重要模型支持多，他会深入讲其中最重要的特性。后半场是 **tool calling** 更新，最后是 live **Q&A**。聊天区可以随时提问，他们会当场或最后回答。

---

## 3. vLLM 生态速览

![What is vLLM 生态指标](slides/03_what_is_vllm.webp)

Michael 先确保观众知道 **vLLM** 是什么：高吞吐、内存高效的开源 **LLM** 推理服务引擎；大规模生产中最常用的开源 LLM serving。

屏幕要点（以投影片为准）：

- **78K+** GitHub stars，**2000+** PRs/月
- 每天数百万 GPU 小时在跑
- Slack **13K+** 成员（`slack.vllm.ai`）
- **>2500** 贡献者，来自 **>50** 家主要公司
- Broad Model Support（**>100** arches）；Tensor / Pipeline / Expert / Data / Context Parallel；Disagg Prefill/Decode、Disagg Encoder
- 硬件：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等
- 生态：屏幕右侧 **Diverse Project Ecosystem** 列出 **llm-d**、**vLLM-Omni**、**GuideLLM**、**vLLM Semantic Router**、**LLM Compressor**、**Speculators**、**Production Stack**

口播补充（约 **02:35–05:12**，首轮 VAD 切掉，已重转写补回）：

- Slack 有 **13,000+** 成员，欢迎加入。如果在 GitHub 上的问题没被注意到，可以到 Slack 再 ping，他们会帮忙。
- 流行和重要性带来了数十家主要学术机构和大公司向上游开源回馈；**2,500+** 独立贡献者，项目相对短的生命周期里口播说大约 **三年**。
- 受欢迎的原因之一是接口好用：Python 库，`pip install vllm`，再 `vllm serve` 你喜欢的模型（Hugging Face 或本地磁盘）。
- 模型架构：口播先说 **100+**，随即改口「actually now **200+**」。**屏幕写的是 Broad Model Support（>100 arches）**，笔记以屏幕的 **>100** 为准，口播的 200+ 记在勘误。
- 性能不只在 NVIDIA GPU 上好。vLLM 定下的高效运行方式，让 **十多个** 硬件后端和插件能接入，在 **Google TPU、AMD GPU、Apple Silicon Metal** 等上面跑这些架构。
- vLLM 不只是推理引擎，而是更大的项目生态：它是 **PyTorch Foundation** 的一部分；GitHub 组织里的项目覆盖完整部署链路——压缩/量化（**LLM Compressor**）、训练投机解码草稿模型（**Speculators**）、基准测试（口播近音 “DIALM”，屏幕生态格是 **GuideLLM**）、**Semantic Router**、把 vLLM 扩展到全模态输入输出的 **vLLM Omni** 等。

上手命令示意：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

---

## 4. vLLM Recipes 重设计

![vLLM Recipes Redesign](slides/04_recipes_redesign.webp)

Michael 最想强调的一项：新地址 **recipes.vllm.ai**，并欢迎贡献（`github.com/vllm-project/recipes`）。核心问题「How do I run model X on hardware Y for task Z?」现在有可点击答案。

投影片要点：

- **URL 镜像 Hugging Face**：把 `huggingface.co` 换成 `recipes.vllm.ai` 即可跳到对应 recipe（例：`recipes.vllm.ai/Qwen/Qwen3.6-35B-A3B`）
- **交互式命令构建器**：选硬件、变体、策略（tensor / tensor+expert / data+expert；单机或多机；或 prefill/decode disagg 集群），开关特性后得到确切 `vllm serve` 命令
- **可插拔硬件**：NVIDIA + AMD 已接入；Hopper/Blackwell 与 MI300X/MI355X 一键切换并自动套对 flag/env
- **给 Agent 的 JSON API**：每个 recipe 也有 `.../<org>/<repo>.json`
- 仓库内带 **agent skill**，可端到端贡献新 recipe

口播补充：可开关 **tool calling** / **reasoning parser** 等特性；目标是让用户看清「社区验证过的推荐部署」。

---

## 5. 单节点 Prefill/Decode Disaggregation（MORI-IO）

![Single-Node P/D Disagg / MORI-IO 博文](slides/05_pd_disagg_moriio.webp)

博文：`vllm.ai/blog/moriio-kv-connector`（投影片标题：**Why Your Single-Node vLLM Setup Needs P/D Disaggregation**）。

口播要点：

- 来自 **AMD** 嵌入式 LLM 团队的 **MORI-IO KV connector**，用于在 disagg 的 prefill / decode 实例之间传 **KV cache**
- 许多人以为 **P/D disagg** 只对多节点集群有用；这篇强调 **单节点**（例如 8 GPU）也能改善 **goodput**（在满足 TTFT/ITL SLO 的前提下提高有效吞吐）
- 图示对比 Standard（1×TP8 / 2×TP4）与 MORI-IO Read/Write（1P+1D）等；屏幕上有 TTFT / ITL 阈值与 goodput 条形图（具体百分比以屏幕为准）

---

## 6. MiniMax M2.7 + Blackwell Ultra

![MiniMax M2.7 + Blackwell Ultra 优化](slides/06_minimax_blackwell.webp)

NVIDIA 开发者博文（链接以投影片为准）：讲述如何把 **MiniMax M2** 系列在 **vLLM** 上对 **Blackwell Ultra**（口播：**B300 / GB300**）做内核级优化。

屏幕要点：

- 新的 **QK RMS Norm** kernel：把 query/key normalization 与周围 compute/communication **融合成单次 launch**
- 把 **TensorRT-LLM FP8 MoE modular kernel** 接到 vLLM 的 MoE forward，让 M2.7 expert 层走已为 Blackwell Ultra 调过的路径
- 在 **1K/1K** 基准上，交互性–吞吐 Pareto 前沿最高约 **2.5×** throughput（投影片大字 **2.5x in a month**；口播强调「部署配置不变、只升 vLLM 版本」）

---

## 7. Gemma 4 on Jetson

![Gemma 4 on Jetson AI Lab](slides/07_gemma4_jetson.webp)

入口：`jetson-ai-lab.com/tutorials/gemma4-on-jetson`。

口播：Jetson 面向嵌入式 / 边缘 / 机器人等功耗受限场景；教程覆盖 **Gemma 4** 多模态、**reasoning / tool calling**、音频等，并有视频演示。屏幕表格给出 Orin / Thor 上不同变体的 **MODEL_ID**（含 E2B、E4B、26B-A4B、31B 等；以屏幕为准）。

---

## 8. FP8 KV-cache 与 Attention 量化

![FP8 KV-cache 博文图](slides/08_fp8_kvcache.webp)

博文：`vllm.ai/blog/fp8-kvcache`（标题：**The State of FP8 KV-Cache and Attention Quantization in vLLM**）。由 Red Hat AI 的 **Eldar** 主导，并与 **AWS Research** 合作；Michael 也是作者之一。

口播要点：

- 社区对 **KV 压缩**（含后续 **TurboQuant** 等）热情很高；这篇先把 **FP8 KV-cache + attention** 的正确性与性能摸清楚
- 不仅看 GSM8K / MMLU，还强调长上下文（如 OpenAI **MRCR**）、推理与 tool calling 评测上的稳定性
- 屏幕有 Before/After、Needle-in-a-haystack、Median ITL vs Input Length 等图（具体数值以屏幕为准）

---

## 9. Speculators v0.5

![Speculators v0.5 Online Training 与 DFlash](slides/09_speculators_v05.webp)

发布：`github.com/vllm-project/speculators/releases/tag/v0.5.0`。

口播 / 屏幕要点：

- **Online Training** 路径正式稳定：live **vLLM** 服务 ↔ Speculators trainer，在线取 **hidden states** 训练，提高 MFU
- 新增 **DFlash**（块扩散起草，一次 forward 并行起草多个 draft token；相对 EAGLE/MTP 的多步 forward）
- 图示 Math Reasoning 的 Median ITL：No Spec FP16 vs DFlash vs DFlash+FP8_Block（口播称可显著压低 median ITL；具体倍数以屏幕曲线为准）

---

## 10. Hy3、MiMo-V2.5、Ling-2.6-flash

![Day-0 模型支持拼贴](slides/10_hy3_mimo_ling.webp)

Michael 快速点名近两周 Day-0 支持：

- **Tencent Hy3-preview**（投影片/口播：foundation model 路线重做；v0.20 条目写 **295B / 21B-active MoE + 3.8B MTP**）
- **Xiaomi MiMo-V2.5**（Pro / Flash 等；ASR 常把 MiMo 听成 Nemo）
- **inclusionAI Ling-2.6-flash**（口播：约 **7B active**、较激进的 MoE 稀疏）

屏幕展示 Hugging Face 模型卡与示例 `docker` / `vllm serve` 命令片段。

---

## 11. DeepSeek V4：Day 0 到 Week 1

![DeepSeek V4 Day 0](slides/11_deepseek_v4_day0.webp)

![DeepSeek V4 Week 1](slides/12_deepseek_v4_week1.webp)

博文：`vllm.ai/blog/deepseek-v4`。

**Day 0（屏幕）**：在 **H200 / B200 / GB200** 上以领先的 disaggregated serving 性能上线；Efficient Long-context Attention 等架构点（细节见博文）。

口播补充：

- KV cache 相对 DeepSeek 3.2 约 **9×** 更小（「almost nine times smaller」）；上下文扩到 **1M tokens**——对 agent 前缀缓存 / 大代码库反复请求很关键
- DeepSeek 开源了 MXFP4/FP8 MoE、自定义 attention 等内核；vLLM 侧要在多硬件上对齐

**Week 1（屏幕）**：

- 在 **GB200** 上因接入 **DeepGEMM MegaMoE**（用于 DEP）带来约 **60%** throughput 提升（标注 **vLLM v0.20.0**）
- SemiAnalysis InferenceX 跟踪多硬件 Pareto；口播另提 B300 vs H200 可达约 **8×** 量级的吞吐/时延改善（「either in latency or throughput」——以屏幕曲线为准，勿把指标卡百分比误当成加速比）

Michael 提醒：Week 2/3 还有大量优化；见博文与 tracking issue。

---

## 12. vLLM v0.20 发布要点

![v0.20：Models / Quant / Engine](slides/13_v020_models_engine.webp)

![v0.20：Engine Core / Hardware / API](slides/14_v020_core_hardware.webp)

横幅：**752 commits** from **320** contributors，含 **123** new contributors。

### 12.1 Models, Quantization & Attention / Engine & Spec Decode（页 13）

**Models / Quant / Attention（节选，以屏幕为准）**

- **DeepSeek V4** support（#40860）
- **Hunyuan v3 (Hy3)** preview：295B / 21B-active MoE + 3.8B MTP（#40681）；HYV3 reasoning parser（#40713）
- **Granite 4.1 Vision** 内置多模态 + deepstack（#40282）
- **TurboQuant**：2-bit KV cache，**4×** capacity（#38479）
  - `--kv-cache-dtype turboquant_k8v4`：约 **2.6×** compression，在 Qwen3-4B / RTX PRO 6000 上 **79–100%** baseline throughput
  - `turboquant_3bit_nc` 最高约 **4.9×** compression；FA3/FA4 prefill support（#40092）
- **FA4** 重新作为默认 **MLA prefill**（#38819）——口播特别点给 **Blackwell + DeepSeek** 用户
- **MXFP4 W4A4 CUTLASS MoE** for SM100（#37463）：相对 Marlin 约 **12%** throughput（Qwen3-30B-A3B-MXFP4A16）
- 新架构：EXAONE-4.5、Phi-4-reasoning-vision-15B、Nemotron-v3 VL Nano/Super、Jina Embeddings v5、jina-reranker-v3 等
- **Breaking**：默认 **PyTorch 2.11 + CUDA 13.0**；**Transformers v5**；**Python 3.14** 初始支持；Pooler 配置重命名；pooling 模型 async scheduling 默认 OFF；Petit NVFP4 移除；`LLM.reward` 弃用等

**Engine / Spec Decode / Perf（节选）**

- Online quantization frontend（#38138）：`vllm serve --quantization fp8_per_tensor / fp8_per_block`；MXFP8 online 迁入新 frontend
- Persistent TopK scheduler for DSV3.2 DSA decode（#37421）：CUDAGraph-safe；B200 上 DSV3.2-NVFP4 约 **~17%** E2E；长序列 microbench 最高约 **2.94×**
- Eagle prefill full CUDA graph（#37588）：CPU dispatch overhead 约 **~70%** 下降；GB300 MiniMax-M2.5：c=1 时约 **23%** 更好 tok/s
- AITER MLA + Eagle3 on ROCm；Eagle3 for MiniMax-M2 / Gemma4
- Unified Synthetic Acceptance Rate for V1+V2 spec（#40662）——注意这是 **Acceptance Rate**，不是加速比
- TRTLLM GEN NVFP4 MoE、per-token-head INT8/FP8 KV quant、ViT full CUDA graph for Qwen3-VL 等

口播强调：CUDA 13 成为默认后，Grace Blackwell 等场景可更接近「`pip install vllm`」；CUDA 12.9 wheel 仍可通过 `wheels.vllm.ai` 获取。

### 12.2 Engine Core / Hardware / API（页 14）

- **vLLM IR** foundation（#33825）：面向 custom ops 的**函数式** IR（口播澄清：不是复杂编译器 IR），统一 rms_norm 等跨 `vllm_c` / aiter / xpu_kernels / oink 的分发
- **Model Runner V2**：Eagle prefill cudagraph、按 attention backend 自动解析 cudagraph mode/sizes、rejection-sample、multi prompt-logprobs、warmup 覆盖等
- **MoE refactor**：Unquantized / CT W8A8 Oracle flow、LoRA refactor、chunking 移除等
- **torch.compile**：AOT + batch-invariance、MLA + group FP8 fusion 等
- **HMA KV offload**：GPU-side KV events、统一 memory layout、multi-KV-group
- **NVIDIA**：SM120 swapAB CUTLASS blockwise FP8、SM110（Jetson Thor）、batched KV swap via `cuMemcpyBatchAsync` 等
- **AMD ROCm**：zentorch CPU backend、RDNA 3.5/4 device IDs、MORI EP、**ROCm DFlash**（#39703）等
- **Intel XPU** 上 torch 2.11；CPU 侧 draft-model speculative decoding、s390x、ARM BF16 GELU LUT
- 大规模 serving：3FS KVConnector、EPLB communicator、heterogeneous TP 上的 Full P/D（Mamba2）等
- API：Generative Scoring；Anthropic `/v1/messages` 的 `chat_template_kwargs`；Responses API 的 presence/frequency penalty；Mistral Grammar factory；标准 `grpc.health.v1`；pooling entrypoints 大修

交接：接下来把舞台交给 **Rob** 与 **Ben** 讲 Tool Calling。

---

## 13. 专题交接：Tool Calling Update

![Today's special topic: Tool Calling](slides/15_tool_calling_topic.webp)

![Agenda](slides/16_agenda.webp)

**Rob Greenberg** 主持幻灯；**Ben Browning** 负责评测、路线图与 demo。议程：

1. What is Tool Calling?
2. Why does it matter?
3. The Three-Part System: LLM, chat-template, tool-call parser
4. How Do We Measure Successful Tool Calling?
5. Where Tool Calling Goes Wrong
6. vLLM Tool Calling Roadmap（Q2 Focus）

请把问题留到最后；聊天区可随时贴问题。

---

## 14. 什么是 Tool Calling

![What is Tool Calling 流程](slides/17_what_is_tool_calling.webp)

![Tool Calling Happens Here](slides/18_tool_calling_happens_here.webp)

高层例子：用户问「伦敦现在几点？」——模型无法只靠训练数据给出实时答案，需要调用外部工具。

流程（屏幕）：

1. Agent / 你的程序收到用户问题
2. 模型识别需要工具，按约定格式响应
3. 解析意图 → 执行如 `get_current_time(location="London")`
4. 工具返回 `"3:00 PM"` → 回灌模型 → 自然语言回答用户

Rob 强调：真实 agent 很少「只转一圈」；循环会反复进行。更关键的是——在开源权重 + OpenAI 风格 API 的世界里，**Tool Calling 发生在推理服务器内部**（屏幕高亮 **Tool Calling Happens Here**），责任在 **vLLM** 一侧。

---

## 15. 为什么 Tool Calling 重要

![Why does tool calling matter](slides/19_why_matters.webp)

口播金句：若 **2025** 是模型之年，**2026** 是 **Agent** 之年。开源权重模型近几个月在 **reasoning** 上跃进；模型不再只是答题，而是规划、决定何时行动、反思结果再串步骤——**tool calling 是胶水**。

三大驱动力（屏幕）：

- **MCP Explosion**：Model Context Protocol 客户端/服务器依赖准确、结构化的 tool calling
- **AI Agents**：LangGraph、Llama Stack、CrewAI、Kagenti 等通过 `tool_calls` 驱动执行环
- **Enterprise Apps**：把业务系统接到 AI 的强制需求，推高真实 tool calling 规模

底部提醒：OpenAI API 把工具责任从客户端挪到推理服务器——双刃剑。

| API | 含义（屏幕） |
| --- | --- |
| Completions API | 手工 tool prompting；客户端解析响应 |
| Chat Completions API | 请求里带 `tools`；响应里 `tool_calls` |
| Responses API | 服务器拥有更多；**配置更重要** |

---

## 16. 三件套：LLM · Chat Template · Tool Call Parser

![The Three-Part System](slides/20_three_part_system.webp)

三者必须对齐到所用模型——**一个不匹配就会静默断链**：

| # | 组件 | 作用 |
| --- | --- | --- |
| 01 | **LLM** | 具备 tool calling / 正确 reasoning 行为的模型 |
| 02 | **chat-template** | Jinja2：把 API request → 模型实际看到的 prompt |
| 03 | **tool-call-parser** | 把原始生成文本解析成结构化 `tool_calls` |

**Critical（屏幕）**：若 Chat Template 与 Tool Call Parser 不匹配，模型仍可能生成「看起来正确」的 tool call，但只会落在 **`content` 原始文本**里，而不是结构化 **`tool_calls`**；**不抛错**；Agent **静默吃到垃圾**。

Rob：很多人觉得「开源模型不行」，根因经常是这一环，而不是「模型本身比 Opus 差一档」那么简单。

---

## 17. vLLM 在 Agentic Stack 中的角色

![What is vLLM's role / Agentic Stack](slides/21_vllm_role.webp)

屏幕叙述：开源权重模型推理能力猛进；同时 agent harness / SDK 在上下文管理、记忆、长程问题上快速演进。**vLLM** 是把两端粘成完整栈、让爱好者 / 创业公司 / 企业都能依赖的基础设施。

---

## 18. Part 1：语言模型与交错推理

![Part 1: The Language Model](slides/22_language_model.webp)

现代 reasoning 模型「边想边说」。困难不在第一句回答，而在 **交错推理（interleaved reasoning）**：

`<thinking> → tool_call() → <thinking> → …`

下一轮 user turn 时，harness 回灌什么？

- 只回最近一次 tool call？
- 整个当前 user turn？
- **历史上每一次 reasoning trace？**

不同模型（Nemotron / Gemma 4 / Qwen / DeepSeek…）期望不同。

**vLLM 可控点（屏幕）**：

- Chat templates（模型专用 Jinja2：reasoning 标记与历史 framing）
- vLLM 核心代码（token streaming、上下文裁剪、暴露 reasoning blocks）
- 厂商库（transformers / helpers 有时自带上下文逻辑）

**Today's posture**：先用模型厂商推荐。  
**Where we're heading**：用 **BFCL v4、ClawBench** 等定量评测，走出「好像能用」。

要点：模型的 reasoning **不只是文本，而是状态**——保留什么，等于决定下一步能想什么。

---

## 19. Part 2：Chat Templates

![Part 2: Chat Templates 正确与错误示例](slides/23_chat_templates.webp)

Chat template 做什么：

- 接收 API 的 messages + tools
- 渲染成送入模型的 raw text prompt
- **必须**匹配模型训练时的输入约定
- 通常随 tokenizer 发布；可用 `--chat-template /path/to/template.jinja` 覆盖

**正确示例（Llama-3.3-70B JSON mode）**——屏幕注明 3.3 与 3.1 共用同一模板；示例取自 vLLM examples（标签提示用 v0.9.1）：

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --chat-template ./llama3.1_json.jinja \
  --enable-auto-tool-choice \
  --tool-call-parser llama3_json
```

**危险陷阱（Pythonic mode）**：`tool_chat_template_llama3.2_pythonic.jinja` 为 **Llama 3.2** 设计，**不是** 3.3。拿来配 3.3 = **静默误配置**：

```bash
# WRONG for Llama-3.3
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --chat-template ./llama3.2_pythonic.jinja \
  --tool-call-parser pythonic
```

屏幕结论：**每个模型至多有一个正确的 chat-template；没有「通用安全选项」。** 优先查 **recipes.vllm.ai** 与 Hugging Face model card。

---

## 20. Part 3：Tool Call Parsers

![Part 3: Tool Call Parsers](slides/24_tool_call_parsers.webp)

Parser 把模型吐出的非结构化文本变成应用可执行的结构（JSON / Python 等）。

**vLLM v0.20.0 内置 parser 示例（屏幕）**

| Parser 名 | 适用 |
| --- | --- |
| `llama3_json` | Llama 3.1 / 3.3（JSON） |
| `qwen3` | Qwen3 |
| `hermes` | NousResearch Hermes |
| `mistral` | Mistral / Mixtral |
| `granite` | IBM Granite |
| `qwen3_coder` | Qwen3-Coder、**Nemotron 3** |

关键 flag：

```bash
--enable-auto-tool-choice          # 必需
--tool-call-parser llama3_json     # 按名选内置 parser
--tool-parser-plugin /path/to/parser.py   # 自定义（如 xLAM）
--tool-call-parser xlam
--chat-template /path/to/template.jinja
```

---

## 21. 如何衡量成功：评测矩阵

![How Do We Measure Successful Tool Calling](slides/25_measure_success.webp)

**没有单一评测覆盖全栈**——模型级、Agent 级、端到端各自暴露不同失败模式。

| 评测 | 层级 | 要点（屏幕） |
| --- | --- | --- |
| **BFCL v4** | model-level | 串行/并行/多轮 function calls；AST 匹配；v4 增加 web search / memory；[leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) |
| **SWE-bench Verified** | agent-level | **296** 个真实 GitHub issue + 人工验证测试；[站点](https://princeton-nlp.github.io/SWE-bench) |
| **τ-bench (Tau-bench)** | agent-level | 多轮、模拟用户、政策合规（零售/航空）；[repo](https://github.com/sierra-research/tau-bench) |
| **ClawBench** | agentic | 打分 harness + config + model + memory；[repo](https://github.com/openclaw/clawbench) |

Ben：日常会用这些 eval + 「vibe check」（Claude Code / OpenCode / 你喜欢的 deep agent）来微调 template 与 parser。

---

## 22. Tool Calling 常见翻车点

![Where Tool Calling Goes Wrong](slides/26_where_goes_wrong.webp)

四种反复出现的失败——**多数是静默的**：模型发出了合法调用，parser 读不出来。

1. **Mismatched parser & template**（最常见）：模板一种格式、parser 扫另一种 → 合法 tool call 落在 `content`，`tool_calls` 为空  
2. **Assuming family compatibility**：Llama 3.2 的模板/parser **静默搞坏** 3.3；同家族也不要随便复用，除非作者明确说兼容  
3. **Ignoring the model card**：例如 Salesforce **xLAM** 自带 vLLM 兼容 parser；复制粘贴「通用配置」→ 未解析输出  
4. **Trusting silent failures**：解析失败**不抛错**；`finish_reason` 变成 **`"stop"`** 而不是 **`"tool_calls"`**

**Telltale sign（屏幕）**：tool call 文本出现在 `content`，`tool_calls` 为空，`finish_reason` 是 `"stop"`。

---

## 23. 路线图总览与新模型接入

![vLLM Tool Calling Roadmap](slides/27_roadmap.webp)

![Supporting New Models](slides/28_supporting_new_models.webp)

战略目标：把 vLLM 夯实为 **agent-driven ecosystem** 的首选引擎。

新模型 Day-one 三件事（屏幕）：

| Chat Templates | Parser Development | Harness Testing |
| --- | --- | --- |
| 分析多轮、tool response、交错 thinking 是否正确 | 审阅/精炼/协助编写 tool 与 reasoning parser | 在 Claude Code、OpenCode、OpenClaw 等真实 harness 上测 |

Ben：模型厂商贡献 parser 时常是 copy-paste——为了不挡 Day-0，先收技术债，再由核心组抽可复用模式。

---

## 24. 交错 Thinking 的多轮 Prompt 示例

![Example Multi-Turn Prompt with Interleaved Thinking](slides/29_multiturn_interleaved.webp)

屏幕展示 **Gemma 4** 风格的 token 文本表示（模型实际吃的是 token id）：用户要求移动 `final_report.pdf` 并创建目录 → 模型在 `<|channel>thought` 中规划 → `cd` / `mkdir` / `mv` 的 tool_call 与 tool_response 交错 → 最终自然语言确认。

口播：黄=thinking，红=tool_call，绿=tool_response；**interleaved thinking** 是长程 agent 解锁的关键；tokenization 上的细微差异会带来下游巨大影响。

---

## 25. Parsers / Structured Outputs / API 对等与可用性

![Parsers & Test Suites](slides/32_parsers_test_suites.webp)

![Structured Outputs](slides/33_structured_outputs.webp)

![Inference API Parity](slides/34_api_parity.webp)

![Usability Improvements](slides/35_usability.webp)

**Parsers & Test Suites**

- 抽取流式 / 非流式可复用解析模式，减少「每个新模型脆弱 copy-paste」
- 扩展统一测试；与社区赞助方定期汇报 agentic eval

**Structured Outputs**

- 目标：消灭解析失败、非法 tool 名、坏参数
- 把 grammar / **structural tags** 接到具体模型，引导 reasoning ↔ tool ↔ text 的合法转移
- 目前聚焦少量关键模型与 guided decoding backend；量到收益后再铺开
- 口播：用户常以为 structured output =「给我 JSON」；对 vLLM 来说它还能强制 special token、合法 tool 名与 JSON schema 参数——尤其在 **很长 context**（口播举例五十万 token 量级）时防止格式漂移

**Inference API Parity**

- 左：同一模型在 Chat Completions / Messages / Responses 等 API 上行为一致  
- 右：同一模型在任意 agent harness 上可用——「你选的模型 + 你选的 harness，由 vLLM 驱动真实工作」

**Usability**

- 用 **recipes.vllm.ai** 集中写清热门 tool-calling 模型配置（屏幕写 **all 7 popular tool calling models**——以屏幕为准）
- 与模型厂商合作，把测过的 vLLM 设置写进 HF model card
- 原型化 **更聪明的默认**：多数部署不必再手填 tool/reasoning parser flag

---

## 26. Live Demo：Claude Code + OpenCode × Gemma 4

![OpenCode demo 截图 1（投影片）](slides/30_opencode_demo1.webp)

![OpenCode / Claude Code 改 Rust 服务（投影片）](slides/31_opencode_demo2.webp)

![Live：Ben 分享屏幕跑 OpenCode](slides/39_opencode_live_video.webp)

投影片 30–31 是测试记录截图；现场约 **48:30** 起 Ben 分享屏幕做 **live vibe check**：

- 左侧 **Claude Code**、另开 **OpenCode**，都打到同一台 **vLLM** 上的 **Gemma 4**（口播：**31B** 量级；另一处称 Gemma 4 上下文 **256K**；还提到可用 **Nemotron 3** 的 **1M** 上下文视频）
- Claude Code 走 **Anthropic Messages API**；OpenCode 走 **Chat Completions**——同一 vLLM 都能干活
- Demo 内容：写 `main.py` / Hello World → 改写为 Go / Rust → 修错误处理、加 tracing、用环境变量配置 HOST/PORT → 更长上下文下的 edit/update（口播：streaming 支持「花了难以置信的功夫」）
- 强调：这些对「近年开源权重模型 + 较新的 vLLM」已不稀奇；服务器在 demo 中还很空闲

随后进入正式 Q&A（约 **52:09**）。

---

## 27. Q&A 全记录

（问答时段屏幕多为 Questions / 社区页或仍停在 demo；**不**用 Thank you 页充当问答截图。）

### Q1：Guided decoding / structured outputs 用哪个 backend？如何实现？

聊天里有人列 Outlines、LM Format Enforcer、Guidance、**XGrammar** 等。

**Ben / Michael**：vLLM 里已按你需要的约束类型自动选 backend，用户一般不必操心；通过 structured outputs / guided decoding（Chat Completions）按文档用即可。与 tool calling 更相关的是：已开始用 guided decoding、尤其是 **structural tags**，约束模型始终产出可解析的 tool call，避免「空 tool response」类问题；模型仍可能幻觉参数值，但返回给用户的应是合法 tool call 形态。后续会对更多模型自动打开（与厂商对齐，避免把模型推出其分布）；用户侧会看到更严的 OpenAI Chat Completions / Responses **strict function schema** 合规。例：近期合并的 **Mistral** 相关支持会按厂商偏好即时生成 grammar / structural tags。

### Q2：Demo 模型跑在本地硬件吗？

**Ben**：OpenCode / Claude Code 在自己笔记本上；通过 **SSH 端口转发** 打到机房的裸金属——该次是 **H100** 上的 **Gemma 4 31B**。办公室另有 **DGX Spark**，当时在折腾替代 OS 所以没用。若「本地」包含 DGX Spark 一类盒子，**Nemotron 3** 以及权重 **<80GB** 的多数前沿开源模型都可以。

**Michael**：还有 **vLLM Metal** 插件可在 Apple Silicon（MacBook / Mac Studio）上用同一套接口；性能仍落后于团队主要投入的 NVIDIA / AMD 等数据中心加速器。

### Q3：Claude Code 连自建 endpoint 必须经 LiteLLM proxy 吗？

**Ben：不必。** vLLM 已说 Anthropic Messages API；Gemma 4 支持期间还修了影响 Claude Code 长程任务的最后一类问题。把 Claude Code **直接指向**较新的开源权重模型 + 较新的 vLLM 即可。若中间还有 LiteLLM 等层，要小心它们改写请求/响应。出问题请开 issue，他们会复现修复。Ben 表示可在聊天贴自己的启动命令。

### Q4：OpenCode 是什么？只能用它吗？

**Ben**：OpenCode 只是众多开源 coding harness 之一；也可用 PyCodingAgent、Codex CLI、Gemini CLI、其它「full side coding」工具。选它是因为有人问「Gemma 4 能不能跑」，他手头已经验过。

### 收束

Michael 感谢 Rob / Ben 与社区、模型实验室；欢迎提 issue / PR、反馈 Office Hours 选题、加 Developer Slack；Red Hat AI inference 工程组招人。约 **1:03:21** 结束，两周后再见。

![Get involved](slides/37_get_involved.webp)

![Thank you](slides/38_thank_you.webp)

---

## 28. 工程经验

1. **Tool calling 是三件套问题，不是「换个更强模型」就结束**：LLM + **唯一正确的** chat-template + 匹配的 tool-call-parser；错配会**静默**失败。  
2. **先看 telltale sign**：`content` 里出现 tool 文本、`tool_calls` 空、`finish_reason == "stop"` → 先查配置，再怀疑模型能力或提 issue。  
3. **同家族不等于可复用**：Llama 3.2 pythonic 模板配 3.3 是投影片点名的陷阱；版本号要当新产品。  
4. **以 model card + recipes.vllm.ai 为源真相**：厂商若提供专用 parser（如 xLAM），不要用「通用配方」覆盖。  
5. **评测要分层**：BFCL（模型结构化调用）≠ SWE-bench / τ-bench（agent 任务）≠ ClawBench（全栈 harness）；单一榜不够。  
6. **Structured outputs / structural tags 是下一层护栏**：在超长上下文里防止 special token / tool schema 漂移；与「用户要 JSON」不是同一粒度。  
7. **API 与 harness 对等是产品目标**：同一模型应在 Chat Completions / Anthropic Messages / Responses 以及 Claude Code / OpenCode 等 harness 上可预期；中间代理可能毁掉结果。  
8. **Recipes 的 HF URL 替换**是降低 Day-0 摩擦的实操技巧；同时有 JSON 给 agent 消费。  
9. **读性能图先读轴标签**：Acceptance Rate、goodput 达标比例、Pareto 上的吞吐，都不是「加速比」；本场 DeepSeek / MiniMax 图尤其容易误读。  
10. **单节点也可以 P/D**：不要默认 disagg 只属于多机集群；看 goodput 与 SLO，而不是只看 raw tok/s。

---

## 29. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播 / ASR | 处理 |
| --- | --- | --- | --- |
| 场次时长 | ffprobe **3801.41 s** ≈ **1:03:21** | — | 以 ffprobe 为准 |
| GitHub stars | 投影片 **78K+** | 「over 78,000」 | 一致 |
| Slack | 投影片 **13K+** | — | 以屏幕为准 |
| 贡献者 | 投影片 **>2500** / **>50** 公司 | — | 以屏幕为准 |
| v0.20 规模 | **752** commits / **320** contributors / **123** new | 一致 | OK |
| MiniMax 提升 | 屏幕 **up to 2.5×** throughput（1K/1K Pareto） | 「2.5.x improvement」 | 以屏幕 **2.5×** 为准 |
| DeepSeek V4 KV | 口播相对 3.2「almost **nine times** smaller」 | — | 标口播；细节以博文/屏幕为准 |
| DeepSeek Week1 | 屏幕 **60%** throughput on GB200（MegaMoE / DEP） | 「up to 60%」 | 一致；这是吞吐提升百分比 |
| B300 vs H200 | 口播约 **8×** | ASR 含糊 | 以屏幕 Pareto 曲线为准 |
| TurboQuant | **4×** capacity；k8v4 **2.6×** @ 79–100% thr；3bit_nc **4.9×** | 概略 | 以屏幕为准 |
| FA4 MLA | 重新默认 MLA prefill | 「FlashTension 4」 | 专名 **FA4** |
| DSA TopK | ~**17%** E2E；microbench **2.94×** | — | 以屏幕为准 |
| Eagle cudagraph | CPU dispatch ~**70%** ↓；MiniMax-M2.5 **23%** tok/s @ c=1 | — | 以屏幕为准 |
| Synthetic Acceptance Rate | 指标名含 **Acceptance Rate** | — | **不是加速比** |
| SWE-bench Verified | **296** issues | ASR「Swedish」 | 以屏幕 **296** 为准 |
| Recipes 热门模型数 | 屏幕 **all 7** popular tool calling models | — | 以屏幕为准；具体名单以站点为准 |
| Demo 模型 | Gemma 4 **31B**；上下文口播 **256K** | 「Jimin 431B」等 ASR 错 | 以口播语境 + 屏幕/常识校正为 **Gemma 4 31B** |
| Demo 硬件 | **H100**（SSH 到机房） | — | 笔记本只跑 harness |
| 字幕来源 | faster-whisper **small.en** | yt-dlp/TubeAlfred 失败 | 已注明 |
| 首轮 VAD 漏转写 | 约 **00:17–00:31**、**01:23–01:53**、**02:35–05:12** 音频里有口播 | 首轮开了 VAD，三段被当成静音 | 已关闭 VAD 重转写并补进正文 |
| 模型架构数量 | 屏幕 **Broad Model Support（>100 arches）** | 口播先说 100+，随即改口 **200+** | 正文以屏幕 **>100** 为准；口播 200+ 单独记下 |
| 基准测试项目名 | 屏幕生态格 **GuideLLM** | 口播近音 “DIALM” | 专名按屏幕 **GuideLLM** |
| 专名 ASR | vLLM/DeepSeek/Hy3/MiMo/MORI/ROCm/DFlash/EAGLE/Nemotron/Qwen/Claude/OpenCode/BFCL… | 大量近音错误 | 全文已按屏幕校正 |

---

## 30. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=N4qRxarKYFE |
| 官方投影片 | https://docs.google.com/presentation/d/1mHT-F7KJZEmVcNMAHyd3tDEAZtXwlHoEB11Iei3kyJU/ |
| Recipes | https://recipes.vllm.ai · https://github.com/vllm-project/recipes |
| MORI-IO / 单节点 P/D | https://vllm.ai/blog/moriio-kv-connector |
| MiniMax + Blackwell Ultra（NVIDIA） | 投影片 `developer.nvidia.com/blog/minimax-m2-7-...`（完整 slug 以屏幕为准） |
| Gemma 4 on Jetson | https://jetson-ai-lab.com/tutorials/gemma4-on-jetson |
| FP8 KV-cache | https://vllm.ai/blog/fp8-kvcache |
| Speculators v0.5 | https://github.com/vllm-project/speculators/releases/tag/v0.5.0 |
| DeepSeek V4 | https://vllm.ai/blog/deepseek-v4 |
| BFCL | https://gorilla.cs.berkeley.edu/leaderboard.html |
| SWE-bench | https://princeton-nlp.github.io/SWE-bench |
| τ-bench | https://github.com/sierra-research/tau-bench |
| ClawBench | https://github.com/openclaw/clawbench |
| Office Hours 报名 | https://red.ht/office-hours |
| 活动 / 录像 | https://vllm.ai/events · https://vllm.ai/office-hours |
| Slack | https://slack.vllm.ai |

---

## 31. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:20 | 开场；Michael 自我介绍；生态速览（约 02:35–05:12 的口播已补回） |
| 00:05–00:20 | Recipes、MORI-IO、MiniMax、Jetson、FP8 KV、Speculators、Day-0 模型、DeepSeek V4 |
| 00:20–00:29 | vLLM **v0.20** 发布要点 |
| 00:29–00:39 | Rob：Tool Calling 是什么 / 为何重要 / 三件套 / 模型与模板 |
| 00:39–00:48 | Ben：评测、失败模式、路线图、交错 prompt、parsers / structured outputs / API / 可用性 |
| 00:48–00:52 | Live demo：Claude Code + OpenCode × Gemma 4 on vLLM |
| 00:52–01:03 | Q&A 与社区收束 |

---

*整理说明：投影片文字以官方 PDF/Google Slides 为准；口播细节来自 faster-whisper small.en，并已按屏幕校正专名与数字。*
