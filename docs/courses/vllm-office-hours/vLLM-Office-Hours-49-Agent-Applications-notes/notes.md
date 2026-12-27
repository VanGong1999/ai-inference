# vLLM Office Hours #49｜Latest Trends in AI Agent Applications and vLLM（2026-05-18）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 主持的开场与 **vLLM** 生态速览、近两周 **v0.20 / v0.20.1 / v0.20.2** 更新与下场预告，以及 **AMD** 嘉宾 **Mahdi Ghodsi / Eda Zhou / Andy Luo** 专题：**AMD × vLLM** 一等公民伙伴关系（CI、上游 PR、wheels / Docker）、**Day-0** 模型支持、**AITER** 内核库、面向 agentic 的 vLLM 特性、**Mooncake** 共享 KV、**Semantic Router**、OpenAI 兼容下的 agent 框架与 **OpenClaw** 工作坊，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与讲解画面截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #49] Latest Trends in AI Agent Applications and vLLM - May 18, 2026** |
| 视频 | https://www.youtube.com/watch?v=tdoZ5-xq2GE |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 12** 集；用户 1–51 范围中的 **第 12** 集） |
| 时长 | **约 47:37**（本地 `ffprobe` **2856.72 s**；源片 **1920×1080**） |
| 上传日期 | **2026-05-20**（YouTube `upload_date` **20260520**；标题场次日期 **May 18, 2026**；官方 deck 封面写 **May 14, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Red Hat AI）——本场 **Michael Goin 缺席**（第 49 场中第一次；人在 **Red Hat Summit / Atlanta**） |
| 专题嘉宾 | **Mahdi Ghodsi**（AI Solutions Architect, AMD）· **Andy Luo**（Director of AI, AMD；后半段入场）· **Eda Zhou**（Sr. Member of Technical Staff, AMD；旁听答疑） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1KPVOxZuwYOYlqkfyDZ9r8BvUUDpsjyXELRIVy5ajer8)（导出 PDF **22** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |
| Mooncake 博文 | https://vllm.ai/blog/mooncake-store |
| AITER | https://github.com/ROCm/aiter |
| ROCm wheels 示例 | `https://wheels.vllm.ai/rocm/0.20.2/rocm721` |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introduction |
| 07:56 | Latest trends in AI agent applications |
| 27:25 | Community discussion and Q&A |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en`，已转 `srt`；约 **222 KB**）。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VL / VL M / VM、**Mahdi**→Madhi / Madi / Matthew、**Eda**→Ida / Neda、**Saša**→Sasha、**AITER**→Aether、**DeepSeek V4**→Deep Seek before、**gpt-oss**→GPT SS、**OpenClaw**→Open Crawl / Open Claw、**Mooncake**→偶有截断、**llm-d**→LLMD、**MI300X**→MS 300 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Office Hours 主 deck + AMD 专题页取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。部分讲解页另附源视频 **1920×1080** 全幅帧（右侧常含讲者摄像头小窗），用于核对 Mooncake 数字、Semantic Router 架构与 OpenClaw 提供商列表。Q&A 不以结尾「Thank you / Keep building」收尾页凑数；收尾页只放在收束小节。

**范围**：仅本集 Office Hours **#49**。不含后续 **May 28**「vLLM on Intel CPUs」正文。

---

## 目录

1. [开场：第 49 场、Summit 与嘉宾](#1-开场第-49-场summit-与嘉宾)
2. [vLLM 是什么：生态速览](#2-vllm-是什么生态速览)
3. [近两周：v0.20 系列与下场预告](#3-近两周v020-系列与下场预告)
4. [专题交接与议程](#4-专题交接与议程)
5. [AMD × vLLM：一等公民伙伴与 CI](#5-amd--vllm一等公民伙伴与-ci)
6. [ROCm PR 动量、Wheels 与 Docker](#6-rocm-pr-动量wheels-与-docker)
7. [Day-0 模型支持](#7-day-0-模型支持)
8. [AITER：ROCm 上的默认内核后端](#8-aiterrocm-上的默认内核后端)
9. [面向 Agentic 的 vLLM 特性](#9-面向-agentic-的-vllm-特性)
10. [vLLM × Mooncake：共享 KV 池](#10-vllm--mooncake共享-kv-池)
11. [AMD × vLLM Semantic Router](#11-amd--vllm-semantic-router)
12. [Agent 框架兼容与 OpenClaw 工作坊](#12-agent-框架兼容与-openclaw-工作坊)
13. [AMD Developer Program 与专题收束](#13-amd-developer-program-与专题收束)
14. [Q&A 全记录](#14-qa-全记录)
15. [社区收尾与下场预告](#15-社区收尾与下场预告)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：第 49 场、Summit 与嘉宾

![Office Hours 49 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎来到第 **49** 场 Office Hours——他自己都期待下一场能叫「第 50」。一年半多做了 49 场，感谢老面孔回来，也欢迎新人。

自我介绍：Red Hat **Red Hat AI** 团队之一、本场主持之一。另一位常驻主持 **Michael Goin** 本场**不在**——这是 **49** 场里 Michael **第一次**缺席。原因说得过去：本周 **Red Hat Summit**（客户大会）在 **Atlanta**，口播约 **7,000–8,000** 人到场。

Summit 对比：去年还要向很多人解释「**vLLM 是什么**」；今年已经能碰到大量**进阶用户**。一个数据点：仅在 **Turkey（土耳其）**，就有约 **17** 家 Red Hat 客户在生产用 vLLM。并预告 **Istanbul** 的 **vLLM Meetup**，日期口播为 **June 17**，报名页「几天内上线」；那 17 家里不少人会到场讲生产故事。

本场没有「大版本」可讲（大版本在两周前 **v0.20**），因此 Michael 缺席也无妨。专题嘉宾来自 **AMD**：**Mahdi、Eda、Andy**——AMD 是 vLLM 重要贡献方，也长期支持 Office Hours / Meetup。主题：**Latest Trends in AI Agent Applications and vLLM**。

![今日专题与 AMD 嘉宾](slides/04_special_topic_speakers.webp)

投影片上三位：

| 姓名 | 职位 |
| --- | --- |
| **Mahdi Ghodsi** | AI Solutions Architect, AMD |
| **Andy Luo** | Director of AI, AMD |
| **Eda Zhou** | Sr. Member of Technical Staff, AMD |

---

## 2. vLLM 是什么：生态速览

![What is vLLM 生态总览](slides/02_what_is_vllm.webp)

若你是 Office Hours 新人：vLLM 已成为最流行的开源 LLM **推理引擎**之一。投影片量级（**以屏幕为准**）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **78K+** |
| PRs / 月 | **2000+** |
| Slack `slack.vllm.ai` | **13K+** |
| 贡献者 | **>2500**，来自 **>50** 家主要公司 |

口播补充：

- Stars「将近 **80K**」；每月 **2,000+** PR。
- 部署规模口播说「每分钟超过 **50 万** GPU 在跑 vLLM」——投影片写的是更笼统的 **Millions of GPU hours … 24/7**；**以屏幕概括 + 口播量级并存，精确口径以官方指标为准**。
- 投影片写 **>50** 家主要公司；Saša 说他每周一拉指标，**活跃**贡献大约 **70** 家量级（AMD、Red Hat AI、Hugging Face、模型厂商、Nvidia、Meta 等）。

两行入门（投影片）：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

能力要点（屏幕）：

- **Broad Model Support（>100 arches）**：Llama、DeepSeek、Qwen、GPT-OSS、Gemma、Mistral、Phi、Granite、Cohere 等。
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；**Disagg Prefill/Decode**、**Disagg Encoder**。
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal、MACA、RBLN、Spyre、MLU、Kunlun 等。
- **Diverse Project Ecosystem**：投影片点名 **llm-d**、**vLLM-Omni**、**GuideLLM**、**vLLM Semantic Router**、**LLM Compressor**、**Speculators**、**Production Stack** 等。

Saša 口播强调「**any model on top of any hardware**」：Nvidia / AMD GPU、Intel GPU、Google TPU……并推荐：

- **LLM Compressor**：大模型量化后显存大约减半、平均吞吐约 **2×**，且「几乎不牺牲质量」；Red Hat AI 在 Hugging Face 有量化模型仓，口播约 **600** 个模型，恢复基线准确率约 **99%+**（ASR「9% or more」应为 **99%** 一类表述——**以屏幕/仓库说明为准**）。生产 dense 模型可直接把 HF stub 换成量化版试一把。
- **Speculators**：做投机解码 draft 模型；Red Hat HF 仓已有一批（口播提到 Eagle3 / DFlash 一类）现成模型；自有数据/专用模型也可用该库自训。

鼓励加入 **slack.vllm.ai**（含 Office Hours 频道）。

---

## 3. 近两周：v0.20 系列与下场预告

![近两周更新与下场](slides/03_whats_new_v020.webp)

本场没有新的「大版本发布讲解」——两周前 Michael 已讲过 **v0.20**。投影片列出：

**vLLM Project Update**

- **vLLM v0.20 Release**（链到 YouTube、X）
- **vLLM v0.20.1**：聚焦 **DeepSeek V4** 稳定与性能，以及若干重要 bugfix
- **vLLM v0.20.2**：小补丁——修复 **DeepSeek V4**、**gpt-oss**、**Qwen3-VL**

**Upcoming**

| 日期（投影片） | 场次 |
| --- | --- |
| **May 14** | Latest Trends in AI Agent Applications and vLLM（本场 deck 标注日；YouTube 标题为 **May 18**） |
| **May 28** | **vLLM on Intel CPUs**：Benchmarks and how to get started |

Saša：Intel CPU 场次刚在 Summit 做过，反响很好——仍有大量人想在 CPU 上跑 vLLM，而且已经能跑得相当有性能；两周后细讲。本场录制会上传；往期录像与投影片都会挂在 YouTube 描述。报名与往期入口在投影片底部。

另：两周后 Michael 回来会再挖更深的「what's new」。本场主菜交给 AMD。

---

## 4. 专题交接与议程

约 **07:56** Saša 把舞台交给 Mahdi / Eda；Andy 稍晚会加入（Mahdi 说约 **11:30 PST**，大约十五分钟后）。

![AMD 专题标题](slides/05_amd_title.webp)

Mahdi：感谢 Red Hat / vLLM 长期合作。Eda 自我介绍：AMD **software development engineer**，本场主要在聊天里协助 Q&A。Mahdi / Eda / Andy 同属 AMD AI 侧、与伙伴（含 vLLM）合作，目标是让 AMD 硬件上的 AI 负载 **Day-0** 可用，并持续 scoping 相关软件项目。

Mahdi 强调：vLLM 支持 **OpenAI-compatible endpoint**，因此几乎所有新 agent 框架「开箱就能接」；但背后要大量工程，才能把打到 vLLM 的请求**真正高效地**服务好。本场会快速扫最近几个月进展、列一些他们在跟的应用，再进 Q&A。Andy 带的团队与 vLLM 合作很深，后半段可补充细节。

中间有个小插曲：观众提醒「是不是忘了共享屏幕」——Mahdi 笑说刚做口播 intro，随后切到投影片。

![议程](slides/06_agenda.webp)

议程（屏幕）：

1. **AMD + vLLM partnership**：CI、upstream PRs、momentum  
2. **Frontier models**：Gemma 4、Qwen 3.6、DeepSeek V4、Kimi K2.6、MiniMax M2.7  
3. **AITER**：AMD 面向 ROCm 的优化内核库  
4. **AMD × vLLM Semantic Router**  
5. **vLLM features for agentic workloads**  
6. **vLLM × Mooncake**  
7. **Agentic frameworks**——一个 endpoint，全部兼容  
8. **Q&A**

---

## 5. AMD × vLLM：一等公民伙伴与 CI

![强化 vLLM 软件能力的三块](slides/07_strengthening_vllm_capabilities.webp)

Mahdi：AMD 于 **January** 左右以 **first-class partner** 身份更深加入 vLLM 生态。实践上分三块（屏幕「Strengthening vLLM software capabilities」）：

1. **Prebuilt, optimized vLLM Docker images / Dockerfile**  
   - Stable：`rocm/vllm:latest`  
   - Nightly：`rocm/vllm-dev:nightly`  
   - Dockerfile：`vllm/docker/Dockerfile.rocm`（口播/OCR 偶有拼写噪声，**以仓库路径为准**）
2. **Optimized kernel and algorithm libraries**  
   - **ROCm AITER**、**MORI**、**QUARK** 等  
   - **ROCm Composable Kernel（CK）**、hipBLASLt、rocBLAS…
3. **vLLM CI and feature support**  
   - 宽覆盖的 AMD CI  
   - 技术支持与快速跟进

关键变化：**工作已 upstream 进 vLLM main**——不必再盯一个脆弱 fork；官方 stable / nightly 镜像直接可用；PR 会在 AMD 硬件上被 CI 抓住问题。

![CI From Red to Green](slides/08_ci_red_to_green.webp)

**vLLM on AMD CI: From Red to Green**（屏幕数字）：

| 阶段 | 测试组通过率 |
| --- | --- |
| Baseline · mid-November **2025** | **37%** |
| Current · mid-January **2026** | **93%** |
| Target · in reach | **100%** |

底部三条：

- **+56 pts** absolute gain  
- **~2 months** 从 37% → 93%  
- **daily** regression maintenance 保绿

Mahdi：93% 是成为 first-class partner 生态的重要里程碑；目标 **100%**，并覆盖 AMD 更广的硬件矩阵。

---

## 6. ROCm PR 动量、Wheels 与 Docker

![Merged AMD ROCm PRs by Month](slides/09_rocm_pr_momentum.webp)

图表标题：**Merged vLLM AMD ROCm PRs by Month**。过滤条件（屏幕）：

`repo:vllm-project/vllm is:pr is:merged label:rocm`  
Range：**2025-03-01 → 2026-03-31**  
**Total merged PRs: 928**

口播说「合计大约 **1,000**」「上月（**March 2026**）差不多 **200**」——图表峰值 **Mar 2026 ≈ 181**，总计 **928**；**以屏幕为准**。从 2025 年中到 2026 年初明显抬升（11 月起跳），AMD 在持续加资源。

![官方 Wheels 安装](slides/10_wheels_install.webp)

过去很多人 `pip install vllm` 会装到非 AMD 兼容轮子。现在官方 wheels 索引可直接装（屏幕示例）：

```bash
uv pip install vllm --extra-index-url \
  https://wheels.vllm.ai/rocm/0.20.2/rocm721
```

口播：去 **vllm.ai** 选 ROCm，会指向最新测过的 wheel；大幅减少「从源码硬编」的痛苦。

![Docker 部署示例](slides/11_docker_deploy.webp)

生产向容器示例（屏幕；命令以屏幕为准）：

```bash
docker run --rm --group-add=video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --env "HF_TOKEN=$HF_TOKEN" \
  -p 8000:8000 \
  --ipc=host \
  vllm/vllm-openai-rocm:v0.20.2 \
  --model Qwen/Qwen3-0.6B
```

要点（屏幕旁注）：

- **Official Images**：进入标准 release pipeline  
- **Faster Builds**：ROCm wheel pipeline 用 **sccache**  
- **Standard Entrypoint**：支持 `vllm serve`  
- Pull：`docker pull vllm/vllm-openai-rocm:v0.20.2`

---

## 7. Day-0 模型支持

![Day 0 Model Support on AMD MI300X](slides/12_day0_models.webp)

AMD 与主要模型方幕后协作，跟踪早期发布，争取 **Day-0** 可用。本场点名近一月左右、对 **agentic** 特别相关的几档（屏幕，**MI300X**）：

| 模型 | 厂商 | 屏幕要点 |
| --- | --- | --- |
| **Gemma 4** | Google | **27B & 12B**；Apache 2.0；多模态、强 tool use |
| **Qwen 3.6** | Alibaba | MoE · thinking mode；Top-7 Code Arena；**256K** ctx |
| **DeepSeek V4** | DeepSeek | **671B** MoE · open weights；SWE-bench **80%+** |
| **Kimi K2.6** | Moonshot AI | **1T** MoE · **32B** active；**256K** ctx · native tool calling |
| **MiniMax M2.7** | MiniMax | **456B** · **4M** token context；Voice + text multimodal |

Mahdi：只要开源，就会尽量 Day-0；并同步准备博客/指南。

---

## 8. AITER：ROCm 上的默认内核后端

![AITER 介绍与性能](slides/13_aiter.webp)

**AITER: AI Tensor Engine for ROCm**  
仓库：https://github.com/ROCm/aiter ——投影片写明是 **Default kernel backend for vLLM on AMD**。

一键开启（屏幕）：

```bash
export VLLM_ROCM_USE_AITER=1  # enables all AITER optimizations in vLLM
```

三列内容：

**What it is**

- ROCm 推理/训练的集中优化内核库  
- Backends：**Triton**、**Composable Kernel（CK）**、手写 **ASM**、**HIP**  
- 已接入 **vLLM** 与 **SGLang**——一个环境变量启用  

**Key kernels**

- **MHA / MLA**（DeepSeek、Kimi）  
- **Fused MoE**（Qwen3、DeepSeek V4、Kimi K2.6）  
- **Block-scale GEMM**、FP8/INT4、RMSNorm  

**Performance on MI300X**（屏幕）

| 项 | 数字 |
| --- | --- |
| MLA decode | **1.2–1.6×** faster **TPOT** vs Triton baseline |
| Fused MoE | up to **3×** |
| GEMM（block-scale） | **2×** |
| Qwen3-235B | **+16.8%** request throughput on MI300X |

口播：打开 AITER 后，库会按模型自动选最高效内核；在 Instinct 上尤其建议默认打开。

---

## 9. 面向 Agentic 的 vLLM 特性

![vLLM Features for Agentic Workloads](slides/14_agentic_features.webp)

Mahdi：Agent 多轮里大量 token（系统提示、历史）反复出现；需要服务端真正吃掉这些重复。六块特性（屏幕）：

### Prefix Caching

- `--enable-prefix-caching`  
- 对重复 prefix（系统提示、对话历史）复用已算好的 **KV**  
- 多轮 **TTFT** 显著下降——**客户端零改代码**

### Speculative Decoding / EAGLE

- Draft 模型或 **EAGLE** head 提案，目标模型一次验证  
- 推理/代码输出约 **1.5–3×** decode 加速  
- 已在 **MI300X** 的 AMD CI 验证  

口播补充：agent 里大量 tool call 文本模式相似，draft+verify 比逐 token 生成更划算；Eagle / 相关方法已进入 vLLM 默认能力面。

### Tool Calling

- OpenAI 兼容 `tools=` API——同一套客户端代码换模型  
- **Parallel tool calls** 可在单次 forward 批处理  
- 支持 streaming  

### Guided / Constrained Decoding

- JSON schema → 保证合法输出，减少「漏括号」重试  
- 支持 regex、EBNF、Pydantic  
- 示例：`response_format={"type":"json_schema",...}`  
- 口播：大模型问题变少，**小模型**仍很有价值  

### Continuous Batching

- 请求之间少闲置 GPU  
- 自然吃得住 agent 突发流量  

### Long Context

- **Paged Attention** 支撑 **128K+**  
- 对 Qwen / Kimi / MiniMax 等 **256K–4M** 上下文有一等支持  

---

## 10. vLLM × Mooncake：共享 KV 池

![Mooncake 架构官方投影片](slides/15_mooncake.webp)

![讲解中的 Mooncake 画面含指标](slides/15b_mooncake_live.webp)

博文：https://vllm.ai/blog/mooncake-store

副标题：**Serving agentic workloads at scale with a shared KV pool**。

架构直觉：多个 **vLLM Instance A/B/C** 经 **RDMA** 连到中央 **Mooncake Distributed KV Cache Pool**，池内按来源着色的块表示跨实例可共享的 KV。

Mahdi：分析本身不一定跑在 AMD 上，但既然 ROCm 已 upstream，应能期望 AMD 路径可用。核心收益——命中的 prefix **prefill 近似免费**，真正付费的是新增 delta；当会话**打到不同 vLLM 实例**时，Mooncake 让分布式共享成为可能。

讲解画面上的对照指标（**以屏幕为准**）：

| 指标 | Mooncake offloading | No offloading | 倍数 |
| --- | --- | --- | --- |
| **TOK/S PER GPU** | **7,669** | **2,012** | **3.8×** |
| **TTFT P50** | **1.80 s** | **82.93 s** | **46×** |
| **E2E LATENCY P50** | **10.8 s** | **93.3 s** | **8.6×** |

页脚文案：消除多轮 agent traces 上的冗余 prefix 重算；**scales near-linearly to 60 GPUs**。

---

## 11. AMD × vLLM Semantic Router

![Semantic Router 投影片](slides/16_semantic_router.webp)

![讲解中的 Semantic Router 架构](slides/16b_semantic_router_live.webp)

标头：**v0.2 Athena · March 2026 · AMD co-leads this project**。

核心论点：不是每个请求都该打最大模型。没有语义路由时，流量只会砸向你部署的那一档；有了 **Semantic Router**，它坐在模型舰队前面，抽取信号（语义相似度、业务元数据、延迟/成本、风险/合规等），再决定走哪条路径——目标是**省 token、把简单活卸载到小模型**。

讲解画面上的两段架构：

1. **vLLM-based SLM / LLM Inference（Integrated Cluster）**  
   信号 → **VSR Decision Fabric** → Router SLMs / LLMs & Specialized Models → 都跑在 **vLLM Engine + AMD GPUs**。
2. **Lightweight Routing via ONNX Binding（“Front Door”）**  
   Router SLM 导出 **ONNX** → ONNX Runtime / 自定义绑定 → 复杂生成再回后端 LLM；定位为超高频、延迟敏感的前门。

联合野心（屏幕要点）：

- 定义 AMD 上智能、GPU 加速路由的**参考架构**（vLLM 推理路径 + ONNX 轻量路由 + 多模型协同与安全）  
- 把路由当成**可信基础设施**（GPU CI/CD、端到端评估、幻觉/风险策略、在线学习）  
- 提供长期存在的 **AMD GPU-backed MoM（Mixture-of-Models）playground**  

Mahdi 点名同事（口播 **Haiqian**，以博客署名/屏幕为准）与 vLLM 团队共写博客；并提到有可在 AMD 上玩的 playground。文案链到 *AMD x vLLM Semantic Router: Building the System Intelligence Together | vLLM Blog*。

---

## 12. Agent 框架兼容与 OpenClaw 工作坊

![Agentic Frameworks 一览](slides/17_agentic_frameworks.webp)

口号：**OpenAI-compatible API: point `base_url` at vLLM, set `api_key`, done.**

```text
vllm serve <model> --port 8000  →  http://host:8000/v1
```

屏幕列举的框架（各加一行 base URL 即可）：

| 框架 | 备注（屏幕） |
| --- | --- |
| **OpenClaw**（AMD） | AMD 的 agentic reference stack；`rocm.blogs.amd.com` |
| **Hermes Agent**（NousResearch） | Tool-calling 微调模型；原生 OpenAI function calling |
| **CrewAI** | `OPENAI_BASE_URL` + `API_KEY=EMPTY`；多 agent 角色 |
| **smolagents**（HuggingFace） | `OpenAIServerModel` → vLLM；轻量 RAG + tool-use |
| **LangGraph / LangChain** | `ChatOpenAI(base_url=vllm_url)` |
| **AutoGen / AG2**（Microsoft） | `OpenAIChatCompletionClient`；嵌套 agent |

![OpenClaw 工作坊与提供商列表](slides/18_openclaw_workshop.webp)

![现场画面：提供商列表含 vLLM](slides/18b_openclaw_providers_live.webp)

**OpenClaw Workshop at DeepLearning.ai Conference using vLLM**。

Mahdi / Eda 上月在 **deeplearning.ai** 相关会议上办工作坊，口播约 **700** 人参加；后端用 vLLM，在**单张 MI300** 上跑 **Qwen3.5-122B**（口播 ASR「Quincy 3.5 120 20B」——**以屏幕/常见型号 Qwen3.5-122B 理解，确认以当事人后续材料为准**），让学员用 **OpenClaw + 开源 + vLLM** 上手，而不必一切都打付费闭源 API。

现场截图的 Model/auth provider 列表里，**vLLM** 已是一等可选项（与 Anthropic、OpenAI、Ollama、SGLang、OpenRouter 等并列）。后续还有 AMD Advance in AI 等工作坊（口播提到约 **July**、旧金山），以及 **AI Academy** 等在线课。

---

## 13. AMD Developer Program 与专题收束

![AMD Developer Program 权益](slides/19_amd_dev_program.webp)

扫码加入免费 **AMD Developer Program**（屏幕列举）：

- **$100** AMD Developer Cloud credits  
- **1 month** free **DeepLearning.AI Pro** Membership  
- Monthly AMD hardware sweepstakes  
- Members-only Discord  
- Free **AMD AI Academy** classes  
- Early invite to AMD developer events  
- 口播补充：与 **Fireworks** 合作，约 **$50** Fireworks API credit（Fireworks 部分负载跑在 AMD GPU 上）  

Mahdi：正好约半小时讲完，进入 Q&A；答不上的会转给合适的人。

![AMD Q&A 页](slides/20_qa_amd.webp)

Q&A 页提示链接：`rocm.blogs.amd.com` · `github.com/vllm-project` · `blog.lmcache.ai`。

---

## 14. Q&A 全记录

以下按讨论顺序整理。专名已按屏幕/常识校正；原始 ASR 噪声见勘误表。

### Q1：投机解码与 agentic 应用——有没有例子？（Jay）

**背景（Saša）**：聊天里投机解码问题很多。**Dan** 提醒：Office Hours **#40** 做过投机解码入门（约九场前），聊天里已贴投影片与录像。另：**June 11** 左右会请投机团队再开更深一场。

**A（Mahdi）**：概念上，agent 会话里增量 token、尤其同一 tool 循环调用时，投机用 draft 预测 + 一次验证，减少「真正由大模型逐步生成」的成本。Eagle / 相关新方法已进入 vLLM 生态；更细的实操可等 Andy 团队补充。

**A（Andy，稍后入场）**：例如对 **DeepSeek / Kimi / MiniMax** 一类模型支持 **MTP**、**Eagle3** 等，能显著抬 **decode throughput**；在 AMD GPU + 上游 ROCm Docker 上已看到效果。低并发场景（口播约 concurrency **4→32**）有时能拿到 **>100%** 的吞吐提升（即不止一倍）。

另：聊天里有人反馈 Mahdi 的 **QR code** 扫不动——Mahdi 承认酷归酷，兼容性有问题；权益仍可通过 Developer Program 页面领取。

### Q2：Tool calling 模式会不会带来有趣的调度机会？（Karthik）——工具在 CPU 上跑

**A（Andy）**：他们在做 agentic 工作流里 **CPU vs GPU** 时间占比实验。对所跑负载：tokenizer、SSE/JSON parsing、以及 tool 本身**往往不是瓶颈**。但把 batch / concurrency 拉高后，CPU 时间会明显上升——例如 **MiniMax** 在 **MI300** 上 concurrency **1** 时 CPU 时间 **<1%**；concurrency **32** 时可到约 **15%**。更多数据见 Andy 的 **LinkedIn** 帖（Mahdi 把链接丢进聊天）。

### Q3：你们多 agent 用 MCP 吗？

**A（Andy）**：会。他个人用 **OpenClaw**、**Hermes**；有时用 **MCP** 接 Google **NotebookLM**（ASR：notebook Aaron）——拉文档、做信息图 / PPT 等。

### Q4：除了 Google Search / Google ADK，还有哪些搜索选项？

**A（Mahdi）**：若指搜索工具：OpenClaw 一类栈常推荐 **Brave Search**；他个人也用过 **Exa**（ASR：Xsearch / Exa）。多数付费；要免费可看 **DuckDuckGo** 一类免费 API（ASR：Dr. Go）。若指 **Google ADK** 本身：那是 Google 的 agent 框架，默认可绑 Google Search，但可用 MCP 等方式换搜索后端。

### Q5：LM Cache 有独立 connector——vLLM 会不会暴露足够的 scheduler / block metadata，好做 AMD KV offload？

**A（Andy）**：他们在和 **LMCache** 合作；LMCache 最近也有 agentic 负载相关博文。在 **MI300X** 一类卡上：低并发、KV 还能塞进 GPU 时，offload **帮助不大**；concurrency 大约 **>32** 后，CPU offload 收益明显——口播约 **3× TTFT 下降**、吞吐大约 **+50%**（搭配相应 backend）。聊天里补了 Andy 的帖子链接。

### Q6：Suffix decoding 在 agentic、尤其 JSON / 结构化输出上怎么看？

**A（Mahdi / Andy）**：当场不是专家领域。  
**A（Saša）**：记下提问者，会去问 Michael，并在 **vLLM Slack** 里私信答复——趁机催大家加 Slack。

### Q7：有没有面向 Fedora 或其他发行版的 ROCm / 优化 vLLM 仓库？（Dan）

**澄清**：是否 ROCm 支持 Ubuntu 以外的发行版。  
**A（Andy）**：自己主要在 **Ubuntu** 服务器上；认为应可工作，但未在 Fedora 等上系统测过。  
**A（Mahdi）**：聊天贴了 **ROCm Linux 要求与支持 GPU** 文档——那是权威来源；前线演示团队未必覆盖所有发行版，背后平台团队以该文档为准。

### Q8：AMD 与 llm-d 有没有进展？（Neil）

**A（Saša）**：有过 Meetup 合作，答案是 yes。  
**A（Andy）**：AMD 希望 ROCm 上好好支持 **llm-d**，但还没到「完美」；部分能力（口播提到某些 **expert** 相关）仍缺；也还需要把 **MORI**（口播 Mori IO）等进一步 upstream。欢迎提需求，可线下聊。

### Q9：Niles（AMD）想收集社区在用的 Instinct / Radeon 型号反馈

Saša：欢迎聊天或语音反馈；也可在下次 Office Hours / 频道里做短问卷。当场举手不多，继续开放提问。

### Q10：「host specific agents per MCP endpoint」？

Mahdi 起初当问题解读：MCP 可以本地或远程托管一组工具；也完全可以把**另一个 agent** 暴露成 MCP server / tools。随后 **Amandeep** 澄清：这是**评论**——他已经在用「多 agent + MCP」这种方式。

### Q11：Symmetric memory / torch 集合通信相关？（末尾）

观众问 metric/symmetric memory 是否会对某种场景启用。Andy 确认对方说的是 **torch** 里可与 **all_reduce / all_gather** 融合、走 NVLink 一类链路的能力；自己不是该领域专家，有同事在跟，可会后再补细节。提问者表示有想法、希望合作。

---

## 15. 社区收尾与下场预告

![Get involved](slides/21_get_involved.webp)

Saša：Red Hat（以及想来 AMD）都在招做 vLLM 的人——工程与开发者布道等角色都有；感兴趣可 Slack 他。

下场节奏（口播）：

- **两周后**：**Intel CPUs**  
- **再两周**：**Speculators**（更深投机）  
- 有人现场建议做 **Semantic Router** 更新——Saša **当场约上**，大约 **45 天**后  

![Thank you 收尾页](slides/22_thank_you.webp)

感谢 AMD 团队与所有观众；**两周后再见**。

---

## 16. 工程经验

1. **OpenAI 兼容只是起点**：框架「能接」不等于「能高效服务」；prefix cache、投机、连续批处理、KV 共享才决定 agent 成本。  
2. **上游 > fork**：AMD 把 ROCm 路径推进 vLLM main + 官方 wheels/Docker 后，用户不再需要私有构建剧本。  
3. **CI 绿线是一等公民的门票**：测试组通过率 **37% → 93%（约两个月）** 才敢谈 first-class；还要 **daily** 回归保绿，目标 **100%**。  
4. **看 PR 动量**：`label:rocm` 合并 PR 一年窗口合计 **928**，**2026-03** 单月冲到约 **181**——硬件后端要持续砸工程。  
5. **AITER 默认该开**：`VLLM_ROCM_USE_AITER=1`；MLA / Fused MoE / block-scale GEMM 在 MI300X 上有明确倍数。  
6. **Agent 多轮先开 prefix caching**：系统提示与历史重复是常态，TTFT 收益且零改客户端。  
7. **投机对 tool-loop 特别香**：重复模式多 → draft 命中率高；低～中并发可看到成倍 decode 吞吐。  
8. **结构化输出别靠重试**：小模型尤其需要 guided decoding（JSON schema / regex / EBNF）。  
9. **单机 prefix cache 不够就上 Mooncake**：跨实例共享 KV；本场屏幕对照 TTFT P50 可到数十倍差距，扩展叙事到约 **60** GPU。  
10. **Semantic Router 省的是「不必要的大模型」**：信号驱动把简单/低风险请求卸到 SLM；AMD 与 vLLM 共推 Athena **v0.2**。  
11. **框架选择不是瓶颈**：CrewAI / LangGraph / AutoGen / smolagents / OpenClaw / Hermes——都是改 `base_url`。  
12. **开源 + 单卡也能办工作坊**：单 MI300 跑百 B 级开源 + OpenClaw，降低「一切靠闭源 API」的惯性。  
13. **拉高并发后要盯 CPU**：tool 本身未必慢，但 concurrency 升高后 tokenizer/解析/调度的 CPU 占比可从 **<1%** 涨到约 **15%**。  
14. **KV offload 有工作点**：GPU 显存还装得下时收益有限；高并发再上 LMCache 一类 CPU offload。  
15. **QR 再好看也要能扫**：开发者权益页比酷炫码更重要。

---

## 17. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易错处 |
| --- | --- | --- |
| 专名 vLLM | 投影片 **vLLM** | ASR：VL / VL M / VM / VLM |
| Mahdi Ghodsi | 标题页 **Mahdi** | ASR：Madhi / Madi / Matthew |
| Eda Zhou | 标题页 **Eda** | ASR：Ida / Neda |
| Saša Zelenović | 标题页 | ASR：Sasha |
| Michael Goin | 标题页 | ASR：Goering |
| AITER | 屏幕 **AITER** | ASR：Aether |
| DeepSeek V4 | 屏幕 **DeepSeek V4** | ASR：Deep Seek before |
| gpt-oss | 屏幕 **gpt-oss** | ASR：GPT SS |
| OpenClaw | 屏幕 **OpenClaw** | ASR：Open Crawl / Open Claw |
| Mooncake | 屏幕 **Mooncake** | ASR 偶截断 |
| llm-d | 生态常见写法 | ASR：LLMD |
| MI300X | 屏幕 **MI300X** | ASR：MS 300 / MS Ren |
| NotebookLM | 口播产品名 | ASR：notebook Aaron |
| Exa / Brave / DuckDuckGo | 口播搜索选项 | ASR：Xsearch / Dr. Go |
| 场次日期 | YouTube **May 18, 2026**；deck **May 14, 2026** | 两处并存，**以各自来源标注** |
| 生态 stars | 屏幕 **78K+** | 口播 nearly 80K |
| PRs/月 | 屏幕 **2000+** | — |
| Slack | 屏幕 **13K+** | — |
| 贡献者 / 公司 | 屏幕 **>2500** / **>50** | 口播活跃约 **70** 家 |
| CI | **37% → 93%**；目标 **100%**；**+56 pts**；**~2 months** | — |
| ROCm PR 总计 | 屏幕 **928**（至 2026-03-31） | 口播约 1000 |
| 2026-03 单月 | 图表约 **181** | 口播 almost 200 |
| AITER MLA / MoE / GEMM / Qwen3-235B | **1.2–1.6×** / **3×** / **2×** / **+16.8%** | — |
| 投机加速（投影片） | **1.5–3×** decode | Andy 另述低并发可 **>100%** 提升 |
| Mooncake 吞吐 / TTFT / E2E | **3.8×**（7669 vs 2012）；**46×** TTFT；**8.6×** E2E | — |
| Mooncake 扩展 | **60** GPUs near-linear | — |
| Semantic Router | **v0.2 Athena** · **March 2026** | — |
| Day-0 模型参数 | Gemma 4 **27B/12B**；DeepSeek V4 **671B**；Kimi **1T/32B act**；MiniMax **456B / 4M ctx** | — |
| 工作坊 | 口播 ~**700** 人；单 MI300 + Qwen3.5-**122B** | ASR Quincy…；**型号以屏幕/后续材料确认** |
| Developer credits | **$100** AMD cloud；口播另 **$50** Fireworks | — |
| CPU 占比实验 | conc1 **<1%**；conc32 ~**15%** | — |
| LMCache 收益 | ~**3×** TTFT；~**50%** 吞吐 | 口播；细节见 LinkedIn/博文 |
| 土耳其客户 | 口播 **17** | 屏幕未单列 |
| Istanbul Meetup | 口播 **June 17** | — |
| 投机专场 | 口播约 **June 11** | — |
| Summit 人数 | 口播 **7–8k** | — |

未在屏幕出现、仅口播带过的客户/内部实验细节（具体 LinkedIn 帖数字、未公开 CI 矩阵）保留语境，**以当事人说明与事后链接为准**。

---

## 18. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=tdoZ5-xq2GE |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1KPVOxZuwYOYlqkfyDZ9r8BvUUDpsjyXELRIVy5ajer8 |
| 报名 | https://red.ht/office-hours |
| 往期 / Office Hours 入口 | https://vllm.ai/office-hours |
| Mooncake 博文 | https://vllm.ai/blog/mooncake-store |
| AITER | https://github.com/ROCm/aiter |
| ROCm wheel 示例（0.20.2） | https://wheels.vllm.ai/rocm/0.20.2/rocm721 |
| vLLM 仓库 | https://github.com/vllm-project/vllm |
| Slack | https://slack.vllm.ai |
| AMD ROCm blogs | https://rocm.blogs.amd.com |
| LMCache blog（Q&A 页提示） | https://blog.lmcache.ai |

---

## 附录：本场时间线

| 时间 | 段落 |
| --- | --- |
| 00:00–约 02:20 | 开场、Summit、土耳其 Meetup、介绍 AMD 嘉宾 |
| 约 02:20–06:10 | What is vLLM、生态与周边项目 |
| 约 06:10–07:56 | v0.20 系列、Intel CPU 下场预告 |
| 07:56–约 11:30 | Mahdi/Eda 开场、议程 |
| 约 11:30–15:20 | 伙伴关系、CI 红→绿、ROCm PR 动量 |
| 约 15:20–18:30 | Wheels、Docker、Day-0 模型、AITER |
| 约 18:30–23:00 | Agentic 特性、Mooncake |
| 约 23:00–27:25 | Semantic Router、框架、OpenClaw、Developer Program |
| 27:25–约 45:00 | Q&A（投机、tool/CPU、MCP、搜索、LMCache、llm-d、MCP 评论等） |
| 约 45:00–47:37 | 招聘、下场预告、symmetric memory 追问、收尾 |
