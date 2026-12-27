# vLLM Office Hours #44｜vLLM v0.16.0 Release Update and Open Discussion（2026-02-26）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与全球连线、后续 Office Hours / Meetup 预告、Red Hat AI 开发者 Newsletter、**What is vLLM** 速览、近两周模型与生态更新（**MiniMax M2.5**、**SkyRL × Tinker**、**DeepSeek × GB300**、**Qwen3.5**、**LFM2-24B-A2B**）、**vLLM v0.16.0** 深潜（PyTorch/CUDA 依赖回退、Model Support、Engine Core、Hardware & Quantization、API & Frontend、Large Scale Serving），以及全部开放讨论（**DeepSeek-V3.2 sparse MLA 跟踪 issue**、**Transformers v5**、**0.17.0** 排期）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #44] vLLM v0.16.0 Release Update and Open Discussion - February 26, 2026** |
| 视频 | https://www.youtube.com/watch?v=csNp9wh-_7s |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 17** 集；用户 1–51 范围中的 **第 17** 集） |
| 时长 | **约 37:53**（本地 `ffprobe` **2272.90 s**；源片 **1920×1080**） |
| 上传日期 | **2026-02-27**（YouTube `upload_date` **20260227**；场次日期 **February 26, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager, Red Hat） |
| 项目更新 / 主讲 | **Michael Goin**（Principal Engineer, Red Hat · **vLLM Committer**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/13usFtMOAQTDfAPmn4aMThUcYEP_ZyDMsoOlNlM_Urns)（导出 PDF **16** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| vLLM v0.16.0 | https://github.com/vllm-project/vllm/releases/tag/v0.16.0 |
| GB300 博客 | https://blog.vllm.ai/2026/02/13/gb300-deepseek.html |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introductions |
| 01:28 | Community check-in |
| 02:37 | Upcoming events and roadmap |
| 05:29 | Red Hat AI newsletter |
| 08:45 | Introduction to vLLM |
| 11:53 | Model ecosystem updates |
| 19:22 | vLLM v0.16 release deep dive |
| 30:58 | DeepSeek performance tuning |
| 33:50 | Transformers v5 discussion |
| 37:06 | Closing remarks |

（口播约 **30:58** 起进入开放讨论：聊天提问 sparse 优化 → Michael 共享 GitHub tracking；约 **33:50** Transformers v5；约 **36:05** 预告 **0.17.0**。收尾 Thank you 页只放在收束小节，**不**冒充问答截图。问答中共享的 GitHub 画面另存为完整 16:9 视频帧。）

**字幕说明**：本集优先使用 **`yt-dlp --write-auto-sub`** 英文自动字幕（成功，约 **169 KB** SRT / **1800** cues）。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM/BLM、**Saša**→Sasha、**Goin**→Going、**MiniMax**→Miniax、**Qwen**→Quen、**LoRA**→Laura、**FP8**→FPA、**GB300/B300**、**NIXL**→Nixel、**Mooncake**→Moon Cake、**Voxtral**→Voxal、**BitBLAS**→bitloss、**Marlin 24** 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：课件页来自官方 Google Slides 导出放大为 **1920×1080** 完整 16:9（未左右裁切）。直播为 Google Meet 录制（右侧常有讲者小窗）；**DeepSeek-V3.2 tracking #31473**、**topKperRow PR**、**Transformers v5 #30566** 等 live 共享为视频原帧 **1920×1080**（含 Meet 底栏，未裁切）。**不以**结尾 Thank you 页冒充问答画面。

**范围**：仅本集 Office Hours **#44**。不含后续 Vienna Meetup 直播、Agent Applications、vLLM-Omni、Intel CPU 等后续场次正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [全球连线：Where is everyone dialing in from?](#2-全球连线where-is-everyone-dialing-in-from)
3. [普通话场次与后续 Office Hours 预告](#3-普通话场次与后续-office-hours-预告)
4. [Q1 2026 Meetup 日程](#4-q1-2026-meetup-日程)
5. [Red Hat AI Developer Newsletter](#5-red-hat-ai-developer-newsletter)
6. [What is vLLM](#6-what-is-vllm)
7. [MiniMax M2.5：Day-0 与评测图](#7-minimax-m25day-0-与评测图)
8. [SkyRL + vLLM：开源 Tinker](#8-skyrl--vllm开源-tinker)
9. [DeepSeek + GB300：吞吐突破](#9-deepseek--gb300吞吐突破)
10. [Qwen3.5 系列与 FP8 检查点](#10-qwen35-系列与-fp8-检查点)
11. [LFM2-24B-A2B](#11-lfm2-24b-a2b)
12. [v0.16.0：为何延期与 PyTorch / CUDA](#12-v0160为何延期与-pytorch--cuda)
13. [v0.16.0：Model Support 与 Engine Core](#13-v0160model-support-与-engine-core)
14. [v0.16.0：Hardware、Performance、Quantization](#14-v0160hardwareperformancequantization)
15. [v0.16.0：API & Frontend 与 Large Scale Serving](#15-v0160api--frontend-与-large-scale-serving)
16. [Q&A 全记录](#16-qa-全记录)
17. [收束与招聘](#17-收束与招聘)
18. [工程经验](#18-工程经验)
19. [数字核对与口播勘误](#19-数字核对与口播勘误)
20. [本场关键链接速查](#20-本场关键链接速查)
21. [附录：本场时间线](#21-附录本场时间线)

---

## 1. 开场与嘉宾

![vLLM Office Hours 44 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎新朋友与老听众。本场是 **第 44** 次 Office Hours。标题页「看起来有点不一样」——因为 **今天没有 Special Topic**，回到去年刚开 Office Hours 时的原点：**安全、开放的社区讨论空间**——讲清 vLLM 近况，再开放问答。他说几乎一整年都在加专题；这一次刻意只做 **release update + open discussion**，并请大家在 **Michael** 讲 **v0.16** 时随时准备问题——**不必局限于 0.16**，什么都可以问。

同场：

- **Michael Goin**：Red Hat **Principal Engineer**，**vLLM Committer**
- **Saša Zelenović**：Red Hat **Developer Marketing and Advocacy Manager**

---

## 2. 全球连线：Where is everyone dialing in from?

![Where is everyone dialing in from](slides/02_dialin.webp)

Saša 恢复「去年常做」的开场：请大家在聊天里报位置。他现场读到的城市/地区包括（口播名单，拼写以口播为准）：

- **Seattle**（Thomas）
- **Nigeria**
- **Boston**、**New York**（Saša 本人在 Boston）
- **Toronto**
- 近 **Paris**（欧洲听众）
- **São Paulo**（Max）——Saša 透露正在谈 **巴西 / São Paulo 的 vLLM Meetup**，细节定了会通知 Max
- **New York City**、**San Jose** / California
- **Boulder, Colorado**

他顺便提醒：若你在看录像且人在中国时区，现场这场多半对不上睡眠——但 **有普通话版本**：同一主题大约 **两周后** 由中国团队用 **普通话** 再跑一遍（口播提到可能经 **WeChat** 等平台）。需要链接可找他。

---

## 3. 普通话场次与后续 Office Hours 预告

![What’s new in the past two weeks / Upcoming sessions](slides/03_whats_new_upcoming.webp)

投影片左栏「近两周」与右栏「后续场次」并排。**右侧预告（以屏幕为准）**：

| 日期 | 主题 |
| --- | --- |
| **[Feb 26]** | vLLM Project Update & Discussion（本场） |
| **[Mar 12]** | **Vienna vLLM Meetup Livestream** |
| **[Mar 26]** | Latest Trends in AI Agent Applications and vLLM |
| **[Apr 9]** | Intro to **vLLM-Omni**：Easy, fast, and cheap omni-modality serving for everyone |
| **[Apr 23]** | **vLLM on Intel CPUs**（屏幕注明 **still to be confirmed**） |

口播补充：

- **两周后**：Saša 与 Michael 会在 **Vienna Meetup** 现场；议程含 intro / project update、压缩、**vLLM Omni**、**llm-d** 把 AI 带到 Kubernetes 等；Meetup **会 YouTube Live**，日历上应已有，没有的话他会补发邀请。
- **再两周**：**AMD** 讲 Agent Applications × vLLM。
- **Apr 9**：**vLLM Omni** 核心贡献者讲多模态 serving。
- **Intel CPU**：社区 meetup / 本系列常被追问「CPU 上性能怎样」；计划带 **demo**，日期口播像是 **Apr 23**，但 **屏幕写 still to be confirmed**——**不要提前钉死日历**，等正式通知。

左栏项目更新条目（与后文章节对应）：**MiniMax M2.5**、**SkyRL Tinker**、**vLLM on NVIDIA GB300**、**Qwen3.5**、**LFM2**、**vLLM 0.16.0**。

页脚：Register for all sessions / View previous recordings（`red.ht/office-hours` 等，以屏幕链接为准）。

---

## 4. Q1 2026 Meetup 日程

![Join us at vLLM Meetups — Q1 2026](slides/04_meetups_q1.webp)

**Q1 2026 Schedule（以屏幕为准）**：

| 城市 | 日期 | 备注 |
| --- | --- | --- |
| **Munich** | February 24 | 屏幕 **✅**（已办） |
| **Pune** | February 28 | |
| **Tokyo** | March 5 | |
| **Wellington** | March 3 | |
| **Auckland** | March 5 | |
| **Hong Kong** | March 7 | |
| **New York City** | March 10 | **(llm-d)** |
| **Warsaw** | March 10 | |
| **Vienna** | March 12 | |
| **Beijing** | March 15 | |
| **Beijing** | March 21 | |
| **Stockholm** | March 25 | |
| **Boston** | March 31 | **[New Date]** |
| **Mumbai** | March 28 | |

页脚：***Dates subject to change. Follow @RedHat_AI on X for updates.***

口播：大概 **每月约 5 场** Meetup；Munich 本周已办，**200+** 人，嘉宾含 Red Hat、NVIDIA、Mistral 等，议程刻意轮换。多数场次很满甚至 waitlist——若来自 Office Hours，可 **Slack Saša** 帮忙想办法。这还只是 **Q1**；Q2 还没正式规划，口播提到可能还有 Paris、London、更多 NYC / 西岸等。

---

## 5. Red Hat AI Developer Newsletter

![Subscribe to the Red Hat AI Developer Newsletter](slides/05_newsletter.webp)

Saša：团队做了 **月度开放源码向** Newsletter——**不卖产品**，覆盖 **vLLM** 以及 **Llama / MCP / llm-d** 等；内容偏 **动手 demo、技术深潜、how-to**。订阅页：**https://red.ht/AI-Developer-Newsletter**（屏幕二维码同址）。

口播：预计 **四月前后** 收到第一期；有反馈可直接回邮件。讲完把话筒交回 Michael。

---

## 6. What is vLLM

![What is vLLM](slides/06_what_is_vllm.webp)

Michael：若还不熟，vLLM 是面向 LLM 的 **高吞吐、内存高效** 开源推理引擎——**自有硬件上的事实标准之一**。

屏幕要点（以投影片为准）：

- 仓库：https://github.com/vllm-project/vllm  
- 安装 / 启动示例：  
  `$ uv pip install vllm --torch-backend=auto`  
  `$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- **Most Popular LLM Serving Engine** 侧栏数字：  
  - **70K+** GitHub stars，**800+** PRs/month  
  - **500K++** GPUs deployed 24/7  
  - **2K+** contributors，**10K+** members in **slack.vllm.ai**  
  - **>2000 Contributors from >50 major companies**
- **Broad Model Support（>100 arches）**：Llama、DeepSeek、Qwen、GPT-OSS、Gemma、Mistral、Phi、Granite、Cohere…
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；**Disagg Prefill/Decode**、**Disagg Encoder**
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU、Metal、MACA、RBLN、Spyre、MLU、Kunlun…
- **Diverse Project Ecosystem**：如 **LLM Compressor**、**vLLM Semantic Router** 等

口播补充：Apache-2.0、Python、`pip` / Docker 即可；不仅文本，还覆盖多模态、reasoning、encoder、以及 **vLLM Omni** 方向的多模态输出 / diffusion 等。软件抽象让各家硬件厂商更容易「吃下」上百种架构；单机多卡到多节点 **DP/EP**，以及 **P/D 分离**，都是大规模 DeepSeek / Kimi 一类模型的底座。

---

## 7. MiniMax M2.5：Day-0 与评测图

![MiniMax M2.5](slides/07_minimax_m25.webp)

**Recipe**：https://docs.vllm.ai/projects/recipes/en/latest/MiniMax/MiniMax-M2.html

Michael：近两周 coding / agentic 中段 SOTA 很卷。**MiniMax M2.5** 在长上下文上高效，同时尽量保住 decode；**Day-0** 支持，表现对标部分闭源前沿模型。他强调自己通常会在 **recipes** 里写推荐启动方式与 tip。

屏幕 X 帖 / 幻灯要点（**以屏幕为准**）：

- Day-0；**SOTA coding（80.2% SWE-Bench Verified）**；agentic search **76.3% BrowseComp**；训练环境 **200k+** real-world RL
- **37% faster than M2.1**，matching **Opus 4.6** speed；Verified on **NVIDIA** GPUs
- 示例命令（屏幕 Recipe；路径以屏幕 `MiniMaxAI/MiniMax-M2.5` 为准）：

```bash
uv pip install -U vllm --pre \
  --extra-index-url https://wheels.vllm.ai/nightly/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match

vllm serve MiniMaxAI/MiniMax-M2.5 \
  --tensor-parallel-size 4 \
  --tool-call-parser minimax_m2 \
  --reasoning-parser minimax_m2_append_think \
  --enable-auto-tool-choice \
  --trust-remote-code
```

右侧多张柱状图对比 **MiniMax M2.5** 与 M2.1 / Claude Opus 4.5 / 4.6 / Gemini 3 Pro / GPT-5.2 等。帖文高亮数字：**SWE-Bench Verified 80.2**、**BrowseComp (w/ctx) 76.3**；其余子图（SWE-Bench Pro、Multi-SWE-Bench、VIBE-Pro、BFCL multi-turn、MEWC、GDPval-MM）柱顶数值以屏幕为准，OCR 易糊，**不要凭记忆改写**。

---

## 8. SkyRL + vLLM：开源 Tinker

![SkyRL + vLLM == Open-Source Tinker](slides/08_skyrl_tinker.webp)

链接（屏幕）：**novasky-ai.notion.site/skyrl-tinker**

Michael：**SkyRL**（AnyScale 相关 RL 库）用 **vLLM 做 RL 循环里的推理引擎**。他们实现了 **Tinker API**——Thinking Machines 推出的、对用户友好的 **LoRA 向 RL API**；社区把这套 UX 开源落地，让你能 **自建 Tinker-like 服务**，在本地 GPU 与数据中心 GPU 上做规模化 RL / agent 特化训练。

屏幕要点：

- Client：用户训练循环（如 tinker-cookbook）经 REST：`forward_backward()` / `optim_step()` / `sample()` / `save_checkpoint()`
- SkyRL Server：API Layer、Job Queue、Engine Layer（调度 optim_steps、触发 **weight sync**）
- Backend Workers：**Trainer** + **Inference Engine（vLLM）**；后端可选 **FSDP2 / Megatron / vLLM**
- 文案：**Training scripts written for Tinker can run on your own GPUs with zero code changes**；vLLM 为高吞吐 RL 训练提供推理层

---

## 9. DeepSeek + GB300：吞吐突破

![DeepSeek + GB300 + vLLM = Performance Breakthrough](slides/09_gb300_deepseek.webp)

博客：https://blog.vllm.ai/2026/02/13/gb300-deepseek.html  

Michael：博客讲 **NVIDIA Blackwell Ultra（SM103）**——屏幕图例写 **B300 / GB300**——上跑 **DeepSeek R1** 与 **DeepSeek V3.2**，含新 **sparse MLA**，对比 **H200 FP8** 与 **FP4** 代际差异；并讨论 **disagg**、多节点扩展。口播概括代际差距大约 **8× / 10×** 量级；**DeepSeek V3.2** 仍有大量调优空间，团队在做 **model bash**，尤其 **sparse MLA**——欢迎认领 issue。

### 左侧柱状图（DeepSeek R1，单位 **tok/s/gpu**，以屏幕为准）

| 场景 | H200, FP8, TP8 | B300, FP4, TP2 | GB300, FP4, TP2 |
| --- | --- | --- | --- |
| **Prefill Throughput（ISL=2k & OSL=1）** | **2,259** | **17,451** | **20,025** |
| **Decode Throughput（ISL=2k & OSL=128）** | **190** | **3,524**（以屏幕柱顶为准） | **3,949** |

### 右侧帖文摘要（同一页，数字与柱状图 **不是同一组指标**）

- DeepSeek R1 on **GB300** + vLLM：**22.5K prefill TGS** 与 **3K decode TGS** per GPU ——相对 Hopper **8× prefill**、**10–20× mixed-context**  
- DeepSeek V3.2 on **2 GPUs（NVFP4 + TP2）**：**7.4K prefill TGS**、**2.8K decode TGS**  
- Key recipe：HF 上的 **NVFP4** 权重；`VLLM_USE_FLASHINFER_MOE_FP4=1`；**2 GPUs**、每卡 **288GB HBM**；文中还覆盖 EP vs TP、MTP、disaggregated prefill  

博客正文与帖文对齐的是例如 R1 **22,476 TGS** prefill-only、mixed-context **3,072 TGS**；V3.2 **7,360 / 2,816 TGS** 一类数字。**柱状图的 Decode（OSL=128）≠ 帖文里口语化的 “3K decode”（实为 mixed-context 吞吐）**——见文末勘误。

---

## 10. Qwen3.5 系列与 FP8 检查点

![Qwen3.5 397B-A17B, 122B-A10B, 35B-A3B, and 27B](slides/10_qwen35.webp)

Recipe：https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html

Michael：阿里 **Qwen3.5** 先放了高端 **~397B-A17B**（口播偶发 “398B”，**以屏幕 397B-A17B 为准**），随后同一周又放了 **122B-A10B、35B-A3B、27B dense**。架构是 **Gated Delta Networks + 稀疏 MoE** 的混合注意力，原生多模态（图/视频），**201** 种语言/方言。他认为 GDN 在 vLLM 里 **还没调到他满意**，多模态路径也还有优化空间。

屏幕「What makes it interesting for inference」：

- Gated Delta Networks + sparse MoE → 高吞吐、低延迟、更低成本  
- **201** languages and dialects  
- 文本 + 视觉 **一个模型**，不必单独 VL pipeline  

示例（以屏幕为准）：

```bash
uv pip install -U vllm --pre \
  --extra-index-url https://wheels.vllm.ai/nightly/cu129 \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  --index-strategy unsafe-best-match

vllm serve Qwen/Qwen3.5-397B-A17B \
  --tensor-parallel-size 8 \
  --mm-encoder-tp-mode data \
  --mm-processor-cache-type shm \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching
```

右侧多基准柱图（IFBench、BrowseComp、MMMU-Pro、GPQA Diamond、MMMLU、ERQA、BFCL V4、SWE-bench Verified、OmniDocBench、VITA-Bench、Terminal-Bench 2、Video-MME 等）对比 Qwen3.5-397B-A17B 与 Qwen3-Max-Thinking、Qwen3-VL-235B-A22B、GPT-5.2、Claude Opus 4.5、Gemini 3 Pro 等——**具体柱顶数字以屏幕为准**。

**Mid-talk（Saša）**：Red Hat 团队是否已放 **FP8** 量化版？  
**Michael**：是，Hugging Face 上已有多份 **FP8** checkpoint；社区也有基于 **LLM Compressor** 的版本。约 **400B** 级模型刚发布时很难跑，量化后在不同规模硬件上可行很多。

---

## 11. LFM2-24B-A2B

![LFM2-24B-A2B](slides/11_lfm2.webp)

Michael：Liquid AI 刚发了目前最大的 **LFM2-24B-A2B**——总量 **24B**，但 **每 token 仅约 2B active**，风格仍是「小而高效」，适合本地 GPU、高交互场景。

屏幕文案（以屏幕为准）：

- Day-0 support in **vLLM stable**  
- **24B** total / **2B** active per token — **fits in 32 GB RAM** and hits **293 tok/s on H100**  
- 示例：`uv pip install vllm`（屏幕另提示 `transformers==5.2.0` 一类约束，**以屏幕为准**）  
  `vllm serve LiquidAI/LFM2-24B-A2B`  
- 右侧散点：**LFM2 Model Family — Average Score by Parameter Size and Active Parameters**（点大小 = active params）

---

## 12. v0.16.0：为何延期与 PyTorch / CUDA

进入正式 release 深潜前，Michael 先解释 **延期原因**（口播，屏幕 release 页未单独成章）：

- **不是**主要卡在功能 bug，而是升级 **PyTorch 2.10** 时撞上默认 **CUDA** 构建冲突，怕弄坏「`pip install vllm` 就能用」的路径。  
- 口播：vLLM 默认面向 **CUDA 12.9** 构建；该版 Torch 默认偏 **CUDA 12.8**，库依赖冲突。  
- 决策：**退回 Torch 2.9.1**，保持用户行为稳定；同时与 PyTorch 团队规划下一版 **2.11** 的解法。  
- PyTorch 发布节奏口播称可能从季度改为 **双月甚至更快**，升级窗口不会太久；本场后半再次确认 **0.17** 仍会先维持当前 Torch 策略，边做 workaround / 预发测试。

---

## 13. v0.16.0：Model Support 与 Engine Core

![What’s new in vLLM v0.16.0 — Model Support / Engine Core](slides/12_v016_models_engine.webp)

页眉：**🎉 440 commits from 203 contributors, including 7 new contributors! 🎉**

### Model Support（屏幕摘要）

- **New architectures**：GLM-OCR with MTP（**#33005**）、Qwen3-ASR（**#33312**）、DeepSeek-OCR-2（**#33165**）、Intern-S1-Pro（**#33636**）、MiniCPM-o 4.5（**#33431**）、openPangu7B-VL（**#32449**）、NemotronHPuzzle heterogeneous（**#32549**）、MusicFlamingo（**#32696**）、FunAudioChat、ColBERT late interaction（**#33686**）、voyage-4-nano（**#33720**）、**GLM-5**（**#34124**）等  
- **Speculative decoding**：EAGLE3 for Hunyuan/HunyuanVL（**#33035**）、AFMoE（**#33111**）、Mistral3（**#33939**）  
- **LoRA expansion**：Gemma3 vision（**#32764**）、Nemotron-H MTP（**#32265**）、Qwen3 output embedding（**#29816**）；fused MoE-LoRA 索引与路径优化（**#32770 / #32774 / #32655**）；少 active LoRA 时降低 CUDA graph 内核开销（**#32005**）  
- **Features**：Qwen3-Omni transcription（**#29828**）、Mistral Large 3 + FlashInfer MoE（**#33174**）、LFM2 SigLIP2 intermediate encoder（**#33370**）、Qwen3-Omni/GLM-4.xV MRoPE 修正（**#33010 / #33039**）、embedding input for disabled modalities（**#32493**）等  

口播：EAGLE3 扩到更多（含多模态）模型；LoRA 扩到视觉组件与 **speculators / MTP**；Amazon 团队在推 LoRA 性能，**相关博客即将发出**。

### Engine Core（屏幕摘要）

- **Async scheduling + Pipeline Parallelism**：**30.8%** throughput improvement（**#32618**）；spec decode + async 再优化 **1.5%**（**#33612**）；torchrun PP broadcast 死锁修复（**#33701**）  
- **Speculative decoding**：Unified Parallel Drafting（**#32887**）、structured output support（**#33374**）、skip softmax for all-greedy rejection sampling（**#32852**）、prefill chunks 与 spec tokens 正确性（**#33652**）  
- **RLHF**：Native **NCCL** weight syncing API（**#31943**）、layerwise reloading for QeRL（**#32133**）、engine pause/resume preservation（**#32351**）  
- **Helion** kernel framework：ConfigManager（**#32740**）、kernel wrapper（**#32964**）、kernel registry（**#33203**）  
- **PluggableLayer**：linear（**#33152**）、Mamba（**#33660**）  
- **Performance**：Grammar bitmask H2D 独立 stream（**#33059**）、zero-copy GQA for multimodal and CPU（**#33732**）、early-reject oversized MM requests（**#33502**）、prefix caching Request 引用环导致的 CPU 泄漏修复（**#34183**）  

口播：以前 **PP 与 async scheduling 不兼容**；打通并调优后吞吐跳变很大。Spec 侧在推 **zero-bubble**；**Unified Parallel Drafting** 统一「一次 draft 多 token」路径。RL 侧还有 **NIXL** 向 weight sync、在线量化与持续 weight sync 的一等公民化。Helion 接入 autotune / custom ops 注册；另有 **PluggableLayer**、以及尚在进行、本页未完全展开的 **vLLM IR** 方向。

---

## 14. v0.16.0：Hardware、Performance、Quantization

![What’s new in vLLM v0.16.0 — Hardware & Performance / Quantization](slides/13_v016_hw_quant.webp)

### Hardware & Performance（屏幕摘要）

- **NVIDIA**：FlashInfer TRTLLM **BF16 MoE**（**#32954**）、SM100 INT4 W4A16（**#32437**）、SM121（DGX Spark）CUTLASS（**#33517**）、MNNVL for GB series（**#33540**）、FlashInfer MLA concat（**#31171**）、GDN attention layout（**#33291**）、DeepGEMM FP8 MLA（**#33568**）、Mamba selective scan tuning for B200（**#32873**）；以及 B200 / SM103a 等修复项  
- **AMD ROCm**：QWEN3-NEXT FP8 tunings（**#32042**）、AITER attention for Qwen3-Next（**#32492**）、fused_add_rmsnorm_pad for GPT-OSS（**#30976**）、Qwen3-Omni startup fix（**#33077**）  
- **Intel XPU**：**deprecated IPEX**，切到 **vllm-xpu-kernels**（**#33379**）；unquantized MoE / MXFP4 MoE / WNA16 / scaled_mm / FP8 MoE 等新内核  
- **ARM CPU**：KleidiAI INT4 dynamic quant + BF16 activations（**#33122**）、NEON BFMMLA BF16 paged attention（**#32263**）等  
- **torch.compile**：Stop compiling identical artifacts（**#34003**）、MoE cold start option（**#33735**）、32-bit indexing 假设修复（**#33113**）、attention fusion pass fix（**#33945**）  

口播：NVIDIA 侧强调 Blackwell / Blackwell Ultra / RTX 的功能与性能对齐；**未量化**路径接入 **TensorRT-LLM** 实现，相对原 Triton 内核在 **低延迟** 场景影响大；GDN（Qwen3.5 / Kimi 等）、DeepSeek **低 batch 高交互**、MLA / DeepGEMM 等都在拧。AMD 在 **Qwen3-Next**（与 3.5 架构相近）与 GPT-OSS。Intel 把扩展从上游拆到 **vllm-xpu-kernels**，减轻 PyTorch 升级滞后。ARM 侧重 **BF16**。torch.compile 在冷/热启动与 **cache 膨胀**（单机长年多模型多配置）上还债。

### Quantization（屏幕摘要）

- **New**：FP8 block quant for CompressedTensorsW8A16Fp8（**#33280**）、ModelOpt MXFP8 for dense（**#33786**）、NVFP4/FP8 on Turing（**#33076**）、TP > 4 for FP4 Gemm（**#31099**）  
- **Bugfixes**：FP8 online quant 内存、asymmetric W4A16（ConchLinear）、DeepSeek V3.2 NVFP4、LoRA FP8、Falcon-H1 / Mamba TP / CPU W8A8 等  
- **Deprecation**：**Removed BitBLAS（#32683）** and **Marlin 24（#32688）**（呼应早前 quantization backend 弃用 RFC；口播：用量少、checkpoint 少）

---

## 15. v0.16.0：API & Frontend 与 Large Scale Serving

![What’s new in vLLM v0.16.0 — API & Frontend / Large Scale Serving](slides/14_v016_api_serving.webp)

### API & Frontend（屏幕摘要）

- **Realtime API**：基于 **WebSocket** 的 streaming API（**#33187**），含 **Voxtral** realtime——对应上一场讲过的 Mistral Voxtral 实时模型，本版 **稳定进树**；口播：与 OpenAI Realtime 形态对齐  
- **Responses API**：sampling parameters、return token IDs、return prompt token IDs、parser  
- **Pooling API**：ScoreRequest schema 共识与标准化  
- **Tool calling**：multi-turn tool call ID、indexing 双计、GLM-4 incremental streaming、DSV3.2 fast detokenization、MCP tools non-streaming 等修复  
- **Structured outputs**：与 reasoning 同开时的性能优化、guidance vocab size 修复  
- **UX**：YAML **nested configs**、GGUF `repo_id:quant_type`、DeepSeek ReasoningParser 默认 thinking、去掉吵闹 CT warning、early tokenization validation、`reasoning_content` 兼容、仅当设置 `OPENAI_API_KEY` 才带 Authorization 等  
- 另有 scoring、`run_batch` transcription/translation、`/server_info` collect_env、OTEL during loading、clear MM/encoder cache、HF Hub LoRA resolver 等  

口播：结构化输出 × reasoning、tool calling / reasoning parsers 有专门优化；**#feat-tool-calling** 频道在酝酿 **定期会议**。日志希望更干净、给用户更好摘要。

### Large Scale Serving（屏幕摘要）

- **Disaggregated serving**：**Mooncake** connector rework + bootstrap server（**#31034**）；NIXL Connector V2 跨层 KV layout（**#33339**）；aborted async loads 延迟释放 block、async double-free、Ray multi-replica 等修复  
- **EPLB**：router replay 捕获 logical experts（**#33013**）；dense 模型 DP metadata 修复（**#32739**）  
- **Metrics**：KV offloading connector metrics（**#27942**）；P/D disagg 的 labeled prompt token metrics（**#33290**）  

口播：**router replay** 对 RL 对齐很关键——训练侧要复现推理时 expert 路由。大规模可观测性指标在持续补。

Michael 收束 release：尽量讲细了，但仍有遗漏——请直接读 **GitHub release notes**；然后进入开放讨论。

---

## 16. Q&A 全记录

本场无单独「Q&A 标题页」。讨论期间投影片多停留在 **API & Frontend** 页；Michael 两次 **共享浏览器** 打开 GitHub。下列 live 画面为完整 16:9 视频帧（含 Meet 底栏），**不是** Thank you 页。

### Q1：Sparse / DeepSeek-V3.2 优化从哪里跟？

聊天请求 **sparse optimization** 的指针。Michael 打开跟踪 issue：

![DeepSeek-V3.2 Performance Optimization Tracking #31473](slides/17_qa_deepseek_tracking_31473.webp)

- Issue：**[Performance]: DeepSeek-V3.2 Performance Optimization Tracking #31473**（open）  
- 屏幕可见议题结构（OCR/屏幕，标题以 GitHub 为准）：Prefill 上 absorbed（偏数据移动的 MQA）vs un-absorbed（偏算力的 MHA）路径选择；短上下文用 un-absorbed dense / masked MHA；Decode 性能；**DCP（decode context parallel）** 是否值得；Tensor Parallel；**FlashInfer Sparse MLA** 等  
- 口播：已有 **top-k** 优化落地（尤其偏 **短上下文 decode**）；**长上下文 decode** 在推进；**Roberto** 侧重 **prefill** 与微基准 / 端到端分析  
- 许多条目 **还没有 PR**——欢迎认领；特别点名 **decode context parallel** 的「先打通再调性能」

随后他点开相关 PR 页面（屏幕标题 OCR：**Improve topKperRow for large context decode path - DeepSeek-V3.2 sparse attention**；仓库检索对应 **#34265** 一类，**以当时屏幕 PR 号为准**）：

![topKperRow DeepSeek-V3.2 sparse attention PR](slides/18_qa_deepseek_topk_pr.webp)

屏幕可见：labels 含 **needs-rebase / nvidia / deepseek / performance / rocm** 等；示例命令形如：

```bash
vllm serve nvidia/DeepSeek-V3.2-NVFP4 -tp 4
vllm bench serve --backend vllm --model nvidia/DeepSeek-V3.2-NVFP4 --input-len 128000 ...
```

（完整参数以屏幕为准；底栏被 Meet UI 遮挡处不臆造。）

### Q2：Transformers v5 进展？

听众（口播）问：**Transformers 5** 支持现状？

![Update to transformers v5 #30566](slides/19_qa_transformers_pr_30566.webp)

Michael：

- 自己跟得不算最紧，但 **很想尽快**；最知情的是 Hugging Face 的 **Harry（hmellor）**  
- 长期 PR：**Update to transformers v5 #30566**（屏幕显示从 **hmellor:transformers-v5** 合入 `main`，大量 commits；当时仍在审查 / 检查流里）  
- 策略：把大 PR **拆碎 upstream**，一块块合，保稳定  
- **v5** 会弄坏不少旧模型实现，尤其依赖 **out-of-tree / trust_remote_code** 的路径；Transformers 自身也有 bug  
- 现实做法：不少 **Day-0** 文档写成「先装 vLLM，再 **单独** 装某一版 transformers」——对该模型可行，但可能弄坏别的模型  

### Q3（顺带排期）：0.17.0？

Michael：下一版应更快。计划 **下周一 cut 0.17.0**，按惯例大概 **周三 release**。**PyTorch** 多半仍维持本轮策略（继续 workaround，或等很快到来的下一 Torch，已在做 pre-release 测试）。

---

## 17. 收束与招聘

Saša：今天意外地 **提前约 20 分钟** 结束（「我们通常超时」）。后续问题去 **vLLM Slack** 找他们。

![Get involved with the vLLM Community](slides/15_get_involved.webp)

Michael 走 CTA 页：

- **Contribute**：评论/审 PR、参与 RFC、找 good first issue  
- **Feedback**：录像邮件发出后请回复；也可直接在幻灯评论  
- **Join vLLM Developer Slack**：https://slack.vllm.ai（口播 “Slack.vllm.ai”）  
- **Join Red Hat’s vLLM Mission**：招聘 vLLM 工程师等（Apply here）

下次见面：口播 **Vienna Meetup**。

![Thank you, and see you next week](slides/16_thank_you.webp)

（收尾页：Thank you, and see you next week! ——**仅作收束**，不作为问答配图。口播实际是双周节奏 + 维也纳见面，与页上 “next week” 字面不完全一致，见勘误。）

---

## 18. 工程经验

1. **没有专题也可以很有料**：本场刻意回到「release + 开放讨论」；社区连线、Meetup 网络、Newsletter 与深潜 release notes 本身就是产品。  
2. **Day-0 靠 recipes 落地**：MiniMax / Qwen3.5 等不只「能跑」，还要写清 `uv pip` 夜建索引、`--tool-call-parser` / `--reasoning-parser`、TP 与多模态开关。  
3. **RL 训练栈在标准化 API**：SkyRL 兼容 **Tinker** UX，把 **weight sync + vLLM 推理** 接到自有 GPU——开源侧在追闭源训练产品体验。  
4. **读吞吐图先读表头**：同一页上 **柱状图（ISL/OSL 固定场景的 tok/s/gpu）** 与 **帖文 TGS / mixed-context** 不是同一指标；**不要把 Acceptance Rate、墙钟、加速比混写**。  
5. **新硬件代际差可以是数量级**：GB300/B300 vs H200 的 prefill / mixed-context 到了 **8×～20×** 叙事，但博客也强调可复现基线而非绝对峰值。  
6. **Sparse MLA 是持续作战**：V3.2 tracking **#31473** 公开拆 Prefill/Decode/TP/FlashInfer；短上下文 top-k 已动，长上下文与 DCP 仍虚位以待。  
7. **GDN / 混合注意力还没「调够」**：Qwen3.5 架构有吸引力，但维护者直言 GDN 与多模态路径仍有明显优化空间。  
8. **小 Active 参数 MoE 适合本地**：LFM2-24B-A2B（2B active、32GB、H100 ~293 tok/s）说明「总量不大、激活更小」仍是交互式部署甜点。  
9. **发行版稳定性可以压过追新依赖**：为保 `pip install vllm`，宁可 **钉 Torch 2.9.1**、推迟 2.10，并与上游对齐 2.11——用户工作流 > 版本号虚荣。  
10. **Async scheduling × PP 是吞吐开关**：不相容时留下的性能债，一旦打通就是屏幕上的 **+30.8%** 量级。  
11. **量化后端要敢于删**：BitBLAS / Marlin 24 按 RFC 移除——少人用的路径是维护税。  
12. **Realtime = WebSocket 一等公民**：Voxtral realtime 进稳定版，API 形态向 OpenAI Realtime 对齐。  
13. **大规模三件套**：Disagg（Mooncake / NIXL）、**EPLB + router replay（RL 对齐）**、可观测 metrics——缺一就会在生产踩坑。  
14. **Transformers 大版本要「切片合入」**：#30566 长期存在；Day-0 文档用「额外 pin transformers」换取单模型可跑，是过渡期诚实做法。  
15. **贡献入口写在 tracking issue 里**：比空喊「欢迎贡献」更有效——点名 DCP、kernel、已有微基准方法论（Roberto 等）。

---

## 19. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方材料 | 口播 ASR 或易混点 |
| --- | --- | --- |
| 主持人 | **Saša Zelenović** | Sasha Zelandovich |
| 维护者 | **Michael Goin** | Going |
| 引擎名 | **vLLM** | VLM / BLM / VLAN（Meetup） |
| 本场性质 | **无 Special Topic**；Project Update + Open Discussion | 「miss special topic」= 缺少专题，不是技术 miss |
| Stars / 社区（What is 页） | **70K+** stars；**800+** PRs/月；**500K++** GPUs；**2K+** contributors；Slack **10K+** | 口播「over 2000 landed code」「thousands in Slack」≈屏幕 |
| Meetup Munich | 口播 **200+** 人 | 屏幕仅 ✅，无人数 |
| MiniMax | **80.2%** SWE-Bench Verified；**76.3%** BrowseComp；**37%** faster than M2.1 | Miniax；子图其余柱顶 **以屏幕为准** |
| SkyRL / Tinker | 屏幕架构图 + notion 链接 | 「GLM working on local GPUs」ASR 噪声；语义是 **Tinker/SkyRL 本地 GPU** |
| GB300 标题 | 屏幕 **DeepSeek + GB300 + vLLM**；图例 **B300 / GB300** | 切勿写成 GB200/B200；口播 “Blackwell Ultra SM103” |
| GB300 柱状图 | Prefill **2259 / 17451 / 20025**；Decode **190 / ~3524 / 3949**；单位 **tok/s/gpu**；Decode 条件 **ISL=2k & OSL=128** | 与帖文 **22.5K / 3K** **不是同一指标** |
| GB300 帖文 / 博客 | R1 **~22.5K** prefill TGS、**~3K** mixed-context；V3.2 **7.4K / 2.8K**；博客细数为 **22476 / 3072**、**7360 / 2816** | 帖文 “decode TGS” ≈ **mixed-context 吞吐**，不是柱图 OSL=128 |
| Qwen3.5 | 屏幕 **397B-A17B**、**122B-A10B**、**35B-A3B**、**27B**；**201** languages | 口播 “398B”；Quen；**FP8** 被 ASR 成 FPA |
| LFM2 | **24B** total / **2B** active；**32 GB**；**293 tok/s** on H100 | 「24 billion… small model」指相对前沿稠密大模型仍小 |
| v0.16 规模 | **440** commits / **203** contributors / **7** new | 以页眉为准 |
| Async+PP | 屏幕 **30.8%** throughput improvement；spec+async **1.5%** | 这是吞吐提升百分比，**不是** Acceptance Rate |
| Torch / CUDA | 口播退回 **2.9.1**；冲突叙述 **12.9 vs 12.8** | 「on Pi」= **PyPI**；具体 wheel 标签以发布说明为准 |
| 弃用 | **BitBLAS**、**Marlin 24** | bitloss |
| NIXL / Mooncake | 屏幕 **NIXL Connector V2**、**Mooncake** | Nixel；Moon Cake |
| Voxtral | 屏幕 **Voxtral realtime** | Voxal |
| Tracking issue | **#31473** DeepSeek-V3.2 Performance Optimization Tracking | 口播 “sparse optimization” |
| Transformers PR | **#30566** Update to transformers v5（**hmellor**） | 「Harry」；口播 PR 号清晰 |
| 0.17 排期 | 口播 cut **下周一**、release **周三** | 相对场次日 **Feb 26** 理解；实际以官方公告为准 |
| Thank you 页 | “see you **next week**” | 实际双周 + **Vienna**；**勿**当问答截图 |
| Intel 场 | 屏幕 **Apr 23 still to be confirmed** | 口播兴奋但未最终确认 |

不确定或口播与屏幕冲突时：**以屏幕、官方投影片、GitHub release / issue、以及 vLLM 博客为准**。

---

## 20. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=csNp9wh-_7s |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/13usFtMOAQTDfAPmn4aMThUcYEP_ZyDMsoOlNlM_Urns |
| 报名 | https://red.ht/office-hours |
| vLLM v0.16.0 | https://github.com/vllm-project/vllm/releases/tag/v0.16.0 |
| GB300 × DeepSeek 博客 | https://blog.vllm.ai/2026/02/13/gb300-deepseek.html |
| MiniMax recipe | https://docs.vllm.ai/projects/recipes/en/latest/MiniMax/MiniMax-M2.html |
| Qwen3.5 recipe | https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html |
| SkyRL Tinker | https://novasky-ai.notion.site/skyrl-tinker |
| Newsletter | https://red.ht/AI-Developer-Newsletter |
| DeepSeek-V3.2 tracking | https://github.com/vllm-project/vllm/issues/31473 |
| Transformers v5 PR | https://github.com/vllm-project/vllm/pull/30566 |
| Slack | https://slack.vllm.ai |

---

## 21. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:28 | Saša 开场：第 44 场、无专题、开放讨论目标 |
| 01:28–02:37 | 全球连线报位置；普通话场次说明 |
| 02:37–05:29 | 后续 Office Hours / Vienna / AMD / Omni / Intel 预告 |
| 05:29–08:45 | Meetup Q1 列表；Newsletter |
| 08:45–11:53 | Michael：What is vLLM |
| 11:53–19:22 | MiniMax M2.5；SkyRL×Tinker；GB300 博客；Qwen3.5（+FP8 插问）；LFM2 |
| 19:22–30:58 | v0.16.0：Torch 回退；Model/Engine；Hardware/Quant；API/Large Scale |
| 30:58–33:50 | Q&A：#31473 sparse/MLA tracking；topK PR 演示 |
| 33:50–36:05 | Q&A：Transformers v5 / #30566 |
| 36:05–37:06 | 0.17.0 排期；提前结束说明 |
| 37:06–37:53 | Get involved、招聘、Vienna 再见；Thank you |

---

*笔记整理自 yt-dlp 英文自动字幕 + 官方 16 页投影片 + 问答段 GitHub 共享原视频帧；专名与数字已按屏幕核对。*
