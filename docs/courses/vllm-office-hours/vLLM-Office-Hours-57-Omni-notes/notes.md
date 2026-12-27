# vLLM Office Hours #57｜vLLM Omni Project Update & Demos（2026-09-03）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与议程、Michael 的 **vLLM 项目更新**（**vLLM Conference**、**IsoExec**、**RDT** 权重传输、**AgentX**、**MiniMax H3 × FastH3**、一批 day-zero 模型）、**v0.28** 亮点，Lightning talk：**8K EDU** 黑客松获奖项目，以及 **vLLM-Omni** 专题（为何存在、stage 流水线、与 vLLM 的关系、**Omni v0.28**）、Alex 的 **Diffusion 101**（组件、AR-Diffusion、批处理与 **paged KV**），以及两个 live demo：**Qwen3-Omni** 语音助手（Realtime vs Chat Completions）与 **MiniMax H3 / Helios** 并排视频生成。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #57] - vLLM Omni Project Update & Demos - September 3, 2026** |
| 视频 | https://www.youtube.com/watch?v=dYgb-kTY9nY |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 5** 集；用户 1–51 范围中的 **第 5** 集） |
| 时长 | **约 55:05**（本地 `ffprobe` **3305.21 s**） |
| 上传日期 | **2026-09-09**（YouTube `upload_date` **20260909**；场次日期 **September 3, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Saša Zelenović**（Sr. Manager, Tech Marketing, Red Hat AI）；**Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**） |
| Lightning | **Andy** 与 **Nick**（Austin 黑客松获奖项目 **8K EDU**；口播称 Nick 为搭档之一） |
| 专题嘉宾 | **Ricardo Noriega**（Tech Lead, Office of the CTO, Red Hat AI · vLLM-Omni Tech Lead）；**Alex Brooks**（Principal ML Engineer · **vLLM-Omni Maintainer**）；**Nick Cao**（Software Engineer · **vLLM-Omni Core Committer**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1L84FWrGAI-fns6TaR0Q8R6I9CvbrWQvbVbGl_KtXhy8/)（导出 PDF **32** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 01:42 | vLLM project update |
| 11:27 | vLLM v0.28 release |
| 15:50 | Lightning talk: 8K EDU hackathon project |
| 24:00 | vLLM Omni project update |
| 30:02 | Diffusion 101 |
| 43:03 | Demo: Qwen3-Omni voice assistant |
| 50:00 | Demo: video generation side by side |

**字幕说明**：本笔记口播依据 **yt-dlp 成功下载的 YouTube 英文自动字幕**（`dYgb-kTY9nY.en.srt` / VTT，约 **471 KB**），再去重整理。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片**为准；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Kimi K3**→Kimmy、**IsoExec**、**SkyRL**→Sky Rell、**Ray Summit**→race summit、**Anyscale**→Anycale、**MiniMax H3**→Miniax、**HunyuanImage3**→honeyone/Hyan、**LiveKit**→lightkit、**Ricardo**→Ricarda、**Qwen**→Quen/Quinn、**paged attention**→page detention、**KV**→KB 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：幻灯片优先取官方 PDF 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。Live demo / 黑客松界面为源视频 **1280×720** 全幅帧放大到 **1920×1080**（右侧常含讲者摄像头小窗）。

**范围**：仅本集 Office Hours **#57**。不含 Sep 17 Break、Oct 1 Semantic Classifier 专场正文。

---

## 目录

1. [开场、日程与嘉宾](#1-开场日程与嘉宾)
2. [vLLM 生态速览](#2-vllm-生态速览)
3. [vLLM Conference 回顾](#3-vllm-conference-回顾)
4. [IsoExec：消除 Trainer–Inference 数值失配](#4-isoexec消除-trainerinference-数值失配)
5. [RDT：大规模分片权重传输](#5-rdt大规模分片权重传输)
6. [AgentX 1.0：长上下文 agentic 基准](#6-agentx-10长上下文-agentic-基准)
7. [MiniMax H3 × FastH3 与 day-zero 模型](#7-minimax-h3--fasth3-与-day-zero-模型)
8. [vLLM v0.28 Highlights](#8-vllm-v028-highlights)
9. [Lightning：8K EDU 黑客松项目](#9-lightning8k-edu-黑客松项目)
10. [专题交接：Omni 团队与议程](#10-专题交接omni-团队与议程)
11. [为何需要 vLLM-Omni](#11-为何需要-vllm-omni)
12. [目标与三大扩展能力](#12-目标与三大扩展能力)
13. [模型覆盖面与 stage 流水线](#13-模型覆盖面与-stage-流水线)
14. [Omni 与 vLLM 的关系：Qwen3-Omni 三阶段例](#14-omni-与-vllm-的关系qwen3-omni-三阶段例)
15. [vLLM Omni v0.28 新内容](#15-vllm-omni-v028-新内容)
16. [Diffusion 101：是什么、有哪些组件](#16-diffusion-101是什么有哪些组件)
17. [AR-Diffusion：因果文本 + 双向图像](#17-ar-diffusion因果文本--双向图像)
18. [批处理、execute_model 与 paged KV](#18-批处理execute_model-与-paged-kv)
19. [Demo：Qwen3-Omni 语音助手](#19-demoqwen3-omni-语音助手)
20. [Demo：MiniMax H3 与 Helios 并排视频生成](#20-demominimax-h3-与-helios-并排视频生成)
21. [收束与社区 CTA](#21-收束与社区-cta)
22. [工程经验](#22-工程经验)
23. [数字核对与口播勘误](#23-数字核对与口播勘误)
24. [本场关键链接速查](#24-本场关键链接速查)

---

## 1. 开场、日程与嘉宾

![Office Hours 57 标题页](slides/01_title_office_hours.webp)

投影片标题：**vLLM Office Hours #57** · Special topic：**vLLM-Omni project update & demos** · Lightning：**Winning vLLM project from a recent hackathon** · 日期 **September 3, 2026**。五位头像：

- **Michael Goin** — Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**
- **Saša Zelenović** — Sr. Manager, Tech Marketing, Red Hat AI
- **Alex Brooks** — Principal ML Engineer · **vLLM-Omni Maintainer**
- **Ricardo Noriega** — Tech Lead, Office of the CTO
- **Nick Cao** — Software Engineer · **vLLM-Omni Core Committer**

Saša 口播要点：

- 欢迎来到 **#57**；今天主打 **vLLM Omni** 团队更新与 demo——「pray to the demo gods」，昨天已预览过一部分。
- 另外有 Austin **vLLM 黑客松**获奖项目短分享（**Andy** 与 **Nick**）。
- 固定节奏：Michael 先讲近两周 + 最近 release → **不到五分钟** lightning → special topic。
- 可随时举手 / 聊天框提问；会后也可留 Q&A。录像上 YouTube，通常周末剪完、周一左右上线，并邮件通知。
- 社区入口：**slack.vllm.ai**（口播 ASR 常写成 VLM Slack，**以屏幕为准**）。

![What's new 议程页](slides/02_whats_new_agenda.webp)

议程页两栏：

**vLLM project update**

- Successful **vLLM Conference**!
- **IsoExec**
- **RDT**
- **AgentX**
- **vLLM Omni × FastH3**
- **vLLM v0.28** release

**Upcoming office hours**

- **Today**：vLLM-Omni Project Update & Demos
- **Sep 17**：Break
- **Oct 1**：Intro to llm-d Semantic Classifier
- **Oct 15**：Advanced Techniques for Model Compression

Michael 接过话筒：两周内容很多——刚办完会议、若干博客与模型、再加一次 release；Omni 专场「早该讲了」，项目非常活跃。

---

## 2. vLLM 生态速览

![vLLM ecosystem metrics](slides/03_vllm_ecosystem.webp)

Michael 速览（数字以屏幕为准）：

- 高吞吐、省显存的开源 LLM 推理引擎；**Apache 2.0**；托管于 **PyTorch Foundation**。
- 指标条：**90K+** GitHub stars · **2,500+** PRs/月 · **20M+** 部署 GPU·小时/天 · **15K+** Slack 成员 · **160+** `recipes.vllm.ai` 部署指南。
- 上手两行命令（屏幕示例）：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8
```

- 生态不止引擎本身：含 **llm-d**、**vLLM-Omni**、**GuideLLM**、**LLM Compressor**、**SPECULATORS**、**Recipes**、**vLLM Semantic Router**、**compressed-tensors**、**agentic-api** 等。
- **3,300+** 贡献者、**50+** 大厂；**200+** 模型架构；**15+** 硬件平台。

---

## 3. vLLM Conference 回顾

![Thanks for vLLM Conference](slides/04_conference_thanks.webp)

- 时间：**August 24–26**；地点：旧金山 **Ray Summit**（口播 ASR「race summit」，**以屏幕/常识 Ray Summit 为准**）。
- 主舞台有 Simon 等登场；另有与 **NVIDIA、AMD、DigitalOcean、Google** 等的 mini meetup。
- 演讲方覆盖 Red Hat、NVIDIA、AMD、Google、Intel、Together AI、Inferact 等（ASR 偶写成 Infact，**以屏幕为准**）。
- 录像预计数周内上到 **Anyscale** YouTube（口播 Anycale）。

---

## 4. IsoExec：消除 Trainer–Inference 数值失配

![IsoExec blog slide](slides/05_isoexec.webp)

博客：**vllm.ai/blog/isoexec**（SkyRL 团队）。

要点（口播 + 屏幕）：

- RL 里推理（常跑在 **vLLM**）占大部分算力；trainer 与 inference 用不同 kernel / shape，容易出现 **trainer–inference mismatch**，伤害 on-policy 训练。
- **IsoExec** 定义一套 **execution contract**：在多种并行与执行形态下，让两边跑**数值等价**的操作。
- 亮点：不绑死单一模型实现；已在多种注意力与 kernel 组合的模型上验证。

---

## 5. RDT：大规模分片权重传输

![RDT weight transfer blog](slides/06_rdt_weight_transfer.webp)

博客：**vllm.ai/blog/rdt-weight-transfer**（同样来自 SkyRL）。

动机与结果（口播）：

- RL 循环：vLLM 生成 rollout → trainer 更新 → 把新权重推回推理侧。权重可达 **万亿级参数**（例：Kimi K2 量级）；他们演示规模到约 **48 个 Hopper 节点**。
- 朴素传输可拖到 **数分钟**；优化后大约 **3 秒**级完成万亿参数跨数十节点传输，并与 trainer / inferencer **异步流水线**重叠。
- 在 vLLM 抽象上改进分片权重传输，并落地 **Ray Direct Transport（RDT）** 做 GPU↔GPU 加速。
- Michael：后训练规模化后，**inference 已是 RL 的主导成本**；这类工作非常关键。

---

## 6. AgentX 1.0：长上下文 agentic 基准

![AgentX feature](slides/07_agentx.webp)

链接（屏幕）：`newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat`。

要点：

- SemiAnalysis 更新 **AgentX**，并在 InferenceX 仪表盘上分析开源栈。
- 工作负载来自真实 **Claude Code** 类 traces：**几十万 token、上百轮** 的长上下文 agentic 回放。
- 目标：在「够用的交互延迟」与「聚合吞吐」之间取平衡；vLLM 作为关键推理引擎出现在 **DeepSeek-V4**、**Kimi**、**MiniMax** 等结果中。
- 口播强调在 **GB300** 等前沿硬件上把 vLLM 拉到领先部署形态。

---

## 7. MiniMax H3 × FastH3 与 day-zero 模型

![MiniMax H3 on vLLM-Omni with FastH3](slides/08_minimax_fasth3.webp)

博客：**vllm.ai/blog/minimax-h3-production-serving**。

- **MiniMax H3**：视频生成方向表现突出；**FastVideo** 团队发布 **FastH3**——可在质量与速度间权衡，显著加速。
- vLLM-Omni 侧持续调优，并与 FastVideo **协作 / 赞助集成** FastH3。
- 目标叙事：生成速度追上甚至超过「观看时长」，支撑连续观看、无限直播等玩法。

![Congrats model releases](slides/09_model_releases.webp)

近两周 day-zero 支持（口播，专名以社区常见写法 / 屏幕为准）：

- **Qwen** Flash Next 架构（口播称在预告 Qwen 4）
- **Z.ai / Zhipu**：**GLM 5.3 Flash**（下一代 GLM 架构预告）
- **Tencent**：**Pi4**（导向其更强模型线的新架构）
- **DeepSeek**：带视觉的 **DeepSeek-V4 Flash** 变体

全部在 vLLM **day-zero** 上线（main 或专用 Docker tag）；部署请看 **recipes.vllm.ai**。

---

## 8. vLLM v0.28 Highlights

![v0.28 highlights dense slide](slides/10_v028_highlights.webp)

横幅：**584 commits · 270 contributors · 76 new contributors**（两周窗口）。

### 左栏：Kimi-K3、DeepSeek-V4、投机解码（数字以屏幕为准）

- **Kimi-K3 performance push**
  - **Decode Context Parallel（DCP）** `#50484`：8×GB200 上 **DCP8 vs TP8**，TPOT 约 **−24%**，每 GPU **KV 容量约 10×**（**1.9M → 19.8M** tokens）。
  - **Adaptive spec token budget** `#51725` + Blackwell 默认 `max_num_batched_tokens=16384` `#51726`：**DSpark** TTFT **−55–65%**，并发 16 时吞吐 **+41%**（Kimi-K3 TP8，8k/1k）。
  - Shared-expert sharding 为 P/D decode 节点约省 **17 GiB/GPU** `#50912`；Eagle3 SP all-gather 内核 **1.65–2.75×** `#51070`；FlashKDA auto V-split **1.2–1.65×** `#52458`。
  - ROCm：MI355X 启用 MRV2 `#51653`；fused gfx950 KDA decode **+6.8% E2E** `#50654`。
- **DeepSeek-V4**：SM120 上 sparse MLA 端到端（decode/MTP/DSpark）`#51538`；AMD Quark NVFP4 on MI355X；reasoning-effort prompts；sparse top-k 与 ROCm gfx11/gfx950 等。
- Blackwell CUDA graph capture 默认提到 **1024** `#49390` → DSv4-Flash + DSpark 在 B300、并发 64：**输出 tok/s +571%**。
- **DFlash2** `#52816`：Qwen3.8-27B on H200，并发 1 时相对 AR **3.51×**（DSpark **2.79×**），acceptance length 相对 DSpark **+25%**。
- **DSpark confidence-scheduled verification** `#47808`：`enable_adaptive_verification` 在并发 256 仍保持投机收益；固定 k=7 反而比 no-spec **慢 33%**。

### 右栏：Model Runner V2、KV Offload、Rust、Breaking

- **Model Runner V2**：E/P/D 分离、weight offloading、multi-layer MTP KV、encoder CUDA graphs、token-wise pooling、attention-free、`thinking_token_budget` 等。口播补充：本 release 之后不久，**默认已切到 MRV2**（白名单→黑名单逻辑）。
- **Mask Replay for RL** `#49577`：按 token 返回 top-k/top-p 后的采样信息，trainer 可在同一分布上重算 logprob。
- **分层 KV offload 磁盘层** `#49644`：`SimpleCPUOffloadConnector` + `O_DIRECT` NVMe，`kv_offload_backend="disk"`。Qwen3.6-27B、610 多轮、H100：cache-reload TTFT P50 **15.8 s → 1.5 s**，吞吐 **10 → 85 tok/s**。
- E/P/D：`--mm-processor-device` GPU 侧图像预处理 + out-of-band grid metadata → Qwen3.5-35B-A3B **1.41×** 吞吐 `#50390`。
- **Rust frontend / gRPC**：standalone `vllm-rs render`、多模态图像、显式 DP rank、RL lifecycle、Buf 上的 protobuf 等。
- **Breaking**：`bitsandbytes` 迁到 `pip install vllm-bnb-plugin`；Transformers **5.15.0**；移除 `calculate_kv_scales`、`override_attention_dtype`；清理 MoE legacy；NCCL trainer-send API 变形。

口播补充直觉：

- DCP：注意力侧仍可用 TP，但给 **KV 容量**腾出约 **10×** 空间，利于长上下文高并发。
- 投机：自适应 **spec token budget** + **confidence-scheduled verification**，在高吞吐区仍保住加速。
- Blackwell 更快后，要靠更大 CUDA graph capture（口播约 **1000**，屏幕 **1024**）和更大 `max_num_batched_tokens`（**16K**）去「追上」GPU。

---

## 9. Lightning：8K EDU 黑客松项目

![Lightning topic title](slides/11_lightning_topic.webp)

![Hackathon presenters live](slides/11_lightning_title_live.webp)

**Andy** 与搭档 **Nick**（黑客松侧的 Nick，与 Omni 的 Nick Cao 不是同一角色介绍语境）介绍获奖项目 **8K EDU**——名字取自 **high-definition education**。

### 想法

- 很多人靠 YouTube / MIT 公开课学习；画面里的公式、图表往往要另开 notebook 手抄。
- 现在视觉语言模型能「看懂」帧画面 → **从视频帧直接生成可交互 artifact**（notebook cell、图表、spreadsheet widget）。

### Demo 流程（口播 + 画面）

![Karpathy video widget demo](slides/hackathon_demo_karpathy.webp)

- 例：Andrej **Karpathy** 教学视频。看到有趣 notebook cell → 用视觉模型抓取当前画面 → 右侧生成**可改参数的交互 widget**。
- 结合 **视频画面 + transcript 文本**；用户可改数字、导出、分享 widget，做成社区资产。

![Excel alignment widget](slides/hackathon_widget_excel.webp)

- 另一例：Excel 文字对齐教学视频 → 截屏后数值填进 spreadsheet 模板，边看边动手。
- 口播：比「找一个伪 Excel 克隆网站」更贴合任意视频内容。

### 用到的 vLLM 能力（口播数字）

![Paged attention chart](slides/hackathon_paged_attn_chart.webp)

- 走 **vLLM metal** 路径（口播；具体后端名以他们现场图表为准）。
- 开启相关特性后，测得工作负载约 **0.17 → 0.47 frames/s**，约 **2.7×**。
- 打开 **paged attention** 后，对约 **8K token** 序列的 KV 并发能力接近 **10×**，连续批处理可服务更多同时上传/生成的用户。

### 课程聚合与模型

![Curriculum live page](slides/hackathon_curriculum.webp)

- Live：**t.perspectivity.co/8k…**（口播拼写；以聊天框链接为准）。
- 同一概念（房贷计算、强化学习等）可聚合**多位老师**的开放视频帧，做成比单一 Coursera 讲师更「多样、颗粒度更细」的课程视图。
- 黑客松主用 **NVIDIA Nemotron Omni**（ASR Neotron）；之后试过约 **14** 个 **100B 以下** 模型；本地小场景 **4B Qwen** 也够用。
- 计划开源、支持本地跑，并可能做浏览器扩展。

Saša：欢迎几周后再来分享本地用法——正好接到 Omni 专题。

---

## 10. 专题交接：Omni 团队与议程

![Special topic title with three speakers](slides/12_special_topic_omni.webp)

![Omni speakers on Meet](slides/omni_speakers_live.webp)

- **Ricardo Noriega**（马德里；口播 ASR「Ricarda」）：Red Hat Office of the CTO，**vLLM-Omni Tech Lead**。
- **Alex Brooks**（科罗拉多）：长期贡献 vLLM，近期主力 Omni。
- **Nick Cao**：同属 OCTO 模型架构团队，Omni Core Committer。

调整后议程：Omni 简介（四月有过专场，这里快速对齐）→ 社区/版本更新 → Alex **Diffusion 101** → 两个 demo。

---

## 11. 为何需要 vLLM-Omni

![Why vLLM-Omni exists architecture](slides/13_why_omni_exists.webp)

Ricardo 带读架构图：

**输入**：text / image / audio / video / action  
→ **Modality encoders**（Whisper、ViT…）  
→ **LLM（AR）**  
→ **Modality Generator（DiT…）**  
→ **输出**：text / image / audio / video / action

叙事：

- 模型不再只读写文本；开源侧已能吃图像、音频、视频，甚至机器人传感器，并输出多模态。
- 经典 **vLLM** 为「一次一个 token、最终仍是文本」的 AR 世界设计。
- 扩散等生成器跑 **denoising loop**，需要不同的 **scheduler / batching / 并行**——这就是 Omni 存在的理由：在 vLLM 之上做 **pipeline orchestrator**。

---

## 12. 目标与三大扩展能力

![Our goal](slides/14_our_goal.webp)

目标文案（屏幕）：

> Build the **fastest and easiest-to-use** **open-source omni-modality model** inference & serving engine

![What vLLM-Omni extends](slides/15_what_omni_extends.webp)

三块能力：

1. **Omni-modality**：文本、图像、音频、视频进入**同一 serving pipeline**；编码器/解码器作为托管 **stage**，不必再把 Whisper 等拆成外部服务再管道拼回 vLLM。
2. **Beyond autoregression**：DiT 等并行生成器需要 **token-by-token 之外的执行循环**；Omni 内有专用 diffusion 引擎（Alex 后详）。
3. **Heterogeneous outputs**：一次请求可返回文本、图像、音频、视频或 **actions**；框架负责在正确 stage 间路由。

收束句：**One serving layer across different execution loops and outputs.**

---

## 13. 模型覆盖面与 stage 流水线

![Broad model support](slides/16_broad_model_support.webp)

四类（屏幕列举；口播称约 **88** 个 model families）：

| 类别 | 例子 |
| --- | --- |
| Omni and speech | **Qwen3-Omni** · MiniCPM-o · Voxtral TTS · Fish Speech |
| Image generation | Qwen-Image · **FLUX** · LongCat · Z-Image（支持 **请求时 LoRA**，单部署多风格） |
| Video and world models | Wan · HunyuanVideo · **Cosmos**（NVIDIA world model） |
| Multi-stage generation | BAGEL · GLM-Image · HunyuanImage |

旗舰叙事：**Qwen3-Omni** 三阶段——**Thinker / Talker / Code2Wav（vocoder）**。视频侧稍后 demo **MiniMax H3**（text/image/video-to-video 等）。

---

## 14. Omni 与 vLLM 的关系：Qwen3-Omni 三阶段例

![Relationship diagram LLMEngine](slides/17_omni_vllm_relationship.webp)

Alex：先对齐「Omni 怎么用 vLLM」。

- 熟悉的 **LLMEngine / AsyncLLMEngine**：Input Processing → Scheduling → Model Execution → Output Processing。
- Omni 引入 **stage**：不是随便一个组件，而是需要**自己那一套** scheduler / model worker / model runner 的独立单元。
- 扩散模型内部组件很多，但通常仍应视为 **一个 stage**——因为你往往只想要 **一层** diffusion 调度。

![Qwen Omni serving flow stages](slides/18_qwen_omni_stages.webp)

**Qwen2/3-Omni serving flow**（屏幕写 Qwen2-Omni serving flow；口播讲 Qwen3-Omni，**以讲解与模型卡片为准**）：

| Stage | 名称 | 行为 |
| --- | --- | --- |
| 0 | **Thinker** | AR 解码；可单独在纯 vLLM 跑，产文本 / reasoning；也可输出 hidden states |
| 1 | **Talker** | AR 调度；吃 Thinker 的 **hidden states**（任意 key 的 tensor dict），产 **RVQ codec codes** |
| 2 | **Code2Wav** | **非 AR**；codec → **waveform audio** |

要点：Omni 在 vLLM 之上再加一层编排——Thinker 仍可复用 vLLM 的 AR 调度；Talker 高度重叠但仍是独立 stage；Code2Wav 的调度性质完全不同。

---

## 15. vLLM Omni v0.28 新内容

![Omni v0.28 what's new](slides/19_omni_v028_whats_new.webp)

横幅：**397 commits · 126 contributors · 44 new**。

关键改进：

1. **Scheduler-managed paged KV Cache for Diffusion**（从 **HunyuanImage3** 集成起步）——正是 Diffusion 101 的动机。
2. **Full-duplex speech serving** 扩展：RFC `#3745` + experimental full-duplex API docs（可打断、同时听/说）。
3. **MiniMax H3**（同步视频 + 音频）大量优化：
   - **Distributed Layerwise Offload**
   - **TeaCache / Cache-DiT**
   - **Text encoder disaggregation**
   - …and much more

页脚：**install Omni，并用 `vllm serve ... --omni`**。右下角 star-history 曲线显示 2026 年快速爬升（约到 **6K–7K** stars 量级，**以屏幕曲线为准**）。

---

## 16. Diffusion 101：是什么、有哪些组件

![Diffusion 101 what is it](slides/20_diffusion_what.webp)

Alex：社区偏 AR，需要建立「为何 diffusion 也要 KV / scheduler」的直觉。

基本想法（忽略训练细节）：

- 输入：**噪声图 + 文本 prompt** → 逐步去噪 → 得到符合 prompt 的干净图。
- Demo prompt：**「A cat in the kitchen」**：彩虹噪声 → 轮廓 → 细节 → 清晰猫咪。

![Common components](slides/21_diffusion_components.webp)

常见共现组件：

1. **Text Encoder**：把 prompt 映到向量空间  
2. **Diffusion Transformer（DiT）**：**循环**去噪的主体  
3. **VAE**：实际很少直接在 1024×1024 像素上跑；在 **latent** 里随机初始化 → 去噪 → **decode** 回像素

---

## 17. AR-Diffusion：因果文本 + 双向图像

![AR Diffusion causality](slides/22_ar_diffusion_1.webp)

动机：统一文本与图像生成时，注意力因果性怎么切？

- **文本 token**：因果注意力（causal）。
- 触发图像：到达 **max length**，或模型吐出 **start-of-image**。
- **图像部分**：文本冻结后，用 **双向注意力 + diffusion** 生成（图源屏幕：`arxiv.org/pdf/2509.23951`，HunyuanImage3 相关）。

![Painting a box of latents](slides/23_ar_diffusion_2.webp)

关键纠偏：

- Latent **不是**一个一个生成；一开始就知道需要多少维（可预测或用户指定 **aspect ratio**）。
- 口播比喻：**一旦知道要开始画图，就是在一个已知大小的 latent 盒子里「上色」**——这需要 **很多次** DiT forward。
- 屏幕注：*Think of it as painting in a box of latents with the context we know once we start an image*。

---

## 18. 批处理、execute_model 与 paged KV

![Batching / timestep demo](slides/24_diffusion_batching.webp)

现场「Generated with vLLM Omni」逐步解码可视化：每一步把当前 latent decode 回图像，细节逐渐清晰（猫在窗台等）。

批处理直觉：

- 你的图要 **50** step，Nick 的要 **30** step——不应先跑完 50 再跑 30。
- 更合理：跑一段后发现兼容请求，就在 **DiT denoising 的单次 forward** 上 **batch** 它们。

因此需要 **scheduler 感知**：

- 在 vLLM 里，`execute_model` ≈ 一次 forward、吐下一个 token。
- Diffusion 侧则把 `execute_model` 拆成 **DiT 的一次 forward**，而不是整段 denoising 循环。

![AR/Diffusion KV reuse](slides/25_ar_diffusion_serving.webp)

核心工程点：

- **不要**在每个 denoising step 重算文本 / AR 段的 **KV**。
- 尤其 hybrid 模型：AR 「思考」可能很长，不只是短 prompt。
- 若 AR stage 与 DiT stage **disaggregate** 到不同 worker，更要把 prefix **K/V 只送一次**，在例如 **50** 步里复用。

脚注（屏幕，极重要）：

> KVs need to be the same across all denoising steps, so it's not always possible（例如 **modulation**、**joint attention** 等会改写/耦合 K、V）。

口播展开：

- **Joint attention**（文本与 latent 拼在一起做 self-attn）时，不能再假设文本侧 K/V 冻结可缓存。
- **Modulation / 时间嵌入**：timestep 相关 scale-shift 会让「同一套 KV」失效。
- 因此还需要 **TeaCache / Cache-DiT** 这类**有损** diffusion 缓存；能否用真 KV cache 取决于架构。

---

## 19. Demo：Qwen3-Omni 语音助手

![Demo time](slides/26_demo_time.webp)

![Voice assistant architecture](slides/27_voice_assistant_arch.webp)

**Nick Cao** 演示配置（屏幕）：

- 模型：**Qwen/Qwen3-Omni-30B-A3B-Instruct**
- 硬件：**单卡 RTX PRO 6000（96GB VRAM）**
- API：`/v1/chat/completions` 或 `/v1/realtime`（支持 **tool-calling**）
- 框架：**LiveKit**（实时语音 agent）
- 架构：Browser --WebRTC--> LiveKit Server → LiveKit Agent（Completions 或 Realtime）→ **vLLM-Omni**（GPU Server，屏幕标注 g7e.2xlarge）；工具例：**get_weather**

### Realtime API 路径

![Realtime voice UI](slides/demo_voice_livekit.webp)

![Realtime latency readout](slides/demo_voice_realtime_lat.webp)

现场互动（摘要）：

1. 选择 **Realtime API**；问候后模型自报「Qwen Omni」。
2. 问波士顿天气 → 触发 **get_weather** tool → 回报多云、约 **22.6°C**、湿度 **89%**、风速 **7.8 km/h** 等（口播数字；以屏幕 UI 为准）。
3. 偶发「自己打断自己」导致复读——Nick 解释为输出又喂回输入的 quirk。
4. 前端显示 **end-to-end latency**：从**停止说话**到收到**第一帧音频**——口播称实时场景几乎无感。
5. UI 可见 Thinker 转写文本 + 后续 stage 产波形；tool call 嵌在文本通道里。

对比「Whisper + LLM + TTS」三模型级联：Omni **单模型**延迟更低。Nick 进一步演示风格控制：「用戏剧化方式回答」。

![Dramatic pasta demo](slides/demo_voice_dramatic.webp)

- Qwen 对 `***` 等特殊字符不稳；过滤/提示需避开。
- 重试后得到夸张的煮意面讲解（「水要多到能像芭蕾舞者一样跳舞」等），证明**同一 omni 模型**可做风格化语音，而不仅是 ASR→LLM→TTS 管道。

### Chat Completions 对比

![Completions higher latency](slides/demo_completions_lat.webp)

- 切到 **chat completions**：需把整段对话（含音频的 base64）增量回传，**延迟明显更高**。
- 口播：若未开 prefix caching，对话越长延迟越涨。
- 偶发 completions 路径变成男声等「怪行为」，Nick 归为编码/配置 quirk。
- 结论：**原生 omni + realtime API** 能做的远超三模型硬拼。

---

## 20. Demo：MiniMax H3 与 Helios 并排视频生成

![Video generation demo title](slides/28_video_gen_demo.webp)

Ricardo：先以经典「Will Smith 吃意面」AI 视频梗开场，对比近年质量跃迁；然后并排 **MiniMax H3** 与 **Helios（Distilled）**。

![MiniMax card](slides/29_minimax_h3.webp)

![Helios distilled card](slides/30_helios_distilled.webp)

| | **MiniMax H3** | **Helios（蒸馏）** |
| --- | --- | --- |
| 定位 | 高画质；**音画同步** | **实时**流式；本 demo **无音频** |
| API | REST **video sync** | **realtime video** + **WebSocket** |
| 观感 | 生成较慢、质量「off the charts」 | 块状快速出片，有接缝感 |

![Side by side generation UI](slides/demo_side_by_side_gen.webp)

流程：

1. 同一 prompt 先点 MiniMax（较久），同时用 Helios 流式出片。
2. Prompt 大意：3D 动画，小圆润毛绒生物、大眼睛……（详细版在 UI 里）。
3. Helios 约每 **33 frames** 一块；块与块之间可见跳跃/怪异感，但**速度极快**。

![MiniMax finished](slides/demo_minimax_done.webp)

- MiniMax 完成后画质显著更高；现场 Google Meet **听不到**片中音乐，Ricardo 表示可发到 **vLLM Slack**。
- **Q&A（Ryan）**：多少 GPU？
  - MiniMax 有两个 specialized / fusion partition：其一 **text-to-video**，其二可用 image/video/audio 作参考。
  - 本 demo 只用 text-to-video partition，权重约 **130GB**；单卡 **RTX PRO 6000 + CPU offload**，因此偏慢。
- Alex 补充：社区在做 **distributed / layerwise offload（DLO）** 等，缩小可运行门槛；视频生成本身仍然很重。

---

## 21. 收束与社区 CTA

![Keep building](slides/31_keep_building.webp)

- 参与：评论/审查感兴趣的 PR、RFC、`good first issue`。
- 加入 **slack.vllm.ai**。
- Red Hat AI Developer Newsletter / Learning hub。

![Thank you](slides/32_thank_you.webp)

- 下一场预告页写 **Oct 1**（中间 **Sep 17 Break**）；报名 **red.ht/office-hours**。
- Michael：欢迎贡献与部署 Omni、弄清这些架构；两周内容很多，休息一轮后再见。
- 众人道别结束。

---

## 22. 工程经验

1. **Omni = 在 vLLM 之上的 stage 编排**，不是另起一个无关引擎；AR 能复用的继续复用，非 AR 必须有自己的 scheduler。
2. **Stage 的定义要「够独立」**：需要自带 scheduler / worker / runner 才算；扩散内部零件再多，也常应合成**一个** diffusion stage。
3. **Qwen3-Omni 三阶段**（Thinker → Talker → Code2Wav）是理解「张量在 stage 间流动」的最佳最小例子：hidden states / codec / waveform 各管一段。
4. **Diffusion 批处理粒度 = 单次 DiT forward**，不是整段 50-step 循环；这直接推动 `execute_model` 语义变细。
5. **Prefix KV 只算一次、跨 denoising step 复用**，对长 reasoning + 图生尤其关键；也是 AR/DiT **disaggregation** 的前提。
6. **KV cache 不是永远合法**：joint attention、modulation/time embedding 会破坏「K/V 跨步不变」；必要时上 **TeaCache / Cache-DiT** 等有损缓存。
7. **Realtime API ≫ Chat Completions 回传整段音频史** 做语音助手；端到端应盯「停说到首音频帧」。
8. **原生 omni 相对 Whisper+LLM+TTS**：延迟与能力（语气、工具调用、多模态）都更整；特殊字符等模型 quirk 仍要在提示/过滤层兜住。
9. **视频生成两条产品线可并存**：高质同步音画（MiniMax H3）vs 实时块流（Helios）；API 形态（REST sync vs WebSocket realtime）跟着走。
10. **大视频模型靠 offload / 分层卸载进消费级单卡**（例：~130GB 权重 + RTX PRO 6000 CPU offload）；质量与时延要按基础设施说实话。
11. **RL 侧同样吃推理**：IsoExec 解决数值对齐，RDT 解决权重同步；agentic 基准（AgentX）应用真实长 traces，而不是合成短 prompt。
12. **教育类多模态应用**（8K EDU）证明：paged attention / 连续批处理能把「人人上传视频出 widget」变成容量问题，而不只是单次准确率问题。

---

## 23. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR 易错处 |
| --- | --- | --- |
| 专名 vLLM / vLLM-Omni | 投影片 **vLLM**、**vLLM-Omni** | ASR：VLM / BLM / Vomni / BAMI |
| Ricardo Noriega | 投影片 **Ricardo** | ASR：Ricarda |
| Kimi K3 | 投影片 **Kimi-K3** | ASR：Kimmy K3 |
| IsoExec / SkyRL | 博客 **IsoExec**、**SkyRL** | ASR：ISO exec、Sky Rell |
| Ray Summit / Anyscale | 会议语境 **Ray Summit**、**Anyscale** | ASR：race summit、Anycale |
| RDT | **Ray Direct Transport** | ASR：ray direct transporter |
| MiniMax H3 / FastH3 / Helios | 投影片与博客 | ASR：Miniax、fast H3 |
| HunyuanImage3 | 投影片 **HunyuanImage3** | ASR：honeyone / Hyan image 3 |
| LiveKit | 投影片 **LiveKit** | ASR：lightkit |
| Qwen3-Omni | 投影片 **Qwen/Qwen3-Omni-30B-A3B-Instruct** | ASR：Quen / Quinn Omni |
| paged attention | 技术通名 **paged attention** | ASR：page detention |
| KV cache | **KV** | ASR：KB / KD cache |
| DCP / DSpark / DFlash2 | v0.28 投影片 | 口播简写；以屏幕 PR 与数字为准 |
| v0.28 贡献统计 | **584 / 270 / 76** | 与 Omni 的 **397 / 126 / 44** 勿混 |
| DCP KV 容量 | **1.9M→19.8M**，约 **10×** | 口播「roughly 10x」一致 |
| CUDA graph 默认 | 屏幕 **1024** | 口播约「1000」 |
| MiniMax 权重体积 | 口播约 **130GB** | 未见投影片数字；**以口播+现场为准** |
| 8K EDU 吞吐 | 口播 **0.17→0.47 fps ≈2.7×**；paged 约 **10×** 并发 | 图表在黑客松页，未进官方 32 页 PDF |
| 天气数字 | 口播 22.6°C / 89% / 7.8 km/h | 以 demo UI 为准 |
| Helios 块长 | 口播约 **33 frames** | 以屏幕为准 |
| 下一场 | 议程 **Sep 17 Break**，**Oct 1** Semantic Classifier | Thank-you 页突出 Oct 1 |

---

## 24. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=dYgb-kTY9nY |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1L84FWrGAI-fns6TaR0Q8R6I9CvbrWQvbVbGl_KtXhy8/ |
| 报名 Office Hours | https://red.ht/office-hours |
| IsoExec 博客 | https://vllm.ai/blog/isoexec |
| RDT 权重传输博客 | https://vllm.ai/blog/rdt-weight-transfer |
| MiniMax H3 × FastH3 博客 | https://vllm.ai/blog/minimax-h3-production-serving |
| AgentX / SemiAnalysis 文 | https://newsletter.semianalysis.com/p/agentx-inferencexv3-does-cuda-moat |
| 部署菜谱 | https://recipes.vllm.ai |
| Slack | https://slack.vllm.ai |
| AR-Diffusion 图源论文（屏幕） | https://arxiv.org/pdf/2509.23951 |
| Omni 起步 | 安装 Omni，并在 `vllm serve` 使用 **`--omni`** |

---

*整理说明：字幕来自 YouTube 英文自动字幕（yt-dlp）；专名与数字以官方 32 页投影片及现场 demo 画面为准。截图均为完整 16:9（1920×1080），未左右裁切。*
