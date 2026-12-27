# vLLM Office Hours #28｜GuideLLM：Evaluate your LLM Deployments for Real-World Inference（2025-06-27）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场、**Michael Goin** 的社区与博客更新（含 **llm-d**），以及 **Jenny Yi** / **Mark Kurtz** 专题：**GuideLLM**（真实流量仿真、SLO 导向压测、控制台与 UI 结果解读、架构扩展与路线图），连同现场问答。重点已用 **加粗** 标出。
>
> 关键课件与现场演示 / 问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #28] GuideLLM: Evaluate your LLM Deployments for Real-World Inference** |
| 视频 | https://www.youtube.com/watch?v=crwoAti-mOI |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 33** 集） |
| 时长 | **约 1:16:57** |
| 场次 / 上传 | 频道 **Red Hat**；上传约 **2025-06-27** |
| 源视频分辨率 | YouTube 本片最高可用 **1280×720**（30 fps）；笔记截图统一放大到 **1920×1080** 完整 16:9 |
| 主持 | **Saša Zelenović**（口播自报 Red Hat product marketing；字幕常写成 Sasha Zelandrich） |
| 社区更新 | **Michael Goin**（幻灯：**Principal Software Engineer, Red Hat** · **vLLM Committer**） |
| 专题主讲 | **Jenny Yi**（幻灯：**Product Manager, Red Hat**；口播：曾在 Neural Magic 做设计）· **Mark Kurtz**（幻灯：**Technical Staff Member / Member of Technical Staff, Red Hat** · **Former CTO Neural Magic**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1oeWn2CCCUdQ80KOFp6RORhViM9GE0g6wxPOC1koIx0I)（导出 PDF **47** 页 → 本笔记主 deck **1920×1080**） |
| GuideLLM | https://github.com/neuralmagic/guidellm |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / 自动章节）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introductions |
| 03:58 | VLLM community highlights |
| 08:23 | Introduction to VLLM |
| 16:08 | The inference challenge |
| 20:31 | Framework for deployment |
| 23:43 | GuideLLM overview |
| 26:44 | Benchmarking workflows |
| 35:16 | Analyzing benchmark results |
| 37:30 | GuideLLM technical design |
| 42:44 | Future roadmap and extension |
| 49:54 | Community Q&A and wrap-up |

**字幕说明**：本笔记口播依据 **yt-dlp 拉取的 YouTube 英文自动字幕**（`en` VTT）。对自动字幕做了滚动去重与可读化；**专名、数字、表格以屏幕与官方幻灯文案为准**。口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**GuideLLM**→guide LLM/guidem/KLM、**Saša**→Sasha、**Goin**→Goyen/Going、**Kurtz**→Curitz、**Jenny Yi**、**Neural Magic**→Neuromagic、**llm-d**→LLMD、**TTFT**、**ITL**、**TPOT** 等）。

**画面说明**：课件与现场画面均为完整 **1920×1080** 的 16:9 帧。现场画面保留会议界面与讲者摄像头。源视频最高为 1280×720，截图是整帧放大，没有左右裁切。

---

## 目录

1. [开场、嘉宾与互动规则](#1-开场嘉宾与互动规则)
2. [Welcome 与地理点名](#2-welcome-与地理点名)
3. [近两周更新总览](#3-近两周更新总览)
4. [About vLLM](#4-about-vllm)
5. [Red Hat 对 vLLM 的贡献](#5-red-hat-对-vllm-的贡献)
6. [New vLLM blogs](#6-new-vllm-blogs)
7. [llm-d Community Update（2025-06）](#7-llm-d-community-update2025-06)
8. [专题交接：Intro to GuideLLM](#8-专题交接intro-to-guidellm)
9. [Agenda](#9-agenda)
10. [LLM Adoption Today](#10-llm-adoption-today)
11. [The Inference Problem](#11-the-inference-problem)
12. [From Possibilities to Priorities：SLO 示例](#12-from-possibilities-to-prioritiesslo-示例)
13. [From Priorities to Precision：真实数据](#13-from-priorities-to-precision真实数据)
14. [GuideLLM 定位与 Mission](#14-guidellm-定位与-mission)
15. [User Flow 与 Use Cases](#15-user-flow-与-use-cases)
16. [如何仿真真实工作负载](#16-如何仿真真实工作负载)
17. [Deployment、Metrics 与 Rate Types](#17-deploymentmetrics-与-rate-types)
18. [Datasets](#18-datasets)
19. [配置示例：Chat + Sweep](#19-配置示例chat--sweep)
20. [分析与解读结果（Console）](#20-分析与解读结果console)
21. [其他输出格式与 CSV 可视化](#21-其他输出格式与-csv-可视化)
22. [UI Demo：Workload Report 与 SLO 仪表盘](#22-ui-demoworkload-report-与-slo-仪表盘)
23. [如何信任这些结果](#23-如何信任这些结果)
24. [Architecture 与可扩展设计](#24-architecture-与可扩展设计)
25. [谁在用、路线图](#25-谁在用路线图)
26. [问答](#26-问答)
27. [工程经验](#27-工程经验)
28. [数字核对与口播勘误](#28-数字核对与口播勘误)
29. [本场关键链接速查](#29-本场关键链接速查)
30. [附录：本场时间线](#30-附录本场时间线)

---

## 1. 开场、嘉宾与互动规则

![标题页：Office Hours 28 与三位嘉宾；现场保留讲者摄像头](slides/43_live_title_with_cam.webp)

![官方标题页 PDF](slides/01_pdf_p01.webp)

**Saša** 开场：欢迎来到第 **28** 场 Office Hours（与 **Michael** 一起办了超过一年）。自我介绍为 Red Hat **product marketing manager**。本场录像；往期可在 YouTube 播放列表找到，幻灯通常会挂链接。

本场**没有**新的 vLLM 版本发布要细讲（距上场两周仍未 push 正式更新）；重点是 **GuideLLM**——评估 LLM 部署、面向真实世界推理的开源工具。

嘉宾：

- **Mark Kurtz**：Red Hat technical staff；**Neural Magic 前 CTO**。Neural Magic 曾是 vLLM 的主要贡献方之一；团队约在 **1 月** 进入 Red Hat，之后 Red Hat 成为项目主要商业贡献方。
- **Jenny Yi**：Red Hat **Product Manager**；口播补充她曾在 Neural Magic 做设计（绿色门廊那类 Office Hours 缩略图出自她）。

随后请 Michael 翻页进入 Welcome。

---

## 2. Welcome 与地理点名

![Welcome：互动规则](slides/02_pdf_p02.webp)

幻灯 **Welcome!** 要点：

- Keep it interactive——说话、用聊天。
- 本场录像 + 直播；录像上 YouTube；后续问题去 **vLLM Developer Slack**。
- 帮忙转发直播帖。
- 右侧「Where are you dialing in from?」地理点名。

口播地理点名（节选）：New Hampshire、Boston、Malaysia、Germany、Brazil（Wallace）、India、Canada、Chile、San Francisco、Orlando 等——强调全球听众。

---

## 3. 近两周更新总览

![What’s new in the past two weeks](slides/03_pdf_p03.webp)

**Michael**：暂无新的正式 vLLM release；正在做大规模集群 / 「black hole」类优化，希望下场再讲。

左侧 **vLLM Project Update**：

- **New community blogs**
  - LLM Compressor + Axolotl
  - GuideLLM
  - llm-d

右侧 **Upcoming vLLM Office Hours Sessions**：

- **[TODAY]** Intro to GuideLLM…
- **[July 10]** Break
- **[July 24]** Any suggestions?

口播补充：团队刚结束东亚 / 亚太「road show」式社区活动，后面会顺带提起。

---

## 4. About vLLM

![About vLLM：安装与生态](slides/04_pdf_p04.webp)

![About vLLM：能力矩阵](slides/05_pdf_p05.webp)

幻灯要点：

- 仓库：`https://github.com/vllm-project/vllm`
- 安装示例：`$ uv pip install vllm --torch-backend=auto`
- 服务示例：`$ vllm serve deepseek-ai/DeepSeek-R1-0528 -tp 8`
- 屏上数据徽章：**Millions of Downloads**、**>1000 Contributors**、**>20 Sponsors**
- 模型族：Llama / Granite / Gemma / Qwen / DeepSeek / Mistral
- 后端：CUDA / ROCm / Gaudi/XPU / TPU / Neuron / CPU

能力页：文本、多模态、Hybrid Attention、Embeddings、Reward、Rerank；量化 INT8 / FP8 / INT4 / FP4 / KV Cache；CUTLASS、Triton、torch.compile；Chunked Prefill、Prefix Caching、Multi LoRA、Speculative Decoding、Disaggregated Prefill；Tool/Function Calling、Structured Outputs；Tensor / Pipeline / Expert / Data Parallelism。

---

## 5. Red Hat 对 vLLM 的贡献

![Red Hat’s vLLM contributions](slides/06_pdf_p06.webp)

分块：

- **Inference Kernels**：FP8/INT8 CUTLASS `scaled_mm`；W4A16 Marlin / Machete；2:4 W8A8 Sparse；MoE Grouped GEMM
- **torch.compile**：Dynamo / Inductor；quantize / GEMM<>collective 等 fusion
- **Compression Integrations**：llm-compressor、compressed-tensors、W8A8/GPTQ/AWQ/HQQ、量化模型仓库与评测
- **System Overhead**：v0.6.0 的 MQLLM、Async Output Processing；V1 的 AsyncLLM、EngineCore、并行
- **Production Features**：Prometheus、Grafana、structured output / tool calling / 新模型集成

---

## 6. New vLLM blogs

![New vLLM blogs 三篇](slides/07_pdf_p07.webp)

三篇并列：

1. **Axolotl meets LLM Compressor: Fast, sparse, open**
2. **GuideLLM: Evaluate LLM deployments for real-world inference**（本场专题）
3. **The hidden cost of large language models**（压缩如何打到 compute / memory bandwidth / footprint）

Michael 口播：欢迎读博客；GuideLLM 正是今天深挖对象。

---

## 7. llm-d Community Update（2025-06）

![llm-d Community Update - June 2025](slides/08_pdf_p08.webp)

三列：

- **Community Roadmap Survey**：Serving Environment、Model Strategy、Performance Requirements、Future Needs
- **New YouTube Channel**：SIG 会议录像与教程
- **Get Involved**：Google Group、项目日历、Slack、Contributor Guidelines

口播：若要在 Kubernetes 原生方式扩展 vLLM 部署，可跟 llm-d 社区更新与日历。

随后把麦交给 Jenny / Mark。

---

## 8. 专题交接：Intro to GuideLLM

![Today’s special topic](slides/09_pdf_p09.webp)

**Jenny**：曾是 Office Hours 观众，主动推动把 GuideLLM 搬上日程；目标是让听众**试用、使用、找扩展机会**，并在聊天提问。身份：Red Hat PM；曾在 Neural Magic 做设计。

**Mark**：Neural Magic 前 CTO，现 Red Hat 技术岗，继续研究与工程策略；欢迎贡献者与用户，先去看仓库。

---

## 9. Agenda

![Agenda](slides/10_pdf_p10.webp)

本场议程：

1. **LLM Inference Pain Points**
2. **GuideLLM’s Mission**（目标、用户流、用例）
3. **Configuring Real-World Workloads**（部署、指标、Rate Types、数据集）
4. **Analyzing Benchmark Results**（控制台与其它格式）
5. **Architecture**
6. **What’s Next**（模块、API、用户、路线图）

---

## 10. LLM Adoption Today

![Evolving LLM Adoption in the Enterprise](slides/11_pdf_p11.webp)

Jenny：与 Red Hat / Neural Magic 客户以及 Summit、IBM Think 的观察一致——**2024 偏实验，2025 偏生产部署**（也呼应 **llm-d**）。企业把 RAG、聊天、代码助手嵌进核心流程与面向用户的产品后，更需要**性能够用、可定制、能控成本**的模型与基础设施。

屏上引用 Gartner：全球 GenAI 支出预计 **$644B**（**2025**）。来源链：`https://www.gartner.com/en/newsroom/press-releases/2025-03-31-gartner-forecasts-worldwide-genai-spending-to-reach-644-billion-in-2025`。

---

## 11. The Inference Problem

![The Inference Problem / Common Pain Points](slides/12_pdf_p12.webp)

**Mark**：生产就绪 LLM 要在 **model quality（accuracy）、responsiveness（latency）、cost** 之间取舍——通常只能优两伤一：

- High accuracy + low latency → **high cost**
- Low cost + high accuracy → **high latency**
- Low cost + low latency → **low accuracy**

没有清晰测量，就很难在模型、性能目标、硬件之间做知情决策。

---

## 12. From Possibilities to Priorities：SLO 示例

![How fast is fast enough](slides/13_pdf_p13.webp)

选择模型与硬件是巨大搜索空间；用 **SLO** 把「可用」收成可比较的集合。

屏上两例：

**E-commerce Chatbot**（快对话）

- **TTFT: ≤ 200ms for 99% of requests**
- **ITL: ≤ 50ms for 99% of requests**

**RAG System**（更重准确与完整）

- **TTFT ≤ 300ms, ITL ≤ 100ms (if streamed)**
- **Request Latency ≤ 3000ms (99%)**

---

## 13. From Priorities to Precision：真实数据

![Why real-world data matters](slides/14_pdf_p14.webp)

推理阶段对硬件压力不同：

- **Prefill** 更偏 compute bound
- **Decode** 更偏 memory bound

不真实的 token 长度分布会扭曲性能与成本估计，也会影响 structured generation、speculative decoding、prefix caching、session caching 等现代 serving 技术的表现。因此要用贴近业务的数据 / 分布来压测。

---

## 14. GuideLLM 定位与 Mission

![purpose built](slides/15_pdf_p15.webp)

![Mission 过渡页](slides/16_pdf_p16.webp)

![From Guesswork to Guidance](slides/17_pdf_p17.webp)

定位句：**Evaluate and Optimize your LLM Deployments for Real-World Inference**。

Mission 要点：

- 比较模型变体，找对应用更合适的
- 理解硬件与扩缩对延迟、成本的影响
- 基于真实数据压测设定现实的性能 SLO

一句话：**把猜变成可指导的基准**。

---

## 15. User Flow 与 Use Cases

![User flow](slides/18_pdf_p18.webp)

![Use Cases](slides/19_pdf_p19.webp)

用户流（屏上 1→4）：

1. Model Selection or Customization
2. Dataset selection or creation（含 synthetic）
3. Configure workload and benchmark
4. 若在目标硬件上满足 SLO → **deploy on vLLM**

Use Cases 示例问题（幻灯）：

- 有 NVIDIA H200 时，该用 Llama 3.1 **8B** 还是 **70B**？
- 要保持服务不掉 SLO，需要多少台服务器？
- Llama 3.1 8B Instruct FP8 还能吃多少流量？
- 我的硬件在违反 SLO 前最大 **RPS** 是多少？

---

## 16. 如何仿真真实工作负载

![How does GuideLLM simulate…](slides/20_pdf_p20.webp)

进入「Workload Simulation」段：部署目标、指标、速率类型、数据集，共同构成可复现的真实负载剖面。

---

## 17. Deployment、Metrics 与 Rate Types

![Deployment & Metrics（OpenAI 兼容）](slides/21_pdf_p21.webp)

![Performance Metrics 列表](slides/22_pdf_p22.webp)

![Simulated Workload Rate Types](slides/23_pdf_p23.webp)

**部署**：支持 **OpenAI-Compatible HTTP** 服务器，例如 **vLLM** 与 **TGI**；欢迎贡献更多后端。幻灯旁注 arXiv：`https://arxiv.org/abs/2407.12391`。

**性能指标**（屏上）：

- RPS、Request Concurrency
- Output Tokens Per Second、Total Tokens Per Second
- Request Latency
- **TTFT**、**ITL**、**TPOT**
- 统计：Mean / Median / Var…；百分位 **p001 到 p999**
- 请求状态：Successful / Incomplete / Error；Requests made
- Token：Prompt / output

指标文档：`https://github.com/neuralmagic/guidellm/blob/main/docs/metrics.md`

**Rate Types**（六种）：

| 类型 | 含义 |
| --- | --- |
| **Sweep** | 跑 synchronous（最小）与 throughput（最大），再在两者之间等间距跑一系列 |
| **Synchronous** | 单流、一次一个请求 |
| **Throughput** | 尽量并行，测服务器最大吞吐 |
| **Constant** | 按用户设定的恒定速率异步发请求 |
| **Poisson** | 按用户设定均值的泊松过程发请求 |
| **Concurrent** | 固定数量的并行请求流 |

---

## 18. Datasets

![Datasets](slides/24_pdf_p24.webp)

数据来源：

- **Hugging Face Datasets**（例：ShareGPT）
- **File-based**
- **In-memory**
- **Synthetic Data**

合成剖面示例（屏上）：

| 场景 | Prompt | Output |
| --- | --- | --- |
| Chat | **512** | **256** |
| RAG | **4096** | **512** |
| Summarization | **1024** | **256** |
| Code Generation | **512** | **512** |

---

## 19. 配置示例：Chat + Sweep

![Configuring Workload Example](slides/25_pdf_p25.webp)

![现场配置页（含聊天提问）](slides/50_live_config_example.webp)

**问题**：「我的 **1×L40** 在满足 SLO 的前提下，最大 **RPS** 是多少？」

**设定（屏上）**：

- Use Case: **Chat**
- Model: **Llama-3.1-8B-Instruct-quantized.w4a16**
- Dataset: **Synthetic**；剖面 **512 prompt / 256 output**
- Rate Type: **Sweep**
- SLO: **TTFT <200ms in 99%**

命令（官方 PDF 文案；路径前缀以各帧屏幕为准，PDF 为 `RedHatAI/...`，部分现场分享帧出现 `NeuralMagic/...`）：

```bash
$ vllm serve RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16

$ guidellm benchmark \
    --target "http://localhost:8000" \
    --rate-type sweep \
    --max-seconds 30 \
    --data "prompt_tokens=512,output_tokens=256"
```

聊天里 **Philip Hayes** 问：能否用 Python API，还是只能 CLI？——后文架构节与问答会回答：**CLI 与 Python API 都支持**。

![运行中的 Sweep：synchronous 正在跑，其余 constant 仍是 pending](slides/26_pdf_p27.webp)

运行进度画面：顶部是同一条 `guidellm benchmark` 命令（`--rate-type sweep`，`prompt_tokens=512,output_tokens=256`）。进度表里 **synchronous** 一行标成 running，后面的 throughput 与多个 `constant@…` 仍是 **(pending)**。这一行当时显示 **Req: 0.0 req/s，0.00s Lat，1.0 Conc，0 Comp，0 Inc，0 Err**，Token 列 **0.0 Tot/s，0.0ms TTFT，0.0ms ITL，0 Prompt，0 Gen**。底部 **Generating... (0/10)**，已用时 **0:00:00**。右侧文字：用前面的 chat 示例来跑 benchmark；生成过程中可以预览进度和生成时间。

---

## 20. 分析与解读结果（Console）

![Outputs：Overall Metadata / per Benchmark / Stats](slides/27_pdf_p28.webp)

![Analyzing results using the Console](slides/28_pdf_p29.webp)

![现场：Using .csv Output for Custom Visualizations，左右两张 Granite 3.1 8B 曲线](slides/49_live_console_analysis.webp)

跑完 Sweep 后，控制台输出三层：

1. **Overall Metadata**（整次 run）
2. **Metadata per Benchmark**（每个 rate）
3. **Benchmark Statistics**（百分位与汇总）

**Overall Metadata（屏上可读数字）**：

- **Duration: 313.5 seconds**
- Profile：`type=sweep`，含 `synchronous`、`throughput` 与多个 `constant@…`
- Worker：`generative_requests_worker`，target `http://localhost:8000`
- Model：`RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16`
- `prompt_tokens=512`，`output_tokens=256`

**解读结论（幻灯正文印出）**：目标 SLO 为 **TTFT <200 ms for 99% of requests** 时，表给出可满足的经验速率 **10.69 RPS**。这是**单节点**经验上限，可用来指导生产水平扩展。

**TTFT p99 对照（屏上表格，柱顶/单元格有数字则照抄）**：

| Benchmark | TTFT p99 (ms) | 与 SLO 关系 |
| --- | --- | --- |
| **constant@10.69** | **156.5** | 仍 < 200 |
| **constant@13.21** | **202.6** | 超过 200 |

因此把 **10.69** 标成「仍满足 p99 TTFT SLO」的关键刻度；下一档 **13.21** 已越线。 再往后 `constant@15.73` 的 TTFT p99 是 **185.6**，低于 200；`constant@18.25` 是 **335.3**，`constant@20.78` 是 **331.8**。同一行上方完整表格的 **Request Per Second** 印着 **10.16**，Concurrency **24.53**（目标刻度名是 `constant@10.69`）。

其它表内可读量级（同页 / 元数据页）：各段 **Duration 30.0 s**；高负载行例如 `constant@20.78` 的 TTFT p99 **331.8**；`throughput` 策略下并发与延迟会飙到很高（例如屏上 throughput 的 Req Latency p99 可达 **23.96** s 量级）——说明「盲目追最大吞吐」与「守住 TTFT SLO」不是同一优化目标。

---

## 21. 其他输出格式与 CSV 可视化

![Output formats](slides/29_pdf_p30.webp)

![Using .csv for custom visualizations](slides/30_pdf_p31.webp)

除控制台外，还支持 **.json / .yaml / .csv** 等。CSV 便于跨硬件配置、跨模型做自定义可视化与对比。

---

## 22. UI Demo：Workload Report 与 SLO 仪表盘

![现场 Workload Report](slides/41_live_ui_workload_report.webp)

![SLO 仪表盘现场画面](slides/42_live_ui_slo_dashboard.webp)

Jenny / Mark 切到 **Workload Report** UI（现场演示，非收尾感谢页）。

**Workload Report（屏上数字）**：

- **MODEL:** `neuralmagic/Qwen2.5-7B-quantized.w8a8`
- **TIME STAMP:** `Aug 12 2024 at 15:48:33`
- **MEAN PROMPT LENGTH:** **128.07 tokens**
- **MEAN GENERATED LENGTH:** **63.95 tokens**
- SERVER：**TARGET** `192.168.4.11`，**TYPE** `vllm`，**PORT** `8000`
- **NUMBER OF BENCHMARKS:** **10**；**RATE TYPE:** `fixed`（切换控件）

**Service Level Objectives 仪表盘（屏上）**：

| 项 | SLO 输入 | Observed（p90） |
| --- | --- | --- |
| **TTFT (ms)** | **200** | **50.16** |
| **TPOT (ms)** | **50** | **23.02** |
| **TIME PER REQUEST (ms)** | **3000** | **1500.93** |
| **THROUGHPUT (TOK/S)** | **2500** | **43.63** |
| **PERCENTILE** | **p90** | — |
| **MAXIMUM RPS PER GPU** | — | **0.67 rps** |

图中四条曲线在横轴右端急剧上升，对应负载升高后延迟恶化；右侧数值旁有达标勾选。底部滑条与 **0.67** 对齐，表示当前分析的 RPS 工作点。

口播强调：UI 让非 CLI 用户也能调 SLO、看「在哪一档 RPS 开始破线」。

---

## 23. 如何信任这些结果

![Accurate Scheduling at Any Scale](slides/31_pdf_p34.webp)

![Every Metric Precisely Measured](slides/32_pdf_p35.webp)

![Auditable, Transparent Benchmarking](slides/33_pdf_p36.webp)

三块信任论点（幻灯）：

1. **Accurate Scheduling at Any Scale**：基准应反映**系统**性能而非框架瓶颈；Python 工具链，兼容常见数据集与 ML 编排。
2. **Every Metric Precisely Measured**：用精确的概率 / 累积分布，而不是只给一个含糊摘要。
3. **Auditable, Transparent Benchmarking**：默认确定性路径，结果可复现、可审计。

Mark 口播补充：调度要在任意规模下仍然准确，否则高 RPS 时测到的是客户端/调度器自己的极限。

---

## 24. Architecture 与可扩展设计

![Architecture Diagram](slides/34_pdf_p38.webp)

![Built to Plug in Anywhere](slides/35_pdf_p39.webp)

![Modular by Design](slides/36_pdf_p40.webp)

![现场 Modular 页 + 聊天提问](slides/44_live_modular_qa_chat.webp)

![What next / extend](slides/37_pdf_p41.webp)

**Built to Plug in Anywhere**：

- 支持 **CLI** 与 **Python API**
- 可嵌进脚本、notebook、流水线（例如部署前自动跑基准）

**Modular by Design**（屏上要点）：

- 用 **DatasetCreator** 扩展数据集（产出 HuggingFace datasets）
- 新建 **SchedulingStrategy** / **Profile**（从 Synchronous 到 Sweep）
- 定制 **Backend**（当前 **OpenAI HTTP**）
- 请求与结果对象基于 **Pydantic**
- 与 **Scheduler** / **Benchmarker** 组合，无需再改核心

示例代码窗可见 `class ProfileReport(BaseModel):` 等字段说明。

扩展用法：从 `guidellm.benchmark` 的 `run_benchmark` 等入口做包装，部署前自动回归。

---

## 25. 谁在用、路线图

![Who’s Using it?（内部 / Red Hat AI）](slides/38_pdf_p42.webp)

![Shout out to Charles Frye / Modal](slides/39_pdf_p43.webp)

![Future Roadmap](slides/40_pdf_p44.webp)

采用：

- 内部 Customer 0
- **Red Hat AI Model Validation** 用 GuideLLM 做基准与可视化，给客户选型与排障
- Neural Magic 时期博客与研究
- Red Hat AI Hugging Face 资源

**Charles Frye（Modal Labs）** 的互动文 **LLM Engineer’s Almanac** 用 GuideLLM 对比推理引擎——后文问答 Charles 本人现身补充。

**Roadmap（屏上）**：

- 多轮聊天、多模态（image / audio，如 Whisper）
- **Automatic saturation detection**
- 性能/成本之外的 **accuracy evaluations**
- **Python backend** 与 vLLM 原生集成
- Standardized deployment scenarios
- **Distributed benchmarking**（跨节点 / 集群，服务 llm-d 类场景）

---

## 26. 问答

![问答开始现场](slides/45_live_qa_open.webp)

![问答中段](slides/46_live_qa_mid.webp)

![Charles / Modal 相关讨论现场](slides/47_live_qa_modal_charles.webp)

![问答后段](slides/48_live_qa_late.webp)

正式 Q&A 约从 **49:54** 开始。下面按主题归纳（口播 + 聊天；专名以屏幕/幻灯纠正）。

### 26.1 SchedulingStrategy 能否挂到第三方应用？

**Malik Haroon Khokhar**（聊天，Modular 页可见）：能否把 schedulingStrategy 链到第三方应用？

**Mark**：可以自实现 SchedulingStrategy——核心是返回「何时调度」的 generator。接入时用 Scheduler：输入包括 backend、scheduling strategy、以及请求数据的 generator。可只接到 Scheduler，也可一直叠到 Benchmarker / Python 入口，做成插件式集成而未必改上游。

### 26.2 新指标（例如每生成 token 的功耗）？

可以扩展 metric 类来插入；精确成本 / 能耗分析在规划中，属于更核心的改动，欢迎贡献。

### 26.3 如何为定制模型生成「好的」测试 prompts？

听众（举手）问：自备数据时，有没有工具帮生成能锻炼定制点的测试集？否则基准只等于提问质量。

**Mark**：GuideLLM 方向之一是刚落地的 **scenarios**——预编码分布与数据集，覆盖标准用例，并尽量从 Hugging Face 上「平均」画像采样；也在收集企业 SLO 输入。更细的定制仍需结合业务数据与（如 disagg prefill 等）场景知识。

### 26.4 Python API vs 仅 CLI

与聊天问题呼应：幻灯明确 **CLI + Python API**；可在 notebook / 流水线调用 `run_benchmark` 一类入口。

### 26.5 与其它压测工具、引擎对比

讨论中提到社区也有其它基准工具；GuideLLM 强调真实分布、调度精度与可扩展后端。有听众问多引擎对比时，**Charles Frye** 分享 Modal 侧经验：也跑过其它引擎；**TensorRT-LLM** 配置痛苦（大量未文档化 flag）；**SGLang** 结果与 vLLM **大致相当**，后续主要跟 vLLM。文章里除了图和数据，还有大量关于如何思考性能工程的文字，适合入门。

### 26.6 SLO 与输出长度

讨论强调：若 SLO 建在 **TTFT / ITL（或 TPOT）** 而不是整段延迟，则输出 token 总数对「是否达标」的影响与「纯吞吐」不同。Charles Frye 分享的 **LLM Engine Advisor** 画面写着：

- I want to serve **Llama 3.1 8B int4** with **any engine**
- I expect on average **512 tokens in / 512 tokens out**
- Clients should receive **the first token** in under **300 ms** **95%** of the time
- I want to see **every benchmarked** configuration

### 26.7 收尾

Saša / Michael：感谢听众坚持近一个半小时；强调 benchmarking「重要，而且我们有几十个人在乎」。下场前有假期休息，之后继续 Office Hours。

---

## 27. 工程经验

1. **先定 SLO，再谈最大 RPS**：同一套 Sweep 里，`throughput` 策略可以冲到很高并发与 token/s，但 **TTFT p99** 可能早已破线。本场用 **TTFT <200 ms @99%** 反查，得到经验档 **10.69 RPS**。
2. **用真实（或按业务标定的合成）长度分布**：Prefill / Decode 对算力与显存带宽的压力不同；ShareGPT、文件集、内存集或 `prompt_tokens=…,output_tokens=…` 都要贴近上线流量。
3. **Rate type 要对题**：Sweep 适合找「从空闲到饱和」的曲线；Constant / Poisson / Concurrent 适合复现特定到达过程。
4. **读表要看百分位，不只看 mean**：决策落在 **p99 TTFT**（本场）或 UI 里的 **p90** 等；mean 漂亮而尾延迟炸裂是常见陷阱。
5. **OpenAI 兼容 HTTP 是当前主路径**：vLLM / TGI 可直接打；新后端通过 Backend 接口扩。
6. **把基准嵌进交付流水线**：Python API + Pydantic 结果对象，适合「部署前自动跑、不通过就挡」。
7. **UI 与 CSV 服务不同角色**：CLI/Console 便于 CI；Workload Report / SLO 仪表盘便于调参叙事；CSV 便于跨硬件拼图。
8. **信任来自调度与可复现**：高负载下若客户端调度失真，测到的不是服务器；默认确定性路径便于审计。
9. **场景库（scenarios）降低「瞎提问」风险**：标准画像可复用，企业仍需补自己的数据与 SLO。
10. **多引擎对比要算工程成本**：本场社区经验里，配置复杂度本身会扭曲「公平比较」；先保证同一负载剖面与同一 SLO 口径。

---

## 28. 数字核对与口播勘误

### 屏幕 / 幻灯数字（正文已采用）

| 项 | 值 |
| --- | --- |
| 场次 | Office Hours **#28** |
| 时长 | **4617.03 s**（约 **1:16:57**） |
| Gartner GenAI 2025 | **$644B** |
| Chatbot SLO | TTFT **≤200ms @99%**；ITL **≤50ms @99%** |
| RAG SLO | TTFT **≤300ms**；ITL **≤100ms**；Request Latency **≤3000ms @99%** |
| 合成 Chat 剖面 | Prompt **512** / Output **256** |
| 示例硬件问题 | **1×L40** 最大 RPS |
| Sweep 段时长 | **`--max-seconds 30`**；表中各段 **30.0 s** |
| 整次 Duration | **313.5 seconds** |
| SLO 反查 RPS | **10.69** |
| `constant@10.69` TTFT p99 | **156.5** ms |
| `constant@13.21` TTFT p99 | **202.6** ms |
| UI TTFT / TPOT / TPR / Throughput observed | **50.16** / **23.02** / **1500.93** / **43.63** |
| UI MAX RPS PER GPU | **0.67** |
| UI mean prompt / generated | **128.07** / **63.95** tokens |

### 口播 / ASR 勘误

| ASR 常见写法 | 宜读作 |
| --- | --- |
| VLM / BLM / KLM | **vLLM** / **GuideLLM** |
| guide LLM / guidem / Guidelations | **GuideLLM** |
| Sasha Zelandrich | **Saša Zelenović** |
| Michael Goyen / Going | **Michael Goin** |
| Mark Curitz | **Mark Kurtz** |
| Neuromagic | **Neural Magic** |
| LLMD / LMD | **llm-d** |
| Tensor TLM | **TensorRT-LLM** |
| SG lang | **SGLang** |
| Otter notes | 会议转写 / 聊天记录（口播玩笑） |
| auler / baseul | **Scheduler** / base scheduler |

### 其它

- 配置示例模型仓库前缀：课件为 **`RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w4a16`**；部分现场帧出现 **`NeuralMagic/...`** 的同源量化模型命名。

---

## 29. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=crwoAti-mOI |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 幻灯 | https://docs.google.com/presentation/d/1oeWn2CCCUdQ80KOFp6RORhViM9GE0g6wxPOC1koIx0I |
| GuideLLM | https://github.com/neuralmagic/guidellm |
| GuideLLM metrics 文档 | https://github.com/neuralmagic/guidellm/blob/main/docs/metrics.md |
| vLLM | https://github.com/vllm-project/vllm |
| 相关 arXiv（幻灯） | https://arxiv.org/abs/2407.12391 |
| Gartner 新闻稿 | https://www.gartner.com/en/newsroom/press-releases/2025-03-31-gartner-forecasts-worldwide-genai-spending-to-reach-644-billion-in-2025 |
| Office Hours 报名 | https://red.ht/office-hours |

---

## 30. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–03:58 | Saša 开场、嘉宾介绍、Welcome、地理点名 |
| 03:58–16:08 | Michael：无新 release、博客、llm-d、About vLLM / Red Hat 贡献 |
| 16:08–23:43 | Jenny / Mark：痛点、SLO、真实数据、GuideLLM mission |
| 23:43–35:16 | 负载仿真、指标、Rate Types、数据集、Chat 配置示例 |
| 35:16–37:30 | Console 结果与 **10.69 RPS** 解读 |
| 37:30–42:44 | 输出格式、UI、可信性、架构与模块化 |
| 42:44–49:54 | 用户、Modal 文章、路线图 |
| 49:54–结束 | 社区问答与收尾 |
