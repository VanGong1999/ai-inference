# vLLM Office Hours #37｜InferenceMAX & vLLM（2025-11-13）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场与日程、**Michael Goin** 的 vLLM 近两周更新（Zurich Meetup、**Sleep Mode**、Semantic Router LoRA、MiniMax / Kimi、Cohere SHM IPC、GitHub **Octoverse 2025**、与 **TorchTitan** 的 bitwise on-policy RL），以及 **SemiAnalysis** 的 **Kimbo Chen / Cam Quilici** 专题：**InferenceMAX** 动机与方法论、架构（GitHub Actions）、**vLLM 0.10.2 → 0.11.0** 在 H100 / H200 上的 Pareto / 成本 / 功耗曲线、前端 demo 与全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #37] InferenceMAX & vLLM - November 13, 2025** |
| 视频 | https://www.youtube.com/watch?v=kK6Ta4OZiJE |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 24** 集） |
| 时长 | **约 54:26**（本地 `ffprobe` **3266.28 s**） |
| 上传 / 场次 | 场次日期 **November 13, 2025**；频道 **Red Hat**（页面约 **902** views / **9** likes，以打开时为准） |
| 主持 / 更新 | **Saša Zelenović**（Principal PMM, Red Hat）；**Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Kimbo Chen**（Member of Technical Staff, SemiAnalysis）；**Cam Quilici**（Member of Technical Staff, SemiAnalysis；屏幕名常写作 Cameron Quilici） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1DQDA_c8x89BLoYEn_rZt0IQi-4SGLHJR7m8oidtln0Q)（导出 PDF **33** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| InferenceMAX | 仪表盘 https://inferencemax.ai · 仓库 https://github.com/InferenceMAX/InferenceMAX |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 03:00 | What's new in the community |
| 18:07 | InferenceMAX deep dive |
| 41:35 | InferenceMAX UI demo |
| 44:20 | Q&A |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en` / `en-orig`，已转 `srt`；另以 timedtext **srv3** 交叉核对）。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**InferenceMAX**→inference max / entrance max / input max、**gpt-oss**→GPOSS / GPTOSS、**DeepSeek-R1**→DeepSec / DPC / DeepSseek、**SemiAnalysis**→semi analysis / SIM analysis / salesmanis、**NemotronH**→Neatron H、**NeurIPS**→Ner、**Mistral**→Mistrol / mission roll、**Qwen**→Quen、**Kimbo**→Kim、**Saša**→Sasha、**FULL_AND_PIECEWISE**→full and peacewise 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。UI demo / Q&A 取自源视频 **640×360** 全幅帧放大到 **1920×1080**（右侧保留讲者摄像头小窗，未裁窄）。未用结尾「Thank you / see you in two weeks」收尾页充当问答截图。

---

## 目录

1. [开场、嘉宾与后续场次](#1-开场嘉宾与后续场次)
2. [Zurich Meetup 与 vLLM 生态速览](#2-zurich-meetup-与-vllm-生态速览)
3. [Sleep Mode：零重载模型切换](#3-sleep-mode零重载模型切换)
4. [Semantic Router、Agent 模型、Cohere SHM、Octoverse](#4-semantic-routeragent-模型cohere-shmoctoverse)
5. [Bitwise Consistent On-Policy RL（vLLM × TorchTitan）](#5-bitwise-consistent-on-policy-rlvllm--torchtitan)
6. [专题交接：InferenceMAX 是什么](#6-专题交接inferencemax-是什么)
7. [吞吐—延迟权衡与 Pareto 前沿](#7-吞吐延迟权衡与-pareto-前沿)
8. [基准方法论](#8-基准方法论)
9. [与开源协同：镜像、默认配置、Warmup PR](#9-与开源协同镜像默认配置warmup-pr)
10. [InferenceMAX 架构：GitHub Actions 全量扫描](#10-inferencemax-架构github-actions-全量扫描)
11. [结果：vLLM 0.10.2 vs 0.11.0（H100 / H200）](#11-结果vllm-0102-vs-0110h100--h200)
12. [前端路线图与贡献号召](#12-前端路线图与贡献号召)
13. [Live demo：inferencemax.ai 仪表盘](#13-live-demoinferencemaxai-仪表盘)
14. [Q&A 全记录](#14-qa-全记录)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)
17. [本场关键链接速查](#17-本场关键链接速查)
18. [附录：本场时间线](#18-附录本场时间线)

---

## 1. 开场、嘉宾与后续场次

![标题页：Office Hours 37 与四位嘉宾](slides/01_title.webp)

**Saša** 开场：欢迎来到第 **37** 场 Office Hours；熟悉面孔与新人同样欢迎，**任何问题都可以问**。本场嘉宾来自 **SemiAnalysis** 的 **Kimbo** 与 **Cam**，专题是 **InferenceMAX**——在 X / Twitter 上关于 AI 基准争论很热闹时，这个开源连续基准项目试图把讨论拉回可复现的数据。同场还有常驻的 **Michael Goin**。

开场寒暄：Michael 刚从波士顿向西经亚洲飞到欧洲再回波士顿「证明地球是圆的」。两人回顾近期 Meetup：

- **Zurich**：现场约 **290** 人（幻灯片）/ 口播「almost **300**」；**第一次英文直播**；有 **Mistral AI** 关于 **RL pipeline** 与 **P/D disaggregated serving** 的分享（均用 vLLM 做推理侧）。
- **中国**（前一周）：口播约 **41,000** 人线上、**315** 个现场座位——强调中国社区依然很强。

![近两周更新与后续 Office Hours 一览](slides/02_whats_new_upcoming.webp)

幻灯片左侧 **vLLM Project Update** 提纲：

- **LMCache** office hours 上线（同日撞档，因旅行改期；幻灯片有报名链接）；
- 即将 Meetup：**Hyderabad、Paris、Bangkok、Malaysia、San Diego @ NeurIPS**；
- **Model Switching with vLLM Sleep Mode**；
- **Semantic Routing with Extensible LoRA**；
- **MiniMax and Kimi** 发布；
- **Shared Memory IPC Caching**（Cohere）；
- **Bitwise Consistent On-Policy RL**。

右侧 **Upcoming**：

| 日期 | 场次 |
| --- | --- |
| **TODAY** | **InferenceMAX** |
| **Nov. 20** | Break（美国 Thanksgiving 相关休息） |
| **Dec 4** | Optimizing the **NemotronH** Architecture in vLLM（NVIDIA 团队） |
| **Dec 18** | Intro to the **Speculators** library in vLLM（幻灯片写 “Into to…”，口播称库已上线、官方公告「今天或下周」） |

报名入口见幻灯片 “Register for all sessions here / View previous recordings here”。

---

## 2. Zurich Meetup 与 vLLM 生态速览

![Zurich Meetup：290 人现场与录播入口](slides/03_zurich_meetup.webp)

Michael：本场**没有**新的 vLLM 正式版可讲——**Xformers** 成了发布 blocker，希望「稍后今天」能放出，细节留到下一场 Office Hours。先补 Meetup 与生态介绍。

Zurich 要点（屏幕 + 口播）：

- **290** people joined in person；First live stream in English；
- 议程含 Red Hat、IBM、**Mistral**（两场：RL pipeline；生产级 P/D disagg）；
- 全程有录像，强烈建议看 Mistral 两场。

![What is vLLM：安装两行与生态数字](slides/04_what_is_vllm.webp)

屏幕文案：

- 定位：**The fastest growing de-facto standard in open source model serving**；
- 仓库：`https://github.com/vllm-project/vllm`；
- 上手两行：  
  `$ uv pip install vllm --torch-backend=auto`  
  `$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`；
- 指标卡：**Millions of Weekly Downloads** · **>1700 Contributors** · **>20 Sponsors**；
- **Broad Model Support（>100 arches）**：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere 等；
- **Wide Hardware Support**：CUDA · ROCm · Gaudi/XPU · TPU · Neuron · Ascend · CPU。

口播补充（以屏幕为准优先）：Apache **2.0**；GitHub stars 口播「over **60,000**」；每月约 **800+** PR、尽量多合；硬件合作覆盖 AMD、Intel、Google、AWS、Huawei Ascend、Meta、Rebellions 等。

---

## 3. Sleep Mode：零重载模型切换

![Sleep Mode 博客页：时间线对比与 90% VRAM 卡通](slides/05_sleep_mode.webp)

博客：`https://blog.vllm.ai/2025/10/26/sleep-mode.html`。

屏幕配置条：

- **Model A**：`Qwen3-235B-A22B-Instruct-2507-FP8`（**TP=4**）
- **Model B**：`Qwen3-Coder-30B-A3B-Instruct`（**TP=1**）
- **GPU: A100** · **vLLM 0.11.0** · **Sleep Level: 1** · **Compilation: cudagraph_mode: FULL_AND_PIECEWISE**

左侧卡通（屏幕）：Sleep 时 VRAM 条约 **10%**，气泡 **“Shhh... freeing up 90% VRAM!”**；Wake 时约 **90%**，**“Ready for the next prompt!”**。

时间轴（屏幕横轴 **0–400+ Time (seconds)**；图例含 A/B Load、Wake、Sleep、Prompt）：

- **WITH Sleep Mode (L1)**：先各自 Load，之后用短条 **Wake / Sleep / Prompt** 快速来回切换，总墙钟明显短于下方；
- **WITHOUT Sleep Mode**：每次切换都再次出现完整 **A Load / B Load** 长条，总时间轴延伸到约 **450 s** 量级（以屏幕刻度为准）。

工程含义：Sleep Mode 最初为 **共置 RL / 训练** 腾显存设计，但同样适用于「同一批 GPU 上服务很多业务模型」——权重卸到 CPU、进程不杀、切换远快于整服重启。Michael 点名还有并行化等加速空间，欢迎贡献。

---

## 4. Semantic Router、Agent 模型、Cohere SHM、Octoverse

![Semantic Router：Parallel LoRA 与 4× Flash Attention](slides/06_semantic_router_lora.webp)

博客：`https://blog.vllm.ai/2025/10/27/semantic-router-modular.html`。

屏幕 **New in vLLM Semantic Router**：

- **Parallel LoRA execution**
- **Lock-free concurrency with OnceLock**
- **Flash Attention for 4× faster inference**
- **Rust × Go FFI for cloud-native ML**

口播：Semantic Router 可按语义把请求导向不同模型 / 适配器；本篇重点是 **可扩展 LoRA** 与并发路径，让路由侧更接近生产云原生栈。

![SOTA 开源 Agent 模型与 interleaved thinking](slides/07_agent_models_interleaved.webp)

文档入口：`https://docs.vllm.ai/en/latest/features/interleaved_thinking`。

屏幕拼贴（以屏幕为准）：

- 祝贺 **MiniMax-M2**：**Day-0** 支持；面向高级 coding / agentic；官方称约 **8% Claude Sonnet** 价格、约 **2×** 更快等营销数字印在推文卡上；
- **Kimi K2 Thinking**：与 Moonshot 合作的 **Day-0**；口播 / 卡片写 **1T params / 32B active**；卡片印 **HLE 44.9%**、**BrowseComp 60.2%**、可执行约 **200–300** 次顺序 tool calls 等（均为屏幕营销数字，非本场实测）；
- 提及前端 PR：**`[Frontend] supports interleaved thinking #28531`**。

![Cohere Shared Memory IPC Caching](slides/08_cohere_shm_ipc.webp)

链接：`https://cohere.com/blog/making-data-transfer-in-llm-systems-faster-leaner-and-more-scalable`。

口播：Cohere 在 vLLM 里做 **共享内存 IPC**，加速 LLM 系统内数据搬运，让传输更瘦、更可扩展——属于「引擎外但紧贴引擎」的生产优化文章。

![GitHub Octoverse 2025：vLLM 贡献者榜第一](slides/09_octoverse_2025.webp)

入口：`gh.io/octoverse`。

屏幕表格 **Top OSS by contributors**（节选，以屏幕为准）：

| Rank | Repository | Short description |
| --- | --- | --- |
| **1** | **vllm-project/vllm** | High-throughput LLM inference engine |
| 2 | microsoft/vscode | Widely used open source code editor |
| 3 | openai/codex | Lightweight coding agent that runs in the terminal |
| 4 | huggingface/transformers | Core library for model loading & fine-tuning |
| 5 | godotengine/godot | Game engine for 2D/3D development |

口播：报告把 vLLM 点名为当年增长最快的开源 AI 项目之一；与 ollama、transformers 等同属 AI 基础设施阵营。

---

## 5. Bitwise Consistent On-Policy RL（vLLM × TorchTitan）

![Bitwise RL 博客：KL=0 与三步清单](slides/10_bitwise_rl_torchtitan.webp)

博客：`https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html`  
开源示例：`https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/deterministic_vllm_rl`

核心论点：仅让 vLLM **batch-invariant**（同一序列不因 batching 变输出）不够——训练侧 forward 仍可能与 sampler 数值不一致，RL 会放大 mismatch。

屏幕三步：

1. 打开 vLLM **batch-invariant**；
2. 训练 forward 使用与推理**相同 kernels**；
3. 在 PyTorch 里补 **custom backward**。

验证（屏幕）：**Qwen3 1.7B + GSM8K**：

- **batch_inv ON（bitwise exact）→ KL=0.0**，收敛更快、奖励更高；
- **batch_inv OFF** → 奖励更低、更不稳；
- 终端卡印：**vLLM-TorchTitan bitwise determinism verified: 100 tokens match exactly**；以及 `Processed prompts: 100%`、示例 `input: 2458.55 toks/s, output: 3770.77 toks/s` 等运行日志数字（以屏幕为准）。

屏幕 Next 列表含：**Unified model code** · **torch.compile support** · **Perf tuning（current bitwise RL +2.4x slower）** · **Broader model + op coverage**。

Michael：这是「开源训练栈 + vLLM」第一次把 on-policy RL 做到 **bitwise exact**；当前为正确性付出约 **2.4×** 变慢，后续要统一模型代码并做性能。

随后进入专题页。

![专题主持人：Kimbo Chen 与 Cam Quilici](slides/11_special_topic_hosts.webp)

---

## 6. 专题交接：InferenceMAX 是什么

![“A Good Benchmark (Sir)”：四问题与四对策](slides/12_good_benchmark.webp)

Kimbo 自我介绍：SemiAnalysis 工程师；副标题梗来自社区对「好基准」的玩笑（屏幕：**InferenceMAX - “A Good Benchmark (Sir)”**）。

一句话：**LLM inference benchmark — Real-time, practical, cutting-edge, open**。

| Problem（屏幕） | InferenceMAX（屏幕） |
| --- | --- |
| Fail to measure changes across SW versions | **Continuous updates**，展示随时间改进 |
| Impractical to replicate the setup | 使用 **OSS**（如 **vLLM**）与合理配置 |
| Can't keep up with state-of-the-art | 基准覆盖 **SoTA** 技术，例如 **Disagg PD** |
| Complicated and opaque rules | **Transparent**，易本地复现 |

口播补强：

- AI 软件节奏常是 **双周～月**，旧基准很快过时 → InferenceMAX 做 **近乎 nightly** 的连续更新；
- 配置可直接拿走跑；正在跟进 **P/D disaggregation**、大规模 **expert parallelism** 等；
- 代码公开，规则不玩黑箱。

![Unique Features：吞吐/延迟曲线与 TCO、功耗](slides/13_unique_features.webp)

屏幕列表：

- **Throughput (tok/s)** 与 **latency (s)** 全曲线；
- 额外指标：**Interactivity (tok/s/user)** · **TCO ($/tok)** · **Power (tok/MW)** · **MFU (soon)** · **TFLOPs (soon)**；
- 行业模型参考：`sales@semianalysis.com` · SemiAnalysis Data Center Industry Model · SemiAnalysis AI Cloud TCO Model。

---

## 7. 吞吐—延迟权衡与 Pareto 前沿

![公交车 vs 跑车：吞吐—交互性曲线](slides/14_throughput_latency_tradeoff.webp)

内嵌图标题：**Token Throughput per GPU vs. Interactivity**（SemiAnalysis 水印）。

- **Y**：Token Throughput per GPU（**tok/s/gpu**），刻度至约 **10,000**；
- **X**：Interactivity（**tok/s/user**），刻度至约 **225**；
- 曲线左上高吞吐 / 低交互 → 右下低吞吐 / 高交互；点旁有小数字（如 **1, 2, 4, 8, 16…**，表示 concurrency / 配置档，以屏幕为准）。

表格（屏幕）：

| 类别 | 特征 | 类比 |
| --- | --- | --- |
| **High Throughput** | Low Cost ✅，Worse UX ❌ | **Bus** |
| **Low Latency** | Better UX ✅，High Cost ❌ | **Sports Car** |

口播：高吞吐靠更大 batch，GPU 矩阵算得更「满」但单用户更慢；低延迟像跑车——体验好、单位成本高。ChatGPT / Claude「回得慢」往往落在曲线左侧体验区。

![Pareto Optimal：吞吐—延迟与吞吐—交互两图](slides/15_pareto_frontier.webp)

左图 **Throughput vs Latency**：红段标 **Pareto Optimal**；绿点区「Worse Throughput, Better Latency」；蓝点区「Better Throughput, Worse Latency」。  
右图 **Throughput vs Interactivity**：红段同样是前沿；左上「Better Throughput, Worse Interactivity」；右下「Worse Throughput, Better Interactivity」。

要点：单点数字没有全曲线有用——要看你落在前沿的哪一段。

---

## 8. 基准方法论

![Benchmark Methodology：随机 token、稳态、random range ratio](slides/16_benchmark_methodology.webp)

三条原则（屏幕 + 口播）：

1. **Minimize dataset dependency**  
   - 请求用 **random tokens**；  
   - **关闭 prefix caching**（命中率强依赖业务分布，会扭曲横向对比）。

2. **Measure steady-state**  
   - **不要**动态请求率（口播对比常见 Poisson 到达）；改为 **infinite request rate + max concurrency**（一次倒进请求池，但并发封顶）；  
   - **num prompts 随 max concurrency 放大**——例：concurrency **32** 时 prompts 约 **320**（**10×**），保证每档有足够迭代进稳态；  
   - **Extensive warmup (soon)**。

3. **Simulate real-world length distribution**  
   - 用 vLLM benchmark 的 **`random_range_ratio`** 让 ISL/OSL 在范围内抖动，而不是固定长度。

Kimbo：benchmark serving 脚本大量基于 **vLLM** 自带脚本，致谢上游。

---

## 9. 与开源协同：镜像、默认配置、Warmup PR

![Thrives with Open-Source：Docker、defaults、PR #26943](slides/17_thrives_opensource.webp)

屏幕：

- We benchmark OSS and improve the default user experience.
- **Official Docker images**（少用 vendor 专用魔改镜像）；
- **Reduced server configuration flags / env vars** → 改善 defaults、写 **serving recipes**；
- **Upstreaming improvements**：**Warmup: vLLM PR #26943**。

口播锋芒：

- 推动 **AMD** 等把代码 **upstream 回 vLLM**，希望官方镜像覆盖更多硬件；
- 批评有的 AMD 配置「**200** 个环境变量」把默认体验「屠杀」掉——不可持续；
- 已与 vLLM / NVIDIA 推 serving recipes；warmup 已作为第一步回馈社区。

交接给 **Cam** 讲架构。

---

## 10. InferenceMAX 架构：GitHub Actions 全量扫描

![架构图：Full Sweep Scheduler → Matrix → Benchmark Template](slides/18_architecture_excalidraw.webp)

屏幕要点：

- 顶层 workflow 如 **“Full Sweep Scheduler”**（图上分 **1k1k / 1k8k / 8k1k** 三路）；
- 读 **config**（模型、硬件、并行、精度、框架等）；
- 每模型一个 job，生成 JSON specs → **Benchmark Template (bmk)**；
- bmk 在对应硬件 runner（图示含 **H100** 等）执行；**GHA** 调度；
- 结果收集后作为 **GitHub artifacts** 上传；
- 另有 **Excalidraw Link** 可看可编辑图。

口播关键设计原因：**GitHub Actions 单 workflow 约 500 jobs 上限**，所以按 ISL/OSL 拆成三个 Full Sweep。模型侧目前主要 **DeepSeek-R1** 与 **gpt-oss**；用 **matrix strategy** 铺 concurrency、TP、以及 DeepSeek 上的 **DP attention** 等。最终聚合到 **inferencemax.ai**。

（讲解中途 Cam 短暂离席，Kimbo 代讲完本页。）

![真实 GHA 运行页截图](slides/19_gha_workflow_screenshot.webp)

屏幕可见：

- 运行者 / 状态条示例：**Success · 4h 35m 22s**（以该次运行为准）；
- `full-sweep-1k1k-scheduler.yml`；
- Matrix 行如 **gb200 1k1k sweep**、**dsr1 1k1k**、**gptoss 1k1k**；jobs completed 计数（OCR 可见如 **3 / 71 / 124 jobs completed** 等，以屏幕为准）；
- 链接：`https://github.com/InferenceMAX/InferenceMAX/actions/runs/19281944547`。

Cam：当前 **GB200** 仍有点「二等公民」；路线图要把 **multi-node**（含 PD disagg、wide EP）做成一等公民。

---

## 11. 结果：vLLM 0.10.2 vs 0.11.0（H100 / H200）

统一图例（多页重复）：**蓝 = 2025-10-05 / vLLM 0.10.2**，**红 = 2025-11-09 / vLLM 0.11.0**；模型条 **gpt-oss 120B · FP4**；来源 **SemiAnalysis InferenceMAX™**。点旁小数字为 concurrency 档。

### 11.1 H100 · 1K/1K

![H100 1k1k：Throughput vs Interactivity](slides/20_gptoss_1k1k_h100_throughput.webp)

- 内标题：**Token Throughput per GPU vs. Interactivity**；
- **Y**：tok/s/gpu，刻度至约 **4.5k**（可见标注约 **4k / 3.8k / 3k / 2.8k / 2k / 1.8k / 1k / 500**）；
- **X**：Interactivity tok/s/user，约 **40–240**；
- 红线整体高于蓝线——**0.11.0 全曲线抬升**。

![H100 1k1k：Cost per Million Tokens vs Interactivity](slides/21_gptoss_1k1k_h100_cost.webp)

- 内标题：**Cost per Million Tokens (Owning - Hyperscaler) vs. Interactivity**；
- 屏幕印 **TCO $/GPU/hr: H100: 1.3**；  
  Source: **SemiAnalysis Market August 2025 Pricing Surveys & AI Cloud TCO Model**；
- **Y**：$/百万 token（刻度约 **0–2**）；**X**：约 **40–240** tok/s/user；
- 同交互性下红线更低 → **升级软件也让推理更便宜**（口播原话方向）。

![H100 1k1k：Throughput vs End-to-end Latency](slides/22_gptoss_1k1k_h100_latency.webp)

- **Y**：tok/s/gpu 至约 **4.5k**；**X**：End-to-end Latency **(s)**，约 **3–17**；
- 红线在相同延迟下吞吐更高 / 曲线更优。

### 11.2 H100 · 8K/1K

![H100 8k1k：Throughput vs Interactivity](slides/23_gptoss_8k1k_h100_throughput.webp)

- 配置条：**8K / 1K**；Y 至约 **11k**；X 约 **20–220**；红线仍全面更好。

![H100 8k1k：Throughput per All-in Utility MW](slides/24_gptoss_8k1k_h100_power.webp)

- 内标题：**Token Throughput per All-in Utility MW vs. Interactivity**；
- 屏幕印 **All-in Power/GPU: H100: 1.73 kW**；Source: **SemiAnalysis Datacenter Industry Model**；
- Y 为 tok / MW 量级（OCR 可见 **M** 级刻度如约 **0.5M–6.5M**）；红线更高 → **更省电**。

![H100 8k1k：Throughput vs E2E Latency](slides/25_gptoss_8k1k_h100_latency.webp)

- X 延迟轴约到 **30 s**；Y 至约 **11k**；版本升级同样清晰。

### 11.3 H200

![H200 1k1k：Throughput vs Interactivity](slides/26_gptoss_1k1k_h200_throughput.webp)

Cam：H200 上提升「没 H100 那么夸张」，但在**低交互性**区仍有可见改进。

![H200 8k1k：Throughput vs Interactivity](slides/27_gptoss_8k1k_h200_throughput.webp)

- Y 至约 **18k**；8K 输入下改进更明显。

![H200 8k1k：Throughput vs E2E Latency](slides/28_gptoss_8k1k_h200_more.webp)

- Y 轴刻度印着 **0、2k、4k、6k、8k、10k、12k、14k、16k、18k**；X 轴 **End-to-end Latency (s)** 刻度印到 **45**。
- 红线（**2025-11-09 / vLLM 0.11.0**）最高点在 **16k** 横线下方一点，落在 14k–16k 区间的上半部；该点旁印着小数字 **1**。
- 蓝线（**2025-10-05 / vLLM 0.10.2**）最右端略高于 **12k** 横线；该处点旁并排印着 **1** 和 **1**。
- 点旁小数字是 **concurrency 档**，不是该点的 tok/s。图上**没有**给每个散点印吞吐量数值，所以这里只记录轴刻度和点旁印出的 concurrency。

**读图纪律**：这些曲线比较的是**同一硬件、同一模型、不同软件日期**；Y 轴可能是 **tok/s/gpu**、**$/M tokens** 或 **tok/MW**——**不要把 Acceptance Rate、墙钟量化时间误当成推理加速比**。点旁整数是 concurrency 档，不是加速倍数。

---

## 12. 前端路线图与贡献号召

![New and Improved Site Upcoming](slides/29_site_upcoming.webp)

即将支持：

- **Historical data comparison**（单 GPU 跨日期）；
- **Date selection**（看历史全部点）；
- **High-resolution graph exporting**；
- 更多；欢迎开 issue 提前端需求；
- 口播：前端也计划开源。

![Please Contribute：仓库与 Star](slides/30_please_contribute.webp)

- InferenceMAX **完全开源**；大量 issue 求外部贡献；请 **star**。  
- 屏幕梗图：**“Will work for GITHUB STARS”** + Star 按钮。

![InferenceMAX ❤ vLLM](slides/31_inferencemax_loves_vllm.webp)

情感页：强调与 vLLM 的共生——基准用开源引擎，改进再回流。

![Get involved with the vLLM Community](slides/32_get_involved.webp)

贡献 PR / 评 RFC、反馈 Office Hours、加 Developer Slack、加入 Red Hat vLLM 招聘。

---

## 13. Live demo：inferencemax.ai 仪表盘

源视频仅 **360p**，下列帧为 **640×360 → 1920×1080** 整帧放大，右侧保留 **Cam** 摄像头。

![Demo：仪表盘与指标切换](slides/33_demo_dashboard_metrics.webp)

![Demo：Y 轴可选 Power / TCO 等](slides/34_demo_yaxis_power_mw.webp)

![Demo：GPU Reliability Over the Last 10 Days](slides/35_demo_custom_price.webp)

![Demo：近 10 日 GPU Reliability / Success Rate](slides/36_demo_reliability.webp)

![Demo：Custom GPU Costs 面板](slides/37_demo_dashboard_more.webp)

Cam 现场操作要点（以口播为准；预览页功能与生产站不完全一致）：

1. 选模型：当前生产站可选 **gpt-oss** 或 **DeepSeek-R1**；  
2. 选 **ISL / OSL**；DeepSeek 等可选多种 **precision**；  
3. **Y 轴指标**可切换：Token Throughput per GPU、**Token Throughput per All-in Utility MW**、多种 **Cost per Million Tokens**（Hyperscaler owning / Neocloud owning / 3-year rental / **Custom**）；  
4. 可手填 **$/GPU/hour**。这一帧的 **Custom GPU Costs** 面板印着（以屏幕为准）：

| GPU | $/GPU/hr |
| --- | --- |
| B200 | **3.6** |
| H200 | **1.8** |
| MI355X | **300** |
| MI300X | **1.55** |
| H100 | **1.3** |
| MI325X | **1.6** |

面板说明：这些值用于计算 custom cost metrics。**MI355X = 300** 是演示里故意填的夸张时价，曲线因此显得很贵。该帧 Run Date：**11/11/2025, 00:19:33 UTC**；模型 **gpt-oss 120B**，**1k / 1k**，精度 **FP4**；Y 轴选的是 **Cost per Million Tokens (Custom User Values)**。  
5. X 轴可切 **Interactivity** 等；  
6. **Reliability** 图标题是 **GPU Reliability Over the Last 10 Days**，纵轴是每个 SKU 近 10 日 **成功跑完的比例（Success Rate %）**。这是完成率，**不是**吞吐加速比，也不是 Acceptance Rate。

Cam：幻灯片里的跨日期对比是**新前端预览**；当时生产站还不能做日期对比。

---

## 14. Q&A 全记录

![Q&A 进行时的全幅画面：共享屏幕停在 Please Contribute 页](slides/38_qa_speakers.webp)

![Q&A 讨论画面：共享屏幕仍是 Please Contribute 页，右侧摄像头换人](slides/39_qa_discussion.webp)

这两张是问答进行时的全幅 Meet 画面。共享屏幕是 **Please Contribute!** 页（卡通牌子写 **Will work for GITHUB STARS**），不是结尾 Thank you 页。

### Q1：这么多 use case（多模态、agent…）时，用户怎么判断「这张图」是否贴自己的场景？版本变好时能否解释**为什么**？

**Cam**：0.10.2→0.11.0 的提升里，**cudagraph `FULL_AND_PIECEWISE` 成为默认**可能是最大单项，但**解释不了全部**——尤其对纯吞吐场景帮助有限；单次 release 常有**数百 commits**。

**Michael**：更关键的是观察**软件是否在各类硬件上持续变好**——例如未来若能看到 H100 几乎不动、而 **B200** 在一段时间里快了 **50% / 70%**（口播举例量级），对「该不该买新卡、开源栈是否吃得下新硬件」极有价值。纸面带宽/算力的代际差距，真实负载上往往吃不满，InferenceMAX 这类连续基准有助于衡量**生态就绪度**。

### Q2：企业如何把曲线映射到自己的 workload？Poisson / 长度分布从哪来？

**Cam** 用三种 ISL/OSL 直觉对齐：

| 场景 | 典型直觉 |
| --- | --- |
| **1K / 1K** | 普通 chat |
| **8K / 1K** | 长上下文输入：coding / summarization |
| **1K / 8K** | 短问长答：reasoning / agentic |

再在曲线上选目标 **interactivity**：少用户要极致响应 → 靠右；要堆用户 → 靠左。

**Kimbo**：细节很多，这些数是**粗基线**。  
**Michael**：优化侧更爱**确定性基准**；真实分布 vs 可复现对比永远有张力。

### Q3（Chris）：Piecewise CUDA Graphs 到底是什么？

**Michael**：

- 早期 **vLLM V1** 在 attention 等区域做 **piecewise cudagraph**，跳过不兼容 op，方便自定义 attention；  
- 但对**低延迟**不友好；  
- 现在支持把分段图再组合，默认接近 **FULL_AND_PIECEWISE**——按需要在延迟最优与吞吐最优之间调度。

### 收尾

感谢 SemiAnalysis；欢迎加 Slack、贡献 SIG（multimodal / speculative decoding / tool calling…）。  
**Saša** 个人招聘：Red Hat 在建 **AI developer evangelism / advocacy** 团队。口播说可以联系她，自动字幕写成 “sassa hat.com”，**屏幕上没有印出这个邮箱**；她同时说可以在 **vLLM Slack** 找到她。

---

## 15. 工程经验

1. **基准要跟软件同频**：双周发版的引擎配「一年一测」的报告会迅速失真；**nightly / continuous** 才能回答「0.10.2→0.11.0 到底有没有变好」。  
2. **只报单点 TPS 不够**：必须给 **吞吐—交互性 / 吞吐—延迟** 全曲线，并标出 **Pareto** 段；业务先选 ISL/OSL 场景，再选曲线位置。  
3. **指标卡要读标签**：同一套点可以画成 tok/s/gpu、$/M tokens、tok/MW；**Success Rate / Reliability** 是跑通率，不是加速比。  
4. **可复现优先于花哨数据集**：random tokens、关 prefix cache、固定 max concurrency + 放大 prompt 数，换来跨硬件/跨版本的可比性；真实 trace 另做专题。  
5. **基准方应回流 defaults**：官方镜像、少 env、serving recipes、warmup PR（**#26943**）比私有 pot 镜像更能抬高「默认用户体验」。  
6. **CI 有配额就要拆工作流**：GHA ~**500 jobs/workflow** → 按 **1k1k / 1k8k / 8k1k** 拆 Full Sweep；多机 PD/EP 要尽早一等公民化。  
7. **Sleep Mode** 把「多模型共享 GPU」从杀进程重载变成 sleep/wake；时间轴上 Load 长条被短 Wake/Sleep 替代，墙钟从数百秒量级明显缩短（以屏幕 **0–400+s** 对比为准）。  
8. **RL 数值一致性**：batch-invariant sampler + 训练同 kernel + custom backward，才能把 **KL 压到 0**；正确性阶段可接受约 **+2.4×** 变慢，再谈统一模型代码与 compile。  
9. **读 Octoverse 类榜单时**：贡献者/增长榜反映社区热度，不直接等于单卡吞吐——要和 InferenceMAX 曲线一起看。

---

## 16. 数字核对与口播勘误

| 类型 | 口播 / ASR | 屏幕或权威写法 |
| --- | --- | --- |
| 引擎名 | VLM / BLM | **vLLM** |
| 项目名 | inference max / entrance max / input max / infrance max | **InferenceMAX** |
| 模型 | GPOSS / GPTOSS / gpt-4o 128B（模糊帧臆测） | **gpt-oss 120B**（幻灯配置条） |
| 模型 | DeepSec / DPC / DeepSseek R1 | **DeepSeek-R1** |
| 公司 | SIM analysis / salesmanis.com | **SemiAnalysis**；邮箱 **sales@semianalysis.com** |
| 架构专题 | Neatron H | **NemotronH** |
| 会议 | Ner | **NeurIPS** |
| 厂商演讲 | Mistrol / mission roll | **Mistral** |
| 模型名 | Quen 3 | **Qwen3** |
| CUDA Graph | full and peacewise / pie-wise | **FULL_AND_PIECEWISE** / **piecewise** |
| 人名 | Sasha；Kim；Kinbo（结束页拼写） | **Saša**；**Kimbo**（标题页） |
| Zurich 人数 | almost 300 | 幻灯 **290** |
| vLLM stars | over 60,000（口播） | 幻灯未印该星数；印的是 **>1700 Contributors** 等——**以屏幕为准** |
| H100 TCO | — | 屏幕 **$1.3 / GPU/hr**（Owning-Hyperscaler 图） |
| H100 功耗 | — | 屏幕 **1.73 kW** all-in per GPU |
| 版本日期 | — | 蓝 **2025-10-05 / 0.10.2**；红 **2025-11-09 / 0.11.0** |
| Warmup PR | — | **vLLM PR #26943** |
| GHA 上限 | about 500 jobs | 口播约数，工程上按此拆分 |
| Bitwise 变慢 | — | 屏幕 **+2.4x slower** |
| Sleep VRAM | — | 卡通 **freeing up 90% VRAM**（Sleep 约 10% / Wake 约 90%） |
| Reliability | — | **Success rate % of completed runs**，勿当成吞吐加速 |

图表点值：结果页是官方幻灯导出，轴刻度和点旁小数字可读。H200 8K/1K 的 E2E 延迟图，Y 轴印到 **18k**；红线最高点在 **16k** 下方一点，点旁印 **1**；蓝线最右端略高于 **12k**，点旁印 **1**。这些小数字是 concurrency，不是 tok/s。成本图印 **H100: 1.3**，功耗图印 **1.73 kW**。Demo 的 Custom GPU Costs 面板印着 B200 **3.6**、H200 **1.8**、MI355X **300**、MI300X **1.55**、H100 **1.3**、MI325X **1.6**。

---

## 17. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=kK6Ta4OZiJE |
| 本场幻灯 | https://docs.google.com/presentation/d/1DQDA_c8x89BLoYEn_rZt0IQi-4SGLHJR7m8oidtln0Q |
| InferenceMAX 仪表盘 | https://inferencemax.ai |
| InferenceMAX 仓库 | https://github.com/InferenceMAX/InferenceMAX |
| 示例 GHA run | https://github.com/InferenceMAX/InferenceMAX/actions/runs/19281944547 |
| Sleep Mode 博客 | https://blog.vllm.ai/2025/10/26/sleep-mode.html |
| Semantic Router 博客 | https://blog.vllm.ai/2025/10/27/semantic-router-modular.html |
| Interleaved thinking 文档 | https://docs.vllm.ai/en/latest/features/interleaved_thinking |
| Cohere SHM IPC | https://cohere.com/blog/making-data-transfer-in-llm-systems-faster-leaner-and-more-scalable |
| Octoverse | https://gh.io/octoverse |
| Bitwise RL 博客 | https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html |
| TorchTitan 示例 | https://github.com/pytorch/torchtitan/tree/main/torchtitan/experiments/deterministic_vllm_rl |
| vLLM × InferenceMAX 博文（延伸） | https://vllm.ai/blog/blackwell-inferencemax |
| Office Hours 报名 | https://red.ht/office-hours |

---

## 18. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–03:00 | 开场、Meetup 寒暄、场次预告、LMCache 撞档说明 |
| 03:00–06:00 | Zurich 回顾；What is vLLM |
| 06:00–08:00 | Sleep Mode 博客与演示配置 |
| 08:00–10:00 | Semantic Router LoRA |
| 10:00–12:00 | MiniMax / Kimi / interleaved thinking |
| 12:00–14:00 | Cohere SHM；Octoverse 榜首 |
| 14:00–18:00 | Bitwise RL × TorchTitan；交接 InferenceMAX |
| 18:07–32:00 | Kimbo：动机、指标、权衡、方法论、开源协同 |
| 32:00–36:40 | Cam / Kimbo：GHA 架构；Cam 短暂离席 |
| 36:40–41:30 | 0.10.2 vs 0.11.0 结果页速览；前端路线图；Contribute |
| 41:35–44:20 | inferencemax.ai UI demo |
| 44:20–54:26 | Q&A 与收尾招聘 |

---

*字幕来源：YouTube 英文自动字幕（yt-dlp `en`/`en-orig` + timedtext srv3 核对）。整理时专名与数字以屏幕 / 官方 PDF 为准。*
