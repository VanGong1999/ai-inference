# vLLM Office Hours #45｜Vienna vLLM Meetup Live Stream（2026-03-11/12）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**维也纳线下 Meetup** 与 **Office Hours #45** 同场直播：开场与赞助方、**Michael Goin** 的 **vLLM 项目更新**（V0→V1、Async Scheduling、Wide EP、Omni/RL/Agents）、**Dan Alistarh** 的 **LLM 量化**（FP8 / NVFP4 / MR-GPTQ / QuTLASS）、**Eldar Kurtić** 的 **投机解码教程**、**Dan Blanaru** 的 **MoE 通信**（AllReduce vs All2All、专家不均衡、AIConfigurator）、**Georg Narodoslawsky（Canva）** 的 **2.6 亿月活生产案例**，以及会后 **Q&A**。重点已用 **加粗** 标出。
>
> 关键课件与讲解画面截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #45] Vienna vLLM Meetup Live Stream - March 11, 2026** |
| 视频 | https://www.youtube.com/watch?v=CXrECamqHg8 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 16** 集；用户 1–51 范围中的 **第 16** 集） |
| 时长 | **约 2:26:53**（本地 `ffprobe` **8812.87 s**；源片 **1920×1080**） |
| 上传日期 | **2026-03-13**（YouTube `upload_date` **20260313**；标题场次 **March 11, 2026**；官方 deck 封面写 **12 March 2026**——维也纳当地 Meetup 日；Office Hours 日历亦标 **Mar 12, 2026**） |
| 频道 | **Red Hat** |
| 地点 | **NTS Netzwerk Telekom Service AG**，Trabrennstraße 2b, 1020 Wien（7 楼）；主办 **Red Hat AI / NVIDIA / NTS / Canva** |
| 主持 / 开场 | **Saša Zelenović**（Sr. Manager of Developer Marketing & Advocacy, Red Hat AI）；NTS 本地介绍 **Christian** / **Basti（Mahmuthan Bastug）** |
| 讲者 | **Michael Goin**（vLLM Maintainer / Principal Engineer, Red Hat AI）· **Dan Alistarh**（Professor, ISTA & Researcher, Red Hat AI）· **Eldar Kurtić**（Principal Research Scientist, Red Hat AI & ISTA）· **Dan Blanaru**（AI DevTech Engineer, NVIDIA）· **Georg Narodoslawsky**（MLOps / MLE, Canva AI Platform） |
| 官方投影片 | [Google Slides（整场合集）](https://docs.google.com/presentation/d/1Hw9B0gOQ8hezOEJmM8g99mvgsIKk8QFwe0ibNfcH0h4)（导出 PDF **111** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Canva 单独 deck | https://www.canva.com/design/DAXC4m1tqaU/4PacdM7IgXVugj9XQTbD5w/view （Red Hat AI 帖中的 Slides 链接；合集 deck 第 106–107 页仅有标题/跳转提示） |
| 报名 / 往期 | https://red.ht/office-hours · [Luma 活动页](https://luma.com/5yh233m8) · https://vllm.ai/events |
| Speculator 模型集 | https://huggingface.co/collections/RedHatAI/speculator-models |
| Speculators 库 | https://github.com/vllm-project/speculators |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome to the Vienna vLLM Meetup |
| 07:00 | Intro to vLLM and project update |
| 37:34 | Transforming LLM quantization |
| 01:00:55 | A brief tutorial on speculative decoding |
| 01:23:45 | Communications in MoE architectures |
| 01:42:05 | Real-world case study from Canva: hosting LLMs for 260 million monthly users |
| 02:02:40 | Q&A |

**字幕说明**：本笔记口播以 **YouTube 英文自动字幕**（`transcript/youtube_en.txt` / `youtube_en.json3`）为主，**本地 faster-whisper `small.en`** 为辅。初版整理时 yt-dlp 英文字幕与 YouTube timedtext 曾遇 **HTTP 429**，先用 whisper 转写；whisper 开了 VAD，个别段落有空洞（如 01:22、24:22、59:10、64:20、129:35 附近），补漏时已用 YouTube 字幕对照补回。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM / VLLA、**Saša**→Sasha、**Goin**→Goen / Gohan、**Alistarh**→Alster、**Narodoslawsky**→Nairoz-Doslowski、**n-gram**→engram、**Tensorizer**→TensorRiser、**Ollama**→Ola / Olama、**Qwen**→Quinn 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Meetup 合集 deck（欢迎、议程、Michael、Eldar/Dan Blanaru 结构页、收束）取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧。**Dan Alistarh 量化页**与 **Canva 案例页**在合集 PDF 中基本只有标题/外链，内容以源视频 **1920×1080** 全幅帧为准（右侧常含讲者/现场摄像头）。Q&A 不以结尾 Thank you 页凑数；收尾页只放在收束小节。

**范围**：仅本集 Office Hours **#45 / Vienna Meetup**。Luma 原议程中的 “vLLM + NVIDIA Dynamo + llm-d” 场次在实际直播议程中改为 **Open Discussion & Q&A**（以屏幕议程页为准）。

---

## 目录

1. [开场：维也纳 Meetup、赞助与议程](#1-开场维也纳-meetup赞助与议程)
2. [Michael：vLLM 是什么与生态](#2-michaelvllm-是什么与生态)
3. [Core：V0→V1、Hybrid KV、Async Scheduling、MRV2](#3-corev0v1hybrid-kvasync-schedulingmrv2)
4. [Speed-of-light：精度、性能、投机与 Speculators](#4-speed-of-light精度性能投机与-speculators)
5. [Distribute：并行、Disagg PD、Wide EP](#5-distributedisagg-pdwide-ep)
6. [Multimodal / RL / Agents 与收束](#6-multimodal--rl--agents-与收束)
7. [Dan Alistarh：Transforming LLM Quantization](#7-dan-alistarhtransforming-llm-quantization)
8. [Eldar Kurtić：投机解码教程](#8-eldar-kurtić投机解码教程)
9. [中场休息提示](#9-中场休息提示)
10. [Dan Blanaru：MoE 架构中的通信](#10-dan-blanarumoe-架构中的通信)
11. [Canva：2.6 亿月活的生产案例](#11-canva26-亿月活的生产案例)
12. [Q&A 全记录](#12-qa-全记录)
13. [社区收束与下场](#13-社区收束与下场)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [本场关键链接速查](#16-本场关键链接速查)
17. [附录：本场时间线](#17-附录本场时间线)

---

## 1. 开场：维也纳 Meetup、赞助与议程

![Vienna vLLM Meetup 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎来到维也纳 **vLLM Meetup**（同时作为 **Office Hours #45** 直播）。他说近一年不到做了约 **40** 场 Meetup，第一场约一年前在 **Boston**；维也纳筹了很久，特别感谢本地的 **Christian**、**Basti**，以及 **Eldar** 推动落地。

Red Hat 侧自我定位：对 vLLM 的活跃贡献约 **25%**；口播核心 committer 在岗约 **10+**（现场与 Michael 互动后说可能已到 **13**，「一直在涨」）。还维护相邻开源项目，YouTube 字幕（约 **01:17–01:36**）点名：**LLM Compressor**（把超大语言模型压缩优化、尽量不丢精度，让它更快更省；「稍后就能听到 LLM Compressor」）、**GuideLLM**（面向真实世界推理的 benchmark）、**Speculators**、**llm-d**——「几分钟内大多都会讲到」。强调 **开源模型 + 开源推理 + 硬件选择 + 社区**——Red Hat 只是一块，vLLM **远大于一家公司**。

屏幕/口播给出的社区量级（与后文 Michael 页相互印证，**以屏幕生态页为准**）：

| 指标 | 数值（欢迎口播 / 生态页） |
| --- | --- |
| 活跃贡献组织 | 约 **70** |
| 贡献者 | **>2000** |
| 每周安装 | **>100 万**；口播「上周约 **190 万**」 |
| 同时在跑的 GPU | **500K+**（生态页写 **500K++ GPUs deployed 24/7**） |

赞助致谢：**NTS Data**（场地）、**Canva**（末场案例）、**NVIDIA**（工作坊与 MoE 专题）、**Red Hat**。

![Welcome](slides/02_welcome.webp)

暖场互动：多少人坐公共交通来（「很欧洲」）、多少人开车（轻度调侃）、以及「多少人已经在生产用 vLLM」——后半 Q&A 回顾说现场大约一半人还没真正上手。

![Agenda](slides/03_agenda.webp)

屏幕议程（与 Luma 早期稿有差异，**以本页为准**）：

| 时间（当地） | 内容 | 讲者 |
| --- | --- | --- |
| 15:30 | Hands-On Workshop: Latest GenAI Compressing Techniques | （会前） |
| 17:30 | Welcome & Opening Remarks | Saša |
| 17:40 | Intro to vLLM and Project Update | **Michael Goin** |
| 18:00 | Transforming LLM Quantization | **Dan Alistarh** |
| 18:20 | A Brief Tutorial on Speculative Decoding | **Eldar Kurtić** |
| 18:40 | **Open Discussion & Q&A** | Speakers + Audience |
| 19:10 | Coffee Break | — |
| 19:20 | Communications in MoE architectures | **Dan Blanaru** |
| 19:40 | Canva 生产案例（**260 Million Monthly Users** 标题） | **Georg Narodoslawsky** |
| 20:00 | Q&A / Food / Networking | — |

Saša 说明：有一场原定议题改了；直播/录像会发出，幻灯片也会分享。请听众会后扫码做 **3 题短问卷**。随后请 **Christian（NTS）** 简短欢迎——NTS 提供场地，并提到当天的 **NTS Data Day**。

---

## 2. Michael：vLLM 是什么与生态

![Michael 专题标题](slides/04_michael_title.webp)

**Michael Goin**（GitHub **mgoin**）：做 vLLM **两年多**；背景 **HPC / 性能**；Red Hat Principal Engineer、vLLM core committer。本段覆盖「什么是 vLLM」+「本季度关注点」，鼓励会后提问。

![vLLM’s Goal](slides/05_vllm_goal.webp)

目标一句话：**Build the fastest and easiest-to-use open-source LLM inference & serving engine**——也因此成为最流行、使用最广的之一。快速上手尽量保持简单：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8
```

![What is vLLM](slides/06_what_is_vllm.webp)

屏幕生态页关键数字（**以屏幕为准**）：

- **70K+** GitHub stars，**800+** PRs/month  
- **500K++** GPUs deployed 24/7  
- **10K+** members in `slack.vllm.ai`  
- **>2000** Contributors from **>50** major companies  
- **>100** model architectures；并行：TP / PP / EP / DP / Context Parallel；Disagg Prefill/Decode、Disagg Encoder  
- 硬件：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU、Metal、MACA、RBLN、Spyre、MLU、Kunlun …  
- 姊妹项目举例：**LLM Compressor**、**vLLM Semantic Router** 等  

![GitHub Octoverse 2025](slides/07_octoverse.webp)

**GitHub Octoverse 2025**：vLLM 被列为 top open-source project（按贡献者/committers 口径，口播提到甚至排在 VS Code 之上——「维护起来也感觉像真的很忙」）。链接提示：`gh.io/octoverse`。

![vLLM ❤ PyTorch](slides/08_pytorch.webp)

成功很大程度归功于 **PyTorch** 抽象；与 PyTorch 团队在 `torch.compile`、算子与硬件路径上紧密合作。

![Ecosystem](slides/09_ecosystem.webp)

vLLM 的目的：把昂贵新硬件上的优化 **广播** 到「过去与未来」大家真正想 serve 的模型；接口要干净、idiomatic，让上层应用只负责「让模型做有用的事」，vLLM 负责 **高效托管**。

关注点按 Slack **SIG / 周会频道** 组织（五类）：**Core / Speed-of-light / Distribute / Multimodal / RL**——欢迎旁听周会给反馈。

---

## 3. Core：V0→V1、Hybrid KV、Async Scheduling、MRV2

![Feature Matrix V0 vs V1](slides/10_feature_matrix_v0_v1.webp)

研究原型时代的引擎扛不住生产交叉功能矩阵，于是在保持前后端兼容的前提下重写引擎核 → **V1**。屏幕矩阵对比（勾选以页为准）：V1 上 **Spec Decoding、FP8 KV Cache、Multi-LoRA、Structured Outputs、Disagg Serving** 等组合远比 V0 完整；并新增 **Cascade Attention、Jump Decoding\*、CPU Offloading\*、Streaming Prefills\*** 等。标注：**v0.10.2 marked end of life for vLLM V0 engine**——此后默认/唯一路径是 **V1**。

![Hybrid KV Cache Manager](slides/11_hybrid_kv_cache.webp)

长上下文模型常采用 **hybrid architecture**（交错注意力类型）。Hybrid KV Cache Manager 统一管理不同注意力后端的 KV，使前缀缓存、分页等能力在混合结构上仍可用。

![Async Scheduling 机制](slides/86_async_scheduling_mechanism.webp)

**Async Scheduling 机制页**（官方 p-014）：

- **On by default since v0.14.0**  
- **Scheduler and Worker prepare step N+1 while GPU executes step N**——调度器与 worker 在 GPU 执行第 N 步时，就准备第 N+1 步  
- Overlapping CPU-prep and GPU-exec hides overhead：**Keep GPU busy!**  

图示时间线：上行 Scheduler 依次 `Schedule step N+1 / N+2 / N+3`；中间 CPU Worker `Prepare step N+1 / N+2 / N+3`；下行 GPU `Execute step N / N+1 / N+2`——CPU 准备与 GPU 执行在时间上错开重叠。

![Async Scheduling 收益](slides/12_async_scheduling.webp)

**Async Scheduling**（自 **v0.14.0** 起默认开启，口播与页一致方向）：

- 稳态 **3–15% throughput improvement**（**吞吐**提升，不是 Acceptance Rate）  
- 对 **CPU-sensitive** 场景冲击最大：小模型、高稀疏 MoE、结构化输出等 CPU-bound 路径  

直觉：把调度/准备与 GPU 执行重叠，减少「GPU 等 CPU」气泡。

![Model Runner V2](slides/13_model_runner_v2.webp)

![MRV2 Persistent Batch](slides/14_mrv2_persistent_batch.webp)

官方 p-016「What's next: Model Runner V2」屏幕列出的方向：

1. **Decouple Persistent Batching Design**：Simpler and more modular  
2. **“Async-First”**  
3. **Universal Virtual Addressing (UVA) input tensors**  
4. **Triton-native Sampler**  
5. **Shallower CUDA Graph abstraction for multiple models (eg MTP)**  

右侧是 GPU Model Runner V2 的 GitHub PR **#25266** 截图（Woosuk Kwon，Merged，173 commits），Key Changes 包括：Remove persistent batch（无 “reordering” & 复杂簿记、CPU 状态基本是 Numpy 数组）、GPU-persistent block tables、Triton-native sampler、DP 实现、Simple CUDA graphs、structured outputs 支持等。

![MRV2 Async-First](slides/87_mrv2_async_first.webp)

**Model Runner V2: Async-First**（官方 p-018）：

- 异步执行的关键要求：所有 **CPU 操作必须 non-blocking**，CPU 不应等待 GPU。但异步执行带来新问题——**race conditions**：CPU 与 GPU 同时读写同一内存地址。  
- **V1** 用一个 **“barrier”** 处理，随着新 buffer 加入容易出错、也不灵活。  
- **MRV2** 更简单：**把 state tensor 与拷到 GPU 的 tensor 分开，彻底消除 race condition**。  
- 图示：左 V1 中 CPU `Prepare step N+1 (modifies self._states)` 与 GPU `Execute step N (reads self._states)` 重叠 → 红框 **Race Condition!**；右 V2 中 GPU 读的是 `tmp_states` → **No Race Condition!**

补充 persistent batch（p-017 屏幕）：预分配 `max_num_reqs` 行的固定大小张量（**多数平台默认 1024**）；新请求分配到任意空行，直到结束或被抢占都留在该行；**把抢占当完成处理**，恢复时当作新请求加入。

---

## 4. Speed-of-light：精度、性能、投机与 Speculators

![Accuracy priority](slides/15_accuracy_priority.webp)

![Performance CI](slides/16_performance_ci.webp)

双重承诺：**Accuracy**（数值/功能正确）与 **Performance**（每个 commit 用大量基准压测）。`torch.compile` 自动生成内核、融合是性能主线之一。

![torch.compile 与 vLLM](slides/88_torch_compile_fusions.webp)

**torch.compile 🤝 vLLM**（官方 p-022）：

- **Automatic kernel generation**：Fast iteration、automatic fusion、performance portability；RoPE、RMSNorm、SiluMul、QuantFP8 等  
- **Apply optimizations independently of model definitions**  
  - Graph-level transformations（Nanoflow、DBO）  
  - Custom op and collective fusion passes——融合收益是屏幕上的**百分比 improvement，不是加速倍数**：

| 融合 pass | 屏幕标注 |
| --- | --- |
| Attention + Quant (FP8) | **~7% improvement** |
| Attention + Quant (FP4) | **~11% improvement** |
| SiLU-Mul + Quant (FP4) | **~3% improvement** |
| Sequence Parallelism & Async TP | **~10% improvement** |
| AllReduce + RMSNorm + Quant (FP8) | **~8% improvement** |
| AllReduce + RMSNorm + Quant (FP4) | **~10% improvement** |

右侧漫画流程图：要为特定模型写「几小时/几天/几周」的优化内核吗？是 → 手写 kernel 比 torch.compile 快吗？是 → Great!；否则 → **Use torch.compile**。

![Continuous improvements](slides/17_perf_improvements.webp)

例：**0.11.0 → 0.11.2**（约一个月）在 **GPT-OSS** 上沿帕累托前沿整体抬升。关键手段：

- MoE backends：集成 **trtllm-gen** 与 **CUTLASS**，优化 **W4A8 / MXFP4 / MXFP8**  
- 优化 **FP8 KV Cache** 与 Attention  
- Graph fusions：`AllReduce + RMSNorm`；`Pad + Quant` / `Finalize + Slice` 等去掉 MoE 内存瓶颈  

另一屏示例（官方 p-024，见下图）：

![DeepSeek R1 NVFP4 TPOT 与吞吐](slides/89_deepseek_r1_nvfp4_tpot.webp)

- **左图「DeepSeek R1 NVFP4 TPOT」**，副标题 **4xB200 | 5000 ISL | 200 OSL | 32 Concurrency**；纵轴 **TPOT**；横轴 **CLI arguments used**：Default、FI Cutlass MoE、FI Triton MoE、FI Triton MLA、AR Fusion、ROPE、Fp8 KV Cache、EP、MTP。红色箭头从 Default 一路指向 MTP，标注 **1.6x faster DeepSeek perf**——是逐项叠加 CLI 优化后 TPOT 下降。  
- **右图「DeepSeek-R1 NVFP4 — 8K input / 1K output」**，命令 `vllm serve nvidia/DeepSeek-R1-0528-NVFP4-v2 -tp=4`；纵轴 Output Throughput (tok/s)，横轴 Interactivity (tok/user/s)；两条曲线 **v0.14.1** 与 **v0.17.0**，标注 **2x faster 0.14 → 0.17**。  

这里的 **1.6x / 2x faster** 是延迟（TPOT）/ 吞吐口径的加速，勿与 Acceptance Rate 混淆。

![Unified Parallel Drafting](slides/18_spec_unified.webp)

投机解码在 V1 上做成更统一的并行 drafting 框架，方便接入新研究。

![Speculators v0.3.0](slides/19_speculators.webp)

**Speculators v0.3.0**：用 vLLM 做投机模型训练/导出的工作流；博文：https://blog.vllm.ai/2025/12/13/speculators-v030.html（Eldar 稍后专场展开）。

---

## 5. Distribute：并行、Disagg PD、Wide EP

![Forms of Parallelism](slides/20_parallelism_forms.webp)

并行形态：`Tensor Parallelism (TP)`、`Pipeline Parallelism (PP)`、混合并行，以及后文的 **Expert / Data / Context Parallel**。

口播（YouTube 字幕约 **24:22–24:51**）：Michael 说早期只有比较简单的 **TP / PP**——按权重或按层切模型；如今并行类型多了很多，尤其是大 **MoE** 模型，以及大规模生产部署里 **prefill 与 decode 的分离**；团队在 **disaggregated PD** 上花了很多时间。原因是它把 vLLM 中两种规模差异很大的操作——prefill 与 decode——解耦：prefill 处理输入上下文，偏 **compute-bound**，用大批 token 换快的 TTFT；decode 一次一个 token，常是小 batch，受每次都要读的大量权重限制，偏 **memory-bound**。分开后可分别满足 TTFT 与 TPOT 的延迟目标，并按扩展方式选不同并行。

![Disaggregated PD](slides/21_disagg_pd.webp)

**Disaggregated Prefill/Decode**：大规模真实部署把 prefill 与 decode 拆到不同池，各自按算力/显存特性扩缩。

![Mistral Disaggregated PD](slides/90_mistral_disagg_pd_itl.webp)

**vLLM Disaggregated PD in Production (Mistral)**（官方 p-030）。图标题 **Inter token latency**，图例列为 **Mean / Last**：

| 序列 | Mean | Last |
| --- | --- | --- |
| mistral-medium-2508-ask-vllm-lb **P99** | **880 ms** | **878 ms** |
| mistral-medium-2508-disagg-vllm **P99** | **110 ms** | **130 ms** |
| mistral-medium-2508-ask-vllm-lb **P90** | **56.0 ms** | **53.0 ms** |
| mistral-medium-2508-disagg-vllm **P90** | **27.0 ms** | **34.7 ms** |
| mistral-medium-2508-ask-vllm-lb **P50** | **4.26 ms** | **4.26 ms** |
| mistral-medium-2508-disagg-vllm **P50** | **3.76 ms** | **3.68 ms** |

图中箭头标注：**P99 ITL on a standard deployment**（上方红线，约 800–950 ms 波动）与 **P99 ITL on a disaggregated deployment**（约 100 ms 一线）。口播：这是 **Mistral** 在去年 **Zurich vLLM Meetup** 分享的生产图，Mistral Medium，**同一 GPU 数量**下标准聚合部署 vs disagg 部署；分开 prefill/decode 节点后，decode 节点很稳定，**P99 延迟好一个数量级**，从而满足客户的延迟 SLO。这些是 **Inter token latency（毫秒）**，不是吞吐或 Acceptance Rate。

![KV Connector](slides/22_kv_connector.webp)

**KV Connector**：与引擎内 KV Cache 交互的柔性接口——**Transfer & Offload**，支撑 disagg、外部存储、多引擎共享等。

![Wide Expert Parallelism](slides/23_wide_ep.webp)

大 MoE 面向 **多节点**；**Wide EP** + DP↔EP 协同是设计意图。

![Wide EP on H200](slides/24_wide_ep_h200.webp)

**H200 集群**（屏幕原文）：

> Reached **7.1k tokens/s per GPU on P** and **2.2K tokens/s per GPU on D**

并提到 silu-mul-quant fusion、自定义 CUTLASS、MLA tuning、快速 **EPLB + DBO** 等复合收益。参考：https://llm-d.ai/blog/llm-d-v0.3-expanded-hardware-faster-perf-and-igw-ga

![Wide EP on GB200](slides/25_wide_ep_gb200.webp)

**GB200**（屏幕原文，亦出现在 Red Hat AI 推文摘要）：

> Reached **26.2k tokens/s per GPU on P** and **10.1K tokens/s per GPU on D**

手段：NVFP4 GEMM & MoE Dispatch、FP8 MLA GEMM、kernel fusions、MoE DP Chunk、EPLB + DBO 等。博文：https://blog.vllm.ai/2026/02/03/dsr1-gb200-part1.html

---

## 6. Multimodal / RL / Agents 与收束

![Encoder Disaggregation EPD](slides/26_epd.webp)

**EPD（Encoder Prefill/Decode disagg）**：多模态编码器与 LLM 主干解耦部署。博文提示：`vllm.ai/blog/vllm-epd`。

![Streaming / Realtime](slides/27_streaming_realtime.webp)

原生 **streaming / realtime** 输入（ASR 等场景）。博文：`vllm.ai/blog/streaming-realtime`。含 **`/v1/realtime`** 等 API 方向。

![vLLM-Omni](slides/28_vllm_omni.webp)

**vLLM-Omni**：易用、快、便宜的 omni-modality serving（图像生成等）。示例命令形如：

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni
curl -X POST http://localhost:8091/v1/images/generations ...
```

仓库：https://github.com/vllm-project/vllm-omni

![Where Does vLLM Fit in RL](slides/29_rl_where.webp)

RL / post-training：vLLM 作 **rollout engine**；原生支持多种 RL 相关路径。

![RL 原生支持生态](slides/91_rl_native_support.webp)

**vLLM has Native Support for Reinforcement Learning**（官方 p-041）生态 logo：**verl**、**Open Instruct**、**SkyRL**、**unsloth**、**PRIME-RL**、**OPENRLHF**、**Pipeline RL**、**NVIDIA Cosmos**、**TRL**、**AReaL**（Lightning-Fast RL）、**RLInf**、**Nemo RL**、**ROLL**（like a Reinforcement Learning Algorithm Developer）。

![vLLM as Rollout Engine](slides/92_rollout_engine.webp)

**vLLM as Rollout Engine — Powering LLM Post-Training**（官方 p-042）：

- **#sig-reinforcement-learning** channel  
- **WideEP for post-training**  
- **Batch invariance for on-policy RL**  
- **New APIs for using LLM**：Pause/resume for DP-EP；Native online Weight Syncing  
- **Zero-downtime weight update for online RL**：Block new requests and handle in-flight  
- **Memory efficient co-located RL**  
- **Router replay**  

右侧漫画：左格 vLLM 在睡觉（/sleep），显存条 **10%**，气泡 “Shhh… freeing up **90% VRAM**!”；右格 vLLM 醒来（/wake_up），显存条 **90%**，气泡 “**Ready for the next prompt!**”

![Stateful /v1/responses](slides/30_responses_api.webp)

面向 Agents：**Stateful `/v1/responses` API**。

![/v1/messages](slides/31_messages_api.webp)

与 **Claude Code** 等生态对接的原生 **`/v1/messages` API**。

![vLLM Recap](slides/32_vllm_recap.webp)

收束五条：及时准确优化的模型支持；连接硬件与模型；**Core**（V0 移除 / V1、Async Scheduling & MRV2）；**Speed-of-light**（CI、Blackwell kernels）；**Distributed**（PD、WideEP、llm-d 编排）；**Multimodal**（realtime、omni、EPD）；**RL**（rollout）。

![Get Involved](slides/33_get_involved.webp)

参与：`roadmap.vllm.ai`、Slack SIGs、提 PR。随后把舞台交给量化专题。

---

## 7. Dan Alistarh：Transforming LLM Quantization

![Quantization 标题](slides/34_quant_title.webp)

**Dan Alistarh**：ISTA 教授；Neural Magic 并入后与 **Red Hat AI** 合作。本场讲量化研究如何进入 vLLM，给用户 **真实加速**（而不只是体积变小）。

### 7.1 基本动机

![Basic Idea](slides/35_quant_basic_idea.webp)

现代模型 ≈ 大量 **矩阵乘**（注意力公式示意来自 Vaswani et al. 2017）。若在 Tensor Core 上以更低位宽做 matmul：

- **8-bit** → 理论约 **2×** 算力/能效空间  
- **4-bit** → 约 **4×**  
- 极端 1-bit 仍是研究前沿  

**优点**：压缩与分布式等优化大体 **正交**。  
**难点**：降精度与 **准确率** 的博弈——目标是「速度到手、精度尽量不丢」。

![Compression via Quantization](slides/36_quant_compression.webp)

把权重分布映射到离散量化格；主流路径是 **post-training quantization（PTQ）**——正是 **vLLM / llm-compressor** 所做：对已训练权重用 **GPTQ** 等得到紧凑甚至稀疏表示。另一条 **量化感知训练 / 低精度训练** 本场不展开。

### 7.2 问题 1：有没有「无损」量化？

![Question 1](slides/37_quant_q1_lossless.webp)

社区常有「给我 bf16 否则免谈」的梗；需要用大规模评测说话。

![Trade-offs 论文](slides/38_quant_tradeoffs.webp)

框架来自 **Kurtic et al., ACL 2025 Oral**（https://arxiv.org/pdf/2411.02355）：

- Weights-only（常 4-bit）：GPTQ、AWQ、OmniQuant、QuiP、AQLM…  
- Weights & Activations（常 INT/FP8）：SmoothQuant、QuaRot、SpinQuant…  
- 硬件成熟路径：`W4A16`、`W8A8`（动态 per-token INT8/FP8）  
- 评测：OpenLLM Leaderboard、Arena Hard、RULER、AIME 等  

口播强调做过 **百万级以上** 单次模型评测（「million+ individual model evaluations」——与 Red Hat AI 推文一致）。

![Findings](slides/39_quant_findings.webp)

一页三条（屏幕）：

1. **FP8 基本无损（essentially lossless）**  
2. 调好的话，各压缩法在「简单」基准上可到基线约 **1%** 以内；在更难基准（如 reasoning）掉更多（约 **2–3%**）  
3. **更大模型（70B+）更好压、跨任务更稳**  

### 7.3 前沿：W4A4 与微缩放格式

![W4A4 Frontier](slides/40_quant_w4a4_frontier.webp)

权重+激活都到 **4-bit**，乘法本身可在低精度发生，潜在 **2–4×** 加速。常用「就地变换」：

\[
WX^\top \;\rightarrow\; Q(WR)\,Q(R^{-1}X^\top)
\]

技术谱系：SmoothQuant / BASE-Q（缩放）；QuiP / QuaRot / DuQuant（旋转置换）；SpinQuant / FlatQuant（学习旋转）。

![NVFP4 & MXFP4](slides/41_quant_nvfp4.webp)

**Microscaling**：**NVFP4**（组大小 16）与 **MXFP4**（组大小 32）；scale 自身也量化；NVFP4 有「约 1/16 outlier 以 FP8 保留」的设计点（以屏幕表述为准）。

![Formats table](slides/42_quant_formats_table.webp)

**Do These Formats Help?**（现场视频帧）。左侧：Sample initial experiment：**Weights-and-activation quantization**；**NVF4, MXFP4, INT4 (GS32, simulated)**；**Llama-3.1-8B Instruct Model**；Standard evaluations。表注：*Table 1: Unified accuracy comparison of Llama-3.1-8B-Instruct W4A4 under different quantization formats and methods. For each format, top methods within variance are marked in bold.*

| Format | Method | MMLU-CoT | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | FP16 | 72.76 | 85.06 | 80.01 | 77.90 | 78.93 | 100 |
| INT4 | RTN | 65.96 | 74.68 | 77.62 | 74.19 | 73.11 | 92.63 |
| INT4 | RTN+HT | 68.30 | 79.61 | 77.60 | 73.48 | 74.75 | 94.71 |
| INT4 | GPTQ | 66.36 | 76.65 | 77.38 | 72.48 | 73.21 | 92.75 |
| NVFP4 | RTN | 68.26 | 78.39 | 78.15 | 74.11 | 74.73 | 94.67 |
| NVFP4 | RTN + HT | 67.41 | 78.01 | 77.31 | 73.48 | 74.05 | 93.82 |
| NVFP4 | QuaRot | 66.50 | 77.40 | 77.25 | 75.14 | 74.10 | 93.80 |
| NVFP4 | SpinQuant | 66.50 | 76.10 | 76.96 | 75.32 | 73.70 | 93.40 |
| NVFP4 | SmoothQuant | 68.90 | 79.50 | 79.50 | 74.70 | 75.70 | 95.90 |
| NVFP4 | GPTQ | 68.85 | 82.60 | 78.26 | 74.51 | 75.72 | 95.92 |
| MXFP4 | RTN | 62.21 | 67.85 | 73.99 | 73.24 | 69.32 | 87.83 |
| MXFP4 | RTN + HT | 62.38 | 72.48 | 75.29 | 71.67 | 70.45 | 89.26 |
| MXFP4 | SmoothQuant | 63.93 | 68.54 | 75.10 | 73.56 | 70.30 | 89.06 |
| MXFP4 | QuaRot | 49.86 | 56.94 | 73.50 | 71.43 | 62.90 | 79.70 |
| MXFP4 | SpinQuant | 61.80 | 68.16 | 74.87 | 72.93 | 69.40 | 88.00 |
| MXFP4 | GPTQ | 63.49 | 68.46 | 76.01 | 74.51 | 70.62 | 89.47 |

**Recovery % 是准确率恢复（相对 FP16 基线），不是推理加速比。** 读表要点：NVFP4 各方法 Recovery 约 **93.4–95.9**，INT4 约 **92.6–94.7**，MXFP4 多数 **87.8–89.5**，其中 **MXFP4 + QuaRot 只有 79.70**——旋转类方法在 MXFP4 上反而明显掉点。结论方向（口播+推文）：

- **NVFP4** 是目前可用的 **最佳 4-bit 格式**之一  
- 朴素旋转等对 MXFP4/NVFP4 的收益 **不对称**——需要新算法  

![Analysis distributions](slides/43_quant_analysis.webp)

分析文：Egiazarian et al. https://www.arxiv.org/pdf/2509.23202（ICLR 2026）。原生权重/激活偏 **Laplace**；旋转后近 **Normal**。MXFP4 掉点很多来自 **scale 量化**；可证明标准旋转对 **NVFP4** 帮助有限、对 **MXFP4** 更有用（Lemma 以论文为准）。

### 7.4 MR-GPTQ 与 QuTLASS

![MR-GPTQ](slides/44_quant_mr_gptq.webp)

**Micro-Rotated GPTQ（MR-GPTQ）**：

1. **微旋转**抹平 group 内权重分布  
2. 针对 FP 格式改进 GPTQ 误差补偿（Frantar et al., 2023）  
3. 快速 GPU 实现：微旋转预处理进权重，量化时在线作用到激活  

Platinum Bench（Vendrow et al., 2025）等汇总显示 MR-GPTQ 显著更好；推文摘要称 **NVFP4 上 97–99% accuracy recovery（SOTA）**——细表以论文/屏幕为准。

![QuTLASS](slides/45_quant_qutlass.webp)

速度库：**QuTLASS**（https://github.com/IST-DASLab/QuTLASS），已与 vLLM 集成。示意：单层线性随 batch 变化的吞吐，以及端到端；理想「无量化」曲线 vs 实际 QuTLASS。口播：格式带来精度的同时，也要兑现额外加速。

![What’s Next](slides/46_quant_whats_next.webp)

下一步：更优变换（口播/页提及 **WUSH** 等）、面向超大模型的更激进压缩、更多内核与 vLLM 默认路径打通。

口播（YouTube 字幕约 **59:10–59:47**，whisper 此段有空洞）：另一项与现场其他同事合作的工作，是对**超大模型做极大压缩**。最近的结果在 **Kimi K2 thinking** 模型上——**1 trillion parameters**：压到 **2 bits per parameter**，在 **GSM** 上准确率损失平均 **不到 1 point**；再到 **ternary**，损失约 **2–3 points**。团队在做这部分的 kernel 支持、放出更多模型——属于 future work。

收尾（约 **01:00:15–01:00:36**）：我们正逼近权重压缩的极限；权重+激活量化仍有改进空间；仍有很多问题——**能压到多低？能否接近 1-bit 的门槛？** 最后对学生说：实验室有 **research internships**，有兴趣请联系。

---

## 8. Eldar Kurtić：投机解码教程

![Speculative Decoding 标题](slides/47_spec_title.webp)

**Eldar Kurtić**（Red Hat AI & ISTA）：把投机解码讲成「可上手教程」。

![Lossless speedup](slides/48_spec_lossless.webp)

要点（动画页递进，屏幕条目）：

- **无损**加速 LLM 推理  
- 用 **draft（speculator）** 模型提出 tokens  
- **Target** 大模型在一次前向中并行验证  
- 接受的 token **保证**与 target 分布一致  

![Draft vs Target](slides/49_spec_draft_target.webp)

小而快的 draft vs 大而准的 target。draft 模型通常比 target **小一个数量级**，有时更多。

口播（YouTube 字幕约 **01:04:20–01:04:41**，whisper 此段有空洞）：讲到第一阶段时麦克风有问题，Eldar 确认 “is my microphone working? Okay…”，随后继续：**第一阶段叫 draft generation phase**——不把 prompt 送进原模型，而是送进 draft 模型，像普通自回归 LLM 一样一次生成一个 token；要选的主要超参数是**要投机多少个 token**（示例里选 **4** 个）。第二阶段 **parallel verification**：把 draft 产出的所有 token 在 target 模型的**单次前向**里跑完，得到概率分布；第三阶段 **rejection sampling**：比较 draft 与 target 的概率，按特定方式决定接受/拒绝，从而保证输出分布与 target 一致。

![Parallel verification](slides/50_spec_verify.webp)

示例句：`the quick brown fox jumps over the tired dog`——draft 提出一串，target 给出各位置概率（示意 `p=0.93 / 0.95 / 0.17 / 0.98`…）。

![Accept / Reject](slides/51_spec_accept_reject.webp)

接受规则示意：以 \(\min(1, P_{\text{target}}/P_{\text{draft}})\) 概率接受；拒绝则从 target 重采样，并丢弃其后 draft token。

![Result tokens](slides/52_spec_result_tokens.webp)

一次验证可能一次性得到多个新 token；对比标准自回归逐步生成。

![vs Autoregressive](slides/53_spec_vs_autoregressive.webp)

标准自回归：每步 1 token；投机：验证 **K** tokens——墙钟步数下降，**前提是接受率够高**（接受率本身 **不是**「加速比」）。

![Zero to Hero](slides/54_spec_zero_to_hero.webp)

资源：https://huggingface.co/collections/RedHatAI/speculator-models ——从零到部署的模型集合与说明。

![Acceptance lengths](slides/93_acceptance_lengths.webp)

**Acceptance lengths**（官方 p-060，页眉是 speculator models 链接）。口播：打开 Red Hat AI 在 Hugging Face 维护的 speculator 模型卡，首先看训练数据/方式，然后看**平均 acceptance length**——在 Coding、Math Reasoning、Text Summarization 三类用例上，按投机 token 数 **k = 1…7** 测量：

| Use Case | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Coding | 1.67 | 2.06 | 2.29 | 2.39 | 2.47 | 2.50 | 2.53 |
| Math Reasoning | 1.73 | 2.21 | 2.49 | 2.69 | 2.80 | 2.83 | 3.08 |
| Text Summarization | 1.62 | 1.95 | 2.15 | 2.23 | 2.27 | 2.32 | 2.33 |

**Acceptance length 是接受长度（平均每步接受的 token 数），不是加速比。** k 越大，接受长度增长逐渐放缓（Coding k=5→7：2.47→2.53）。

![Speculative decoding 延迟-QPS 曲线](slides/94_spec_latency_qps_curves.webp)

**真实 vLLM 服务上的测量**（官方 p-061）：三张 **Qwen3-32B** 曲线——**Coding / Math Reasoning / Summarization**；黑线 **No speculative decoding**，绿线 **Speculative decoding**；纵轴 **Latency (s)**，横轴 **Requests per second (RPS)**；右侧 **Speedup** 色条（Coding 约 0.8–1.8，Math Reasoning 约 1.0–2.0，Summarization 约 1.1–1.7）。

- **Math Reasoning** 与 **Summarization**：绿线整体在黑线下方，填充为蓝色，投机带来延迟下降。  
- **Coding**：低 RPS 时投机更快（蓝），但在**高 QPS** 处绿线越过黑线，出现一段**红色**——投机反而更慢。  

口播：投机解码**不是万能药（not a golden bullet）**，不会总给你 2x/3x；有些场景甚至有害。低请求量时总能从投机获益；一旦推理从 **memory-bandwidth-bound 切换到 compute-bound**（口播举例 token 数到 32/64 时开始看到变慢），draft 与验证的额外开销就变成负担。可以用团队工具按自己的负载、GPU、模型大小、prompt 模拟，判断落在哪个区间。口播还说明曲线是多次重复后拟合的线：先测单请求，再测服务饱和前的最大请求量，在两端之间插值。使用方式：`vllm serve` 加 `--speculative-config` 指向 speculator，唯一要设的超参数是投机 token 数。

![Speculators library](slides/55_speculators_library.webp)

**Speculators**：统一创建、转换、训练投机模型并部署到 vLLM 的库 → https://github.com/vllm-project/speculators

口播补充：对流行模型族（GPT / Llama / Qwen 等）已有现成 draft；训练流水线与 vLLM 推理闭环是 Red Hat AI 持续投入点。

---

## 9. 中场休息提示

![15-Minute Break](slides/56_break.webp)

议程上的咖啡休息；直播时间线在投机解码之后进入 MoE 专题（与章节时间戳 **01:23:45** 对齐）。

---

## 10. Dan Blanaru：MoE 架构中的通信

![MoE Communications 标题](slides/57_moe_title.webp)

**Dan Blanaru**（NVIDIA AI DevTech）：面向已经在跑大模型、准备上 MoE / 多机的工程师。

![Intro assumptions](slides/58_moe_intro.webp)

议程：MoE 复习 → 并行选项 → 通信后端 → Disagg 下的组合爆炸 → **AIConfigurator**。

### 10.1 Dense → MoE

![Dense model](slides/59_moe_dense.webp)

Dense：Attention + FFN，请求在层间流动。

![MoE refresher](slides/60_moe_refresher.webp)

MoE：FFN 换成 **Router + Experts**（常含 shared expert）。计算变「稀疏」，但通信模式变复杂。

### 10.2 为何 Dense TP 用 AllReduce

![TP needs AllReduce](slides/61_moe_tp_allreduce.webp)

TP 切开权重后，各 GPU 只有 **部分和**，需要 **AllReduce** 得到完整副本——这是 Dense TP 的经典故事。

### 10.3 MoE 上的 EP / Attention DP

![Expert Parallelism](slides/62_moe_expert_parallel.webp)

**Expert Parallelism**：专家分布在不同 GPU；Attention 与 MoE 是两类负载（KV 重 vs 权重重），目标常冲突：GPU 喜欢大 matmul，用户喜欢交互延迟。

![Attention Data Parallel](slides/63_moe_attention_dp.webp)

Attention **Data Parallel** 时出现 **AllGather** 等集合通信，把 token/激活凑齐再进 MoE。

### 10.4 专家不均衡与 All2All

![Expert imbalance 柱状图](slides/95_expert_imbalance_bar.webp)

**Expert Imbalance — Real DeepSeek data**（官方 p-085，单次统计柱状图）：标题 “MoE Expert Load (Expert ID) (Rank 0, Iter 3950, Layer 36)”，纵轴 Count，横轴 Bucket (Rank or Expert ID)。大多数专家计数在约 0–30，少数专家冲到约 **60**、**140**、**150+**；红色 **AllGather** 标注圈出一段**低负载专家**。底部：**On per-expert comparison, some experts are significantly more active than others.**（Image credit: Enwei Zhu, Kaiyu Xie）

![Expert imbalance 热力图](slides/64_moe_expert_imbalance.webp)

**Real DeepSeek data**：跨多次迭代，专家负载不均衡 **稳定且可预期**——不是纯噪声。这对容量规划与 EPLB 很重要。

![All2All backends](slides/65_moe_all2all.webp)

MoE 更自然的通信是 **All2All**（按专家路由发送），而不是处处 AllReduce。屏幕 **All2All options in vLLM — Backends**：

- **AllGather - ReduceScatter**：All2All is complicated. Just send everything to everyone.  
- **DeepEP**：**Two kernel families from DeepSeek**  
  - One favors **high-throughput**（**NVLink + RDMA**，**dedicates SMs to communication**）for **prefill**  
  - One favors **low-latency**（**pure RDMA**，**zero SMs used**）for **decode**  
- **Flashinfer MultiNode NVLink**：灰色，**out of scope**

口播强调：高吞吐场景要避免「无用通信」——只把 token 发给真正激活的专家（smart sends）。

### 10.5 Disagg 与配置爆炸

![Disagg serving](slides/66_moe_disagg.webp)

Prefill/Decode 拆分后，并行维度交叉（TP/PP/EP/DP × P/D 池）→ **组合爆炸**。经验法则在此失效。

![Combinatorial explosion](slides/67_moe_combinatorial.webp)

![AIConfigurator](slides/68_moe_aiconfigurator.webp)

**AIConfigurator**（NVIDIA Dynamo 团队相关工具，页致谢）：帮助在巨大搜索空间里选部署配置。CLI 示例形如：

```bash
aiconfigurator cli default --model QWEN3_235B ...
```

![Summary](slides/69_moe_summary.webp)

小结：多种并行可组合；需要规则的地方用规则，规则失效处用自动配置与实测。

![Other related work](slides/96_other_related_work.webp)

**Other related work — Many flavors of parallelism**（官方 p-101）：There are many other related parallelisms and optimizations

- **Dual-Batch Overlap**：把 decode-only batch 拆成两份；一份做 A2A 时另一份做计算  
- **Helix Parallelism / Context Parallelism**：分块做 attention；attention 与 FFN 可用不同的 TP/CP 并行  
- **Sequence Parallelism**：RMSNorm 前面总是 AllReduce；把 AllReduce 拆成 Reduce-Scatter 与 AllGather；Reduce-Scatter 放在 RMSNorm 前，在分块上做归一化，再 AllGather 归一化后的分块；**最重要的是能把 allgather 融进前一个 matmul、把 reduce-scatter 融进后一个**  
- **Pipeline Parallelism**：按层号切模型；在通信点 send/recv

---

## 11. Canva：2.6 亿月活的生产案例

![Canva 标题](slides/70_canva_title.webp)

**Georg Narodoslawsky**（口播 ASR 常误作 Guillaume…；**以议程/Luma 的 Georg Narodoslawsky 为准**）：Canva AI Platform，侧重推理与训练的性能调优；维也纳有 Canva hub（背景移除等产品故事）。

![Canva at a glance](slides/71_canva_at_glance.webp)

屏幕「At a glance」（**以屏幕为准**；标题写 260M，本页写 **265M+**）：

| 指标 | 数值 |
| --- | --- |
| Monthly Active Users | **265M+** |
| Employees | **5,000+** |
| Total designs created | **40B+** |
| Designs per second | **400+** |

### 11.1 为什么选 vLLM

![Why vLLM](slides/72_canva_why_vllm.webp)

2024 前后从 Transformers 前向不够用，对比新兴引擎：看中 **性能、社区采用、易集成（多 Python、依赖不过分刁钻、发布节奏）、广模型/Day-0 支持**。

### 11.2 集成方式：AsyncEngine 而非 `vllm serve`

![Integration](slides/73_canva_integration.webp)

已有 **RPC 层**（feature flags、canary、telemetry、tracing）与统一依赖的大 monorepo / 容器发布——不能简单换 HTTP `vllm serve`。做法：在进程内起 **AsyncLLMEngine**（OpenAI 兼容服务器背后的同一引擎），用与 CLI 相同的参数构造，再 `add_request` / 流式取 token，经原有 RPC 返回。模型 `forward` 被换成「调度器 + model runner」路径。

### 11.3 大权重：别把 130 GiB 打进镜像

![Large weights](slides/74_canva_large_weights.webp)

**70B ≈ 130 GiB FP16**。容器镜像烘焙权重的问题：

- 仓库单层限制举例 **50 GB**  
- Bazel 等构建系统不适合搬巨型 artifact → **约 1 小时 build**  

解法：权重与镜像分离，启动时从 **S3** 拉取/流式加载。

| 方案 | `load_format` | 特点（屏幕/口播） |
| --- | --- | --- |
| 启动时拷到盘 | — | 慢、走磁盘 |
| **Tensorizer** | `tensorizer` | 流式；需转换；**无 FP8** |
| **Run:ai Model Streamer** | `runai_streamer` | 流式；**支持 safetensors** |

![Load speed](slides/75_canva_load_speed.webp)

图中柱状图（纵轴 **Load time (s)**，图例 S3 Download / Tensorizer / Run:ai），柱顶印的数字：

| 方式 | 柱顶印出的秒数 | 口播换算 |
| --- | --- | --- |
| **S3 Download** | **468** | 约 **8 minutes** |
| **Tensorizer** | **43** | 约 **40 seconds** |
| **Run:ai** | **10** | 约 **10 seconds** |

图右上标注 **13 GB/s**（streamer 的合计读取速度）。这是**启动加载墙钟时间，不是推理加速**。468 s ≈ 7.8 min，与口播「约 8 分钟」一致；43 s 与口播「约 40 秒」一致。

### 11.4 Automatic Prefix Caching

![APC](slides/76_canva_prefix_caching.webp)

系统提示 / 多轮对话复用 KV：

- **默认开启**；开销约 **1%**  
- 降 **TTFT**  
- 无需手写 cache write，也无额外 token size limit 类束缚（对比某些方案）  

### 11.5 FP8：理论与生产配方

![FP8 theory](slides/77_canva_fp8_theory.webp)

理论（主要作用于 MatMul）：**2×** 权重内存、**2×** 带宽、**2×** tensor core 吞吐；proper scaling 下典型 **<0.1%** 质量退化。

![FP8 practice](slides/78_canva_fp8_practice.webp)

实践：

- 离线用 **llm-compressor**，配方 **`FP8_DYNAMIC`**：权重预缩放进 FP8，激活运行时缩放，**无需校准数据**  
- 端到端常见 **~1.5×** speedup（Ampere 上类似量级，口播）  
- 显存约减半 → 更大 KV、更大模型塞进单卡  
- **成为标准优化流程的一部分**；先 FP16 基线再对比 FP8  

### 11.6 生产里的 n-gram 投机与连续批处理

![N-gram speculative](slides/83_canva_ngram_spec.webp)

不一定上独立 draft 模型：用 **n-gram / prompt lookup**（`prompt_lookup_{min,max}`、`spec_tokens`）从上下文提出候选，再经 target 验证。

![Spec results](slides/84_canva_spec_results.webp)

屏幕/口播：延迟敏感场景常见约 **2× on TBT**（token 间延迟相关；**是延迟改善，不是 Acceptance Rate**）；参数调好时还有「约 **10%** 更快」一类微调空间（**以屏幕为准**）。

![Continuous batching](slides/85_canva_continuous_batching.webp)

**Continuous Batching — Impact of concurrent requests**：纵轴 **Throughput (req/s)**（0.0–2.0），横轴 **p50 Latency per User**（1.8s–2.5s）；彩色圆点 1–5 表示**并发请求数**。箭头旁印了 **3.5x | 1.3x**。

这组倍率是**对照标注**：并发从 1 升到 5，吞吐沿纵轴上升（约 0.5 → 1.7 req/s），同时每用户 p50 延迟沿横轴上升（约 1.9s → 2.45s）——连续批处理用一点延迟换吞吐。它们**不是 Acceptance Rate**。AsyncEngine 上「多加 request」即可利用调度器；与前缀缓存叠加时，agent/多会话尤其划算。

合集 deck 第 107 页提示单独打开 Canva 设计链接获取完整页。

---

## 12. Q&A 全记录

（现场 + 直播；不以 Thank you 页充当问答配图。）

### Q1：现场约一半人还没上手——从哪开始？

**Michael**：直接用 vLLM——Python 里常规 **LLM 类 / `vllm serve`**，在上面搭应用。现在 agent / tool calling 很多，很适合挂最新开源模型。他常玩很小的 **Qwen**（口播 Quinn）尤其在 **B200** 上极快；例如 **Qwen3.5 约 8B** 量级可以快速建立「塞进 Claude Code 之类能不能干活」的体感。

### Q2：Georg 这些技巧怎么发现的？有无 playbook？

**Georg**：多来源——**Office Hours**（双周发布摘要）、**Release notes**（点进感兴趣的 PR，常有吞吐数字）、**博客列表**。没有单一内部 playbook，而是持续跟踪。

### Q3：安全与隐私——敏感数据、前缀缓存串扰？

**Michael**：

- 有 **API 鉴权** 等基础手段；还有 **cache isolation / salting** 一类，避免跨用户误打前缀缓存导致信息泄漏担忧  
- 认真对待安全通告：文档有 vulnerability 管理页，走 GitHub 报告/响应流程  
- 常见坑多在 **多模态**预处理（举例：PNG alpha 差异导致跨请求泄漏类研究）  
- DoS / 内存与日志打爆也是经典面  
- 大规模部署通常在 **代理层** 加限制；vLLM 不必默认绑死所有策略  
- 另有 **dev mode** 环境变量，为 RL 等需要触达进程内权重的场景放开更「不安全」能力  

### Q4：能否用 vLLM 给 Claude Code 服务？投机解码对 agents？本地 Ollama / llama.cpp vs vLLM？

观众（YouTube 字幕约 **02:09:19–02:09:47**）：最近发现可以用 Ollama 在本地给 **Claude Code** 服务 LLM；既然 Michael 提到 Claude Code，想问**能不能用 vLLM 给 Claude Code 这类工具服务模型**，尤其关心**投机解码能否用于 agents**。

**Michael**（约 **02:09:50–02:10:09**）：投机解码**对 agents 和低延迟交互最有用**——你正是想把交互性推上去。另外，vLLM 可以配合 **Claude Code**、**OpenCode** 以及很多 coding assistant 使用。

**Michael**：**Ollama / llama.cpp** 仍是本机单卡好选择。vLLM **不是为 batch size=1 优化的**；但若 agent harness 拉起一群 agent，实际变成 batch 8/16 且大量前缀共享，vLLM 的连续批处理 + 前缀缓存会很强。代价：为性能常 **预留整卡显存**，新手会误以为「8GB 模型占了 80GB」。Ollama 更偏最小显存、单请求。

### Q5：校准数据集有多重要？样本要多少？

**Eldar / 压缩侧**：理想情况校准样本应来自**你关心的分布**——例如为 coding 量化，就用代码数据去「触发激活」。通用模型可用任意指令微调集；团队常把 **Open Platypus** 一类当作无领域偏好时的默认。错域一般不会让模型完全崩，大约是准确率上 **1–3 个点**量级的挤压。样本数经验默认 **500–1000**；再堆到 2K/4K 会逐渐饱和。

另：到 **Red Hat AI** Hugging Face hub 打开量化模型卡，通常能看到用 **llm-compressor** 量化该模型的**完整脚本**，可改模型名重跑。

### Q6：除了独立 draft，还有哪些投机思路？

讨论到 **n-gram / prompt-lookup**（Canva 已用）以及研究侧如 **DFlash** 等用 **diffusion 做投机**的方向（口播点名；细节以后续论文/实现为准）。生产上先调 `spec_tokens` / `prompt_lookup_*` 往往更省事。

### Q7：Decode 侧 KV / 显存如何限制 batch？

现场提到 decode 的 KV 占用会限制 **maximum batch size / maximum batch tokens**——这与 disagg 把 P/D 拆开、以及前缀缓存命中后的实际并发密切相关（与 Michael 前文 Wide EP / PD 叙述一致）。

### Q8：前缀缓存的安全担忧，运维能怎么做？

除引擎侧 isolation/salting 外，**服务运营方可直接关闭 prefix caching**，若多租户共享前缀风险不可接受。许多安全告警与「共享前缀」研究假设相关。

### Q9：压缩追问——能否排除某些层？细粒度比特？

可以：**排除**如最终 LM head 等层不量化；KV cache 也可保持未量化；可用 **更细粒度**方案（口播举例部分层 **5-bit / 7-bit**）。质量不满意时，在现有工具链上**回调压缩力度**通常可行。

### Q10：有人说「量化到 FP8」，还要注意什么？

**Dan Alistarh** 提醒：口头「FP8」可能实际是 **MXFP8** 等不同微缩放标准——务必核对真正写入的格式。Georg 侧补充：可保留部分层/KV 不量化。另一 justification：很多前沿开源权重（Qwen / DeepSeek / Mistral 等）**厂商已直接发 FP8**，甚至训练即 FP8，说明业界已视其为「够安全」的默认档。

### Q11：Red Hat 在开源推理上的商业逻辑？

类比 Linux：**在开源上做企业支持**；成为专家的方式就是深度参与并维护开源（现场轻松收束，非产品条款宣读）。

（个别问答转写受现场麦与噪声影响；不确定数字或专名已标「以屏幕为准」，不编造。）

---

## 13. 社区收束与下场

![Closing Remarks](slides/79_closing.webp)

![Bi-weekly Office Hours](slides/80_office_hours_cta.webp)

双周虚拟 Office Hours：**every other Thursday 20:00 CET**；可回看。

![Survey](slides/81_survey.webp)

问卷：`red.ht/vienna-vllm-meetup-survey`（3 题）。

![Thank you](slides/82_thank_you.webp)

（收尾页模板日期印成 **24 February 2026**，与本场 **March** Meetup 不一致——**以活动实际日期与标题为准**；本页仅作收束，不用作问答配图。）

感谢 NTS / NVIDIA / Canva / 讲者与线上听众。完整录像与幻灯片由 Red Hat AI 传播（X 线程汇总时间戳与要点）。

---

## 14. 工程经验

1. **V0 功能矩阵撑不住交叉特性**：投机 × 前缀缓存 × FP8 KV × 结构化输出 × Disagg 等在 V1 统一后才「可组合」；`v0.10.2` EOL V0 是运营断点。  
2. **Async Scheduling 的 3–15% 是吞吐**：对小模型 / 稀疏 MoE / 结构化输出等 CPU-bound 路径最明显；别写成 Acceptance Rate。  
3. **Wide EP 数字带 P/D 后缀**：H200 **7.1k / 2.2k tok/s/GPU**，GB200 **26.2k / 10.1k**——比较时对齐 Prefill vs Decode。  
4. **FP8 仍是「第一档」生产量化**：研究与 Canva 实践都指向近无损 + 易用（`FP8_DYNAMIC`、可无校准）。  
5. **W4A4 不是换 INT4 那么简单**：格式（NVFP4/MXFP4）与算法（MR-GPTQ）强绑定；标准旋转对两种格式收益不对称。  
6. **Accuracy recovery ≠ 推理加速比**：97–99% 是精度恢复；QuTLASS/端到端 × 才是速度。  
7. **投机解码的接受率是机制指标**：加速来自「每步提交多个 token」；Canva 的 **~2× TBT** 是延迟口径。  
8. **生产集成优先 AsyncEngine**：已有 RPC/发布体系时，不要为了 OpenAI HTTP 壳拆掉平台能力。  
9. **大权重与镜像生命周期解耦**：130 GiB 烘焙 → 构建/仓库双爆；S3 + streamer 把冷启动从分钟打到秒级（**8 min → 10 s** 是加载时间）。  
10. **前缀缓存默认开、开销约 1%**：系统提示与多轮是最甜区。  
11. **MoE 通信主故事是 All2All**：Dense TP 的 AllReduce 直觉不能硬套；专家不均衡在 DeepSeek 上稳定可测。  
12. **Disagg 让并行搜索空间爆炸**：规则失效时用 AIConfigurator 一类工具 + 实测。  
13. **安全默认不替你挡所有枪**：cache 隔离、代理限流、少开 dev mode；多模态预处理是重灾区。  
14. **本机玩具 vs 服务引擎**：Ollama 友好单请求；vLLM 预分配显存、吃批处理——选型看 batch 与前缀共享。

---

## 15. 数字核对与口播勘误

| 主题 | 屏幕 / 官方 / 可靠来源 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 场次日期 | 标题 **March 11, 2026**；deck **12 March 2026**；当地 Meetup **Mar 12** | Office Hours 美东日历 **Mar 12**——跨时区标注，不互相否定 |
| 主持 | **Saša Zelenović** | Sasha Zelenovich |
| Michael | **Michael Goin** / mgoin | Goen / Gohan / Going |
| 量化讲者 | **Dan Alistarh** | Dan Alster / Alistar |
| 投机讲者 | **Eldar Kurtić** | Eldar |
| MoE 讲者 | **Dan Blanaru** | — |
| Canva 讲者 | **Georg Narodoslawsky** | Guillaume Nairoz-Doslowski |
| 引擎名 | **vLLM** | VLM / VLLA / VM |
| Stars / Slack | 屏幕 **70K+** stars；**10K+** Slack；**>2000** 贡献者 | 欢迎口播 1.9M installs/周等，与页并存时 **以屏幕页为准** |
| Async Scheduling | **3–15% throughput** | 勿写成加速比/Acceptance Rate |
| Wide EP H200 | **7.1k** tok/s/GPU **P**；**2.2K** **D** | 「7.1 / 2.2」需带 P/D |
| Wide EP GB200 | **26.2k** P；**10.1K** D | 推文摘要一致 |
| FP8 | **essentially lossless**；Canva **~1.5×** e2e；显存约半 | 「无损」是工程近似 |
| MR-GPTQ | 推文 **97–99% recovery on NVFP4** | 细表以论文为准 |
| Canva MAU | 标题 **260M**；一览页 **265M+** | 两者并存时正文写明来源 |
| 权重加载 | 柱顶印 **S3 Download 468 s**、**Tensorizer 43 s**、**Run:ai 10 s**；右上 **13 GB/s** | 口播约 8 min / ~40 s / ~10 s（468 s ≈ 7.8 min）；是**启动加载**，非推理加速 |
| 量化 W4A4 表 Recovery % | 基线 100；NVFP4 GPTQ **95.92**、SmoothQuant **95.90**；MXFP4 QuaRot **79.70** | **准确率恢复**，非推理加速比 |
| Canva 连续批处理 | 箭头旁 **3.5x \| 1.3x**；纵轴 Throughput (req/s)，横轴 p50 Latency per User | 吞吐与 p50 延迟随并发上升的对照标注，非 Acceptance Rate |
| torch.compile 融合 | 屏幕 **~7% / ~11% / ~3% / ~10% / ~8% / ~10% improvement** | 百分比，非加速倍数 |
| DeepSeek R1 NVFP4 p-024 | 左 **4xB200 \| 5000 ISL \| 200 OSL \| 32 Concurrency**，**1.6x faster**；右 **8K input / 1K output**，**2x faster 0.14 → 0.17** | — |
| Mistral disagg ITL | P99 **880/878 ms** vs **110/130 ms**（Mean / Last） | 口播「P99 好一个数量级」；以屏幕表为准 |
| Acceptance lengths | k=7：Coding **2.53**、Math **3.08**、Summarization **2.33** | **接受长度**，非加速比 |
| Kimi K2 thinking | 口播 **1 trillion parameters**；**2 bits/parameter** 时 GSM 损失平均 **<1 point**；ternary 约 **2–3 points** | ASR「Kim K2」「turnary」 |
| APC 开销 | 约 **1%** | — |
| n-gram 投机 | 约 **2× on TBT**；调参约 **10%** | 「engram」→ **n-gram** |
| Thank you 页日期 | 印 **24 February 2026** | 模板残留；**以 March Meetup 为准** |
| 议程变更 | 屏幕为 **Open Discussion & Q&A** | Luma 曾写 Dynamo/llm-d 专场 |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / 博文为准**。

---

## 16. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=CXrECamqHg8 |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 合集投影片 | https://docs.google.com/presentation/d/1Hw9B0gOQ8hezOEJmM8g99mvgsIKk8QFwe0ibNfcH0h4 |
| Canva deck | https://www.canva.com/design/DAXC4m1tqaU/4PacdM7IgXVugj9XQTbD5w/view |
| Luma 活动 | https://luma.com/5yh233m8 |
| 问卷 | https://red.ht/vienna-vllm-meetup-survey |
| Speculator 模型 | https://huggingface.co/collections/RedHatAI/speculator-models |
| Speculators | https://github.com/vllm-project/speculators |
| QuTLASS | https://github.com/IST-DASLab/QuTLASS |
| ACL 2025 量化权衡 | https://arxiv.org/pdf/2411.02355 |
| NVFP4 分析 | https://www.arxiv.org/pdf/2509.23202 |
| GB200 Wide EP 博文 | https://blog.vllm.ai/2026/02/03/dsr1-gb200-part1.html |
| llm-d v0.3 博文 | https://llm-d.ai/blog/llm-d-v0.3-expanded-hardware-faster-perf-and-igw-ga |
| Slack | https://slack.vllm.ai |
| Roadmap | https://roadmap.vllm.ai |

---

## 17. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–07:00 | Saša 欢迎、社区数据、赞助、议程；NTS Christian 致辞 |
| 07:00–37:34 | Michael：目标与生态、V1、Async、MRV2、性能、投机、并行、Wide EP、Omni/RL/Agents |
| 37:34–01:00:55 | Dan Alistarh：量化动机、百万评测、FP8、W4A4、NVFP4/MXFP4、MR-GPTQ、QuTLASS |
| 01:00:55–01:23:45 | Eldar：投机解码无损机制、接受/拒绝、Speculators 资源 |
| 01:23:45–01:42:05 | Dan Blanaru：MoE 通信、EP/DP、不均衡、All2All、Disagg 组合、AIConfigurator |
| 01:42:05–02:02:40 | Georg / Canva：采用理由、AsyncEngine、权重流式加载、APC、FP8、n-gram 投机、连续批处理 |
| 02:02:40–结束 | Q&A、问卷、Networking |

---

*笔记整理自 **YouTube 英文自动字幕**（主）与 faster-whisper `small.en` 英转写（辅，用于 VAD 空洞以外的交叉核对）+ 官方 111 页合集投影片 + 源视频 1920×1080 全幅帧（量化/Canva）；专名与数字已按屏幕核对。*
