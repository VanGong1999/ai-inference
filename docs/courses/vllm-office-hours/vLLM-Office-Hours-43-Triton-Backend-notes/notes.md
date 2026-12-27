# vLLM Office Hours #43｜vLLM Triton Backend Deep Dive（2026-02-12）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周生态更新（**Streaming / Realtime API**、**vLLM-Omni 0.14.0**、**MLPerf Inference v6.0 × Qwen3-VL**、**GPT-OSS on Blackwell**、**GB200 WideEP**、一批新模型 recipes），**Shubhra Pandit** 的 **NVFP4** 量化发布解读，以及专题：**Burkhard Ringlein（IBM Research）** 对 **vLLM Triton attention backend** 的深潜（性能可移植性、Paged Attention、**Q Blocks**、**Parallel Tiled Softmax**、CUDA/HIP graphs 与 **persistent kernels**、H100 / MI300 基准、**Helion** 预览）与全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 Q&A 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #43] vLLM Triton Backend Deep Dive - February 12, 2026** |
| 视频 | https://www.youtube.com/watch?v=8QiM-i9ifFo |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 18** 集；用户 1–51 范围中的 **第 18** 集） |
| 时长 | **约 1:02:21**（本地 `ffprobe` **3741.25 s**；源片 **1920×1080**） |
| 上传日期 | **2026-02-13**（YouTube `upload_date` **20260213**；场次日期 **February 12, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager，Red Hat） |
| 项目更新 | **Michael Goin**（Principal Engineer / **vLLM Committer**，Red Hat） |
| NVFP4 专题 | **Shubhra Pandit**（Red Hat ML Research / model optimization；标题页未放照片，口播补入） |
| Triton 专题主讲 | **Burkhard Ringlein**（Research Staff Member，**IBM Research**，苏黎世） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1pku9S5VnMaGYs3xp0wMy1s9qB15xWQWCfF-Z1-8fQPc/)（导出 PDF **35** 页，**960×540 pts** → 本笔记统一 **1920×1080**；另含若干帧 Live Meet 全幅视频画面用于 Q&A） |
| 相关论文 / 博客 | Anatomy of a Triton Attention Kernel：https://arxiv.org/abs/2511.11581 · Autotuning：https://arxiv.org/abs/2505.03780 · PyTorch AMD+Triton：https://pytorch.org/blog/enabling-vllm-v1-on-amd-gpus-with-triton/ · Helion paged attn：https://pytorch.org/blog/portable-paged-attention-in-helion/ |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours · https://vllm.ai/events |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome, agenda, upcoming vLLM meetups |
| 03:41 | About vLLM |
| 06:37 | vLLM project and community update |
| 08:17 | Accelerating LLMs with NVFP4 quantization |
| 23:50 | Deep dive: vLLM-triton-backend |
| 56:20 | Live Q&A, feedback, and wrap-up |

（口播约 **23:50** 起正式交接 Burkhard；**08:17** 起含 Michael 的项目更新与随后 **Shubhra** 的 NVFP4。结尾 Thank you 页只放在收束小节，**不**当作问答截图。）

**字幕说明**：本笔记口播依据 **yt-dlp YouTube 英文自动字幕**（`en` / json3 清洗后 `transcript/en_auto_clean.srt`，**1716** 段）。字幕时间轴覆盖全片，**未发现 ≥8 s 的空白段**，故**未**再跑 faster-whisper。TubeAlfred **0 credits** 不可用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM、**Michael Goin**→Going、**ROCm**→RockeM、**AITER**→Aether、**Helion**→Helium、**Shubhra**→Chupa、**Qwen3-VL**→Quant 3 VL、**NVFP4**→NVEPT/NVFB4、**Gluon**→glue on、**CuTe DSL**→QDSL/QTSL、**Burkhard**→Brechtar、**Jan Nunta** 等拼写以听感/屏幕为准）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9（未左右裁切）。Q&A / 收束另收录源视频全幅 Meet 帧 **1920×1080**（含讲者小窗/UI chrome）。**不以**结尾 Thank you 页冒充问答画面。Live Meet 画面左侧投影片会被讲者窗挤压，故正文知识点配图优先用完整 PDF 页。

**范围**：仅本集 Office Hours **#43**。不含后续 Feb 26 Project Update、Mar 12 Vienna Meetup 等专场正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [近两周议程与后续 Office Hours](#2-近两周议程与后续-office-hours)
3. [Q1 2026 线下 Meetup 日程](#3-q1-2026-线下-meetup-日程)
4. [What is vLLM](#4-what-is-vllm)
5. [Streaming Requests & Realtime API](#5-streaming-requests--realtime-api)
6. [vLLM-Omni 0.14.0 与论文](#6-vllm-omni-0140-与论文)
7. [MLPerf Inference v6.0：Qwen3-VL + Shopify](#7-mlperf-inference-v60qwen3-vl--shopify)
8. [GPT-OSS on NVIDIA Blackwell](#8-gpt-oss-on-nvidia-blackwell)
9. [GB200 WideEP / Large-Scale Serving](#9-gb200-wideep--large-scale-serving)
10. [新模型速览：Step 3.5 Flash / GLM-OCR / Qwen3-Coder-Next / GLM-5](#10-新模型速览step-35-flash--glm-ocr--qwen3-coder-next--glm-5)
11. [Accelerating LLMs with NVFP4](#11-accelerating-llms-with-nvfp4)
12. [专题交接：vLLM Triton Backend](#12-专题交接vllm-triton-backend)
13. [Why does Triton help vLLM?](#13-why-does-triton-help-vllm)
14. [What is the Triton attention backend](#14-what-is-the-triton-attention-backend)
15. [When is the Triton attention backend used?](#15-when-is-the-triton-attention-backend-used)
16. [如何写高性能可移植 Paged Attention](#16-如何写高性能可移植-paged-attention)
17. [Kernel 要做什么：多维循环提醒](#17-kernel-要做什么多维循环提醒)
18. [Q Blocks：为 tl.dot 优化 tile](#18-q-blocks为-tldot-优化-tile)
19. [Parallel Tiled Softmax](#19-parallel-tiled-softmax)
20. [CUDA/HIP Graphs 上下文](#20-cudahip-graphs-上下文)
21. [Launch grid 与 waves](#21-launch-grid-与-waves)
22. [Persistent kernels](#22-persistent-kernels)
23. [端到端基准（H100 / MI300）](#23-端到端基准h100--mi300)
24. [Micro-benchmarks](#24-micro-benchmarks)
25. [Helion 预览](#25-helion-预览)
26. [结论与如何启用](#26-结论与如何启用)
27. [附录：为什么 Autotuning 重要](#27-附录为什么-autotuning-重要)
28. [Q&A 全记录](#28-qa-全记录)
29. [社区收束](#29-社区收束)
30. [工程经验](#30-工程经验)
31. [数字核对与口播勘误](#31-数字核对与口播勘误)
32. [本场关键链接速查](#32-本场关键链接速查)
33. [附录：本场时间线](#33-附录本场时间线)

---

## 1. 开场与嘉宾

![Office Hours 43 标题页与嘉宾](slides/01_title.webp)

**Saša**（波士顿，下午）开场：欢迎新老听众。同场 **Michael Goin**（Red Hat Principal Engineer、**vLLM maintainer/committer**）。专题嘉宾 **Burkhard**（**IBM Research**）将讲 **vLLM Triton backend**：如何仅用 **Triton** 在 **NVIDIA** 与 **AMD** GPU 上拿到 **SOTA** 性能。

另有一位标题页未配图的嘉宾：**Shubhra Pandit**（Red Hat model optimization）。她会在 Michael 项目更新与 Burkhard 深潜之间，介绍刚发布的 **NVFP4** 模型集合、原理与指标。口播里一度说成 NVFP8 / NV4，随即纠正为 **NVFP4**（**以屏幕 NVFP4 为准**）。

投影片标题：**Special Topic: vLLM-triton-backend: How to get SOTA performance on NVIDIA and AMD with just Triton · February 12, 2026**。列名三人：**Michael Goin**、**Saša Zelenović**、**Burkhard Ringlein**。

---

## 2. 近两周议程与后续 Office Hours

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」：

**vLLM Project Update**

- **Streaming Requests & Realtime API in vLLM**
- **vLLM-Omni 0.14.0**
- **MLPerf Inference v6.0 Qwen3-VL + vLLM**
- **GPT-OSS Optimizations on NVIDIA Blackwell**
- **vLLM on NVIDIA GB200**
- **Step 3.5 Flash, GLM-OCR, Qwen3-Coder-Next, GLM-5**
- **Accelerating LLMs with NVFP4 quantization**

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** vLLM Triton-backend: How to get SOTA performance on NVIDIA and AMD GPUs with just Triton
- **[Feb 26]** vLLM Project Update & Discussion（暂无专题；可回归「提问与讨论」本色）
- **[Mar 12]** Vienna vLLM Meetup Livestream（Michael 与 Saša 将在维也纳，议程仍在敲定）
- **[Mar 26]** Latest Trends in AI Agent Applications and vLLM（口播提到 **AMD** 会来讲 agent 相关；屏幕条目写的是该专题名）

底部：Register for all sessions / View previous recordings。

口播补充：本场全部录像会放 YouTube；两周后若仍无专题，就做项目更新 + 开放提问。

---

## 3. Q1 2026 线下 Meetup 日程

![Q1 2026 Meetup 日程](slides/03_meetups_q1.webp)

**「We are back on the road with in-person vLLM meetups」**。屏幕日程（***Dates subject to change. Follow @RedHat_AI on X***）：

| 城市 | 日期（屏幕） |
| --- | --- |
| Munich | February 24 |
| Pune | February 28 |
| Wellington | March 3 |
| Tokyo | March 5 |
| Auckland | March 5 |
| Hong Kong | March 7 |
| New York City (llm-d) | March 10 |
| Warsaw | March 10 |
| Vienna | March 12 |
| Beijing | March 15 |
| Boston | March 19 |
| Beijing | March 21 |
| Stockholm | March 25 |
| Mumbai | March 28 |

Michael：接下来约两个月 meetup 很密；若你在这些城市附近或想让某地办一场，跟他们说。也提到刚发了 **patch release 0.15.0.1**（语义化版本 cherry-pick）；**0.16** 还在做，本场**没有**大版本发布可讲。

---

## 4. What is vLLM

![What is vLLM](slides/04_what_is_vllm.webp)

若有人第一次来，Michael 快速对齐定义：

- **High-Throughput and Memory-Efficient** 的开源 LLM **inference engine**
- GitHub：https://github.com/vllm-project/vllm
- 安装示例：`$ uv pip install vllm --torch-backend=auto`；`$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- 屏幕要点：**70K+** stars、**800+** PRs/month、**500K++** GPUs 7×24、**2K+** contributors、Slack **10K+** members；**>2000** contributors from **>50** major companies
- **Broad Model Support**、**Flexible Device Parallelism**（TP/PP/EP/DP/Context Parallel；Disagg P/D、Disagg Encoder）、**Wide Hardware Support**（CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU、Metal、MACA、RBLN、Spyre、MLU、Kunlun 等）
- 生态条：LLM Compressor、vLLM Semantic Router 等

另有一页 **Context Parallel Deployment** 文档入口：

![Context Parallel 文档入口](slides/05_context_parallel.webp)

链接：https://docs.vllm.ai/en/latest/serving/context_parallel_deployment

口播：把 **tensor parallel** 与 **decode context parallel（DCP）** 组合，可在超长上下文场景避免「只靠 TP 把模型切到过多 GPU」的浪费——例如屏幕/口播讨论用 **TP8 + DCP2** 一类配置去服务很长 context（具体倍数以文档与实测为准）。

---

## 5. Streaming Requests & Realtime API

![Voxtral Mini 4B Realtime](slides/06_voxtral_realtime.webp)

![Streaming & Realtime API 博客](slides/07_streaming_realtime_api.webp)

- 模型卡：**Voxtral Mini 4B Realtime**（Mistral）https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602  
- 博客：https://blog.vllm.ai/2026/01/31/streaming-realtime.html  

Michael：这是开源里较早真正做 **streaming input** 的 **speech-to-text** 例子。与 Mistral（以及 Meta 等）共创：不仅 API 前端能推流，**scheduler 原生**支持在不断产出输出的同时交错新输入。对「实时对话 / 实时语音」类系统，这篇博客值得细读设计取舍。

---

## 6. vLLM-Omni 0.14.0 与论文

![vLLM-Omni 0.14.0](slides/08_vllm_omni_014.webp)

- Release：https://github.com/vllm-project/vllm-omni/releases/tag/v0.14.0  
- 论文：https://arxiv.org/abs/2602.02204  

口播：**omnimodality**（多模态输入 **与** 多模态输出）项目迎来 **首个 stable 0.14.0**，并与架构论文同期放出。欢迎试用新 API / 新模型并提 issue。

---

## 7. MLPerf Inference v6.0：Qwen3-VL + Shopify

![MLPerf Qwen3-VL + Shopify](slides/09_mlperf_qwen3vl.webp)

链接：https://mlcommons.org/2026/02/vlm-inference-shopify  

- 新一轮 **MLPerf Inference** 增加 **VLM** 基准；模型侧以 **Qwen3-VL** 为参考，数据侧有 **Shopify** 真实用例数据集公开化。  
- 口播：submission 大约还有一周左右收尾，结果有望 **3 月**左右见；**vLLM 是 reference implementation**——团队很高兴看到业界会把最新硬件上的 vLLM 推到多狠。

---

## 8. GPT-OSS on NVIDIA Blackwell

![GPT-OSS Optimizations on Blackwell](slides/10_gpt_oss_blackwell.webp)

博客：https://blog.vllm.ai/2026/02/01/gpt-oss-optimizations.html  

与 NVIDIA 合作，覆盖 **B200 / B300** 上的 GPT-OSS：新 attention / MoE kernel、大量 fusion、async scheduling、API server 侧 streaming token 输出优化等。屏幕右侧 **InferenceMax** 类图展示 **每 GPU token 吞吐** 与 **交互性/延迟** 的 Pareto 被一起推高（细节以博客为准）。

---

## 9. GB200 WideEP / Large-Scale Serving

![GB200 WideEP 博客](slides/11_gb200_wideep.webp)

博客：https://blog.vllm.ai/2026/02/03/dsr1-gb200-part1.html  

NVIDIA + Meta 等推动 **DeepSeek-R1** 在 **GB200** 上的 **Wide Expert Parallelism** 与 **Disagg P/D** 大规模部署。口播强调：不只是 GPU 算力从 H200→GB200，还有 **NVLink 域**从大约 **NVL8** 到 **NVL72** 量级的互联带宽变化，对 EP / 跨节点通信假设完全不同。

---

## 10. 新模型速览：Step 3.5 Flash / GLM-OCR / Qwen3-Coder-Next / GLM-5

![Step 3.5 Flash](slides/12_step35_flash.webp)

![GLM-OCR](slides/13_glm_ocr.webp)

![Qwen3-Coder-Next](slides/14_qwen3_coder_next.webp)

![GLM-5](slides/15_glm5.webp)

| 模型 | Recipe / 入口 | 口播要点（专名以屏幕为准） |
| --- | --- | --- |
| **Step 3.5 Flash** | https://docs.vllm.ai/projects/recipes/en/latest/StepFun/Step-3.5-Flash.html | StepFun；相对近年巨型 MoE「较小」但仍约 **196B** 参数量级、极稀疏；有强速度/性价比叙事 |
| **GLM-OCR** | https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM-OCR.html | OCR 向多模态；recipes 已就绪 |
| **Qwen3-Coder-Next** | https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-Next.html | 屏幕推文：**80B MoE / 仅 3B active**；day-0 在 **vLLM ≥ 0.15.0**；示例 `vllm serve Qwen/Qwen3-Coder-Next --tensor-parallel-size 2 --enable-auto-tool-choice --tool-call-parser qwen3_coder`；Pareto 图强调 **SWE-Bench Pro** vs 模型规模 |
| **GLM-5** | https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM5.html | 新一代 GLM；recipes 入口 |

Michael：近两周开源模型「齐射」，以上均可在 recipes 文档跟跑。

---

## 11. Accelerating LLMs with NVFP4

![NVFP4 概览与准确率恢复柱状图](slides/16_nvfp4_overview.webp)

**交接**：Michael 介绍完生态后，把话筒交给 **Shubhra Pandit**（Red Hat ML Research / model optimization）。

### 11.1 屏幕要点（以投影片为准）

- **NVFP4** 相对 **BF16** 把模型 footprint 降到约 **~3×** 更小；相对 **FP8** 约 **~1.5–1.8×** 更小。  
- 省下的显存可换成更大 **batch** / 更高并发。  
- **Hierarchical scaling** 保动态范围。  
- **70B+** 与大型 **MoE**：相对 BF16 可恢复约 **~98–99%** 准确率。  
- 规模越大，恢复越好；大模型往往 **几乎不用手调**。  
- 覆盖 **8B–400B+** 的 dense / MoE（Llama / Qwen / Mistral 等家族）。  
- 可在 **vLLM** 部署；**NVIDIA Blackwell（B200）** 上有原生 **FP4** 加速。  
- 右图标题：**Average Accuracy Recovery Across Models**（纵轴是 **Average Accuracy Recovery vs. BF16 (%)**，不是吞吐加速比）。字幕注明：对各模型在 **OpenLLMv1 / OpenLLMv2 / HumanEval** 上取平均。柱状高度大多落在约 **96%–100%+** 区间（例如描述中可见 **Llama-3.1-70B ≈ 98.52%**、**Llama-4-Scout ≈ 99.63%**、**Qwen2.5-235B-A22B ≈ 100.04%** 等——**逐柱精确值以屏幕为准**）。

链接入口（幻灯片「Blog | HF Model Collection」，PDF 超链接）：

- Blog：https://developers.redhat.com/articles/2026/02/04/accelerating-large-language-models-nvfp4-quantization
- HF Model Collection：https://huggingface.co/collections/RedHatAI/nvfp4-models

### 11.2 口播展开

1. **压什么**：权重与激活都压到 **4-bit floating point**（输入激活亦然）。  
2. **为何划算**：大模型推理里 **权重+激活占显存** 常是硬约束；变小 → 更大 batch / 更高 concurrency。  
3. **层级缩放**：不是「整张 tensor 一把尺」。小 block 大约 **16** 个值一组，每组有自己的 **FP8 scale**，整张 tensor 再叠一层更高精度 scale → 保住低精度下易丢的动态范围；block 小，还能跟局部分布起伏。  
4. **准确率趋势**：大 dense / 大 MoE（**70B+**）通常回到 BF16 的约 **98%** 量级；中等模型紧随；小模型波动更大——超低精度常见现象。趋势：**越大越稳**。  
5. **调参**：大模型多数情况 **标准 NVFP4 recipe 就够**，省掉海量手工搜索。  
6. **产物**：Hugging Face 上的 **NVFP4 model collection** + model card 评测；**Blackwell** 上收益最大。  
7. **现场问答（MXFP4）**：有人问是否同样适用于 **MXFP4**。Shubhra：另一团队看过 MXFP4，似乎 **更大 group size** 更合适；她们主攻 **NVFP4**（口播 ASR 出现「V100 systems」，与屏幕 **Blackwell** 叙述不一致 → **以屏幕 Blackwell / 博客为准**，并写入勘误）。她表示 MXFP4 设定不能直接照搬，可后再把对比材料补到聊天区。

---

## 12. 专题交接：vLLM Triton Backend

![专题标题页 Burkhard](slides/17_special_topic_triton.webp)

![Outline](slides/18_outline.webp)

约 **23:50**：Saša / Michael 致谢 Shubhra，交接 **Burkhard Ringlein**（IBM Research，苏黎世，当地已是夜间）。

**Burkhard 自我介绍与议程（约 25 分钟）**：

1. **Why does Triton help vLLM?**  
2. **What is the Triton attention backend?** / **when is it used?**  
3. **Paged Attention in Triton**：如何写出高性能 kernel——**Q blocks**、**Parallel Tiled Softmax**、**launch grid** 与 **CUDA graphs**  
4. **Benchmarking**  
5. **Preview: Paged Attention in Helion**

一句话定义 **Triton**：用 **Python** 写 matmul / attention 一类 kernel 的 DSL，再编译到不同 GPU。

---

## 13. Why does Triton help vLLM?

![Why does Triton help vLLM](slides/19_why_triton.webp)

vLLM 目标是：**任意平台、任意模型、任意并行策略**上尽量最好的性能 → 每个 GPU 族都需要够强的 kernel。两条路：

1. **海量定制 kernel**（每个架构 × 每个模型族各写一套……）  
2. 写 **少量、但 performance-portable** 的 kernel  

投影片引用 Wikipedia 式定义：**Performance portability** = 程序在不同平台上仍能有效运行。

**Triton 的位置**：

- **Tile 编程模型** + 合适抽象层：既能表达复杂优化，又尽量 **硬件无关**。  
- 程序员只声明例如二维 block / `tl.range`；**编译器 + autotune** 决定如何把 block 拆到具体 GPU 的更优形状。  
- **configurations（超参）** 让同一份源码适配不同硬件。

口播比喻：同一行「定义 2D block」的代码，在假设 GPU-1 上可能拆成两块大方块，在另一平台拆成更「扁而宽」的四块——由编译器/autotune 试出来。

---

## 14. What is the Triton attention backend

![What is the Triton attention backend](slides/20_what_is_triton_attn.webp)

- Attention **性能关键**；不同模型族常绑不同库。  
- vLLM 把它们收进统一的 **attention backends** API（与更「规整」的 linear / layernorm 分离）。  
- 已有多种 backend（FlashAttention、FlashInfer、ROCm/AITER、各类 MLA……详见文档）。  

**为什么还要再做一个？**

- **Performance Portability**  
- **同一份源码**跑在 **NVIDIA、AMD、Intel GPU**  
- **唯一原生内嵌在 vLLM、无额外外部依赖** 的 attention backend（理论上还可走 **triton-cpu**）  
- 主要由 **IBM Research + Red Hat** 推动，社区后续大量贡献——致谢

口播补充：FlashAttention / FlashInfer 偏 CUDA 世界；ROCm 侧有走 **AITER** 的路径；Triton backend 则是 **纯 Triton** 实现。

---

## 15. When is the Triton attention backend used?

![When is it used](slides/21_when_used.webp)

屏幕列表：

- **AMD GPU（ROCm）上的默认**  
- **Intel XPU + float32**  
- 需要特定能力的模型 / 特性：  
  - **ALiBi sqrt**（StepFun audio 等）  
  - **Sink Tokens / GPT-OSS**（尤其 **pre-Hopper**）  
  - **head_size < 32** 的模型  
  - **全部 attention 类型**（encoder / decoder）  
  - **Multimodal prefix** 支持  
- **Fallback**：FlashInfer / flash_attn / AITER **没装上或 import 失败**时 → Triton backend **永远可用**  
- 支持 **Batch Invariance**

口播：pre-Hopper / 非最新 CUDA 架构上若要用 GPT-OSS 的 sink tokens，其他 backend 可能不够，Triton 侧有覆盖。

---

## 16. 如何写高性能可移植 Paged Attention

![How to write high-performance portable paged attention](slides/22_how_to_write_kernel.webp)

方法论（他们一年多实践的浓缩）：

1. **大量 Micro-benchmarks**  
   - 覆盖 prefill-heavy / decode-heavy / mixed、不同 batch、不同长度  
   - **多 GPU** 上跑  
   - **E2E 重要，但有时误导**（别的层成瓶颈时，kernel 再快也看不出来；或反之）  
2. 对 **paged attention** 本身：  
   - 为 **`tl.dot`** 优化 tile  
   - 提高 **GQA** 的 cache reuse  
   - 在不同并行切分之间做 **仔细权衡**  
3. **Autotuning**，再把配置选择 **压成启发式**（如 if/else 决策树，对多数 case「够好」）  
4. 细节论文：**The Anatomy of a Triton Attention Kernel** → https://arxiv.org/abs/2511.11581  

口播：项目初期**并不**一上来就嵌进 vLLM E2E；先做 API 兼容的小 kernel + 微基准，再接框架。屏幕右侧示例图比较 FlashAttention 与多个 Triton 变体在不同 decode_share 下的曲线——同一套数据换排序角度，结论观感会大不一样，这正是微基准的价值。

---

## 17. Kernel 要做什么：多维循环提醒

![Reminder: nested loops over batch / tokens / heads / paged KV](slides/23_kernel_reminder.webp)

逻辑骨架（屏幕）：

- 对 batch 里每个 query  
  - 对该 request 的每个 query token  
    - 对每个 query head & kv head  
      - 对（paged 的）K/V 里每个 token：做注意力  

图中**未**画 causal mask、sliding window 等。完整叙事另见：

- https://pytorch.org/blog/enabling-vllm-v1-on-amd-gpus-with-triton/  
- 以及前述 anatomy 论文  

口播提到同事 **Tom Panel**（拼写以听感为准）在 PyTorch 博客写过 AMD + Triton 上跑 vLLM v1 的细节。

---

## 18. Q Blocks：为 tl.dot 优化 tile

![Optimize tile sizes for tl.dot → Q Blocks](slides/24_q_blocks.webp)

**问题**：高性能依赖 Triton’s **`tl.dot`**；喂进去的 tile 太「瘦」就榨不出硬件矩阵单元。

**约束**：

- K/V 侧受 **page size** 限制，扩展空间有限 → 更多从 **Q 侧**想办法。  
- **GQA**：同一 KV head 对应多个 query heads → 一次加载该 KV head 对应的**全部** query heads，提高 **cache reuse**。  
- 仍不够并行时：再把**多个 query tokens** 打进同一个 work item → 即 **Q-Blocks**（屏幕三维立方体示意：heads × tokens × head_dim）。

**Launch grid**：典型以 **batch_size × num_kv_heads** 为网格维度，每个 instance 吃掉一个 Q-Block。

**Autotune 例子（屏幕，以屏幕为准）**：

| 平台 | 设定（Llama 3：32 query heads / 8 kv heads） |
| --- | --- |
| **H100** | `BLOCK_M = 4`，`BLOCK_Q = 4` |
| **MI300** | `BLOCK_M = 64`，`BLOCK_Q = 16` |

同一套源码，不同 GPU 选出差一个数量级的 tile——这就是 portability + autotune 的直观例子。

**Decode 的痛点**：decode 每步往往只有 **1** 个 query token，「多 token 填 Q-Block」失效 → 需要下一节的额外并行。

---

## 19. Parallel Tiled Softmax

![Add Parallelization: Parallel Tiled Softmax](slides/25_parallel_tiled_softmax.webp)

**动机**：原先主要沿 **num_heads** 与 **batch_size** 并行 → decode / 长上下文时 **SM 吃不饱**。

**做法**：把**单个 request** 的序列维再切成很多 tile；各 tile 算部分结果，再用 **online softmax** 做 reduction。

**坑**：Triton **没有全局 barrier** → 实际变成 **两个 kernel**（算部分 → reduce）。

**权衡**：多并行 vs **额外 launch 开销**。用启发式决定何时启用（例如 decode 数量相关）；**full CUDA graphs** 能缓解 launch 税。

口播归功同事 **Jan Nunta**（苏黎世，拼写以听感为准）在这条线上的工作。图示：TILE 0…31 既可串成一条，也可分成 SEGMENT 0…3 再 **REDUCTION**。

---

## 20. CUDA/HIP Graphs 上下文

![partial & full CUDA/HIP graphs in vLLM](slides/26_cuda_graphs_context.webp)

- 早先 attention backends 多在 **eager** 执行。  
- **2025** 起逐步接到 **full CUDA graphs**（HIP 同理）。  
- 权衡：**录制的时间与显存** vs （往往不大的）性能收益。  
- Graph 会「冻住」：**参数/指针** 与 **launch grid**。  
- 文档：https://docs.vllm.ai/en/latest/design/cuda_graphs.html#overview  

---

## 21. Launch grid 与 waves

![CUDA graphs & launch grids](slides/27_launch_grids.webp)

NVIDIA 性能指南背景（屏幕链到 dl-performance-gpu-background）：

- GPU 上线程按 **wave** 调度；理想情况吃满（几乎）全部 SM。  
- 若 thread-block 数 > SM 数 → **多波**部分占用。  
- 玩具例子：8 个 SM、12 个 block → 两波；若这是 **CUDA graph**，这个 grid **被冻住**。  
→ 为 graph 选 launch grid 时要格外小心，不能假设「下次 batch 变了 grid 还能跟着变」。

---

## 22. Persistent kernels

![Persistent kernels](slides/28_persistent_kernels.webp)

目标：在 full graph 下仍能吃满 GPU，且 **不让 launch grid 依赖 batch size**。

要点：

- Triton kernel **launch overhead** 可到约 **200 µs** 量级 → 小/中请求时可能主导耗时。  
- Attention 层也要能进 **CUDA/HIP graphs**。  
- → **Persistent kernels**：加 **外层 loop**；grid 固定。  
- **真实 batch size / seqlen** 等 metadata 放在 **GPU 上的 tensor** 里，冻结的 kernel 仍可读到更新后的值（不能只靠标量参数「冻死」）。  
- 额外好处：降低 GPU 侧 scheduler 压力。

口播：eager 模式不一定需要这套；上了 full graph 才「痛感」明显。

---

## 23. 端到端基准（H100 / MI300）

![Benchmarking from October 2025](slides/29_benchmarking.webp)

**实验设定（屏幕原文）**：

- vLLM **latency** benchmark；模型 **Llama-3.1-8B**  
- **batch size = 1**，**input length = 500** tokens，随机数据  
- 横轴：**output length [tokens]**；纵轴：**normalized latency**（越低越好）  
- **Triton Static Launch Grid** 实验使用 **full CUDA/HIP graphs**；其余为 piecewise graphs  

**曲线图例（学习曲线）**：Triton Baseline → Q Block → Q Block + Par TS → **Static Launch Grid**；H100 上对照 **FlashAttention V3 (CUDA)**。

**屏幕结论**：

| 平台 | 结论 |
| --- | --- |
| **NVIDIA H100** | 长 decode 请求上达到 **FlashAttention3** 的 **100.7%**（即 **端到端延迟意义下 Triton 更快一点**） |
| 代码量对比 | 约 **~800 LoC Triton** vs **~70,000 LoC CUDA**（约 **~528** 个 kernel 版本） |
| **AMD MI300** | 自称 SOTA；过去约 **6** 个月提速 **5.8×** |
| 可移植性 | **同一套 Triton kernels** 跑两边 |

口播：一年前紫色 baseline 大约比 CUDA **慢 6 倍**；经过 Q-Block / 并行 softmax / static grid 等，最终在该基准上略超 FA3。强调这与「为每个架构手写 500+ 版本 CUDA」是相反哲学。

> 读图注意：纵轴是 **latency**，**100.7%** 是相对 FA3 的性能占比（更高更好的「达到 FA3 的 100.7%」），**不要**和 MI300 的 **5.8×** 学习曲线加速、或 NVFP4 的准确率恢复百分比混用。

---

## 24. Micro-benchmarks

![Micro-Benchmarks simple examples](slides/30_microbenchmarks.webp)

四宫格（均为 **normalized latency in ms，越低越好**，对数纵轴）：

| 图 | 内容 |
| --- | --- |
| (a) H100，按 max seqlen 分面 | 对照 **flash_attn**；系列含 Triton naive / parallel tiled / **GQA opt** |
| (b) MI300，按 max seqlen 分面 | 无 flash_attn 对照；**GQA opt** 通常最低 |
| (c) H100，按 decode_share 分面 | decode_share ∈ {0.0, 0.5, 1.0} |
| (d) MI300，按 decode_share 分面 | 同左 |

口播：同一数据换「按长度切」还是「按 prefill/decode 比例切」，故事完全不同——这就是为什么不能只看一个 E2E 数字。

---

## 25. Helion 预览

![Helion: The new kid on the block?](slides/31_helion.webp)

- **Helion**：PyTorch 新 DSL；可理解为 **「tiled PyTorch」** 或 **更高层的 Triton**，目标是更强的 performance portability。  
- 他们用 Helion 实现了（简化版）paged attention，并写了博客：https://pytorch.org/blog/portable-paged-attention-in-helion/  
- 代码：**vLLM draft PR #27293**  

口播：早期博客约摸到 Hopper 上 **~90%** 性能；后来找到 Helion 里可走「**2.5D**」混合（Triton 里常被迫二选一：2D vs 3D kernel），有场景能超过当时的 Triton 写法。强调 **仍早**，但是值得跟。

---

## 26. 结论与如何启用

![Conclusion](slides/32_conclusion.webp)

屏幕结论：

1. 面对模型 / 推理优化 / 硬件的「寒武纪爆发」，需要 **performance portability**。  
2. 做出了 **triton-only、功能完整** 的 vLLM attention backend，并达到 SOTA 级表现：  
   - 靠微基准 + profiling 迭代抬高 GPU 利用率  
   - H100 上相对 FlashAttention3：**100.7%**（E2E latency）  
3. **AMD 默认**；同一份 single-source kernel 也可跑 **NVIDIA & Intel**。

**安装 / 运行（屏幕）**：

```bash
# integrated in vllm
pip install vllm
# (no further dependencies)

export VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1
# only in cases where it is not the default

vllm serve meta-llama/Llama-3.1-8B-Instruct
```

联系人（屏幕）：**Dr. Burkhard Ringlein** · `ngl@zurich.ibm.com` · LinkedIn `burkhard-ringlein`。

---

## 27. 附录：为什么 Autotuning 重要

![Appendix: Why autotuning matters](slides/33_appendix_autotuning.webp)

实验（屏幕）：

- 用例：flash attn v2 设定下，**Llama3-8b**，**2048** prompt tokens，**batch 64**，**A100**  
- Triton：比较约 **450** 种 configuration（block size 等）  
- flash_attn v2：比较相关约 **30** 个模板（sm80、fp16、不同矩阵形状等）  

洞察：

- Triton 使用大约 **2×** 更多 specialized instructions  
- 生成大约 **10×** 更大的 binaries（software pipelining、loop unrolling 等）  

全文：https://arxiv.org/abs/2505.03780 （*GPU Performance Portability needs Autotuning*）

---

## 28. Q&A 全记录

正式章节戳记约 **56:20**，但 Burkhard 收束后聊天区问题已开始（约 **51:50+**）。以下按讨论顺序整理。**不以** Thank you 页充当问答截图。

![Q&A 开始（Meet 全幅）](slides/36_video_qa_start.webp)

### 28.1 FlashAttention 4 vs 最新 Triton？

**问**：有没有 FA4 相对最新 Triton backend 的新数据？

**答（Burkhard）**：**还没有**。他点名：**Blackwell** 上 Triton 性能仍有待加强，所以那边实验也还没认真做。

**Michael 补充**：即便在 Triton 生态内部，面向 Blackwell 也出现往更低层走的路线——口播 ASR「glue on」，结合语境应为 **Gluon**（仍大量用 Triton 思想/中间层，但不一定走经典 Triton 前端）。社区同时存在：

- **向下**（Gluon 等）：更硬件特定  
- **向上**（**Helion**）：更高层、更强调 portability  

「长期谁赢」可以下注围观。

### 28.2 Helion 现在怎样？能超 Triton 吗？

**Burkhard**：对 Helion 很兴奋，但仍早。博客阶段在 Hopper 大约到 **~90%**；后来发现 Helion 可做类似 **2.5D** 的混合（Triton 里常被迫在 2D / 3D kernel 间二选一），长 prefill 等场景已能**超过**他们当时的 Triton kernel——仍需大量实验。

**Michael**：对 Helion 兴趣很大；对 **attention** 场景略谨慎。vLLM 近几周已有早期基础设施开始接 Helion。

![讨论 Cutlass / Helion](slides/37_video_qa_cutlass_triton.webp)

### 28.3 开发者是否在从 CUDA 迁到 Triton？

**Michael**：作为写 kernel 的人与社区观察者——**很多人在写 Triton**；入门比 CUDA 友好；迭代留在 **Python / PyTorch**；`torch.compile` 的 Inductor 后端也大量生成 Triton。开放问题是：硬件越来越难写的 **GEMM**、以及复杂 **attention**，Triton 是否「永远够用」。中途麦克风一度「机器人音」，稍后恢复。

**Burkhard**：没有单一答案。他特别喜欢三点：留在 Python、**vendor agnostic**、以及可用 **NumPy 模拟** Triton kernel 来验证逻辑正确性。

### 28.4 Cutlass vs Triton？

**Burkhard**：取决于用例与目标平台；他本人几乎没用过 Cutlass。

**Michael**：

- Cutlass **更难、更不灵活**；若不是在写 **GEMM / 矩阵乘**，对 element-wise、量化、memory-bound 算子往往不划算；还有一些低延迟相关问题。  
- 他们仍大量用 Cutlass，也因此更期待 **CuTe DSL / Pythonic Cutlass**（口播 ASR：QDSL/QTSL）。  
- **只服务 NVIDIA**；而且通常要为**特定 GPU 微架构**各写一版。  
- 抽象越低，越要针对矩阵「对称性」等细节调优；一旦 **tensor parallel** 把矩阵切到多卡，形状/对称性变了，原 kernel 可能突然变差。  
- **Triton / Helion** 更易随场景调整。

![Helion / 新人路径讨论](slides/38_video_qa_helion.webp)

### 28.5 新人该学 CUDA 还是 Triton？（提问者口播名 Ryan）

**Burkhard**：**先 Triton（或更高层的 PyTorch tensor 编程）**。CUDA 要啃大量指针与语言语义；Triton 挡掉一大层。仍需理解 SM、线程、**SPMD** 模型，但不必一上来就掌握完整 grid 细节。

**Michael**：完全同意。建议：

1. 用 Triton 这类 **tensor 级**语言写；  
2. 再用 **Nsight Systems** 等看清编译结果与 **PTX**（可读的 NVIDIA「汇编」层）；  
3. 从高层 op / 编译器一路追到硬件发射——是「速通」硬件直觉的方式，比先陷进 C++ CUDA 语义更有用。

**Burkhard 练习建议**：做完 Triton 官方 matmul tutorial 后**故意加扭曲**（换 tiling、塞个标量 op，不必有业务意义）→ 再开 **Nsight** 类工具（口播 ASR「NvSizer / NvCompute」，对应 **Nsight** 工具族，**以常用工具名为准**）看指令与利用率。

![继续讨论](slides/39_video_qa_continue.webp)

---

## 29. 社区收束

![Get involved](slides/34_get_involved.webp)

![Thank you](slides/35_thank_you.webp)

![致谢画面](slides/40_video_wrap_thanks.webp)

**Get involved** 页常规 CTA：贡献关键特性 / 评论 PR / 参与 RFC / good first issue；给 Office Hours 反馈；加入 Developer Slack；Red Hat 招聘 vLLM 工程师。

Michael：略微超时；感谢大家留下；特别感谢 **Burkhard** 与 **Shubhra**；两周后见。Thank you 页文案写「see you next week」，与双周日程口播略不一致 → **以口播「next 2 weeks」与议程页 Feb 26 为准**。

---

## 30. 工程经验

1. **性能可移植性是战略，不是口号**：面对「模型 × 优化 × 硬件」组合爆炸，与其维护数百个 CUDA 特化版本，不如用 Triton 这类 tile DSL + autotune 换「一份源码、多平台」。本场用 **~800 LoC Triton vs ~70k LoC / ~528 kernels CUDA** 把对比说死。  
2. **Attention backend 要当一等公民 API**：把 FlashInfer / FA / AITER / Triton 收到同一抽象后，才能谈默认策略、特性缺口（sink tokens、ALiBi sqrt、multimodal prefix）与 fallback。  
3. **Triton backend 的产品定位=默认（AMD）+ 特性补洞 + 永远可 fallback**：无额外依赖、跟 PyTorch 同命运，这在「客户机器装不上 flash_attn」时极值钱。  
4. **先微基准，再 E2E，两者缺一不可**：微基准揭示「哪类 batch 被哪版 kernel 打脸」；E2E 防止「kernel 很快但接不进 CUDA graph / scheduler」。E2E 有时会**掩盖** kernel 真差异。  
5. **为 `tl.dot` 设计 work item（Q-Blocks）**：GQA 一次吃齐共享同一 KV head 的 query heads，再用多 query tokens 填满 tile；**H100 与 MI300 的最优 BLOCK 可差一个数量级**——autotune / 启发式必须进主路径。  
6. **Decode 与长上下文要另开并行轴**：仅靠 batch×heads 不够；序列维切 tile + online softmax reduction；Triton 无全局 barrier → **双 kernel**；用启发式与 **full graphs** 打 launch 税。  
7. **上了 full CUDA/HIP graph，就要认真做 persistent kernel**：grid 被冻住；batch/seqlen 只能走 GPU 侧 metadata；否则要么退回 eager，要么小请求被 **~200 µs** launch 吃掉。  
8. **读基准先读坐标**：本场 **100.7%** 是相对 FA3 的 E2E 延迟表现；**5.8×** 是 MI300 上六个月的自身学习曲线；NVFP4 图是 **准确率恢复 %**——三者**都不是**「互相可换算的加速比」。  
9. **NVFP4：层级 scale + 小 block（~16）** 是保精度关键；**70B+** 往往 98–99% 恢复且少调参；收益峰值在 **Blackwell 原生 FP4**。MXFP4 别假设同超参。  
10. **新人路径：Triton/PyTorch → 故意改 tiling → Nsight/PTX**，比一上来 CUDA C++ 更高效；Cutlass 留给真正的 GEMM 专家路径，并留意 TP 切分后「对称性假设」失效。  
11. **Helion / Gluon 代表上下两个未来**：一个更高层可移植，一个更低层挖硬件；vLLM 两边都在探，attention 上对 Helion 保持谨慎乐观。  
12. **办公时间节奏**：双周更新 + 深潜嘉宾；meetup 密集期用直播（Vienna）补齐不能到场的人；patch release（如 **0.15.0.1**）也要在更新里点名。

---

## 31. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR | 处理 |
| --- | --- | --- | --- |
| 场次时长 | `ffprobe` **3741.25 s** ≈ **1:02:21** | 描述约 1:02:22 | 一致量级 |
| Stars / 贡献者 | **70K+** stars；**2K+** / **>2000** contributors；Slack **10K+** | 同量级 | 以屏幕为准 |
| Patch | **0.15.0.1**；**0.16** 仍在做 | 「point one」 | 以屏幕/口播补丁号为准 |
| NVFP4 footprint | vs BF16 **~3×**；vs FP8 **~1.5–1.8×** | 「roughly three」「up to 1.8」 | 以屏幕为准 |
| NVFP4 准确率 | **70B+ / Large MoE ~98–99%** of BF16 | 「around 98%」 | 以屏幕 **98–99%** 为准；图为 **recovery %** 非加速比 |
| Block size | 约 **16** values/block + FP8 scale + tensor scale | 「roughly 16」 | 一致 |
| 模型范围 | **8B–400B+** | 「8 billion up to like 400 billion」 | 一致 |
| 原生加速平台 | 屏幕 **Blackwell (B200)** | ASR「V100 systems」 | **以屏幕 Blackwell 为准**；记入勘误 |
| H100 vs FA3 | **100.7%**（长 decode，E2E latency） | 「0.7% faster」 | 一致；表示略快于 FA3 |
| 代码量 | **~800 LoC** Triton vs **~70,000 LoC** CUDA（**~528** kernel versions） | 「800」「70,000」「500」 | 以屏幕为准 |
| MI300 学习曲线 | **5.8×** / 约 6 months | 「roughly six times over six months」 | 以屏幕 **5.8×** 为准 |
| 一年前 baseline | 口播约比 CUDA **慢 6×** | 「six times slower」 | 口播量级；图为学习曲线 |
| Q-Block 例 | H100 `BLOCK_M=4, BLOCK_Q=4`；MI300 `64 / 16` | 同 | 以屏幕为准 |
| Launch overhead | 可达约 **200 µs** | 同 | 以屏幕为准 |
| Autotune 附录 | Triton **~450** configs；FA2 **~30** templates；**2×** instructions；**10×** binary | — | 以屏幕为准 |
| Helion 早期 | 口播 Hopper **~90%**；后有场景可超 Triton | 「90%」 | 口播；以博客/PR 后续数据为准 |
| 环境变量 | `VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1` | — | 以屏幕为准 |
| 人名 | **Burkhard Ringlein**、**Saša Zelenović**、**Michael Goin**、**Shubhra Pandit** | Brechtar / Sasha / Going / Chupa | 以屏幕拼写为准 |
| 专名 ASR | vLLM、ROCm、AITER、Helion、Gluon、CuTe DSL、FlashInfer、FlashAttention、NVFP4、Qwen3-VL、GB200、NVL72 | VLM / RockeM / Aether / Helium / glue on / QDSL / Quant 3 VL / NVEPT 等 | 正文已纠正 |
| Thank you 文案 | 「see you **next week**」 | 口播「next **2 weeks**」+ 议程 **Feb 26** | **以双周日程为准** |
| Mar 26 专题 | 屏幕「Latest Trends in AI Agent Applications and vLLM」 | 口播提到 **AMD** 加盟 | 主题以屏幕为准；嘉宾以届时预告为准 |
| 同事名 | 口播 Tom Panel、Jan Nunta、提问 Ryan | 仅 ASR | **以会议显示名/博客署名为准（未在投影片截清）** |

不确定、未在屏幕读死的点：

- NVFP4 柱状图各模型精确到小数点的 recovery：描述可见若干标注，**完整逐柱以屏幕/博客为准**。  
- Shubhra 提到的 MXFP4「更大 group size」：口头，**未给数字**。  
- Helion PR **#27293** 状态与最新数字：以 GitHub 当时页面为准。  
- 「Gluon」依语境纠正；若官方另有命名以 Triton/PyTorch 发布为准。

---

## 32. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=8QiM-i9ifFo |
| 官方 slides | https://docs.google.com/presentation/d/1pku9S5VnMaGYs3xp0wMy1s9qB15xWQWCfF-Z1-8fQPc/ |
| 报名 | https://red.ht/office-hours |
| vLLM GitHub | https://github.com/vllm-project/vllm |
| Context Parallel | https://docs.vllm.ai/en/latest/serving/context_parallel_deployment |
| Streaming / Realtime 博客 | https://blog.vllm.ai/2026/01/31/streaming-realtime.html |
| NVFP4 博客（Red Hat Developers） | https://developers.redhat.com/articles/2026/02/04/accelerating-large-language-models-nvfp4-quantization |
| NVFP4 HF Collection | https://huggingface.co/collections/RedHatAI/nvfp4-models |
| Voxtral Mini 4B Realtime | https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602 |
| vLLM-Omni 0.14.0 | https://github.com/vllm-project/vllm-omni/releases/tag/v0.14.0 |
| Omni 论文 | https://arxiv.org/abs/2602.02204 |
| MLPerf × Shopify VLM | https://mlcommons.org/2026/02/vlm-inference-shopify |
| GPT-OSS × Blackwell | https://blog.vllm.ai/2026/02/01/gpt-oss-optimizations.html |
| DeepSeek-R1 × GB200 Part1 | https://blog.vllm.ai/2026/02/03/dsr1-gb200-part1.html |
| Step 3.5 Flash recipe | https://docs.vllm.ai/projects/recipes/en/latest/StepFun/Step-3.5-Flash.html |
| GLM-OCR recipe | https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM-OCR.html |
| Qwen3-Coder-Next recipe | https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-Next.html |
| GLM-5 recipe | https://docs.vllm.ai/projects/recipes/en/latest/GLM/GLM5.html |
| Anatomy of a Triton Attention Kernel | https://arxiv.org/abs/2511.11581 |
| GPU Performance Portability needs Autotuning | https://arxiv.org/abs/2505.03780 |
| Enabling vLLM V1 on AMD with Triton | https://pytorch.org/blog/enabling-vllm-v1-on-amd-gpus-with-triton/ |
| Portable Paged Attention in Helion | https://pytorch.org/blog/portable-paged-attention-in-helion/ |
| CUDA graphs 设计文档 | https://docs.vllm.ai/en/latest/design/cuda_graphs.html#overview |
| Helion draft PR | https://github.com/vllm-project/vllm/pull/27293 |
| Slack | https://slack.vllm.ai |

---

## 33. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–03:41 | 开场、嘉宾（含 Shubhra）、议程与后续 Office Hours |
| 03:41–06:37 | Meetup 日程；About vLLM；Context Parallel 一笔 |
| 06:37–08:17 | 社区/项目更新过渡（含 0.15.0.1） |
| 08:17–约 16:20 | Streaming/Realtime、Omni 0.14、MLPerf、GPT-OSS、GB200、新模型齐射 |
| 约 16:20–23:50 | **Shubhra：NVFP4** |
| 23:50–约 51:50 | **Burkhard：Triton backend 深潜** |
| 约 51:50–56:20 | 收尾结论页上的早期聊天区问答（FA4、Helion、Triton 采纳、NumPy simulate） |
| 56:20–约 1:02:00 | 正式 Q&A（Cutlass、新人路径、Nsight/PTX）与致谢 |

---

*本笔记仅覆盖 Office Hours #43。字幕来源：yt-dlp YouTube 英文自动字幕（json3 清洗）。截图：官方 Google Slides 导出页（1920×1080）+ 少量源视频 1920×1080 全幅 Meet 帧用于 Q&A/致谢。*
