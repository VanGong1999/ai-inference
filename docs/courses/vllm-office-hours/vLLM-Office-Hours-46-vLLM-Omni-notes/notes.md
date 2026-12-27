# vLLM Office Hours #46｜Intro to vLLM-Omni（2026-04-09）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** / **Michael Goin** 主持的开场与近月生态更新、**v0.17 / v0.18 / v0.19** 三连 release 要点，以及 **vLLM-Omni** 核心维护者 **Gao Han（高涵 / 屏幕 About us 写作 Han Gao）** 专题：**Omni 多模态（文/图/视频/音频）统一推理与服务**、**Stage** 抽象、离线 `Omni` / 在线 `--omni` API、**Async Chunk** 流式音频、拆分部署与 Diffusion 加速矩阵，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与讲解画面截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #46] Intro to vLLM-Omni - April 9, 2026** |
| 视频 | https://www.youtube.com/watch?v=t5pyT1OxPhQ |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 15** 集；用户 1–51 范围中的 **第 15** 集） |
| 时长 | **约 1:16:49**（本地 `ffprobe` **4608.20 s**；源片 **1920×1080**） |
| 上传日期 | **2026-04-10**（YouTube `upload_date` **20260410**；标题场次日期 **April 9, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Michael Goin**（Sr. Principal Engineer, Red Hat AI；vLLM Core Maintainer）· **Saša Zelenović**（Sr. Manager, Technical Marketing, Red Hat AI） |
| 专题嘉宾 | **Gao Han**（vLLM-Omni Core Maintainer；口播自称在 **Hong Kong**，约凌晨 **2:00** 连线） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1UcbvMcMM2SEr82OJLyALa43mwQy_uQmGooQEZRIEhmc/)（导出 PDF **55** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |
| vLLM-Omni 仓库 | https://github.com/vllm-project/vllm-omni |
| 文档 | https://docs.vllm.ai/projects/vllm-omni/en/latest |
| 论文 | Yin, Peiqi, et al. **「vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models」**，arXiv **2602.02204**（2026） |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction and welcome |
| 03:24 | vLLM community update |
| 13:03 | What's new in vLLM v0.17.0 |
| 16:27 | What's new in vLLM v0.18.0 |
| 18:49 | What's new in vLLM v0.19.0 |
| 22:05 | Intro to vLLM-Omni: What it is, how it works, how to get started, and more |
| 1:10:25 | Q&A and discussion |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en`，已转 `srt`；约 **311 KB** / **19055** 行）。TubeAlfred 未作为本集口播主源。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→V L L M / VLM / WeAnim / VR、**Gao Han**→Han Gulf / Quan、**Qwen**→Quant / Queen、**Saša**→Sasha Zelenovich、**async chunk**→sync trunk / a sync trunk、**KV cache**→TV / KB cash、**DiT / diffusion**→different / foreign、**Voxtral TTS**→Voxel TTS、**Hunyuan Image**→When an image、**llm-d**→LLMD、**Helion**→Helium、**ROCm**→Rock M、**GRPO / FlowGRPO**→G R P O 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Office Hours 主 deck + Omni 专题页取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。另附少量源视频 **1920×1080** 全幅帧（含 Meet 侧栏/摄像头），用于中途断线插话与收尾 Q&A。Q&A **不以**结尾「Thank you / Keep building」收尾页凑数；收尾页只放在收束小节。

**范围**：仅本集 Office Hours **#46**。不含后续 **Apr 16 LLM Compressor** 等场次正文。

---

## 目录

1. [开场：第 46 场、行程与议程](#1-开场第-46-场行程与议程)
2. [vLLM 是什么：生态速览](#2-vllm-是什么生态速览)
3. [近月博客与项目动态](#3-近月博客与项目动态)
4. [v0.17 / v0.18 / v0.19 三连更新](#4-v017--v018--v019-三连更新)
5. [专题交接：Intro to vLLM-Omni](#5-专题交接intro-to-vllm-omni)
6. [Omni 总览：Stage、目标与三类模型](#6-omni-总览stage目标与三类模型)
7. [用法：Omni 类、OpenAI 兼容服务与 Demo](#7-用法omni-类openai-兼容服务与-demo)
8. [模型覆盖、贡献者与安装](#8-模型覆盖贡献者与安装)
9. [系统走读：为何需要 Omni、AR vs DiT](#9-系统走读为何需要-omniar-vs-dit)
10. [主架构、硬件插件与入口重构](#10-主架构硬件插件与入口重构)
11. [原生拆分部署、流水线与 Async Chunk](#11-原生拆分部署流水线与-async-chunk)
12. [加速矩阵与 Diffusion 模块](#12-加速矩阵与-diffusion-模块)
13. [总结、发版节奏与路线图](#13-总结发版节奏与路线图)
14. [Q&A 全记录](#14-qa-全记录)
15. [社区收尾](#15-社区收尾)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：第 46 场、行程与议程

![Office Hours 46 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎回到 **第 46** 场 Office Hours。中间「被迫」放了较长假，他其实不太愿意停，但回来很兴奋。近一个月他和 **Michael** 到处跑 Meetup：口播提到 **Austria、Poland、Sweden**，以及约在 **3/30** 的 **Boston** Meetup；前一晚 Michael 还在家乡 **Knoxville** 办了场。议程很满。

自我介绍：Red Hat **Technical Marketing** 负责人之一；显示名写着 **vLLM community**，因为会议已从 Red Hat Google Meet 迁到 **vLLM Google Meet**——若报名/邮件噪音太多，欢迎反馈。

本场主题：**vLLM-Omni**。嘉宾 **Gao Han** 从中国连线（口播约 **凌晨 2 点**），是 Omni 项目 committer；类似内容曾在 **Hong Kong Meetup** 讲过、反响很好。因停更约一个半月，Michael 需要一口气过完 **三个** vLLM 正式版。

![近两周更新与下场预告](slides/02_whats_new_upcoming.webp)

投影片「Upcoming」日程（**以屏幕为准**）：

| 场次 | 主题 |
| --- | --- |
| **TODAY** | Intro to **vLLM-Omni**：Easy, fast, and cheap omni-modality serving for everyone |
| **Apr 16** | **LLM Compressor** Update：Distributed Data Parallel（**DDP**）与 Enhanced Offloading |
| **Apr 30** | Deep dive into **vLLM performance triage** |
| **May 14** | Latest Trends in **AI Agent Applications** and vLLM |
| **May 28** | **vLLM on Intel CPUs**：Benchmarks and how to get started |

左侧「Project Update」清单还包括：**P-EAGLE**、**Model Runner V2**、Extracting hidden states、**Gemma 4**、WideEP Fault Tolerance（Ray Serve LLM）、**TurboQuant**，以及 **vLLM 0.17 / 0.18 / 0.19**。

口播补充：本应双周一次，但话题太多，接下来几周会「塞得更密」；**LLM Compressor**、性能 triage、agentic、CPU 都会单场深挖。Intel 侧口播称「看到很惊艳的结果」。

---

## 2. vLLM 是什么：生态速览

![What is vLLM 生态总览](slides/03_what_is_vllm.webp)

**Michael Goin** 接手：先快速回顾「什么是 vLLM」，再过博客与三连 release，最后交给 Han。

投影片量级（**以屏幕为准**）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **75K+** |
| PRs / 月 | **2000+** |
| Slack `slack.vllm.ai` | **13K+** |
| 贡献者 | **>2500**，来自 **>50** 家主要公司 |
| 部署 | **Millions of GPU hours** deploying vLLM **24/7** |

入门命令（屏幕）：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

能力要点：

- **Broad Model Support（>100 arches）**：Llama、DeepSeek、Qwen、GPT-OSS、Gemma、Mistral、Phi、Granite、Cohere 等。
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；**Disagg Prefill/Decode**、**Disagg Encoder**。
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal、MACA、RBLN、Spyre、MLU、Kunlun 等。
- **Diverse Project Ecosystem**：点名 **LLM Compressor**、**vLLM Semantic Router**，以及本场主角 **vLLM-Omni**；口播还提到 **Speculators**、**llm-d** 等。

口播强调：流行不仅因为「好装好用」，更因为**可泛化**——上百种架构、SOTA 模型 Day-0、多硬件插件、多卡/多节点并行，以及把推理里不同计算阶段/模块做 **disaggregation**。Omni 场景里要拆的模块会更多。

---

## 3. 近月博客与项目动态

### 3.1 P-EAGLE：并行投机解码

![P-EAGLE 博客页](slides/04_p_eagle.webp)

链接：**vllm.ai/blog/p-eagle**。

要点：一种 **parallel drafting** 的投机解码——draft 模型**一次 forward** 就预测多个 token，再交由目标模型校验，而不是 draft 侧反复迭代。目标是在**中等 batch** 也仍有效，而不只在极小 batch 显灵——这对生产吞吐很关键。

### 3.2 Model Runner V2

![Model Runner v2](slides/05_model_runner_v2.webp)

链接：**vllm.ai/blog/mrv2**。

- 对标当年 **v0→v1** 那种量级的**模型运行时重构**，但主要动 **Model Runner** 内部，前端/后端用户路径尽量无感，换来速度与模块化。
- 压力测试数字（**以屏幕为准**）：
  - **1×GB200**，**Qwen3-0.6B**：吞吐 **+56%**（输入准备开销场景）。
  - **4×GB200**，**GLM-4.7-FP8 + MTP=1**：**TPOT −6.3%**（Async scheduling + Spec decoding）。
- 口播把小模型塞满 GB200 形容为「不太现实但能暴露 CPU bound」；口播约说 **50%** 吞吐提升——与屏幕 **56%** 不完全一致，**以屏幕为准**。

### 3.3 从 vLLM 抽取 Hidden States

![Extracting hidden states](slides/06_extract_hidden_states.webp)

链接：**vllm.ai/blog/extract-hidden-states**。

用途：给 **Speculators** / Eagle 类 draft 训练提供目标模型 hidden states。以前偏离线落盘（可能 TB 级），现在可把 vLLM 当**在线服务**增量抽取，并吃上 **prefix caching**；还能走 **KV connector** 进程间/GPU 内存直传，跳过磁盘。

### 3.4 Gemma 4 Day-0 四硬件齐发

![Gemma 4 on vLLM](slides/07_gemma4.webp)

链接：**vllm.ai/blog/gemma4**。

屏幕标题：**「Byte for byte, the most capable open models」**。宣称：**NVIDIA GPU、Google TPU、AMD GPU、Intel XPU** 同日 Day-0——Michael 认为这是项目抽象层的里程碑，且同一套模型代码大体复用。

### 3.5 WideEP 容错（AnyScale × Ray Serve LLM）

![WideEP Fault Tolerance](slides/08_wideep_fault_tolerance.webp)

AnyScale 博客讲 **elastic EP**、跨 **DP groups** 的韧性：几十张 GPU 上挂掉一张时如何继续服务、再平衡。口播推荐对 **WideEP / YDP** 基础设施感兴趣的人精读。

### 3.6 TurboQuant：KV cache 压缩

![TurboQuant](slides/09_turboquant.webp)

Michael 本人也参与量化方向。社区在发布后很快有插件/外挂打通；上游树内集成在推进（屏幕相关讨论/PR 线索含 **#38479** 等；口播也点到）。目标：无需额外依赖就能跑 **TurboQuant** 这类 KV 压缩，并支撑「能压到多低」的研究。

---

## 4. v0.17 / v0.18 / v0.19 三连更新

### 4.1 v0.17

![v0.17 What's new](slides/10_v017_whats_new.webp)

屏幕横幅（**以屏幕为准**）：**🎉 699 commits from 272 contributors, including 48 new contributors! 🎉**

口播高频点（细节以屏幕列表为准）：

- 新架构：**Qwen3.5**（含 GDN）等；多款 **ASR**（含 **Qwen3-ASR** realtime streaming）。
- **Quantized LoRA** 初支持；**FlashAttention 4**；**FlashInfer Sparse MLA**；**MoERunner** 抽象；开始接入 **Helion** kernel 框架。
- **PyTorch 2.10** 升级——部署方需注意。
- **Model Runner V2**：PP、piecewise/full CUDA graphs 等。
- **Weight Offloading V2**（口播联系到 GB200 上 DeepSeek 类部署博客）。
- 新 UX：**`--performance-mode`** 高层模式（默认 balanced；另有偏 interactivity / 偏 throughput），减少用户手调一堆参数。
- **AOT compile** 改善 torch.compile 冷启动；多硬件优化；**Elastic Expert Parallelism** 等。

### 4.2 v0.18

![v0.18 What's new](slides/11_v018_whats_new.webp)

屏幕横幅：**🎉 445 commits from 213 contributors, including 61 new contributors! 🎉**（口播约「450」——**以屏幕 445 为准**）。

要点摘录：

- 新架构：口播点名 **OLMo Hybrid**、**Sarvam MoE** 等较复杂者；另有 Kimi-Audio、ColPali 等（见屏幕）。
- **Online beam search for ASR**；**`--grpc`** 服务路径；**GPU-less Render Serving**（`vllm launch render` 把多模态预处理与 GPU 推理拆开）。
- **NGram speculative decoding 上 GPU**（兼容 async scheduler）。
- **KV Cache Offloading** 更一等公民；MRV2 继续扩。
- **FA4 for MLA prefill** 等；**AMD ROCm** / **Intel XPU（MRV2）**；**首个 RISC-V CPU backend**；**AMD Zen CPU**（zentorch）。
- **Ray 移出默认依赖**（仍可用，只是默认不再硬绑）。

### 4.3 v0.19

![v0.19 What's new](slides/12_v019_whats_new.webp)

屏幕横幅：**🎉 448 commits from 197 contributors, including 54 new contributors! 🎉**

要点摘录：

- **Gemma 4**（MoE / multimodal / reasoning / tool-use）；预构建 Docker `vllm/vllm-openai:gemma4`；需 **transformers≥5.5.0**（**以屏幕为准**）。
- **`--lora-target-modules`**：只挂有权重的 LoRA 模块 → 明显性能收益。
- **Pooling / encoder**：**48.9%** 吞吐提升（口播约「50%」——**以屏幕为准**），靠减少 CPU-GPU sync。
- **Zero-Bubble Async Scheduling + Speculative Decoding**。
- **ViT Full CUDA Graphs**；通用 **CPU KV Cache Offloading**；**DBO（Dual-Batch Overlap）** 推广到更多可支持模型。
- **Blackwell / B300（SM 10.3）** 相关；**GPT-OSS** Router GEMM 等；**ROCm 7.2.1**；Intel **MLA model support**；TPU **async scheduling** 接口；CPU 多项优化。
- API：`/v1/chat/completions/batch`；**限制 thinking tokens（硬上限）**；大量 streaming tool-call 修复。
- **Online MXFP4/MXFP8** 等在线量化（口播强调：未量化 checkpoint 可在参数里指定量化策略）。

Michael 收束：感谢社区写详尽 issue；三连讲完，交给 **Han** 深挖 Omni。

---

## 5. 专题交接：Intro to vLLM-Omni

![Special topic 标题](slides/13_special_topic_omni.webp)

![About us：维护者](slides/14_about_maintainers.webp)

**Gao Han** 确认音频后开讲：感谢邀请；人在 **Hong Kong**，接近午夜但仍愿意讲。自我定位：vLLM-Omni **core maintainer**；同事还包括 **Roger Wang**（主仓与 Omni 双 committer）、**Hongsheng Liu**（屏幕 About us）。

观察：早期贡献多在亚太/东亚；近来北美等时区也开始大量 PR——欢迎继续。

中途约 **32:50–36:00** 嘉宾短暂掉线；Saša/Michael 用聊天区问题填空（见第 14 节插话）。恢复后 Han 从 API 用法继续。

---

## 6. Omni 总览：Stage、目标与三类模型

![Omni overview 大海报](slides/15_omni_overview_poster.webp)

![Our Goal](slides/16_our_goal.webp)

![Omni-Modality 范围](slides/17_omni_modality_scope.webp)

一句话：**主仓 vLLM 擅长文本生成**（即便输入是图/视频，输出仍主要是文本）；**vLLM-Omni** 要把能力推到**异构多模态生成**——图像、音频、视频等。

目标（屏幕）：**Build the fastest and easiest-to-use open-source Omni-Modality model inference & serving engine**。

范围三刀（屏幕）：

1. **Omni-modality**：文本、图像、视频、音频处理。
2. **Non-autoregressive Architectures**：在 vLLM 的 AR 能力之外，扩展到 **DiT** 等并行生成。
3. **Heterogeneous outputs**：从传统文本生成到多模态输出。

核心抽象：**Stage（阶段）**。Omni 模型往往是异构模块拼起来的（编码器、一个或多个 AR 核、再加把 latent 变成可见/可听模态的生成头）。每个 Stage 可独立部署、独立优化，并按**流水线**重叠计算。

海报上的卖点（口播对应）：

- **Simplicity**：Hugging Face / Transformers 友好；Diffusion 侧对接 **diffusers** 生态。
- **Flexibility**：**OmniStage** 抽象适配 Qwen-Omni、Qwen-Image 等。
- **Performance**：Stage 流水线重叠；相对 HF Transformers baseline，口播称整体吞吐常能到约 **3–5×**（**口播量级，未在本页给出逐模型表——勿当精确 SLA**）。
- 社区：Slack **`#sig-omni`**；周会有英文/中文场；海报写 **Wednesday 19:30 PDT**。

**主仓 vs Omni 的简单分流标准（口播）**：

- 只生成**文本** → 放主仓更合适（例如 **ASR**）。
- 还要生成**音频 / 图像 / 视频** → 放 **vLLM-Omni**（例如 **TTS**；口播提到已支持含 **Mistral Voxtral TTS** 等）。

---

## 7. 用法：Omni 类、OpenAI 兼容服务与 Demo

### 7.1 离线：`Omni` 类

![Omni class API](slides/18_api_omni_class.webp)

设计原则：**尽量与主仓一致**。离线入口类名 **`Omni`**，用 HF repo id 初始化。

官方导出页示例（**以本 PDF 屏幕为准**）大致为：

```python
from vllm_omni import Omni

# Qwen3-Omni：多模态输入 → 文本 + 音频
inputs = {
    "prompt": prompt,
    "multi_modal_data": {"video": video_frames, "audio": audio_data},
}
omni = Omni(model="Qwen/Qwen3-Omni-30B-A3B-Instruct")
outputs = omni.generate(inputs)

# Qwen-Image：提示词 → 图像
omni = Omni(model="Qwen/Qwen-Image-2512")
outputs = omni.generate("A cup of coffee on the table")
```

> **勘误提示**：直播 Meet 某一帧（断线插话时段）投影片曾显示 **`Qwen/Qwen2-Omni-7B-Instruct`**；最终导出 PDF 为 **`Qwen/Qwen3-Omni-30B-A3B-Instruct`**。笔记正文跟**导出 PDF**；差异写入勘误。

文档示例入口：https://docs.vllm.ai/projects/vllm-omni/en/latest/examples/

### 7.2 在线：`--omni` + OpenAI 兼容

![Qwen3-Omni chat completions](slides/19_api_openai_qwen3_omni.webp)

![Qwen-Image generations](slides/20_api_openai_qwen_image.webp)

服务器侧与主仓几乎相同，关键是带上 **`--omni`**，让引擎走 Omni 路径：

```bash
# 文本/音频类（chat completions）
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

# 图像生成（images/generations）
vllm serve Qwen/Qwen-Image-2512 --omni --port 8091
```

图像客户端示例（屏幕）：

```bash
curl -X POST http://localhost:8091/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a dragon laying over the spine of the Green Mountains of Vermont",
    "size": "1024x1024",
    "seed": 42
  }' | jq -r '.data[0].b64_json' | base64 -d > dragon.png
```

### 7.3 Demo 入口

![Serving demos](slides/21_serving_demos.webp)

三块（屏幕）：

1. **Gradio**：Qwen3-Omni 在线服务 demo（可听生成音频、看输出）。
2. **ComfyUI**：低代码节点编排，拼多模型流水线。
3. **vllm-playground**：Web UI 与 vLLM / Omni server 交互（GitHub：`micytao/vllm-playground`）。

---

## 8. 模型覆盖、贡献者与安装

![Broad model support 40+](slides/22_broad_model_support.webp)

![Contributors](slides/23_contributors.webp)

![GitHub / 安装 / Stars](slides/24_github_install_stars.webp)

- 屏幕：**supports 40+ popular omni and diffusion model architectures (growing rapidly)**。
- 点名品牌墙含：**Qwen-Omni / Qwen-Image**、**BAGEL**、**LongCat**、**Mistral**、**SD3**、**Wan**、**MiMo**、**Flux**、**StepFun**、**GLM**、**Ovis-Image** 等。
- 口播补充合作：Qwen 系、Wan 视频、**Voxtral TTS** Day-0、ByteDance **BAGEL**、腾讯 **Hunyuan Image**、StepFun 等。
- 仓库：**https://github.com/vllm-project/vllm-omni**；屏幕写 **4200+ Stars**（口播「4.2k」）。
- 安装示例（屏幕；版本与主仓对齐）：

```bash
uv pip install vllm==0.18.0 --torch-backend=auto
uv pip install vllm-omni
```

口播：正式版与主仓**同号**（当时正式版示例 **0.18.0**）；另有匹配主仓正式版的 **RC**（见第 13 节）。项目约自 **2025-12** 正式亮相，到本场约 **4 个月**，仍很新、迭代很快。

---

## 9. 系统走读：为何需要 Omni、AR vs DiT

![Walkthrough goals](slides/25_walkthrough_goals.webp)

![三类多模态骨干](slides/26_multimodality_model_types.webp)

![AR vs DiT 对比表](slides/27_ar_vs_dit_comparison.webp)

走读目标：

1. 理解一次多模态请求如何被处理、如何产出多模态结果。
2. 想改行为/贡献时，知道该动哪一层。

论文入口（屏幕页脚）：arXiv **2602.02204**。

### 9.1 三类骨干（屏幕）

| 类型 | Backbone | 例 | Tasks |
| --- | --- | --- | --- |
| 多 AR + DiT / 生成头 | **(multi) AR + DiT** | **Qwen-Omni / Ming-Omni** | **any-to-any** |
| AR 条件 + DiT | **AR + DiT** | **Qwen-Image / GLM-Image** | t2i, t2v, i2i… |
| 统一理解+生成 | **AR + Spec. Gen.** | **BAGEL**, **Hunyuan Image 3.0** | t2i, i2i, i2t… |

口播展开：

- **Qwen-Omni**：不只一个 AR——**Thinker**（像大脑/类 Qwen-VL，理解多模态 → 文本或 embedding）+ **Talker**（仍 AR，像嘴巴，产带情绪/语气的 latent）+ 语音解码等。
- **Qwen-Image / GLM-Image**：AR 变重，适合承接主仓 AR 优化，再驱动 DiT 去噪。
- **BAGEL**：AR 理解后，**逐层共享 KV** 指导去噪——像 PD disaggregation，但 KV 穿梭发生在 **AR↔Diffusion** 之间。
- **Hunyuan Image 3.0**：口播称同一套很大权重可同时走 AR 解码与去噪；参数量口播约 **80B** 量级（ASR「18 80 billion」含糊——**以论文/模型卡为准，此处不编造精确值**）。

### 9.2 为何主仓迟迟不「直接做图像生成」

对比表（**以屏幕为准**）：

| | **AR** | **DiT** |
| --- | --- | --- |
| Use cases | Text generation | Multi-modality generation |
| Generation | Token-by-token，**KV Cache** | Diffusion step |
| Bottleneck | Prefill compute / Decode **memory** | **Compute** bound |
| Seq length | varied | **Fixed** |
| Attention | **causal** | **Full** mask |
| Parallelism | TP/DP/EP/PP/CP/SP | TP/EP/**USP**/CFG 等 |

推论：PagedAttention / 连续批处理那套 AR 红利，不能原样搬到固定长度、双向注意力、一上来就打满算力的 DiT；DiT 更常吃 **sequence parallel / Ulysses / CFG parallel / ring attention**。这正是 Omni 要单独做 Stage / DiffusionEngine 的原因。

---

## 10. 主架构、硬件插件与入口重构

![Main architecture](slides/28_main_architecture.webp)

![Hardware plugin](slides/29_hardware_plugin.webp)

![Interface design / 入口重构](slides/30_interface_design_refactor.webp)

![AR module design](slides/31_ar_module_design.webp)

![Qwen3-Omni config YAML](slides/32_config_yaml_qwen3_omni.webp)

主架构组件（屏幕）：

- **Entrypoints**：`APIServer`、`Omni` / `AsyncOmni`；**StageClient** 抽象各 Stage（AR/DiT）。**One runtime, multiple interfaces.**
- **AR module**：继承 vLLM（CB / PA / Prefix Cache…），适配 Omni。
- **Diffusion module**：**原生实现**，用加速组件优化。
- **Model/Layer/ops**：并行、量化、注意力后端…
- **OmniConnector（E/P/D/G）**：原生支持多类 disaggregation。

图例颜色：imported / modified / new——大量 AR 路径是继承改造，Diffusion 与 OmniConnector 等是新增。

**Hardware Plugin System（PR #774）**：开发者少碰硬件细节，即可在 model runner / worker 接不同算子与后端。

**入口重构（口播 + PR #1908 页）**：离线 `Omni`、在线 APIServer → `AsyncOmni`；**Orchestrator** 管多 Stage 运行时流水线；各 Stage 可独立进程（AR 的 EngineCore vs DiffusionEngine）。概念上向主仓 **EngineClient** 对齐。

每个模型一份 **YAML**：声明各 `OmniStage_*` 的引擎参数与模块设置（页上有 Qwen3-Omni 示例分段）。

---

## 11. 原生拆分部署、流水线与 Async Chunk

![Natively disaggregated serving](slides/33_natively_disagg_serving.webp)

![Qwen3-Omni pipeline stages](slides/34_pipeline_qwen3_omni_stages.webp)

![Async Chunk 设计](slides/35_async_chunk_design.webp)

![Async Chunk 组件](slides/36_async_chunk_components.webp)

![Qwen3-Omni Async Chunk 指标](slides/37_async_chunk_qwen3_omni_metrics.webp)

![Qwen3-TTS 指标](slides/38_async_chunk_qwen3_tts_metrics.webp)

![多节点拆分扩展示意](slides/39_scaling_disagg_multinode.webp)

### 11.1 拆分与流水线

因有 Stage 抽象，**不同 Stage 可落在不同设备甚至不同节点**。口播提到 **OmniConnector** 可走多种传输（含 D2H/H2D、以及需要搬 KV 等场景——细节见设计文档）。

**Qwen3-Omni** 例：Thinker → Talker → code/waveform 等。请求 1 进入后段时，Thinker 已可吃请求 2——类似 **pipeline parallelism**，抬多请求吞吐。

相关 PR 线索（屏幕）：拆分服务 **#215 / #979**；Async Chunk **#367 / #727**；扩展示意 **PR #2020**（多 APIServer、按 Stage 的 DP、Coordinator、调度路由）。

### 11.2 Async Chunk：音频流式的关键

痛点：若等整段音频生成完才返回，用户可能空等 **1–2 分钟**——体验灾难。**Async Chunk** 让 Stage1 产出一块就立刻传到下一段，用户可在约 **0.5–1 s** 量级听到首包，接近真人对话。

组件（屏幕页）：

- **OmniConnector**：Stage 间传数据
- **OmniChunkTransferAdapter**：`async_chunk` 开启时管 chunk 生命周期
- **Stage Input Processors** / 改造过的 **Schedulers** / **Model Runners**

指标名：**TTFP = Time to First Audio Packet**（不是 LLM 的 TTFT）。另有 **RTF（Real-Time Factor）**：一般要 **< 1** 才谈得上实时。

#### Qwen3-Omni（async_chunk off vs on，**以屏幕为准**）

| 指标 | 并发 1 | 并发 10 |
| --- | --- | --- |
| **TTFP** 加速 | **12.4×** | **8.2×** |
| **RTF** 改善 | **1.1×** | **1.2×** |

> 注意：右侧是 **RTF** 的 1.1×/1.2×，**不要**当成 TTFP 加速比。

#### Qwen3-TTS 1.7B vs HF Transformers（**以屏幕为准**）

条件摘要：Model **Qwen3-TTS-12Hz-1.7B-CustomVoice**；主测 **NVIDIA H200 NVL**；每测 **50** requests；RTF 单请求对比里 vLLM-omni 标注在 **RTX 5090**。

| 项 | 数字 |
| --- | --- |
| TTFP（streaming） | vLLM-omni **1.9 s** vs HF **15.5 s** → **8.4× faster** |
| E2E（单请求） | **5.2 s** vs **15.5 s** → **66% lower** |
| RTF（单请求） | **0.17** vs **2.64**（并标注约 **15.5×** 量级差异） |
| Throughput scaling | **batch=4** 可达约 **4.0×**（相对单请求吞吐曲线） |

口播「八倍多」对应屏幕 **8.4× TTFP**；**以屏幕为准**。

---

## 12. 加速矩阵与 Diffusion 模块

![Omni 模型加速支持矩阵](slides/40_acceleration_support_matrix.webp)

![Diffusion module design](slides/41_diffusion_module_design.webp)

![Diffusion 请求流](slides/42_diffusion_request_flow.webp)

![Diffusion X2I 加速矩阵](slides/43_diffusion_accel_x2i.webp)

![Diffusion X2V / X2A 加速矩阵](slides/44_diffusion_accel_x2v_x2a.webp)

### 12.1 Omni 侧功能矩阵（屏幕摘要）

| Model | Output | Disagg | Streaming | Async chunk | CUDA graph | Gradio |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-Omni | Text/Audio | ✅ | Only text | ❌ | ❌ | ✅ |
| Qwen3-Omni | Text/Audio | ✅ | ✅ | ✅ | ✅ | ✅ |
| MiMo-Audio | Text/Audio | ✅ | ✅ | ✅ | ✅ | ❌ |
| Qwen3-TTS | Audio | ✅ | ✅ | ✅ | ✅ | ✅ |
| Bagel | Text/Image | ✅ | Only text | N/A | Only AR | ✅ |
| GLM-Image | Image | ✅ | N/A | N/A | ✅ | ⏳ |

欢迎对 ❌ / ⏳ 格子贡献。

### 12.2 DiffusionEngine

结构：Scheduler → Worker → Model Runner → Pipeline（N-step sampling）；Prompt Encode → DiT → VAE Decode。

加速清单（屏幕）：**Cache-DiT / TeaCache**；并行 **TP / HSDP / SP / CFG / VAE**；注意力后端抽象（FA / SAGE / MindIE-SD…）；量化 **FP8 / GGUF**；CPU Offload；与 AR 经 **OmniConnector** 连接。

请求流页用「Make it play guitar」示例串起 `entrypoints` → StageDiffusion Client → Engine / Worker / Runner / Scheduler / `pipeline_{model}_{task}.py`。

X2I / X2V / X2A 大表用 ✅ / ❌ / 进行中标记各模型×技术组合（Bagel、FLUX、GLM-Image、Qwen-Image 系列、Wan、LTX、HunyuanVideo、Stable-Audio-Open 等）——**逐格以屏幕为准**，笔记不臆造未看清的格子。

---

## 13. 总结、发版节奏与路线图

![Summary](slides/45_summary.webp)

![Release schedule](slides/46_release_schedule.webp)

![Community collaboration](slides/47_community_collaboration.webp)

![Future roadmap](slides/48_future_roadmap.webp)

![Networking / Slack / WeChat](slides/49_networking_slack_wechat.webp)

**Summary（屏幕五条）**：

1. Support Omni-Modality model inference & serving  
2. Consistent and unified API interface with vLLM  
3. Native disaggregated deployment for different model stages  
4. Pipeline async streaming for multiple stage engines  
5. Native support for diffusion stage acceleration  

（口播还强调 Async Chunk 对流式音频的意义。）

**发版（屏幕）**：

- **RC**：继承最新主仓特性；与主仓正式版对齐。例：**v0.19.0rc1** 于 **Apr 4, 2026** 对应 **vLLM v0.19.0**。
- **Formal**：新功能+充分测试；约 **每 4 周**。例：**v0.18.0** 于 **Mar 28, 2026**。

**Community collaboration**：Day-0 模型、硬件、**RL integration with veRL & veOmni**、**Diffusers backend**。口播：已有初期 PR 让 Omni 当 rollout engine，支撑 **GRPO / FlowGRPO** 类训练（例：Qwen-Image）；并想把 **diffusers** 做成类似主仓 **transformers** 后端的角色。

**Roadmap（issue #2136）**：

- **P0**：CI/CD 性能监控、Streaming input & multi-turn、大规模部署、Full disaggregation（OmniConnector & OmniRouter…）、RL Integration  
- **P1**：更广模型（Omni & DiT & World model…）、Diffusers backend、ModelRunnerV2、Diffusion continuous batching、Video streaming output  

联系：GitHub、博客、Slack inviter；另有 **WeChat** 群（Networking 页）。

---

## 14. Q&A 全记录

### 14.1 中途断线插话（约 32:50）

![断线期间 Meet 画面](slides/52_video_reconnect_mid_qa.webp)

嘉宾短暂失联时，聊天区问题由 Michael 先答：

**Q（Arvind）：能不能一个 vLLM「统治」所有模态？**  
**A**：vLLM **跑模型**；仍需要社区持续发布足够强的**开源 Omni 模型**。幸运的是这类模型变多了，尤其 **Qwen** 系。  
（断线间隙还夹杂了与投机解码/并行 draft 相关的旁支讨论，Michael 提到近期落地的 **DFlash** 等会带来更多可并行计算——属插话，不是 Omni 正文。）

### 14.2 收尾 Q&A（约 1:10:25）

![Q&A 开始](slides/53_video_qa_start.webp)

![Open WebUI 相关讨论画面](slides/54_video_qa_openwebui.webp)

![继续讨论](slides/55_video_qa_discussion.webp)

音频一度「机器人音」——原来是 **Michael** 侧不稳定，不是 Han。恢复后双方致谢。

**提问者（口播名 Cosella / 以听感为准）**——两点：

1. **是否计划与生产编排集成**（**vLLM Production Stack** / **llm-d** 等），以便多模态生产服务而不只是「vanilla Omni」？  
2. **Web UI**：已知 Gradio、vllm-playground、ComfyUI；是否考虑 **Open WebUI** 这类已在 AR LLM 场景广泛使用的界面？

**回答**：

- **Michael**：正在积极推进 **llm-d** 与 Omni 的编排集成；拆分管道的扩缩容很适合。也与其他分布式推理框架有交流。ComfyUI 在图像/视频社区最主流，可能是优先焦点；Open WebUI 多模态支持他尚不确定。  
- **Gao Han**：同意可把 Open WebUI 类需求放进近期路线图讨论；欢迎提 issue。ComfyUI 更适合「拖节点拼多模型」；纯聊天式 Web UI 在 LLM 更普及——或许两边都要补齐多模态能力。  
- 提问者补充：ComfyUI 学习曲线陡；仍有大量用户只想**更直接**地出图/出视频（类 GPT 出图体验），因此 Web 向集成仍有价值。

---

## 15. 社区收尾

![Get involved](slides/50_get_involved.webp)

![Thank you](slides/51_thank_you.webp)

Michael / Saša：感谢大家听满延长场；下周（**Apr 16 LLM Compressor**）见。Han 再次感谢。

Get involved 页常规 CTA：贡献 PR / RFC / good first issue；反馈 Office Hours；加入 Developer Slack；关注 Red Hat 招聘等。

---

## 16. 工程经验

1. **主仓 vs Omni 的边界要先画清**：只出文本（含 ASR）优先主仓；要出音频/图像/视频再进 Omni——避免「一个 repo 硬塞两种完全不同的瓶颈模型」。  
2. **用 Stage 思维拆异构模型**：Thinker/Talker/DiT/VAE 各是可独立部署与优化的阶段；吞吐靠**流水线重叠**，不靠幻想「同一套 PagedAttention 通吃 DiT」。  
3. **AR 与 DiT 的优化菜单不同**：AR 吃 KV/连续批/显存；DiT 更吃算力、固定长度、全注意力、SP/CFG/Cache-DiT/TeaCache。矩阵里有 ❌ 的格子就是贡献切入点。  
4. **API 尽量不变**：`Omni.generate` / `vllm serve ... --omni` / OpenAI 兼容路径，降低从主仓迁过来的心智成本；图像走 `/v1/images/generations`。  
5. **音频要产品化，先抓 TTFP/RTF，而不是只看吞吐量**：Async Chunk 把「等整段」变成「首包亚秒到秒级」；RTF < 1 才谈实时。读图时分清 **TTFP 的 12.4×** 与 **RTF 的 1.1×**。  
6. **版本策略：RC 追主仓，正式版攒 Omni 特性**：依赖 `vllm==x.y.z` 再装 `vllm-omni`；生产钉正式版，尝鲜可跟 `v0.19.0rc1` 这类。  
7. **拆分部署是一等公民，但大规模编排仍在路上**：单机多 Stage 已可用；多节点 CLI/Coordinator（PR #2020）与 **llm-d** 集成为下一阶段工程重点。  
8. **Demo 选型看用户**：研发拼装 → ComfyUI；快速试听试看 → Gradio / playground；大众聊天习惯 → 再评估 Open WebUI 类。  
9. **RL / diffusers 后端是战略延伸**：Omni 不只是「推理更快」，也在抢多模态 RL rollout 与扩散生态接口。  
10. **远程讲者与长场**：本场超时约 **15–20 分钟**仍有人留下；亚洲深夜连线 + 网络抖动时，主持需准备聊天区问题托底。

---

## 17. 数字核对与口播勘误

| 主题 | 屏幕 / 可靠来源 | 口播或 ASR | 处理 |
| --- | --- | --- | --- |
| 场次时长 | `ffprobe` **4608.20 s** ≈ **1:16:49** | 标题约 1:16:49 | 一致 |
| Stars（主仓） | **75K+** | 「75,000」 | 一致 |
| Slack | **13K+** | 13,000 | 一致 |
| v0.17 commits | **699** / **272** 贡献者 / **48** new | almost 700 / 272 / 48 | 以屏幕为准 |
| v0.18 commits | **445** / **213** / **61** new | 「450」commits | **以屏幕 445 为准** |
| v0.19 commits | **448** / **197** / **54** new | 一致量级 | 以屏幕为准 |
| MRV2 吞吐 | **+56%**（1×GB200, Qwen3-0.6B） | 「50%」 | **以屏幕为准** |
| MRV2 TPOT | **−6.3%** | 未强调 | 以屏幕为准 |
| Pooling 吞吐 | **48.9%** | 「50%」 | **以屏幕为准** |
| Omni stars | **4200+** | 4.2k | 一致 |
| 模型数 | **40+** architectures | over 40 | 一致 |
| Qwen3-Omni TTFP | 并发1/10：**12.4× / 8.2×** | 强调首包加速 | 以屏幕为准；非 RTF |
| Qwen3-Omni RTF | 并发1/10：**1.1× / 1.2×** | 易与 TTFP 混淆 | **勿当成加速比主数字** |
| Qwen3-TTS TTFP | **8.4×** vs HF；**1.9s** vs **15.5s** | 「over eight times」 | **以屏幕 8.4× 为准** |
| Qwen3-TTS E2E | **66%** lower；**5.2s** vs **15.5s** | — | 以屏幕为准 |
| Qwen3-TTS RTF | **0.17** vs **2.64**（5090 vs HF） | 说明需 < 1 | 以屏幕为准 |
| 吞吐 scaling | **4.0×** with batch=4 | — | 以屏幕为准 |
| Omni formal / RC | **v0.18.0**（Mar 28, 2026）；**v0.19.0rc1**（Apr 4, 2026） | 同号对齐主仓 | 以屏幕为准 |
| Omni API 示例模型 | 导出 PDF：**Qwen3-Omni-30B-A3B-Instruct** | 直播帧曾见 **Qwen2-Omni-7B-Instruct** | **正文跟导出 PDF**；直播帧差异记录于此 |
| PyTorch | **2.10** upgrade（v0.17） | 一致 | 以屏幕为准 |
| 人名 | 标题 **Gao Han**；About **Han Gao**；主持 **Saša Zelenović** | Sasha / Han Gulf / Quan | 以屏幕拼写为准 |
| 专名 ASR | vLLM-Omni、Qwen、DiT、async chunk、Voxtral、Hunyuan、BAGEL、llm-d、Helion、ROCm、GRPO | WeAnim / Queen / sync trunk / Voxel / When an image / Helium / Rock M 等 | 正文已纠正 |

不确定、未在屏幕读死的点：

- 口播「相对 HF Transformers **3–5×** 吞吐」：海报未给逐模型表 → **口播量级，以实际 benchmark 文档为准**。  
- Hunyuan Image 3.0 参数量口播含糊 → **以模型卡/论文为准**。  
- Q&A 提问者姓名仅来自 ASR「Cosella」→ **以会议显示名为准（未在本笔记截清）**。

---

## 18. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=t5pyT1OxPhQ |
| 官方 slides | https://docs.google.com/presentation/d/1UcbvMcMM2SEr82OJLyALa43mwQy_uQmGooQEZRIEhmc/ |
| 报名 | https://red.ht/office-hours |
| vLLM-Omni GitHub | https://github.com/vllm-project/vllm-omni |
| Omni 文档 | https://docs.vllm.ai/projects/vllm-omni/en/latest |
| Async Chunk 设计 | https://docs.vllm.ai/projects/vllm-omni/en/latest/design/feature/async_chunk_design/ |
| Diffusion features | https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion_features/ |
| Roadmap issue | https://github.com/vllm-project/vllm-omni/issues/2136 |
| Omni 博客 | https://blog.vllm.ai/2025/11/30/vllm-omni.html |
| 论文 | arXiv:2602.02204 |
| P-EAGLE | https://vllm.ai/blog/p-eagle |
| Model Runner V2 | https://vllm.ai/blog/mrv2 |
| Hidden states | https://vllm.ai/blog/extract-hidden-states |
| Gemma 4 | https://vllm.ai/blog/gemma4 |
| Slack | https://slack.vllm.ai （频道 **#sig-omni**） |

---

*本笔记仅覆盖 Office Hours #46。字幕来源：yt-dlp YouTube 英文自动字幕。截图：官方 Google Slides 导出页 + 少量源视频 1920×1080 全幅帧。*
