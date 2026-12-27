# vLLM Office Hours #33｜Hybrid Models as First-Class Citizens（2025-09-25）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场、**Michael Goin** 的近两周社区更新与 **vLLM v0.10.2** 发布解读，以及 **Thomas Parnell** 专题：**Mamba / Mamba2 / Linear Attention**、**Hybrid Models**、把 Hybrid 做成 **vLLM V1 一等公民**（统一状态管理、页对齐、CUDA Graphs），以及 **V0 vs V1** 基准与问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #33] Hybrid Models as First-Class Citizens in vLLM - September 25, 2025** |
| 视频 | https://www.youtube.com/watch?v=uWQ489ONvng |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 28** 集） |
| 时长 | **约 60:12**（本地 `ffprobe` **3611.54 s**） |
| 场次 / 上传 | 场次 **September 25, 2025**；频道上传约 **2025-09-26**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080**（30 fps） |
| 主持 | **Saša Zelenović**（口播自报组织者 / co-host；字幕常写成 Sasha Zalanovich） |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Thomas Parnell**（幻灯写 **Principle Research Scientist, IBM** · **vLLM Committer**；瑞士连线） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1nzMPjzlGuKtOveHSe3zVeQXdqgSmHzeZaWOz5Im9i3U/)（导出 PDF **41** 页 → 本笔记 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM Community Updates - Recent announcements, blogs, and more |
| 15:00 | vLLM Release Update - v0.10.2 |
| 26:15 | Hybrid Models as First-Class Citizens in vLLM |
| 52:20 | Q&A and Community Discussion |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（`en` VTT）。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Mamba**→mambo/mambber、**Qwen**→Quen/Quinn、**Saša**→Sasha、**Goin**→Going、**Jamba**→jambo、**Nemotron**→Neotron、**Granite**→Grenite、**FlashInfer**→flash info、**CUDA**→kudo、**kernels**→konos 等）。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出 PDF 后统一到 **1920×1080** 的完整 16:9 帧。问答段取自源视频 **1920×1080** 全幅帧（右侧保留讲者 / 参会者摄像头条，未左右裁窄）。**未用**结尾「Thank you / see you in two weeks」收尾页充当问答截图；问答期间共享画面主要停在 **Granite** 结果页。口播明确 **跳过** 了两页 **Mamba State Tensor Striding** 动画页以留时间给问答，笔记仍按官方 deck 收录最终完整页。

---

## 目录

1. [开场、嘉宾与后续场次](#1-开场嘉宾与后续场次)
2. [Red Hat AI 虚拟活动](#2-red-hat-ai-虚拟活动)
3. [What is vLLM](#3-what-is-vllm)
4. [Disaggregated Inference：PyTorch × vLLM](#4-disaggregated-inferencepytorch--vllm)
5. [Qwen3-Next / Omni / VL](#5-qwen3-next--omni--vl)
6. [Lookahead Reasoning](#6-lookahead-reasoning)
7. [DeepSeek-V3.1-Terminus 与 Decode Context Parallel](#7-deepseek-v31-terminus-与-decode-context-parallel)
8. [Bonus：DeepSeek-R1 登 Nature](#8-bonusdeepseek-r1-登-nature)
9. [vLLM v0.10.2 发布解读](#9-vllm-v0102-发布解读)
10. [首个官方 CUDA aarch64 wheel / 镜像](#10-首个官方-cuda-aarch64-wheel--镜像)
11. [Full CUDAGraphs 默认开启预告](#11-full-cudagraphs-默认开启预告)
12. [专题交接：Hybrid Models](#12-专题交接hybrid-models)
13. [Agenda](#13-agenda)
14. [Attention 的根本局限](#14-attention-的根本局限)
15. [为何需要超长序列](#15-为何需要超长序列)
16. [S4](#16-s4)
17. [Mamba-1 / S6](#17-mamba-1--s6)
18. [SSM 即矩阵变换](#18-ssm-即矩阵变换)
19. [Mamba-2](#19-mamba-2)
20. [Mamba-2 ≡ Linear Attention（特殊情形）](#20-mamba-2--linear-attention特殊情形)
21. [什么是 Hybrid Models](#21-什么是-hybrid-models)
22. [Hybrid 的状态：KV Cache vs Mamba State](#22-hybrid-的状态kv-cache-vs-mamba-state)
23. [V0 的 Hybrid 状态管理（hack）](#23-v0-的-hybrid-状态管理hack)
24. [V0 方案的问题](#24-v0-方案的问题)
25. [V1 的 KVCacheGroups](#25-v1-的-kvcachegroups)
26. [为 Mamba 改造 Hybrid Allocator](#26-为-mamba-改造-hybrid-allocator)
27. [Hybrid Page Alignment](#27-hybrid-page-alignment)
28. [Mamba State Tensor Striding（口播跳过，deck 收录）](#28-mamba-state-tensor-striding口播跳过deck-收录)
29. [为弃用 V0 Hybrid 所做的其他工作](#29-为弃用-v0-hybrid-所做的其他工作)
30. [基准设置](#30-基准设置)
31. [结果：Nemotron-Nano-12B-v2](#31-结果nemotron-nano-12b-v2)
32. [结果：Granite-4.0-tiny-preview](#32-结果granite-40-tiny-preview)
33. [问答](#33-问答)
34. [工程经验](#34-工程经验)
35. [数字核对与口播勘误](#35-数字核对与口播勘误)
36. [本场关键链接速查](#36-本场关键链接速查)
37. [附录：本场时间线](#37-附录本场时间线)

---

## 1. 开场、嘉宾与后续场次

![标题页：Office Hours 33 与两位嘉宾](slides/01_title.webp)

**Saša** 开场：欢迎来到第 **33** 场 Office Hours（字幕误写成 “number three”）。询问是否有第一次参加的人；聊天里有 **Oscar** 等新人。

定位本系列：

- **双周**（every other Thursday）固定时间。
- 社区安全空间：听项目更新、听专题、提问与反馈。
- 常驻的 **Michael Goin**「还没缺席过一场」。
- 特邀 **Thomas Parnell**（IBM Research，瑞士连线），曾在 **NYC Meetup** 讲过相关内容；口播强调他是 Hybrid / Mamba 支持方面的核心 committer，话题正好赶上 **Qwen** 等 Hybrid 热潮。

![近两周更新与后续 Office Hours](slides/02_whats_new.webp)

幻灯片左侧 **vLLM Project Update**：

- **Disaggregated Inference at Scale with PyTorch & vLLM**
- **Qwen3-Next, Qwen3-Omni, Qwen3-VL**
- **Scaling Speculative Decoding with Lookahead Reasoning**
- **DeepSeek-V3.1-Terminus Release + Decode Context Parallel**
- **vLLM v0.10.2 is out!**

右侧 **Upcoming**：

| 日期 | 场次 |
| --- | --- |
| **TODAY** | Deep dive into **Mamba and Hybrid Model Support** in vLLM |
| **Oct. 9** | **AI-Powered vLLM Semantic Router** |

口播补充：Semantic Router 贡献进 vLLM 约一个月（或更短），前几周已拿到近 **1500** GitHub stars；两周后会请核心贡献者深潜。本场会录像并很快上 YouTube。

---

## 2. Red Hat AI 虚拟活动

![Join our Virtual Red Hat AI Events](slides/03_redhat_events.webp)

两场并行宣传（幻灯含二维码 / 链接）：

| 活动 | 日期 | 要点 |
| --- | --- | --- |
| **Red Hat AI: What’s New & What’s Next** | **October 14, 2025** | Cost / Complexity / Control / Scalability；agents、enterprise data、model optimization |
| **Red Hat AI: Day of Learning** | **October 16, 2025** | Fast & efficient inference；Model customization；Agentic AI；Scaling over hybrid cloud |

链接文案：

- `red.ht/whats-new-whats-next`
- `red.ht/ai-day-of-learning`

**Saša** 额外加戏：Day of Learning 筹备约 **3** 个月；**4** 条 track、**12** 场 session、**17** 位讲者，但仍是 **sub two-hour** 活动，会录像、会写博客。即使赶不上直播也建议报名以收到录像。

---

## 3. What is vLLM

![What is vLLM](slides/04_what_is_vllm.webp)

Michael 定位：**The fastest growing de-facto standard in open source model serving**。

屏幕命令：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8
```

屏幕指标卡：

- **Millions of Downloads**
- **>1500 Contributors**
- **>20 Sponsors**
- Broad Model Support（**>100 arches**）：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite
- Wide Hardware Support：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / Ascend / CPU

口播强调：希望减少重复介绍，但仍把 vLLM 当作「最新模型实验室产出」的开放服务接口，尤其因为大量硬件厂商都 glue 到这套软件接口。

---

## 4. Disaggregated Inference：PyTorch × vLLM

![Disaggregated Inference at Scale with PyTorch & vLLM](slides/05_disagg_pytorch.webp)

链接：https://pytorch.org/blog/disaggregated-inference-at-scale-with-pytorch-vllm  
作者条：**Hongyi Jia, Jinghui Zhang, Lu Fang, Stephen Chen, Yan Cui, Ye (Charlotte) Qi, Zijing Liu**；日期 **September 12, 2025**。

屏幕嵌入博客图，配置：**vLLM v0.10.0, 8×H100 per Node, Llama4 Maverick**。

### 左图：vLLM Prefill-Decode Disagg Throughput

- 图例：**Non-Disagg**（浅绿）vs **Disagg(1P1D)**（深绿）
- Y 轴刻度可见 **0.00 / 0.25 / 0.50 / 0.75 / 1.00 / 1.25**（博客语境为 **QPS/Card**）
- X 轴：**Batch Size**（四组柱；柱顶印数字）

| Batch Size（X 轴刻度） | Non-Disagg 柱顶 | Disagg(1P1D) 柱顶 |
| --- | --- | --- |
| **1** | **0.08** | **0.09** |
| **16** | **0.53** | **0.83** |
| **32** | **0.78** | **1.05** |
| **64** | **1.12** | **1.23** |

### 右图：vLLM Prefill-Decode Disagg TTFT

- 图例：**Disagg(1P1D)**（绿）与 **Non Disagg**（粉）
- Y 轴：**TTFT(ms)**，刻度 **0–300**
- X 轴：**QPS/Node**
- 点旁印字（按横轴从左到右）：

X 轴 **QPS/Node** 刻度为 **1, 2, 4, 6, 8, 10, 11**。

| 系列 | QPS/Node 1 | 2 | 4 | 6 | 8 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Non Disagg** | **72** | **72** | **72** | **75** | **80** | **82** | **85** |
| **Disagg(1P1D)** | **90** | **90** | **90** | **91** | **150** | **205** | **263** |

最右一列点旁分别印着 **85** 和 **263**。

口播要点：Meta 内部原先有自研 disagg 栈，正大量转向 vLLM；这里谈的是 **prefill / decode 解耦**，并按不同并行度或复制策略拆开。博客正文也写明：同 batch 下 **1P1D** 吞吐更高；高负载时 **TTFT** 曲线可能更陡（网络瓶颈、评测偏 prefill-heavy、**1P1D** 对 prefill 压力更大等）。

---

## 5. Qwen3-Next / Omni / VL

![Qwen is on a roll](slides/06_qwen3_roll.webp)

链接：https://blog.vllm.ai/2025/09/11/qwen3-next.html

口播三大发布：

1. **Qwen3-Next**：已在 **0.10.2** 支持；**hybrid attention** 架构；感谢 Thomas 参与 vLLM 支持。
2. **Qwen3-Omni**：开源里少见的大规模可用 **omni-modality**（多模输入 + 多模输出）。vLLM **已支持文本能力**；多模输出与复杂模态仍在扩展。屏上卡片可见 **SOTA on 22/36 audio & AV benchmarks**、**119 languages text / 19 speech in / 10 speech out** 等宣传数字。
3. **Qwen3-VL**：基于 Qwen3 的视觉语言模型；口播称其 MoE 体量约 **over 200**（参数量口播，屏幕本页未单独印总参数大字）。

---

## 6. Lookahead Reasoning

![Scaling Speculative Decoding with Lookahead Reasoning](slides/07_lookahead_reasoning.webp)

链接：https://hao-ai-lab.github.io/blogs/lookaheadreasoning/

Michael 概述（Hao AI Lab）：面向 **reasoning / thinking** 模型的推测解码变体——用更小 draft 模型专攻思考段，并行生成多条 reasoning traces，从而跳过更多推理步。实验基于 vLLM，目前以 **fork** 形式提供，尚未合入 upstream；欢迎有人接力，社区愿 shepherd。

屏上对比三列示意：**Autoregressive Decoding** / **Speculative Decoding** / **Lookahead Reasoning (Ours)**。

---

## 7. DeepSeek-V3.1-Terminus 与 Decode Context Parallel

![DeepSeek-V3.1-Terminus + DCP](slides/08_deepseek_terminus_dcp.webp)

屏幕 Pro Tip：

```text
vllm serve deepseek-ai/DeepSeek-V3.1-Terminus -tp 8 -dcp 8
```

（「在 `-tp 8` 后追加 `-dcp 8`」）

**Decode Context Parallel（DCP）**（致谢 **Chao Hong @ Moonshot / Kimi**）：

- MLA 下简单 TP 会 **复制** KV heads → KV 浪费。
- DCP：把 KV cache **交错存放**在 TP ranks。
- 屏幕宣称：
  - **Cuts KV cache duplication by sharding across GPUs**
  - **8× larger KV cache**
  - **2–3× throughput gain on single-node H200**
- 适合 RL、离线数据生成等 **KV-hungry** 场景。
- 适用于 DeepSeek 系 MLA；并在推进到 **非 MLA / GQA**。

口播补充：Terminus 面向 code editing / agentic；架构与 V3.1 基本同构，主要是清晰替换。Kimi K2 也基于 DeepSeek 架构并扩到约 **trillion** 参数量级，因此更需要 DCP。

---

## 8. Bonus：DeepSeek-R1 登 Nature

![DeepSeek R1 published in Nature](slides/09_deepseek_r1_nature.webp)

链接：https://x.com/vllm_project/status/1968506474709270844

屏上可见 Nature 文题：**DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning**；著录 **Nature 645, 633–638 (2025)**。

口播：论文「大概晚了八个月」才见刊属学术期刊常态；**GRPO** 推动了大量开源推理进展；文中提到训练过程使用 **vLLM workers**（RH / RLHF 语境），因此有「vLLM 出现在 Nature」的彩蛋。

---

## 9. vLLM v0.10.2 发布解读

幻灯连续三页，页眉统一：

> 🎉 **740** commits from **266** contributors, including **97** new contributors! 🎉

口播：「over **700** commits」——以屏幕 **740** 为准。

### 9.1 Model Support / V0 Deprecation

![v0.10.2：Model Support 与 V0 Deprecation](slides/10_v0102_model_support.webp)

**Model Support（摘屏幕要点）**：

- 新模型 / 架构一长串，含 **Apertus (#23068)**、**LFM2 (#22845)**、**Qwen3-Next (#24526)**、**InternVL3.5 video (#23658)**、**NemotronH Nano VLM (#23644)**、**BLOOM V1 (#23488)**、**Whisper V1 (#21088)** 等。
- 多模型加 **PP**；ViT 侧多模型加 **DP**。
- **LoRA** 扩到 Voxtral / Qwen-2.5-Omni / DeepSeek V2·V3·R1-0528，并显著加速启动（**#23777**）。
- Classification / pooling：多标签、logit bias、sigmoid、FP32 heads 等。
- 性能：去掉 GLM-4.1V / Qwen2VL 预处理里不必要的 CUDA sync；Qwen3 MoE 去掉冗余 all-reduce 等。

**V0 Deprecation**：

- 移除 / 弃用 V0 Neuron、V0 pooling、V0 FlashInfer attention backend、一批 V0 测试。
- API breaking：`prompt_token_ids` fallback 从 `LLM.generate` / `embed` 移除；LoRA 若干弃用警告；指标命名 **TPOT → ITL (#24110)**。

口播强调：**Whisper 进入 V1** 关掉了弃用 V0 的一大 blocker（encoder-decoder）；**0.11** 希望基本拆掉 V0。LoRA 启动开销「几乎降到零」。

### 9.2 Engine Core / Hardware & Performance

![v0.10.2：Engine Core 与 Hardware](slides/11_v0102_engine_hw.webp)

**Engine Core**：

- V1 扩展到 **compute capability < 8.0**（口播：T4；V100 等也提到，但下一版 PyTorch 可能丢掉 V100）。
- encoder-decoder **cross-attention KV cache**；request-level logits processor；KV events from connectors。
- **Hybrid / Mamba**：V1 **full CUDA graphs by default for hybrid (#22594)**；**FP32 SSM (#23506)**。
- `--safetensors-load-strategy`、多线程 weight loading、mm_hash / UUID multimodal、all prompt logprobs、**Decode Context Parallel (DCP) for MLA (#23734)** 等。

**Hardware & Performance**：

- Blackwell：CUTLASS MLA FP8、DeepGEMM、FlashInfer CUTLASS MoE FP8 / MXFP4、GPT-OSS DP/EP 等。
- FlashAttention MLA full CUDA graph、Flash Linear Attention kernels（**#24518**，服务 Qwen3-Next）等。
- 平台：Apple Silicon bf16（M2+）、IBM Z V1、Intel XPU 多项、ROCm+Ray PP 等。

### 9.3 Quantization / Dependencies / API

![v0.10.2：Quantization、Dependencies、API](slides/12_v0102_quant_api.webp)

- **Compressed Tensors Transforms (#22486)**（SpinQuantR1R2R4、QuIP 等路径）。
- FlashInfer FP8 KV / qkv / per-tensor GEMMs；ROCm TorchAO 等。
- 依赖：**PyTorch 2.8.0**、**FlashInfer v0.3.0**、XGrammar **0.1.23**、compressed-tensors **0.11.0**。
- OpenAI / Responses / MCP / frontend / config 一长串增强（屏上分条列出 PR 号）。

---

## 10. 首个官方 CUDA aarch64 wheel / 镜像

![First Official CUDA ARM wheel and image](slides/13_cuda_arm_wheel.webp)

屏幕命令：

```bash
uv pip install vllm[flashinfer]==0.10.2 --torch-backend=cu129
```

推文要点：**v0.10.2** 首次提供官方 **aarch64**；可直接装到 NVIDIA **GB200**；Docker 镜像也变为 multi-platform。

---

## 11. Full CUDAGraphs 默认开启预告

![Full CUDAGraphs on by default, coming in 0.11.0](slides/14_full_cudagraphs_default.webp)

链接：https://x.com/mgoin_/status/1970601094142439761

屏幕推文：

- 「Just enabled full cudagraphs by default on @vllm_project!」
- **Qwen3-30B-A3B-FP8 on H100**，**bs=10**，**1024/128**，看到 **47%** speedup。

嵌入 PR：**#25444** `[Perf] Change default CUDAGraphMode from PIECEWISE to FULL_AND_PIECEWISE`（Merged）。

PR 描述里的吞吐表（**Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8**，**1×H100**，**10** 个请求，**1024 in / 128 out**）：

| 命令 | req/s |
| --- | --- |
| `vllm serve`（default） | **4.07** |
| `vllm serve --async-scheduling` | **4.29** |
| `vllm serve -O,cudagraph_mode=FULL` | **5.83** |
| `vllm serve --async-scheduling -O,cudagraph_mode=FULL` | **6.03** |
| `vllm serve -O,cudagraph_mode=FULL_AND_PIECEWISE` | **5.98** |
| `vllm serve --async-scheduling -O,cudagraph_mode=FULL_AND_PIECEWISE` | **6.20** |

这与后文 Hybrid 基准里「**FULL_AND_PIECEWISE** 对 Mamba / MoE 极重要」同一条主线。

---

## 12. 专题交接：Hybrid Models

![Today’s special topic：Thomas Parnell](slides/15_special_topic_thomas.webp)

Michael 把舞台交给 Thomas。标题：**Hybrid Models as First-class Citizens in vLLM**。

---

## 13. Agenda

![Agenda](slides/16_agenda.webp)

1. What is **Mamba / Mamba2 / Linear Attention**?
2. What are **Hybrid Models**?
3. Enabling Hybrid Models in **vLLM V1**
4. Benchmark performance of **V0 vs. V1**

Thomas：第一次上 Office Hours；瑞士夜间连线。并预告——主分支已在近几天 **拆掉 V0 Hybrid 支持**；本场基准仍用 **v0.10.2**（最后同时支持 V0/V1 Hybrid 的版本）。**Full CUDA graphs** 对 Hybrid（尤其有大量 layer 调用）帮助很大。

---

## 14. Attention 的根本局限

![Attention is all you need?](slides/17_attention_limits.webp)

即使有 **Paged KV cache**、online/tiled softmax、Tensor cores、TMA、量化等，仍有「更根本」的问题：

1. **KV cache** 随 **序列长度 × batch** **线性增长**。
2. Prefill / **TTFT** 对 prompt 长度是 **二次** 的（128K、1M 时 prefills 会爆）。

口播回顾注意力核心式：先 **Q Kᵀ**，经 **softmax**，再乘 **V**——后面会对照 Linear Attention / Mamba-2。

---

## 15. 为何需要超长序列

![Why are long sequences important?](slides/18_long_sequences.webp)

三种模式：

- **RAG Pattern**：system + 检索 docs + user → prompt 随文档膨胀。
- **Agentic Pattern**：多轮 user / gen / tool 循环堆上下文。
- **Thinking/Reasoning Pattern**：system / user / gen / think / gen … 慢思考轨迹很长。

核心问题：如何在不毁掉性能的前提下，把语言模型扩到 **极长序列**。

---

## 16. S4

![Structured State Space Sequence Models (S4)](slides/19_s4.webp)

- **S4**（Gu, Goel, Ré, **2021**）：序列 **x → y**，经隐状态 **h**；矩阵 **A** 结构化以便高效实现。
- 理论好处：对序列长度 **T** **线性**；状态大小 **N** **不随 T 增长**。
- Decoding 可用 **recurrent**；也有 **convolutional** 形式利于 prefill / training。
- 弱项：**selective copying**、**in-context reasoning**。

---

## 17. Mamba-1 / S6

![Mamba-1 aka S6](slides/20_mamba1_s6.webp)

- **A, B, C** 变为 **时间步依赖** → 可 **选择性地** 关注 token；选择性复制 / in-context 推理大幅改善。
- 代价：不再有简洁 conv 形式 → 训练 / prefill 变难。
- **Selective Scan + S4 = S6**（硬件友好展开）。
- 仍难打满 **matmul / tensor core** 单元 → 相对 attention 实现仍偏慢。

---

## 18. SSM 即矩阵变换

![SSMs are Matrix Transformations](slides/21_ssm_matrix.webp)

来源：T. Dao + A. Gu, **“Transformers are SSMs” (2024)**。

- S4 与 Mamba-1 都可写成输入序列 **X** 到输出 **Y** 的矩阵变换。
- 该矩阵有特殊结构（**semiseparable matrix of rank N**），可高效做矩阵乘。
- 具体效率取决于 **Aₜ** 的结构。

---

## 19. Mamba-2

![Mamba-2](slides/22_mamba2.webp)

- 对 **Aₜ** 加更多结构，得到基于 matmul、**O(T N²)** FLOPs、**O(T N)** memory 的算法。
- vLLM 用 **Triton kernels** 实现，并逐步支持：
  - 有效利用 **tensor cores**
  - **tensor parallelism**
  - **chunked prefill**
  - **prefix caching（WIP）**

屏上对比图：序列长度–延迟曲线，**Mamba-2**（紫） vs **FlashAttention-2**（蓝）；长序列时差距拉开（口播说明这是论文当时的状态）。

---

## 20. Mamba-2 ≡ Linear Attention（特殊情形）

![Mamba-2 is Linear Attention](slides/23_mamba2_linear_attention.webp)

因为 **Aₜ** 退化成标量结构，整页矩阵变换可改写成与 **Linear Attention**（Katharopoulos et al. **2020**）同型的式子：

- Linear Attention ≈ **去掉中间 softmax** 的 attention（仍有因果掩码）。
- 当所有 **aₜ = 1** 时：**Mamba-2 等价于 Linear Attention**（幻灯 🤯）。

这解释了为何 **Qwen3-Next** 的 **Gated DeltaNet** 等「线性注意力变体」与 Mamba-2 同属一个实现家族。

---

## 21. 什么是 Hybrid Models

![What are Hybrid Models?](slides/24_hybrid_models_table.webp)

定义：在 **full Attention** 之外，再叠 **Mamba / Mamba2 / ShortConv / LightningAttention / GatedDeltaNet** 等；有的还带 **MoE**。

屏幕表格（✅ 表示该列机制；以幻灯勾选为准）：

| Model | Attention | Mamba | Mamba2 | ShortConv | LightningAttention | GatedDeltaNet | MoE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ai21labs/AI21-Jamba-Large-1.7 | ✅ | ✅ |  |  |  |  | ✅ |
| Zyphra/Zamba2-2.7B | ✅ |  | ✅ |  |  |  |  |
| ibm-ai-platform/Bamba-9B-v2 | ✅ |  | ✅ |  |  |  |  |
| nvidia/NVIDIA-Nemotron-Nano-12B-v2 | ✅ |  | ✅ |  |  |  |  |
| tiiuae/Falcon-H1-34B-Instruct | ✅ |  | ✅ |  |  |  |  |
| pfnet/plamo-2-8b | ✅ |  | ✅ |  |  |  |  |
| ibm-granite/granite-4.0-tiny-preview | ✅ |  | ✅ |  |  |  | ✅ |
| MiniMaxAI/MiniMax-Text-01 | ✅ |  |  |  | ✅ |  | ✅ |
| LiquidAI/LFM2-1.2B | ✅ |  |  | ✅ |  |  |  |
| Qwen/Qwen3-Next-80B-A3B-Instruct | ✅ |  |  |  |  | ✅ | ✅ |

页脚：**All of these models are now supported in vLLM V1! 🚀**

---

## 22. Hybrid 的状态：KV Cache vs Mamba State

![State for Hybrid Models](slides/25_hybrid_state.webp)

示例数字均基于 **nvidia/NVIDIA-Nemotron-Nano-12B-v2**：

| | Attention layer | Mamba layer |
| --- | --- | --- |
| 示意长度 | **16 tokens** | **131,072 tokens** |
| 状态体积 | 每块 **64KiB**（多块相连） | 整段 **2.57MiB** |
| 状态含义 | **KV Cache** | **Conv + SSM State** |
| 新 token 到来 | **Concatenate / append** | **Update in place** |

屏上结论句：

- **KV Cache (16 tokens) is 40× smaller than mamba state, but…**
- **KV Cache (131,072 tokens) is 200× larger than mamba state!!**

长序列时，Mamba 侧固定状态相对 KV 的优势非常明显。

---

## 23. V0 的 Hybrid 状态管理（hack）

![Hybrid State Management in V0](slides/26_v0_state_mgmt.webp)

- Attention：每层一个 **KVCacheTensor**，按 **block / page size** 组织；**N**（block 数）在 init 时按显存自动决定。
- Mamba：每层一个 **MambaStateTensor**，按 **max_num_seqs = S** **预先为每个 sequence 槽位**分配一整份状态。
- 两者布局完全不同：一边是可分页的 KV blocks，一边是「按 sequence 槽」的固定大状态。

---

## 24. V0 方案的问题

![What is wrong with V0 approach?](slides/27_v0_problems.webp)

- 按 **max_num_seqs** 预分配 Mamba state → 显存紧时经常 **CudaOOM**。
- 用户必须小心调参否则直接崩 → **Bad UX**（Thomas：IBM 发模型后，用户一跑就崩，问题会直接砸到他）。
- V1 目标：**统一管理 KVCache 与 Mamba state**。
- 最终使 Hybrid 能走上：**Prefix caching**、**KVCache Transfer**、**P/D disaggregation**。
- 顺带吃到 V1 的 **torch.compile**、更好调度等。

口播：默认 **max_num_seqs** 大约 **512**，在受限显存环境很容易炸。

---

## 25. V1 的 KVCacheGroups

![KVCacheGroups in V1](slides/28_kvcache_groups_v1.webp)

先用 **非 Mamba** 的「混合注意力」说明 V1 机制，示例：**google/gemma-3-1b-it**

- **4×** Full Attention（A）+ **22×** Sliding Window Attention（SWA）
- → **7** 个 **KVCacheGroups**（每组 **4** 层同类；不足则 **PAD**）
- 各组 **共享** 同一组 **KVCacheTensor**s
- 关键约束：**所有 group 的 page size（字节）必须相同**，否则分配 / 回收会极复杂

---

## 26. 为 Mamba 改造 Hybrid Allocator

![Adapting Hybrid Allocator for Mamba](slides/29_adapting_allocator.webp)

**Problem**：Attention 与 Mamba 的 **page size 根本对不齐**。

**Solution**：

1. **放松**「所有 KV cache groups 必须同一 block size」的约束。
2. **自动增大 attention block size**，使 attention page size 与 mamba page size **对齐**。
3. **重排** page 内 Mamba state 的 **strides**，兼容 FlashInfer 的 **(num_blocks, …)** 布局。

---

## 27. Hybrid Page Alignment

三页递进动画；保留最终对齐页，并收录中间两步以便理解。

### 27.1 对齐前

![Hybrid Page Alignment：对齐前](slides/30_page_align_before.webp)

Nemotron-Nano-12B-v2 示例：

- Attention：**AttentionSpec(block_size=16)**，**page size=65536**（即 **64KiB**）
- 多个 **MambaSpec(block_size=131072)**，底部 **page size=2695168**

两边 page size 差一个数量级以上。

### 27.2 抬高 Attention block size

![Hybrid Page Alignment：block_size=672](slides/31_page_align_block672.webp)

- Attention 变为 **AttentionSpec(block_size=672)**，**page size=2752512**
- Mamba 仍为 **2695168**

口播常见质疑：「**block_size=672** 会不会毁掉 attention 性能？」——实测影响不大，可能因为这些 Hybrid 里 attention 只占 runtime 的一小部分。

### 27.3 Padding 对齐

![Hybrid Page Alignment：Padding](slides/32_page_align_padding.webp)

- 给 Mamba 侧加 **Padding**，使 **page size=2752512** 与 Attention 一致。
- 两边终于可以在同一套物理页上互换管理。

---

## 28. Mamba State Tensor Striding（口播跳过，deck 收录）

Thomas：**「in the interest of time, I'm going to skip these two slides」**——跳过 stride 两页以留问答时间。以下按官方 deck 最终页说明。

### 28.1 重排前

![Mamba State Tensor Striding：重排前](slides/33_mamba_stride_before.webp)

同一块 **KVCacheTensor (Shared)**：

- **Attention (FlashInfer) View**：按 **Key i / Value i** 交错理解页。
- **Mamba View**：先一大段 **Conv 0…Conv N-1**，再一大段 **SSM 0…SSM N-1**——与 FlashInfer 的 block 视角不兼容。

### 28.2 重排后

![Mamba State Tensor Striding：重排后](slides/34_mamba_stride_after.webp)

Mamba View 改为每个逻辑槽 **Conv i 与 SSM i 成对**，与 Attention 的 **Key/Value** 成对布局同构，从而能把 Mamba 状态塞进统一的 **(num_blocks, …)** 页管理。

---

## 29. 为弃用 V0 Hybrid 所做的其他工作

![Other Work to Deprecate V0 for Hybrid Models](slides/35_deprecate_v0_work.webp)

1. Modeling code changes  
2. Adjust KV strides for **FlashAttention**，使 view 兼容（最初只通 FlashInfer，后通 FlashAttention）  
3. 克服 **MambaMixer2** 的 CPU overhead：  
   a. Eager  
   b. **Piecewise CUDA graphs**（all batches）  
   c. **Full CUDA graphs**（decode-only）  
   d. **Full CUDA Graph（decode-only）+ Piecewise（mixed batches）** ← 口播称接近 / 成为默认  
4. **Prefix caching（WIP – PR: #23941）**：Mamba2 kernel 改动 + 更频繁 checkpoint state  
5. **Decouple logical block size from physical page size（WIP – PR: #24486）**——从根上缓解被迫使用很大 attention block size 的问题

---

## 30. 基准设置

![Benchmark Setup](slides/36_benchmark_setup.webp)

**Server (H100)**：

```bash
vllm serve $MODEL \
    --trust-remote-code
```

**Client**：

```bash
vllm bench serve \
     --model $MODEL \
     --dataset-name random \
     --random-input-len 32768 \
     --random-output-len 128 \
     --max-concurrency $MAX_CONCURRENCY \
     --num-prompts $((10 * $MAX_CONCURRENCY)) \
     --ignore-eos --seed $MAX_CONCURRENCY
```

脚注：**All results collected using vLLM v0.10.2 (last version to support both V0 and V1)**。

扫 **max concurrency = 1, 2, 4, 8, 16**。图例三色：

- **V0**（橙）
- **V1 (PIECEWISE)**（绿）
- **V1 (FULL_AND_PIECEWISE)**（蓝）

---

## 31. 结果：Nemotron-Nano-12B-v2

![Results: NVIDIA-Nemotron-Nano-12B-v2](slides/37_results_nemotron.webp)

屏幕结论条：

- **TTFT mostly better\***（**\*except @ concurrency 4/8**）
- **ITL mostly better\***（**\*except @ concurrency 16**）
- **Consistently higher throughput** 🙌🙌🙌 **(2%–18%)**
- Note: **V1 scheduling dynamics are different to V0**

Y 轴刻度为：

| 面板 | Y 轴 | 刻度 |
| --- | --- | --- |
| TTFT | seconds | **0–16**（步长 2） |
| ITL | ms | **0–180**（步长 20） |
| Throughput | tokens/sec | **0–25,000**（步长 5,000） |

三张图的**柱顶都没有印数字**。下面只写柱顶相对 Y 轴刻度线的位置，以及页脚已经印出的结论：

**TTFT (s)**：conc=**1** 三色柱顶都略低于刻度 **2**；conc=**2** 三色都略高于 **2**。conc=**4** 和 **8** 时橙色 **V0** 落在 **2** 与 **4** 之间，两路 V1 高于 **4**：这就是页脚 **except @ concurrency 4/8**。conc=**16** 时橙色 **V0** 柱顶略高于刻度 **14**，两路 V1 略高于刻度 **6**。  
**ITL (ms)**：conc=**16** 时橙色 **V0** 柱顶落在刻度 **110** 附近，两路 V1 落在 **160** 与 **180** 之间，对应页脚 **except @ concurrency 16**。更低并发时，绿/蓝多数低于橙。  
**Throughput**：conc=**1** 时绿色 **V1 (PIECEWISE)** 低于橙色 **V0**，蓝色 **V1 (FULL_AND_PIECEWISE)** 略高于橙色。conc=**2** 起绿、蓝都高于橙。conc=**16** 时橙色柱顶略低于 **20,000**，绿、蓝略低于 **20,000** 但高于橙色。页脚印着 **Consistently higher throughput (2%–18%)**。

口播：该模型是 **dense**、无 MoE；低并发时 **PIECEWISE** 可能因 Mamba mixer 的 **CPU overhead** 吃亏，需要 **FULL_AND_PIECEWISE**。

---

## 32. 结果：Granite-4.0-tiny-preview

![Results: granite-4.0-tiny-preview (7B A1B)](slides/38_results_granite.webp)

屏幕结论条：

- **Consistently lower TTFT** 🙌🙌🙌
- **Consistently lower ITL** 🙌🙌🙌
- **Consistently higher throughput** 🙌🙌🙌 **(31%–91%)**

模型：**ibm-granite/granite-4.0-tiny-preview**，标 **(7B A1B)**——**7B** 总参、约 **1B** 激活（MoE）。

三张图的柱顶同样**没有印数字**。Y 轴：

| 面板 | Y 轴 | 刻度 |
| --- | --- | --- |
| TTFT | seconds | **0–10** |
| ITL | ms | **0–80** |
| Throughput | tokens/sec | **0–60,000** |

柱顶相对刻度线的位置：

- **TTFT**：五个并发下，绿、蓝柱都低于橙色 **V0**。conc=**16** 时橙色柱顶略高于刻度 **9**，绿色略低于 **2**，蓝色在 **2** 与 **3** 之间。页脚印着 **Consistently lower TTFT**。
- **ITL**：conc=**1** 和 **2** 时，绿色 **PIECEWISE** 明显高于橙色 **V0**，蓝色 **FULL_AND_PIECEWISE** 与橙色接近或略高。conc=**8** 起蓝色最低。conc=**16** 时橙色略低于刻度 **70**，绿色在 **60** 与 **70** 之间，蓝色在 **50** 与 **60** 之间。页脚印着 **Consistently lower ITL**，但低并发的绿色柱并不低于橙色。
- **Throughput**：conc=**1** 与 **2** 时绿色 **PIECEWISE** 低于橙色 **V0**；蓝色从 conc=**1** 起就高于橙色。conc=**16** 时橙色略低于 **30,000**，绿色略高于 **50,000**，蓝色在 **50,000** 与 **60,000** 之间、靠近 **55,000** 一线。页脚印着 **Consistently higher throughput (31%–91%)**。

口播：比 Nemotron 更小、且 **MoE → 更 latency-sensitive**；低并发时 **只开 PIECEWISE** 会显著差于 V0，**必须上 full CUDA graphs** 才好看；V1 + full cudagraph 带来「massive gains」。

---

## 33. 问答

问答阶段共享屏停在 **Granite** 结果页（右侧摄像头条保留）。**不用** Thank you 页充当问答图。

### 33.1 基准命令对应哪两个模型？

![问答现场：仍停在 Granite 结果页](slides/40_qa_prefix_caching.webp)

聊天里 **Adit** 问 bench 命令对应哪个模型。Thomas：`$MODEL` 是环境变量，他跑了两个——**Nemotron-Nano-12B** 与 **Granite-4 tiny preview**。主持判断该问题可能提在结果揭晓之前。

### 33.2 高并发下 V0 的 ITL / 局部更好，是否说明 V1 不行？

追问：看最左 / ITL 图，高并发时 V0 有时更好。Thomas：

- **Mamba2 mixer** 有大量 **CPU overhead**，且要调多个 **Triton** kernel。
- **Piecewise CUDA graphs** 会把 attention / mamba 层留在 graph 外。
- Attention 调的是高度优化的 **CUDA 库**（FlashAttention / FlashInfer）；Mamba 路径是自定义 Triton，启动开销更大，实现也可能「赶工不够优」。
- 所以 Hybrid **特别依赖** 把 mixer 也收进 **full CUDA graph**。

### 33.3 CUDA / Triton 何时被调用？Kernel 放哪？

![问答：Triton kernels 位置讨论](slides/41_qa_triton_kernels.webp)

- 每个 Mamba layer 前向都会走 mixer → 每次都要启动相应 kernel。
- Attention：预编译 CUDA 库；Mamba / Qwen3-Next / MiniMax：大量 **Triton**（好写、上手快，但 launch overhead 更高）。
- Kernel 文件位置：通常就近放在使用处；Mamba 大约在 **`model_executor/layers/mamba/...`（ops）**；Qwen3-Next 的 **flash linear attention** 在专门的 **layer ops** 目录。
- 维护难题：代码常从外部项目拷入；上游修 bug 要手工 port；vLLM 又加了大量自有优化 → 与原始 kernels **严重分叉**。社区通常要么 **in-tree**，要么像 FlashAttention / FlashMLA 一样 **维护 fork**。

### 33.4 Prefix caching 计划？

Michael 问 prefix caching 现状。Thomas：本来想讲，但时间不够；建议 **合入后再做一期 follow-up**。对应 deck 上的 WIP **PR #23941**。

### 33.5 Atlas / Nested Transformer？

![问答末：Atlas 相关问题](slides/42_qa_atlas_transformer.webp)

听众提到 Google 的 **Atlas** / deep transformer 类架构。Thomas：**没听过，会去查**。Michael 检索后觉得可能与 **“learning to optimally memorize the context at test time”** 相关，亦未见过，会跟进。

### 33.6 收尾

Saša 致谢 Thomas 的架构深潜；两周后再见（下一场 Semantic Router）。

社区参与页（deck）：

![Get involved with the vLLM Community](slides/39_get_involved.webp)

---

## 34. 工程经验

1. **Hybrid = Attention +（SSM / Linear Attention 变体）**；实现上要同时管两种完全不同的状态语义：**append-only KV** vs **in-place 固定状态**。
2. **V0 按 max_num_seqs 预分配 Mamba state** 是 UX 陷阱：默认槽位过多 → **CudaOOM**；不要把「会不会崩」交给用户调参。
3. **V1 统一分页** 的关键不是「再写一套 allocator」，而是让 Mamba 状态满足与 Attention 相同的 **物理 page size / block 布局**，才能复用前缀缓存、KV 传输、P/D 等基础设施。
4. **自动抬升 attention `block_size`（例：16→672）+ Mamba padding** 是务实折中；看起来极端，但对 Attention 占比不高的 Hybrid，端到端影响可能有限。长期应用 **logical block size ≠ physical page size**（PR **#24486**）从根上解耦。
5. **Mamba2 / 线性注意力 Triton 路径 CPU overhead 很大**；只开 **PIECEWISE** 时，低并发吞吐可能 **不如 V0**。生产默认应走向 **FULL_AND_PIECEWISE**（与 Michael 的 **47%** / PR **#25444** 同一方向）。
6. **指标要读标签**：**Acceptance Rate** 不是加速比；本场吞吐提升是 **tokens/sec** 相对 V0 的 **2%–18%**（Nemotron）与 **31%–91%**（Granite），不要把 TTFT/ITL 的局部回退误读成「V1 全面更差」——幻灯已用 \*except 标出例外并发点，并点明 **调度动力学不同**。
7. **DCP（`-dcp`）** 对 MLA 的「TP 复制 KV」是四两拨千斤：屏上 **8× KV**、**2–3×** 吞吐（H200 单机场景）；但 **1P1D disagg** 在 prefill-heavy 负载下 **TTFT** 可能更差——吞吐收益与 TTFT 曲线要分开看。
8. **Kernel 治理**：从外部项目 vendor 的 Triton/CUDA 内核会迅速分叉；尽早决定 in-tree 还是官方 fork，否则 bugfix 无法回流。
9. **评测要钉版本**：Hybrid 的 V0/V1 对比应固定在 **v0.10.2** 这类仍双栈的版本；主分支拆掉 V0 后再谈「回归 V0」没有意义。
10. **长上下文动机要落到工作负载**：RAG / Agent / Reasoning 三条模式决定你优化的是「状态体积」还是「prefill 二次复杂度」——Hybrid 主要打的是前者，并借线性复杂度缓解后者。

---

## 35. 数字核对与口播勘误

| 类型 | 屏幕 / 权威来源 | 口播或 ASR |
| --- | --- | --- |
| 场次编号 | Office Hours **#33** | ASR：「number three」 |
| 发布规模 | **740** commits / **266** contributors / **97** new | 口播「over **700** commits」 |
| Semantic Router stars | 口播近 **1500** | — |
| Contributors | 屏 **>1500** | 口播 over 1500 |
| CUDAGraph 预告 | 推文 **47%**；表最高 **6.20 req/s** | — |
| DCP | **8×** KV；**2–3×** 吞吐（H200） | 口播一致 |
| Hybrid 状态 | **64KiB** / **2.57MiB**；**40×** / **200×**；**131,072** tokens | 口播「2.57 megabytes」「200 times」 |
| Page align | **65536** → attention **2752512**（`block_size=672`）；mamba **2695168**→ pad 到 **2752512**；`MambaSpec(block_size=131072)` | 口播「64 kilobytes」「around 2 megabytes」「block size of 672」 |
| Nemotron 吞吐提升 | 屏 **(2%–18%)** | 口播「around 2% to 18%」 |
| Granite 吞吐提升 | 屏 **(31%–91%)** | 口播「up to like 91%」 |
| Day of Learning | 屏 Oct **16**, 2025 | 口播 4 tracks / 12 sessions / 17 speakers / sub-2h |
| 专名 ASR | vLLM / Mamba / Qwen / Jamba / Nemotron / Granite / FlashInfer / Saša / Goin | VLM·BLM / mambo·mambber / Quen·Quinn / jambo / Neotron / Grenite / flash info / Sasha / Going |
| 跳过的幻灯 | Deck 有两页 **Mamba State Tensor Striding** | 口播明确 skip，留时间给 Q&A |
| Disagg 吞吐柱顶 | **0.08/0.09，0.53/0.83，0.78/1.05，1.12/1.23** | 口播未逐条读数 |
| Disagg TTFT 点旁 | Non Disagg **72/72/72/75/80/82/85**；Disagg **90/90/90/91/150/205/263** | 口播未逐条读数；博客亦承认高负载 TTFT 可能回退 |
| Disagg 左图 Batch Size | X 轴四组刻度 **1 / 16 / 32 / 64** | 柱顶 **0.08/0.09，0.53/0.83，0.78/1.05，1.12/1.23** |
| Disagg 右图最右点 | Non Disagg 点旁 **85**；Disagg(1P1D) 点旁 **263** | X 轴 QPS/Node 末刻度 **11** |
| Nemotron / Granite | 柱顶没有印数字；页脚印着 **(2%–18%)**、**(31%–91%)**，以及 Nemotron 的 **except @ concurrency 4/8**、**except @ concurrency 16** | 正文只对照刻度线写柱的高低，不另给柱顶数值 |

---

## 36. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=uWQ489ONvng |
| 官方幻灯 | https://docs.google.com/presentation/d/1nzMPjzlGuKtOveHSe3zVeQXdqgSmHzeZaWOz5Im9i3U/ |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| PyTorch Disagg 博客 | https://pytorch.org/blog/disaggregated-inference-at-scale-with-pytorch-vllm |
| Qwen3-Next 博客 | https://blog.vllm.ai/2025/09/11/qwen3-next.html |
| Lookahead Reasoning | https://hao-ai-lab.github.io/blogs/lookaheadreasoning/ |
| DCP / Terminus 推文 | https://x.com/vllm_project/status/1970814441718755685 |
| R1×Nature 推文 | https://x.com/vllm_project/status/1968506474709270844 |
| Full CUDAGraphs 推文 | https://x.com/mgoin_/status/1970601094142439761 |
| Prefix caching WIP | PR **#23941** |
| Logical vs physical page | PR **#24486** |
| CUDAGraph 默认 PR | **#25444** |
| Office Hours 报名 | https://red.ht/office-hours |

---

## 37. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:03 | Saša 开场、新人欢迎、介绍 Michael / Thomas |
| 00:03–00:15 | 近两周更新：活动、What is vLLM、Disagg、Qwen、Lookahead、DCP、Nature |
| 00:15–00:26 | **v0.10.2** 详解；ARM wheel；Full CUDAGraphs 预告 |
| 00:26–00:52 | Thomas：Mamba 谱系 → Hybrid 表 → V0/V1 状态管理 → 页对齐 → 基准 |
| 00:52–01:00 | Q&A：模型名、CUDA graph / Triton、kernel 目录、prefix caching、Atlas |

---

*字幕来源：YouTube 英文自动字幕（yt-dlp android 客户端 `en` VTT）。专名与数字以屏幕 / 官方幻灯为准。*
