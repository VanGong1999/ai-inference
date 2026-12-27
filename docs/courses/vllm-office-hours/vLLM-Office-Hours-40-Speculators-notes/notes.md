# vLLM Office Hours #40｜Intro to Speculators（2026-01-15）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与项目更新（**Native KV Offloading**、**Unsloth 长上下文 RL**、重要 **RFC**），专题 **Speculative Decoding** 原理与适用场景，**Speculators** 库与 **EAGLE-3**，**Hidden States** 离线数据管线，**Training-time Test / Packing / FlexAttention / FSDP** 训练要点，以及在 **vLLM** 中部署与 **GuideLLM** 评测、全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 Q&A 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #40] Intro to Speculators - January 15, 2026** |
| 视频 | https://www.youtube.com/watch?v=2ISAr_JVGLs |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 21** 集；用户 1–51 范围中的 **第 21** 集） |
| 时长 | **约 56:58**（本地 `ffprobe` **3418.21 s**；源片 **1920×1080**） |
| 上传日期 | **2026-01-16**（YouTube `upload_date` **20260116**；场次日期按标题 **January 15, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager，Red Hat） |
| 项目更新 | **Michael Goin**（Principal Engineer / **vLLM Core Committer**，Red Hat） |
| Speculators 专题 | **Fynn Schmitt-Ulms**、**Helen Zhao**、**Rahul Tuli**（ML Engineer，Red Hat） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1s4eAb7v-rdZt8smyULBJWGXjJXrgFTZWnwqYa2-h1l4/)（导出 PDF **50** 页，**960×540 pts** → 本笔记统一 **1920×1080**；另含若干帧 Live Meet 全幅 **1920×1080** 用于 Q&A） |
| Speculators 仓库 | https://github.com/vllm-project/speculators |
| 文档 | https://docs.vllm.ai/projects/speculators/en/latest/ |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and what's new in the vLLM community over the past week |
| 11:02 | Deep dive into to Speculators |
| 48:34 | Q&A and Discussion |

（口播约 **00:01** 起开场；约 **02:33** 交接 Michael；约 **11:02** 起 Fynn / Helen / Rahul 自我介绍与目录；约 **12:00** Speculative Decoding 原理；约 **16:27** Rahul 讲何时/为何使用；约 **25:00** Fynn 介绍 Speculators / EAGLE-3；约 **28:30** Helen 讲 Hidden States 管线；约 **35:20** Fynn 讲训练；约 **45:00** Rahul 讲部署与 GuideLLM；约 **48:34** Q&A。结尾 Thank you 页只放在收束小节，**不**冒充问答截图。）

**字幕说明**：`yt-dlp --write-auto-sub` 遇 **HTTP 429**。本笔记口播依据 **YouTube timedtext 英文自动字幕**（`en` json3 → `transcripts/en_auto.srt`，**1301** cues）。覆盖约 **00:00:01–00:56:49**。检测到两处 cue 间隔 **≥8 s**：约 **50:59–51:21**（**~22.4 s**）与约 **53:59–54:07**（**~8.0 s**）。对照音频：两段均为 **Q&A 等待发言的静音/极低音量**（「come off mute」后空场、以及问答间隙），**不是** VAD 切掉口播；故**未**再跑 faster-whisper。TubeAlfred 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM/BLM/VM、**Saša**→Sasha、**Goin**→Goyne、**Fynn**→Finn/Fen/Ben、**Rahul**→Rool、**EAGLE-3**→Eagle/Ego 3、**Helion**→Helium/Helen、**Unsloth**→Unslaught/OnSloth、**n-gram**→engram、**DFlash**→Dlash/Dflash、**ShareGPT/UltraChat** 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9（未左右裁切）。Q&A 另收录源视频全幅 Meet 帧 **1920×1080**（含讲者小窗/UI chrome）。**不以**结尾 Thank you 页冒充问答画面。

**范围**：仅本集 Office Hours **#40**。不含后续 Jan 22 LLM Compressor、Jan 29 CPU Offloading Connector 等专场正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [后续 Office Hours 预告](#2-后续-office-hours-预告)
3. [What is vLLM](#3-what-is-vllm)
4. [Native KV Offloading Connector](#4-native-kv-offloading-connector)
5. [Unsloth：7× 更长上下文 RL](#5-unsloth7-更长上下文-rl)
6. [重要 RFC](#6-重要-rfc)
7. [专题交接与目录](#7-专题交接与目录)
8. [Speculative Decoding 是什么](#8-speculative-decoding-是什么)
9. [工作原理：Vanilla vs Speculative](#9-工作原理vanilla-vs-speculative)
10. [三步：投机、并行校验、拒绝采样](#10-三步投机并行校验拒绝采样)
11. [何时使用（不是万能药）](#11-何时使用不是万能药)
12. [为何使用：无损与正交优化](#12-为何使用无损与正交优化)
13. [性能图：Math Reasoning 与多任务 RPS](#13-性能图math-reasoning-与多任务-rps)
14. [Speculators 库与 EAGLE-3](#14-speculators-库与-eagle-3)
15. [Hidden States 生成与离线数据管线](#15-hidden-states-生成与离线数据管线)
16. [EAGLE-3 训练：TTT、Packing、FlexAttention](#16-eagle-3-训练tttpackingflexattention)
17. [在 vLLM 中部署与 GuideLLM 评测](#17-在-vllm-中部署与-guidellm-评测)
18. [路线图与参与方式](#18-路线图与参与方式)
19. [Q&A 全记录](#19-qa-全记录)
20. [社区收束](#20-社区收束)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)
24. [附录：本场时间线](#24-附录本场时间线)

---

## 1. 开场与嘉宾

![Office Hours 40 标题页与嘉宾](slides/01_title.webp)

**Saša Zelenović** 开场：与 **Michael Goin** 已共同主持 Office Hours 到 **第 40** 场，约一年半；感谢社区把节目撑下来。一月通常是 **bi-weekly**，但一月变成了偏 **weekly**，二月看起来也类似。

本场嘉宾（屏幕列名，**以屏幕为准**）：

- **Michael Goin** — Principal Engineer，Red Hat；**vLLM Committer**
- **Saša Zelenović** — Developer Marketing and Advocacy Manager，Red Hat
- **Fynn Schmitt-Ulms** — ML Engineer，Red Hat
- **Helen Zhao** — ML Engineer，Red Hat
- **Rahul Tuli** — ML Engineer，Red Hat

投影片主标题：**Special Topic: Intro to Speculators, a unified library for building and storing speculative decoding algorithms for LLMs with vLLM**。标题页红章日期写的是 **January 8, 2026**；YouTube 标题与描述为 **January 15, 2026**——笔记场次以 **YouTube 标题 January 15, 2026** 为准，并在勘误中注明投影片日期差。

---

## 2. 后续 Office Hours 预告

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」：

**vLLM Project Update**

- **vLLM Native KV Offloading**
- **Longer Context RL with vLLM + Unsloth**
- **Important vLLM RFCs**

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** Intro to Speculators…
- **[Jan 22]** LLM Compressor update
- **[Jan 29]** Deep Dive into the vLLM CPU offloading connector

底部：Register for all sessions / View previous recordings。口播：录像与投影片都挂在 YouTube 描述里；找不到资源可以找 Saša。

---

## 3. What is vLLM

![What is vLLM 生态页](slides/03_what_is_vllm.webp)

**Michael**：本周原希望讲 **v0.14** 正式发布，但仍在 release candidate 最终冲刺；下期再完整讲 release。先做社区与周边更新。

屏幕要点（**以屏幕为准**）：

- 定位：**The High-Throughput and Memory-Efficient inference and serving engine for LLMs**
- 安装示例：`$ uv pip install vllm --torch-backend=auto`；`$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- **Broad Model Support（>100 arches）**：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere 等
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；Disagg Prefill/Decode、Disagg Encoder
- 人气与规模：**65K+** GitHub stars；**800+** PRs/月；**500K++** GPUs deployed 24/7；**2K+** contributors；**10K+** members in slack.vllm.ai；另写 **>2000 Contributors from >50 major companies**
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等
- 生态：LLM Compressor、vLLM Semantic Router 等（口播还提到 Omni、GuideLLM、production stack、**llm-d** 等）

---

## 4. Native KV Offloading Connector

![vLLM Native KV Offloading Connector](slides/04_kv_offloading.webp)

博客：https://blog.vllm.ai/2026/01/08/kv-offloading-connector.html

屏幕数字与用法（**以屏幕为准**）：

- **Up to 9x increase in throughput on H100**
- **2x–22x reduction in TTFT for cache hits**
- 试用：`--kv_offloading_backend native --kv_offloading_size <GB>`
- 页脚邀请：**Come to the deep dive at the vLLM Office Hours on Jan 29th!**

**左图 Concurrent Requests Throughput**：Llama-3.1-8B-Instruct，NVIDIA H100，**10000** 条 prefill、每条 **512** tokens。横轴 **CPU Hit Rate (%)**，纵轴吞吐。Without CPU Offloading 近似水平线；With CPU Offloading 随 hit rate 上升。曲线数据点旁**没有印出倍率标签**。左图右侧还有一条纵轴 **KV Data Throughput (GB/s)**，刻度从 **5** 到 **45**。页眉给出的 headline 是 **Up to 9x increase in throughput on H100** 与 **2x–22x reduction in TTFT for cache hits**。

**右图 Single GPU → CPU Transfer Throughput**：H100，单次传输 **1000** blocks；比较 **DMA** 与 **Custom Kernel**。小 block 时 Custom Kernel 明显更高，大 block 两者逐渐接近平台。

口播补充：此前已有 **LMCache / Mooncake** 等集成，以及 disagg PD（如 Nixl）；这次是 **native async** 实现，并带自定义 kernel。

---

## 5. Unsloth：7× 更长上下文 RL

![7x Longer Context RL with vLLM + Unsloth](slides/05_unsloth_rl.webp)

链接：https://unsloth.ai/docs/new/grpo-long-context

屏幕文案要点（OCR + 投影片，**以屏幕为准**）：

- RL 最大挑战之一是支撑长 reasoning traces；新数据搬运 + batching 算法使上下文约 **~7×** 更长（文中写 **can be more than 12×**），相对其它已用 FA3 / kernels / chunked losses 的优化设置，**无 accuracy 或 speed 下降**
- Unsloth 现可在 **80GB H100** 上，用 vLLM 做：
  - **gpt-oss-20b BF16 GRPO**，上下文 **65K**
  - **Qwen3-8B QLoRA GRPO**，上下文 **110K**
- **gpt-oss** 在单卡 **192GB** GPU 上可达 **380K** context
- 页上还有两组 B200 上 New/Old Unsloth Patches 的 GRPO 指标图（细刻度以屏幕图为准；页标题概括为 **7x Longer Context RL**）

口播：适合把 RL 实验拉到更可及的硬件（H100，甚至 L4 / 本地 3090、4090）。

---

## 6. 重要 RFC

![Important vLLM RFCs](slides/06_rfcs.webp)

入口：https://github.com/vllm-project/vllm/issues?q=state%3Aopen%20label%3ARFC

屏幕四张卡（编号 **以屏幕 OCR 为准**）：

| RFC | Issue |
| --- | --- |
| Online Quantization Roadmap | **#32029** |
| Extending vLLM Pause/Resume API to support in-flight requests and DPEP scenarios | **#32103** |
| Add Helion integration in vLLM | **#32219** |
| vLLM IR: A Functional Intermediate Representation for vLLM | **#32358** |

口播要点：

- **Online quantization** 与 **Pause/Resume**：对大规模 **RL** 循环（训练不断推权重、推理侧重新量化）很关键。
- **vLLM IR**（Luca 等）：更好地封装 custom op，服务多硬件 / 多 kernel DSL。
- **Helion**（口播 ASR 常写成 Helium/Helen）：PyTorch 侧介于 PyTorch 与 Triton 的 DSL；写 Helion 有望与周围 PyTorch 自动融合，提升 **torch.compile** 与 kernel fusion。计划在未来数月让它在 vLLM 中成为一等公民。

Michael：欢迎在 RFC 上留言——社区兴趣直接决定他们花时间推进哪些提案。随后交接 Speculators 团队。

---

## 7. 专题交接与目录

![Today's special topic: Intro to Speculators](slides/07_special_topic_speakers.webp)

![Content table](slides/08_content_table.webp)

三位自我介绍（口播）：

- **Fynn**：Model Op 团队，主攻 Speculators
- **Helen**：同团队，做 Speculators
- **Rahul**：同团队，Speculators 与相关工具

**Content table**（屏幕）：

1. Speculative Decoding intro  
2. Speculators library intro  
3. Data generation for eagle3 training  
4. Training a draft model in speculators  
5. Serving a speculators model in vLLM  

---

## 8. Speculative Decoding 是什么

![Speculative Decoding 定义](slides/09_sd_intro.webp)

**Helen** 开讲。屏幕定义：

- **Lossless** 技术：用 draft model（speculator /「小模型」）提出 tokens
- 大模型（base / target）在 **单次 forward** 中并行校验
- **不牺牲质量**：每个被接受的 token 都保证来自与直接由 base model 采样相同的分布

口播直觉：很多「容易」的 token（如 the / a / of / it）未必需要 **235B** 级模型去「猜」；draft 负责前瞻，verifier 负责盖章。

---

## 9. 工作原理：Vanilla vs Speculative

![Vanilla vs Speculative Decoding](slides/10_vanilla_vs_sd.webp)

![Vanilla text generation](slides/11_vanilla_generation.webp)

**Vanilla**：tokenize文本 → LLM forward → 得到下一 token 的概率分布 → decoding 采样一个 token → 拼回输入再跑。一次 forward **只产出一个 token**，完全串行。

---

## 10. 三步：投机、并行校验、拒绝采样

![三步总览](slides/12_sd_three_steps.webp)

屏幕写明三步：**Token Speculation**、**Parallel verification**、**Rejection Sampling**。

![Token Speculation](slides/13_token_speculation.webp)

示例：输入 *What colour is the sun?*，**k = 3** 时 draft 预测后三个 token。图中示意概率（**以屏幕为准**）：**it 0.9**、**is 0.7**、**orange 0.8**。

![Parallel verification](slides/14_parallel_verification.webp)

把 draft 序列喂给 base，在「假设它们正确」的条件下一次性前向：得到对各已投机 token 的置信，并额外得到 **下一个** 由 base 给出的候选 token。

![Rejection sampling](slides/15_rejection_sampling.webp)

按 draft 概率与 base 概率做接受/拒绝。屏幕表格示意（**以屏幕为准**）：

| | it | is | orange | and |
| --- | --- | --- | --- | --- |
| Draft | **0.9** | **0.7** | **0.8** | （空） |
| Base | **0.9** | **0.9** | **0.7** | **0.8** |

口播：base 对 *it / is* 较有信心，对 *orange* 较低 → 拒绝该 token，其后 draft 结果一并丢弃。

![SD generation 动画式回顾](slides/16_sd_generation_recap.webp)

回顾：**Autoregressive draft** → **Target 并行校验** → **从 target 分布采样**。图例含 prefill / draft / accepted / rejected。即使最坏情况下全部 draft 被拒，仍至少得到 **1** 个来自 base 的 token。

---

## 11. 何时使用（不是万能药）

![When to use — 引言引用](slides/17_when_to_use_quote.webp)

**Rahul** 接手。屏幕引用：

> "Speculative decoding trades spare compute for saved memory bandwidth; when there is no spare compute (high throughput), the trade becomes a loss."

先拆 LLM 推理两类时间：

1. **数据搬运**：权重从 VRAM 搬到计算核心  
2. **实际算力**

现代 GPU 算术极强；**低 batch** 时核心常空转，时间主要花在搬权重——此时把「闲置算力」换成 draft 的额外 forward，常能加速。**高 batch / 高 QPS** 时 GPU 已饱和，再加 draft 可能变慢。

![Use it / Avoid it](slides/18_when_to_use_rules.webp)

屏幕规则（**以屏幕为准**）：

**Use it for**

- **Latency sensitive**、面向用户的应用：如 **RAG、agents、assistants**（通常生成较长回复，关心端到端延迟）

**Avoid it if**

- **Throughput-heavy**（大 batch、高并发）——算力已是瓶颈  
- **大 prompt + 小输出**：只改善 **ITL**，**不改善 TTFT**，对请求总延迟帮助很小（如选择题短答）

口播经验法则：短答、GPU 总是打满 → 慎重；**内存带宽 bound** 且在意延迟 → 值得开。

---

## 12. 为何使用：无损与正交优化

![Why use — 要点列表](slides/19_why_use_bullets.webp)

屏幕四条：

1. **Loss-less**  
2. 与 **quantization** 正交——draft 与 target **都可以量化**  
3. 与 **Flash Attention / Flex Attention** 等加速正交  
4. 在正确 regime 下有可观加速，让 GPU 用得更有效  

![Why use — 技术解释](slides/20_why_use_technical.webp)

三条机制（屏幕）：

- **Weight Amortization**：一次权重加载校验多个「猜中的」token  
- **Utilizing Idle Hardware**：小 batch 时用空闲核心验 draft  
- **Increased Arithmetic Intensity**：提高每加载字节对应的数学运算量  

侧栏总结：把空闲算力变成穿过内存瓶颈的「捷径」，在系统尚未饱和时降低延迟。

---

## 13. 性能图：Math Reasoning 与多任务 RPS

![Math Reasoning：Qwen3-32B 与 Llama-3.3-70B](slides/21_perf_math_reasoning.webp)

页脚文字（**以屏幕为准，整句抄录**）：

> Performance of speculator models in math reasoning for **Qwen3-32B (2xA100)**，and **Llama-3.3-70B-Instruct (4xA100)**. Speculative decoding achieves **2–2.7x speedup** in the low-latency regime across both models.

图注：黑线 = No speculative decoding；绿线 = Speculative decoding；色带表示相对加速（深色更好）。色条刻度可见约 **2.0**（左图）与约 **2.7**（右图）量级标注。曲线数据点本身**未逐点印数字标签**（目视确认）；正文加速比以页脚 **2–2.7x** 为准。口播与页脚一致：**至少 2–2.7×**。

![多任务：Coding / Math / Summarization](slides/22_perf_tasks_rps.webp)

三图均为 **Qwen3-32B**（**以屏幕标题为准**；勿写成 Qwen2）：**Coding**、**Math Reasoning**、**Summarization**，硬件说明在页脚：**(2xA100)**。

页脚（**以屏幕为准**）：

> Speculative Decoding shows **1.7x speedup** in low RPS regime, (2xA100)

口播：Coding 图在较高 RPS 会出现 **拐点**——之后 speculative 可能比 vanilla **更慢**（色带偏红）。Math / Summarization 在所示范围内仍多呈加速。**1.7×** 指低 RPS 体制下的加速，**不是** Acceptance Rate，也不是 TTFT。

这些曲线均由团队用 **Speculators** 训练出的模型 + 评测得到（后文 Rahul 在 Q&A 再确认）。

---

## 14. Speculators 库与 EAGLE-3

![Speculators 库定位](slides/23_speculators_library.webp)

**Fynn**：过去约一年在做的事——给社区与研究里众多 speculative decoding 算法一个**统一落点**：强实现、训练与转换代码、便于自制 draft，并输出带 config 的 **safetensors**，方便在 vLLM 加载。

屏幕三条：

- 统一库：创建 / 转换 / 训练 draft，面向 vLLM 部署  
- **Hugging Face-compatible** 格式  
- 配置好即可在 vLLM 中加载  

仓库：https://github.com/vllm-project/speculators  

![EAGLE-3](slides/24_eagle3.webp)

今日聚焦算法：**EAGLE-3**（Li et al. 2025，https://arxiv.org/abs/2503.01840）。

屏幕：

- 输入：target 中 **3 层** hidden states（拼接并 embedding）+ **token embeddings**  
- 自回归生成并采样 draft tokens  
- 每步更新内部 hidden state  

口播：实现上常极小（甚至约 **单层 decoder block**），却因「钩进」verifier 多层表征，能在较少参数下拿到较好 acceptance；推理时 vLLM 负责取出 hidden states 交给 EAGLE-3。训练则需要 **hidden states + token ids + targets** 数据集——下一节 Helen 讲如何用 vLLM 抽 hidden states。

---

## 15. Hidden States 生成与离线数据管线

![章节页](slides/25_hidden_states_section.webp)

![What we'll cover](slides/26_what_well_cover.webp)

覆盖：Hidden States Generator、架构与组件、Offline Data Generation Pipeline。

![The Problem](slides/27_the_problem.webp)

**Challenge**：draft 要学 target 内部表征 → 需要中间层 ground-truth hidden states → 还要能对生产级数据集与超大模型扩展（口播举例 **Qwen 235B** 量级）。

**Solution**：**VllmHiddenStatesGenerator**（prefill 阶段捕获）+ 可复现的离线管线 + 面向多 GPU / 大模型优化。

![Hidden States Generator API](slides/28_hidden_states_generator.webp)

代码位置（屏幕）：`vllm_hidden_states_generator.py:VllmHiddenStatesGenerator`

核心能力：用 vLLM 抽中间层；**prefill-only**；支持 **TP**；multiprocess batch。

示例（屏幕）：

```python
generator = VllmHiddenStatesGenerator(
      model_path="meta-llama/Llama-3.1-8B-Instruct",
      layer_ids=[2, 16, 29, 31],  # Auto-selected if None
      tensor_parallel_size=2,
      gpu_memory_utilization=0.8
  )
output = generator.generate(batch_input_ids)
# Output: {input_ids, hidden_states: [layer0, layer1, ...], loss_mask}
```

口播：未指定 `layer_ids` 时，按 EAGLE-3 论文惯例 **自动选 4 个关键层**（研究团队在用的那套）。

![Generator workflow](slides/29_generator_workflow.webp)

流程：`generate()` → scheduler 排队/组 batch → executor → RPC 启动 **custom worker** 做 capture → Capture buffer 存 hidden states 再经 RPC 返回。

![Custom worker](slides/30_custom_worker.webp)

`HiddenStatesWorkerExtension`（`custom_worker.py`）：

1. 经 extension 打补丁到 forward（`_patched_forward()`）  
2. 在指定层插入 capture hooks  
3. 在 **residual 相加之后、normalization 之前** 取状态  
4. 仅 **TP rank 0** 捕获，避免重复  
5. batch 过程中先放 GPU 内存  

完全不改模型源码；批处理 + 异步落盘控内存。

![Offline pipeline 三阶段](slides/31_offline_pipeline.webp)

**Stage 1 Data Preprocessing（preprocessing.py）**

- 加载 **ShareGPT / UltraChat / custom**  
- chat template 分词  
- **loss mask**：`1`=assistant tokens，`0`=user/system  
- token 频次分布（后文 vocab mapping；常训 **缩减词表**）  
- HuggingFace **fingerprint** 缓存，便于中断恢复  

**Stage 2**：Hidden States Extraction（上一节 generator）  

**Stage 3 Configuration & Metadata**

- `data_config.json`（命令、包版本、GPU 信息等完整可复现）  
- `token_freq.pt`  
- 追踪训练复现所需元数据  

![Data Generation 数据结构](slides/32_data_format.webp)

流程图（屏幕）：conversation JSON → Apply chat template and tokenize → `tokens` / `loss mask` → verifier 带 hidden state capture → 右侧产物：

- `tokens: [seq_len]`  
- `loss mask: [seq_len]`  
- `hidden_states`: **list of 4 tensors**，形状 **`[seq_len, hidden_dim]`**  

脚注（**以屏幕为准**）：**第 4 个** hidden state 是 verifier **`lm_head` 之前**的最后一层输出。先存 last layer，之后再用 verifier 的 `lm_head` 算目标分布更省——因为 **`hidden_dim` 通常比 vocab size 小几个数量级**。

---

## 16. EAGLE-3 训练：TTT、Packing、FlexAttention

![Eagle3 Training 章节页](slides/33_eagle3_training.webp)

![General LLM training recap](slides/34_llm_training_recap.webp)

![Loss 展开](slides/35_llm_training_loss.webp)

**Fynn** 回顾：推理通常只用最后位置的分布采样；训练则对每个前缀并行算 next-token loss。蒸馏时目标不是 ground-truth token，而是 **teacher 与 student 分布对齐**——spec decoding 训练也走这条路，好让 draft 贴近 verifier。

![Training-time test](slides/36_ttt.webp)

**Training-time test（TTT）**（Li et al. 2025，同上 arXiv）：训练期模拟多步 draft。对每个前缀生成下一步 draft，再重复可配置的 **ttt steps**；对第 1、第 2、… 步预测分别算 loss。这会改变 attention mask，影响训练循环设计。

![Padding vs Packing](slides/37_padding_packing.webp)

- **Padding**：batch 内 pad 到 `max(len(s))`——实现简单，但 pad token 仍吃满额计算，最后再靠 mask 丢掉  
- **Packing**：拼成 `1 × sum(len(s))` 的长序列，塞进更多真实 token，加速训练  

![Packing attention mask](slides/38_packing_mask.webp)

![TTT 后的 packing mask](slides/39_packing_mask_ttt.webp)

Packed 序列要靠 mask 保证「只看本序列」；再叠加 **causal**。TTT 第一步之后还会出现额外 **对角线**（draft 查询看上一轮 KV）。整套 TTT + packing 都可通过精心构造的 attention mask 实现。

![FlexAttention](slides/40_flexattention.webp)

问题：这种 mask **非常稀疏**；普通 FlashAttention 的「packed causal」不能直接吃「额外对角线」。团队用 **FlexAttention**（Dong et al. 2025，https://arxiv.org/abs/2412.05496）：用 mask function 描述需计算的区域，`torch.compile` 后按 block 跳过空块 → 训练又快又省显存。

![Additional Training Features](slides/41_training_features.webp)

额外能力（屏幕）：

- **Distributed training via FSDP with AMP**（`torchrun` 启动；低精度前向 + 较高精度梯度累加）  
- **Multi-backend metric logging**：console；可选 **W&B / Trackio / TensorBoard** 或组合——记录 loss、acceptance rates 等  

Fynn：欢迎大家用这套管线训自己的模型并反馈。

---

## 17. 在 vLLM 中部署与 GuideLLM 评测

![How to use 章节页](slides/42_how_to_use_section.webp)

![Finding a drafter](slides/43_finding_drafter.webp)

**Rahul**：先找到合适的 drafter——

1. **自己训练**（Speculators 可训 EAGLE-3）  
2. **转换**已有研究仓库里的 drafter 到 Speculators 格式（库内有转换工具），或直接按原格式使用  
3. 逛 **RedHatAI** 在 Hugging Face 上的 Speculators collection（右侧 Hugging Face 卡片印出的参数量与下载量（以屏幕为准）：

| 模型 | 参数量 | 更新 | 下载 |
| --- | --- | --- | --- |
| `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3` | **1.0B** | 27 days ago | **6k** |
| `RedHatAI/Llama-3.3-70B-Instruct-speculator.eagle3` | **2B** | Dec 2, 2025 | **406** |
| `RedHatAI/Qwen3-8B-speculator.eagle3` | **1B** | Dec 2, 2025 | **42.2k** |
| `RedHatAI/Qwen3-14B-speculator.eagle3` | **1B** | Dec 2, 2025 | **118** |

这些是 drafter 卡片上的下载量，不是加速比）  

Note（屏幕）：Speculators **既能训 EAGLE-3，也能做格式转换**。

![Shorthand serve](slides/44_shorthand_command.webp)

**Shorthand（易部署）**——屏幕代码：

```bash
vllm serve --model RedHatAI/Qwen3-8B-speculator.eagle3

curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "prompt": "The future of AI is",
  }'
```

口播：Speculators 格式下，「`vllm serve` 投机模型」即可。

![Long-form speculative-config](slides/45_long_form_command.webp)

**Long form（换 verifier / 细调）**——屏幕：

```bash
vllm serve Qwen/Qwen3-8B \
  -tp 1 \
  --speculative-config '{
    "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
    "num_speculative_tokens": 3,
    "method": "eagle3"
  }'
```

可换量化版 verifier、改 `num_speculative_tokens` 等。curl 仍可打同一 completions 接口（屏幕示例 prompt 同上）。

![GuideLLM benchmark](slides/46_guidellm_command.webp)

**GuideLLM**（vLLM 生态内的性能基准工具）——屏幕：

```bash
GUIDELLM__PREFERRED_ROUTE="chat_completions" \
  guidellm benchmark \
    --target "http://localhost:8000/v1" \
    --data "RedHatAI/speculator_benchmarks" \
    --data-args '{"data_files": "HumanEval.jsonl"}' \
    --rate-type sweep \
    --max-seconds 600 \
    --output-path "Qwen3-8B-HumanEval.json" \
    --backend-args '{
      "extra_body": {
        "chat_completions": {
          "temperature": 0.6,
          "top_p": 0.95,
          "top_k": 20
        }
      }
    }'
```

口播：按类似命令可得到期望的加速与性能数字。

---

## 18. 路线图与参与方式

![Next steps](slides/47_next_steps.webp)

屏幕正在做的事：

- **Online hidden states generation through vLLM**（含 regeneration support）  
- **Vision Language models** 支持  
- 扩展算法：**DFlash**、**MTP**（屏幕拼写 **Dflash**；口播 ASR 常糊成 Dlash）  

![Learn more and get involved](slides/48_learn_more.webp)

- Speculators Documentation：https://docs.vllm.ai/projects/speculators/en/latest/  
- Slack：`#speculators`、`#feat-spec-decode`  
- Data Generation and Training Scripts：https://github.com/vllm-project/speculators/blob/main/scripts/README.md  
- End-to-end examples：https://github.com/vllm-project/Speculators/tree/main/examples/data_generation_and_training  
- 已训练模型：看 **Red Hat AI Hub**  
- 欢迎盯 **Good First Issues**、提想要的 drafter  

![Get involved with the vLLM Community](slides/49_get_involved.webp)

Contribute / 反馈 Office Hours / 加入 Slack / 加入 Red Hat 的 vLLM 使命（招聘）。

---

## 19. Q&A 全记录

约 **48:34** 进入讨论。投影片停在 Learn more；问答配图用 Meet 全幅，**不用** Thank you 页冒充。

![Q&A 开始：Learn more 页 + 讲者](slides/51_qa_learn_more_live.webp)

**Michael**：现场兴趣很高。先问：社区/生产里大家怎么用 Speculators？有没有 production 用户？

![讨论用量](slides/52_qa_usage_discussion.webp)

**Rahul**：已经有不少人在用 speculative decoding。**训练支持较新**——内部研究团队是训练管线的第一用户；本场性能图的模型就是 Speculators 训出来、再用 **GuideLLM** 跑的。社区与大型企业都有使用，仓库仍在成长期，想听社区要什么。

**Michael**：外部贡献者从哪里入手最容易？

**Rahul**：仓库里的 **good first issues**；有通用诉求可开 **RFC/Issue**，会有人回。

![聊天活跃](slides/53_qa_chat_activity.webp)

Michael 见聊天已在答问，请讲者挑重要的口头回复，或请举手者开麦。

![Amit：高 RPS 区域怎么办](slides/54_qa_amit_high_rps.webp)

聊天可见 **Amit Bhatti** 一类问题（屏幕气泡摘要）：**高 RPS 区间 speculative 收益下降，计划如何克服？**

**Michael**：这是 vLLM 侧长期议题；最早几期 Office Hours 里 **Lily** 讲 speculative decoding 时就碰到过。难点在高效实现：动态改 batch/padding、与 **CUDA Graphs** / 调度决策交互，以及 **何时降低 candidate token 数** 的阈值。他记得约前一天还有相关 PR，方向乐观。整体「高负载下自动减投机」主要落在 **vLLM runtime**；Speculators 侧继续推更高 **acceptance length** 的模型。

![动态投机 PR 讨论](slides/55_qa_dynamic_speculation.webp)

**Fynn** 补充：Slack 上也有人贴了 **dynamic** 实现——随 batch size 增大减少投机量，从而在高 batch 减轻开销。还不完美，极大 batch 仍略贵，但是「几乎可以一直开着、需要时自动降开销」的正确方向。Michael：对，就是那个 PR。

![n-gram vs EAGLE-3](slides/56_qa_methods_ngram.webp)

有人问 **n-gram**（口播 ASR：**engram**）对比 **EAGLE-3** 等。

**Fynn / 团队**：他们实测里 **EAGLE-3** 往往性能最高，但要 **为 verifier 训 draft**（库尽量简化，HF 上也有现成）。**n-gram** 一类更偏 **model-free**，可马上部署。新算法还在冒头，**没有唯一最优答案**，取决于场景。

![Tree attention 是否用于训练](slides/57_qa_tree_attention.webp)

**Michael**：训练里现在用 **tree attention** 吗？还是未来才考虑？

**Fynn**：**目前没用**。训练与推理的考量不同；眼下 **FlexAttention** 已经工作得很好，尚未深挖 tree attention 在训练期是否划算。

---

## 20. 社区收束

![Thank you](slides/50_thank_you.webp)

Michael：感谢 **Fynn / Rahul / Helen** 的综述；感谢听众。参与方式见投影片链接。Saša / Michael：下周还有一场（一月排得很满），不是隔两周——「see you next week」。口播结束约 **56:49**。

（**Thank you** 页仅作收束，不作为问答配图。）

---

## 21. 工程经验

1. **Speculative decoding 不是开关级万能加速**：低负载、内存带宽 bound、长生成 → 收益大；高 RPS / 大 batch / 短答 → 可能持平甚至变慢。  
2. **读图先读页脚与色条单位**：本场 **2–2.7×**、**1.7×** 是 **相对 vanilla 的延迟加速（speedup）**，出现在 **低 RPS / low-latency regime**；不要写成 Acceptance Rate，也不要写成 TTFT。  
3. **无损是产品话术里的硬保证**：接受的 token 必须与 verifier 同分布；可与量化、Flash/Flex Attention 叠加。  
4. **EAGLE-3 吃的是 verifier 的多层 hidden states**：训练数据管线与推理路径必须能稳定导出中间层；第 4 路状态存 **`lm_head` 前** 比存整表 logits 更省。  
5. **Prefill-only + TP + 只在 rank0 捕获**：Hidden States Generator 的可扩展抓手；extension 打补丁优于改模型源码。  
6. **离线三阶段要可复现**：fingerprint 缓存、`data_config.json`、`token_freq.pt`（缩减词表）缺一不可。  
7. **TTT 把「多步 draft」搬进训练**：代价是怪异 attention mask；**Packing + FlexAttention** 是把稀疏 mask 跑快的组合拳。  
8. **FSDP + AMP + 多后端日志** 是训练标配；acceptance rate 应与 loss 一起盯。  
9. **部署分两档**：Speculators 格式 shorthand `vllm serve`；要换 verifier / 调 `num_speculative_tokens` 用 `--speculative-config`。  
10. **GuideLLM + 固定 sampling（如 T=0.6, top_p=0.95, top_k=20）** 才能复现本场那类 RPS–latency 曲线。  
11. **高 RPS 的解药偏 runtime**：动态降低投机深度 / candidate 数；draft 质量再好也替代不了调度侧自适应。  
12. **算法选择看约束**：要极致加速且肯训 → EAGLE-3；要零训练立刻上 → n-gram 等 model-free；库在扩 **MTP / DFlash** 与 VLM。  

---

## 22. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方描述 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 场次 | **#40**；YouTube **January 15, 2026**；上传 **2026-01-16**；时长 **~56:58** | 标题页红章写 **January 8, 2026**——以 YouTube 标题为准 |
| 主持人 | **Saša Zelenović**；**Michael Goin** | Sasha Zenovich；Goyne |
| 讲者 | **Fynn Schmitt-Ulms**；**Helen Zhao**；**Rahul Tuli** | Finn/Fen/Ben；Alen；Rool |
| 库 / 引擎 | **vLLM**；**Speculators**；**GuideLLM**；**EAGLE-3** | VLM/BLM/VM；speculars；Ego/Eagle 3 |
| 生态页 | **65K+** stars；**800+** PRs/月；**500K++** GPUs；**>100** arches；**10K+** Slack | 「200+ arches」类口播若出现，以屏幕 **>100** 为准 |
| KV offload | 吞吐最高约 **9×**（H100）；cache hit 时 TTFT **2×–22×** reduction | 9× 是吞吐提升；2×–22× 是 **TTFT 降低倍数**，勿混成同一指标 |
| Unsloth | 约 **7×**（可 **>12×**）更长 RL context；**65K / 110K / 380K** 等 | Unslaught；「7× 加速推理」误读——屏幕是 **更长上下文** |
| RFC | **#32029** Online Quant；**#32103** Pause/Resume；**#32219** Helion；**#32358** vLLM IR | Helium/Helen → **Helion** |
| 性能图 21 | 页脚 **2–2.7x speedup**；Qwen3-32B **2×A100**；Llama-3.3-70B-Instruct **4×A100** | 色条约 2.0 / 2.7；点上无逐点数字标签 |
| 性能图 22 | 页脚 **1.7x** low RPS；模型标题 **Qwen3-32B**；**2×A100** | 勿写成 Qwen2；1.7× 非 acceptance |
| 示例概率 | draft it/is/orange **0.9 / 0.7 / 0.8**；base **0.9 / 0.9 / 0.7** 与下一 token **0.8** | — |
| Generator 例 | layers **[2, 16, 29, 31]**；Llama-3.1-8B-Instruct；TP=2；util **0.8** | — |
| 数据 | hidden_states **4** 个 `[seq_len, hidden_dim]`；第 4 个在 **`lm_head` 前** | — |
| 部署例 | `RedHatAI/Qwen3-8B-speculator.eagle3`；`num_speculative_tokens`: **3**；`method`: **eagle3** | — |
| GuideLLM | `temperature` **0.6**；`top_p` **0.95**；`top_k` **20**；`--max-seconds` **600**；HumanEval.jsonl | — |
| 路线图 | **DFlash**、**MTP**；online HS；VLM | Dlash / Dflash 拼写以屏幕 **Dflash** 为准 |
| 字幕缺口 | **50:59–51:21**、**53:59–54:07** 为 Q&A 静音，非漏转写 | — |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / GitHub 为准**。

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=2ISAr_JVGLs |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1s4eAb7v-rdZt8smyULBJWGXjJXrgFTZWnwqYa2-h1l4/ |
| Speculators | https://github.com/vllm-project/speculators |
| Speculators 文档 | https://docs.vllm.ai/projects/speculators/en/latest/ |
| 数据/训练脚本 README | https://github.com/vllm-project/speculators/blob/main/scripts/README.md |
| E2E examples | https://github.com/vllm-project/Speculators/tree/main/examples/data_generation_and_training |
| EAGLE-3 论文 | https://arxiv.org/abs/2503.01840 |
| FlexAttention 论文 | https://arxiv.org/abs/2412.05496 |
| KV Offloading 博客 | https://blog.vllm.ai/2026/01/08/kv-offloading-connector.html |
| Unsloth 长上下文 RL | https://unsloth.ai/docs/new/grpo-long-context |
| RFC 列表 | https://github.com/vllm-project/vllm/issues?q=state%3Aopen%20label%3ARFC |
| 报名 | https://red.ht/office-hours |
| Slack | https://slack.vllm.ai |

---

## 24. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–02:33 | Saša 开场、#40 庆贺、议程与后续场次 |
| 02:33–11:02 | Michael：What is vLLM；KV offload；Unsloth；RFCs |
| 11:02–12:00 | Fynn / Helen / Rahul 自我介绍与目录 |
| 12:00–16:27 | Helen：SD 定义与三步原理 |
| 16:27–25:00 | Rahul：何时/为何使用；性能图 2–2.7× 与 1.7× |
| 25:00–28:30 | Fynn：Speculators 与 EAGLE-3 |
| 28:30–35:20 | Helen：Hidden States Generator 与离线三阶段 |
| 35:20–45:00 | Fynn：训练回顾、TTT、Packing、FlexAttention、FSDP |
| 45:00–48:34 | Rahul：找 drafter、serve、GuideLLM、路线图 |
| 48:34–56:00 | Q&A：用量、贡献、高 RPS、动态投机、n-gram、tree attention |
| 56:00–56:58 | 收束；预告下周继续周更 |

---

*笔记整理自 YouTube timedtext 英文自动字幕（1301 cues；≥8s 间隔经音频确认为 Q&A 静音）+ 官方 50 页投影片 + 若干 Q&A Meet 全幅帧；专名与数字已按屏幕核对。*
