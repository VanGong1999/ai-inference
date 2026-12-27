# vLLM Office Hours #50｜GenAI with vLLM on Intel CPUs（2026-05-28）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与第 50 场里程碑、后续场次与 Meetup 预告、Michael 的 **vLLM 项目更新**（Nemotron 3 Nano Omni、Mooncake Store、Artificial Analysis 榜首、TurboQuant 研究、VeRL-Omni、**Elastic Expert Parallelism**、**v0.21**），以及 Intel **Krzysztof Wiśniewski** 专题：**Xeon CPU 上跑 GenAI** 的适用场景、**Xeon AI Performance Advisor（XPA）** 实操、AI Software Catalog、已验证模型、**NUMA / Core Pinning**、Kubernetes 部署与扩缩策略、Embedding/Reranking 建议，加上全部 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #50] GenAI with vLLM on Intel CPUs - May 28, 2026** |
| 视频 | https://www.youtube.com/watch?v=2zbjgVZcUrg |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 11** 集；用户 1–51 范围中的 **第 11** 集） |
| 时长 | **约 54:54**（本地 `ffprobe` **3293.0 s**；源片 **1920×1080**） |
| 上传日期 | **2026-05-29**（YouTube `upload_date` **20260529**；场次日期 **May 28, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Saša Zelenović**（Sr. Manager, Technical Marketing, Red Hat AI）；**Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**） |
| 专题主讲 | **Krzysztof Wiśniewski**（AI Software Engineer, **Intel**；波兰，对本场时区已较晚）——此前也参与过 **Intel Gaudi** 相关 vLLM 支持 |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1i785OasyWQR_OzXocQ8VHd8fnNUJ03vRjTkMQw2LrJE/)（导出 PDF **31** 页，**960×540 pts** → 本笔记统一 **1920×1080**；直播另有 **Q&A** 页，以视频全幅帧收录） |
| Xeon AI Performance Advisor | https://xeonprocessoradvisor.intel.com/ |
| Intel Software Catalog | https://softwarecatalog.intel.com/（口播/演示入口；以屏幕为准） |
| Enterprise Inference | https://github.com/opea-project/Enterprise-Inference |
| NRI balloons 插件 | https://github.com/containers/nri-plugins（`nri-resource-policy-balloons`） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introductions |
| 04:36 | Recent vLLM community content worth checking out |
| 17:00 | What’s new in vLLM v0.21.0 |
| 23:41 | GenAI with vLLM on Intel CPUs |
| 44:38 | Live Q&A and discussion |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en`，已转 `srt`；约 **427 KB** VTT → **240 KB** SRT）。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/VILON、**Saša Zelenović**→Sasha Zalelenovich、**Michael Goin**→Going、**Krzysztof Wiśniewski**→Ciesinski、**Qwen**→Gwen/Quantree、**Xeon**→Zeno、**AMX** 等）。XPA live demo 的实例型号与 TCO **以屏幕截图为准**（口播曾说 r8i / ~$40k，屏幕为 **r6i** 系列与不同年费）。不确定处标 **「以屏幕为准」**。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。XPA / Software Catalog 的 live demo 与 Q&A 页为源视频 **1920×1080** 全幅帧（右侧常含讲者摄像头小窗）。**不以**结尾「Thank you / see you in two weeks」收尾页冒充问答画面。

**范围**：仅本集 Office Hours **#50**。不含后续 June 11 Speculators、June 25 Semantic Router 正文。

---

## 目录

1. [开场：第 50 场与议程](#1-开场第-50-场与议程)
2. [后续 Office Hours 与 Meetup 预告](#2-后续-office-hours-与-meetup-预告)
3. [vLLM 生态速览](#3-vllm-生态速览)
4. [近两周博客：Nemotron Omni 与 Mooncake](#4-近两周博客nemotron-omni-与-mooncake)
5. [Artificial Analysis 榜首与 kernel fusion](#5-artificial-analysis-榜首与-kernel-fusion)
6. [TurboQuant 研究与准确率提醒](#6-turboquant-研究与准确率提醒)
7. [VeRL-Omni 与 Elastic Expert Parallelism](#7-verl-omni-与-elastic-expert-parallelism)
8. [vLLM v0.21 发布要点](#8-vllm-v021-发布要点)
9. [专题交接：Intel CPU 议程](#9-专题交接intel-cpu-议程)
10. [在线 GenAI 用例矩阵与 Xeon 定位](#10-在线-genai-用例矩阵与-xeon-定位)
11. [Xeon AI Performance Advisor（XPA）演示](#11-xeon-ai-performance-advisorxpa演示)
12. [AI Software Catalog 与示例方案](#12-ai-software-catalog-与示例方案)
13. [已验证模型与 CPU 功能支持](#13-已验证模型与-cpu-功能支持)
14. [NUMA、Core Pinning 与 Kubernetes](#14-numa-core-pinning-与-kubernetes)
15. [扩缩策略与 Embedding / Reranking](#15-扩缩策略与-embedding--reranking)
16. [主线 Takeaways 与上手入口](#16-主线-takeaways-与上手入口)
17. [Q&A 全记录](#17-qa-全记录)
18. [工程经验](#18-工程经验)
19. [数字核对与口播勘误](#19-数字核对与口播勘误)
20. [本场关键链接速查](#20-本场关键链接速查)

---

## 1. 开场：第 50 场与议程

![Office Hours 50 标题页](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎来到第 **50** 场 Office Hours——他说自己「等这一刻很久了」，**50** 是个好看的整数；从开播到现在大约一年半，后面还有很多场。同场还有：

- **Michael Goin**：Red Hat AI **Sr. Principal Engineer**，**vLLM Core Maintainer**
- **Krzysztof Wiśniewski**：Intel **AI Software Engineer**，身在波兰，对本场时区已经很晚；今天讲 **在 Intel CPU 上用 vLLM 跑 GenAI**

Saša 强调：在 CPU 上跑 GenAI / AI 是「老问题」了，很多听众都很期待这场。会给 Krzysztof 正式自我介绍的时间。

惯例说明：

- 双周 **周四** 举行（偶有跳过也会补场）
- **全程录像**，投影片链在 YouTube 描述里
- 也会在 **X Live** 与 **YouTube Live** 同步

投影片标题页三位主讲人职务与上表一致（以屏幕为准）。

---

## 2. 后续 Office Hours 与 Meetup 预告

![近两周更新与后续场次](slides/02_whats_new_upcoming.webp)

投影片左侧「vLLM Project Update」清单（本场 Michael 会逐项展开）：

- NVIDIA **Nemotron 3 Nano Omni** Using vLLM
- Serving Agentic Workloads at Scale with **vLLM × Mooncake**
- **vLLM Tops the Artificial Analysis Leaderboard**
- A First Comprehensive Study of **TurboQuant**
- **VeRL-Omni**
- **Elastic Expert Parallelism** in vLLM
- **vLLM v0.21** Release

右侧日历：

| 日期 | 场次 |
| --- | --- |
| **Today（May 28）** | vLLM on Intel CPUs：Benchmarks and how to get started |
| **June 11** | **Speculators** update |
| **June 25** | **vLLM Semantic Router** |

Saša 补充：两周后 **Deepika** 等 Red Hat 同学讲 Speculators（新库内容、新技巧、新投机解码模型）；**June 25** 由 Red Hat **首席 AI 架构师 Christopher Newland** 讲 **Semantic Router**——他刚在 Boston meetup 讲过银行场景：把敏感信息留在本地模型，非敏感任务再走更大的基础 / 闭源模型。报名与往期录像按钮在投影片底部。

![Upcoming Meetups](slides/03_upcoming_meetups.webp)

Meetup 预告（Saša）：

| 时间 | 城市 | 要点 |
| --- | --- | --- |
| **June 10** | **London** | 讲 **vLLM** 与 **llm-d（LMD）**；赞助方含 Red Hat、本地 **Stelia AI**、**NVIDIA** |
| **June 17** | **Istanbul** | Michael 从伦敦续程；预计约 **300** 人；土耳其已有约 **14** 家 Red Hat 客户在部署 vLLM，会偏部署故事 |

注册链接在投影片「Register here」；也可找 Saša 要直链。

Michael 接过来说：自己也没意识到已经是第 **50** 场；今天会过一批博客——TurboQuant / KV cache 量化结果、omni 模态 RL、**Elastic EP** 终于可讲，以及 **v0.21**。

---

## 3. vLLM 生态速览

![vLLM 生态总览](slides/04_vllm_ecosystem.webp)

Michael 快速扫一遍「什么是 vLLM」：高吞吐、内存高效的开源 LLM **推理服务**引擎，是当前最流行的生产级 serving 引擎之一。投影片量级（以屏幕为准）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **81K+** |
| PRs / 月 | **2000+**（口播：大约能合入一半） |
| Slack | **13K+** members · `slack.vllm.ai` |
| 贡献者 | **>2600**，来自 **>50** 家大公司等 |

安装与启动示例（投影片）：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

能力标签：

- **Broad Model Support**：>100 arches（Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere …）
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context；Disagg Prefill/Decode、Disagg Encoder
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、**CPU**，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等
- **Ecosystem**：LLM Compressor、**vLLM Semantic Router**、以及口播提到的 **vLLM Omni / Speculators / GuideLLM** 等；托管于 **PyTorch Foundation**

Michael 点题：今天 Intel 会讲他们在 vLLM 上的 **CPU 优化**；vLLM 本质是定义「跑最新 SOTA 模型」的抽象算子层，再给各硬件后端插拔高性能实现。大规模 disagg 部署可叠 **llm-d** 或 **Dynamo** 一类分布式推理库。

---

## 4. 近两周博客：Nemotron Omni 与 Mooncake

![Nemotron 3 Nano Omni 博客页](slides/05_nemotron_omni.webp)

博客：`vllm.ai/blog/2026-04-28-nemotron-omni`  
**Multimodal Agentic AI with NVIDIA Nemotron 3 Nano Omni Using vLLM**

要点（口播 + 投影片）：

- 相对此前 Nemotron 3：输入从图像扩展到 **视频 + 音频**
- 模型侧有不少高效实现细节（口播特别提到 **efficient video sampling**）
- 与 **Qwen 等 Omni** 在 Blackhole GPU 上的效率对比有数字；企业向许可较友好
- 有兴趣看架构与效率的同学建议读原文

![Mooncake Store 博客页](slides/06_mooncake_store.webp)

博客：`vllm.ai/blog/2026-05-06-mooncake-store`  
**Serving Agentic Workloads at Scale with vLLM × Mooncake**

要点：

- 用 **Mooncake Store** 做分布式 **KV cache pool**，在 **prefill / decode** 实例之间共享 KV
- 提高 **prefix cache hit rate** → **TTFT** 与吞吐改善（decode 时间占比更高、少浪费算力）
- 博客有 GIF / 架构图；Michael 很看重其中对「为什么 KV 管理与 prefix hit 这么重要」的拆解——尤其 **agentic** 负载下共享前缀极多

---

## 5. Artificial Analysis 榜首与 kernel fusion

![Artificial Analysis 榜首与融合内核](slides/07_artificial_analysis.webp)

博客：`vllm.ai/blog/2026-05-11-vllm-tops-artificial-analysis`

**场景**：与 **DigitalOcean** 合作，在公开 **Artificial Analysis** 排行榜上，用 vLLM 服务的 DigitalOcean 条目在多个模型的 **Output Speed（tok/s）** 上排第一（投影片三张图，输入约 **10k tokens** 工作负载；数字以屏幕为准）：

| 模型族 | DigitalOcean（vLLM）约 tok/s | 备注 |
| --- | --- | --- |
| **DeepSeek V3.2** | **~230** | 领先 Google / Fireworks / SambaNova 等 |
| **MiniMax-M2.5** | **~409** | 领先 Clarke / Eigen AI 等 |
| **Qwen3.5 397B-A17B** | **~311** | 同样领先一众提供商 |

右侧技术插页：**DeepSeek V3.2 attention path: kernel fusion at batch size 1**

- **Before**：每层约 **~33** 次 kernel launch（Q RMSNorm、KV RoPE、MLA KV write、Indexer RoPE …）
- **After**：融合成约 **~10** 次 launch  
  - 例：`fused_norm_rope_kernel` 把约 **9** 个 op 打成一次（TP=8、B200 上口播/标注约 **4.2 μs/layer** 量级，以屏幕为准）  
  - `fused_q_kernel` 等
- 结果徽章：**batch size 1 约 1.28×** 加速

Michael 的解读：低 batch / 低并发时，**kernel launch 开销**会被放大；融合后更能打出「交互式」延迟。这也呼应后文 Yang 关于 low-latency 的提问。

---

## 6. TurboQuant 研究与准确率提醒

![TurboQuant 综合研究页](slides/08_turboquant.webp)

博客：`vllm.ai/blog/2026-05-11-turboquant`  
**A Comprehensive Study of TurboQuant: Accuracy and Performance**

Michael 的核心立场：

- vLLM 里已有相关实现一段时间，支持不同压缩档
- 社区对 TurboQuant 有不少「过誉 / 信息噪音」；他们把它和长期支持的 **FP8 KV cache / attention 量化**对照
- **性能**：TurboQuant **通常不会提升 token 速度**——压缩/解压有额外成本，吞吐往往略慢；它的卖点是在 **显存紧张** 时塞进更多 KV
- **数据中心大卡生产**：多数情况 **FP8 KV** 是更务实的中间档
- **准确率**：必须用行业标准推理评测（口播举例 **GPQA Diamond**、**MATH-500**）。把 TurboQuant 压到 **3-bit / 4-bit** 一类激进档时，准确率可能明显掉——不能轻信「lossless」话术
- 结论：KV cache 量化要像 **权重量化** 一样，用更硬的 benchmark 说话

---

## 7. VeRL-Omni 与 Elastic Expert Parallelism

![VeRL-Omni 博客页](slides/09_verl_omni.webp)

博客：`vllm.ai/blog/2026-05-14-verl-omni`  
**VeRL-Omni: RL Training for Diffusion and Omni-Modality Models**

- **vLLM Omni**：偏 **多模态输出**（也覆盖输入；原生 vLLM 已支持多模态输入）
- 与流行 RL 库 **VeRL** 打通，做 omni / 多模态输出模型的 RL 栈与示例
- 建议直接跟博客里的例子上手

![Elastic Expert Parallelism 页](slides/10_elastic_ep.webp)

博客：`vllm.ai/blog/2026-05-14-elastic-expert-parallelism`

投影片 **TL;DR for operators**（以屏幕为准）：

- **Elastic EP** 允许在运行时改变 **DP size**，对 MoE 部署 **上下扩**，**不必重启** server
- 触发：`POST /scale_elastic_ep`；vLLM 重配 live topology、按需重分布 experts
- 这条 runtime 重配路径是 **容错 serving** 的核心积木
- **NIXL EP** 可显著减少 scale 事件中的 reinitialization，并提供 EP 侧故障检测 / 上报 / 恢复能力

Michael 口播补充：宽专家并行（wide EP）部署大 MoE（如 DeepSeek）时，需要跨多节点灵活性；弹性能力直接服务 **fault-tolerant** 目标。

---

## 8. vLLM v0.21 发布要点

![v0.21 发布亮点双栏](slides/11_v021_release.webp)

横幅（以屏幕为准）：**367 commits · 202 contributors · 其中 49 位新贡献者**。

### Models, Spec Decode & Quantization（左栏摘要）

- ⚠ **Breaking**：`transformers` **v4 弃用**，请迁到 **v5**（#40389）
- **新模型**：MiMo-V2.5、Moondream3、Cohere MoE + Eagle、Qianfan-OCR、Laguna XS.2 等
- **DeepSeek V4**：AMD/ROCm、pipeline parallelism、max reasoning effort
- **投机解码**：尊重 **thinking budget**；reasoning 模型上的正确 spec decode；EAGLE for Mistral、Gemma4 MTP、MiMo-V2.5 MTP 等
- **Model Runner V2**：Qwen3.5 / Mamba hybrid、`logprob_token_ids`（默认仍只覆盖少数模型，后续会扩大）
- **量化**：**NVFP4 KV cache**、ModelOpt NVFP4 W4A16；MXFP4 MoE backends；TurboQuant hybrid/uniform
- Gemma3/4、LoRA 初始 **EP** 支持、Qwen2.5-VL 的 ViT CUDA graph 等

口播补充：NVFP4 KV 走 FlashInfer attention，准确率/性能权衡还在打磨；长期期望硬件加速路径优于 TurboQuant 一类方案。CPU 侧也有 **FP8 attn/MoE** 相关工作（见右栏）。

### Serving, API, Hardware & Build（右栏摘要）

- ⚠ **Breaking**：构建需要 **C++20**（#40380）
- **KV offload + Hybrid Memory Allocator**：完整 HMA + sliding-window groups；**MooncakeStore** distributed KV connector
- **Tool calling**：**XGrammar 0.2.0** 严格工具调用 + reasoning；Cohere & LFM2/2.5 parsers  
  - Michael：Moonshot / Kimi 的 vendor verifier 一类基准说明——生成 tool call 时要 **约束合法 token**，才能贴近参考准确率
- **API**：Responses streaming tool calls（required + named choice）；RLHF `/start_weight_update` + `/finish_weight_update`
- **Perf**：FlashInfer top-k/top-p sampler **默认打开**；去掉部分 pooling/attention 的 GPU↔CPU sync；RayExecutorV2 默认等
- **Hardware**：Blackwell `TOKENSPEED_MLA`（DSR1 / Kimi-K2.5）；ROCm 7.2.2 + DBO；**CPU FP8 attn/MoE**；XPU LoRA
- **Ops**：Docker 镜像约小 **2.5 GB**；CUDA wheels 上 **manylinux_2_28**（对齐较新 PyTorch 生态）
- **Disaggregated serving**：双向 P↔D KV；NIXL transfer 重设计，connector 升到 **1.x**

Michael：这是一长串，细节欢迎 Q&A 再挖；接下来交给 Krzysztof。

---

## 9. 专题交接：Intel CPU 议程

![Special Topic 主持页](slides/12_special_topic_intel.webp)

![Intel 专题议程](slides/13_intel_agenda.webp)

**Krzysztof Wiśniewski** 自我介绍：Intel 软件工程师；此前为 vLLM 做过 **Intel Gaudi** 相关支持，现在更多对接客户落地。今天目标：讲清楚 **如何在 Intel CPU 上用好 vLLM**。

议程五段：

1. **Supported Use Cases**
2. **CPU Resource Management（Core Pinning）**
3. **Kubernetes Deployment Considerations**
4. **Scaling Strategies**
5. **Q&A**

他特别提醒：Docker 里跑和 **Kubernetes 生产**完全不是一回事——后面会专门讲。

---

## 10. 在线 GenAI 用例矩阵与 Xeon 定位

![在线用例 CPU vs GPU 矩阵](slides/14_use_cases_matrix.webp)

投影片标题：**Use cases for GenAI (for online use cases)**。横轴 **Input Tokens**，纵轴 **Output Tokens**；大约在输入 **~2K** 处置竖虚线，左侧偏 **CPU Zone**，右侧标 **GPU Zone**（规则的 thumb，随模型/硬件变化）。

四象限（CPU Zone 内，以屏幕为准）：

| 象限 | 特征 | 示例 |
| --- | --- | --- |
| **Quick Q&A** | 短输入 / 短输出 | Sensitive Data Tagging、Sentence Translation、Small Q&A、Customer Support、Query reformulation |
| **Long Document** | 较长输入 / 较短输出 | Knowledge Base Search、Document summarization、HR Talent screening、IT ticket triage、Data extraction |
| **Content Generation** | 短输入 / 长输出 | Code snippet、Error explanation、Tech docs、Email drafting、Recommendation |
| **Content Enhancement** | 较长输入 / 较长输出 | Code generation、Document translation、Project planning、Q&A with chat history、Marketing content |

口播：他们在「在线」场景里把支持说到大约 **4K 总上下文** 量级（后面 Q&A 细化为约 **2K prefill + 2K decode** 的经验法则）；长文档摘要等场景实测可以更长，但要以 SLA 为准。

![CPU Positioning for LLM Inference](slides/15_cpu_positioning.webp)

**Where Xeon Hunts（适合）**

- **SLM** → 首选第一落点
- **MoE / 小 active-parameter** 模型 → 强契合
- **长上下文（可批处理）** → 强契合（**DRAM 容量**相对 GPU 更易做大；口播提到内存涨价背景下 Xeon 内存更「便宜好塞」）
- **中等并发** 企业服务 → 强契合
- **Reasoning** 模型 → 在延迟可协商时适合
- **成本敏感** 的企业规模部署（本来上 GPU 也要配 CPU，纯 CPU 路径往往更省）

**Do Not Position Xeon For（不主推）**

- 高 QPS 消费级聊天
- 极紧的 **TTFT / 尾延迟 SLA**
- 单机/单节点要撑 **成千上万** 同时用户的超高吞吐
- 大稠密前沿模型且 KPI 就是「绝对速度」

短结论：优先 **MoE、小模型**，以及延迟弹性的企业负载。

---

## 11. Xeon AI Performance Advisor（XPA）演示

![Xeon AI Performance Advisor 投影片](slides/16_xeon_ai_performance_advisor.webp)

工具定位（投影片）：交互式 Web，帮你给 **Xeon** 上的 AI 负载选配置；也并进 **XPA**。目标把「决策周期从数周压到数分钟」，并给出**客户可复现**的验证脚本。

Highlights：

- 自信选择 / 复现最优 Xeon 配置，加速 Xeon 进 AI 基础设施
- Guided mode：模型、SKU、**TCO**
- 入口：https://xeonprocessoradvisor.intel.com/

### Live demo（屏幕为准）

![XPA 推荐结果演示](slides/16b_xpa_demo_recommendations.webp)

Krzysztof 打开 **AI Performance Advisor**，示例路径（口播叙述 + 屏幕控件）：

1. 选用例（如 **Chat/Q&A** / Quick Q&A 象限）
2. 填并发：可从「总用户数 + peak buffer」推并发；例：口播「大约 **300** 用户」→ 工具可能给出约 **45** 并发，演示中直接设 **50**
3. 选最小模型规模（CSP 路径口播称目前多是 **8B** 档）与精度（Xeon：**BF16 / 8-bit / 4-bit**）
4. 设 SLA：演示中 **TTFT 3000 ms**、**TPOT 100 ms**；input/output tokens 各 **128**

屏幕上「Optimal Model Recommendations」三张卡（**以该帧为准**，口播实例名可能听错）：

| 优化目标 | 示例实例（屏幕） | 并发/实例等（屏幕可见信息） |
| --- | --- | --- |
| **Optimized for TCO** | **r6i.8xlarge** | 例：`RedHatAI/...Llama-3.1-8B...` INT8；约 **32** concurrent/instance；Fleet TCO 约 **$120,547/年** |
| **Balanced** | **r6i.4xlarge** 等 | 约 **24** concurrent/instance 量级 |
| **Optimized for Latency** | **r6i.32xlarge** | 约 **12** concurrent/instance 量级 |

下方有全量实测对比表（吞吐、延迟、资源数、TCO）。口播曾提到 **r8i** 与约 **$40k/年**——**与本帧不一致，以屏幕为准**。

![XPA 复现命令弹窗](slides/16c_xpa_reproduce_commands.webp)

点开某条结果可看：

- 实测 **TTFT / TPOT / throughput**（例：TTFT **~713 ms**、TPOT **~44 ms**、吞吐 **~2154 tok/s**；测试标注 vLLM **v0.5.1**——以弹窗为准）
- **可复制的 server 命令**（`VLLM_CPU_KVCACHE_SPACE` 等环境变量、`cpu` backend、`bf16`、`tensor-parallel-size 1` 等）
- **benchmark_serving.py** 复现命令（concurrency、token 长度等）

另有「优化参数」页与原始 benchmark 数据表——Krzysztof：**原始表不是推荐本身**，只是透明数据。

---

## 12. AI Software Catalog 与示例方案

![AI Software Catalog 投影片](slides/17_ai_software_catalog.webp)

定位：Xeon AI 方案的**统一入口**，对标逐步做成类似 **NGC / NIM** 体验。

右侧四条价值（以屏幕为准）：

1. **Central Hub**：精选已为 Xeon 优化的方案 / 模型 / 微服务  
2. **Faster path to production**：预构建、企业向验证方案（chat、summarization、vision …）  
3. **Foundation for NGC/NIM-like catalog**：容器 + 模型 + 方案一起长大  
4. **Ecosystem**：列合作伙伴方案，并上架主要 marketplace  

左侧示意：Solutions（Chat Q&A / Document Summarization / Audio Q&A）、Models（Llama 3.1 8B、Llama 3.2 3B、Granite 3.2 2B …）、以及底部 AI Performance Advisor 导流。

### Catalog live demo

![Catalog Models 列表演示](slides/17b_catalog_models_demo.webp)

打开 Software Catalog → **Models**：可按 Provider / Family / Hardware（**Xeon Gen 4–6**）过滤；卡片含任务标签（chat、vision、asr …）。

进入某个模型（口播以 **Gemma 4** 为例）通常有：

- Overview（类似 HF 模型卡）
- 测过的 **vLLM 版本** 与镜像
- **Deployment**：直接可跑的命令 + 样例请求
- **Docker Compose** 一键起服

![Docker Compose 三步演示](slides/17c_catalog_docker_compose_demo.webp)

屏幕上的三步示例（以该帧为准）：

```bash
# 1. Start the server
docker compose up -d vllm

# 2. Run a sample query
docker compose run --rm curl

# 3. Run the benchmark
docker compose run --rm bench
```

### Example Solutions

![Example Solutions 卡片墙](slides/18_example_solutions.webp)

投影片展示多张方案卡（Open source / Proprietary 混排），例如：

- **Chat Q&A**（OPEA 企业 RAG；Gaudi + Xeon）
- **Document Summarization**、**Audio Q&A**
- **NetApp AIPod Mini**、**Nutanix Enterprise AI with Intel**
- scikit-learn 加速扩展、Inference as a Service
- 若干 Proprietary：Dialog XR Chatbot / Case Intelligence、AI4CMR 等
- **MLPerf** 相关复现镜像

口播重点演示 **Chat Q&A**：纯 CPU、无加速卡的企业 RAG；向导覆盖「已有集群 / 新建集群」、逐步部署，并给出该集群上可预期的性能与硬件说明——**全程可复现**。

---

## 13. 已验证模型与 CPU 功能支持

![Catalog 内已验证模型卡片](slides/19_validated_models_catalog.webp)

Catalog 里已上架的一截（以屏幕为准）：Llama 3.1 8B / 3.2 3B、Granite 3.2 2B、Qwen3 1.7B/4B/8B、Qwen2.5-VL-7B、Qwen3 Coder MoE、Whisper Large v3、Gemma 4 E2B/E4B/26B-A4B 等，标签多为 **Xeon (Gen 4–6)**。

![Validated Models 总表](slides/20_validated_models_table.webp)

投影片总表分两列（**以屏幕为准**；口播称还有「已验证但尚未进 Catalog」的条目）：

**Dense（BF16/FP16 | INT8 | INT4 打勾示意）**  
Llama 3.x（1B/3B/8B/70B）、Qwen3 Dense（1.7B/4B/8B/14B）、Qwen2.5-VL-7B、QwQ-32B、Gemma 3/4/7B、Phi-4、Granite 3.2 2B、GLM-4 9B、**Whisper Large v3**、gpt-oss-20B、DeepSeek-OCR、DeepSeek-R1-Distill-Llama-70B、Mistral-7B、TinyLlama …

**MoE（表上示意 BF16/FP16）**  
Llama 4 Scout 17B-16E、Llama 4 Maverick 17B-128E、Qwen3-30B-A3B、Qwen3-235B-A22B、Qwen3-VL-30B-A3B、gemma-4-26B-A4B-it …

口播：稠密模型可走 **BF16 / INT8 / INT4**，也可用 **AWQ** 等；MoE 同样在推进。

![Supported features](slides/21_supported_features.webp)

CPU 路径已支持的能力勾选：

- **Structured output**
- **Tool calling**
- **torch.compile** 优化
- **Quantization**
- **Speculative decoding**

---

## 14. NUMA、Core Pinning 与 Kubernetes

![Core Pinning 概念页](slides/22_core_pinning.webp)

Krzysztof 先讲 **NUMA（Non-Uniform Memory Access）**：

- 同一台机器上，不同 CPU/内存区域的访问带宽与延迟不同
- 双路服务器常见 **每 socket 一个 NUMA node**
- 新平台（如 **Granite Rapids**）若开 **Sub-NUMA Clustering（SNC）**，**一颗物理 CPU** 也可能划成 **2–3** 个 NUMA node（chiplet）

类比 GPU：权重在一张卡、另一张卡跨节点去摸，延迟会炸——CPU 上也一样。所以必须明确告诉 **vLLM / 容器**：「你只能碰这些核 / 这块近端内存」。

**vLLM 默认行为（投影片）**：默认 **一个 NUMA node → 一个 rank**。  
`tensor_parallel_size=2` 就会吃掉 **两个** NUMA node。Docker 上你通常看得到整机核，也可用 **`--cpuset-cpus`** 收窄。

![Kubernetes 上 Core Pinning 问题](slides/23_core_pinning_k8s.webp)

**Kubernetes 陷阱**：`requests/limits` 管的是 **CPU 时间份额**，不是「给你 16 颗物理核独占」。

案例（投影片）：

- 配了 **16 vCPU**
- 进程却看到整颗 NUMA（例：**64** 线程）并按 64 去建线程
- 实际每线程大约只有 **1/4** 的 CPU 时间 → **延迟与吞吐双杀**

![Kubernetes 解决方案三路径](slides/24_k8s_solutions.webp)

三条路（以屏幕为准）：

1. **进阶用户**：`nri-resource-policy-balloons`（`containers/nri-plugins`）  
   - 按容器名声明要多少核；可要求 **exclusive cores**；可控制是否把 **hyperthread** 配对分给同进程  
   - Chat Q&A 示例方案里用的就是这类能力；把平台「吃满」且不互相踩
2. **Intel® AI for Enterprise Inference**（`opea-project/Enterprise-Inference`）  
   - **自动 core pinning**；企业级：鉴权、一键部署 vLLM 等
3. **原生 Kubernetes**：`CPU Manager` **static** policy + **Topology Manager**  
   - 也能接近「整核分配」  
   - **代价**：灵活性下降；开了超线程时往往必须把一对 HT 都绑给同一进程，这两个逻辑 CPU 上不好再塞别的东西 → 可能 **低利用率**

---

## 15. 扩缩策略与 Embedding / Reranking

![Scaling 三步](slides/25_scaling.webp)

推荐步骤：

1. **Baseline**：通常 **1 NUMA node = 1 rank**（可再调，但这是最好的起点）
2. **先把单实例延迟调到可接受**，再谈横向扩展
3. **Scaling Strategy**  
   - 延迟已经够 → **加 replica**（或 data parallel）提高并发  
   - 延迟不够 → **加 rank + tensor parallelism** 把单请求做快

![Embedding and Reranking](slides/26_embedding_reranking.webp)

- Embedding / Reranking **CPU 上同样支持**
- 比「整模生成」轻得多：建议起点 **每 replica 约 4 颗物理核**
- 不要一上来就塞满整个 NUMA——Chat Q&A 实践里整节点跑 embedding **并不最优**

---

## 16. 主线 Takeaways 与上手入口

![Main Takeaways](slides/27_main_takeaways.webp)

四条：

1. **Performance**：CPU 能扛 AI 负载（选对场景）  
2. **Platform Proof**：推理资源紧时，**Xeon** 是被验证过的平台  
3. **Accessibility**：各大 **CSP** 都能买到  
4. **Innovation**：从 **第 4 代 Xeon** 起的 **Intel AMX** 显著加速推理  

![Start inference on Xeon today](slides/28_start_inference_catalog.webp)

行动号召：把 **Software Catalog** 当单一事实来源（咨询与技术支持入口），并持续跟 Catalog 更新；页上有扫码入口。

Krzysztof：自己在 Slack 也在，欢迎会后追问。

---

## 17. Q&A 全记录

![Q and A 页视频帧](slides/29_qa_slide_video.webp)

（直播 Q&A 页；PDF 导出末页是 Thank you，**不用收尾页冒充问答**。）

### Q1：Intel CPU 目标序列长度？Prefill 约 4K 还是 prefill+decode 合计？

**Krzysztof**：投影片上的 **4K** 是**在线**场景的推荐经验，未来还会改进。经验法则大约是 **~2K prefill + ~2K decode**。也有更长仍可用的例子（如文本摘要），但那是个案——先当 rule of thumb。

### Q2：验证模型列表里，下一步优先哪些架构？

**Krzysztof**：眼下**没有**可对外公布的详细 roadmap。

### Q3：有没有 TP / 多机 CPU 推理的具体部署例子？

**Krzysztof**：回到 **XPA**。On-prem 大节点上，**Content Generation** 等场景在高并发（例：50 users）时会出现 **多 tensor-parallel ranks** 的推荐——通常 **每 NUMA node 一个 rank**。  
**多机**：更推荐 **多实例横向扩展（replica / horizontal scaling）**，而不是先上复杂多机 TP。

Michael：这个 Performance Advisor「挺酷」。

### Q4（Yang）：vLLM 一直强调高带宽与内存效率，低延迟方向有什么想法？另外请贴 Performance Advisor 链接

**Krzysztof**：链接在投影片里，并会发到聊天。

**Michael**：低延迟、**小 batch** 场景投入明显增多——尤其是 **长上下文** 时很难再堆极高 batch。聚合部署上更关注例如 **16 / 32** 活跃并发。GPU 上甚至会出现「某些算子别用 Tensor Core、改走向量单元」、以及更多 **kernel fusion** 的需求。推荐回看本场 **Artificial Analysis × DigitalOcean** 博客，里面有小 batch 优化的深挖。

### Q5：真的有人要在 CPU 上跑 LLM 吗？

**Michael**：客户侧需求真实存在——机房里 CPU 本来就多；**SLM**、本地 / 近端部署、或 GPU 排不上的位置，都可能用 CPU；某些交互场景延迟甚至可以更好。

**Krzysztof**：很多企业「名义用户很多、同时在线很少」。Chatbot 全公司账号 ≠ 同时打满 vLLM 并发。所以 XPA 才有「填 300 用户 → 算出真正需要的 concurrency（例如 50）」这种换算。

### Q6（Venkata）：Xeon AMX 是否支持 FP8？

**Michael**：印象里已经支持一段时间，但代际很多，细节要核对。

**Krzysztof**：模型路径上有 **FP8** 支持；自己**不完全确定**所有 AMX 代际细节。能确定的是 **INT8** 长期很成熟。就他见过的结果：**BF16 → W8A8** 往往带来更明显的加速，实务上 **INT8 量化** 常是性能甜点。

### Q7：MoE（少 active 参数）在更高并发下的数据？

**Krzysztof**：建议先看 XPA / AI Performance Advisor 的 CSP 数据里是否已有 MoE；自己需再确认。没有的话会后续补；也可会后帮查。

### 收束

Michael 感谢特邀嘉宾与听众。Saša：两周后 **Speculators**；再两周后是议程上的 **Semantic Router**（口播 ASR 误成 “Samantha Crowder”，**以投影片 June 25 Semantic Router / Christopher Newland 为准**）。欢迎来 **London / Istanbul** meetup。继续泡 **`slack.vllm.ai`**，并加入 office-hours 频道。祝福 Krzysztof 第二天休假愉快。

![Get involved with the vLLM Community](slides/30_get_involved.webp)

社区页四块：贡献功能 / 评 PR / 参与 RFC 与 good first issue；给 Office Hours 反馈；加入 Developer Slack；加入 Red Hat 的 vLLM 招聘使命。

---

## 18. 工程经验

1. **先定场景再选 CPU**：Xeon 吃 **SLM / 低 active MoE / 中等并发企业负载 / 可协商延迟的 reasoning**；别拿它硬刚高 QPS 消费聊天或极紧 TTFT。  
2. **在线上下文先按 ~2K+2K 经验法则规划**，4K 是在线推荐上限量级；更长要单独验证。  
3. **用 XPA 把「用户数」换成 concurrency 与 TCO**，并直接拿走可复现的 `vllm` / benchmark 命令。  
4. **Catalog ≈ NGC/NIM 方向的 Xeon 入口**：模型卡 + Compose + 企业方案（Chat Q&A 等）比从零拼命令快。  
5. **CPU 上 NUMA = GPU 上的亲和性**：默认 **1 NUMA ↔ 1 rank**；TP=N 就准备 N 个 node。  
6. **K8s 的 milliCPU ≠ 绑核**：不处理就会「以为有 16 核、实际按 64 线程抢 1/4 时间」。  
7. **生产绑核三条路**：NRI balloons（灵活、可控 HT）、Enterprise-Inference（自动）、CPU Manager static + Topology Manager（原生但僵）。  
8. **扩缩顺序**：先单 rank 延迟 → 不够就 **TP 加 rank**；够了就 **replica** 加并发。多机优先水平扩实例。  
9. **Embedding/Rerank 从 ~4 物理核/副本起**，别浪费整颗 NUMA。  
10. **精度甜点常在 INT8 / W8A8**；FP8 路径存在但代际细节要核硬件。  
11. **KV 量化别只看压缩比**：TurboQuant 等要用 GPQA/MATH 一类硬指标；生产大卡上 FP8 KV 往往更均衡。  
12. **小 batch 延迟靠融合与内核选择**：Artificial Analysis 博客里的 attention fusion（~33→~10 launches，~1.28× @bs=1）是同一哲学。

---

## 19. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方描述 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 主持人 | **Saša Zelenović** | Sasha Zalelenovich |
| 维护者 | **Michael Goin** | Michael Going / Goen |
| Intel 讲者 | **Krzysztof Wiśniewski** | Kristof / Ciesinski |
| 引擎名 | **vLLM** | VLM / VILON / VL |
| 发行版 | **v0.21**；**367** commits / **202** contributors / **49** new | 与投影片一致 |
| Stars 等 | **81K+** stars；**2000+** PRs/月；Slack **13K+** | 口播「80k」、合入约一半 |
| 榜首 tok/s | DeepSeek V3.2 **~230**；MiniMax-M2.5 **~409**；Qwen3.5 **~311** | 以屏幕柱状图为准 |
| Fusion | ~**33→~10** launches；约 **1.28×** @bs=1 | 以屏幕徽章为准 |
| 评测名 | **GPQA Diamond**；**MATH-500** | GB QA diamond / math 500 |
| 下期 | **June 11 Speculators**；**June 25 Semantic Router**（Christopher Newland） | 收束 ASR「Samantha Crowder」→ **Semantic Router** |
| Meetup | London **June 10**；Istanbul **June 17**；约 **300** 人；土约 **14** 客户 | 与口播一致 |
| 在线上下文 | 经验法则约 **2K+2K**；在线推荐约 **4K** | 「4K」勿理解成任意长上下文无代价 |
| XPA 实例 / TCO | 演示帧见 **r6i.*** 与约 **$120k/年** 等 | 口播 **r8i**、**~$40k**、TPOT「100 seconds」→ 应为 **100 ms SLA**；**以屏幕为准** |
| 复现弹窗 | 例 TTFT **~713 ms**、TPOT **~44 ms**、**~2154 tok/s**；模型名含 **w8a8** | 以弹窗为准 |
| Catalog 命令 | `docker compose up -d vllm` 等三步 | 以屏幕为准 |
| K8s 案例 | **16 vCPU** vs 可见 **64** 线程 → 约 **1/4** 时间 | 与投影片一致 |
| Embedding | **~4 物理核 / replica** | 「new man node」→ NUMA node |
| 量化 | **INT8 / W8A8** 常为甜点；AMX **FP8** 细节待核 | 「Zeno」→ Xeon |
| 插件 | **nri-resource-policy-balloons**；**Enterprise-Inference** | analyze resource C policy balance 等 ASR 乱码 |
| 硬件特性 | **AMX**（第 4 代 Xeon 起）；**SNC** / Granite Rapids | 以屏幕与 Intel 文档为准 |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / Catalog / XPA 弹窗为准**。

---

## 20. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=2zbjgVZcUrg |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1i785OasyWQR_OzXocQ8VHd8fnNUJ03vRjTkMQw2LrJE/ |
| 报名 | https://red.ht/office-hours |
| Xeon AI Performance Advisor | https://xeonprocessoradvisor.intel.com/ |
| Nemotron Omni 博客 | https://vllm.ai/blog/2026-04-28-nemotron-omni |
| Mooncake Store 博客 | https://vllm.ai/blog/2026-05-06-mooncake-store |
| Artificial Analysis 博客 | https://vllm.ai/blog/2026-05-11-vllm-tops-artificial-analysis |
| TurboQuant 博客 | https://vllm.ai/blog/2026-05-11-turboquant |
| VeRL-Omni 博客 | https://vllm.ai/blog/2026-05-14-verl-omni |
| Elastic EP 博客 | https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism |
| Enterprise Inference | https://github.com/opea-project/Enterprise-Inference |
| NRI plugins | https://github.com/containers/nri-plugins |
| Slack | https://slack.vllm.ai |

---

*笔记整理自 YouTube 自动字幕 + 官方 31 页投影片 + 视频全幅 demo / Q&A 帧；专名与数字已按屏幕核对。*
