# vLLM Office Hours #30｜Hybrid Memory Allocator Architecture（2025-08-14）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场、**Michael Goin** 的近两周社区更新（Beijing Meetup、**gpt-oss** Day-0、CUDA 调试博客、**CI** 稳定性），以及 **Chen Zhang** 专题：**Hybrid Memory Allocator**（异构注意力下的 KV 分配、layer groups、padding、prefix caching 命中检测与 eviction），连同现场问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #30] Hybrid Memory Allocator Architecture in vLLM** |
| 视频 | https://www.youtube.com/watch?v=0cUFUtNW_S8 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 31** 集） |
| 时长 | **约 57:14**（本地 `ffprobe` **3434.28 s**） |
| 场次 / 上传 | 视频描述章节指向 **Hybrid Memory Allocator**；频道上传约 **2025-08-15**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080**（30 fps） |
| 主持 | **Saša Zelenović**（口播自报 Red Hat developer marketing；字幕常写成 Sasha Zalanovich） |
| 社区更新 | **Michael Goin**（幻灯：**Principal Software Engineer, Red Hat** · **vLLM Committer**） |
| 专题主讲 | **Chen Zhang**（幻灯：**Postdoc, UC Berkeley** · **vLLM Committer**；口播 ASR 常写成 Chen Jiang / Chang / Sher） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1HZVcUdR1bBcUow_ugKYAcW3x38FnNfYbKRg611pJr-8/)（导出 PDF **29** 页 → 本笔记主 deck **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Bi-weekly vLLM project update |
| 18:44 | Hybrid Memory Allocator Architecture |

**字幕说明**：本笔记口播依据 **yt-dlp 拉取的 YouTube 英文自动字幕**（`en` VTT）。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Chen Zhang**→Chen Jiang/Chang、**Saša**→Sasha、**Goin**→Goen/Going、**gpt-oss**→GBT OSS、**sliding window**→side window、**KV cache**→Q cash/K cash、**Mamba**→mama/member、**Gemma**→Jama/GMA、**Llama 4**→gamma 4、**prefix caching**→preface cation 等）。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出 PDF 后统一到 **1920×1080** 的完整 16:9 帧。问答与专题交接等现场画面取自源视频 **1920×1080** 全幅帧（右侧保留讲者 / 参会者摄像头条或当时打开的聊天侧栏，未左右裁窄）。**未用**结尾「Thank you, and see you in two weeks」收尾页充当问答截图；问答期间共享画面主要停在 **Benchmarking** / **Next steps**。

---

## 目录

1. [开场、嘉宾与互动规则](#1-开场嘉宾与互动规则)
2. [Welcome 与 Meetup 预告](#2-welcome-与-meetup-预告)
3. [近两周更新总览](#3-近两周更新总览)
4. [What is vLLM](#4-what-is-vllm)
5. [Red Hat 对 vLLM 的贡献](#5-red-hat-对-vllm-的贡献)
6. [vLLM Beijing Meetup](#6-vllm-beijing-meetup)
7. [gpt-oss Day-0 支持](#7-gpt-oss-day-0-支持)
8. [CUDA Debugging Tips](#8-cuda-debugging-tips)
9. [CI 稳定性与加速](#9-ci-稳定性与加速)
10. [专题交接：Hybrid Memory Allocator](#10-专题交接hybrid-memory-allocator)
11. [动机：长上下文 → 异构模型](#11-动机长上下文--异构模型)
12. [KV 管理的两大难题](#12-kv-管理的两大难题)
13. [回顾 v0 BlockManager](#13-回顾-v0-blockmanager)
14. [设计决策：同物理块大小、不同层块数](#14-设计决策同物理块大小不同层块数)
15. [朴素按层分配与开销](#15-朴素按层分配与开销)
16. [Layer Groups](#16-layer-groups)
17. [Padding：打破 n:1 / 统一 hidden 的假设](#17-padding打破-n1--统一-hidden-的假设)
18. [Prefix Caching 的新挑战](#18-prefix-caching-的新挑战)
19. [检测 cache hit length](#19-检测-cache-hit-length)
20. [Cache Eviction](#20-cache-eviction)
21. [Benchmarking](#21-benchmarking)
22. [Next Steps](#22-next-steps)
23. [问答](#23-问答)
24. [工程经验](#24-工程经验)
25. [数字核对与口播勘误](#25-数字核对与口播勘误)
26. [本场关键链接速查](#26-本场关键链接速查)
27. [附录：本场时间线](#27-附录本场时间线)

---

## 1. 开场、嘉宾与互动规则

![标题页：Office Hours 30 与两位嘉宾](slides/01_title.webp)

**Saša** 开场：欢迎来到第 **30** 场 Office Hours。自我介绍为 Red Hat developer marketing；同场有 **Michael Goin**（vLLM committer）。特邀 **Chen Zhang**（UC Berkeley postdoc、vLLM committer），本场专题是她主导的 **Hybrid Memory Allocator Architecture**。

互动规则：

- 完全开放论坛：问题不必绑定专题，可用聊天或举手。
- 同步直播：**YouTube** 与 **X**；评论区也会盯。
- 会后录像很快上 YouTube；幻灯已在聊天分享，可公开转发。
- 跟进提问首选 **vLLM Developer Slack**（幻灯有链接），并加入 office hours 频道。

---

## 2. Welcome 与 Meetup 预告

![Welcome：互动规则与 Meetup](slides/02_welcome.webp)

幻灯 **Welcome!** 要点：

- Keep it interactive——说话、用聊天。
- 录像 + 直播；录像上 YouTube；后续问题去 Developer Slack。
- 帮忙转发 **YouTube / X** 直播帖。
- **Meetups**（屏上）：**Seoul (8/19)**、**Jakarta (8/21)**、**Shanghai (8/23)**、**Boston (9/18)**、**Toronto (9/25)**。

口播补充：

- **Seoul** 报名极快：**24 小时约 150 人**注册，基本满员；若在线听众想去，可私聊协调。
- Boston / Toronto 报名页稍后上线。
- 还在讨论 Paris、London、Austin 等；想办本地 Meetup 可在 Slack 找 Saša。
- 「地理点名」：听众报出 Jordan、Boston、Berkeley、Dallas、Rio、Houston、Switzerland、Canada、Chile、New Mexico、California、Virginia、Toronto 等地；Jordan 旗帜下次补上。

随后把麦交给 **Michael**。

---

## 3. 近两周更新总览

![What’s new in the past two weeks](slides/03_whats_new.webp)

**Michael**：自上场 Office Hours 以来**还没有**正式 vLLM release（稳定分支还在赶）；同时 **CI** 一度很不稳定——后面单独讲。

左侧 **vLLM Project Update**：

- **vLLM Beijing Meetup (Aug 7th)**
- **gpt-oss launch**
- **CUDA debugging tips**
- **CI Stability**
- **vLLM 0.10.1 is incoming**

右侧 **Upcoming**：

| 日期 | 场次 |
| --- | --- |
| **TODAY** | **Hybrid Memory Allocator Architecture in vLLM** |
| **Aug. 28** | Deep dive into **Mamba and Hybrid Model Support** in vLLM |
| **September 11, to be confirmed** | **Intelligent Inference Scheduling** with vLLM and **llm-d** |

口播强调：越来越多 SOTA 模型有 **非均匀注意力层**（不能再对所有层用同一套内存管理）——例如 **Llama 4**、**gpt-oss**、各类 **Mamba / SSM** hybrid。本场讲 allocator；下场讲 Mamba / Hybrid 模型支持；再往后讲分布式推理调度（vLLM + llm-d）。

---

## 4. What is vLLM

![About vLLM：GitHub / 安装 / 生态](slides/04_about_vllm_github.webp)

幻灯页：

- 定位：**The fastest growing de-facto standard in open source model serving**
- 仓库：https://github.com/vllm-project/vllm
- 安装示例：`$ uv pip install vllm --torch-backend=auto`
- 服务示例：`$ vllm serve deepseek-ai/DeepSeek-R1-0528 -tp 8`
- 指标卡：**Millions of Downloads**、**>1000 Contributors**、**>20 Sponsors**
- 模型族示意：Llama / Granite / Gemma / Qwen / DeepSeek / Mistral
- 后端示意：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / CPU

![About vLLM：功能覆盖](slides/05_about_vllm_features.webp)

口播要点（与屏互补）：

- 项目自 **2023 初**、PagedAttention 论文起；口播提到 **5 万+** GitHub stars、**1300+** unique contributors；在 **Linux Foundation / PyTorch Foundation** 下。
- 支持 **100+** 模型架构与多硬件后端。
- 不仅是文本 LLM：多模态、**Hybrid Attention**、embedding、reward（服务 RLHF rollout）等。
- 量化与内核：**CUTLASS / Triton / torch.compile**；系统优化：**Chunked Prefill、Prefix Caching、Multi-LoRA、Speculative Decoding、Disaggregated Prefill**；并行：**Tensor / Pipeline / Expert / Data Parallelism**。

屏上右侧「Full coverage」清单同样覆盖 Text / Multimodal / Hybrid Attention / Embeddings / Reward / Rerank，以及 INT8/FP8/INT4/FP4 KV Cache、Tool Calling、Structured Outputs 等。

---

## 5. Red Hat 对 vLLM 的贡献

![Red Hat’s vLLM contributions](slides/06_redhat_contributions.webp)

幻灯分五块（口播：Red Hat 是 top commercial contributor，并做企业发行）：

| 方向 | 屏上条目 |
| --- | --- |
| **Inference Kernels** | FP8/INT8 CUTLASS `scaled_mm`；W4A16 Marlin / Machete；2:4 W8A8 Sparse Linear；MoE Grouped GEMM |
| **torch.compile** | Torch Dynamo / Inductor；自定义 fusion（quantize ops、GEMM↔collective） |
| **Compression Integrations** | llm-compressor；compressed-tensors；W8A8 / GPTQ / AWQ / HQQ；量化模型仓库与评测 |
| **System Overhead** | v0.6.0：MQLLM、Async Output Processing；V1：AsyncLLM、EngineCore、Tensor/Expert/Data Parallelism |
| **Production Features** | Prometheus、Grafana、结构化输出 / tool calling / 新模型等开源集成 |

---

## 6. vLLM Beijing Meetup

![vLLM Beijing Meetup (Aug 7th)](slides/07_beijing_meetup.webp)

- 博客：https://pytorch.org/blog/vllm-beijing-meetup-advancing-large-scale-llm-deployment
- 屏上：**A total of 260 developers, engineers, and industry experts!**

**Talks from the Meetup**（屏上 1–7）：

1. Overview of vLLM and Latest Developments
2. vLLM’s PD Disaggregation: Practice and Exploration in Tencent’s Inference Framework
3. vLLM Ascend: Ascend’s Practice in Large-Scale Distributed Inference and Reinforcement Learning
4. A 10x Performance Leap: Key Optimization Paths for DeepSeek Inference
5. AIBrix v0.4.0 Preview: A More Efficient and Cost-Effective Control Plane for Large-Scale Inference
6. Kimi K2 Training and Inference Best Practices
7. Native PD disaggregation in vLLM via Point-to-Point NCCL

口播：覆盖 Ascend 后端、DeepSeek / Kimi K2、大规模 PD disaggregation 等，建议读 PyTorch 博客深入。

---

## 7. gpt-oss Day-0 支持

![vLLM ❤ gpt-oss](slides/08_gpt_oss.webp)

屏上标题：**Day 0 support as the reference implementation**。

链接（屏上）：

- vLLM Blog：https://blog.vllm.ai/2025/08/05/gpt-oss.html
- Deployment Recipe：https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html
- OpenAI Cookbook：https://cookbook.openai.com/articles/gpt-oss/run-vllm
- Artificial Analysis 第三方精度校验推文：https://x.com/ArtificialAnlys/status/1955102409044398415

口播：OpenAI 多年后再发开源 LLM；vLLM 做 **Day-0 / reference**。Cookbook 除部署外还讲 reasoning / agentic 用法。**Artificial Analysis** 在校验各托管端点精度时，把 **vLLM 当作开源参考基线**——有助推「对齐开源参考实现」的行业标准。

---

## 8. CUDA Debugging Tips

![CUDA Debugging Tips From The Pros](slides/09_cuda_debugging.webp)

- 博客：https://blog.vllm.ai/2025/08/11/cuda-debugging.html
- 作者口播：**Kaichow**，与 NVIDIA 团队协作。

Michael：即便写了多年 CUDA kernel，文里仍有大量以前不知道的 illegal memory access 调试技巧；推荐所有做 kernel 的人当工具箱补强——不只服务 vLLM。

---

## 9. CI 稳定性与加速

![vLLM CI Status](slides/10_ci_status.webp)

屏上三栏：

1. **#1 Priority — Get (And Keep) Main ✅**
2. **Improve Observability and Accountability**
3. **Speed up E2E CI Time for Fast Iteration**

口播细节（与屏互证）：

- gpt-oss 冲刺期间大量合并 → main 上已知失败堆积 → 被迫 **force merge**，文化变坏。
- **昨天**起暂停非必要合入，多人集中修 main；**今早**已较绿。
- 目标：公开 dashboard，让贡献者一眼分清「是不是我的 PR」。
- 速度：有时仅 docker / 预构建镜像就近 **1 小时**，再加测试 → 端到端 **2–3 小时** 才出结果；若只改 Python（无 C++/CUDA 编译），希望构建分钟级、E2E **半小时内**。
- 邀请在 Slack **SIG CI** 频道一起 prune 测试、加速流水线。

随后交接给 **Chen**。

---

## 10. 专题交接：Hybrid Memory Allocator

![Today’s special topic：Chen Zhang](slides/11_special_topic_chen.webp)

![现场：Chen 开讲，右侧摄像头条](slides/29_live_chen_topic_intro.webp)

约 **18:44** 共享屏接通。Chen 自我介绍：UC Berkeley postdoc，参与 **Hybrid Memory Allocator** 设计。

---

## 11. 动机：长上下文 → 异构模型

![Motivation：1M tokens 与 ~150 GB KV](slides/12_motivation_long_context.webp)

屏上三条：

1. LLM 上下文已经很长：**chain-of-thought、multi-turn tool calling、coding、video analysis**；有时到 **1M**。
2. **KV cache** 成新瓶颈：**1M tokens → ~150 GB KV cache**（假设 **8 kv heads，hidden_size 128，40 layers**）。
3. 近期模型用 **sparse attention**（如 **sliding window**）削减 KV。

![异构架构图 (a)/(b)](slides/13_heterogeneous_models.webp)

异构做法（屏）：

- **Sparse**（sliding window、mamba）：省 KV。
- **Full attention**：保住长上下文处理能力。

例子：

| 组合 | 模型示例（屏） |
| --- | --- |
| Full + sliding window | **gpt-oss, gemma, cohere …** |
| Full + SSM | **Bamba, Jamba, Minimax …** |
| Full + local attention | **Llama 4** |

图 **(a) Traditional LLMs**：每层每 token 都存 full-attention KV（橙块）。  
图 **(b) Heterogeneous LLMs**：口播对应「六层」例子——**full → 两层 SW → full → 两层 SW**；黄块是 sliding window KV，**只保留窗口内最后若干 token**（图例写 *only needed for last 3 tokens*）。这就是屏上的 **figure (b)**。

---

## 12. KV 管理的两大难题

![Problems of KV cache management](slides/14_kv_management_problems.webp)

| 柱 | 挑战 |
| --- | --- |
| **Memory allocation** | 不同层 KV 消耗不同：token 数不同（如 SW）、每 token 大小不同（如 mamba）。**How to allocate?** |
| **Prefix caching** | 不同注意力类型的 **cache hit 规则**不同；SW 往往只需最后若干 token 命中即可。**How to manage the cache?** |

口播补充：还要尽量 **减少碎片**，并兼容 kernel 库与外部 **KV connector / P-D** 框架。

---

## 13. 回顾 v0 BlockManager

![v0 BlockManager：按 16 tokens 一块](slides/15_v0_blockmanager.webp)

![有 SW 时的 wasted memory](slides/16_v0_memory_waste.webp)

v0 思路（屏）：

- 每 **16 tokens** 分配一个 **block**（口播：一块覆盖**所有层**的这 16 tokens 的 KV）。
- 仅 **full attention** 时很干净：例如 **80 tokens → 5 blocks**。

一旦混入 **sliding window**：

- 仍给 SW 层分配与 full 相同的早期 token 块 → 图中早期 SW 行留白，却标在已分配 block 内 → 标注 **wasted memory**。
- 列刻度：Token **0–15 / 16–31 / 32–47 / 48–63 / 64–80**；行：Full / SW 交替。

**现场问答（约 26:15）**：聊天问「把 block size 降到更小 token 数是否就能解决碎片？」  
Chen：问题不在「每块多少 token」，而在 **SW 根本不需要早期 token 的 KV**——即便 `block_size=1`，早期那一大段 SW 块仍是浪费。  
Michael 补充：块太小还会伤 attention kernel 对 **不连续内存** 的效率。

---

## 14. 设计决策：同物理块大小、不同层块数

![KV Cache Allocation: design decision](slides/17_design_decision.webp)

两条核心决策（屏 + 口播）：

1. **每个 block 的物理内存大小保持一致**  
   - 无外部碎片  
   - 易对接外部 **P/D** 与 **KV cache storage**
2. **允许不同层拥有不同数量的 blocks**  
   - 从而给 SW / sparse 层少分配、给 full 层多分配

---

## 15. 朴素按层分配与开销

![Allocation: naive per-layer allocation](slides/18_naive_per_layer.webp)

朴素方案：

- 重新定义：一块 = **单层** × **16 tokens** 的 KV。
- 例：两层 full + 两层 SW、80 tokens → full 各 **5** 块，SW 各 **2** 块 → **无浪费**（图中 Full 行填满 0–80，SW 行只在 48–80）。

代价（屏）：

- 每层都要调一次 allocator → 大开销  
- 例：**gpt-oss-120b** 有 **36** 层 → 约 **36×** overhead

**现场问答**：有人问「可变大小 block？」  
Chen：可以，但要管 **外部碎片**；对接 **KV connector / PD** 时对方也不喜欢异形块。

另一问（hot code / prefetch to HBM）：Michael——本场假设 block 已在 **HBM**；CPU offload 是另一条进行中的线。

---

## 16. Layer Groups

![Allocation: layer groups](slides/19_layer_groups.webp)

观察（屏）：sparse : full 常呈 **n:1**：

| 模型 | 构成 | 比 |
| --- | --- | --- |
| **gpt-oss-120b** | **18** sw + **18** full | **1:1** |
| **Llama 4** | **36** local + **12** full | **3:1** |

做法：把层收成 **n+1 个 groups**，**按 group 分配**：

- 例：**20 sw + 10 full** → **3** groups：`full.0–full.9`、`sw.0–sw.9`、`sw.10–sw.19`
- 图：full 组在 Token 0–80 都有 block；两个 SW 组只在后段（约 48–80）有 block（编号到 **block 8**）
- 口播：此时一块定义为 **「该 group 内多层 × 16 tokens」**（例中 10 层一组）

这样 allocator 调用次数从「层数」降到「group 数」。

---

## 17. Padding：打破 n:1 / 统一 hidden 的假设

![Allocation: padding](slides/20_padding.webp)

要让「每块物理大小相同」成立，隐含两条假设：

1. 存在干净的 **n:1** 比  
2. 各层每 token 的 **kv_hidden_size** 相同  

两者都可能破：

| 破法 | 屏上例子 | 对策 |
| --- | --- | --- |
| 怪比例、同 hidden | **Gemma-3-27b**：**52** sw + **10** full → pad 到 **60** sw + **10** full | 用 **padding** 凑成 n:1 |
| 不同 hidden | **mamba + full** | **增大 full attention 的 `block_size`**，直到一块物理大小追上 **mamba state** |

口播：mamba 对齐后 full 的 `block_size` 可能到 **几百**；当前 benchmark「还能接受」。  
padding 实现位置口播：**在 `get_kv_cache_config` 生成配置时**，不在「单一类型 manager」里临时做。

**Ryan Olson（聊天/口播）** 建议：给 mamba 单独 **heap allocator**，标准 attention 仍用固定块池，两池边界可随负载伸缩。  
Chen：团队讨论过；主要顾虑是 **不想在 vLLM 内做过于复杂的分配器**。Ryan 同意复杂度权衡。

---

## 18. Prefix Caching 的新挑战

![Prefix caching challenges](slides/21_prefix_caching_challenges.webp)

两类问题：

1. 新请求如何检测 **cache hit length**  
2. 驱逐时淘汰谁  

都被两件事卡住：

- 各层类型可定制的 **hit 规则**  
- 必须 **同时管理多种 layer types / groups**

---

## 19. 检测 cache hit length

![Full vs Sliding window 的 hit 规则](slides/22_prefix_hit_full_vs_sw.webp)

### Full attention

- 规则：从左到右，**连续**已缓存的最长前缀。  
- 图：token **0–6** 蓝 → 标注 **cache hit: 7 tokens**。

### Sliding window attention

- 规则：最长长度，使得其中至少有 **`window_size - 1`** 个已缓存 token；从 **右往左** 找第一处匹配。  
- 图：`window size 4` → 标注 **cache hit: 10 tokens (because of cache hit at 7, 8, 9)**。  
  口播解释：只要窗口所需的最后 **3** 个 token 的 KV 还在，就能继续生成。

![Hybrid：先 full 后 SW](slides/23_prefix_hit_hybrid.webp)

### Full + Sliding window（异构）

**两步**（屏）：

1. 对 **full** 组：左→右扫 → 例 **cache hit: 0–6**  
2. 在该长度约束下，对 **SW** 组：右→左找 → 例 `window size 4` → **cache hit: 0–5**

评价（屏上笑脸/哭脸）：

- 🙂 **无 hit 时可避免扫完整段**（冷路径开销小）  
- ☹️ **仅适用于「full + 一种 sparse」**；多数现有模型满足；若未来出现更复杂组合再升级算法

---

## 20. Cache Eviction

![Prefix caching: cache eviction](slides/24_cache_eviction.webp)

- **所有 layer groups 共用一条 LRU 队列**  
- 「最近使用」= **block 被 free 的时间**  
  - 请求结束  
  - 或该 block **滑出 sliding window**  
- 屏上自评：**Functional but can be further improved**

---

## 21. Benchmarking

![Benchmarking 吞吐与 max-model-len](slides/25_benchmarking.webp)

> 注意：幻灯标题写 **「Throught」**，应为 **Throughput**。

### 吞吐（屏上数字照抄）

- 硬件 / 代码：**H100**，main **Aug. 13th**；负载 **10000 in / 1000 out**，**1 × H100**，commit **`a353bd083d`（Aug. 14）**
- 逻辑：Less KV per request → batch 更多 → 更大吞吐

| 模型 | w/o hybrid allocator | with hybrid allocator |
| --- | --- | --- |
| **google/gemma-3-12b-it** | **0.48 req/s** | **0.91 req/s** |

### 更长 max-model-len（屏上数字照抄）

- 模型：**meta-llama/Llama-4-Scout-17B-16E-Instruct**
- 结论句：**4x longer, unlock the full 10M context length within one node**

| 硬件 | w/o hybrid allocator | with hybrid allocator |
| --- | --- | --- |
| **8 × H100** | **1.3M** | **5.2M** |
| **8 × H200** | **3.7M** | **14.7M** |

口播：无 hybrid 时单节点往往被迫砍 `max-model-len`；有了才能在 **8×H200** 等配置上贴近 **10M** 目标。

---

## 22. Next Steps

![Next steps](slides/26_next_steps.webp)

屏上四条：

1. **Prefix caching of mamba layers**（口播：可行，但 **尚未进 main**）  
2. **KV connector integration**  
3. **Reduce overhead**（尤其短序列有人反馈开销）  
4. **Improve flexibility for future new models**（当前为降复杂度做了若干与「现有模型形态」绑定的假设，未来可能被打破）

![Let’s have a discussion](slides/27_discussion.webp)

![Get involved with the vLLM Community](slides/28_get_involved.webp)

社区页四块：Contribute / Feedback / Developer Slack / Red Hat vLLM Mission（招人）。

---

## 23. 问答

问答阶段共享屏主要停在 **Next steps** / **Benchmarking**（右侧为摄像头条或当时打开的聊天栏）。**不用** Thank you 收尾页当问答图。

![答疑开始：停在 Next steps](slides/30_qa_next_steps_chat.webp)

### Q1. Overhead 是架构问题还是实现未调优？（Michael）

Chen：开销主要两块——

1. allocator 调用 **× group 数**  
2. attention metadata 构建 **× group 数**

分配路径：更可能靠 **改进数据结构、摊薄单次调用成本**。  
Metadata：口播提到社区（*Locus* 等）在做——多数属性跨 group 相同，只有 **block id** 相关字段不同 → 可先共建再按 group 改 block id。

### Q2. 会跟进 Jenga 论文的想法吗？（Flora Feng）

Chen：会逐步落地其中关键点；例如可能按该思路改进 **sliding window 的 cache hit**；是否优先取决于社区需求。

![问答：Benchmarking 页 + Michael / Chen](slides/31_qa_benchmarking_speakers.webp)

### Q3. 能期待多少性能 / 省多少内存？（Vikram）

![问答：聊天里的效率问题](slides/32_qa_benchmarking_perf_question.webp)

Chen：

- **效率**：看是否 KV-bound。小模型 + 大 GPU、batch 已经很大时，提升有限；像 **Gemma 3** 这种 KV 紧张、只能 batch **约 10–20** 请求时，hybrid allocator 加速更明显。屏上 **0.48 → 0.91 req/s** 即一例。  
- **省内存**：长上下文下大致跟 **sparse:full 比例** 相关。口播例子：**20 window + 10 full**、很长序列 → 大约能省 **~60%** 内存。

### Q4. Ampere 上 Int8 / W8A8 的 KV cache 量化？（Saša 转发聊天）

Michael：需澄清量化语义——**FP8 KV 作存储**在 Ampere 上也可以（量化用于 **storage** 而非 compute）。当前没有专人推 Ampere 上的 INT8 KV；Google 侧有人在扩 KV 量化，现状主要是 **per-tensor FP8 scales**。欢迎贡献；优先级上「FP8 够用」时不高。

### Q5. 提早 free 滑出窗口的 block，会不会伤 prefix cache 命中率？（Michael）

Chen：已知张力——GPU 侧应优先 **吞吐**；更好的 eviction / 多级缓存等 **CPU-side cache** 落地后再精细化。  
Ryan：经 connector **offload** 滑出窗口的 KV 会有价值。Chen：有方向性想法，尚无完整方案，欢迎后续讨论。

### Q6. 大 prefill + 很小 sliding window（如 gpt-oss **128**）时，是否其实从不物化中间 block？（Michael）

Chen：prefill 仍要 **算** 每一段的 KV（存在依赖：token 1000 依赖 900…）；当前实现会先写入再在需要时 **free**。有 **chunked prefill** 时问题没那么严重。  
SSM / Mamba：目前每请求大约只分配 **一块** 状态；**prefix caching** 仍在讨论，可能需要 checkpoint 一类机制。

### Q7. Ryan：SW 的 prefix cache 应从尾部匹配

Michael 复述：窗口满则命中结束；否则可能要重算 prefill，并希望外部缓存里还留着中间段。对 **gpt-oss** 一类激进窗口，语义与「全前缀命中」完全不同。

![问答后段讨论现场](slides/33_qa_later_discussion.webp)

收尾：Michael 感谢 Chen；预告 docs / 图示甚至博客会落到 vLLM 文档站；欢迎继续在 GitHub / Slack 反馈。约 **57 分** 结束。

---

## 24. 工程经验

1. **异构注意力是内存子系统问题，不只是 kernel 问题**：Full + SW / Mamba / local 同时存在时，旧的「一层一块模板复制到所有层」必然浪费或 OOM。
2. **先固定物理 block 大小，再放开「每层块数」**：换来无外部碎片、易接 P/D 与 KV connector；可变大小块看起来更「精确」，但碎片与生态对接成本更高。
3. **Layer groups（n:1）是工程杠杆**：把「每层一次 allocate」打成「每 group 一次」；**gpt-oss 36×** 那种开销不可接受。
4. **Padding / 抬升 `block_size` 是务实补丁**：Gemma-3-27b 的 **52→60**、mamba 对齐时把 full `block_size` 抬到数百——先让统一物理页成立，再谈更灵活的 heap。
5. **Prefix hit 规则必须按注意力类型定制**：Full 左→右连续前缀；SW 右→左且只需 **`window_size-1`**；异构时 **先 full 约束长度，再在该前缀内做 SW**。
6. **Eviction 的「滑出窗口即 free」会与 prefix reuse 打架**：吞吐优先时可接受；长期要靠 **CPU/offload connector** 或更聪明的多级缓存，而不是只在 HBM 里抠。
7. **数字要分场景读**：屏上 **0.48→0.91 req/s**、**1.3M→5.2M / 3.7M→14.7M** 都成立，但口播也提醒——KV 不是瓶颈时 hybrid 增益会「看不见」。
8. **短序列 overhead 与长序列省内存是同一设计的两面**：next steps 把 **Reduce overhead** 与 **mamba prefix caching / connector** 并列，说明功能完整度与热路径成本要一起收。
9. **实现落点要清楚**：padding 等在 **`get_kv_cache_config`** 生成期完成，而不是运行时临时「单类型 manager」里打补丁——配置期决策更易推理与测试。
10. **CI 与功能一样是生产基础设施**：本场前半段把 **Keep main green** 与 **E2E < ~30 min（纯 Python 改动）** 提升到与新特性同级——否则 Day-0 模型冲刺会反复砸文化。

---

## 25. 数字核对与口播勘误

| 类型 | 屏幕 / 权威来源 | 口播或 ASR |
| --- | --- | --- |
| 场次 | Office Hours **#30** | 一致 |
| Meetup 规模 | 屏 **260** developers… | 口播「tons」 |
| Seoul 报名 | 口播 **150** / **24h** | — |
| Stars / contributors | 口播 **50k+** stars、**1300+** contributors；屏 About 页 **>1000 Contributors** | ASR 与屏量级一致 |
| 1M KV | 屏 **1M → ~150 GB**（**8** kv heads，hidden **128**，**40** layers） | 口播一致 |
| Figure (b) | 屏六层 **full+2×SW+full+2×SW**；黄块 last **3** tokens | 口播「six … full … two sliding window」 |
| Block | **16 tokens** / block（v0 跨层；新设计可 per-layer/group） | 口播「16」「80 tokens → 5 blocks」 |
| gpt-oss 层数 | 屏 **36** 层 → **36×** overhead；**18+18** → **1:1** | 口播一致（ASR 常写成 DPS/TPOSS） |
| Llama 4 | 屏 **36** local + **12** full → **3:1** | ASR「gamma 4」 |
| Gemma-3-27b pad | 屏 **52** sw + **10** full → pad **60** sw + **10** full | 口播一致 |
| 例 group | 屏 **20** sw + **10** full → **3** groups | 口播一致 |
| Full hit 图 | **cache hit: 7 tokens**（0–6） | 口播「seven」 |
| SW hit 图 | window **4** → **cache hit: 10 tokens**（因 7,8,9） | 口播「last three」「ten」 |
| Hybrid hit 图 | full **0–6**；sw **0–5**（window **4**） | 口播「six」「token 3,4,5」 |
| Gemma-3-12b 吞吐 | **0.48** → **0.91 req/s** | 口播指向该表 |
| Llama-4-Scout 长度 | **1.3M→5.2M**（8×H100）；**3.7M→14.7M**（8×H200）；**4×**；目标 **10M** | 口播「4x」「10 million」「8×H200」 |
| Commit | **`a353bd083d`（Aug. 14）**；main **Aug. 13th** | 口播未逐字读 hash |
| 省内存口播 | Benchmarking 表没有印内存节省百分比 | 口播例子「20 window + 10 full」长上下文大约省 **60%** |
| 专名 ASR | Chen Zhang / Saša / Goin / gpt-oss / Gemma / Mamba / KV / prefix | Chang·Jiang·Sher / Sasha / Goen / GBT OSS / Jama·GMA / mama·member / Q cash / preface |
| 幻灯拼写 | Benchmarking 左上写 **Throught** | 按 **Throughput** 理解 |

---

## 26. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=0cUFUtNW_S8 |
| 官方幻灯 | https://docs.google.com/presentation/d/1HZVcUdR1bBcUow_ugKYAcW3x38FnNfYbKRg611pJr-8/ |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| Beijing Meetup 博客 | https://pytorch.org/blog/vllm-beijing-meetup-advancing-large-scale-llm-deployment |
| gpt-oss vLLM 博客 | https://blog.vllm.ai/2025/08/05/gpt-oss.html |
| gpt-oss Recipe | https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html |
| OpenAI Cookbook (vLLM) | https://cookbook.openai.com/articles/gpt-oss/run-vllm |
| CUDA Debugging 博客 | https://blog.vllm.ai/2025/08/11/cuda-debugging.html |
| Office Hours 报名 | https://red.ht/office-hours |

---

## 27. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:04 | Saša 开场、规则、Meetup、地理点名 |
| 00:04–00:18 | Michael：vLLM 简介、Red Hat 贡献、Beijing / gpt-oss / CUDA 博客 / CI |
| 00:18–00:45 | Chen：动机 → v0 浪费 → 设计决策 → groups / padding → prefix hit / eviction → bench → next steps（中途穿插聊天问答） |
| 00:45–00:57 | 正式 Q&A：overhead、Jenga、效率与省内存、KV 量化、eviction vs hit、prefill+SW、收尾 |

---

*字幕来源：YouTube 英文自动字幕（yt-dlp `en` VTT）。专名与数字以屏幕 / 官方幻灯为准。*
