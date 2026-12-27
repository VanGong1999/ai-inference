# vLLM Office Hours #39｜Intro to batch invariant in vLLM（2026-01-08）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与一月密集日程、**What is vLLM**、近两周生态（**vLLM-Omni v0.12.0rc1**、**Semantic Router v0.1 “Iris”**、nano/Mini/tiny-vLLM）、**vLLM v0.13.0** 发布要点，以及专题：**Batch Invariance**（浮点舍入 / 非结合律 / Continuous Batching、RMSNorm / MatMul / Attention 的固定归约序、`VLLM_BATCH_INVARIANT`），再加上 **vLLM + TorchTitan** 的 **bitwise consistent on-policy RL**（PPO→GRPO、IS weights、实验曲线与 Q&A）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #39] Intro to batch invariant in vLLM - January 8, 2026** |
| 视频 | https://www.youtube.com/watch?v=sDLR9DvEFq4 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 22** 集；用户 1–51 范围中的 **第 22** 集） |
| 时长 | **约 58:23**（本地 `ffprobe` **3503.16 s**；源片 **1920×1080**） |
| 上传日期 | **2026-01-09**（YouTube `upload_date` **20260109**；场次日期 **January 8, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Developer Marketing and Advocacy Manager，Red Hat；口播自称 Sasha） |
| 项目更新 | **Michael Goin**（Principal Engineer / **vLLM Committer**，Red Hat） |
| 专题主讲 | **Wentao Ye**（Machine Learning Engineer / **vLLM Committer**，Red Hat） |
| 专题联讲 | **Bram Wasti**（Software Engineer，Meta；投影片标 **vLLM contributor**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1iaZkoyf2VDQFc3TB2DGld2MpZ-uLsVrXdtYWfT9hEBc)（导出 PDF **56** 页，**960×540 pts** → 本笔记统一 **1920×1080**；另含若干 Meet / Q&A 完整画面） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours · https://vllm.ai/events |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM project updates and recent release update |
| 21:34 | Intro to Batch invariance in vLLM |
| 36:50 | Reinforcement learning and TorchTitan deep dive |

（结尾 Thank you 页只放在收束小节，**不**当作问答截图。）

**字幕来源**

- **优先**：`yt-dlp` 英文自动字幕（`video.en.srt`），已清洗为可读转写。
- 本集 **未**改用本地 faster-whisper（自动字幕可用且连续）。空白检查见文末勘误——≥8 s 空隙均为交接 / 等屏幕 / 等人举手，**非** VAD 切掉口播。

## 目录

1. [开场与一月日程](#1-开场与一月日程)
2. [What is vLLM](#2-what-is-vllm)
3. [vLLM-Omni v0.12.0rc1](#3-vllm-omni-v0120rc1)
4. [Semantic Router v0.1 Iris](#4-semantic-router-v01-iris)
5. [From-scratch 实现致谢](#5-from-scratch-实现致谢)
6. [v0.13.0：Model Support 与 Engine Core](#6-v0130model-support-与-engine-core)
7. [v0.13.0：Hardware 与 Disagg Serving](#7-v0130hardware-与-disagg-serving)
8. [v0.13.0：API 与破坏性变更](#8-v0130api-与破坏性变更)
9. [2000+ 贡献者与 PR Release Finder](#9-2000-贡献者与-pr-release-finder)
10. [专题开场：Batch Invariance](#10-专题开场batch-invariance)
11. [现象：同 seed / greedy 仍因 batch 改答案](#11-现象同-seed--greedy-仍因-batch-改答案)
12. [原因 1–2：浮点舍入与非结合律](#12-原因-1-2浮点舍入与非结合律)
13. [原因 3：Continuous Batching](#13-原因-3continuous-batching)
14. [解法：Batch Invariance 与环境变量](#14-解法batch-invariance-与环境变量)
15. [实现：三大关键 kernel](#15-实现三大关键-kernel)
16. [Key 1：RMSNorm](#16-key-1rmsnorm)
17. [Key 2：Matrix Mul](#17-key-2matrix-mul)
18. [Key 3：Attention](#18-key-3attention)
19. [小结、Issue #27433 与贡献](#19-小结issue-27433-与贡献)
20. [RL 开场：为何需要数值精确](#20-rl-开场为何需要数值精确)
21. [PPO → GRPO 与 Importance Sampling](#21-ppo--grpo-与-importance-sampling)
22. [Bitwise consistent：vLLM + TorchTitan](#22-bitwise-consistentvllm--torchtitan)
23. [实验结果曲线](#23-实验结果曲线)
24. [其它稳定技巧与 Next Steps](#24-其它稳定技巧与-next-steps)
25. [Q&A 全记录](#25-qa-全记录)
26. [收束与 Get Involved](#26-收束与-get-involved)
27. [工程经验](#27-工程经验)
28. [数字核对与口播勘误](#28-数字核对与口播勘误)
29. [本场关键链接速查](#29-本场关键链接速查)
30. [附录：本场时间线](#30-附录本场时间线)

---

## 1. 开场与一月日程

![vLLM Office Hours 39 标题页](slides/01_title.webp)

**Saša** 欢迎大家来到 **2026** 年第一场 Office Hours：假期 Red Hat 基本休完，他回来邮箱只有约 **50** 封（平时一天差不多这个量）、Slack 也空了。本月嘉宾：**Wentao Ye**（Red Hat，**vLLM Committer**）与 **Bram Wasti**（Meta）。熟悉面孔 **Michael Goin** 刚滑完雪回来。

![议程与后续场次](slides/02_agenda.webp)

一月会 **每周一场**（通常双周），二月再尽量回到双周——但话题 backlog 很大，**不作保证**。议程页左侧「过去两周」：

- **vLLM-Omni v0.12.0rc1**
- **vLLM Semantic Router v0.1**
- **vLLM v0.13.0**

右侧后续场次（以屏幕为准）：

- **[Dec 18]** vLLM 2025 Retrospective & 2026 Roadmap（已办；有 Simon Mo / Michael / Saša）
- **[TODAY]** Intro to batch invariant in vLLM
- **[Jan 15]** Intro to Speculators
- **[Jan 22]** LLM Compressor update
- **[Jan 29]** Deep Dive into the vLLM CPU offloading connector

报名与录像入口见页脚 *Register / View previous recordings*。

![Events Calendar 提醒](slides/03_events_calendar.webp)

提醒大家到 **https://vllm.ai/events** 看 Office Hours、meetup、会议等完整日历。随后把话筒交给 Michael 做项目更新。

---

## 2. What is vLLM

![What is vLLM](slides/04_what_is_vllm.webp)

Michael：若还不熟，vLLM 是开源 LLM **高吞吐、省显存** 的推理与 serving 引擎，也是生产部署里最常用的开源引擎之一。

屏幕关键数字（**以屏幕为准**）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **65K+** |
| PRs / month | **800+** |
| 7×24 部署 GPU | **500K++** |
| Contributors | **2K+** |
| Slack（slack.vllm.ai） | **10K+** |
| 模型架构 | **>100 arches** |
| 公司来源贡献者横幅 | **>2000 Contributors from >50 major companies** |

安装 / 启动示例：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8
```

并行维度：Tensor / Pipeline / Expert / Data / Context Parallel，以及 **Disagg Prefill/Decode**、**Disagg Encoder**。硬件覆盖 CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU，以及 Metal / MACA / RBLN / Spyre / MLU / Kunlun 等。生态：llm-d、vLLM-Omni、GuideLLM、Semantic Router、LLM Compressor、Speculators、Production Stack 等。

口播提到「60,000+ stars」量级与屏幕 **65K+** 同量级；架构数口播偶发更夸张说法时 **以屏幕 >100 为准**。

---

## 3. vLLM-Omni v0.12.0rc1

![vLLM-Omni 预发布](slides/05_vllm_omni.webp)

近两周有 **vLLM-Omni** 预发布：**v0.12.0rc1**。链接：

- https://github.com/vllm-project/vllm-omni/releases/tag/v0.12.0rc1
- https://docs.vllm.ai/projects/vllm-omni/en/latest/

Michael：Omni 面向 **omni-modality** 模型和带模态输出的模型，在自回归 LLM backbone 之外，还要处理 **diffusion transformer**、diffusion 模型、**VAE** 等编码/解码组件。它还没有正式版，**0.12.0rc1 是第一个他们觉得可以拿出来的 official pre-release**。新仓库进展很快，适合想进入 vLLM 生态、拿到一块新所有权的人。

屏幕海报上的 Release Notes（以屏幕为准）：

- **Video**：Wan2.2
- **Image**：Qwen
- **Speed**：TeaCache
- 勾选项：**Diffusion Engine Overhaul**、**OpenAI Compatible API**、**TeaCache & Cache-DiT**、**AMD ROCm Support**
- **187 Commits**，**45 Contributors**

口播补充：可用性上重点增强了对 **OpenAI 风格 API** 的支持，例如以前用 DALL·E / OpenAI 图像生成接口的应用层用法；**AMD ROCm** 支持是这次预发布的一个大焦点，并在往正式版推进。

---

## 4. Semantic Router v0.1 Iris

![Semantic Router Iris](slides/06_semantic_router_iris.webp)

**vLLM Semantic Router v0.1 “Iris”** 发布，博文：

- https://blog.vllm.ai/2026/01/05/vllm-sr-iris.html

屏幕海报印出的规模（以屏幕为准）：

- **+600 Pull Requests merged**
- **+300 Issues addressed**
- **50+ Engineers contributed worldwide**
- 横幅：**Production-Ready Semantic Routing Platform** / **Transformative Milestone**
- 右侧终端：`pip install vllm-sr`、`vllm-sr init`、`vllm-sr serve`，配文 **Run vLLM-SR in One Command at Anywhere!**
- PyPI：https://pypi.org/project/vllm-sr

口播：Semantic Router 围绕部署模型时的 pipeline、router 和 guard。可以同时部署从小到大的多个模型，请求进来后按难度分流——难问题走更重、更长思考、延迟更高的模型，简单问题走小的 flash 模型，类似 ChatGPT 5 自动在小模型和重推理模型之间路由。大规模部署和企业侧兴趣很高，社区也很活跃，这是它第一个正式 release。Michael 建议现在就看，**pip install 即可试用**。

---

## 5. From-scratch 实现致谢

![nano-vLLM / MinivLLM / tiny-llm](slides/07_nano_minivllm_tinyllm.webp)

Michael 特别感谢社区里大量「从零重写、把 vLLM 讲清楚」的干净实现，例如：

- https://github.com/GeeeekExplorer/nano-vllm
- https://github.com/Wenyueh/MinivLLM
- https://github.com/skyzh/tiny-llm

口播：这类从零重写既适合练自己的工程能力，也适合想弄清 vLLM 基本操作和结构的人，代码量少很多。**nano-vLLM 大约不到一千行 Python**，在不少相近场景里性能仍然不错。vLLM 本身之所以又大又复杂有原因，但很多核心想法在代码层面其实相当简单，读这些更短的实现更容易看懂。

---

## 6. v0.13.0：Model Support 与 Engine Core

![v0.13.0 Model & Engine](slides/08_v013_model_engine.webp)

**vLLM v0.13.0** 横幅（三页共用）：**442 commits**，来自 **207 contributors**，其中 **61 new contributors**。

**Model Support（屏幕要点）**

- **New models**：BAGEL（AR only）(#28439)、AudioFlamingo3 (#30539)、JAIS 2 (#30188)、Nemotron latent MoE (#30203)
- **Tool parsers**：DeepSeek-V3.2 (#29848)、Gigachat 3 (#29905)、Holo2 reasoning (#30048)
- **Model enhancements**：Qwen3-VL embeddings (#30037)、Qwen3-VL **EVS**（Efficient Video Sampling）(#29752)、DeepSeek V3.2 `drop_thinking` (#30490) 与 top-k fix (#27568)
- **Task expansion**：Automatic TokenClassification 转换 (#30666)、Ultravox v0.7 transformer projector (#30089)
- **Quantization**：BitsAndBytes for Qwen3-Omni-MoE (#29896)
- **Speculative decoding**：Eagle/Eagle3 Transformers backend (#30340)、Mamba `selective_state_update` spec decode (#29488)

**Engine Core（屏幕要点）**

- **Compilation**：`compile_ranges` 选择性编译 (#24252)
- **Prefix caching**：xxHash 高性能哈希选项 (#29163)
- **Attention**：PrefixLM for FlexAttention / TritonAttention；3D Triton attention 的 CUDA graphs
- **Batch invariance**：**FA2** 与 **LoRA** 的 batch-invariant 支持 (#30018)；`TRITON_MLA` without prefix-caching (#29125)——与本场专题直接相关
- **Pooling**：所有 pooling 任务的 chunked prefill；multi-vector retrieval API
- **Model Runner V2**：Min-p；logits **NaN detection**
- **Speculative decoding**：Medusa 减少 GPU-CPU sync；async spec-decode 改进
- **Whisper**：相对 v0.12.0 约 **~3×** 加速；Encoder batching；`FULL_DECODE_ONLY` CUDA graph；**CPU support**
- **Performance**：Fused blockwise quant RMS norm；MoE LoRA loading 下降；encoder cache 优化；CPU KV offloading streams

口播强调 Whisper「很大 uplift」且补上 CPU backend——百分比以屏幕 **~3×** 为准（这是相对上一大版本的端到端加速量级，**不是** TTFT 单独比值）。

---

## 7. v0.13.0：Hardware 与 Disagg Serving

![v0.13.0 Hardware & Disagg](slides/09_v013_hardware_disagg.webp)

**Hardware & Performance**

- **NVIDIA Blackwell Ultra SM103（GB300）** support (#30484)
- DeepSeek / Kimi 相关（屏幕印出的百分比，**勿与吞吐倍率混写**）：
  - DeepEP High-Throughput CUDA graph 默认开启：**5.3% throughput**、**4.4% TTFT** improvement (#29558)
  - DeepGEMM fused layout：**10.7% TTFT** (#29546)
  - DeepGEMM experts init：**3.9% TTFT** (#30494)
  - `group_topk` kernel：**2% throughput** (#30159)
  - Sparse prefill for DeepSeek-V3.2 FP8 KV-cache；MLA FP8 Quant；broadcast `k_nope`/`k_pe`
- **CPU**：Whisper；Arm vectorized exp；x86 CPU wheel pipeline
- **AMD ROCm**：Aiter quantization；`torch.compile` layernorm/silu + FP8；Triton ScaledMM fallback；MXFP4 w4a4
- **Intel XPU**：wNa16 compressed tensors
- **Build**：CUDA 13 aarch64 wheels；Docker kernel build stage；Ascend NPU Docker

**Large Scale Serving & Disaggregated Prefill/Decode**

- **KV connectors**：Mooncake Transfer Engine；`/reset_prefix_cache`；KV events；failure recovery config
- **NIXL**：handshake 兼容性检查；large batch proxy
- **EPLB**：NVFP4；algorithm abstraction
- **Multi-node**：External launcher mode
- **Hybrid allocator**：可选 KV connector 集成
- DP/EP 用 `silu_mul_per_token_group_quant_fp8` kernel

注意：这里的 **5.3% / 4.4% / 10.7% / 3.9% / 2%** 都是相对基线的 **百分点式改进（improvement）**，与后文 RL 的 **2.4× 变慢**、或 batch-invariant kernel 的吞吐代价 **不是同一类指标**。

---

## 8. v0.13.0：API 与破坏性变更

![v0.13.0 API & Breaking](slides/10_v013_api_breaking.webp)

**API & Frontend**

- Responses API：MCP 基建、Browser/Container MCP tools、完整 MCP Python loop、extra body
- **AttentionConfig** 取代 `VLLM_ATTENTION_BACKEND` 环境变量 (#26315)
- Chat templates（DeepSeek-V3.2 等）；Anthropic streaming 修复
- Embeddings：`encoding_format=bytes_only`；多图/多音频；`tokenization_kwargs`
- Metrics：Prefill KV compute **排除 cached tokens**
- Profiling：Layer-wise NVTX；profiling CLI
- UX：更好的 OOM / ModelConfig / distributed executor 错误信息

**Breaking Changes & Deprecations（升级前必看）**

- PassConfig flags 按 RFC #27995 重命名
- Attention：环境变量 → CLI `--attention-backend`
- 移除 `-O.xx`、若干 deprecated plugin/compilation / task/seed/MM 字段
- 移除 `embed_input_ids` / `embed_multimodal` fallbacks；tokenizer setter
- Deprecations：`merge_by_field_config`；`--convert reward` → `--convert embed`

---

## 9. 2000+ 贡献者与 PR Release Finder

![Thank you 2000+ contributors](slides/11_2000_contributors.webp)

致谢页指向博文 https://blog.vllm.ai/2025/12/15/vllm-epd.html。口播：项目大约 **两年半到三年**，能有如此规模贡献者「非常难得」。

![PR Release Finder](slides/12_pr_release_finder.webp)

「小礼物」：**PR Release Finder**——想知道「我的 PR 最早进了哪个 release？」

- https://vllm.ai/pr-lookup

输入 PR 号或 URL 即可追踪进生产的路径。Michael 至此结束项目更新，交给 Wentao / Bram。

---

## 10. 专题开场：Batch Invariance

![专题讲者页](slides/13_special_topic_speakers.webp)

**Wentao Ye**（Red Hat，Committer）先讲 batch invariance 机制；**Bram Wasti**（Meta，contributor）再讲与 **TorchTitan** 结合的 RL 用例。

Wentao：今天先用一个简单问题引入——即便 **temperature=0**、**fixed seed**，只要 **batch size** 变了，同一 prompt 仍可能得到不同答案，而且有时第二次是 **错答案**。

---

## 11. 现象：同 seed / greedy 仍因 batch 改答案

![Why does this happen 演示](slides/14_why_nondeterminism_demo.webp)

屏幕对比（**以屏幕为准**）：

| 项 | 上（正确） | 下（错误） |
| --- | --- | --- |
| 解码 | Greedy | Greedy |
| Seed | **42** | **42** |
| Batch size | **BS=32** | **BS=8** |
| #GPU | **4** | **4** |
| 精度 | **BF16** | **BF16** |
| 最终答案 | \(\boxed{480}\)（绿勾） | **960**（红叉） |

题干是双曲线上菱形相关的「greatest real number less than \(BD^2\)」类竞赛题。页脚反问：**Even with a fixed seed and temperature=0?**

结论：问题不在「忘了设 seed」，而在 **数值归约路径随 batching 改变**。

---

## 12. 原因 1–2：浮点舍入与非结合律

![Reason 1 FP rounding](slides/15_reason1_fp_rounding.webp)

**Reason 1：Floating-point rounding errors**——浮点有限精度表示必然舍入；**FP16 / BF16** 下误差更大。

![Reason 2 Non-associativity](slides/16_reason2_nonassociativity.webp)

**Reason 2：Non-associativity**——\((a+b)+c\) 与 \(a+(b+c)\) 不必相等。

![Reduction order matters](slides/17_reduction_order_atomic.webp)

**Reason 1+2 → Reduction order matters**。GPU 上 **atomic add** 能保证「每个元素都加到」，但 **加的顺序可变**——每次调用都可能不同。

---

## 13. 原因 3：Continuous Batching

![单请求 forward 无 atomic](slides/18_continuous_batching_single.webp)

好消息：LLM **forward** 路径上通常 **没有** 那种「满屏 atomic add」；**单请求**时结果可以是确定的。

![多请求 batching](slides/19_continuous_batching_multi.webp)

坏消息：一旦 **多个请求 batch 在一起**（生产默认的 **continuous batching**），非确定性就回来了——不是随机采样，而是 **归约几何形状** 变了。

![Naive batching S5](slides/20_naive_batching_s5.webp)

先看 naive batching：要等整批句子都结束后才开下一波。新请求 **S5** 会卡到很晚（示意 **T9**）才开始，浪费算力。

![S5 插入改变归约位置](slides/21_s5_different_place.webp)

Continuous batching 让 **S5** 可以更早插入；把它想成 tensor 里的一行，插入后 **S5 落在不同位置**，同一序列参与的 **reduction 邻接关系** 变了，从而打破确定性。

---

## 14. 解法：Batch Invariance 与环境变量

![Batch invariance 环境变量演示](slides/22_batch_invariance_env.webp)

**Batch invariance**：保证模型输出 **确定性**，且 **与 batch size、batch 内请求顺序无关**——本质是 **固定 reduction order**。

屏幕终端对比（数字逐位抄录）：

```text
$ VLLM_BATCH_INVARIANT=0  python invariance_test.py
Logprob difference: 0.0000052527

$ VLLM_BATCH_INVARIANT=1  python invariance_test.py
Logprob difference: 0.0000000000
```

口播补充：开启后不仅 **token 文本一致**，**logprob 差也可到 0**。特性目前是 **beta**（文档与 Issue 同步如此标注）。

启用方式（与官方文档一致，**以屏幕命令为准**）：

```bash
export VLLM_BATCH_INVARIANT=1
# 或
VLLM_BATCH_INVARIANT=1 vllm serve <model>
```

---

## 15. 实现：三大关键 kernel

![How to Achieve Batch Invariance](slides/23_how_to_achieve.webp)

策略：**凡涉及 reduction 的 kernel 都做成 batch-invariant**。LLM 推理里主导的是三个：

1. **RMSNorm**
2. **Matrix Mul**
3. **Attention**

下面三节按「naive → 小 batch 想用 Split-K → 破坏顺序 → 固定配置」同一叙事展开。

---

## 16. Key 1：RMSNorm

![RMSNorm parallel rows](slides/24_rmsnorm_naive_rows.webp)

Naive：沿 **row** 并行——大 batch 时天然好用。

![Large batch OK](slides/25_rmsnorm_large_batch.webp)

大 batch：并行度够，资源吃得满。

![Small batch waste](slides/26_rmsnorm_small_batch_waste.webp)

小 batch：大量并行单元闲置，**浪费算力**。

![Split-K](slides/27_rmsnorm_splitk.webp)

常见优化：**Split-K**——把归约维切开，换更高占用。

![Order changes as x grows](slides/28_rmsnorm_order_changes.webp)

但随着 **x（归约长度）** 变大，**split 布局 / 归约树** 变化 → **order 变了** → 数值漂移。

![No split keep order](slides/29_rmsnorm_no_split.webp)

最简单、也是 batch-invariant 的做法：**不做这种随 shape 改变的 split**，保持固定归约序（哪怕小 batch 暂时「更笨」一点）。

---

## 17. Key 2：Matrix Mul

![MatMul naive](slides/30_matmul_naive.webp)

Naive matmul 的归约逻辑在大 batch 下往往已符合 batch-invariant 直觉。

![Small batch problem](slides/31_matmul_small_batch.webp)

小 batch 再次遇到占用问题。

![Split-K again](slides/32_matmul_splitk.webp)

又会想上 **Split-K**。

![Order breaks as K grows](slides/33_matmul_order_breaks.webp)

**K 变大**时 split 策略一变，reduction order 就被打破。

![Fixed kernel config](slides/34_matmul_fixed_config.webp)

**解法**：**编译 / 选定一套 kernel 配置**，对 **所有 shape** 复用——**fixed tile、fixed split-k** 等，不再按 shape 自适应改归约几何。

---

## 18. Key 3：Attention

![Attention parallel along Q](slides/35_attn_parallel_q.webp)

Naive：沿 **Q** 并行——对 batch invariance 友好。

![KV cache concat](slides/36_attn_kv_cache_concat.webp)

形状示意：\((L_1,D)\) 与 \((L_2,D)\) 算完 **K** 再写入 KV cache，得到 \((L_1+L_2,D)\)。

![Small batch again](slides/37_attn_small_batch.webp)

小 batch 再次诱使走更激进并行。

![Split-K on long L](slides/38_attn_splitk.webp)

例如长度约 **1000** 的维上做 Split-K。

![Determinism broken as L increases](slides/39_attn_l_increases.webp)

**L 增长**时 split 数变化 → 确定性破坏。

![Fixed split size e.g. 256](slides/40_attn_fixed_split_256.webp)

**解法：固定 split size**，口播与屏幕举例 **e.g., 256**——划成固定块，尾巴不够也单独成块，**不因 L 改变块策略**。

![Detailed comparison 250 vs 256](slides/41_attn_detailed_comparison.webp)

「Detailed comparison」页：左侧块宽示意 **250**；右侧对齐示意前几块 **256**、最后一块 **232**。公式仍是标准  
\(O=\mathrm{softmax}(QK^\top/\sqrt{d})V\)。要点是 **块边界策略固定**，而不是「按当前 L 重新最优切分」。

---

## 19. 小结、Issue #27433 与贡献

![Summary](slides/42_batch_invariance_summary.webp)

**Summary**：每个相关 kernel 都 batch-invariant，并带 **fixed reduction order**。页脚注明 **Simplified due to time constraints.**

![Tracking issue](slides/43_tracking_issue_27433.webp)

跟踪最新进展：

- https://github.com/vllm-project/vllm/issues/27433  
  Features、optimizations、model validations… **Any help is greatly appreciated!**

屏幕 Issue 标题：**[Feature]: Batch Invariant Feature and Performance Optimization #27433**。TODO 列表（以屏幕为准）：

- **Basic framework** — Kernel-override Determinism [1/n] #25603 @bwasti（已勾选）
- **FlashInfer support** — [unrevert] Add batch invariant kernel override for FlashInfer backend [2/n] #26373 @bwasti（已勾选）
- **Deepseek-v3** — Deepseek-v3 Batch Invariant on 8xH100 #26609 @bwasti（已勾选）
- **DeepGEMM on Blackwell** — [Feature] Batch Invariant: Support DeepGEMM and Blackwell #27127 @yewentao256（已勾选）
- **Batch Invariant for R1 TP 8 on Blackwell** — #27229 @yewentao256（已勾选）
- **Torch compile & Cuda Graph support** — [Feature] Batch invariant torch.compile #27660 @PaulZhang12（已勾选）
- **Usability & Documentation** @bwasti — Batch invariance doc #27839（已勾选）

Issue 正文：We have basically support Batch Invariant based on the Thinking Machines blog *Defeating Nondeterminism in LLM Inference*。仍有工作要做，所以用这个 issue 跟踪。右侧状态 **In Progress**，标签 **feature request**。

![Contribution](slides/44_contribution_validation.webp)

屏幕 **Tested Models**：batch invariance 已在下列模型上测试并验证（以屏幕为准）：

- **DeepSeek series**：`deepseek-ai/DeepSeek-V3`、`deepseek-ai/DeepSeek-V3-0324`、`deepseek-ai/DeepSeek-R1`、`deepseek-ai/DeepSeek-V3.1`
- **Qwen3 (Dense)**：`Qwen/Qwen3-1.7B`、`Qwen/Qwen3-8B`
- **Qwen3 (MoE)**：`Qwen/Qwen3-30B-A3B`、`Qwen/Qwen3-Next-80B-A3B-Instruct`
- **Llama 3**：`meta-llama/Llama-3.1-8B-Instruct`、`meta-llama/Llama-3.2-1B-Instruct`

欢迎贡献更多模型验证：

1. 用现有脚本测一个模型  
2. 提 PR 更新文档 / Issue #27433

![References](slides/45_references.webp)

参考（屏幕列表）：

1. https://docs.vllm.ai/en/latest/features/batch_invariance/
2. https://vllm.ai/
3. arXiv *Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference*
4. Thinking Machines Lab：*Defeating Nondeterminism in LLM Inference*
5. Issue #27433
6. 博文：*Bitwise Consistent On-Policy RL with vLLM and TorchTitan*
7. Continuous Batching / PagedAttention 解读文

Wentao 部分结束；中间有听众举手，约定 **先讲完 RL 再集中答**。Bram 先用一句话预告：除了可调试性，**on-policy RL** 是需要 bitwise 精确的核心理论动机。

---

## 20. RL 开场：为何需要数值精确

![RL + TorchTitan 标题](slides/46_rl_title_torchtitan.webp)

**Bitwise Consistent On-Policy Reinforcement Learning with vLLM + TorchTitan**。

Bram 回应 Ray 的「浮点误差那么小谁在乎」：现代 LLM 训练环与推理引擎 **紧耦合**，eval「看起来能跑」不够——要能 **问责 / 调试**；大规模推理预算是 **数百万到数十亿美元** 量级。更「理论」的理由就是接下来的 **on-policy RL**。

![RL Basics](slides/47_rl_basics.webp)

基础环：agent 采取 action（生成 token）→ environment 反馈 → 更新 state（上下文）→ 给 reward。页上变量字母「可以忽略」——不是 LLM 文献惯用符号。RL 通常放在 **预训练 + 微调之后的最后一步**；reward **极度稀疏**（好/坏或略好/略坏），却要驱动 **数十亿乃至更多参数** 的更新——因此对数值噪声极敏感。

---

## 21. PPO → GRPO 与 Importance Sampling

![PPO](slides/48_rl_ppo.webp)

**PPO**（https://arxiv.org/abs/1707.06347）：策略 \(\pi_\theta\) 配 **advantage**；早期常用可学习 value 模型，但「再训一个会评判 LLM 的模型」很难，于是出现人类反馈、裁判模型等层层抽象——**Advantage calculation is tricky**。

![PPO → GRPO](slides/49_rl_ppo_grpo.webp)

转向 **GRPO**（https://arxiv.org/pdf/2402.03300）：关键是 **group computation**——用同组样本相对比较构造优势，减轻对单独 value 模型的依赖。

![IS Weights](slides/50_rl_is_weights.webp)

**Importance Sampling weights**：一旦 rollout 用的权重与当前训练权重不一致（异步、旧权重推理），就需要 **correction term**（参考 Lilian Weng TRPO/IS 笔记）。大规模 RL 几乎必然有异步，于是校正项「满天飞」，还要 mask 数值不稳。

![GRPO challenges](slides/51_rl_grpo_challenges.webp)

屏幕四点：

- Sparse rewards，流水线最后一环  
- **Huge dependency on the execution of the main model**  
- Correction terms galore，masking numerical instability  
- 相关讨论：https://fengyao.notion.site/off-policy-rl  

---

## 22. Bitwise consistent：vLLM + TorchTitan

![Ditch corrections, use batch invariance](slides/52_rl_bitwise_demo.webp)

**What if we ditch correction terms and use batch invariance?**

做法：让 **TorchTitan** 训练前向与 **vLLM** 推理前向 **共用同一套 batch-invariant kernels**（并补简单 backward），使采样与训练在数值上 **bitwise** 对齐。

屏幕终端摘录（逐位）：

```text
$ VLLM_BATCH_INVARIANT=1 python simple_rl.py
Adding requests: 100%|...| 10/10 [00:00<00:00, 233.70it/s]
Processed prompts: 100%|...| 80/80 [00:02<00:00, 37.71it/s,
  est. speed input: 2458.55 toks/s, output: 3770.77 toks/s]
✓ vLLM-TorchTitan bitwise determinism verified: 100 tokens match exactly
Step 479 | Loss: -0.0016 | Reward: +0.975 | Samples: 80
```

博文：https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html  
演示设定（博文）：**Qwen3 1.7B**、GSM8K correctness reward、同步 on-policy（单机交替 trainer/generator）——**演示 exact on-policy**，不等于大规模异步生产形态。

博文还写明：bitwise RL run 相对 non-bitwise 约 **2.4× slower**（性能代价；**不是**准确率倍率）。

---

## 23. 实验结果曲线

![Works! 三张曲线](slides/53_rl_charts_works.webp)

图例：

- 橙：**`batch_inv_OFF__dataset_ON`**
- 深蓝：**`batch_inv_ON__dataset_ON`**

横轴到约 **Step 99**。页上 **Relative** 时间：OFF **38.2 min**，ON **1.546 hr**（与博文约 **2.4×** 变慢同量级：\(1.546\times 60 / 38.2 \approx 2.43\)）。

在 Step 99 附近，屏幕点旁可读数值（**以屏幕为准**）：

| 指标 | OFF（橙） | ON（深蓝） |
| --- | --- | --- |
| **rl/kl_div** | **0.0663**（全程剧烈尖峰，峰值约 **0.5–0.55**） | **0**（全程贴零） |
| **rl/entropy** | **0.1135**（更抖） | **0.0867**（更平滑下行） |
| **rl/reward_mean** | **0.45**（爬升慢、振荡） | **0.7**（早期快速抬升后高位） |

解读（口播 + 博文一致）：`batch_inv_ON` 时 **kl_div 恒为 0.0**；奖励更高、步数效率更好。OFF 时「看似很小的」kernel 数值差，会被 RL 放大成训练不稳。

---

## 24. 其它稳定技巧与 Next Steps

![Other tricks / Next Steps](slides/54_rl_next_steps.webp)

**其它稳定手段（不是说 batch invariance 是唯一解）**

- 其它形式的 **IS weights**
- 改用 **fp16**（https://arxiv.org/pdf/2510.26788）——口播：训练末段误差多在 mantissa，FP16 有人报告「神奇地稳住」；但业界正走向 **FP8 / FP4**，这条路未必可持久依赖
- **Rejection sampling magic**：用「非 bitwise」草稿 + 「bitwise」训练模型做接受率，间接估计偏离；费 VRAM、不高效；若 kernel 已 bitwise，接受率「无穷大」，就不必绕路

**Next Steps**

- Improve **performance / hardware support**
- Improve **compilation support**（native PyTorch）；口播提到 Split-K / 旧 **R-factor** 与编译器习惯「为了快而切分」，现在要有选择地 **收回** 这些优化，再按 workload（例如 speculative decoding 已 compute-bound）重新变聪明
- **Unification scheme** for training/inference（博文 RFC：**#28326**、**#27433**）；口播提到 SGLang 在 RL trainer 故事上的参考价值

Meet 画面示例（讲到 Next Steps 时）：

![Meet：Next Steps 在屏 + Bram/Michael](slides/58_qa_next_steps_on_screen.webp)

---

## 25. Q&A 全记录

（问答以讲者讨论 / Meet 画面为主；**不使用** Thank you 页充当问答截图。）

![Q&A Meet：Bram 与 Michael](slides/57_qa_meet_bram_michael.webp)

### Q1（Ray，专题中途提出、后半继续）：谁需要这么精确的浮点？「Exactness」是不是说没有浮点误差了？

**Ray**：误差极小，谁会依赖？后来又问：batch invariance 听起来是「误差一致」，exactness 听起来像「没误差了」——如何得到 exactness？

**Bram**：

- 实务：**debuggability / accountability**——训练环与推理引擎紧耦合，不能只靠 eval「看起来行」。
- 术语澄清：**batch invariance = run-to-run invariance**。对已生成序列再做一次 **prefill**，应与生成时 **bitwise** 一致；训练侧前向若共用同一套 kernel，则对「生成结果再 prefill」也 bitwise → 这就是他们说的 **exactness**，**不是**消灭 IEEE 浮点舍入，而是 **消除框架/batch/shape 引入的额外不一致**。
- 因此 KL 等项不会再被 batch size / batching 几何「额外污染」。

### Q2（JMs）：有没有做 sequence masking？

问题：有研究通过 **mask 掉 importance ratio 过大的整段序列** 来避免数值炸掉——你们做了吗？

**Bram**：没亲自试过；它属于「主动一点的 correction」——动的是 loss mask，和其它校正手段同一谱系，有助于防 crash，但 **不是** 他们这次「把 KL 做到 0」的路径。

### Q3：KL 为何在 batch-invariant 时能为 0？训练怎么缩放？

**Bram**：关键不是调损失权重，而是 **统一 TorchTitan 与 vLLM 的 forward kernels**——真正把 **KL divergence 做成 0**；TorchTitan「有效地」在用 vLLM 的前向，再挂 **custom backward**（中间有不少 hacking）。

### Q4：batching 与 prefill/decode 的关系？

**Bram** 补充此前没展开的一点：在 attention 的 **L 维 Split-K 已固定处理好** 的前提下，**batching** 与从 decode 走到 prefill 在数值故事上是同类问题——把 prefill 想成「在上下文维上的 batch decode」。解决了这条，就得到 RL 训练所需的效用。

### Q5：对 async off-policy 有帮助吗？

**Bram**：**直觉上帮助有限 / 倾向说 no**——异步带来的 **weight staleness** 量级，通常压过「纯 on-policy 下 bitwise vs 非 bitwise」的误差；**自己没实测**，欢迎有人测。  
**Michael**：异步 off-policy 场景里，把 **importance sampling（或你用的采样校正）做对** 仍然至关重要，「把车开在轨道上」。

![Q&A 讨论画面](slides/59_qa_sequence_masking.webp)

![Async off-policy 讨论](slides/60_qa_async_offpolicy.webp)

### 收尾

无更多问题。Michael 感谢 Wentao 与 Bram；提醒一月仍会 **每周** 有场次，欢迎继续在 batch invariance / RL 方向协作。

![收尾讨论画面](slides/61_qa_closing_chat.webp)

---

## 26. 收束与 Get Involved

![Get involved](slides/55_get_involved.webp)

四条：

- **Contribute**：评论 / review PR，参与 RFC，找 good first issue  
- **Give Us Feedback**：录像邮件回复，或直接在投影片评论  
- **Join vLLM Developer Slack**  
- **Join Red Hat’s vLLM Mission**：招聘 vLLM Engineers  

![Thank you](slides/56_thank_you.webp)

Thank you 页四人署名：Michael Goin、Saša Zelenović、Wentao Ye、Bram Wasti。投影片文案 “see you in **two weeks**”；但一月实际是 **每周**——以主持人口播「这个月每周都有」与议程页为准，见勘误。

---

## 27. 工程经验

1. **先分清「采样随机」与「batch 非确定性」**：`temperature=0` + fixed seed **不能**消灭 continuous batching 带来的归约序变化。
2. **开启开关极简**：`VLLM_BATCH_INVARIANT=1`（beta）。用官方 `invariance_test` 看 **Logprob difference** 是否到 **0**。
3. **三个 kernel 一把抓**：RMSNorm / MatMul / Attention——生产路径上任何「随 shape 改 Split-K / tile」的优化都是嫌疑点。
4. **小 batch 的「快」可能买的是「不可复现」**：Split-K、自适应 tile 提升占用时，先问归约序是否冻结。
5. **Attention 用固定 split（例：256）**：不要让 L 增长自动改变切分策略；尾巴用短块接住即可。
6. **读百分比时看清分子分母**：v0.13 幻灯片里 DeepEP **5.3% throughput** 与 **4.4% TTFT** 是改进幅度；Whisper **~3×** 是相对 v0.12 的速度倍数；RL **2.4× slower** 是 bitwise 路径的墙钟代价——**三者不可串换**。
7. **RL 场景优先想「train-infer mismatch」**：若 KL 莫名抖动，先审计 sampler 与 trainer 是否同一套 forward kernel，而不是只加更大的 IS 校正。
8. **Bitwise ≠ 没有浮点**：exactness 指跨运行 / 跨框架 **比特级一致**，不是取消 IEEE 舍入。
9. **On-policy 演示 ≠ 异步生产**：博文同步 GSM8K demo 证明可行性；async off-policy 仍要靠 IS 等，batch invariance **不能替代** staleness 治理。
10. **贡献模型验证**：按 Issue **#27433** 跑脚本、更新文档，是目前最需要的社区帮助之一。
11. **升级 v0.13 前读 Breaking**：Attention backend 从环境变量迁到 **AttentionConfig / CLI**；PassConfig 重命名。
12. **PR Release Finder**：https://vllm.ai/pr-lookup —— 贡献者可快速定位「自己的代码从哪个 release 进的生产」。

---

## 28. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播 / ASR | 处理 |
| --- | --- | --- | --- |
| 场次时长 | ffprobe **3503.16 s** ≈ **58:23** | 描述约 58:24 | 以 ffprobe 为准 |
| 标题 | Intro to **batch invariant** in vLLM | ASR 常听成 batch and variance / environments | **以屏幕标题为准** |
| 主持 | **Saša Zelenović** | “Sasha” | 一致（昵称） |
| Wentao / Bram | 投影片名牌 | Wenttow / Win / Brown / Vasti | **以屏幕拼写为准** |
| GitHub stars 等 | **65K+** / **800+** PRs/mo / **500K++** GPUs / **2K+** / **10K+** Slack | 「60,000+」「over 2000」 | 以屏幕 **65K+** 等为准 |
| 架构数 | **>100 arches** | 偶发更夸张 | **以屏幕 >100 为准** |
| v0.13 规模 | **442** commits / **207** contributors / **61** new | 一致 | OK |
| DeepEP | **5.3%** throughput、**4.4%** TTFT | — | 改进幅度，非端到端 ×N |
| DeepGEMM | **10.7%** / **3.9%** TTFT | — | 同上 |
| group_topk | **2%** throughput | — | 同上 |
| Whisper | 屏幕 **~3x** vs v0.12.0 | “really large uplift” | 以屏幕 **~3×** 为准 |
| 演示 BS | **32**→480 正确；**8**→960 错误；Seed **42**；**4** GPU；**BF16** | 一致 | 以屏幕为准 |
| Logprob diff | **0.0000052527** vs **0.0000000000** | “difference equal to zero” | 以屏幕位数为准 |
| Env var | **`VLLM_BATCH_INVARIANT`** | “VM batch environment” | **以屏幕为准** |
| Attention split 例 | **256**；对比图 **250** vs **256/232** | “256” | 以屏幕为准 |
| RL 验证行 | **100 tokens match exactly**；Step **479**；Loss **-0.0016**；Reward **+0.975**；Samples **80** | — | 逐位抄自屏幕 |
| 速度行 | input **2458.55** toks/s；output **3770.77** toks/s | — | 以屏幕为准 |
| 曲线 Step 99 | kl **0.0663/0**；entropy **0.1135/0.0867**；reward **0.45/0.7** | “KL always 0” | 点旁数字以屏幕为准 |
| Relative 时间 | **38.2 min** vs **1.546 hr** | 博文 **2.4× slower** | 二者同量级；**慢的是墙钟**，不是 reward 倍率 |
| 字幕空白 ≥8s | 21:30–21:42 交接；31:46–31:54 翻页；35:45–35:57 等屏幕；37:41–37:50 开 RL；53:24–53:32 点名；57:45–57:57 等人 | — | **非** VAD 漏转；已核对 |
| Thank you 文案 | “see you in **two weeks**” | 一月 **每周** 一场 | **以一月每周日程 / 口播为准** |
| 专名 ASR | vLLM / TorchTitan / GRPO / PPO / KL / RMSNorm / Split-K / Mooncake / NIXL / EPLB / Blackwell / Qwen3 … | VLM、Torch Titan、PBO、kale、bashing variance… | 全文已按屏幕校正 |

---

## 29. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=sDLR9DvEFq4 |
| 官方投影片 | https://docs.google.com/presentation/d/1iaZkoyf2VDQFc3TB2DGld2MpZ-uLsVrXdtYWfT9hEBc |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| Batch Invariance 文档 | https://docs.vllm.ai/en/latest/features/batch_invariance/ |
| Issue #27433 | https://github.com/vllm-project/vllm/issues/27433 |
| Bitwise RL 博文 | https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html |
| Semantic Router Iris | https://blog.vllm.ai/2026/01/05/vllm-sr-iris.html |
| vLLM-Omni rc1 | https://github.com/vllm-project/vllm-omni/releases/tag/v0.12.0rc1 |
| PR Release Finder | https://vllm.ai/pr-lookup |
| Thinking Machines 博文 | https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ |
| vLLM GitHub | https://github.com/vllm-project/vllm |
| Slack | https://slack.vllm.ai |
| Office Hours 报名 | https://red.ht/office-hours |
| 活动 / 录像 | https://vllm.ai/events · https://vllm.ai/office-hours |

---

## 30. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:03 | 开场；介绍 Wentao / Bram / Michael；一月每周日程 |
| 00:03–00:06 | What is vLLM |
| 00:06–00:12 | Omni rc1、Semantic Router Iris、from-scratch 实现 |
| 00:12–00:21 | **v0.13.0** 详解；2000+ 贡献者；PR lookup |
| 00:21–00:35 | Batch invariance：现象、三原因、三 kernel、Issue #27433 |
| 00:35–00:37 | 中途提问约定；交接 Bram |
| 00:37–00:53 | RL：PPO/GRPO/IS、bitwise 实验、其它技巧与 next steps |
| 00:53–00:58 | Q&A（sequence masking、KL=0、exactness 含义、async off-policy）与收束 |

---

*整理说明：投影片文字与图表数字以官方 PDF/Google Slides 为准；口播细节来自 yt-dlp 英文自动字幕，并已按屏幕校正专名与数字。曲线点旁与终端截图像素级数字已抄入正文；未在屏幕标注的点位不编造。*
