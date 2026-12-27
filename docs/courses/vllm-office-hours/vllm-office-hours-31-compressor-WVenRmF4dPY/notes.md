# vLLM Office Hours #31｜vLLM and LLM Compressor Update（2025-08-28）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场与博客速览、**Michael Goin** 的近两周社区更新与 **vLLM v0.10.1** 发布解读，以及 **Brian Dellabetta**、**Kyle Sayers** 专题：**LLM Compressor v0.7**（**Transforms / QuIP / SpinQuant(R1&R2≈QuaRot)**、**NVFP4**、**非均匀量化**、**DeepSeek 风格 Block Quantization**）、路线图与全部问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #31] vLLM and LLM Compressor Update - August 28, 2025** |
| 视频 | https://www.youtube.com/watch?v=WVenRmF4dPY |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 30** 集） |
| 时长 | **约 54:58** |
| 场次 / 上传 | 场次 **August 28, 2025**；频道上传约 **2025-08-29**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080**（30 fps） |
| 主持 | **Saša Zelenović**（口播自报 AI developer marketing，Red Hat；字幕常写成 Sasha Zalanovich） |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Brian Dellabetta**（Sr. ML Engineer · Model Optimization · Chicago）、**Kyle Sayers**（Sr. ML Engineer · Model Optimization · Boston） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1bQq-qjzeaeo2XVO0Gw1a-FSuzzFJqNDorrIkZiceW8g)（导出 PDF **29** 页 → 本笔记 **1920×1080**） |
| LLM Compressor v0.7 博客 | https://developers.redhat.com/articles/2025/08/25/llm-compressor-070-release-recap |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro to vLLM Office Hours - vLLM Meetups, New Blogs, and more |
| 06:45 | About vLLM |
| 15:25 | vLLM Project Update: What's New in vLLM v0.10.1 |
| 22:15 | LLM Compressor Update |
| 46:27 | Q&A and Open Discussion |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Saša**→Sasha Zalanovich、**Goin**→Going、**LLM Compressor**→Alen/Elm/Allen Compressor、**QuIP**→quip/equip、**QuaRot**→carrot、**Hadamard**→hadomard、**NVFP4**→NVF4、**MXFP4**→MXSP4、**GPT-OSS**→Goss/GBTOSS、**Kimi K2**→Kimmy K2、**torchao**→torcho、**CUTLASS**→Cutless 等）。

**画面说明**：课件与现场画面均为完整 **1920×1080** 的 16:9 帧，现场画面右侧保留讲者摄像头条。问答期间共享画面停在 **Get involved**。QuIP 动画为连续多页（**17–21**），按页收录。

---

## 目录

1. [开场、嘉宾与 Meetup 预告](#1-开场嘉宾与-meetup-预告)
2. [Welcome 与 Meetup 预告](#2-welcome-与-meetup-预告)
3. [近两周博客速览](#3-近两周博客速览)
4. [What's new / Upcoming](#4-whats-new--upcoming)
5. [What is vLLM](#5-what-is-vllm)
6. [Red Hat 对 vLLM 的贡献版图](#6-red-hat-对-vllm-的贡献版图)
7. [DeepSeek-V3.1 Launch](#7-deepseek-v31-launch)
8. [社区项目：vLLM CLI](#8-社区项目vllm-cli)
9. [更多 Meetup](#9-更多-meetup)
10. [vLLM v0.10.1：Model Support 与 Engine Core](#10-vllm-v0101model-support-与-engine-core)
11. [v0.10.1：Hardware Performance](#11-v0101hardware-performance)
12. [v0.10.1：API / Frontend 与 V0 Deprecation](#12-v0101api--frontend-与-v0-deprecation)
13. [专题交接：LLM Compressor Release Update](#13-专题交接llm-compressor-release-update)
14. [llm-compressor v0.7 总览](#14-llm-compressor-v07-总览)
15. [Transforms：大思路与 Hadamard](#15-transforms大思路与-hadamard)
16. [QuIP：Weight-only 动画推导](#16-quipweight-only-动画推导)
17. [SpinQuant：R1–R4 与 v0.7 边界](#17-spinquantr1r4-与-v07-边界)
18. [上手代码：QuIPModifier / SpinQuantModifier](#18-上手代码quipmodifier--spinquantmodifier)
19. [Transforms 路线图](#19-transforms-路线图)
20. [其他更新：NVFP4、Block Quant、Mixed Precision](#20-其他更新nvfp4block-quantmixed-precision)
21. [Model Optimization 2025 路线图](#21-model-optimization-2025-路线图)
22. [Recap 与反馈问题](#22-recap-与反馈问题)
23. [Get involved](#23-get-involved)
24. [问答](#24-问答)
25. [工程经验](#25-工程经验)
26. [数字核对与口播勘误](#26-数字核对与口播勘误)
27. [本场关键链接速查](#27-本场关键链接速查)
28. [附录：本场时间线](#28-附录本场时间线)

---

## 1. 开场、嘉宾与 Meetup 预告

![标题页：Office Hours 31 与三位嘉宾](slides/01_title.webp)

**Saša** 开场：欢迎来到约第 **30** 场 Office Hours（口播 “30 session”；本系列约一年）。今日流程：

- **Michael Goin** 常规 **vLLM** 双周更新；
- **Brian Dellabetta**、**Kyle Sayers**（Red Hat **Model Optimization** 团队）讲 **LLM Compressor** 最新发布。

标题页三位嘉宾职务与幻灯一致：**Michael Goin**（Principal Software Engineer, Red Hat · vLLM Committer）、**Brian** / **Kyle**（均为 Sr. ML Engineer · Model Optimization Team）。Brian 口播自报芝加哥；Kyle 自报波士顿；团队约 **6** 人、即将 **7** 人。

---

## 2. Welcome 与 Meetup 预告

![Welcome：互动、录像、Meetup](slides/02_welcome.webp)

Housekeeping：

- 鼓励聊天互动；本场录像并直播（YouTube / X）。
- 录像会很快上 YouTube；幻灯已在聊天置顶。
- 跟进问题可去 **vLLM Developer Slack**。
- 口播补充：近一周亚洲 Meetup 很成功；北美两场——幻灯写明 **Meetups: Boston (9/18), Toronto (9/25)**（口播 Boston 曾听成 “980”，以屏幕为准）。Toronto 议程已定、注册页即将放出。Meetup 通常晚间约 **三小时**，有轻食，比 Office Hours 更深、更偏面对面交流。

点名来源：Munich（Michael）、California、India、Rio、San Diego、Ireland、Boston、Austin、China、Atlanta、Arlington 等；Jordan 是最近新加的国旗。

---

## 3. 近两周博客速览

![New vLLM blogs](slides/03_blogs.webp)

幻灯列出（均有 “Read here” 链接）：

| 条目 |
| --- |
| **LLM Compressor 0.7.0** release recap |
| How we leveraged **vLLM** to power GenAI applications at **LinkedIn** |
| How **Amazon** scaled **Rufus** with multi-node inference on **AWS Trainium** + vLLM |
| Optimizing generative AI models with **quantization** |
| **GLM-4.5** Meets vLLM: Built for Intelligent Agents |
| Introduction to **torch.compile** and How It Works with vLLM |
| Getting started with **llm-d** for distributed AI inference |

口播强调：LinkedIn / Amazon 生产案例、Red Hat AI Hugging Face 上已推一批量化模型；若目标模型不在仓库，可按量化博客用 **LLM Compressor** 自压；`torch.compile` 与 **llm-d** 文也是往期 Office Hours 的延伸阅读。

---

## 4. What's new / Upcoming

![近两周项目更新与预告场次](slides/04_whats_new.webp)

左侧 **vLLM Project Update**：

- **DeepSeek-V3.1**
- **vllm-cli**
- **More Meetups!**
- **vLLM 0.10.1**

右侧 **Upcoming**：

| 日期 | 场次 |
| --- | --- |
| **TODAY** | **LLM Compressor Update** |
| **Sept. 11** | **Intelligent Inference Scheduling** with vLLM and **llm-d** |
| **Sept. 25** | Deep dive into **Mamba and Hybrid Model Support** in vLLM |

---

## 5. What is vLLM

![About vLLM：安装与生态](slides/05_about_vllm.webp)

幻灯要点：

- 仓库：https://github.com/vllm-project/vllm
- 安装示例：`$ uv pip install vllm --torch-backend=auto`
- 服务示例：`$ vllm serve deepseek-ai/DeepSeek-R1-0528 -tp 8`
- 指标卡：**Millions of Downloads** · **>1000 Contributors** · **>20 Sponsors**
- 模型族示意：Llama / Granite / Gemma / Qwen / DeepSeek / Mistral
- 后端：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / CPU

口播补充：项目约 **两年半**；贡献者口播已到 **1400+** 量级（幻灯指标卡仍写 **>1000 Contributors**，以屏幕为准）。定位：开源模型 serving 的事实标准——离线推理与在线 API 一体。

![About vLLM：能力矩阵](slides/06_about_vllm_features.webp)

左侧：关键模型族、SOTA 推理加速研究、多样硬件（NVIDIA / AMD / Google TPU / AWS Neuron / Intel Gaudi·XPU / Huawei Ascend / x86·ARM CPU）。

右侧 **Full coverage**：

- Text、Multimodal、**Hybrid Attention**、Embeddings、Reward、Rerank
- Quantization：**INT8 / FP8 / INT4 / FP4 / KV Cache**
- **CUTLASS / Triton / torch.compile**
- Chunked Prefill、Prefix Caching、Multi LoRA、Speculative Decoding、Disaggregated Prefill
- Tool/Function Calling、Structured Outputs
- Tensor / Pipeline / Expert / Data Parallelism

口播强调：多模态与 Hybrid（含 linear attention、SSM/Mamba）、encoder-only embedding、RLHF 中推理占比升高；量化内核与系统级优化（chunked prefill、prefix cache、multi-LoRA）并存。

---

## 6. Red Hat 对 vLLM 的贡献版图

![Red Hat's vLLM contributions](slides/07_redhat_contributions.webp)

五大块：

| 方向 | 要点 |
| --- | --- |
| **Inference Kernels** | FP8/INT8 CUTLASS `scaled_mm`；W4A16 **Marlin / Machete**；2:4 W8A8 Sparse；MoE Grouped GEMM |
| **torch.compile** | Dynamo / Inductor；自定义 fusion（quantize ops、GEMM↔collective） |
| **Compression Integrations** | **llm-compressor**；**compressed-tensors**；W8A8 / GPTQ / AWQ / HQQ；量化模型仓；评测 |
| **System Overhead** | v0.6.0：MQLLM、Async Output；V1：AsyncLLM、EngineCore、TP/EP/DP |
| **Production Features** | Prometheus、Grafana、结构化输出 / tool calling / 新模型等开源集成 |

---

## 7. DeepSeek-V3.1 Launch

![DeepSeek-V3.1 Launch 与 recipe](slides/08_deepseek_v31.webp)

- Deployment recipe：https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3_1.html
- 幻灯嵌入 **@vllm_project** 宣布：Think / Non-Think 可按请求切换；多 GPU 扩展；适合 agents / tools / 快推理。

口播技术点：架构大体相近；量化 scale 改为 **unsigned 8-bit integer scale**（相对原先 FP32 scale），计算需对齐训练；混合 thinking / non-thinking；内核更快。Recipes 文档是「某模型 + 某硬件」推荐命令的社区真相源。

---

## 8. 社区项目：vLLM CLI

![Community Project: vLLM CLI](slides/09_vllm_cli.webp)

- https://github.com/Chen-zexi/vllm-cli
- 早期 TUI：跟踪多进程 vLLM、多 GPU 占用、磁盘模型、部署 profile/config——类似 recipes 的本地管理器。口播称体量不大，但实用。

---

## 9. 更多 Meetup

![More Meetups: Seoul, Shanghai, San Francisco](slides/10_meetups.webp)

幻灯：**Seoul, Shanghai, San Francisco**；并链一条 Rebellions 相关 X 帖。

口播：

- **首尔**：与 **Rebellions** 合办（硬件厂商，正在做 vLLM hardware plugin）；
- **上海**：**MetaX** 主办（同样在做 plugin）；还有 Ernie、Mooncake 等分享；
- **旧金山**：OpenAI + Ollama 合办、YC 办公室，主题 **GPT-OSS**。

---

## 10. vLLM v0.10.1：Model Support 与 Engine Core

![v0.10.1 Model Support / Engine Core](slides/11_v0101_model_engine.webp)

页眉指标卡（对照标签）：

> 🎉 **727 commits** from **245 contributors**, including **105 new contributors!** 🎉

**Model Support（摘录）**

- 新模型族：**GPT-OSS**（完整 tool calling + streaming，多 PR）、**Command-A-Vision**、**mBART**、**SmolLM3**（Transformers backend）
- VL：**Multimodal Eagle for Llama4**、**Step3**、**Gemma3n multimodal**、**MiniCPM-V 4.0**、HyperCLOVAX-SEED-Vision、**Emu3**、**Intern-S1**、**Prithvi**
- 增强：NemotronH、**GLM-4.5**、Granite FusedMoE、Ultravox Llama4/Gemma3、**V1 Mamba1 & Jamba**、Qwen3 EPLB / dual-chunk / **Eagle3**
- 架构：Encoder-only in **V1**、Transformers backend 扩 TP、PLaMo2 的 Mamba2 + TP/PP

**Engine Core（摘录）**

- **Full CUDA graph** + 分离 attention routines：**FlashAttention / FlashInfer / Cutlass MLA**
- 多 metadata builders、tree attention（实验）、FlexAttention encoder-only、FA3 **attention sink**、多 attention groups（KV sharing）
- Spec decode：N-gram + 单 KMP proposal；显式 **EAGLE3** 接口
- Model loader plugin、FusedMoe CustomOp、proxy rate limiting（bucket）
- 启动优化（禁 symbolic shapes 的 C++ 编译等）

口播重点：**GPT-OSS** 首次在 **main** 发版支持（含 **MXFP4**、Hopper/Blackwell/AMD）；**encoder-only** 已无需留在 V0；**piecewise CUDA graphs** → 正式 **full CUDA graph**，低延迟/小 batch/小模型收益大；FA3 attention sink 对 GPT-OSS 关键。

---

## 11. v0.10.1：Hardware Performance

![v0.10.1 Hardware Performance](slides/12_v0101_hardware.webp)

| 平台 | 要点 |
| --- | --- |
| **Hopper SM90** | CUTLASS FP8 GEMM tuning；**Machete** memory-bound 改进 |
| **Blackwell SM100** | **CutlassMLA** 默认；FlashInfer MoE FP8；FlashInfer TRT-LLM prefill attention |
| **Blackwell RTX SM120** | CUTLASS Block FP8；**NVFP4 GEMMs** |
| **AMD ROCm** | Qwen-VL FlashAttention；AITER HIP block quant；减 D2H；小 batch **1–4** 优化 |
| **通用** | Triton MRoPE；async TP for `scaled_mm`；FlashInfer metadata；Mamba2 减拷贝；RMSNorm Triton |
| **其它** | Guided decoding 吞吐；多模态 hasher / 异步加载；MoE expert sharding；`reshape_and_cache_flash`；GPT-OSS activation；RLHF weight loading；**Marlin** 加 **MXFP4 + bias**；ARM 无 BF16 修复；NixlConnector CPU transfer |

口播：Blackwell（B200/GB200）与 FlashInfer/TRT-LLM 内核投入大；Ampere（A100/3090+）可借 Marlin 跑 **MXFP4** weight-only，精度对齐、峰值未必 SOTA。Guided decoding 在高吞吐下曾有严重瓶颈，正在重架构并配合 V1 async scheduling。

---

## 12. v0.10.1：API / Frontend 与 V0 Deprecation

![v0.10.1 API & V0 Deprecation](slides/13_v0101_api_v0.webp)

**API & Frontend**：OpenAI 错误格式对齐、`tool_choice="required"` 空 tools 行为；**LLM.reward**；embedding 长输入 chunked；AsyncLLM abort 处理；多 API key；tuned config 路径；统计日志环境变量；multimodal cache；DeepGEMM E8M0；run-batch V1；HermesToolParser；多轮 benchmark；hybrid distributed + 多 API server 负载均衡；`request_id` 给外部 LB 等。

**V0 Deprecation（Important）**：

- `--task` → `--runner` / `--convert`
- 弃用 `--disable-log-requests`，改推 `--enable-log-requests`
- 重命名 `--expand-tools-even-if-tool-choice-none` → `--exclude-tools-when-tool-choice-none`
- 清理一批已弃用 API/参数

口播：OpenAI **Responses API** 随 GPT-OSS；离线 **reward** 接口配合 **verl / verifiers** 等 RL 库；预计约 **0.11** 可基本移除 V0，欢迎帮着删代码。

---

## 13. 专题交接：LLM Compressor Release Update

![Today's special topic](slides/14_special_topic.webp)

Michael 交接；Brian / Kyle 登场。议程口播：本季度主线 **Transforms**，外加 **非均匀量化**、**NVFP4**、**Block Quantization** 等。

---

## 14. llm-compressor v0.7 总览

![llm-compressor v0.7](slides/15_llm_compressor_v07.webp)

副标题：**Compress LLMs for performant use in vLLM**。

**What's new in v0.7**

- **Transforms**：**QuIP**；**SpinQuant R1 & R2**（a.k.a **QuaRot**）
- **NVFP4 & Non-uniform quantization**
- **Block Quantization**

右侧示意：`from llmcompressor.modifiers.transform import QuIPModifier, SpinQuantModifier`；流水线 **Model → Transforms → Quantization → Evaluation**。

**What's ahead**

- vLLM 内扩展 transforms：**SpinQuant R3 & R4**；**QuIP + fast Hadamard**
- **Comprehensive Benchmarking**

口播：Transforms 可与 **GPTQ / AWQ** 等既有 modifier 串联；目标是降低量化损失、无需（或少需）校准数据/大量算力；全面基准仍待 vLLM 侧 online rotation 落地后放大。

---

## 15. Transforms：大思路与 Hadamard

![Transforms: The big idea](slides/16_transforms_big_idea.webp)

**Computational Invariance in LLMs（SliceGPT）**

> We can apply **orthogonal-matrix transformations** to each weight matrix **without changing model output**.

**Choose a rotation to reduce outliers（QuIP, QuaRot）**

- **Hadamard** transform：±1 矩阵；列/行配对；**\(H_n H_n^{T} = n I_n\)**
- 右侧红白格子示意 ±1 结构
- 底部对比图：**Before QuaRot** 激活尖峰明显；**With QuaRot** 分布更接近正态（图例：Min/Max、1/99、25/75 percentile）。对比图展示的是 **Before QuaRot** 的激活尖峰，以及 **With QuaRot** 后更接近正态的分布。

五岁解释（口播）：\(2+5\) 可写成 \(2+1-1+5\)，结果不变——在量化前插入「可逆」变换，把 outlier 摊开，从而降低量化误差、最终输出仍可对齐。

---

## 16. QuIP：Weight-only 动画推导

Brian 用 Kyle 做的动画页逐步展开（**17→21**）：

![QuIP 起点：y = xW](slides/17_quip_y_equals_xw.webp)

线性层：\(y = xW\)（灰块 \(x\)、绿块 \(W\)）。

![插入正交 U、V](slides/18_quip_insert_uv.webp)

因 \(U^{T}U = I\)、\(V^{T}V = I\)：

\[
xW = x(U^{T} U)W(V^{T} V)
\]

![移括号并量化](slides/19_quip_quantize_formula.webp)

\[
xW \approx x U^{T}\,\mathrm{quantize}(U W V^{T})\, V
\]

![合并后的块视图](slides/20_quip_merged_blocks.webp)

块序列：\(x\) · \(U^{T}\) · \(UWV^{T}\) · \(V\)；量化的是旋转后的权重。

![Online vs Merged rotations](slides/21_quip_online_rotations.webp)

- **Merged Rotation**：把旋转**融进权重**（绿块 \(UWV^{T}\)），推理图几乎不变——「更新权重即可」。
- **Online Rotations**：对激活侧仍需在计算图里做 Hadamard（可用 **FWHT / Qutlass / Hadacore** 等快核）；口播称 QuIP 侧 online 部分要在 Torch hook 或 **vLLM** 内支持。

口播总结：任选 \(U\) / \(V\) / 两者；Hadamard 不必做稠密 GEMM；**merge 易、online 难**。

---

## 17. SpinQuant：R1–R4 与 v0.7 边界

![SpinQuant 架构图](slides/22_spinquant.webp)

![现场：Brian 讲解 SpinQuant（右侧摄像头条）](slides/33_live_spinquant_brian.webp)

论文图：https://arxiv.org/pdf/2405.16406

- **(a)** 全局：Embedding → Attention → FFN → Head；在块边界插入 \(R_1 / R_1^{-1}\)
- **(b)** Attention 内：\(R_1^{-1}\) 作用到 \(W_q,W_k,W_v\)；RoPE 后 **\(R_3\)**；V 支路 **\(R_2\)**；输出 \(R_2^{-1} W_o R_1\)
- **(c)** FFN 内：up/gate 侧 \(R_1^{-1}\)；Swish 后 **\(R_4\)**；down：\(R_4^{-1} W_{down} R_1\)

图例（对照屏幕色框）：

| 颜色/项 | 含义 | 本场状态 |
| --- | --- | --- |
| 紫框 **R1, R2** | **Mergeable rotations** | 绿标 **v0.7**（≈ QuaRot） |
| 蓝框 **R3, R4** | **Online rotations** | 红标 **Next Release** |
| 灰竖条 | KV cache / Activation quantization | 规划中 |

口播：不像 QuIP 那样「逐层打完就走」，SpinQuant/QuaRot 把**同一旋转**按计算不变性穿进整网，使非线性算子落在「未旋转空间」。**R1/R2** 可 merge，模型仍可用原 Transformers/vLLM 路径；**R3/R4** 需 online（Kyle 已大量推进 vLLM 侧）。Brian 在约 **33:32** 征求 mid-talk 问题后交给 Kyle。

---

## 18. 上手代码：QuIPModifier / SpinQuantModifier

![Getting Started with Transforms](slides/23_getting_started_code.webp)

核心思路：在原有 quantization recipe **前面**加 transform modifier；`oneshot(..., pipeline="datafree")`——**无需校准数据集**。

屏幕上的示例代码：

```python
from transformers import AutoModelForCausalLM
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform import QuIPModifier

# Select model and load it.
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype="auto")

# Configure the quantization algorithm to run.
# * apply quip-style transforms to model in order to make quantization easier
# * quantize the weights to 4 bit with a group size 128
recipe = [
    QuIPModifier(transform_type="random-hadamard", targets="Linear"),
    QuantizationModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
]

# 红框另示：SpinQuantModifier(rotations=["R1", "R2"], transform_type="hadamard"),

# Apply algorithms.
oneshot(model=model, recipe=recipe, pipeline="datafree")
```

屏幕红框里可读到：`SpinQuantModifier(rotations=["R1", "R2"], transform_type="hadamard"),`——与 `QuIPModifier` 并列示范，按需选用其一写入 recipe。

Kyle：部分旋转 fuse、部分留作 online；后续会扩展 attention 上的旋转以利于 **attention quantization**。博客同页脚：https://developers.redhat.com/articles/2025/08/25/llm-compressor-070-release-recap

---

## 19. Transforms 路线图

![Transforms Road Map](slides/24_transforms_roadmap.webp)

| 阶段 | 内容 |
| --- | --- |
| **New Features** | Transform config / data model；经 **oneshot** 作用于 HF 模型（**merged** into weights；**online** as hooks）；序列化进 **compressed-tensors** |
| **In progress / Up Next** | vLLM 内 online rotations（**Fast and Fused Hadamard**）；transformed attention / **KV cache** quantization；更多评测与指南 |
| **Later in 2025** | **Learned R1 & R2** for SpinQuant（via **axolotl** integration） |

口播：已见很强的 accuracy recovery，也见过个别模型变差——接下来几周要摸清适用边界，欢迎社区在各自架构上跑 SpinQuant/QuIP 并反馈；学习旋转（梯度/约束梯度、缩小 Hadamard）与 **FTPQuant / FlatQuant** 等方向一致。

---

## 20. 其他更新：NVFP4、Block Quant、Mixed Precision

![Other Updates, NvFP4, Block Quantization](slides/25_nvfp4_block_mixed.webp)

**New Features**

- **NvFP4 MoE support**
- **Mixed-precision quantization（vllm 0.10.1）**；Mixed-precision MoE on the way
- **Deepseek-style block quantization**
- Docs and user guides（求反馈）

右侧橙色标注（点旁印出的数字照抄）：

> **0.6285 → 0.6914** ← **(GSM8K)**

屏幕 `quantization_config` 结构：

- **group_0**：`"format": "nvfp4-pack-quantized"`，targets 覆盖 `mlp.gate_proj` / `mlp.up_proj` 与 `self_attn.{q,k,v,o}_proj`；
- **group_1**：`"format": "float-quantized"`，targets **`re:.*mlp.down_proj.*`**；
- 顶层 **`"format": "mixed-precision"`**。

口播解读：多数层打到 **NVFP4**，Llama 类 **down_proj** 等敏感层留更高精度（例：**FP8**），可在极低比特下保住精度、提吞吐降延迟。另支持 DeepSeek 式 **block quantization**。

---

## 21. Model Optimization 2025 路线图

![Model Optimization Roadmap for 2025](slides/26_opt_roadmap_2025.webp)

![现场：Kyle 讲 2025 路线图（右侧摄像头条）](slides/34_live_roadmap_kyle.webp)

频道标签：**#sig-quantization**

1. **Transforms**：learned / small Hadamard；Hadamard kernel 加速；跨架构基准  
2. **Expanding KV Cache and Attention Quantization**：更多策略与数据类型  
3. **Non-uniform Quantization Recipes**：更灵活 recipe；**weight / activation sensitivity analysis tool**  
4. **Expanded Support for Larger Models**：**Disk offloading（1T Kimi K2）**；**Multi-GPU quantization / parallel compression**  
5. **MxFP4 Quantized Models and Kernels**

口播：万亿参量（**Kimi K2**、大 Llama 4）已从 CPU offload 走向 **disk offloading**；**MXFP4** 的量化与内核（相对 NVFP4）仍是兴趣点与短板。

---

## 22. Recap 与反馈问题

![Model Optimization Recap](slides/27_recap_feedback.webp)

- Transforms 已可实验（**QuIP, SpinQuant**）
- 已加 **NvFP4**、**block quantization**、**mixed precision**
- 未来重点：**Transforms, Mixed Precision, Large Models**

反馈三问：你最兴奋的优化技术？量化模型用例？现有能力哪里要改进？

---

## 23. Get involved

![Get involved with the vLLM Community](slides/28_get_involved.webp)

- 贡献：评论/审 PR、RFC、good first issue  
- 反馈：录像邮件回复，或直接评本页  
- 加入 **vLLM Developer Slack**  
- 加入 Red Hat 的 vLLM 使命（招人）

---

## 24. 问答

问答阶段共享画面停在 **Get involved**，右侧保留摄像头条。

![Q&A：Kyle 在 Get involved 页](slides/29_qa_get_involved_kyle.webp)

![Q&A：Michael + Kyle](slides/30_qa_get_involved_michael_kyle.webp)

![Q&A：Kyle；聊天有人要幻灯](slides/31_qa_get_involved_kyle_chat.webp)

![Q&A：Michael 回答](slides/32_qa_get_involved_michael.webp)

### Q1. 社区可贡献什么？（Michael → Kyle）

- **模型定义**：HF 定义不一定利于量化（例：**GPT-OSS**），改定义/适配是贡献点。  
- **用法与评测**：量化 → eval → 发结果，能标出短板与亮点。

### Q2. 有人在用 LLM Compressor 吗？FP4 / MXFP4？

- Hugging Face 上 **FP4** 模型增多；大家追求更低比特，团队在做精度恢复。  
- **MXFP4** 兴趣大；Michael：等 AMD 等把更好 MXFP4 内核上游进 vLLM——目前偏 **Triton** 与 CUDA weight-only，**kernel 仍是瓶颈**；也提到需先把 **FP8 attention** 做得更强，再谈更激进 attention 量化（口播提及 Roberto 等对 MXFP4 attention 的推动）。

### Q3. Dong：LLM Compressor 与 **torchao** 有何不同？

Michael 归纳：

| | **torchao** | **LLM Compressor** |
| --- | --- | --- |
| 重心 | 常绑 runtime + 压缩，偏 **PyTorch 内原生跑** | **提前**产出准确、磁盘更小的 checkpoint |
| 部署 | 更偏在线/就地量化 + 自带内核 | 压缩一次，交给 **vLLM** 等框架用自有内核规模化 serving |
| 目标 | 多能力捆绑 | **准确的 SOTA 压缩**，行为对齐 dense |

Kyle：生产里要「部署后行为与 dense 一致」，并大量跑 eval 验证。

### Q4. Adit：CUTLASS vs Triton 性能？

Michael：

- **消费级 GPU** 差距往往不大；**数据中心**（**H100 / H200 / B200**）若该用 CUTLASS 却只用 Triton，可能「桌上留一半性能」。  
- CUTLASS 主攻 **GEMM**，不适合拿来加速 RMSNorm/LayerNorm；编译重。  
- 期待更 Pythonic 的 **CuTe DSL**（类 Triton 体验、CUTLASS 级性能）。  
- vLLM 用力顺序：**PyTorch → torch.compile → 自定义 Triton →（关键瓶颈/明显 GEMM）CUTLASS**。

### 收束

约满点结束；聊天有人要幻灯（已 pinned）。感谢参与 vLLM / LLM Compressor；提醒 Meetup。

---

## 25. 工程经验

1. **Transforms 是「量化前处理」**：用正交/Hadamard 旋转摊平 outlier，再接 W4A16 / NVFP4 等；可与 GPTQ/AWQ 串联；v0.7 的 **datafree oneshot** 降低校准门槛。  
2. **分清 Mergeable vs Online**：R1/R2（及融进权重的旋转）易落地；R3/R4、激活侧 online Hadamard 依赖 **vLLM 快核**——选方案时先看推理栈是否已支持。  
3. **非均匀 / 混合精度是低比特救命稻草**：示例把多数层打 **nvfp4-pack-quantized**，**down_proj** 留更高精度，屏幕 **GSM8K 0.6285→0.6914**。先做敏感层分析，再写 `config_groups`。  
4. **压缩工具 ≠ 推理运行时**：**LLM Compressor** 出可信 checkpoint；**vLLM** 负责内核与调度。与 **torchao** 等「PyTorch 内一站式」路径目标不同。  
5. **内核层级决定天花板**：消费卡上 Triton 常够用；H100/H200/B200 上关键 GEMM 值得上 CUTLASS；MXFP4 等格式「算法就绪、内核未齐」时不要过早承诺吞吐。  
6. **超大模型量化流水线**：CPU offload → **disk offload**（如 **1T Kimi K2**）→ **多 GPU 并行压缩**；与 serving 侧 multi-node 是不同阶段的工程。  
7. **社区反馈即产品输入**：发量化+eval 结果、补模型定义、试用 SpinQuant/QuIP 并报告「变好/变差」的架构，都直接喂进 `#sig-quantization` 路线图。  
8. **版本耦合**：混合精度标注依赖 **vLLM 0.10.1**；Full CUDA Graphs、Marlin MXFP4、Blackwell NVFP4 GEMM 等与 compressor 产出格式要一起规划升级。

---

## 26. 数字核对与口播勘误

### 屏幕数字

| 位置 | 屏幕原文 | 笔记用法 |
| --- | --- | --- |
| v0.10.1 页眉 | **727** commits / **245** contributors / **105** new contributors | 照抄；口播「700+」「一百多新贡献者」与之对齐 |
| About vLLM 指标卡 | **>1000 Contributors**（另有 Millions of Downloads、>20 Sponsors） | 照抄指标卡；口播「1400+」作口头进展，不改幻灯数字 |
| 页 25 橙色标注 | **0.6285 → 0.6914 (GSM8K)** | 照抄进正文 |
| 页 25 JSON | `nvfp4-pack-quantized` / `float-quantized` / `mixed-precision`；down_proj 单独一组 | 以屏幕为准 |
| 页 22 图例 | R1/R2 = **v0.7**；R3/R4 = **Next Release** | 对照色框标签 |
| Meetup | 幻灯 **Boston (9/18), Toronto (9/25)** | 口播 “980” 视为口误/ASR，以屏幕为准 |


### 口播 / ASR 勘误（专名以屏幕为准）

| ASR / 口误常见形态 | 正确 |
| --- | --- |
| VLM / BLM / ELM | **vLLM** |
| Sasha Zalanovich | **Saša Zelenović** |
| Going | **Goin** |
| Alen / Elm / Allen / Aaron Compressor | **LLM Compressor** |
| quip / equip | **QuIP** |
| carrot / car carrot / Qua rot | **QuaRot** |
| Spin quant | **SpinQuant** |
| hadomard / hatamard / Howard | **Hadamard** |
| NVF4 / MVFP4 / MVFPv4 | **NVFP4** |
| MXSP4 | **MXFP4** |
| Goss / GBTOSS / GPD OSS / GMT OSS | **GPT-OSS** |
| Kimmy K2 | **Kimi K2** |
| torcho / Torch.io | **torchao** |
| Cutless / CUDAS / cut list | **CUTLASS** |
| LMD / LLMD | **llm-d** |
| 980（Boston） | 幻灯 **9/18** |
| metro programming | **metaprogramming**（谈 CuTe/CUTLASS） |
| through a web hook | **hook**（Torch hook） |

页 23 红框单独写出 `SpinQuantModifier(rotations=["R1", "R2"], transform_type="hadamard"),`，位于 `recipe` 列表下方，作为与 `QuIPModifier` 二选一的示范。

---

## 27. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=WVenRmF4dPY |
| 官方幻灯 | https://docs.google.com/presentation/d/1bQq-qjzeaeo2XVO0Gw1a-FSuzzFJqNDorrIkZiceW8g |
| vLLM | https://github.com/vllm-project/vllm |
| LLM Compressor | https://github.com/vllm-project/llm-compressor |
| v0.7 发布回顾博客 | https://developers.redhat.com/articles/2025/08/25/llm-compressor-070-release-recap |
| DeepSeek-V3.1 recipe | https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3_1.html |
| vllm-cli | https://github.com/Chen-zexi/vllm-cli |
| SpinQuant 论文 PDF | https://arxiv.org/pdf/2405.16406 |
| 报名 Office Hours | https://red.ht/office-hours |

---

## 28. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–06:45 | 开场、Welcome、博客、What's new |
| 06:45–15:25 | About vLLM、Red Hat 贡献、DeepSeek-V3.1、vLLM CLI、Meetups |
| 15:25–22:15 | **vLLM v0.10.1** 详解 |
| 22:15–33:30 | Brian：Transforms 大思路、QuIP 动画、SpinQuant |
| 33:30–34:10 | Mid-talk 提问间隙 → Kyle |
| 34:10–46:27 | Kyle：代码上手、路线图、NVFP4/混合精度/Block Quant、2025 roadmap、Recap |
| 46:27–54:58 | Q&A（贡献点、FP4/MXFP4、vs torchao、CUTLASS vs Triton）与收束 |

---

*笔记完。*
