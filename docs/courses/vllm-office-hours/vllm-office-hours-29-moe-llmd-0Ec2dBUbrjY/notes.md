# vLLM Office Hours #29｜Scaling MoE with llm-d（2025-07-31）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Michael Goin** 的近两周社区更新（**v0.9.2** / **v0.10.0**），以及 **Tyler Michael Smith**、**Robert Shaw**、**Clayton Coleman** 专题：**Scaling MoE with llm-d**（稀疏 MoE、**DP+EP**、**DeepEP** / **PPLX**、**DeepGEMM**、模块化 kernel、**EPLB**、**P/D Disaggregation**、**llm-d** 三条 well-lit paths），连同 **wide-ep-lws** 现场 demo 与问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答 / demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #29] Scaling MoE with llm-d** |
| 视频 | https://www.youtube.com/watch?v=0Ec2dBUbrjY |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 32** 集） |
| 时长 | **约 62:27** |
| 场次 / 上传 | 视频描述指向 **Scaling MoE with llm-d**；频道上传约 **2025-08-01**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080**（30 fps） |
| 社区更新 | **Michael Goin**（幻灯：**Principal Software Engineer, Red Hat** · **vLLM Committer**） |
| 专题主讲 | **Robert Shaw**（**Director of Engineering, Red Hat** · **vLLM Committer**）；**Tyler Michael Smith**（幻灯封面：**Chief Architect - Inference Engineering, Red Hat** · **vLLM Committer**；致谢页写作 **Member of Technical Staff, Red Hat**）；**Clayton Coleman**（**Distinguished Engineer, Google**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1NOrUVZNkcKHom5ih5uqqOSrV4Vi8KZRN8LYaAeADX80)（导出 PDF **56** 页 → 本笔记主 deck **1920×1080**） |
| llm-d | https://github.com/llm-d/llm-d |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Bi-weekly vLLM project update (v0.9.2 and v0.10.0) |
| 14:30 | Scaling MoE models with llm-d |
| 55:40 | Q&A + Discussion |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Goin**→Goen、**llm-d**→LMD/LLMD、**DeepEP**→DBP/DPP、**NIXL**→Nixel/Nickel、**nvshmem**→NVME、**Qwen**→Quen/Quinn、**Mixtral**→mixed role、**FusedMoE**→fuse、**EPLB**→EPLB、**P/D**→pre-filled decode、**Envoy**→envoy、**WASM**→WM/Wom、**scorers**→Goulers 等）。

**画面说明**：Office Hours 主 deck 取自官方 Google Slides 导出 PDF 后统一到 **1920×1080** 的完整 16:9 帧。Demo / 问答现场画面取自源视频 **1920×1080** 全幅帧（右侧保留讲者 / 参会者摄像头条，未左右裁窄）。问答时主画面多在讲者特写或仍停留在 demo 终端。

---

## 目录

1. [开场与 What’s New 总览](#1-开场与-whats-new-总览)
2. [Welcome 与互动规则](#2-welcome-与互动规则)
3. [What is vLLM](#3-what-is-vllm)
4. [Red Hat 对 vLLM 的贡献与近期博客](#4-red-hat-对-vllm-的贡献与近期博客)
5. [vLLM v0.9.2](#5-vllm-v092)
6. [vLLM v0.10.0](#6-vllm-v0100)
7. [专题交接：Scaling MoE with llm-d](#7-专题交接scaling-moe-with-llm-d)
8. [DeepSeek 模型能力版图](#8-deepseek-模型能力版图)
9. [MoE 概览与 Forward Workflow](#9-moe-概览与-forward-workflow)
10. [Dense MoE → Sparse MoE](#10-dense-moe--sparse-moe)
11. [三大关键变化：DP+EP / 通信 / EPLB](#11-三大关键变化dpep--通信--eplb)
12. [Dispatch/Combine：DeepEP 与 PPLX](#12-dispatchcombinedeepep-与-pplx)
13. [专家 GEMM：DeepGEMM / CUTLASS / Triton](#13-专家-gemmdeepgemm--cutlass--triton)
14. [Modular Kernel Framework](#14-modular-kernel-framework)
15. [EPLB](#15-eplb)
16. [P/D Disaggregation（vLLM + NIXL）](#16-pd-disaggregationvllm--nixl)
17. [Wide EP Well-Lit Path 与后续工作](#17-wide-ep-well-lit-path-与后续工作)
18. [llm-d：生产化与三条 Well-Lit Paths](#18-llm-d生产化与三条-well-lit-paths)
19. [现场 Demo：wide-ep-lws + benchmark + GSM8K](#19-现场-demowide-ep-lws--benchmark--gsm8k)
20. [问答](#20-问答)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)
24. [附录：本场时间线](#24-附录本场时间线)

---

## 1. 开场与 What’s New 总览

![标题页：Office Hours 29 与四位嘉宾](slides/01_title.webp)

**Michael Goin** 开场：自上次 Office Hours 以来，vLLM 发布了 **v0.9.2** 与 **v0.10.0**。幻灯「What’s new in the past two weeks」要点：

![近两周更新与即将到来的 Office Hours](slides/03_whats_new.webp)

- **vLLM 0.9.2 + 0.10.0**
  - **93** 位新贡献者（口播：一个月内 **over 93 new contributors**）
  - **NVIDIA Blackwell** 性能
  - **Startup time** 改善（cold / warm，服务自动扩缩）
  - **Expert-Parallel Load Balancer（EPLB）**
  - 初始 **Responses API** endpoint
- **Upcoming**
  - **[TODAY] Scaling MoE with llm-d**
  - **[Aug. 14] Hybrid Memory Allocator Architecture in vLLM**
  - **[July 24]** 征集议题

口播补充：本场嘉宾 **Rob / Tyler / Clayton** 随后讲 **llm-d**；下期 Hybrid Memory Allocator 对「非均匀注意力 / 非纯 global attention」架构很关键。

---

## 2. Welcome 与互动规则

![Welcome 与直播渠道](slides/02_welcome.webp)

幻灯 housekeeping：

- 保持互动：可发言、用聊天
- 录像并直播；录像上 YouTube；跟进问题去 **vLLM Developer Slack**
- 分享直播：YouTube / X
- **August Meetups**：**Seoul（8/19）**、**Jakarta（8/21）**

---

## 3. What is vLLM

![About vLLM：安装与生态数字](slides/04_about_vllm_github.webp)

幻灯要点：

- 仓库：https://github.com/vllm-project/vllm
- 安装示例：`$ uv pip install vllm --torch-backend=auto`
- 服务示例：`$ vllm serve deepseek-ai/DeepSeek-R1-0528 -tp 8`
- 标语：**Millions of Downloads** · **>1000 Contributors** · **>20 Sponsors**
- 模型族：Llama / Granite / Gemma / Qwen / DeepSeek / Mistral
- 后端：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / CPU

![About vLLM：功能覆盖](slides/05_about_vllm_features.webp)

**Fast and easy** 侧：全关键模型族、SOTA 加速研究、多样硬件（NVIDIA / AMD / Google TPU / AWS Neuron / Intel Gaudi·XPU / Huawei Ascend / x86·ARM CPU）。

**Full coverage** 侧：Text / Multimodal / Hybrid Attention / Embeddings / Reward / Rerank；量化 **INT8 / FP8 / INT4 / FP4 / KV Cache**；**CUTLASS / Triton / torch.compile**；**Chunked Prefill / Prefix Caching / Multi LoRA / Speculative Decoding / Disaggregated Prefill**；Tool·Function Calling / Structured Outputs。

口播强调：不只文本 LLM，还有多模态、hybrid attention、embedding / reward / rerank；系统级优化（disagg prefill、chunked prefill、prefix caching）与应用级（tool calling、structured outputs）齐头并进；可跨卡、跨节点做 **TP / PP / EP / DP** 与 disagg。

---

## 4. Red Hat 对 vLLM 的贡献与近期博客

![Red Hat’s vLLM contributions](slides/06_redhat_contributions.webp)

三大块（幻灯）：

1. **Inference Kernels**：FP8/INT8 CUTLASS `scaled_mm`；W4A16 Marlin / Machete；2:4 W8A8 Sparse；MoE 相关等  
2. **torch.compile**：Dynamo / Inductor；自定义 fusion（含 quantize ops）  
3. **Compression Integrations**：**llm-compressor**、**compressed-tensors**；W8A8 / GPTQ / AWQ / HQQ；量化模型仓与评测  

口播：Michael / Tyler / Rob 来自原 **Neural Magic**，现 Red Hat，均为 **vLLM committer**。

![New vLLM blogs](slides/07_new_blogs.webp)

三篇博客（幻灯标题）：

1. **Ollama or vLLM?** —— 本地开发 vs 生产扩缩  
2. **Fly Eagle(3) fly** —— **Eagle 3** speculative decoding，幻灯写 **up to 2.5X**  
3. **Integrate vLLM on macOS/iOS** —— OpenAI API 风格客户端（SwiftOpenAI / MacPaw）

---

## 5. vLLM v0.9.2

幻灯横幅：**452 commits from 167 contributors, including 31 new contributors!**

![v0.9.2：Engine Core 与 Hardware](slides/08_v092_engine_hw.webp)

**Engine Core**（节选）：

- V1：**Priority Scheduling**（#19057）、embedding models（#16188）、**Mamba2**（#19327）
- **Full CUDA-Graph** 可用于 **FlashAttention3（FA3）** 与 **FlashMLA**，含 prefix-caching（#20301 等）
- **FlexAttention**：任意 head size，甚至 **FP32** fallback

**Hardware & Performance**：

- **NVIDIA Blackwell**
  - **SM120**：CUTLASS W8A8/FP8 等（RTX Blackwell / 5090 / RTX 6000 Pro 等桌面卡）
  - **SM100**：block-scaled-group GEMM、INT8/FP8、DeepGEMM、MoE activation-chunking 等

![v0.9.2：Large-Scale Serving 与 API](slides/09_v092_serving_api.webp)

**Large-Scale Serving**：

- **EPLB** 合入（#18343 等）
- Disaggregated serving 增强（避免 P 侧块滞留、toy proxy 处理 `/chat/completions` 等）
- Native **xPyD** P2P **NCCL** transport 等

**API · CLI · Frontend**：

- 降低 api_key / x_request_id middleware 开销
- 新 OpenAI 兼容：`/v1/audio/translations`，改进 transcriptions
- Compilation config / `-O` 更灵活的点分表达式（口播）

口播另提：**NVFP4** 经 **compressed-tensors**；音频模型（如 Voxtral）相关可用性。

---

## 6. vLLM v0.10.0

幻灯横幅：**308 commits from 168 contributors, including 62 new contributors!**

![v0.10.0：清理 V0 与 Engine / Models](slides/10_v0100_engine_models.webp)

- **开始清理 V0**：移除 V0 CPU/XPU/TPU/HPU（#20412）、long context LoRA、Prompt Adapters、BlockSparse Attention、V0 Spec Decode 等  
- **Experimental async scheduling**（`--async-scheduling`）：重叠 engine core scheduling 与 GPU runner（#19970）；口播：spec decode 等尚未全覆盖  
- V1：backend-agnostic **local attention**（#21093）、MLA FlashInfer ragged prefill 等  
- 新模型族含 **Llama 4 + EAGLE** 等  

![v0.10.0：Hardware 与 Quantization](slides/11_v0100_hw_quant.webp)

**Hardwares & Performance**：Blackwell/SM100 继续（CUTLASS block scaled group GEMM、FP8 groupGEMM、DeepGEMM、FlashInfer MoE blockscale FP8、CUDNN MLA prefill、Triton Fused MoE FP8 E=16 on B200 等）；**PyTorch 2.7.1**；**FlashInfer v0.2.8rc1**。

口播点名两项提速：

- 前端 API server **microbatch tokenization**（prefill 很重、小模型被 server 拖垮时很有感）
- DeepSeek 相关 **fused kernel**（口播：提升 unexpectedly large）

**Quantization**：

- **MXFP4 for MoE**（#17888）；BNB 扩到 Mixtral 等更多 MoE  
- TPU **FP8 KV cache**；BatchedTritonExperts FP8；per-token group quant 的 Triton → CUDA 路径（DeepSeek / Qwen3 block FP8）  
- 本版合入 **Responses API**（agents 方向）

另：口播提到 **elastic expert parallelism** 初版合入，后续会大力推进。

---

## 7. 专题交接：Scaling MoE with llm-d

![Today’s special topic](slides/12_special_topic_moe_llmd.webp)

副标题（屏幕）：*Enabling expert-parallel MoE with vLLM and llm-d: efficient prefill/decode disaggregation and early lessons from real-world deployments.*

三位专题嘉宾：**Robert Shaw**、**Tyler Michael Smith**、**Clayton Coleman**。

---

## 8. DeepSeek 模型能力版图

![DeepSeek Model Support in vLLM](slides/13_deepseek_model_support.webp)

Tyler 开场：今天围绕 DeepSeek 风格（与 **Qwen / Kimi** 等有大量重叠）在 vLLM 中的支持，以及 **llm-d**。

幻灯四条，本场 **Focus**：

1. Attention：**Multi-Latent Attention（MLA）**
2. MoE：**Sparse Mixture of Experts** ← **Focus of Today**
3. Spec Decode：**Multi-Token Prediction（MTP）**
4. Disaggregation：**Prefill Decode Separation** ← **Focus of Today**

口播：MLA 把 attention 的 compute/memory 比推向更利 compute；稀疏专家数量远多于旧式 MoE；模型自带 MTP；官方部署范式含 **P/D disaggregation**。

---

## 9. MoE 概览与 Forward Workflow

![Mixture of Experts Overview](slides/14_moe_overview.webp)

口播定义：用稀疏 FFN/MLP 替换稠密 FFN。每个 token 出 attention 后进 **router**，得到 **top-k ids + top-k weights**，送到若干 **expert**（线性变换），按权重合成，并常与 **shared expert** 相加。

量级举例（口播）：专家总数可到 **256 / 384**；DeepSeek V3 约 **top-k = 8**。同类模型：**DeepSeek V3 / R1**、Llama 4 系列、Qwen3 系列、Kimi K2 等。

![MoE Forward Workflow](slides/15_moe_forward_workflow.webp)

流程：Attention → **Gate/Router** → expert-wise MLP → 按 expert weights 求和 → + shared expert → 下一层。

---

## 10. Dense MoE → Sparse MoE

![Dense MoE Approach](slides/16_dense_moe_approach.webp)

![Dense MoE Kernel](slides/17_dense_moe_kernel.webp)

![Dense MoE Kernel 要点](slides/18_dense_moe_kernel_bullets.webp)

早期「相对稠密」的 MoE（口播举 **Megablocks**、早期 **Mixtral** 风格）：专家数少（例：**3 experts, top-k=1**），适合 **permute →（batched / sparse）GEMM → combine**。vLLM 曾用单一 **FusedMoE** kernel，并用 **TP** 切 **intermediate_size**（column + row parallel）：

- **+** 实现与调参简单  
- **−** 不易扩到 **multi-node**  
- **?** 对 expert imbalance 尚可  

![Dense MoE -> Sparse MoE 消融图](slides/19_dense_to_sparse_moe.webp)

幻灯引用 **DeepSeekMoE（Jan 2024）** Figure 3。图例四组（屏幕）：

- 蓝：**0 shared + 2/16 routed（GShard）**
- 黄：**1 shared + 1/15（+ shared expert isolation）**
- 绿：**1 shared + 3/31（+ fine-grained segmentation）**
- 橙：**1 shared + 7/63（+ finer segmentation）**

**柱顶没有印数字**；页脚结论：在相同参数量与激活参数量下，**fine-grained expert segmentation** 与 **shared expert isolation** 都提升整体表现。指标轴含 HellaSwag / PIQA / ARC-easy / ARC-challenge / TriviaQA / NaturalQuestions。

![Problems with FusedMoE for Sparse Experts](slides/20_problems_fusedmoe_sparse.webp)

屏幕要点：

- Intermediate size 很小：**2048**
- 专家极多（例 **256**）→ 每 expert 问题规模小 → kernel 效率差  
- 内存足迹大，必须 **scale out / inter-node**  
- 口播补充：TP 每层两次 **all-reduce**，带宽重，且 **每个 token 牵涉所有 GPU**；对 **MLA**，TP 还会 **复制 KV cache**，更推动 **DP attention**

---

## 11. 三大关键变化：DP+EP / 通信 / EPLB

![Three Key Changes](slides/21_three_key_changes.webp)

1. **Tensor Parallel → Attention Data Parallel + Expert Parallel**  
2. **Expert Parallel Communication + Computation Enhancements**  
3. **Expert Parallel Load Balancing + Communication Overlap**

![TP -> DP + EP](slides/22_tp_to_dp_ep.webp)

口播：每张 GPU 一个 **DP rank**，attention 侧做 **request-level** 并行 / 自有 paged attention；attention 与 MoE 之间把 token 从「按请求分布」切到「按 expert 分布」。

![EP Kernel Workflow](slides/23_ep_kernel_workflow.webp)

**Dispatch**（按 top-k ids 发送）→ Experts → **Combine**（按 ids/weights 归约回下一层 attention）。稀疏好处：每个 token 大约只涉及 **top-k（约 8）** 张 GPU（再加源侧），而不是全集群。

---

## 12. Dispatch/Combine：DeepEP 与 PPLX

![Dispatch/Combine: DeepEP](slides/24_dispatch_combine_deepep.webp)

**DeepEP**（DeepSeek 开源周）：基于 **nvshmem**

- Intra-node：**NVLink** dispatch  
- Inter-node：**GPUDirect-RDMA**  
- 两模式：  
  - **Normal（prefill）**：contiguous buffer，动态 per-expert token 数  
  - **Low latency（decode）**：静态 buffer + max tokens/expert；利 **CUDA Graphs**；若拿去硬跑大 prefill 内存会爆  

![Dispatch/Combine: PPLX](slides/25_dispatch_combine_pplx.webp)

**PPLX**（Perplexity）：同样 nvshmem；更可移植（NVLink / CX-7 / EFA 等）；**Single Mode** 且 **CUDAGraph Compatible**。口播：DeepEP 倾向 **每节点恰好 8 GPU** 的极致路径；PPLX 更省运维，对 **chunked prefill** 更友好。

![Both PPLX/DeepEP are Useful](slides/26_pplx_deepep_useful.webp)

屏幕印出的延迟数字（**128 TOKENS PER GPU**）：

**左：SINGLE-NODE EP8（NVLINK）—— PPLX 更优**

| 项 | 数值 |
| --- | --- |
| pplx Dispatch (NVLINK) | **83.6 ± 1.0 µs** |
| DeepEP Dispatch | **163.0 µs** |
| pplx Combine (NVLINK) | **162.5 ± 0.6 µs** |
| DeepEP Combine | **318.0 µs** |
| Torch AtA | **699.9 ± 2.2 µs** |
| NVSHMEM AtA (NVLINK) | **1585.5 ± 2.4 µs** |

**右：MULTI-NODE EP128 —— DeepEP 更优**

| 项 | 数值 |
| --- | --- |
| pplx Dispatch (IBGDA) | **387.7 ± 3.8 µs** |
| pplx Dispatch (IBRC) | **2038.5 ± 77.0 µs** |
| DeepEP Dispatch | **192.8 µs** |
| pplx Combine (IBGDA) | **593.9 ± 8.8 µs** |
| pplx Combine (IBRC) | **1184.8 ± 19.7 µs** |
| DeepEP Combine | **369.0 µs** |
| Torch AtA | **4972 ± 135.8 µs** |
| NVSHMEM AtA (IBGDA) | **6182.1 ± 344.9 µs** |
| NVSHMEM AtA (IBRC) | **6378.5 ± 375.9 µs** |

结论（屏幕小标题）：**Single Node: PPLX** · **Multi Node: DeepEP**。

---

## 13. 专家 GEMM：DeepGEMM / CUTLASS / Triton

![MoE: DeepGEMM](slides/27_moe_deepgemm.webp)

- CUTLASS 路径：**128×128 FP8**  
- **Grouped GEMM** → normal / 吞吐模式  
- **Batched GEMM（fixed shapes）** → low-latency / CUDA Graph 模式（激活 pad 到固定形状）

![MoE: CUTLASS FP8/FP4, Triton](slides/28_moe_cutlass_triton.webp)

屏幕备注：持续为新硬件 / 新模型加 kernel；例如 Blackwell 需要 **NVFP4**。

---

## 14. Modular Kernel Framework

![Modular Kernel Framework 概览 1](slides/29_modular_kernel_1.webp)

![Modular Kernel Framework 2](slides/30_modular_kernel_2.webp)

![Modular Kernel Framework 3](slides/31_modular_kernel_3.webp)

口播：通信（DeepEP / PPLX）与计算（batch / grouped / Triton GEMM）组合爆炸，因此做成 **modular kernel framework**，统一三类阶段：

1. **Prepare**：dispatch（多种）或 permute（TP 风格）  
2. **Experts**  
3. **Finalize**：combine 或 unpermute  

目标：同一框架覆盖 **EP dispatch/combine** 与传统 **TP permute/GEMM/unpermute**，方便插拔实现。Tyler 表示不逐框讲解流程图细节。

---

## 15. EPLB

![EPLB](slides/32_eplb.webp)

屏幕：**Periodically Rebalance Expert Placement w/ Redundant Experts**。

口播：

- Router 天然会让部分 expert 更热 → 负载不均  
- **EPLB**（Bowen 等相关工作仍在通话中）周期性重排放置，并 **复制 hot experts**  
- 近期常用做法：额外加约 **32** 个冗余专家，复制 heavy hitters，balancedness 随时间上升  
- 同样源自 DeepSeek 开源周思路  

---

## 16. P/D Disaggregation（vLLM + NIXL）

Robert 接手（时间紧，跳过部分动画页）。

![PD Disaggregation 1](slides/33_pd_disagg_1.webp)

![PD Disaggregation 2](slides/34_pd_disagg_2.webp)

![PD Disaggregation 3](slides/35_pd_disagg_3.webp)

![PD Disaggregation + NIXL/UCX](slides/36_pd_disagg_nixl.webp)

请求流（口播 + 幻灯）：

1. Proxy 收到 `/completions`  
2. 决定走 disagg：给 Prefill 侧加 **`KVTransferParams(do_remote_decode: true)`** —— Prefill 只做 prefill、不做 decode  
3. Prefill 完成后经 proxy 带回 metadata：`remote_engine_id`、`remote_block_ids`、`do_remote_prefill: true` 等  
4. Decode 侧用这些 metadata，经 **NIXL**（底层常用 **UCX**）**READ** 远端 KV blocks，而不是本地再跑一遍 prefill  

传输后端（屏幕）：**NVLink / InfiniBand / RoCE / TCP**（及探索中的 **EFA** 等）—— 异构组网。

![PD Disaggregation Design - Asynchronous Xfer](slides/37_pd_async_xfer.webp)

口播：vLLM 内实现为 **异步传输**；因超时跳过细讲。

为何 Wide-EP 特别需要 P/D：Prefill 与 Decode 想用 **不同 kernel / 并行度 / 节点形态**（DeepEP normal vs low-latency 等），必须能把两类 replica **分开配置**。

---

## 17. Wide EP Well-Lit Path 与后续工作

![Wide EP Well Lit Path](slides/38_wide_ep_well_lit.webp)

屏幕处方：

- **Single Node**：**pplx + DeepGEMM/CUTLASS/Triton**（视量化）；开 **chunked prefill**  
- **Multi Node**：**DeepEP + DeepGEMM/CUTLASS/Triton**；specialize 成 prefill / decode；**P→D** 用 **NIXL**

![Ongoing Efforts](slides/39_ongoing_efforts.webp)

- Dual Batch Overlap  
- PD Optimizations  
- Elastic EP  

![Dual Batch Overlap](slides/40_dual_batch_overlap.webp)

![PD Optimizations](slides/41_pd_optimizations.webp)

屏幕三条：Routing system；经 **CPU proxy** 的高吞吐 KV transfer（省 GPU 内存）；**Disk based KV storage（3fs）**。

![Elastic EP](slides/42_elastic_ep.webp)

故障域从 **1–8 GPU** 涨到 **100+ GPU** 时，要问：能否 **autoscale**、**fault tolerant**、**self-configuring** partition；挑战含通信重初始化、启动成本、故障检测。

---

## 18. llm-d：生产化与三条 Well-Lit Paths

![But How Do I Actually Use This In Production?](slides/43_production_question.webp)

![llm-d 三大支柱](slides/44_llmd_pillars.webp)

**Operationalizability**：模块化、韧性；经 **Inference Gateway API** 原生融入 Kubernetes。  
**Flexibility**：跨平台；关键层可组合扩展。  
**Performance**：prefix-aware routing、disaggregation 等，在满足 SLO 下拉高吞吐。

Clayton：背景是多年 Kubernetes / 大规模 Web 与数据库；目标不是把一切揉成 **ball of mud**，而是找清边界与可复用原语。Wide-EP 时「一节点挂了可能要重启一大片」之类问题，需要调度层与编排层一起解。

![Well-lit Paths](slides/45_llmd_well_lit_paths.webp)

**llm-d 0.2**（口播：本周发布）三条路径：

1. **Intelligent Inference Scheduling**  
2. **P/D Disaggregation**  
3. **Wide Expert Parallelism**

![Intelligent Inference Scheduling](slides/46_intelligent_scheduling.webp)

- **Prefix-Aware Routing**：EPP 维护 prefix-tree —— “Pod A has hit”  
- **Load-Aware Routing**：刮取 `/metrics` —— “A has low load”  

目标：显著提高 prefix-cache 命中；按 replica 真实状态做负载均衡（好于纯 round-robin）。

![llm-d 架构示意](slides/47_llmd_diagram.webp)

![P/D Disaggregation in llm-d](slides/48_pd_disagg_llmd.webp)

EPP 可判定长 prompt → 走 Disagg；Decode / Prefill pod + sidecar；**KV Xfer（NIXL）**；传输层经 UCX 覆盖 NVLink / IB / RoCE / ICI / EFA / TCP 等。

![P/D Key Insights](slides/49_pd_key_insights.webp)

屏幕 **Key Insights**：

- 长上下文：**5000+ ISL**  
- 更大模型：**Llama-70B+**  
- 异构配置：Prefill **少并行**、Decode **多并行**  
- **xPyD** 比例按负载调  

![Wide Expert Parallelism in llm-d](slides/50_wide_ep_llmd.webp)

屏幕：Gateway → EPP → 某一 **DP rank pod**；下方 **LeaderWorkerSet** 上 **Pod A…H = DP-0…DP-7** 组成 Expert-Parallel MLP；*Composes with other scorers*。

Clayton 补充：测试初期多在 **H200**；目标是让多数 vLLM 用户能从零走到 DeepSeek 大规模配置。Autoscaling 在产业里仍少见——P 扩容可能反压榨干 D，需要跨组件的容量信号。

**备份页（deck 后部，口播未逐页精讲）**：

![Scheduling pluggable scorers](slides/54_scheduling_pluggable.webp)

Scorers（可加权 / 可自定义）· Filters · Request Control（排队直到 server ready）。

![Scheduling impacts 曲线](slides/55_scheduling_impacts.webp)

三图对比 **Round Robin** vs **KV Cache + Load + KVCache utilization scorers**，页脚结论：*Inference scheduling is a no-brainer optimization which can have huge impacts on repeated prompts.* **点旁 / 柱顶没有印数字**，笔记不按目视刻度臆造具体读数。

![Future State](slides/56_future_state.webp)

自动配置实例内 P/D；P 与 D 内不同 sharding（如 Sequence Parallelism）；**Attention-FFN Disaggregation** 等。

---

## 19. 现场 Demo：wide-ep-lws + benchmark + GSM8K

超时后仍加演 **live demo**（Tyler 主操作，Rob / Clayton 穿插解说）。

### 19.1 集群拓扑

![kubectl get pods：wide-ep 命名空间](slides/57_demo_kubectl_pods.webp)

目录：`~/code/llm-d-infra/quickstart/examples/wide-ep-lws`。

屏幕 `k get pods`（均为 **Running**）：

| NAME | READY | AGE（屏幕） |
| --- | --- | --- |
| **benchmark-interactive** | 1/1 | 84m |
| **infra-wide-ep-inference-gateway-istio-…** | 1/1 | 135m |
| **ms-wide-ep-llm-d-modelservice-decode-0** | 2/2 | 97m |
| **…-decode-0-1 / 0-2 / 0-3** | 2/2 | 96m |
| **ms-wide-ep-llm-d-modelservice-epp-…** | 1/1 | 99m |
| **ms-wide-ep-llm-d-modelservice-prefill-0** | 1/1 | 99m |

口播配置：

- **1× Prefill** 节点：**DP8 / EP8**  
- **4× Decode** 节点：合计 **DP32 / EP32**（wide EP on decode）  
- Gateway 经 **gRPC** 与 **EPP** 对话再路由  
- 集群内 **benchmark-interactive** pod 方便打流  

Rob：重点是 **separation of concerns**——生产级 **Envoy** proxy + EPP 调度逻辑，Wide-EP 部署仍复用 prefix-cache / load 等 scorers，而不是每个场景重写一套代理。

Clayton：也可以自写 Python/Go proxy，但迟早会被运维追着骂；所以直接站在 **Envoy / HAProxy** 等战绩上，把「路由决策」拆出去。**不强制 Kubernetes**：动态重配置与故障替换 API 目前借 K8s，但心智模型可落到非 K8s 环境。

### 19.2 跑 benchmark

![现场编辑 run.sh](slides/58_demo_run_sh_edit.webp)

![现场 just --list 与 just benchmark 2048 2048 128 512](slides/59_demo_benchmark_start.webp)

屏幕上的 `run.sh` 片段：

```bash
# Run N waves of $X concurrent requests
run_benchmark() {
  local N=$1      # Number of waves
  local in_len=$2  # Input length (fixed)
  local out_len=$3 # Output length (fixed)
  ...
  just benchmark "$X" "$N_X" "$in_len" "$out_len" |& tee "$outfile"
}

# Sweep it
for (( X=16384; X<=32768; X*=2 )); do
  run_benchmark 2 128 2048
done
```

`just --list` 列出的 recipe 包括：

- `benchmark MC NUM_REQUESTS INPUT_LEN OUTPUT_LEN`
- `benchmark_decode_workload NUM_REQUESTS OUTPUT_LEN`（注释：用来近似稳态下 P/D 部署的 decode 侧）
- `benchmark_g MC NUM_REQUESTS INPUT_LEN OUTPUT_LEN`
- `benchmark_no_pd POD_IP RR NUM_REQUESTS INPUT_LEN OUTPUT_LEN`
- `eval`、`profile`、`start_profile`、`stop_profile`

实际敲下的命令是：

```bash
just benchmark 2048 2048 128 512
```

即 **MC = 2048**、**NUM_REQUESTS = 2048**、**INPUT_LEN = 128**、**OUTPUT_LEN = 512**。模型文件里写入的是 **deepseek-ai/DeepSeek-R1-0528**。

口播参数演进：先改 `run.sh` 想看 decode 吞吐（例 input **128** / output **2048**）；实操改为：

- `just benchmark` 一类入口（屏幕可见 recipe：`benchmark MC NUM_REQUESTS INPUT_LEN OUTPUT_LEN` 等）  
- **max concurrency = 2048**  
- **num prompts / request rate** 相关：**4096**  
- **input length = 128**；output 压短以便打更多请求  
- 使用 vLLM 仓库 **`benchmark_serving.py`**  
- 模型：口播与 GSM 评估均指向 **DeepSeek-R1** 系服务（经 gateway 的 OpenAI-compatible completions）

![benchmark 启动与 EPLB 日志](slides/60_demo_eplb_logs.webp)

口播 EPLB 观测：开始时 **max tokens across EP rank ~2500**、**average ~1000** → **balancedness ~0.4**；跑起来后可到 **~0.6–0.7**；冗余 expert 数量仍有实验空间。单组合（一 API server × 一 engine core）约 **100 tok/s**，但有 **8×32** 量级的并行组合。

### 19.3 Serving Benchmark 结果（屏幕逐项）

![benchmark 运行中的吞吐日志](slides/61_demo_tps_logs.webp)

![Serving Benchmark Result](slides/62_demo_bench_done.webp)

屏幕 **Serving Benchmark Result**：

| 指标 | 数值 |
| --- | --- |
| Successful requests | **4096** |
| Benchmark duration (s) | **105.09** |
| Total input tokens | **520192** |
| Total generated tokens | **2097152** |
| Request throughput (req/s) | **38.98** |
| Output token throughput (tok/s) | **19955.63** |
| Total Token throughput (tok/s) | **24905.56** |
| Mean TTFT (ms) | **10113.04** |
| Median TTFT (ms) | **10191.08** |
| P99 TTFT (ms) | **16815.76** |
| Mean TPOT (ms) | **80.09** |
| Median TPOT (ms) | **80.50** |
| P99 TPOT (ms) | **81.83** |
| Mean ITL (ms) | **80.09** |
| Median ITL (ms) | **80.22** |
| P99 ITL (ms) | **168.10** |

口播：约 **20,000 output tok/s**；此规模对五节点集群仍偏小，打不满；认为稳态可能需要约 **16,000** 并发量级。

### 19.4 GSM8K

![GSM8K exact_match 0.97](slides/64_demo_gsm8k_result.webp)

屏幕表格：

| Tasks | Version | Filter | n-shot | Metric | Value | Stderr |
| --- | --- | --- | --- | --- | --- | --- |
| **gsm8k** | **3** | flexible-extract / strict-match | **5** | exact_match ↑ | **0.97** | **0.0171** |

口播：标准 generative 小学数学评测；**R1 did very well here with a 97%**。

---

## 20. 问答

![Let’s have a discussion!](slides/51_discussion.webp)

![问答：Clayton 解答 routing 可调性](slides/65_qa_routing_tunable.webp)

### Q1（聊天，Aurorva）：比 round-robin 更好？Intelligent routing 多可调？要不要调？

**Clayton**：非常可调。结构像经典 scheduler：请求进来 → 对各 backend 跑一组 **scorers** → 筛出「够好」的集合 → 再选一个，避免热点。实现 **Go**，可加自定义 scorer、开关权重、动态重配置；长上下文等工作负载会想不同权衡。盒内已有 **KV cache / prefix cache / LoRA adapter** awareness。愿景：多数人开箱即用，同时方便研究社区插新算法。

### Q2（Yakub）：很多技巧假设 NVLink / InfiniBand；PCIe 或 **10–100 Gb** 级网络上 P/D 还有效吗？

**Rob**：喜欢 **NIXL + UCX** 的一点是物理网覆盖面宽。心智模型：若 KV 传输时间已经逼近端到端延迟预算，这个请求就不该走 P/D——例如请求本身要几十秒，传输应只占很小比例；智能调度会编码「该不该 disagg」。**llm-d 0.2** 主验证 **InfiniBand / RDMA**；**0.3** 重点扩 **TCP** 等并划清「何种模型 / 何种请求长度 / 需要多强网络」的边界。

### Q3：若把 EP（endpoint picker）做成 gateway sidecar / WASM 插件而不是独立 pod，还有没有明显性能空间？

**Clayton**：单 token 处理常是 **数十到数百毫秒**；Envoy → endpoint picker 在快网上大约只加约 **1 ms**。权衡是：Envoy 面向海量并发与极低内存，而 GPU 侧每机可能只能跑很少请求——调度器用多余的 CPU/内存换「比随机更好」。跨洋调用都未必主导整体延迟；生产上尚未急着上 WASM（开发摩擦更大），但 Envoy 有 WASM 支持，未来可切分。

收尾：Michael 感谢技术故障后仍坚持的观众与讲者；口播现场约 **100+ / 150** 人在看。

![讨论继续](slides/66_qa_discussion.webp)

![Get involved](slides/52_get_involved.webp)

社区页：贡献 PR / RFC / good first issue；反馈 Office Hours；加入 **vLLM Developer Slack**；Red Hat 招聘 vLLM 工程。

---

## 21. 工程经验

1. **稀疏 MoE 改变并行默认解**：旧 **FusedMoE + TP intermediate** 适合少专家；DeepSeek 风格（小 intermediate、上百专家、跨节点）要转向 **Attention DP + Expert Parallel**，并正视 MLA 下 TP 复制 KV 的代价。  
2. **通信栈按拓扑选型**：单机优先 **PPLX**；多机 Wide-EP 优先 **DeepEP**；两者数字在同页可直接对比（见 §12）。  
3. **Decode / Prefill 内核形态不同**：low-latency batched GEMM + CUDA Graph vs high-throughput grouped GEMM；这是 **P/D 分副本** 的根本动机之一。  
4. **用模块化 kernel 吸收组合爆炸**：Prepare / Experts / Finalize 统一 EP 与 TP 两种故事，避免 N×M 分叉代码。  
5. **EPLB 是生产必选项**：复制 hot experts + 周期性重放；demo 里 balancedness 从 ~0.4 抬到 ~0.6–0.7，仍有调参空间。  
6. **KV 搬运走 NIXL/UCX，决策走 Gateway/EPP**：传输与路由解耦；Envoy 等战绩代理 + 可插拔 scorers，比「每个 well-lit path 重写 proxy」可维护。  
7. **P/D 要有准入门槛**：传输时间必须远小于端到端；长 ISL（幻灯 **5000+**）、大模型、可异构 xPyD 时收益更大。  
8. **打满 Wide-EP 很难**：五节点 demo 输出已近 **2e4 tok/s**，但仍受 benchmark 客户端并发与注入能力限制；规划容量时要把「测具饱和」和「集群饱和」分开。  
9. **正确性别只看吞吐**：同一套路径上跑 **GSM8K**（本场 **0.97**）防止「很快但坏了」。  
10. **llm-d well-lit paths 是经验压缩**：Intelligent Scheduling / P/D / Wide-EP 先覆盖重复出现的痛点，再向自动配置 P/D、弹性 EP、Attn-FFN disagg 演进。

---

## 22. 数字核对与口播勘误

### 屏幕数字（以截图 / 幻灯为准）

| 来源 | 内容 |
| --- | --- |
| What’s new 页 | **93** new contributors；场次 **Aug. 14** Hybrid Memory Allocator；Meetup **Seoul 8/19**、**Jakarta 8/21** |
| v0.9.2 横幅 | **452** commits / **167** contributors / **31** new |
| v0.10.0 横幅 | **308** commits / **168** contributors / **62** new |
| Sparse 问题页 | intermediate **2048**；experts 例 **256** |
| PPLX vs DeepEP 页 | 见 §12 全表（含 **83.6±1.0**、**192.8**、**6378.5±375.9** 等） |
| P/D insights | **5000+ ISL**；**Llama-70B+** |
| Demo pods | 1 prefill + 4 decode workers + gateway + epp + benchmark-interactive |
| Demo 并行（口播） | Prefill **DP8/EP8**；Decode **DP32/EP32** |
| Benchmark 结果页 | **4096** req；**105.09** s；in **520192**；out **2097152**；**38.98** req/s；out **19955.63** tok/s；total **24905.56** tok/s；TTFT **10113.04 / 10191.08 / 16815.76**；TPOT **80.09 / 80.50 / 81.83**；ITL **80.09 / 80.22 / 168.10** |
| GSM8K 表 | **exact_match = 0.97**，**stderr = 0.0171**，**n-shot = 5**，version **3** |
| Scheduling 对比页 | 页脚结论：**Inference scheduling is a no-brainer optimization which can have huge impacts on repeated prompts** |
| DeepSeekMoE 消融页 | 图注：fine-grained expert segmentation 与 shared expert isolation 都有助于更强的 overall performance |

### 口播 ↔ 屏幕

| 口播 / ASR | 屏幕或规范写法 |
| --- | --- |
| VLM / BLM | **vLLM** |
| LMD / LLMD / YDP（wide EP 语境） | **llm-d**；wide EP 示例目录 **wide-ep-lws** |
| DBP / DPP | **DeepEP** |
| NVME | **nvshmem** |
| Nixel / Nickel | **NIXL** |
| Rocky | **RoCE** |
| Quen / Quinn | **Qwen** |
| Kimmy | **Kimi** |
| mixed role | **Mixtral** |
| Goulers | **scorers** |
| WM / Wom | **WASM** |
| Goen | **Goin** |
| 「约 20,000 output tok/s」 | 屏幕 **19955.63** |
| 「97%」 | 屏幕 **0.97** |
| 「balancedness ~0.4 → 0.6/0.7」 | 日志口播区间；单帧 EPLB 行随时间变化 |
| 致谢页 Tyler 职称 | 封面 **Chief Architect - Inference Engineering**；封底 **Member of Technical Staff**（以各页屏幕为准） |

### 字幕空白

自动字幕时间轴覆盖约 **0.0 s – 3748 s**，相邻 cue 间隔 **无 >8 s** 空洞。

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=0Ec2dBUbrjY |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 幻灯 | https://docs.google.com/presentation/d/1NOrUVZNkcKHom5ih5uqqOSrV4Vi8KZRN8LYaAeADX80 |
| llm-d | https://github.com/llm-d/llm-d |
| vLLM | https://github.com/vllm-project/vllm |
| 报名 | https://red.ht/office-hours |

---

## 24. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–14:30 | Michael：v0.9.2 / v0.10.0 与社区更新 |
| 14:30–约 33:00 | Tyler：稀疏 MoE、DP+EP、DeepEP/PPLX、Modular Kernel、EPLB |
| 约 33:00–约 44:30 | Rob：P/D + NIXL；Wide-EP well-lit；交给 Clayton |
| 约 44:30–约 44:50 | Clayton：llm-d 动机与三条 well-lit paths |
| 约 44:50–55:40 | Tyler live demo（wide-ep-lws + benchmark + GSM8K） |
| 55:40–62:27 | Q&A（routing 可调性、网络与 P/D、EPP 同进程/WASM） |
