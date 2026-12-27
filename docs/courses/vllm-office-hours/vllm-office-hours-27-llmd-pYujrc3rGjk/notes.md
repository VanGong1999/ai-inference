# vLLM Office Hours #27｜Intro to llm-d for Distributed LLM Inference（2025-06-12）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Michael Goin** 对 **vLLM v0.9.1** 的双周更新，以及 **Carlos Costa**（IBM Research）专题：**llm-d**（Kubernetes 原生分布式 LLM 推理平台）的定位、架构组件（**Inference Gateway / GIE / EPP**、**P/D 分离**、**NIXL**、**LMCache**）、请求流、**KV Cache 感知路由**演示、基准数字与全部问答。重点已用 **加粗** 标出。
>
> 关键课件与现场演示 / 问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #27] Intro to llm-d for Distributed LLM Inference** |
| 视频 | https://www.youtube.com/watch?v=pYujrc3rGjk |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 34** 集） |
| 时长 | 口播约至 **00:49:16**；视频文件约 **1:19:57**，后段为静音片尾 |
| 场次 / 上传 | 场次 **June 12, 2025**（投影片名）；频道上传约 **2025-06-16**；频道 **Neural Magic**（投影片底部 **vLLM / Red Hat** 标识） |
| 源视频分辨率 | **1920×1080**（24 fps） |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Carlos Costa**（Distinguished Engineer, **IBM Research**） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1PpQVbuv865qTPYE0hIGzoDRpJD8gCgW0BqRDlnIpbjs/)（导出 PDF **40** 页，截图均为完整 **1920×1080**） |
| 报名 / 往期 | https://red.ht/office-hours |
| llm-d | https://github.com/llm-d/llm-d · Slack https://inviter.co/llm-d-slack · Deployer quickstart https://github.com/llm-d/llm-d-deployer/tree/main/quickstart |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | VLLM 0.9.1 updates |
| 05:07 | Introduction to LLM-D |
| 08:54 | LLM-D architecture components |
| 13:21 | Value proposition and community |
| 15:30 | Production use cases |
| 19:01 | Technical deep dive: Routing |
| 23:42 | Deployment and request flow |
| 27:49 | Disaggregated request processing |
| 31:20 | KV cache aware routing demo |
| 34:20 | Performance benchmarks |
| 39:44 | Future roadmap and Q&A |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。口播约从 **00:00:02** 到 **00:49:16**。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」。

**画面说明**：主 deck 取自官方 Google Slides 导出后统一到 **1920×1080** 的完整 16:9 帧（未左右裁窄）。演示终端与问答另收录源视频 **1920×1080** 全幅 Meet 帧（右侧保留讲者摄像头条）。

---

## 目录

1. [开场与 Welcome](#1-开场与-welcome)
2. [近两周预告与 vLLM 简介](#2-近两周预告与-vllm-简介)
3. [vLLM v0.9.1：大规模服务与模型支持](#3-vllm-v091大规模服务与模型支持)
4. [v0.9.1：硬件、引擎特性与 API 弃用](#4-v091硬件引擎特性与-api-弃用)
5. [专题交接：llm-d](#5-专题交接llm-d)
6. [为何需要分布式推理](#6-为何需要分布式推理)
7. [llm-d 平台总览与价值主张](#7-llm-d-平台总览与价值主张)
8. [开源发布与社区动能](#8-开源发布与社区动能)
9. [目标用例：方差、路由、P/D、QoS](#9-目标用例方差路由pdqos)
10. [Inference Request Routing（GIE / EPP）](#10-inference-request-routinggie--epp)
11. [自动化部署与请求流架构](#11-自动化部署与请求流架构)
12. [请求流逐步拆解（Scheduler → Sidecar → NIXL → LMCache）](#12-请求流逐步拆解scheduler--sidecar--nixl--lmcache)
13. [KV Cache 感知路由 Demo](#13-kv-cache-感知路由-demo)
14. [基准测试：A100 六节点曲线](#14-基准测试a100-六节点曲线)
15. [基准测试：2×8×H100 三场景](#15-基准测试28h100-三场景)
16. [Next steps：KV 管理与路线图](#16-next-stepskv-管理与路线图)
17. [问答](#17-问答)
18. [工程经验](#18-工程经验)
19. [数字核对与口播勘误](#19-数字核对与口播勘误)
20. [本场关键链接速查](#20-本场关键链接速查)
21. [附录：本场时间线](#21-附录本场时间线)

---

## 1. 开场与 Welcome

![标题页：Office Hours 27 与两位嘉宾](slides/01_title.webp)

本场标题页：**vLLM Office Hours #27 · Special Topic: Intro to llm-d for distributed LLM inference**。嘉宾：

- **Michael Goin** — Principal Software Engineer, Red Hat · **vLLM Committer**
- **Carlos Costa** — Distinguished Engineer, **IBM Research**

![Welcome：互动、录像、Slack](slides/02_welcome.webp)

Housekeeping（幻灯）：保持互动、本场录像并直播、录像上 YouTube、跟进问题去 **vLLM Developer Slack**、鼓励转发直播帖。本段录像从 Michael 进入 **v0.9.1** 更新切入（口播 “without further ado…」）。

---

## 2. 近两周预告与 vLLM 简介

![What's new / Upcoming](slides/03_whats_new_upcoming.webp)

**vLLM Project Update** 幻灯点名本周发布：**vLLM 0.9.1**——**Magistral** 模型、**FlexAttention**、**Multi-node serving optimization**。

**Upcoming**：

- **[TODAY]** Meet **llm-d** for distributed inference with vLLM
- **[June 26]** Intro to **GuideLLM**
- **[July 10]** 征集选题

![About vLLM：安装与生态](slides/04_about_vllm.webp)

幻灯示例：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-R1-0528 -tp 8
```

口号数字：**Millions of Downloads**、**>1000 Contributors**、**>20 Sponsors**；模型家族与后端横跨 Llama / Granite / Gemma / Qwen / DeepSeek / Mistral 与 CUDA / ROCm / Gaudi·XPU / TPU / Neuron / CPU。

![About vLLM：特性清单](slides/05_about_vllm_features.webp)

特性侧强调：文本 / Embeddings / Multimodal / Reward / Rerank / Encoder-Decoder；量化 **INT8 / FP8 / INT4 / FP4 / KV Cache**；**CUTLASS / Triton / torch.compile**；**Chunked Prefill、Prefix Caching、Multi-LoRA、Speculative Decoding、Disaggregated Prefill**；Tool calling / Structured Outputs；**Tensor / Pipeline / Expert / Data Parallelism**。

![Red Hat 对 vLLM 的贡献版图](slides/06_redhat_contributions.webp)

Red Hat 贡献轴：Inference Kernels（FP8/INT8 CUTLASS、W4A16 Marlin/Machete、2:4 sparse、MoE Grouped GEMM）、**torch.compile** 融合、**llm-compressor / compressed-tensors**、系统开销（MQLLM、V1 AsyncLLM/EngineCore）、生产指标与 Grafana 等。

---

## 3. vLLM v0.9.1：大规模服务与模型支持

![v0.9.1 Highlights 页](slides/07_v091_highlights.webp)

屏幕大标题数字：**🎉 274 commits from 123 contributors, including 27 new contributors! 🎉**（口播约说 “over 270 … 123 … 27 new」，以屏幕 **274 / 123 / 27** 为准）。

**Highlights（屏幕）**

- **大规模服务**
  - **DP Attention + Expert Parallelism**：CUDA graph（#18724）、**DeepEP** dispatch-combine（#18434）、batched/masked **DeepGEMM**（#19111）、CUTLASS MoE + **PPLX**（#18762）
  - **Heterogeneous TP**（#18833）；**NixlConnector** 启用 FlashInfer backend（#19090）
  - **DP**：API-server 多对多 server–engine（#17546）、DP+Ray（#18779）、`AsyncLLMEngine.generate` 指定 DP rank（#19102）、DP rank → KVEventBatch（#18925）
  - 工具：简化 **EP kernels** 安装（#19412）——口播强调不必再从源码编 **GDRCopy** 等
- **FlexAttention → vLLM V1**（#16078）：PyTorch 驱动、经 **torch.compile** 成高效实现；期望比纯 FlashAttention / FlashInfer 更快落地新注意力形态
- **RLHF**：inplace model weights loading（#18745）
- **Hybrid Memory Allocator** 初始完整支持（#17996）、cross-layer KV sharing（#18212）；full CUDA graph 相关加固（#19171, #19321）

**Model Support**：日零支持 **Magistral**（#19193）；InternVL LoRA、minicpm eagle、NemotronH；Llama4 vision encoder 的 DP；DeepSeek-R1-0528 function-call chat template。

**Documentation**：CLI 文档、SECURITY.md、bug 模板安全提示。

口播补充：期望 **H100 → B200** 看到约 **2×** 性能提升（在减少 overhead 之后）；**ROCm** 侧继续推 DeepSeek；**CPU backend** 终于支持 **V1**；TPU 侧 **single-process multi-device** worker（配合 Torch XLA）是新范式。

---

## 4. v0.9.1：硬件、引擎特性与 API 弃用

![v0.9.1 Hardware & Engine](slides/08_v091_hardware_engine.webp)

**Hardware Support & Performance**

- H20-3e MoE configs：DeepSeek-R1、Qwen3-235B-A22B
- repetition penalty CUDA kernel
- **Blackwell**：Cutlass MLA、SM100 FP8 CUTLASS 调优、Blackwell 默认 FlashInfer、FP8 quant kernel 调优
- **FP4**：compressed-tensors **NVFP4**、FP4 MoE kernel 优化
- **CPU V1**；**ROCm** AITER grouped topk for DeepSeekV2；**POWER11**；**TPU** 初始 SPMD、Multi-LoRA；**Neuron** multi-LoRA / MM / quantization
- 平台：torch distributed process group 可扩展

**Engine features**：LoRA + Beam Search；`run_batch` rerank / CLI；custom logging；`allowed_token_ids`；`use_tqdm` callable 等。

**API Deprecations**（配合约两版后移除的正式弃用政策）：初始化 `LLM` 除 model 外禁止位置参数；去掉多处 fallback（inputs、Embeddings、Qwen2Embedding mean pooling 默认等）；删除 0.8 已弃用 metrics。

Michael 交棒：**Carlos Costa**。

---

## 5. 专题交接：llm-d

![Special Topic 标题](slides/09_special_topic_llmd.webp)

Carlos 自报：IBM Research Distinguished Engineer，负责公有云 AI 创新议程，与 Red Hat、业务线及社区紧密协作。开场即回应聊天里关于 **Dynamo** 等同类栈的问题：赛道上有多套方案，**llm-d** 选择以 **Kubernetes 为中心**，避免再发明一套运维轮子。

---

## 6. 为何需要分布式推理

![Scaling Inference 痛点](slides/10_scaling_inference.webp)

幻灯论点：

- 分布式推理对大规模 GenAI **成本效益**至关重要，但带来独特运维挑战
- LLM 请求 **方差大、资源重、硬件亲和**，打破传统 Kubernetes 扩缩假设
- 要在保证 **SLO（throughput / TTFT / latency）** 的同时压低利用率与运维复杂度
- 异构硬件调度；**分布式 KV cache** 成为效率关键

页脚强调：**maximizing overall system throughput, while meeting SLOs**。

---

## 7. llm-d 平台总览与价值主张

![llm-d Kubernetes 原生平台总览](slides/11_llmd_platform_overview.webp)

副标题：**A Kubernetes-native distributed inference platform for serving at scale**。

**三大支柱（图中编号）**

1. **Optimized Inference Scheduler**（配合 Inference Gateway / body-based routing → InferencePool）
2. **Disaggregated Serving and prefix caching**（Variant A Prefill / Variant B Decode；**NIXL**、**LMCache** 等）
3. **Traffic and hardware-aware autoscaler**（吃 Load / KV Cache Reports）

左侧依赖：**Gateway API**、**NIXL**、**LMCache**。

**Unique platform value proposition（屏幕）**

- **Operationalizability**：模块化、可恢复，经 **Inference Gateway API** 原生进 Kubernetes
- **Flexibility**：跨平台、关键层可插拔
- **Performance**：KV / prefix-aware routing + disaggregation  
  - 屏幕括号示例：**routing optimization delivering 3x lower latency and 2x higher query per second within SLO**

页脚：**Open source launch (May 20th)** · **(4 founding contributors + 7 launch partners)**。

口播补充：价值主张里 “低延迟 / 高 QPS」 后文基准还会展开；autoscaler 当时仍是活跃在研方向。

---

## 8. 开源发布与社区动能

![From OSS launch to organic community](slides/12_community_momentum.webp)

时间线：**OSS Joint launch → Industry-wide coalition → Organic growth**。屏幕标出 **>1K GitHub star**；伙伴名单含 CoreWeave、Google、Nvidia、Red Hat、IBM、AMD、Cerebras、Alibaba、BentoML、OWASP、高校等。页脚：**7+ active SIGs, weekly community meeting**。

口播：Nvidia（含 Dynamo 相关方）、Google（Inference Gateway 核心贡献）、CoreWeave 等；社区 SIG 覆盖 autoscaling、P/D、distributed KV 等。提醒：**不像 vLLM 可轻松在笔记本试玩**，llm-d 面向 **集群 / 运维**；功能已可用、PD 大规模数字仍在推进，欢迎贡献。

---

## 9. 目标用例：方差、路由、P/D、QoS

![Core Features Deep Dive 分隔页](slides/13_core_features_deep_dive.webp)

中途有人举手问是否有 **llm-d 原始论文**。Carlos：llm-d 是多组件 / 技术组合；请从 **llm-d.ai** 博客入手，文中再链到各参考文献。

![用例：请求方差与缓存路由](slides/14_use_cases_variance_routing.webp)

- 请求形态差异：RAG（长入短出）、Reasoning（短/中入、长出）→ 实例负载不均，decode 期尤甚
- 过载抬高 **ITL**，形成恶化反馈环
- **把请求路由到已缓存先前计算的副本**，延迟可有数量级改善

![用例：P/D 分离与 QoS 光谱](slides/15_use_cases_pd_qos.webp)

- Prefill：并行、算力界；Decode：逐 token、带宽界；同副本混跑浪费资源
- 引用：Google TPU 上用分离改善首 token；DeepSeek 大规模激进分离
- QoS 光谱：毫秒级（补全/搜索）→ 秒级聊天 → 分钟级摘要/研究 → 小时级批处理/自治 agent；更严 SLO 更贵，延迟灵活工作负载更能吃满基础设施

---

## 10. Inference Request Routing（GIE / EPP）

![Inference Request Routing 设计](slides/16_inference_request_routing.webp)

设计基座：**Gateway API + EPP（Endpoint Picker）**，依托 CNCF **Gateway API Inference Extension（GIE）**；正在推动 GIE 更可插拔（scorers / filters、调度机制与数据层）。

**llm-d 扩展**

- Scorer：**session-aware、kvcache-aware、load-aware、prefix-aware**
- **P/D scheduler**：sidecar 做 P/D 编排；调度器可同时挑选 **两个 pod**

口播：路由是本社区相对较新、他会加重讲解的一块。

---

## 11. 自动化部署与请求流架构

![Automated deployment 终端](slides/17_automated_deployment.webp)

演示 **llm-d-deployer / quickstart** 风格流程：应用 **kgateway / GAIE**、创建 `llm-d` namespace、pull secret、HF token secret、serverside-apply 等（屏幕日志可见 `clusterrolebinding`、`deployment.apps/kgateway condition met` 等）。

![请求流架构总图](slides/18_request_flow_architecture.webp)

组件关系（屏幕）：

- **Inference Gateway** + **Inference Scheduler**
- **KV Cache Indexer**、**Prometheus**
- **Decode / Prefill** 路径；Decode 侧 **Routing Sidecar** + **vLLM**
- **LMCache**（+ Metadata）与 **NIXL**

![curl 示例](slides/19_request_flow_curl.webp)

示例 `POST .../v1/completions`，`model: llama4`，长 prompt 询问 AI-aware routing 与 prefill/decode disaggregation，`max_tokens: 500`。

---

## 12. 请求流逐步拆解（Scheduler → Sidecar → NIXL → LMCache）

![Gateway 组装请求](slides/20_request_flow_gateway.webp)

EPP 日志：`LLM request assembled...`——智能路由建立在 **Gateway API Inference Extension + Endpoint Picker**。

![Scheduler：多种感知](slides/21_request_flow_scheduler.webp)

Inference Scheduler：**Session / Prefix / KVCache / Prefill·Decode aware**。日志链：`Scheduling a request` → filter plugin → scorer → `Got pod scores` → `prefix-aware-scorer` → `Selecting a pod with the max score…`

![P/D：Opportunistic / Opt-In](slides/22_request_flow_pd_decision.webp)

P/D 策略标注：**Opportunistic**、**Opt-In**。可按 prompt 长度等过滤：很长才走分离，短请求可直达 decode；也可关掉 P/D 只跑其他 filter。

![Sidecar 发往 Prefiller](slides/23_request_flow_sidecar_prefiller.webp)

Decode pod 的 routing-proxy：`running NIXL protocol V2` → `sending request to prefiller`（示例 `url="http://10.129.6.14:8000"`）。

![Prefill 侧收到远程 decode 标记](slides/24_request_flow_prefill_logs.webp)

Prefill vLLM：`kv_transfer_params` 含 `do_remote_decode: True` 等；`POST /v1/completions` **200 OK**。

![NIXL 回传 block ids](slides/25_request_flow_nixl_params.webp)

Sidecar 收到 prefiller 响应后的 `kv_transfer_params` 示例字段：`do_remote_prefill:true`、`remote_block_ids:[1,2]`、`remote_engine_id`、`remote_host`、`remote_port:5557`，再 `sending request to decoder`。

![LMCache hit 与 Decode](slides/26_request_flow_lmcache_decode.webp)

Decode vLLM / LMCache 屏幕数字：

- `Total tokens 33, LMCache hit tokens: 32, need to load: 0`
- `Storing KV cache for 256 out of 256 tokens`
- `Storing KV cache for 1 out of 257 tokens`
- 最终 `POST /v1/completions` **200 OK**

![Request complete](slides/27_request_flow_complete.webp)

EPP：`Request handled` → `LLM response assembled` → `Response generated`。口播总结整条路径：过滤 → 评分 →（可选）sidecar 远程 prefill → NIXL/LMCache 装载 KV → decode 完成。

---

## 13. KV Cache 感知路由 Demo

![Demo 场景期望](slides/28_kvcache_aware_routing_demo.webp)

**Scenario**

- User 1、2：相同 system prompt（同一聊天应用）
- User 3：不同 system prompt

**Expectations**

- 1 与 2 应落到**同一 pod**，最大化 **KV-cache reuse**
- 3 可落到其他 pod 做负载均衡

![Demo：三个并行聊天窗口](slides/29_demo_placeholder.webp)

界面标题 **KVCache Aware Routing Demo**，副标题 **LLM-D Inference Demo · 3 Parallel Sessions**：

- **Chat1**：System Prompt「This is application 1 system prompt, with a total of 10k words.」；User Prompt「Explain the significance of KV-cache reuse in LLM inference.」
- **Chat2**：System Prompt 同样是 **application 1**、**10k words**；User Prompt「What is your favorite llm-d feature?」
- **Chat3**：System Prompt「This is application 2 system prompt, also with a total of 10k words.」；User Prompt「When will you become sentient?」


![Demo 架构：GIE / Envoy / Decode·Prefill](slides/30_demo_setup.webp)

图示：**GIE → Envoy**，两侧 **Decode Pod**（Sidecar + vLLM + NIXL connector），另有 **Prefill Pod**。

![Demo Flow 终端布局：两个 Decode Pod 与一个 Prefill Pod](slides/32_demo_flow_placeholder.webp)

现场终端分成三块：**Decode Pod 1**、**Decode Pod 2**（各自再分成 **Sidecar** 与 **vLLM**）和 **Prefill Pod**（**vLLM**）。

![Demo Flow Part 1–4](slides/31_demo_flow_parts.webp)

| Part | Scenario | Expected |
| --- | --- | --- |
| 1 | 短 user prompt | 直达 Decode（无 Prefill Header） |
| 2 | 长 system + 短 user | Decode + Prefill Pod Id Header，sidecar 处理 |
| 3 | 同长 system + 另一短 user | 未缓存增量不够长 → 不走 P/D |
| 4 | 另一长 system + 短 user | 未缓存部分够长 → 再走 P/D |

![现场：KVCache Aware Routing 终端](slides/40_live_kvcache_demo_terminal.webp)

![现场：Same pod address](slides/41_live_kvcache_demo_same_pod.webp)

口播演示要点：先跑带 system prompt 的请求——**无 cache，填充 KV 约 3 seconds**；再以共享 system prompt 的另一用户命中同一 endpoint（屏幕标注 **Same pod address**），日志可见 `kvcache-aware-scorer`、endpoint IP（如 **10.129.5.179**）等。本段 demo **刻意隔离展示 routing**，不完全展开完整 P/D 数字。

---

## 14. 基准测试：A100 六节点曲线

![A100：ITL / TTFT / Throughput vs QPS](slides/33_benchmark_a100_charts.webp)

![现场讲解同一张 Benchmarking 页](slides/42_live_benchmark_a100.webp)


配置（屏幕，含幻灯拼写 *Insturct*）：

- **6× llm-d (vLLM) nodes**
- **meta-llama/Llama-3.1-70b-Instruct**，**TP=2** on **NVIDIA A100-80GB**

图例：

- 蓝：**Round Robin**
- 红：**KV Cache + Load + KVCache utilization scorers**

三图横轴均为 **QPS（约 0–20.0）**。

1. **Average Inter-token Latency vs QPS**（纵轴刻度可见约 **0.2 / 0.44 / 0.64 / 0.84 / 1.07 s**）：蓝线随 QPS 快速抬升；红线显著更平。
2. **Average Time to First Token vs QPS**：蓝线高负载爬升明显；红线近似贴近低位。
3. **Throughput vs QPS**（纵轴至约 **80000 tokens/s**）：蓝线早早平台；红线近似线性爬升。

口播：传统 Round Robin 在 prefix/KV 命中差时 ITL、TTFT 恶化、吞吐受限；**KV + Load + utilization scorers** 因反复打中热节点而曲线更平、吞吐更高。

---

## 15. 基准测试：2×8×H100 三场景

![H100 三场景 TTFT vs QPS + Key Observations](slides/34_benchmark_h100_scenarios.webp)

设定（屏幕）：

- **IGW** 与 **vLLM in llm-d** 协作 **prefix-cache aware routing**，建立在 IGW 的 **KV cache-aware load balancing** 之上
- **2×8×H100** 节点；**LMbenchmark**；长输入 / 短输出；重点压 **KV reuse** 与路由决策质量

| ID | Model | Configuration | ISL | OSL | Latency SLO |
| --- | --- | --- | --- | --- | --- |
| **S1** | LLaMA 4 Scout **FP8** | TP2，**2** replicas | **20,000** | **100** | None |
| **S2** | LLaMA 4 Scout **FP8** | TP2，**4** replicas | **12,000** | **100** | **P95 TTFT ≤ 2s** |
| **S3** | Llama 3.1 70B **FP16** | TP2，**4** replicas | **8,000** | **100** | **P95 TTFT ≤ 2s** |

三张 **TTFT vs QPS** 图：蓝 **Baseline**，绿 **llm-d**；绿线整体更低更平。S2/S3 关注在 **P95 TTFT ≤ 2s** 水平线下还能撑到多高 QPS。

**Key Observations（屏幕原文要点）**

- **S1**：在 **4 QPS**，llm-d 的 mean TTFT 约 **3× lower** than baseline（越低越好）
- **S2**：在满足 SLO 前提下，llm-d 交付约 **~50% higher QPS**（越高越好）
- **S3**：在 SLO 约束下，llm-d 维持 **2× the baseline QPS**（越高越好）

口播收束：同一硬件、同一 SLO，路由感知可接近 **“做两倍活」**；这是小规模场景，更大规模仍在探索。本页 **未展示完整 P/D 吞吐数字**——Carlos 明确说 PD 大规模基准仍在与伙伴推进。

---

## 16. Next steps：KV 管理与路线图

![What's next 分隔](slides/35_whats_next.webp)

![KV Cache Management 下一步](slides/36_next_steps_detail.webp)

**Current**：用 **LMCache offloading** 做基础 offload / indexing / 共享；后端可插拔（含共享存储）。

**Future**：度量共享存储；减少中间层——**llm-d 直连 connector**、GPU direct 到存储、存储兼做索引与 KV；**tiered KV** 基准。

![Next steps 清单与链接](slides/37_next_steps_roadmap.webp)

屏幕清单：

- **SLO-aware autoscaling** 与 Inference Scheduler 集成
- 大规模 MoE：**P/D + EP<>DP** 高性能扩展
- **Heterogeneous TP** 的 P/D
- 分离式 serving 的全面基准
- **DP-aware** 负载均衡
- 扩展 **GIE** 可插拔调度器
- 未来数周发布详细性能博客

链接：

- https://github.com/llm-d/llm-d
- https://inviter.co/llm-d-slack
- https://github.com/llm-d/llm-d-deployer/tree/main/quickstart

![Let's have a discussion](slides/38_discussion.webp)

![Get involved with vLLM](slides/39_get_involved.webp)

Carlos 致谢后进入 Q&A；Michael 主持聊天区问题。

---

## 17. 问答

问答期间共享画面主要停在 **Next steps**（第 **37** 页），右侧保留摄像头条。

![Q&A：停在 Next steps](slides/43_qa_discussion_next_steps.webp)

### Q1. 是否有 llm-d「原论文」？（专题中段举手）

**答**：llm-d 是组合多个组件与技术；从 **llm-d.ai** 博客入手，文中再链到各论文/参考。

### Q2. Doug：除了把请求打到「某主机上的某 LLM pod」，是否覆盖超大模型跨节点分布式（如 Ray 类）？

![Q&A：多节点 / 并行](slides/44_qa_doug_multinode.webp)

**答（Carlos）**：今天路由描述的是 **单节点装得下的模型** 的多副本场景。任何超出单节点的并行 / **multi-node** 支持是路线图第二项相关工作，**进行中**，尚未作为已交付能力宣称。

### Q3. 是否计划举办 llm-d Meetup？

**答**：已有 **每周三社区例会**；Meetup **在考虑中**，尚无确定日程，但 SIG / 社区 call 已有足够临界质量。

### Q4. llm-d 是否在做 **fast cold start / autoscaling** 优化？

![Q&A：冷启动](slides/45_qa_cold_start.webp)

**答**：正好落在 autoscaling 工作流。关键两块：

1. **模型加载速度**——例如绕过中间层、**GDS** 直达设备等快速数据通路；
2. **vLLM sleep mode** 等预热 / 保活。

要把「拉起耗时」显式纳入 autoscaler 决策。社区同时在做 sleep mode 与更快从存储装模。

### Q5. 模型加载具体技术？是否会用 **NIXL** 做装模（不只 KV transfer）？GDS / cuFile？

![Q&A：NIXL / 装模](slides/46_qa_model_loading_nixl.webp)

**答（Carlos）**：IBM Research 侧在 NIXL 之前已开始相关工作，含对 **Hugging Face safetensors** 路径加入更直接的 CUDA 调用等。**NIXL** 是很好的抽象，项目里已用于 KV；存储 / Vast 等伙伴也在相关讨论中，预期会更多采用 NIXL 实现。邀请听众加入设计讨论。

**Michael 补充**：vLLM 进程自身启动也有大量优化空间——过多 CUDA graph / compile、过于保守的 P2P 检查等——即使抛开权重加载也能明显缩短 start time；相关讨论会在 vLLM 侧推进。

### 收尾

![Q&A 收尾](slides/47_qa_closing_get_involved.webp)

欢迎继续在 **llm-d Slack** / **vLLM Slack**、GitHub issues/PRs 跟进；强调开源由用户兴趣驱动。口播结束语接近 “happy building / take care」。

---

## 18. 工程经验

1. **先把「单机 vLLM」和「集群控制面」拆开想**：llm-d 不做第二次发明 Kubernetes，而是站在 **Gateway API / GIE / EPP** 上插入 AI 感知调度；本地笔记本体验不等于生产多副本。
2. **路由收益可以单独量**：本场 A100 / H100 数字主要来自 **prefix / KV / load 感知**，不必等完整 P/D 才有业务价值；P/D 是下一层效率杠杆。
3. **Scorer 组合 > 单一 Round Robin**：屏幕红线是 **KV Cache + Load + KVCache utilization**；只轮询会在共享前缀场景快速打满错误副本。
4. **P/D 要「可机会主义」**：短请求直打 decode、长未缓存段才分离；sidecar + header 编排是落地关键，而不是只改调度分数。
5. **异构 TP / 多节点并行仍是硬骨头**：v0.9.1 已有 heterogeneous TP 与 NixlConnector 进展，但 Carlos 对「超大模型跨节点」仍标为进行中——产品承诺要对齐真实支持面。
6. **Autoscaling 必须吃冷启动**：没有快速装模 / sleep mode，SLO-aware 扩缩只会反复踩启动毛刺；GDS / NIXL / safetensors 直通都是装模路径选项。
7. **观测要从 EPP 日志打到 LMCache hit**：本场请求流用 `kubectl logs` 串起 filter → scorer → NIXL params → `hit tokens: 32`；没有这条链路很难调路由。
8. **社区入口分离**：功能讨论可同时走 vLLM 与 llm-d；运维 / SIG / deployer 问题更适合 **llm-d Slack** 与 weekly call。

---

## 19. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或 ASR |
| --- | --- | --- |
| v0.9.1 贡献统计 | **274** commits · **123** contributors · **27** new | “over **270** … **123** … **27**」 |
| 平台价值主张 | **3x lower latency** · **2x higher QPS within SLO** | 口播先作 teaser，后文基准展开 |
| OSS 发布 | **May 20th**；**4** founding + **7** launch partners | — |
| 社区 | **>1K** GitHub stars；**7+** SIGs | “seven six」 等听写混乱，以屏幕 **7+** 为准 |
| Demo 首次无缓存 | 口播 **3 seconds** 填 KV | — |
| LMCache 日志 | **Total tokens 33** · **hit 32** · **need to load 0**；store **256/256**、**1/257** | — |
| A100 基准配置 | **6×** nodes · Llama-3.1-70B · **TP=2** · **A100-80GB** | 幻灯拼写 *Insturct* |
| H100 场景表 | S1 ISL **20000** / S2 **12000** / S3 **8000**；OSL 皆 **100**；S2/S3 **P95 TTFT≤2s** | — |
| Key Observations | S1：**3X** lower TTFT @ **4 QPS**；S2：**~50%** higher QPS；S3：**2X** QPS | 口播一致 |
| H100→B200 | 口播期望约 **2×** | 非本页表格，属展望 |
| 专名 ASR | **vLLM**→VLM/BLM；**llm-d**→LMD/LLMD；**Carlos**→Kos；**Magistral**→magistrol；**Mistral**→Mistrol；**FlexAttention**；**DeepGEMM**→deep gem；**DeepEP**→DPP；**PPLX**→perplexity；**NIXL**→Nixo/Nixole；**GIE**；**EPP**；**LMCache**；**CoreWeave**→co weeb；**GDRCopy**；**safetensors**→safe tensor；**cuFile**→coupile/file；**GuideLLM** | 正文已按屏幕校正 |

---

## 20. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=pYujrc3rGjk |
| 投影片 | https://docs.google.com/presentation/d/1PpQVbuv865qTPYE0hIGzoDRpJD8gCgW0BqRDlnIpbjs/ |
| Office Hours 报名 | https://red.ht/office-hours |
| llm-d 仓库 | https://github.com/llm-d/llm-d |
| llm-d Slack | https://inviter.co/llm-d-slack |
| Deployer quickstart | https://github.com/llm-d/llm-d-deployer/tree/main/quickstart |

---

## 21. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–05:07 | Michael：vLLM **v0.9.1**（**274/123/27**、大规模服务、FlexAttention、Magistral、硬件与弃用） |
| 05:07–08:54 | Carlos 登场；分布式推理痛点；与 Dynamo 等定位对比 |
| 08:54–13:21 | 架构三支柱、Gateway/NIXL/LMCache、**3×/2×** 价值主张 |
| 13:21–19:01 | 社区动能、用例（方差/P/D/QoS）；论文/博客问答 |
| 19:01–31:20 | GIE/EPP 路由、deployer、请求流逐步日志 |
| 31:20–34:20 | KV cache aware routing 现场 demo（约 **3 s** 冷填充、Same pod） |
| 34:20–39:44 | A100 曲线 + H100 **S1/S2/S3**（**3× / ~50% / 2×**） |
| 39:44–49:16 | Next steps 与 Q&A（多节点、Meetup、冷启动、NIXL 装模、vLLM 启动加速） |
