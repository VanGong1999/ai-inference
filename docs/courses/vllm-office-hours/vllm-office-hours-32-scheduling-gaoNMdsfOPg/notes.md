# vLLM Office Hours #32｜Intelligent Inference Scheduling with vLLM and llm-d（2025-09-11）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场、**Michael Goin** 的近两周社区更新，以及 **Abdullah Gharaibeh**、**Kaushik Mitra**（Google）与 **Nili Guy**（IBM）专题：**Kubernetes Inference Gateway（IGW）**、**EPP / Scorer**、**Load-aware / Prediction-based / Prefix-aware / Disaggregated / DP-aware Scheduling**，以及全程问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #32] Intelligent Inference Scheduling with vLLM and llm-d - September 11, 2025** |
| 视频 | https://www.youtube.com/watch?v=gaoNMdsfOPg |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 29** 集） |
| 时长 | **约 1:01:01** |
| 场次 / 上传 | 场次 **September 11, 2025**；频道上传约 **2025-09-12**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080** |
| 主持 | **Saša Zelenović**（字幕常写成 Sasha） |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Abdullah Gharaibeh**（Sr. Staff Software Engineer, Google）、**Kaushik Mitra**（Sr. Software Engineer, Google）、**Nili Guy**（R&D Manager, AI Infrastructure – Hybrid Cloud, IBM） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/10jUKRVfjLonnFv3ul-d8GNZb0q1K3-j_gCNMeBPn2uA/)（导出 PDF **32** 页 → 本笔记主 deck **1920×1080**；交付截图 **38** 张，含现场帧） |
| llm-d | https://github.com/llm-d/llm-d · 博客 https://llm-d.ai/blog/intelligent-inference-scheduling-with-llm-d |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro to vLLM office hours |
| 04:00 | Community and vLLM updates (past 2 weeks) |
| 18:24 | Intelligent Inference Scheduling with llm-d |

**字幕说明**：本笔记口播依据 **yt-dlp（`youtube:player_client=tv_embedded`）拉取的 YouTube 英文自动字幕**（`en` VTT）。专名、数字、表格以**屏幕与官方幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**llm-d**→LLMD/L&D、**Saša**→Sasha、**Goin**→Going、**Nili**→Neilie/Neil、**Kaushik**→Koshik/Kosik、**TTFT**→TTF、**TPOT**→Tapot、**Qwen**→Quen、**SGLang**→SG lang、**Dynamo**→Dynamo smart router 等）。

**画面说明**：课件与现场画面均为完整 **1920×1080** 的 16:9 帧，现场画面右侧保留讲者摄像头条。收尾问答阶段共享画面停在 **DP Aware Scheduling**。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [Welcome 与 Meetup 预告](#2-welcome-与-meetup-预告)
3. [近两周更新与 Meetup 预告](#3-近两周更新与 Meetup 预告)
4. [What is vLLM](#4-what-is-vllm)
5. [vLLM Recipes](#5-vllm-recipes)
6. [Inside vLLM 解剖文与 Modal Notebook](#6-inside-vllm-解剖文与-modal-notebook)
7. [Defeating Nondeterminism](#7-defeating-nondeterminism)
8. [MoonshotAI Checkpoint Engine](#8-moonshotai-checkpoint-engine)
9. [Multimodal Output Processing](#9-multimodal-output-processing)
10. [专题交接](#10-专题交接)
11. [为何需要 LLM 优化的推理调度](#11-为何需要-llm-优化的推理调度)
12. [Kubernetes Inference Gateway](#12-kubernetes-inference-gateway)
13. [IGW APIs 与架构](#13-igw-apis-与架构)
14. [EPP 参考实现](#14-epp-参考实现)
15. [Load-aware Scheduling](#15-load-aware-scheduling)
16. [Prediction-based Scheduling](#16-prediction-based-scheduling)
17. [Classifier 单工作负载结果](#17-classifier-单工作负载结果)
18. [Disaggregated Serving](#18-disaggregated-serving)
19. [Prefix-aware Scheduling（estimate）](#19-prefix-aware-schedulingestimate)
20. [Precise Prefix-aware（llm-d）](#20-precise-prefix-awarellm-d)
21. [DP Aware Scheduling](#21-dp-aware-scheduling)
22. [Get involved](#22-get-involved)
23. [问答](#23-问答)
24. [工程经验](#24-工程经验)
25. [数字核对与口播勘误](#25-数字核对与口播勘误)
26. [本场关键链接速查](#26-本场关键链接速查)
27. [附录：本场时间线](#27-附录本场时间线)

---

## 1. 开场与嘉宾

![标题页：Office Hours #32 与四位嘉宾](slides/01_title.webp)

![现场开场（右侧摄像头条）](slides/32_live_open.webp)

**Saša** 欢迎大家来到双周 **vLLM Office Hours**。本场主题：**Intelligent Inference Scheduling with vLLM and llm-d**。嘉宾：

- **Michael Goin**（Red Hat · vLLM Committer）——常规社区更新；
- **Abdullah Gharaibeh**、**Kaushik Mitra**（Google）；
- **Nili Guy**（IBM · AI Infrastructure – Hybrid Cloud）。

口播强调：本场是完全开放的社区空间，欢迎举手、聊天提问；YouTube / X 直播聊天也会被关注。Michael 已连续参加约 **32** 场 Office Hours。

---

## 2. Welcome 与 Meetup 预告

![Welcome：互动、录像、Meetup](slides/02_welcome.webp)

Housekeeping：

- 保持互动：发言或聊天均可；
- 本场录像并直播（YouTube / X）；
- 跟进问题可去 **vLLM Developer Slack**；
- Meetup 预告（幻灯）：**Austin (9/17)**、**Boston (9/18)**、**Toronto (9/25)**、**Melbourne (11/11)**。

---

## 3. 近两周更新与 Meetup 预告

![What’s new / Upcoming](slides/03_whats_new.webp)

**Michael** 开场：本场没有正式 release 解读，但 **v0.10.2** 预计本周末或最迟周一切出。左侧 **vLLM Project Update**：

- **vLLM Recipes**
- **Inside vLLM**（Anatomy 博客）
- **Defeating Nondeterminism in LLM Inference**
- **MoonshotAI’s Checkpoint Engine**
- **Serving Geospatial, Vision, and Beyond**（Multimodal Output）

右侧 **Upcoming**：

| 时间 | 场次 |
| --- | --- |
| **TODAY** | **Intelligent Inference Scheduling** with vLLM and **llm-d** |
| **Sept. 25** | Deep dive into **Mamba and Hybrid Model Support** in vLLM |
| **Oct. 9** | **AI-Powered vLLM Semantic Router** |

---

## 4. What is vLLM

![About vLLM：安装与生态](slides/04_about_vllm.webp)

![About vLLM：能力矩阵](slides/05_about_vllm_features.webp)

要点：

- 仓库 https://github.com/vllm-project/vllm
- `$ uv pip install vllm --torch-backend=auto`
- `$ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8`
- 指标卡：**Millions of Downloads** · **>1500 Contributors** · **>20 Sponsors**
- 模型族：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite
- 后端：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / Ascend / CPU

能力矩阵强调：LLM class + OpenAI-compatible server；**>100** 架构；量化（INT8/FP8/INT4/NVFP4/MXFP4/KV Cache）；**Chunked Prefill / Prefix Caching / Multi LoRA / Speculative Decoding / Disaggregated Prefill**；TP/PP/EP/DP 等。

---

## 5. vLLM Recipes

![vLLM Recipes](slides/06_recipes.webp)

- 站点：https://docs.vllm.ai/projects/recipes
- 仓库：https://github.com/vllm-project/recipes

欢迎贡献真实部署 recipe。

---

## 6. Inside vLLM 解剖文与 Modal Notebook

![Inside vLLM Anatomy 博客](slides/07_anatomy_blog.webp)

![Modal step-by-step Notebook](slides/08_modal_notebook.webp)

- 博客：https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html
- Modal Notebook：https://modal.com/notebooks/modal-labs/_/nb-x2wXrLH7aqi7HGVQ8Fosh2

---

## 7. Defeating Nondeterminism

![Defeating Nondeterminism](slides/09_nondeterminism.webp)

- Thinking Machines 博客：https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- vLLM PR：https://github.com/vllm-project/vllm/pull/24583

---

## 8. MoonshotAI Checkpoint Engine

![Checkpoint Engine](slides/10_checkpoint_engine.webp)

- https://github.com/MoonshotAI/checkpoint-engine
- 相关 X 帖：Rebellions、Kimi/Moonshot 动态（幻灯给出链接）

口播：训练侧权重同步到推理侧的工程实践，社区反馈很热烈。

---

## 9. Multimodal Output Processing

![Beyond text generation](slides/11_multimodal_output.webp)

- 博客：https://blog.vllm.ai/2025/09/05/beyond-text-generation.html

覆盖 geospatial / vision 等多模态**输出**处理，而不只是多模态输入。

---

## 10. 专题交接

![Today’s special topic](slides/12_special_topic.webp)

![现场专题开场（右侧摄像头条）](slides/33_live_special_topic.webp)

三位主讲：**Abdullah**、**Kaushik**、**Nili**。Abdullah 先澄清：本场说的 **scheduling** 不是 vLLM **引擎内部**调度，而是跨多台 model server 的 **请求调度 / 智能负载均衡**；同类物如 **SGLang Router**、**Dynamo** 的智能路由。

---

## 11. 为何需要 LLM 优化的推理调度

![Why LLM-optimized Inference Scheduling](slides/13_why_llm_scheduling.webp)

核心论点：

- LLM 请求 **QPS 更低**，但单请求 **更贵、更不均匀**；
- 传统 **random / round-robin** 容易造成不均衡；
- 需要负载均衡器**主动管理**请求，例如：
  - 针对延迟目标识别饱和点；
  - **Prefix-aware** 放置；
  - **LoRA-aware** 调度；
  - **Disaggregated serving** 管理与负载均衡。

---

## 12. Kubernetes Inference Gateway

![The Kubernetes Inference Gateway](slides/14_inference_gateway.webp)

**IGW** 是 k8s-native Inference Gateway：在 Gateway API 上扩展 API/协议，把自定义 **endpoint picking** 部署成服务。设计目标：

1. **最大可扩展性**——可自带或扩展参考 EPP；
2. 为 **self-hosted** 模型优化请求调度；
3. 与云厂商负载均衡有清晰集成路径。

---

## 13. IGW APIs 与架构

![Inference Gateway APIs](slides/15_igw_apis.webp)

![Inference Gateway Architecture](slides/16_igw_architecture.webp)

口播要点：用 Gateway / HTTPRoute / **InferencePool** 等 CRD 描述模型服务池；Gateway 通过 **Envoy ext-proc** 调用 **Endpoint Picker（EPP）** 做智能选端。EPP 循环大致是：**发现 → 过滤 → 打分（scorers）→ 选择**。

---

## 14. EPP 参考实现

![The EPP Reference Implementation](slides/17_epp_reference.webp)

- 上游提供 EPP 参考实现；
- **可插拔**：主要扩展点是 **out-of-tree scorers**。

Abdullah：**scorer** 决定「哪个 model server 分更高」——例如队列更短、前缀匹配更长的服务器得分更高。

---

## 15. Load-aware Scheduling

![LLM load-aware Scheduling](slides/18_load_aware.webp)

![KV-cache 更均匀、近饱和仍少排队](slides/19_load_aware_kv_queue.webp)

![更好的尾部 TTFT](slides/20_load_aware_ttft.webp)

![现场：Load-aware 图（右侧摄像头条）](slides/34_live_load_aware_charts.webp)

要点：

- 上游 EPP 含 **load-aware** scorer；
- 从 model server 抓取 **queue** 与 **KV-cache utilization**；
- 启发式基于 **queue length / KV-cache** 阈值；
- 在接近饱和时改善 **尾延迟**。

屏幕对比（Traditional LB vs GKE Inference Gateway）：

- 右侧阶段 KV-cache 利用率在多 pod 间**明显更均匀**；
- Average Queue Size 在 IGW 阶段贴近 **0**；
- TTFT 的 p50/p90/p95 抖动显著收敛。

中部文案：**「Kv-cache utilization is much more uniform across servers, and requests are not yet getting queued near saturation」**；下一页：**「Requests are not getting queued near saturation, leading to better tail TTFT latency.」**

---

## 16. Prediction-based Scheduling

![Prediction-based Scheduling 总览](slides/21_prediction_based.webp)

![Model details：XGBoost](slides/22_prediction_model.webp)

![Coding Workload 结果](slides/23_prediction_coding.webp)

![Chatbot Workload 结果](slides/24_prediction_chatbot.webp)

**Kaushik**：下一代负载均衡在打分前预测该请求在各 server 上的 **TTFT / TPOT**，并用流式返回做 **online learning**。

**模型**：**XGBoost quantile regression**（预测 P90/P95 一类分位数）。特征包括：

- **KV Cache Usage Percentage**
- **Input Length**（词数作 token 代理）
- **Number of Requests Waiting / Running**
- **Number of Tokens Generated**（流式，供 TPOT）
- **Prefix Cache Score**（供 TTFT）

**基础设施与 SLO（屏幕原文）**：

- H100 80GB vLLM servers；若无法满足 SLO 则 **shed load**；
- **Chatbot**（ShareGPT）：p90 TTFT **<200 ms**，p90 TPOT **<100 ms**；
- **Coding**（Python Code dataset）：p90 TTFT **<100 ms**，p90 TPOT **<40 ms**。

Coding / Chatbot 两页均对比 **prediction based routing** vs **kv cache - queue based routing**：高请求率下，预测路由能更久地贴着红色 SLO 虚线，而 queue-based 曲线会明显冲破阈值。

---

## 17. Classifier 单工作负载结果

![Classifier：6×H100](slides/25_prediction_classifier.webp)

**Infrastructure: 6 H100 80GB vLLM servers**

- Single Workload：**Classifier**
- Prompts：长、高方差（avg **2000** ± **2000**）
- Outputs：短（**5** tokens）

对比三条曲线：**prediction based routing** / **k8 load balancing** / **kv-queue based routing**。即便**没有显式 SLO**，预测路由在 p90 TTFT / TPOT 随请求率上升时也更稳。

---

## 18. Disaggregated Serving

![Scheduling for Disaggregated Serving](slides/26_disagg_serving.webp)

![Disaggregated Serving Preliminary Results](slides/27_disagg_results.webp)

![现场：Disagg 结果图（右侧摄像头条）](slides/35_live_disagg.webp)

**Nili / Abdullah**：Prefill（算 KV，偏 compute-bound）与 Decode（生成 token，偏 memory-bound）可拆到不同 worker；调度器可决定是否拆分、以及 KV 如何传递。

结果页标题（屏幕）：

**Llama-4-Scout-17B-16E-Instruct-FP8 | 2 Nodes (IB): 8xH200 | 5000 ISL | 250 OSL**

图例：

- **4tp4**（橙）：非拆分基线；
- **pd-4ptp2-2dtp4**（绿）：拆分 prefill/decode。

点旁印着并发标签：**16 / 32 / 64 / 128 / 256 / 512**。绿线在中高并发段把 per-GPU 吞吐 frontier 往上推；口播称仍是 **preliminary results**。

---

## 19. Prefix-aware Scheduling（estimate）

![Prefix-aware：estimation + 成功率图例](slides/28_prefix_estimate.webp)

![现场：Prefix estimate 图（右侧摄像头条）](slides/36_live_prefix_estimate.webp)

上游 EPP 的 prefix scorer 跟踪各 server 上前缀的 **estimation**，匹配更长者得分更高。

图例（屏幕，**是成功率，不是加速比**）：

- 蓝：**prefix(estimate) & load(queue) scorers `[100% success]`**
- 橙：**prefix(estimate) scorer `[55% success]`**

在 shared prefix synthetic load 下：只做 prefix、不做 load 时，高 QPS 成功率掉到约 **55%**，TTFT 飙升、吞吐趴地；加上 load scorer 后成功率 **100%**，TTFT 贴近 0、吞吐随 QPS 近似线性。

口播强调：**前缀重的工作负载也必须结合 load**，否则所有流量会砸向「前缀最热」的少数 pod。

---

## 20. Precise Prefix-aware（llm-d）

![Precise prefix-aware](slides/29_prefix_precise.webp)

![现场：Precise prefix 图（右侧摄像头条）](slides/37_live_prefix_precise.webp)

**llm-d** 提供 **precise** prefix scorer：跟踪各 server 前缀的 **exact** 状态（而非估计），再结合 load。

页脚（屏幕）：**Llama-3.1-70B across 4 pods (4 NVIDIA H100 GPUs each)**

对比曲线含 **precise-prefix-cache_load**、**estimate-prefix-cache_load**、**random**、**load**。precise+load 在 TTFT 与总吞吐上显著优于估计版与朴素策略。

---

## 21. DP Aware Scheduling

![DP Aware Scheduling](slides/30_dp_aware.webp)

![现场问答：DP Aware 页（右侧摄像头条；聊天有 Clayton 路线图链接）](slides/38_qa_dp_aware.webp)

**Currently under development**：

- 单个 Kubernetes pod 内跑 **多个 vLLM engines**，各自暴露 inference / metrics **HTTP port**；
- 目标：把 inference scheduler 当作 vLLM 的 **外部负载均衡**；
- **InferencePool** 已扩展支持 **multiple TargetPorts**。

架构图：External LB → 各 Node 上的 API Server / AsyncLLM ↔（ZMQ）Engine Core；Node 内可有 **DP Coordinator**。

---

## 22. Get involved

![Get involved](slides/31_get_involved.webp)

- 贡献 / 评论 PR / RFC / good first issue；
- 反馈 Office Hours；
- 加入 **vLLM Developer Slack**；
- 加入 Red Hat 的 vLLM 工程招聘。

---

## 23. 问答

本场问答穿插在专题中，收尾阶段共享画面停在 **DP Aware** 页。

**Q（Push · DigitalOcean）：queue-based vs prediction-based 之外，prefix-cache 路由有多重要？**  
**A（Kaushik）**：非常重要——前缀命中会**大幅降低 TTFT**；prefix cache score 在多 scorer 加权里通常权重很高。但要与 load 等分数一起用，避免过热。

**Q：Endpoint picker 如何看待「一 pod 多 server / 一 pod 单 server」？**  
**A（Abdullah）**：对 picker 来说都是独立 model engine；**DP** 场景会按 engine/port 维度选端。

**Q：vLLM data parallel 部署是否与 KV-cache aware scheduling 冲突？**  
**A（Nili）**：**不冲突**。现在会对每个 port / GPU 抓 metrics，具备 per-engine 的 KV / load 感知，反而把 scheduler 当作外部 LB 来用。

聊天中 **Clayton Coleman** 贴出路线图讨论：https://github.com/llm-d/llm-d/issues/146 。Michael 收尾邀请继续加入 **vLLM / llm-d** 社区与 Slack。

---

## 24. 工程经验

1. **区分两层调度**：引擎内 continuous batching ≠ 集群级 endpoint picking；本场聚焦后者。
2. **Scorer 可插拔**：load / prefix / prediction / PD / DP 都是同一 EPP 管道上的插件，可按工作负载组合。
3. **Prefix 必须配 Load**：屏幕上 estimate-only 仅 **[55% success]**，estimate+load 为 **[100% success]**——前缀亲和过强会制造热点。
4. **SLO 驱动可 shed**：Coding / Chatbot 用不同 p90 TTFT/TPOT；不达标就卸流量，而不是硬扛到尾延迟爆炸。
5. **预测特征要落地可观测性**：KV%、队列、running、流式已生成 token、prefix score 都依赖 vLLM metrics + gateway 侧状态。
6. **Disagg 看 frontier，不看单点**：结果图用并发标签 **16…512** 扫出 per-user speed vs per-GPU throughput 的 Pareto 前沿。
7. **DP 多端口是真实产品缺口**：多 engine/多 port 需要 InferencePool multi-TargetPort + 按 port 刮数。

---

## 25. 数字核对与口播勘误

| 项 | 屏幕 / 幻灯 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 播放列表位置 | 从上往下 **第 29** 集 | — |
| Prefix 图例 | **`[100% success]`** / **`[55% success]`**（**成功率**） | 勿当成加速比 |
| Coding SLO | p90 TTFT **<100 ms**，p90 TPOT **<40 ms** | 「100 and Tapot 40」 |
| Chatbot SLO | p90 TTFT **<200 ms**，p90 TPOT **<100 ms** | — |
| Classifier | **6×H100**；prompt avg **2000** ± **2000**；out **5** tokens | 「6 H100」 |
| Precise 页脚 | **Llama-3.1-70B across 4 pods (4 NVIDIA H100 GPUs each)** | — |
| Disagg 标题 | **Llama-4-Scout-17B-16E-Instruct-FP8 \| 2 Nodes (IB): 8xH200 \| 5000 ISL \| 250 OSL** | 「L&D / Scout」 |
| Disagg 点旁 | 并发 **16 / 32 / 64 / 128 / 256 / 512** | 口播「4tp4 / pd…」 |
| 专名 | vLLM / llm-d / Nili / Kaushik / Abdullah / Saša / Goin | VLM、LLMD、Neilie、Koshik、Sasha、Going |

---

## 26. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=gaoNMdsfOPg |
| 幻灯 | https://docs.google.com/presentation/d/10jUKRVfjLonnFv3ul-d8GNZb0q1K3-j_gCNMeBPn2uA/ |
| llm-d | https://github.com/llm-d/llm-d |
| 调度博客 | https://llm-d.ai/blog/intelligent-inference-scheduling-with-llm-d |
| vLLM | https://github.com/vllm-project/vllm |
| Recipes | https://github.com/vllm-project/recipes |
| Anatomy 博客 | https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html |
| Nondeterminism PR | https://github.com/vllm-project/vllm/pull/24583 |
| Checkpoint Engine | https://github.com/MoonshotAI/checkpoint-engine |
| Multimodal output 博客 | https://blog.vllm.ai/2025/09/05/beyond-text-generation.html |
| DP/调度路线讨论 | https://github.com/llm-d/llm-d/issues/146 |
| 报名 | https://red.ht/office-hours |

---

## 27. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–04:00 | Saša 开场、Welcome、Meetup |
| 04:00–18:24 | Michael 社区更新与博客速览 |
| 18:24–约 37:30 | Abdullah：动机、IGW、EPP、Load-aware |
| 约 37:30–约 50:00 | Kaushik：Prediction-based、SLO、Classifier；穿插提问 |
| 约 50:00–约 58:30 | Nili / Abdullah：Disagg、Prefix estimate/precise、DP-aware |
| 约 58:30–01:01:01 | 收尾问答与社区号召 |
