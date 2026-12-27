# vLLM Office Hours #21：vLLM Production Stack 深度解析（课程笔记）

> 播放列表第 41 集 · 中文课程笔记（截图来自视频画面，时间戳可直接跳转回看）

| 项目 | 内容 |
|---|---|
| 视频 | [vLLM Office Hours #21 - vLLM Production Stack Deep Dive - March 6, 2025](https://www.youtube.com/watch?v=0ZVu0A4wWQg) |
| 频道 | Neural Magic（现属 Red Hat） |
| 时长 | 1:03:32 |
| 发布日期 | 2025-03-07（录制于 2025-03-06） |
| 讲者 | Michael Goin（Neural Magic / Red Hat 首席工程师，vLLM Committer）；Yihua Cheng（芝加哥大学计算机博士生，LMCache 与 vLLM Production Stack 核心开发者）；主持人 Saša Zelenović（Neural Magic） |
| 相关链接 | 项目仓库 https://github.com/vllm-project/production-stack ；LMCache https://github.com/LMCache/LMCache ；性能博客 https://blog.lmcache.ai/ ；[会议幻灯片](https://docs.google.com/presentation/d/1sE4IVpgPv4gGMJqv6iXJYOyd0Qm4PH__/) |

> 说明：笔记依据 YouTube 英文自动字幕 + 幻灯片画面整理。自动字幕把 "vLLM" 常识别成 "VRM/VLM"、把 "LMCache" 识别成 "MCache/AMCache"，笔记中已统一更正。视频内容反映的是 **2025 年 3 月** 的状态，部分"即将支持/路线图"条目之后可能已经变化，使用前请以官方文档为准。

---

## 一句话概述

前 15 分钟由 Michael 介绍 vLLM 近况，重点是 **vLLM V1 即将默认开启**（附带自动回退到 V0）；后 45 分钟由 Yihua 深入讲解 **vLLM Production Stack**：一个社区驱动、面向 Kubernetes 的 vLLM 大规模分布式部署方案，核心是 **智能请求路由器（Router）** 和基于 **LMCache 的 KV Cache 网络**。

## 学习目标

学完本课你应该能够：

1. 说清楚 vLLM V1 默认开启后的行为、`VLLM_USE_V1` 环境变量三种取值的含义，以及哪些功能 V1 支持、暂不支持、不再计划支持。
2. 说明为什么"单机 vLLM 很强"不等于"规模化部署容易"，以及 Production Stack 要解决哪些痛点。
3. 画出 Production Stack 的总体架构（核心层 / 集成层 / 基础设施），并用两条 `helm` 命令完成部署。
4. 理解 Router 的模块划分：请求改写 → 模型路由 → 实例路由（过载检测 + 实例亲和）→ 转发；掌握 **会话粘性（session stickiness）** 的配置方法与 **前缀感知路由（prefix-aware）** 的算法流程。
5. 理解 **请求迁移（request migration）** 如何实现容错。
6. 理解 LMCache 的 KV Cache 存储/检索、高性能卸载、**池化模式 vs 点对点模式**、**预取（prefetch）**、`StorageBackend` 扩展接口，以及压缩、拼接（CacheBlend）、跨模型转换、离线更新四种高级优化。

---

## 目录

1. 开场与 vLLM 项目动态（00:00–08:57）
2. vLLM V1 默认开启（08:57–14:41）
3. Production Stack 简介与架构（14:41–25:52）
4. Router 路由器详解（25:52–39:21）
5. 关于路由的问答（39:21–44:15）
6. KV Cache 网络与 LMCache（44:15–56:16）
7. LMCache 高级优化（53:40–56:50）
8. 路线图与 KV Cache 问答（56:50–63:32）
9. 重点总结 · 注意事项/易错点 · 关键术语表

---

## 1. 开场与 vLLM 项目动态（00:00–08:57）

![开场标题页](images/00-30.webp)
*00:30 — 标题页：vLLM Office Hours #21，特别主题：vLLM Production Stack。讲者 Michael Goin 与 Yihua Cheng。*

- vLLM Office Hours 是每两周一次的社区直播答疑，本期是第 21 期。
- 从这一期开始，录像会在直播结束后**几分钟内**就出现在 X、LinkedIn、YouTube 上（以前需要 48 小时以上），之后也会放到 Office Hours 页面。
- 课后问题可以去 **vLLM 开发者 Slack** 提问。

![What's New](images/04-45.webp)
*04:45 — 过去两周的新动态。*

幻灯片要点：
- **vLLM 项目更新**：下一个版本将**默认启用 vLLM V1**（带自动回退到 V0，幻灯片原文漏写了 "V0"，Michael 口头更正）。Michael 强调"不用担心你现有的用法会坏掉"。
- **后续 Office Hours**：3 月 27 日 #22「vLLM V1 介绍」；4 月 10 日 #23、4 月 24 日 #24（主题待定）。欢迎社区成员申请来讲自己怎么用 vLLM。
- **美东 vLLM Meetup**：3 月 11 日在波士顿（剑桥），当天是报名截止日。

![About vLLM](images/05-45.webp)
*05:45 — 关于 vLLM："开源模型服务的事实标准"。*

- 快速、易用、宽松许可的开源推理服务器，`pip install` 后一条命令即可服务模型。幻灯片示例命令：

```bash
vllm serve neuralmagic/Meta-Llama-3.1-405B-Instruct-FP8 --tensor-parallel-size 8
```

- 支持数十种模型架构，持续吸收 SOTA 推理加速研究；硬件后端包括 NVIDIA GPU、AMD GPU、Google TPU、AWS Neuron、Intel Gaudi、x86/ARM CPU。
- GitHub Star 已**突破 4 万**（幻灯片的 Star 曲线截至 2025-02-17，约 3.6 万），增长几乎是线性的；数百万下载、800+ 贡献者、20+ 赞助方。
- 推理功能全覆盖：文本 / Embedding / 多模态 / 奖励模型（可用于 RLHF 流程）；量化 INT8、FP8、GPTQ、AWQ、KV Cache 量化；Chunked Prefill、自动前缀缓存、Multi-LoRA、投机解码、Disaggregated Prefill；工具调用、结构化输出、logprobs；张量并行、流水线并行，以及新加入的数据并行、专家并行。

![About Neural Magic](images/07-30.webp)
*07:30 — Neural Magic（Red Hat）对 vLLM 的贡献。*

- 推理 kernel（FP8/INT8 CUTLASS scaled_mm、W4A16 Marlin/Machete、2:4 稀疏、MoE Grouped GEMM）；torch.compile 集成；降低系统开销（V1 的 AsyncLLM、EngineCore）；生产功能（Prometheus 指标、Grafana 仪表盘、开源集成）；压缩工具 `llm-compressor` 与 `compressed-tensors`。

![量化 DeepSeek-R1 博客](images/08-15.webp)
*08:15 — 推荐博客：量化版 DeepSeek-R1 蒸馏模型。*

- 基于 DeepSeek-R1-Distill 系列发布了开源量化推理模型。
- **FP8 与 INT8** 量化在所有测试的推理基准和模型规模上几乎完全恢复精度，**只有最小的 INT8 1.5B 模型是 97%**。
- **INT4**：7B 及以上恢复 97%+，1.5B 约 94%。
- 在 vLLM 0.7.2 上验证，推理性能最高提升 **4 倍**。
- Michael 的观点：只要量化方法"做对"，即使量化得比较激进，在长上下文的推理基准上也能很好地保住精度。

---

## 2. vLLM V1 默认开启（08:57–14:41）

![V1 默认开启](images/09-30.webp)
*09:30 — 下一个版本将默认启用 V1；右侧是 Llama-8B（1×H100）与 Llama-70B（4×H100）的延迟—QPS 曲线，红线 V1 在高负载下延迟明显低于蓝线 V0。*

**版本说明**：即将到来的大版本**不叫 1.0，大概率是 0.8**，但会默认开启 V1。

**为什么重要**：部署 Llama 这类标准文本/多模态模型且不用特别冷门的功能时，V1 会自动生效，吞吐和延迟（TPOT、TTFT）都会变好，而且**不需要调参**：不用再调 chunked prefill、`max_num_batched_tokens`、`max_num_seqs`，也不用为 multi-step 解码调 `num_scheduler_steps`。

**`VLLM_USE_V1` 环境变量的三种情况**（幻灯片原文）：

| 设置 | 行为 |
|---|---|
| 不设置（默认） | 对"已支持的功能"启用 V1；遇到实验性/不支持的功能**自动回退 V0**。这将成为 vLLM 的默认行为 |
| `VLLM_USE_V1=1` | 对已支持 + 实验性功能启用 V1；遇到不支持的功能**直接报错** |
| `VLLM_USE_V1=0` | 禁用 V1，始终使用 V0 |

```bash
# 想确保永远不用 V1：
export VLLM_USE_V1=0
```

**会自动回退到 V0 的情况**（口头举例）：运行 Embedding 模型；使用 FP8 KV Cache；注意力后端用 xFormers 或 FlashInfer；CUDA/ROCm/TPU 以外的硬件后端。

![V1 功能矩阵](images/10-30.webp)
*10:30 — V1 功能支持矩阵。*

**✅ 现在已支持**
- 文本与多模态模型（只剩少数多模态模型还在适配）
- 张量、流水线、数据、专家并行（数据并行是 V1 新增的）
- 硬件：CUDA、ROCm、TPU
- 注意力：FlashAttention（含 FA2、FA3）、MLA（FlashMLA、Triton MLA），重点保证 DeepSeek V3 在 V1 上又快又能用
- **前缀缓存（Prefix caching）：V1 中默认开启**，几乎没有额外开销，不需要手动指定
- 结构化输出：**目前只有 xgrammar 后端**。如果依赖 outlines 的功能，请显式使用 V0（outlines 等后端正在移植）
- 投机解码：大部分还不支持，**只支持 Ngram**；目标是让 Ngram 默认开启且只带来收益
- Logprobs：支持（评测可以跑），但**目前需要关闭前缀缓存**（正在修）
- LoRA：支持，仍在优化，但已比 V0 快

**🚧 即将支持**：FP8 KV cache、更多投机解码（尤其 MTP）、KV transfer、结构化输出回退（非 xgrammar）、开启前缀缓存时的 Prompt Logprobs、更多注意力后端。
**🚧 待支持的模型**：Embedding 模型、Mamba（SSM）模型、Encoder-Decoder 模型。

**❌ 不计划支持**
- **Preemption mode**：没发现指定不同抢占模式有用，统一用"重计算（recompute）"抢占。
- **Multi-step scheduling**：在 V1 中**完全移除**。V1 是单步流程，不再需要 multi-step 来换性能，移除后复杂度大降。
- **`best_of` 采样**：已废弃（用的人少，多数 API 也已废弃）。但 **并行采样（n>1）和 beam search 仍然支持**。
- **按请求指定 logits processor**：仍可自定义，但只能在离线 `LLM` API 或启动服务器时指定，不能每个请求单独传。
- **Prompt Adapters**：不计划支持，适配器只保留 LoRA 形式。

---

## 3. Production Stack 简介与架构（14:41–25:52）

![大纲](images/15-30.webp)
*15:30 — Yihua 的大纲：Production Stack 简介 → Router 优化 → KV Cache 优化 → 路线图。主题是"用 vLLM Production Stack 高效地多节点部署 vLLM"。*

### 3.1 什么是 Production Stack

![What is Production Stack](images/17-10.webp)
*17:10 — 社区驱动、隶属 vllm-project、专注 vLLM 大规模生产部署的项目。*

- **社区驱动**：IBM Research、Red Hat、vLLM 团队以及许多个人都在积极贡献。
- **生产部署**：在 vLLM 周边提供容错、请求路由、自动扩缩容、LoRA 管理、可观测性等能力。
- **云原生**：支持 Kubernetes 生态和主流云厂商。

### 3.2 为什么需要它

![Why Production Stack](images/18-10.webp)
*18:10 — vLLM 是最好的推理引擎之一，但规模化服务仍有挑战。*

社区常见痛点：
- 怎么做云原生部署
- 生产负载下延迟高、成本高
- 怎么**聪明地**做负载均衡和请求路由，以充分利用**前缀缓存**
- 故障恢复慢、自动扩缩容难

### 3.3 总体架构

![总体架构](images/19-30.webp)
*19:30 — 三层架构：核心 / 集成层 / 基础设施。*

- **核心（"the Core"）**：vLLM + Router + LoRA 管理 + KV Cache 网络（跨实例卸载与传输 KV Cache）+ Metrics（可观测性与指标收集）。
- **集成层**：**K8s 集成**：已有 Helm Chart 和 Kubernetes 部署 YAML，正在开发 **CRD**，让它更像一个 Operator；**Ray 集成**：把核心逻辑跑在 Ray 集群上。
- **基础设施**：分布式服务器上的 Kubernetes 等。

### 3.4 核心功能与组件

![核心功能与组件](images/21-00.webp)
*21:00 — 右侧组件图：云原生 Router、Autoscaling 逻辑、Metrics Server，每个 vLLM 带 KV Cache 和 LoRA Loader，底层是 KV cache network 与 LoRA manager。*

| 目标 | 功能 |
|---|---|
| 易用 | 一键云原生部署；易观测（内置可观测性仪表盘的参考实现） |
| 更好性能 | **智能请求路由**（更好的负载均衡 + 更好地利用 vLLM 前缀缓存）；**KV Cache 传输网络**（跨实例共享 KV Cache） |
| 生产级特性 | LoRA 管理、自动扩缩容、容错 |

### 3.5 一键部署

![一键部署](images/21-45.webp)
*21:45 — 用 Helm 两条命令部署。*

```bash
# Adding the helm chart repo
helm repo add vllm https://vllm-project.github.io/production-stack

# Installing production stack to the K8s cluster
helm install vllm vllm/vllm-stack -f tutorials/assets/values-01-minimal-example.yaml
```

- GitHub 仓库里有大量教程：怎么装基础 Kubernetes 环境、怎么在 K8s 上装 Production Stack、怎么在 EKS / GKE 等云上部署。
- **注意**：当时官方文档站还在建设中，教程以 GitHub 仓库 `tutorials/` 目录为准。`values-01-minimal-example.yaml` 是仓库里的示例配置文件，需要先 clone 仓库或者换成自己的 values 文件。

### 3.6 性能对比

![性能对比](images/23-30.webp)
*23:30 — 80 个并发用户进行多轮对话；2 台 A100 80G 服务器跑 Llama-8B。左图 TTFT，右图 TPOT，横轴 QPS。*

- 对比对象：**KServe、AIBrix**（当时的开源方案）。
- **TTFT（首 token 延迟，即响应延迟）**：Production Stack 在 0.1–1.3 QPS 范围内基本保持在 1 秒左右，到 1.5 QPS 约 3 秒；KServe/AIBrix 在 0.5–0.9 QPS 就飙升到 10 秒以上。
- **TPOT（每个输出 token 的时间，即生成速度）**：Production Stack 在 1.5 QPS 时仍不到 40ms；对手在 0.3–0.7 QPS 后迅速上升超过 70ms。
- 收益来源：**路由算法 + KV Cache 共享**。
- 基准脚本、负载、教程都公开在 GitHub（如 `tutorials/07-benchmark-multi-round-qa-single-gpu.md`），更全面的多模型、多负载、多 QPS 结果见 https://blog.lmcache.ai/ 。

**插入的两个问答（24:30 左右）：**
- 问：会支持 **Prefill/Decode 分离（PD 分离）** 实例吗？能否在 Router 内嵌 proxy、让 P 和 D 独立扩缩？答：**计划做**，正在设计 disaggregated prefill 的接口，很快发布。
- 问：用的是 **Kubernetes Gateway API Inference Extension** 吗？答：目前 Router 核心逻辑在 Production Stack 仓库里，**路线图上**计划与 Kubernetes Gateway API 和 Envoy 集成，以符合生产标准。

---

## 4. Router 路由器详解（25:52–39:21）

### 4.1 路由器该做什么

![路由器该做什么](images/26-40.webp)
*26:40 — vLLM 负责以最快速度服务单个请求；但在它之上还有很多需求。*

四个核心问题：**请求发给谁？负载怎么均衡？某个 vLLM 挂了怎么办？如何加入自定义路由逻辑？**
设计理念："由社区需求驱动，并且容易加自定义功能"。

### 4.2 功能速览

![路由器功能速览](images/28-00.webp)
*28:00 — Router 功能清单。*

- **智能路由与负载均衡**：会话粘性；前缀感知的负载均衡；可扩展的新路由算法接口
- **通过请求迁移实现容错**
- **NLP 感知路由**：语义缓存；PII（个人身份信息）检测（社区贡献，来自 Red Hat）
- **Python 原生 + 性能保证**：智能决策逻辑用 Python 写，并有基准测试保证路由器**不会引入明显开销**

### 4.3 路由器在系统中的角色

![路由器的角色](images/29-00.webp)
*29:00 — 用户请求 → Router → 不同模型的 vLLM 部署 / 外部服务商 / 请求缓存。*

- 先把请求发到跑**不同模型**的 vLLM 部署，再在该部署内依据**前缀匹配或负载**选出**具体实例（Pod）**。
- 路线图：能路由到**外部服务商**（如 ChatGPT、Claude）；加入语义缓存/请求缓存。

### 4.4 核心模块

![路由器核心模块](images/30-30.webp)
*30:30 — 路由器核心模块与数据流（步骤 1–8）。*

路由器分两部分：
- **请求转发模块（数据面）**：请求转发、HTTP 处理。图中注明"**可以用 Rust 重写以获得更好性能**"。
- **路由逻辑（控制面，Python）**：为了可扩展性，**会长期保留 Python**。

请求流程：
1. 用户 Request → **Request rewriter（请求改写）** → Rewritten request
2. → **Model routing logic（模型路由）**：从"预配置后端列表"中选模型（如在 Llama-8B 和 Llama-70B 之间选）
3. → **Instance routing logic（实例路由）**：选定模型后，根据负载/统计信息选**具体副本**
4. → 真实 vLLM 实例 → Response

辅助模块：
- **Statistics scraper**：采集负载、QPS 等统计
- **Service discovery module（服务发现）**：发现故障、感知副本扩缩容，生成"可用实例"列表，让路由器跟上集群的最新变化

### 4.5 实例路由逻辑

![实例路由逻辑](images/32-30.webp)
*32:30 — 两个组件协作：过载检测器决定"不该用谁"，实例亲和决定"该用谁"。*

- **过载检测器（Overload detector）**：根据各实例的统计信息生成 **Available instances（可用实例）** 数据结构，交给实例亲和模块。已有：**QPS 感知**、**KV Cache 使用率感知**。
- **实例亲和（Instance affinity）**：在可用实例中选最终目标。已有：**会话粘性（Session stickiness）**、**前缀感知（Prefix-aware）**、**轮询（Round robin）**。

### 4.6 会话粘性（Session Stickiness）

![会话粘性](images/34-00.webp)
*34:00 — 应用端加自定义 Header，Router 配置会话路由，以及路由伪代码。*

场景：聊天应用里每个用户会话有自己的前缀，同一会话发到同一个 vLLM 后端能命中前缀缓存。Router 对应用暴露的就是**标准 OpenAI API**，只需要额外加 header。

**应用端（原样）：**

```python
extra_headers = {
    "my-session-id": session_id
}

# OpenAI API
response = client.chat.completions.create(
            messages=messages,
            model=model,
            # ... other parameters
            extra_headers = extra_headers)
```

**Router 配置（原样）：**

```yaml
routerSpec:
  routingLogic: "session"
  sessionKey: "my-session-id"
```

**路由逻辑（原样伪代码）：**

```text
if session_id not exist:
    route_based_on_qps()
    update_session_id_route()
else:
    route_based_on_session_id()
```

即：新会话按 QPS 选实例并记下映射；老会话直接发往之前的实例。
⚠️ `sessionKey` 的值必须和应用端 header 名**完全一致**（例中都是 `my-session-id`）。

### 4.7 前缀感知路由（Prefix-aware）

![前缀感知](images/35-00.webp)
*35:00 — 关键技术：基于分块的哈希前缀树（chunk-based hash trie）。对应 PR：[Feat] Prefix-aware routing and load balancing #239（KuntaiDu）。*

- 目标：找出与当前请求**前缀匹配最长**的实例。由 vLLM 社区核心成员 Kuntai Du 贡献（录制时该 PR 仍为 Open 状态）。
- **输入**：请求体（request body）
- **流程**：
  1. 把请求字符串**分块（Chunk）**
  2. 对每个块**计算哈希**
  3. 在 trie 中**查找**这些哈希，找到**最大匹配**
  4. 用这些哈希**更新** trie

### 4.8 请求迁移与容错

![请求迁移](images/36-00.webp)
*36:00 — 迁移请求：先通过 KV Cache 网络迁移该请求的 KV Cache，再让 Router 与新实例重新建立连接。*

当某个 vLLM 引擎挂掉（或其他原因）时：
1. 先把该请求的 **KV Cache** 从原 vLLM 迁移到另一个 vLLM；
2. Router 与新实例**重新建立连接**，**用户无感**。

![容错演示](images/37-00.webp)
*37:00 — 演示（`python3 netflix-demo.py 30080`，让模型"讲一个永不结束的长故事"）。*

- **默认方案**：实例挂掉后生成卡住约 30 秒不再输出，最后 Python 抛出运行时错误。
- **Production Stack**：杀掉 vLLM 服务器后，几秒内迁移到新服务器并**继续生成**。
- ⚠️ 讲者说明：这是一个**正在积极开发**的功能（当时为演示阶段）。

### 4.9 其他功能与未来工作

![其他功能](images/38-00.webp)
*38:00 — 请求改写模块、模型选择模块、服务发现模块。*

- **请求改写模块**：PII 保护
- **模型选择模块**：语义缓存、基于语义的路由
- **服务发现模块**：基于 K8s API 的实例发现与故障监控，实时更新路由器
- 核心是 Python 原生设计，便于扩展各种逻辑，也方便社区贡献。

![未来工作](images/39-30.webp)
*39:30 — Router 的未来工作。*

- 基于 **CRD** 的 Router 控制器（更适配云/生产系统）
- **Envoy 与 Gateway API** 集成
- 更好的过载检测与实例亲和算法
- 用 **Rust 或 Go** 重写数据面

---

## 5. 关于路由的问答（39:21–44:15）

| 问题 | 回答要点 |
|---|---|
| 能否拆分各组件（Router、LMCache）带来的性能收益？ | 之后会发更多带分解数据的基准博客。两者都重要：即使不用 KV Cache 传输、只用原生 vLLM，也需要 Router 提高 KV Cache 命中率，从而降低成本和延迟 |
| Production Stack 是 **AIBrix** 的替代品，还是可以一起用？ | 二者定位相同，都提供集群级 vLLM 服务。关键区别：Production Stack 更强调**核心可扩展**、更欢迎社区贡献；团队来自高校研究组，愿意把 Router 和 KV Cache 方面的研究优化带进来 |
| Router 是无状态的吗？能水平扩展吗？ | **能**。Router 从外部观察信息来做决策，可以水平扩展；设计目标是**多个 Router 对同一会话做出一致的决策** |
| 会跑 vLLM 的基准吗？ | 会在 Production Stack 上跑 vLLM 基准，也会向 vLLM 贡献更贴近分布式场景的基准 |
| 计划支持 **SGLang** 吗？ | 项目隶属 vLLM，但后端被当作 **OpenAI 兼容端点**，接 SGLang 应该不难；社区已经有人用它跑 **Ollama** |

---

## 6. KV Cache 网络与 LMCache（44:15–56:16）

### 6.1 为什么要共享 KV Cache

![KV Cache 机会](images/44-30.webp)
*44:30 — 跨推理引擎共享 KV Cache 可以降低延迟和成本。*

典型复用场景：**多轮对话、RAG、长文档问答、Agent**。这些场景里大量 prompt 被重复使用，最适合复用 KV Cache。

### 6.2 Production Stack 中的 KV Cache 网络

![KV Cache 网络](images/46-10.webp)
*46:10 — 基于 LMCache 的 KV Cache 网络：多个 vLLM 之上是共享层与全局 KV 查找（Global KV lookup）。*

LMCache（开源项目）提供 **KV Cache 共享接口**，同时是 **KV Cache 优化的后端**。三大好处：
1. **更快的 KV Cache 处理**：从 vLLM 卸载 KV Cache、注入回 vLLM、跨实例传输。
2. **跨实例共享**：既能实现**跨实例前缀缓存**，也能用于 **Disaggregated Prefill（PD 分离）**。
3. **vLLM 上游支持**：官方 connector 已合并进 vLLM，**不改代码**就能启用 LMCache。

### 6.3 存储与检索

![存储 KV Cache](images/47-15.webp)
*47:15 — Prefill 完成后，通过 LMCache 接口把 KV Cache 存到本地设备（CPU 内存、本地 SSD）或远端存储服务器（如 Redis）。*

![检索 KV Cache](images/47-40.webp)
*47:40 — 另一个 vLLM 实例收到请求时，通过全局 KV 查找取回 KV Cache 并注入，**跳过 prefill**，从而降低响应延迟和 GPU 时间。*

- 上游支持：团队成员提交的 PR 已在合并中，官方 vLLM 可以借助 LMCache 支持 **disaggregated prefill** 和 **CPU offloading**（幻灯片 PR 标题："[Feature] Support KV cache offloading and disagg prefill with LMCache connector #12953"）。

### 6.4 高性能 KV Cache 卸载

![高性能卸载](images/49-45.webp)
*49:45 — 左边是 vLLM 分页 KV 缓冲区（Physical KV blocks），右边是连续的 KV offloading buffer。*

- **朴素方案** 🐌：对**每个 block、每一层**调用一次 `cudaMemcpyAsync()`（或 PyTorch 的 tensor copy）。
  - 问题：vLLM 每页只有 **16 个 token**，一页的 KV Cache 只有几 KB；对这么小的对象做内存拷贝**跑不满 PCIe 带宽**，还要承担 kernel 启动开销，所以很慢。
- **LMCache 方案** 🏎️：用**优化的 CUDA kernel**，**一次 kernel 启动**就拷完所有 block、所有层的 KV Cache，卸载到 CPU 内存时**能跑满 PCIe 带宽**。

### 6.5 两种 KV Cache 传输模式

![池化模式](images/50-15.webp)
*50:15 — 池化模式（Pooling Mode）：共享远端存储（如 Redis），接口 `get(key) -> bytes`、`put(key, bytes)`。教程：production-stack/tutorials/06-remote-shared-kv-cache.md。*

- **池化模式**：所有 KV Cache 块存在共享远端存储里；vLLM 调用 LMCache 接口，由 LMCache 负责查找、存取。多个 vLLM 通过共享存储共享 KV Cache。

![点对点模式](images/50-40.webp)
*50:40 — 点对点模式（Peer-to-Peer Mode）：KV cache lookup server（Redis）**只存元数据**。示例：LMCache/examples/p2p。*

- **P2P 模式（新增）**：一个很轻量的查找服务器只存元数据；LMCache 在实例之间**直接建立点对点连接**传输 KV Cache，**不经过**远端存储服务器。

### 6.6 KV Cache 预取（Prefetching）

![预取](images/52-10.webp)
*52:10 — 从远端加载 KV Cache 很耗时；如果请求在 KV Cache 就绪前就被调度执行，GPU 会空转。解决方案：预取。*

- 洞察：KV Cache 很大，可能**几 GB 甚至几十 GB**，远程加载慢，等待期间 GPU 闲置、利用率低。
- 做法：请求先到 Router → Router 触发 `Prefetch()` 通知 LMCache **先把 KV Cache 拉到 vLLM** → KV Cache 到达后，Router 再把请求发给 vLLM。
- 效果：这个请求的延迟**和默认方案一样**，但预取期间 vLLM 还没"看到"这个请求，会去调度其他请求，**GPU 保持忙碌**，整体利用率提高。

### 6.7 可扩展的存储后端接口

![StorageBackend 接口](images/53-00.webp)
*53:00 — vLLM ⇄ LMCache ⇄ "StorageBackend" 接口 ⇄ 自定义对象存储后端。*

- LMCache 负责与 vLLM 集成的所有细节：KV Cache 分块、Token 匹配、vLLM 上游集成、快速 KV 序列化/反序列化等。
- 对外暴露的 `StorageBackend` 接口很简单：

```text
Put()
Get()
Prefetch()
Contains()
```

- 接入新存储设备时**不用关心 vLLM 怎么使用 KV Cache**，把它当成一个可扩展的对象存储实现即可。已有（合并或待合并的）PR 支持 **InfiniBand** 后端和多种存储服务器。

---

## 7. LMCache 高级优化（53:40–56:50）

这些优化都来自讲者所在研究组的论文。

![KV Cache 压缩](images/54-10.webp)
*54:10 — ① KV Cache 压缩：存储更少、流式传输更快。论文 [1] CacheGen（ACM SIGCOMM'24）。*

**① 压缩（CacheGen）**：KV Cache 太大，在存储设备之间流转耗时；压缩后传输、卸载、注入都更快。

![KV Cache 拼接](images/55-00.webp)
*55:00 — ② KV Cache 拼接（blending）：让 KV Cache 可以"拼接"，特别适合 RAG。论文 [2] CacheBlend（ACM EuroSys'25）。*

**② 拼接（CacheBlend）**：RAG 会把多个文档拼进 prompt，例如 `[doc1][doc2]...`。即使每个文档都单独有 KV Cache，**doc2 不是前缀**，普通前缀缓存无法复用。CacheBlend 能把 doc1、doc2 的 KV Cache 快速融合，**像前缀缓存一样**使用。

![KV Cache 转换](images/56-00.webp)
*56:00 — ③ KV Cache 转换（translation）：在不同模型之间共享 KV Cache，特别适合 AI Agent。论文 [3] DroidSpeak（arXiv）。*

**③ 跨模型转换（DroidSpeak）**：Agent 工作流里常有多个模型，例如同一基座加不同 LoRA 适配器。把模型 A 的 KV Cache 转换成模型 B 可用的 KV Cache。

![离线更新](images/56-30.webp)
*56:30 — ④ 离线更新 KV Cache，让它下次被复用时模型给出更好的答案。论文 [4] LLMSteer（NeurIPS'24）。*

**④ 离线 KV 更新（LLMSteer）**：离线读取 KV Cache，找出其中的重要信息并增强对应的值，让复用时的回答质量更好。

---

## 8. 路线图与 KV Cache 问答（56:50–63:32）

![路线图](images/57-15.webp)
*57:15 — Production Stack 路线图。*

- 完善**文档**
- **云集成**（EKS、GKE……）
- 更好的 **K8s 支持**（CRD 与控制器，与 Kubernetes 社区其他项目集成）
- **Ray 支持**（核心是纯 Python，可以跑在 Ray 集群上）
- 欢迎在 GitHub 提 issue 或 PR

![Q&A 与社区](images/58-30.webp)
*58:30 — 社区渠道：每周社区会议（录像在 GitHub）、vLLM Slack 的 #production-stack 频道、LinkedIn、X。*

**KV Cache 相关问答：**

| 问题 | 回答要点 |
|---|---|
| KV 卸载缓冲区在哪？在 CPU 内存吗？ | LMCache **默认卸载到 CPU 内存**，也支持**分层存储**：CPU → 本地磁盘 → 远端服务器 |
| （Michael 追问）GPU 不能直接拷到存储，需要先到 CPU 缓冲区再落盘，是否有双缓冲？ | 有拷贝缓冲：先卸载到 CPU，再**异步**把 CPU 中的 KV Cache 写到磁盘；经过大量测试，**不会影响 vLLM 性能**。另外正在和业界合作 **GPU Direct Storage**，借助硬件可以直接从 GPU 卸载到存储设备，不经过 CPU |
| 支持多生产者、单/多消费者吗？ | **池化模式**：支持，远端存储可以有任意多个生产者。**P2P 模式**：更复杂，仍在测试，但没看到阻碍"单生产者多消费者"的根本问题 |
| Ray 支持进度？ | 在路线图上，设计还没定，欢迎在 GitHub 按模板提交 RFC/提案 |

**结尾（Michael）**：欢迎参与社区（GitHub、Slack、RFC/issue/PR），提需求帮助决定路线图；下周二是首次美东 Meetup；Neural Magic 正在招聘。

---

## 重点总结

1. **vLLM V1 将默认开启**（下个版本约 0.8，不是 1.0），遇到不支持的功能**自动回退 V0**；`VLLM_USE_V1=0` 强制 V0，`=1` 强制 V1（不支持就报错）。
2. V1 的核心卖点是**开箱即用的高性能、免调参**；前缀缓存默认开启且几乎零开销；multi-step 调度、`best_of`、按请求 logits processor、prompt adapter 不再支持。
3. **Production Stack = vLLM + Router + LoRA 管理 + KV Cache 网络（LMCache）+ 可观测性**，以 Helm Chart 一键部署到 K8s，正在做 CRD/Operator 和 Ray 集成。
4. 官方基准（80 并发多轮对话，2×A100，Llama-8B）中，TTFT 和 TPOT 都明显优于 KServe 和 AIBrix，收益来自**路由 + KV Cache 共享**。
5. Router = **Python 控制面**（请求改写 → 模型路由 → 实例路由）+ **数据面转发**（以后可能用 Rust/Go 重写）。实例路由 = **过载检测**（QPS / KV 使用率）+ **实例亲和**（会话粘性 / 前缀感知 / 轮询）。
6. **会话粘性**：应用端加 `extra_headers`，Router 配 `routingLogic: "session"` + `sessionKey`；**前缀感知**：分块 → 哈希 → trie 最长匹配 → 更新。
7. **请求迁移**：迁移 KV Cache + 透明重连，实现用户无感的容错（当时仍在开发）。
8. **LMCache**：高效卸载（单次 kernel 跑满 PCIe）、池化/P2P 两种传输模式、**预取**提升 GPU 利用率、简单的 `StorageBackend` 接口（Put/Get/Prefetch/Contains），以及压缩、拼接、跨模型转换、离线更新四大研究型优化。
9. Router **可以水平扩展**，多个 Router 对同一会话决策一致；后端按 OpenAI 端点对待，理论上可以接 SGLang、Ollama 等。

## 注意事项/易错点

- ⚠️ **时效性**：内容是 2025 年 3 月的状态。V1 的支持矩阵、PD 分离、Gateway API 集成、CRD、Ray 支持、请求迁移等"计划中/开发中"的条目后来可能已变化，请查最新文档。
- ⚠️ V1 下 **logprobs 需要关闭前缀缓存**（当时）。评测时要注意这一点，否则可能出问题。
- ⚠️ V1 结构化输出**只支持 xgrammar**；依赖 outlines 的用户要显式 `VLLM_USE_V1=0`。
- ⚠️ 使用 FP8 KV Cache、Embedding 模型、xFormers/FlashInfer 后端、非 CUDA/ROCm/TPU 硬件时，会**静默回退 V0**。如果想确认实际跑的是 V1，可以设 `VLLM_USE_V1=1`，不支持时会直接报错。
- ⚠️ `best_of` 已废弃，迁移时改用 `n>1` 并行采样或 beam search。
- ⚠️ 自定义 logits processor 只能在启动服务器或离线 `LLM` API 时指定，**不能按请求传**。
- ⚠️ 会话粘性里 `sessionKey` 必须和应用端 header 名**完全一致**。
- ⚠️ `helm install` 示例里的 `-f tutorials/assets/values-01-minimal-example.yaml` 是仓库里的相对路径，需要在 clone 下来的仓库根目录执行，或者换成自己的 values 文件。
- ⚠️ 性能对比数字来自项目方自测（特定负载与硬件），在自己的场景下应该用公开脚本复现后再下结论。
- ⚠️ GPU 显存不能直接写磁盘，需要经过 CPU 缓冲（除非使用 GPU Direct Storage 这类硬件方案）；LMCache 用异步落盘来避免影响推理。
- ⚠️ P2P 模式的"多消费者"场景当时仍在测试。生产环境需要多方共享时，池化模式更成熟。

## 关键术语表

| 术语 | 解释 |
|---|---|
| vLLM V0 / V1 | vLLM 的旧/新引擎架构；V1 重写了调度与执行核心，性能更好、免调参 |
| `VLLM_USE_V1` | 控制是否使用 V1 的环境变量（不设 / 1 / 0） |
| Production Stack | vllm-project 下的开源项目，用于在 K8s 上大规模部署 vLLM |
| Helm Chart | Kubernetes 的应用打包与部署方式 |
| CRD / Operator | Kubernetes 自定义资源 / 控制器，用来声明式管理应用 |
| Router（路由器） | 把请求分发到合适的模型与实例的组件 |
| Session stickiness（会话粘性） | 同一会话的请求固定发往同一实例，以命中前缀缓存 |
| Prefix-aware routing（前缀感知路由） | 根据请求前缀与各实例缓存的匹配程度来选实例 |
| Hash trie（哈希前缀树） | 以文本块哈希为节点的前缀树，用于快速找最长前缀匹配 |
| Overload detector（过载检测器） | 根据 QPS、KV Cache 使用率等排除过载实例 |
| Request migration（请求迁移） | 实例故障时迁移请求的 KV Cache 并透明重连 |
| KV Cache | Transformer 推理时缓存的注意力 Key/Value，复用后可以跳过 prefill 计算 |
| Prefill / Decode | 处理输入 prompt 的阶段 / 逐 token 生成阶段 |
| Disaggregated Prefill（PD 分离） | 把 prefill 和 decode 放在不同实例上执行 |
| LMCache | 芝加哥大学团队主导的开源 KV Cache 管理与传输库 |
| KV offloading（卸载） | 把 GPU 中的 KV Cache 移到 CPU 内存、磁盘或远端存储 |
| Pooling mode（池化模式） | 通过共享远端存储（如 Redis）共享 KV Cache |
| P2P mode（点对点模式） | 查找服务器只存元数据，实例之间直接传输 KV Cache |
| Prefetching（预取） | Router 在把请求发给 vLLM 之前先让 LMCache 拉取 KV Cache |
| StorageBackend | LMCache 的存储后端扩展接口（Put/Get/Prefetch/Contains） |
| CacheGen | KV Cache 压缩与流式传输论文（SIGCOMM'24） |
| CacheBlend | 非前缀 KV Cache 融合复用论文，适合 RAG（EuroSys'25） |
| DroidSpeak | 跨模型 KV Cache 共享/转换论文（arXiv） |
| LLMSteer | 离线调整复用上下文注意力以提升回答质量的论文（NeurIPS'24） |
| TTFT / TPOT | 首 token 延迟 / 每个输出 token 的时间 |
| QPS | 每秒请求数 |
| PII | 个人身份信息 |
| AIBrix / KServe | 其他开源的模型服务/集群化方案（本课中的对比基线） |
| xgrammar / outlines | 结构化输出（约束解码）后端 |
| MLA | Multi-head Latent Attention（DeepSeek 系列使用的注意力结构） |
| MTP | Multi-Token Prediction，多 token 预测，一种投机解码方式 |
