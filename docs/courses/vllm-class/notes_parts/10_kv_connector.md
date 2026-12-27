# 第 10 期：KV Connector 的前世今生

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十）：kv connector的前世今生** |
| 课件副标题 | vLLM 中 KV cache 传输层的设计与演进 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **2 小时 05 分 11 秒**（7511 秒） |
| 上传日期 | **2026 年 7 月 11 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1gRNF6PEc3 |
| 课件 | 官方 PPTX `10_kv_connector.pptx` 共 **20** 页，覆盖上半场 LMCache / KV Connector 演进。常见导出（含 PDF）往往只有前 **19** 页，第 20 页「KV cache 的近期热点」在转换时丢失，下文按 PPTX 原文补全。下半场 Mooncake 使用另一套现场课件，官方 10 号文件夹里没有单独导出，笔记改用视频关键帧 `slides/10_HH-MM-SS.jpg`。总目录：[Google Drive](https://drive.google.com/drive/folders/1YQ3C025p5DzNPLaxa_dQ10P7hnfcqcp8)。 |
| 主讲（上半场） | **Yihua Cheng**，LMCache Team，课件署名 2026.07。共享屏幕时名字与头像一致。 |
| 主讲（下半场） | 现场共享屏幕显示为 **卢佳豪**（上期预告里的「卢豪」），讲解 Mooncake Transfer Engine 与 StoreConnector。 |
| 主持 | **汪志鹏**（中场切换时的会议画廊里可见） |
| 相关仓库与博客 | [github.com/LMCache/LMCache](https://github.com/LMCache/LMCache)；Mooncake 性能博客 [vllm.ai/blog/2026-05-06-mooncake-store](https://vllm.ai/blog/2026-05-06-mooncake-store) |

## 字幕与课堂情况

- 上半场（约 `[0:00:00]`–`[1:19:00]`）以官方 20 页课件为主；下半场（约 `[1:21:00]`–`[1:58:35]`）是 Mooncake 现场页。末尾约 7 分钟是观众问答（章节「请求级 KV 管理与观众问答」，`[2:00:00]`–`[2:05:11]`；实际从约 `[1:50:33]` 起就开始集中回答弹幕，约 `[1:56:49]` 进入自由提问）。整理时对照官方课件、视频关键帧和 **SenseVoice 转写**（`raw/transcripts/10_BV1gRNF6PEc3.json`，3012 段，约 18:07 CST 落盘）。专有名词已按课件纠正；转写含糊处会标明，不编造原话。课中穿插的弹幕问答与收尾问答见文末两节。
- 时间戳为 `[时:分:秒]`。上半场按章节边界大致切分；下半场时间来自抽帧文件名。

## 这一讲先要认识的术语

- **KV Connector**：vLLM 里把「KV cache 从哪来、到哪去」隔离开的抽象层。vLLM 核心不必感知对方是 LMCache、磁盘，还是另一个 vLLM 实例。
- **Paged KV cache**：vLLM 用分页块管理 GPU 上的 KV；connector 的存取最终要落到这些 block / slot 上。
- **Prefix cache / matched tokens**：调度器先问「前缀已经命中多少 token」；外部缓存还可以再匹配更多，这就是 `get_num_new_matched_tokens()`。
- **Layer-wise Transfer**：按层边算边传，对调度器透明。
- **Request-level Async**：某个请求在异步加载 KV 时，GPU 先跑别的请求。
- **L2 Prefetching**：KV 还在远端 / 磁盘时先预取到 CPU，**不占 GPU 显存**；就绪后再分配 block、载入。
- **LMCache MP 模式**：每节点一个独立的 KV cache 守护进程，用 CudaIPC 共享 vLLM 的 GPU buffer，而不是把库链进 serving 进程。
- **MooncakeConnector / MooncakeStoreConnector**：前者做 **P2P KV 直传**（常用于 PD 分离），后者做 **KV Cache Offloading** 到分布式池。
- **Transfer Engine（TE） / TENT**：Mooncake 的传输引擎，核心是 **RDMA 零拷贝**；TENT 是其下一代，强调动态加载、自适应路由和秒级容错。

![标题页](../slides/10_ppt_01.webp)

*官方课件第 1 页。vLLM MINI LESSON，Yihua Cheng · LMCache Team · 2026.07。*

---

## 第 1 章 故事从 CacheGen 开始，第一次尽量少改 vLLM `[0:00:00]` – `[0:16:00]`

![PART 1 分节](../slides/10_ppt_02.webp)

*官方课件第 2 页。PART 1 · KV Connector in vLLM：**KV Connector：vLLM 另一面的接口**。*

![故事的起点：CacheGen](../slides/10_ppt_03.webp)

*官方课件第 3 页。SIGCOMM 2024 · CACHEGEN。论文：CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving（Yuhan Liu et al., SIGCOMM 2024）。*

故事的起点不是 vLLM 自己，而是 **CacheGen**：

- **Chunk-based 压缩**：把 KV cache 切成 chunk，逐块压缩编码。
- **外部存储**：KV 放在外部，加载回 GPU 的速度很慢。
- **最初版本**基于 HuggingFace Transformers，还没有接到真实推理引擎里。

动机很明确：怎样把这套机制集成进 vLLM，让它在真实推理引擎里跑起来？

![第一次尝试：最小化改动](../slides/10_ppt_04.webp)

*官方课件第 4 页。JUNE 2024 · FIRST TRIAL。集成位置：v0 Model Runner 内部。*

2024 年 6 月的第一次尝试，原则是两句话：**以 chunk 为单位管理外部 KV cache**，以及 **对 vLLM 的改动尽可能少**。

核心接口非常瘦：

- `store(tokens, kv_tensors)`
- `retrieve(tokens) -> kv_tensors`

另有辅助函数负责把 `kv_tensors` 搬进 vLLM 的 paged cache，这一步依赖 attention metadata 和 slot mapping。流程在 Model Runner 内部走三步：

1. **Load KV cache**：scatter 到 paged cache，并「魔改」attn metadata；
2. **Model forward**：仍由 vLLM 正常执行；
3. **Store KV cache**：再从 paged cache gather 出来。

![首次官方集成：v0 KV Connector](../slides/10_ppt_05.webp)

*官方课件第 5 页。VLLM V0 · KV CONNECTOR。*

随后出现了第一次官方集成。vLLM v0 的 Model Runner / paged KV cache 通过 send / receive 和一层 **KV Connector 抽象** 对话；抽象后面可以接 **LMCache**、**磁盘 / 对象存储**，或 **其他 vLLM 实例**。意义是：**KV cache 的来源与去向被隔离在 connector 之后，vLLM 核心无需感知。**

三个关键方法：

- `send_kv_caches_and_hidden_states`：prefill 后把 KV cache 发出去；
- `receive_kv_caches_and_hidden_states`：接收 KV cache，并补算缺失的部分；
- `rebuild_model_input`：重建 model input，不再与原调度完全一致。

核心技巧写在黄条里：**构造 attention metadata，让 vLLM 以为这些 token 命中了缓存，从而跳过重复计算。**

---

## 第 2 章 迁到 v1：三座大山，以及在原生流程上注入 `[0:16:00]` – `[0:32:00]`

![架构大迁移：三座大山](../slides/10_ppt_06.webp)

*官方课件第 6 页。v0 是单进程、逐请求 prefill；v1 是进程分离、chunked prefill。connector 必须跟着重构。*

v0 那套「魔改 metadata」在 v1 里走不下去，有三座大山：

1. **Attention metadata 极难维护**：每个 attention backend 的 metadata 结构都不一样，靠魔改来伪装 cache hit 越来越不可持续。
2. **Scheduler 与 Worker 分离**：调度和执行拆到不同进程，scheduling 侧的变动必须透传到各个 worker process。
3. **Chunked prefill 成为默认**：一个请求的 prefill 被拆成多个 step，KV 的加载与保存时机更复杂。

![v1：在原生流程上注入](../slides/10_ppt_07.webp)

*官方课件第 7 页。左侧是 vLLM v1 原生四步，右侧是 connector 注入点。*

v1 的设计原则是 **注入，而不是侵入**。原生流程仍是：

1. Scheduler 查询 prefix cache 命中了多少 token；
2. Scheduler 分配 KV blocks，得到 block ids；
3. Scheduler 把 SchedulerOutput 发给 Worker；
4. Worker 构建 attn metadata，执行推理。

对应注入：

1. `get_num_new_matched_tokens()`：外部缓存还能再匹配多少 token；
2. `update_state_after_alloc()`：让 connector 知道分到了哪些 block；
3. `build_connector_meta()`：connector 元数据随 SchedulerOutput 发给 Worker；
4. 推理前 **load KV**、推理后 **store KV**，按元数据在 paged cache 里读写。

后两个接口专门解决：「connector 怎么知道 KV 该放进 paged cache 的哪个位置」。Worker **只按元数据搬运，不做决策**。

![端到端工作流](../slides/10_ppt_08.webp)

*官方课件第 8 页。Scheduler 进程在上，Worker 进程在下，外部 KV cache 在底。*

端到端可以画成一条流水：

- Scheduler：询问外部还能命中多少 → 分配 KV blocks 并告知 → 打包 connector 元数据；
- 把 `SchedulerOutput + connector metadata` 交给 Worker；
- Worker：**先** `start_load_kv()` 加载外部 KV，再 `model.forward()`，最后 `wait_for_save()` 保存新产生的 KV。
- 外部可以是 LMCache、磁盘，或其他实例。

---

## 第 3 章 三种把传输藏进计算的范式 `[0:32:00]` – `[1:00:00]`

若 load / forward / store 同步串行，GPU 会在传输时闲着。重叠之后，KV 传输藏在计算背后，端到端时间可以明显缩短。课件给出三种方案。

![重叠计算和传输](../slides/10_ppt_09.webp)

*官方课件第 9 页。三种方案：Layer-wise Transfer、Request-level Async、L2 Prefetching。*

### 范式一：逐层传输，边算边传

![Layer-wise Transfer](../slides/10_ppt_10.webp)

*官方课件第 10 页。v1 KV Connector 的第一个版本即内置了 layer-wise transfer。*

时间线上：先载入 L1，GPU 计算 L1 的同时载入 L2，再计算 L2 同时载入 L3，以此类推。接口是 `start_load_kv()`、`wait_for_layer_load(i)`、`save_kv_layer(i)`、`wait_for_save()`。

- 优点：**对 scheduler 完全透明**，不用改调度逻辑，代码改动极小。
- 缺点：传输可能比计算更慢。单层传输时间大于单层计算时间时，GPU 依然空转。

### 范式二：加载期间先跑别的请求

![Request-level Async](../slides/10_ppt_11.webp)

*官方课件第 11 页。该机制由 RedHat 工程师在 v1 KV Connector 上后续贡献落地。*

请求 A 在异步加载 KV（不占用计算）时，GPU 先跑请求 B、C；A 的 KV 就绪后再计算 A。三步是：

1. `get_num_new_matched_tokens()` 返回「异步加载」信号；
2. 预留显存，下发元数据，为加载分配 GPU blocks；
3. 加载完成，worker 通知 scheduler，下轮就可以调度。

- 优点：异步程度更高，加载期间 GPU 几乎不空转。
- 缺点：**Scheduler 改动巨大，复杂度飙升**；而且加载期间会一直占住 GPU 显存。

### 范式三：KV 还远时先预取、不占显存

![L2 Prefetching](../slides/10_ppt_12.webp)

*官方课件第 12 页。思路源自 Dynamo 团队，首先落地于 LMCache。*

远端存储 / 磁盘被看成 L2。① 先在后台 prefetch 到 CPU 内存，不占 GPU 显存；② 就绪后再分配 GPU blocks、载入 paged cache。

实现技巧：`get_num_new_matched_tokens()` 返回 **`None` 表示仍在预取中**，含义是「先别调度我，下一轮再来问」。这段时间 scheduler **不为该请求分配任何 GPU 资源**，慢速传输不再占用显存，显存留给正在计算的请求。

### 小结

![v1 KV Connector 关键设计](../slides/10_ppt_13.webp)

*官方课件第 13 页。*

收成三句话：

1. **注入，而非侵入**：Scheduler 侧三个函数，Worker 侧推理前 load、推理后 store。
2. **用元数据连接 scheduler 和 worker**：谁决定 block 在哪，由 scheduler 说了算；worker 只搬运。
3. **异步化：把传输藏进计算**——逐层流水、先跑别的请求、预取且不占显存，三种可以按场景选。

---

## 第 4 章 案例：当 connector 的另一端是 LMCache `[1:00:00]` – `[1:16:00]`

![PART 2 分节](../slides/10_ppt_14.webp)

*官方课件第 14 页。KV Connector 落地解析：LMCache。*

![What's LMCache?](../slides/10_ppt_15.webp)

*官方课件第 15 页。定义：「一个驱动高性能 LLM 推理的 KV Cache 管理层」。当时的数字：GitHub Stars **10K+**，Contributors **270+**，PyPI Downloads **115K+**，Community Members **900+**。仓库 [github.com/LMCache/LMCache](https://github.com/LMCache/LMCache)。*

![LMCache 的 MP 模式](../slides/10_ppt_16.webp)

*官方课件第 16 页。左侧是常见 Library 模式，右侧是 LMCache 独有的 MP 模式。*

多数 KV cache 库以 library 形式跑在 serving engine 进程内。LMCache 选择 **每节点一个独立 daemon（MP 模式）**，通过 **CudaIPC** 共享 vLLM 的 GPU buffer。三个好处：

- **无干扰**：不打扰 model forward，也没有 GIL 竞争；
- **全局视野**：掌握所有 KV cache 与 GPU 内存；
- **可被管理**：可以直接向用户暴露 KV 管理接口。

![核心能力](../slides/10_ppt_17.webp)

*官方课件第 17 页。左边是一组管理 HTTP API，右边是进阶特性。*

左边能直接读到的接口包括缓存对象的分页查询 / 删除、prefetch（从 L2 预热 L1）、按 `request_id` 查询 prefetch 状态、force-clear、checksum，以及 quota 的查询、设置和删除。右边的独有特性是：

- 云原生部署 + 细粒度可观测；
- 生态兼容、平台中立；
- **KV 压缩** 与 **非前缀复用**（non-prefix reusing）；
- **请求级 KV cache 管理**：按请求 pin / delete / query；
- **多租户**：缓存隔离与加密。

![协作流程](../slides/10_ppt_18.webp)

*官方课件第 18 页。vLLM 发指令，LMCache 干重活。*

协作全部走 **Async RPC**：

- Scheduler 的 `get_num_new_matched_tokens()`：RPC 询问 daemon，触发分布式多级查找与预取；
- `update_state_after_alloc()`：更新 engine 侧分配，并上报给 daemon；
- Worker 的 load / store：**只发一个带 token ids + block ids 的 RPC**，真正的内存拷贝发生在 LMCache 进程里。

Daemon 这边做分布式多级 lookup、异步 prefetch、维护全局 KV cache 视图，并用 **CudaIPC 零拷贝**搬运。

![KV Cache Stack](../slides/10_ppt_19.webp)

*官方课件第 19 页。计算靠扩展，数据靠分布。*

最后把地位抬到「一个新的基础设施层」：用户既可以让 vLLM 去「帮我推理请求 X」，也可以直接向独立的 KV Cache Stack 说「查询 / 删除 / 固定请求 Y 的 KV cache」。vLLM 负责 **Replicate Compute**（横向扩展计算），KV Cache Stack 负责 **Distribute Data**（分布式存数据、优化 I/O 与多级存储）。结论是：**KV cache 需要一个独立的 stack，并支持请求级管理与可观测性。**

视频约 `[1:16:50]` 仍停在这一页，Yihua Cheng 在共享屏幕。

### 课件第 20 页：近期热点（导出常缺失）

官方 PPTX 还有第 20 页「KV cache 的近期热点」，常见图片/PDF 导出只有 19 页。按 PPTX 原文，四个方向是：

- **KV-aware Routing**：路由时感知各实例的 KV cache 命中情况，把请求发给「最热」的那个实例。参见 **Dynamo KV Cache Event**。
- **全局 KV cache 池化**：跨副本、跨节点共享同一份 KV cache，通过 RDMA 高速互访。例子是 **LMCache P2P、Mooncake store** 等。
- **Hybrid 模型支持**：混合架构（如 Mamba / 线性注意力）下，以最小体积存取 KV cache。对应 **vLLM Simple Connector、LMCache**。
- **多级存储管理**：在 GPU / CPU / 磁盘 / 远端之间，把每个对象智能放进「最合适」的层。对应 **LMCache、vLLM OffloadingConnector**。

约 `[1:19:30]` 会议切到画廊，上半场结束，汪志鹏和 Yihua Cheng 出镜，准备交接给 Mooncake 一侧。

---

## 第 5 章 Mooncake：从 PD 分离到两个 Connector `[1:21:00]` – `[1:32:00]`

下半场由 **卢佳豪** 共享屏幕。官方 10 号课件包没有这套页，下面嵌入的是视频关键帧。

![开源 Mooncake](../slides/10_01-21-00.webp)

*视频约 `[1:21:00]`。Mooncake：A KVCache-centric Disaggregated Architecture for LLM Serving。合作方画面上有 Moonshot AI、清华 MADSys 实验室，以及多家云与硬件厂商。仓库说明：Mooncake 是 Kimi 的 serving 平台，Transfer Engine 与 Mooncake Store 均已开源。FAST’25 最佳论文：Mooncake: Trading More Storage for Less Computation（Ruoyu Qin 等）。*

![从 PD 分离到 Agentic Workloads](../slides/10_01-22-00.webp)

*视频约 `[1:22:00]`。引用 DistServe（OSDI’24）。*

这一页把「过去」和「现在」放在一起：

- Prefill 关注 **TTFT**，数值高（100ms–10s，取决于输入长度），计算特征是并行、compute-bound。
- Decode 关注 **TBT / TPOT**，通常低于 100ms，要跟得上阅读速度，是自回归、memory-bound。
- 经典 PD 分离：Controller 把请求分到 Prefill Instance 和 Decoding Instance，中间做 **KV Cache Transfer**。
- 右边把场景推到 Agentic：LLM 经 tool call 走到 Manus / LangChain 一类 Agent，再执行浏览器、代码、搜索等工具。下方曲线是 **Prefill Size Growth per Turn**，多轮里累计 prefill 不断变长，这正是 KV cache 复用和传输会越来越关键的原因。

![两个不断演进的 Connector（Step 1/3）](../slides/10_01-28-00.webp)

*视频约 `[1:28:00]`。Step 1/3：Prefill 请求里，MultiConnector 把新的 KV 经 PD 链路发到 Decode，同时也写入池。*

![Step 2/3：Decode 产生的新 KV 入池](../slides/10_01-28-40.webp)

*视频约 `[1:28:40]`。Step 2/3：Decode 在解码过程中产生新的 KV，再 put 进池。*

现场强调现在有两个在持续演进的 Connector（代码树里可看到 `mooncake_connector.py` 以及 `store/`）：

- **MooncakeConnector**：**P2P KV 直传**。Prefill 与 Decode 的 MultiConnector 里都有 **PD Connector**，中间走 **MooncakePD / NIXL Connector**，多节点可用 NVLink / RDMA。
- **MooncakeStoreConnector**：**KV Cache Offloading**。两侧还有 MooncakeStore Connector，对 **Mooncake Distributed KV Cache Pool** 做 put / get。

也就是说，同一套 MultiConnector 里，点对点的 PD 直传和写入共享池可以同时发生。

![Mooncake Transfer Engine（TE）](../slides/10_01-30-40.webp)

*视频约 `[1:30:40]`。*

Transfer Engine 的要点是 **基于 RDMA 的零拷贝传输**：

- PD 分离：从 Prefill 节点的 **HBM 直接传到** Decode 节点的 HBM；
- 分布式共享 KVCache 池：从远程节点的 **DRAM 直接传到** 本地 DRAM；
- 传输速度主要受限于 **RDMA 网络带宽**。

图里 Mooncake Client 通过 Transfer Engine 对多个 Mooncake Store 的 Page 做并行 RDMA 读写。右侧强调关键特性：**多网卡池化（可配置）** 和 **拓扑感知的路径选择**（Preferred NICs / Secondary NICs，以及 CPU–GPU 的 topology matrix）。

![Transfer Engine NEXT（TENT）](../slides/10_01-31-50.webp)

*视频约 `[1:31:50]`。同一张在 `[1:37:05]` 仍在讲，属于下半场停留较久的一页。*

TENT 的关键改进写成三条：

- 静态绑定 → **动态加载**；
- 固定调度 → **自适应路由**：基于实时工作负载与设备健康状态；
- 容错增强：**秒级故障检测和容错**（图里有 On fail: retry / alternative path）。

架构上，应用代码（KVCache、Checkpoint 等）走 C++/Python 声明式 API，下面是 Batched Transfer、Unified Segment（DRAM / HBM / Disk）、Dynamic Orchestration 的 Transfer Plan，以及统一的传输后端：RDMA、NVLink、TCP、File。Worker 线程里还有 telemetry-driven 的 slice queue。左下角给出读写吞吐和 P99 延迟曲线，用来对比 TENT 与前代 / NIXL / UCCL 等（具体数值以现场曲线为准，这里不凭肉眼估读坐标）。

---

## 第 6 章 Mooncake Store 与 StoreConnector `[1:39:00]` – `[1:58:35]`

![Mooncake Store: Memory Pool + SSD Pool](../slides/10_01-39-10.webp)

*视频约 `[1:39:10]`。左下饼图是 KV Cache Max Reuse Gap：coder 任务里 0–10 分钟窗口约占 **69.2%**，thinking 任务里约占 **83.0%**。*

Store 被画成逻辑上的 Memory Pool（还可以加 SSD Pool）。Prefill / Decode 的 vLLM 引擎经 `put(k,t)` / `get(k)` 与本节点的 Mooncake Store Instance 交互，底层用 Transfer Engine 做零拷贝。关键特性：

- **分布式 KV Cache 共享**：一次存储，全局可用；
- **弹性资源伸缩**：支持动态增加或移除存储节点；
- **端到端零拷贝**：在源内存与目标内存之间直接发起 RDMA 读/写，速度只受 RDMA 带宽限制。

饼图想说明的是：很多 KV 的最大复用间隔其实落在较短的时间窗口里（尤其 thinking 任务），所以把 KV 留在可共享的内存 / SSD 池里是划算的。

![MooncakeStoreConnector 总体结构](../slides/10_01-40-45.webp)

*视频约 `[1:40:45]`。代码树上圈出 `store/scheduler.py` 与 `store/worker.py`。`[1:46:00]` 再次回到同一页。*

控制面和数据面是分开的：

- **调度侧**：vLLM 对新请求的提示词做分块哈希，向 **Mooncake 主节点**查询匹配的 KV 缓存，从而指导调度决策。
- **Worker 侧**：各 GPU worker 嵌入 Mooncake 客户端，后台线程异步传数据；KV 缓存注册到 RDMA 缓冲区，通过 **GPUDirect RDMA** 直接读写，**无需 SM 参与或 CPU 中转**。

图里可以看到 vLLM Scheduler 对 Mooncake Master 做 lookup，Worker + Mooncake Client 经 GPUDirect 走到 RDMA Network Fabric，底下是 CPU / DRAM / SSD 组成的分布式池。

![StoreConnector：Worker rank-0 的 lookup](../slides/10_01-42-50.webp)

*视频约 `[1:42:50]`。*

`MooncakeStoreWorker.lookup(token_len, block_hashes)` 要检查 store 里已有多少前缀 token，而且要 **跨所有 TP / PP rank**。步骤大致是：按 group 拆分 hashes、应用 lookup mask、展开候选 keys（跨 TP/PP）、调用 `store.batch_is_exist(candidate_keys)`，并要求每个 chunk 的所有 shard 都在，再由 coordinator 找最长 cache hit，返回 hit_length。

右边强调 Mooncake 提供比较完整的 Batch API（`batch_put` / `batch_get_into` / `batch_is_exist`），用来摊薄 RPC。下面的例子：若 `tp_size=2, pp_size=2`，一个 chunk hash 会生成 **4 个 key**，key 里带上 `tp_rank` / `pp_rank` / `group` 等信息。

![StoreConnector：Scheduler 与 worker-0 的交互](../slides/10_01-43-35.webp)

*视频约 `[1:43:35]`。*

调度侧的九步可以读成一条环：

1. Scheduler 收到请求，提取 `block_hashes`；
2. 创建 `LookupKeyClient`，调用 `lookup(token_len, block_hashes)`；
3–5. worker-0 解析 hashes、生成 pool keys、用 `store.batch_is_exist(keys)` 查 **MooncakeDistributedStore**；
6. Store 查哈希表，向 worker 返回命中数（例如 4 个 token hits）；
7. 结果回到 scheduler；
8–9. Scheduler 决策：只分配未命中的 blocks，并标记需要加载的 hit tokens；
最后由 `KVCacheStoreRecvThread` 在各 GPU worker 上执行加载：按命中 token 的 hashes 生成 pool keys，从 Store 把数据装进 GPU，再计算剩余未命中的 tokens。

![性能：12 卡到 60 卡 GB200](../slides/10_01-47-20.webp)

*视频约 `[1:47:20]`。博客 https://vllm.ai/blog/2026-05-06-mooncake-store。实验：Kimi-K2.5-NVFP4 PD disaggregation（Mooncake + NIXL，GB200）。*

在采用 **轮询（round-robin）** 路由的前提下，Mooncake Store 把系统吞吐从 **12 台扩展到 60 台 GB200 GPU**。屏幕上的红字写：系统在所有规模下都实现了 **超过 95% 的缓存命中率**，并且 **整体性能接近线性扩展**。左图从 1P1D 到 5P5D，实测曲线贴着理想线性；右图 **TTFT P50 和 TPOT P50 基本不随规模恶化**，保持近乎常数。

![The Near Future：进行中的 PR](../slides/10_01-50-45.webp)

*视频约 `[1:50:45]`。*

近期在做的方向，用几条公开 PR 说明：

- `[Store][Feature][Test] GDS Support for Mooncake Store #2731`（Draft）；
- `[Store] Add DFS replica support with POSIX backend #2683`（Open）；
- `[KV Connector][Mooncake] Add tenant ID support to MooncakeStoreConnector #48069`（Open，在 vLLM 仓库）；
- `[RFC]: Workload-Aware KV Cache Hints for Mooncake: session_id and priority #2819`（Open）。

![更远的未来](../slides/10_01-55-45.webp)

*视频约 `[1:55:45]`。标题：云存储、消费级 PC、PrfaaS。落款是「新的 Backend，新的 KV Connector」。*

画面把云厂商对象存储、消费级主机，以及跨机房的 Prefill-as-a-Service（PrfaaS Cluster）和本地 PD Cluster 放在一起，中间是松耦合 / 混合的跨数据中心 KV 传输，底下一层 Ethernet-based Cross-Cluster KV Store。方向是：存储后端会更多元，KV Connector 也要跟着长出新的实现。

![致谢页](../slides/10_01-58-35.webp)

*视频约 `[1:58:35]`。vLLM × Mooncake，KV Connector: The Past, The Present, The Future。页脚 7.11 vLLM 小课堂。致谢页出现时，现场问答其实已经开始，一直到 `[2:05:11]`。*

---

## 课中穿插的弹幕问答

上半场 Yihua Cheng 讲 LMCache / Connector、下半场卢佳豪讲 Mooncake 时，都直接回答过弹幕。下面按时间记下能听清的问题和答复。转写里的中英文专有名词已按课件尽量纠正。

**材料会不会放出来？** `[0:02:26]`–`[0:02:56]`  
会。汪志鹏确认：录像和相关材料都会放到 **vllm_project** 账号上。直播是每周六，也欢迎把直播间转发出去。

**KV 是分布式部署，还是每个 GPU 自己管？** `[0:10:01]`–`[0:11:28]`  
Yihua 先给了一个短答案（后面还会展开）：**GPU 里面的 KV，由每个 vLLM 实例自己管**；一旦把 KV 从 GPU 里拿出来，会另有一套系统来管理、维护和存取。弹幕补充「HBM 是自己管理的，可以做 offload」，他表示确实如此。

**外部匹配到的 token 加载进来，是不是还要分配 block？** `[0:25:34]`–`[0:27:30]`  
是的。内部已经命中的 block 可以直接复用；外部命中的还要占用显存、再 load。**没有命中的那一段**，分配、token budget、continuous batching 等逻辑都不必改。另外，命中是按 **block** 计的：一个 block 可能是 16 或 256 个 token。假如请求有 18 个 token，但只有前 16 个已经算好并落在一个 block 里，就只能命中这 16 个。

**KV cache 为什么能被复用？** `[0:27:30]`–`[0:29:24]`  
这是 Transformer 的基础性质：每个 token 都有自己的 KV，而且这份 KV **同时对应着该 token 以及它的全部前缀**。若新请求的前缀和旧请求一样（他举的是 1–9 相同、后面不同），前面那些 KV 就可以整段重用，从而跳过本来很重的 attention / 模型计算。汪志鹏建议可以回顾之前的直播，也可以问 AI，因为这属于较基础的内容。

**Attention 主要需要哪些信息？Mooncake 是不是一类 connector？** `[0:29:24]`–`[0:31:16]`  
Yihua 把问题概括成：要做 attention，先要知道这些 KV 在 vLLM 的分页显存里分别在什么位置（以前有过一个 slot 一类的数据结构，他不确定现在是不是已经完全被 block id 取代），还要知道每个 request 对应哪一段区间，因为一个 batch 里会有多条请求。具体不同的 attention 实现会很不一样。至于 Mooncake： **是的，它属于 connector 这一类**。Mooncake 里有两套用于不同场景的 connector；vLLM 内部还有 **NIXL** 等，具体关系留给后面讲。

**KV 传输到底是不是异步 / 同步？对延迟有什么要求？** `[0:38:01]`–`[0:41:00]`  
他补答了刚才没直接回答的问题：前面那张流程图在逻辑上像是顺序的（先查、再 load、再 forward、再 store），如果真这么落地，**传输时 GPU 就会空着等**。理想情况是 model forward 和 KV 传输完全重叠，GPU 一直在算，传输在后台、不打扰 forward。关于延迟：他举了一个便于理解的例子（不是某次实测）——假设一块 GPU 跑 8B，一秒钟最多生成约 1 万个 token，若希望「加载 KV 比重新算更快」，就意味着要在大约 1 秒内把这 1 万个 token 的 KV 装进来。另外也有 load 稍慢、但异步仍能让 GPU 满负荷的情况，这时该请求的时延可能会略升，但整机仍然划算。

**请求级异步和连续批处理怎么配合？调度器怎么知道加载完了？** `[0:54:00]`–`[0:57:26]`  
这不是三言两语能讲完的，但他还是把机制说了一遍：请求 A 开始异步加载时，**并不会被真正算进当前这一轮**；调度器看「这轮要算谁」时会跳过仍在加载的请求，等加载完成再把它当成普通请求加进去。这个调度 **不在 GPU 上**。LMCache / connector 一侧有一条通知通路，worker 会告诉调度器「这个请求已经加载完了」，调度器据此做下一轮。他接着讲到：加载期间如果一直占着 GPU 显存，KV 又在远端或硬盘上，就会很难看，所以才有后来的 L2 预取——KV 还很远时，`get_num_new_matched_tokens()` 可以返回 **`None`**（利用 Python 的 optional），意思是「你先别管这个请求，也先别问我命中了多少，下一轮再来问」；调度器把它放回等待队列，**此间也不分配显存**，从而打开预取窗口。这和前面正文里三种重叠范式的说法一致。

**Mooncake 支持 TCP 吗？国产卡和 NVIDIA 做异构，走得了 GPUDirect RDMA 吗？** `[1:29:34]`–`[1:33:00]`  
卢佳豪：**TCP 肯定支持，但性能和 RDMA 的差距会比较大。** Transfer Engine 在 2024 年和 Mooncake 开源项目一起诞生时，主要假设是 RDMA，TCP 只是 RDMA 跑不起来时的后备。架构上做过适配多网卡池化、拓扑感知选路。当时设想偏同构的存储互联；现场也提到另一种「异构」：算力更强的 NVIDIA 卡做 Prefill，带宽更强的卡做 Decode。至于「NVIDIA 和国产卡异构能不能走 GDR」： **比较难**，很多国产卡并不原生支持 GPUDirect；国产卡往往算力相对强、带宽相对弱。Transfer Engine 走自己的传输路径，也支持把 **NIXL**、昇腾一侧的传输库（转写听起来像 *hihiel*，确切名字此处不确定）等不同厂商的引擎接进来。

---

## 收尾观众问答 `[1:50:33]` – `[2:05:11]`

在讲完近期 PR（GDS、多租户、workload-aware 的 session / priority hint）和更远的设想之后，卢佳豪约从 `[1:50:33]` 起集中回答弹幕；`[1:56:49]` 讲稿结束后，汪志鹏请现场继续提问，直到 `[2:05:11]` 结束。致谢页大约在 `[1:58:35]` 出现，问答并没有停。

**单纯的 Mooncake Store 和独立的全闪分布式存储是不是差不多？**  
卢佳豪：Mooncake Store 在 KV cache 层面做了很多优化，**性能差距应该还是比较大的**。`[1:51:00]`

**单机内部走什么传输？支持 NVLink 吗？对 TCP 有没有特殊优化？计算和通信差距不大时，是不是就没那么依赖 RDMA？**  
如果机器里有 RDMA 网卡，可以通过 RDMA 传。机内网卡这条路目前是支持的。若是 NVIDIA 卡上的 **NVLink，Mooncake Store 这边当时还没有完全支持**。TCP 的特殊优化他表示自己不是特别确定，感觉 **没有做特别多，主优化场景仍是 RDMA**。和 TCP 的差距强依赖具体 workload 和带宽是否够用：带宽够，差距可能没有那么大；带宽差得多，重叠也会很难做。`[1:51:30]`–`[1:53:00]`

**能不能把 Mooncake 的数据全放到硬盘里、不要 memory？是不是优先 offload 到 host memory？会不会把 host 撑爆？**  
有人提过「只要 SSD、不要 memory」的方案，当时版本 **还没有完全支持** 这种场景。本质上是成本与性能的权衡。若要彻底卸到盘上，有一种做法是 **SPDK + NVMe fabric** 把 SSD 做成池，这条已经进了主线，但他不清楚是否已有比较完整的上线性能测试。正常支持的路径是：**先写到 CPU memory，再用异步线程刷到 SSD**。关于 host OOM：有一套 **近似 LRU** 的驱逐，水位线较高时会触发 host memory 淘汰。`[1:53:00]`–`[1:54:49]`

**要适配国产卡和 NVIDIA 卡做 PD 分离，难点在哪？Mooncake 能不能卸载强化学习的权重？**  
难点还是前面说的：很多国产卡不支持 GPUDirect RDMA，即便支持，和 NVIDIA 之间也未必能走通。当时的设计思路是希望把国产卡和 NVIDIA 卡之间的 PD 传输，**经由 Mooncake Store 来做**，并希望在当年把这件事情推起来。卢佳豪还确认：**Mooncake 确实也支持卸载强化学习的权重参数**。`[1:54:51]`–`[1:55:50]`

**消费级设备和云存储呢？**  
这正是更远的设想：对接云存储、消费级 PC、Prefill-as-a-Service，以及跨以太网的传输，会带来新的 backend 和新的 KV Connector。Yihua 补充：社区已经有人让 **LMCache 在 Mac 上跑起来**，只有一台 MacBook 也可以玩 vLLM 加 KV cache。卢佳豪说希望 Mooncake 也尽快支持消费级 PC。`[1:55:50]`–`[1:56:49]`

**是不是也能用于 DSpark 一类训练？** `[1:56:49]`–`[1:57:44]`  
汪志鹏开放提问后，有观众问到训练场景。讲者们说刚在 X 上刷到相关动态，转写里听起来像是 **RedHat** 的人在用相关能力做与 **DSpark** 有关的训练（口播很快，专有名词按发音记录，请以回放置顶材料为准）。

**推荐哪些与 Mooncake 相关的论文？** `[1:57:45]`–`[1:58:43]`  
卢佳豪：首先是 **Mooncake 自己的文章**；再看 PD 分离，例如 OSDI 2024 上的 **DistServe** 等；网络传输和 KV 管理类工作，可以在 OSDI、SOSP、NSDI 这类系统会议上找。汪志鹏请两位把推荐列表发给他，放到直播回放的置顶里。

**KV 往硬盘写的时候，正在用的 KV 会不会受影响？** `[1:58:43]`–`[1:59:41]`  
会有影响：如果这份 KV 正好在异步队列里，它可能被 **钉住（pin）**，那一会儿就访问不到。但当前流程是先写到 memory 再异步卸载，所以绝大多数情况下，即使那份正在刷盘的副本暂时不能访问，也 **可以先在 memory 里找到对应的副本**。

**请求级的 KV 管理怎么理解？Mooncake 负责什么？** `[1:59:12]`–`[2:01:35]`  
这正是这一章标题里的「请求级 KV 管理」。卢佳豪提到 Mooncake 社区当时在和某个做大规模推理集群管理策略的项目对接（转写为 **LMD**，确切名称不确定），希望把 serving 做得更好。Yihua 从用户接口的角度补充：越来越多人想查「某一个用户的 KV 用了多少」，也想给某条请求的 cache 设定保留时间（他提到早期某些产品的专业界面可以要求一条 request 的 cache 保留 5 分钟或 1 小时，转写里的产品名不够清楚）。重要的是：用户通常知道 **某一条 request 的 KV 很重要**，而不是某一个 block 很重要，所以他们提供的是更像数据库那样、**针对某一条 request 做查询 / 修改 / 删除 / 固定** 的请求级接口，而不是按 block 来暴露。

**分布式显存池是怎么设计的？能不能用 HBM 组一个池？** `[2:01:05]`–`[2:03:00]`  
一般来说，显存还是交给 vLLM 这类推理引擎直接管，因为显存本身就很贵。把 **HBM 组成分布式显存池**，他觉得工业界能 hold 住的人不会很多，**目前也不支持分布式显存池**。他提到生态里好像有一个做类似事情的项目（转写为「K 开 D」一类发音，确切名字不确定）。即便非常有钱，比如 GB300 显存很大、CPU 内存反而相对没有那么宽裕，要不要上「全显存池」也还需要更多讨论；就当时的判断，**经济开销仍然太昂贵**。

**闲置卡上没用到的 HBM，能不能拿来给另一个推理服务用？国产卡现在主要做什么？** `[2:03:04]`–`[2:05:01]`  
卢佳豪表示没有完全明白这个问题的设定。在他看来，算力通常是稀缺的，**卡闲置出来并不是一个常见场景**，大家现在都在抢算力。国产卡当时更多还是用来做 **Prefill**，当然也可以做 Decode；但在比较强的性能约束下，用国产卡去做 **异构 PD 分离** 仍在探索和优化，生态上还比较难直接用，性能也不一定理想。他说这会是 Mooncake 后续一定会做的重要 feature。

汪志鹏在 `[2:03:00]` 左右请大家关注账号，并提到每周六上午 10 点的直播；结束时再次感谢两位老师，提醒没有关注的同学点关注，下一周同一时间还有一期 vLLM 相关直播。`[2:05:01]`–`[2:05:11]`

---

## 本期工程经验

- 把外部 KV 接进 vLLM，最早可以靠「尽量少改 + 魔改 attention metadata」骗过 v0 的 cache hit；到了 v1，backend 各异、调度和执行分进程、chunked prefill 成默认，这条路不可持续。正确姿势是 **注入，而不是侵入**。
- 想清楚「KV 该放进 paged cache 的哪个位置」是调度器的职责：`update_state_after_alloc()` + `build_connector_meta()` 把 block 信息带给 worker，worker 只搬运。
- 传输一定要和计算重叠，但三种范式的代价不同：逐层传改动最小、可能传不过算；请求级异步能填满 GPU，却会把调度变复杂，而且加载时仍占显存；L2 预取用 `None` 告诉调度器「先别给我分 GPU」，适合 KV 还很远的时候。
- 完整的 KV 管理层最好不要链进 serving 进程。LMCache 的 MP + CudaIPC 换来的是不打扰 forward、全局视野，以及可以直接对外暴露的请求级管理 / 配额 / 校验接口。vLLM 这边只发 token ids + block ids 的 RPC。
- PD 直传和池化 offload 不是二选一：Mooncake 用 MultiConnector 同时挂 **P2P 的 PD Connector**（MooncakePD / NIXL）和 **StoreConnector**。数据面走 GPUDirect RDMA，不要让 SM 或 CPU 中转成为热路径。
- 查命中必须考虑并行：一个 chunk 在 `tp_size=2, pp_size=2` 时会变成 4 个 key，要对所有 shard 都存在才算命中。用 batch API 摊薄 RPC。
- 即便路由只是 round-robin，只要命中率足够高（现场是 **>95%**），GB200 上从 12 卡到 60 卡也可以接近线性扩展，而且 TTFT / TPOT 不随规模恶化。复用间隔的统计（很多命中落在 10 分钟内）能解释为什么把 KV 留在可共享的内存 / SSD 池里划算。
- KV cache 正在变成独立基础设施：要能按请求查询 / 删除 / 固定，也要为 KV-aware 路由、全局池化、Hybrid 模型、多级放置和多租户预留接口。

## 本期重点回顾

1. **KV Connector 是 vLLM「另一面的接口」**：把 KV 的来源与去向隔在抽象之后，核心不必知道对面是 LMCache、磁盘还是另一个实例。
2. 它从 CacheGen 的外部压缩缓存出发，v0 靠最少改动和伪造 attention metadata 跑通；迁到 v1 后改成在 Scheduler / Worker 原生流程上注入 `get_num_new_matched_tokens`、`update_state_after_alloc`、`build_connector_meta`，以及推理前后的 load / store。
3. 性能的关键是 **把传输藏进计算**：Layer-wise Transfer、Request-level Async（RedHat 贡献）、L2 Prefetching（Dynamo 思路，先在 LMCache 落地）三种范式，分别在改动成本、调度复杂度和显存占用上做取舍。
4. **LMCache** 是一个独立的 KV cache 管理层（当时 10K+ star），用每节点 daemon + CudaIPC 零拷贝承接 vLLM 的指令，并提供请求级管理、压缩、非前缀复用和多租户能力。更宏观的口号是：计算靠扩展，数据靠分布。
5. **Mooncake** 一侧同时演进两个 connector：MooncakeConnector 做 PD 的 P2P 直传，MooncakeStoreConnector 做分布式池的 offload。传输引擎走 RDMA 零拷贝和拓扑感知多网卡；TENT 进一步做动态加载、自适应路由和秒级容错。
6. 在 Kimi-K2.5-NVFP4、Mooncake + NIXL、GB200、轮询路由的设定下，从 12 卡扩到 60 卡仍能保持 **>95% 命中** 和接近线性的吞吐，TTFT / TPOT 基本平稳。近期工作包括 GDS、DFS 副本、租户 ID 和工作负载感知的 session / priority hint；更远处则是云存储、消费级设备和跨机房的 Prefill-as-a-Service。
7. 课中和收尾问答把几件工程上的边界讲得更清楚：GPU 内 KV 由实例自管、出了 GPU 再交给外部系统；命中按 block 计；TCP 只是 RDMA 后备；Store 路径先写 host memory 再刷盘；用户侧要的是请求级管理，而不是分布式 HBM 池。国产卡异构 PD 当时仍在探索。
