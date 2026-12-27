# 第 21 期：拆解 DeepSeek 生产推理架构，从 DeepInfer 源码到技术报告

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（二十一）：拆解DeepSeek生产推理架构，从DeepInfer源码到技术报告** |
| 课件标题 | DeepSeek V4.1 推理系统拆解：DeepInfer 开源代码与部署 Q&A 解读 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 09 分 09 秒**（4149 秒） |
| 上传日期 | **2026 年 10 月 24 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1cgHP6BEp1 |
| 课件 | 官方 PDF 已按页导出为 `slides/21_ppt_01.jpg`–`32.jpg`（32 页）。图注多次写「来自 DeepInfer 部署文档」。 |
| 主讲 | **金阳**（主持口播这样称呼，转写也作「建样 / 建阳」，姓名用字不确定，不编造英文名） |
| 主持 | **汪志鹏** |

## 字幕与课堂情况

- 本笔记对照 **官方 32 页课件** 与 **SenseVoice 转写**（`raw/transcripts/21_BV1cgHP6BEp1.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:22 CST）整理。讲者会用第一人称「我」做判断（例如中小部署更看好 PP），这些按课件原文记录，不改写成官方教条。
- `[0:00:00]` 主讲致谢邀请，说准备大约三天，围绕 DeepSeek 开源的推理技术报告讲，会比较偏细节 / low-level，请大家包涵。四个要点与第 2 页一致：Prefill 路由 **不做 cache-aware**，前缀命中靠池化 KV；真正重点是几类 load balancer；EPLB 实测收益；DSpark 变长验证。架构是 Encoder / Prefill / Decode 三级分离，Encoder 是多模态 worker、卡不必最好；入口（entry point）他理解成类似 gateway，再打到 Prefill 池和 Decode 池，各自有负载均衡，内部还有 expert LB；P 和 D 共享 **DeepSeek 3FS**。主持补充：这套和 3FS 几乎只有自建机房才能做，直接去云厂商租很难抄；Encoder 用稍差点的卡（例如听说有公司用 4090）也通常只有自建机房才划算。
- 若干数字来自 DeepInfer 部署文档或讲者在指定配置下的实测，外推边界课件已经写明。

## 这一讲先要认识的术语

- **EPD 分离**：Encoder / Prefill / Decode 分开部署，P 和 D 共享池化的 KV 存储，另外还有专用存储节点。
- **Block KV（CSA）与 SWA KV**：V4.1 的两种 KV 分开存。前者是 top-k + 压缩后的 KV，落在 3FS 上，可跨机直接读；后者是最近 128 个 token 的滑动窗口，主要在本机内存，只在 128 的整数倍位置存快照。
- **EPLB / DPLB**：专家负载均衡和数据并行负载均衡。EPLB 有重排和冗余两个手段。
- **3FS + 10+2 EC**：池化 KV 的存储形态。读一次会打到 11 台机器。
- **DSpark 变长验证**：用 confidence head 预测接受率，动态决定每个请求这一步验证几个 token。

![标题](../slides/21_ppt_01.webp)

*官方课件第 1 页。*

![四个要点](../slides/21_ppt_02.webp)

*官方课件第 2 页。全场先记住这四句：Prefill 路由不做 cache aware，前缀命中靠池化 KV；真正的重点是几类 load balancer；EPLB 的实测收益几乎全来自重排；以及 DSpark 变长验证的结果。*

---

## 第 1 章 并行怎么拆，以及为什么要把 KV 池化

![EPD 分离](../slides/21_ppt_03.webp)

*官方课件第 3 页。图来自 DeepInfer 部署文档。Encoder、Prefill、Decode 分离，P 和 D 共享池化 KV，另有专用存储节点。*

![Prefill 小 EP，Decode Wide-EP](../slides/21_ppt_04.webp)

*官方课件第 4 页。当时暂时不开 TP 和 CP。*

Prefill 是 compute bound：只要能用满本卡算力，**EP4 扩到 EP8 不改善总吞吐**。Decode 大概率是 memory bound：EP 用通信换带宽，每卡留出更多显存，撑更大的 batch、放更多冗余专家。Encoder 单卡部署，便宜的卡就够。**TP 用峰值吞吐换延迟，延迟不是大问题时尽量不开。**

![Prefill 用 PP 还是 EP](../slides/21_ppt_05.webp)

*官方课件第 5 页。讲者判断：中小部署更看好 PP，大部署看好 EP。*

文档没聊 prefill PP。理论上 PP 也不改变峰值吞吐，只有一点流水线气泡。但 V4.1 **跨层共用 KV cache，对 PP 不太友好**；模型又训成每一层都不一样，天生也对 PP 不友好。EP 要完整做完 DeepSeek 这一套，需要不少流量和 prefill worker。只有几个 prefill worker 的中小部署，PP 更合适。

![开源世界为什么还得 cache-aware 路由](../slides/21_ppt_06.webp)

*官方课件第 6 页。*

大部分开源 KV cache 组件都是本机的、彼此不互通；即使声称互通，实际走 TCP 或低效 RDMA，也等于不互通。所以 router 必须做 cache aware，追着有前缀的那张卡发。DeepSeek 这条路径则相反：有池化存储，Prefill 路由可以不做 cache aware。

![从 share nothing 到存算分离](../slides/21_ppt_07.webp)

*官方课件第 7 页。数据库领域已经走过一遍。*

80–00 年代 share nothing 更合适，因为当时硬件做池化很吃亏，协议也没优化好。2015 年后 PolarDB、Redshift 等走上存算分离；现在连当年坚定 share nothing 的数据库也开始支持。讲者的类比是：share nothing 赢在网络和协议做不好池化；现在 RDMA 标配是 **8 个计算 NIC + 1 个存储/管理 NIC**，带宽和延迟不再稀缺，稀缺的变成 GPU 计算资源的弹性、利用率和运维方便。

---

### 并行与存储附近的问答（约 `[0:11:06]` 起）

- **3FS 这类存储是自己搭机房，还是买云服务？** 严格来说，他认识的 MLSys 圈子里，没有太多云厂商能布得起这个规模。数字来自官方报告。
- **不做 cache-aware 会不会导致延迟较高？** 这正是这条路线和开源社区常见路线不同的地方：Prefill 不做 cache-aware 路由，前缀交给池化 KV。后面和主持对比时也提到，生产上（例如第 15 期那套）很多时候更关心把算力打满的 load balance。
- **每次 Prefill 都要 host-to-host 再 host-to-device，从别的设备拉 KV 再放进显存吗？** 按官方报告，IO 路径应当是这样，后面有页专门讲。
- **用户量变小、要缩容时，EP 好像不容易动态缩节点？** 官方给了比较全面的弹性伸缩方案，包括 Prefill 侧收缩和 EP 伸缩。
- **生产环境真有人用磁盘做 KV 吗？如果是 RDMA 模式，盘不是得一直换吗？** 现场把这个问题放到存储页一起看，不要离开官方报告的设定去外推。
- 环形分配里为什么是 **134** 而前面说 128：因为还要多给 **MTP 投机大约 6 个**。
- **Entry point / hang point 是什么？** 他理解就是 gateway；gateway 会告诉机器去拉 SW KV，SW KV 的元数据在 entry point 维护。
- 有人问 Transformers 会不会做这类优化、工业界会不会成为主流：与本场关系不大，没有展开。

---

## 第 2 章 池化 KV：3FS、两种 KV，以及怎么换入

![存储机与 SSD 寿命](../slides/21_ppt_08.webp)

*官方课件第 8 页。*

每台 **20 块 30.73 TB SSD**，单台接近 **600 TB**；要求读 **40 GB/s**、写 **5 GB/s**。按 PCIe 4.0 时代估算，Samsung PM1733a 是接近的规格（已停产）；20 块理论上读能到 150 GB/s、写 82 GB/s，实际还要扣 EC、多副本等开销。KV cache 不能挑着存，所有用户的都要写，SSD 一直承接较高写流量，要按规格推算寿命。

![10+2 EC 与 3FS](../slides/21_ppt_09.webp)

*官方课件第 9 页。EC 相关的计算逻辑没有开源，只看到一些相关脚本。*

每张 GPU 对应的逻辑容量是 **14.4 TB**，10+2 EC 膨胀 20% 后是 **17.28 TB**。读一次直接给 **11 个节点** 发请求，顺带改善尾延迟。建议阅读 Jeff Dean 的 *The Tail at Scale* 以及 EC-Cache（OSDI ’16）。3FS 是 chain replication，这里应该是单副本（代码支持 chain 长度为 1）。3FS 不感知 EC 本身，主要管 placement：12 个 shard 放到 12 台机器，每台承担的 shard 要均衡。挂掉一台后重建流量也要均衡，这是平衡不完全区组设计（BIBD）。

![TTL](../slides/21_ppt_10.webp)

*官方课件第 10 页。**Agent 3 天，chatbot 7 天。*** chatbot 隔几天再续聊的比例更高，TTL 只给 3 天会掉 **0.5–1%** 的命中率。Decode 不做 offload，不受 cache 容量限制；Decode 产生的 KV 也会写盘，这样输出也能被命中。

![两种 KV 分开存](../slides/21_ppt_11.webp)

*官方课件第 11 页。*

| | Block KV（CSA） | SWA KV |
| --- | --- | --- |
| 内容 | top-k + 压缩后的 KV | 最近 **128** 个 token 的滑动窗口 |
| 显存分配 | 按 128 个 token（压缩前）分页，每个请求一张 block table | 每个请求一个固定槽位（StateBlock） |
| 持久化 | 3FS | 本机内存，只在 128 的整数倍位置存快照 |
| 跨机命中 | 任何机器直接读 | Entrypoint 记录快照在哪台机器，走 **400G VLAN** 拉回来 |

![SWA 槽位预留](../slides/21_ppt_12.webp)

*官方课件第 12 页。SWA 槽位启动时静态预留，不和 block KV 互相挪用。*

槽内按 **pos % 134** 当环形 buffer，多出来的 6 个位置给 MTP 投机失败回退。启动时按 **max_num_seqs × 1.2** 预留槽位，剩下的显存才给 block KV。调度时两边都分配得到才放行。每个请求的 SWA 快照约 **1.4 MB**（20 层 × 134 × 528 B）。

![命中长度看 block KV](../slides/21_ppt_13.webp)

*官方课件第 13 页。*

先查 block KV，得到 L1：它是 128 的倍数，最多到 L − 134。若 L1 处有 SWA 快照，就从 L1 继续算；没有则回退一个 block，从 L1 − 128 重放。重算只为重建 SWA，block KV 照样复用、不覆盖。重算时注意力窗口截断在这 128 个 token 内（bounded replay），得到的是近似的 SWA。**SWA 丢了的代价是常数 128 个 token，和上下文多长无关。**

![匹配在关键路径，拉取和换入可重叠](../slides/21_ppt_14.webp)

*官方课件第 14 页。*

匹配只查元数据，但后面要用命中长度算 compute quota，所以必须在路由前做完。拉取在另一个进程里异步做（3FS → host shm），和请求排队重叠。换入在 engine 进程内的线程里逐层做（shm → HBM），和前向计算重叠。

![四种换入搬法](../slides/21_ppt_15.webp)

*官方课件第 15 页。Block KV 一个 block 一层是 **22,784 B**；命中 64K token 就是 512 个 block，源和目的地址都是散的。*

1. Copy engine 逐个 `cudaMemcpyAsync`：每次独立 DMA，不占 SM。
2. Copy engine 批量 `cudaMemcpyBatchAsync`（CUDA 12.8 之后）：一次交一批，不占 SM，但 batch 大小和 CPU 提交仍有开销。
3. SM gather：kernel 用 SM 直接读 host 内存写到显存，占 SM，而且和前向 kernel 在同一个 GPU 队列里。
4. **GDR**：网卡做 RDMA write，从 shm 直接写到显存，不占 SM，换入线程也不调 CUDA API。

前三种都要过 CUDA，第四种完全绕开。**DeepSeek 选的是 GDR。**

![GDR 实测示意](../slides/21_ppt_16.webp)

*官方课件第 16 页。GB300 实测，DSV4.1 的 block KV 形状。左图 GDR 是网卡处理一个请求的开销，不含搬数据。具体柱状数字以原图为准。*

---

- **vLLM 能观测到每个 EP 的压力吗？** 可以。

---

## 第 3 章 EPLB：重排为主，冗余为辅

![EPLB 是冗余换 LB](../slides/21_ppt_17.webp)

*官方课件第 17 页。多占显存，换吞吐；冗余越多收益越小，要 case by case。DeepInfer 开源的是在线 EPLB。*

两个手段：**重排**按观测到的专家负载重新分配到各卡，不增加显存，分静态（启动时指定）和动态（在线）；**冗余**把一个专家的权重放在多张卡上，decode 时会多读权重。

![在线统计窗口](../slides/21_ppt_18.webp)

*官方课件第 18 页。DeepEP 的 dispatch 可以传入一个 GPU 计数数组（默认 None）。每张卡只统计自己卡上那几个专家；每步算完拷一份到全局窗口 buffer（例如 128 步），拷完清 0；每 K 步做一次重排。*

![副本选择](../slides/21_ppt_19.webp)

*官方课件第 19 页。同卡轮流分，不同卡错开起点，卡之间不通信。公式里 c_e 是专家 e 的副本数，i 是 token 在本卡这一批里的序号；**23333** 是质数，用来打乱报数顺序。*

![重排频率](../slides/21_ppt_20.webp)

*官方课件第 20 页。两边都大约十分钟一次。*

Prefill：每卡冗余 **4** 个专家，窗口 **100** 步，每 **1000** 步重排一次；中间 900 步的统计会被覆盖，只看最近 100 步。Decode：每卡冗余 **1** 个专家，窗口 **1000** 步，每 **10000** 步重排一次。重排时同步搬权重：同一个 NVLink 域内走 NVLink，跨域走 NCCL `batch_isend_irecv` 点对点。

![目标是削峰](../slides/21_ppt_21.webp)

*官方课件第 21 页。每一步整个系统的速度取决于那一步最慢的卡。在给定 worker 和专家槽位下，让观测窗口里每一步「最慢那张卡」的总耗时最小。不追求平均。*

![第一步：冗余名额分给最热专家](../slides/21_ppt_22.webp)

*官方课件第 22 页。每层单独算。过热的专家放哪张卡都扛不住，只能复制。*

每份负载 = 专家负载 ÷ 副本数。对窗口里的每一步找出每份负载最高的专家，假设把这份副本给专家 j，看各步最高负载之和会不会降下来，选加完后总和最小的 j。负载加上 `1e-4 × 编号`，只是为了让 argmax 确定。页上给出了相应的伪代码。

![第二步：Best Fit Decreasing 装箱](../slides/21_ppt_23.webp)

*官方课件第 23 页。先放热专家，闲专家填缝。示意只画了一步的负载；实际按观测窗口里每一步都算，放到「每步最忙卡负载之和」最小的卡上。*

![实测：端到端大约快 2%，几乎全来自重排](../slides/21_ppt_24.webp)

*官方课件第 24 页。*

配置：2 台 GB300（**EP8/DP8**），SWE-smith 真实 agent prompt（p50 约 **7k** token），greedy 固定输出 1024 token，c512。V4.1-Flash **384 专家 top-6**，每卡 48 个。结论：EPLB 端到端大约快 **2%**，收益几乎全来自重排；**只加冗余不重排反而略亏**，多出来的槽位只是多读权重。**EP8 规模有限，结论不一定能推到 EP64。**

---

- **报告里的 KV Connector 还没开源，缺了这部分还能跑 DeepInfer 吗？** 如果测的是 **计算性能**（例如 EPLB），可以；**存储方面的测试不行**。
- **冗余专家会不会影响最大并发、是不是也影响成本？** 会占一点显存，因而可能影响并发和成本，但「一个专家」的量他没有现场具体算过，只说是一点点。
- 主讲用顶分布数据集复现时，EPLB 数字和官方报告的「一点零几」不完全一样，可能因为数据倾斜，以官方报告和自己写明的设定为准。

---

## 第 4 章 DPLB、组 batch，以及 DSpark 变长验证

![剩下的是 DP 之间的均衡](../slides/21_ppt_25.webp)

*官方课件第 25 页。Prefill 和 Decode 都是 DP + EP，每一层都要等 attention 最慢的那张卡，再一起进 MoE 的 all-to-all。两边的 attention 耗时由不同因素决定，表面上是两个 load balancer，实际都围绕 DPLB。DeepSeek 自评：吞吐达到完全均衡时离线 benchmark 的 **80%**。*

![Prefill 按上下文长度分 4 个桶](../slides/21_ppt_26.webp)

*官方课件第 26 页。桶是 &lt;16K、16–64K、64–256K、≥256K。*

分桶是因为 attention 和上下文长度不是线性关系：同样 1K token，500K 上下文比 10K 的慢；不同长度下 attention 和 MoE 的比例也不同。所有机器共享 3FS，上下文增长时请求在桶之间迁移，不降低命中率。引擎也会按负载在桶之间迁移，每个桶有自己的单 batch 算力配额上限。讲者提到 Together 之前探索过类似分桶，开源 router 里不一定常见。

![引擎按算力配额主动拉请求](../slides/21_ppt_27.webp)

*官方课件第 27 页。是 pull based，不做 cache aware。讲者猜测每个 tier 一个消息队列。*

每个引擎有成本估算器 `cost(q, c)`，算的是 compute quota，约束的是 **attention 耗时，不是整个 step**。引擎按待处理请求和剩余 quota 自己拉。DP 组内按 least compute quota 派发；组之间和组内都用 compute tokens 作负载指标。

![按时间预算组 batch，不固定 chunk size](../slides/21_ppt_28.webp)

*官方课件第 28 页。队列是 FIFO。DP 调度器按时间预算组 batch（按 DualPath 是 **300 ms**），再在 DP 组内 all-reduce min 收紧。估算器先离线跑出耗时表，再按表估到合适的时间去组 batch。DualPath 也讨论过 prefill LB，但 DeepSeek 这里没有引用，调度算法差异也挺大，课件把「为什么」留给听众。*

![Decode：同时平衡请求数和 KV 总长度](../slides/21_ppt_29.webp)

*官方课件第 29 页。不分桶。*

请求数决定 GEMM 相关算子，KV 总长度决定 attention，本质也是某种 cost。短请求发到并发低但 KV 总长度大的卡（填 batch 维度），长请求发到 KV 总长度小的卡。按 DualPath：DP 组之间用 total tokens 平衡；组内先算 KV 平均线，放宽 **5%**，线内选请求数最少的，都超了就选 KV 最少的。

![Vision Encoder 和 PD 扩缩容](../slides/21_ppt_30.webp)

*官方课件第 30 页。Vision Encoder 由 P 随机选一台机器，机器内部把图像交给活最少的 worker。PD 扩缩容：prefill 看整体 compute tokens，decode 看 num running，也就是系统整体的 batch size。*

![DSpark 变长验证](../slides/21_ppt_31.webp)

*官方课件第 31 页。数据来自 DeepInfer 部署文档，EP64。*

Confidence head 预测每个 draft token 的接受率。大 batch 下固定投 5 个去验证代价高。按接受率和离线 profile 的吞吐曲线，动态决定每个请求验证几个。结果：每步验证的 token 数从 **5 降到 3.2–4.4**，平均接受长度基本不变（**3.29 vs 3.20**）。

![Q&A](../slides/21_ppt_32.webp)

*官方课件第 32 页。*

### 后半场与闲聊问答（约 `[0:39:13]` 至结束）

- **CSA 里 token 不能被 4 整除是直接丢弃吗？SWA 不满 128 呢？** 他的理解是：应当丢弃；SWA 不满 128 也应该丢掉。
- **分桶和 router 选机器有什么区别？桶里还有多个 PD group 吗？** 分桶是先分到一个 **机器池**，再在池子里选机器，再选卡。这里讲的是 **P 的池子，没有 D**。
- **估算器表里查不到的 token 序列怎么处理？** 类似插值：可以拟合出来再处理。
- **有没有低成本、比较沉默友好的部署，例如只租一两台 GB300、没有 1F1B？** 更接近单机 / 小规模把 DeepInfer 跑起来的场景。报告里有些有意思的点（例如怎么处理 replay），可以实际试；主讲记得文档里对此有设计，但这一页课件没完全展开。
- **开源社区是不是都 Prefill 优先？PD 分离时推荐哪个 router？** 看路由策略。他的理解是：如果不做 PD，vLLM 是 Prefill 优先。PD 用哪个 router 没有在这里给唯一答案。
- **只靠 L2/L3 缓存，是不是和上 3FS 区别不大？DP 开了 cache-aware 是不是就有收益、不必读盘？** 要 case by case，取决于 L2/L3 用什么、怎么做；3FS 还和机房环境强绑定，多数机房做不了报告里那种 load balance。现场有人问 3FS 是否完全没有开源议题，没有给出「已经完全开源」的结论。
- **DeepInfer 知乎文里 P99 优化很好，是系统工程问题吗？** 是。仔细读会发现关键组件用 **C++** 写，不是纯 Python；要改底层，对 C++ 水平有要求。
- **为了支持多种模型，会不会必然给某个模型带来副作用？** 引擎里写无数 if/else，某种意义上等于每个模型一个引擎，但抽象也可能让代码完全没有可读性，带来开发负担。他个人觉得 **生产上一个框架只服务一个模型，可能是最好的方案**。若只是想部署、没有自研引擎的团队，建议还是先用 vLLM 这类开源方案尝试。
- 学这些用 GPT 还是 DeepSeek？手头能拿到的最好的模型就行。录像都会上传，合集里已有二十多期；回放一般当天下午。vLLM 微信学习群二维码刚更新，已经建到 **五群**，扫频道置顶动态即可。Kimi K3 部署实战是第 15 期那堂，不是另一期只讲模型的课。有人问最近 vLLM 0.32.0 某个 to 版本做什么，主持当时不清楚具体含义。

`[1:08:46]` 学习群继续扫置顶；明天线下自习会可能继续讨论。直播结束。


---

## 本期工程经验

- 有真正互通的池化 KV，Prefill 路由就可以不做 cache aware，前缀命中交给存储；开源组件如果只是本机、或只是低效 RDMA，router 就只能追着前缀所在的卡发。
- Prefill 和 Decode 的并行不要套同一套：Prefill 是 compute bound，小 EP 往往就够；Decode 是 memory bound，Wide-EP 用来换显存和 batch。延迟不是主要矛盾时，尽量少开 TP。中小规模 Prefill 可以更看好 PP，但 V4.1 跨层共用 KV、且每层结构不同，对 PP 并不友好。
- 池化存储的硬件可以很豪华，真正要算的是 **SSD 写寿命**：KV 不能挑着存，所有用户都要写。TTL 也要按业务分，chatbot 比 agent 更需要长一点（7 天 vs 3 天），少几天会掉 0.5–1% 命中。
- V4.1 把 Block KV 和 SWA 分开：跨机命中看 Block KV；SWA 丢了只重放常数 128 个 token。匹配必须在路由前做完（要用命中长度算 quota），但 3FS 拉取和 GDR 换入可以和排队、前向重叠。散地址的小块拷贝，DeepSeek 选 GDR 是为了不占 SM、也不走 CUDA API。
- EPLB 先想削峰，不要先堆冗余。在 EP8 这组实测里，端到端大约 **+2%**，而且几乎全来自重排；只加冗余还可能略亏。这个结论不要直接推到 EP64。
- DPLB 要同时盯 GEMM（请求数）和 attention（KV 长度 / 上下文分桶）。Prefill 按长度分 4 桶、按时间预算组 batch（例子是 300 ms），引擎 pull 请求而不是 cache-aware push。Decode 用 KV 平均线 ±5% 做选择。
- 投机解码在大 batch 下不要固定验证长度。DSpark 用接受率动态决定验证几个 token，验证数从 5 降到 3.2–4.4，接受长度几乎不变。
- 3FS + EPD 这套和自建机房、存储规模强绑定，不要默认能在公有云上抄过来。KV Connector 若未开源，仍可测计算侧（如 EPLB），不能据此声称存储路径已复现。冗余专家会占一点显存，但不要在没算过账时夸大成本。CSA / SWA 对不齐块长时，口播理解是丢弃。
- 生产上「一个框架只服务一个模型」可能比堆无数 if/else 更干净；没有自研引擎团队时，先用开源 vLLM 部署往往更合适。关键路径用 C++ 而不是纯 Python，是他们看到 DeepInfer P99 的原因之一。

## 本期重点回顾

1. DeepSeek V4.1 生产推理是 EPD 分离 + 池化 KV（3FS，10+2 EC）；Prefill 路由不做 cache aware。
2. 两种 KV 分开存：Block KV 可跨机直接读，SWA 以 128 token 为窗口，缺失只付出常数重放代价。
3. 换入选用 GDR；EPLB 以在线重排为主，EP8 实测约 2% 端到端收益几乎全来自重排。
4. DPLB 覆盖 Prefill 分桶 / 时间预算组 batch，以及 Decode 的请求数与 KV 长度联合均衡；自评吞吐可达完全均衡离线 benchmark 的 80%。
5. DSpark 变长验证在 EP64 文档数据上把每步验证数从 5 降到 3.2–4.4，接受长度基本不变。
