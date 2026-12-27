# 第 13 期：将系统效率推向极致，Attention–FFN 分离详解

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十三）：将系统效率推向极致，Attention FFN分离详解** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 28 分 08 秒**（5288 秒） |
| 上传日期 | **2026 年 8 月 15 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV14Jgg6iEhN |
| 课件 | 官方两套：`AFD-Plugin(1).pptx`（15 页，已复制为 `slides/13a_ppt_01.jpg`–`15.jpg`）；`FastAFD_Vllm_Study_Slides(1).pptx`（24 页，官方图片导出 23 张为 `slides/13b_ppt_01.jpg`–`23.jpg`，其中第 23 张为致谢页，对应 PPTX 第 24 页）。 |
| 主讲（上半场） | **江晨舟、蒲削锟**（课件署名 @huawei），介绍 vLLM 外部插件 **AFD Plugin** |
| 主讲（下半场） | **Yichao Fu、Yuxuan Zhang、Ruitian Wang、Junda Chen、Hao Zhang**（UC San Diego / SJTU / hao-ai-lab），介绍 **FastAFD** 在 GB200 NVL72 上的大规模实践 |
| 相关链接 | [github.com/vllm-project/afd-plugin](https://github.com/vllm-project/afd-plugin)；[github.com/hao-ai-lab/FastAFD](https://github.com/hao-ai-lab/FastAFD)；[haoailab.com/blogs/fastafd](https://haoailab.com/blogs/fastafd/) |

## 字幕与课堂情况

- 本笔记对照 **两套官方课件** 和 **SenseVoice 转写**（`raw/transcripts/13_BV14Jgg6iEhN.json`，2204 段，20:19 CST 落盘）整理。专有名词已按课件纠正（AFD、FastAFD、CAMP2P、DBO、MegaMoE、GB200 NVL72 等）；转写含糊处会标明，不编造原话。
- 上半场主讲 **江晨舟**、**蒲削锟**（华为；口播里江晨舟请「小坤 / 肖坤」自我介绍，按课件署名记为蒲削锟）。下半场主讲 **Yuxuan Zhang（宇轩）**，合作者还有 **Yichao Fu（口播「一超富」）**、**Junda Chen（俊达 / 晋达）**、**Ruitian Wang（交大实习，转写为「玩一天」）**，导师 **Hao Zhang（张浩）**。主持是 **汪志鹏**。
- 时间戳为 `[时:分:秒]`。上半场约到 `[0:45:00]`，随后进入 FastAFD；中途和收尾问答很多，已按时间写进对应章节。FastAFD 官方图片比 PPTX 少 1 页（导出 23 张，PPTX 24 页）；正文按 PPTX 页序讲解，插图与官方 `13b_ppt_XX.jpg` 对齐，致谢页对应 `13b_ppt_23.jpg`。

## 这一讲先要认识的术语

- **AFD（Attention–FFN Disaggregation / Attention–FFN 解耦）**：把 Transformer 里的 Attention 路径和 MoE / FFN 路径放到 **不同的计算资源池** 上，中间用 Connector 交换激活。模型计算语义不变，变的是放置（placement）和批处理机会。
- **共置（colocated）**：同一组 worker 同时保存 KV cache 和 Expert 权重，用同一个 admitted batch 喂给 Attention 和 MoE。
- **A:F / M:N 配比**：Attention 实例（或 node）数与 FFN 实例（或 node）数之比。解耦后这是一个独立旋钮。
- **DBO / uBatch（微批）**：把一个 decode step 拆成多个微批，让通信和两类计算交叠。AFD Plugin 里 DBO 当时固定 **2 个 uBatch**；FastAFD 实验里 **mb=2** 同样是测得的最小有用点。
- **CAMP2P / CAM Async / P2P NCCL**：AFD Plugin 的三类 Connector——NPU 同步、NPU 异步、GPU NCCL P2P。
- **T_a / T_e / T_AFD**：Attention 阶段时延、FFN/Expert 阶段时延、整个 AFD decode step period。理想流水是 `T_f = max(T_a, T_e)`；要让 FFN 藏在 Attention 周期下，需满足 **T_e ≤ T_a**。
- **MegaMoE**：FastAFD 把 token 搬运和 Expert 计算融进 role-specialized / persistent kernel，减少 buffer、launch 和暴露出来的 FFN stage。

---

## 上半场 AFD Plugin：把解耦做成 vLLM 外部插件 `[0:00:00]` – `[0:36:30]`

### 为什么要拆 Attention 和 FFN `[0:00:00]` – `[0:07:11]`

![AFD Plugin 标题](../slides/13a_ppt_01.webp)

*官方 AFD 课件第 1 页。副标题：vLLM 中的 Attention–FFN 解耦。*

开场江晨舟介绍自己来自华为，并请小伙伴自我介绍；随后 FastAFD 一侧也亮了相：导师是 **张浩**。汪志鹏说张浩老师带出过很多学生，大家熟悉的 **PD 分离** 也来自这个实验室，是他们同事 **晋达（Junda Chen）** 做的。`[0:00:00]`–`[0:01:00]`

江晨舟先介绍仓库：这是 vLLM 下的一个 **外部插件**，做 Attention–FFN 分离。当时开源大约 **20 天**，还是比较早期的实验性质插件，模型适配、性能和收益场景都还在摸索，工业界落地情况也是大家很关心的问题。仓库当时主要精力在 **昇腾** 硬件；GPU 更多是 demo，没有过多追求性能，希望社区一起把 GPU 和其他硬件 backend 补上。汪志鹏请他们先讲清楚什么是 AFD，他们说后面就会讲。口播还提到，这个想法最早也是 **字节** 那边提出来的（后文宇轩会把它说成一篇叫 fer 的文章，没有开源）。`[0:01:00]`–`[0:02:54]`

![动机：资源需求不匹配](../slides/13a_ppt_02.webp)

*官方 AFD 课件第 2 页。*

当前部署 MoE 的一项主要挑战，是 Attention 与 MoE 层的 **异构需求被绑在一起**：

- **Attention** 受 **KV Cache 容量**约束。上下文越长，一个解码批次能容纳的活跃请求越少，开销越来越由 KV Cache 读取主导。
- **MoE / FFN** 需要足够大的 token 批次，专家 GEMM 才有效率。批次一收缩，专家利用率就下降。

上下文从短到长，这个错配会持续放大：批次充足 → 批次收缩 → 批次不足。课件备忘写得很直白：活跃解码批次逐渐缩小，MoE 拿不到高效执行专家计算所需的足够 token。

口播把两条轴讲得更具体。Attention 访存要求高：除了读自身权重，还要大量读历史信息，比如 KV；若是带压缩 KV 的新注意力（口播提到 DSA / 压缩 KP 一类），或带线性记忆模块的结构，读的内容会不一样，但都偏访存。Attention 的访存和计算会随 batch 增长，整体计算强度相对稳定。MoE / FFN 则基本是矩阵乘，访存量比较固定，主要就是专家权重。Decode 下，FFN 利用率常常不足：把 batch 不断打大时，Attention 时间大致随 batch 线性增加，FFN 从很小的 batch 到某个区间却仍可能是 **HBM 带宽受限**，算力没有用起来。短上下文时一张卡的 KV 容量允许更大并发，FFN 还能喂得比较饱；上下文变长，或追求时延、batch 开不大时，FFN 大部分时间是在访存——专家权重要读很多，真正算的却不多，计算资源就浪费了。`[0:02:54]`–`[0:05:46]`

![解耦带来的三件事](../slides/13a_ppt_03.webp)

*官方 AFD 课件第 3 页。方法是把 Attention 与 FFN 部署到独立集群，通过 RDMA / NVLink / UB 交换激活。*

解耦之后可以同时做三件事：

1. **弹性配比**：独立调整 A:F 实例比例，突破共置场景里那个共同的 batch 上限。
2. **异构部署**：Attention 与 FFN 可以分别选更划算的硬件，进一步压低 decode cost。
3. **低时延**：用异步调度去掉全局同步屏障，让通信和计算重叠，减少 idle waiting。

口播补充：共置可以看成 A:F 为 **1:1**；解开之后才能独立配比，比如把 Attention 卡数加多，把 FFN 的计算利用率抬上去，从而降低一定成本。两边计算特征不同，也可以探索异构：要么换性能，要么用更便宜的卡降成本。分离之后还可以做异步。现在大 batch 下，Attention 算完后的专家路由和 dispatch 仍可能有同步屏障，快慢不齐；拆开后有机会去掉「全局一批」的同步屏障。他们还提到，几个月前黄仁勋在 GTC 上发布过某种异构方案（口播为 Rubin 一类卡和 LPU 卡，让 LPU 去算 FFN；LPU 的确切产品名按口播记录），带宽比现在的 B 系列高很多倍，他们猜测会走异步，用更高带宽把 FFN 时延压下去。`[0:05:46]`–`[0:08:13]`

直播间问：**为什么小 batch 会浪费显存？** 汪志鹏先确认，对方可能指的是浪费 **利用率**，不是显存本身。江晨舟同意：容量有限，序列一长，能打的动态 batch 就小，MoE 计算效率就不会高。一个很直观的理解是：算 1 个 token 和算 60 个 token，端到端时间有时差不多，因为卡在访存上。又有人问 **稠密层和 MoE 有什么不同、怎么分析**。可以实际去测；MoE 更稀疏，对一整层专家来说，相当于有效 batch 变小了。他们没有在稠密模型上做过太多实验，稠密或许有类似问题，但收益可能没有 MoE 那么明显。`[0:08:13]`–`[0:10:10]`

### 插件架构、Connector 契约与 CAMP2P 流水 `[0:07:11]` – `[0:22:18]`

![项目概览](../slides/13a_ppt_04.webp)

*官方 AFD 课件第 4 页。仓库 github.com/vllm-project/afd-plugin。*

AFD Plugin 是 vLLM 的 **外部插件**：把 Attention 与 FFN / MoE 拆成独立运行角色，通过 Connector 交换激活，两侧资源按负载独立扩缩。接入路径是 `vllm.general_plugins`、role worker、model wrapper 与 `additional_config`。覆盖 **CUDA 与 Ascend NPU**，支持同步 Decode 与异步 Prefill Connector。兼容边界写得很严：**不修改 vLLM / vLLM-Ascend 的 source tree**。当时状态是 **experimental**，还需要在更多硬件和大规模场景里验证。口播对应：插件走 vLLM 已有的 `general_plugins`，社区里不少仓库也是这样接入的；覆盖 GPU 和昇腾 NPU，后面会讲昇腾上的性能探索，GPU 还是初步实现，欢迎感兴趣的同学参与。工作主要在 decode，以及异步 prefill（prefill 的动机和前面说的 FFN 利用率不同，后面单独讲）。`[0:10:10]`–`[0:11:37]`

![架构拆分](../slides/13a_ppt_05.webp)

*官方 AFD 课件第 5 页。*

四块角色：

- **Attention Role**：负责调度、KV Cache 与注意力计算。`AFDAttentionWorker` 管请求执行、设备协调、调度与状态；`AFDAttentionModelRunner` 组织批次、Attention 前向、KV Cache 与图执行；AFD Metadata 维护 DP、uBatch、序列映射及图运行元数据。
- **AFDConnector**：统一的 Send / Recv。`P2pNcclAFDConnector` 走 GPU NCCL P2P；`CAMP2pAFDConnector` 走 NPU 上的 HCCL / CANN 同步收发；`CAMAsyncAFDConnector` 走 CAM 算子异步交换 MoE 数据。其余加速器预留扩展接口。
- **FFN Role**：`FFNEngineCore` 接收 Attention 激活；`AFDFFNWorker` 管理设备、请求队列和生命周期；`AFDFFNModelRunner` 做 FFN / MoE 前向与结果聚合；FFN Loop 持续收激活、计算、回传。**FFN 侧没有 Scheduler**。
- **AFD Model Wrappers**：按角色封装模型层，并管理 uBatch 的拆分、阶段衔接和执行节奏。

口播强调：FFN 角色更像一个 **服务化的被动层**——不 cache KV，也不做 scheduler 调度，只被动接收 Attention 传来的激活或路由信息。Attention 一侧基本继承了 vLLM，包括 core scheduler；他们用 worker class 指定了 Attention worker 和 FFN worker，各自带自己的 model runner。GPU 上的 runner 继承已有 GPU model，当时还在 **v1**，此前基于 v1 开发，最近开始做 **v2**。FFN 侧更简单：一个 worker、一个 runner，循环接收、计算、发送，由 Connector 控制。GPU 上通信做的是比较简单的 P2P；昇腾上也做了 P2P，以及给 prefill 用的异步通路。模型侧需要改动，所以有自己的模型包装；他们做过 DeepSeek V3.2 一类，当时正在支持 DeepSeek V4，社区小伙伴也在帮忙做 **Qwen3 / Qwen3.5**。`[0:11:37]`–`[0:15:01]`

直播间问：现在 AFD 还有什么问题没解决？汪志鹏觉得 **Model Runner 从 v1 到 v2** 就是一个很好的切入点，也想听他们分享如果给仓库做贡献，有哪些方向。江晨舟先把仓库讲完再集中回答。贡献方向包括：在模型侧适配之后，用已有 Connector 把收益测出来；给已有 Connector 做性能优化，或 **新增一个通信 backend**——他比较欢迎大家加新的通信后端；另外也可以听后面宇轩的 FastAFD，那侧对 GPU 研究更深，他们也希望能把那一套集成进来。他自己这边更多是提供 vLLM 上的框架接入，以及昇腾上的实验情况。`[0:12:38]`–`[0:16:30]`

![运行架构示意](../slides/13a_ppt_06.webp)

*官方 AFD 课件第 6 页。Attention 负责调度、KV Cache 与采样；激活值和计算结果由 Connector 双向传递。*

![Connector 基类契约](../slides/13a_ppt_07.webp)

*官方 AFD 课件第 7 页。对应 `afd_plugin/connectors/base.py` 与 `docs/design/module/connector_contracts.md`。*

Base 只定义语义和时序，具体后端由 P2P、CAMP2P、CAM Async 实现：

- 生命周期：`parse_extra_config` → `init_afd_connector` → `is_initialized` → `close`，资源由 Connector 自己管。
- Attention 数据面：`send_attn_output(hidden_states, context)`，`recv_ffn_output(ref_tensor)`。
- FFN 数据面：`recv_attn_output()` 取 payload，`send_ffn_output(output, context)` 返回。
- 可选控制面：同步 Connector 才启用，用 `control_plane` 传 DP metadata；CAM Async 则由 dispatch payload 驱动。

![CAMP2P 双微批完全重叠](../slides/13a_ppt_08.webp)

*官方 AFD 课件第 8 页。*

**DBO 把通信嵌进双微批流水**，让 Attention 的执行窗口完整覆盖当前批 FFN：

1. Attention 侧先接收上一层 FFN 返回的激活，执行 uBatch1。
2. uBatch1 完成后立刻 P2P 发往 FFN，同时启动 uBatch2。
3. **FFN(uBatch1) 完整落在 Attention(uBatch2) 的时间窗内**。
4. FFN 输出发回 Attention，两侧继续后续微批。

缩短 FFN 计算段后，下一批 Attention 与 FFN 可以同步启动；通信、专家计算与返回阶段持续流水，减少同步等待。

口播把请求路径说成：请求进来后仍走大家熟悉的 core scheduler 和 KV 管理，但不会跑原有的 GPU 类，而是进他们的 worker / model runner；模型是对已有模型的包装和切分。当前对模型侧的改动，会给后续版本升级增加维护难度。他正在持续削减侵入式修改，也提了一些方案；这是社区同学很好的接入点——一起讨论怎么减少 patch 影响。最好改动能适用于所有模型，输出不变。FFN 启动时，现在的做法还比较「暴力」，会跳过一些 Attention 才需要的初始化；他们希望 FFN 以后走出一套自己的方式，尽量少受 vLLM 主线更新影响，不过当时还没开始做。中间由 Connector 在 Attention 算完后发送、FFN 计算后再传回；传输层由 connector base 抽象出公共的 send / recv 接口，玩法和 KV Connector、EPD 一类接口很像。**模型到底在哪一层切分** 也是值得讨论的题目，不一定非要按他们现在的切法，不同模型可能有更好的定制。`[0:16:31]`–`[0:20:22]`

Decode 时会把一个 step **切成两个 uBatch**。这套基础设施来自上游社区的 DBO，他们没有自己再造一轮。必须切成两份的原因很直接：不切就是串行——这边整段算完发给 FFN，FFN 算完再发回来，中间互相等，气泡会很大。切成两份后，一边的 FFN 可以和另一边的 Attention 交叉执行。`[0:20:23]`–`[0:22:17]`

### Prefill 异步分离与两边的性能实验 `[0:22:18]` – `[0:36:30]`

![Prefill 异步分离](../slides/13a_ppt_09.webp)

*官方 AFD 课件第 9 页。对比同步方案与 AFD 异步方案，并给出四个通信算子。*

同步对照是 AF 不分离，Attention 侧例如 Attn DP2CP16 / DP4CP8，FFN 侧 EP32。异步方案把 AF 分开，例子是 Attn **DP3CP8**、FFN **EP8**。Attention 与 FFN 独立推进，A2F send / F2A recv 穿插在请求流水中，EP 侧连续处理各请求的专家计算。四个异步通信算子是：

- **dispatch_send**：Attention 卡按路由表把每个 token 按 top-k 分到对应 MoE Expert 卡的共享内存，同时把共享专家的 token 均匀分给各卡。
- **dispatch_recv**：MoE Expert 卡轮询各 Attention 卡的共享内存，就绪后按专家维重排收集到本地 buffer，输出每个专家收到的 token 及元信息。
- **combine_send**：本地专家算完后，按 dispatch_recv 的元信息把路由专家和共享专家的结果按原路写回对应 Attention 卡。
- **combine_recv**：Attention 卡等所有 Expert 卡回传完成，按路由表读出每个 token 的 top-k 输出与共享专家输出，再按门控分数加权累加。

![分别启动 Attention 与 FFN](../slides/13a_ppt_10.webp)

*官方 AFD 课件第 10 页。GPU P2P serving 示例，来自项目 README。*

同一组 `host` / `port` 与 rank 数必须在两侧保持一致。Attention 侧和 FFN 侧都是 `vllm serve`，差别主要在 `--additional-config` 里的 `"role": "attention"` 或 `"ffn"`，以及各自的 `--port`（例子是 18000 / 18001）。Connector 用 `P2pNcclAFDConnector`，双方指向同一组通信 `host/port`（例子是 `127.0.0.1:6239`），并声明 `num_attention_ranks` 与 `num_ffn_ranks`。模型例子是 DeepSeek-V2-Lite，并打开 `--enable-expert-parallel --enforce-eager`。

![同步 Decode 结果](../slides/13a_ppt_11.webp)

*官方 AFD 课件第 11 页。单位：output tokens/s/die。*

测试口径：版本 **v0.19.1rc1**；模型 **DeepSeek-V3.2 W8A8**、硬件 **Ascend 910C**，输出长度 512–1,536 tokens，吞吐按物理 die 归一化。使用 **forced expert balancing**，仅用于受控性能对比，**不代表精度或生产 serving**。

| Input | EP64 | 48A16F | Δ vs EP64 | 64A16F | Δ vs EP64 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 232.6 | 220.3 | **−5.3%** | 258.9 | **+11.3%** |
| 32K | 168.2 | 151.4 | **−10.0%** | 183.3 | **+9.0%** |

结论要连着读：**解耦提供了资源配比的调参空间，但不保证任意 A:F 比例都更快。** 64A16F 相对共置 EP64 提升 9%–11%；换成 48A16F 反而更慢。

口播补充：这是刚开源时、基于 **v0.19**、在 **910C** 上、用 DeepSeek V3.2、定长 16K / 32K 测的。图上前面平稳的部分是满并发，后面往下滑是请求逐渐跑完。提高比例之后，单卡吞吐有一定提升，但还有空间——当时 **卡不够了**，没能再测更高比例。后面 FastAFD 的同学说过，他们在更极端的比例上还能把单卡吞吐再抬一截。收益主要来自 Attention 侧 KV 容量变高：权重拆开后，Attention 卡主要只留 Attention 权重，专家权重放到 FFN，平均每卡 KV 容量上升，batch 就能打得更大；只要 FFN 还停在前面那张图的访存受限区间里，吞吐就能上去。这里开了专家均衡，是因为跑的是 benchmark；16F 也和 EP64 里每卡 4 个专家对齐，可以看成 256:64 的等比例缩小。`[0:28:34]`–`[0:31:02]`

![异步 Prefill 结果](../slides/13a_ppt_12.webp)

*官方 AFD 课件第 12 页。*

对照是 **DP4PCP8** vs. AFD（**DP3PCP3 + EP8**），模型仍是 DeepSeek-V3.2，硬件 Ascend 910C，版本同样 v0.19.1rc1，使用减层模型并开 forced expert balancing。

- **TTFT**：中负载（RQS 6–10）时 P50 TTFT 降低 **60%–70%**；高负载（>14）仍降低 **25%**。各分位 TTFT 均优于 DP4PCP8。
- **GOODPUT（有效吞吐）**：TTFT SLO 2s 时 0.223 vs. 0.095 req/s/die；SLO 5s 时 0.272 vs. 0.218 req/s/die。SLO 越严，AFD 的有效吞吐优势越明显。课件概括为：异步 AFD 同时改善尾延迟与 SLO 有效吞吐，P50 TTFT 降低 60%+，有效吞吐最高约 **2.2×**（2s SLO 下 0.223/0.095）。

口播先把 prefill 的动机和 decode 区分开：昇腾上 prefill 常见多 DP，例如 DeepSeek V4 / V3.2 用 DP4TP8 或类似部署。大 EP 同步方案下，各 DP 上调度到的序列长度、token 数可能不一样，Attention 时间就不齐——有的 DP 请求多或 token 多，有的是短请求或缓存命中率高，算得很快，却还要在 all-to-all 上同步，空跑会很多。拆开并做成异步后，Attention 可以独立往前走，算完发给对应层，再收回来，减轻每一层因 EP 同步造成的空转。异步 dispatch / combine 那套高性能算子，是另一位小伙伴 **肖峰**（口播名）他们实现的。`[0:22:18]`–`[0:24:40]`

直播间问：**uBatch 是怎么切出来的？** 可以看上游 **DBO**。它有一个可通过命令行传递的阈值，当 decode 的请求数或 token 数超过阈值就会切分。DBO 实现比较复杂，大约去年在 vLLM 上落地，当时还用过多线程，和模型实现耦合较深，一时半会讲不清。感兴趣可以直接把代码拿下来问 AI：DBO 是怎么回事、uBatch 怎么实现。DBO 本来就是给大 batch 做的——一边通信时，另一边可以计算，通信和计算的资源相对隔离，才能同时转起来。vLLM 官网上的 developer 设计文档里，也有大 EP 下 dual batch 的流水说明；想给 vLLM 做贡献，建议先读这些设计文档。`[0:24:15]`–`[0:28:02]`

用法上，所有 AFD 开关走 `additional_config`，用 role 指定 Attention 或 FFN，并指定 Connector。KV 或 EPD 有自己的命令行；这是外部插件，所以先走 additional_config，如果以后有机会进主仓，再看要不要改。异步实验用的是真实线上数据集，在不平衡情况下，TTFT 和 SLO 达成率都有提升；口播里对照大约是 **3:1**（Attention DP 与 FFN EP 的配置，他提到 PPT 上有一处笔误）。精确数字以课件为准。`[0:28:02]`–`[0:32:00]`

![下一步路线图](../slides/13a_ppt_13.webp)

*官方 AFD 课件第 13 页。路线图基于 vllm-project.github.io PR #263（课件标注 2026-07-23 访问）。*

当时的边界：vLLM 版本精确绑定、Model Runner v1、Decode-only Graph、DBO 固定 2 uBatch、硬件门控 E2E。四条下一步：

1. **社区发布**：合并 PR #263，完成站点 CI；确认 canonical repo、README、Recipe 与 Issues 可公开访问。
2. **兼容与执行**：跟进新版 vLLM，评估 Model Runner v2，扩展 Graph、uBatch、异步 Stage 与 Rank Topology。
3. **验证与覆盖**：增加 DeepSeek V4 与 Kimi K3 支持，覆盖准确性、TTFT/ITL、吞吐、稳定性与多节点；扩展 MoE 模型与 Connector 并同步 Recipe。
4. **新场景**：对接 vLLM-Omni 与多模态流水（AR / DiT 等），以及异构硬件与互联上的调度、放置和通信计算重叠。

目标是让 AFD 从「可运行的外部插件」变成可复现、可扩展、可与上游协同的 MoE Serving 能力。

口播里的下一步还包括：Model Runner v2、更多模型适配，以及当时很热的 DeepSeek V4 等，希望先在 preview 上把收益分析清楚，有收益就同步发布可复现的 recipe；GPU 上也欢迎大家参与 Connector 开发和减少侵入式修改、提高可回顾性的重构。CI / 兼容性和版本发布已经做了一部分：GPU 上刚有一个比较初步的 CI，**前一天刚加上**。仓库还是实验性质，升级不会特别频繁，大概 **一个月一次**；他们长期基于 v0.19 开发，当时正在集中往更新版本升级（口播「0016」，确切目标版本以仓库为准）。也欢迎 AMD 等其他硬件后端，他们会看护，但更希望社区来做。当时他们自己的重点，是异步这条线能不能找到工业场景落地。项目发布后已有社区同学表示想支持新的硬件后端（转写为「文网现成」，确切名字不确定）。有些事项没写在这页路上，但已经形成 RFC，感兴趣可以去仓库里看，比如削减模型侵入式修改的设计。还有小伙伴在做异步 NPU。社区有想法也可以直接往上提。`[0:32:00]`–`[0:35:20]`

![社区入口](../slides/13a_ppt_14.webp)

*官方 AFD 课件第 14 页（页码印的是 15）。项目首页、Developer Slack 频道 `C0B4C1D84GG`，以及微信交流群。二维码以仓库最新版为准。*

![社区进展（2026-08-12 口径）](../slides/13a_ppt_15.webp)

*官方 AFD 课件第 15 页（页码印的是 14）。只把已合并事项标为完成；Open PR / Issue 不等于正式支持或生产就绪。*

当时的进展口径（来源为 afd-plugin 上列到的 PR/Issue，访问日期 2026-08-12）：

- 模型：Qwen3 MoE GPU 的 PR #216 开放，已提交 30B / 235B GPU 验证证据；Qwen3.5 / 3.6 由 #179 与 PR #181 推进。DeepSeek V4 的 GPU PR #191 开放；NPU 拆成 CAMAsync #227 与 CAMP2p #228，仍待实现与硬件验收。
- 运行时：PR #186 已合并，GPU / NPU 已切到 **vLLM 0.26.0** 基线（#167、#168 已关闭）。NPU 仍要求锁定 vLLM-Ascend、镜像及 CANN / torch-npu 等完整软件栈，**不能从 GPU 结果推导**。
- CI：E2E 重构 PR #222 聚焦 baseline-graph、AFD eager、AFD graph、AFD graph + DBO 四个固定场景。PR 门禁用 GSM8K-7，周度跑完整 GSM8K。
- 工程 Skills：模型适配 Skill PR #205 已合并；GPU 升级 Skill #224 与 NPU 升级 Skill #202 进行中。

上半场结束前后进入问答，并引出 FastAFD。下面按口播整理。

**现在怎样解决负载不均？**  
先要分清是哪种不均。澄清后，对方问的是 **专家负载不均**。**AFD 并没有解决这个问题**，还得靠 EPLB 一类手段辅助；他们还没有做过 AFD 叠加 EPLB 的实验。江晨舟有过一个未验证的想法：权重分离后，FFN 每卡占用的 HBM 会小一些，而且 FFN 卡当前不参与 KV，剩下来的 HBM 是空的——是不是可以在 FFN 上部署更多冗余专家副本，让 EPLB 少做卡间权重搬移，从而把开销打下去。这只是设想，没有实际实验。`[0:35:20]`–`[0:37:43]`

汪志鹏问：以前在 vLLM 里部署，会先跑 profile 再做成配方；分开之后 profile 怎么跑？  
**Profile 没有变化**：还是 Attention 发起，FFN 接收 profile 发过来的激活或路由，没有任何区别。profile 能看到 Attention 卡上剩余空间变大。真正的差别是每卡空闲容量大很多，可以把 **90% 以上** 的（专家）权重卸到 FFN；而且 A 一般大于 F，常见 3:1、4:1 或更高。这样整套推理实例平均每卡空闲 HBM 是有收益的。`[0:37:43]`–`[0:38:38]`

**AFD 能在 RDMA 机器上做吗？**  
应该可以，但通信更需要掩盖，比起超节点或较好的互联，甚至 PCIe 都要更认真地做重叠。他们当时的流水没有做那么多掩盖，是因为跑在 **超节点** 上，开销非常小。如果中间没有超节点那样的互联，这件事并不好藏。汪志鹏提到另一家的工作（口播为「接约」，更像 **阶跃** 一类团队，确切名字不确定）：他们不是在超节点上做，step 更多走 CPU，就要做多流掩盖。用 CPU 的好处是不占 GPU 算力；但江晨舟上次问过，对方说 CPU 侧传输性能还是有抖动，他只是听说，也曾拜访过（口播「金月」，确切机构名不确定）。`[0:38:39]`–`[0:40:31]`

**AFD 如何解决 F 节点排队导致的 TPOT 劣化？**  
「F 节点排队」他没有完全听明白。就 TPOT 而言，当前 **会有一点劣化**，因为中间多了通信，又要让两侧配频。他们在当时配置下大致能把两边配得比较满、没有明显气泡，但每层传输开销累积下来，大约还有 **1%** 的劣化。另外一定是两个 batch，长的那一段乘 2 才是每层的窗口；原来大 batch 部署里一长一短，到了 AFD 里长的情况会被暴露出来，这时可能要往下调整配比，尽量把资源吃满，吞吐收益才会更明显。本质上是用略微的时延劣化，换更高的单卡吞吐和更好的性价比。后面 FastAFD 在 GPU 上也会碰到实验问题，可以再请他们补充。`[0:40:31]`–`[0:42:30]`

**AFD 可以叠加 PD 分离吗？**  
**显然可以，不用改任何东西，他们测过，没有影响。** 分享时也是把 prefill 和 decode 分开看的，因为两边本来就可以分。有同学补充 CPU 通路会不会抖得很大——确实会有些抖动。`[0:42:30]`–`[0:43:00]`

汪志鹏感谢晨舟老师，接着请宇轩讲 FastAFD。中间腾讯会议权限出了点问题，宇轩退出再加入。直播间有人说超节点一般玩不起，问国内超节点什么价格、多少卡。口播提到市面上比较多见的是 910C 一类、大约 **384** 卡的规模，价格他大概说是 **一个亿**，确实贵。他也听说有的公司做某种生成模型或长视频、又不太 cache 激活，想把一些「垃圾卡」用在异构部署里降成本，这是听来的，也可以看成一种应用方向。汪志鹏说宇轩这边用的是 NVL72，可能比华为的还更贵。`[0:43:00]`–`[0:45:10]`

有同学问后续会不会有录屏。会有：关注频道，**每周六上午 7 点**直播，结束后会把 PPT 和录像传到频道，录像也在「vLLM 小课堂」合集里。当时麦克风一度没声音，随后恢复。`[0:45:10]`–`[0:46:06]`

---

## 下半场 FastAFD：在 GB200 NVL72 上把解耦做成可测的每卡吞吐 `[0:36:30]` – `[1:28:08]`

### 共置 MoE 为什么会「饿死」 `[0:36:30]` – `[0:46:00]`

![FastAFD 标题](../slides/13b_ppt_01.webp)

*官方 FastAFD 课件第 1 页。副标题：Open-Source Large-Scale Attention-FFN Disaggregation on Blackwell NVL72。*

这一场的问题不是单个请求，而是 **prefill 完成之后、固定 resident batch 下的稳态 decode**：在 GB200 NVL72 上，怎样通过 AFD 提高大型 MoE 的稳态 decode 吞吐和 GPU 资源效率。所有主要结果都按 **tokens/s/GPU** 归一化，**FastAFD 额外使用的 FFN GPU 也计入分母**。后面会解释 **1.35–1.45×** 的每卡吞吐到底从哪来。

![合作者](../slides/13b_ppt_02.webp)

*官方 FastAFD 课件第 2 页。Yichao Fu、Yuxuan Zhang、Junda Chen 为 UC San Diego 博士生；Ruitian Wang 为 SJTU intern。标题页还列有 Hao Zhang。*

宇轩感谢邀请，说这一场主要补充说明 **GPU 上的 AFD 实现**，是在 **GB200 Blackwell NVL72** 机柜上做的。开头他把结果说成大约有 30%–40% 的增幅，后面会把收益来源和口径讲清楚；精确数字以课件的每卡吞吐 **1.35–1.45×** 为准。合作者是 Yichao Fu、Junda Chen（口播「一超富」「俊达城」），都来自 Hao 的实验室，还有上海交大的 Ruitian Wang。`[0:46:08]`–`[0:47:07]`

![Attention 与 MoE 不在同一根轴上扩展](../slides/13b_ppt_03.webp)

*官方 FastAFD 课件第 3 页（页码 02）。*

Decode Attention 的工作量大致跟 **活跃请求数 × 上下文长度** 相关，核心资源是 KV cache 容量和 HBM 带宽。上下文越长，每条请求占用的 KV 越多，同一张 GPU 上能同时 resident 的请求就越少。MoE FFN 则不同：decode 时每条请求当前只贡献一个 token，Expert GEMM 是否高效，主要取决于每个专家实际收到多少 routed tokens。token 太少就是一堆 tiny GEMM，Tensor Core 很难吃满。矛盾是：**Attention 要 KV 预算，MoE 要聚合出足够大的 Expert batch**——两条不同的 scaling axis。这里讨论的是放置和组批的错配，并不是说 Attention 与 FFN 的 Transformer 依赖消失了。

![共置用同一个 admitted batch 喂所有模块](../slides/13b_ppt_04.webp)

*官方 FastAFD 课件第 4 页（页码 03）。*

共置布局里，每个 worker 同时保存 KV cache 和 Expert 权重，所有 GPU 在同一阶段执行同一种 module。每一层仍然要走 routing → dispatch → Expert → combine，才能进下一层。串行依赖不是这一讲最重要的点；更重要的是：**Attention 因 KV 限制而接纳的 request batch，也就是这一步 MoE 能拿到的 token pool**。KV 容量和 Expert 组批被共置放置绑在了一起。

![长上下文把喂给 MoE 的 decode batch 压小](../slides/13b_ppt_05.webp)

*官方 FastAFD 课件第 5 页（页码 04）。*

这张实验把 context 从 2K 加到 128K，同时相应降低 decode batch，使每张 rank 上 resident 的 KV 总量大致不变。蓝线 Attention 仍然读取相近总量的 KV，主要受 HBM 带宽约束，MFU 变化不大。红线 MoE FFN 则不同：resident batch 从 **395 降到 6**，每一步能送给专家的当前 token 越来越少，**MoE MFU 从 2K 时的 28% 降到 128K 时的 0.5%**。长上下文伤害共置 MoE，不只是 Attention 自己变贵，而是它通过 KV 容量把 Expert batch 一起压小了。

![更大的 EP 先有帮助，然后收益递减](../slides/13b_ppt_06.webp)

*官方 FastAFD 课件第 6 页（页码 05）。不要讲成「EP 没用」。*

四块图要一起读：

- Panel a：EP 变大后，每张 GPU 持有的本地专家变少，这个实验里每个 local Expert batch 也更大，MoE GEMM latency 从 **202 μs** 明显降到大约 **38 μs**；但 **EP=64 之后再增大没有明显改善**。
- Panel b：每个专家收到的 token batch（横轴 M）越大，GEMM MFU 越高；小 M 时 GEMM 很难高效。
- Panel c / d：随着 EP 增加，dispatch 和 combine 的时延继续上升。

结论不是「大 EP 解决不了问题」，而是：在这个模型、batch、拓扑和通信 fabric 下，共置 EP scaling 已经出现 **diminishing returns**。EP 仍是有效旋钮；AFD 增加的是另一个可以和 EP 组合的放置与聚合维度。

口播把共置的绑定说得很直：Attention 和 MoE 不在同一根轴上，共置时 batch 绑在一起，Attention 因上下文变长把 batch 压小，FFN 利用率就掉下去；他们在固定 KV 预算、拉长上下文的 profile 里，看到 MoE 利用率从约 **28% 降到 0.5%**，和课件一致。不做 AFD 时，也可以靠把 EP 开大来提高 MoE 利用率，但有平台区——他们用 DeepSeek 的 MoE 矩阵乘工具从 EP2 扫到 EP128，收益递减，到某个平台后再往上开，帮助不大，而且 dispatch / combine 两层通信还在往上走。AFD 是相辅相成的另一条路：在保持较小 EP / IO 的同时，把 batch 打大，把计算量喂上去，MFU 和时延收益才可能再进一步。`[0:47:07]`–`[0:51:28]`

### AFD 改变了什么，以及它为什么不一定更快 `[0:46:00]` – `[0:55:47]`

![AFD 改的是放置，不是模型计算](../slides/13b_ppt_07.webp)

*官方 FastAFD 课件第 7 页（页码 06）。*

Attention workers 保存请求状态和 KV cache，执行 Attention、dense path、router 和采样。FFN workers 保存 Expert 权重，对来自多个 Attention worker 的 routed tokens 做 grouped Expert GEMM。每一层走 **M→N dispatch** 和 **N→M combine**。必须强调这条依赖仍然成立：对微批 i，**Expert(k,i) 完成之后要先 Combine(k,i)，Attention(k+1,i) 才能开始**。AFD 没有删除 FFN 依赖，只是改了放置和组批机会。

![共享 FFN 池跨 worker 聚合 token](../slides/13b_ppt_08.webp)

*官方 FastAFD 课件第 8 页（页码 07）。灰色虚线是测得的共置 1:1 曲线；彩色曲线是在这条 MoE 曲线上模拟不同 A:F 配比的聚合效果。*

固定一个 FFN 池，让更多 Attention workers 向它提供 token，每个本地专家拿到的 routed-token batch 会变大，MoE MFU 可以明显提高。单个 Attention worker 的 resident batch 很小（很长的 context）时，这种跨 worker 聚合尤其重要。但这一页只是 placement opportunity 的动机，**还不是端到端加速**——真正的系统结果必须扣除额外 FFN GPU、通信和 runtime 时延。

![越过边界的是 routed hidden states，不是请求状态](../slides/13b_ppt_09.webp)

*官方 FastAFD 课件第 9 页（页码 08）。*

Attention 侧完成当前层 Attention 和 routing 后，把当前 token 的 hidden states 与 routing metadata 发到 FFN server。FFN 汇总后执行对应专家，再把输出返回到来源 Attention ranks；Attention 侧做 top-k reduction，再进入下一层或下一步采样。Expert 权重从 Attention GPU 挪到 FFN GPU，但 **请求状态、KV cache 和采样都留在 Attention 侧**。

![重叠发生在微批之间，不是越过依赖](../slides/13b_ppt_10.webp)

*官方 FastAFD 课件第 10 页（页码 09）。理想参照：计算大致平衡，通信能放进周期，并用足够的微批隐藏两个方向。*

蓝色是 Attention 侧，绿色是 FFN/Expert，橙色箭头是 M2N / N2M。例如 Expert(k,i) 在 FFN 侧运行时，Attention 侧可以处理 Attention(k,i+1)——这是合法的跨微批重叠。但 Attention(k+1,i) 不能提前开始，同一微批的依赖链完全保留。理想模型把 pipeline period 写成 **T_f = max(T_a, T_e)**。要接近这个理想状态，需要 Attention 与 FFN 大致平衡、单向通信 T_c 能放进 period，并且微批数足够隐藏两个方向的通信。

![必须藏住的三类成本](../slides/13b_ppt_11.webp)

*官方 FastAFD 课件第 11 页（页码 10）。NVLink 让 AFD 在物理上可行；Blackwell 的 FP8 和 HBM 也让调好的共置 vLLM 很难被超过。*

AFD 不是天然更快。FastAFD 必须隐藏三类新增或被放大的成本：

1. 每个 MoE 层都有的 **M2N / N2M 通信**；
2. 很多很短的小 kernel 带来的 **launch 与同步**；
3. 每个 decode step 都要形成的 **cluster-wide 执行计划**。

### 在 GB200 上把边界留在 GPU 里 `[0:55:47]` – `[1:04:31]`

![GPU 侧的 M2N / N2M](../slides/13b_ppt_12.webp)

*官方 FastAFD 课件第 12 页（页码 11）。*

在单个 NVLink / NVSwitch domain 内，这是一个二分通信：M→N 时 Attention ranks 发布路由后的 **FP8 tokens 和 metadata**；N→M 时 FFN ranks 把 **BF16 Expert 输出** 返回到来源 Attention ranks。一些走 RDMA 的 AFD 设计会让 payload 留在 GPU 显存，但由 CPU 做网络 post/poll。FastAFD 针对 GB200 NVL72 的 NVLink 域，使用 **DeepEP 风格的 GPU kernel + CUDA events**，把这条边界的 post/poll 从 CPU 移开。好处是路径可被 **CUDA Graph** 捕获，并减少 CPU control gap；代价是通信 kernel 会占用 GPU SM，后面的融合必须把这些成本一起摊薄。这不是在评判所有先前 AFD 系统的优劣，只是说明 FastAFD 针对 NVLink 域选择的实现路径。

![MegaMoE 把搬运和专家计算融在一起](../slides/13b_ppt_13.webp)

*官方 FastAFD 课件第 13 页（页码 12）。流水是 M2N receive → grouped Expert GEMMs + SwiGLU → N2M return。*

如果把 pack、dispatch、GEMM、activation、combine、scatter 都拆成独立 stage，就会冒出很多中间 buffer、launch 和同步点，overlap 粒度也很粗。FastAFD 用两个按角色特化的 kernel：

- **Attention-side kernel**：量化 hidden states、发布 routing metadata、等待 write-back，并对返回的 top-k 输出做 reduction。
- **FFN-side persistent kernel**：从所有 Attention ranks 拉 token，执行 grouped Expert GEMM 和融合的 SwiGLU，再把 BF16 输出写回。这个常驻 kernel 可以服务一个 decode step 里的所有层和微批车道。

重点不是「融合让每个算子神奇地更快」，而是减少边界上暴露出来的 buffer、launch、event 和 stage latency，使 **T_e 更容易藏在 Attention period 下**。

![一步提前的调度](../slides/13b_ppt_14.webp)

*官方 FastAFD 课件第 14 页（页码 13）。ZMQ 只承载 step 级命令和返回的采样结果；routing 与 M2N/N2M 仍留在 worker GPU 上。*

当 Attention 和 MLP workers 正在执行 step t 的计划 P(t) 时，coordinator 同时处理上一个采样结果，并准备下一步的 P(t+1)。当前 GPU step 结束后，下一份计划已经就绪，workers 可以直接 launch，而不必先停下来等一次完整的集群调度往返。这就是 **one-step-ahead scheduling**。

![Graph replay 把稳态 decode 路径收紧](../slides/13b_ppt_15.webp)

*官方 FastAFD 课件第 15 页（页码 14）。Nsight trace 只做定性阅读，不要从像素宽度推导新的时延数字。*

GPU 工作呈现为重复、紧密排列的 replay periods；下面的 CPU 线程主要在等 CUDA events，而不是由 CPU 驱动每一次传输或 launch。它要证明的是 scheduling density：稳态 decode 路径没有在每一步之间露出一个明显的 control-plane 空隙。模型依赖并没有被改变；关闭 overlap 后的数值影响在后面的 ablation 里给出。

### 实验口径、1.35–1.45×，以及收益预测公式 `[1:04:31]` – `[1:17:53]`

![实验方法](../slides/13b_ppt_16.webp)

*官方 FastAFD 课件第 16 页（页码 15）。*

| 项目 | 设定 |
| --- | --- |
| 模型 | **Qwen3-235B-A22B-FP8**、**MiniMax-M2.5** |
| 负载 | 8K / 16K 真实文本 prompt；固定 resident batch；**mb=2** |
| Baseline | 一个 4-GPU 节点上的 vLLM，**dp=4、ep=4**，DeepEP + DeepGEMM |
| FastAFD | M 个 Attention 节点 + 一个 4-GPU FFN 节点，全部在同一个 GB200 NVL72 域内 |
| 指标 | 每步生成的 tokens ÷ step latency ÷ **这次 run 用到的全部 GPU** |
| 窗口 | prefill 之后的稳态 decode，固定 batch，没有在线到达 |

FFN-only GPU 也在分母里，FastAFD **不会因为多出来的 GPU 被免费加分**。这项实验衡量的是总体资源效率，不是 aggregate throughput 的简单放大。

![主结果：每卡 1.35–1.45×](../slides/13b_ppt_17.webp)

*官方 FastAFD 课件第 17 页（页码 16）。每个橙色柱上方标了对应的 node 数和 A:F 配比。*

在每个 workload 的最佳实测配比上：

| 模型与长度 | 每卡加速 |
| --- | ---: |
| MiniMax-M2.5 · 8K（最佳约 18 nodes、17:1） | **1.45×** |
| MiniMax-M2.5 · 16K | **1.35×** |
| Qwen3-235B · 8K（最佳约 8 nodes、7:1） | **1.41×** |
| Qwen3-235B · 16K | **1.44×** |

纵轴是 decode throughput per GPU，额外 FFN GPU 已经计入。

![加速比的三个因子](../slides/13b_ppt_18.webp)

*官方 FastAFD 课件第 18 页（页码 17）。*

公式是：

**speedup = (B_AFD / B_vLLM) × (T_vLLM / T_AFD) × (M / (M + N))**

三个因子分别是：

1. **resident-batch expansion**（内存）：Expert 权重从 Attention GPU 搬走后，更多显存可以给 KV cache 和请求状态，同一 context 下能 resident 更多请求。四个 workload 都是 **1.5× more resident requests**（这是请求数，不是物理 KV 容量本身增大了 1.5 倍）。
2. **whole-step latency ratio**（runtime）：AFD 增加通信和同步，但 FastAFD 尽量让 FFN 与通信藏在 Attention period 下，避免 T_AFD 被明显拉长。**只有这个因子能被 runtime 机制直接推动。**
3. **dedicated FFN-node tax**（拓扑）：只有 M 个 Attention 节点承载请求，但总 GPU 数还包括 N 个 FFN 节点，必须为额外资源付费。

![FFN 被藏住时，可以用共置 vLLM 预测 period](../slides/13b_ppt_19.webp)

*官方 FastAFD 课件第 19 页（页码 18）。*

共置 vLLM 的一个 decode step 可以拆成 T_FMHA、T_dense 和 T_moe。这里的 T_moe 是共置 MoE 贡献，不包含 AFD 的远程 M2N/N2M 边界。AFD 把专家权重搬走后，Attention GPU 上 resident batch 增加 1.5×。FMHA 是 HBM-bound，Attention 侧的 FMHA 部分大致按 KV bytes 变成 1.5 倍；dense 小 kernel 会对每个微批重复，实验里 mb=2，所以预测器里是 `2 × T_dense`。下方绿色 MoE stage 仍然存在，只是当每层、每个微批的 T_e 不大于 T_a 时，它不会延长暴露的关键路径。于是：

**T_AFD ≈ 1.5 × T_FMHA + 2 × T_dense**（前提是 T_e ≤ T_a）

![预测与实测相差不超过 2.2%](../slides/13b_ppt_20.webp)

*官方 FastAFD 课件第 20 页（页码 19）。Identity 本身没有近似，残差来自对整个 T_AFD 的预测。*

| Workload | Measured | Predicted | Residual |
| --- | ---: | ---: | ---: |
| MiniMax-M2.5 · 8K | 1.45× | 1.45× | +0.0% |
| MiniMax-M2.5 · 16K | 1.35× | 1.38× | **+2.2%** |
| Qwen3-235B · 8K | 1.41× | 1.41× | +0.0% |
| Qwen3-235B · 16K | 1.44× | 1.44× | +0.0% |

Resident-batch 比是测得的，M/(M+N) 由拓扑精确决定，所以残差主要来自对 T_AFD 的预测。在 FFN 仍然 hidden 的工作点上，共置 vLLM 的分解可以很好地解释 FastAFD 的 step period。

![最佳 A:F 由模型平衡决定](../slides/13b_ppt_21.webp)

*官方 FastAFD 课件第 21 页（页码 20）。上排是每卡吞吐，下排是对应的 decode-step 时延。*

**不存在一个适用于所有模型的固定配比。** MiniMax 每个 token 大约激活 **10B** 参数，在测得的配比范围内 FFN 路径仍能被隐藏，step latency 基本不变，每卡吞吐一直提升到 **17:1**。Qwen 每个 token 大约激活 **22B** 参数，FFN 更重；随着 Attention fan-in 增加，T_e 最终超过 T_a，FFN 变成暴露的关键路径，step latency 上升，吞吐也在最佳点之后下降。实际规则是：**选择仍满足 T_e ≤ T_a 的最大 M**。

![每个 runtime 机制保护哪一项](../slides/13b_ppt_22.webp)

*官方 FastAFD 课件第 22 页（页码 21）。*

这三件事不是三个独立卖点，它们分别防止 FFN、boundary 和 control plane 变成暴露成本：

- **MegaMoE**（panel a）：八 node 配置下把 Qwen 的 step latency 降低 **44%**，把 MiniMax 降低 **42%**，主要保护 T_e，让它更容易留在 hidden regime。
- **微批数**（panel b）：在这些 GB200 实验里，mb=1 不能充分隐藏边界；**mb=2 是测得的最小有用点，也是最佳点**。加到 3 或 4 没有额外 hiding，反而重复更多小 kernel，并造成 Expert batch 碎片化。
- **跨 step 调度**（panel c）：关闭 overlap 后，step latency 增加 **9.8 ms**，说明一步提前的 coordinator 消除的是 decode steps 之间的 control-plane 空隙。

### 总结与开源 `[1:17:53]` – `[1:28:08]`

课件第 23 页（Takeaways，官方图片导出未单独给出这一页，内容以 PPTX 文本为准）把全场收成三句：

1. 长上下文把 KV 容量和越来越小的 Expert batch 绑在一起。
2. AFD 可以独立扩展 Attention 和 FFN，但增加了一条每层都必须经过、必须被藏住的通信边界。
3. 测得的 **1.35–1.45×** 每卡吞吐，主要来自同一 context 下 **1.5× 的 resident requests**；runtime 的任务是保护 T_AFD，并且全部 GPU 都计入分母。

操作规则仍是：**在 T_e ≤ T_a 的前提下取最大的 M**。实现已开源。

![致谢与仓库](../slides/13b_ppt_23.webp)

*官方 FastAFD 导出第 23 张，对应 PPTX 第 24 页。仓库 https://github.com/hao-ai-lab/FastAFD ，博客 https://haoailab.com/blogs/fastafd/ ，Twitter @haoailab。*

口播把实现里的几个坑也讲清楚了。即使有 NVLink，跨节点通信仍然贵：从 routing 到 expert，再 combine 回下一层。他们借鉴了 DeepSeek 的 **MegaMoE**（口播「deep take…OE」），用 interleave 把通信和计算藏起来，把 FFN server 的时间压短，这样整体时间就可以接近纯 Attention 时间，不必再担心通信把更多时间暴露出来。他记得机柜内也走 NVLink，双向带宽大约 **1800 GB/s**（以现场为准）。第二个问题是 microbatch 调度会在每个 decode step 里留下很多很小的间隙；他们的做法是 **一边在 GPU 上做当前 decode，一边准备 / 调度下一步**，把 step 之间的缝补上。两件事合在一起，Nsight 上看气泡就很少；两个 stream 分别对应两个 microbatch，重叠得比较好。如果没有这些优化，中间的缝会非常大。`[0:53:23]`–`[1:02:15]`

实验口径口播与课件一致：模型是 **Qwen3-235B** 和 **MiniMax-M2**（两百多 B 的 MoE），定长 8K / 16K，调节配比。vLLM 基线统一 **DP4 + EP4**，AFD 的 FFN 侧也是 EP4，最后看每 GPU 吞吐。他们 **没有做 prefill 优化，只测了 decode**。整体相对基线大约 **1.3 到 1.4 倍**，来自更大的 batch / 驻留请求；TPOT 几乎没有变化，就是 Attention 的时间。NVL72 大约能看成 18 路，最大配比可以到 **17:1**；MiniMax 在这种状态下收益很大，口播举了约 **45%**。`[1:02:16]`–`[1:03:45]`

讲公式和配比的过程中，问答几乎一直穿插，下面按问题整理。

**一般怎么算 MFU？单个请求怎么算？**  
先 profile 出时间，再用理论上该做的计算量去除以这段时间，并除掉显卡峰值算力。单个请求也能这样算，和多请求没有本质差别：看一个实验单位里做了多少计算，再除以 GPU 理论上的最大能力。`[0:56:25]`–`[0:57:55]`

**单请求下的 TPOT 会有收益吗？**  
宇轩说，坦白讲 **不可能有收益**。为了把流水线填满，中间会有一段位移；单请求时 FFN 那边天然利用不上去。大家通常是希望尽量抬吞吐，略微牺牲一点 TPOT。AFD 的主要目标是提升每 GPU 吞吐。`[0:57:55]`–`[0:58:54]`

**在 GPU 上能不能把 FFN 放到 CPU，或在单机上做 AFD？**  
有人理解成把 MoE 权重放到 CPU 去算——他们见过有人这么玩，但感觉会很慢。若两个进程（Attention 和 FFN）中间还要绕 CPU，相当于 GPU → CPU → GPU，会比 GPU 直传慢很多，对带宽要求也更高。他们把通信时间包在 expert 一侧；通信太长，Attention 就藏不住。单机的话直接走 NVLink 即可。更像是在问：八张卡里一张布 F、七张布 A，或一张卡上拆 SM，这样有没有收益。MoE 权重占了模型绝大部分，真只用一张 GPU 放 FFN，有可能放不下；还得找到合适的 EP，EP 一开大就不是单卡能做的。FFN 侧只要装得下、并且 EP 是比较好的值，就可以；单卡确实可能受影响。有人又问能不能不用两个进程、在单机上做异构。宇轩想过把 SM 直接切开，但不好写，资源管理也不容易（口播提到类似 green context / 管理不便），可能还是得走 MPI、两个 process 更好处理。这个点子值得试，只是没有想象中好写；单机还会碰到显存限制，很难像多机那样把比例配准。`[1:03:46]`–`[1:07:14]`，并在 `[1:10:15]`–`[1:11:44]`、`[1:26:00]`–`[1:27:28]` 续答。

**目前 AFD 的调度是怎么做的？**  
主要是在算当前 step 的同时，准备下一步的数据和传输。最大的调度其实是 M:N / N:M 的通信。MoE 本来就有两段通信；AF 分离后两侧比例不同，通信有点异构，调度和内存管理都会受影响。`[1:07:13]`–`[1:08:13]`

**一个新请求到 F 点后，最多等一个层的时间，还是等一个 step 的时间？**  
不太适合用单个请求来想，更应看成一批新的 decode（例如 batch 64）进来。理想稳态下中间就是 Attention 时间；但最开始和最末尾会有一小段 overlap 不上：需要等一个 Attention、一段 MoE，外加两次通信，而且这主要出现在第一层，后面就进入稳态的 Attention 重叠时间。`[1:08:16]`–`[1:09:16]`

**「下一个 decode step 的调度」指的是什么？**  
通常 token 会回到 CPU 再调度，然后才做下一步。昇腾或他们这边比较聪明的做法，是在 GPU 上为下一个位置预留槽位，token 不必再回 CPU，可以直接 GPU 传 GPU，接着做下一步。他也对照看过昇腾上的做法。`[1:09:16]`–`[1:10:14]`

公式本身，口播和课件一致，可以在 vLLM 里先估出 AFD 的收益，大致看三件事：权重大多放到少数 FFN worker 上，Attention 侧更能打满 KV，驻留请求大约能到 **1.5 倍**，这是很大一块收益来源；时延上，若 overlap 做好了，就几乎是纯 Attention 时间，和共置差距不大，甚至还要快一点点；需要担心的是总资源配比——FFN worker 不做 Attention，相当于把这些卡的 Attention 能力「浪费」了，算吞吐时必须把它们算进分母，只有把比例调得比较大，这笔浪费才可以忽略。有了 vLLM 测到的时延、能打多大的 batch、以及可取的最高配比，就能大致推出相对共置的加速。关于 TPOT，他们有一个有趣观察：按两个 microbatch 去想，并不完全是两倍。Attention 在 AFD 下 batch 会很大，时间更跟 HBM / batch 大小相关；Attention worker 上残留的一点点 MoE 计算很小，才更跟 microbatch 数相关，那一部分确实接近两倍。用这套关系可以从 vLLM 的 decode latency 预测 AFD 的 latency，再推出加速比。预估和实测差距不大，大约 **2.2%**，公式相当准；但若换到另一种状态（例如不只是稳态 decode），公式可能会改很多。`[1:11:17]`–`[1:15:36]`

配比 profile 是 **模型相关** 的。MiniMax 的收益大致能停在约 **1.35–1.45×**；Qwen3 继续加 Attention worker 时，收益反而变小——overlap 藏不住了，从偏访存收益变成 compute-bound，再加 Attention 比例，开销也会上去，收益递减。他们仍然觉得 AFD 能 work，是因为像昇腾 NPU、谷歌把 TPU 能力加大之类的硬件，FFN 可能变得更快，对应配比就能调得更高，收益也会更高。微批数也有甜点：开得更大，通信更好藏，但按公式，Attention 侧的重叠开销也可能变成 3 倍、4 倍，变成负贡献。跨 step 调度若关掉，step latency 会增加 **9.8 ms**，这是他们不想要的。`[1:15:36]`–`[1:17:34]`

总结：FastAFD 主要针对长上下文，把 batch 打大，提高 MoE / FFN 利用率；再靠优化让 FFN 被 Attention 藏住，吞吐来到大约 **1.3–1.4 倍**。他们还在思考混合注意力等情况下会有什么不同，仍在研究。`[1:17:37]`–`[1:18:36]`

汪志鹏请宇轩介绍实验室二维码，并问想去实习或读 PhD 该怎么准备。宇轩说，先要证明自己是一个比较好的研究者：进来之前就有独立思考，能解决一个在自己阶段相对困难的问题。实验室欢迎实习，也能接触到这些顶尖的卡和资源；想读 PhD，最好提前加入做相关工作，老师从中看到观点，才会愿意招。他们很看重开源，也欢迎给项目提贡献。`[1:18:36]`–`[1:20:05]`

**AFD 让 KV 在总 HBM 中的占比大概提高了多少？**  
大约 **1.5 倍**：相当于把（专家）权重挪走，位置让出来。他最近还觉得收益可能远超这一次，因为 batch 能打得更满；也和上半场老师讨论过，下一步或许还能更大。`[1:20:05]`–`[1:20:35]`

**KDA / Kimi 一类模型打算如何支持？**（转写为「K 站」）  
坦白说，他已经写了一版 **Qwen3.5**，结构上是混合了几层，感觉和 Kimi K3 有点类似；初步 profile 结果还挺好。他们仍在支持更多模型，看不同 workload 下的表现，还在研究。`[1:20:35]`–`[1:21:32]`

有同学请他把公式原理再讲一遍。他回到图上：共置时 vLLM 的时间是 Attention、routing、projection，再到 MoE；AFD 里变成两部分，上面只有 Attention + routing + projection，下面只是 MoE 时间。两个 microbatch 时，MoE 侧相当于跑两次，时间接近两倍；Attention 侧虽然也跑两次，更关键的是 batch 大约大了 1.5 倍，所以 Attention 时间大约是 vLLM 的 1.5 倍。第三个因素是卡数：M、N 分别进入 Attention 和 FFN，算加速时全要算进分母。调度上难免会牺牲一点。`[1:21:32]`–`[1:23:30]`

**有没有试过用某种 MoE 均衡方案来解决 FFN 时间？**（转写为「问一P / 问一批」）  
宇轩说听过两次，最近没时间继续了解，只听说通信挺快。汪志鹏表示今天第一次听到这个名字，回去学习；他觉得好像是 **Kimi** 的一项新工作，确实想试试对接，也欢迎合作。想实习甚至读 PhD，一定要多做开源，多了解这些项目的动态，尽量多合作。`[1:23:30]`–`[1:25:00]`

**AFD 这个想法是怎么来的？**  
并不算全新。宇轩说最开始来自字节的一篇文章（口播为 **fer**），先提出了把 Attention 和 FFN 分开，因为两边需求本就不是同一根轴；但他们 **没有开源**，具体效果怎么样他也不知道。汪志鹏觉得现在这套已经做得很好，时延表现应该也不会差太远。`[1:25:00]`–`[1:26:00]`

直播间没有更多问题。汪志鹏请大家给频道点关注，之后会把直播和资料放到 B 站，看录播时记得一键三连。感谢两位老师，下周同一时间还有新的技术分享。`[1:27:29]`–`[1:28:08]`

---

## 本期工程经验

- 共置 MoE 在长上下文下变慢，往往不是「Attention 算不动」，而是 **KV 容量把 resident batch 压小，Expert GEMM 跟着饥饿**。拆开 Attention 和 FFN，首先是为了让这两条不同的扩展轴可以独立配置。
- **配比是一阶旋钮，而且没有万能值。** AFD Plugin 在 64A16F 上比共置 EP64 快 9%–11%，换成 48A16F 反而更慢；FastAFD 里 MiniMax 可以走到 17:1，Qwen 的最佳点大约在 7:1。规则是把 Attention fan-in 加大到 **T_e 仍不超过 T_a**。
- 解耦不是免费午餐：每层都多了一条必须藏住的通信边界，还有小 kernel 的 launch/同步，以及每个 step 的集群计划。AFD Plugin 用 DBO 双微批和异步 Prefill 算子去藏；FastAFD 用 GPU 侧 DeepEP 风格通信、MegaMoE、CUDA Graph 和一步提前调度去藏。**藏不住，capacity 带来的 1.5× resident 会被时延吃掉。**
- 报加速比时要把额外的 FFN 资源算进分母。FastAFD 的指标是 tokens/s/GPU，FFN-only GPU 全部计入，否则只是用更多卡换更高的 aggregate 吞吐。
- 做插件时尽量 **不改 vLLM / vLLM-Ascend 的 source tree**，用 general_plugins、role worker 和 additional_config 接入；GPU 和 NPU 的软件栈不要互相推导。同步 Decode 和异步 Prefill 的收益口径也不同，前者看 tokens/s/die，后者看 TTFT 与 SLO goodput。
- 两侧启动时，通信用的 host / port 和 rank 数必须一致，角色写在 `additional-config` 的 `afd.role` 里。实验数字如果开了 forced expert balancing，只能做受控对比，不能直接当成生产精度或生产 serving 结果。
- **AFD 不解决专家负载不均**，还得叠加 EPLB；他们当时还没有做完这类实验。和 PD 分离则可以叠加，而且不用改代码，上半场已经测过。
- 超节点上通信开销小，可以少做掩盖；换成 RDMA / PCIe 就要更认真地重叠，否则 T_e 会被通信拉长、Attention 藏不住。单请求几乎不要指望 TPOT 变好；AFD 的主目标是每卡吞吐。关掉跨 step 调度，FastAFD 上会多出约 **9.8 ms**。
- 想给 AFD Plugin 做贡献：模型适配并测收益、优化或新增通信 backend、削减侵入式模型改动、补 Model Runner v2，都是明确入口；仓库里已有 RFC。

## 本期重点回顾

1. AFD Plugin 把 Attention–FFN 解耦做成 vLLM 外部插件（CUDA / Ascend，P2P NCCL、CAMP2P、CAM Async），FFN 侧无 Scheduler，由 Connector 交换激活。
2. 同步 Decode 上，DeepSeek-V3.2 W8A8 / 910C、v0.19.1rc1 口径下，64A16F 相对 EP64 提升约 9%–11%；异步 Prefill 上，相对 DP4PCP8，中负载 P50 TTFT 降低 60%–70%，2s SLO 有效吞吐约 2.2×。
3. FastAFD 面向 GB200 NVL72 上的稳态 decode，用 GPU 侧通信、MegaMoE 和一步提前调度，把边界成本藏进 Attention period。
4. 在 Qwen3-235B-A22B-FP8 与 MiniMax-M2.5、8K/16K、mb=2 的设定下，计入全部 GPU 后的每卡吞吐是 **1.35–1.45×**；主要来源是 **1.5× resident requests**。预测公式在 T_e ≤ T_a 时与实测相差不超过 2.2%。
5. 操作规则：选择仍满足 **T_e ≤ T_a** 的最大 Attention fan-in M。代码与博客见 hao-ai-lab/FastAFD。
6. AFD 可以叠加 PD 分离，但不解决专家不均。单请求没有 TPOT 收益。想法最早来自字节一篇未开源的工作（口播为 fer）；现场问答已按口播写入正文。
