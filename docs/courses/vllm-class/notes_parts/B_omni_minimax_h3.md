# 附篇 B：vLLM-Omni day-0 MiniMax H3 支持

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM-Omni day-0 MiniMax H3支持：探索最强视频生成模型推理的极限** |
| 课件标题 | MODEL & SERVING VISUAL BRIEF：MiniMax-H3 × vLLM-Omni。页脚日期 2026-08-07 / AUG 2026。 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **34 分 22 秒**（2062 秒） |
| 上传日期 | **2026 年 8 月 8 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1xmuT6dE1M |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/18FfuwaP_OB-JRoTzlY6n-svYGnW2lBAT)。英文 24 页，已复制为 `slides/B_ppt_01.jpg`–`24.jpg`。 |
| 主讲 | **莫梓峰**（口播称「子峰」；视频简介写作 @Infract，同时期嘉宾常用 **Inferact**，现场没有把公司名写在板书上） |
| 主持 | **汪志鹏** |

## 字幕与课堂情况

- 本笔记对照 **官方 24 页英文课件** 与 **SenseVoice 转写**（`raw/transcripts/B_BV1xmuT6dE1M.json` / `.srt` / `.txt`，816 段，约 2026-12-02 21:36 CST 落盘，RTF 0.038）整理。章节时间按视频目录划分，并补入口播里的目标、PR 状态、DLO 解释和现场问答。
- 转写把 DiT / VAE / encoder / Ulysses / DLO / TeaCache 等听得很碎，正文按课件和仓库编号纠正。页上的实测数字都注明来自 recipe / 特定 workload，不外推成通用峰值。仍听不清的专名会标明，不编造。
- 主持介绍：莫梓峰也是「第一期」的嘉宾（口播；是正篇第 1 期还是更早场次，请对照系列目录，这里不写成定论），并称他是这次 MiniMax H3 支持的主要贡献者。莫梓峰自己说，day-0 时他这边主要是先把模型跑通，不少优化也来自社区，他只是先拉了个草稿。
- 时间戳为 `[时:分:秒]`。

## 这一讲先要认识的术语

- **T2VA / FL2VA / Ref2VA**：文本生成音视频；带首 / 末帧条件；带混合图像、视频、音频参考。前两者共用一个 DiT 分区，Ref2VA 用第二份 DiT。
- **combined**：一份服务加载共享的 Text Encoder + 双 VAE，再加上两个任务 DiT，按请求的 `extra_params.task` 路由。口播强调：**这条路由（PR #5720）并不在最初的 day-0 里**，day-0 当时只能加载本地下载好的单一任务权重。
- **DLO**：Distributed Layerwise Offload，配合 TP 把部分层放到 Host，卡上只留驻留块。现场把「以前仓里较粗的 CPU offload / 单卡按层卸载」和「多卡共享一份 Host 权重的分布式卸载」区分开。
- **Packed sequence**：把文本、视频、音频行打进同一条序列，用 token tags、mask、`cu_seqlens` 保持模态身份。

![标题](../slides/B_ppt_01.webp)

*官方课件第 1 页。*

---

## 第 1 章 模型与任务怎么分成三条路 `[0:00:00]` – `[0:08:00]`

约 `[0:00:30]`，莫梓峰先定调：当时时间紧，**day-0 的主要目标是让它能跑通，而不是先追求快**。过去不到一周他们又做了很多优化，性能已经比 day-0 有显著提升，后面也会讲到这些。

![Executive Summary](../slides/B_ppt_02.webp)

*官方课件第 2 页。*

三句话：一个 DiT **联合生成视频和原生立体声**；三类任务里 T2VA 与 FL2VA 共享一个分区，Ref2VA 使用第二份 DiT；从 recipe 到运行时的选项包括 Video API、CPU offload、DLO、Ulysses 和 tiled VAE。

口播把架构对比说得更直白。熟悉音视频生成的同学，一般会觉得这类模型是 **两个 DiT**：一个负责视频，一个负责音频。H3 的特点是：**下面这块 DiT 并不按音频 / 视频拆开，音和画共享同一个 DiT**。文本、视频、音频是拼接打包后一起送进 DiT，再分别进到两个 VAE，得到完整视频轨道和音频轨道。以前的 TTS 一类做法，往往会在这里做成两个 DiT。

另一点也和「常见的两套权重 = 两个模态」不同：H3 的 **两套权重对应的是两个不同任务**。一套用于文本生成音视频，以及首末帧 / 中间补帧这类 FL 任务；另一套换成 Ref2VA 的 DiT，输入参考视频或音频再往后补，有点像图像生成里的参考图续写。巧的是，**两套权重的 DiT 虽然不同，encoder 和 VAE 完全一致**。于是就有了后面「一份服务、按请求路由到不同 DiT」的想法。

![Recipe 能力](../slides/B_ppt_03.webp)

*官方课件第 3 页。来源：vLLM Recipes · MiniMax-H3，Aug 2026。*

联合音视频时长 **4–15 秒**，固定 **24 FPS**，立体声。上下文可以混合文本、图像、视频和音频。能力覆盖角色、运动、声音和节奏的创建与编辑。Video API 支持同步返回 MP4，或异步 job polling。

![H3-Base 全图](../slides/B_ppt_04.webp)

*官方课件第 4 页。端到端图：条件编码 → packed sequence → Omni Transformer → 双 VAE 解码。*

![技术架构](../slides/B_ppt_05.webp)

*官方课件第 5 页。每一种模态都被压进同一条联合生成路径：条件编码器 → packed sequence → 共享 DiT → 同步音视频。*

![任务模式选择的是 checkpoint 足迹，不是另一套 API](../slides/B_ppt_06.webp)

*官方课件第 6 页。Text Encoder 与 Video / Audio VAE 始终是共享壳。*

| 启动参数 | 模型分区 | 请求路由 |
| --- | --- | --- |
| `--task-type fl2va` | 共享 enc/VAE + FL2VA DiT | t2va · fl2va |
| `--task-type ref2va` | 共享 enc/VAE + Ref2VA DiT | ref2va |
| `--task-type combined` | 共享 enc/VAE + **两个 DiT** | 按请求级任务路由 |

combined 只是多加一份 DiT，Text Encoder 和双 VAE 仍然是单实例。

约 `[0:04:00]`，莫梓峰说这个路由就是 **PR #5720** 里的实现：请求如果是 T2VA / FL2VA，就进对应 DiT；Ref2VA 则路由到另一份。共享的 encoder 和 VAE 放在同一个进程里，只需一份。他特别说明： **#5720 不算在最初的 day-0 里**，day-0 那时只能加载本地下载好的单一任务权重，路由是后面才做的。直播时这条已经合入。

他也提到，做视频生成的同学里，不少人像他自己一样「卡比较垃圾、显存有限」，可能 **只想跑其中一种任务**。这时在启动参数里指定 `--task-type`，就只加载需要的那一份 DiT；也可以单独启动 fl2va 或 ref2va。默认若走 combined，则是两个 DiT 一起加载。

汪志鹏问启动脚本看起来很复杂，有没有方便直接参考的。莫梓峰的回答是：到 **vLLM Recipes** 里搜 H3 就能看到。直播间若有人想部署，先去 recipe 里找这份模型；他们也会继续补完成度——这个模型功能点太多，还要兼顾其他硬件支持，需要更多人补充。

约 `[0:07:26]` 还有一段很重要的产品判断：这个模型比较特殊，**encoder 和 DiT 两份权重都非常大**，天然适合做 **分阶段 / 分离部署**。这也是他们没有像有的友商那样，把图像生成模型放进某个插件仓，而是放进 **vLLM-Omni** 的原因——他们观察到生图 / 生视频模型里这部分已经变得很重，后面的方向肯定是分 stage。分离部署的好处首先是：不同 stage 的模块对 **量化精度的敏感性不同**；其次，计算任务也完全不同，部署策略会差得很远，所以必须能拆开。

口播还提到量化、算子融合已有同事在做，仓库里也很快会上这个模型的几个量化版本。其他硬件方面，**昇腾和摩尔线程当时已经能跑通**；昇腾那边当时仍是 **INT8 量化**。细节以当时仓库和 recipe 为准。

---

## 第 2 章 服务契约和推理热路径 `[0:08:00]` – `[0:16:00]`

![Serving contract](../slides/B_ppt_07.webp)

*官方课件第 7 页。一个 Video API 承载全部 H3 任务，返回混流 MP4：H.264 视频 + 同步立体声 AAC。请求是 multipart prompt + references + `extra_params.task`；执行可以同步返回，或经 `/v1/videos` 异步轮询。*

![代码架构](../slides/B_ppt_08.webp)

*官方课件第 8 页。vLLM-Omni 把 H3 做成可路由的分阶段管线：Registry → route → stage → pack/diffuse → decode。*

![Combined 全流程](../slides/B_ppt_09.webp)

*官方课件第 9 页。共享编码 → 共享 pack/route → 选中的 DiT → 共享双 VAE 解码。*

![Packed sequence](../slides/B_ppt_10.webp)

*官方课件第 10 页。来源：`packed_sequence.py` 与 transformer。用 token tags、masks、`cu_seqlens` 以及 SP 的 prepare/gather，让文本、视频、音频行在 DiT 里仍保持模态身份。口播也提到 packed / DiT pack 相关改动当时已经跑过，还有同学在继续做打包相关工作。*

![Denoise runtime](../slides/B_ppt_11.webp)

*官方课件第 11 页。来源：`denoise_loop.py` 与 scheduler。每一步同时更新视频和音频目标；走 CFG-distilled 的 **positive-only** 路径，双 sigma 时间表，Euler **η = 0**。一次 DiT 前向更新两种模态。*

![为什么服务很难](../slides/B_ppt_12.webp)

*官方课件第 12 页。来源：MiniMax-H3 README；vLLM-Omni PR #5779。*

三个压力点叠在一起：权重约 **118 GB**，有效 DiT token **58,758**，再乘 **50** 层反复去噪。热路径是 Encoder+VAE → packed seq → Shared DiT ×50 → 双 VAE 解码。结果是显存峰值和高时延，需要同时优化驻留、kernel 和跨步复用。

---

## 第 3 章 优化杠杆与部署配方

约 `[0:09:59]`，汪志鹏请莫梓峰按 **issue #5700** 把正在做的优化过一遍（口播有时听成「775700」，课件和仓库编号是 **#5700**）。

![优化路线](../slides/B_ppt_13.webp)

*官方课件第 13 页。来源：H3 recipe + issue #5700。顺序是：先能跑 → 管理驻留 → kernel / 并行 → cache / scheduler。这和开场「day-0 先跑通，一周内再追性能」是对上的。*

![优化栈](../slides/B_ppt_14.webp)

*官方课件第 14 页。驻留：CPU offload、TP2 + DLO、encoder TP。并行：Ulysses、tiled VAE patch parallel。Kernel：TRTLLM / FA4 / AITER，以及 regional compile。*

### 连续批处理：PR #5810（约 `[0:10:59]`）

莫梓峰当时主要在做 **#5810**（以及旁边相关的两条）。核心是：去噪过程中，**不同 request 可以组成一个 batch**，推理方式开始有点像自回归模型——不必等一个请求全部跑完再接下一个，而是请求之间做重叠式推理。

他给的前提很明确：这种方式在 **计算资源非常强** 时更可能有收益，例如云上的工业级计算卡，而不是民用显卡。他自己当时是在 **H100** 上测的（口播作「H10」），**暂时还没观察到收益**；后面用 **B300** 测时，预期会有收益。一个前提是尽可能把 **Ulysses / USP 开大**，减少激活占用和每张卡上的计算量，才比较不容易一直停在计算瓶颈里，导致这个特性看不出好处。

### 显存驻留、DLO 和单卡退化

![显存驻留](../slides/B_ppt_15.webp)

*官方课件第 15 页。把「模型有多大」和「当前阶段驻留多少」分开。*

三条互补机制：单卡用 model CPU offload；两卡走 TP2 + 流式 DLO；多卡再给 text-encoder TP。DiT 可驻留，加载时可选 FP8。基线是每张 GPU 都放满权重；优化后按卡分片，Host 上放 DLO 层，活跃块走 FP8。页上写出优化后约 **39.85 GB / GPU**。

约 `[0:12:55]`，莫梓峰说整张 issue 主要是「伟星」在管（ASR，准确写法以 issue 负责人为准），他自己更多是下班回来做开发。最近支持比较多的是 **DLO**，但引入之后也出现了不少 bug：例如和 DP 一起开时，request 可能冲突、没法正常跑。DLO 跟其他并行技术 **不一定正交**，既可能是代码问题，也可能是特性本身的问题。对这个特性感兴趣的同学，可以开 DLO 后再叠加其他并行策略做测试。同时还要确保：**单卡时 DLO 能自动退化**；资源有限也可以尝试单卡开 DLO，看显存卸载是否和预期一致。

约 `[0:14:24]` 起，汪志鹏在群里转了一篇较早的 DLO 博客，并现场把设计动机讲清楚。DLO 想把几类资源用起来：Host 内存，以及高端卡上的 **NVLink** 通信。理论上，若主机有大约 **1.5–2 TB DRAM**，一个约 **500B** 的模型也可以比较好地放下，对 HBM 的需求会低很多。现场用 GIF 说明核心是 **三条流**：

1. 计算流；
2. Host 到设备取权重的流；
3. 真正计算时依赖的 **all-gather**：每张卡其实只拿了一部分权重，用完就丢掉。所以对 HBM 没有那么高的需求。

如果互联只是 **PCIe**，传输往往 **掩盖不住** 计算，这个特性就不合适。

现场有同学问「什么是 DLO」。回答是：以前做 offload 其实没有做到分布式。仓上先有较粗的 **CPU offload**，是比较大模块一级的卸载；后来又做了 **按层卸载**——encoder 和 DiT 都有很多层，核心仍在 DiT 上，一层一层做，把内存留给别的 activation，或在序列较长时让消费级显卡也能跑。多卡场景里，希望每张 device 都能 offload，但 Host 侧只共享 **一份** 权重内存，各卡朝同一块地址取。如果仍按单卡思路在 Host 上各留一份 copy，8 张卡就会把主机内存压得很大；现在相当于 8 张卡共用一份，并且还可以开多个 DP。

约 `[0:18:38]`，他们准备先和「宣阳」（ASR）把主要小 bug 修掉，**下一个周一发一个版本**。口播里的版本号作「26.1」，具体是 Omni 的哪个标签请以当时发版说明为准，不要把音节直接当成版本字符串。之后会再发一篇更正式的博客；当时已经有一篇还不成熟的说明。这个特性会先在新模型（也就是 H3）上再验一把。

汪志鹏的理解是：**DLO 主要针对显存不够的情况。** 若显存本身非常大，例如全是 GB300 / B300，其实不必开 DLO，更有用的可能是他在做的 **continuous batching**——以前默认 DiT 一定是 compute-bound，但在高端卡上发现常常填不满算力，那才是连续批处理该出场的场景。

![Packed attention 的正确边界](../slides/B_ppt_16.webp)

*官方课件第 16 页。PR #5779。下发前先裁掉 padding：有效 58,758 / 对齐 58,816，去掉 **58** 个 pad token，避免 SAGE 出现非有限输出。**TRTLLM 现为默认**。*

![跨步缓存](../slides/B_ppt_17.webp)

*官方课件第 17 页。开源 PR #5840 / #5853。速度和质量档位绑在一起。TeaCache 测试约 **1.07×**；Cache-DiT 有请求级 profile，High profile 时延 **−25.9%**。两者当时仍是 open PR。复用的前提是步与步之间变化足够小。Cache-DiT 的原理在后面问答里另有展开。*

![Step scheduling](../slides/B_ppt_18.webp)

*官方课件第 18 页。开源 PR #5810。把去噪循环交给调度器：按请求调度每一步，穿插活跃 job，中止已取消的工作，并为 continuous batching 做准备。这就是上面莫梓峰正在做、并在 H100 / B300 上观察收益的那条工作。*

![已验证的杠杆](../slides/B_ppt_19.webp)

*官方课件第 19 页。来源：vLLM Recipes，测试 profile 与 workload 相关。*

- Encoder TP：主 rank 峰值从 **133 GB 降到 103 GB**
- VAE tiles：解码加速 **3.4–3.5×**
- Regional compile：稳态收益约 **9.5%**
- Cache-DiT：去噪 **−30.2%**，带质量折中

![按显存和拓扑选 profile](../slides/B_ppt_20.webp)

*官方课件第 20 页。*

| Profile | 取向 | 要点 |
| --- | --- | --- |
| Single GPU | Accuracy-first | Model CPU offload |
| Two GPUs | Capacity | TP2 · DLO · tiled VAE |
| Four GPUs | Throughput | U4 · VPP4 · regional compile |
| ROCm | AMD | AITER · encoder TP · tiled VAE |

---

## 第 4 章 三条启动命令 `[0:12:00]` – `[0:34:22]`

目录里还有云端部署、DLO 多卡共享、答疑、测试配置与 CacheDiT、总结。下面三条命令按课件原文抄录。

![FL2VA 启动](../slides/B_ppt_21.webp)

*官方课件第 21 页。启动只下载 `FL2VA/**`。用于 T2VA 和首末帧生成。显存紧时，口播建议就用这种单任务启动，不必上 combined。*

```bash
MODEL_ROOT=/path/to/MiniMax-H3
CUDA_VISIBLE_DEVICES=0,1 \
vllm serve "$MODEL_ROOT" --omni \
  --task-type fl2va \
  --num-gpus 2 --tensor-parallel-size 2 \
  --text-encoder-tp-size 2 \
  --vae-patch-parallel-size 2 \
  --vae-parallel-mode tile \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather --dlo-resident-layers 20 \
  --diffusion-attention-backend CUDNN_ATTN
```

![Ref2VA 启动](../slides/B_ppt_22.webp)

*官方课件第 22 页。启动只下载 `Ref2VA/**`。用于混合图像、视频、音频参考。命令与上一条的差别主要是 `--task-type ref2va`。*

![combined 启动](../slides/B_ppt_23.webp)

*官方课件第 23 页。一份 API 覆盖全部 H3 任务：共享模块只加载一次，请求用 `extra_params.task` 选择 FL2VA DiT 或 Ref2VA DiT。*

```bash
MODEL_ROOT=/path/to/MiniMax-H3
CUDA_VISIBLE_DEVICES=0,1,2,3 \
vllm serve "$MODEL_ROOT" --omni \
  --task-type combined \
  --num-gpus 4 --usp 4 --ring 1 \
  --text-encoder-tp-size 4 \
  --vae-patch-parallel-size 4 \
  --vae-parallel-mode tile --vae-use-tiling
# t2va | fl2va → FL2VA DiT
# ref2va       → Ref2VA DiT
```

![收束](../slides/B_ppt_24.webp)

*官方课件第 24 页。一句话：一个 Video API，三条 H3 任务路由，以及按显存预算选择的 serving profile。*

---

## 现场问答（约 `[0:16:18]`、`[0:19:06]`、`[0:22:42]` 至结束）

### DLO 是不是就等于某某项目里的 offload？要不要和连续批处理一起开？（约 `[0:19:06]`–`[0:22:30]`）

有同学问它是不是等价于另一个参数 / 另一套 offload（口播里的项目名不完全清楚，有人往 ComfyUI 或单卡 CPU offload 上靠）。汪志鹏的理解是：那更接近前面说的 **第一个、未做分布式的 CPU offload 版本**；他自己也不想把别人的实现细节说死。他们希望的 DLO **强依赖高速互联**。若还走 PCIe，大概掩盖不住，计算会出现很多空泡。以前「袁恒」在做相关特性时就发现（ASR，拼写以仓库记录为准）：计算太快时，纯 offload 可能是负收益，因为搬运函数比计算慢得多。

DLO 和 continuous batching **可以叠加**：本质上是把 compute 那条流或多或少拉长一点；通信往往有一截固定的起步开销，只要带宽没吃满，时间不会增加很多。部署时如果本来就需要开 TP，可以尝试 **DLO + TP**。后面会有更详细的文档和博客教怎么用；最简单的退化场景，就是回到以前那张卡上的卸载。

### 没有机器的人能做什么？如何给 recipe 补测试？（约 `[0:22:42]`–`[0:27:35]`）

汪志鹏建议：有时间、有资源就去试。即便不跑他们这条线，也可以看看 **ComfyUI** 那边的实现。他觉得 H3 应该算当时开源里最强的 **视频 + 音频** 生成模型（口播先说「生图生视频」，随即改成生视频音频）。ComfyUI 最近也出了不少加速方法，算子融合这块社区也还有很多可做的。莫梓峰说自己第一版很多地方还是 eager，后来同事从自己的平台搬过来不少融合算子。

如果手里有卡，他们特别希望大家帮着 **写 / 补 recipe，多测一层**。任务大概有 3 个或 4 个，特性也很多，卡型更杂。例如 ComfyUI 上很多 **24 GB** 的卡单卡就能跑，理论上 Omni 也应该可以，只是他们手里没有那么多消费级卡——4090、5090，甚至有同学拿 **GB10** 去跑——也没有那么多 L20 之类的型号。有卡的人可以跑一跑，看能跑哪几种任务（ref2va、t2va 等），再调下面的参数，包括 DLO 的 **resident layers**、用不用某些开关。官方 recipe 是模型官方提供的，另外也有一份可以 **直接提 PR** 的 recipe 位置，合入会比较快。口播给出的目录大意是在 `models` 下面某家的配置 yaml（「axAI」一类音节对不齐），请以当时仓库树为准，不要把 ASR 写成路径。

也可以到 issue **#5700** 里看有没有能贡献的点。很多特性一起开的时候，很可能会出现冲突，这些都是给项目做贡献的机会。

### 为什么都喜欢周末干活？（约 `[0:27:35]`）

因为周一到周五要上班。维护和直播很多是 **周末自愿投入**。汪志鹏说自己基本上每个周六周日都在看大家的代码，直播和发版排在周末，也是同一个原因。结尾还感谢「红绳」一起参加（ASR，或即其他场次里的社区同学，准确写法不确定）。

### Cache-DiT 是什么？（约 `[0:28:34]`）

有同学请介绍 Cache-DiT。汪志鹏说之前有过专门的 PPT，也可以去看他此前一期对比 Cache-DiT 和 TeaCache 的直播（口播「商业大树 / develop」，场次名 ASR 不清，不要写成确定的期号）。Cache-DiT 是 **唯品会** 的一个仓库。基本原理是在中间 **跳过一些层的计算**。它和 TeaCache 不是同一条维度：口播的大意是，一个更偏向跳步，一个更偏向跳层，具体以仓库文档为准，这里不把 ASR 对调写成定论。做法是算一个相似度——若和之前某步的输入输出足够像，就把之前的残差加进来，从而免去这一层的计算。仓库里还有好几种缓存算法，后面应该会兼容更多卡；若想了解原理，还是要看对方仓库的说明，vLLM-Omni 这边更多是代码层面的接入。莫梓峰说自己也有很长时间没再细看了。

约 `[0:32:28]` 没有新问题后结束。请大家继续关注 issue **#5700**，有兴趣就去测代码——口播用「赶了个大早、起了个晚集」形容 day-0 已经先上、优化还在追。回放和 PPT 之后会上传，并做一篇蒸馏博客；以前各期回放基本上都在 B 站，大约从第 6 期开始的直播蒸馏博客，也已经上传到他们的 GitHub Pages。每周六上午 **11:00**（Asia/Shanghai）仍有 AI Infra / vLLM 社区相关的技术分享。

---

## 本期工程经验

- day-0 先追求 **能跑通**，再在随后一周补性能。不要把 day-0 当天的速度当成后来的上限，也不要把后来的优化默认算进最初那一版。
- 不要为 T2VA / FL2VA / Ref2VA 起三套完全不同的服务。Encoder 和双 VAE 是共享壳，变的是加载哪一份任务 DiT。按请求路由的 combined（PR #5720）是 day-0 之后才做的；显存紧就只启动一种任务。
- 这个模型的 encoder 和 DiT 都很大，所以被放进 Omni 做分阶段部署，而不是塞进一个插件仓。不同 stage 对量化的敏感度和计算形态都不一样，部署策略也会差得很远。
- 热路径贵在三件事相乘：约 118 GB 权重、近 6 万有效 token、50 步去噪。优化要同时动驻留（CPU offload / TP+DLO / encoder TP）、并行（Ulysses、tiled VAE）和 kernel（TRTLLM 默认、FA4 / AITER、regional compile）。
- Packed attention 先裁 padding。58 个 pad 看起来不多，却可能让 SAGE 出非有限值。有效长度 58,758 与对齐长度 58,816 要分清。
- DLO 不是「再开一个普通 CPU offload」。多卡时 Host 只留一份权重，靠 NVLink 上的 all-gather 把计算和搬运重叠；PCIe 往往掩盖不住。显存已经很大时不必开；更该关心的可能是连续批处理。和 DP / 其他并行一起开时要测冲突，单卡应能自动退化。
- 连续批处理（#5810）在 H100 上当时还没看到收益，预期在 B300 一类更强的卡、并把 USP 开大之后才更容易赚到。不要在民用卡上默认它一定加速。
- 跨步缓存和调度是质量档位问题，不是免费加速。Cache-DiT High profile 可降 25.9% 时延，去噪侧有 −30.2% 的数据，但带质量折中，当时还是 open PR。Cache-DiT 来自唯品会仓库，和 TeaCache 的跳过方式不同。
- 选 profile 看显存和拓扑：单卡保精度做 CPU offload，两卡走 TP2+DLO，四卡冲吞吐上 U4/VPP4，AMD 走 AITER。页上的 39.85 GB/GPU、133→103 GB、VAE 3.4–3.5× 都是 recipe 里测过的杠杆，换负载要重测。消费级 24 GB 卡、4090 / 5090 / GB10 / L20 的组合，现场明确欢迎社区补测并提 recipe PR。
- 昇腾、摩尔线程在这场里已经报了能跑通，昇腾当时仍是 INT8；这是口播时点，不以笔记代替当时仓库的支持矩阵。

## 本期重点回顾

1. MiniMax-H3 用一个 DiT 联合生成 4–15 秒、24 FPS 的立体声音视频；T2VA/FL2VA 与 Ref2VA 分属两份 DiT，共享 Encoder 和双 VAE。两套权重对应的是任务，不是模态。
2. vLLM-Omni 用 Video API 返回混流 MP4，并用 `--task-type` 选择分区或 combined 路由。combined 的请求级路由是 PR #5720，出现在 day-0 之后。
3. 热路径大约是 118 GB 权重 × 58,758 token × 50 步；下发前必须裁掉 58 个 padding。
4. 已验证杠杆包括 Encoder TP、tiled VAE、regional compile 和 Cache-DiT；优化后的驻留例子是约 39.85 GB/GPU。DLO 解决的是多卡共享 Host 权重；连续批处理当时在 H100 上尚未看到收益。
5. 三条官方启动命令分别对应 fl2va、ref2va 和 combined（四卡 USP）。现场还请大家跟 issue #5700、补测 recipe，并说明每周六 11:00 继续有小课堂。
