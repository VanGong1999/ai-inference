# 第 11 期：让长序列 MoE RL 训练更好调

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十一）：让长序列 MoE RL训练更好调** |
| 课件英文标题 | Long-context MoE RL |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 13 分 32 秒**（4412 秒） |
| 上传日期 | **2026 年 7 月 18 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1WLKw6aEDq |
| 课件 | 完整版为 33 页 HTML / 图片课件（仓库里另有一份 33 页图片 PPTX）。早期按页导出只有 17 张、且有拼页裁切，**笔记插图已换成完整的 33 页**（`slides/11_ppt_01.jpg`–`33.jpg`）。 |
| 主讲 | **柏炎**，NVIDIA DevTech 工程师，Megatron / veRL 开发者，项目是 **Megatron-Lite（mlite）** |
| 仓库 | [github.com/verl-project/Megatron-LM](https://github.com/verl-project/Megatron-LM) 的 **lite** 分支。参考脚本：`experimental/lite/examples/verl/scripts/run_deepseek_v4_dapo.sh` |

## 字幕与课堂情况

- 本笔记对照 **官方 33 页完整课件** 和 **SenseVoice 转写**（`raw/transcripts/11_BV1WLKw6aEDq.json`，2081 段，19:08 CST 落盘）整理。专有名词已按课件纠正（Megatron、FSDP2、linear CE、chunked EP 等）；转写含糊处会标明，不编造原话。
- 主讲 **柏炎**（NVIDIA DevTech，Megatron / veRL 开发者）。主持人口中的称呼转写有「白杨老师」「白天老师」等，这里统一用课件和既有笔记里的 **柏炎**。主持是 **汪志鹏**。
- 时间戳为 `[时:分:秒]`。章节大致按视频目录，但口播里第 3 章（Megatron-Lite）约从 `[0:50:01]` 开始，收尾问答从约 `[0:57:22]` 贯穿到结束。中途也有穿插问答，已按时间写进对应章节。插图路径 `../slides/11_ppt_XX.jpg`。

## 这一讲先要认识的术语

- **长序列 MoE RL**：在 128K / 256K 这种全局长度上，对 MoE 模型做强化学习训练（prompt / rollout / tool-use）。
- **5D 并行**：这里指 **PP / TP / EP / CP**，再加上 **recompute** 策略。它们会一起决定 **local seq**（单卡序列长度）。
- **linear CE**：不生成、也不保留完整 fp32 logits 的交叉熵实现，用来拿掉 loss 一侧的显存高峰。
- **FSDP2**：近似 ZeRO-3，把 parameter / grad / optimizer state **全局 shard**，把静态状态从 PP / EP 上解耦。
- **chunked EP**：沿 token 维把 MoE 的 dispatch / GEMM / combine 切成 chunk，让通信流和计算流错位，把 all-to-all 藏进 expert compute。
- **Megatron-Lite**：不换底层 kernel，只换组织形式——用 **primitive** 组合模型，让线性 CE、FSDP2、chunked EP 可以单独替换和验证。

![标题页](../slides/11_ppt_01.webp)

*官方课件第 1 页。*

![目录](../slides/11_ppt_02.webp)

*官方课件第 2 页。四段：Problem、Optimization Path、Engineering Retrospective、Closing。*

开场柏炎感谢汪志鹏的邀请，介绍自己是英伟达 DevTech 工程师，本职做 **Megatron** 的开发与优化，也在 veRL 等强化学习框架里做了不少 Megatron 相关工作；**Megatron-Bridge** 及其前身也是他最先发起的。`[0:00:00]`–`[0:00:59]`

今天分四部分：为什么长序列 MoE 强化学习难调；借用一条真实优化路径，把一个已经不低的 baseline 做到更好的水平；回头看怎样让优化流程更高效、更 **agentic**，并介绍他在做的 **Megatron-Lite**；最后收尾。每个部分之间会开放问答。`[0:00:59]`–`[0:02:26]`

---

## 第 1 章 Problem：难调是因为选项互相耦合 `[0:00:00]` – `[0:16:00]`

![Section 01](../slides/11_ppt_03.webp)

*官方课件第 3 页。难点来自系统耦合。*

![RL 和 pretrain 的资源目标不同](../slides/11_ppt_04.webp)

*官方课件第 4 页。*

Pretrain 通常是 **一个超大作业、长时间把吞吐跑稳**。RL 则是 **多实验并行、快速试错**，reward、rollout、数据配方和超参会一起被探索，因此需要一个 **低门槛、少调参的启动点**。长序列 RL 系统首先要回答的问题是：

**几十张卡能不能尽快稳定跑通 128K / 256K？**

口播把对比说得更具体。Pretrain 往往是几千张、上万张、甚至几万张卡，连续跑一个月或更久，核心是把吞吐跑满。强化学习通常不会把那么多卡绑在一次训练上；即便卡多，也会尽量分成多组实验。常见做法是先用小模型把算法和 infra 打磨好，再加大资源。因此无论你做 30B、300B 还是 1T / 2T，RL 几乎总是 **资源受限** 的，要用尽可能少的启动卡数把实验跑起来。它对算力的要求不像 pretrain 那么高，搜索空间主要在 reward、rollout、数据配方和超参，所以需要尽可能多地尝试。`[0:02:26]`–`[0:03:53]`

他做这次分享时，长序列 RL 的主流还是 **128K / 256K**；现在写代码 agent 已经有人习惯用 **1M** 上下文，以后还可能更长。而 pretrain 至少在去年还大量是 **4K**，现在长一点也多是 16K / 64K，序列仍然相对短。一边资源多、一边序列短，工作负载和查询模式都跟长序列 RL 不一样。`[0:03:54]`–`[0:04:53]`

![这篇分享解决什么问题](../slides/11_ppt_05.webp)

*官方课件第 5 页。实验画像。*

具体设定不是把机器堆满，而是沉淀一个后续实验能直接复用的 recipe：

- 模型：**Qwen3.5-35B-A3B** MoE；
- 硬件：**32 张 H100**，强调少卡就能启动；
- 长度：**128K** 全局序列，面向 RL 的 prompt / rollout / tool-use。

这是一条真实 case，用来把系统瓶颈逐步击破。`[0:04:54]`–`[0:05:22]`

![调节选项互相牵连](../slides/11_ppt_06.webp)

*官方课件第 6 页。*

可调项和它们主要耦合的东西是：

| 调节选项 | 候选值 | 主要耦合项 |
| --- | --- | --- |
| **PP** | 1 / 2 / 4 / 8 | pipeline bubble、stage 切分、batch 形状 |
| **TP** | 1 / 2 / 4 / 8 | sequence parallel、collective 通信、vocab 切分 |
| **EP** | 1 / 4 / 8 / 16 | expert 数、token dispatch、expert GEMM 形状 |
| **CP** | 1 / 2 / 4 / 8 | 单卡序列长度、attention 通信、KV head / group 约束 |
| **recompute** | none / selective / full | activation 显存与重复计算 |

**local seq 是这些选择共同作用后的结果**，它会反过来影响显存、通信、kernel 形状和 CPU overhead。所以不能把某一个旋钮单独拧到头。

口播补充：这里的 5D 里 **DP 是拿来凑数的**，真正互相牵制的是 PP / TP / EP / CP，再加上重算。开这些并行，首先是因为不开就会 OOM、跑不了，是不得已；但开哪个、开多大，是有讲究的。`[0:05:22]`–`[0:08:10]`

![五类压力](../slides/11_ppt_07.webp)

*官方课件第 7 页。蓝箭头表示压力下降，红箭头表示压力上升。*

配置变化会投影到五类压力：**static memory、dynamic memory、kernel overhead、comm exposed、CPU overhead**。

- **PP 调大**：静态显存下降，但暴露的通信上升。
- **TP 调大**：静态和动态显存都下降，但 kernel、通信、CPU 开销都上升。
- **EP 调大**：静态显存下降、kernel 开销下降，但通信和 CPU 开销上升。
- **CP 调大**：动态显存下降，但 kernel、通信、CPU 开销上升。
- **打开 recompute**：动态显存下降（其它格为空，表示这一步主要打在激活显存上）。完全重算大约要多出 **30%** 计算量。

横轴是作用在 GPU 上的压力，纵轴是可调旋钮。口播把五个压力讲清楚了：

- **静态 / 动态显存**合在一起就是显存，超了就会 OOM。
- **kernel overhead**：典型情况是把矩阵乘的 K 维切得太碎（例如 TP 切得过细），GEMM 效率变差。
- **通信暴露**：关键路径上有掩盖不掉的通信。
- **CPU overhead**：GPU 算得很快，CPU 发射 kernel 跟不上，出现显卡等 CPU。`[0:06:18]`–`[0:08:10]`

各旋钮的牵制，口播比表格更细：

- **PP**：能降静态显存（模型按 stage 横切），但 **降不了动态显存**——这点比较反直觉。1F1B 要求前面的 stage 多 cache 几组 microbatch，压力最大的 rank 0 反而要扛多份激活。开 PP=2，第一段模型只剩一半，却要做两份激活；开 PP=8，rank 0 就要 cache 大约 8 份激活。PP 对 kernel overhead 几乎没影响，会带来 pipeline 通信暴露，CPU 开销很小。`[0:08:11]`–`[0:10:10]`
- **TP**：在 Megatron 里通常和 **sequence parallel** 一起用，静态和动态显存都能降得很彻底。代价是把 GEMM 的 K 维切开，kernel、通信和 CPU 开销都上升；计算效率一低，CPU 也更容易暴露。`[0:10:10]`–`[0:11:09]`
- **EP**：能降静态显存，对动态显存几乎没有帮助；专家不均衡时，动态显存甚至可能上升。开 EP=8 时每个 rank 只持有原本 1/8 的 expert，grouped GEMM 要的存量更少，kernel overhead 可以下降，但会露出 all-to-all，过程里也有 CPU 开销。`[0:11:10]`–`[0:12:08]`
- **CP**：相当于用切序列来换 DP，**对静态显存没有帮助**，能降动态显存，同时带来额外的通信、计算和 CPU 开销。`[0:12:08]`–`[0:12:38]`
- **recompute**：专门打激活（动态）显存。完全重算大约多 **30%** 计算。`[0:12:39]`–`[0:13:08]`

汪志鹏说，他正是因为这张图才一定要请柏炎来讲，认为这是他目前看到过、总结得最好的一张图。如果直播间有同学在准备面试，能把这张图给面试官讲清楚，面试基本上就稳了；柏炎面试候选人时也常问类似问题。汪志鹏建议把图截下来想清楚，也可以分享给朋友。`[0:13:08]`–`[0:14:06]`

第一部分结束后他看了聊天区，当时没有新问题，于是进入优化路径。`[0:14:08]`–`[0:14:35]`

---

## 第 2 章 Optimization Path：先拆显存，再拆通信 `[0:16:00]` – `[0:56:00]`

![Section 02](../slides/11_ppt_08.webp)

*官方课件第 8 页。路径是：先拆显存，再拆通信，最后收敛 recipe。*

### Baseline：能跑起来的点已经不便宜

![Baseline 可用点](../slides/11_ppt_09.webp)

*官方课件第 9 页。35B Megatron baseline CSV。横轴是 TP×CP，纵轴是 PP×EP 和 recompute（full / selective）。*

在 32 卡、常规 Megatron 并行下，很多格子直接 **OOM**。课件标出的可用点包括：

- **PP=4, EP=8, full, TP=2, CP=2**：**127.5 TFLOPS / GPU，42.9 GB**（后文表格更精确地写成 127.53 TFLOPs、42.91 GB）；
- **PP=2, EP=16, full, TP=2, CP=4**：**81.1 TFLOPS，38.2 GB**；
- **PP=2, EP=16, selective, TP=2, CP=8**：**76.9 TFLOPS，57.6 GB**。

选择性重算并没有自动把局面变好：同一行里邻近的 CP 配置仍然 OOM，能跑的点吞吐还更低。也就是说，**baseline 里「能跑」和「跑得快」已经不容易同时成立**。

口播补充了这张二维表怎么读。一组维度是 **PP × EP**，主要降静态显存；另一组是 **TP × CP**，主要降动态显存。EP 通常先看是否跨机：不跨机常见 **EP=8**，跨机才到 **EP=16**。Qwen3.5 的头数约束下，如果不做 head replicate，**TP 最多开到 2**，剩下只能开 CP；replicate 可以换来更大的 TP，这里为了简单先不考虑。图的右下角是并行拉满，往右对长序列更友好，往下对更大模型的静态显存更友好，要尽量在 **左上角** 找到一个能跑且不差的点。搜下来，**EP=8、PP=4、TP=2、CP=2** 是一个比较高的点位，约 **127 TFLOPs/GPU、43 GB**。再把 EP 开得更大，TP×CP 就很难停在 4，往往得到 8，单卡计算密度下来，吞吐掉到约 **81**，更下面还更低。`[0:14:35]`–`[0:17:03]`

直播间有人问表上的 **full / selective** 是什么。**full** 是完全重算：每做完一层就把 activation 丢掉；后面大部分实验也走这条。**selective** 是选择性重算，只重算性价比高的部分，这里主要指 **core attention** 和 MoE 的激活。更细的 Megatron 显存选择，他之前写过一篇 blog，现场把链接发到了会议里，这里不展开。`[0:17:03]`–`[0:19:03]`

### 两条路：少重算，还是接受重算

![路径 A](../slides/11_ppt_10.webp)

*官方课件第 10 页。Path A: fewer recompute FLOPs, more hot knobs。*

路径 A 想 **避开 full recompute**，把激活留下来。代价链是：激活留下 → 单卡序列只能更短 → 需要更大的 CP → kernel 启动被切碎 → 还得上 CUDA Graph。结果是：重算 FLOPs 省下来了，但显存、CP、launch overhead 和 CUDA Graph 调参仍然缠在一起。

![路径 B](../slides/11_ppt_11.webp)

*官方课件第 11 页。Path B: full recompute, fewer hot knobs。*

路径 B 默认走 **full recompute**：动态显存可以早点释放，单卡序列就能拉长；CPU / launch / 通信开销可以被更长的本地计算藏住。必须付出的代价写在红框里：大约 **多 30% 的额外计算**。课件的结论是：热旋钮变少；先付起重算的开销，再用更长的本地工作把剩下的 overhead 藏起来。后面的 recipe 走的是这条路。

口播里，路径 A 是他大多数英伟达同事给 **pretrain** 做的方向：尽量避免重算，把 activation 留下来。也可以 offload，但同样可能 OOM，这里先不讨论。要少留 activation，就得把 **local sequence length**（总长度除以 TP 再除以 CP）压短，于是 CP 往往开得很大，计算效率和 CPU overhead 都会变差，很多时间是 GPU 在等 CPU launch，这时 **CUDA Graph**（先记录再回放调度）会变得比较必要。这条路还在继续做，也可以关注 Megatron 的 graph 相关工作。路径 B 则是接受完全重算，换更长的 local seq，把 CPU、kernel、通信开销都藏进去，代价就是那多出来的约 30% 计算。他强调：**现在强化学习里的主流实践，其实就是这条路径**；两条路他们都会投，这一讲主要介绍第二条。`[0:19:05]`–`[0:22:00]`

这里插进一个产品关系问题：Megatron-LM、AutoModel 和 Megatron-Lite 怎么选？**Megatron-LM 是英伟达的正式产品**；**Megatron-Lite** 是在 Megatron 里做的一次 agent 实验，代码在 Megatron **dev 分支**下的 `experimental/lite`；**AutoModel** 是英伟达另一套训练产品，基于 Hugging Face 原生 modeling 做优化（口播为 Auto Model，完整商品名没有在屏幕上展开）。如果对性能要求极致，首先推荐 Megatron，不过会更难；如果想开箱即用、拿到合理性能，AutoModel 也很合适。`[0:22:00]`–`[0:23:32]`

### Linear CE：logits 高峰不能忽略

![Linear CE](../slides/11_ppt_12.webp)

*官方课件第 12 页。*

就算激活压住了，**完整 fp32 logits** 仍然可能把显存打满。估算口径是：

**`local_tokens * vocab_partition * 4 bytes`**

两个对照：

| 配置口径 | local tokens | vocab partition | fp32 logits |
| --- | --- | --- | ---: |
| TP=2, CP=2 | 131,072 / 2 = 65,536 | 248,320 / 2 = 124,160 | **32.55 GB** |
| TP=1, CP=4 | 131,072 / 4 = 32,768 | 248,320 | **32.55 GB** |

两种切法的 logits 高峰是一样的。**linear CE 不生成、也不保留完整 logits**，用来释放 loss 一侧的 peak。有了这部分空间，才能把并行布局搬到代表点 **TP=1, PP=2, EP=8, CP=4, full recompute**。这一步的结果是：**162.07 TFLOPs/GPU，55.91 GB peak**。

口播把机制说成：最后一层的 **logits** 会在超长序列上变成很难忽略的 peak。公式就是每张卡上的 `local tokens × vocab partition`。不考虑 TP 时，TP 和 CP 可以互换，开 CP=4、128K 就会出现约 **32 GB** 的 fp32 logits。H100 一共只有 80 GB，再去分配这么大的 tensor，很容易 OOM。**linear CE** 的实现是：要 logits 其实只是为了后面的 log probs，于是把它们 fuse 起来，**不生成完整 logits，直接出 log probs**。反向会多一些计算，但总体上利大于弊。打开之后显存有了空间，才能把原来的 PP=4、EP=8 baseline 改成 TP=1、PP=2、EP=8 还不 OOM，并把单卡吞吐从约 127 做到 **162**。`[0:23:32]`–`[0:26:30]`

### FSDP2：把静态状态从 PP / EP 解耦

![FSDP2](../slides/11_ppt_13.webp)

*官方课件第 13 页。对照配置仍是 TP=1, PP=2, EP=8, CP=4, full recompute。*

- **Distributed optimizer** 近似 ZeRO-1：optimizer state 已经切分，但 **parameter + grad 仍绑定在 PP / EP 上**。
- **FSDP2** 近似 ZeRO-3：parameter / grad / optimizer state **全局 shard**。
- 同一套主并行下，peak 从 **55.91 GB 降到 47.03 GB**。

![FSDP2 之后各选项的职责](../slides/11_ppt_14.webp)

*官方课件第 14 页。*

静态显存不再默认指望 PP 来省，选项职责变得清楚：

- **CP**：调 local seq，让单卡序列长度落在显存和计算效率都合适的位置；
- **EP**：调 MoE 计算和通信效率，避免跨机 all-to-all 把收益吃掉；
- **PP**：只在细调极限性能或 peak 时再考虑，不再默认承担省静态显存的职责；
- **TP**：**默认不进入 recipe**，除非已有明确的模型或硬件理由。

Megatron 的 **distributed optimizer** 近似 ZeRO-1，分了 optimizer state，但参数和梯度仍有冗余。他用 **FSDP2** 把冗余消掉，相当于 ZeRO-1 换成 ZeRO-3，同时又保住 5D 并行「该怎么切还怎么切」。同一组配置下，peak 从 55 GB 降到 47 GB。有了 FSDP2 之后，PP 和 EP 不必再同时承担「计算效率」和「降静态显存」两件事，静态显存的压力被 offload 到 FSDP2 上，不管开什么样的 PP / EP，静态状态都接近零冗余。设 EP 时主要看通信拓扑，**EP=8 通常就是比较好的设置**。PP 的意义变成：引入一些 bubble，换来每次计算时把问题规模缩小——例如 1024 张卡开 PP=2，就相当于用 512 张卡训一个更小的模型，模型之间有数据依赖，这就是 PP bubble。未来 **不太推荐把 TP 作为默认配置**，因为它切开 GEMM 的 K 维后性价比低，还可能带来精度方面的麻烦。CP 仍然只负责切序列，职责没有变。`[0:26:00]`–`[0:29:21]`

汪志鹏顺着问：以前写训练配置，常常先把 TP 开满到 8，再填 PP，PP 和 CP 互相调到能放下，最后填 DP，EP 等于 CP×TP×PP；现在是不是改成先开 FSDP2，再开 CP，看情况开 PP，EP 等于 CP×PP，甚至直接不开 PP、也不开 TP？柏炎说，大多数情况下 TP 没有用武之地，可以不开，总结部分还会再讲。汪志鹏追问：这是不是因为有了 FSDP2，TP 的价值才下降？在几千卡的大集群上是不是也适用，开了 FSDP2 就可以不用 TP？柏炎说，**对更大的集群这个结论也成立**；但为了防止 FSDP 的通信 scope 特别大，pretrain 那种几千、几万卡可能会用 **HSDP**（hybrid sharded data parallel）：例如 1024 张卡开 HSDP=2，会留下两倍冗余，换来 FSDP 通信下降。`[0:29:22]`–`[0:31:50]`

直播间又问：开 PP 之后未掩盖的通信占比太大，可能是什么原因？柏炎：**bubble 无法完全消除**，只有 microbatch 足够多时，占比才会变小。如果开了 PP=8，microbatch 却只有 8，bubble 大约就是 50%，效率直接打五折。长序列还可能不均衡，他在相关工作里做过负载均衡。也可以看 microbatch 是不是太少。感兴趣的同学可以看万新他们关于这块的研究（转写为「万新义」，确切姓名按口播记录）。开 PP 时也常会开 **VPP**，并调整 layer 在卡上的 layout。汪志鹏补充：有些激活的反传可以分开算，但想把计算一直排满，必然要在显存上做浪费，所以 PP 不能无限往上沿。柏炎说，**如果 PP 叠上完全重算，只要能接受那笔重算，PP 几乎就是「六边形战士」**，对显存降低非常大。密集模型时代流行用牺牲显存换各卡一起跑的办法来藏 bubble；MoE 时代因为通信量更大，这类优化用得不多，但他仍鼓励尝试。Megatron 里现在主流还是开 **interleaved VPP**，或者干脆不开 PP、只用普通 1F1B。`[0:31:50]`–`[0:35:12]`

现场还提到 **DualPipe**（转写为 do pe / do pipe）：DeepSeek 出来之后，有实验室做了改进，也是万新他们的工作（口播里的实验室名称转写为 CA lab，确切名字不确定）。有人问 FSDP2 是不是序列越长越划算——**是的**，通信量相同，序列越长，计算量越大，能掩盖的就越多。`[0:35:12]`–`[0:36:11]`

关于 CP 用的是 Ring Attention 还是 Ulysses：Megatron 里有好几种实现，可以在代码里设置，一种是 **P2P**，一种是 **all-to-all**。如果用 Flash Attention，一般是 P2P；这几种都可以配。但那是给主流 self-attention / GQA 的经验。现在还有 MLA、CSA、GDN 等新的 attention，CP 实现会不同，旧经验可能要改。DeepSeek V4 的 attention CP 他们已经有了；GDN 的 CP 早期有一个能用的版本，现在优化出了更好用的版本，还在持续做。有人问：CP 若走 all-to-all，前面切头是不是必须复制？柏炎说这个细节他也不完全清楚。汪志鹏从推理和训练的差别补充：切头会增加通信量，不切头显存占得多、通信量少。训练里一般靠别的切分来降显存。如果问的是 **动态显存**，靠的就是 CP 本身：各卡放不同片段的序列。若再 replicate，动态显存等于没降，只是算的时候通信拿回来、算完再送回去，让大部分时间保持零冗余。做 CP 时通常会切；有人觉得通信贵，也可能选择不切。这段问答较多，他们约定后面再继续，先回到通信优化。`[0:36:11]`–`[0:39:44]`

### chunked EP：把 all-to-all 藏进 expert 计算

![为什么需要 chunked EP overlap](../slides/11_ppt_15.webp)

*官方课件第 15 页。*

到这里，MoE 的 **dispatch / combine all-to-all 仍然暴露在外**。旧的 1F1B overlap 不适配 full recompute 路径；如果退回少重算，又会把 dynamic memory、local seq、CPU overhead 问题带回来。于是重新设计：**沿 token 维切 chunk，用通信流和计算流错位执行，让 dispatch / combine 尽量落到 expert compute 的窗口里。**

![no-chunk vs chunk2](../slides/11_ppt_16.webp)

*官方课件第 16 页。*

- **no-chunk**：一个 MoE layer 一次性 dispatch → grouped GEMM → 一次性 combine。
- **chunk2**：token 维切两块，`c0 dispatch → c0 GEMM → c0 combine` 与 `c1 ...` 错位执行。

口播把动机说成：标准 EP 是先 all-to-all 把激活路由到持有对应专家的卡，做 grouped GEMM，再 all-to-all 回来。**一开完全重算，这段 all-to-all 就不可避免地暴露**。不开完全重算时，Megatron 里有 **1F1B overlap**，原理和 DualPipe 相近，用不同 microbatch 的计算去藏 all-to-all；完全重算时这个开关打不开。长序列的办法是把序列分 chunk，让第一个 chunk 的计算去掩盖第二个 chunk 的通信。这个思想和 MegaMoE 一类 kernel 是通的：把 chunked EP overlap 写成一个 kernel，就是面向训练的 mega MoE kernel。`[0:40:14]`–`[0:41:43]`

![Forward trace](../slides/11_ppt_17.webp)

*官方课件第 17 页。Forward MoE EP A2A schedule，16K critical rank。测的是真实 kernel 时长。*

前向对照（16K 关键 rank）：

- **baseline** 实测总时长约 **10.36 ms**（主 kernel：dispatch 1.64、grouped GEMM 1.59、combine 2.10，后面还有一段 measured remainder）。
- **chunk2** 实测总时长约 **7.60 ms**。通信流上是 c0/c1 的 dispatch 与 combine，计算流上是两段 grouped GEMM（约 1.36 / 1.30 ms），粉色块标出可见 overlap。

（这两处总时长是从图上轴标签读的，若与原图有出入以原图为准。）口播里他把这次实现称为一个 **POC**，用 Nsight Systems 打点；口头把前向从约 10 ms 降到约 7.8 ms，和轴上读到的 10.36 / 7.60 ms 是同一组对照，精确数字以图为准。`[0:41:43]`–`[0:42:40]`

![Backward trace](../slides/11_ppt_18.webp)

*官方课件第 18 页。Backward 语义顺序：combine-bwd → dgrad/wgrad → dispatch-bwd；dispatch 和 combine 的 kernel 名是反的。*

反向窗口：

- **baseline raw window 13.69 ms**：combine-bwd 1.45，expert bwd 7.90，dispatch-bwd tail 2.15；
- **chunk2 12.50 ms**：两块 combine-bwd 和两块 dgrad 错开，c1 dispatch-bwd 与 c1 dgrad 有重叠；**delayed wgrad** 放在 c0 dgrad 之后。

反向更复杂：数据梯度（dgrad）可以和通信重叠，但 **wgrad 是全局需要的，必须等 dgrad 算完再做**，所以要 delayed。思路仍然是分 chunk，让不同 chunk 的计算和通信互相掩盖。`[0:42:41]`–`[0:43:34]`

![Fused forward-backward](../slides/11_ppt_19.webp)

*官方课件第 19 页。这是语义上的理想日程，不是原始 trace。*

融合的关键点：recompute 的 forward 里，**fwd/bwd 的 combine 不再单独执行**；反向直接用未重算的激活，加上 combine-bwd 的 dgrad，去跑fwd/bwd。图中灰色叉掉的是「被融合掉的 recompute fwd/bwd combine」。口播补充：完全重算时先做重算再 backward，把 forward 和 backward fuse 在一起，能减掉一些不必要的通信——重算 forward 里的 combine 可以直接扔掉，overlap 也可以做得更细。`[0:43:35]`–`[0:44:35]`

### 扫序列长度：显存和加速都随长度变好

![Peak memory](../slides/11_ppt_20.webp)

*官方课件第 20 页。测量范围：单个稀疏 MoE 层的前反向，不含 attention 或其它 Transformer 层。*

35B-A3B 的单层代理上，base 的 rank-max peak 随序列长度近似线性上升，64K 附近接近 **22.5 GB**；optimized 曲线明显更平，64K 大约落到 **10 GB 以下**。4K 时两条线几乎靠在一起，长度越长，优化的显存收益越大。

![Speedup](../slides/11_ppt_21.webp)

*官方课件第 21 页。同样是单层 MoE 前反向，不是整步训练。*

相对 base 的 step speedup：

- 4K：**7.8%**
- 8K：**8.5%**
- 16K：**12.9%**
- 32K：**18.4%**
- 64K：**24.0%**

也就是：**序列越长，chunked overlap 越划算。**

口播强调，这里的序列长度都是 **local sequence**（已经除以 CP；这里不再考虑 TP）。分 chunk 本身也有 overhead，所以长度越长，加速占比才越高。分 chunk 之后，peak 变成每个 chunk 的 peak，算完一块就丢掉。图上的数字以课件为准；转写里个别 GB 口误与横轴对不上，这里不采用。`[0:44:05]`–`[0:45:33]`

### 合体路径：从 127 走到接近 190

![从 baseline 到接近 190](../slides/11_ppt_22.webp)

*官方课件第 22 页。35B tuning path: memory first, then communication。*

逐步叠加的结果：

| 阶段 | 主配置 | 做了什么 | 代表性结果 |
| --- | --- | --- | --- |
| baseline | TP=2, PP=4, EP=8, CP=2 | 常规并行 + full recompute | **127.53 TFLOPs/GPU，42.91 GB** |
| linear CE | TP=1, PP=2, EP=8, CP=4 | 不生成并保留完整 logits | **162.07，55.91 GB** |
| FSDP2 | 同上 | 静态状态全局 shard | **163.06，47.03 GB** |
| PP=1 | TP=1, PP=1, EP=8, CP=4 | 减少 PP bubble | **180.18，60.54 GB** |
| chunked EP | 同上 | 处理 EP all-to-all 暴露 | **185.96–187.10，37–38 GB** |

页脚特别说明：**37–38 GB 的 peak 来自 FSDP2 叠加 chunked EP**；纯 FSDP2、no-chunk 并不对应这个显存数字。流程总方向是「先显存、再通信」，最后吞吐从约 127 走到接近 **190 TFLOPs/GPU**。

口播按同一条路径把因果讲顺了：打开 linear CE 后显存有空，才能把 PP 从 4 降到 2，吞吐来到 162；再把 distributed optimizer 换成 FSDP2。因为序列已经比较长，**FSDP 的通信基本没有暴露**，计算停在 162 附近（163 是波动），但显存显著下降，于是可以再把 PP=2 降到 **PP=1**，来到 180，peak 约 60 GB，还在 H100 的 80 GB 以内；最后叠上 chunked EP，吞吐到 190 附近，显存降到约 37 GB，理论上还能再引入更长的 local seq。他提醒：chunked EP 当时还是 POC，会持续做进 Megatron，大家未必已经能访问到很完整的实现；**到叠 FSDP2、去掉默认 PP 这一步，是可以使用的**。`[0:45:33]`–`[0:47:31]`

![Recipe：从 4D 盲扫到小空间](../slides/11_ppt_23.webp)

*官方课件第 23 页。*

收敛后的小空间是：

- **EP**：长序列默认 **EP=8**，这是最佳 tradeoff 点；
- **CP**：按目标 per-GPU seq **反推**；
- **PP / TP**：PP 按需再调，**TP 默认去掉**。

口播把收敛后的方法论说成：以前各人有各人的调法，现在是把静态显存和动态显存解耦——**静态全交给 FSDP2，动态全交给 CP**；EP 只回答 MoE 阶段要不要用通信换计算效率；PP 本质上是降低问题规模的工具（1024 张卡开 PP=8，相当于变成 8 个 128 卡的模型，当然也带 bubble）。长序列默认 **EP=8** 就是当前最佳点，不必再开更大。CP 按目标 local seq 反推：总长 128K、CP=2 则 local 约 64K，CP=4 则约 32K，以此类推。TP 通常不再需要。模型比较大时，推荐开一点小的 PP；后面分享的 DeepSeek V4 强化学习 recipe 就是这样的实践。`[0:47:31]`–`[0:49:31]`

有人问为什么开了 PP 会降低 MFU。柏炎：**不一定会发生，要看情况**。随后因为时间不够，他先把后面过完，再做集中问答。`[0:49:31]`–`[0:50:01]`

---

## 第 3 章 Engineering Retrospective：为什么放在 Megatron-Lite 里做 `[0:50:01]` – `[0:57:22]`

![Section 03](../slides/11_ppt_24.webp)

*官方课件第 24 页。同样的优化，在 Megatron-Lite 里更适合渐进开发。*

![Megatron-Core 也能做，成本在接入](../slides/11_ppt_25.webp)

*官方课件第 25 页。*

Megatron-Core 能力完整，这些优化都能做。成本主要来自 **理解全貌、改动半径和验证半径**：同一处改动往往牵动 model / parallel state / optimizer / recompute / MoE dispatch 多条链路，对 agent 也更难拆解。课件举了两组牵连：

- FSDP2 + 5D parallel：process group、parameter all-gather / grad reduce-scatter，optimizer state / checkpoint / recompute，以及 MoE expert 参数与 embedding / head 路径；
- chunked EP + full recompute：dispatch / combine 的时间关系，recompute 前反向依赖、delayed wgrad 的位置，不同 chunk 的 buffer 生命周期。

![换组织形式，不换 kernel](../slides/11_ppt_26.webp)

*官方课件第 26 页。*

Megatron-Lite 的分层是 **Runtime（训练协议）→ Model（选择与组合）→ Primitive（可替换能力）**。模型由 primitive 组合出来，避免继承一个不断膨胀的大模型类。和 Megatron-Core **复用相同的底层 kernel，性能和精度完全一致**；改变的只是组织形式和改动边界。

口播说，刚才那些优化其实都是他在 **Megatron-Lite** 上做的；Core 上也能做，只是更麻烦——熟悉 Megatron 的人都知道它比较难改。Lite 是为了在 agent 时代把编排变轻、改动变简单。FSDP2 和 5D 并行的结合、chunked EP 加完全重算，在 Core 里做会更复杂、更难懂。三层抽象是：primitive 是可替换的原子能力（TP / CP / PP / MoE 等都是）；再组装成 model；runtime 相当于 training loop，而且是 RL-ready 的 loop，他也做了和强化学习框架的结合，API 偏 kernel-like（转写为 ker like）。三个优化分别对应可替换、可验证的 primitive：已有代码就是对照。他还提供一套 skill 体系，让 agent 先读 skill、确定改动边界、对照已有实现做验证，再替换模块、组装成新东西——后面训练框架的开发会越来越像这条路。他相信在座已经很少有人还在「古法编程」。这些优化会持续 **upstream 到 Megatron 的 dev 分支**，main 分支也在尝试往里做。`[0:50:01]`–`[0:52:58]`

![三个优化对应三个 primitive](../slides/11_ppt_27.webp)

*官方课件第 27 页。*

- **linear CE** → loss primitive，对准 logits peak；
- **FSDP2** → optimizer / state sharding primitive，对准 static state；
- **chunked EP** → MoE communication primitive，对准 A2A overlap。

每个替换都有清楚的输入、输出和验证口径。

![Agentic tools](../slides/11_ppt_28.webp)

*官方课件第 28 页。让 agent 直接参与优化。*

工作流是：读 primitive 的 skill 说明 → 改一个局部实现 → 做 paired test（loss / grad / peak / time）→ 再组合回模型。改动半径和验证半径都小，单个优化可以独立开发和回归。Agent 不必一次吃下 all-in-one 框架的全貌。这些优化与 primitive 会持续 **upstream 到 Megatron 的 dev 分支**。

---

## 第 4 章 Closing：技术结论、后续方向和可跑脚本 `[1:04:00]` – `[1:13:32]`

![Section 04](../slides/11_ppt_29.webp)

*官方课件第 29 页。技术 recipe + 工程方法论。*

![技术结论](../slides/11_ppt_30.webp)

*官方课件第 30 页。*

四件事加在一起：

**full recompute（拉大 local seq）+ linear CE（处理 logits peak）+ FSDP2（处理 static state）+ chunked EP（处理 MoE A2A）。**

最终不再对 PP / TP / EP / CP 做四维盲扫，而是收敛成一个小空间：

- 长序列默认 **EP=8** 是最佳 tradeoff——再往大 EP 堆，跨机 all-to-all 会吃掉收益，而且 EP imbalance 会让显存上升、计算不均衡；
- **CP 按目标单卡序列长度反推**；
- **PP / TP 默认收起，必要时再调**。

![后续工作](../slides/11_ppt_31.webp)

*官方课件第 31 页。三层推进。*

- **Primitive**：用 Megatron-FSDP 上位替代 FSDP2；chunked EP 下一步是训练用 mega kernel；还有 multi-LoRA、QAT。
- **Model**：提供更多可参考的热门模型实现，点名 **GLM 5.2、Kimi K3** 等。
- **Runtime**：对接更多 RL 框架（**veRL 已通**）；完善训练协议，包括异步 rollout、weight resharding。

![仓库里已经可以跑](../slides/11_ppt_32.webp)

*官方课件第 32 页。Megatron-Lite · mlite。*

已经落地的能力：

- **THD + CP** 训练 128K 上下文，课件称为 Megatron 生态里最高效的实现，少卡即可稳定跑通长序列 RL；
- 热门模型开箱即用：**DeepSeek V4 RL、Qwen3.5**，更多模型持续开发；
- **FSDP2** 显著降低静态显存，并去掉默认 PP、压掉 PP bubble。

DeepSeek V4 DAPO 的参考脚本在：

`github.com/verl-project/Megatron-LM` · **lite** 分支 · `experimental/lite/examples/verl/scripts/run_deepseek_v4_dapo.sh`

他做了一个 DeepSeek V4 的强化学习 recipe，也支持 CP，可以跑 128K / 256K 这种长序列，口播称这是 Megatron 生态里 **DeepSeek V4 的 CP 首发**，当时已经可以用。汪志鹏请他指路仓库位置。脚本当时还在上述路径，他已经往 Megatron 的 dev 分支提，很快也会出现在 dev 上。`[0:52:59]`–`[0:54:29]`

现场接着问：跑 DeepSeek V4 DAPO 需要多少张卡、序列是不是 128K？柏炎：在 H100 上，最少大概 **8 张** 就能起步（转写为「88 张」，按上下文更像 8 张）；通常大家会用 2 的整数次幂，例如 16 张或更多。**128K 可以跑**，把 CP 开大即可，PP 开一个比较小的值。以前用 Megatron 加 distributed optimizer，往往需要 **PP×EP 基本等于卡数**；现在用 FSDP2 做 optimizer，不再需要这个假设。`[0:54:29]`–`[0:55:29]`

有人问 Megatron-Core 现在支持 FSDP2 吗？Core 里实现的是一个 **弱化版**，**不能和 pipeline parallel 结合**。Megatron 里还有一个叫 **Megatron-FSDP** 的实现，是 FSDP2 的上位替代，性能会严格更好，但当时还在开发中；Lite 之后也会接入它来替换 FSDP2。汪志鹏问：有了这个，能不能和 PP 一起用？当时 **Megatron-FSDP 也还不支持 PP**，因为 Megatron 本身很复杂，结合起来困难。他之所以能在 Lite 里结合，是因为把整个 optimizer 收成了 primitive，把耦合降到最低——一边是 FSDP2，一边可以直接 import Megatron 自己的 distributed optimizer。`[0:55:29]`–`[0:57:12]`

![Q&A 页](../slides/11_ppt_33.webp)

*官方课件第 33 页。下面的问答按口播整理，时间从约 `[0:57:22]` 到结束。*

---

## 收尾观众问答 `[0:57:22]` – `[1:13:32]`

汪志鹏先请柏炎把刚才「PP 不一定会降低 MFU」再说清楚。柏炎的原则是：**大多数时候，能不开的并行就不要开。** 假如 7B、30B 这种模型不开 PP 就能跑，就没必要开；开 PP，通常是因为不开就跑不了。其它维也一样，包括 CP——如果不变维就能跑，开了 CP 效率一般是在降的。最理想往往是序列不太长（他举了 4K）时只开 DP，把吞吐跑满。一句话：**能不开就不开。** `[0:57:22]`–`[0:58:46]`

**Lite 后面会持续维护吗？团队现在有多少人？**  
当时是在维护的，已经有越来越多 alpha 用户在试用，会继续打磨，并希望加入 Megatron 的 main 分支，作为 agentic 时代的探索性项目。团队这边当时大概有 **三四个同事** 在参与，后面加不加人力，取决于 adoption。他也欢迎大家用起来，发现问题就提 issue。`[0:58:46]`–`[0:59:44]`

**是不是有 Qwen3 的 roadmap？**  
他在 veRL 里做过一份联合 roadmap；Lite 自己的 roadmap 当时还没有，他说会下来补上。`[0:59:44]`–`[1:00:13]`

**为什么 TP 和 CP 会增加 CPU overhead？**  
因为要做复杂的切分、切换、判断和 compact 一类操作，这些本身就要额外花 CPU；开了 TP / CP 之后计算密度还会下降，等于要求 CPU 更快才不暴露。TP 开得比较大时，计算耗时降很多，CPU 总有掩盖不住的时候。实际观察里，TP 和 CP 很容易把 CPU 暴露出来，**在强化学习这种可变序列的场景里更明显**，因为变长本身还要额外做打包、解包和各种判断。`[1:00:13]`–`[1:02:12]`

**有没有看过某本 AI System / 系统性能的书？**（转写书名不够清楚）  
柏炎和汪志鹏都表示没有看过。`[1:02:12]`–`[1:02:13]`

**现在训练框架太多，易用性是不是很重要？**  
柏炎同意。正是因为在 Megatron 上做强化学习做得比较深，看到了不少弊病，才去做 Megatron-Lite 这样的尝试。现在的 **Megatron-Bridge**，前身也是他在给强化学习框架接 Megatron 时发起的。`[1:02:13]`–`[1:03:05]`

**请教一下：为什么并行能不开就不开？训练性能不是靠并行加速的吗？**  
他指的「能不开就不开」是 **PP / TP / EP / CP 这四维**。这四维都不开的时候，其实还有 **DP**。至少在训练里，就他见过的几乎所有 case，**DP 都严格优于其它并行**——他不保证百分之百，但趋势是这样。例外是特别不均衡的时候，比如一个 DP 要处理 100K、另一个只处理 1K，那就得靠其它并行把它变均衡。如果 DP 是均衡的，DP 优于其它 P。不是「什么并行都不要开」，而是 **优先 DP**。`[1:03:06]`–`[1:04:30]`

**在线强化学习、训练 agent 的场景，推荐 veRL 还是 MS-SWIFT？**  
看个人需求，他不做推荐。`[1:04:02]`–`[1:04:30]`

**Megatron-Lite 的性能和 Megatron-Core 差距大吗？好像很多特性更轻量了。**  
**性能是一致的**，至少对强化学习来说，关键机制都在；它只是换了组织形式，**kernel、精度和速度都一样**。因为做了轻量化，还减少了很多不必要的 CPU 判断——Core 里常有一堆 if 去支持已经过时的场景，这种情况下 Lite 甚至可能比 Core 更快一点。真正最终影响效果的，还是各种优化。chunked EP 当时是做在 Lite 上的 POC，Core 上暂时还没有。`[1:04:31]`–`[1:05:31]`

汪志鹏接着说，做框架要经常删老功能，否则既不好学也不好改，CI 还会浪费在没用的测试上。柏炎举了自己给强化学习框架接 Megatron 时的例子：当时还发现有一堆 **BERT** 测试在跑，已经没人用了；后来在去年把这些删掉了。需要定期重构，不然就会变成很难动的老仓库。`[1:05:31]`–`[1:06:57]`

**强化学习用卡不多，是不是更该优先选好用、好二次开发的框架？**  
「用卡不多」要这么理解：有了更多卡，他们倾向于做 **更多组实验**，而不是把一次实验堆到极大；但实验本身如果效率低，还是希望能提高。现在做 agent 的 RL，大部分时间往往花在 **rollout** 上，可训练侧也不是完全不用优化——大家都会用 **异步** 来调度，这时要保证两边吞吐量大致相当，也可以调节卡的配比。若两边速度差很多，异步就没有意义。他认为 **单步异步已经算是极限**；那种完全异步会让训练非常没有效率。吞吐不一致就一定会出现 bubble：要么 rollout 等 train，要么 train 等 rollout。`[1:06:57]`–`[1:07:58]`

**想看看训练 backward 的 overlap，跟推理差别挺大，可以指个路吗？**  
柏炎建议学 Megatron：代码虽然复杂，但里面的优化比较权威。一个好办法是让 agent 列出 transformer 里有哪些 overlap，再逐个问原理和实现。训练和推理做 overlap 的思路其实一样：对计算做窗口切分，一边算一边传。比较特殊的是 backward——参数上的梯度在卡上，还要往更前的层传，有些计算可以分开；这块主要影响 PP。GPU 加速这部分的原理，训练和推理没有特别不同；差别在于训练必须考虑 backward，推理一般不用，而且训练还要多保存一些激活。`[1:07:58]`–`[1:10:24]`

**Megatron 这种库怎么学，是直接看源代码吗？**  
他建议 **直接问 AI**：把代码交给 AI，有问题就问，最好让它先指路——这段代码大概在哪、实现什么功能。看不懂也没关系。现在问 AI 是最快的。Megatron 相关分支上也有 README。想最快速地学习 Megatron，他推荐直接用 **Megatron-Lite**，向 agent 请教里面的 component——相当于他把 Megatron 蒸馏过一遍，学起来更简单。Megatron 里可能还留着 BERT 时代的代码，那些已经不必管，应该去研究新仓库和大规格的新特性。`[1:10:27]`–`[1:11:50]`

**当前为了 RL 的训推一致性做了哪些优化？**  
比较主流的一个是 **QAT**。他还提了另一项（转写很快，听起来像 play / 低精度相关缩写，确切名字不确定），以及把部分计算做替换、换成 **BF16**（转写为 bash）这类做法。汪志鹏请他把前两个展开。**QAT** 是 quantization-aware training：比如 rollout 用 4 bit、训练用 16 bit，训练时先量化到 4 bit 再反量化回来，一般叫做 fake quantization，精度确实落到 4 bit。现在训低精度，比较主流的也会走 QAT。如果训练和推理已经都是 BF16，那就要深入到 kernel 了。`[1:11:50]`–`[1:13:22]`

汪志鹏感谢柏炎。今天直播时间到了，没有关注的同学记得点关注，每周六还有相关的技术分享。`[1:13:23]`–`[1:13:32]`

---

## 本期工程经验

- 长序列 MoE RL 的第一问不是「怎样把千卡打满」，而是 **几十张卡能不能尽快稳定跑通 128K / 256K**。RL 要的是低门槛启动点，不是 pretrain 那种长期单作业调参。
- PP / TP / EP / CP / recompute 会一起决定 local seq，再反过来决定显存、通信、kernel 和 CPU。不要单独把某一个维拧到头。
- 两条路里，课件选择 **付 full recompute 大约 30% 的额外计算**，换来更长的 local seq 和更少的热旋钮；少重算会把 CP、碎片化 kernel 和 CUDA Graph 绑死。
- **logits 高峰和激活高峰是两回事**。哪怕 local tokens 因 CP 变小，vocab 没切的话，fp32 logits 仍可能是 32.55 GB。先上 linear CE。
- 静态显存交给 **FSDP2（近似 ZeRO-3）** 全局 shard，让 PP 不再默认负责省静态显存；然后用 PP=1 去掉 bubble，再用 **chunked EP** 把 all-to-all 藏进 expert 计算。37–38 GB 那个好看的数字，属于 FSDP2 **叠加** chunked EP，不要记成纯 FSDP2。
- 默认 recipe 可以收成很小的空间：**EP=8，CP 反推，PP/TP 默认收起**。再堆更大的 EP，跨机 all-to-all 和 imbalance 会把收益吃掉。
- 同样的优化在 Megatron-Core 里也能做，但改动和验证半径太大。Lite 用 primitive 把线性 CE、FSDP2、chunked EP 拆成可独立回归的小任务，也更适合 agent 参与；底层 kernel 不变，精度和性能与 Core 一致。轻量化之后，少掉那些为过时场景准备的 CPU 判断，有时甚至可能比 Core 更快一点。
- **能不开的并行就不要开。** 四维（PP / TP / EP / CP）都是「不开就 OOM」时才上的工具；均衡的时候 **DP 严格优于它们**。大集群上 FSDP 通信 scope 太大，可以考虑 HSDP，用少量冗余换通信下降。PP 的 bubble 无法完全消灭，microbatch 太少时占比会到大约一半。
- 开了 FSDP2 之后，静态显存不再指望 PP / TP；长序列默认 EP=8、CP 反推、TP 通常关掉。Qwen3.5 若不做 head replicate，TP 本身也很难超过 2。
- 异步 RL 要让 train 和 rollout 的吞吐大致相当，否则一定有一边在等。单步异步已经算极限；完全异步会非常没有效率。训推不一致时，主流会走 QAT（假量化）；若两侧已经都是 BF16，就要下到 kernel。

## 本期重点回顾

1. 在 **32×H100** 上给 **Qwen3.5-35B-A3B** 做 **128K** MoE RL，目标是沉淀一个可复用的少卡 recipe，而不是堆机器。
2. 优化顺序是 **先显存、再通信**：full recompute + linear CE + FSDP2 + 去掉默认 PP + chunked EP。
3. 吞吐从 baseline 的 **127.53 TFLOPs/GPU（42.91 GB）** 走到 chunked EP 的 **185.96–187.10 TFLOPs/GPU（37–38 GB）**，接近 190。
4. 单层代理上，序列越长收益越大，64K 相对 base 约 **24.0%** 加速，peak 也明显更平。
5. 工程上把这些优化做成 Megatron-Lite 的 primitive，并 upstream 回 Megatron dev；veRL 已经打通，仓库 lite 分支里有 DeepSeek V4 DAPO 脚本可直接跑。口播称这是 Megatron 生态里 **DeepSeek V4 CP 的首发**，H100 上最少大约 8 张卡就能起步，128K 把 CP 开大、PP 开小即可。
6. 能不开的并行就不要开；均衡时 **DP 优于 PP / TP / EP / CP**。FSDP2 之后静态显存交给 FSDP，动态显存交给 CP，长序列默认 EP=8、通常关掉 TP。大集群可用 HSDP 缩小通信 scope。
7. 异步 RL 要让 train 和 rollout 吞吐大致相当。训推一致性的主流做法是 **QAT（fake quantization）**。
8. Megatron-Core 现有 FSDP 是弱化版、不能和 PP 结合；即将到来的 Megatron-FSDP 当时也还不支持 PP。Lite 能结合 FSDP2 和 PP，是因为把 optimizer 收成了 primitive。
