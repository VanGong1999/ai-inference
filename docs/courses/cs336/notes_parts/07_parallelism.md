# 第 7 讲：Parallelism（多卡通信原语与三种切法）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、可执行讲义、检查器数值和代码演示截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/07/` 下，正文用相对路径 `../slides/07/文件名.jpg`。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 7: Parallelism** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 21 分 02 秒**（Invidious `lengthSeconds=4862`；目录里若写 1:21:03 以秒数为准） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 28 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=SzpOcwdIL0Y |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 可执行讲义 `lecture_07.py`。笔记只写视频里真正讲到或屏幕上出现的内容。作业 2 会用到本讲的集合通信；第 8 讲（Tatsu）接着讲 FSDP / ZeRO。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 时间戳格式为 `[时:分:秒]`。画面主要是可执行讲义的全屏录屏。
- 讲义在 multiprocessing 下跑出的标准输出，课堂用「stdout for this lecture」链接打开（仓库里对应 `var/traces/lecture_07_stdout.txt`）。计时与 loss 等数字以这份输出和口播引用为准。
- 口播把 B200 说成「B21 has 192 gigabytes」，字幕也写成 B21；对照第 6 讲屏幕表，这是 **B200、192 GB HBM**。

## 如何使用这份笔记

- 上周（第 5–6 讲）讲单卡：融合、tiling、写 kernel。本周开始讲多卡。统一主题是同一句：**编排计算，躲开数据搬运的瓶颈**。单卡时「远」的是 HBM；多卡时「远」的是另一张卡上的数据。
- 文末有单独的「工程经验」节。

## 目录

- [1. 开场：从单卡走到多卡](#1-开场从单卡走到多卡)
- [2. 为什么要多卡，本讲分两部分](#2-为什么要多卡本讲分两部分)
- [3. 集合通信：术语与八种操作](#3-集合通信术语与八种操作)
- [4. 硬件：NVLink、InfiniBand、以太网与 RDMA](#4-硬件nvlinkinfiniband以太网与-rdma)
- [5. NCCL 与 torch.distributed](#5-nccl-与-torchdistributed)
- [6. 在代码里走一遍 all-reduce / reduce-scatter / all-gather](#6-在代码里走一遍-all-reduce--reduce-scatter--all-gather)
- [7. 通信有多快：有效带宽](#7-通信有多快有效带宽)
- [8. 数据并行（DDP）](#8-数据并行ddp)
- [9. 张量并行（列切）](#9-张量并行列切)
- [10. 流水线并行与 micro-batch](#10-流水线并行与-micro-batch)
- [11. 还缺什么，以及怎么选切法](#11-还缺什么以及怎么选切法)
- [12. 工程经验](#12-工程经验)
- [13. 重点回顾](#13-重点回顾)

## 1. 开场：从单卡走到多卡

上周盯着一张 GPU 内部：HBM、L2、L1 / shared memory、寄存器和一堆 SM，靠写 kernel 把单卡跑快。本周画面拉远：你可能有 4 张卡，也可能有 1000 张，它们被某种网络连在一起。难点不是「把卡堆上去」，而是**有效地**用它们。

单卡和多卡其实是同一类问题： **compute（ALU、tensor core）离 data 很远**。单卡时数据可能远在 HBM；多卡时，你要的东西可能远在另一张 GPU 上，必须搬过来。

![统一主题与广义层次：NVLink / NVSwitch，再往外是 InfiniBand / Ethernet](../slides/07/07-00-02-05.webp)

*黄条之上是主题句：orchestrate computation to avoid data transfer bottlenecks。`[0:02:05]`*

讲义给出的广义层次（由近到远、由快到慢）：

- 单节点、单 GPU：L1 cache / shared memory（最快）
- 单节点、单 GPU：**HBM**（上周还在抱怨它慢；**本讲开始把它当成快的**）
- 单节点、多 GPU：**NVLink / NVSwitch**
- 多节点、多 GPU：**InfiniBand / Ethernet**（最慢）

上周的手段是用融合和 tiling 减少内存访问（读进 shared memory，尽量算完再写回）。本周的手段是用 **replication 和 sharding** 减少跨 GPU / 跨节点的通信。

## 2. 为什么要多卡，本讲分两部分

为什么要多 GPU？两点，不要混：

![为什么要多卡：装不下，或想用更多 FLOPs 训得更快](../slides/07/07-00-04-20.webp)

*`[0:04:20]`*

1. **参数 + 优化器状态 + 梯度 + 激活** 装不进一张卡的 HBM。口播举例：B200（口误「B21」）有 **192 GB**，训 **1 万亿** 参数的模型一张卡装不下。
2. 即便装得下，也想用更多 GPU、更多 FLOPs，**训得更快**。

这两点会打架：都堆在较少的卡上，通信少但并行度不够；摊开则要付带宽。怎么切，是一道要算的题。

直接 `python lecture_07.py` 会走 multiprocessing，每个进程都打日志；用 `edtrace` 单步跟讲义时会关掉多进程。课堂提供了完整 multiprocessing 的 stdout 链接。

本讲两大部分：

- **Part 1**：分布式通信/计算的积木——编程模型（集合通信）、硬件、在 PyTorch / NCCL 里怎么调用、测实际带宽。这些会直接进入作业 2。
- **Part 2**：用深层 **MLP** 走三种最基本的切法——数据并行、张量并行、流水线并行。MLP 是 Transformer 里真正的计算瓶颈，所以这个简化是有代表性的。

开场的小结（后文会逐条展开）：可以按 batch（数据）、width（张量 / expert）、depth（流水线）、length（序列）来切；DDP 用 all-reduce，FSDP / ZeRO 用 all-gather + reduce-scatter；张量并行需要很快的互联（如 NVLink）；流水线并行能容忍慢互联，但要设法减少 pipeline bubble；另外还有「重算 / 占内存 / 放到别的 GPU 再通信」这条权衡。硬件会变快，但模型总想更大，所以这种层次结构不会消失。

## 3. 集合通信：术语与八种操作

**Collective operations** 是分布式编程的概念原语，1980 年代平行计算文献里就有，不是为大模型新发明的。**Collective** 的意思是：你指定一种覆盖许多设备的通信模式，而不是自己管理点对点。系统可以因此做得更好、更快。

![集合通信开场：1980 年代以来的经典原语](../slides/07/07-00-06-18.webp)

*`[0:06:18]`*


术语（口播也觉得有点怪，但是行规）：

- **Rank**：某一台设备 / GPU（例如 0、1、2、3），也可以是 TPU。
- **World size**：设备总数（例子里是 **4**）。

![八种操作：基础四件套、训练主力三件套、MoE 的 all-to-all](../slides/07/07-00-08-22.webp)

*`[0:08:22]`*

- **Broadcast、scatter、gather、reduce**：打基础的「热身」，不是训练主路径上最常用的。
- **All-gather、reduce-scatter、all-reduce**：语言模型分布式训练里反复出现的主力。
- **All-to-all**：对 MoE 重要，本讲只点到为止。

### 3.1 热身四件

**Broadcast**：把 rank 0 上的张量（例子是 `[0, 1, 2, 3]`）复制到所有 rank。训练主路径几乎不用，典型用途是初始化——rank 0 读入 checkpoint，再广播出去，做一次就够。

**Scatter**：rank 0 持有一个按 world size 切开的大张量，把各块撒到各 rank（rank 0 拿第 0 块，以此类推）。本身也不常直接用，但是理解 **reduce-scatter** 的垫脚石。

**Gather**：scatter 的逆操作，把各 rank 上的碎块收回到 rank 0。是理解 **all-gather** 的垫脚石。

![Gather：各 rank 的 0、1、2、3 收到 rank 0 上拼起来](../slides/07/07-00-10-28.webp)

*屏幕标题写 opposite of scatter。`[0:10:28]`*


**Reduce**：从所有 rank 收集碎片，并对它们做结合律/交换律运算（sum / min / max），结果写到 rank 0。例子：四个 rank 分别是 `0, 1, 2, 3`，reduce-sum 后 rank 0 得到 **6**。是理解 **all-reduce** 的垫脚石。目标 rank 不必永远是 0，调用时指定即可。

![Reduce 到 rank 0 得到 6，是 all-reduce 的垫脚石](../slides/07/07-00-12-02.webp)

*`[0:12:02]`*

### 3.2 主力三件与 all-to-all

**All-gather**：对所有 rank 做 gather，而不是只写到 rank 0。每个 rank 最后都拿到完整拼接结果。用例：每个 rank 只存参数的一个 shard，前向前 all-gather 得到完整参数。

**Reduce-scatter**：先按维做 reduce，再把结果 scatter 出去。课堂例子（与后面代码演示相同）：

| 输入 | 张量 |
| --- | --- |
| rank 0 | `[0, 1, 2, 3]` |
| rank 1 | `[1, 2, 3, 4]` |
| rank 2 | `[2, 3, 4, 5]` |
| rank 3 | `[3, 4, 5, 6]` |

输出：rank 0 得到 **6**（第 0 维求和 0+1+2+3），rank 1 得到 **10**，rank 2 得到 **14**，rank 3 得到 **18**。用例：反向之后，把不同数据分片上的梯度求和，但存储仍然分散。

**All-reduce = reduce-scatter + all-gather**。同一组输入，每个 rank 最后都得到完整的 `[6, 10, 14, 18]`。用例：反向之后把不同数据分片上的梯度求和，并且 **每张卡都保留完整参数**（这就是后面的 DDP）。把 all-reduce 拆成这两步，是为了给 ZeRO / FSDP 这类「不必人人都持有完整参数」的算法留出灵活性。

![Reduce-scatter 的输入输出，以及 All-reduce = reduce-scatter + all-gather](../slides/07/07-00-15-38.webp)

*注释写明反向后「求和但分散存储」。`[0:15:38]`*

**All-to-all**：最一般，每个 rank 给每个其他 rank 都送一块。讲义例子像一次转置：rank 0 的 `[0, 1, 2, 3]` 分别送给 0/1/2/3，四张卡最后得到 `[0, 4, 8, 12]`、`[1, 5, 9, 13]`、…。用途：MoE 里每个 rank 既有数据分片又有一部分 expert，要把 token 路由到对应 expert。切得均衡时它看起来像转置；也能处理不均衡，但应尽量均衡。

![All-to-all 的输入输出：均衡时看起来像转置](../slides/07/07-00-18-52.webp)

*注释：Useful for MoEs；balanced splits look like transpose。`[0:18:52]`*


记名词的口诀：

- **Reduce**：做结合律/交换律运算（sum、min、max）
- **Scatter** 是 **gather** 的逆
- **All**：目的地是全部设备（所以 all-reduce、all-gather 不是只写到 rank 0）

## 4. 硬件：NVLink、InfiniBand、以太网与 RDMA

先给一张「家里 / 经典」拓扑：同一节点上的 GPU 走 **PCIe**，跨节点走以太网。讲义数字是：PCIe **v7.0、16 lanes ⇒ 242 GB/s**；跨节点以太网大约 **200 MB/s**。这是「买游戏卡、拉一根网线和朋友一起训」会碰到的世界。

认真训大模型时是数据中心拓扑：

![典型数据中心层次：节点内 NVLink 1.8 TB/s，pod 内 InfiniBand ~0.05 TB/s](../slides/07/07-00-26-20.webp)

*口播特别声明：**256 这个节点数是随口编的**；**8 张卡/节点** 才是典型值。`[0:26:20]`*

| 层次 | 屏幕上的典型数字 |
| --- | --- |
| 每节点 GPU | **8**，经 NVLink 接到 NVSwitch |
| 节点内带宽 | B200 的 **NVLink 5.0：1.8 TB/s**（对照 HBM **8 TB/s**，大约 4 倍慢） |
| 每 pod 节点数 | 屏幕写 **256**（口播：「kind of made up」） |
| pod 内 | **InfiniBand**，路径是 PCIe → HCA / IB NIC → IB 线，约 **0.05 TB/s**（50 GB/s） |
| pod 之间 / 集群 | **以太网**，路径是 PCIe → **CPU** |

从编程视角，NVSwitch 让你觉得节点里任意两张 GPU 都连着：硬件负责绕到交换机再路由。节点数再涨，NVSwitch 罩不住（「不能让一台 NVSwitch 管 10 万张卡」），就要进 InfiniBand，再往外才是以太网。越往外越慢，和内存层次是同一幅图。

**绕过 CPU** 是这一节的硬件要点：

![以太网要过 CPU；RDMA 让 GPU 直接读写另一张卡的内存](../slides/07/07-00-27-42.webp)

*`[0:27:42]`*

- 传统以太网：GPU 必须把数据拷到 CPU 的 kernel socket buffer（这里的 kernel 是操作系统内核，不是 GPU kernel），组 TCP 包，再拷到 NIC ring buffer，延迟很大。
- **RDMA（Remote Direct Memory Access）**：一张 GPU 可以直接读/写另一张 GPU 的内存，**不经过 CPU**。
- NVLink / NVSwitch 当然是 RDMA；**InfiniBand 支持 RDMA**；**标准以太网不支持**。
- 学生问 NVLink 和 RDMA 的差别：Percy 的分法是——RDMA 是「要达成的能力」（直接读写对端显存），NVLink / NVSwitch / InfiniBand 是实现这条能力的硬件/线缆。

两项进展：

![GB200/GB300 NVL72：8 卡/托盘 × 9 托盘/机柜 = 72 张卡一个 NVLink 域](../slides/07/07-00-28-00.webp)

*Advancements 第一条。`[0:28:00]`*

- **GB200 / GB300 NVL72**：每托盘 8 张 GPU，每机柜 9 个托盘，一共 **72** 张卡落在同一个 NVLink 域里。普通配置往往只有 8 卡互联很快、出节点就陡降；有预算可以把「很快」的范围扩到 72 卡。学生问 rack / tray：一个托盘 8 卡；口播补充「两个 CPU，每个 CPU 接 4 张 GPU」，再堆到 NVSwitch 上。
- **RoCE（RDMA over Converged Ethernet）**：让以太网也能绕过 CPU，作为更便宜、相对更弱的 InfiniBand 替代。屏幕和口播都提到 Meta 在探索这条路。

九张卡怎么切？取决于这第九张落在哪：若 8 卡一节点、第九张在另一节点且没有 NVLink，会又慢又亏；若都在同一个 NVSwitch 域里，就合理得多。TPU 对比他没展开，建议课下再谈。

## 5. NCCL 与 torch.distributed

最底层是 **NCCL**（口播读作 “nickel”）：把 all-reduce、broadcast 这些集合操作翻译成 GPU 之间的低层数据包。它会探测拓扑（节点数、交换机、NVLink / PCIe），优化路径，并 **启动 GPU kernel 来收发数据**——通信本身也是 kernel。课上不往更深处挖，但要知道它存在。是否为多节点 / RDMA 专门优化，Percy 说自己不清楚细节，不过 NVIDIA 整个栈都在为训练和推理大模型的客户打磨，他会惊讶他们没想过这类负载。

再往上一层是 **`torch.distributed`**：给集合操作提供干净接口（例如 `all_gather_into_tensor`），并支持不同后端——GPU 用 **NCCL**，CPU 用 **gloo**（平行计算比 GPU 早得多）。它也提供更高层算法，例如 **`FullyShardedDataParallel`**，**本课不用**，因为要从原语往上搭。口播把 FSDP 说成「SFTP」，字幕如此，指的就是屏幕上的 FullyShardedDataParallel。

`setup()` 会设置 `MASTER_ADDR` / `MASTER_PORT`。注意：这只是进程间的元数据和协调；**真正的数据走 NCCL**，否则会非常慢。有 CUDA 就 `init_process_group("nccl")`，Percy 演示用笔记本时走 gloo。

![setup：MASTER_ADDR 只做协调；有 CUDA 则 init NCCL 进程组](../slides/07/07-00-38-32.webp)

*注释在讲义里写得很明确：actual data goes through NCCL。`[0:38:32]`*


讲义里的 `spawn` 在正常执行时调用 `mp.spawn`；在 edtrace 单步时则关掉分布式，直接跑函数，否则无法逐步跟踪。

## 6. 在代码里走一遍 all-reduce / reduce-scatter / all-gather

`collective_operations_main` 会在 world_size=4 个进程里异步执行。`dist.barrier()` 是同步栅栏：所有进程都到达这一点才继续。进程本来完全异步，结束顺序任意；栅栏用多了可能无谓等待，但演示打印时必须加，否则输出会交错得无法读。`async_op=False` 也是为了打印不被打乱；真正做 **通信与计算重叠** 时才会开 async，本讲只点到，不展开（作业 2 会碰到）。

课堂例子（数据与第 3 节表格一致，只是每个 rank 的输入是 `tensor([0, 1, 2, 3]) + rank`）：

![all-reduce 代码：原地 SUM，然后再做 reduce-scatter](../slides/07/07-00-46-20.webp)

*检查器停在 rank=0、world_size=4。`[0:46:20]`*

链接里的 stdout（四个进程打印顺序是乱的，数据是齐的）：

- all-reduce 之前：rank 0 是 `[0, 1, 2, 3]`，rank 1 是 `[1, 2, 3, 4]`，…，rank 3 是 `[3, 4, 5, 6]`
- 之后四个 rank 都是 **`[6, 10, 14, 18]`**（按列求和并复制到所有人）。`all_reduce` **原地改写** 张量。
- reduce-scatter：输入不改，输出分别是 **6、10、14、18**
- 再 all-gather：每个人又拿回完整的 **`[6, 10, 14, 18]`**

这就是「all-reduce = reduce-scatter + all-gather」的现场证明。演示结束要 `cleanup()` / `destroy_process_group()`。

对于本课，**rank 就是那张 GPU**。

## 7. 通信有多快：有效带宽

测通信有多快，方法和第 6 讲同一套哲学：warmup，再计时。这里有 **两种异步**：CUDA kernel 的异步，以及多进程的异步。所以既要 `torch.cuda.synchronize()`，也要 `dist.barrier()`。顺序上应先 synchronize 再 barrier：如果先 barrier，各进程的 CUDA 可能还没跑完，栅栏等于没同步到计算。

测量规模：`world_size=4`，`num_elements = 100 * 1024**2` = **104857600**（口播说「1 亿个元素」，屏幕是 100×1024²）。

![all-reduce 计时：warmup，synchronize + barrier，再 `time.time()`](../slides/07/07-00-48-05.webp)

*`[0:48:05]`*

链接中的一次运行（口播引用了其中的 **1.6 ms** 和「大约 400 GB/s」）：

| 操作 | Rank | 时间 | 测得带宽 |
| --- | --- | --- | --- |
| all-reduce | 0 / 1 / 2 / 3 | **1.60 / 1.50 / 1.38 / 1.38 ms** | **366 / 390 / 426 / 425 GB/s** |
| reduce-scatter | 0 / 1 / 2 / 3 | **2.61 / 2.47 / 2.39 / 2.39 ms** | **450 / 475 / 490 / 490 GB/s** |

各 rank 时间可以不同（不同进程）；要报一个数可以取平均。是好是坏，要换成 **有效带宽** 来看，类似于第 2 讲的 MFU。

![有效带宽公式：sent_bytes = size × 2 × (world_size−1)](../slides/07/07-00-50-42.webp)

*注释：有效带宽约 2 × size_bytes / total_duration，与 world_size、环/树拓扑无关。`[0:50:42]`*

all-reduce 的计数（跟屏幕注释走）：

- `size_bytes = element_size * numel`（这份 payload 的字节数）
- 要做 **world_size − 1** 步（例如 4 个数相加需要 3 次加）
- 再乘 **2**，因为既要发送也要接收
- `total_duration = world_size * duration`（所有 rank 等待的总时间）
- `bandwidth = sent_bytes / total_duration`

把公式展开：`size * 2 * (world_size−1) / (world_size * duration)`。world_size 变大时，`(world_size−1)/world_size → 1`，于是有效带宽近似 **`2 * size_bytes / duration`，与 world_size 无关**，也与 NCCL 选用 ring 还是 tree 无关。这是好消息：加卡不应让这条带宽定义掉下去。

用 rank 0 那次 **1.60 ms** 代进去核对：`num_elements = 104857600`，按 float32 计 `size_bytes = 419430400`（400 MiB）；`sent_bytes = 419430400 × 2 × 3 = 2516582400`；`total_duration = 4 × 0.00160 = 0.0064 s`；`2516582400 / 0.0064 / 1024³ ≈ **366 GB/s**，正好等于 stdout 里 rank 0 打印的 **366 GB/s**（代码用的是 `round(bandwidth / 1024**3)`，单位是 GiB/s 意义上的 GB/s）。


reduce-scatter 类似，但 **没有那个 2 倍**（只做 all-reduce 的一半搬运）。口播的直觉：all-reduce = reduce-scatter + all-gather，搬运量大约是两倍、时间也大约是两倍，**两个 2 约掉，带宽应同量级**。屏幕这次 all-reduce 在约 366–426 GB/s，reduce-scatter 在约 450–490 GB/s，都在「四百多 GB/s」这一档。参考链接指向 NCCL Tests 的 PERFORMANCE.md 和一份 all-reduce benchmark 示例。

## 8. 数据并行（DDP）

Part 2 用深层 MLP 演示三种切法。数据并行的切法是：**按 batch 切数据，每张卡拿一份切片，但每张卡都持有完整参数**。

![数据并行示意图：沿 batch 切开，各卡保留完整模型](../slides/07/07-01-02-10.webp)

*标题：each rank gets a slice of the data。`[1:02:10]`*


演示规模：`batch_size = 128`，`num_dim = 1024`，`world_size = 4`，于是 **`local_batch_size = 32`**。讲义里为了演示，先在 rank 0 生成整份数据再切片；实践中 **每个 rank 应只加载自己的数据**，避免这个瓶颈。

![数据切分：128 条变成每卡 32 条](../slides/07/07-00-58-18.webp)

*检查器：start_index=0、end_index=32 对应 rank 0。`[0:58:18]`*

每张卡为每一层建一份完整的 `num_dim × num_dim` 参数，并各自持有一份 **AdamW（lr=1e-3）** 优化器状态。训练循环几乎就是普通单卡训练，**唯一差别**在反向之后：

![DDP 训练循环：反向后对 param.grad 做 all-reduce 平均](../slides/07/07-01-00-00.webp)

*注释写着 ONLY difference between standard training and DDP。`[1:00:00]`*

- 前向只用本地 32 条数据，经过 4 层 `x @ param` + GELU，loss 是 `x.square().mean()`（平均平方幅度）
- `loss.backward()` 之后，各 rank 的梯度不同
- 对每个 `param.grad` 做 **`dist.all_reduce(..., op=dist.ReduceOp.AVG)`**
- 之后每张卡上的梯度相同，再 `optimizer.step()`

结果是：每张卡都「像在用全部数据更新参数」，但前向只用自己那一份。Percy 觉得这很优雅：对 transformer 也一样，DDP 不管你的前向长什么样，只在梯度上平均。

约束：batch size 至少要 ≥ world size，通常应明显更大；最好是 world size 的整数倍，否则要自己 padding。

stdout 里一步之后的 loss **各不相同**，参数摘要却相同（都是 `1024x1024[-0.0299...]` 这一组），正好对上讲义的三条笔记：

![DDP 小结；下一讲用 all-gather + reduce-scatter 做 FSDP/ZeRO](../slides/07/07-00-56-30.webp)

*`[0:56:30]`*

- Losses 因本地数据而不同
- Gradients 被 all-reduce 成相同
- 因此 parameters 在各 rank 上保持相同

下一讲（口播点名 Tatsu，也就是第 8 讲）讲更「花」的数据并行：**FSDP / ZeRO**，改用 all-gather + reduce-scatter，避免每张卡都把全部参数放在内存里——一旦模型本身已经装不下，DDP 这套就不够了。

## 9. 张量并行（列切）

张量并行 **不切数据**（演示里每张卡都拿完整的 `128 × 1024`），而是 **把每一层的参数按宽度切开**。每张卡拿到每一层的一块，因此每层都要通信激活，通信量比 DDP 大。

![张量并行示意图：切每层的宽度，传输全部数据/激活](../slides/07/07-01-03-30.webp)

*标题：each rank gets part of each layer, transfer all data/activations。`[1:03:30]`*


本讲做的是 **column tensor parallel**（按列切；也可以按行切，本讲不展开）。`local_num_dim = num_dim / world_size`。参数形状变成 `num_dim × local_num_dim`。

前向：

- `x @ params[layer]` 只作用在这一列分片上，得到 `batch_size × local_num_dim`
- GELU 是 element-wise，可以就地做
- 然后 **all-gather** 各卡的激活，再 `torch.cat(..., dim=1)` 拼回 `batch_size × num_dim`
- **每一层都要做一次**

![列切张量并行：局部 matmul 之后 all-gather 激活并拼接](../slides/07/07-01-07-12.webp)

*`[1:07:12]`*

stdout 里四个 rank 前向结束后都打印 `128x1024[4.0669...]`，说明 gather 之后激活已经对齐。

和 DDP 的对比：DDP 把模型当黑盒，只切数据；TP 必须「动手改模型」，它用的是「大矩阵乘可以拆成若干小矩阵乘，再把结果 gather 起来」这一条线性代数事实。

反向：口播的对偶是——前向 all-gather，反向 **reduce-scatter** 梯度。`.backward()` **不会自动**帮你做这些集合通信；在本课这种「从零写」的版本里，你要自己管 reduce-scatter。生产框架里通常有现成封装，336 故意让你看见机械过程。

因为每层都要搬完整一份激活，张量并行一般只放在 **节点内部、NVLink 域里**；跨出 NVLink 域通常不会做 TP。

## 10. 流水线并行与 micro-batch

流水线并行按 **深度** 切：每个 rank 拿到 **连续的若干层**（层内是完整的 `num_dim × num_dim`），数据则沿流水线往下传。每个 rank 最终都会以某种形式看到全部数据。

除了切层，演示还把 batch 切成 **micro-batch**。对每个 micro-batch：若不是第一段就 `dist.recv` 自 `rank-1`，只跑自己那几层，若不是最后一段就 `dist.send` 到 `rank+1`。这里用的是点对点 send/recv，不属于前面的集合操作，但语义直观。stdout 里 rank 0 连续发出四个 `32×1024` 的块（128/4=32），与 micro-batch 切法一致。

为什么要 micro-batch：朴素流水线是「一张卡跑完自己的层，再交给下一张」，前面的卡会长时间空转，这就是 **pipeline bubble**。把 batch 切小、尽快送走，可以减少气泡。第 8 讲还会再讲。

这一版 **没有处理** 的，是 **通信与计算重叠**（讲义原文：Not handled: overlapping communication/computation to eliminate pipeline bubbles）。把 send/recv 改成异步并补上管理逻辑，就可以在算的同时收/发。反向在演示里留作作业。

流水线并行对互联更宽容：去中心化训练里，卡可能在地球两端，人们仍会用流水线，但不会在这种链路上做张量并行。常见组合是：**节点内张量并行，节点间数据并行 / FSDP，必要时再加流水线**。

## 11. 还缺什么，以及怎么选切法

![还缺的事项，以及三种切法在 Part 2 目录里的位置](../slides/07/07-01-16-45.webp)

*`[1:16:45]`*

本讲明确没做、后面会补的：

- **通信与计算重叠**。对流水线尤其关键。DDP 里其实也可以：不必等全部 backward 结束再一次性 all-reduce，某层梯度一出来就可以开始发。作业 2 会碰到。
- 更一般的模型（带 attention 等）。MLP 已经覆盖算法核心，完整模型主要是簿记更烦。
- 其他切法与组合：**sequence parallelism** 把序列切开，从而并行化 attention；**expert parallelism** 并行 MoE 的 expert，这里会用到 all-to-all。作业里也会出现组合。

怎么选，强烈依赖硬件：

- **张量并行**：每层都要送较大的激活，需要高带宽，典型是节点内 NVLink。
- **流水线并行**：更能容忍慢互联。
- **数据并行** 可以先拉得很开，但会碰到 **critical batch size**：batch 再加大也不再带来收益，那时继续堆 DDP 就是浪费，不如上张量并行。这些权衡后面几讲还会出现。

TPU / JAX 那一侧（屏幕链到 Levanter）：你往往只需定义模型和 **sharding 策略**，编译器决定要插入哪些通信。这很诱人，但本课故意用 PyTorch、并且用很「原语」的集合操作，就是为了看清机械过程。

![课末 Summary：四种切法，以及 DDP vs FSDP/ZeRO](../slides/07/07-01-19-38.webp)

*`[1:19:38]`*

最后再提到一个反复出现的三角：**重算（recompute）、存在本地内存、或存到另一张 GPU 的内存再通信**——和激活检查点是同一类权衡。硬件会变快，但模型总想更大，层次结构不会消失。

## 12. 工程经验

- **先认清「远」在哪里。** 单卡时要躲的是 HBM；多卡时要躲的是跨卡、跨节点的搬移。HBM 在本讲已经算快的（B200 上 8 TB/s），NVLink 5.0 是 1.8 TB/s，InfiniBand 大约 0.05 TB/s，再往外是要过 CPU 的以太网。
- **256 个节点/pod 是随口举例，8 卡/节点才是典型值。** 公式和层次用屏幕，不要把 256 当成必须背的机房规格。NVL72 把同一个 NVLink 域扩到 72 卡（8×9），这是「有预算」时的另一档。
- **RDMA 是能力，NVLink / IB / RoCE 是实现。** 标准以太网要过 CPU 的 socket / TCP 路径，延迟大；RoCE 是以太网阵营对 IB 的更便宜替代，Meta 有探索。
- **真正搬数据的是 NCCL，不是 MASTER_ADDR。** `init_process_group` 的地址端口只做协调。GPU 上用 nccl 后端，CPU 演示才用 gloo。本课不用现成的 FSDP 封装。
- **测带宽时，CUDA synchronize 和进程 barrier 都要，而且应先 synchronize。** 两种异步叠在一起，漏一个都会把时间测错。公式里 all-reduce 有「2 × (world_size−1)」；reduce-scatter 没有那个 2。有效带宽在 world_size 变大后近似与卡数、拓扑无关。课堂这次大约是 **370–430 GB/s**（all-reduce）和 **450–490 GB/s**（reduce-scatter），口播概括成「大约 400 GB/s」。
- **DDP 的唯一插入点是反向后的梯度 all-reduce（AVG）。** 前向完全是本地 batch。loss 可以不同，参数应保持相同。batch 最好整除 world size，且明显大于 world size。实践中每个 rank 自己加载数据，不要先在一处生成再分发。
- **模型一旦装不进单卡内存，DDP 就不够了。** 下一讲的 FSDP / ZeRO 把 all-reduce 拆成 all-gather + reduce-scatter，换的就是「不必人人持有完整参数」。
- **张量并行要改模型，而且每层都通信。** 列切 + 前向 all-gather、反向 reduce-scatter 是一对对偶。`.backward()` 不会自动插入这些集合操作（在从零写的版本里）。把它放在 NVLink 域内。
- **流水线靠 micro-batch 减少 bubble，靠异步重叠进一步填洞。** 朴素 send/recv 只给出结构；演示明确没做重叠，反向留给作业。跨机房、甚至跨大陆更可能看到流水线，而不是张量并行。
- **常见组合是「节点内 TP，节点间 DDP/FSDP，必要时再 PP」。** 数据并行拉到 critical batch size 之后，再加大 batch 无益，应改用别的切法。
- **本课用原语，是故意的。** JAX/TPU 可以「声明 sharding，让编译器插通信」；336 要你看见 all-reduce、send/recv 是怎么被叫起来的。

## 13. 重点回顾

- 多卡和单卡是同一句话：让计算靠近数据。手段从融合/tiling，换成复制与分片。
- 主力集合操作是 **all-gather、reduce-scatter、all-reduce**（后者等于前两者相加）。All-to-all 留给 MoE。
- 硬件层次：节点内 NVLink 1.8 TB/s（B200），pod 内 IB ~0.05 TB/s，再往外以太网过 CPU。RDMA 让 GPU 直达对端显存。NVL72 = 72 卡一个 NVLink 域。
- 课堂带宽测量：1 亿量级元素、4 卡，all-reduce 约 1.4–1.6 ms、约 400 GB/s。
- DDP：切 batch，完整参数 + 梯度平均。FSDP/ZeRO 留到第 8 讲。
- TP：切宽度，每层 all-gather 激活；需要快互联。
- PP：切深度，micro-batch + send/recv，注意 bubble 与重叠。
