# 第 22 期：显存不够模型也能跑得起来？Loader / Offloader / HWR 重构

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（二十二）：显存不够模型也能跑得起来？！loader/offloader/HWR 重构** |
| 课件标题 | Loader / HWM / Offloader 重构设计：统一权重加载、Host 存储与运行期搬运（vLLM-Omni Diffusion 权重管理） |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 17 分 32 秒**（4652 秒） |
| 上传日期 | **2026 年 10 月 31 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV11mxk6hE3F |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/u/0/folders/1NI3fUn-GikwZ3eO4nWgq_68zi6lHux3j)。官方 PDF 20 页，已复制为 `slides/22_ppt_01.jpg`–`20.jpg`。来源标注为 umbrella RFC。标题页页脚还有版本标记 `a644d2f`。 |
| 主讲 | **侯安捷** |
| 主持 | **汪志鹏** |

## 字幕与课堂情况

- 本笔记对照 **官方 20 页课件** 与 **SenseVoice 转写**（`raw/transcripts/22_BV11mxk6hE3F.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:26 CST）整理。PDF 导出对部分图标文字有乱码，模块名称以可辨识正文和口播为准。主讲 **侯安捷**（主持称「安杰老师」）。
- 视频标题里的 **HWR** 是已有的 Host 权重复用能力；重构后的新模块在课件里叫做 **HWM**。口播给出的全称是 **Host Weight Manager**（相对旧的 Host Weight Runtime 改名），好让新旧组件并存一段时间，真正上线后再收束。现有 HWR 包在新架构里保持独立，GPU 搬运仍由 Offloader 完成。

## 这一讲先要认识的术语

- **Loader**：读取 checkpoint，做映射、切分、适配器融合和量化，把最终字节写入 Host 存储。
- **HWM**：分配和管理 Host 存储，包括同机共享一份只读权重，以及多个 rank 分摊重复块。
- **Offloader**：规划权重驻留，执行 H2D 和 AllGather。策略拆成 Unit + Trigger + Transport。
- **HWR**：已有的 Host 权重复用。按精确内容身份查找，通过 Lease 映射只读权重；当时接入范围包括 MiniMax H3、FLUX.2-klein。
- **块环**：计算当前块的同时预取后继块，计算与传输走不同流。

![标题](../slides/22_ppt_01.webp)

*官方课件第 1 页。面向 vLLM-Omni 的 Diffusion 权重管理。*

---

## 第 1 章 现在为什么要重构

![现有 Loader：两条入口](../slides/22_ppt_02.webp)

*官方课件第 2 页。*

DiT 经 `load_weights` 写入，Loader 参与映射、切分与量化。编码器与 VAE 则在构造阶段直接加载 HF 权重，**部分权重处于 Loader 的管理范围之外**。也就是说，同一套模型里，不是所有组件都走同一条加载路径。

![现有 Offloader：三套后端](../slides/22_ppt_03.webp)

*官方课件第 3 页。入口是 `get_offload_backend()`。*

三套后端各自管理生命周期：整组件按组件切换驻留（部分模型自行管理阶段）；逐层按重复块执行，本地 H2D 与逐块预取；分布式逐层由各 rank 持有分片，支持 AllGather 与 rank-local。共同要处理的工作——Host 表示、钩子安装、传输同步与资源清理——仍分散在不同实现中。

![现有 HWR](../slides/22_ppt_04.webp)

*官方课件第 4 页。HWR 提供 Host 权重复用，GPU 搬运仍由 Offloader 完成。*

多个 worker 按精确内容身份查找，通过 Lease 映射同一份只读权重。当时接入范围是 MiniMax H3、FLUX.2-klein，表示与 offload 策略需要满足接入条件。

![Host 内存：私有副本 vs 同机共享](../slides/22_ppt_05.webp)

*官方课件第 5 页。公式只计权重主体。*

普通私有路径里，每个 worker 留一份权重，Host 占用大约是 **Mhost ≈ kW**。同部署、同机、同内容时，一份只读权重被多个 worker 映射，目标是 **Mshared ≈ W**。重复占用会增加 Host 内存和冷启动需求。

---

## 第 2 章 目标架构：Loader、HWM、Offloader 各管一段

![三个模块的职责](../slides/22_ppt_06.webp)

*官方课件第 6 页。Runner 推进启动流程；现有 HWR 包保持独立。*

Checkpoint 进入 Loader，再写入 Host 存储（由 HWM 分配），Offloader 再把需要的部分搬到加速卡。

- **Loader**：读取、变换与校验，把最终字节写入存储。
- **HWM**：分配 Host 存储，管理同机共享与 rank 分片。
- **Offloader**：规划权重驻留，执行 H2D 与 AllGather。

![模型要声明组件结构](../slides/22_ppt_07.webp)

*官方课件第 7 页。每个参数与持久 buffer 恰好属于一个组件。*

模型提供组件边界与角色、结构信息与权重来源（例如 DiT、编码器、VAE）。Offloader 决定搬运单元与驻留位置、装入时机与传输方式。统一规划驻留，不再让部分组件自己偷偷管生命周期。

![启动事务](../slides/22_ppt_08.webp)

*官方课件第 8 页。写入前完成资源准入。流水是：结构与规划 → 资源准入 → 权重写入 → 提交服务。*

提交之前，事务持有存储与运行期资源；失败则释放资源，丢弃模型实例。提交之后，资源移交给 OffloadRuntime，基础权重的内容与布局保持不变。副本内各 rank 在确认点共同推进启动。

![Loader：只写入最终可用的权重](../slides/22_ppt_09.webp)

*官方课件第 9 页。先分配存储，再写入最终字节。*

两类输入：模型配置确定结构，Checkpoint 提供权重数据。内容处理包括映射与切分、适配器融合、量化。**每个最终张量只做一次有语义的写入。** Loader 交付的是布局正确的权重与最终清单。

---

## 第 3 章 HWM 怎么存，Offloader 怎么搬

![同机共享一份 Host 权重](../slides/22_ppt_10.webp)

*官方课件第 10 页。*

共享条件：同一部署与本机环境，内容身份与规划一致，可跨 stage、跨副本共享。权重放在 **memfd** 里，封存后只读映射给各 worker；不同部署各自占一份，互相隔离。

![多个 rank 分摊重复块](../slides/22_ppt_11.webp)

*官方课件第 11 页。以两个 rank 为例，Host 占用大约是 **Mrank ≈ W/N**。*

重复块按 rank 等分。本 rank 分片先 H2D，再通过 AllGather 拼成完整计算块。冷启动走瘦路径，限制额外占用；块外部分仍需单机容纳。

![封存、共享与回收](../slides/22_ppt_12.webp)

*官方课件第 12 页。每次部署启动都从 checkpoint 构建权重。*

封存之前，由写入进程构建最终内容，失败会使相关副本启动失败。封存之后，已绑定的映射继续有效；最后持有者释放后，由内核回收内存。

![Offload 策略三要素](../slides/22_ppt_13.webp)

*官方课件第 13 页。**Offload 策略 = Unit + Trigger + Transport。***

| 要素 | 含义 | 例子 |
| --- | --- | --- |
| Unit | 一次管理哪些权重 | 整组件、单个重复块或命名组 |
| Trigger | 什么时候装入 | 使用触发，或块环预取 |
| Transport | 如何搬到加速卡 | rank-local 或 AllGather |

示例：整组件 + 使用触发 + rank-local；逐层（单个重复块）+ 块环 + rank-local / AllGather。

![使用触发：按执行阶段切换组件](../slides/22_ppt_14.webp)

*官方课件第 14 页。示例策略显式选中编码器、DiT 与 VAE。*

编码器执行时装入编码器，DiT 与选中的 VAE 让出；进入去噪计算时装入 DiT，选中的编码器与 VAE 让出；VAE 执行时装入 VAE，DiT 与其他选中的 VAE 让出。驻留跟着执行阶段走，而不是所有组件一直占着加速卡。

![块环：算当前块，预取后继块](../slides/22_ppt_15.webp)

*官方课件第 15 页。计算与传输在不同流中重叠。*

当前计算使用已就绪的当前块，并在计算期间保留其设备存储；同时提前准备后继块，真正执行之前等待数据就绪。

![Transport](../slides/22_ppt_16.webp)

*官方课件第 16 页。*

**rank-local**：从本 rank 的 Host 权重执行 H2D，可使用登记内存或固定暂存区。**allgather**：先搬运本 rank 的分片，再 AllGather 形成完整块。

---

## 第 4 章 共存、迁移门槛和发布

![总开关](../slides/22_ppt_17.webp)

*官方课件第 17 页。配置入口是 `diffusion-weight-stack`，在 legacy 与 unified 之间选择。*

共存期默认仍是 **legacy**（保留现有加载与后端）。**unified** 会把新的 Loader、HWM 与 Offloader 整体启用。迁移家族需要提供逐张量对比证据。

![实施路线 M1–M7](../slides/22_ppt_18.webp)

*官方课件第 18 页。各项实现按依赖合入，完成后进入门槛验收。*

启动与加载是 M1 / M2；搬运与迁移是 M3 / M4 / M5；验收与切换是 M6；删除旧实现是 M7。模块实现要完成三块职责，模型迁移要统一组件声明和「只建结构」的构造方式，并提供统一配置、启动日志与内存数据。

![上线门槛：四类证据](../slides/22_ppt_19.webp)

*官方课件第 19 页。满足门槛后才切换默认值；迁移例外另列。*

1. **输出一致**：逐张量对比与端到端验证通过，覆盖已有测试的模型与策略组合。
2. **峰值内存**：Host 与加速卡的内存峰值均不高于 legacy。
3. **模型迁移**：全部注册 pipeline 能只建结构，迁移家族的对比证据完整。
4. **生命周期**：验证共享、进程终止、睡眠唤醒，以及启动失败后的资源释放。

![发布流程](../slides/22_ppt_20.webp)

*官方课件第 20 页。*

共存期 legacy 保持默认，完成迁移与门槛验证；切换版本让 unified 成为默认，legacy 再保留一个版本；下一版本保存基准哈希，删除旧实现与兼容设施。删除之前要核对模型支持范围与编译目标。

### 现场问答（贯穿全场，约 `[0:05:46]`、`[0:28:39]`、`[0:47:30]`、文末）

- **分布式里有多个 step，下一个 step 来了还要再把权重搬回来吗？** 做设计好的 offload 时，每次推理前要把下一步要算的部分先加载到显存。不是「整个模型来回搬一次了事」。
- **HWM 全称是什么？为什么改名？** Host Weight Manager。相对旧的 Host Weight Runtime 改名，是为了让新组件和旧组件可以并存一段时间，满足后面要上线的需求。
- **最后是不是内存里放一份全量权重，显存再逐层 loading？** 是。最终目的是 **内存里只放一份全量权重，所有 rank 共享**，通过内存映射就能看见。GPU 看起来会像「这里一直有权重」。
- **Loader 和 Offloader 都在 CPU 侧吗？读写开销会不会很大？** 这两个组件本身在 CPU 侧，但会和 GPU 显存交互。Loader 可能负责在 GPU 上做权重量化、在线变换；Offloader 主要在 CPU 侧，但要管往 GPU 搬数据。Layer-wise 时常见两条流水线：一级负责算，一级负责搬。具体搬运和计算各占多少，他现场没有给出可外推的数字，取决于硬件：卡间互联很差时，all-gather 未必有优势。
- **最早为什么每个 rank 都要 load 完整权重？现在 Omni 不是所有 worker 已经共享一份了吗？** 最早是最朴素的实现，只要不报错就认为正常，后来也没怎么动。共享的问题在于：从 CPU 把权重加载到不同 rank 时，以前是每个 rank 各 load 一份完整权重。针对复制式 / unique 这类并行，原始实现里每个 rank 都必须保留一份全量权重。**TP 并不需要全量权重**；计算资源充裕时，他们会尽量开 SP。
- 华为侧有过内存比较小的机器，加载权重时因 **内存峰值** 挂掉，这也是推动 RFC 的需求之一。Loader 还希望把 **VAE 和编码器** 一并纳入加载范围，这样它们也能走统一的 Host 权重路径。
- **Transport 怎么选？DLO 全称是什么？** `local`（口播还作 ra local）对应现有 layer-wise 后端；all-gather 对应 **DLO**，从而把 DLO 和 layer-wise 统一起来。弹幕已补出 DLO 全称（与第 19 期口播的 Distributed Layer Offload 一类说法一致，确切开关名以仓库为准）。有 NVLink 时，在卡上做一层权重组织延迟很低、带宽很大；不同硬件 / 部署可以选择不同 transport。口播还用「两个 1/8」举例说明搬和算的流水：第二块算完时第一块已经搬好，计算接着在第一块上继续，第二块腾出来再搬。
- **Loader / Offloader 是每个 rank 加载一部分吗？Offload 之后计算可能需要全量权重？** 每个 rank 先搬一部分，all-gather 的目的是让各 rank 再拿到计算所需的那份。这套主要针对需要全量权重的并行方式；TP 不需要全量权重。
- **认领 RFC 需要多卡吗？限制型号吗？单卡行不行？可以直接在 RFC 下讨论和领任务吗？有详细 breakdown 吗？** 同时兼容单卡和多卡；单卡把特性跑通也算完成功能的一部分。可以直接在 RFC 下领任务：艾特提出者，说明自己有什么机器、能做什么，再把任务分过来。后续会继续拆任务。
- 学 vLLM-Omni 要不要把各种 ViT 模型都搞清楚、中间激活怎么存，取决于并行和是否重算等选择；更完整的说明在 umbrella RFC 里。
- **会在生产环境使用吗？** 要看场景。机器不是那么好的公司，其实已经会开 weight offload。

录像和 PPT 稍后上传到频道。`[1:17:32]` 主持感谢安杰老师，结束。


---

## 本期工程经验

- Diffusion 管线里如果 Encoder / DiT / VAE 走不同的加载入口，Offloader 就会有漏管的权重。重构的第一件事是让模型声明组件目录，**每个参数恰好属于一个组件**，再统一规划驻留。
- Host 侧不要让每个 worker 私藏一份相同权重。同机、同部署、同内容时，用 memfd 放一份只读权重，封存后再映射，Host 占用从约 kW 降到约 W；重复块还可以按 rank 分成 W/N，用 AllGather 拼回来。
- 把 offload 写成 **Unit + Trigger + Transport** 三要素，比维护三套互不相通的后端更容易组合：整组件用使用触发切换，逐层用块环预取，搬运再在 rank-local 和 AllGather 里选。
- 启动要做成事务：资源准入通过才写权重，失败就释放并丢掉模型实例；各 rank 在确认点一起往前走。提交之后基础权重的内容和布局不再改。
- Loader 对每个最终张量只做一次有语义的写入，先分配存储再落字节，交付带最终清单的布局正确权重。
- 迁移必须过四道门槛：逐张量一致、峰值内存不高于 legacy、全部 pipeline 能只建结构、生命周期（共享、崩溃、睡眠、启动失败）都要收得干净。用 `diffusion-weight-stack` 做总开关，legacy 默认保留到门槛通过，切换后还要再留一个版本才删旧实现。

- 最终形态是 Host 内存一份全量权重、各 rank 内存映射共享，显存按层 / 按块流水加载。Loader 与 Offloader 本身在 CPU 侧，但会做 GPU 上的量化或搬运；layer-wise 常见「一边算、一边搬」。TP 不必保留全量权重，复制式并行才会。Transport 在 layer-wise / DLO（all-gather）之间按互联质量选，不要默认 all-gather 一定更快。内存较小的机器要防加载峰值。VAE / 编码器也应纳入同一套加载路径。认领 RFC 时单卡跑通也算完成，直接在 RFC 下说明机器和能做的任务即可。

## 本期重点回顾


1. 重构把 Diffusion 权重管理收成 Loader（读、变换、写入）、HWM（Host 存储与同机共享 / 分片）和 Offloader（驻留规划与搬运）三块；已有 HWR 包保持独立。
2. 模型必须声明组件结构；启动是带资源准入的事务。
3. Offload 策略由 Unit、Trigger、Transport 组合，覆盖整组件切换和块环预取。
4. 同机共享目标是一份只读权重；重复块可按 rank 分摊后再 AllGather。
5. 用 `diffusion-weight-stack` 在 legacy / unified 之间切换，通过输出、内存、迁移和生命周期四类证据后再改默认并删除旧实现。
