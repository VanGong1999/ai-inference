# 第 14 期：Diffusion 模型也能 continuous batching？vLLM-Omni 中的 Diffusion CB 详解

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十四）：Diffusion模型也能continuous batching？！vLLM-Omni中的Diffusion CB详解** |
| 课件标题 | vLLM-Omni：Diffusion 批处理。副标题：DiffusionEngine 异步下发、batch 批处理 与 PiD |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 03 分 13 秒**（3793 秒） |
| 上传日期 | **2026 年 8 月 22 日**（Asia/Shanghai）；课件内日期同为 2026-08-22 |
| 链接 | https://www.bilibili.com/video/BV189816ZE9C |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1C6PPfNhHgt0ehIO4v5AW7G2OAeRtYRoK)。16 页，已复制为 `slides/14_ppt_01.jpg`–`16.jpg`。 |
| 主讲 | **付挺**（视频简介 @Huawei，课件署名 @Semmer2）；**吴家圳**（视频简介 @厦门大学；课件写作「吴佳圳」@asukaqaq-s）；**孙德森**（@UWaterloo / Meta Intern，课件署名 @desenSunUBW） |
| 主持 | **汪志鹏** |

## 字幕与课堂情况

- 本笔记对照 **官方 16 页课件** 和 **SenseVoice 转写**（`raw/transcripts/14_BV189816ZE9C.json`，1500 段，20:38 CST 落盘）整理。专有名词已按课件纠正（DCB、DiffusionEngine、InputBatch、PiD、MixFusion、Qwen-Image 等）；转写含糊处会标明，不编造原话。
- 主讲三位：**付挺**（华为，Git 名 Semmer2，口播「付婷」）、**孙德森**（滑铁卢大学在读博士，当时在 Meta 实习）、**吴家圳**（厦门大学；课件也写作吴佳圳，Git 口播「阿斯卡 QQ」即 asukaqaq-s；当时在视频生成相关组实习，转写有「智杰 / C 档」，确切公司名不确定）。主持是 **汪志鹏**。
- 官方第 7 页「03 异构组 batch」几乎只是章节扉页。这一段的原理按口播补全，不另外引用课件上没有的公式或未说出的数字。

## 这一讲先要认识的术语

- **DCB（Diffusion Continuous Batching）**：把连续批处理应用到 Diffusion / DiT 生成。不同请求在不同时刻到达、可以处于不同 denoising step，只要 shape 和 CFG 等兼容，就可以组进同一个 batch。
- **DiffusionEngine**：vLLM-Omni 里负责异步接请求、调度步进和回传结果的引擎；主循环在课件里叫 `DiffusionEngine_busy_loop`。
- **RequestState / InputBatch**：每个请求独立保存多 step 所需状态；组 batch 时再构造 padding 与 attention mask 等元数据。
- **PiD**：相对完整 VAE decode 的一条提前结束 / 轻量解码路径，用来降低时延和显存，并支持把小 shape 的生成上采样到更高分辨率。课件里对应 RFC issue **#5281**。
- **CFG**：Classifier-Free Guidance。课件把「相同 shape、相同 CFG」作为 Scheduler 挑选兼容请求的条件之一。

![标题页](../slides/14_ppt_01.webp)

*官方课件第 1 页。*

![目录](../slides/14_ppt_02.webp)

*官方课件第 2 页。六段：异步请求下发 → 如何组 batch → 异构组 batch → 性能收益分析 → PiD → 未来思考。*

开场三位老师自我介绍后，付挺说明今天分六块：异步请求下发（工程准备）、如何组 batch、异构组 batch、组完后的性能分析，以及额外的 **PiD**，最后是未来思考。`[0:00:00]`–`[0:03:00]`

---

## 第 1 章 异步请求下发 `[0:00:00]` – `[0:09:24]`

动机写在后面组 batch 那一页，但先要解决的是接口问题：**原有的 execute model 接口会阻塞新请求加入，错过组 batch 时机，导致利用率低。** 设计改成：Engine 异步接受请求；Scheduler 感知兼容性、挑选同构请求；Worker 管理请求状态、保证多 step 一致，并建立组批元数据 InputBatch，再实际 forward。

口播把第一步说得更直白。vLLM 小课堂以前也讲过请求下发：上层 frontend 拉起服务、解析请求，不同请求在各 stage 之间入队，再交给 AR 或 diffusion 等 stage。改造之前，请求到了 diffusion stage 是 **按整个 request 同步** 下发到后端 worker 的，一次处理不了多个请求，后面的批处理也就无从谈起。所以要先把 DiffusionEngine 这一层改成异步，粒度从「一个请求」改成 **一次降噪 step**。`[0:03:00]`–`[0:04:24]`

![异步请求下发流程](../slides/14_ppt_03.webp)

*官方课件第 3 页。五列：客户端线程、DiffusionEngine_busy_loop、StepScheduler、Executor → Worker、DiffusionModelRunner。*

主路径可以按这个顺序读：

1. 客户端 `add_request(req)`（可带 `notify_all`）进入 `DiffusionEngine_busy_loop`。
2. 引擎把请求交给 `StepScheduler.add_request`：校验 `total_steps`，记下 `_StepProgress(current, total)`，请求进入 **waiting**。
3. 每轮（被条件变量唤醒）调用 `schedule()`。规则是：**running 全部保留**；waiting 队列若与 running 采样键相同则入批，否则 **break**。然后得到 `scheduled_new / scheduled_cached / finished_ids / kv_prefetch_job`。
4. `execute_fn = executor.execute_step`，Worker 侧走 `collective_rpc("execute_stepwise", exec_all_ranks=True)`，`DiffusionModelRunner` 返回 `BatchRunnerOutput`（每个请求一步的结果）。
5. 引擎 `update_from_output`：用 `step_index` 推进 progress；`finished / aborted / error` 则终结。`finished_req_ids` 由 Scheduler 收回。
6. `emit_outputs`：终 chunk 走 `finalize`；非终 chunk（流式）也放进请求流。客户端从 `_out_streams` 取 `step_streaming`，再 `postprocess_output`。

也就是说，请求被接收之后立刻可以进入调度循环，不必等上一个完整生成结束。

口播对应同一条路径：上层客户端线程把请求送到 DiffusionEngine；以前是引擎处理完再回给上一层，现在先放到 `StepScheduler` 里，里面有 running / waiting，由调度把符合条件的请求合成一批，再做批处理准备、在请求或 tensor 维上拼接，送到后端。这是一个循环：每发完一步，就以一个降噪 step 的时间为粒度回到上一层判断——中间可以加入新请求、终止某些请求，或把已经推理完的请求直接返回。`[0:04:28]`–`[0:06:23]`

![异步下发实现细节](../slides/14_ppt_04.webp)

*官方课件第 4 页。左侧是 `stage_diffusion` 的入口，右侧是 `DiffusionEngine main_thread` 作为 Producer。*

实现上，`stage_diffusion` 的 `_dispatch_request` / `_process_request` / `_process_streaming_request` 会进入引擎的 `step_streaming`。引擎初始化时会 `_init_executor`、`_init_scheduler`、`_init_runtime_state`，并准备好 `self._rpc_lock`（`threading.RLock`）、`self._cv`（`threading.Condition`）和 `self._init_lock`（`asyncio.Lock`）。后台循环由 `_check_and_start_background_loop` 启动：在 `asyncio` 循环里起一个 `threading.Thread` 跑 worker。向引擎提交请求走 `_add_prepared_request`：在 condition 保护下把请求交给 `self.scheduler.add_request`，并为该 `request_id` 建一个 `asyncio.Queue` 放到 `self._out_streams`，再 `notify_all`。取结果是 `get_output_stream`：`await queue.get()`，直到 `output.finished`。这样客户端拿到的是一个按请求拆开的异步输出流。

口播把生产者和消费者拆开：引擎初始化时准备好条件变量等异步变量；第一次收请求会进一个 check / 启动函数，把队列读写用的异步变量准备好，再 `add_request`。生产者这边 **只负责添加请求和等待结果**，加入之后不再同步等这个请求全部处理完。另外有一个 busy loop 线程，循环判断有没有可以调度的请求：有就送到后端执行，没有就继续读；为了不浪费 CPU，这里有休眠和唤醒。调用 `schedule` 时，会判断当前是否还有空闲资源，以及等待队列里的请求能不能和已经在跑的请求组成一批；可以的话先放进 scheduled 请求再返回。底层再去看队列里哪些已经推理完，真正的模型前向也是在这一层接上的。异步下发到这里结束，组 batch 的细节交给吴家圳讲。中间还遇到过共享屏幕的小插曲。`[0:06:24]`–`[0:09:48]`

---

## 第 2 章 如何组 batch `[0:09:24]` – `[0:18:28]`

![动态组批](../slides/14_ppt_05.webp)

*官方课件第 5 页。请求在不同时刻到达，结果也可以乱序返回。*

时间线上，t0–t3 分别到达 Request A / C / B / D。`async_add_request()` 独立接受每个请求，并立刻为它创建 Future。Scheduler 跨这些异步到达，挑选兼容请求——页上的例子条件是 **same shape、same CFG**——组成下一批（例子里选了 A、C、D）。Worker 的 state manager / batch builder 维护每个请求的生命周期：`waiting → scheduled → running → finished`，并构造 `InputBatch`。真正执行走 `ModelRunner / execute_stepwise()`，一步一步推进；请求结束就立刻 resolve 对应 Future。例子里 Result C / A / D / B 分别在 t4.2 / t5.1 / t6.3 / t7.8 返回，允许 **out-of-order**。

性能逻辑被写成一条链：Async arrival → dynamic batching → 有效的 DiT batch 变大 → GPU 利用率 / MFU 提高 → 吞吐更高、时延更低。CPU 组批开销可以忽略：课件写 **`make_batch` < 1 ms，而 `execute_stepwise` ≈ 1000–1200 ms**。页上还强调：不同 step 但是同 shape，也可以组在一起。

吴家圳补充：请求是异步到达的，可以随时加新请求，并为每个请求立刻创建 Future，在应用侧等待结果。Scheduler 从 waiting 里挑哪些可以组批——一开始实现的是 **同分辨率** 组批，也考虑了一些优先级。挑出来发给 worker 的那一批，通常就表示 **一定能组在一起**；worker 再做 padding 和元数据准备。Step manager 按 step 粒度执行并保存每个 step 的请求信息；InputBatch 负责算出这批的 metadata，例如位置、CFG、输入 embedding。原来按整个请求执行会阻塞，错过组批时机、利用率低；拆成 step 后，每一步都能检查能不能再拼进新请求。返回也是异步的：哪个请求的全部 timestep 先算完，就先返回。InputBatch 会带来一些 CPU 开销，当时 profile 下来 **小于 1 毫秒**，和 GPU 上一步 1 秒多的计算相比很小。当时还没有做（编码 / 解码或 PD 一类的）分离，某些阶段 GPU 利用率不足，一步里仍可能有空转：通常先给第一步的请求做 encode，再统一准备元数据和 InputBatch，走 DiT forward，然后给每个请求单独推进 scheduler 的 timestep，并保存 latent 供后续 step 用。`[0:09:48]`–`[0:14:38]`

![组 batch 的关键数据结构](../slides/14_ppt_06.webp)

*官方课件第 6 页。*

先回答「为什么能组 batch」：

1. **不同 step 进度**：timestep 是请求级状态，和 forward 本身无关，所以不同 denoising 进度的请求可以进同一批。
2. **不同 text 长度**：pad 到 Tmax，用 mask 标识有效位置。
3. **不同 img 长度**：课件把这条标成未来工作，可以通过 pack / varlen attention 解决。口播也说，当时主要考虑文生图，文本不同长度用 padding 和 mask 解决，图像长度按同分辨率固定；未来可以用 pack / varlen 处理不同文本长度和不同图像长度。

为此需要两套状态：

- **RequestState**：每个请求独立保存多 step 执行所需的状态（图里用请求 A、B 各自的 image token + text token 序列示意）。
- **组 batch metadata**：为了把不同请求叠在一起，要构造 padding / attention mask。线性计算按 `[B, S, H]`，图像和文本可以走各自的 linear，再 pad 到 TMax；输入写作 `[B，Tm + img，H]`，Mask 分成 `mask_T` 与 `mask_Img`。

---

## 第 3 章 异构组 batch（MixFusion） `[0:18:28]` – `[0:23:56]`

![异构组 batch 章节页](../slides/14_ppt_07.webp)

*官方课件第 7 页。导出结果几乎只有章节标题「03 异构组 batch」，没有原理图或公式。*

这一段由 **孙德森** 主讲。他说这是自己当年一篇关于 **混合分辨率组批** 的论文工作（口播为今年的 POPP，确切会议名不完全清楚）。后面的 PiD 也相关：可以先用小分辨率生成，再拉到大分辨率；日常请求里也确实会同时到来不同分辨率。

vLLM 此前一种做法，是把小的请求 **pad** 到和大的一样，比如把 768×768 pad 成 1024×1024 再和别的请求组在一起，会浪费计算。若不想 pad，shape 对不上，就只能串行执行。更直接的办法，是把不同分辨率的图切成 **等长的 chunk / patch**，等长的块就可以组到一起。例如三个请求 shape 不同，本来只能顺序执行；把每个请求都切成 256×768 这样的块，降噪过程中分别处理这些块，最后再把对应 patch 合并，得到三张完整的图。`[0:18:43]`–`[0:21:08]`

直播间问：跨请求组批，KV cache 会不会带来显存压力？他解释：以往不少 diffusion 模型并没有 KV；现在一些生成和理解统一的模型（口播举了「混」字开头的例子，确切型号不确定）主干里也会有 cache / KV。这部分社区还在做，最近有不少 KV 管理相关的 PR，后面会让它工作起来。又有人问 **VAE decode 是不是串行的**。当时还是串行的，后面会分离出去；VAE decode 相对没那么重，分离后可以走 AR 一侧的接口，再做组批。`[0:21:08]`–`[0:22:12]`

切成 chunk 之后，能同时跑的算子更多，利用率可以上去。他们整理过 DiT 里哪些算子切开完全不影响精度，哪些必须和同一请求里的其他 token 交互。结论是：在 DiT 里，**只有 self-attention 需要和其他 token 交互**；线性层、element-wise、normalization 都是 token 对自己做运算，切多细逻辑都一样。所以只要在 self-attention 这一步做特殊处理，就可以在保精度的前提下把它们拼成一批。`[0:22:12]`–`[0:24:08]`

他当时的实现比较朴素：attention 是 O(n²)，其他是 O(n)，attention 更吃 GPU，于是 **在 attention 前先把请求恢复成完整 shape，算完再切回去**。怎么选切分大小：对所有高和宽求一次 **最大公因数**，再按这个 GCD 去切，切完的小块拼在一起，需要时再按分辨率恢复。论文里还有更简单的做法：前两个请求分辨率相同就先拼在一起跑，第三个不同就单独跑——实现简单，性能也不会掉得很厉害，加速主要来自其他算子组成更大的 batch。这项工作做得比较早（约 2023–2024 年），实验用的是 **SD1 和 SD3**；越大（或对 DiT）收益越高。后来 FlashAttention 提供了 **varlen**：通过 varlen mask 指定 Q / K / V 该和哪些 token 交互，就可以避免「恢复再切开」。`[0:24:08]`–`[0:27:30]`

---

## 第 4 章 DCB 的性能收益 `[0:23:56]` – `[0:39:37]`

目录里这一段还包含「ChunkBatch 与性能概览」。课件从第 8 页起进入 Qwen-Image 上 DCB 与非 DCB 的对比；**ChunkBatch** 对应的就是上一章口播里按 chunk / patch 做的混合分辨率组批，没有单独再出一页同名课件。

![Qwen-Image 组批性能](../slides/14_ppt_08.webp)

*官方课件第 8 页。图分 1024×1024 与 512×512 两组分辨率。*

非组 batch（non-DCB）时，推理 E2E 时延近似 **线性增长**，吞吐大约 **0.1115 req/s**，并不随请求数增加而明显变化。组 batch（DCB）的增长不是线性的：吞吐随 concurrency 增加而增加，但在 **concurrency > 5** 之后趋于平缓。

口播先回答了一个好问题：一般模型已经是 compute-bound，组批的收益从哪来？付挺说，他们第一步是在 **Qwen-Image** 上支持这个特性，再做性能分析。典型的 1024×1024、用昇腾 A3 单卡时，不开组批，时延几乎随请求数线性增长；开了之后曲线放缓，但仍然大致成正比，**1024 下提升并不高**。换成吞吐看，不开组批是一条平线；开了之后 concurrency 从 1 到 2，大约从 0.0127 到 0.0131，之后基本是波动，可以当成误差。1024 确实偏计算打满。于是他们改测 **512×512**：不开组批仍是斜线，开了之后斜率明显下降；吞吐随 concurrency 从 1 到 8 稳步上升，从 **0.1115 到大约 0.2**，大约提升 **45%** 左右。也就是：**分辨率越小、算子越没打满，组批越划算。** `[0:27:30]`–`[0:31:20]`

![三块性能分析](../slides/14_ppt_09.webp)

*官方课件第 9 页。标注为 Qwen-Image A3 单卡，课件写作 size=512×152；上一页同时给出 1024×1024 与 512×512。*

三块结论：

1. **E2E Latency and Throughput**。Non-DCB：时延随请求数线性上升，吞吐约 0.1115 req/s。DCB：吞吐随并发上升，但 concurrency 超过 5 后出现平台。
2. **Operator Dispatch Optimization**。DCB 模式下算子调用次数保持稳定（与 `non-DCB_1` 相近）。**BS=8** 时，E2E 时延从 **72 s 降到 38 s，减少 33 s**；其中 top 3 算子的 CPU dispatch 开销被砍掉 **11 s，约占全部收益的 34%**。图例里的算子包括 `aclnnAddmm`、`aclnnMul`、`aclnnFA`。
3. **NPU Compute Utilization**。DCB 的累计 NPU 执行时间明显低于 non-DCB 那种线性累加。随着并发上升，top 3 算子的硬件利用率显著提高；与吞吐轨迹一致，**concurrency 超过 5 后趋于饱和**，部分关键算子（例如 `aclnnFA`）甚至会略有下降。图中还出现了 `aclnnFlashAttentionScore`。

工程含义是：DCB 的收益既来自更大的有效 batch 提高了算子利用率，也来自 **CPU dispatch 次数不再随并发线性爆炸**。平台出现在 concurrency>5，说明再堆请求并不能无限吃满这张卡。

---

## 第 5 章 PiD：结构、效果和应用 `[0:39:37]` – `[0:53:43]`

![Diffusion 模型结构与提前结束](../slides/14_ppt_10.webp)

*官方课件第 10 页。*

常规路径是 VAE encode → 潜空间里的 Diffusion / Denoising U-Net（带 cross-attention、skip、concat 等）→ VAE decode。页上把一条支路标成 **PiD，提前结束**：不一定走完整的 VAE decode，而是从潜空间（或像素空间中的中间表示）提前接到 PiD 路径。图中同时标出了 Pixel Space 的解码器 D、Latent Space 的编码 / 扩散过程，以及 Conditioning（Semantic Map、Text、Representations、Images）。

![PiD 结构](../slides/14_ppt_11.webp)

*官方课件第 11 页。图注较密，下面按图上模块整理；个别尺寸数字若口播有校正，以转写为准。*

结构大致分三块：

1. **输入与条件编码**。文本 prompt 经文本模型得到文本 token（图上写到 Gemma-2 2B 系列，形状示意为 `(B, 300, 2304)`）。图像 latent `z` 来自 VAE / DINOv2 / SigLIP 等。噪声水平 σ 作为标量条件；还有一张噪声图像，尺度与目标分辨率相关。带噪 latent 写成 `ẑσ = (1-σ)z + σz` 这一类插值（符号以课件为准）。
2. **latent 与条件匹配**。先做空间对齐（Resize → patch 网格），再经 Conv / SiLU 和一组 ResBlock（图上为 4× ResBlock，GN-SiLU-Conv3×3），以及线性头（图上有 7× Linear，512→1536，零初始化）得到特征。
3. **主干（图上写作 PixelDiT）**。Patchify 后进入一组 patch token，再用 TimestepConditioner 得到 adaLN 时间调制。门控注入每 2 块做一次，形式接近 `h ← h + g·h_t`，`g = sigmoid(Linear([h, t]) - α)`，σ 会进入每个门控。

细节尺寸以原图为准；这里只保留课件已经画出的模块关系。

口播把动机说成：组批的收益主要出现在小分辨率，那是不是就不能生成高清图了？不一定，这就是 **PiD** 的方向。典型 diffusion 是输入进来、潜空间降噪、再 decode 出去；PiD 替换的是最后这段 decode，甚至不必等到最后一步，可以把第 N-2、N-4、N-6 步的结果送进 PiD，直接出一张高清图。结构上它有三个主要输入：主模型的 latent（可以是降噪完的，也可以是中途结束的）、文本输入，以及一张 **目标分辨率的噪声图**。例如主模型跑 512×512，目标可以是 4 倍或 8 倍，即 2048×2048。中间有一个 **条件适配器**，可以看成翻译器，帮 PiD 读懂主模型的 latent——它和主模型相关，有点像投机解码里的 Drafter；适配之后的 PiD 主干则和主模型解耦。主干用交叉注意力，在目标分辨率上生成和参考内容、结构一致的图，并从文本 embedding 里补上小图没有的细节。可以把主干理解成「超分模型的 diffusion 版本」，以小生大。若要训练，最主要训的是这个条件适配器；他们自己没有做训练部分，论文里有方法，感兴趣可以去看。汪志鹏也问过有没有更方便的工具来训这个模型。`[0:39:36]`–`[0:43:54]`

![2K 效果：时延、显存与质量](../slides/14_ppt_12.webp)

*官方课件第 12 页。分辨率 2048，对应 RFC issue #5281。*

柱状图给出的绝对数字是：

- **显存**：VAE decode **16.84 GB**，PiD **11.53 GB**，PiD(compile) **9.07 GB**。
- **时延**：single step 从 **1.893 s 降到 0.115 s**（图上标注 **-93.9%**）；Decode 从 **2.86 s 降到 1.76 s**（标注 **-38.4%**）；E2E 从 **98 s 降到 8 s**（标注 **-91.8%**）。课件标题把这三项百分数写作 Latency / Memory / 第三项，其中 **-38.4% 在图上同时标在 Decode 时延箭头上**；显存的绝对数字以柱状图为准。

2K 质量对比（Quality – Ori 2K vs PiD 2K）：

| Method | MUSIQ ↑ | NIQE ↓ | MANIQA ↑ | Q-Align ↑ |
| --- | ---: | ---: | ---: | ---: |
| **PiD** | **68.8382** | **4.1360** | **0.5278** | **0.8657** |
| VAE | 65.9207 | 5.1088 | 0.4881 | 0.7885 |

在这张表上，PiD 的四个质量指标都不低于对照的 VAE 路径。

口播按同一组数字讲：以 2048 图片为例，加上 PiD 后显存大约从 16 GB 降到 11 GB，再 compile 还能再省约 3 GB。输入只有 512，单步计算大约是原来的 1/8，这一段能有 **90% 多** 的时延下降；decode 换成 PiD 里的小模块后，降幅没那么大（大约三十多个百分点），但端到端在 2048 单请求上仍然非常可观。这么大的加速通常不是无损的，所以他们用论文里的质量指标做了量化：和 VAE 路径 **互有胜负**，至少从图片质量上看不分上下，不能简单说谁更像原图。`[0:43:54]`–`[0:45:42]`

![2K 图片生成示意](../slides/14_ppt_13.webp)

*官方课件第 13 页。左右对比 PiD 与 VAE.decode 的生成结果。*

![PiD 的三个应用场景](../slides/14_ppt_14.webp)

*官方课件第 14 页。*

1. **EDGE INFER（边侧受限硬件）**：在 24 GB / 48 GB 这类小显存单卡上做图片生成。
2. **SERVER BATCHING INFER**：用小 shape 组 batch 提高 MFU，再叠加 PiD；既能拿到小 shape 下的性能，生成效果也未明显下降。
3. **HIGH RESOLUTION GENERATION**：利用 PiD 的 **4× 和 8× 上采样**，生成超高分辨率图片。口播补充：有的生图模型原生最高只到 2K 或 4K，愿意的话还可以再做 4 倍或 8 倍上采样，生成主模型原本不支持的分辨率。

现场对着对比图看效果。汪志鹏先觉得左边更好，付挺揭晓左边其实是 PiD。海滩、狗等几组对比是随便挑的，不是特意选的：有的更真实，有的更讨喜，有的连接处不好，有的虚化或质感更好，有的更像手机过曝。不能说哪边绝对更好，各有千秋。最后一张里，原始 VAE 路径的字也未必生成得有意义，这和主模型能力、以及训练时的目标分辨率都有关系——很多模型虽然号称多分辨率，其实仍有推荐分辨率，超过或低于它，数据覆盖往往不完整，表现就不是最佳。`[0:45:42]`–`[0:48:09]`

---

## 第 6 章 未来思考与问答 `[0:53:43]` – `[1:03:13]`

![未来思考](../slides/14_ppt_15.webp)

*官方课件第 15 页。三个场景。*

- **场景一：组 batch 叠加 PiD**。在取得小 shape 组 batch 收益的同时，用 PiD 的非对称解码输出高质量的大 shape 图片。
- **场景二：分图场景叠加分桶**。生图序列长度相对固定，同构组 batch 往往就够用；可以给每个实例亲和调度某种分辨率，提高组 batch 空间。
- **场景三：offloading 优化**。开源 MoE 生视频模型是未来趋势，例子点名 **magi2**。在消费显卡上推理时，组 batch 可以均摊请求的 offload 成本，盖过 H2D 开销。针对生视频序列长度更复杂的情况，可以使用 **varlen attention pack** 执行变长序列。

![结束页](../slides/14_ppt_16.webp)

*官方课件第 16 页。Thank you. Questions & Discussion。*

性能分析讲完后，现场已经积了不少问题，先按口播记在这里，再进入 PiD；后半场还有一轮集中问答。

**有人在某平台上尝试组批，额外开销比组批收益还大。**  
付挺觉得主要是 CPU 开销，组批后还要有一套判断和退出机制。另外社区里也有先例：FlashAttention 有两套接口，组批时其中一套可能在算子内部的数据准备上比较奇怪，换成另外一套（口播为 touch / 另一接口）就回到正常收益。可以去看社区相关 issue。`[0:33:48]`–`[0:35:15]`

**T2V 场景里某些层占比很低，收益是不是也很低？**  
视频生成本身计算量更大，而且当时还没有正式支持 T2V 模型，需要按模型逐个分析。如果 attention 占比最大、中间层很小，而 attention 计算量本身又很大，收益可能就不那么可观。他们在另一个已支持组批、本身比较大的模型上测过：正常分辨率甚至可能出现 **轻微劣化**，只有小分辨率才会略有提升。所以对 T2V，正常生成分辨率下提升可能没那么高，出现轻微劣化也正常。`[0:35:15]`–`[0:36:14]`

**图是用什么卡跑的，能分享配置吗？这不是 GPU 利用率已经很高了吗？**  
因为测的是比较小的模型，用的是 **昇腾 A3 单卡、单 die**（口播「生成 / 昇腾 A3」）。他印象里单 die 算力大约是一个很高的 TFLOPS 数字（转写为 DF16280T，确切标称以硬件规格为准），内存约 **64 GB**。部署后分别用 batch / 并发 1 到 8，测 1024 和 512 的 E2E，并统计算子耗时。`[0:36:14]`–`[0:37:41]`

**在 step 之间插入调度，是不是一个好的优化方向？**  
一方面，就是要在不同 step 之间判断新请求要不要调度进来组批。另一方面，这也和吴家圳他们实现的 **中断** 有关：以前按整个 request 返回，一个 diffusion 请求往往很长时间，中途没法停；改成按中间 step 返回后，既可以和其他请求交错，也能接收框架的中断消息，把被中断的请求从队列里剔除。性能上，step 之间这些操作影响比较小，吴家圳前面也说过是毫秒级；视频生成在 GPU 上的时间很长，CPU 占比并不大。`[0:37:41]`–`[0:38:39]`

有人问来晚了有没有回放。每周直播都会有回放，PPT 也会传到回放下面的评论区，建议关注频道。`[0:38:39]`–`[0:39:36]`

---

### 收尾集中问答 `[0:52:36]` – `[1:03:13]`

**连续批处理已经支持了吗？某个 flow 模型能不能在上面用？**  
他们马上会对某一代模型做比较集中的优化（口播为「3」）。当时它的 **flow 部分还不支持**，请求一多，flow 段完全是串行的，后面会让它也能组批。有同学问 TPS 的 flow 为什么不能直接用 continuous batching。汪志鹏说，如果走框架里的 API、用它的 scheduler 去调度，是可以用的；若自己包进去、没用框架的调度，自然就支持不了。`[0:48:10]`–`[0:48:39]`，`[0:53:05]`–`[0:53:35]`

**PiD 模型有多大，能不能也做并行 / 组批？**  
PiD 很小，主干加上文本模型大概 **不到 3B**。组批有没有收益他不确定：因为它是在 **目标分辨率** 上做降噪，不在 latent 空间，这一步再组批，显存可能会爆，需要再评估。`[0:53:35]`–`[0:54:30]`

**PiD 能生成视频吗？**  
这是一个方向。这个模型相对新，口播说是英伟达在 5 月提出的。很多视频生成模型里已经有类似行为：先在小分辨率 / latent 上降噪，再做从小分辨率到大分辨率的扩散。能不能支持，要看能否迁移过去，以及视频模型里是不是已经有组件在承担同样的工作。付挺认为后面应该会支持生视频。`[0:54:30]`–`[0:55:30]`，`[0:56:30]`–`[0:56:59]`

**对 TTS 模型做连续批处理，首包响应时间怎么保证？**  
汪志鹏觉得首先得走分窗 / 分 chunk。开了之后，整体时延往往已经比单请求好。TTS 传过来的长度非常不固定，但若做了 chunk transfer，chunk 之间长度可以比较一致，也许只需在尾部做一些 padding，反而比较适合组批，而不一定要走水平方向的 varlen attention。`[0:55:30]`–`[0:56:59]`

**和 vLLM 已有的连续批处理，是不是差别只在 encode / decode？**  
这两套其实可以一起用：很多模型是分 stage 的，自回归部分仍走原来的 continuous batching，后面若接的是 DiT，再走这一套。两者并不完全一样：DiT 是不同请求在 step 之间组批；vLLM 里更像 token 级调度，先把（prefill）放进去，再往里填，凑成一次计算。`[0:56:59]`–`[0:57:58]`

**异构组批是不是在同构基础上加 padding 实现的？**  
不是那么简单，改动会比较多，后面会改成按序列 token 来调度，padding 也计划改掉。FlashAttention 的 varlen 版本有可能比传统接口慢大约 **10%**，同分辨率时要不要启用这个接口，会做选择；线性层则不应再走 padding。Padding 的好处是代码简单；若改成 varlen / 水平形式，位置编码往往要动很多，代码复杂度会上一个量级。直接按 batch 维拼再 padding，代码简单，但一般会有计算浪费。以前主要考虑生图；视频还要考虑时长，变化更大，padding 或打包会更有必要，只是工程更复杂。汪志鹏说自己以前有过类似 PR，因为太复杂一直没合进去；做 TTS 时考虑 varlen，也发现太复杂。`[0:57:59]`–`[1:00:29]`

**异构组批和同构组批，收益差别主要在哪？**  
孙德森说，主要还是看总共要处理的 **token 数 / shape**。数量级差不多，总差距不会特别大。他那种切分在 self-attention 前恢复原形状，代码改动相对小，也不只支持 FlashAttention；最多是 self-attention 自己的收益稍小一点。付挺前面也说，attention 本身从组批拿到的相对收益比较小。总体看总 token 数，额外开销相对不是特别大。`[1:00:59]`–`[1:02:21]`

没有更多问题。汪志鹏感谢三位老师，稍后上传回放，请给回放一键三连，也可以分享给同事；每周六上午同一时间（这一期口播为 **上午 10 点**）还有技术分享，记得给频道点关注。`[1:02:26]`–`[1:03:13]`

---

## 本期工程经验

- Diffusion 要做 continuous batching，先把 **同步、会阻塞新请求的 execute 接口**改成异步下发：请求一到就建 Future / 输出队列，Scheduler 每一步只挑兼容请求，结果允许乱序返回。否则还没等到组批，GPU 已经空转了。
- 组批能不能成立，关键在于 **timestep 是请求级状态，不必和 forward 绑死**。不同 denoising 进度、不同文本长度都可以进同一批（文本 pad 到 Tmax 再 mask）。不同图像长度当时还没完全打通，课件把它留给 pack / varlen attention。
- 兼容性至少要看 **shape 和 CFG**。页上的调度规则还写了：running 全部保留，waiting 只有采样键相同才继续入批，否则 break——这是为了不要把已经在跑的 micro-batch 打散。
- 组批的 CPU 开销（`make_batch` < 1 ms）远小于一步 Diffusion（`execute_stepwise` 约 1.0–1.2 s），所以调度本身不是瓶颈。真正的收益来自更大的有效 DiT batch，以及 **算子 dispatch 次数不再随并发线性增长**。Qwen-Image A3、BS=8 时，E2E 从 72 s 降到 38 s，其中 11 s（约 34%）来自 top 3 算子的 CPU dispatch。
- 并发不是越大越好。这组实验里 **concurrency > 5 后吞吐趋平**，部分关键算子（如 `aclnnFA`）利用率甚至略降。要把平台当成硬件和算子饱和的信号，而不是继续加请求。
- 高质量、高分辨率不一定要走完整 VAE decode。PiD 在 2K 上把 single step / E2E 时延大幅打下来，显存从 16.84 GB 降到 11.53 GB（compile 后 9.07 GB），质量表上的 MUSIQ / NIQE / MANIQA / Q-Align 也不低于 VAE 对照。边侧小显存、服务器上「小 shape 组 batch + PiD」、以及 4× / 8× 超分，是三条已经写在课件里的用法。
- 后面若要做 MoE 生视频（如 magi2）或消费卡 offload，组 batch 还可以用来均摊 H2D；变长序列则要准备 varlen attention pack。吴家圳补充：生图场景里几个固定分辨率做亲和调度往往就够用；消费卡（例如提到 5090 与 MXFP4）上，480P 一类小分辨率很常见，H3 一类模型也会先跑 720P 再把 latent 交给更高分辨率，这些低分辨率阶段都适合用组批抬吞吐。
- **组批不是在已经 compute-bound 的大分辨率上万能加速。** 1024 上收益很薄，512 上更明显；T2V 或大模型在正常分辨率下甚至可能轻微劣化。异构组批的核心，是按等长 chunk 切开，只在 self-attention 做特殊处理（或先恢复完整 shape）；VAE decode 当时仍是串行的。
- 按 step 返回，既是为了插入新请求，也是为了支持中断：以前一个长请求跑完才能停。CPU 调度是毫秒级，相对 GPU 上很长的 diffusion step，通常不是瓶颈。

## 本期重点回顾

1. vLLM-Omni 的 DiffusionEngine 用异步 `add_request`、StepScheduler 和 `execute_stepwise` 实现请求级的连续步进，结果可以乱序返回。
2. **DCB** 让不同到达时间、不同 step 但兼容的请求组成更大的 DiT batch；在 Qwen-Image 上，non-DCB 吞吐大约 0.1115 req/s，DCB 随并发上升并在 concurrency>5 后趋平；BS=8 时 E2E 从 72 s 降到 38 s。
3. 组批依赖 RequestState 与 InputBatch 的 padding / mask；文本可变长已支持，图像可变长仍是后续工作。
4. **PiD** 提供一条相对 VAE decode 的提前结束 / 轻量解码路径（RFC #5281），在 2048 分辨率上显著降低时延和显存，质量指标不低于对照。
5. 异构组批（口播中的混合分辨率 / ChunkBatch）按等长 chunk 切开再组，DiT 里主要只对 self-attention 做特殊处理；第 7 页课件几乎是空白扉页，细节以口播为准。现场问答已按转写写入正文。
