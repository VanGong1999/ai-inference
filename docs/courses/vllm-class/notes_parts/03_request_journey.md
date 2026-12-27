# 第 3 期：一个 Request 的完整旅程

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（三）：一个Request的完整旅程** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 55 分 26 秒**（6926 秒） |
| 上传日期 | **2026 年 6 月 13 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1yrJH6pEFQ |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/19ev33HDcBC_1Cu5x78AjUWsZB33bJeox)（29 页）。标题：**vLLM Request 全生命周期 / 一个 Request 的完整旅程** |
| 主讲 | **温国鸿**：vLLM / Semantic Router 核心贡献者（视频简介原文）。开场自称当时是 **大三学生**，在仓库做了贡献后，在一家国内大模型公司做开源与引擎适配 |
| 主持 | **汪志鹏** |
| 核对基准 | 课件写明： **vLLM `releases/v0.20.0`**。封面还写了 `VLLM_USE_V2_MODEL_RUNNER=0`，GPU 主链路走 `v1/worker/gpu_model_runner.py`。第 28 页页脚对同一开关的表述看起来不完全一致，**跟课时请以 0.20.0 源码为准**。直播里主持人也提醒对这一版代码学习。 |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方 29 页课件核对类名、函数名、行号与图解。这一讲大量时间在 VS Code 里顺着调用栈往下点，转写对英文标识符很不稳定（OpenAI Serving、Renderer、EngineCore、ZMQ、MindIE 等经常被听错）。下文 **能在课件或屏幕上对上的标识符已改正**；无法确定处会标明。
- 时间戳为 `[时:分:秒]`。视频抽帧得到 482 张（去重偏松，同一页会反复出现），笔记 **只嵌入关键课件图**，并已把官方课件页复制到 `slides/03_ppt_XX.jpg`，与课堂投影内容一致、比带桌面边框的视频帧更清晰。
- 开场有对声音的确认。嘉宾先自我介绍，再说明动机。

## 这一讲先要认识的术语

- **三个进程**：**API Server**（FastAPI + Uvicorn，收 HTTP、做预处理、最后把结果流式返回）、**Engine Core**（CPU 上唯一的编排者，反复调用 `EngineCore.step()`）、**GPU Worker**（被 Core 驱使，不自己决定下一轮干什么）。
- **ZMQ IPC**：API 与 Core 之间的进程间通信。请求方向是 ROUTER → DEALER，输出方向是 PUSH → PULL。
- **11 个 Stage**：Stage 1–4 在 API 进程里把 HTTP 变成 `EngineCoreRequest`；Stage 5–9 是每一轮 `step()` 里的调度、执行、采样、状态更新；Stage 10–11 回到 API 做反分词和 SSE / JSON 返回。
- **三个并发循环**：每个请求自己的 `AsyncLLM.generate()`、API 侧后台 `output_handler`、Core 侧 `run_busy_loop()`。它们靠队列解耦，**`generate()` 并不直接读 ZMQ**。
- **ServingChat / ServingRender / Renderer / AsyncLLM**：API 侧四个关键参与者。前三个都在 API 进程内，**AsyncLLM 是通往 EngineCore 的客户端**。
- **InputBatch**：GPU 侧跨轮保留的批次状态。这是 vLLM 能低开销做 **continuous batching**（连续批处理：prefill 与 decode 混在同一批次）的原因之一。
- **grammar bitmask / 结构化输出**：用语法约束哪些 token 合法；bitmask 与 GPU forward 并行计算，以降低对吞吐的影响。
- **抢占（preemption）**：显存不够时，调度器 **抢走低优先级请求的 KV**，而不是让新请求排队干等。被抢占的请求回到 waiting。

---

## 开场：为什么要从「一条请求」看完全程 `[0:00:00]` – `[0:10:00]`

温国鸿说，自己最近也在社区仓库做贡献，并在一家国内大模型公司做开源相关工作，会大量涉及 vLLM、TensorRT-LLM（转写成 VLN / transform / H浪 / VN，按常见引擎名理解，**具体排列以他自己的口头列举为准**）等引擎适配。今天的主题来自他的学习经验：很多人会把 vLLM 整条调用栈当成「理所当然」，新人则往往先去看 **PagedAttention** 或各种很出名的大架构——那些已经有很多博客和论文。但只了解那些还不够，**还需要一个全局视野**，才能更好地在 vLLM 上 debug、做开发；哪怕是让 AI 帮忙写代码，自己也要有这张全局图。`[0:00:30]`–`[0:02:05]`

所以这一讲用 **request 的视角**，把一次推理 **从 HTTP 请求一直跑到返回给用户的最终结果** 走完。PD 分离、KV offloading 这类扩展，他认为最终都可以 **接在这条主干上再展开**。`[0:02:05]`–`[0:02:36]`

汪志鹏补充：自己以前在外面做贡献修 bug，会很自然地从 API 入口一点点 debug，当时感觉非常复杂，尤其是 **V0 切到 V1** 的那段时间——仓库里一度有两条代码，V1 又做了前后端分离，名词（如 LLM 与 AsyncLLM）还很像，容易困惑。到这次上课，大约已经过了一年。他确认这次用的代码是 **0.20.0**，直播间同学若要复现，可以对着这一版学。`[0:02:36]`–`[0:04:10]`

课件封面的一句话把范围说死了：

![课件封面：三个进程、11 个阶段、三个并发循环](../slides/03_ppt_01.webp)

*官方课件第 1 页（课堂亦投影此页）。从 HTTP 到达 API Server，到最终输出返回给用户——贯穿 **3 个进程、11 个阶段、3 个并发循环**。图例区分 API Server、Engine Core、GPU Worker、ZMQ IPC、Output。页脚为 v0.20.0 核对基准。*

建议读法写在议程页底部：**先建立进程边界 → 再看 Stage 1–4 请求怎么被解析 → 再理解 `step()` 四阶段 → 最后看 Stage 10–11 结果怎么回来。** 先有边界感，再进入调用栈细节。

议程四块是：① 全局概览（三进程、十一阶段、三循环）；② 请求进入 Stage 1–4（API 接收与解析、渲染与分词、多模态里 vLLM 与 HF Processor 的分工、经 InputProcessor + ZMQ 提交到引擎）；③ The Iteration Loop（`EngineCore.step()` 的四个 Phase：Schedule / Model Execution / Sample / State Update，以及 **为什么 Worker 不自主驱动**）；④ 输出返回与横切关注点（反分词、stop strings、SSE，以及结构化输出、spec decoding、abort、LoRA、DP/TP/PP）。

---

## 第 1 章 全局概览：三个进程、十一阶段、三个循环 `[约 0:05:00]` – `[0:12:00]`

### 三个进程，11 个阶段

![三个进程与 11 个阶段总图](../slides/03_ppt_04.webp)

*官方课件第 4 页。自上而下：*

1. **API Server**（FastAPI + Uvicorn）接收 HTTP：Stage **1** API 接收与解析 → **2** 渲染与分词 → **3** 多模态处理 → **4** 提交到引擎。
2. 经 **ZMQ IPC ROUTER → DEALER** 进入 **Engine Core**。Core 是 **唯一的编排者**，反复调用 `EngineCore.step()`（CPU）。其中 **P1 / S5** 是 Schedule（Scheduler + KV Cache 分配），**P4 / S9** 是 State Update（追加 token、检查停止、释放 KV）。
3. 经 `model_executor` 分发到 **GPU Worker**。课件写明：Worker **被 EngineCore 编排，不自主驱动**。这里是 **P2 / S6–7** 模型执行（tensor 构建 + forward pass），以及 **P3 / S8** 采样（grammar mask + GPU sampler）。
4. 结果经 **ZMQ IPC PUSH → PULL** 回到 API Server 的后台 output handler：Stage **10** 输出处理与反分词，**11** 流式返回 SSE / JSON。

底部绿条：**Phase 1–4（Stage 5–9）在每一次 `step()` 调用中顺序执行，每轮生成一个或多个 token，直到请求完成。**

### 三个并发循环，靠队列解耦

![三个循环与队列一览](../slides/03_ppt_05.webp)

*官方课件第 5 页。左侧三个循环，右侧是队列 / 缓冲表。*

- **Per-Request 循环**：`AsyncLLM.generate()` 里 `q.get_nowait()` 或 `await q.get()`，`yield RequestOutput`，直到 `finished=True`。
- **Output Handler 循环**：`_run_output_handler()` 里 `await get_output_async()`，再 `process_outputs()` 把一批输出分到各个 request 的 collector。
- **Engine Core 循环**：`run_busy_loop()` → `_process_input_queue()` → `_process_engine_step()` → `output_queue.put()`；只要 scheduler 里还有未完成请求，就继续 `step()`。

队列表（位置 / 队列 / 生产者→消费者）：

| 位置 | 队列 | 生产者 → 消费者 |
| --- | --- | --- |
| API 进程 | `RequestOutputCollector` | OutputProcessor → 当前 request 的 `generate()` |
| API 进程 | `outputs_queue` | `process_outputs_socket` → `output_handler` |
| API → Core | ZMQ ROUTER → DEALER | `AsyncMPCLient` → `EngineCoreProc` |
| Core 进程 | `input_queue` | 输入 socket 线程 → `run_busy_loop()` |
| Core 进程 | `aborts_queue` | 输入线程（ABORT）→ `step()` 后的 `_process_aborts_queue()` |
| Core 进程 | `output_queue` | `run_busy_loop()` → 输出 socket 线程 |
| Core → API | ZMQ PUSH → PULL | 输出 socket 线程 → `AsyncMPCLient` |

黄条特别强调：**`generate()` 不直接读 ZMQ**。它只消费 per-request collector，拿到的是 OutputProcessor 处理过的结果。页脚索引：`v1/engine/async_llm.py:521 generate`、`:280 add_request`，以及 `v1/engine/core_client.py:1058`。

---

## 第 2 章 Stage 1–4：请求进入 API Server，再越过 ZMQ `[约 0:12:00]` – `[约 0:48:00]`

章节页写的是：Stage 1–4，从 HTTP 路由到 `EngineCoreRequest`，越过 ZMQ 边界。

### Stage 1：API 接收与解析

![ChatCompletionRequest 与启动调用栈](../slides/03_ppt_07.webp)

*官方课件第 7 页。*

请求对象是 Pydantic 模型 **`ChatCompletionRequest`**，字段包括：`model`、`messages`、`temperature`、`max_tokens`、`stop`、`stop_token_ids`、`logprobs`；**`response_format` 是结构化输出入口**；**`image_url` / `audio_url` / `video_url` 是多模态入口**。

启动调用栈：`run_server()` → `run_server_worker()` → `build_async_engine_client()`（得到 AsyncLLM）→ `build_app()`（FastAPI routes）→ `uvicorn.run()`。请求进来后：`POST /v1/chat/completions` → `api_router.py` → `ServingChat.create_chat_completion()`，其中会 `_check_model()` / engine health、`render_chat_request(request)`、`request.to_sampling_params()`、`engine_client.generate()`（得到 async generator）。

四个参与者：**ServingChat → ServingRender → Renderer → AsyncLLM**。前三个都在 API 进程内，AsyncLLM 是通往 EngineCore 的客户端。源码线索：`entrypoints/openai/api_server.py`、`chat_completion/api_router.py`、`chat_completion/serving.py:229`、`serve/render/serving.py:184`。

课堂上他顺着 OpenAI 兼容入口往下点，提到会碰到几个比较大的类，实际预处理被外包出去；还有一条 **专门给 GPT-OSS 的处理路径**，绝大部分模型走不到，除非真的在用那个模型。`[0:16:00]`–`[0:17:44]`

![Client 到 AsyncLLM 的时序](../slides/03_ppt_08.webp)

*官方课件第 8 页。Client 发 POST `/v1/chat/completions` → API Router → ServingChat（先 `_check_model()` / health，再 `openai_serving_render.render_chat()`）→ ServingRender（`validate_chat_template`、`preprocess_chat()`）→ Renderer 的 `render_chat_async()`（四步：`render_messages`、`tokenize_prompts`、`apply_prompt_extras`、`process_for_engine`）→ 得到 `EngineInput` / `engine_inputs`，再 `to_sampling_params()`，然后 `engine_client.generate()`，AsyncLLM 返回 async generator，最终以 StreamingResponse / JSON、SSE 回到 Client。*

### Stage 2：先分清 ServingRender 和 Renderer

![四步渲染骨架与 Serving 层调用](../slides/03_ppt_09.webp)

*官方课件第 9 页。蓝框写明：**ServingRender 是 serving 层的编排（校验模板、preprocess）；Renderer 才是真正跑四步的执行者。***

四步主流程（`render_chat()` 的骨架）：

1. **`render_messages()`**：解析 chat messages + Jinja template → 文本 + `mm_data`。
2. **`tokenize_prompts()`**：文本 → token IDs（HF `tokenizer.encode`）。
3. **`_apply_prompt_extras()`**：写入 `cache_salt` 等附加字段。
4. **`process_for_engine()`**：有多模态就处理成 `EngineInput`；**纯文本直接返回 `tokens_input`**。

右侧是 `OpenAIServingChat.create_chat_completion()` 的展开，构造 `ChatParams`（template、tools、`mm_processor_kwargs` 等）后进入 `renderer.render_chat_async(...)`。涉及文件：`renderers/base.py`、`renderers/hf.py`、`serve/render/serving.py:184`。

他强调 V0 到 V1 重写时，很重要的一件事就是把这部分 **单独拆出来**：后来做成两个进程，这个进程专门做 CPU 上的操作，模型那一块主要放 GPU。长文本的分词、把很长的内容 apply 到 chat template 上，都是相对耗时的工作，设计意图就是把这些 CPU 活和 GPU 活分开。如果没有实际业务需求，**不必一次把后面很深的调用栈都听懂**，有需要再对着课件总结的栈往下看。`[0:18:24]`–`[0:21:49]`

![`Renderer.render_chat_async()` 内部](../slides/03_ppt_10.webp)

*官方课件第 10 页。Step 1 `render_messages_async()`：规范化 OpenAI message content，下载 / 读取 image·audio·video parts，输出 conversation、`mm_data`（`MultiModalDataDict`）、`mm_uuids`，再 `safe_apply_chat_template()`（HF tokenizer / Jinja）。Step 2 是 `tokenize_prompts()`（已有 `prompt_token_ids` 则可跳过 encode）。Step 3 写 `cache_salt` 等。Step 4：无多模态就直接返回 `tokens_input`；**有多模态才进入 `MultiModalProcessor` 链路。***

课堂上他举了一个多模态 messages 的例子：content 里绝大部分时候是文本；多模态模型往往会带上 URL，图像是 `image_url`，音频是 `audio_url`，有视觉能力时还可能传入 `video`。解析 messages 的调用链比较深，会递归地 parse 下去；如果暂时不涉及这些，可以先不钻。`apply_chat_template` 被做成异步，也是因为它相对耗时。`[0:22:19]`–`[0:26:16]`

直播间问：这一部分和 **MindIE**（转写多次听成 mini / 安）是完全分开的吗？他回答 **不是**。MindIE 里不少地方基本上是用 vLLM 这块代码、再外包；不同适配情况不一样，有的是尽量 **1:1 还原主仓层次结构**，有的是更「纯」的适配、直接复用。他自己一开始两边一起看，学了很久。主持人说 `processor` 这块调用栈比一年前更深了。`[0:26:23]`–`[0:27:46]`

又有人问：多模态预处理现在在 PD / EPD 分离里是不是拆开了？两人表示自己没有做相关工作，**今天仍以主干流程为准**，其它知识往这条主干上挂。`[0:27:46]`–`[0:28:53]`

分词路径同样套了四五层抽象，最终把结果放进一个 token 相关的数据类再往回传。`[0:28:53]`–`[0:29:37]`

他提到自己踩过的坑：处理某个模型时，必须把图像的 **高和宽** 放进相应字段，否则处理失败，报错会非常「陋」、根本看不懂。`[0:30:11]`–`[0:30:44]` 纯文本在 Step 4 只是把 token 包装成引擎能接受的类型；有多模态才进入后面的 processor。现场以大家比较熟悉的 **Qwen（千问）** 为例往下跟（口头说到「千问 2.5B」一类名称，具体检查点以当时打开的模型代码为准）。调用栈深到「走到第八层已经忘了最开始从哪出发」——所以他建议 **先对着课件上总结好的调用栈看**，不必自己在仓库里迷路。`[0:32:19]`–`[0:34:52]`

（有观众问截图工具是什么，他说是 Mac 上的一个开源软件，名称转写不清。）

### Stage 3：多模态处理链路

![vLLM 与 HF Processor 的分工](../slides/03_ppt_11.webp)

*官方课件第 11 页。蓝条总结：**分工线很清楚：HF 负责把媒体变成 tensor，vLLM 负责缓存、哈希和 placeholder 对齐。***

`_process_multimodal_async()` 先把原始 image/audio/video parse 成 `MultiModalDataItems`，处理 `mm_uuids`，构造 `ProcessorInputs`，再进入 `BaseMultiModalProcessor.apply()`：可能走 `_cached_apply_hf_processor()` / `_call_hf_processor()`（`ProcessorMixin`：text + media → tensors），再 `_maybe_apply_prompt_updates()`（HF 若已更新 prompt 就 `_find_mm_placeholders()`，否则 `_apply_prompt_updates()`），得到 `mm_input`（`prompt_token_ids`、`mm_kwargs`、`mm_hashes`、`mm_placeholders`）。

- **vLLM `BaseMultiModalProcessor`**：解析 items、处理 processor cache、计算 `mm_hashes`、定义 prompt updates / placeholder 规则，把 HF `BatchFeature` 变成 `MultiModalKwargsItems`。
- **HF `ProcessorMixin`**：图像 resize / normalize / patch，音频 feature extraction，视频 frame / vision 前处理，text + media 联合 tokenization → `BatchFeature`。

口头补充：图像会做格式或 resize 一类操作，再变成 tensor 进模型；音频是 feature 提取（可理解为采样后再做计算）；视频则要决定例如 60 秒素材怎么取帧。如果这里出错，先分清是模型自己的 multimodal processor 写错了，还是 HF processor 实现错了。没有相关需求时，听一遍觉得懵是正常的；真做模型接入跑不通时，**直接在模型实现处打断点**，看调用栈。`[0:36:46]`–`[0:38:21]` 他还提到会对 HF processor 的结果做 cache，这是性能上的考虑。`[0:34:00]`–`[0:34:15]`

### Stage 4：提交路径和回收路径是两条独立链路

![提交与回收、三个易混的名字](../slides/03_ppt_12.webp)

*官方课件第 12 页。黄条：三个名字别混——**AsyncLLM 是 API 侧引擎客户端**；**EngineCoreClient / AsyncMPCLient 负责 ZMQ 收发**；**EngineCoreProc 是另一个进程里的服务端**。Utility / Abort 消息走同一条 socket，但不是普通生成请求。*

**提交（Request → EngineCore）**：serving task 调用 `engine_client.generate(...)` → `AsyncLLM.generate()` → `add_request()` → `InputProcessor.process_inputs()`（`EngineInput` → `EngineCoreRequest`）→ `OutputProcessor.add_request()`（`request_id` → RequestState + collector）→ `EngineCoreClient.add_request_async()`（ZMQ ROUTER send）。之后 **`generate()` 不读 ZMQ**，只等待 `RequestOutputCollector`，再 `yield RequestOutput` 给 serving 层。

**回收（EngineCore → Request）**：AsyncLLM 的 `output_handler` 里 `await engine_core.get_output_async()`（从 `AsyncMPCLient.outputs_queue` 取，底层是 ZMQ PULL 收到 `EngineCoreOutputs`）→ `process_outputs()`：`Detokenizer.update()` 增量解码、`LogprobsProcessor.update()`、stop strings 检查、`collector.put(RequestOutput)`；必要时对 stop-string 命中的请求发 abort。

---

## 第 3 章 The Iteration Loop：`EngineCore.step()` 的四个 Phase `[约 0:48:00]` – `[约 1:24:00]`

章节页：**`EngineCore.step()` 是唯一的编排者。每一轮，四个 Phase 顺序执行。**

![四个 Phase 与 run_busy_loop](../slides/03_ppt_14.webp)

*官方课件第 14 页。左：请求如何到达 EngineCore。`EngineCoreProc.run_busy_loop()`（行 1164）先 `_process_input_queue()`——空闲则阻塞等待 `input_queue`，有工作则 drain 当前队列，`_handle_client_request()`：ADD 进 `Scheduler.add_request()`（进入 waiting），ABORT 走 `finish_requests()`，还有 UTILITY。然后 `_process_engine_step()` 调用 `step()`。绿框再次强调：**Worker 不自主驱动。所有 GPU 动作都由 `step()` 在这一轮里显式调用。***

右：

- **P1 Schedule**（Stage 5，CPU / EngineCore）：`Scheduler.schedule()` → `SchedulerOutput`。
- **P2 Model Execution**（Stage 6–7，GPU，non-blocking）：`execute_model()` → logits 暂存，**返回 `None`**。
- **P3 Sample**（Stage 8，GPU）：grammar mask（与 P2 并行）→ `sample_tokens()`。
- **P4 State Update**（Stage 9，CPU / EngineCore）：`update_from_output()` → append tokens、check stop、free KV。

入口：`v1/engine/core.py:402 step`。

他口头把这一轮概括为：拿到 request 先调度（更复杂的调度策略一般也进这个接口，今天不深挖）；调度结果交给执行，模型执行里有很多可优化点，模型实现出错时启动过程也常在这里报错；**采样和 execute 都在 GPU 进行，并且被故意做成异步、分开的操作**；采样结束后做 state update（由 schedule 侧的 `update_from_output` 执行），处理 KV、检查是否结束，并把 token 送到 output processor 那边等着的队列上。`[0:54:41]`–`[0:56:40]`

![单轮 `step()` 时序](../slides/03_ppt_15.webp)

*官方课件第 15 页。Phase 1：`schedule()`，RUNNING 的 decode、WAITING→RUNNING、allocate KV blocks，得到 `SchedulerOutput`。Phase 2：non-blocking `execute_model(scheduler_output)`，Worker 上 `_update_states()` / `_prepare_inputs()` / model forward → logits；同时 EngineCore 可 `get_grammar_bitmask()` 与 GPU forward 并行；future 返回 `None`（logits 暂存），`future.result()` 再等待 GPU。Phase 3：`sample_tokens(grammar_output)`，GPU 上 apply grammar mask、top-k/top-p、bookkeeping sync（GPU→CPU），得到 `ModelRunnerOutput`。Phase 4：`update_from_output()`，append tokens、check stop、完成后 free KV，产出 `EngineCoreOutputs`。*

### Phase 1 / Stage 5：Schedule 与 KV 分配

![Scheduler.schedule() 与 SchedulerOutput](../slides/03_ppt_16.webp)

*官方课件第 16 页。`v1/core/sched/scheduler.py:352 schedule`。*

先调度 **RUNNING**（约行 387）：计算 `num_new_tokens`（`num_tokens_with_spec - num_computed_tokens`），长预填可分块（`long_prefill_token_threshold`），分配 KV cache blocks；**内存不足 → 抢占低优先级请求**。再调度 **WAITING**（约行 567）：从 waiting 队列取请求，检查 **prefix cache** 命中，准入控制 `can_fit_full_sequence`，分配 KV cache blocks，移入 running 列表。最后返回 `SchedulerOutput`。

`SchedulerOutput` 里有：`num_scheduled_tokens`（这一轮每个请求算多少 token）、`scheduled_new_reqs` / `scheduled_cached_reqs`（新进入 vs 已在批次里）、`block_ids` 映射（KV 物理块归属）、`finished_req_ids`（需要清理的请求）。

绿框：调度器同时干三件事——**决定这轮算谁、决定算多少 token（chunked prefill）、分配 / 回收 KV 显存**。显存不足用抢占而不是排队等待。蓝框：**Prefill 与 decode 在同一个批次里混合调度，这是 continuous batching 的基础。**

### Phase 2 / Stage 6–7：Worker、ModelRunner、Model 三层

![三层架构分工](../slides/03_ppt_17.webp)

*官方课件第 17 页。蓝条：**Worker 管进程与设备，ModelRunner 管批次状态与输入构建，Model 只负责一次前向。InputBatch 是跨轮持久化的，这也是 vLLM 能低开销做 continuous batching 的原因。***

- **Worker**（`gpu_worker.py`）：绑定 `rank` / `local_rank`，管理 accelerator device，初始化分布式通信和 GPU 内存，持有 ModelRunner。
- **GPUModelRunner**（`gpu_model_runner.py`）：持久化批次状态 `InputBatch`（所有活跃请求的 GPU tensor 汇总）；接收 `SchedulerOutput` 更新 InputBatch；`_prepare_inputs()` 出 positions、attn metadata；`_preprocess()` 做多模态编码器 + embedding 合并；forward → logits 暂存到 `execute_model_state`；随后被 `sample_tokens()` 调用（grammar + 采样 + bookkeeping）。
- **Model**（`torch.nn.Module`）：Embedding → N × TransformerLayer → logits；每层 RMSNorm → Attention（**PagedAttention**）→ RMSNorm → FFN / MoE；多模态走 `model.embed_multimodal()` → vision / audio encoder → MM embeddings。

![`execute_model()` 前半段与后半段](../slides/03_ppt_18.webp)

*官方课件第 18 页。黄条必须记住： **`execute_model()` 返回 `None`。logits 留在 GPU 上不回传**，EngineCore 借这段时间并行算 grammar bitmask，等到 Phase 3 才真正取回采样结果。*

前半段（状态更新与输入构建）：`_update_states()`（约行 1861）移除已结束请求的 cached state，释放 encoder cache，处理新 KV blocks，写入 new / resumed / running 状态，更新 block table、采样元数据、LoRA 状态。`_prepare_inputs()`（约行 1776）：排序是 **decode 在前、prefill 在后**；构建 `idx_mapping`、`query_start_loc`；Prefill 用 Triton kernel 填 `input_ids`；Decode 合并上次 token + drafts。

后半段：`_preprocess()`（约行 3211）在有多模态时跑 `_execute_mm_encoder()`（约行 2733）：从 scheduler 组 batch、按 modality 分组、`model.embed_multimodal(**mm_kwargs)`、缓存到 `encoder_cache[mm_hash]`、再 gather embeddings；然后 `embed_input_ids(...)` 得到 `inputs_embeds`。前向：有 CUDA Graph 就 `graph.replay()`，否则 Eager 下 `model(**model_inputs)`。logits 暂存后返回 `None`。

### Phase 3 / Stage 8：采样全程在 GPU，避开 CPU 同步

![sample_tokens 与唯一同步点](../slides/03_ppt_19.webp)

*官方课件第 19 页。绿框：采样链路刻意留在 GPU，用 FlashInfer 的 top-k / top-p kernel 取代 `torch.multinomial`，避免每步一次 GPU→CPU 同步。*

`sample_tokens(grammar_output)`（约行 4140）：从 `execute_model_state` 取出 logits（GPU tensor）→ `apply_grammar_bitmask()`（不允许的 token → `-inf`，在 GPU 上）→ `_sample(logits)` / `Sampler.forward()`：`apply_logits_processors()`（logit_bias、allowed_token_ids、frequency / presence / repetition penalty、temperature 缩放、min-p / top-k / top-p 过滤），再用 FlashInfer CUDA kernel 或 greedy（argmax）采样 → `_update_states_after_model_execute()` → **`_bookkeeping_sync()` 才把 GPU tensor 拉回 `list[int]`** ——这是这一步 **唯一的同步点**。若有投机解码，再 `propose_draft_token_ids()`。返回的 `ModelRunnerOutput` 已是 CPU 侧对象（含 sampled ids、logprobs），交给 Phase 4。

结构化输出在这里生效：Phase 2 期间 EngineCore 并行算好 grammar bitmask；Phase 3 用它把非法 token 的 logits 打到 `-inf`；Phase 4 再用 `grammar.accept_tokens()` 推进状态机。

### Phase 4 / Stage 9：回到 CPU，决定请求是否结束

![update_from_output、停止判定与 KV 生命周期](../slides/03_ppt_20.webp)

*官方课件第 20 页。`Scheduler.update_from_output()`（约行 1303）。*

遍历所有被调度的请求：投机解码时先计算被拒绝的 draft tokens；`_update_request_with_output()` 里 `append_output_token_ids`，再 `check_stop()`（EOS / max_tokens / stop tokens；结构化输出则 `grammar.accept_tokens()`）。如果 stopped：`_handle_stopped_request()` 释放 KV cache，创建 `EngineCoreOutput`。最终 `EngineCoreOutputs` 经 `output_queue` → ZMQ → API 进程。

**停止判定分层**：EngineCore 侧能判断 EOS、`max_tokens`、`stop_token_ids`；**`stop strings` 需要反分词后才能判断，放在 Stage 10 的 OutputProcessor 里**。所以 stop string 命中时，API 侧还要反过来发一次 abort。

四个 Phase 走完，这一轮结束。只要 scheduler 里还有 unfinished request，`run_busy_loop()` 就继续下一次 `step()`——每轮产出一个（或若干个）token。

KV 生命周期：Phase 1 分配 blocks，请求结束时在 Phase 4 释放；显存不足时 Phase 1 直接抢占，被抢占的请求回到 waiting。

约 `[0:57:17]` 他们讨论了 DP / PP 下进程数量和前缀缓存是否「按服务生效、而不是按某一个 DP 生效」。转写这里很碎，完整规则以第 27 页课件为准（见后文），不要只凭这一段口述下结论。

---

## 第 4 章 Stage 10–11：输出返回，以及贯穿全程的特性 `[约 1:24:00]` – `[约 1:48:00]`

### 输出处理与流式返回

![OutputProcessor、SSE 与两种反分词器](../slides/03_ppt_22.webp)

*官方课件第 22 页。*

**Stage 10 OutputProcessor**（`process_outputs`）：`Detokenizer.update()` 把增量 token 解码成文本，并检查 stop strings；`LogprobsProcessor.update()`；`RequestState.make_request_output()`（有 `stream_interval` 控制）创建 `RequestOutput`，放入 per-request collector（DELTA 模式：聚合输出）。

**Stage 11 SSE 流式响应**（`chat_completion_stream_generator()`）：遍历 `result_generator` 里的 `request_output`，构造 `ChatCompletionStreamResponse`（`delta.content` 增量文本、`delta.reasoning_content`、usage 信息），`yield "data: {json}\n\n"`，最后 `yield "data: [DONE]\n\n"`。

反分词：默认路径是 **`FastIncrementalDetokenizer`（Rust，`DecodeStream`）**；回退是 **`SlowIncrementalDetokenizer`（Python）**。增量解码是为了避免每步对全部历史重新解码。蓝条：**非流式请求走同一条链路，只是在 `generate()` 的最后一次性构造完整 JSON response。**

![从 EngineCore 回到 Client 的时序](../slides/03_ppt_23.webp)

*官方课件第 23 页。Phase 4 之后：sampled token ids → Scheduler append / check EOS·max_tokens → `EngineCoreOutput` → `output_queue.put()`、ZMQ PUSH msgpack → AsyncMPCLient decode 进 `outputs_queue` → AsyncLLM `process_outputs()`（Detokenizer、Logprobs、stop strings）→ `collector.put()` → `generate()` yield `RequestOutput` → API 构造 StreamResponse → 向 Client 发 SSE。若 `finished=False`，则重复 `step()`；结束时发 `data: [DONE]`。*

### 关键数据对象怎么流转

![跨进程的数据对象](../slides/03_ppt_24.webp)

*官方课件第 24 页。① API Server：`ChatCompletionRequest` → render+tokenize → `prompt_token_ids` / `mm_kwargs` → `process_for_engine` → `EngineInput` → InputProcessor → `EngineCoreRequest`（prompt + SamplingParams + mm_features）。经 ZMQ 到 ② Engine Core：`Request`（`num_computed`、`output_token_ids`、status、kv_blocks）经 schedule 变成 `SchedulerOutput`。③ GPU Worker：`InputBatch`（input_ids、positions、seq_lens）做 model forward 得到 Hidden States，再 sample 得到 Sampled Token IDs。`update_from_output` 后 ④ 回到 API：`EngineCoreOutput`（new_token_ids、finish_reason、logprobs）经 ZMQ 变成 `RequestOutput`（text、token_ids、logprobs、finished），再 SSE / JSON 返回。*

### 横切关注点：它们分散在多个 Stage 上

![结构化输出与投机解码](../slides/03_ppt_25.webp)

*官方课件第 25 页。*

**结构化输出**：S1 `response_format` → SamplingParams；S4 InputProcessor → `StructuredOutputRequest`；S5 `grammar_init()` **异步编译** grammar；S8 grammar bitmask 给 logits 屏蔽；S9 `grammar.accept_tokens()` 推进状态机。因为编译是异步的、bitmask 又与 GPU forward 并行，所以 **对吞吐的压迫被压得很小**。

**投机解码（Speculative Decoding）**：S8 `propose_draft_token_ids()` 提出 N 个候选；S5 把 draft tokens 计入 `num_tokens_with_spec`；S7 一次 forward 验证所有 draft tokens；S9 接受 / 拒绝，回退 `num_computed_tokens`。绿框：注意 Stage 顺序是 **跨轮的**——上一轮 S8 提出的 draft，会影响下一轮 S5 的 token 预算和 S7 的验证批次。

![Abort 与 LoRA](../slides/03_ppt_26.webp)

*官方课件第 26 页。黄条：Abort 是 **异步且延后的**：最坏情况多算一轮。stop string 命中导致的 abort 也走这条路。*

- **请求 Abort**：API 侧 `generate()` 收到 `CancelledError` 就调用 `abort()`，经 ZMQ 发 ABORT 消息。Core 在 `_process_aborts_queue()` 里处理，**发生在 `step()` 之间，不打断进行中的一轮**。Worker 等到下一个 `_update_states()` 才从 InputBatch 中移除并释放 encoder cache。
- **LoRA**：S1 在 `ChatCompletionRequest` 指定 adapter；S5 Scheduler 跟踪 active LoRAs（`max_loras`）；S6 Worker 把 LoRA weights 加载到 GPU；S8 CUDA Graph 按 `num_active_loras` 特化。蓝条：LoRA 会反过来约束调度——一个批次里同时活跃的 adapter 数受 `max_loras` 限制，Scheduler 必须把这件事考虑进准入控制。

![DP / TP / PP 下的 Request 路由](../slides/03_ppt_27.webp)

*官方课件第 27 页。*

- **TP / PP**：一个 EngineCore 调度一组 worker，这些 worker 共同完成同一个模型的 forward，**对 request 是透明的**。
- **DP**：多个 EngineCore，各管一组 worker。前端 `EngineCoreClient` 或外部负载均衡决定发到哪个 DP rank。DP Coordinator 协调各 EngineCore 的队列计数与 wave 进度（MoE / 内部负载均衡场景）。
- 这就是 `EngineCoreRequest.client_index` 和 `request_id → engine` 路由表存在的原因：**输出必须回到发起该 request 的 frontend，abort 必须发到持有该 request 的 EngineCore。**

进程数量：API Server 为 A（常随 DP 扩展）；EngineCore 为 DP；GPU Worker 为 **N = DP × PP × TP**；DP Coordinator 在 DP>1 时为 1。绿框：单 DP 读代码时可以先不进 Coordinator 这一层，把它当作不存在，主链路完全不受影响。

---

## 第 5 章 代码怎么读、一句话总结、现场问答 `[约 1:48:00]` – `[1:55:26]`

![建议阅读顺序与行号索引](../slides/03_ppt_28.webp)

*官方课件第 28 页。建议顺序：① 先看进程边界（`v1/engine/async_llm.py` → `core_client.py` → `core.py`），看清 ZMQ 两端；② 请求解析（`entrypoints/openai/.../serving.py` → `serve/render/...` → `renderers/`）；③ `step()` 四阶段，`v1/engine/core.py:402` 是全局最值得先读的一个函数；④ 调度器 `scheduler.py` 的 `schedule` + `update_from_output` 一对来看；⑤ GPU 侧 `gpu_model_runner.py` 的 `execute_model` 与 `sample_tokens` 两个入口；⑥ 输出回路 `output_processor.py` → `detokenizer.py` → serving 的 SSE generator。右表给出了 0.20.0 口径的文件与行号（如 `async_llm.py:521 generate / :280 add_request`，`core.py:402 step / :1164 busy loop`，`scheduler.py:352 schedule / :1303 update` 等）。*

![一句话总结](../slides/03_ppt_29.webp)

*官方课件第 29 页。**API Server 把 HTTP 请求变成 `EngineCoreRequest`，越过 ZMQ；`EngineCore.step()` 作为唯一编排者，每轮跑完 Schedule → Execute → Sample → Update；GPU Worker 只被动执行；输出再经 ZMQ 回到 API 侧反分词、流式吐出。***

### 现场问答与调试建议（能确定的部分）

- 有人请主播安排 **并行部署策略** 专题。温国鸿说这块自己也不是很了解，很多是经验问题。汪志鹏提到他们会再做一期：例如没有 GPU 时怎样租卡、在租赁平台搭部署环境、怎样写 debug 脚本。`[1:50:39]`–`[1:52:43]`
- 主持人回忆大约去年 12 月带一些同学把基本流程跑通、建立概念，后来他们找到了不错的实习。建议先把推理主流程跑一遍，后面至少不会完全懵。`[1:53:16]`–`[1:53:53]`
- 有人说 Mac 上 vLLM 的 Metal 能安装，但感觉没有 GPU 好。汪志鹏的建议非常明确：如果想转行或在这行找工作，**强烈建议无论如何要有 GPU 来跑**。没有哪个正规公司会说用 Mac 做推理；**可以在 Mac 上开发，但不能把 Mac 当推理生产环境**。国内公司若用昇腾，可以租昇腾卡学习。靠 Mac（以及转写里提到的、他不看好的很小众路径）去找推理工作，他认为不太现实。`[1:54:24]`–`[1:55:11]`

然后宣布直播结束。`[1:55:13]`–`[1:55:26]`

---

## 本期工程经验

- 先建立 **三进程 + 十一阶段 + 三循环** 的边界，再往调用栈里钻；PD 分离、KV offload 等特性应挂在这条主干上理解，而不是一上来只看 PagedAttention。
- 跟课、复现请锁定 **vLLM 0.20.0**，行号以课件索引为准；版本一变，行号和类名都会漂。
- **`generate()` 不读 ZMQ`**，只读 per-request collector；提交和回收是两条独立链路。AsyncLLM、EngineCoreClient / AsyncMPCLient、EngineCoreProc 三个名字不要混。
- ServingRender 只编排，**Renderer 才执行**四步；纯文本在 `process_for_engine` 就返回，多模态才进 HF Processor。HF 负责媒体变 tensor，vLLM 负责 cache / hash / placeholder。
- 长文本分词和 apply chat template 是 CPU 热路径，V1 把它们和 GPU 执行拆开是有意的。调用栈很深时，**对着课件上的栈看**，并在模型实现处打断点。
- 某些多模态模型必须把图像宽高放进指定字段，否则报错会非常难读。
- **Worker 绝不自主驱动**；`execute_model()` 返回 `None`，logits 留在 GPU，好让 Core 并行算 grammar bitmask。
- 采样链路刻意全程在 GPU，**唯一同步点是 `_bookkeeping_sync()`**。不要随手改回频繁的 `torch.multinomial` + CPU 往返。
- 调度三件事：算谁、算多少（含 chunked prefill）、KV 分配 / 回收；显存不够就 **抢占**，不是傻等。prefill 与 decode 混批是 continuous batching 的基础。
- `stop strings` 必须反分词后才能判，因此命中后 API 还要再发 abort；Abort 是异步延后的，**不会打断正在进行的一轮 forward**。
- 结构化输出靠异步编译 grammar + 与 forward 并行的 bitmask，尽量不影响吞吐。投机解码的 draft 是 **跨轮** 生效的。
- LoRA 会反过来限制一个批次里能同时活跃的 adapter 数（`max_loras`）。
- TP/PP 对请求透明；DP 才引入多 EngineCore 和路由表。单 DP 读代码可以先忽略 Coordinator。
- 默认反分词走 Rust 增量解码器。找工作时不要只靠 Mac Metal 推理，需要真正的 GPU（或可租到的加速卡）经验。

## 本期重点回顾

1. 一条聊天请求要穿过 **API Server、Engine Core、GPU Worker** 三个进程，经 ZMQ 两次跨越，经历 **11 个阶段**；API 侧还有每个请求的 generate 循环和统一的 output handler 循环。
2. `EngineCore.step()` 是 **唯一编排者**，每轮固定 **Schedule → Execute → Sample → Update**，直到请求结束；GPU Worker 只被动执行。
3. 调度器同时决定「这轮算谁、算多少 token、KV 怎么分配」，并在同一批次里混合 prefill 与 decode；显存不足则抢占。
4. `execute_model()` 不回传 logits；采样在 GPU 上完成后，才在 `_bookkeeping_sync()` 把 token id 拉回 CPU。停止条件里，EOS / max_tokens 在 Core 判，**stop string 在 API 反分词之后判**。
5. 读代码的最短路径：先看清 ZMQ 两端，再读 `core.py:402` 的 `step()`，把 `schedule` / `update_from_output` 和 `execute_model` / `sample_tokens` 两对入口对着看，最后再跟输出回路。
