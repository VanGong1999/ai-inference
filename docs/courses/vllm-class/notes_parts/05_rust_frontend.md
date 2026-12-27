# 第 5 期：Rust 前端重构

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（五）：Rust前端重构** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 13 分 12 秒**（4392 秒） |
| 上传日期 | **2026 年 6 月 13 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV19fJJ6AE6W |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1Z_PCF3BlAlLUgjwd8wacbap-0mFVNOq7)。英文 16 页，标题 **Introduction to vLLM’s new Rust Frontend**，标注 PyTorch Meetup Singapore \| May 2026，右上角 inferact |
| 主讲 | **赵梓琪**（课件写作 ZHAO Ziqi）：vLLM Rust 前端核心开发者，Inferact Member of Technical Staff。开场自称赵梓琪 / 赵子琪，转写两种都出现过，**以课件拉丁拼写 Ziqi 与视频简介「赵梓琪」为准** |
| 同场 | **温国鸿**（第 3 期主讲，vLLM / Semantic Router 贡献者）；主持 **汪志鹏** |
| 版本背景 | 视频简介写明：从 **vLLM 0.22.0** 起，Rust 作为前端可选项，用于模型的 input process 与 output process |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方 16 页英文课件核对架构名、环境变量、压测数字和已支持模型列表。转写对 Inferact、ZMQ、parser combinator、crate 名不够稳，下文已按课件改正。
- 时间戳为 `[时:分:秒]`。关键图解已复制到 `slides/05_ppt_XX.jpg`。
- 这份 PPT 原是 MeetUp 上用的，有一页介绍 vLLM 本身，他上课时说在座应该都熟悉，可以略过。

## 这一讲先要认识的术语

- **Frontend（前端 / API Server）**：对用户暴露 OpenAI 等 HTTP / gRPC 接口，把结构化请求变成引擎能懂的 `EngineCoreRequest`，再把 `EngineCoreOutput` 变回 API 响应。它不是一层薄薄的 HTTP 转发。
- **ZMQ 边界**：前端与 EngineCore 之间的进程间界限。正是因为有这条界限，才能在 **保留 Python 引擎** 的前提下，把前端换成 Rust。
- **GIL / GC**：Python 的全局解释器锁与垃圾回收，限制单进程并发和时延可预测性。
- **Stream-native**：把「流式」当作主路径，每一层都是对流的变换；非流式只是把同一条流收集起来一次性返回。
- **Parser combinators（解析器组合子）**：用声明式的小解析器组合出 tool parser，而不是正则 + 手写状态机。
- **`VLLM_USE_RUST_FRONTEND`**：环境变量开关的 **drop-in** 替换。另一条路径是用 **`vllm-rs serve`** 替代 `vllm serve`。
- **asc**：压测表里 Python 前端的 API server 进程数（多进程堆并发）。

---

## 开场与 Inferact `[0:00:00]` – `[0:02:45]`

汪志鹏介绍两位嘉宾：新嘉宾赵梓琪，以及上次讲「一个 Request 完整旅程」的温国鸿。赵梓琪说自己是 **Inferact** 的软件工程师；课件与口播都把 Inferact 定义为 **vLLM 背后的公司**，由 vLLM 最初几位作者 / 核心维护者创立，一边推进开源社区，一边把 vLLM 做成更好用、更可靠的推理系统。`[0:00:05]`–`[0:01:27]`

这项 Rust 前端工作也是在 Inferact 内部先做起来的：GPU 越来越快之后，CPU 侧开销更明显，他们想用更高性能的语言替换现在的 Python API Server，**但仍然保留现在的 Python 引擎**。`[0:02:07]`–`[0:02:45]`

![标题页](../slides/05_ppt_01.webp)

*官方课件第 1 页。Introduction to vLLM’s new Rust Frontend，ZHAO Ziqi，Member of Technical Staff @ Inferact，PyTorch Meetup Singapore \| May 2026。*

课件第 2 页（课上建议可略过的自我介绍）仍值得记下最后一句：**This work explores a Rust frontend (API server) while keeping the existing vLLM engine in Python.**

---

## 第 1 章 今天的 Serving 架构，以及前端到底管什么 `[0:02:45]` – `[约 0:12:00]`

![当前 Serving 架构：ZMQ 是前后端边界](../slides/05_ppt_03.webp)

*官方课件第 3 页。前端暴露 OpenAI 协议的 HTTP 端点，把请求变成更底层的 **EngineCoreRequest**；引擎执行模型，以 **EngineCoreOutput** 产出 token；前端再变回 API 响应。中间写明：**ZMQ is the boundary between frontend and backend。** 图中左侧 API Server（http / gRPC）+ AsyncLLM + Core Client 标为 python，经 ZMQ 到 EngineCore（Core loop、Scheduler、Executor），再经 ZMQ/SHM broadcast 到 GPU Worker 的 Model Runner。*

他顺着这张图走了一遍一次 Chat Completions 调用：用户或 Agent 打到 OpenAI 兼容的 endpoint；前端把带历史对话的结构化请求转成更原始的 EngineCoreRequest；经 ZMQ（一种消息或类 RPC 机制）交给引擎去分配 KV、做前向、再把 token 用 EngineCoreOutput 送回来；前端再封装成结构化响应返回。**ZMQ 把系统干净地分成前端和后端两块**，所以替换 Python 前端，只需要把图里现在标成 python 的那一块换成 Rust，后面的 Python 引擎不受影响。`[0:02:45]`–`[0:06:04]`

很多人以为前端只是「把 HTTP 转一层就结束」。他强调：**前端做的事情远不止于此**，而且随着场景变复杂会越来越重。`[0:06:06]`–`[0:06:36]`

![前端拥有的职责](../slides/05_ppt_04.webp)

*官方课件第 4 页 What The Frontend Owns。*

- **Public API surface**：API schema、校验、错误、usage、流式输出。
- **Input processing**：模型相关配置、chat template 与分词、多模态预处理。
- **Output processing**：反分词（含 stop strings、logprobs）、reasoning 与 tool call 解析。
- **Operational behavior**：health check、metrics、请求生命周期、graceful shutdown；以及 **DP 部署下的内部负载均衡**。

这也和上一讲「Request 完整旅程」对上：Stage 1–4 和 Stage 10–11 都发生在前端进程里。

---

## 第 2 章 为什么要用 Rust：性能、复杂度、可靠性 `[约 0:12:00]` – `[约 0:24:00]`

![动机一：性能](../slides/05_ppt_05.webp)

*官方课件第 5 页。GPU 越来越快，CPU 侧开销更容易被看见。Python 的限制是 **GIL、动态类型、GC**。Rust 的优势是更高效、单进程内高并发、内存管理可预测。目标是在 serving 层变重时，给前端留出更多余量（headroom）。*

![动机二：复杂度](../slides/05_ppt_06.webp)

*官方课件第 6 页。Python 前端是有机生长起来的，复杂度不断积累。有些是必要的（为了支持广泛模型的 model-specific 代码、对 OpenAI 协议的有用扩展）；也有技术债（为已经泄漏出去的内部 API 做向后兼容）；还有为了绕过 Python 性能上限而做的 **前端多进程** 以及随之而来的复杂协调。Rust 前端是一次 **重新划边界** 的机会。*

![动机三：从易用走向可靠](../slides/05_ppt_07.webp)

*官方课件第 7 页。早期用 Python 很自然：机器学习生态最好、上手容易。但有了 AI 辅助之后，取舍变了——Rust 不再那么构成门槛，编译期检查更强，也更容易把程序写对。工作负载也变成了 **agentic**：长对话、tool calls 与结构化输出。用户体验不再只是快，而是要 **reliable（可靠）**。*

---

## 第 3 章 设计：五层边界、流式原生、声明式 Tool Parser `[约 0:24:00]` – `[约 0:54:00]`

![五层 crate 边界](../slides/05_ppt_08.webp)

*官方课件第 8 页 Design: Layered Boundaries。自上而下：*

| 层 | 职责 | 交给下一层的形态 |
| --- | --- | --- |
| **vllm-server** | OpenAI 兼容的 HTTP、gRPC 等 API | structured |
| **vllm-chat** | Chat completions：模板渲染、reasoning 与 tool 解析、structured assistant events | text |
| **vllm-text** | Tokenizer 与增量反分词器 | token |
| **vllm-llm** | 引擎客户端之上一层很薄的 token-in / token-out 门面 | engine protocol |
| **vllm-engine-core-client** | ZMQ 传输 + MessagePack 协议，请求生命周期与输出 demux | msgpack |

另外还有可复用的 **vllm-tokenizer / vllm-reasoning-parser / vllm-tool-parser**。分层的意图是：**模型无关的协议与传输沉在下面，模型相关的模板和解析留在 chat / parser 层**，方便单独复用，而不是把所有逻辑堆在一个 HTTP 进程里。

![流式是主路径](../slides/05_ppt_09.webp)

*官方课件第 9 页。Streaming is the primary design path, not an afterthought。引擎本来就是随时间吐 token；每一层都是对流的变换：Engine outputs → Decoded text delta events → Structured chat events → SSE chunks。增量、generator 风格。**单一数据源**：非流式路径只是 one-shot 再 collect，不再单独维护一套逻辑。*

这一点和上一讲 OutputProcessor「非流式也走同一条链路、最后再拼完整 JSON」是同一个原则，Rust 侧把它变成了架构约束。

![用解析器组合子重做 tool parser](../slides/05_ppt_10.webp)

*官方课件第 10 页。上方示例是一种带特殊标记的工具调用文本（课件里写成类似 `DSML` 的标记，内容是 `tool_calls` / `invoke name="get_weather"`，参数 location=杭州、date=2024-01-16）。现有流式 tool parser 实现往往是正则、临时字符串处理和手写状态机的混合物。他们用 **parser combinators** 重建：声明式，高效、可读、稳健、可泛化；并抽出共享工具处理边界情况，例如 **`safe_text`**。Stream-native 设计保证实现稳健。*

他特别说：做 tool parser 时 **完全摒弃「逐个 token 一比一翻译」和手写字符串处理，也坚决不用正则去 match 再提取**。改为声明式描述 tool 的句法（sentence / schema），利用组合子库自带的 **incremental** 能力与 primitive，为不同模型构造 parser。好处是：

- 代码几乎就是在描述句法，可读；
- 形状在代码里写死，不必在运行时再编译正则状态机，更高效；
- 范式清楚，**移植一个新模型的 tool 格式会容易很多**；
- 一些边界在每个流式 parser 里都会遇到，于是抽出来共享。典型例子是 **`safe_text`**：模型可能吐出一个像特殊标记前缀的不完整 token（他举例「尖括号一类的半截」），这时不能立刻往下放，必须等后续 token，确认它到底是不是 special mark，再决定发给下游还是进入内部解析状态。`[0:50:20]`–`[0:53:30]`

他还提到可以把上游（例如 SMG 一侧）覆盖了很多边角的单测拉过来，**几乎一把就对**，因为是在严格描述句法。非流式不再走另一条「全量解析」路径，而是把整段文本喂进同一套增量状态机，性能几乎没区别，但能保证两边结果完全一致。`[0:53:30]`–`[0:54:18]`

（他口头提到的组合子库名转写为 sercom 一类，**请以仓库依赖为准**，课件只写 parser combinators。）

---

## 第 4 章 怎么接入：环境变量 Drop-in，或纯 Rust 入口 `[约 0:54:00]` – `[约 1:00:00]`

![Drop-in 与 vllm-rs serve](../slides/05_ppt_11.webp)

*官方课件第 11 页。Drop-In Integration：复用 Python 的进程管理来做 API server 多进程；由环境变量 **`VLLM_USE_RUST_FRONTEND`** 控制；已包含在预编译的 vLLM wheel 里。另一条路径是纯 Rust 入口：用 **`vllm-rs serve` 替换 `vllm serve`**。图中左侧 API Server（http / gRPC）改标为 rust，ZMQ 之后的 EngineCore 与 GPU Worker 不变。*

视频简介对应的产品说明是：从 **0.22.0** 起，这是可选项，不是强制替换。渐进式迁移：先开环境变量做对照，再考虑纯 Rust 启动。

---

## 第 5 章 压测：两种极端负载 `[约 1:00:00]` – `[约 1:08:00]`

两张表的共同设置：**Qwen3-0.6B，DP=4，4×GB200，无限到达率（inf request rate），concurrency=1024**。这是故意把前端打满的压力，不是「日常小并发」的对比。

![Decode / 流式敏感场景](../slides/05_ppt_12.webp)

*官方课件第 12 页。短输入 32、长输出 512，**关闭 prefix cache**。*

| Frontend | Throughput (req/s) | P50 TTFT (ms) | P90 TTFT (ms) | P50 TPOT (ms) | P90 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Rust** | **559.79** | **50.51** | **67.71** | **3.29** | **3.32** |
| Python（默认，asc=4） | 509.56 | 165.95 | 206.52 | 3.39 | 3.74 |
| Python（asc=16） | 521.80 | 58.97 | 80.77 | 3.54 | 3.68 |

观察：吞吐 Rust 略高；真正拉开的是 **TTFT**——默认 4 个 Python API 进程时，P50 已经是 Rust 的约 3 倍多。把 Python 进程加到 16，TTFT 才能靠近，但仍慢一截，而且要靠更多进程换并发。

![预处理热点场景](../slides/05_ppt_13.webp)

*官方课件第 13 页。长输入约 10K、短输出 16，**prefix cache 完全预热**（把压力留给前端预处理本身）。*

| Frontend | Throughput (req/s) | P50 TTFT (ms) | P90 TTFT (ms) | P50 TPOT (ms) | P90 TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Rust** | **837.00** | **596.92** | **807.64** | 39.90 | 46.42 |
| Python（默认，asc=4） | 162.23 | **6076.09** | **7936.50** | 1.96 | 9.77 |
| Python（asc=32） | 785.98 | 657.15 | 1211.37 | 38.89 | 46.66 |

这一张更明显：默认 4 进程的 Python 前端在长预处理下 **吞吐掉到约 1/5，TTFT 冲到 6–8 秒**。把 Python 进程加到 32，吞吐才接近 Rust（785 vs 837），但 P90 TTFT 仍明显更差（1211 vs 808）。表中 Python asc=4 的 TPOT 看起来更小，是在吞吐已经塌掉的前提下读到的，不能据此说「默认 Python 生成更快」。

结论（按课件与讲解）：Rust 的价值不只是多几个百分点的吞吐，而是在 **高并发、预处理很重** 时，不必靠堆大量前端进程，也能把 TTFT 维持在可用范围。

---

## 第 6 章 已支持、缺口，以及会不会做成 Gateway `[约 1:08:00]` – `[1:13:12]`

![功能现状与缺口](../slides/05_ppt_14.webp)

*官方课件第 14 页。已支持：Chat completions 与 completions（流式与非流式）；关键选项与采样参数、logprobs、结构化输出；Renderer、tool / reasoning parser，以及关键模型的多模态（举例 **Qwen 3.6、Kimi K2.6、DeepSeek V4、MiniMax M2.7** 等）；运维侧有 health check、metrics、DP 等。缺口：更多请求参数（如 `tool_choice`、beam search）；更多 API（**responses API**、Anthropic **messages API**）；鉴权、trace headers；以及更多模型支持。这些名单是课件当时的快照，后来请以仓库为准。*

![Gateway / Router 方向](../slides/05_ppt_15.webp)

*官方课件第 15 页。今天的生产部署往往还要额外一层 gateway / router：做路由、负载均衡、PD 分离、感知 KV 的决策，甚至把前端工作都揽走，只把 vLLM 当引擎。现有 **vllm-router 相对有限**；大家还会用 **SMG、Dynamo** 等——**而且它们都是 Rust 写的**。因此 Rust 前端可以成为这类工作的基底：模块化、可复用（引擎协议、chat 渲染 / 输出处理、metrics），并在更大规模集群里承担更多控制面工作。*

现场和温国鸿讨论到：多模型、每模型不同部署方案，天然更适合单独的上层，而不该全部塞进 vLLM 主仓；它和 Semantic Router「在不同模型之间选」也不完全是同一件事（重心可能一个在多模型路由，一个在同一模型多副本 / 控制面）。他表示会再回去看相关 0.20 / 0.3 一类发布里社区准备怎么做。转写这里较碎，以上是能对上课件「Gateway / Router」页的部分。`[1:09:57]`–`[1:12:54]`

![收束：不是一个分叉引擎](../slides/05_ppt_16.webp)

*官方课件第 16 页。Rust 前端 **不是一个 fork，也不是另一套推理引擎**；它作为可选前端嵌进现有 vLLM 架构。也不只是为了性能，而是当前端变复杂时，需要更好的架构。集成：**Already merged into main repo!** 页上划掉了「目前仍在 Inferact 仓库 / 集成 PR 即将合入、走 git submodule、PR #40848」等过时说明，说明到这次分享时已经合进主仓。欢迎试用和反馈。*

---

## 本期工程经验

- 先认清 **ZMQ 边界**：只换前端、不动 Python 引擎，是这次重构能落地的前提。
- 不要把 API Server 当成薄代理。chat template、分词、多模态、反分词、tool / reasoning、DP 内部均衡，都在前端侧变重；GPU 越快，这些 CPU 活越容易成为瓶颈。
- 用环境变量 **`VLLM_USE_RUST_FRONTEND`** 做对照实验，或用 **`vllm-rs serve`** 走纯 Rust 入口；wheel 里已经带上，不必自己从零编一套。
- Python 前端靠 **加 API 进程数（asc）** 换并发，短时能逼近吞吐，但进程协调本身就是技术债；预处理热点下默认 4 进程会把 TTFT 打到数秒。
- Tool parser **不要在流式路径上用正则**。用声明式组合子，并处理「半截特殊标记」这类 `safe_text` 问题；非流式必须复用同一套增量状态机，才能保证和流式结果一致。
- 可靠性和正确性，在 agentic（长对话、工具调用、结构化输出）里和速度同等重要。
- 多模型路由、PD 感知调度更像 gateway / 控制面，不必都塞进引擎仓；Rust 前端的分层 crate 是为了被这些上层复用。

## 本期重点回顾

1. Rust 前端是 **可选的 API Server 替换**，从 0.22.0 起提供；引擎仍是 Python，靠 ZMQ + MessagePack 对接。
2. 架构分成 **server / chat / text / llm / engine-core-client** 五层，流式是唯一主路径，非流式只是收集。
3. Tool 解析用 **parser combinators** 重写，强调声明式、增量、可移植和与全量路径的一致性。
4. 在 4×GB200、Qwen3-0.6B、concurrency=1024 的压力下，Rust 在 decode 敏感场景明显降低 TTFT；在约 10K 预处理热点上，默认 Python 前端会吞吐塌陷、TTFT 到秒级，Rust 仍可保持约 837 req/s、P90 TTFT 约 0.8 秒。
5. 它已经合入主仓，但仍有 API / 参数 / 模型覆盖缺口；长期方向是成为生产网关与路由器的可靠基底，而不是再造一个引擎。
