# 第 20 期：SI 的下一个拐点，vLLM-Omni 如何让模型边听边说

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（二十）：SI的下一个拐点，vLLM-Omni如何让模型边听边说** |
| 课件标题 | The Next Inflection Point in SI Interaction：How vLLM-Omni Enables Models to Listen and Speak Simultaneously |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 26 分 56 秒**（5216 秒） |
| 上传日期 | **2026 年 10 月 10 日**（Asia/Shanghai）；课件标注 2026 年 10 月，代表性 PR 统计截至 **2026 年 10 月 7 日** |
| 链接 | https://www.bilibili.com/video/BV1zRpg6REeh |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1wra131QZ8goDydgz1Cn9EeCNQl7c2MIc)。20 页（正文约 13 页 + 附录），已复制为 `slides/20_ppt_01.jpg`–`20.jpg`。PPTX 页序与页码不完全一致：文件第 20 页是目录（页码 02/13），附录页码为 A1–A6。课件内含较详细的演讲备忘。 |
| 主讲 | **刘维志**、**吴一辉**、**吴海燕**（均为 vLLM / vLLM-Omni 社区 committer 或 contributor，口播自我介绍） |
| 主持 | **汪志鹏** |

## 字幕与课堂情况

- 本笔记对照 **官方 20 页课件及其备忘** 与 **SenseVoice 转写**（`raw/transcripts/20_BV1zRpg6REeh.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:19 CST）整理。能力随模型和执行模式而异，不把某一种 demo 策略写成所有模型的固有能力。
- `[0:00:00]` 三位主讲自我介绍：**刘维志** 是 vLLM 社区 committer，此前做过相关分离工作，现在参与全双工；**吴一辉** 是 contributor，主要贡献过统一架构和 API 定义；**吴海燕** 是 committer，此前一直做语音模型的看护和优化。主持称这一特性大约三四个月前提出，当时框架还没有支持，过去几个月大约合入一百多个相关 PR（课件统计截至 2026-10-07 为 60+ 贡献者、160+ PR）。

## 这一讲先要认识的术语

- **全双工（full duplex）**：助手在说话时仍持续接收用户输入；native duplex 模型还可以在持续推理中根据新输入调整后续输出或让出话语权。
- **半双工 / turn-based**：体验上常表现为轮流发言。但 **turn-based execution 不等于半双工**：Qwen3-Omni + Server VAD 仍可在播放期间接收输入，由 VAD 与 commit 驱动新请求。
- **Native duplex execution**：一次持续推理过程中连续接收输入、输出回应，例如 PersonaPlex、MiniCPM-o 4.5、Nemotron VoiceChat。
- **Turn-based execution**：每个已 commit 的 turn 启动一次新的生成请求，例如 Qwen3-Omni + Server VAD、AURA。
- **LISTEN / SPEAK**：MiniCPM-o 4.5 一类 native 模型自己决定是否发言；它和 `response.cancel`、VAD 打断是不同入口。
- **Stream TTFP**：从输入开始到收到第一个音频包。TTFP 测的是首包到达，不是「真正开始回答」的交互质量。

![标题页](../slides/20_ppt_01.webp)

*官方课件第 1 页。SI 在这里按课件标题理解为人机 / 语音交互，不另做扩展解释。*

![目录（PPTX 第 20 页，页码 02/13）](../slides/20_ppt_20.webp)

*官方导出第 20 张，对应目录。正文：背景与交互、统一架构、性能与评测、工具调用与演进。附录：更细的架构、VAD 与打断、会话生命周期与恢复、跨机部署。*

![社区共建](../slides/20_ppt_02.webp)

*官方课件文件第 2 页（页码 01/13）。致谢 60+ 贡献者，160+ 相关 PR 已合入（截至 2026-10-07）。代表性 PR：Native duplex 运行时 #3907，Unified duplex 框架 #7413，OpenAI Realtime API #7285，Qwen3-Omni #7585，PersonaPlex #7695，Nemotron VoiceChat #6089，AURA #7633，取消后丢弃待发音频 #7644。贡献者 GitHub ID 以原页名单为准，这里不逐行抄录。*

---

## 第 1 章 交互体验：边听边说，并不只有一种做法

![从半双工到全双工](../slides/20_ppt_03.webp)

*官方课件第 3 页（页码 03/13）。时间线只说明先后和重叠，不是延迟或性能排名。摄像头轨道只代表具备视觉输入的示例。*

两种模式都可以做 **流式响应**（增量输出文本与音频），这不是全双工独有的。全双工多出来的是：**助手回应期间仍持续接收新输入**；对 native duplex 模型，还可以结合新输入调整后续输出或让出话语权。不要把所有 turn-based execution 都叫做半双工。

![不同模型如何处理实时交互](../slides/20_ppt_04.webp)

*官方课件第 4 页。控制方式取决于模型能力与所选 demo，不是一张万能清单。*

| 模型 / demo | 输入处理 | 回复控制 |
| --- | --- | --- |
| **MiniCPM-o 4.5** | 持续接收语音与视频 | 模型决定 LISTEN 或 SPEAK |
| **PersonaPlex** | 持续接收流式语音 | 生成语音或保持静默（模型自主） |
| **Qwen3-Omni + Server VAD** | 持续接收麦克风输入，配合 Server VAD | VAD 可停止播放，并在启用 `interrupt_response` 时取消服务端生成 |
| **AURA demo** | 按住说话，松开提交 | 按住时停止本地播放；服务端仍可能继续生成 |

底下三张机制卡要分开读：**模型自主发言**（PersonaPlex、MiniCPM-o 4.5）、**本地停播**（AURA 按钮、Qwen VAD demo，推理仍可能继续）、**服务端取消**（Qwen3-Omni + Server VAD）。PersonaPlex 上，显式 cancel 会重置对话上下文，断连后需新建 session。备忘还提醒：本地停播本身并不等于取消推理；PersonaPlex 按 **80 ms** 音频单位时钟（24 kHz 下 1920 samples），这是 codec/模型帧长，不是端到端时延保证。

![接口、会话与执行方式](../slides/20_ppt_05.webp)

*官方课件第 5 页。接口承载会话交互；执行方式决定模型如何处理输入。基于 OpenAI Realtime 消息协议扩展全双工；视频输入、playback feedback、session resume 按模型提供。*

| 接口 | 会话交互 | 模型执行 | 典型模型 |
| --- | --- | --- | --- |
| Chat Completions `/v1/chat/completions` | Request–response，可流式 | 每次请求一次响应 | Qwen3-Omni；MiniCPM-o 4.5（turn 模式） |
| Realtime Duplex `/v1/duplex` 或 `/v1/realtime?duplex=1` | Duplex session | **Native duplex**：持续推理中连续收输入、出回应 | PersonaPlex、MiniCPM-o 4.5、Nemotron VoiceChat |
| 同上 Realtime 接口 | Duplex session | **Turn-based**：每个已 commit 的 turn 启动新请求 | Qwen3-Omni + Server VAD、AURA |

另外还有独立的 turn-based Realtime 路径：`/v1/realtime?duplex=0`。

---

### 开场与 Demo 附近的现场问答（约 `[0:15:06]` 起）

- **全双工对模型选择要求是不是很高？既要语言模型快速解码，又要语音模型支持实时片段理解。** 是的，要求一定高。他们的目标是用统一框架和跨机部署优化，支持更多模型；以后更好的模型出来，可以按现有框架甚至总结出的 SLO，较快适配到 vLLM-Omni。
- **和 GPT Voice 的即时交流是不是一种技术方案？** 就全双工而言，各模型内部可能有差异，但整体链路实现上相近。全双工和半双工在架构上走 **同一套接口**，也是为了扩展。有人拿 GPT Live 和另一套（转写像 TML）比架构：主持感觉 GPT Live 的效果并没有想象中那么好，训练上限未必能摸到理论上限，数据也需要为「边听边说」做特殊构造（输入输出交叠成回合，格式和以前不同，还可能要加 thinking 一类）。
- **Demo 会开源吗？PPT 会放出来吗？** 都会。PPT 跟直播回放一起上传。开源 Demo / Web UI 可以在 vLLM-Omni 仓库看到。
- **部署需要联网吗？能本地部署吗？** 需要能连到模型所在的服务器。若是私有化、权重都在自己网络里，就连私有网络，不必再连外网。单机部署也可以，可能走另一套 API，功能和网页上的双工 API 不完全一样（口播区分了 OpenAI 风格接口和双工 Web 接口）。
- **H800 是 8 张卡还是 1 张卡在部署？一张机器能 serve 多少用户？** 当时现场这个 Demo **是一张卡**。不同模型部署形态不一样：有的 Demo 用的是大约 **两张 H200**。一张 H800 能同时服务多少用户，现场没有给出一个可以外推的固定数字，不编造。
- **调度系统很难写吧？** 后面由吴海燕 / 吴一辉介绍。
- **全双工训练和其它 TTS 训练有什么不同？** 他们主要关注推理，训练不是本场重点；不同流派做法不同，数据往往要为交叠的听说回合特殊构造。
- **vLLM-Omni 和 vLLM 框架有什么区别？** 可以看以前的直播，以及在 NVIDIA 相关会议（口播像 GTC / expert 分享）上由主讲做过的介绍：Omni 是在 vLLM 框架上为多模态 / 双工作的扩展。
- **京东电话客服也是类似技术吗？感觉实时性很高。** 现场估计更接近「豆包」那一类：有声音感知模型，本身不一定是原生全双工，但数据更好拿、如果打磨得好，大概可以拥有大约 **95%** 的原生全双工能力（这是口播里的定性估计，不是评测表）。

---

## 第 2 章 统一架构：会话控制、插件和有界输出

![分层架构](../slides/20_ppt_06.webp)

*官方课件第 6 页。Duplex WebSocket 与 Python 会话共用引擎侧会话控制、模型插件和有界输出传输。*

- **API Server**（API / Python 事件循环）：协议收发、连接绑定、event replay。
- **EngineClient**：session handle、command / event 路由。
- **Duplex Orchestrator**（同一进程、独立事件循环）里有三块：
  - **Session Manager**：创建 / 关闭 / 恢复会话，管理 lease；检查容量与积压，分发 command；管理有界 output buffer，清理过期会话。
  - **Session Runner**：每个 session 一个，按序消费 mailbox；处理 input / commit / cancel / Stage output；推进 response，更新 history / playback。
  - **Model Plugin**：声明能力，准备运行与采样参数；提供会话缓冲，构造 chunk / turn 输入；解释模型输出，适配后续 Stage 策略。
- **Stage 执行进程**：Scheduler + Worker，负责计算、KV 与流式缓存。

![全双工 workflow](../slides/20_ppt_07.webp)

*官方课件第 7 页。*

建立会话时，EngineClient 先创建 handle + buffer，Manager 完成准入并共用该 buffer，再返回结果。之后用户的音视频以 command 进入 Runner mailbox，构造输入并提交 Stage；下一块输入持续到达，与 Stage 计算 / 输出交叠。Stage output 写入每会话的 output buffer，再经 `handle.events()` 泵到 API，变成文本 / 音频 playback。playback ACK 回到 Runner 更新播放进度。Native 模式把输入追加到持续请求，Turn-based 在 commit 后启动新请求，**两种模式均可持续接收输入**。Session event ACK 在 API 层处理；history 更新依模型能力而定。

![从输入到语音：Stage 与状态](../slides/20_ppt_08.webp)

*官方课件第 8 页。native duplex 续用计算状态；turn-based 根据历史构建新请求。PCM 是波形，audio tokens 是 codec 编码，KV 是 attention cache。*

| 模型 | 执行 | 输入 | 保留什么 | Stage 链（按页上标注） |
| --- | --- | --- | --- | --- |
| PersonaPlex | native | PCM，80 ms/帧 | 计算状态：S0 KV + Mimi encoder，S1 Mimi decoder | S0 Talker（Mimi 编码、Temporal、Depformer）→ S1 Code2Wav（Mimi → 24 kHz PCM，8 组 audio codebooks） |
| MiniCPM-o 4.5 | native | PCM + 视频 | 计算状态：S0 LLM KV + 音频状态；LISTEN 保留活跃请求 | S0 LLM → S1 Talker → S2 Code2Wav；SPEAK 时带文本 + 特征 |
| AURA | turn-based · commit | PCM + 视频 | 对话历史：ASR 文本 + 视频片段 + 助手文本 | S0 ASR → S1 Thinker → S2 Talker → S3 Code2Wav |
| Qwen3-Omni | turn-based · commit | PCM + 图像 | 对话历史：用户音频 + 图像 + 对话文本 | S0 Thinker → S1 Talker → S2 Code2Wav |

![连接恢复](../slides/20_ppt_09.webp)

*官方课件第 9 页。支持 session resume 的是 MiniCPM-o 4.5、AURA、Qwen3-Omni 与 Nemotron VoiceChat。必须在 session 有效期间，重新连到同一个仍存活的 API 进程。事件 replay 依赖保留窗口；进程重启后要新建 session。PersonaPlex demo：断连后新建 session，并重新应用原有音色与 persona。*

恢复三步：客户端保存 session ID 与最新 resume token（Python WebSocket SDK 会管理这两项）；新连接首条消息发 `session.resume`，并保存 `session.resumed` 返回的新 token；提供最后接收的 event sequence 做续传，所需事件已缺失则新建 session。

---

架构附近补答：

- **怎么知道打断发生在哪里、怎么更新历史？** 客户端可通过 **playback acknowledgement** 一类事件发给 API server，内部的 session manager 据此记录并更新 session 状态。
- **文本已经生成之后，再按播放进度裁切、拼到下一轮，是在 API Server 做的吗？** 不是。统一框架里 API 是比较薄的前端，主要做一些简单检测（例如有没有漏掉的东西）；具体处理会交给 **model plane** 抽象，让每个模型有自己的弹性。
- **有没有 reference audio？是固定的吗？** 以 MiniCPM 为例，**可以自己设置** reference audio，选一个喜欢的声音当语音助手。
- **支持国产 GPU 吗？昇腾大概要什么型号才能到刚才的效果？** 支持昇腾 NPU。具体型号现场没有给出可外推的清单。有的模型路径在 0.3.0 里已有，Qwen-Omni 在那个历史节点上可能还没支持好，需要看 upstream。双工执行流这几家大体都有。
- **能不能跟「顺阳」那边 realtime H3 搞联动？** 工业界往往不太喜欢「一个模型做所有事」，更习惯搭管线来做有商业价值的多模态 API。后面可以多交流，看框架能否帮忙做适配。
- **现在效果差强人意，是语音转文本不行，还是语言模型不行？** 两方面都有：开源模型有时相对弱一些，框架接入上也还有一些精度 bug，他们在持续改。
- **全双工如果解决了，世界模型那边是不是也有类似框架？** 全双工更偏向实际使用；世界模型更探索「让模型理解世界」，例如游戏场景，目标和展示方式不一样。

---

## 第 3 章 性能、评测、工具调用和路线图

![性能优化](../slides/20_ppt_10.webp)

*官方课件第 10 页。原则是减少重复工作，让 GPU 更多时间用于有效计算。页上有 H100 Chat Completions 的 Audio RTF 曲线（Seed-TTS，2026-09-09 至 2026-10-08；虚线跨越无同配置测试记录的日期）。Audio RTF = 音频生成耗时 / 输出音频时长，按请求取平均，越低越好。具体曲线数值以原图为准，这里不从像素估数。*

四类优化及当时覆盖的模型：

- **CUDA Graphs**：复用准备好的 GPU 执行流程。MiniCPM-o 4.5、Qwen3-Omni（图像）、PersonaPlex。
- **Kernel fusion**：合并小操作。MiniCPM-o 4.5。
- **Session batching**：把多个会话的新音频帧合成一批。PersonaPlex。
- **Incremental decoding**：保留解码状态，只处理新增 chunk。PersonaPlex。

![从首包到持续交互质量](../slides/20_ppt_11.webp)

*官方课件第 11 页。结合 OmniInteract、Omni-DuplexEval 与延迟、流式输出指标。比较时需统一计时窗口；覆盖范围因模型而异。*

- **首音频延迟**：Stream TTFP 的 p50 / p95，从输入开始到收到首个音频包。
- **持续输出**：Response RTF、chunk 间隔，关注停顿与播放缓冲。
- **长会话与并发**：持续时长、session 数、峰值显存和资源回收。
- **交互质量**：何时回应、回应内容、音视频理解。TTFP 不能替代「真正何时开始回答」的交互测评。

![工具调用](../slides/20_ppt_12.webp)

*官方课件第 12 页。基于已有路径扩展统一双工框架中的支持。*

当前已支持：Qwen3-Omni Realtime 的工具调用解析（`/v1/realtime?duplex=0`）；Nemotron VoiceChat 在统一 native duplex 中的工具调用与结果回填。通用闭环是：模型输出工具名称 + 参数 → 应用执行外部函数 → 按 `call_id` 回填 → 模型续生成。接下来要明确执行期间是否继续接收用户输入、输出语音；处理打断、超时、重复及迟到结果，避免旧调用影响新一轮；框架提供公共逻辑，模型走 plugin。计划扩展 Qwen3-Omni unified duplex、AURA 与 JoyAI。

![Roadmap](../slides/20_ppt_13.webp)

*官方课件第 13 页（页码 13/13）。*

近期：JoyAI 接入 unified duplex；通用工具调用（打断、超时、迟到结果）；Semantic VAD（结合语义与上下文判断用户是否说完，接入 commit 与 response 策略）；扩展 OmniInteract / Omni-DuplexEval 的模型、任务和回归。远期：更长且稳定的连续会话（context / history，延迟与内存随会话延长保持稳定）；扩展到多个 API worker（在现有 Stage replica 之上，增加跨 API frontend 的会话路由与归属管理）。

---

## 附录

![A1 更细的执行链路](../slides/20_ppt_14.webp)

*官方课件第 14 页。普通输出经每个 session 的有界 buffer 传递，由 API 与 Orchestrator 线程共用。PersonaPlex 示例里 Talker（Stage 0）到 Mimi Code2Wav（Stage 1）在同机用共享内存传音频编码。StagePool 选择 replica 并保持 request affinity；replica 可以在本机或远端，走 ZMQ。*

![A3 Acoustic VAD 与 Semantic VAD](../slides/20_ppt_15.webp)

*官方课件第 15 页（页码 A3）。常见组合是 Acoustic VAD 检测停顿，再由 turn-end detector 判断是否说完。开源例子：SILERO VAD + PIPECAT SMART TURN v3.2。页上的句子是「帮我订明天的……［停顿］……去北京的机票。」Silero 区分语音 / 非语音，Smart Turn 判断话轮是否完整。VAD 可减少非语音噪声误触发；音频降噪和打断意图识别是独立能力。Server VAD 的 commit / cancel 策略由 Runner 执行，检测计算在其事件循环之外。较重的语义模型计划接入 Omni Stage；当前 Acoustic VAD 走 CPU thread pool。*

![A4 断连、cancel 与 close](../slides/20_ppt_16.webp)

*官方课件第 16 页。MiniCPM、AURA、Qwen3-Omni 与 Nemotron 支持活跃会话续接；PersonaPlex 断连即关闭会话。默认：断连 grace **30s**，idle TTL **300s**，replay **60s / 8 MiB**。客户端需另行停止已缓存的播放音频。*

| 触发 | 正在执行的工作 | 会话与恢复 |
| --- | --- | --- |
| 断连（支持续接的模型） | 可继续生成，记录后续事件 | grace 内、会话仍存活时可续接 |
| `response.cancel` | 终止生成，丢弃尚未发出的输出 | session 保留；PersonaPlex 重置模型上下文 |
| `session.close` / lease 过期 | 终止并清理关联请求 | 会话结束，需新建 |

![A5 跨机部署](../slides/20_ppt_17.webp)

*官方课件第 17 页。单个 API worker 持有 duplex session；Head 连接本机及已注册的 headless Stage。**duplex 当时不支持多 API worker**，跨机传输需配置网络 connector。*

步骤：统一模型拓扑并设 `session_mode: duplex`；stage-id 0 启动 Head（单个 API worker + 本机 Stage），给出 master 地址；其他节点以同一 master、各自 stage-id 启动 headless 并向 OmniMaster 注册。

![A6 参考代码入口](../slides/20_ppt_18.webp)

*官方课件第 18 页。阅读时按层找：`OmniDuplexSessionHandler`（协议与 replay）、`DuplexOmni` / `DuplexSessionHandle`、`DuplexOmniEngine` / `DuplexOutputBuffer`、`DuplexSessionManager` / `DuplexSessionRunner`、`DuplexOrchestrator` / `StagePool`，以及 Scheduler / Model Worker。*

![A2 模型发言决策与 VAD 打断](../slides/20_ppt_19.webp)

*官方课件第 19 页（页码 A2；在 PPTX 里排在若干附录之后）。LISTEN 是模型决策，和两条取消路径不同。*

同一段实时会话里，native 路径是新输入持续进入模型计算，由模型决定继续发言或让出话语权（MiniCPM-o 4.5 的 LISTEN / SPEAK，已排队音频可继续播放）。VAD 路径是检测到用户发声就打断当前回复，静音达到阈值后 commit、启动新请求（Qwen3-Omni + VAD）。取消入口有两条：显式 `response.cancel`，以及用户发声触发 overlap policy 的 VAD 打断（复用底层取消逻辑，客户端停止播放）。

---

### 收尾问答（约 `[1:21:42]`）

- **Omni 的核心开发者都是 Inferact 吗？招人吗？难不难？在中国招吗？** Omni 仓库主要是 **社区开发者** 在做，可能会有一些 Inferact 同学帮忙，但肯定不是 Inferact 做主力。对 Inferact 感兴趣可以投简历。Omni 本身是开源项目，不要把它理解成一家公司的招聘入口。
- **视频 RTF 如何？** 现场没立刻对上这个问题的口径，没有给出数字。
- **和某套「S mini」比起来如何？** 要测了才知道，现场不做口头排名。
- **有没有 RL 的需求 / 是否在做？** 几位都说没听说过专门这条。感觉强化学习目前更多还在语言模型上，其它模态有人尝试，能否真正落地仍打问号。

主持预告下一场可能是现场的 vLLM workshop 分享，不一定再专门请嘉宾。`[1:26:56]` 结束。

---

## 本期工程经验

- 先分清三件事：接口（Chat Completions 还是 Realtime Duplex）、会话交互（一次请求一次响应，还是长 session）、模型执行（native 持续推理，还是每个 commit 新开请求）。把 turn-based 一律叫做半双工，会把 Qwen + VAD 这种「播放期间仍在收输入」的路径讲错。
- 本地停播、服务端取消、模型自己选择 LISTEN，是三个入口。停播不等于取消推理；Qwen VAD 要取消生成需打开 `interrupt_response`；PersonaPlex 的显式 cancel 会重置上下文。
- 架构上，API 事件循环和 Orchestrator 要拆开，输出走 **每会话有界 buffer**，Runner 按序消费 mailbox。Native 把输入追加进持续请求，Turn-based 等 commit 再开新请求，但都可以在生成期间继续收输入。
- 不同模型保住的状态完全不同：PersonaPlex / MiniCPM 续用 KV 和 codec 状态；AURA / Qwen 主要保住对话历史再重建请求。Stage 链条（Talker、Code2Wav、ASR、Thinker）不要混用。
- Session resume 只对仍存活的同一 API 进程有效，且依赖 replay 窗口。默认 grace 30s、idle 300s、replay 60s / 8 MiB。PersonaPlex demo 断连即新开 session。进程重启不能续。
- 性能优化要对着重复工作来：CUDA Graph、融合、多会话组批、增量解码。评测不要只报 TTFP，还要看 RTF、chunk 间隔、长会话内存和「何时该说话」的交互质量。
- 当时 duplex **还不支持多 API worker**：跨机只能把 Stage 做成 headless replica，session 仍由单个 Head Orchestrator 持有。
- 工具调用要处理执行期间是否还听还说，以及迟到结果不要污染新一轮。Acoustic VAD 容易在句子中间的停顿处误 commit，所以会规划 Semantic VAD。
- 全双工和半双工可以走同一套接口，但「能边听边说」对模型和数据都更苛刻，不要默认和电话客服管线、世界模型、或某一家 Voice 产品是同一套方案。私有化部署不必连公网，但必须连得上模型所在的服务器。Demo 用几张卡、什么型号，随模型而变，现场出现过单卡 H800 和两张 H200 等例子，不能外推成容量公式。
- 打断位置和历史更新靠 playback acknowledgement 一类事件进 session manager，不要假设都在薄薄的 API Server 里裁切文本。Reference audio 在 MiniCPM 一类模型上可以自选。效果不好时要同时查开源模型能力和框架精度 bug。

## 本期重点回顾

1. vLLM-Omni 用统一的 Realtime / duplex 会话框架，让模型在说话时仍能听；到 2026-10-07 已合入 160+ 相关 PR，覆盖 PersonaPlex、MiniCPM-o 4.5、Qwen3-Omni、Nemotron VoiceChat、AURA 等。
2. Native duplex 与 turn-based 是两种执行方式，都可以流式输出；前者在一次推理中连续使用新输入，后者由 commit / VAD 启动新请求。
3. 运行时按 API Server、EngineClient、Session Manager / Runner、Model Plugin、Stage Worker 分层，输出经有界 session buffer 传递。
4. 性能手段包括 CUDA Graphs、kernel fusion、session batching 和增量解码；评测看 Stream TTFP、Response RTF、长会话稳定性和交互质量。
5. 近期路线是 JoyAI、通用工具调用、Semantic VAD 和更完整的评测；远期是更长会话和跨 API worker 的归属管理。
