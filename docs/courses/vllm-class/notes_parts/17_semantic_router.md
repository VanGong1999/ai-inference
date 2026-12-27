# 第 17 期：vLLM 语义路由器——探索多模型系统智能的边界

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十七）：vLLM语义路由器-探索多模型系统智能的边界** |
| 课件标题 | Building the System of Many Models：Open-Source Semantic Routing |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 25 分 12 秒**（5112 秒） |
| 上传日期 | **2026 年 9 月 19 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV13Jeh68Eam |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/17Owgii0LX5G6P_AnB4V9wA149HCrGyL4)。21 页，已复制为 `slides/17_ppt_01.jpg`–`21.jpg`。Drive 文件本身是 PDF。 |
| 主讲 | **Xunzhuo (Bit) Liu**，课件署名 vLLM Semantic Router Co-founder & Core Maintainer，Senior Member of Technical Staff @ AMD |
| 项目 | [github.com/vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) |

## 字幕与课堂情况

- 本笔记对照 **官方 21 页课件** 与 **SenseVoice 转写**（`raw/transcripts/17_BV13Jeh68Eam.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:08 CST）整理。该期视频目录没有分章，正文按课件结构划分，并按口播补了时间戳和现场问答。
- 转写对英文专名不稳定（Semantic Router、Mixture-of-Models、vLLM-SR、VELA、Dynamo 等），正文按课件纠正。课件上的人名引用只保留页上已给出的短句，不另行扩充语境。主持在结尾称主讲为 **迅哲老师**，与课件 **Xunzhuo (Bit) Liu** 对应。

## 这一讲先要认识的术语

- **Mixture-of-Models（MoM / 模型混合物）**：对调用方只暴露一个模型身份（例如 `vllm-sr/mom-balanced-v1`），背后是异质模型和算力池。路由是机制，**组合出来的模型才是产品**。
- **vLLM-SR / Semantic Router**：语义路由层。它补的是 serving 不会做的那件事：在转发之前，先根据 intent、复杂度、隐私、模态、会话和偏好，选择逻辑模型与执行路径。它 **不替代** vLLM 或 Production Stack。
- **Two-Tier AI Gateway**：第一层 Provider Gateway 面向跨云厂商的统一 API、密钥、配额和可观测性；第二层 Inference Gateway 面向自建舰队的负载、排队、前缀缓存亲和和 PD 分离。
- **Signals → Decisions → Execution**：从意图、安全、复杂度等异质信号，走到可治理的决策，再落到具体模型路径。协作形态包括 Select、Cascade、Fusion 和 Workflow。

![标题页](../slides/17_ppt_01.webp)

*官方课件第 1 页。核心转变：碎片化的模型和异构算力之后，基础设施要变成「一个 Model API，背后是 Mixture-of-Models」。*

![主讲人](../slides/17_ppt_02.webp)

*官方课件第 2 页。Xunzhuo (Bit) Liu，路径是 Cloud Infrastructure → AI Infrastructure。页上还列出其在 Envoy Gateway、Istio/Kiali、Envoy AI Gateway、Aeraki Mesh、Higress、vLLM AIBrix、Kubernetes WG AI Gateway、Gateway API、Merbridge 等项目中的角色。*

`[0:00:00]` 起主讲自我介绍：AI 时代以前主要做 **L7 / L4 网络** 与服务网格相关的开源（与第 2 页项目列表一致）；现在则是把过去的 expertise 演进到 AI 场景，对他个人有点像一段 auto-research。随后进入「路由在 AI 时代的第一性原理」：旧的 API 网关可以统一 API，却没有统一协议；而现在请求里的执行与结果可以更标准化地提取，这些信息是 **富含语义的**，路由因此必须改变。学术侧他提到大约 2024 年有组织提出过 RouteLLM 一类工作，但更偏研究项目；产业侧则是模型越来越多、模型之间的能力差距越来越大、可部署位置也更杂。网关 / router 正处在 **模型与人、以及 Agent 与模型之间**，是做这层决策的合适位置。项目在 **2024 年** 就做过 POC，到 **2025 年** 有了比较好的 timing 才发布，并不是只做了几个月。

---

## 第 1 章 问题变了：网关还要理解语义 `[约 0:05 起]`

![两层 AI 网关](../slides/17_ppt_03.webp)

*官方课件第 3 页。*

企业 AI 流量被拆成两层：Provider Gateway 跨提供商，做统一 API、API Key、token 配额和可观测性；Inference Gateway 在自建舰队内部做负载、排队、前缀缓存亲和和 P/D 分离。页上的追问是：当每个请求都带着含义时，Gateway 还应该多做什么？

![碎片化改变了问题本身](../slides/17_ppt_04.webp)

*官方课件第 4 页。*

模型有大、小、混合推理、专用、开源和闭源；算力有 CPU / GPU / NPU，成本和能耗不同；位置在云、数据中心或边缘；偏好则在质量、时延、成本和隐私之间权衡。课件的判断是：DeepSeek 开源模型之后，这种碎片化更明显；网关已经知道提供商和副本，它是做下一步决策的合适位置。

![如果路由器能理解语义](../slides/17_ppt_05.webp)

*官方课件第 5 页。公式是 intent(prompt, context) → compose(model, mode, tools)。*

语义层要在转发之前预先分配智能：请求侧看到 intent、domain、risk，执行侧落到异构模型池。全过程保持透明。

![为什么是这个时间点](../slides/17_ppt_06.webp)

*官方课件第 6 页。Right time, Right people, Right community。*

时间线：Early 2025 孵化语义路由原型；**7 AUG** GPT-5（Auto）让自动路由被看见；Late Aug 这个想法遇到 serving 社区并开源；**SEP 2025** 公开发布。

![vLLM-SR 在哪一层](../slides/17_ppt_07.webp)

*官方课件第 7 页。语义路由补的是 serving，而不是取代 serving。*

调用方仍然看到 **一个 Model API**（OpenAI 风格 / Anthropic）。SR 负责选出逻辑模型，依据 intent、复杂度、隐私、模态、session 和偏好。Serving 层（vLLM Production Stack、llm-d、AIBrix、Dynamo 等）继续做负载、排队、KV locality 和 P/D，也可以接到外部引擎或外部提供商（页上点名 openrouter）。一句话：SR 决定 **what**，serving 决定 **how / where**。

口播把初衷说成：系统里需要一层，能在众多模型、不同硬件和不同部署位置之上，先 **理解 query**，再决定用什么模型、什么 mode（例如 reasoning 以及 reasoning effort）、偏好哪些工具，从而在语义查询和异构模型之间做编排或选择。

### 开场问答（约 `[0:15:01]`）

- **Semantic Router 和 JEV（口播又作「建为」，以弹幕/项目名为准）有什么区别？** 对方是最近的一家创业公司，口播称其与 OpenAI 生态里某位创始人有关（具体身份转写不清，不写死）。他们提出一个 **decision engine**：用户把非结构化数据送进去，得到结构化决策（例如 prompt 的复杂度、该怎么决策）。这和 SR 里「把非结构化输入变成决策，再交给外层网关去路由」有一部分完全对得上，但做法和场景不完全一样——SR 把这层放在 **路由这里，放在模型与用户 / Agent 之间**。主持也关注过该项目，当时好像连论文和训练方法都还没有公开。主讲觉得背后的 idea 说得通：做工具调用时往往不需要很长的文本说明，只要选项和概率就能较精准地调模型。他好奇每个选项的比例是怎么训出来的，**猜测**多半是 encoder-based 的模型做完前向后得到各 label 的分数，但这只是猜测；如果对方开放 API，就可以研究，甚至尝试蒸馏。
- **最新的 VELA 模型和以前用的有什么区别？为什么要迁移？** 他们把 SR 内部的一批模型重新训练了一遍。口播把 VELA 说成更系统化的一组模型：从（编码 / 文本）到 embedding、rerank、训好的 classifier，以及一些多模态 embedding。重训主要是提高此前模型的准确率，以及在不同 **context window** 下的稳定性，相当于把路由内部的 encoder 模型做了一轮升级，也是以后系统化发布新模型（1.0 之后可能有 2.x）的起点。

---

## 第 2 章 第一个可测的决策，以及从「选一个」到「一起工作」

![该不该推理：第一条可测决策](../slides/17_ppt_08.webp)

*官方课件第 8 页。声明：REPORTED BASELINE，结果是实验特定的。*

第一条收窄后的路由决策是：用 **ModernBERT** 做 `model:auto`，把请求分成 **FAST PATH**（简单 → 高效）和 **REASONING PATH**（复杂 → 审慎）。报道的影响是：

- MMLU-Pro 准确率 **+10.2 pp**
- 时延 **−47.1%**
- token 消耗 **−48.5%**

窄问题让行为和收益都可以测量。

![两条路径不够](../slides/17_ppt_09.webp)

*官方课件第 9 页。要从静态分类，走到由可扩展信号驱动的决策架构。*

异质信号包括学习到的和启发式的：Intent、Complexity、Safety、Context Len、Language、Feedback 等。链路是 Signals → Decisions → Execution。页上给了一条示意规则（排版有个别词不清，原文接近）：`(Intent Math) AND (Low Safely OR Context Length Under 8K) NOT (Unsatisfied Feedback) -> Decision A -> Model A`。其中课件排版作 `Low Safely`，按语义应是 **Low Safety**；口播讲信号时用的也是 Safety 这一类因子，没有把它读成另一个术语。

![智能必须可治理](../slides/17_ppt_10.webp)

*官方课件第 10 页。一条路由要可扩展、可观测、可版本化、可延伸。*

六层：1 Signals（证据）→ 2 Projections（含义）→ 3 Decisions（策略）→ 4 Algorithms（执行）→ 5 Plugins（动作）→ 6 Models（结果）。

![从选模型到模型协作](../slides/17_ppt_11.webp)

*官方课件第 11 页。要释放的是集体智能。*

四种形态：

- **SELECT**：选最合适的一个；
- **CASCADE**：升级 / 逐级加码；
- **FUSION**：比较并综合；
- **WORKFLOW**：微型 Agent，例如 thinker、worker、verifier。

![路由器能否让模型变得更好](../slides/17_ppt_12.webp)

*官方课件第 12 页。标题是 Realtime Test-time Scaling in vLLM-SR，与多模型协作。副标题：用开源模型的协作打败前沿模型。具体对照模型和评测协议以原实验为准，这里只记录页上给出的分数和口径。*

| 基准 | 分数 | 口径 |
| --- | ---: | --- |
| LiveCodeBench | **92.6** | Jan–Apr 2025，175 题作为分母 |
| GPQA-Diamond | **96.0** | 50 题的 formal subset |
| Humanity’s Last Exam | **47.1** | VSR Hybrid，2,158 道纯文本题 |

![同一场系统级转变](../slides/17_ppt_13.webp)

*官方课件第 13 页。有人直接点名 vLLM-SR，有人谈论的是同一场转变。页上把五条声音分成直接项目引用、公开项目信号、系统论题、官方项目特性和产业视角。短句按课件原文摘录，不补充语境。*

- Satya Nadella（Microsoft Chairman & CEO）：“Think of it as a meta model.”
- Clément Delangue（Hugging Face Co-founder & CEO）：“The future is multi-models.”
- Mark Papermaster（AMD CTO & EVP）：“We’ve become system optimizers.”（课件写作 PAPERMASTER）
- Chris Wright（Red Hat CTO）：Enterprise AI needs control over cost, privacy, and policy.
- Jensen Huang（NVIDIA Co-founder & CEO）：A smart router sends every task to its best-fit model.

页脚统计：2 条直接项目信号、1 条官方项目特性、2 条系统级视角。

---

## 第 3 章 生态、MoM 产品形态，以及开源方向

![使用、评测和生态信号](../slides/17_ppt_14.webp)

*官方课件第 14 页。从实验想法走到生态。页上公司与机构名称按原文列出，不引申为已公布的商务合作细节。*

三类信号：Public use / evaluation（例子包括 UBS、ROCm，以及 vLLM-SR 被纳入开源栈）；Research + ecosystem（页上列出 Microsoft、Red Hat、IBM、HuggingFace、Liquid AI、Intel、NVIDIA、DaoCloud、Delta 等，对应 recognition / integration / contributions）；POC / discovery（AI21、Bayer 等，以及额外的评测兴趣）。

![这个品类已经出现](../slides/17_ppt_15.webp)

*官方课件第 15 页。成熟度是混合的：已上线、预览、开源、实验都有。独立系统，仅作品类语境。*

- 产品体验：Cursor Router、Kilo Auto Model——模型选择进入产品 UX。
- 企业与云：Databricks Smart Routing、DigitalOcean Inference Router——路由变成受治理的服务。
- 开源基础设施：NeMo Switchyard、LiteLLM Auto-Router、Lemonade Router、Plano Router。页上注：Plano 为 OSS，Katanemo 于 **2026 年 4 月** 被 DigitalOcean 收购。
- 多模型智能：Sakana Fugu、OpenRouter Fusion——选择扩展成组合。

页下还放了一组 **Microsoft AI / MDASH** 数字，作为同一品类的对照（不是 vLLM-SR 自己的主结果）：MAI-CYBER-1-FLASH 放进 MDASH，最多约 **90%** 的请求走 MAI-CYBER-1-FLASH，最难的 **10%** 交给 GPT-5.4；**95.95% ANY-CRASH**，相对此前 MDASH 组合 **节省 50%**；harness 里有 100+ agents，final-submission **86.3%**。口播把这些数字作为同一品类的产业对照提起，没有在现场逐步重新推导定义，完整口径仍以课件和原始评测说明为准。

![七个工作组](../slides/17_ppt_16.webp)

*官方课件第 16 页。方向 → 工作组 → 领域 → 有界 epic → 被接受的 issue。*

| # | 工作组 | 负责什么 |
| --- | --- | --- |
| 01 | MoM & Routing | 模型池、版本化配方、协作和配方生命周期 |
| 02 | Router Models & Inference Runtime | 路由模型家族、带类型的信号、可扩展推理运行时 |
| 03 | Data Plane & Networking | 网关与独立路径、流式、可靠性和性能 |
| 04 | Enterprise & Environment | 多租户、配额、可观测性、生命周期和硬件 |
| 05 | Agentic & Context | 上下文、记忆、会话边界，以及安全的模型 / 工作流切换 |
| 06 | Developer Experience & Ecosystem | CLI、Dashboard、文档、agent skills、集成和贡献者体验 |
| 07 | Evaluation & Quality | 共享评测契约、基准、结果和回归门禁 |

![什么是 Mixture-of-Models](../slides/17_ppt_17.webp)

*官方课件第 17 页。目标：提高精度、降低成本、执行安全约束、贴合领域。把每一种负载匹配到正确的模型和正确的算力。*

调用方看到的是一个虚拟模型，例如 **`vllm-sr/mom-balanced-v1`**。系统在背后对 specialist、frontier、small 等池做 Choose / Cascade / Collaborate。**路由是机制，组合模型才是产品。**

![用户视角：MoM 就是一个模型](../slides/17_ppt_18.webp)

*官方课件第 18 页。一个 API 契约，一个模型身份，客户端不必自己做路由。*

Codex、Claude Code、OpenCode 等兼容 agent 都调用同一个 `model: "vllm-sr/mom-balanced-v1"`（名字、变体、版本）。评测也按单个模型做端到端，页上再次列出 GPQA-Diamond、Humanity’s Last Exam、LiveCodeBench 三类任务。

![构建者视角：WRP](../slides/17_ppt_19.webp)

*官方课件第 19 页。共同设计 Workload–Router–Pool。*

系统级配方由信号驱动决策，决定进入哪个合格模型池。vLLM Semantic Router 是 MoM 的控制运行时；模型池可以是开源或闭源、异质的。执行路径既有当前引擎路径，也有集成路径；部署目标包括数据中心、边缘 / 本地和专用路径。在线到离线的优化闭环吃 traces、outcomes 和 cost。系统级模型和单模型的对比维度包括质量、调用 / token、时延、硬件 / 能耗、提供商花费和安全。

![MoM 在真实世界的价值](../slides/17_ppt_20.webp)

*官方课件第 20 页。同一个模型身份覆盖边缘、企业、云和数据中心。*

- Edge / Personal & Local AI：按隐私、时延和复杂度，在本地与云模型之间路由。
- Enterprise / On-Prem Hybrid：敏感、领域内的工作留在本地，前沿能力在受控条件下使用。
- Cloud / MoM-as-a-Model：把版本化的 MoM 模型发布到公共模型端点。
- Data Center / Hybrid Inference：把通用和专用推理技术协调成一个池。

一句话：MoM 把异构变成可测量的优势。

![收束](../slides/17_ppt_21.webp)

*官方课件第 21 页。Open models、open systems、measurable intelligence。三件事：把引擎做出来，把配方发布出去，用开源和公开证据证明这个系统。组合是 vLLM-SR × vLLM × 开源模型 × 开源算力。*

### 中段与收尾问答（约 `[0:34:10]`、`[1:20:00]`）

- **多轮或 Agent 请求里 KV 复用很重要，同一轮对话还适不适合换模型？重算代价会不会太大？** 这是个被很多人提到的好问题。从聊天走到 Agent 之后，路由算法更复杂：聊天往往一来一回，Agent 的一个 session 会很长，**何时换模型、何时不换**变得更关键。长 session 里如果完全不复用，延迟会变高；如果混乱地换模型，成本还可能不降反升。所以需要 **session awareness**（后面还会展开，现场先点到为止），并且这会一直值得优化。它不仅和推理有关：在相同模型架构之间做 reuse 时，怎样减少 prefill、怎样在不同模型之间接上 KV，以及换模型时 **该带哪些 context、不该带哪些**，都是研究问题。有些架构限制；几年前就有关于跨模型 reuse 的论文，他们也在写新的工作。本质是 **降低 model switch 的代价**，以优化 Agent。不同模型的 KV 不是无条件可 reuse。
- **Semantic Router 和 NVIDIA Dynamo、以及和 vLLM Router 有什么区别？** Dynamo /（口播还点到一类 inference stack）本质上做的是 **inference routing**：一个模型内部有几个 Prefill / Decode、用什么并行策略、几个 worker 之间怎么路由，是和推理优化 work well 的那一层。SR 在更上层，管理的是 **模型级 endpoint**，为用户做更智能的选择，两者是 **互补** 而不是替代。有同学问「是不是 decision 后面还要再挂一个 MoE / 模型路由」。他认为这是比较好的架构：**两层路由各做各的**——例如 vLLM（或 Dynamo）关注模型内部 / 副本之间的路由，Semantic Router 关注 **模型与模型之间** 的路由。主持结合前几期 K3 生产部署补充：现在有了中心化的 KV 管理之后，vLLM Router / Dynamo 很大一部分工作反而变成了把算力打满的负载均衡；传统 round-robin 一类算法在这种 workload 上不够用。Semantic Router 更像放到再上一层（口播比作接近 Gateway / K8s 服务入口那一层的智能路由），关注的是语义和 **系统与模型、工作负载必须共设计**。
- **Decision stage 里这些并行信号怎么融合成最终决策？** 他认为 SR 比较好的一点是这部分 **可解释、可编程**：signal 变成 decision 的过程可以先由人编写。高层信号输出是比较明确的决策因子，可以人为编排成表达式，落到某个模型。随着 signal 变多，怎么编写路由逻辑、怎么加权 / 做 prior，会逐渐变成 **agent-driven**：用评测和最初的 workload 去不断优化路由策略。
- **GPT-5 之前有 auto model，现在好像提得不多了？** 他觉得行业只是把 auto **做得更隐形了**。像 Codex 这类明确面向工作负载的产品，更倾向于让用户自己选模型；ChatGPT 这类应用则大部分默认就是 auto。订阅价未必变，但提供方可以把简单查询打到更小的模型（口播举例 GPT-4o mini 一类）上，**成本压缩空间变大，利润也可能增加**——这是一种可能，不是现场给出的财务结论。
- **任务数据集和人类偏好差别很大，打分和实际体验会不会有 gap？** 所以评测要设计得符合自己的场景，不能默认任务集分数就等于体验。
- **会不会有数据 / 评估策略的自我迭代飞轮？** 这是很好的方向，也是系统需要做的事：要变好，就必须不断做 **online 和 offline 迭代**，它不是上线一次就结束的 one-shot，而是数据驱动地继续改进。
- 有同学觉得评估会很累、很消耗。这很正常，取决于怎么评估。他们也在做一些 index，目的是让 validation 和开箱可用的 **recipe** 能被参考：模型分成 **single model** 和 **router / 混合模型** 两类，后者要说明后面的模型该怎么选、recipe 如何复用；希望这些 recipe 既能在 index / 评测上拿到成绩，也能跑出系统侧能看见的收益（例如成本）。

`[1:24:53]` 主持感谢迅哲老师，并预告每周六同一时间继续分享。临近吃饭点，直播结束。


---

## 本期工程经验

- 不要让每个业务自己硬编码「这个问题交给哪个模型」。把决策收成一层可编程的语义路由：先理解 intent / 复杂度 / 隐私 / 模态，再 compose 模型、模式和工具。网关已经知道提供商和副本，是放这层决策的合适位置。
- 语义路由和 serving 是上下游，不是替代关系。SR 选逻辑模型，vLLM / AIBrix / llm-d / Dynamo 继续做负载、排队、KV 局部性和 PD 分离。
- 先用一个窄决策把收益测出来。这一讲的第一刀是「该不该走推理路径」：MMLU-Pro +10.2 pp，时延 −47.1%，token −48.5%。口径是实验特定的 reported baseline，不能直接外推成通用生产数字。
- 两条静态路径很快会不够。要把 Intent、Safety、Context Length、Feedback 等做成可组合的信号，再落到可版本化、可观测的决策；协作也不止 Select，还有 Cascade、Fusion 和带 thinker / worker / verifier 的 Workflow。
- 对调用方，MoM 必须看起来像 **一个模型**（一个 ID、一个 API、一次端到端评测）。对构建方，要共同设计 Workload–Router–Pool，并用 traces / cost 做在线到离线的优化。敏感工作可以留在本地，公共端点则发布版本化的 MoM 模型。
- 项目用七个工作组把方向收成有界 epic 和可接受的 issue，评测与质量是单独一组——否则多模型系统很难证明自己真的更好，而不是只是更复杂。评测要贴合自己的场景，并准备 online / offline 迭代，不能上线一次就结束；recipe 最好同时能在公开 index 上跑分，也能看见系统侧的成本等收益。
- 语义路由不要和 inference router 抢活：Dynamo / vLLM Router 管模型内部的 worker、并行和把算力打满；SR 管模型与模型之间的选择。多轮 / Agent 场景必须有 session awareness，换模型要算上 KV 无法无条件 reuse、以及该带哪些 context 的代价。信号融合成决策先要可解释、可编程，信号变多后再走向 agent-driven 的策略优化。

## 本期重点回顾

1. vLLM Semantic Router 要做的是 Mixed-of-Models 的语义控制面：一个 Model API，背后是异构模型和算力池。
2. 它补齐 Two-Tier Gateway 在「请求带有含义」之后还缺的那一层，但不取代 vLLM 的 serving 栈。
3. 第一条可测决策（简单走快路径、复杂走推理路径）在实验口径下同时改善了 MMLU-Pro 精度、时延和 token 消耗。
4. 多模型协作在页给出的 LiveCodeBench / GPQA-Diamond / HLE 口径上得到 92.6 / 96.0 / 47.1；对用户则以 `vllm-sr/mom-balanced-v1` 这样的单一模型身份交付。
5. 开源方向收成七个工作组，覆盖配方、路由模型、数据面、企业环境、Agent 上下文、开发者体验和评测门禁。
